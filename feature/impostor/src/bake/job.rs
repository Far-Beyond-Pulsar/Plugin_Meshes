//! What a bake is handed and what it answers.

use std::sync::Arc;

use helio_impostor_bake::{plan, BakeOptions, Bvh, Mesh, Plan, Texel};
use helio_mats::MaterialPrograms;

use super::baker::{PRIMARY_RAYS, RAYS};

/// The cut-out layers a batch can trace at most; a ray through more is taken
/// as having passed.
pub const MAX_LAYERS: u32 = 192;
/// The layers a batch with cut-outs starts with.
const FIRST_LAYERS: u32 = 24;

/// The cut-out layers to record for a batch of a bake whose rays have needed
/// `needed`: a few more, as every recorded layer costs the GPU and the CPU
/// whether or not a ray reaches it.
pub fn cutout_layers(needed: u32) -> u32 {
    needed
        .saturating_add(4)
        .next_multiple_of(8)
        .clamp(FIRST_LAYERS, MAX_LAYERS)
}

/// A mesh laid out for its bake: the atlas's shape, and the triangles as the
/// tracing shader reads them.
pub struct BakeJob {
    pub plan: Plan,
    /// Nodes of 8 words, then triangles of 12.
    pub(crate) bvh: Vec<u32>,
    /// Views of 12 words, vertices of 16, faces of 4.
    pub(crate) mesh: Vec<u32>,
    pub(crate) triangles: u32,
    pub(crate) vertices: u32,
    pub(crate) faces: u32,
    pub(crate) node_count: u32,
}

fn push3(words: &mut Vec<u32>, v: glam::Vec3, last: u32) {
    words.extend([v.x.to_bits(), v.y.to_bits(), v.z.to_bits(), last]);
}

impl BakeJob {
    /// `mesh` with its atlas planned by `options`. Builds the BVH: not for a
    /// frame thread.
    pub fn new(mesh: &Mesh, options: &BakeOptions) -> Result<Self, String> {
        let plan = plan(mesh, options)?;
        let count = mesh.positions.len();
        if mesh.normals.len() != count
            || mesh.uvs.len() != count
            || mesh.tangents.len() != count
            || !(mesh.colors.is_empty() || mesh.colors.len() == count)
        {
            return Err("the mesh's vertex streams differ in length".into());
        }
        if mesh.materials.len() != mesh.indices.len() / 3 {
            return Err("the mesh does not name a slot for every triangle".into());
        }
        if mesh.indices.iter().any(|&i| i as usize >= count) {
            return Err("the mesh indexes past its vertices".into());
        }
        let bvh = Bvh::new(mesh.positions, mesh.indices);
        let nodes = bvh.nodes();
        let node_count = nodes.len() as u32;
        let mut tree = Vec::with_capacity(nodes.len() * 8 + bvh.triangles().len() * 12);
        for (min, max, first, count) in nodes {
            push3(&mut tree, min, first);
            push3(&mut tree, max, count);
        }
        let triangles = tree.len() as u32;
        for (a, ab, ac, source) in bvh.triangles() {
            push3(&mut tree, a, source);
            push3(&mut tree, ab, 0);
            push3(&mut tree, ac, 0);
        }

        let mut words =
            Vec::with_capacity(plan.views.len() * 12 + count * 16 + mesh.materials.len() * 4);
        for view in &plan.views {
            for axis in view {
                push3(&mut words, *axis, 0);
            }
        }
        let vertices = words.len() as u32;
        for i in 0..count {
            let (uv, tangent) = (mesh.uvs[i], mesh.tangents[i]);
            push3(&mut words, mesh.positions[i], uv.x.to_bits());
            push3(&mut words, mesh.normals[i], uv.y.to_bits());
            push3(&mut words, tangent.truncate(), tangent.w.to_bits());
            let color = mesh.colors.get(i).copied().unwrap_or(glam::Vec4::ONE);
            words.extend(color.to_array().map(f32::to_bits));
        }
        let faces = words.len() as u32;
        for (corners, &slot) in mesh.indices.as_chunks::<3>().0.iter().zip(mesh.materials) {
            words.extend([corners[0], corners[1], corners[2], slot]);
        }
        Ok(Self {
            plan,
            bvh: tree,
            mesh: words,
            triangles,
            vertices,
            faces,
            node_count,
        })
    }

    /// Sub-samples of a texel.
    pub(crate) fn per_texel(&self) -> u32 {
        let s = self.plan.options.supersample.max(1);
        s * s
    }

    /// The most texels a batch holds.
    pub fn batch_texels(&self) -> u32 {
        let per = self.per_texel();
        let options = &self.plan.options;
        let rays = per * (options.occlusion_rays + options.visibility_rays).max(1);
        (PRIMARY_RAYS / per).min(RAYS / rays).max(1)
    }
}

/// A slot's material as a bake traces and evaluates it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BakeSlot {
    /// Its row of the scene's `materials`.
    pub row: u32,
    /// An index of the batch's programs.
    pub program: u32,
    /// Its back faces are drawn.
    pub two_sided: bool,
    /// No cut-out and no graph: whatever front face a ray meets is a surface.
    pub solid: bool,
}

/// Texels of an atlas to trace.
#[derive(Clone)]
pub struct BakeBatch {
    pub job: Arc<BakeJob>,
    /// By the slot a face names.
    pub slots: Arc<[BakeSlot]>,
    /// The programs the slots name.
    pub programs: Arc<MaterialPrograms>,
    pub first_texel: u32,
    /// At most [`BakeJob::batch_texels`].
    pub texel_count: u32,
    /// The cut-out layers a ray is traced through.
    pub layers: u32,
}

impl BakeBatch {
    /// The texels from `first_texel` a batch takes.
    pub fn new(
        job: Arc<BakeJob>,
        slots: Arc<[BakeSlot]>,
        programs: Arc<MaterialPrograms>,
        first_texel: u32,
    ) -> Self {
        let left = (job.plan.texels() as u32).saturating_sub(first_texel);
        let texel_count = job.batch_texels().min(left);
        let layers = if slots.iter().all(|s| s.solid) {
            1
        } else {
            FIRST_LAYERS
        };
        Self {
            job,
            slots,
            programs,
            first_texel,
            texel_count,
            layers,
        }
    }

    /// Why this batch cannot be traced.
    pub(crate) fn refusal(&self) -> Option<String> {
        let texels = self.job.plan.texels() as u32;
        let fits = self.texel_count > 0
            && self.texel_count <= self.job.batch_texels()
            && self.first_texel + self.texel_count <= texels;
        if !fits {
            Some(format!(
                "a batch of {} texels from {}: the atlas has {texels}, a batch takes {}",
                self.texel_count,
                self.first_texel,
                self.job.batch_texels()
            ))
        } else if self.slots.is_empty() {
            Some("a batch without material slots".into())
        } else {
            None
        }
    }
}

/// A texture the evaluation of a batch read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BakeDemand {
    /// The texture's id in the scene's texture store.
    pub id: u32,
    /// The finest level a read of it wanted, in the texture's whole chain (0
    /// the finest). `None`: it held no video memory, so the read says nothing.
    pub level: Option<u8>,
}

pub struct BakeAnswer {
    /// The batch's texels.
    pub texels: Vec<Texel>,
    pub demand: Vec<BakeDemand>,
    /// The page-table words of the tiles the batch's reads of tiled textures
    /// wanted (`pulsar_scenedb::gpu::tile_pool::requested_words`), in
    /// increasing order. A read of a tile that was not resident took a
    /// coarser one: the texels are right only if all of these were.
    pub tiles: Vec<u32>,
    /// Rays still going through cut-outs when the batch's layers ran out: the
    /// texels are right only with more.
    pub unfinished: u32,
    /// The most cut-out layers that had a ray.
    pub deepest: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Vec2, Vec3, Vec4};

    fn quad() -> BakeJob {
        let positions = [
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 2.0, 0.0),
            Vec3::new(-1.0, 2.0, 0.0),
        ];
        let mesh = Mesh {
            positions: &positions,
            normals: &[Vec3::Z; 4],
            uvs: &[Vec2::ZERO; 4],
            tangents: &[Vec4::ZERO; 4],
            colors: &[],
            indices: &[0, 1, 2, 0, 2, 3],
            materials: &[0, 0],
        };
        BakeJob::new(&mesh, &BakeOptions::default()).unwrap()
    }

    #[test]
    fn a_batch_records_a_few_layers_more_than_the_rays_needed() {
        assert_eq!(cutout_layers(0), FIRST_LAYERS);
        assert_eq!(cutout_layers(20), 24);
        assert_eq!(cutout_layers(30), 40);
        assert_eq!(cutout_layers(100), 104);
        assert_eq!(cutout_layers(1000), MAX_LAYERS);
    }

    #[test]
    fn the_batches_cover_the_atlas_and_start_with_the_layers_they_need() {
        let job = Arc::new(quad());
        let slot = |solid| BakeSlot {
            row: 0,
            program: 0,
            two_sided: false,
            solid,
        };
        let batch = |solid, first| {
            BakeBatch::new(
                job.clone(),
                Arc::from(vec![slot(solid)]),
                Default::default(),
                first,
            )
        };
        let texels = job.plan.texels() as u32;
        let mut covered = 0;
        while covered < texels {
            let next = batch(true, covered);
            assert_eq!(next.refusal(), None);
            assert_eq!(next.layers, 1);
            covered += next.texel_count;
        }
        assert_eq!(covered, texels);
        assert!(batch(false, 0).layers > 1);
        assert!(batch(true, texels).refusal().is_some());
        assert_eq!(job.mesh.len(), (job.faces + 8) as usize);
    }
}
