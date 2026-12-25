//! The opacity micromaps of the ray-traced cut-out meshes (`crate::ray_scene`):
//! what each section's alpha test answers over the small parts of its
//! triangles (`helio_mats::cut_out_opacity`), so that rays ask the shader only
//! about a leaf's edge.
//!
//! A mesh is traced without them at once, and its BLAS is built again with
//! them when they are made: on the asset loaders' threads, from the mesh's
//! texture coordinates and its texture's alpha, and kept in SceneDB's
//! derived-data cache, so the next load reads them. They are made again when
//! the texture changes. Until its full size has loaded, a texture's coarse
//! version is not worth making them from.

use std::sync::Arc;

use helio_component::texture_assets::{BoundTextureImage, bound_image};
use helio_core::OpacityMicromaps;
use helio_mats::{CutOutAlpha, CutOutDetail, CutOutOpacity, CutOutTest, cut_out_opacity};
use helio_mesh_api::PackedVertex;
use pulsar_scenedb::gpu::GpuMirrorHandle;
use pulsar_scenedb::{DerivedRequest, Prefetch, Residency, SharedSlice};

/// The derived-data kind of a section's [`CutOutOpacity`].
const KIND: &str = "cut_out_micromaps";
const VERSION: u32 = 1;
/// How finely triangles are divided. Parts of a texel cost no more memory than
/// larger ones on real plants, whose triangles are small; six levels are most
/// of what a large card gains and hold its triangle to 1 KB
/// (`cut_out_cost.rs` in feature/rays measures both).
const DETAIL: CutOutDetail = CutOutDetail {
    most_levels: 6,
    part_texels: 1.0,
};

/// What decides a cut-out section's parts, on any scene of the device: the
/// texture asset and the test, bit for bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CutOut {
    asset: u128,
    test: [u32; 8],
    /// Whether it stops a ray that meets it from behind.
    both_sides: bool,
}

impl CutOut {
    /// `None` when the texture's image is not known (`test.texture` is held
    /// tiled).
    pub(crate) fn of(
        mirror: &GpuMirrorHandle,
        test: &CutOutTest,
        both_sides: bool,
    ) -> Option<Self> {
        let [ox, oy, sx, sy] = test.offset_scale;
        let [sin, cos] = test.rotation;
        Some(Self {
            asset: bound_image(mirror, test.texture)?.asset.0,
            test: [test.factor, test.cutoff, ox, oy, sx, sy, sin, cos].map(f32::to_bits),
            both_sides,
        })
    }

    fn test(&self) -> CutOutTest {
        let [factor, cutoff, ox, oy, sx, sy, sin, cos] = self.test.map(f32::from_bits);
        CutOutTest {
            texture: 0,
            factor,
            cutoff,
            offset_scale: [ox, oy, sx, sy],
            rotation: [sin, cos],
        }
    }
}

/// A cut-out section of a mesh: its indices, what cuts it, and the handle of
/// its texture in the scene's store.
#[derive(Clone, Copy)]
pub(crate) struct CutOutSection {
    pub first_index: u32,
    pub index_count: u32,
    pub cut_out: CutOut,
    pub texture: u32,
}

/// What a mesh's micromaps are made from.
pub(crate) struct CutOutMesh {
    pub geometry: u128,
    pub vertices: SharedSlice<PackedVertex>,
    pub indices: SharedSlice<u32>,
    /// A section each, as its BLAS has them; none for one that is no cut-out.
    pub sections: Vec<Option<CutOutSection>>,
}

/// Which version of its texture each section's micromaps were made from.
pub(crate) type Revision = Vec<Option<(u64, u32, u32)>>;

/// Each section's micromaps, for those that have any.
pub(crate) type SectionMicromaps = Vec<Option<OpacityMicromaps>>;

/// The images a mesh's sections are cut by now.
pub(crate) struct Images(Vec<Option<BoundTextureImage>>);

impl Images {
    pub(crate) fn revision(&self) -> Revision {
        let of = |bound: &BoundTextureImage| (bound.version, bound.image.width, bound.image.height);
        self.0.iter().map(|image| image.as_ref().map(of)).collect()
    }
}

impl CutOutMesh {
    /// The images its sections are cut by. `None` while one is not loaded at
    /// its full size.
    pub(crate) fn images(&self, mirror: &GpuMirrorHandle) -> Option<Images> {
        self.sections
            .iter()
            .map(|section| match section {
                Some(section) => bound_image(mirror, section.texture)
                    .filter(|bound| bound.full && bound.asset.0 == section.cut_out.asset)
                    .map(Some),
                None => Some(None),
            })
            .collect::<Option<_>>()
            .map(Images)
    }

    /// Starts making its micromaps on the asset loaders' threads.
    pub(crate) fn bake(self: &Arc<Self>, images: Images) -> Prefetch<SectionMicromaps> {
        let mesh = Arc::clone(self);
        let size = |sections: &SectionMicromaps| {
            sections.iter().flatten().map(|o| o.bytes() as usize).sum()
        };
        Residency::lazy(size, move || {
            mesh.sections
                .iter()
                .zip(&images.0)
                .map(|(section, image)| match (section, image) {
                    (Some(section), Some(bound)) => mesh.section_micromaps(section, bound),
                    _ => Ok(None),
                })
                .collect()
        })
        .prefetch()
    }

    fn section_micromaps(
        &self,
        section: &CutOutSection,
        bound: &BoundTextureImage,
    ) -> Result<Option<OpacityMicromaps>, String> {
        let image = &bound.image;
        // The file's own length and time are the cache's; what else decides
        // the result is here.
        let settings = format!(
            "{:032x} {}+{} {}x{} {:x?} {} {DETAIL:?}",
            self.geometry,
            section.first_index,
            section.index_count,
            image.width,
            image.height,
            section.cut_out.test,
            section.cut_out.both_sides,
        );
        let request = DerivedRequest {
            kind: KIND,
            source: image.source(),
            settings: &settings,
            version: VERSION,
        };
        let build = || {
            let test = section.cut_out.test();
            let alpha = CutOutAlpha::new(
                image.width,
                image.height,
                &image.alpha()?,
                test.factor,
                test.cutoff,
            );
            let (first, count) = (section.first_index as usize, section.index_count as usize);
            let uv = |index: u32| {
                self.vertices
                    .get(index as usize)
                    .map_or([f32::NAN; 2], |v| test.uv(v.tex_coords0))
            };
            let triangles = self.indices[first..first + count]
                .chunks_exact(3)
                .map(|t| [uv(t[0]), uv(t[1]), uv(t[2])]);
            let opacity = cut_out_opacity(&alpha, triangles, section.cut_out.both_sides, DETAIL);
            // Nothing decided is an answer too: no bytes.
            Ok(opacity.map_or(Vec::new(), |opacity| opacity.to_bytes()))
        };
        let bytes = pulsar_scenedb::derive_cached(&request, build)?;
        if bytes.is_empty() {
            return Ok(None);
        }
        match CutOutOpacity::from_bytes(&bytes) {
            Some(opacity) => Ok(Some(opacity.micromaps)),
            None => {
                pulsar_scenedb::forget_derived(&request);
                Err("the kept micromaps of a cut-out mesh cannot be read".into())
            }
        }
    }
}

/// How far the micromaps of a BLAS are.
pub(crate) struct Micromaps {
    /// The images they are, or are being, made from.
    pub revision: Revision,
    /// While they are made.
    pub making: Option<Prefetch<SectionMicromaps>>,
    /// The BLAS was built with some.
    pub built: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_component::texture_assets::LoadedTexture;
    use wgpu::BlasTriangleOpacity as Opacity;

    /// Two cards side by side in the mesh, the second with a transform that
    /// turns its texture over, and an opaque section between them.
    #[test]
    fn each_cut_out_section_gets_the_micromaps_of_its_own_texture() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("half_leaf.png");
        // Leaf on the left.
        image::RgbaImage::from_fn(64, 64, |x, _| {
            image::Rgba([40, 160, 40, if x < 32 { 255 } else { 0 }])
        })
        .save(&file)
        .unwrap();
        let image = LoadedTexture::load(&file).unwrap();
        let bound = || BoundTextureImage {
            image: image.clone(),
            asset: pulsar_scenedb::AssetId(5),
            version: 1,
            full: true,
        };

        // A strip on the left of the card, and one on its right.
        let strip = |u: f32| {
            [[u, 0.1], [u + 0.2, 0.1], [u, 0.9]].map(|uv| {
                let (normal, tangent) = ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
                PackedVertex::from_components([uv[0], uv[1], 0.0], normal, uv, tangent, 1.0)
            })
        };
        let vertices = [strip(0.15), strip(0.65)].concat();
        let section = |first_index, scale: f32, offset: f32| CutOutSection {
            first_index,
            index_count: 6,
            cut_out: CutOut {
                asset: 5,
                test: [1.0, 0.5, offset, 0.0, scale, 1.0, 0.0, 1.0].map(f32::to_bits),
                both_sides: true,
            },
            texture: 0,
        };
        let mesh = Arc::new(CutOutMesh {
            geometry: 1,
            vertices: vertices.into(),
            indices: vec![0, 1, 2, 3, 4, 5, 0, 1, 2, 0, 1, 2, 3, 4, 5].into(),
            sections: vec![
                Some(section(0, 1.0, 0.0)),
                None,
                Some(section(9, -1.0, 1.0)),
            ],
        });
        let images = Images(vec![Some(bound()), None, Some(bound())]);
        assert_eq!(
            images.revision(),
            [Some((1, 64, 64)), None, Some((1, 64, 64))]
        );
        let made = mesh.bake(images).wait().unwrap();
        let indices: Vec<_> = made
            .iter()
            .map(|section| section.as_ref().map(|o| o.as_wgpu().indices.to_vec()))
            .collect();
        let (leaf, hole) = (Opacity::ALL_OPAQUE, Opacity::ALL_TRANSPARENT);
        assert_eq!(
            indices,
            [Some(vec![leaf, hole]), None, Some(vec![hole, leaf])]
        );
    }
}
