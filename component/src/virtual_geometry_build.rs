//! Building a mesh's cluster data as a Nebula builder: a mesh in, its `.vgeo`
//! out. The build is pure CPU and a function of its input alone, so it can run
//! on any machine of a cluster.

use helio_vg_format::skin::Influences;
use pulsar_nebula::proto::LaneKind;
use pulsar_nebula::{Builder, JobContext, Resources};
use serde::{Deserialize, Serialize};

const ID: &str = "mesh.virtual_geometry";

/// The builder, which the plugin's root registers so that hosts that look it
/// up (a cluster's agents) have it.
pub const fn builder(origin: &'static str) -> Builder {
    Builder {
        origin,
        id: ID,
        // The same input gives another output exactly when the cook changes.
        version: helio_vg_build::COOK_REVISION,
        lane: LaneKind::Cpu,
        build: run_builder,
    }
}

/// The builder this process's preparation runs, the same as [`builder`] gives.
static VIRTUAL_GEOMETRY: Builder = builder(env!("CARGO_PKG_NAME"));

/// `helio_vg_build::MeshInput` and `Skin`, owned, and the options.
#[derive(Serialize, Deserialize)]
pub(crate) struct Mesh {
    pub positions: Vec<[f32; 3]>,
    /// `attribute_stride` bytes a vertex.
    pub attributes: Vec<u8>,
    /// `helio_vg_format::ATTR_STRIDE`, or `COLORED_STRIDE` of a painted mesh
    /// without a skin.
    pub attribute_stride: u32,
    pub indices: Vec<u32>,
    /// The material section of each triangle; empty: all section 0.
    pub tri_material: Vec<u32>,
    pub skin: Option<Joints>,
    pub content_id: [u64; 2],
    pub keep_cover: bool,
}

/// The joints that move a skinned mesh's vertices.
#[derive(Serialize, Deserialize)]
pub(crate) struct Joints {
    /// The joints and weights of each vertex (`Influences`).
    pub influences: Vec<([u16; 4], [u8; 4])>,
    pub parents: Vec<u32>,
    pub pivots: Vec<[f32; 3]>,
}

fn run_builder(job: &JobContext<'_>, _: &Resources, input: &[u8]) -> Result<Vec<u8>, String> {
    let mesh: Mesh = pulsar_nebula::decode(input)?;
    job.log(format!("{} triangles", mesh.indices.len() / 3));
    let input = helio_vg_build::MeshInput {
        positions: &mesh.positions,
        attributes: &mesh.attributes,
        attribute_stride: mesh.attribute_stride as usize,
        indices: &mesh.indices,
        tri_material: &mesh.tri_material,
    };
    let influences: Option<Vec<_>> = mesh.skin.as_ref().map(|joints| {
        joints
            .influences
            .iter()
            .map(|&(joints, weights)| Influences { joints, weights })
            .collect()
    });
    let skin = mesh
        .skin
        .as_ref()
        .zip(influences.as_deref())
        .map(|(joints, influences)| helio_vg_build::Skin {
            influences,
            parents: &joints.parents,
            pivots: &joints.pivots,
        });
    let options = helio_vg_build::BuildOptions {
        content_id: mesh.content_id,
        resident_levels: 2,
    };
    helio_vg_build::build_vgeo_observed(
        &input,
        skin.as_ref(),
        &options,
        mesh.keep_cover,
        &mut |_| {},
    )
    .map_err(|e| helio_vg_build::explain(&e, &input))
}

/// Build `mesh`'s `.vgeo` as a job of Nebula, here or on its cluster. Blocks.
/// `cancelled` is asked while it runs elsewhere; a build running here runs to
/// its end.
pub(crate) fn build(
    title: String,
    mesh: &Mesh,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<Vec<u8>, String> {
    pulsar_nebula::run_job(
        &VIRTUAL_GEOMETRY,
        title,
        pulsar_nebula::encode(mesh)?,
        Resources::default(),
        Some(cancelled),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat grid of `side` × `side` quads.
    fn grid(side: u32) -> Mesh {
        let positions: Vec<[f32; 3]> = (0..=side)
            .flat_map(|z| (0..=side).map(move |x| [x as f32, 0.0, z as f32]))
            .collect();
        let indices = (0..side)
            .flat_map(|z| (0..side).map(move |x| z * (side + 1) + x))
            .flat_map(|at| {
                let below = at + side + 1;
                [at, below, at + 1, at + 1, below, below + 1]
            })
            .collect();
        Mesh {
            attributes: vec![0; positions.len() * helio_vg_format::ATTR_STRIDE as usize],
            attribute_stride: helio_vg_format::ATTR_STRIDE,
            positions,
            indices,
            tri_material: Vec::new(),
            skin: None,
            content_id: [1, 2],
            keep_cover: false,
        }
    }

    /// [`grid`] with a colour after each vertex's record.
    fn painted_grid(side: u32) -> Mesh {
        let mut mesh = grid(side);
        mesh.attribute_stride = helio_vg_format::COLORED_STRIDE;
        mesh.attributes =
            vec![0x80; mesh.positions.len() * helio_vg_format::COLORED_STRIDE as usize];
        mesh
    }

    /// The job makes the bytes the cluster builder makes of the mesh directly.
    #[test]
    fn a_build_job_makes_what_the_cluster_builder_makes() {
        for mesh in [grid(64), painted_grid(64)] {
            assert_job_matches(&mesh);
        }
        let empty = Mesh {
            indices: Vec::new(),
            ..grid(1)
        };
        assert!(build("empty".to_owned(), &empty, &|| false).is_err());
    }

    fn assert_job_matches(mesh: &Mesh) {
        let direct = helio_vg_build::build_vgeo(
            &helio_vg_build::MeshInput {
                positions: &mesh.positions,
                attributes: &mesh.attributes,
                attribute_stride: mesh.attribute_stride as usize,
                indices: &mesh.indices,
                tri_material: &[],
            },
            &helio_vg_build::BuildOptions {
                content_id: mesh.content_id,
                resident_levels: 2,
            },
        )
        .expect("build");
        let job = build("grid".to_owned(), mesh, &|| false).expect("job");
        assert!(job == direct, "the outputs differ");
    }
}
