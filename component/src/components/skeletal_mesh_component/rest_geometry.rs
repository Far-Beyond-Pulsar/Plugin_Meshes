//! What the GPU gets of a skinned mesh at rest: made once, on the loading
//! worker, and shared by every instance that shows the mesh.

use helio_mesh_api::PackedVertex;
use pulsar_scenedb::SharedSlice;
use skeletal_assets::skmesh::SkeletalMeshAsset;

use super::{SkinVertex, bounding_sphere};
use crate::components::MeshGeometryKey;
use crate::mesh_cache::MeshSection;

/// A mesh's finest level; empty, with no key, for a mesh with none.
#[derive(Clone)]
pub(super) struct RestGeometry {
    pub vertices: SharedSlice<PackedVertex>,
    pub indices: SharedSlice<u32>,
    pub skin_vertices: SharedSlice<SkinVertex>,
    pub sections: Vec<MeshSection>,
    pub bounds: [f32; 4],
    pub key: MeshGeometryKey,
}

impl RestGeometry {
    pub fn of(asset: &SkeletalMeshAsset) -> Self {
        let Some(lod) = asset.lod0() else {
            return Self {
                vertices: Default::default(),
                indices: Default::default(),
                skin_vertices: Default::default(),
                sections: Vec::new(),
                bounds: [0.0, 0.0, 0.0, 0.5],
                key: MeshGeometryKey::NONE,
            };
        };
        let vertex = |v: &skeletal_assets::skmesh::SkinnedVertex| {
            let normal = glam::Vec3::from_array(v.normal).normalize_or_zero();
            PackedVertex::from_components(v.position, normal.to_array(), v.uv, [1.0, 0.0, 0.0], 1.0)
        };
        // The mesh pools hold a mesh once by this, while poses change.
        let key = asset
            .id
            .to_string()
            .bytes()
            .fold(0xcbf29ce484222325u128, |h, b| {
                (h ^ u128::from(b)).wrapping_mul(0x100000001b3)
            })
            .max(1);
        Self {
            vertices: lod.vertices.iter().map(vertex).collect(),
            indices: lod.indices.clone().into(),
            skin_vertices: lod
                .vertices
                .iter()
                .map(|v| SkinVertex {
                    joints: v.joints.map(u32::from),
                    weights: v.weights,
                })
                .collect(),
            sections: lod
                .sections
                .iter()
                .map(|s| MeshSection {
                    first_index: s.first_index,
                    index_count: s.index_count,
                    material_slot: s.material_slot,
                })
                .collect(),
            bounds: bounding_sphere(lod.vertices.iter().map(|v| v.position)),
            key: MeshGeometryKey(key),
        }
    }
}
