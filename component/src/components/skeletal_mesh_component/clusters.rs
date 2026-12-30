//! What virtual geometry makes of a skinned mesh, and from what.
//!
//! Its finest level of detail with the joints that move each vertex: the levels a file holds
//! below it are the skin cache's, which still poses what shadows and rays read. A cluster names
//! a section by its place among the mesh's object rows, and those are of the level shown, so a
//! mesh whose levels do not have the same sections is drawn classically. So is one with morph
//! targets: a cluster's vertices are posed by its joints alone, and its error is that of the
//! shape it was built from.

use std::path::PathBuf;
use std::sync::Arc;

use skeletal_assets::skmesh::{MeshLod, SkeletalMeshAsset};

use super::{SkeletalMeshComponent, rest_pose::RestPose};

/// What identifies the cluster data of a loaded mesh.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Clusters {
    /// Of all its clusters are built from: another geometry, skin or skeleton is another.
    pub content: u128,
    /// The mesh's file, which its cluster data is kept beside.
    pub mesh: PathBuf,
}

/// What the clusters of a skinned mesh are built from: its finest level, and its joints as
/// `helio_vg_build::Skin` takes them.
#[cfg(feature = "prepare")]
pub(crate) struct ClusterInput {
    pub vertices: Vec<helio_mesh_api::PackedVertex>,
    pub indices: Vec<u32>,
    /// The first index and index count of each section.
    pub sections: Vec<(u32, u32)>,
    pub influences: Vec<helio_vg_format::skin::Influences>,
    pub parents: Vec<u32>,
    pub pivots: Vec<[f32; 3]>,
}

/// `helio_vg_build::Skin::NO_PARENT`.
const NO_PARENT: u32 = u32::MAX;

/// The joint each joint hangs on: the nearest bone above its own that is one.
fn parents(asset: &SkeletalMeshAsset, rest: &RestPose) -> Vec<u32> {
    let bones = || asset.joints.iter().map(|joint| joint.bone.as_str());
    let joint_of: std::collections::HashMap<&str, u32> = bones().zip(0..).collect();
    let Some(skeleton) = &rest.skeleton else {
        return vec![NO_PARENT; asset.joints.len()];
    };
    let bone_of: std::collections::HashMap<&str, usize> =
        skeleton.ids.iter().map(String::as_str).zip(0..).collect();
    bones()
        .map(|bone| {
            let up = |bone: &usize| skeleton.parents.get(*bone).copied().flatten();
            std::iter::successors(bone_of.get(bone).copied(), up)
                .skip(1)
                .find_map(|bone| joint_of.get(skeleton.ids[bone].as_str()).copied())
                .unwrap_or(NO_PARENT)
        })
        .collect()
}

impl Clusters {
    /// Those of `asset`, read from the file at `source`; `None` where its levels do not agree
    /// or morph targets change its shape.
    pub(super) fn of(
        asset: &SkeletalMeshAsset,
        rest: &RestPose,
        source: &str,
    ) -> Option<Arc<Self>> {
        if !asset.morph_targets.is_empty() {
            return None;
        }
        let lod = asset.lods.first().filter(|lod| lod.indices.len() >= 3)?;
        let slots = |lod: &MeshLod| {
            lod.sections
                .iter()
                .map(|s| s.material_slot)
                .collect::<Vec<_>>()
        };
        if asset.joints.is_empty() || asset.lods.iter().any(|other| slots(other) != slots(lod)) {
            return None;
        }
        let mut hash = twox_hash::XxHash3_128::new();
        let mut write = |bytes: &[u8]| hash.write(bytes);
        for v in &lod.vertices {
            write(bytemuck::cast_slice(&v.position));
            write(bytemuck::cast_slice(&v.normal));
            write(bytemuck::cast_slice(&v.uv));
            write(bytemuck::cast_slice(&v.joints));
            write(bytemuck::cast_slice(&v.weights));
        }
        write(bytemuck::cast_slice(&lod.indices));
        for s in &lod.sections {
            write(bytemuck::cast_slice(&[s.first_index, s.index_count]));
        }
        for joint in &asset.joints {
            write(bytemuck::cast_slice(&joint.inverse_bind));
        }
        write(bytemuck::cast_slice(&parents(asset, rest)));
        Some(Arc::new(Self {
            content: hash.finish_128().max(1),
            mesh: PathBuf::from(source),
        }))
    }

    /// Where the cluster data is kept.
    #[cfg(any(feature = "gpu", test))]
    pub fn file(&self) -> PathBuf {
        skeletal_assets::skmesh::clusters_file(&self.mesh)
    }
}

impl SkeletalMeshComponent {
    /// The clusters it asks to be drawn as: [`Self::virtual_geometry`] is set, its mesh has
    /// loaded and virtual geometry can draw every slot.
    #[cfg(feature = "gpu")]
    pub(crate) fn clusters(&self) -> Option<&Clusters> {
        let clusters = self.clusters.as_deref().filter(|_| self.virtual_geometry)?;
        let drawn = self.slot_materials.iter().all(|source| {
            crate::mesh_cache::vg_can_draw(source.surface.as_ref().unwrap_or(&source.fallback))
        });
        drawn.then_some(clusters)
    }

    /// What its clusters are built from.
    #[cfg(feature = "prepare")]
    pub(crate) fn cluster_input(&self) -> Option<ClusterInput> {
        use helio_vg_format::skin::Influences;
        let asset = self.loaded_mesh.as_ref()?;
        let influences = asset.lods.first()?.vertices.iter().map(|v| {
            // One no joint moves is the builder's to refuse.
            Influences::of(v.joints.into_iter().zip(v.weights)).unwrap_or_default()
        });
        let pivots = asset.joints.iter().map(|joint| {
            let bind = glam::Mat4::from_cols_array(&joint.inverse_bind).inverse();
            bind.w_axis.truncate().to_array()
        });
        let (vertices, indices, sections) = self.levels.first()?.geometry();
        Some(ClusterInput {
            vertices: vertices.to_vec(),
            indices: indices.to_vec(),
            sections: sections
                .iter()
                .map(|s| (s.first_index, s.index_count))
                .collect(),
            influences: influences.collect(),
            parents: parents(asset, &self.rest_pose),
            pivots: pivots.collect(),
        })
    }
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;
    use skeletal_assets::skmesh::{Joint, MeshSection, SkinnedVertex};

    fn lod(slots: &[u32]) -> MeshLod {
        MeshLod {
            screen_size_threshold: 1.0,
            vertices: vec![SkinnedVertex::default(); 3],
            indices: [0, 1, 2].repeat(slots.len()),
            sections: (0..)
                .zip(slots)
                .map(|(i, &material_slot)| MeshSection {
                    first_index: i * 3,
                    index_count: 3,
                    material_slot,
                })
                .collect(),
            morphs: Vec::new(),
        }
    }

    fn mesh(lods: Vec<MeshLod>) -> SkeletalMeshAsset {
        let mut asset = SkeletalMeshAsset::new(None);
        asset.joints = vec![Joint {
            bone: "hip".into(),
            inverse_bind: glam::Mat4::IDENTITY.to_cols_array(),
        }];
        asset.lods = lods;
        asset
    }

    fn of(asset: &SkeletalMeshAsset) -> Option<Arc<Clusters>> {
        Clusters::of(asset, &RestPose::default(), "characters/hero.skmesh")
    }

    #[test]
    fn a_mesh_is_known_by_all_its_clusters_are_built_from() {
        let mut asset = mesh(vec![lod(&[0, 1]), lod(&[0, 1])]);
        let first = of(&asset).unwrap();
        assert_eq!(first.file(), PathBuf::from("characters/hero.skmesh.vgeo"));
        // A coarser level is not among it, nor the asset's own id.
        asset.lods[1].vertices.pop();
        asset.id = SkeletalMeshAsset::new(None).id;
        assert_eq!(of(&asset).unwrap(), first);
        let mut weights = asset.clone();
        weights.lods[0].vertices[1].weights = [0.5, 0.5, 0.0, 0.0];
        let mut bind = asset.clone();
        bind.joints[0].inverse_bind[12] = 1.0;
        for changed in [weights, bind] {
            assert_ne!(of(&changed).unwrap().content, first.content);
        }
    }

    /// A cluster names a section by its place among the object rows, which are of the level
    /// shown.
    #[test]
    fn levels_with_other_sections_draw_classically() {
        assert!(of(&mesh(vec![lod(&[0, 1]), lod(&[0, 1])])).is_some());
        assert!(of(&mesh(vec![lod(&[0, 1]), lod(&[1])])).is_none());
        assert!(of(&mesh(vec![lod(&[0, 1]), lod(&[1, 0])])).is_none());
        assert!(of(&mesh(vec![lod(&[])])).is_none(), "no triangles");
        assert!(of(&mesh(vec![])).is_none());
    }

    #[test]
    fn a_mesh_asks_for_clusters_when_it_is_told_to_and_every_slot_can_be() {
        use helio_mats::asset::{MaterialSource, SurfaceValues};
        let mut component = SkeletalMeshComponent {
            clusters: of(&mesh(vec![lod(&[0])])),
            ..Default::default()
        };
        assert!(component.clusters().is_none(), "off by default");
        component.virtual_geometry = true;
        assert!(component.clusters().is_some());
        let glass = SurfaceValues {
            alpha: 0.4,
            ..Default::default()
        };
        component.slot_materials = [MaterialSource::surface(glass)].into();
        assert!(component.clusters().is_none());
    }

    /// A joint hangs on the nearest bone above it that is one, over bones that move nothing.
    #[test]
    fn joints_hang_on_the_nearest_joint_above() {
        use skeletal_assets::runtime::pose::RuntimeSkeleton;
        use skeletal_assets::skeleton::{Bone, Skeleton};
        let bone = |id: &str, parent: Option<&str>| Bone {
            id: id.into(),
            name: id.into(),
            parent: parent.map(str::to_owned),
            bind_transform: Default::default(),
        };
        let skeleton = Skeleton {
            bones: vec![
                bone("root", None),
                bone("hip", Some("root")),
                bone("twist", Some("hip")),
                bone("knee", Some("twist")),
            ],
        };
        let rest = RestPose {
            bones: Default::default(),
            skeleton: Some(RuntimeSkeleton::new("", &skeleton).unwrap()),
        };
        let mut asset = mesh(vec![]);
        asset.joints = ["knee", "hip", "tail"]
            .map(|bone| Joint {
                bone: bone.into(),
                inverse_bind: glam::Mat4::IDENTITY.to_cols_array(),
            })
            .to_vec();
        assert_eq!(parents(&asset, &rest), [1, NO_PARENT, NO_PARENT]);
        assert_eq!(parents(&asset, &RestPose::default()), [NO_PARENT; 3]);
        assert_eq!(NO_PARENT, helio_vg_build::Skin::NO_PARENT);
    }
}
