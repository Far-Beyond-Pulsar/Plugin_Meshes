//! The pose a skinned mesh shows where no animator covers a bone: its
//! skeleton's rest pose (Pulsar-Native#2463). The mesh reads the Skeleton asset
//! itself, so it does not depend on the animation plugin.
//!
//! The vertices are stored in mesh space, which need not be where the rest pose
//! puts them: an armature root scaled or turned is part of the skeleton only.

#![cfg_attr(test, expect(clippy::disallowed_methods))]

use std::collections::HashMap;

use pulsar_reflection::{AssetKind as _, SkeletonAssetKind};
use pulsar_scenedb::{Entity, World};
use skeletal_assets::math::Mat4;
use skeletal_assets::runtime::pose::RuntimeSkeleton;
use skeletal_assets::skeleton::Skeleton;
use skeletal_assets::skmesh::SkeletalMeshAsset;

use super::{SkeletalMeshComponent, path_for_ref};

/// Computed once when the mesh loads, and shared by the components that draw it.
#[derive(Debug, Default)]
pub(super) struct RestPose {
    /// Mesh-space matrix of every skeleton bone at rest, by bone id. Empty when
    /// the mesh names no readable skeleton.
    pub(super) bones: HashMap<String, Mat4>,
    /// The skeleton's hierarchy, in the bone order a physics rig indexes;
    /// `None` with no bones.
    pub(super) skeleton: Option<RuntimeSkeleton>,
}

impl RestPose {
    pub(super) fn new(skeleton: &Skeleton) -> Result<Self, String> {
        // The animator's own composition, so both give one size and orientation.
        let runtime = RuntimeSkeleton::new("", skeleton)?;
        let bones: HashMap<String, Mat4> = runtime
            .ids
            .iter()
            .cloned()
            .zip(
                runtime
                    .to_mesh_space(&runtime.bind)
                    .iter()
                    .map(|matrix| Mat4(matrix.to_cols_array())),
            )
            .collect();
        Ok(Self {
            bones,
            skeleton: Some(runtime),
        })
    }

    /// The rest pose of `mesh`'s skeleton, found through the file index. Reads
    /// the skeleton file: for the loader's thread.
    pub(super) fn load(mesh: &SkeletalMeshAsset) -> Self {
        mesh.skeleton
            .as_ref()
            .and_then(|skeleton| path_for_ref(&skeleton.to_ref()))
            .and_then(|path| Self::read(&path))
            .unwrap_or_default()
    }

    /// The rest pose of the skeleton in the file at `path`; `None` when it
    /// cannot be read.
    pub(super) fn read(path: &std::path::Path) -> Option<Self> {
        skeletal_assets::assets::load_skeleton_asset(path)
            .map_err(|error| error.to_string())
            .and_then(|asset| Self::new(&asset.skeleton()))
            .inspect_err(|error| {
                tracing::warn!(%error, path = %path.display(), "could not read the mesh's rest pose");
            })
            .ok()
    }
}

/// The file at `path` changed: if it is a skeleton that skinned meshes rest on,
/// load those meshes again, which reads it again.
pub fn skeleton_file_changed(world: &mut World, path: &std::path::Path) -> usize {
    let is_skeleton = path.extension().is_some_and(|extension| {
        SkeletonAssetKind::EXTENSIONS
            .iter()
            .any(|known| extension.eq_ignore_ascii_case(known))
    });
    if !is_skeleton {
        return 0;
    }
    let path = engine_fs::virtual_fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let resting: Vec<Entity> = world
        .query::<&SkeletalMeshComponent>()
        .filter(|(_, component)| {
            let skeleton = component.skeleton_file.as_ref();
            skeleton.is_some_and(|file| file.path == path)
        })
        .map(|(entity, _)| entity)
        .collect();
    reload_meshes(world, &resting)
}

/// Queue the meshes `entities` draw to load again. Returns how many assets.
pub(super) fn reload_meshes(world: &mut World, entities: &[Entity]) -> usize {
    let mut sources: Vec<_> = entities
        .iter()
        .filter_map(|&entity| world.get::<SkeletalMeshComponent>(entity))
        .filter_map(|component| component.mesh_asset_id.source())
        .map(|(_, source)| source)
        .collect();
    sources.sort();
    sources.dedup();
    sources
        .iter()
        .map(|source| world.asset_source_changed(source))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::super::ProjectFile;
    use super::super::bounds::SkinBounds;
    use super::*;
    use skeletal_assets::math::{Transform, Vec3};
    use skeletal_assets::skeleton::Bone;
    use skeletal_assets::skmesh::{Joint, MeshLod, SkinnedVertex};
    use std::sync::Arc;

    /// An armature root scaled by 0.01 over one bone, as common exports are.
    fn armature() -> Skeleton {
        let bone = |id: &str, parent: Option<&str>, scale: f32| Bone {
            id: id.into(),
            name: id.into(),
            parent: parent.map(str::to_string),
            bind_transform: Transform {
                scale: Vec3::new(scale, scale, scale),
                ..Transform::IDENTITY
            },
        };
        Skeleton {
            bones: vec![
                bone("armature", None, 0.01),
                bone("hip", Some("armature"), 1.0),
            ],
        }
    }

    /// Vertices in the file's units, bound where they are stored.
    fn mesh() -> SkeletalMeshAsset {
        let vertex = |position: [f32; 3]| SkinnedVertex {
            position,
            joints: [0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
            ..Default::default()
        };
        let mut mesh = SkeletalMeshAsset::new(None);
        mesh.joints = vec![Joint {
            bone: "hip".into(),
            inverse_bind: Mat4::IDENTITY.0,
        }];
        mesh.lods = vec![MeshLod {
            screen_size_threshold: 1.0,
            vertices: vec![vertex([0.0, 0.0, 0.0]), vertex([200.0, 0.0, 0.0])],
            indices: Vec::new(),
            sections: Vec::new(),
            morphs: Vec::new(),
        }];
        mesh
    }

    #[test]
    fn a_mesh_file_says_how_far_the_mesh_goes_at_rest() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("person.skmesh");
        let write = |mesh: &SkeletalMeshAsset| {
            engine_fs::virtual_fs::write_file(&path, &mesh.encode()).unwrap();
        };
        let mut person = SkeletalMeshComponent {
            mesh_file: Some(ProjectFile {
                path: path.clone(),
                name: "person.skmesh".into(),
            }),
            ..Default::default()
        };
        write(&mesh());
        let reach = person.rest_radius().expect("it has vertices");
        assert!((reach - 200.0).abs() < 0.1, "{reach}");

        // Bound to a skeleton since the component read its header.
        let skeleton = skeletal_assets::ids::SkeletonId::new();
        let mut bound = mesh();
        bound.skeleton = Some(skeleton.clone());
        write(&bound);
        assert_eq!(person.rest_radius(), None);
        person.mesh_skeleton = Some(skeleton.to_ref());
        assert_eq!(person.rest_radius(), Some(reach));
        person.mesh_skeleton = Some(skeletal_assets::ids::SkeletonId::new().to_ref());
        assert_eq!(person.rest_radius(), None);

        person.mesh_skeleton = None;
        write(&SkeletalMeshAsset::new(None));
        assert_eq!(person.rest_radius(), None);
    }

    /// The armature makes the mesh a hundredth of what its file holds.
    #[test]
    fn a_mesh_whose_skeleton_cannot_be_read_has_no_reach() {
        let dir = tempfile::tempdir().unwrap();
        let file = |name: &str, text: &[u8]| {
            let path = dir.path().join(name);
            engine_fs::virtual_fs::write_file(&path, text).unwrap();
            let name = name.into();
            Some(ProjectFile { path, name })
        };
        let skeleton = skeletal_assets::assets::SkeletonAsset::new(armature());
        let mut bound = mesh();
        bound.skeleton = Some(skeleton.id.clone());
        let person = SkeletalMeshComponent {
            mesh_file: file("person.skmesh", &bound.encode()),
            mesh_skeleton: Some(skeleton.id.to_ref()),
            skeleton_file: file("person.skeleton", b"not a skeleton"),
            ..Default::default()
        };
        assert_eq!(person.rest_radius(), None);
        file("person.skeleton", skeleton.to_text().as_bytes());
        let reach = person.rest_radius().expect("both can be read");
        assert!((reach - 2.0).abs() < 1e-3, "{reach}");
    }

    /// What is remembered of the one is not said of the other.
    #[test]
    fn a_mesh_without_a_skeleton_is_not_one_whose_skeleton_is_not_found() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("person.skmesh");
        engine_fs::virtual_fs::write_file(&path, &mesh().encode()).unwrap();
        // Long enough ago to be remembered.
        let at = std::time::SystemTime::now() - std::time::Duration::from_secs(100);
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        file.set_modified(at).unwrap();
        let free = SkeletalMeshComponent {
            mesh_file: Some(ProjectFile {
                path,
                name: "person.skmesh".into(),
            }),
            ..Default::default()
        };
        let mut bound = free.clone();
        bound.mesh_skeleton = Some(skeletal_assets::ids::SkeletonId::new().to_ref());
        let reach = crate::streaming::skeletal_mesh_reach;
        assert!(reach(&free).is_some());
        assert_eq!(reach(&bound), None, "its file names no skeleton");
        assert!(reach(&free).is_some());
    }

    #[test]
    fn a_bone_the_pose_does_not_cover_rests_where_the_skeleton_puts_it() {
        let asset = mesh();
        let rest = RestPose::new(&armature()).unwrap();
        let skin_bounds = Arc::new(SkinBounds::new(&asset));

        let scaled = glam::Mat4::from_scale(glam::Vec3::splat(0.01)).to_cols_array_2d();
        let mut component = SkeletalMeshComponent {
            loaded_mesh: Some(Arc::new(asset)),
            rest_pose: Arc::new(rest),
            skin_bounds,
            ..Default::default()
        };
        component.show_pose(Arc::from(Vec::<String>::new()), Vec::new());
        let rests = |component: &SkeletalMeshComponent| {
            glam::Mat4::from_cols_array_2d(&component.bone_palette[0])
                .abs_diff_eq(glam::Mat4::from_cols_array_2d(&scaled), 1e-6)
        };
        assert!(rests(&component), "no animator");
        let bounds = component.bounds_local;
        assert!(
            (bounds[0] - 1.0).abs() < 1e-3 && (bounds[3] - 1.0).abs() < 1e-3,
            "{bounds:?}"
        );

        let posed = glam::Mat4::from_translation(glam::Vec3::X).to_cols_array_2d();
        component.show_pose(Arc::from(vec!["hip".to_string()]), vec![posed]);
        assert_eq!(component.bone_palette, [posed], "the pose covers the bone");

        component.show_pose(Arc::from(Vec::<String>::new()), Vec::new());
        assert!(rests(&component), "the animator gone");
    }
}
