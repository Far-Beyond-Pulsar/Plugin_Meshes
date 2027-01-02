//! A `SkeletalMeshComponent`'s asset link: resolved when the link is written
//! and when the file index changes, never by an ordinary write
//! (Pulsar-Native#2459). And its mesh with no animator: at its skeleton's rest
//! pose, read from the Skeleton asset (Pulsar-Native#2463).
//!
//! One test, because the project path links resolve against is a process
//! global.

// The plugin as a game links it: its root, with every registration.

#![expect(clippy::disallowed_methods)]

use meshes_plugin as _;

use std::path::Path;
use std::time::Duration;

use meshes_component::components::{
    SkeletalMeshComponent, relink_skeletal_meshes, skeleton_file_changed,
};
use pulsar_reflection::{AssetKind as _, SkeletalMeshAssetKind, SkeletonAssetKind};
use pulsar_scenedb::World;
use skeletal_assets::skmesh::{Joint, MeshLod, MeshSection, SkeletalMeshAsset, SkinnedVertex};

/// A skinned triangle following bone `root`, with an identity bind.
fn triangle(skeleton: Option<skeletal_assets::ids::SkeletonId>) -> SkeletalMeshAsset {
    let vertex = |position: [f32; 3]| SkinnedVertex {
        position,
        normal: [0.0, 0.0, 1.0],
        uv: [0.0; 2],
        joints: [0; 4],
        weights: [1.0, 0.0, 0.0, 0.0],
    };
    let mut mesh = SkeletalMeshAsset::new(skeleton);
    mesh.joints = vec![Joint {
        bone: "root".into(),
        inverse_bind: skeletal_assets::math::Mat4::IDENTITY.0,
    }];
    mesh.lods = vec![MeshLod {
        screen_size_threshold: 1.0,
        vertices: vec![
            vertex([0.0, 0.0, 0.0]),
            vertex([100.0, 0.0, 0.0]),
            vertex([0.0, 100.0, 0.0]),
        ],
        indices: vec![0, 1, 2],
        sections: vec![MeshSection {
            first_index: 0,
            index_count: 3,
            material_slot: 0,
        }],
        morphs: Vec::new(),
    }];
    mesh
}

fn resolve(world: &mut World) {
    assert!(
        world.resolve_assets_blocking(Duration::from_secs(30)),
        "skeletal mesh assets did not load"
    );
}

#[test]
fn a_link_resolves_when_it_is_indexed_and_a_write_does_not_look_it_up() {
    let project = tempfile::tempdir().unwrap();
    let root = project.path().canonicalize().unwrap();
    engine_state::EngineContext::new().set_global();
    engine_state::set_project_path(root.display().to_string());
    let index = engine_fs::open_project_file_index(&root)
        .unwrap()
        .expect("local index");

    let asset = triangle(None);
    let path = root.join("body.skmesh");
    std::fs::write(&path, asset.encode()).unwrap();
    index.refresh_path(&path).unwrap();

    // Attached before the index carries the id: the link does not resolve.
    let mut component = SkeletalMeshComponent::default();
    component.mesh = Some(asset.id.to_ref());
    component.attach_assets();
    assert!(component.mesh_asset_id.is_zero());
    let mut world = World::new();
    let entity = world.spawn();
    world.insert(entity, component);
    assert_eq!(relink_skeletal_meshes(&mut world), 0);

    let generation = engine_fs::asset_link_generation();
    index
        .record_typed_asset_id(
            SkeletalMeshAssetKind::KIND,
            asset.id.to_ref().as_str(),
            &path,
        )
        .unwrap();
    assert!(engine_fs::asset_link_generation() > generation);
    assert_eq!(relink_skeletal_meshes(&mut world), 1);
    let id = world
        .get::<SkeletalMeshComponent>(entity)
        .unwrap()
        .mesh_asset_id;
    assert!(!id.is_zero());
    assert_eq!(world.asset_ref_count(id), 1);
    resolve(&mut world);
    assert!(
        world
            .get::<SkeletalMeshComponent>(entity)
            .unwrap()
            .loaded_mesh
            .is_some()
    );
    assert_eq!(relink_skeletal_meshes(&mut world), 0, "nothing moved");

    // With nothing to resolve a link against, a write still counts the same
    // asset, once: it was not looked up.
    let elsewhere = tempfile::tempdir().unwrap();
    engine_state::set_project_path(elsewhere.path().display().to_string());
    world
        .get_mut::<SkeletalMeshComponent>(entity)
        .unwrap()
        .set_palette(vec![[[0.0; 4]; 4]]);
    assert_eq!(world.asset_ref_count(id), 1);
    engine_state::set_project_path(root.display().to_string());

    rest_pose(&root, &index);
}

/// A mesh with no animator rests where its skeleton puts it, also when the
/// skeleton is indexed late, and follows an edit of the skeleton file.
fn rest_pose(root: &Path, index: &engine_fs::ProjectFileIndex) {
    let bone = |scale: f32| skeletal_assets::skeleton::Bone {
        id: "root".into(),
        name: "root".into(),
        parent: None,
        bind_transform: skeletal_assets::math::Transform {
            scale: skeletal_assets::math::Vec3::new(scale, scale, scale),
            ..skeletal_assets::math::Transform::IDENTITY
        },
    };
    let mut skeleton =
        skeletal_assets::assets::SkeletonAsset::new(skeletal_assets::skeleton::Skeleton {
            bones: vec![bone(0.01)],
        });
    let skeleton_path = root.join("rig.skeleton");
    std::fs::write(&skeleton_path, skeleton.to_text()).unwrap();
    index.refresh_path(&skeleton_path).unwrap();

    let asset = triangle(Some(skeleton.id.clone()));
    let path = root.join("figure.skmesh");
    std::fs::write(&path, asset.encode()).unwrap();
    index.refresh_path(&path).unwrap();
    index
        .record_typed_asset_id(
            SkeletalMeshAssetKind::KIND,
            asset.id.to_ref().as_str(),
            &path,
        )
        .unwrap();

    let mut component = SkeletalMeshComponent::default();
    component.mesh = Some(asset.id.to_ref());
    component.attach_assets();
    let mut world = World::new();
    let entity = world.spawn();
    world.insert(entity, component);
    resolve(&mut world);
    let scale = |world: &World| {
        let component = world.get::<SkeletalMeshComponent>(entity).unwrap();
        component.bone_palette[0][0][0]
    };
    assert_eq!(scale(&world), 1.0, "the skeleton is not indexed yet");

    index
        .record_typed_asset_id(
            SkeletonAssetKind::KIND,
            skeleton.id.to_ref().as_str(),
            &skeleton_path,
        )
        .unwrap();
    assert_eq!(relink_skeletal_meshes(&mut world), 1);
    resolve(&mut world);
    assert!((scale(&world) - 0.01).abs() < 1e-6, "{}", scale(&world));
    let radius = world
        .get::<SkeletalMeshComponent>(entity)
        .unwrap()
        .bounds_local[3];
    assert!(radius < 1.0, "the bounds are the posed mesh's: {radius}");

    skeleton.bones = vec![bone(0.5)];
    std::fs::write(&skeleton_path, skeleton.to_text()).unwrap();
    assert_eq!(skeleton_file_changed(&mut world, &skeleton_path), 1);
    resolve(&mut world);
    assert!((scale(&world) - 0.5).abs() < 1e-6, "{}", scale(&world));
}
