//! A `SkeletalMeshComponent`'s asset link: resolved when the link is written
//! and when the file index changes, never by an ordinary write
//! (Pulsar-Native#2459).
//!
//! One test, because the project path links resolve against is a process
//! global.

// The plugin as a game links it: its root, with every registration.
use meshes_plugin as _;

use std::time::Duration;

use meshes_component::components::{relink_skeletal_meshes, SkeletalMeshComponent};
use pulsar_reflection::{AssetKind as _, SkeletalMeshAssetKind};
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
    let mut component = SkeletalMeshComponent {
        mesh: Some(asset.id.to_ref()),
        ..Default::default()
    };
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
    assert!(world
        .get::<SkeletalMeshComponent>(entity)
        .unwrap()
        .loaded_mesh
        .is_some());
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
}
