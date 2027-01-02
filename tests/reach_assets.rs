//! The files that say how far a mesh matters, as the heads of a level's files
//! name them, and a level that streams by them.
//!
//! One test, because the project path is a process global.

// The plugin as a game links it: its root, with every registration.

#![expect(clippy::disallowed_methods)]

use meshes_plugin as _;

use std::time::Duration;

use engine_backend::scene::level_streaming::{LevelStreaming, heads};
use engine_backend::scene::{RuntimeLevel, SceneWorldExt as _, Transform};
use helio_mesh_api::{MeshUpload, PackedVertex};
use meshes_component::components::{
    MeshAssetPath, SkeletalMeshComponent, StaticMeshComponent, relink_skeletal_meshes,
};
use meshes_component::mesh_cache::{MeshAssetUpload, encode_asset};
use meshes_component::streaming::{skeletal_mesh_assets, static_mesh_assets};
use pulsar_reflection::{AssetKind as _, SkeletalMeshAssetKind, SkeletonAssetKind};
use pulsar_scenedb::World;
use serde_json::{Value, json};
use skeletal_assets::assets::SkeletonAsset;
use skeletal_assets::skeleton::{Bone, Skeleton};
use skeletal_assets::skmesh::{Joint, MeshLod, MeshSection, SkeletalMeshAsset, SkinnedVertex};

#[test]
fn a_mesh_names_the_files_its_reach_is_read_from() {
    let project = tempfile::tempdir().unwrap();
    let root = project.path().canonicalize().unwrap();
    engine_state::EngineContext::new().set_global();
    engine_state::set_project_path(root.display().to_string());
    std::fs::create_dir(root.join("meshes")).unwrap();

    names_of_a_static_mesh();
    a_file_written_again_is_measured_again(project.path());
    names_of_a_skinned_mesh(&root);
    let person = a_skeleton_written_again_is_measured_again(&root);
    a_skinned_mesh_comes_and_goes(&root, &person);
}

/// What the head of a file says of an object with this component alone.
fn head(class: &str, data: Value) -> Value {
    let level = json!({
        "objects": [{"id": "it"}],
        "components": {"it": [{"class_name": class, "data": data}]},
    });
    Value::Object((heads(&level).more)(&level["objects"][0]))
}

fn names_of_a_static_mesh() {
    let mut mesh = StaticMeshComponent::default();
    assert_eq!(mesh.mesh_asset, MeshAssetPath::default());
    assert!(static_mesh_assets(&mesh).is_empty());
    mesh.mesh_asset = MeshAssetPath::new(" meshes/house.mesh ");
    assert_eq!(static_mesh_assets(&mesh), ["meshes/house.mesh"]);
    // It stays in the world, however large its mesh is.
    mesh.foliage_ground = true;
    assert!(static_mesh_assets(&mesh).is_empty());
    mesh.foliage_ground = false;
    mesh.mesh_asset = MeshAssetPath::generated(7);
    assert!(static_mesh_assets(&mesh).is_empty(), "it is no file");
}

/// Also at once, and with a file of the same size.
fn a_file_written_again_is_measured_again(root: &std::path::Path) {
    let write = |scale: f32| {
        let corner = |x: f32| {
            let mut vertex: PackedVertex = bytemuck::Zeroable::zeroed();
            vertex.position = [x * scale, 0.0, 4.0 * scale];
            vertex
        };
        let asset = MeshAssetUpload {
            geometry: MeshUpload {
                vertices: vec![corner(-3.0), corner(1.0), corner(2.0)],
                indices: vec![0, 1, 2],
            },
            ..Default::default()
        };
        std::fs::write(root.join("meshes/house.mesh"), encode_asset(&asset, 7)).unwrap();
    };
    let house = StaticMeshComponent::for_mesh_asset("meshes/house.mesh");
    let head = || head("StaticMeshComponent", serde_json::to_value(&house).unwrap());
    let stamp = |head: &Value| {
        let stamp = &head["assets"]["StaticMeshComponent"]["meshes/house.mesh"];
        stamp.as_str().expect("the mesh is named").to_owned()
    };

    write(1.0);
    let before = head();
    assert_eq!(before["reach"]["StaticMeshComponent"], 5.0);
    write(2.0);
    let after = head();
    assert_ne!(stamp(&before), stamp(&after));
    assert_eq!(after["reach"]["StaticMeshComponent"], 10.0);

    // Named in other ways, it is the same file.
    let absolute = root.join("meshes/house.mesh").display().to_string();
    for name in ["meshes\\house.mesh", absolute.as_str()] {
        let house = StaticMeshComponent::for_mesh_asset(name);
        let head = self::head("StaticMeshComponent", serde_json::to_value(&house).unwrap());
        assert_eq!(
            head["assets"]["StaticMeshComponent"][name],
            stamp(&after),
            "{name}"
        );
        assert_eq!(head["reach"]["StaticMeshComponent"], 10.0, "{name}");
    }
}

fn names_of_a_skinned_mesh(root: &std::path::Path) {
    let index = engine_fs::open_project_file_index(root)
        .unwrap()
        .expect("local index");
    let skeleton = SkeletonAsset::new(Skeleton { bones: Vec::new() });
    let mesh = SkeletalMeshAsset::new(Some(skeleton.id.clone()));
    let [mesh_id, skeleton_id] =
        [mesh.id.to_ref().as_str(), skeleton.id.to_ref().as_str()].map(str::to_owned);
    let add = |name: &str, bytes: &[u8], kind: &str, id: &str| {
        let path = root.join(name);
        std::fs::write(&path, bytes).unwrap();
        index.refresh_path(&path).unwrap();
        index.record_typed_asset_id(kind, id, &path).unwrap();
    };
    let placed = |mesh| {
        let mut component = SkeletalMeshComponent::default();
        component.mesh = mesh;
        component.attach_assets();
        component
    };
    let names = |mesh| skeletal_mesh_assets(&placed(mesh));
    let linked = || names(Some(mesh.id.to_ref()));

    assert!(names(None).is_empty());
    assert_eq!(linked(), [mesh_id.as_str()], "its file is not there");
    add(
        "meshes/figure.skmesh",
        &mesh.encode(),
        SkeletalMeshAssetKind::KIND,
        &mesh_id,
    );
    // Its reach would be another one with the skeleton: no file has this name.
    assert_eq!(linked(), ["meshes/figure.skmesh", skeleton_id.as_str()]);
    let mut world = World::new();
    let entity = world.spawn();
    world.insert(entity, placed(Some(mesh.id.to_ref())));
    add(
        "rig.skeleton",
        skeleton.to_text().as_bytes(),
        SkeletonAssetKind::KIND,
        &skeleton_id,
    );
    let both = ["meshes/figure.skmesh", "rig.skeleton"];
    assert_eq!(linked(), both);

    // One in the world follows the index, and asks it nothing by itself: here
    // there is none to ask.
    assert_eq!(relink_skeletal_meshes(&mut world), 1);
    let elsewhere = tempfile::tempdir().unwrap();
    engine_state::set_project_path(elsewhere.path().display().to_string());
    let component = world.get::<SkeletalMeshComponent>(entity).unwrap();
    assert_eq!(skeletal_mesh_assets(component), both);
    engine_state::set_project_path(root.display().to_string());

    add(
        "copy.skmesh",
        &mesh.encode(),
        SkeletalMeshAssetKind::KIND,
        &mesh_id,
    );
    assert_eq!(linked(), [mesh_id.as_str()], "two files are the mesh");
}

/// Also when the mesh itself, long known, is as it was.
fn a_skeleton_written_again_is_measured_again(root: &std::path::Path) -> SkeletalMeshComponent {
    let index = engine_fs::open_project_file_index(root)
        .unwrap()
        .expect("local index");
    // Long enough ago for what was read to be remembered.
    let write = |name: &str, bytes: &[u8], seconds: u64| {
        let path = root.join(name);
        std::fs::write(&path, bytes).unwrap();
        let at = std::time::SystemTime::now() - std::time::Duration::from_secs(seconds);
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        file.set_modified(at).unwrap();
        path
    };
    let bones = |scale: f32| {
        vec![Bone {
            id: "root".into(),
            name: "root".into(),
            parent: None,
            bind_transform: skeletal_assets::math::Transform {
                scale: skeletal_assets::math::Vec3::new(scale, scale, scale),
                ..skeletal_assets::math::Transform::IDENTITY
            },
        }]
    };
    let mut skeleton = SkeletonAsset::new(Skeleton { bones: bones(1.0) });
    let corner = |x: f32, y: f32| SkinnedVertex {
        position: [x, y, 0.0],
        normal: [0.0, 0.0, 1.0],
        uv: [0.0; 2],
        joints: [0; 4],
        weights: [1.0, 0.0, 0.0, 0.0],
    };
    let mut mesh = SkeletalMeshAsset::new(Some(skeleton.id.clone()));
    mesh.joints = vec![Joint {
        bone: "root".into(),
        inverse_bind: skeletal_assets::math::Mat4::IDENTITY.0,
    }];
    mesh.lods = vec![MeshLod {
        screen_size_threshold: 1.0,
        vertices: vec![corner(0.0, 0.0), corner(3.0, 0.0), corner(0.0, 3.0)],
        indices: vec![0, 1, 2],
        morphs: Default::default(),
        sections: vec![MeshSection {
            first_index: 0,
            index_count: 3,
            material_slot: 0,
        }],
    }];
    let path = write("meshes/person.skmesh", &mesh.encode(), 100);
    index.refresh_path(&path).unwrap();
    let id = mesh.id.to_ref();
    index
        .record_typed_asset_id(SkeletalMeshAssetKind::KIND, id.as_str(), &path)
        .unwrap();
    let path = write("person.skeleton", skeleton.to_text().as_bytes(), 100);
    index.refresh_path(&path).unwrap();
    let id = skeleton.id.to_ref();
    index
        .record_typed_asset_id(SkeletonAssetKind::KIND, id.as_str(), &path)
        .unwrap();

    let mut person = SkeletalMeshComponent::default();
    person.mesh = Some(mesh.id.to_ref());
    let head = || {
        head(
            "SkeletalMeshComponent",
            serde_json::to_value(&person).unwrap(),
        )
    };
    let reach = |head: &Value| head["reach"]["SkeletalMeshComponent"].as_f64();
    let before = head();
    let files = before["assets"]["SkeletalMeshComponent"].as_object();
    let files: Vec<_> = files.expect("its files are named").keys().collect();
    assert_eq!(files, ["meshes/person.skmesh", "person.skeleton"]);

    skeleton.bones = bones(2.0);
    write("person.skeleton", skeleton.to_text().as_bytes(), 50);
    let (before, after) = (reach(&before).unwrap(), reach(&head()).unwrap());
    assert!(
        (after / before - 2.0).abs() < 1e-3,
        "{before}, then {after}"
    );
    person
}

/// Also when play moved it, and at once: no file is read for that.
fn a_skinned_mesh_comes_and_goes(root: &std::path::Path, person: &SkeletalMeshComponent) {
    let component = json!({"class_name": "SkeletalMeshComponent", "data": person});
    let level = json!({
        "version": "2.3", "metadata": {},
        "objects": [{
            "id": "person", "name": "person", "object_type": "Empty",
            "transform": {"position": [0, 0, 0], "rotation": [0, 0, 0], "scale": [1, 1, 1]},
            "visible": true, "locked": false, "props": {},
        }],
        "components": {"person": [component]},
        "world_settings": {
            "level_streaming": true, "streaming_cell_size": 64.0, "streaming_load_range": 100.0
        },
    });
    let file = root.join("a.level");
    std::fs::write(&file, level.to_string()).unwrap();
    let mut level = RuntimeLevel::prepare(&file, &Default::default()).unwrap();
    let cells = level.split_for_streaming(&Default::default());
    let mut world = World::new();
    RuntimeLevel::apply_prepared(level, &mut world).unwrap();
    let mut streaming = LevelStreaming::new(cells.expect("it streams"));
    streaming.let_changed_leave();
    let mut go = |world: &mut World, x: f64| {
        assert!(streaming.step(world, &[[x, 0.0, 0.0]], Duration::MAX));
        world.entity_for("person")
    };
    for height in [1.0, 2.0] {
        let here = go(&mut world, 0.0).expect("near");
        let mut transform = world.get_mut::<Transform>(here).unwrap();
        transform.get_mut().position[1] = height;
        drop(transform);
        assert_eq!(go(&mut world, 5000.0), None, "far away");
        let back = go(&mut world, 0.0).expect("near again");
        let at = world.get::<Transform>(back).unwrap().load().position;
        assert_eq!(at[1], height);
    }
}
