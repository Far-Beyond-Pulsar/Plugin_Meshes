//! A glTF material's `doubleSided` reaches the imported mesh's slot, where a
//! graph material that says nothing inherits it, and a re-import repairs a
//! mesh written without it while keeping what was assigned to its slots.

// The plugin as a game links it: its root, with every registration.

#![expect(clippy::disallowed_methods)]

use meshes_plugin as _;

// The meshes' model importer registers itself with the import service.
use meshes_component as _;

use std::path::Path;
use std::sync::Arc;

use asset_import::{ImportMode, OptionValues, submit_import_with_companions, submit_reimport};
use editor_task_queue::{TaskId, TaskStatus};
use meshes_component::mesh_cache::{MeshAssetUpload, decode_asset, encode_asset};
use parking_lot::Mutex;

fn wait(id: TaskId) -> TaskStatus {
    for _ in 0..600 {
        if let Some(snapshot) = editor_task_queue::global()
            .snapshots()
            .into_iter()
            .find(|snapshot| snapshot.id == id)
            && !matches!(snapshot.status, TaskStatus::Queued | TaskStatus::Running)
        {
            return snapshot.status;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    panic!("task did not finish");
}

/// One triangle of a two-sided material, its buffer beside it.
fn write_leaf(root: &Path) -> std::path::PathBuf {
    let mut buffer = Vec::new();
    for value in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
        buffer.extend_from_slice(&value.to_le_bytes());
    }
    // Its indices, padded to four bytes.
    for index in [0u16, 1, 2, 0] {
        buffer.extend_from_slice(&index.to_le_bytes());
    }
    std::fs::write(root.join("leaf.bin"), &buffer).unwrap();
    let source = root.join("leaf.gltf");
    std::fs::write(
        &source,
        r#"{
  "asset": {"version": "2.0"},
  "scene": 0,
  "scenes": [{"nodes": [0]}],
  "nodes": [{"mesh": 0, "name": "Leaf"}],
  "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
  "materials": [{"name": "Leaves", "doubleSided": true}],
  "buffers": [{"byteLength": 44, "uri": "leaf.bin"}],
  "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36},
                  {"buffer": 0, "byteOffset": 36, "byteLength": 6}],
  "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                 "min": [0, 0, 0], "max": [1, 1, 0]},
                {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}]
}"#,
    )
    .unwrap();
    source
}

fn read(mesh: &Path) -> (MeshAssetUpload, u128) {
    decode_asset(&std::fs::read(mesh).unwrap()).expect("a .mesh")
}

#[test]
fn a_reimport_restores_the_sources_sidedness_and_keeps_the_assigned_material() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let source = write_leaf(root);
    let ids = submit_import_with_companions(
        root.to_path_buf(),
        vec![source],
        ImportMode::Link,
        Arc::new(Mutex::new(OptionValues::new())),
        Vec::new(),
    );
    assert_eq!(wait(ids[0]), TaskStatus::Succeeded);

    let mesh = root.join("leaf.mesh");
    let (mut asset, id) = read(&mesh);
    assert!(asset.material_slots[0].surface.double_sided);

    // As a mesh imported before slots kept sidedness reads, with a material
    // the user assigned.
    asset.material_slots[0].surface.double_sided = false;
    asset.material_slots[0].material_asset = "materials/Mine.material".into();
    std::fs::write(&mesh, encode_asset(&asset, id)).unwrap();

    let id = submit_reimport(root.to_path_buf(), "leaf.gltf").expect("linked");
    assert_eq!(wait(id), TaskStatus::Succeeded);
    let (asset, _) = read(&mesh);
    assert!(asset.material_slots[0].surface.double_sided);
    assert_eq!(
        asset.material_slots[0].material_asset,
        "materials/Mine.material"
    );
}
