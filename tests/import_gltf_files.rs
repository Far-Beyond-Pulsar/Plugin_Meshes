//! A glTF with files beside it: names with spaces and accents, materials in
//! another order on a reimport, and what the import did without.

// The plugin as a game links it: its root, with every registration.

#![expect(clippy::disallowed_methods)]

use meshes_plugin as _;

use std::path::Path;

use asset_import::{Imported, OptionValues, Previous};
use meshes_component::mesh_cache;
use serde_json::{Value, json};

/// A model of a triangle for each of `materials`, whose buffer is named with a
/// space and an accent. A material's texture is `<name> gräin.png`.
fn write_model(dir: &Path, materials: &[&str]) {
    let corners = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let bytes: Vec<u8> = corners.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.join("my bôat.bin"), &bytes).unwrap();
    let each = |make: &dyn Fn(usize, &str) -> Value| -> Vec<Value> {
        let materials = materials.iter().enumerate();
        materials.map(|(index, name)| make(index, name)).collect()
    };
    let document = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": each(&|index, _| {
            json!({"attributes": {"POSITION": 0}, "material": index})
        })}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                       "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]}],
        "bufferViews": [{"buffer": 0, "byteLength": bytes.len()}],
        "buffers": [{"uri": "my%20b%C3%B4at.bin", "byteLength": bytes.len()}],
        "images": each(&|_, name| json!({"uri": format!("{name}%20gr%C3%A4in.png")})),
        "textures": each(&|index, _| json!({"source": index})),
        "materials": each(&|index, name| json!({
            "name": name,
            "pbrMetallicRoughness": {"baseColorTexture": {"index": index}},
        })),
    });
    std::fs::write(dir.join("boat.gltf"), document.to_string()).unwrap();
}

fn import(dir: &Path) -> Imported {
    let importer = asset_import::importer_for("gltf").unwrap();
    let previous = Previous {
        project_root: dir,
        outputs: &[],
    };
    let (source, asset) = (dir.join("boat.gltf"), dir.join("boat.mesh"));
    importer
        .import(&source, &asset, &OptionValues::new(), &previous)
        .unwrap()
}

#[test]
fn a_model_with_spaces_and_accents_imports_with_its_textures() {
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    write_model(dir, &["Wood"]);
    std::fs::write(dir.join("Wood gräin.png"), b"png").unwrap();
    let imported = import(dir);
    let image = &imported.surfaces[0].images[0];
    assert_eq!(image.path, dir.join("Wood gräin.png"));
    assert_eq!(imported.missing, Vec::<String>::new());
}

#[test]
fn an_import_says_which_textures_are_missing() {
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    write_model(dir, &["Wood", "Metal"]);
    std::fs::write(dir.join("Wood gräin.png"), b"png").unwrap();
    let imported = import(dir);
    assert_eq!(
        imported.missing,
        ["texture Metal gräin.png of material Metal"]
    );
}

#[test]
fn a_reimport_with_its_materials_in_another_order_keeps_them_on_their_parts() {
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    write_model(dir, &["Wood", "Metal"]);
    import(dir);
    let mesh = dir.join("boat.mesh");
    mesh_cache::set_default_materials(&mesh, &["wood.mat".to_owned(), "metal.mat".to_owned()])
        .unwrap();
    write_model(dir, &["Glass", "Metal", "Wood"]);
    import(dir);
    let (decoded, _) = mesh_cache::decode_asset(&std::fs::read(&mesh).unwrap()).unwrap();
    let slots: Vec<(&str, &str)> = decoded
        .material_slots
        .iter()
        .map(|slot| (slot.name.as_str(), slot.material_asset.as_str()))
        .collect();
    assert_eq!(
        slots,
        [("Glass", ""), ("Metal", "metal.mat"), ("Wood", "wood.mat")]
    );
}
