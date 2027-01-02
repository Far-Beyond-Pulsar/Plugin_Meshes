//! What a glTF's material extensions say of glass and of how strongly a surface
//! glows reaches the material rows, whichever way the file is loaded.

#![expect(clippy::disallowed_methods)]

use std::fs;

const PANES: &str = r#"{
  "asset": { "version": "2.0" },
  "extensionsUsed": ["KHR_materials_transmission", "KHR_materials_volume", "KHR_materials_emissive_strength"],
  "scene": 0,
  "scenes": [{ "nodes": [0] }],
  "nodes": [{ "mesh": 0 }],
  "meshes": [{ "primitives": [
    { "attributes": { "POSITION": 0 }, "material": 0 },
    { "attributes": { "POSITION": 0 }, "material": 1 }
  ] }],
  "materials": [
    { "name": "wood", "emissiveFactor": [1.0, 0.5, 0.0],
      "extensions": { "KHR_materials_emissive_strength": { "emissiveStrength": 8.0 } } },
    { "name": "glass", "extensions": {
      "KHR_materials_transmission": { "transmissionFactor": 0.9 },
      "KHR_materials_volume": { "thicknessFactor": 0.5, "attenuationDistance": 2.0, "attenuationColor": [0.5, 1.0, 1.0] }
    } }
  ],
  "buffers": [{ "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA", "byteLength": 36 }],
  "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
  "accessors": [{
    "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
    "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
  }]
}"#;

fn glass_of(material: &helio_asset_compat::ConvertedMaterial) -> Option<helio_mats::MaterialGlass> {
    helio_mats::MaterialRow::from(material.gpu).glass()
}

fn check(scene: helio_asset_compat::ConvertedScene) {
    let [wood, glass] = &scene.materials[..] else {
        panic!("two materials, not {}", scene.materials.len());
    };
    assert!(glass_of(wood).is_none(), "wood is opaque");
    assert_eq!(wood.gpu.emissive[..3], [8.0, 4.0, 0.0]);
    // Drawn over what is behind it; the wood is not.
    let drawn_over = helio_mats::FLAG_ALPHA_BLEND | helio_mats::FLAG_TRANSPARENT_ONLY;
    assert_eq!(glass.gpu.flags & drawn_over, drawn_over);
    assert_eq!(wood.gpu.flags & drawn_over, 0);
    let glass = glass_of(glass).expect("the pane is glass");
    assert_eq!((glass.weight, glass.ior), (0.9, 1.5));
    assert!((glass.thickness - 0.5).abs() < 1e-3);
    // Half the red light is left after two metres; the rows hold half floats.
    assert!((glass.absorption[0] - 0.5f32.ln().abs() / 2.0).abs() < 1e-3);
    assert_eq!(glass.absorption[1..], [0.0, 0.0]);
}

#[test]
fn a_gltf_s_glass_is_glass_in_the_rows() {
    check(helio_asset_compat::load_scene_bytes(PANES.as_bytes(), "gltf", None).unwrap());

    let dir = std::env::temp_dir().join(format!("helio_asset_compat_glass_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("panes.gltf"), PANES).unwrap();
    check(helio_asset_compat::load_scene_file(dir.join("panes.gltf")).unwrap());

    // The same as a `.glb`: a header, the document's chunk, padded to four bytes.
    let mut json = PANES.as_bytes().to_vec();
    json.resize(json.len().next_multiple_of(4), b' ');
    let mut glb = b"glTF".to_vec();
    for word in [2, json.len() as u32 + 20, json.len() as u32] {
        glb.extend(word.to_le_bytes());
    }
    glb.extend(b"JSON");
    glb.extend(json);
    fs::write(dir.join("panes.glb"), glb).unwrap();
    check(helio_asset_compat::load_scene_file(dir.join("panes.glb")).unwrap());

    let _ = fs::remove_dir_all(&dir);
}
