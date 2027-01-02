//! A glTF as other exporters lay it out: interleaved vertex data with a byte
//! stride, normalized integer UVs, a sparse POSITION, nodes within nodes and
//! materials with their own factors.

#![expect(clippy::disallowed_methods)]
// The fixture spells a quarter turn as a glTF file would.
#![expect(clippy::approx_constant)]

use std::fs;

use glam::Vec3;
use helio_asset_compat::{load_scene_file_with_config, ConvertedScene, LoadConfig};
use serde_json::{json, Value};

/// Position, normal, tangent and UV of one vertex.
const STRIDE: usize = 12 + 12 + 16 + 4;
const QUAD: [[f32; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [2.0, 0.0, 0.0],
    [2.0, 1.0, 0.0],
    [0.0, 3.0, 0.0],
];
const UVS: [[u16; 2]; 4] = [[0, 0], [65535, 0], [65535, 32768], [0, 65535]];

/// The buffer, and the document but for how the buffer is named.
fn model() -> (Vec<u8>, Value) {
    let mut bin = Vec::new();
    for (position, uv) in QUAD.iter().zip(UVS) {
        let floats = position.iter().chain(&[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]);
        floats.for_each(|v| bin.extend(v.to_le_bytes()));
        uv.iter().for_each(|v| bin.extend(v.to_le_bytes()));
    }
    let quad_indices = bin.len();
    [0u16, 1, 2, 0, 2, 3]
        .iter()
        .for_each(|v| bin.extend(v.to_le_bytes()));
    // The sparse triangle: three base positions, then which one is replaced
    // (and two bytes of padding) and by what.
    let base = bin.len();
    [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        .iter()
        .for_each(|v| bin.extend(v.to_le_bytes()));
    let replaced = bin.len();
    [2u16, 0].iter().for_each(|v| bin.extend(v.to_le_bytes()));
    let values = bin.len();
    [0.0f32, 1.0, 0.0]
        .iter()
        .for_each(|v| bin.extend(v.to_le_bytes()));

    let interleaved = |offset: usize, kind: &str| {
        json!({"bufferView": 0, "byteOffset": offset, "componentType": 5126,
               "count": 4, "type": kind})
    };
    let mut position = interleaved(0, "VEC3");
    position["min"] = json!([0, 0, 0]);
    position["max"] = json!([2, 3, 0]);
    let material = |name: &str, color: [f32; 4], metallic: f32, roughness: f32| {
        json!({"name": name, "pbrMetallicRoughness": {
            "baseColorFactor": color, "metallicFactor": metallic,
            "roughnessFactor": roughness}})
    };
    let document = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {"translation": [10, 0, 0], "children": [1]},
            // A quarter turn about Y, twice the size.
            {"rotation": [0.0, 0.70710678, 0.0, 0.70710678], "scale": [2, 2, 2], "mesh": 0}
        ],
        "meshes": [{"primitives": [
            {"attributes": {"POSITION": 0, "NORMAL": 1, "TANGENT": 2, "TEXCOORD_0": 3},
             "indices": 4, "material": 0},
            {"attributes": {"POSITION": 5}, "material": 1}
        ]}],
        "materials": [
            material("Paint", [0.25, 0.5, 0.75, 1.0], 0.25, 0.75),
            material("Steel", [0.5, 0.5, 0.5, 1.0], 1.0, 0.25),
        ],
        "accessors": [
            position,
            interleaved(12, "VEC3"),
            interleaved(24, "VEC4"),
            {"bufferView": 0, "byteOffset": 40, "componentType": 5123, "normalized": true,
             "count": 4, "type": "VEC2"},
            {"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0, 0, 0], "max": [1, 1, 0],
             "sparse": {"count": 1,
                        "indices": {"bufferView": 3, "componentType": 5123},
                        "values": {"bufferView": 4}}}
        ],
        "bufferViews": [
            {"buffer": 0, "byteLength": 4 * STRIDE, "byteStride": STRIDE},
            {"buffer": 0, "byteOffset": quad_indices, "byteLength": 12},
            {"buffer": 0, "byteOffset": base, "byteLength": 36},
            {"buffer": 0, "byteOffset": replaced, "byteLength": 2},
            {"buffer": 0, "byteOffset": values, "byteLength": 12}
        ],
        "buffers": [{"byteLength": bin.len()}],
    });
    (bin, document)
}

fn glb() -> Vec<u8> {
    let (mut bin, document) = model();
    let mut json = document.to_string().into_bytes();
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let total = 12 + 8 + json.len() + 8 + bin.len();
    let mut out = b"glTF".to_vec();
    out.extend(2u32.to_le_bytes());
    out.extend((total as u32).to_le_bytes());
    out.extend((json.len() as u32).to_le_bytes());
    out.extend(b"JSON");
    out.extend(json);
    out.extend((bin.len() as u32).to_le_bytes());
    out.extend(b"BIN\0");
    out.extend(bin);
    out
}

fn load(extension: &str) -> ConvertedScene {
    let dir = std::env::temp_dir().join(format!(
        "helio_gltf_layouts_{extension}_{}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("model.{extension}"));
    if extension == "glb" {
        fs::write(&path, glb()).unwrap();
    } else {
        let (bin, mut document) = model();
        document["buffers"][0]["uri"] = json!("model.bin");
        fs::write(dir.join("model.bin"), bin).unwrap();
        fs::write(&path, document.to_string()).unwrap();
    }
    let scene = load_scene_file_with_config(
        &path,
        LoadConfig {
            merge_meshes: true,
            ..LoadConfig::default()
        },
    );
    let _ = fs::remove_dir_all(&dir);
    scene.expect("the model loads")
}

/// Where a point of the mesh is in the world: doubled, turned a quarter about Y
/// (X goes to -Z), then moved 10 along X.
fn placed([x, y, z]: [f32; 3]) -> Vec3 {
    Vec3::new(10.0 + 2.0 * z, 2.0 * y, -2.0 * x)
}

#[test]
fn an_interleaved_sparse_nested_model_imports_as_authored() {
    for extension in ["gltf", "glb"] {
        let scene = load(extension);
        let mesh = scene.sectioned_mesh.expect("a mesh");
        assert_eq!(mesh.sections.len(), 2);
        let section = |material: usize| {
            mesh.sections
                .iter()
                .find(|s| s.material_index == Some(material))
                .expect("a section")
        };
        let vertex_at = |material: usize, position: [f32; 3]| {
            let want = placed(position);
            section(material)
                .indices
                .iter()
                .map(|&i| mesh.vertices[i as usize])
                .find(|v| Vec3::from(v.position).distance(want) < 1e-4)
                .unwrap_or_else(|| panic!("{extension}: no vertex at {want}"))
        };

        for (position, uv) in QUAD.into_iter().zip(UVS) {
            let vertex = vertex_at(0, position);
            let uv = uv.map(|v| f32::from(v) / 65535.0);
            let got = vertex.tex_coords0;
            assert!(
                (got[0] - uv[0]).abs() < 1e-3 && (got[1] - uv[1]).abs() < 1e-3,
                "{extension}: uv {got:?}, not {uv:?}"
            );
            let normal = Vec3::from(vertex.unpacked_normal());
            assert!(normal.distance(Vec3::X) < 0.02, "{extension}: {normal}");
            let tangent = Vec3::from(vertex.unpacked_tangent());
            assert!(
                tangent.distance(Vec3::NEG_Z) < 0.02,
                "{extension}: {tangent}"
            );
            assert_eq!(vertex.bitangent_sign(), 1.0);
        }
        assert_eq!(section(0).indices.len(), 6);
        let corners: Vec<Vec3> = section(0).indices[..3]
            .iter()
            .map(|&i| Vec3::from(mesh.vertices[i as usize].position))
            .collect();
        let facing = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
        assert!(facing.normalize().distance(Vec3::X) < 1e-4, "{facing}");

        // The third position comes from the sparse values.
        assert_eq!(section(1).indices.len(), 3);
        for position in [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            vertex_at(1, position);
        }

        for (material, name, color, metallic, roughness) in [
            (0, "Paint", [0.25, 0.5, 0.75, 1.0], 0.25, 0.75),
            (1, "Steel", [0.5, 0.5, 0.5, 1.0], 1.0, 0.25),
        ] {
            let source = &scene.material_sources[material];
            assert_eq!(source.name, name);
            assert_eq!(source.factors.base_color, color);
            assert_eq!(source.factors.metallic, metallic);
            assert_eq!(source.factors.roughness, roughness);
        }
    }
}
