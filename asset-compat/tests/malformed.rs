//! Damaged glTF and GLB files: loading one gives an error or a scene that holds
//! together, and never a crash.

use helio_asset_compat::{load_scene_bytes, ConvertedScene};
use serde_json::{json, Value};

/// Three positions and the indices 0, 1, 2.
const TRIANGLE: &str =
    "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAABAAIA";

/// A model of one triangle, which the cases below damage.
fn triangle() -> Value {
    json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] }],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
        ],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
            { "buffer": 0, "byteOffset": 36, "byteLength": 6 }
        ],
        "buffers": [{ "uri": TRIANGLE, "byteLength": 42 }]
    })
}

fn load(bytes: &[u8]) -> helio_asset_compat::Result<ConvertedScene> {
    load_scene_bytes(bytes, "gltf", None)
}

/// The triangle with the value at `pointer` replaced by `value`, which is added
/// when the object there lacks the key.
fn damaged(pointer: &str, value: Value) -> Vec<u8> {
    let mut model = triangle();
    let (parent, key) = pointer.rsplit_once('/').expect("a pointer");
    let parent = model.pointer_mut(parent).expect("the parent is there");
    match parent {
        Value::Array(list) => list[key.parse::<usize>().expect("a place")] = value,
        parent => parent[key] = value,
    }
    model.to_string().into_bytes()
}

#[test]
fn the_undamaged_triangle_loads() {
    let scene = load(triangle().to_string().as_bytes()).expect("it loads");
    assert_eq!(scene.meshes.len(), 1);
    assert_eq!(scene.meshes[0].indices, [0, 1, 2]);
}

#[test]
fn references_to_what_is_not_there_are_refused() {
    let cases = [
        ("/meshes/0/primitives/0/attributes/POSITION", json!(9)),
        ("/meshes/0/primitives/0/indices", json!(9)),
        ("/accessors/0/bufferView", json!(9)),
        ("/accessors/0/count", json!(4_000_000_000_u64)),
        ("/accessors/0/count", json!(u64::MAX)),
        ("/accessors/0/byteOffset", json!(u64::MAX)),
        ("/accessors/1/count", json!(100)),
        ("/bufferViews/0/buffer", json!(9)),
        ("/bufferViews/0/byteOffset", json!(1000)),
        ("/bufferViews/0/byteStride", json!(u64::MAX)),
        (
            "/buffers/0/uri",
            json!("data:application/octet-stream;base64,!!!"),
        ),
        ("/buffers/0/uri", json!("data:no-comma")),
        ("/buffers/0/uri", json!("../outside.bin")),
        ("/scenes/0/nodes/0", json!(9)),
        ("/nodes/0/children", json!([9])),
        ("/nodes/0/children", json!([0])),
        ("/meshes/0/primitives/0/mode", json!(1)),
        ("/extensionsRequired", json!(["EXT_unheard_of"])),
    ];
    for (pointer, value) in cases {
        assert!(
            load(&damaged(pointer, value.clone())).is_err(),
            "{pointer} = {value}"
        );
    }
}

/// An index past the vertices.
#[test]
fn an_index_past_the_vertices_is_refused() {
    // The last index is 9 of 3 vertices.
    let uri = TRIANGLE.replace("AAABAAIA", "AAABAAkA");
    assert!(load(&damaged("/buffers/0/uri", json!(uri))).is_err());
}

#[test]
fn references_that_can_be_left_out_do_not_crash() {
    for (pointer, value) in [
        ("/scene", json!(9)),
        ("/nodes/0/mesh", json!(9)),
        ("/nodes/0/camera", json!(9)),
        ("/nodes/0/skin", json!(9)),
        ("/textures", json!([{ "source": 9 }])),
        (
            "/materials",
            json!([{ "pbrMetallicRoughness": { "baseColorTexture": { "index": 9 } } }]),
        ),
        ("/meshes/0/primitives", json!([])),
    ] {
        let _ = load(&damaged(pointer, value));
    }
}

/// What a mesh draws is used to pick its slot, so it may not point past the
/// materials.
#[test]
fn a_material_that_is_not_there_is_no_material() {
    let scene = load(&damaged("/meshes/0/primitives/0/material", json!(9))).expect("it loads");
    assert!(scene.materials.is_empty());
    assert_eq!(scene.meshes[0].material_index, None);
}

#[test]
fn what_is_no_model_is_refused() {
    let whole = triangle().to_string();
    let glb = |version: u32, chunk: u32| {
        let mut bytes = b"glTF".to_vec();
        for word in [version, 20, chunk, 0x4E4F_534A] {
            bytes.extend(word.to_le_bytes());
        }
        bytes
    };
    let cases = [
        Vec::new(),
        b"not a model".to_vec(),
        whole.as_bytes()[..whole.len() / 2].to_vec(),
        "[".repeat(100_000).into_bytes(),
        vec![0xff; 64],
        b"glTF".to_vec(),
        glb(1, 0),
        glb(2, u32::MAX),
        glb(2, 0),
    ];
    for bytes in cases {
        let start = String::from_utf8_lossy(&bytes[..bytes.len().min(32)]).into_owned();
        assert!(load(&bytes).is_err(), "{} bytes: {start:?}", bytes.len());
    }
}
