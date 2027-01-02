//! Damaged model files are refused, or read as far as they make sense: none
//! ends the process, panics or hangs the loader.

#![expect(clippy::disallowed_methods)]

use std::fs;
use std::path::PathBuf;

use helio_asset_compat::{load_scene_file_with_config, LoadConfig};

const OBJ: &str = "mtllib missing.mtl\no tri\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\nusemtl m\nf 1/1/1 2/1/1 3/1/1\n";

const USDA: &str = r#"#usda 1.0
(
    upAxis = "Y"
)
def Xform "World" {
    double3 xformOp:translate = (1, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    def Mesh "Tri" {
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
    }
    def "Again" (references = </World/Tri>) {}
}
"#;

const FBX: &str = r#"; FBX 7.4.0 project file
Objects:  {
    Geometry: 1, "Geometry::Tri", "Mesh" {
        Vertices: *9 { a: 0,0,0,1,0,0,0,1,0 }
        PolygonVertexIndex: *3 { a: 0,1,-3 }
    }
    Model: 2, "Model::Tri", "Mesh" {
    }
}
Connections:  {
    C: "OO",2,0
    C: "OO",1,2
}
"#;

const GLTF: &str = r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],
"bufferViews":[{"buffer":0,"byteLength":36}],
"buffers":[{"byteLength":36,"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA"}]}"#;

fn glb() -> Vec<u8> {
    // A .glb holds its buffer in the binary chunk, not in a data URI.
    let uri = GLTF.find(",\"uri\"").expect("the data URI");
    let end = GLTF[uri..].find('}').expect("the buffer's end") + uri;
    let mut json = format!("{}{}", &GLTF[..uri], &GLTF[end..]).into_bytes();
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    let bin: Vec<u8> = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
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

/// The engine's own cube: a binary FBX as Blender writes it. `None` outside an
/// engine checkout.
fn binary_fbx() -> Option<Vec<u8>> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../assets/meshes/primitives/SM_Cube.fbx");
    fs::read(path).ok()
}

/// The file cut short at many places, with bytes overwritten, and noise.
fn damaged(whole: &[u8]) -> Vec<Vec<u8>> {
    let mut cases = vec![Vec::new(), vec![0; 64], vec![0xff; 64]];
    let step = (whole.len() / 40).max(1);
    for at in (0..whole.len()).step_by(step) {
        cases.push(whole[..at].to_vec());
        for fill in [0x00, 0xff, b'{', b'9'] {
            let mut bytes = whole.to_vec();
            let end = (at + 4).min(bytes.len());
            bytes[at..end].fill(fill);
            cases.push(bytes);
        }
    }
    cases
}

/// `name` keeps the tests, which run beside each other, in folders of their own.
fn survives(name: &str, extension: &str, whole: &[u8]) {
    let dir = std::env::temp_dir().join(format!("helio_malformed_{name}_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("damaged.{extension}"));
    fs::write(&path, whole).unwrap();
    let config = LoadConfig {
        merge_meshes: true,
        ..LoadConfig::default()
    };
    load_scene_file_with_config(&path, config.clone())
        .unwrap_or_else(|e| panic!("the sound .{extension} does not load: {e}"));
    for (case, bytes) in damaged(whole).iter().enumerate() {
        fs::write(&path, bytes).unwrap();
        // A crash ends the test here; this names the file that did it.
        eprintln!("{name} case {case}");
        let _ = load_scene_file_with_config(&path, config.clone());
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn damaged_obj() {
    survives("obj", "obj", OBJ.as_bytes());
}

#[test]
fn damaged_usda() {
    survives("usda", "usda", USDA.as_bytes());
}

#[test]
fn damaged_text_fbx() {
    survives("text_fbx", "fbx", FBX.as_bytes());
}

#[test]
fn damaged_binary_fbx() {
    let Some(cube) = binary_fbx() else {
        eprintln!("skipping: not in an engine checkout");
        return;
    };
    survives("binary_fbx", "fbx", &cube);
}

#[test]
fn damaged_gltf_and_glb() {
    survives("gltf", "gltf", GLTF.as_bytes());
    survives("glb", "glb", &glb());
}

/// An index that is no index breaks the parser's arithmetic, which panics in a
/// debug build. The loader of bytes refuses it like the loader of files does.
#[test]
fn bytes_that_break_the_parser_are_an_error() {
    let bad = FBX.replace(
        "PolygonVertexIndex: *3 { a: 0,1,-3 }",
        "PolygonVertexIndex: *3 { a: 0,1,-3 }\n        LayerElementNormal: 0 {\n            MappingInformationType: \"ByPolygonVertex\"\n            ReferenceInformationType: \"IndexToDirect\"\n            Normals: *3 { a: 0,0,1 }\n            NormalsIndex: *3 { a: -1,-1,-1 }\n        }",
    );
    let loaded = helio_asset_compat::load_scene_bytes(bad.as_bytes(), "fbx", None);
    assert!(loaded.is_err() || !cfg!(debug_assertions));
}
