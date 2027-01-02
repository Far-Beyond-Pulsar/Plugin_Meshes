//! One lopsided model authored in centimetres in each format comes in with the
//! same size, the same way round and facing the same way.

#![expect(clippy::disallowed_methods)]

use std::fs;

use glam::Vec3;
use helio_asset_compat::{load_scene_file_with_values, OptionValue, OptionValues};

/// Two triangles: one 200 by 100 facing +Z, one 50 by 100 facing -X. Swapping
/// or mirroring any axis moves a corner.
const CORNERS: [[f32; 3]; 6] = [
    [0.0, 0.0, 0.0],
    [200.0, 0.0, 0.0],
    [0.0, 100.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 50.0],
    [0.0, 100.0, 0.0],
];
const NORMALS: [[f32; 3]; 2] = [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]];

fn list(values: impl IntoIterator<Item = f32>) -> String {
    let values: Vec<String> = values.into_iter().map(|v| v.to_string()).collect();
    values.join(",")
}

fn corner_normals() -> impl Iterator<Item = [f32; 3]> {
    (0..6).map(|corner| NORMALS[corner / 3])
}

fn obj() -> String {
    let mut text = String::new();
    for [x, y, z] in CORNERS {
        text += &format!("v {x} {y} {z}\n");
    }
    for [x, y, z] in NORMALS {
        text += &format!("vn {x} {y} {z}\n");
    }
    text + "f 1//1 2//1 3//1\nf 4//2 5//2 6//2\n"
}

fn usda() -> String {
    let tuples = |values: &mut dyn Iterator<Item = [f32; 3]>| {
        let values: Vec<String> = values.map(|v| format!("({})", list(v))).collect();
        values.join(", ")
    };
    format!(
        r#"#usda 1.0
(
    metersPerUnit = 0.01
    upAxis = "Y"
)
def Mesh "Shape" {{
    point3f[] points = [{}]
    normal3f[] normals = [{}] (interpolation = "vertex")
    int[] faceVertexCounts = [3, 3]
    int[] faceVertexIndices = [0, 1, 2, 3, 4, 5]
}}
"#,
        tuples(&mut CORNERS.into_iter()),
        tuples(&mut corner_normals()),
    )
}

fn fbx() -> String {
    format!(
        r#"; FBX 7.4.0 project file
Objects:  {{
    Geometry: 1, "Geometry::Shape", "Mesh" {{
        Vertices: *18 {{ a: {} }}
        PolygonVertexIndex: *6 {{ a: 0,1,-3,3,4,-6 }}
        LayerElementNormal: 0 {{
            MappingInformationType: "ByPolygonVertex"
            ReferenceInformationType: "Direct"
            Normals: *18 {{ a: {} }}
        }}
    }}
    Model: 2, "Model::Shape", "Mesh" {{
    }}
}}
Connections:  {{
    C: "OO",2,0
    C: "OO",1,2
}}
"#,
        list(CORNERS.into_iter().flatten()),
        list(corner_normals().flatten()),
    )
}

fn gltf() -> String {
    let mut bytes = Vec::new();
    for value in CORNERS
        .into_iter()
        .flatten()
        .chain(corner_normals().flatten())
    {
        bytes.extend(value.to_le_bytes());
    }
    fs::write(dir().join("shape.bin"), bytes).unwrap();
    r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1}}]}],
"accessors":[
 {"bufferView":0,"componentType":5126,"count":6,"type":"VEC3","min":[0,0,0],"max":[200,100,50]},
 {"bufferView":1,"componentType":5126,"count":6,"type":"VEC3"}],
"bufferViews":[{"buffer":0,"byteLength":72},{"buffer":0,"byteOffset":72,"byteLength":72}],
"buffers":[{"byteLength":144,"uri":"shape.bin"}]}"#
        .to_owned()
}

fn dir() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("helio_orientation_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn a_centimetre_model_has_one_size_and_facing_in_every_format() {
    for (name, text, scale_key) in [
        ("shape.obj", obj(), Some("import_scale")),
        ("shape.gltf", gltf(), Some("import_scale")),
        ("shape.fbx", fbx(), Some("unit_scale")),
        // The stage states centimetres, so it needs no scale.
        ("shape.usda", usda(), None),
    ] {
        let path = dir().join(name);
        fs::write(&path, text).unwrap();
        let mut values = OptionValues::new();
        values.set("merge_meshes", OptionValue::Bool(true));
        values.set("file_units", OptionValue::Choice("file".into()));
        if let Some(scale_key) = scale_key {
            values.set(scale_key, OptionValue::Float(0.01));
        }
        let scene =
            load_scene_file_with_values(&path, &values).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mesh = scene.sectioned_mesh.expect("a mesh");
        let indices: Vec<u32> = mesh
            .sections
            .iter()
            .flat_map(|section| section.indices.iter().copied())
            .collect();
        assert_eq!(indices.len(), 6, "{name}");
        let mut found = [false; 2];
        for triangle in indices.chunks(3) {
            let corner = |k: usize| mesh.vertices[triangle[k] as usize];
            let [a, b, c] = [0, 1, 2].map(|k| Vec3::from(corner(k).position));
            let facing = (b - a).cross(c - a).normalize();
            let which = usize::from(facing.distance(Vec3::from(NORMALS[1])) < 1e-4);
            let normal = Vec3::from(NORMALS[which]);
            assert!(facing.distance(normal) < 1e-4, "{name}: faces {facing}");
            found[which] = true;
            for point in [a, b, c] {
                assert!(
                    CORNERS[which * 3..which * 3 + 3]
                        .iter()
                        .any(|want| point.distance(Vec3::from(*want) * 0.01) < 1e-5),
                    "{name}: a corner at {point}"
                );
            }
            for k in 0..3 {
                let stored = Vec3::from(corner(k).unpacked_normal());
                assert!(stored.distance(normal) < 0.02, "{name}: normal {stored}");
            }
        }
        assert_eq!(found, [true, true], "{name}");
    }
    let _ = fs::remove_dir_all(dir());
}

/// The widest x of the file's mesh, imported with `units` and the Scale 2.
fn width(name: &str, text: &str, units: Option<&str>) -> f32 {
    // Its own folder: the test above removes the shared one.
    let folder = dir().with_extension("units");
    fs::create_dir_all(&folder).unwrap();
    let path = folder.join(name);
    fs::write(&path, text).unwrap();
    let mut values = OptionValues::new();
    values.set("merge_meshes", OptionValue::Bool(true));
    values.set("import_scale", OptionValue::Float(2.0));
    if let Some(units) = units {
        values.set("file_units", OptionValue::Choice(units.into()));
    }
    let scene = load_scene_file_with_values(&path, &values).unwrap();
    let mesh = scene.sectioned_mesh.expect("a mesh");
    mesh.vertices
        .iter()
        .map(|vertex| vertex.position[0])
        .fold(f32::MIN, f32::max)
}

#[test]
fn the_files_unit_applies_only_when_asked_and_under_the_scale() {
    // 2.54 centimetres a unit, which is an inch.
    let inches = fbx().replacen(
        "Objects:",
        "GlobalSettings:  {\n    Properties70:  {\n        \
         P: \"UnitScaleFactor\", \"double\", \"Number\", \"\",2.54\n    }\n}\nObjects:",
        1,
    );
    for (name, text, unit) in [("units.fbx", inches, 0.0254), ("units.usda", usda(), 0.01)] {
        let kept = width(name, &text, None);
        assert_eq!(width(name, &text, Some("ignore")), kept, "{name}");
        let applied = width(name, &text, Some("file"));
        assert!((applied - kept * unit).abs() < 1e-5, "{name}: {applied}");
    }
    fs::remove_dir_all(dir().with_extension("units")).ok();
}
