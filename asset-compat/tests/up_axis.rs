//! A source's up axis, loaded with and without import options.

#![expect(clippy::disallowed_methods)]

use std::fs;

use helio_asset_compat::{
    load_scene_file_with_config, load_scene_file_with_values, ConvertedScene, LoadConfig,
    OptionValue, OptionValues,
};

/// A triangle standing on the X axis, reaching one unit along +Z.
fn stage(declaration: &str) -> String {
    format!(
        r#"#usda 1.0
{declaration}
def Mesh "Blade" {{
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 0, 1)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
}}
"#
    )
}

/// Where the tip `(0, 0, 1)` ends up: the highest Y and the highest Z.
fn tip(scene: ConvertedScene) -> (f32, f32) {
    let mesh = scene.sectioned_mesh.expect("a sectioned mesh");
    let (y, z) = mesh.vertices.iter().fold((0.0f32, 0.0f32), |(y, z), v| {
        (y.max(v.position[1]), z.max(v.position[2]))
    });
    // A quarter turn in f32 leaves a residue of about 1e-7.
    let round = |value: f32| (value * 1e4).round() / 1e4;
    (round(y), round(z))
}

/// Load `text` directly (no options), or through import options.
fn load(name: &str, text: &str, values: Option<&OptionValues>) -> (f32, f32) {
    let dir = std::env::temp_dir().join(format!("helio_up_axis_{name}_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("blade.usda");
    fs::write(&path, text).unwrap();
    let scene = match values {
        Some(values) => load_scene_file_with_values(&path, values),
        None => load_scene_file_with_config(
            &path,
            LoadConfig {
                merge_meshes: true,
                ..LoadConfig::default()
            },
        ),
    };
    let _ = fs::remove_dir_all(&dir);
    tip(scene.expect("the stage loads"))
}

fn choosing(axis: Option<OptionValue>) -> OptionValues {
    let mut values = OptionValues::new();
    values.set("merge_meshes", OptionValue::Bool(true));
    if let Some(axis) = axis {
        values.set("up_axis", axis);
    }
    values
}

const Z_UP: &str = "(\n    upAxis = \"Z\"\n)";
const Y_UP: &str = "(\n    upAxis = \"Y\"\n)";
const TURNED: (f32, f32) = (1.0, 0.0);
const AS_AUTHORED: (f32, f32) = (0.0, 1.0);

#[test]
fn a_direct_load_follows_the_declared_axis() {
    assert_eq!(load("direct_z", &stage(Z_UP), None), TURNED);
    assert_eq!(load("direct_y", &stage(Y_UP), None), AS_AUTHORED);
    assert_eq!(load("direct_none", &stage(""), None), AS_AUTHORED);
}

#[test]
fn a_chosen_axis_overrides_the_declared_one() {
    let choice = |name: &str| Some(OptionValue::Choice(name.into()));
    for (name, declaration, axis, want) in [
        ("auto_z", Z_UP, choice("Auto"), TURNED),
        ("auto_index", Z_UP, Some(OptionValue::Int(2)), TURNED),
        ("unset_z", Z_UP, None, TURNED),
        ("y_over_z", Z_UP, choice("Y"), AS_AUTHORED),
        ("z_over_y", Y_UP, choice("Z"), TURNED),
        ("z_undeclared", "", Some(OptionValue::Int(1)), TURNED),
    ] {
        let values = choosing(axis);
        assert_eq!(
            load(name, &stage(declaration), Some(&values)),
            want,
            "{name}"
        );
    }
}
