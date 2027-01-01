//! The model import options: what the import window offers for each format,
//! and the ones the importer itself reads ([`Settings`]). The others are read
//! where the file is converted (`helio_asset_compat::LoadConfig`).

use asset_import::OptionValues;
use asset_import::options::{Choice, FieldKind, ImportField};
use serde_json::Value;

/// One mesh asset for the whole source instead of one per source mesh.
pub const COMBINE_MESHES: &str = "combine_meshes";
/// What the file's specular-colour texture holds.
pub const SPECULAR_TEXTURE: &str = "specular_texture";
/// Which way the green channel of the source's normal maps points.
pub const NORMAL_GREEN: &str = "normal_map_convention";
/// What emissive textures are multiplied by.
pub const EMISSIVE_STRENGTH: &str = "emissive_strength";
/// Whether a USD source's repeated meshes are written once, with a list of
/// their placements. The model conversion reads it
/// (`helio_asset_compat::LoadConfig`).
pub use helio_asset_compat::KEEP_INSTANCES;
/// The option key for [`Settings::plant`].
pub const PLANT: &str = "plant";

const SPECULAR_CHOICES: [&str; 2] = ["ignore", "occlusion_roughness_metallic"];
const NORMAL_CHOICES: [&str; 2] = ["opengl", "directx"];

/// Whether badly stretched faces get new UVs. The model conversion reads it
/// (`helio_asset_compat::LoadConfig`).
pub use helio_asset_compat::REPAIR_STRETCHED_UVS;
/// What the source's vertex colours are for. The model conversion reads it.
pub use helio_asset_compat::VERTEX_COLORS;
const VERTEX_COLOR_CHOICES: [&str; 3] = [
    "automatic",
    helio_asset_compat::VertexColors::TINT,
    helio_asset_compat::VertexColors::KEEP,
];

/// Whether a source without a skin whose animations move its nodes becomes a
/// rigged model. The model conversion reads it.
pub use helio_asset_compat::RIG_NODE_ANIMATIONS;

/// The source's up axis and whether its animations are kept. The model
/// conversion reads both.
const UP_AXIS: &str = "up_axis";
const IMPORT_ANIMATIONS: &str = "import_animations";

/// Whether the unit an FBX or USD file states applies.
use helio_asset_compat::{FILE_UNITS, FILE_UNITS_ON};
/// The [`FILE_UNITS`] of an import not made yet, which
/// [`settled_units`] turns into one of the other two.
pub const FILE_UNITS_AUTO: &str = "auto";

/// The [`FILE_UNITS`] of `options`.
pub fn units_of(options: &asset_import::OptionValues) -> Option<String> {
    let values = crate::mesh_cache::option_values_from_hashmap(options);
    values
        .get(FILE_UNITS)
        .and_then(|units| units.as_str())
        .map(str::to_string)
}

/// What `auto` stands for: a new import takes the file's unit, and one made
/// before does as it did, so that re-importing never changes a size.
/// `earlier` is the [`FILE_UNITS`] of the import before, if there was one.
pub fn settled_units(earlier: Option<Option<&str>>) -> &'static str {
    match earlier {
        None | Some(Some(FILE_UNITS_ON)) => FILE_UNITS_ON,
        Some(_) => "ignore",
    }
}

/// Turns the textures upside down.
const FLIP_TEXTURES: &str = "flip_uv_v";

/// The key a format's scale is stored under, which is the loaders' own.
fn scale_key(ext: &str) -> Option<&'static str> {
    match ext {
        "fbx" => Some("unit_scale"),
        "gltf" | "glb" | "obj" | "usd" | "usda" | "usdc" | "usdz" => Some("import_scale"),
        _ => None,
    }
}

/// The options offered for sources with the lower-case extension `ext`. Only
/// what an import acts on belongs here.
pub fn fields(ext: &str) -> Vec<ImportField> {
    // Recorded motion has no mesh and no texture, which is all these are about.
    if ext == "bvh" {
        return Vec::new();
    }
    let mut fields = Vec::new();
    let mut add = |group: &str, key: &str, label: &str, doc: &str, (kind, default)| {
        fields.push(ImportField {
            key: key.into(),
            label: label.into(),
            doc: doc.into(),
            group: group.into(),
            kind,
            default,
        });
    };

    if let Some(key) = scale_key(ext) {
        add(
            "Size",
            key,
            "Scale",
            "Multiplies the size, after the unit under File units. For a glTF or OBJ made in \
             centimetres, use 0.01.",
            number_from(1.0, (0.0001, 10000.0), 0.01),
        );
    }
    if ext == "fbx" || ext.starts_with("usd") {
        add(
            "Size",
            FILE_UNITS,
            "File units",
            "Whether the unit the file states applies. Automatic applies it to a new import and \
             leaves one made before as it was.",
            one_of(
                &[FILE_UNITS_AUTO, FILE_UNITS_ON, "ignore"],
                &["Automatic", "As the file says", "Ignore"],
            ),
        );
    }

    // A USD file can declare its axis, which `Auto` follows.
    let (axes, names): (&[&str], &[&str]) = if ext.starts_with("usd") {
        (
            &["Auto", "Y", "Z"],
            &["As the file says", "Y is up", "Z is up"],
        )
    } else {
        (&["Y", "Z"], &["Y is up", "Z is up"])
    };
    add(
        "Size",
        UP_AXIS,
        "Up axis",
        "Which way is up in the file. A model that comes in lying down is Z up.",
        one_of(axes, names),
    );

    let group = "Meshes";
    add(
        group,
        COMBINE_MESHES,
        "Combine meshes",
        "Makes one mesh asset of the whole file, with a slot for each material. Otherwise each \
         mesh in the file becomes its own asset.",
        off(),
    );
    if ext.starts_with("usd") {
        add(
            group,
            KEEP_INSTANCES,
            "Keep instances",
            "Writes a repeated mesh once, with a .meshinstances file of where it goes, instead of \
             a copy for each. An Instanced Mesh component draws them. Has no effect with Combine \
             meshes.",
            off(),
        );
        add(
            group,
            PLANT,
            "Plant",
            "Makes one mesh of the whole file and, beside it, the plant source (.plantsrc) of its \
             repeated meshes, which is cooked into its Clade. Keeps the instances whatever \"Keep \
             instances\" and \"Combine meshes\" say.",
            off(),
        );
    }

    let group = "Materials and textures";
    add(
        group,
        NORMAL_GREEN,
        "Normal maps",
        "Which way green points in them. If dents look like bumps, choose the other one.",
        one_of(
            &NORMAL_CHOICES,
            &["Green is up (OpenGL)", "Green is down (DirectX)"],
        ),
    );
    add(
        group,
        SPECULAR_TEXTURE,
        "Specular texture",
        "What the file's specular colour image holds. Some exporters store occlusion in red, \
         roughness in green and metalness in blue.",
        one_of(
            &SPECULAR_CHOICES,
            &["Not used", "Occlusion, roughness, metalness"],
        ),
    );
    add(
        group,
        VERTEX_COLORS,
        "Vertex colours",
        "Colours painted on the model's points. Automatic uses them as colour where the file means \
         that. The mesh keeps them either way, for the Vertex Color node of a material graph.",
        one_of(
            &VERTEX_COLOR_CHOICES,
            &["Automatic", "Tint the material", "Only for material graphs"],
        ),
    );
    add(
        group,
        EMISSIVE_STRENGTH,
        "Glow strength",
        "Multiplies glowing textures. Raise it for lamps and screens that should light a room.",
        number_from(1.0, (0.0, 1000.0), 0.5),
    );
    add(
        group,
        FLIP_TEXTURES,
        "Flip textures vertically",
        "For textures that appear upside down.",
        off(),
    );
    add(
        group,
        REPAIR_STRETCHED_UVS,
        "Repair stretched textures",
        "Gives badly stretched faces new texture coordinates, so that their textures do not \
         smear. Can leave seams, or misplace a texture that should appear once.",
        off(),
    );
    // An OBJ file holds no animation.
    if ext != "obj" {
        add(
            "Animation",
            IMPORT_ANIMATIONS,
            "Import animations",
            "Off leaves every animation of the file out.",
            (FieldKind::Bool, true.into()),
        );
    }
    add(
        "Animation",
        RIG_NODE_ANIMATIONS,
        "Node animations",
        "Keeps the animations of a model without a skin, such as a door: it becomes a skeletal \
         mesh with an animation for each clip. Models with a skin always keep theirs.",
        off(),
    );
    fields
}

fn off() -> (FieldKind, Value) {
    (FieldKind::Bool, false.into())
}

fn number_from(default: f64, (min, max): (f64, f64), step: f64) -> (FieldKind, Value) {
    let kind = FieldKind::Float {
        min: Some(min),
        max: Some(max),
        step: Some(step),
    };
    (kind, default.into())
}

/// One of `values`, the first by default, shown as `labels`.
fn one_of(values: &[&str], labels: &[&str]) -> (FieldKind, Value) {
    let choices = values.iter().zip(labels).map(|(value, label)| Choice {
        value: (*value).into(),
        label: (*label).into(),
    });
    (FieldKind::Choice(choices.collect()), values[0].into())
}

/// The engine options of an import.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub combine_meshes: bool,
    pub specular_is_orm: bool,
    pub normals_green_down: bool,
    pub emissive_strength: f32,
    pub keep_instances: bool,
    /// Whether a USD source is a plant: its mesh is written whole, with the
    /// instanced plant source beside it ([`super::plant`]).
    pub plant: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            combine_meshes: false,
            specular_is_orm: false,
            normals_green_down: false,
            emissive_strength: 1.0,
            keep_instances: false,
            plant: false,
        }
    }
}

impl Settings {
    pub fn read(options: &OptionValues) -> Self {
        Self {
            combine_meshes: options
                .get(COMBINE_MESHES)
                .and_then(|value| value.downcast_ref::<bool>())
                .copied()
                .unwrap_or(false),
            specular_is_orm: choice(options, SPECULAR_TEXTURE, &SPECULAR_CHOICES) == 1,
            normals_green_down: choice(options, NORMAL_GREEN, &NORMAL_CHOICES) == 1,
            emissive_strength: number(options, EMISSIVE_STRENGTH)
                .map_or(1.0, |value| value.max(0.0) as f32),
            keep_instances: options
                .get(KEEP_INSTANCES)
                .and_then(|value| value.downcast_ref::<bool>())
                .copied()
                .unwrap_or(false),
            plant: options
                .get(PLANT)
                .and_then(|value| value.downcast_ref::<bool>())
                .copied()
                .unwrap_or(false),
        }
    }
}

/// A number option, stored as a float or (a whole value read back from an
/// import record) an integer.
fn number(options: &OptionValues, key: &str) -> Option<f64> {
    let value = options.get(key)?;
    value
        .downcast_ref::<f64>()
        .copied()
        .or_else(|| value.downcast_ref::<i64>().map(|v| *v as f64))
        .filter(|v| v.is_finite())
}

/// The index of the chosen variant of an enum option: stored by name, set by
/// name or index by the editor; the first when unset or unknown.
fn choice(options: &OptionValues, key: &str, choices: &[&str]) -> usize {
    let Some(value) = options.get(key) else {
        return 0;
    };
    let index = if let Some(name) = value.downcast_ref::<String>() {
        choices.iter().position(|choice| choice == name)
    } else if let Some(index) = value.downcast_ref::<u64>() {
        usize::try_from(*index).ok()
    } else {
        value
            .downcast_ref::<i64>()
            .and_then(|index| usize::try_from(*index).ok())
    };
    index.filter(|index| *index < choices.len()).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh_cache;

    #[test]
    fn options_read_by_name_or_index_and_default_off() {
        assert_eq!(Settings::read(&OptionValues::new()), Settings::default());
        let mut options = OptionValues::new();
        options.insert(COMBINE_MESHES.into(), Box::new(true));
        options.insert(
            SPECULAR_TEXTURE.into(),
            Box::new("occlusion_roughness_metallic".to_string()),
        );
        options.insert(NORMAL_GREEN.into(), Box::new(1u64));
        options.insert(EMISSIVE_STRENGTH.into(), Box::new(4i64));
        options.insert(KEEP_INSTANCES.into(), Box::new(true));
        options.insert(PLANT.into(), Box::new(true));
        assert_eq!(
            Settings::read(&options),
            Settings {
                combine_meshes: true,
                specular_is_orm: true,
                normals_green_down: true,
                emissive_strength: 4.0,
                keep_instances: true,
                plant: true,
            }
        );
    }

    #[test]
    fn the_choices_survive_the_import_record() {
        let mut options = OptionValues::new();
        options.insert(NORMAL_GREEN.into(), Box::new("directx".to_string()));
        let saved = mesh_cache::option_values_to_json(&options);
        let back = mesh_cache::option_values_from_json(&saved).unwrap();
        assert!(Settings::read(&back).normals_green_down);
    }
}
