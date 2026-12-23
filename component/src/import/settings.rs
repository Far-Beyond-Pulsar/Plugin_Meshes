//! The model import options that are the engine's rather than the format
//! loader's: how a source's meshes become assets, and how its textures are
//! read where the file does not say.

use asset_import::options::ImportField;
use asset_import::OptionValues;

use crate::mesh_cache;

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

const SPECULAR_CHOICES: [&str; 2] = ["ignore", "occlusion_roughness_metallic"];
const NORMAL_CHOICES: [&str; 2] = ["opengl", "directx"];

/// Whether badly stretched faces get new UVs. The model conversion reads it
/// (`helio_asset_compat::LoadConfig`).
pub use helio_asset_compat::REPAIR_STRETCHED_UVS;
/// Whether a source without a skin whose animations move its nodes becomes a
/// rigged model. The model conversion reads it.
pub use helio_asset_compat::RIG_NODE_ANIMATIONS;

/// The fields these options add to a model format's own.
pub fn fields() -> Vec<ImportField> {
    vec![
        mesh_cache::bool_field(
            COMBINE_MESHES,
            "Combine meshes",
            "Write one mesh asset with a material slot per source material, instead of one \
             asset per source mesh. For a scene of many small meshes placed as a whole.",
            false,
        ),
        mesh_cache::choice_field(
            SPECULAR_TEXTURE,
            "Specular texture",
            "What the file's specular-colour texture holds. occlusion_roughness_metallic: \
             occlusion in red, roughness in green, metalness in blue, as Falcor and the \
             ORCA scenes export it.",
            &SPECULAR_CHOICES,
        ),
        mesh_cache::choice_field(
            NORMAL_GREEN,
            "Normal map convention",
            "Which way the normal maps' green channel points: opengl (up, the glTF way) or \
             directx (down).",
            &NORMAL_CHOICES,
        ),
        mesh_cache::number_field(
            EMISSIVE_STRENGTH,
            "Emissive strength",
            "What emissive textures are multiplied by. A texture alone emits at most 1, \
             which is dim for a lamp or a screen that lights a room.",
            1.0,
            (0.0, 1000.0),
        ),
        mesh_cache::bool_field(
            REPAIR_STRETCHED_UVS,
            "Repair stretched UVs",
            "Give faces whose UVs are collapsed or stretched more than 20 to 1 new box \
             projected ones, so their textures do not smear into streaks. Replaces authored \
             UVs: it can leave seams, and misplace a texture meant to be read once.",
            false,
        ),
        mesh_cache::bool_field(
            RIG_NODE_ANIMATIONS,
            "Node animations",
            "Keep the animations of a model without a skin (a door, a landing gear): it \
             becomes a skeletal mesh whose rigid parts follow their nodes, with one animation \
             sequence per clip. Off, such a model is a static mesh and its animations are \
             left out. Models with a skin always keep theirs.",
            false,
        ),
    ]
}

/// The fields only a USD source has: it composes instances, so what it draws
/// can be far more than what it holds.
pub fn usd_fields() -> Vec<ImportField> {
    vec![mesh_cache::bool_field(
        KEEP_INSTANCES,
        "Keep instances",
        "Write each repeated mesh once, in its own space, with a .meshinstances list of \
         where it goes, instead of a copy per instance. Levels cannot place that list yet: \
         the meshes have to be placed by your own tools. Has no effect with Combine meshes.",
        false,
    )]
}

/// The engine options of an import.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub combine_meshes: bool,
    pub specular_is_orm: bool,
    pub normals_green_down: bool,
    pub emissive_strength: f32,
    pub keep_instances: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            combine_meshes: false,
            specular_is_orm: false,
            normals_green_down: false,
            emissive_strength: 1.0,
            keep_instances: false,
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
        assert_eq!(
            Settings::read(&options),
            Settings {
                combine_meshes: true,
                specular_is_orm: true,
                normals_green_down: true,
                emissive_strength: 4.0,
                keep_instances: true,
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
