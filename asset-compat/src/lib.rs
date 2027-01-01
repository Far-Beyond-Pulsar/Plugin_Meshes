//! 3D asset loading integration with SolidRS
//!
//! This crate provides a bridge between SolidRS (comprehensive 3D model loader)
//! and Helio's GPU-driven rendering pipeline. It handles conversion of CPU-side
//! scene data to GPU buffers while maintaining performance standards.

mod bvh;
mod camera_converter;
mod fbx_guard;
mod fbx_scene;
pub mod gltf_materials;
mod ies;
mod light_converter;
mod lut;
mod material_converter;
mod mesh_converter;
mod rig_converter;
mod rig_morphs;
mod scene_converter;
mod tangents;
mod texture_loader;
mod uv_repair;
mod vertex_colors;

use std::io::Cursor;
use std::path::PathBuf;

pub use camera_converter::{CameraData, extract_camera_data};
pub use ies::{IesError, IesProfile};
pub use lut::{CubeLut, LutError};
pub use material_converter::{
    ConvertedMaterial, ConvertedMaterialTextures, ConvertedTextureRef, convert_material,
};
pub use mesh_converter::{convert_primitive, convert_vertex};
pub use rig_converter::{
    ImportedBone, ImportedClip, ImportedInterpolation, ImportedJoint, ImportedKey, ImportedLod,
    ImportedRig, ImportedTrack, RigSection, RigVertex, extract_rigs, unrigged_animations,
};
pub use rig_morphs::{ImportedCurve, RigMorphDelta};
pub use scene_converter::{
    ConvertedMesh, ConvertedMeshSection, ConvertedScene, ConvertedSectionedMesh, EmbeddedImage,
    LightSource, MaterialCoverage, MaterialFactors, MaterialImage, MaterialSource, MeshInstance,
    convert_scene,
};
/// Which files a glTF may name.
pub use solid_gltf::uri as gltf_uri;
pub use tangents::{Corner, CornerTangent, corner_tangents};
pub use texture_loader::TextureSemantic;
pub use vertex_colors::{VertexColors, VERTEX_COLORS};

use std::path::Path;

/// The option key for [`LoadConfig::repair_stretched_uvs`].
pub const REPAIR_STRETCHED_UVS: &str = "repair_stretched_uvs";
/// The option key for [`LoadConfig::rig_node_animations`].
pub const RIG_NODE_ANIMATIONS: &str = "rig_node_animations";
/// The option key for [`LoadConfig::keep_instances`].
pub const KEEP_INSTANCES: &str = "keep_instances";
/// The [`LoadConfig::baked_instance_budget`] of a USD source that states none. A
/// baked triangle is about 100 bytes of vertices and indices, and the conversion
/// holds several copies, so this is already several gigabytes.
pub const USD_BAKED_INSTANCE_BUDGET: u64 = 20_000_000;

/// Configuration for asset loading
/// Re-exports of the Solid3D configurator types, so hosts can build import
/// configurator UIs and value sets without depending on `solid-rs` directly.
pub use solid_rs::configurator::{
    OptionField, OptionKind, OptionValue, OptionValues, OptionsSchema,
};

#[derive(Debug, Clone)]
pub struct LoadConfig {
    /// Flip UV Y-axis (1.0 - v)
    /// - true: DirectX convention (0,0 at top-left) → OpenGL (0,0 at bottom-left)
    /// - false: Use UVs as-is
    pub flip_uv_y: bool,
    /// Merge all sub-meshes into a single mesh with vertex positions baked into
    /// world space.  Useful when you want to treat the whole asset as one draw
    /// call or one physics body.  The merged mesh gets `node_transform` = IDENTITY.
    pub merge_meshes: bool,
    /// Scale applied to the entire imported asset.  Applied before any other
    /// transform so it acts as a unit-conversion factor (e.g. `Vec3::splat(0.01)`
    /// to convert centimetres → metres).  Defaults to `Vec3::ONE` (no change).
    pub import_scale: glam::Vec3,
    /// Scale a source by the unit it states (a USD stage's `metersPerUnit`, an
    /// FBX file's `UnitScaleFactor`), so it comes in as metres. `import_scale`
    /// applies on top. A file that states none is left as it is. Off by
    /// default, so that what was imported before keeps its size.
    pub file_units: bool,
    /// Decode the source's images into [`ConvertedScene::textures`]. A caller
    /// that only wants the files ([`ConvertedScene::material_sources`]) turns
    /// this off: the materials then have no texture slots.
    pub load_textures: bool,
    /// Give triangles whose UVs are collapsed or badly stretched new, box
    /// projected ones. This replaces authored data.
    pub repair_stretched_uvs: bool,
    /// Give a source with no skin whose animations move mesh nodes a rig
    /// ([`ConvertedScene::rigs`]): a bone per moving node, each mesh bound
    /// rigidly to its node. Off, only skins make rigs, and
    /// [`ConvertedScene::unrigged_animations`] names what was left out.
    pub rig_node_animations: bool,
    /// Keep a mesh that several nodes draw as one [`ConvertedScene::parts`]
    /// entry in its own space, placed by [`ConvertedScene::instances`], instead
    /// of baking a copy per node. A scene that draws no mesh twice, or has a
    /// rig, converts as without this.
    pub keep_instances: bool,
    /// Refuse, before converting anything, to bake a copy per node when a
    /// source that draws a mesh twice draws more triangles than this, counting
    /// a mesh once per node that draws it. A source that draws no mesh twice,
    /// or keeps its instances, has no limit here. USD sources get
    /// [`USD_BAKED_INSTANCE_BUDGET`] when unset.
    pub baked_instance_budget: Option<u64>,
    /// What the colours of a source's vertices are for; unset, what its format
    /// means by them.
    pub vertex_colors: Option<VertexColors>,
}

/// The option that says whether the file's unit applies
/// ([`LoadConfig::file_units`]): [`FILE_UNITS_ON`] or `"ignore"`.
pub const FILE_UNITS: &str = "file_units";
/// The [`FILE_UNITS`] value that applies the file's unit.
pub const FILE_UNITS_ON: &str = "file";

impl Default for LoadConfig {
    fn default() -> Self {
        Self {
            flip_uv_y: false,
            merge_meshes: false,
            import_scale: glam::Vec3::ONE,
            file_units: false,
            load_textures: true,
            repair_stretched_uvs: false,
            rig_node_animations: false,
            keep_instances: false,
            baked_instance_budget: None,
            vertex_colors: None,
        }
    }
}

impl LoadConfig {
    /// [`Self::file_units`], from what the loaded scene states.
    fn in_stated_units(mut self, scene: &solid_rs::scene::Scene) -> Self {
        let meters = scene.metadata.extra.get("metersPerUnit");
        let meters = meters.filter(|_| self.file_units);
        if let Some(meters) = meters.and_then(|value| value.as_float()) {
            if meters.is_finite() && meters > 0.0 {
                self.import_scale *= meters as f32;
            }
        }
        self
    }

    /// The limit of a source of `format` (an extension or a loader's format
    /// id). USD composes instances, so a small file can draw far more than
    /// memory holds; other formats have no limit here.
    fn limited_for(mut self, format: &str) -> Self {
        if format.to_ascii_lowercase().starts_with("usd") {
            self.baked_instance_budget
                .get_or_insert(USD_BAKED_INSTANCE_BUDGET);
        }
        self
    }

    pub fn with_uv_flip(mut self, flip: bool) -> Self {
        self.flip_uv_y = flip;
        self
    }

    pub fn with_merge_meshes(mut self, merge: bool) -> Self {
        self.merge_meshes = merge;
        self
    }

    pub fn with_import_scale(mut self, scale: glam::Vec3) -> Self {
        self.import_scale = scale;
        self
    }

    /// Derive a `LoadConfig` from configurator [`OptionValues`], honouring the
    /// keys this conversion layer understands (`flip_uv_v`, and `import_scale`
    /// or `unit_scale`). Remaining keys are handled by the loader itself.
    pub fn from_option_values(values: &solid_rs::configurator::OptionValues) -> Self {
        use solid_rs::configurator::keys;
        let scale = values
            .get("import_scale")
            .or_else(|| values.get("unit_scale"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32;
        Self {
            flip_uv_y: values.bool_or(keys::FLIP_UV_V, false),
            merge_meshes: values.bool_or("merge_meshes", false),
            import_scale: glam::Vec3::splat(scale),
            file_units: values.get(FILE_UNITS).is_some_and(|units| {
                units.as_str() == Some(FILE_UNITS_ON) || units.as_i64() == Some(1)
            }),
            load_textures: values.bool_or("load_textures", true),
            repair_stretched_uvs: values.bool_or(REPAIR_STRETCHED_UVS, false),
            rig_node_animations: values.bool_or(RIG_NODE_ANIMATIONS, false),
            keep_instances: values.bool_or(KEEP_INSTANCES, false),
            baked_instance_budget: None,
            vertex_colors: values
                .get(VERTEX_COLORS)
                .and_then(|v| v.as_str())
                .and_then(VertexColors::from_option),
        }
    }
}

/// Load a 3D scene file (FBX, glTF, OBJ, USD, engine-package asset/map files, etc.) and convert to Helio structures
///
/// This is the main entry point for loading 3D assets. It:
/// 1. Detects the file format from the extension
/// 2. Loads the file using the appropriate SolidRS loader
/// 3. Converts the scene to Helio-compatible structures
///
/// # Example
/// ```no_run
/// use helio_asset_compat::load_scene_file;
///
/// let scene = load_scene_file("models/character.fbx").unwrap();
/// println!("Loaded {} meshes, {} materials", scene.meshes.len(), scene.materials.len());
/// ```
pub fn load_scene_file<P: AsRef<Path>>(path: P) -> Result<ConvertedScene> {
    load_scene_file_with_config(path, LoadConfig::default())
}

/// Load with custom configuration (e.g., UV flipping)
pub fn load_scene_file_with_config<P: AsRef<Path>>(
    path: P,
    config: LoadConfig,
) -> Result<ConvertedScene> {
    let path = path.as_ref();

    // Detect format from extension
    let extension = path
        .extension()
        .and_then(|e| e.to_str())
        .ok_or_else(|| AssetError::UnsupportedFormat("File has no extension".to_string()))?;

    log::info!(
        "Loading 3D model: {} (UV flip: {})",
        path.display(),
        config.flip_uv_y
    );
    log::info!("Detected extension: {}", extension);

    fbx_guard::check_file(path, extension)?;
    let registry = import_registry();

    // Load the scene
    // A glTF names its `.bin` and textures relative to the file. `load_file`
    // passes no base directory, so they would resolve against the process's
    // working directory and fail for any glTF with external buffers.
    let mut options = solid_rs::traits::LoadOptions::default();
    options.base_dir = path.parent().map(Path::to_path_buf);
    let mut solid_scene = read_sound(|| registry.load_file_with_options(path, &options))?;
    apply_source_options(&mut solid_scene, extension, &OptionValues::new());

    log::info!(
        "Loaded SolidRS scene '{}' - {} meshes, {} materials, {} lights",
        solid_scene.name,
        solid_scene.meshes.len(),
        solid_scene.materials.len(),
        solid_scene.lights.len()
    );

    // Get the directory containing the model file for resolving relative texture paths
    let base_dir = path
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));

    // Convert to Helio structures
    let config = config.limited_for(extension).in_stated_units(&solid_scene);
    let mut scene = convert_source(&mut solid_scene, &base_dir, &config, extension)?;
    gltf_materials::apply_file(path, &mut scene);
    Ok(scene)
}

/// Convert a loaded source of `format`, its vertex colours used as `config`
/// says.
fn convert_source(
    source: &mut solid_rs::scene::Scene,
    base_dir: &Path,
    config: &LoadConfig,
    format: &str,
) -> Result<ConvertedScene> {
    let colors = config
        .vertex_colors
        .unwrap_or_else(|| VertexColors::of_format(format));
    vertex_colors::to_linear(source, format, colors);
    let mut scene = convert_scene(source, base_dir, config)?;
    vertex_colors::mark_tinted(&mut scene, colors);
    Ok(scene)
}

/// The formats a source can have, whichever way it is loaded.
fn import_registry() -> solid_rs::registry::Registry {
    let mut registry = solid_rs::registry::Registry::new();
    registry.register_loader(solid_fbx::FbxLoader);
    registry.register_loader(solid_gltf::GltfLoader);
    registry.register_loader(solid_obj::ObjLoader);
    registry.register_loader(solid_usd::UsdLoader); // supports usda/usdc/usdz
    registry.register_loader(solid_unreal::UnrealLoader); // supports uasset/umap
    registry.register_loader(bvh::BvhLoader);
    registry
}

/// Options the loaders advertise that neither they nor this conversion act on.
/// A model format's schema leaves them out, so the import window promises
/// nothing it cannot do (Pulsar-Native#2662). `merge_meshes` is decided by the
/// importer, and a mesh asset keeps no texels, cameras or loader material switch.
const INEFFECTIVE_OPTIONS: &[&str] = &[
    "generate_normals",
    "triangulate",
    "merge_vertices",
    "merge_meshes",
    "max_texture_size",
    "threads",
    "parallel",
    "import_materials",
    "import_cameras",
];

/// The option key of a source's up axis: `Y` (nothing turns), `Z`, or for a
/// USD stage `Auto` (what the file declares).
const UP_AXIS: &str = "up_axis";
/// The option key that keeps (the default) or drops a source's animations.
const IMPORT_ANIMATIONS: &str = "import_animations";

/// Returns the import-options [`OptionsSchema`] advertised by the loader for the
/// file extension `ext` (without leading dot), for driving a configurator UI.
/// Returns `None` if no bundled loader handles that extension.
pub fn options_schema_for_extension(ext: &str) -> Option<OptionsSchema> {
    let mut schema = import_registry().options_schema_for_extension(ext)?;
    // The other loaders' options are their own.
    if matches!(
        ext.to_ascii_lowercase().as_str(),
        "fbx" | "obj" | "gltf" | "glb" | "usd" | "usda" | "usdc" | "usdz"
    ) {
        schema
            .fields
            .retain(|field| !INEFFECTIVE_OPTIONS.contains(&field.key.as_str()));
    }
    // A USD stage can declare its axis, so its default follows the file and
    // either axis overrides it. `Auto` is last: a stored choice index keeps
    // its meaning.
    if ext.to_ascii_lowercase().starts_with("usd") {
        if let Some(field) = schema.fields.iter_mut().find(|field| field.key == UP_AXIS) {
            *field = solid_rs::configurator::OptionField::choice(
                UP_AXIS,
                "Up axis",
                "The source's up axis, turned to Y up. Auto follows the file (Y if it declares none).",
                "Auto",
                &["Y", "Z", "Auto"],
            );
        }
    }
    Some(schema)
}

/// Say which way the lights of a source of `format` (an extension or a loader's
/// format id) shine, and apply the options no loader reads to the loaded scene:
/// the up axis and whether to keep the animations.
fn apply_source_options(scene: &mut solid_rs::scene::Scene, format: &str, values: &OptionValues) {
    if format.eq_ignore_ascii_case("fbx") {
        scene.extensions.insert(light_converter::FbxLights);
        fbx_scene::strip_class_prefixes(scene);
        // Before any node is turned: the inverse bind matrices then lead from
        // the mesh to the joint whatever turns the joints.
        fbx_scene::bind_from_mesh_space(scene);
    }
    if !values.bool_or(IMPORT_ANIMATIONS, true) {
        scene.animations.clear();
    }
    // A chosen axis wins; otherwise the one the file declares (a USD stage's
    // `upAxis`). An enum is set by name, or by index by the editor.
    let chosen = values
        .get(UP_AXIS)
        .and_then(|axis| match (axis.as_str(), axis.as_i64()) {
            (Some("Y"), _) | (_, Some(0)) => Some(false),
            (Some("Z"), _) | (_, Some(1)) => Some(true),
            _ => None,
        });
    let declared_z = scene
        .metadata
        .extra
        .get("upAxis")
        .and_then(|axis| axis.as_str())
        == Some("Z");
    if chosen.unwrap_or(declared_z) {
        turn_z_up(scene);
    }
}

/// Turn a Z-up scene Y-up by turning its root nodes and their animation keys.
/// No node is added, so a rig gets no extra bone, and world transforms of
/// everything below turn with the roots (inverse bind matrices stay valid).
fn turn_z_up(scene: &mut solid_rs::scene::Scene) {
    use solid_rs::glam::{Quat, Vec3};
    use solid_rs::scene::AnimationTarget;

    let turn = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
    let roots = scene.roots.clone();
    for id in &roots {
        if let Some(node) = scene.node_mut(*id) {
            node.transform.translation = turn * node.transform.translation;
            node.transform.rotation = turn * node.transform.rotation;
        }
    }
    // Both products are linear in the key, so the tangents of a cubic spline
    // (stored beside its values) turn the same way. Scale does not change.
    for channel in scene
        .animations
        .iter_mut()
        .flat_map(|animation| animation.channels.iter_mut())
    {
        match channel.target {
            AnimationTarget::Translation(id) if roots.contains(&id) => {
                for key in channel.values.chunks_exact_mut(3) {
                    let turned = turn * Vec3::from_slice(key);
                    key.copy_from_slice(&turned.to_array());
                }
            }
            AnimationTarget::Rotation(id) if roots.contains(&id) => {
                for key in channel.values.chunks_exact_mut(4) {
                    let turned = turn * Quat::from_slice(key);
                    key.copy_from_slice(&turned.to_array());
                }
            }
            _ => {}
        }
    }
}

/// Load a 3D scene file using configurator [`OptionValues`] and convert it to
/// Helio structures. Mirrors [`load_scene_file_with_config`] but sources its
/// options from a configurator value set (see [`options_schema_for_extension`]).
pub fn load_scene_file_with_values<P: AsRef<Path>>(
    path: P,
    values: &OptionValues,
) -> Result<ConvertedScene> {
    let path = path.as_ref();

    let extension = path
        .extension()
        .and_then(|e| e.to_str())
        .ok_or_else(|| AssetError::UnsupportedFormat("File has no extension".to_string()))?;

    log::info!(
        "Loading 3D model with configurator values: {} (.{})",
        path.display(),
        extension
    );

    fbx_guard::check_file(path, extension)?;
    let registry = import_registry();
    // A glTF names its `.bin` and textures relative to the file, and
    // configured loading passes no base directory. The engine-package loader reads
    // options of its own, which only configured loading hands it.
    let mut solid_scene = read_sound(|| {
        if matches!(extension.to_ascii_lowercase().as_str(), "uasset" | "umap") {
            registry.load_file_configured(path, values)
        } else {
            let mut options = values.to_load_options();
            options.base_dir = path.parent().map(Path::to_path_buf);
            registry.load_file_with_options(path, &options)
        }
    })?;
    apply_source_options(&mut solid_scene, extension, values);

    log::info!(
        "Loaded SolidRS scene '{}' - {} meshes, {} materials, {} lights",
        solid_scene.name,
        solid_scene.meshes.len(),
        solid_scene.materials.len(),
        solid_scene.lights.len()
    );

    let base_dir = path
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));

    // Honour the conversion-layer keys (uv flip, scale) during conversion; the
    // loader has already honoured the ones it understands.
    let config = LoadConfig::from_option_values(values)
        .limited_for(extension)
        .in_stated_units(&solid_scene);
    let mut scene = convert_source(&mut solid_scene, &base_dir, &config, extension)?;
    gltf_materials::apply_file(path, &mut scene);
    Ok(scene)
}

/// Load a 3D scene from embedded bytes using a known format identifier.
///
/// This is useful for examples or applications that bundle assets with
/// `include_bytes!` but still want Helio's normal scene conversion pipeline.
pub fn load_scene_bytes(
    bytes: &[u8],
    format_id: &str,
    base_dir: Option<&Path>,
) -> Result<ConvertedScene> {
    load_scene_bytes_with_config(bytes, format_id, base_dir, LoadConfig::default())
}

/// Load embedded scene bytes with custom configuration (e.g., UV flipping).
pub fn load_scene_bytes_with_config(
    bytes: &[u8],
    format_id: &str,
    base_dir: Option<&Path>,
    config: LoadConfig,
) -> Result<ConvertedScene> {
    log::info!(
        "Loading embedded 3D model as '{}' (UV flip: {})",
        format_id,
        config.flip_uv_y
    );

    let registry = import_registry();
    let mut options = solid_rs::traits::LoadOptions::default();
    options.base_dir = base_dir.map(Path::to_path_buf);

    if format_id.eq_ignore_ascii_case("fbx") {
        fbx_guard::check(bytes)?;
    }
    let mut solid_scene =
        read_sound(|| registry.load_from(Cursor::new(bytes), format_id, &options))?;
    apply_source_options(&mut solid_scene, format_id, &OptionValues::new());

    log::info!(
        "Loaded embedded SolidRS scene '{}' - {} meshes, {} materials, {} lights",
        solid_scene.name,
        solid_scene.meshes.len(),
        solid_scene.materials.len(),
        solid_scene.lights.len()
    );

    let conversion_base_dir = base_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));

    let config = config.limited_for(format_id).in_stated_units(&solid_scene);
    let mut scene = convert_source(&mut solid_scene, &conversion_base_dir, &config, format_id)?;
    if matches!(format_id, "gltf" | "glb") {
        gltf_materials::apply(bytes, &mut scene);
    }
    Ok(scene)
}

/// Result type for asset loading operations
pub type Result<T> = std::result::Result<T, AssetError>;

/// Errors that can occur during asset loading
#[derive(Debug, thiserror::Error)]
pub enum AssetError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("SolidRS error: {0}")]
    Solid(#[from] solid_rs::SolidError),

    #[error("Unsupported format: {0}")]
    UnsupportedFormat(String),

    #[error("Invalid data: {0}")]
    InvalidData(String),
}

#[cfg(test)]
mod configurator_tests {
    use super::{
        LoadConfig, OptionValue, OptionValues, apply_source_options, options_schema_for_extension,
    };
    use solid_rs::configurator::keys;

    #[test]
    fn model_schemas_offer_only_options_with_an_effect() {
        for extension in ["fbx", "obj", "gltf", "glb", "usd"] {
            let schema = options_schema_for_extension(extension).expect("a schema");
            for field in &schema.fields {
                assert!(
                    !super::INEFFECTIVE_OPTIONS.contains(&field.key.as_str()),
                    ".{extension} offers {}",
                    field.key
                );
            }
        }
        let fbx = options_schema_for_extension("fbx").expect("a schema");
        for key in ["up_axis", "import_animations", "unit_scale", "flip_uv_v"] {
            assert!(fbx.fields.iter().any(|field| field.key == key), "{key}");
        }
        for extension in ["usd", "usda", "usdc", "usdz"] {
            let usd = options_schema_for_extension(extension).expect("a schema");
            let axis = usd.fields.iter().find(|field| field.key == "up_axis");
            let default = &axis.expect("up_axis").default;
            assert_eq!(default.as_str(), Some("Auto"), ".{extension}");
        }
    }

    #[test]
    fn a_z_up_source_is_turned_y_up_and_animations_can_be_left_out() {
        use solid_rs::glam::{Quat, Vec3};
        use solid_rs::scene::{
            Animation, AnimationChannel, AnimationTarget, Interpolation, Node, NodeId, Scene,
        };

        let mut scene = Scene::new();
        let mut model = Node::new(NodeId(0), "model");
        model.transform.translation = Vec3::Z;
        scene.nodes.push(model);
        scene.roots.push(NodeId(0));

        apply_source_options(&mut scene, "usd", &OptionValues::new());
        assert_eq!((scene.roots.len(), scene.nodes.len()), (1, 1));

        // By index, as the editor stores a choice.
        for axis in [OptionValue::Choice("Z".into()), OptionValue::Int(1)] {
            let mut scene = scene.clone();
            scene.animations.push(Animation::new("walk"));
            let mut values = OptionValues::new();
            values.set("up_axis", axis);
            values.set("import_animations", OptionValue::Bool(false));
            apply_source_options(&mut scene, "usd", &values);

            assert!(scene.animations.is_empty());
            assert_eq!((scene.roots.len(), scene.nodes.len()), (1, 1));
            let node = scene.node(scene.roots[0]).expect("the root");
            assert!(node.transform.translation.abs_diff_eq(Vec3::Y, 1e-6));
            let up = node.transform.rotation * Vec3::Z;
            assert!(up.abs_diff_eq(Vec3::Y, 1e-6), "{up}");
        }

        // A file that declares Z up is turned with no option set, keys too.
        scene
            .metadata
            .extra
            .insert("upAxis".into(), solid_rs::value::Value::String("Z".into()));
        let mut walk = Animation::new("walk");
        walk.channels.push(AnimationChannel {
            target: AnimationTarget::Translation(NodeId(0)),
            interpolation: Interpolation::Linear,
            times: vec![0.0],
            values: Vec3::Z.to_array().to_vec(),
        });
        walk.channels.push(AnimationChannel {
            target: AnimationTarget::Rotation(NodeId(0)),
            interpolation: Interpolation::Linear,
            times: vec![0.0],
            values: Quat::IDENTITY.to_array().to_vec(),
        });
        scene.animations.push(walk);
        apply_source_options(&mut scene, "usd", &OptionValues::new());

        let keys = &scene.animations[0].channels;
        assert!(Vec3::from_slice(&keys[0].values).abs_diff_eq(Vec3::Y, 1e-6));
        let up = Quat::from_slice(&keys[1].values) * Vec3::Z;
        assert!(up.abs_diff_eq(Vec3::Y, 1e-6), "{up}");
    }

    #[test]
    fn bundled_loaders_expose_configurator_schemas() {
        for extension in ["fbx", "gltf", "obj", "usd"] {
            let schema = options_schema_for_extension(extension)
                .unwrap_or_else(|| panic!("missing schema for .{extension}"));
            assert!(
                schema
                    .fields
                    .iter()
                    .any(|field| field.key == keys::FLIP_UV_V),
                ".{extension} schema omitted the shared UV option"
            );
        }
    }

    #[test]
    fn configurator_values_map_to_conversion_config() {
        let mut values = OptionValues::new();
        values.set(keys::FLIP_UV_V, OptionValue::Bool(true));
        values.set("import_scale", OptionValue::Float(0.01));

        let config = LoadConfig::from_option_values(&values);

        assert!(config.flip_uv_y);
        assert_eq!(config.import_scale, glam::Vec3::splat(0.01));
    }
}

/// What `read` makes of a source file. A damaged file can break the arithmetic of
/// a parser, which panics in a debug build: that is an error of the file, too.
fn read_sound<T>(read: impl FnOnce() -> solid_rs::Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(read))
        .map_err(|_| AssetError::InvalidData("the file is damaged".into()))?
        .map_err(AssetError::Solid)
}
