//! Engine-native baked mesh assets (issues #391 / #409).
//!
//! Model import happens **at copy time**: a dropped source model
//! (fbx/obj/gltf/usd) is converted with the chosen import options into an
//! engine-native `.mesh` asset written into the project. **The source file
//! itself is not brought into the project** — only the native asset. Components
//! reference the `.mesh` asset and [`crate::mesh_files::load_mesh_upload`] loads
//! it directly, with no per-load conversion or import options.
//!
//! Format (`PMSH`): a small header (magic + version + vertex/index counts)
//! followed by the bytemuck-packed [`PackedVertex`] and `u32` index arrays.
//!
//! The v3 format also stores mesh sections and imported scalar PBR material
//! values. Source texture payloads are still not copied into native assets.
//!
//! v4 adds an optional length-delimited VG chunk after the metadata. v5 adds
//! validated local-space bounds in the header before geometry; neither changes
//! the source-geometry content id or discards the classic mesh.
//!
//! # v2: content-id provenance (Pulsar-Native#632/#658)
//!
//! v2 appends a 16-byte `content_id: u128` to the header — the xxh3-128
//! hash of the decoded vertex+index bytes, computed once at import time
//! (see [`content_id_for_bytes`]) and stored so every later load reads it
//! directly instead of re-hashing. This is what
//! [`crate::components::static_mesh_component::MeshAssetPath::content_id`]
//! feeds into SceneDB's `ContentAddressed`/interned-var-len mechanism —
//! `helio-component` and `pulsar_scenedb` both stay opaque to what the id
//! MEANS; it's just a stable identity two components can compare.
//!
//! v1 files (no id in the header) decode fine — [`decode`] computes the
//! same hash on the fly and [`crate::mesh_files::load_mesh_upload`]
//! opportunistically rewrites the file as the current format (v5) so the NEXT
//! load reads the content id and local bounds directly. A failed rewrite (read-only project
//! dir, etc.) never fails the load itself; the in-memory id from that one
//! call is still correct, just not persisted.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

pub use asset_import::options::{FieldConstraints, ImportField, OptionsSchema};
use helio_mesh_api::{MeshUpload, PackedVertex};
use pulsar_reflection::{RuntimeTypeInfo, TypeStructure, RUNTIME_TYPE_REGISTRY};

const MAGIC: &[u8; 4] = b"PMSH";
/// Current WRITE version — every fresh `encode` call produces this.
const VERSION: u32 = 2;
/// Version 3 adds JSON-encoded section/material-slot metadata after the
/// geometry payload. The geometry content id deliberately remains based on
/// vertex/index bytes so identical geometry can still share GPU allocations
/// even when its material assignment differs.
const VERSION_WITH_SECTIONS: u32 = 3;
/// Version 4 adds an optional, length-delimited baked virtual-geometry image
/// after the original geometry and metadata. Geometry identity remains based
/// only on the classic vertex/index bytes, so adding VG is non-destructive.
const VERSION_WITH_VGEO: u32 = 4;
/// Version 5 adds the authoritative local-space AABB after the v4 lengths.
const VERSION_WITH_BOUNDS: u32 = 5;
const HEADER: usize = 4 + 4 + 8 + 8; // magic + version + vertex_count + index_count
/// v2 only: `HEADER` bytes plus a trailing 16-byte `content_id: u128`,
/// BEFORE the vertex/index payload (so a v1 reader that somehow ignored the
/// version check would still fail the length check rather than misread
/// content-id bytes as geometry).
const HEADER_V2: usize = HEADER + 16;
const HEADER_V3: usize = HEADER_V2 + 8; // metadata byte length
const HEADER_V4: usize = HEADER_V3 + 8; // embedded vgeo byte length
const BOUNDS_BYTES: usize = 1 + 6 * 4; // empty flag, min xyz, max xyz
const HEADER_V5: usize = HEADER_V4 + BOUNDS_BYTES;

/// One imported material slot on a static mesh asset. `source_material` is
/// the material index assigned by the source format (for example FBX); the
/// authored component may override that slot with a project material asset.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MeshMaterialSlot {
    pub source_material: Option<u32>,
    pub name: String,
    #[serde(default)]
    pub surface: ImportedSurfaceMaterial,
    /// Default material assigned to this slot on the asset itself (a `.mat`
    /// file or shader-graph folder, project-relative). Placed
    /// `StaticMeshComponent`s inherit it for every slot they do not
    /// override; empty means "use the imported surface". Authored in the
    /// mesh viewer via [`set_default_materials`].
    #[serde(default)]
    pub material_asset: String,
}

/// FBX/OBJ/glTF scalar material data retained by native mesh imports: the
/// materials' surface values. Texture payloads remain separate assets; these
/// values provide a deterministic PBR surface when a slot has no authored
/// material assignment.
pub use helio_mats::asset::SurfaceValues as ImportedSurfaceMaterial;

/// An indexed section in the mesh's shared index buffer. Its `material_slot`
/// selects the matching entry in [`MeshAssetUpload::material_slots`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MeshSection {
    pub first_index: u32,
    pub index_count: u32,
    pub material_slot: u32,
}

/// Full static-mesh payload used by import, hydration, and rendering.
#[derive(Debug, Clone)]
pub struct MeshAssetUpload {
    pub geometry: MeshUpload,
    pub sections: Vec<MeshSection>,
    pub material_slots: Vec<MeshMaterialSlot>,
    /// Authoritative local-space bounds. Imports derive this from final geometry;
    /// legacy files derive it once during decode.
    pub bounds: MeshLocalBounds,
    /// Asset-level defaults a placed mesh is seeded from.
    pub settings: MeshAssetSettings,
}

/// Defaults authored on the mesh asset itself (in the mesh viewer, through
/// [`set_asset_settings`]). `virtual_geometry` is a default: a
/// `StaticMeshComponent` takes it when it is
/// spawned for the asset or pointed at it; after that it is the instance's
/// own property, edited per instance. `vg_fallback_error` stays the asset's:
/// the virtual-geometry host cuts the mesh's fallback with it.
///
/// Stored as the third element of the v3+ metadata. Files written before it
/// existed have none, and read as [`MeshAssetSettings::default`].
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MeshAssetSettings {
    /// Whether instances of this mesh render through virtual geometry.
    #[serde(default)]
    pub virtual_geometry: bool,
    /// Whether instances of this mesh draw as impostors where they are small
    /// on screen.
    #[serde(default)]
    pub impostor: bool,
    /// Error bound of the mesh's virtual-geometry fallback (the classic
    /// stand-in kept on the GPU while its full geometry is released), as a
    /// fraction of its bounding radius; `None` takes the project's
    /// (`project.virtual_geometry.fallback_relative_error`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vg_fallback_error: Option<f32>,
}

/// A validated local-space axis-aligned bound. Empty geometry is represented
/// explicitly and has no meaningful min/max values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshLocalBounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub is_empty: bool,
}

impl MeshLocalBounds {
    pub const EMPTY: Self = Self {
        min: [0.0; 3],
        max: [0.0; 3],
        is_empty: true,
    };

    pub fn from_geometry(geometry: &MeshUpload) -> Option<Self> {
        Self::EMPTY.with(geometry.vertices.iter().map(|vertex| vertex.position))
    }

    /// These bounds grown to hold `positions`; `None` when one is not finite.
    fn with(self, positions: impl Iterator<Item = [f32; 3]>) -> Option<Self> {
        let mut bounds = self;
        for p in positions {
            if !p.iter().all(|v| v.is_finite()) {
                return None;
            }
            if bounds.is_empty {
                bounds = Self {
                    min: p,
                    max: p,
                    is_empty: false,
                };
            } else {
                for axis in 0..3 {
                    bounds.min[axis] = bounds.min[axis].min(p[axis]);
                    bounds.max[axis] = bounds.max[axis].max(p[axis]);
                }
            }
        }
        Some(bounds)
    }

    pub fn is_valid(self) -> bool {
        (self.is_empty && self.min == [0.0; 3] && self.max == [0.0; 3])
            || (!self.is_empty
                && self
                    .min
                    .iter()
                    .chain(self.max.iter())
                    .all(|v| v.is_finite())
                && (0..3).all(|i| self.min[i] <= self.max[i]))
    }
}

impl Default for MeshAssetUpload {
    fn default() -> Self {
        Self {
            geometry: MeshUpload {
                vertices: Vec::new(),
                indices: Vec::new(),
            },
            sections: Vec::new(),
            material_slots: Vec::new(),
            bounds: MeshLocalBounds::EMPTY,
            settings: MeshAssetSettings::default(),
        }
    }
}

// ---------------------------------------------------------------------------
// Engine-native import-schema types (bridge from solid_rs::configurator).
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Conversion from solid_rs schema types
// ---------------------------------------------------------------------------

/// Leak a value into a `&'static` reference (tiny allocation, modal lifetime).
#[allow(dead_code)]
fn leak_static<T: 'static>(val: T) -> &'static T {
    Box::leak(Box::new(val))
}

fn build_enum_type_info(label: &str, choices: &[String]) -> &'static RuntimeTypeInfo {
    static ENUM_TYPES: OnceLock<Mutex<HashMap<(String, Vec<String>), &'static RuntimeTypeInfo>>> =
        OnceLock::new();
    let key = (label.to_owned(), choices.to_vec());
    let cache = ENUM_TYPES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(existing) = cache.lock().expect("enum type cache poisoned").get(&key) {
        return existing;
    }
    let variants: Vec<&'static str> = choices
        .iter()
        .map(|c| Box::leak(c.clone().into_boxed_str()) as &'static str)
        .collect();
    let variants: &'static [&'static str] = Box::leak(variants.into_boxed_slice());
    let info = Box::leak(Box::new(RuntimeTypeInfo {
        type_id: TypeId::of::<u64>(),
        type_name: Box::leak(format!("enum:{label}").into_boxed_str()),
        size: 8,
        align: 8,
        structure: TypeStructure::Enum { variants },
        color: None,
    }));
    cache
        .lock()
        .expect("enum type cache poisoned")
        .insert(key, info);
    info
}

fn convert_default(
    _kind: &helio_asset_compat::OptionKind,
    dv: &helio_asset_compat::OptionValue,
) -> Box<dyn Any + Send> {
    use helio_asset_compat::OptionValue as OV;
    match dv {
        OV::Bool(b) => Box::new(*b),
        OV::Int(i) => Box::new(*i),
        OV::Float(f) => Box::new(*f),
        OV::Text(s) => Box::new(s.clone()),
        OV::Choice(s) => Box::new(s.clone()),
    }
}

fn convert_field(field: &helio_asset_compat::OptionField) -> ImportField {
    use helio_asset_compat::OptionKind as OK;

    let (type_info, constraints) = match &field.kind {
        OK::Bool => (
            RUNTIME_TYPE_REGISTRY
                .get::<bool>()
                .expect("bool registered"),
            FieldConstraints::default(),
        ),
        OK::Int { min, max, step } => (
            RUNTIME_TYPE_REGISTRY.get::<i64>().expect("i64 registered"),
            FieldConstraints {
                min: min.map(|v| v as f64),
                max: max.map(|v| v as f64),
                step: step.map(|v| v as f64),
            },
        ),
        OK::Float { min, max, step } => (
            RUNTIME_TYPE_REGISTRY.get::<f64>().expect("f64 registered"),
            FieldConstraints {
                min: *min,
                max: *max,
                step: *step,
            },
        ),
        OK::Enum { choices } => (
            build_enum_type_info(&field.label, choices),
            FieldConstraints::default(),
        ),
        OK::Text => (
            RUNTIME_TYPE_REGISTRY
                .get::<String>()
                .expect("String registered"),
            FieldConstraints::default(),
        ),
    };

    ImportField {
        key: field.key.clone(),
        label: field.label.clone(),
        doc: field.doc.clone(),
        type_info,
        default: convert_default(&field.kind, &field.default),
        constraints,
    }
}

/// Convert solid_rs configurator values to the engine's dynamic map.
pub fn hashmap_from_option_values(
    values: &helio_asset_compat::OptionValues,
) -> HashMap<String, Box<dyn Any + Send>> {
    use helio_asset_compat::OptionValue as OV;
    let mut map = HashMap::new();
    for (k, v) in values.0.iter() {
        let val: Box<dyn Any + Send> = match v {
            OV::Bool(b) => Box::new(*b),
            OV::Int(i) => Box::new(*i),
            OV::Float(f) => Box::new(*f),
            OV::Text(s) => Box::new(s.clone()),
            OV::Choice(s) => Box::new(s.clone()),
        };
        map.insert(k.clone(), val);
    }
    map
}

/// Convert the engine's dynamic value map back to solid_rs configurator values.
pub fn option_values_from_hashmap(
    map: &HashMap<String, Box<dyn Any + Send>>,
) -> helio_asset_compat::OptionValues {
    use helio_asset_compat::OptionValue as OV;
    let mut vals = helio_asset_compat::OptionValues::new();
    for (k, v) in map {
        let ov = if let Some(b) = v.downcast_ref::<bool>() {
            OV::Bool(*b)
        } else if let Some(i) = v.downcast_ref::<i64>() {
            OV::Int(*i)
        } else if let Some(f) = v.downcast_ref::<f64>() {
            OV::Float(*f)
        } else if let Some(s) = v.downcast_ref::<String>() {
            OV::Text(s.clone())
        } else if let Some(u) = v.downcast_ref::<u64>() {
            OV::Int(*u as i64)
        } else if let Some(i) = v.downcast_ref::<i32>() {
            OV::Int(*i as i64)
        } else if let Some(f) = v.downcast_ref::<f32>() {
            OV::Float(*f as f64)
        } else {
            continue;
        };
        vals.set(k, ov);
    }
    vals
}

/// Deserialize importer settings saved in an import database record: the plain
/// `{key: value}` object [`option_values_to_json`] writes, or the configurator's
/// own tagged form, which the legacy options store holds.
pub fn option_values_from_json(
    json: &serde_json::Value,
) -> Option<HashMap<String, Box<dyn Any + Send>>> {
    if let Ok(values) = serde_json::from_value::<helio_asset_compat::OptionValues>(json.clone()) {
        return Some(hashmap_from_option_values(&values));
    }
    json.as_object()?
        .iter()
        .map(|(key, value)| {
            let value: Box<dyn Any + Send> = match value {
                serde_json::Value::Bool(value) => Box::new(*value),
                serde_json::Value::String(value) => Box::new(value.clone()),
                serde_json::Value::Number(number) => match number.as_i64() {
                    Some(integer) => Box::new(integer),
                    None => Box::new(number.as_f64()?),
                },
                _ => return None,
            };
            Some((key.clone(), value))
        })
        .collect()
}

/// Serialize importer settings for storage in an import database record.
pub fn option_values_to_json(map: &HashMap<String, Box<dyn Any + Send>>) -> serde_json::Value {
    let mut json = serde_json::Map::new();
    for (key, value) in map {
        if let Ok(value) = RUNTIME_TYPE_REGISTRY.serialize_json_for_any(value.as_ref()) {
            json.insert(key.clone(), value);
        }
    }
    serde_json::Value::Object(json)
}

/// Native asset path for an imported source model: `<dest_dir>/<stem>.mesh`
/// (e.g. dropping `foo.fbx` into `dir` → `dir/foo.mesh`).
pub fn native_mesh_path(dest_dir: &Path, source: &Path) -> PathBuf {
    let stem = source
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("mesh");
    dest_dir.join(format!("{stem}.mesh"))
}

/// The import-options schema advertised for source extension `ext` (no leading
/// dot), for driving a configurator UI: the format loader's options and the
/// engine's own ([`crate::import::settings`]). `None` if the format isn't
/// importable.
pub fn options_schema(ext: &str) -> Option<OptionsSchema> {
    let helio_schema = helio_asset_compat::options_schema_for_extension(ext)?;
    let mut fields: Vec<ImportField> = helio_schema.fields.iter().map(convert_field).collect();
    fields.extend(crate::import::settings::fields());
    Some(OptionsSchema { fields })
}

/// An on/off import option.
pub(crate) fn bool_field(key: &str, label: &str, doc: &str, default: bool) -> ImportField {
    ImportField {
        key: key.into(),
        label: label.into(),
        doc: doc.into(),
        type_info: RUNTIME_TYPE_REGISTRY
            .get::<bool>()
            .expect("bool registered"),
        default: Box::new(default),
        constraints: FieldConstraints::default(),
    }
}

/// A number import option within `range`.
pub(crate) fn number_field(
    key: &str,
    label: &str,
    doc: &str,
    default: f64,
    range: (f64, f64),
) -> ImportField {
    ImportField {
        key: key.into(),
        label: label.into(),
        doc: doc.into(),
        type_info: RUNTIME_TYPE_REGISTRY.get::<f64>().expect("f64 registered"),
        default: Box::new(default),
        constraints: FieldConstraints {
            min: Some(range.0),
            max: Some(range.1),
            step: Some(0.5),
        },
    }
}

/// An import option choosing one of `choices`, the first by default.
pub(crate) fn choice_field(key: &str, label: &str, doc: &str, choices: &[&str]) -> ImportField {
    let owned: Vec<String> = choices.iter().map(|choice| (*choice).to_string()).collect();
    ImportField {
        key: key.into(),
        label: label.into(),
        doc: doc.into(),
        type_info: build_enum_type_info(label, &owned),
        default: Box::new(owned[0].clone()),
        constraints: FieldConstraints::default(),
    }
}

/// Whether `ext` (without leading dot) is a source model format we import.
pub fn is_importable_model(ext: &str) -> bool {
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "fbx" | "obj" | "gltf" | "glb" | "usd" | "usda" | "usdc" | "usdz"
    )
}

/// Path → content id memoization, canonical-path-keyed so two different
/// spellings of the SAME file (`a.png` vs `A/../a.png`, a hardlink/second
/// copy resolving through a symlink, etc.) converge on one cache entry and
/// therefore one id (Pulsar-Native#661's path-aliasing test). Value is
/// `(mtime, len, id)`: a stale entry (file's current mtime/len disagree
/// with what's cached) is treated as a miss, so an edited file mints a new
/// id on its next resolve rather than serving a stale one forever.
static CONTENT_ID_CACHE: std::sync::OnceLock<
    std::sync::Mutex<HashMap<PathBuf, (u128, u64, u128)>>,
> = std::sync::OnceLock::new();
const MAX_CONTENT_ID_CACHE_ENTRIES: usize = 4096;

fn content_id_cache() -> &'static std::sync::Mutex<HashMap<PathBuf, (u128, u64, u128)>> {
    CONTENT_ID_CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

/// Resolve a stable content id for the mesh asset at `abs_path` (an
/// already-resolved absolute path — see `subsystems::resolve_asset_path`).
///
/// - A native `.mesh` file: reads the id straight out of its v2 header (a
///   `HEADER_V2`-byte read, not a full geometry decode) when present; a v1
///   file with no stored id falls through to the memoization path below
///   (it'll be upgraded to v3 on the next load,
///   see that fn's doc, but this call itself doesn't write anything).
/// - Anything else (a v1 file with nothing to read yet, or a non-native
///   source path pre-import): canonicalizes `abs_path` (this is what makes
///   two spellings of the same file converge — symlinks and `..` segments
///   both resolve here) and checks the mtime/len-validated memoization
///   cache; on a miss/staleness, hashes the file's raw bytes once
///   (xxh3-128) and caches the result.
///
/// `None` only if `abs_path` can't be read/canonicalized at all (a
/// dangling reference) — mirrors `MeshAssetPath::content_id`'s own
/// `HandleId::ZERO`-on-failure convention at its call site.
pub fn content_id_for_path(abs_path: &Path) -> Option<u128> {
    if abs_path.extension().and_then(|e| e.to_str()) == Some("mesh") {
        if let Ok(bytes) = engine_fs::virtual_fs::read_file(abs_path) {
            if bytes.len() >= HEADER_V2 && &bytes[0..4] == MAGIC {
                if let Ok(version) = bytes[4..8].try_into().map(u32::from_le_bytes) {
                    if version == VERSION
                        || version == VERSION_WITH_SECTIONS
                        || version == VERSION_WITH_VGEO
                        || version == VERSION_WITH_BOUNDS
                    {
                        if let Ok(id_bytes) = bytes[HEADER..HEADER_V2].try_into() {
                            return Some(u128::from_le_bytes(id_bytes));
                        }
                    }
                }
            }
        }
    }

    let canonical = engine_fs::virtual_fs::canonicalize(abs_path).ok()?;
    let meta = engine_fs::virtual_fs::metadata(&canonical).ok()?;
    let mtime = meta.modified_nanos()?;
    let len = meta.size;

    {
        let cache = content_id_cache()
            .lock()
            .expect("content id cache mutex poisoned");
        if let Some(&(cached_mtime, cached_len, id)) = cache.get(&canonical) {
            if cached_mtime == mtime && cached_len == len {
                return Some(id);
            }
        }
    }

    let bytes = engine_fs::virtual_fs::read_file(&canonical).ok()?;
    let id = twox_hash::XxHash3_128::oneshot(&bytes);
    let mut cache = content_id_cache()
        .lock()
        .expect("content id cache mutex poisoned");
    cache.insert(canonical, (mtime, len, id));
    while cache.len() > MAX_CONTENT_ID_CACHE_ENTRIES {
        if let Some(oldest) = cache.keys().next().cloned() {
            cache.remove(&oldest);
        } else {
            break;
        }
    }
    Some(id)
}

/// Primes the memoization cache directly from an id [`decode`] already
/// computed (or read) during a hydrate-time load — so the write-path's
/// later [`content_id_for_path`] call (from
/// `MeshAssetPath::content_id`, driven by SceneDB's derive-generated GPU
/// mirror dispatch) is a warm cache hit, not a second cold hash of the same
/// file. A no-op if `abs_path` can't be canonicalized or stat'd (matches
/// [`content_id_for_path`]'s own silent-`None` tolerance — priming is an
/// optimization, never load-bearing for correctness).
pub fn prime_content_id_cache(abs_path: &Path, id: u128) {
    let Ok(canonical) = engine_fs::virtual_fs::canonicalize(abs_path) else {
        return;
    };
    let Ok(meta) = engine_fs::virtual_fs::metadata(&canonical) else {
        return;
    };
    let Some(mtime) = meta.modified_nanos() else {
        return;
    };
    let mut cache = content_id_cache()
        .lock()
        .expect("content id cache mutex poisoned");
    cache.insert(canonical, (mtime, meta.size, id));
    while cache.len() > MAX_CONTENT_ID_CACHE_ENTRIES {
        if let Some(oldest) = cache.keys().next().cloned() {
            cache.remove(&oldest);
        } else {
            break;
        }
    }
}

/// xxh3-128 over the SAME bytes [`encode`] writes for the geometry payload
/// (vertices then indices, both in their native `Pod` byte representation)
/// — the content identity for a mesh whose header doesn't already carry one
/// (v1 backfill) or that was never a native `.mesh` file at all (a source
/// format, hashed post-conversion). Two calls with byte-identical geometry
/// always produce the same id; this crate never claims anything stronger
/// (e.g. semantic equivalence of differently-tessellated meshes).
pub fn content_id_for_bytes(mesh: &MeshUpload) -> u128 {
    let mut buf =
        Vec::with_capacity(mesh.vertices.len() * DISK_VERTEX_BYTES + mesh.indices.len() * 4);
    buf.extend_from_slice(&disk_vertex_bytes(&mesh.vertices));
    buf.extend_from_slice(bytemuck::cast_slice(&mesh.indices));
    twox_hash::XxHash3_128::oneshot(&buf)
}

/// A vertex as every `.mesh` version stores it. A native asset may be a
/// mesh's only copy, so the file keeps this layout whatever the GPU's
/// [`PackedVertex`] becomes, and content ids are hashes of these bytes.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DiskVertex {
    position: [f32; 3],
    bitangent_sign: f32,
    tex_coords0: [f32; 2],
    tex_coords1: [f32; 2],
    /// snorm8x4, w zero.
    normal: u32,
    /// snorm8x4, w zero.
    tangent: u32,
}

const DISK_VERTEX_BYTES: usize = std::mem::size_of::<DiskVertex>();

impl From<&PackedVertex> for DiskVertex {
    fn from(v: &PackedVertex) -> Self {
        Self {
            position: v.position,
            bitangent_sign: v.bitangent_sign(),
            tex_coords0: v.tex_coords0,
            tex_coords1: v.lightmap_uv(),
            normal: v.normal,
            tangent: v.tangent & 0x00ff_ffff,
        }
    }
}

impl From<DiskVertex> for PackedVertex {
    fn from(v: DiskVertex) -> Self {
        let mut packed = Self {
            position: v.position,
            tex_coords0: v.tex_coords0,
            tex_coords1: [0, 0],
            normal: v.normal,
            tangent: v.tangent,
        };
        packed.set_lightmap_uv(v.tex_coords1);
        packed.set_bitangent_sign(v.bitangent_sign);
        packed
    }
}

fn disk_vertex_bytes(vertices: &[PackedVertex]) -> Vec<u8> {
    let disk: Vec<DiskVertex> = vertices.iter().map(DiskVertex::from).collect();
    bytemuck::cast_slice(&disk).to_vec()
}

/// `bytes` holds whole [`DiskVertex`]es, at any alignment.
fn read_disk_vertices(bytes: &[u8]) -> Vec<PackedVertex> {
    bytes
        .chunks_exact(DISK_VERTEX_BYTES)
        .map(|chunk| PackedVertex::from(bytemuck::pod_read_unaligned::<DiskVertex>(chunk)))
        .collect()
}

fn write_bounds(out: &mut Vec<u8>, bounds: MeshLocalBounds) {
    out.push(u8::from(bounds.is_empty));
    for value in bounds.min.into_iter().chain(bounds.max) {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

fn read_bounds(bytes: &[u8]) -> Option<MeshLocalBounds> {
    if bytes.len() != BOUNDS_BYTES {
        return None;
    }
    let is_empty = match bytes[0] {
        0 => false,
        1 => true,
        _ => return None,
    };
    let mut values = [0.0f32; 6];
    for (i, chunk) in bytes[1..].chunks_exact(4).enumerate() {
        values[i] = f32::from_le_bytes(chunk.try_into().ok()?);
    }
    Some(MeshLocalBounds {
        min: [values[0], values[1], values[2]],
        max: [values[3], values[4], values[5]],
        is_empty,
    })
}

/// Serialise a [`MeshUpload`] into the native `.mesh` byte format (always
/// v2 — see the module doc). `content_id` is the identity to store in the
/// header; callers that don't already have one on hand (a fresh import)
/// should compute it via [`content_id_for_bytes`] first.
pub fn encode(mesh: &MeshUpload, content_id: u128) -> Vec<u8> {
    let mut out = Vec::with_capacity(
        HEADER_V2 + mesh.vertices.len() * DISK_VERTEX_BYTES + mesh.indices.len() * 4,
    );
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(mesh.vertices.len() as u64).to_le_bytes());
    out.extend_from_slice(&(mesh.indices.len() as u64).to_le_bytes());
    out.extend_from_slice(&content_id.to_le_bytes());
    out.extend_from_slice(&disk_vertex_bytes(&mesh.vertices));
    out.extend_from_slice(bytemuck::cast_slice(&mesh.indices));
    out
}

/// Serialize a full mesh asset with section and imported material-slot
/// metadata. Older `.mesh` files remain readable through [`decode_asset`].
pub fn encode_asset(asset: &MeshAssetUpload, content_id: u128) -> Vec<u8> {
    let metadata = serde_json::to_vec(&(
        asset.sections.as_slice(),
        asset.material_slots.as_slice(),
        asset.settings,
    ))
    .expect("mesh section metadata is serializable");
    let mesh = &asset.geometry;
    let geometry_is_empty = asset.geometry.vertices.is_empty();
    let bounds = if asset.bounds.is_valid() && asset.bounds.is_empty == geometry_is_empty {
        asset.bounds
    } else {
        MeshLocalBounds::from_geometry(&asset.geometry).unwrap_or(MeshLocalBounds::EMPTY)
    };
    let mut out = Vec::with_capacity(
        HEADER_V5
            + mesh.vertices.len() * DISK_VERTEX_BYTES
            + mesh.indices.len() * 4
            + metadata.len(),
    );
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION_WITH_BOUNDS.to_le_bytes());
    out.extend_from_slice(&(mesh.vertices.len() as u64).to_le_bytes());
    out.extend_from_slice(&(mesh.indices.len() as u64).to_le_bytes());
    out.extend_from_slice(&content_id.to_le_bytes());
    out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // optional vgeo length, populated by vgeo writer
    write_bounds(&mut out, bounds);
    out.extend_from_slice(&disk_vertex_bytes(&mesh.vertices));
    out.extend_from_slice(bytemuck::cast_slice(&mesh.indices));
    out.extend_from_slice(&metadata);
    out
}

/// Serialize a mesh with an optional baked virtual-geometry payload. The
/// classic geometry, sections and material metadata remain equivalent to a
/// normal v5 mesh; the VG payload is a separate trailing
/// chunk and can be discarded/rebuilt without reimporting the source model.
pub fn encode_asset_with_vgeo(
    asset: &MeshAssetUpload,
    content_id: u128,
    vgeo: Option<&[u8]>,
) -> Vec<u8> {
    let mut out = encode_asset(asset, content_id);
    let vgeo = vgeo.unwrap_or_default();
    out[4..8].copy_from_slice(&VERSION_WITH_BOUNDS.to_le_bytes());
    out[HEADER_V3..HEADER_V4].copy_from_slice(&(vgeo.len() as u64).to_le_bytes());
    out.extend_from_slice(vgeo);
    out
}

/// Borrow the embedded VG chunk from a v4/v5 `.mesh`, if present and the
/// enclosing asset has a valid structure. Legacy mesh formats have no chunk.
pub fn embedded_vgeo(bytes: &[u8]) -> Option<&[u8]> {
    if bytes.len() < HEADER_V4 || &bytes[0..4] != MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    if version != VERSION_WITH_VGEO && version != VERSION_WITH_BOUNDS {
        return None;
    }
    let vcount = usize::try_from(u64::from_le_bytes(bytes[8..16].try_into().ok()?)).ok()?;
    let icount = usize::try_from(u64::from_le_bytes(bytes[16..24].try_into().ok()?)).ok()?;
    let metadata_len = usize::try_from(u64::from_le_bytes(
        bytes[HEADER_V2..HEADER_V3].try_into().ok()?,
    ))
    .ok()?;
    let vgeo_len = usize::try_from(u64::from_le_bytes(
        bytes[HEADER_V3..HEADER_V4].try_into().ok()?,
    ))
    .ok()?;
    let vstart = if version == VERSION_WITH_BOUNDS {
        HEADER_V5
    } else {
        HEADER_V4
    };
    if version == VERSION_WITH_BOUNDS {
        let bounds = read_bounds(bytes.get(HEADER_V4..HEADER_V5)?)?;
        if !bounds.is_valid() || bounds.is_empty != (vcount == 0) {
            return None;
        }
    }
    let geometry_end = vstart
        .checked_add(vcount.checked_mul(DISK_VERTEX_BYTES)?)?
        .checked_add(icount.checked_mul(4)?)?;
    let metadata_end = geometry_end.checked_add(metadata_len)?;
    let end = metadata_end.checked_add(vgeo_len)?;
    if end != bytes.len() {
        return None;
    }
    Some(&bytes[metadata_end..end])
}

/// The VG chunk of a native `.mesh` read where it lies, positions counted from
/// the chunk's start. The chunk's tables (everything before its pages) are
/// held; a page is read from the file when asked for. The file is opened for
/// each such read, so nothing holds it while the mesh is rewritten or
/// reimported, and a mesh or chunk that changed on disk is a read error.
pub struct EmbeddedVgeoReader {
    path: PathBuf,
    content_id: u128,
    len: u64,
    tables: Vec<u8>,
    position: u64,
}

impl EmbeddedVgeoReader {
    /// The chunk of the mesh at `path`; `None` when it has none. For a path
    /// the file system streams (`virtual_fs::open_read_streams`).
    pub fn open(path: &Path) -> Option<Self> {
        use std::io::{Read, Seek, SeekFrom};
        let mut file = engine_fs::virtual_fs::open_read(path).ok()?;
        let (content_id, len, start) = vgeo_chunk(&mut *file)?;
        let mut header = vec![0u8; std::mem::size_of::<helio_vg_format::VgeoHeader>()];
        file.seek(SeekFrom::Start(start)).ok()?;
        file.read_exact(&mut header).ok()?;
        let header: helio_vg_format::VgeoHeader = bytemuck::pod_read_unaligned(&header);
        let mut tables = vec![0u8; u64::from(header.pages_offset).min(len) as usize];
        file.seek(SeekFrom::Start(start)).ok()?;
        file.read_exact(&mut tables).ok()?;
        Some(Self {
            path: path.to_path_buf(),
            content_id,
            len,
            tables,
            position: 0,
        })
    }
}

/// The content id of the native mesh in `file`, and the length and position of
/// its VG chunk, which closes the file.
fn vgeo_chunk(file: &mut dyn engine_fs::ReadSeek) -> Option<(u128, u64, u64)> {
    use std::io::SeekFrom;
    let mut header = [0u8; HEADER_V4];
    file.seek(SeekFrom::Start(0)).ok()?;
    file.read_exact(&mut header).ok()?;
    if &header[0..4] != MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(header[4..8].try_into().ok()?);
    if version != VERSION_WITH_VGEO && version != VERSION_WITH_BOUNDS {
        return None;
    }
    let content_id = u128::from_le_bytes(header[HEADER..HEADER_V2].try_into().ok()?);
    let len = u64::from_le_bytes(header[HEADER_V3..HEADER_V4].try_into().ok()?);
    let end = file.seek(SeekFrom::End(0)).ok()?;
    let start = end
        .checked_sub(len)
        .filter(|start| *start >= HEADER_V4 as u64)?;
    (len > 0).then_some((content_id, len, start))
}

impl std::io::Read for EmbeddedVgeoReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        use std::io::{Error, ErrorKind, SeekFrom};
        let want = (buf.len() as u64).min(self.len.saturating_sub(self.position)) as usize;
        if want == 0 {
            return Ok(0);
        }
        let at = self.position as usize;
        if at + want <= self.tables.len() {
            buf[..want].copy_from_slice(&self.tables[at..at + want]);
        } else {
            let mut file = engine_fs::virtual_fs::open_read(&self.path)
                .map_err(|e| Error::other(e.to_string()))?;
            let (_, _, start) = vgeo_chunk(&mut *file)
                .filter(|(id, len, _)| *id == self.content_id && *len == self.len)
                .ok_or_else(|| Error::new(ErrorKind::InvalidData, "the mesh changed on disk"))?;
            file.seek(SeekFrom::Start(start + self.position))?;
            file.read_exact(&mut buf[..want])?;
        }
        self.position += want as u64;
        Ok(want)
    }
}

impl std::io::Seek for EmbeddedVgeoReader {
    fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
        use std::io::{Error, ErrorKind, SeekFrom};
        let to = match to {
            SeekFrom::Start(offset) => Some(offset),
            SeekFrom::End(offset) => self.len.checked_add_signed(offset),
            SeekFrom::Current(offset) => self.position.checked_add_signed(offset),
        };
        self.position = to.ok_or_else(|| Error::from(ErrorKind::InvalidInput))?;
        Ok(self.position)
    }
}

/// Atomically attach a baked VG payload to an existing native mesh while
/// preserving its decoded classic geometry and authored material metadata.
/// The mesh content id remains the identity of the original vertex/index data.
pub fn write_embedded_vgeo(path: &Path, content_id: u128, vgeo: &[u8]) -> Result<(), String> {
    let bytes = engine_fs::virtual_fs::read_file(path)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    let (asset, stored_id) = decode_asset(&bytes)
        .ok_or_else(|| format!("{} is not a valid native mesh", path.display()))?;
    if stored_id != content_id {
        return Err(format!(
            "{} changed while its VG data was being built",
            path.display()
        ));
    }
    let updated = encode_asset_with_vgeo(&asset, stored_id, Some(vgeo));
    let tmp = path.with_extension("mesh.vgeo.tmp");
    engine_fs::virtual_fs::write_file(&tmp, &updated)
        .map_err(|e| format!("write {}: {e}", tmp.display()))?;
    engine_fs::virtual_fs::rename(&tmp, path).map_err(|e| {
        let _ = engine_fs::virtual_fs::delete_path(&tmp);
        format!("replace {}: {e}", path.display())
    })?;
    prime_content_id_cache(path, stored_id);
    Ok(())
}

/// Parse a [`MeshUpload`] plus its content id from native `.mesh` bytes, or
/// `None` if invalid / an unsupported version / a size mismatch (callers
/// may fall back to converting a source). v1 files (no stored id) get one
/// computed on the fly via [`content_id_for_bytes`] — identical to what a
/// fresh v2 write of the same geometry would store, so a later backfill
/// write produces a byte-stable upgrade, not a new identity.
pub fn decode(bytes: &[u8]) -> Option<(MeshUpload, u128)> {
    let (asset, id) = decode_asset(bytes)?;
    Some((asset.geometry, id))
}

/// Decode legacy geometry-only assets (v1/v2), sectioned v3 assets, v4 assets
/// with an optional trailing VG chunk, and v5 assets with bounds. Legacy assets become a single
/// section and one unnamed material slot so downstream has one representation.
pub fn decode_asset(bytes: &[u8]) -> Option<(MeshAssetUpload, u128)> {
    if bytes.len() < HEADER || &bytes[0..4] != MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    if version != 1
        && version != VERSION
        && version != VERSION_WITH_SECTIONS
        && version != VERSION_WITH_VGEO
        && version != VERSION_WITH_BOUNDS
    {
        return None;
    }
    let vcount = usize::try_from(u64::from_le_bytes(bytes[8..16].try_into().ok()?)).ok()?;
    let icount = usize::try_from(u64::from_le_bytes(bytes[16..24].try_into().ok()?)).ok()?;
    let vbytes = vcount.checked_mul(DISK_VERTEX_BYTES)?;
    let ibytes = icount.checked_mul(4)?;
    let (vstart, stored_id, metadata_len) = match version {
        1 => (HEADER, None, 0usize),
        VERSION => (
            HEADER_V2,
            Some(u128::from_le_bytes(
                bytes[HEADER..HEADER_V2].try_into().ok()?,
            )),
            0,
        ),
        VERSION_WITH_SECTIONS => {
            if bytes.len() < HEADER_V3 {
                return None;
            }
            (
                HEADER_V3,
                Some(u128::from_le_bytes(
                    bytes[HEADER..HEADER_V2].try_into().ok()?,
                )),
                usize::try_from(u64::from_le_bytes(
                    bytes[HEADER_V2..HEADER_V3].try_into().ok()?,
                ))
                .ok()?,
            )
        }
        VERSION_WITH_VGEO | VERSION_WITH_BOUNDS => {
            if bytes.len() < HEADER_V4 {
                return None;
            }
            (
                if version == VERSION_WITH_BOUNDS {
                    HEADER_V5
                } else {
                    HEADER_V4
                },
                Some(u128::from_le_bytes(
                    bytes[HEADER..HEADER_V2].try_into().ok()?,
                )),
                usize::try_from(u64::from_le_bytes(
                    bytes[HEADER_V2..HEADER_V3].try_into().ok()?,
                ))
                .ok()?,
            )
        }
        _ => return None,
    };
    let istart = vstart.checked_add(vbytes)?;
    let geometry_end = istart.checked_add(ibytes)?;
    let end = geometry_end.checked_add(metadata_len)?;
    let end = if version == VERSION_WITH_VGEO || version == VERSION_WITH_BOUNDS {
        end.checked_add(
            usize::try_from(u64::from_le_bytes(
                bytes[HEADER_V3..HEADER_V4].try_into().ok()?,
            ))
            .ok()?,
        )?
    } else {
        end
    };
    if bytes.len() != end {
        return None;
    }

    // Read into properly-aligned Vecs: the source byte slice may be at any
    // alignment.
    let vertices = read_disk_vertices(&bytes[vstart..istart]);
    let mut indices = vec![0u32; icount];
    bytemuck::cast_slice_mut(&mut indices).copy_from_slice(&bytes[istart..geometry_end]);

    let geometry = MeshUpload { vertices, indices };
    let id = match stored_id {
        Some(id) => id,
        // The file's own bytes: what `content_id_for_bytes` hashed.
        None => twox_hash::XxHash3_128::oneshot(&bytes[vstart..geometry_end]),
    };
    let metadata_end = geometry_end.checked_add(metadata_len)?;
    let (sections, material_slots, settings) = if version == VERSION_WITH_SECTIONS
        || version == VERSION_WITH_VGEO
        || version == VERSION_WITH_BOUNDS
    {
        decode_metadata(&bytes[geometry_end..metadata_end])?
    } else if geometry.indices.is_empty() {
        (Vec::new(), Vec::new(), MeshAssetSettings::default())
    } else {
        (
            vec![MeshSection {
                first_index: 0,
                index_count: geometry.indices.len() as u32,
                material_slot: 0,
            }],
            vec![MeshMaterialSlot::default()],
            MeshAssetSettings::default(),
        )
    };
    let bounds = if version == VERSION_WITH_BOUNDS {
        let bounds = read_bounds(bytes.get(HEADER_V4..HEADER_V5)?)?;
        if !bounds.is_valid() || bounds.is_empty != geometry.vertices.is_empty() {
            return None;
        }
        bounds
    } else {
        MeshLocalBounds::from_geometry(&geometry)?
    };
    Some((
        MeshAssetUpload {
            geometry,
            sections,
            material_slots,
            bounds,
            settings,
        },
        id,
    ))
}

type MeshMetadata = (Vec<MeshSection>, Vec<MeshMaterialSlot>, MeshAssetSettings);

/// The v3+ metadata block: `[sections, material_slots, settings]`, or the
/// two-element form written before [`MeshAssetSettings`] existed.
fn decode_metadata(bytes: &[u8]) -> Option<MeshMetadata> {
    serde_json::from_slice::<MeshMetadata>(bytes)
        .ok()
        .or_else(|| {
            serde_json::from_slice::<(Vec<MeshSection>, Vec<MeshMaterialSlot>)>(bytes)
                .ok()
                .map(|(sections, slots)| (sections, slots, MeshAssetSettings::default()))
        })
}

/// The [`MeshAssetSettings`] of the native `.mesh` at `path`, read from its
/// header and metadata block only (the geometry is seeked over, so this is
/// cheap enough for the moment a mesh is placed). Defaults for a file that is
/// missing, not a native mesh, or older than the settings.
pub fn read_asset_settings(path: &Path) -> MeshAssetSettings {
    read_asset_settings_inner(path).unwrap_or_default()
}

fn read_asset_settings_inner(path: &Path) -> Option<MeshAssetSettings> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = engine_fs::virtual_fs::open_read(path).ok()?;
    let mut header = [0u8; HEADER_V5];
    let read = read_up_to(&mut file, &mut header)?;
    if read < HEADER_V3 || &header[0..4] != MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(header[4..8].try_into().ok()?);
    let vstart = match version {
        VERSION_WITH_SECTIONS => HEADER_V3,
        VERSION_WITH_VGEO => HEADER_V4,
        VERSION_WITH_BOUNDS => HEADER_V5,
        _ => return None,
    };
    if read < vstart {
        return None;
    }
    let vcount = u64::from_le_bytes(header[8..16].try_into().ok()?);
    let icount = u64::from_le_bytes(header[16..24].try_into().ok()?);
    let metadata_len = u64::from_le_bytes(header[HEADER_V2..HEADER_V3].try_into().ok()?);
    let geometry_end = (vstart as u64)
        .checked_add(vcount.checked_mul(DISK_VERTEX_BYTES as u64)?)?
        .checked_add(icount.checked_mul(4)?)?;
    // Metadata is a few KB of JSON; anything far larger is a corrupt header.
    if metadata_len > 64 << 20 {
        return None;
    }
    file.seek(SeekFrom::Start(geometry_end)).ok()?;
    let mut metadata = vec![0u8; usize::try_from(metadata_len).ok()?];
    file.read_exact(&mut metadata).ok()?;
    decode_metadata(&metadata).map(|(_, _, settings)| settings)
}

/// The local bounds of a native `.mesh` file, without loading it: v5 states them
/// in its header, and an older file's vertices are read through once. `None` for
/// another format or a broken file.
pub fn read_local_bounds(path: &Path) -> Option<MeshLocalBounds> {
    let mut file = engine_fs::virtual_fs::open_read(path).ok()?;
    let mut header = [0u8; HEADER_V5];
    let read = read_up_to(&mut file, &mut header)?;
    if read < HEADER || &header[0..4] != MAGIC {
        return None;
    }
    let vertices_start = match u32::from_le_bytes(header[4..8].try_into().ok()?) {
        1 => HEADER,
        VERSION => HEADER_V2,
        VERSION_WITH_SECTIONS => HEADER_V3,
        VERSION_WITH_VGEO => HEADER_V4,
        VERSION_WITH_BOUNDS if read == HEADER_V5 => {
            return read_bounds(&header[HEADER_V4..]).filter(|bounds| bounds.is_valid());
        }
        _ => return None,
    };
    let vertices = u64::from_le_bytes(header[8..16].try_into().ok()?);
    file.seek(std::io::SeekFrom::Start(vertices_start as u64))
        .ok()?;
    let mut left = usize::try_from(vertices).ok()?;
    let mut chunk = vec![0u8; left.min(VERTICES_AT_ONCE) * DISK_VERTEX_BYTES];
    let mut bounds = MeshLocalBounds::EMPTY;
    while left > 0 {
        let now = left.min(VERTICES_AT_ONCE);
        let bytes = &mut chunk[..now * DISK_VERTEX_BYTES];
        if read_up_to(&mut file, bytes)? < bytes.len() {
            return None;
        }
        bounds = bounds.with(
            bytes
                .chunks_exact(DISK_VERTEX_BYTES)
                .map(|vertex| bytemuck::pod_read_unaligned::<DiskVertex>(vertex).position),
        )?;
        left -= now;
    }
    Some(bounds)
}

/// How many vertices [`read_local_bounds`] holds in memory while it reads.
const VERTICES_AT_ONCE: usize = 16 * 1024;

fn read_up_to(reader: &mut impl std::io::Read, buf: &mut [u8]) -> Option<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return None,
        }
    }
    Some(filled)
}

/// Resolve import options for a native asset — options stored from a previous
/// import (keyed by the native path) if present, otherwise the source format's
/// schema defaults.
pub fn resolve_options(native: &Path, ext: &str) -> HashMap<String, Box<dyn Any + Send>> {
    if let Some(root) = engine_state::get_project_path() {
        let root = Path::new(&root);
        let key = engine_fs::import_options::asset_key(root, native);
        if let Some(json) = engine_fs::import_options::get(root, &key) {
            if let Ok(values) = serde_json::from_value::<helio_asset_compat::OptionValues>(json) {
                return hashmap_from_option_values(&values);
            }
        }
    }
    helio_asset_compat::options_schema_for_extension(ext)
        .map(|s| hashmap_from_option_values(&s.default_values()))
        .unwrap_or_default()
}

pub(crate) fn mesh_asset_from_converted_scene(
    mut scene: helio_asset_compat::ConvertedScene,
) -> Option<MeshAssetUpload> {
    let mut material_slots: Vec<_> = (0..scene.materials.len())
        .map(|index| material_slot(&scene.materials, index))
        .collect();

    let sectioned = scene.sectioned_mesh.take()?;
    sectioned_asset(sectioned, &mut material_slots)
}

/// The mesh material slot for source material `index`.
fn material_slot(
    materials: &[helio_asset_compat::ConvertedMaterial],
    index: usize,
) -> MeshMaterialSlot {
    MeshMaterialSlot {
        source_material: Some(index as u32),
        name: format!("Material {}", index + 1),
        material_asset: String::new(),
        surface: materials
            .get(index)
            .map(|material| ImportedSurfaceMaterial {
                base_color: material.gpu.base_color,
                roughness: material.gpu.roughness_metallic[0],
                metallic: material.metallic_factor,
                emissive: [
                    material.gpu.emissive[0],
                    material.gpu.emissive[1],
                    material.gpu.emissive[2],
                ],
                emissive_intensity: material.gpu.emissive[3],
                alpha: material.gpu.base_color[3],
                // The source's sidedness and coverage (glTF `doubleSided`, `alphaMode: MASK`),
                // which a graph material assigned to the slot inherits when it says nothing.
                double_sided: material.gpu.flags & helio_mats::FLAG_DOUBLE_SIDED != 0,
                alpha_cutoff: (material.gpu.flags & helio_mats::FLAG_ALPHA_TEST != 0)
                    .then_some(material.textures.alpha_cutoff),
                emissive_lights_scene: material.gpu.flags & helio_mats::FLAG_GLOW_ONLY == 0,
            })
            .unwrap_or_default(),
    }
}

/// One mesh of a scene that has several, as its own asset: only the materials
/// its sections use are slots, in order of first use. Returns the asset and
/// the source material index of each slot (`None` for a section with no
/// material).
pub(crate) fn mesh_asset_from_part(
    materials: &[helio_asset_compat::ConvertedMaterial],
    part: &helio_asset_compat::ConvertedSectionedMesh,
) -> Option<(MeshAssetUpload, Vec<Option<usize>>)> {
    let mut used: Vec<Option<usize>> = Vec::new();
    for section in &part.sections {
        if !used.contains(&section.material_index) {
            used.push(section.material_index);
        }
    }
    let mut slots: Vec<MeshMaterialSlot> = used
        .iter()
        .enumerate()
        .map(|(position, material)| match material {
            Some(index) => material_slot(materials, *index),
            None => MeshMaterialSlot {
                source_material: None,
                name: format!("Material {}", position + 1),
                surface: ImportedSurfaceMaterial::default(),
                material_asset: String::new(),
            },
        })
        .collect();
    let remapped = helio_asset_compat::ConvertedSectionedMesh {
        skin: part.skin,
        name: part.name.clone(),
        vertices: part.vertices.clone(),
        sections: part
            .sections
            .iter()
            .map(|section| helio_asset_compat::ConvertedMeshSection {
                indices: section.indices.clone(),
                material_index: used.iter().position(|m| *m == section.material_index),
            })
            .collect(),
    };
    let asset = sectioned_asset(remapped, &mut slots)?;
    Some((asset, used))
}

/// The asset for `sectioned`, whose sections' `material_index` index
/// `material_slots` (a section with none gets a new slot).
fn sectioned_asset(
    sectioned: helio_asset_compat::ConvertedSectionedMesh,
    material_slots: &mut Vec<MeshMaterialSlot>,
) -> Option<MeshAssetUpload> {
    let mut indices = Vec::new();
    let mut sections = Vec::with_capacity(sectioned.sections.len());
    for imported in sectioned.sections {
        let material_slot = imported.material_index.map_or_else(
            || {
                let index = material_slots.len() as u32;
                material_slots.push(MeshMaterialSlot {
                    source_material: None,
                    name: format!("Material {}", index + 1),
                    surface: ImportedSurfaceMaterial::default(),
                    material_asset: String::new(),
                });
                index
            },
            |index| index as u32,
        );
        let first_index = u32::try_from(indices.len()).ok()?;
        let index_count = u32::try_from(imported.indices.len()).ok()?;
        indices.extend(imported.indices);
        sections.push(MeshSection {
            first_index,
            index_count,
            material_slot,
        });
    }

    let mut geometry = MeshUpload {
        vertices: sectioned.vertices,
        indices,
    };
    ensure_uv0(&mut geometry);
    let bounds = MeshLocalBounds::from_geometry(&geometry)?;
    Some(MeshAssetUpload {
        geometry,
        sections,
        material_slots: std::mem::take(material_slots),
        bounds,
        settings: MeshAssetSettings::default(),
    })
}

/// Keep one copy of each distinct vertex and point the indices at it. Formats
/// that store attributes per face corner (FBX) load with three vertices per
/// triangle, several times what the mesh needs in memory, on disk and on the
/// GPU. Only for static geometry: skin weights are indexed by source vertex.
fn weld_vertices(mesh: &mut MeshUpload) {
    let source = std::mem::take(&mut mesh.vertices);
    let mut unique: HashMap<&[u8], u32> = HashMap::with_capacity(source.len() / 3);
    let remap: Vec<u32> = source
        .iter()
        .map(|vertex| {
            *unique.entry(bytemuck::bytes_of(vertex)).or_insert_with(|| {
                mesh.vertices.push(*vertex);
                (mesh.vertices.len() - 1) as u32
            })
        })
        .collect();
    for index in &mut mesh.indices {
        *index = remap[*index as usize];
    }
}

fn unpack_snorm4x8(packed: u32) -> [f32; 3] {
    let channel = |shift: u32| ((packed >> shift) as u8 as i8 as f32 / 127.0).max(-1.0);
    [channel(0), channel(8), channel(16)]
}

/// Give a mesh that carries no UV layer a deterministic box projection.
///
/// Source models without UVs import with every `tex_coords0` at (0, 0), so
/// any UV-driven material (a shader graph's texture or `rainbow` node)
/// evaluates at a single point and paints the whole mesh one flat colour.
/// Each vertex projects onto the plane its normal faces most, in object-space
/// units, so such meshes still show their materials (tiling once per unit).
/// Meshes with real UVs are untouched. Idempotent.
pub fn ensure_uv0(mesh: &mut MeshUpload) {
    if mesh.vertices.is_empty() || mesh.vertices.iter().any(|v| v.tex_coords0 != [0.0, 0.0]) {
        return;
    }
    for vertex in &mut mesh.vertices {
        let n = unpack_snorm4x8(vertex.normal);
        let (ax, ay, az) = (n[0].abs(), n[1].abs(), n[2].abs());
        let p = vertex.position;
        vertex.tex_coords0 = if ax >= ay && ax >= az {
            [p[2], p[1]]
        } else if ay >= az {
            [p[0], p[2]]
        } else {
            [p[0], p[1]]
        };
    }
}

/// Rewrite the default material assignment of the native `.mesh` at `path`:
/// `materials[i]` is the project-relative material asset for slot `i` (empty
/// clears it). Geometry and content id are untouched, so placed meshes keep
/// their shared GPU geometry; a mesh `AssetUpdated` is published so open
/// levels re-resolve their slots.
pub fn set_default_materials(path: &Path, materials: &[String]) -> Result<(), String> {
    rewrite_metadata(path, |asset| {
        for (slot, material) in asset.material_slots.iter_mut().zip(materials) {
            slot.material_asset = material.trim().to_owned();
        }
    })
}

/// Rewrite the [`MeshAssetSettings`] of the native `.mesh` at `path`. Like
/// [`set_default_materials`], geometry and content id are untouched and a
/// mesh `AssetUpdated` is published. Placed meshes keep their own
/// `virtual_geometry`: it seeds an instance when it is placed and does not
/// drive it. The fallback error does: [`asset_settings_revision`] moves, and
/// the virtual-geometry hosts read the settings of the meshes they use again.
pub fn set_asset_settings(path: &Path, settings: MeshAssetSettings) -> Result<(), String> {
    rewrite_metadata(path, |asset| asset.settings = settings)?;
    ASSET_SETTINGS_REVISION.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

static ASSET_SETTINGS_REVISION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Moves whenever [`set_asset_settings`] rewrote a mesh's settings in this
/// process: a reader of settings that drive rendering reads them again.
pub fn asset_settings_revision() -> u64 {
    ASSET_SETTINGS_REVISION.load(std::sync::atomic::Ordering::Relaxed)
}

/// Decode the `.mesh` at `path`, apply `edit` to its metadata, and replace
/// the file atomically, keeping its geometry, content id and embedded VG.
fn rewrite_metadata(path: &Path, edit: impl FnOnce(&mut MeshAssetUpload)) -> Result<(), String> {
    let bytes = engine_fs::virtual_fs::read_file(path)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    let (mut asset, id) =
        decode_asset(&bytes).ok_or_else(|| format!("{} is not a valid .mesh", path.display()))?;
    edit(&mut asset);
    let encoded = embedded_vgeo(&bytes)
        .filter(|vgeo| !vgeo.is_empty())
        .map(|vgeo| encode_asset_with_vgeo(&asset, id, Some(vgeo)))
        .unwrap_or_else(|| encode_asset(&asset, id));
    let tmp = path.with_extension("mesh.tmp");
    engine_fs::virtual_fs::write_file(&tmp, &encoded)
        .and_then(|()| engine_fs::virtual_fs::rename(&tmp, path))
        .map_err(|e| format!("write {}: {e}", path.display()))?;
    prime_content_id_cache(path, id);
    pulsar_events::publish_asset_updated(
        pulsar_events::AssetUpdated::new(plugin_editor_api::AssetKind::Mesh).with_path(path),
    );
    Ok(())
}

/// A reimport rewrites the `.mesh`; keep the default materials and asset
/// settings authored on the previous version. Slots match by source material
/// index, then by name.
fn carry_over_authored_metadata(native: &Path, upload: &mut MeshAssetUpload) {
    let Some((previous, _)) = engine_fs::virtual_fs::read_file(native)
        .ok()
        .and_then(|b| decode_asset(&b))
    else {
        return;
    };
    upload.settings = previous.settings;
    for slot in &mut upload.material_slots {
        let old = previous.material_slots.iter().find(|old| {
            (slot.source_material.is_some() && old.source_material == slot.source_material)
                || (!slot.name.is_empty() && old.name == slot.name)
        });
        if let Some(old) = old {
            slot.material_asset = old.material_asset.clone();
        }
    }
}

/// Import `source` into an engine-native `.mesh` asset at `native`, converting
/// with `values`. The source file is **not** copied into the project. Persists
/// the chosen options (keyed by the native path) for reimport. Returns the
/// written native path.
pub fn import_model_to_native(
    source: &Path,
    native: &Path,
    values: &HashMap<String, Box<dyn Any + Send>>,
) -> Result<PathBuf, String> {
    write_static_mesh(load_model_scene(source, values)?, native)
}

/// Load `source` for import with `values`. A static mesh asset must retain
/// source material boundaries, so conversion is always the merged, sectioned
/// form; a rigged source also carries its [`helio_asset_compat::ImportedRig`].
pub fn load_model_scene(
    source: &Path,
    values: &HashMap<String, Box<dyn Any + Send>>,
) -> Result<helio_asset_compat::ConvertedScene, String> {
    let mut ov = option_values_from_hashmap(values);
    // The loader normally returns one mesh per primitive; merged conversion
    // bakes node transforms and emits a section table grouped by source
    // material.
    ov.set("merge_meshes", helio_asset_compat::OptionValue::Bool(true));
    // A native mesh keeps no texels: the import hands the source's images on
    // as files (`material_sources`), so they are not decoded here.
    ov.set(
        "load_textures",
        helio_asset_compat::OptionValue::Bool(false),
    );
    // A glTF that requires extensions which only add a layer loads through a
    // copy that does not (the base material is their fallback).
    let document = crate::import::gltf_extras::GltfDocument::read(source);
    let load = crate::import::gltf_extras::loadable(source, document.as_ref());
    helio_asset_compat::load_scene_file_with_values(load.path(), &ov)
        .map_err(|e| format!("import conversion failed: {e}"))
}

/// Write the static geometry of a converted scene as the native `.mesh` at
/// `native` and announce it. Returns the written native path.
pub fn write_static_mesh(
    scene: helio_asset_compat::ConvertedScene,
    native: &Path,
) -> Result<PathBuf, String> {
    let mut upload = mesh_asset_from_converted_scene(scene)
        .ok_or_else(|| "model contained no sectioned mesh geometry".to_string())?;
    weld_vertices(&mut upload.geometry);
    write_mesh_asset(upload, native)
}

/// What [`write_mesh_parts`] wrote for one mesh of the source.
#[derive(Debug)]
pub struct WrittenPart {
    /// The mesh's name in the source (`Name_2` for a second instance).
    pub name: String,
    pub path: PathBuf,
    /// The source material behind each material slot of the written mesh
    /// (`None` for a section the source gave no material).
    pub source_materials: Vec<Option<usize>>,
}

/// Write each mesh of a converted scene as its own native `.mesh`, named
/// `<stem>_<mesh name>.mesh` in `dir`. Node transforms are baked in, so the
/// parts placed together at the origin rebuild the source model.
pub fn write_mesh_parts(
    scene: &helio_asset_compat::ConvertedScene,
    dir: &Path,
    stem: &str,
) -> Result<Vec<WrittenPart>, String> {
    let mut written: Vec<WrittenPart> = Vec::new();
    for part in &scene.parts {
        let Some((mut upload, source_materials)) = mesh_asset_from_part(&scene.materials, part)
        else {
            continue;
        };
        weld_vertices(&mut upload.geometry);
        let mut file = format!("{stem}_{}", sanitize_file_name(&part.name));
        // Distinct meshes can share a name; the file must not.
        let mut suffix = 1;
        while written
            .iter()
            .any(|w| w.path == dir.join(format!("{file}.mesh")))
        {
            suffix += 1;
            file = format!("{stem}_{}_{suffix}", sanitize_file_name(&part.name));
        }
        let path = write_mesh_asset(upload, &dir.join(format!("{file}.mesh")))?;
        written.push(WrittenPart {
            name: part.name.clone(),
            path,
            source_materials,
        });
    }
    if written.is_empty() {
        return Err("model contained no sectioned mesh geometry".to_string());
    }
    Ok(written)
}

/// Write one source part at a host-selected path, retaining its default materials.
pub fn write_mesh_part(
    scene: &helio_asset_compat::ConvertedScene,
    part: &helio_asset_compat::ConvertedSectionedMesh,
    path: &Path,
) -> Result<PathBuf, String> {
    let (upload, _) = mesh_asset_from_part(&scene.materials, part)
        .ok_or_else(|| "mesh part has no geometry".to_string())?;
    write_mesh_asset(upload, path)
}

fn sanitize_file_name(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "mesh".to_string()
    } else {
        cleaned
    }
}

/// Write an asset a caller built (a generator's plant): what every import ends in. A file already at
/// `native` keeps its authored materials and settings (matched by slot), and the change is announced, so
/// placed meshes reload.
pub fn write_mesh_asset(mut upload: MeshAssetUpload, native: &Path) -> Result<PathBuf, String> {
    carry_over_authored_metadata(native, &mut upload);
    let content_id = content_id_for_bytes(&upload.geometry);
    engine_fs::virtual_fs::write_file(native, &encode_asset(&upload, content_id))
        .map_err(|e| format!("failed to write native mesh {}: {e}", native.display()))?;

    // Placed meshes naming this asset reload it (the level editor subscribes).
    pulsar_events::publish_asset_updated(
        pulsar_events::AssetUpdated::new(plugin_editor_api::AssetKind::Mesh).with_path(native),
    );
    Ok(native.to_path_buf())
}

/// Import `source` into `dest_dir` as a native `.mesh`, resolving options from
/// storage (reimport) or schema defaults. Convenience for the drop flow when no
/// configurator modal supplied explicit options. Returns the native path.
pub fn import_model_to_native_default(source: &Path, dest_dir: &Path) -> Result<PathBuf, String> {
    let native = native_mesh_path(dest_dir, source);
    let ext = source.extension().and_then(|e| e.to_str()).unwrap_or("");
    let values = resolve_options(&native, ext);
    import_model_to_native(source, &native, &values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;

    /// The slot's imported surface carries the source's sidedness and coverage (what a
    /// graph material on the slot inherits); a mesh written before them reads one-sided
    /// and opaque until it is imported again.
    #[test]
    fn a_slot_keeps_its_sources_sidedness_and_coverage_and_old_slots_read_without() {
        let leaf = helio_asset_compat::ConvertedMaterial {
            gpu: helio_mats::GpuMaterial {
                flags: helio_mats::FLAG_DOUBLE_SIDED | helio_mats::FLAG_ALPHA_TEST,
                ..helio_mats::GpuMaterial::zeroed()
            },
            metallic_factor: 0.0,
            textures: helio_asset_compat::ConvertedMaterialTextures {
                alpha_cutoff: 0.3,
                ..Default::default()
            },
        };
        let slot = material_slot(&[leaf], 0);
        assert!(slot.surface.double_sided);
        assert_eq!(slot.surface.alpha_cutoff, Some(0.3));
        let bark = helio_asset_compat::ConvertedMaterial {
            gpu: helio_mats::GpuMaterial::zeroed(),
            metallic_factor: 0.0,
            textures: Default::default(),
        };
        let slot = material_slot(&[bark], 0);
        assert!(!slot.surface.double_sided);
        assert_eq!(slot.surface.alpha_cutoff, None);

        let old: MeshMaterialSlot = serde_json::from_str(
            r#"{"source_material":0,"name":"Material 1","surface":{"base_color":[1,1,1,1],"roughness":0.5,"metallic":0,"emissive":[0,0,0],"emissive_intensity":0,"alpha":1}}"#,
        )
        .expect("a slot written before sidedness reads");
        assert!(!old.surface.double_sided);
        assert_eq!(old.surface.alpha_cutoff, None);
    }

    #[test]
    fn the_vgeo_chunk_is_read_where_it_lies() {
        use std::io::{Read, Seek, SeekFrom};
        let header = helio_vg_format::VgeoHeader {
            pages_offset: 100,
            ..Default::default()
        };
        let mut chunk = bytemuck::bytes_of(&header).to_vec();
        chunk.extend((0..400u32).map(|i| i as u8));
        let asset = MeshAssetUpload {
            geometry: MeshUpload {
                vertices: vec![PackedVertex::zeroed(); 3],
                indices: vec![0, 1, 2],
            },
            sections: Vec::new(),
            material_slots: Vec::new(),
            bounds: MeshLocalBounds::EMPTY,
            settings: Default::default(),
        };
        let dir = std::env::temp_dir().join(format!("mesh-vgeo-reader-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("chunk.mesh");
        std::fs::write(&path, encode_asset_with_vgeo(&asset, 5, Some(&chunk))).unwrap();

        let mut reader = EmbeddedVgeoReader::open(&path).expect("the mesh has a chunk");
        let mut all = Vec::new();
        reader.read_to_end(&mut all).unwrap();
        assert_eq!(all, chunk);
        let mut part = [0u8; 16];
        reader.seek(SeekFrom::Start(300)).unwrap();
        reader.read_exact(&mut part).unwrap();
        assert_eq!(part, chunk[300..316]);

        // Another mesh in the file's place: a page is an error, not its bytes.
        std::fs::write(&path, encode_asset_with_vgeo(&asset, 6, Some(&chunk))).unwrap();
        reader.seek(SeekFrom::Start(300)).unwrap();
        assert!(reader.read_exact(&mut part).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn welding_shares_identical_vertices_and_keeps_every_corner() {
        let vertex = |x: f32| {
            let mut vertex = PackedVertex::zeroed();
            vertex.position = [x, 0.0, 0.0];
            vertex
        };
        // Two triangles of an unshared quad: corners 1 and 2 appear twice.
        let corners = [0.0, 1.0, 2.0, 2.0, 1.0, 3.0];
        let mut mesh = MeshUpload {
            vertices: corners.iter().map(|x| vertex(*x)).collect(),
            indices: (0..6).collect(),
        };
        weld_vertices(&mut mesh);
        assert_eq!(mesh.vertices.len(), 4);
        let positions: Vec<f32> = mesh
            .indices
            .iter()
            .map(|i| mesh.vertices[*i as usize].position[0])
            .collect();
        assert_eq!(positions, corners);
    }

    #[test]
    fn saved_import_options_read_back_for_a_reimport() {
        let mut options: HashMap<String, Box<dyn Any + Send>> = HashMap::new();
        options.insert("generate_normals".into(), Box::new(true));
        options.insert("unit_scale".into(), Box::new(0.5_f64));
        options.insert("normal_map_convention".into(), Box::new(1_u64));
        let read = option_values_from_json(&option_values_to_json(&options)).expect("reads");
        assert_eq!(read["generate_normals"].downcast_ref::<bool>(), Some(&true));
        assert_eq!(read["unit_scale"].downcast_ref::<f64>(), Some(&0.5));
        assert_eq!(
            read["normal_map_convention"].downcast_ref::<i64>(),
            Some(&1)
        );
    }

    #[test]
    fn native_path_uses_stem_and_dot_mesh() {
        assert_eq!(
            native_mesh_path(Path::new("/proj/models"), Path::new("/downloads/foo.fbx")),
            PathBuf::from("/proj/models/foo.mesh")
        );
    }

    #[test]
    fn encode_decode_roundtrip() {
        let mesh = MeshUpload {
            vertices: vec![PackedVertex::zeroed(); 3],
            indices: vec![0u32, 1, 2],
        };
        let id = content_id_for_bytes(&mesh);
        let bytes = encode(&mesh, id);
        let (back, decoded_id) = decode(&bytes).expect("decode");
        assert_eq!(back.vertices.len(), 3);
        assert_eq!(back.indices, vec![0, 1, 2]);
        assert_eq!(
            decoded_id, id,
            "v2 must round-trip the exact stored id, not recompute it"
        );
        // Truncated / garbage input is rejected, not panicked on.
        assert!(decode(&bytes[..10]).is_none());
        assert!(decode(b"nope").is_none());
    }

    #[test]
    fn v1_files_decode_with_a_computed_id_matching_a_fresh_v2_encode() {
        // Hand-roll a v1 header (no content_id field) around the same
        // geometry `encode` would write, to prove the backfill path
        // produces the IDENTICAL id a fresh v2 write of the same bytes
        // would -- the whole point of `content_id_for_bytes` being the
        // single source both `encode` (fresh import) and `decode`'s v1 arm
        // (backfill) call.
        let mesh = MeshUpload {
            vertices: vec![PackedVertex::zeroed(); 2],
            indices: vec![0u32, 1],
        };
        let mut v1 = Vec::new();
        v1.extend_from_slice(MAGIC);
        v1.extend_from_slice(&1u32.to_le_bytes());
        v1.extend_from_slice(&(mesh.vertices.len() as u64).to_le_bytes());
        v1.extend_from_slice(&(mesh.indices.len() as u64).to_le_bytes());
        v1.extend_from_slice(&disk_vertex_bytes(&mesh.vertices));
        v1.extend_from_slice(bytemuck::cast_slice(&mesh.indices));

        let (decoded, id) = decode(&v1).expect("v1 must still decode");
        assert_eq!(decoded.indices, mesh.indices);
        assert_eq!(id, content_id_for_bytes(&mesh));
        let (legacy_asset, _) = decode_asset(&v1).expect("v1 asset bounds are derived");
        assert_eq!(legacy_asset.bounds.min, [0.0; 3]);
        assert_eq!(legacy_asset.bounds.max, [0.0; 3]);
        assert!(!legacy_asset.bounds.is_empty);

        let v2 = encode(&mesh, id);
        let (_, id2) = decode(&v2).expect("v2 decode");
        assert_eq!(
            id2, id,
            "backfilled id matches a fresh v2 write of the same geometry"
        );
    }

    #[test]
    fn different_geometry_never_collides_in_practice() {
        let a = MeshUpload {
            vertices: vec![PackedVertex::zeroed(); 3],
            indices: vec![0, 1, 2],
        };
        let b = MeshUpload {
            vertices: vec![PackedVertex::zeroed(); 3],
            indices: vec![0, 2, 1],
        };
        assert_ne!(content_id_for_bytes(&a), content_id_for_bytes(&b));
    }

    #[test]
    fn an_import_announces_the_written_mesh() {
        let dir = std::env::temp_dir().join(format!("mesh-import-event-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../assets/meshes/primitives/SM_Cube.fbx");
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let record = std::sync::Arc::clone(&seen);
        let _subscription = pulsar_events::subscribe_asset_updates(
            Some(plugin_editor_api::AssetKind::Mesh),
            move |event| record.lock().unwrap().push(event.path.clone()),
        );
        let native = import_model_to_native_default(&source, &dir).expect("the cube imports");
        assert!(
            seen.lock().unwrap().contains(&Some(native.clone())),
            "{native:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn uv_less_meshes_get_a_box_projection_and_real_uvs_are_kept() {
        let vertex = |position: [f32; 3], normal: [f32; 3], uv: [f32; 2]| {
            PackedVertex::from_components(position, normal, uv, [1.0, 0.0, 0.0], 1.0)
        };
        let mut bare = MeshUpload {
            vertices: vec![
                vertex([1.0, 2.0, 3.0], [0.0, 1.0, 0.0], [0.0; 2]),
                vertex([4.0, 5.0, 6.0], [0.0, 0.0, 1.0], [0.0; 2]),
            ],
            indices: vec![0, 1, 0],
        };
        ensure_uv0(&mut bare);
        assert_eq!(bare.vertices[0].tex_coords0, [1.0, 3.0]);
        assert_eq!(bare.vertices[1].tex_coords0, [4.0, 5.0]);

        let mut authored = MeshUpload {
            vertices: vec![vertex([1.0, 2.0, 3.0], [0.0, 1.0, 0.0], [0.25, 0.5])],
            indices: vec![0],
        };
        ensure_uv0(&mut authored);
        assert_eq!(authored.vertices[0].tex_coords0, [0.25, 0.5]);
    }

    #[test]
    fn default_materials_rewrite_metadata_and_keep_geometry_identity() {
        let dir = std::env::temp_dir().join(format!("mesh-default-mat-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.mesh");
        let asset = MeshAssetUpload {
            geometry: MeshUpload {
                vertices: vec![PackedVertex::zeroed(); 3],
                indices: vec![0, 1, 2],
            },
            sections: vec![MeshSection {
                first_index: 0,
                index_count: 3,
                material_slot: 0,
            }],
            material_slots: vec![MeshMaterialSlot::default()],
            bounds: MeshLocalBounds::EMPTY,
            settings: MeshAssetSettings::default(),
        };
        std::fs::write(&path, encode_asset(&asset, 7)).unwrap();
        set_default_materials(&path, &["materials/A.mat".to_owned()]).unwrap();
        let (decoded, id) = decode_asset(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(id, 7);
        assert_eq!(decoded.material_slots[0].material_asset, "materials/A.mat");
        assert_eq!(decoded.geometry.indices, vec![0, 1, 2]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn triangle_asset() -> MeshAssetUpload {
        let geometry = MeshUpload {
            vertices: vec![PackedVertex::zeroed(); 3],
            indices: vec![0, 1, 2],
        };
        MeshAssetUpload {
            bounds: MeshLocalBounds::from_geometry(&geometry).unwrap(),
            geometry,
            sections: vec![MeshSection {
                first_index: 0,
                index_count: 3,
                material_slot: 0,
            }],
            material_slots: vec![MeshMaterialSlot::default()],
            settings: MeshAssetSettings::default(),
        }
    }

    #[test]
    fn asset_settings_round_trip_and_are_read_without_the_geometry() {
        let dir = std::env::temp_dir().join(format!("mesh-settings-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.mesh");
        let asset = triangle_asset();
        // An embedded VG chunk sits after the metadata; it must survive.
        std::fs::write(&path, encode_asset_with_vgeo(&asset, 9, Some(b"vg"))).unwrap();
        assert!(!read_asset_settings(&path).virtual_geometry);

        let on = MeshAssetSettings {
            virtual_geometry: true,
            impostor: true,
            vg_fallback_error: Some(0.02),
        };
        let revision = asset_settings_revision();
        set_asset_settings(&path, on).unwrap();
        assert!(
            asset_settings_revision() > revision,
            "readers of the settings see the change"
        );
        let bytes = std::fs::read(&path).unwrap();
        let (decoded, id) = decode_asset(&bytes).unwrap();
        assert_eq!((decoded.settings, id), (on, 9));
        assert_eq!(decoded.geometry.indices, vec![0, 1, 2]);
        assert_eq!(embedded_vgeo(&bytes), Some(b"vg".as_slice()));
        assert_eq!(read_asset_settings(&path), on);

        // Editing the default materials keeps the settings.
        set_default_materials(&path, &["materials/A.mat".to_owned()]).unwrap();
        assert_eq!(read_asset_settings(&path), on);

        // Missing or foreign files read as the defaults.
        assert_eq!(
            read_asset_settings(&dir.join("missing.mesh")),
            MeshAssetSettings::default()
        );
        std::fs::write(dir.join("junk.mesh"), b"not a mesh").unwrap();
        assert_eq!(
            read_asset_settings(&dir.join("junk.mesh")),
            MeshAssetSettings::default()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn metadata_written_before_asset_settings_reads_as_defaults() {
        let asset = triangle_asset();
        let mut bytes = encode_asset(&asset, 3);
        // Rewrite the metadata as the two-element form older builds wrote.
        let old = serde_json::to_vec(&(asset.sections.as_slice(), asset.material_slots.as_slice()))
            .unwrap();
        let current_len =
            u64::from_le_bytes(bytes[HEADER_V2..HEADER_V3].try_into().unwrap()) as usize;
        let metadata_start = bytes.len() - current_len;
        bytes.truncate(metadata_start);
        bytes.extend_from_slice(&old);
        bytes[HEADER_V2..HEADER_V3].copy_from_slice(&(old.len() as u64).to_le_bytes());
        let (decoded, _) = decode_asset(&bytes).expect("legacy metadata decodes");
        assert_eq!(decoded.settings, MeshAssetSettings::default());
        assert_eq!(decoded.material_slots.len(), 1);
    }

    #[test]
    fn v5_round_trips_exact_bounds_and_vgeo() {
        let mesh = MeshUpload {
            vertices: vec![
                PackedVertex {
                    position: [-3.0, 2.0, 1.0],
                    ..PackedVertex::zeroed()
                },
                PackedVertex {
                    position: [4.0, -5.0, 8.0],
                    ..PackedVertex::zeroed()
                },
            ],
            indices: vec![0, 1],
        };
        let asset = MeshAssetUpload {
            bounds: MeshLocalBounds::from_geometry(&mesh).unwrap(),
            settings: MeshAssetSettings::default(),
            geometry: mesh,
            sections: vec![],
            material_slots: vec![],
        };
        let bytes = encode_asset_with_vgeo(&asset, 123, Some(b"vg"));
        assert_eq!(
            u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            VERSION_WITH_BOUNDS
        );
        let (decoded, id) = decode_asset(&bytes).unwrap();
        assert_eq!(id, 123);
        assert_eq!(
            decoded.bounds,
            MeshLocalBounds {
                min: [-3.0, -5.0, 1.0],
                max: [4.0, 2.0, 8.0],
                is_empty: false
            }
        );
        assert_eq!(embedded_vgeo(&bytes), Some(b"vg".as_slice()));
    }

    #[test]
    fn v5_rejects_malformed_bounds_and_legacy_derives_bounds() {
        let mesh = MeshUpload {
            vertices: vec![PackedVertex {
                position: [1.0, 2.0, 3.0],
                ..PackedVertex::zeroed()
            }],
            indices: vec![],
        };
        let asset = MeshAssetUpload {
            bounds: MeshLocalBounds::from_geometry(&mesh).unwrap(),
            settings: MeshAssetSettings::default(),
            geometry: mesh,
            sections: vec![],
            material_slots: vec![],
        };
        let bytes = encode_asset(&asset, 9);
        let mut malformed = bytes.clone();
        malformed[HEADER_V4] = 2; // unknown empty flag
        assert!(decode_asset(&malformed).is_none());
        let mut contradictory_nonempty = bytes.clone();
        contradictory_nonempty[HEADER_V4] = 1;
        assert!(decode_asset(&contradictory_nonempty).is_none());
        assert!(embedded_vgeo(&contradictory_nonempty).is_none());

        let empty_asset = MeshAssetUpload {
            geometry: MeshUpload {
                vertices: vec![],
                indices: vec![],
            },
            sections: vec![],
            material_slots: vec![],
            bounds: MeshLocalBounds::EMPTY,
            settings: MeshAssetSettings::default(),
        };
        let mut contradictory_empty = encode_asset(&empty_asset, 10);
        contradictory_empty[HEADER_V4] = 0;
        assert!(decode_asset(&contradictory_empty).is_none());
        assert!(embedded_vgeo(&contradictory_empty).is_none());

        let mut legacy = encode(&asset.geometry, 9);
        legacy[4..8].copy_from_slice(&VERSION.to_le_bytes());
        // Geometry-only v2 header is 40 bytes; decode supplies transient bounds.
        let (decoded, _) = decode_asset(&legacy).unwrap();
        assert_eq!(decoded.bounds.min, [1.0, 2.0, 3.0]);
        assert_eq!(decoded.bounds.max, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn v3_and_v4_derive_bounds_and_v4_keeps_embedded_vgeo() {
        let geometry = MeshUpload {
            vertices: vec![
                PackedVertex {
                    position: [-2.0, 1.0, 3.0],
                    ..PackedVertex::zeroed()
                },
                PackedVertex {
                    position: [5.0, 7.0, -4.0],
                    ..PackedVertex::zeroed()
                },
            ],
            indices: vec![0, 1],
        };
        let asset = MeshAssetUpload {
            bounds: MeshLocalBounds::from_geometry(&geometry).unwrap(),
            settings: MeshAssetSettings::default(),
            geometry,
            sections: vec![MeshSection {
                first_index: 0,
                index_count: 2,
                material_slot: 0,
            }],
            material_slots: vec![MeshMaterialSlot {
                name: "legacy slot".into(),
                ..MeshMaterialSlot::default()
            }],
        };
        let v5 = encode_asset_with_vgeo(&asset, 17, Some(b"legacy-vgeo"));

        let mut v4 = v5.clone();
        v4.drain(HEADER_V4..HEADER_V5);
        v4[4..8].copy_from_slice(&VERSION_WITH_VGEO.to_le_bytes());
        let (decoded_v4, _) = decode_asset(&v4).unwrap();
        assert_eq!(decoded_v4.bounds, asset.bounds);
        assert_eq!(decoded_v4.material_slots, asset.material_slots);
        assert_eq!(embedded_vgeo(&v4), Some(b"legacy-vgeo".as_slice()));

        let mut v3 = encode_asset(&asset, 17);
        v3.drain(HEADER_V4..HEADER_V5);
        v3.drain(HEADER_V3..HEADER_V4);
        v3[4..8].copy_from_slice(&VERSION_WITH_SECTIONS.to_le_bytes());
        let (decoded_v3, _) = decode_asset(&v3).unwrap();
        assert_eq!(decoded_v3.bounds, asset.bounds);
        assert_eq!(decoded_v3.sections, asset.sections);
        assert_eq!(decoded_v3.material_slots, asset.material_slots);
        assert!(embedded_vgeo(&v3).is_none());
    }
}
