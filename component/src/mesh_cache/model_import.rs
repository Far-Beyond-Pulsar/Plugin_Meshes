//! Making and rewriting a native mesh asset: a source model converted, its
//! options, and the metadata and virtual geometry an editor writes into a file.

use super::*;

use std::any::Any;

pub use asset_import::options::{ImportField, OptionsSchema};
use pulsar_reflection::RUNTIME_TYPE_REGISTRY;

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

/// The import options offered for source extension `ext` (no leading dot).
/// They are the ones an import acts on ([`crate::import::settings::fields`]):
/// the format loaders advertise more (worker threads, texture size, ...), but
/// nothing between the file and the native mesh reads those.
/// `None` if the format isn't importable.
pub fn options_schema(ext: &str) -> Option<OptionsSchema> {
    let ext = ext.to_ascii_lowercase();
    is_importable_model(&ext).then(|| OptionsSchema {
        fields: crate::import::settings::fields(&ext),
    })
}

/// Whether `ext` (without leading dot) is a source model format we import.
pub fn is_importable_model(ext: &str) -> bool {
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "fbx" | "obj" | "gltf" | "glb" | "usd" | "usda" | "usdc" | "usdz" | "bvh"
    )
}

/// Serialize a mesh with an optional baked virtual-geometry payload. The
/// classic geometry, sections and material metadata remain equivalent to a
/// normal mesh; the VG payload is a separate trailing
/// chunk and can be discarded/rebuilt without reimporting the source model.
pub fn encode_asset_with_vgeo(
    asset: &MeshAssetUpload,
    content_id: u128,
    vgeo: Option<&[u8]>,
) -> Vec<u8> {
    file::encode(&asset.into(), content_id, vgeo.unwrap_or_default())
}

/// Borrow the embedded VG chunk from a `.mesh` (v4 or later), if present and the
/// enclosing asset has a valid structure. Legacy mesh formats have no chunk.
pub fn embedded_vgeo(bytes: &[u8]) -> Option<&[u8]> {
    let layout = Layout::parse(bytes)?;
    if layout.version < VERSION_WITH_VGEO || layout.end != bytes.len() as u64 {
        return None;
    }
    Some(&bytes[layout.vgeo_start as usize..])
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
    let layout = Layout::read(file)?;
    let len = layout.end - layout.vgeo_start;
    (len > 0).then_some((layout.content_id?, len, layout.vgeo_start))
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
    let (asset, stored_id) =
        open_asset(path).ok_or_else(|| format!("{} is not a valid native mesh", path.display()))?;
    if stored_id != content_id {
        return Err(format!(
            "{} changed while its VG data was being built",
            path.display()
        ));
    }
    let (len, mut vgeo) = (vgeo.len() as u64, vgeo);
    file::replace(path, &(&asset).into(), stored_id, &mut vgeo, len)?;
    prime_content_id_cache(path, stored_id);
    Ok(())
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
    let defaults = options_schema(ext)
        .unwrap_or_default()
        .fields
        .into_iter()
        .map(|field| (field.key, field.default))
        .collect();
    option_values_from_json(&serde_json::Value::Object(defaults)).unwrap_or_default()
}

pub(crate) fn mesh_asset_from_converted_scene(
    mut scene: helio_asset_compat::ConvertedScene,
) -> Option<MeshAssetUpload> {
    let mut material_slots: Vec<_> = (0..scene.materials.len())
        .map(|index| material_slot(&scene.materials, &scene.material_sources, index))
        .collect();

    let sectioned = scene.sectioned_mesh.take()?;
    sectioned_asset(sectioned, &mut material_slots)
}

/// The mesh material slot for source material `index`.
fn material_slot(
    materials: &[helio_asset_compat::ConvertedMaterial],
    sources: &[helio_asset_compat::MaterialSource],
    index: usize,
) -> MeshMaterialSlot {
    MeshMaterialSlot {
        source_material: Some(index as u32),
        name: sources
            .get(index)
            .map(|source| source.name.trim())
            .filter(|name| !name.is_empty())
            .map_or_else(|| format!("Material {}", index + 1), str::to_owned),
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
                vertex_colors: material.gpu.flags & helio_mats::FLAG_VERTEX_COLOR != 0,
            })
            .unwrap_or_default(),
    }
}

/// What a section without a source material looks like: its vertex colours, if
/// it has any.
fn unbound_surface(tinted: bool) -> ImportedSurfaceMaterial {
    ImportedSurfaceMaterial {
        vertex_colors: tinted,
        ..Default::default()
    }
}

/// One mesh of a scene that has several, as its own asset: only the materials
/// its sections use are slots, in order of first use. Returns the asset and
/// the source material index of each slot (`None` for a section with no
/// material).
pub(crate) fn mesh_asset_from_part(
    scene: &helio_asset_compat::ConvertedScene,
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
            Some(index) => material_slot(&scene.materials, &scene.material_sources, *index),
            None => MeshMaterialSlot {
                source_material: None,
                name: format!("Material {}", position + 1),
                surface: unbound_surface(
                    part.sections
                        .iter()
                        .any(|section| section.material_index.is_none() && section.tinted),
                ),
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
                tinted: section.tinted,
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
                    surface: unbound_surface(imported.tinted),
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
    helio_mesh_api::mark_facets(&mut geometry);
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

/// Open the `.mesh` at `path`, apply `edit` to its metadata, and replace
/// the file atomically, keeping its geometry, content id and embedded VG.
fn rewrite_metadata(path: &Path, edit: impl FnOnce(&mut MeshAssetFile)) -> Result<(), String> {
    use std::io::{Read, Seek, SeekFrom};
    let (mut asset, id) =
        open_asset(path).ok_or_else(|| format!("{} is not a valid .mesh", path.display()))?;
    edit(&mut asset);
    let mut old = engine_fs::virtual_fs::open_read(path)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    let (len, start) = vgeo_chunk(&mut *old).map_or((0, 0), |(_, len, start)| (len, start));
    old.seek(SeekFrom::Start(start))
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    file::replace(path, &(&asset).into(), id, &mut old.take(len), len)?;
    prime_content_id_cache(path, id);
    pulsar_events::publish_asset_updated(
        pulsar_events::AssetUpdated::new(plugin_editor_api::AssetKind::Mesh).with_path(path),
    );
    Ok(())
}

/// Which of `slots`, those of an earlier import, is the slot of source material
/// `source` named `name`: the one with that name, for the modelling program may have
/// put the materials in another order; by its place in the source only where the
/// source gave no name, or gave the earlier slot none.
pub(crate) fn previous_slot<'a, T>(
    slots: &'a [T],
    source: Option<u32>,
    name: &str,
    key: impl Fn(&T) -> (Option<u32>, &str),
) -> Option<&'a T> {
    // The names slots get here when the source has none.
    let unnamed = |source: Option<u32>, name: &str| {
        name.is_empty()
            || source.is_some_and(|index| name == format!("Material {}", index + 1))
            || name
                .strip_prefix("Material Slot ")
                .is_some_and(|number| number.parse::<u32>().is_ok())
    };
    let at_its_place = |slot: &&T| source.is_some() && key(slot).0 == source;
    let named = || slots.iter().filter(|slot| key(slot).1 == name);
    let by_name = || named().find(at_its_place).or_else(|| named().next());
    if unnamed(source, name) {
        slots.iter().find(at_its_place).or_else(by_name)
    } else {
        by_name().or_else(|| {
            let mut slots = slots.iter().filter(at_its_place);
            slots.find(|slot| unnamed(source, key(slot).1))
        })
    }
}

/// A reimport rewrites the `.mesh`; keep the default materials and asset
/// settings authored on the previous version ([`previous_slot`]). A first import starts with
/// [`MeshAssetSettings::for_import`].
fn carry_over_authored_metadata(native: &Path, upload: &mut MeshAssetUpload) {
    let Some((_, previous_slots, settings)) = read_metadata(native) else {
        upload.settings = MeshAssetSettings::for_import(upload);
        return;
    };
    upload.settings = settings;
    for slot in &mut upload.material_slots {
        let old = previous_slot(&previous_slots, slot.source_material, &slot.name, |old| {
            (old.source_material, &old.name)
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
    load_import_scene(source, values, false)
}

/// [`load_model_scene`], keeping a mesh drawn several times as one part with a
/// list of placements when `keep_instances`
/// (`helio_asset_compat::LoadConfig::keep_instances`): such a scene has no
/// sectioned mesh.
pub fn load_import_scene(
    source: &Path,
    values: &HashMap<String, Box<dyn Any + Send>>,
    keep_instances: bool,
) -> Result<helio_asset_compat::ConvertedScene, String> {
    let mut ov = option_values_from_hashmap(values);
    // The loader normally returns one mesh per primitive; merged conversion
    // bakes node transforms and emits a section table grouped by source
    // material.
    ov.set("merge_meshes", helio_asset_compat::OptionValue::Bool(true));
    ov.set(
        helio_asset_compat::KEEP_INSTANCES,
        helio_asset_compat::OptionValue::Bool(keep_instances),
    );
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
    let mut scene = helio_asset_compat::load_scene_file_with_values(load.path(), &ov)
        .map_err(|e| format!("import conversion failed: {e}"))?;
    let materials = scene.material_sources.iter_mut();
    for image in materials.flat_map(|material| &mut material.images) {
        image.path = load.source_of(&image.path);
    }
    Ok(scene)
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
    /// Index of the [`helio_asset_compat::ConvertedScene::parts`] entry.
    pub part: usize,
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
    // A scene with instances baked has a part per placement, so thousands.
    let mut taken = std::collections::HashSet::new();
    for (index, part) in scene.parts.iter().enumerate() {
        let Some((mut upload, source_materials)) = mesh_asset_from_part(scene, part) else {
            continue;
        };
        weld_vertices(&mut upload.geometry);
        let mut file = format!("{stem}_{}", sanitize_file_name(&part.name));
        // Distinct meshes can share a name; the file must not.
        let mut suffix = 1;
        while !taken.insert(file.clone()) {
            suffix += 1;
            file = format!("{stem}_{}_{suffix}", sanitize_file_name(&part.name));
        }
        let path = write_mesh_asset(upload, &dir.join(format!("{file}.mesh")))?;
        written.push(WrittenPart {
            part: index,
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
    let (upload, _) =
        mesh_asset_from_part(scene, part).ok_or_else(|| "mesh part has no geometry".to_string())?;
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
    helio_mesh_api::mark_facets(&mut upload.geometry);
    let content_id = content_id_for_bytes(&upload.geometry);
    // A generated mesh's folder may not exist yet.
    if let Some(folder) = native.parent() {
        engine_fs::virtual_fs::create_dir_all(folder)
            .map_err(|e| format!("create {}: {e}", folder.display()))?;
    }
    file::replace(
        native,
        &(&upload).into(),
        content_id,
        &mut std::io::empty(),
        0,
    )?;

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

    #[test]
    fn a_slot_is_found_by_its_name_and_by_its_place_only_without_one() {
        type Slot = (Option<u32>, &'static str);
        let found = |slots: &[Slot], source, name: &str| {
            previous_slot(slots, source, name, |slot| (slot.0, slot.1)).copied()
        };
        let named = [(Some(0), "Wood"), (Some(1), "Metal"), (Some(2), "Wood")];
        assert_eq!(found(&named, Some(0), "Metal"), Some(named[1]));
        assert_eq!(found(&named, Some(2), "Wood"), Some(named[2]));
        assert_eq!(found(&named, Some(1), "Wood"), Some(named[0]));
        // Another material took its place.
        assert_eq!(found(&named, Some(0), "Glass"), None);
        assert_eq!(found(&named, Some(1), "Material 2"), Some(named[1]));
        // An import from before slots had the source's names.
        let old = [(Some(0), "Material 1"), (Some(1), "Material 2")];
        assert_eq!(found(&old, Some(1), "Metal"), Some(old[1]));
        // Sections without a material.
        let none = [(None, "Material 1"), (None, "Material 2")];
        assert_eq!(found(&none, None, "Material 2"), Some(none[1]));
        assert_eq!(found(&none, None, "Material 3"), None);
    }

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
        let slot = material_slot(&[leaf], &[], 0);
        assert!(slot.surface.double_sided);
        assert_eq!(slot.surface.alpha_cutoff, Some(0.3));
        let bark = helio_asset_compat::ConvertedMaterial {
            gpu: helio_mats::GpuMaterial::zeroed(),
            metallic_factor: 0.0,
            textures: Default::default(),
        };
        let slot = material_slot(&[bark], &[], 0);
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
                vertices: vec![PackedVertex::default(); 3],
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
            let mut vertex = PackedVertex::default();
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

    /// The options per format, spelled out: one more appears only on purpose,
    /// once the import does something with it.
    #[test]
    fn only_options_the_import_acts_on_are_offered() {
        let shared = [
            "up_axis",
            "combine_meshes",
            "keep_instances",
            "plant",
            "normal_map_convention",
            "specular_texture",
            "vertex_colors",
            "emissive_strength",
            "flip_uv_v",
            "repair_stretched_uvs",
            "import_animations",
            "rig_node_animations",
        ];
        let cases = [
            ("fbx", Some("unit_scale")),
            ("GLTF", Some("import_scale")),
            ("glb", Some("import_scale")),
            ("obj", Some("import_scale")),
            ("usda", None),
        ];
        for (ext, scale) in cases {
            let fields = options_schema(ext).expect(ext).fields;
            let keys: Vec<&str> = fields.iter().map(|f| f.key.as_str()).collect();
            let usd = ext.starts_with("usd");
            let expected: Vec<&str> = scale
                .into_iter()
                .chain(shared.into_iter().filter(|key| match *key {
                    "keep_instances" | "plant" => usd,
                    "import_animations" => ext != "obj",
                    _ => true,
                }))
                .collect();
            assert_eq!(keys, expected, ".{ext}");
            for field in &fields {
                assert_eq!(field.check(&field.default).as_ref(), Ok(&field.default));
            }
            // What an import uses when nobody chose.
            let defaults = resolve_options(Path::new("none.mesh"), ext);
            assert_eq!(defaults.len(), fields.len(), ".{ext}");
        }
        for (ext, axis) in [("fbx", "Y"), ("usda", "Auto")] {
            let fields = options_schema(ext).expect(ext).fields;
            let up = fields.iter().find(|field| field.key == "up_axis");
            assert_eq!(up.expect("up_axis").default, axis, ".{ext}");
        }
        let motion = options_schema("bvh").expect("bvh");
        assert!(motion.fields.is_empty(), "a motion file has no mesh");
        assert_eq!(options_schema("png"), None);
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
            vertices: vec![PackedVertex::default(); 3],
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
            vertices: vec![PackedVertex::default(); 2],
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
            vertices: vec![PackedVertex::default(); 3],
            indices: vec![0, 1, 2],
        };
        let b = MeshUpload {
            vertices: vec![PackedVertex::default(); 3],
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
                vertices: vec![PackedVertex::default(); 3],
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
            vertices: vec![PackedVertex::default(); 3],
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
    fn a_first_import_turns_virtual_geometry_on_where_it_pays() {
        let with = |triangles: usize, alpha: f32| {
            let mut asset = triangle_asset();
            asset.geometry.indices = [0, 1, 2].repeat(triangles);
            asset.sections[0].index_count = asset.geometry.indices.len() as u32;
            asset.material_slots[0].surface.alpha = alpha;
            asset
        };
        let dir = std::env::temp_dir().join(format!("mesh-vg-import-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let imported = |name: &str, asset| {
            let path = write_mesh_asset(asset, &dir.join(name)).unwrap();
            read_asset_settings(&path).virtual_geometry
        };
        let dense = VG_IMPORT_MIN_TRIANGLES;
        assert!(imported("dense.mesh", with(dense, 1.0)));
        assert!(!imported("small.mesh", with(dense - 1, 1.0)));
        assert!(!imported("glass.mesh", with(dense, 0.5)));

        // A reimport keeps what the asset says, whatever the import would choose.
        set_asset_settings(&dir.join("dense.mesh"), MeshAssetSettings::default()).unwrap();
        assert!(!imported("dense.mesh", with(dense * 2, 1.0)));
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
    fn the_current_version_round_trips_exact_bounds_and_vgeo() {
        let mesh = MeshUpload {
            vertices: vec![
                PackedVertex {
                    position: [-3.0, 2.0, 1.0],
                    ..PackedVertex::default()
                },
                PackedVertex {
                    position: [4.0, -5.0, 8.0],
                    ..PackedVertex::default()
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
            VERSION_MAPPABLE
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
                ..PackedVertex::default()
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

    /// The current file `bytes` as version 6 stored it.
    fn as_v6(bytes: &[u8]) -> Vec<u8> {
        let layout = Layout::parse(bytes).unwrap();
        let (asset, _) = decode_asset(bytes).unwrap();
        let mut v6 = bytes[..HEADER_V6].to_vec();
        v6[4..8].copy_from_slice(&VERSION_WITHOUT_COLORS.to_le_bytes());
        for vertex in &asset.geometry.vertices {
            v6.extend_from_slice(&bytemuck::bytes_of(vertex)[..32]);
        }
        v6.extend_from_slice(&bytes[layout.index_start as usize..]);
        v6
    }

    /// A version 6 file has no colours: it reads as unpainted, whatever else it
    /// holds stays, and a rewrite of it is the file as written today.
    #[test]
    fn a_version_6_file_reads_as_unpainted_and_is_rewritten() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.mesh");
        let mut asset = triangle_asset();
        for (at, vertex) in asset.geometry.vertices.iter_mut().enumerate() {
            vertex.position = [at as f32, 1.0, 2.0];
            vertex.tex_coords0 = [0.5, at as f32];
            vertex.set_lightmap_uv([0.25, -3.0]);
        }
        asset.bounds = MeshLocalBounds::from_geometry(&asset.geometry).unwrap();
        let id = content_id_for_bytes(&asset.geometry);
        let current = encode_asset_with_vgeo(&asset, id, Some(b"clusters"));
        std::fs::write(&path, as_v6(&current)).unwrap();
        assert!(map_asset(&path).is_none());
        let (read, read_id) = open_asset(&path).unwrap();
        assert_eq!(read_id, id);
        assert_eq!(&*read.vertices, &asset.geometry.vertices[..]);
        assert_eq!(upgrade_asset(&path), Ok(true));
        assert_eq!(std::fs::read(&path).unwrap(), current);

        // Painting it is another geometry, and the file keeps the paint.
        asset.geometry.vertices[1].set_linear_color([1.0, 0.0, 0.5, 0.25]);
        let painted = content_id_for_bytes(&asset.geometry);
        assert_ne!(painted, id);
        std::fs::write(&path, encode_asset(&asset, painted)).unwrap();
        let (mapped, _) = open_asset(&path).unwrap();
        assert!(mapped.vertices.is_mapped());
        assert_eq!(&*mapped.vertices, &asset.geometry.vertices[..]);
    }

    /// Files written before facets hold none: they are found when one is read,
    /// the mesh stays the same geometry to everything that knows it by its id,
    /// and a file written today is taken as it is.
    #[test]
    fn an_older_file_gets_its_facets_when_it_is_read() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.mesh");
        // Two faces that meet at a right angle, a triangle each.
        let corner = |p: [f32; 3], n: [f32; 3]| {
            PackedVertex::from_components(p, n, [0.0; 2], [1.0, 0.0, 0.0], 1.0)
        };
        let (up, front) = ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
        let mut asset = triangle_asset();
        asset.geometry.vertices = vec![
            corner([0.0; 3], up),
            corner([1.0, 0.0, 0.0], up),
            corner([0.0, 0.0, -1.0], up),
            corner([1.0, 0.0, 0.0], front),
            corner([0.0; 3], front),
            corner([0.0, -1.0, 0.0], front),
        ];
        asset.geometry.indices = (0..6).collect();
        asset.bounds = MeshLocalBounds::from_geometry(&asset.geometry).unwrap();
        let mut marked = asset.geometry.clone();
        helio_mesh_api::mark_facets(&mut marked);
        assert!(marked.vertices.iter().all(|v| v.facet() != 0));
        let id = content_id_for_bytes(&asset.geometry);
        assert_eq!(content_id_for_bytes(&marked), id);

        let plain = encode_asset(&asset, id);
        for old in [as_v5(&plain), as_v6(&plain)] {
            std::fs::write(&path, old).unwrap();
            let (read, read_id) = open_asset(&path).unwrap();
            assert_eq!(read_id, id);
            assert_eq!(&*read.vertices, &marked.vertices[..]);
        }
        std::fs::write(&path, plain).unwrap();
        let (read, _) = open_asset(&path).unwrap();
        assert_eq!(&*read.vertices, &asset.geometry.vertices[..]);
    }

    /// The current file `bytes` as version 5 stored it.
    fn as_v5(bytes: &[u8]) -> Vec<u8> {
        let layout = Layout::parse(bytes).unwrap();
        let (asset, _) = decode_asset(bytes).unwrap();
        let mut v5 = bytes[..HEADER_V5].to_vec();
        v5[4..8].copy_from_slice(&VERSION_WITH_BOUNDS.to_le_bytes());
        v5.extend(disk_vertex_bytes(&asset.geometry.vertices));
        v5.extend_from_slice(&bytes[layout.index_start as usize..]);
        v5
    }

    /// An older file is converted once, into the project's cache, and mapped
    /// from there; the file itself is not touched. A changed file is converted
    /// again.
    #[test]
    fn an_older_mesh_is_mapped_from_the_cache_and_its_file_stays() {
        let dir = std::env::temp_dir().join(format!("mesh-converted-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.mesh");
        let mut asset = triangle_asset();
        let first = asset.geometry.vertices[0];
        asset.geometry.vertices.resize(40_000, first);
        for (at, vertex) in asset.geometry.vertices.iter_mut().enumerate() {
            vertex.position = [at as f32, 1.0, 2.0];
            vertex.tex_coords0 = [0.5, at as f32];
            vertex.set_bitangent_sign(-1.0);
        }
        asset.bounds = MeshLocalBounds::from_geometry(&asset.geometry).unwrap();
        let old = as_v5(&encode_asset_with_vgeo(&asset, 9, Some(b"clusters")));
        std::fs::write(&path, &old).unwrap();
        assert!(open_converted(&dir.join("none.mesh")).is_none());

        pulsar_scenedb::set_derived_cache_dir(Some(dir.join("derived")));
        for _ in 0..2 {
            let (mesh, id) = crate::mesh_files::open_mesh_asset(&path).unwrap();
            assert_eq!(id, 9);
            assert!(mesh.vertices.is_mapped());
            assert!(mesh.indices.is_mapped());
            assert_eq!(&*mesh.vertices, &asset.geometry.vertices[..]);
            assert_eq!(&*mesh.indices, &asset.geometry.indices[..]);
            assert_eq!(mesh.sections, asset.sections);
            assert_eq!(mesh.bounds, asset.bounds);
        }
        assert_eq!(pulsar_scenedb::derived_stats().misses, 1);
        assert_eq!(std::fs::read(&path).unwrap(), old);

        asset.geometry.vertices.push(first);
        let changed = as_v5(&encode_asset_with_vgeo(&asset, 10, None));
        std::fs::write(&path, changed).unwrap();
        let (mesh, id) = crate::mesh_files::open_mesh_asset(&path).unwrap();
        assert_eq!((id, mesh.vertices.len()), (10, 40_001));
        drop(mesh);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A placed mesh reads the file: a rewrite of it (settings, cluster data, a
    /// reimport) leaves what is already loaded as it was, and an older file
    /// becomes mappable without losing anything.
    #[test]
    fn a_mapped_mesh_is_the_file_and_the_file_can_be_replaced_under_it() {
        let dir = std::env::temp_dir().join(format!("mesh-mapped-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.mesh");
        let mut asset = triangle_asset();
        // A reimport finds the authored slot by its name.
        asset.material_slots[0].name = "bark".into();
        for (at, vertex) in asset.geometry.vertices.iter_mut().enumerate() {
            vertex.position = [at as f32, 1.0, 2.0];
            vertex.tex_coords0 = [0.5, at as f32];
            vertex.set_lightmap_uv([0.25, 1.0]);
            vertex.set_bitangent_sign(-1.0);
        }
        asset.bounds = MeshLocalBounds::from_geometry(&asset.geometry).unwrap();
        let current = encode_asset_with_vgeo(&asset, 9, Some(b"clusters"));
        std::fs::write(&path, as_v5(&current)).unwrap();
        assert!(map_asset(&path).is_none(), "version 5 is read into memory");
        let (read, id) = open_asset(&path).unwrap();
        assert_eq!(id, 9);
        assert!(!read.vertices.is_mapped());

        assert_eq!(upgrade_asset(&path), Ok(true));
        assert_eq!(upgrade_asset(&path), Ok(false));
        assert_eq!(std::fs::read(&path).unwrap(), current);
        let (mapped, id) = open_asset(&path).unwrap();
        assert_eq!(id, 9);
        assert!(mapped.vertices.is_mapped());
        assert!(mapped.indices.is_mapped());
        assert_eq!(mapped.vertices, read.vertices);
        assert_eq!(&*mapped.vertices, &asset.geometry.vertices[..]);
        assert_eq!(&*mapped.indices, &asset.geometry.indices[..]);
        assert_eq!(mapped.bounds, asset.bounds);

        set_default_materials(&path, &["materials/A.mat".to_owned()]).unwrap();
        write_embedded_vgeo(&path, 9, b"other clusters").unwrap();
        let mut reimported = triangle_asset();
        reimported.material_slots[0].name = "bark".into();
        reimported.geometry.vertices[0].position = [8.0; 3];
        reimported.bounds = MeshLocalBounds::from_geometry(&reimported.geometry).unwrap();
        write_mesh_asset(reimported, &path).unwrap();
        // A plain write over it (a sync, a paste) as well.
        let bytes = std::fs::read(&path).unwrap();
        engine_fs::virtual_fs::write_file(&path, &bytes).unwrap();

        assert_eq!(&*mapped.vertices, &asset.geometry.vertices[..]);
        let (new, _) = open_asset(&path).unwrap();
        assert_eq!(new.vertices[0].position, [8.0; 3]);
        assert_eq!(new.material_slots[0].material_asset, "materials/A.mat");
        assert!(
            std::fs::read_dir(&dir).unwrap().count() == 1,
            "no temporary file is left"
        );
        drop((mapped, new));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v3_and_v4_derive_bounds_and_v4_keeps_embedded_vgeo() {
        let geometry = MeshUpload {
            vertices: vec![
                PackedVertex {
                    position: [-2.0, 1.0, 3.0],
                    // The sign of 1 in its last byte: the old formats keep a sign.
                    tangent: 127 << 24,
                    ..PackedVertex::default()
                },
                PackedVertex {
                    position: [5.0, 7.0, -4.0],
                    // The sign of 1 in its last byte: the old formats keep a sign.
                    tangent: 127 << 24,
                    ..PackedVertex::default()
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
        let v5 = as_v5(&encode_asset_with_vgeo(&asset, 17, Some(b"legacy-vgeo")));
        let (decoded_v5, id) = decode_asset(&v5).unwrap();
        assert_eq!((decoded_v5.bounds, id), (asset.bounds, 17));
        assert_eq!(decoded_v5.geometry.vertices, asset.geometry.vertices);
        assert_eq!(embedded_vgeo(&v5), Some(b"legacy-vgeo".as_slice()));

        let mut v4 = v5.clone();
        v4.drain(HEADER_V4..HEADER_V5);
        v4[4..8].copy_from_slice(&VERSION_WITH_VGEO.to_le_bytes());
        let (decoded_v4, _) = decode_asset(&v4).unwrap();
        assert_eq!(decoded_v4.bounds, asset.bounds);
        assert_eq!(decoded_v4.material_slots, asset.material_slots);
        assert_eq!(embedded_vgeo(&v4), Some(b"legacy-vgeo".as_slice()));

        let mut v3 = as_v5(&encode_asset(&asset, 17));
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
