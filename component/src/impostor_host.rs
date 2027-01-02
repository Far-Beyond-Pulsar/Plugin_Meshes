//! The CPU side of mesh impostors for a host: which meshes with `impostor`
//! set need an atlas, loading it as a background task, handing it to the
//! renderer's [`ImpostorRuntime`], and publishing which are ready to the GPU.
//!
//! ```text
//! host frame          ImpostorHost::sync(world)
//!                       - StaticMeshComponent change journal -> the instances
//!                         with an atlas wanted, by [`impostor_key`]
//!                       - per wanted key: load its stored atlas (a
//!                         `helio_tasks` job, shared by every renderer), then
//!                         ImpostorRuntime::insert
//!                       - none stored, in the editor: have it prepared
//!                         (`impostor_prepare`, on the preparation thread),
//!                         then load it
//!                       - keys nobody wants any more leave the runtime
//!                       - what cannot be done goes to the Problems panel
//!                         (`impostor_findings`)
//! scene derivations   ImpostorReadyPublisher -> `impostor_ready`
//!                     VirtualGeometryInstances -> the representation rows
//! graph passes        cull, march into the G-buffer (helio-pass-impostor)
//! ```
//!
//! An atlas is of one geometry with one set of slot materials: the
//! [`impostor_key`] covers the geometry, what the slots name, and the baker;
//! not what a material asset holds. It is baked once and kept beside the mesh
//! ([`crate::impostor_store`]), from where it ships with it. A shipped game
//! has no code that bakes one. Until a mesh's atlas is resident its instances
//! draw their geometry.
//!
//! What the atlases cost and how long they took is published as frame
//! statistics ([`ImpostorHost::report`]), a Memory Explorer table
//! ([`memory_rows`]) and video memory claims ([`vram_claims`]).

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

#[cfg(any(feature = "prepare", test))]
use glam::Vec3;
#[cfg(feature = "prepare")]
use glam::{Vec2, Vec4};
use helio_core::{SceneDerivation, SceneDerivationContext, SceneDerivationOutput};
use helio_impostor_bake::BakeOptions;
use helio_impostor_format::{FORMAT_VERSION, Identity, Impostor, ImpostorDesc};
use helio_mats::asset::MaterialInputs;
use helio_mats::instance::MaterialInstanceComponent;
use helio_pass_impostor::{
    AtlasMap, AtlasTexels, ImpostorBakeSettings, TexelFormat, coarsest_base,
};
use helio_pass_impostor::{AtlasSource, ImpostorRuntime};
use pulsar_scenedb::{
    ChangeCursor, ChangeRead, ComponentChange, ComponentChangeKind, Entity, World,
};

use crate::components::StaticMeshComponent;
use crate::components::StaticMeshMaterialSlot;
use crate::impostor_findings::{self as findings, Note};
use crate::impostor_materials::{inputs, signature, slot_inputs};
use crate::impostor_owned::Owned;
use crate::impostor_residency as residency;
use crate::impostor_store::{Store, place};
use crate::virtual_geometry_instances::{IMPOSTOR_READY_KEY, IMPOSTOR_READY_ROW_BYTES, Output};

/// Bumps whenever the same mesh and surfaces would bake differently.
pub(crate) const BAKE_REVISION: u32 = 6;

/// What the identity of a mesh that glows is made of besides: an atlas of one
/// holds its emission. Meshes that do not glow keep the identity they had.
const EMISSION_KEY: &[u8] = b"emission";

/// Whether `slot` draws a surface of its own (it names no material) that
/// gives off light. A material says so itself ([`fingerprint`]).
fn own_surface_glows(slot: &StaticMeshMaterialSlot) -> bool {
    match slot.surface_override {
        Some(surface) => surface.glows(),
        None => slot.effective_material_asset().trim().is_empty() && slot.imported_surface.glows(),
    }
}

/// The least opacity a slot may have in an atlas.
pub(crate) const OPAQUE_ALPHA: f32 = 0.999;

/// How long a mesh's materials may take to load before it is given up.
const MATERIALS_WAIT: Duration = Duration::from_secs(120);

/// How often the resolutions held are planned again.
const PLAN_INTERVAL: Duration = Duration::from_millis(250);

/// What a shipped game, which prepares nothing, says of a missing atlas.
const NOT_PREPARED: &str =
    "no current atlas came with this mesh; open it in the editor and package again";

/// Whether `mesh` is to have an impostor, and may: rigid, opaque, with its
/// geometry bound.
fn eligible(mesh: &StaticMeshComponent) -> bool {
    mesh.impostor
        && !mesh.cut_away
        && mesh.source_key().0 != 0
        && !mesh.source_vertices().is_empty()
        && mesh.source_indices().len() >= 3
        && !helio::Movability::from(mesh.movability).can_deform()
        && mesh.material_slots.slots.iter().all(|slot| {
            slot.surface_override
                .as_ref()
                .unwrap_or(&slot.imported_surface)
                .alpha
                >= OPAQUE_ALPHA
        })
}

/// The identity of the atlas `mesh` wants: its full geometry, its sections
/// and slot surfaces, the baker, and the file it belongs to. `None` when it
/// wants none.
pub fn impostor_key(mesh: &StaticMeshComponent) -> Option<u128> {
    identity(mesh).map(|identity| identity.content)
}

/// [`impostor_key`], with the part of it a shipped game checks.
pub(crate) fn identity(mesh: &StaticMeshComponent) -> Option<Identity> {
    if !eligible(mesh) {
        return None;
    }
    let slots: Vec<_> = mesh
        .material_slots
        .slots
        .iter()
        .map(|slot| {
            (
                slot.effective_material_asset(),
                slot.surface_override.unwrap_or(slot.imported_surface),
            )
        })
        .collect();
    let sections: Vec<_> = mesh
        .source_sections()
        .iter()
        .map(|s| (s.first_index, s.index_count, s.material_slot))
        .collect();
    let shape = serde_json::to_vec(&(
        mesh.source_key().0.to_le_bytes(),
        sections,
        BAKE_REVISION,
        FORMAT_VERSION,
    ))
    .ok()?;
    let shape = twox_hash::XxHash3_128::oneshot(&shape).max(1);
    let mut content = serde_json::to_vec(&(shape.to_le_bytes(), slots, place(mesh))).ok()?;
    // A slot that draws with its own surface, not a material, and glows: its
    // atlas has an emission layer, which one baked before there was any lacks.
    if mesh.material_slots.slots.iter().any(own_surface_glows) {
        content.extend_from_slice(EMISSION_KEY);
    }
    Some(Identity {
        content: twox_hash::XxHash3_128::oneshot(&content).max(1),
        shape,
        materials: 0,
    })
}

/// What a mesh's materials are made of, as the atlas's stored identity needs it.
enum Materials {
    /// Read from the mesh object's material instances.
    Of(Result<Vec<MaterialInputs>, String>),
    /// Read from the slots of a mesh outside any world (an owner's), on the worker that loads
    /// the atlas.
    Slots(Vec<StaticMeshMaterialSlot>),
}

impl Materials {
    fn load(self) -> Result<Vec<MaterialInputs>, String> {
        match self {
            Self::Of(materials) => materials,
            Self::Slots(slots) => slot_inputs(&slots),
        }
    }
}

/// Why a key has no atlas.
#[derive(Debug)]
pub(crate) enum Failure {
    /// No current atlas is stored for these material contents.
    NotPrepared {
        /// Their fingerprint.
        materials: u128,
        /// One is stored, of another mesh, materials or bake settings.
        #[cfg_attr(not(feature = "prepare"), allow(dead_code))]
        stale: bool,
    },
    Failed(String),
}

/// An atlas that was loaded or baked: what a renderer needs to draw it, and
/// the texels only until each renderer has them on its device. The host keeps
/// no copy of them: a renderer that needs them after that (no atlas of this
/// load on its device) has the atlas loaded again from its file.
pub(crate) struct Loaded {
    /// Which load this is; the key alone does not tell two bakes of one mesh
    /// apart (its materials may have changed).
    version: u64,
    desc: ImpostorDesc,
    /// Texel bytes by the base level it is held from, finest first; the last
    /// is the coarse tier that always stays.
    levels: Vec<u64>,
    /// Where it was read from, to read it again at another resolution.
    origin: Option<Origin>,
    /// Waiting for the first renderer to take them.
    handover: Mutex<Option<Arc<AtlasTexels>>>,
    /// The mean look of the atlas, taken once when it loaded: it outlives the texels, so a host
    /// built after a renderer rebuild still has it.
    mean: Arc<crate::impostor_mean_reduce::AtlasMean>,
    /// The plant as rays meet it, made once like the mean (`None`: the atlas shows nothing).
    card: Option<Arc<crate::plant_cards::PlantCard>>,
    /// While any renderer still holds them.
    texels: Weak<AtlasTexels>,
}

/// The stored file of a loaded atlas.
struct Origin {
    store: Store,
    identity: Identity,
    compress: bool,
}

impl Loaded {
    fn new(texels: Arc<AtlasTexels>, origin: Option<Origin>) -> Self {
        static VERSIONS: AtomicU64 = AtomicU64::new(1);
        Self {
            version: VERSIONS.fetch_add(1, Ordering::Relaxed),
            desc: texels.desc,
            levels: (0..=coarsest_base(&texels.desc))
                .map(|base| texels.bytes_from(base))
                .collect(),
            origin,
            mean: Arc::new(crate::impostor_mean_reduce::reduce_mean(&texels)),
            card: crate::plant_cards::plant_card(&texels).map(Arc::new),
            texels: Arc::downgrade(&texels),
            handover: Mutex::new(Some(texels)),
        }
    }

    /// What tells this load's resolutions apart, for the textures shared on
    /// a device.
    fn version_from(&self, base: u32) -> u64 {
        self.version * 64 + u64::from(base)
    }

    /// Texel bytes of the whole atlas.
    fn bytes(&self) -> u64 {
        self.levels.first().copied().unwrap_or(0)
    }

    /// Texel bytes held from `base`.
    fn bytes_from(&self, base: u32) -> u64 {
        self.levels
            .get(base as usize)
            .or(self.levels.last())
            .copied()
            .unwrap_or(0)
    }

    /// The base of the tier that always stays.
    fn coarsest(&self) -> u32 {
        self.levels.len().saturating_sub(1) as u32
    }

    /// What a renderer draws the atlas from, held from `base`. The texels go
    /// to the first that asks and, while it is still uploading them, to
    /// others; after that only the textures remain.
    fn source(&self, base: u32) -> AtlasSource {
        let taken = self
            .handover
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        AtlasSource {
            version: self.version_from(base),
            desc: AtlasTexels::desc_from(&self.desc, base),
            bytes: self.bytes_from(base),
            data: taken.or_else(|| self.texels.upgrade()).map(|texels| {
                if base == 0 {
                    texels
                } else {
                    Arc::new(texels.from_level(base))
                }
            }),
        }
    }

    /// Bytes of texels this process holds in memory for the atlas.
    fn held_bytes(&self) -> u64 {
        if self.texels.strong_count() > 0 {
            self.bytes()
        } else {
            0
        }
    }
}

/// One atlas being loaded, or the outcome. Shared by every renderer
/// that wants the same key.
pub(crate) struct Atlas {
    /// The mesh it is of.
    name: String,
    /// The [`impostor_key`] it is of.
    key: u128,
    requested: Instant,
    pub(crate) result: OnceLock<Result<Loaded, Failure>>,
    /// The key of the preparation job asked for, when nothing current was
    /// stored: what the details panel reads the bake's progress by.
    #[cfg_attr(not(feature = "prepare"), allow(dead_code))]
    pub(crate) job: OnceLock<String>,
    /// Why preparing it failed.
    #[cfg_attr(not(feature = "prepare"), allow(dead_code))]
    pub(crate) failed: OnceLock<String>,
    /// Held below full resolution by the atlas memory budget.
    #[cfg_attr(not(feature = "prepare"), allow(dead_code))]
    pub(crate) reduced: AtomicBool,
    /// From the request until the result.
    took: OnceLock<Duration>,
    /// Which material contents it was loaded or baked for
    /// ([`signature`]), once they had loaded.
    materials: OnceLock<u64>,
}

impl Atlas {
    pub(crate) fn new(name: String, key: u128) -> Self {
        Self {
            name,
            key,
            requested: Instant::now(),
            result: OnceLock::new(),
            job: OnceLock::new(),
            failed: OnceLock::new(),
            reduced: AtomicBool::new(false),
            took: OnceLock::new(),
            materials: OnceLock::new(),
        }
    }

    fn resident(&self) -> Option<&Loaded> {
        match self.result.get() {
            Some(Ok(impostor)) => Some(impostor),
            _ => None,
        }
    }
}

/// Forgets `atlas` as the one of `key`, so that the next to want the key
/// starts it afresh.
fn forget(key: u128, atlas: &Arc<Atlas>) {
    retained_atlases().retain(|(held, _)| !Arc::ptr_eq(held, atlas));
    let mut held = atlases();
    if held
        .get(&key)
        .is_some_and(|weak| std::ptr::eq(weak.as_ptr(), Arc::as_ptr(atlas)))
    {
        held.remove(&key);
    }
}

/// Atlases kept past the host that asked for them, so a renderer rebuilt for a
/// graph setting (a new host, the same meshes) finds them loaded, with the
/// textures the passes keep for the same time
/// (`helio_pass_impostor::RETAIN_IDLE`): without this every rebuild read,
/// compressed and uploaded every atlas again. Each is let go once only this
/// list holds it and that time has passed.
fn retained_atlases() -> std::sync::MutexGuard<'static, Vec<(Arc<Atlas>, Option<Instant>)>> {
    static HELD: Mutex<Vec<(Arc<Atlas>, Option<Instant>)>> = Mutex::new(Vec::new());
    HELD.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Lets go of the retained atlases no host has used for `idle`; `now` is
/// the time to judge by.
pub(crate) fn release_idle_atlases(idle: Duration, now: Instant) {
    let mut gone = Vec::new();
    {
        let mut held = retained_atlases();
        let mut index = 0;
        while index < held.len() {
            let (atlas, since) = &mut held[index];
            if Arc::strong_count(atlas) > 1 {
                *since = None;
            } else if since.is_none() {
                *since = Some(now);
            }
            if since.is_some_and(|since| now.duration_since(since) >= idle) {
                gone.push(held.swap_remove(index));
            } else {
                index += 1;
            }
        }
    }
    drop(gone);
}

/// The atlases some host holds, by key.
pub(crate) fn atlases() -> std::sync::MutexGuard<'static, HashMap<u128, Weak<Atlas>>> {
    static ATLASES: OnceLock<Mutex<HashMap<u128, Weak<Atlas>>>> = OnceLock::new();
    ATLASES
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The atlas of `key`, starting its load from `mesh` with `materials` (what
/// they are made of, or why that is not known) if no host has.
fn request(
    key: u128,
    mesh: &StaticMeshComponent,
    materials: Materials,
    options: BakeOptions,
    compress: bool,
) -> Arc<Atlas> {
    let mut held = atlases();
    if let Some(atlas) = held.get(&key).and_then(Weak::upgrade) {
        return atlas;
    }
    held.retain(|_, atlas| atlas.strong_count() > 0);
    let name = std::path::Path::new(mesh.mesh_asset.as_str())
        .file_name()
        .map_or_else(
            || format!("mesh {:08x}", (key >> 96) as u32),
            |n| n.to_string_lossy().into_owned(),
        );
    let atlas = Arc::new(Atlas::new(name, key));
    held.insert(key, Arc::downgrade(&atlas));
    retained_atlases().push((Arc::clone(&atlas), None));
    spawn(key, mesh, Arc::clone(&atlas), materials, options, compress);
    atlas
}

/// An owned copy of what a bake traces.
#[cfg(feature = "prepare")]
pub(crate) struct Source {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<Vec2>,
    tangents: Vec<Vec4>,
    pub(crate) indices: Vec<u32>,
    /// Empty where every vertex is white.
    colors: Vec<glam::Vec4>,
    /// The slot of each triangle.
    materials: Vec<u32>,
}

#[cfg(feature = "prepare")]
fn unpack_normal(packed: u32) -> Vec3 {
    let [x, y, z, _] = packed
        .to_le_bytes()
        .map(|b| (b as i8 as f32 / 127.0).max(-1.0));
    Vec3::new(x, y, z).normalize_or(Vec3::Y)
}

#[cfg(feature = "prepare")]
impl Source {
    pub(crate) fn mesh(&self) -> helio_impostor_bake::Mesh<'_> {
        helio_impostor_bake::Mesh {
            positions: &self.positions,
            normals: &self.normals,
            uvs: &self.uvs,
            tangents: &self.tangents,
            colors: &self.colors,
            indices: &self.indices,
            materials: &self.materials,
        }
    }

    pub(crate) fn of(mesh: &StaticMeshComponent) -> Self {
        let vertices = mesh.source_vertices();
        let indices = mesh.source_indices();
        let indices = indices[..indices.len() / 3 * 3].to_vec();
        let mut materials = vec![0u32; indices.len() / 3];
        for section in mesh.source_sections() {
            let first = (section.first_index / 3) as usize;
            for material in materials
                .iter_mut()
                .skip(first)
                .take((section.index_count / 3) as usize)
            {
                *material = section.material_slot;
            }
        }
        Self {
            positions: vertices.iter().map(|v| Vec3::from(v.position)).collect(),
            normals: vertices.iter().map(|v| unpack_normal(v.normal)).collect(),
            uvs: vertices.iter().map(|v| Vec2::from(v.tex_coords0)).collect(),
            tangents: vertices
                .iter()
                .map(|v| unpack_normal(v.tangent).extend(v.bitangent_sign()))
                .collect(),
            colors: if vertices
                .iter()
                .all(|v| v.color == helio_mesh_api::PackedVertex::WHITE)
            {
                Vec::new()
            } else {
                vertices.iter().map(|v| v.linear_color().into()).collect()
            },
            indices,
            materials,
        }
    }
}

/// The stored atlas of `identity` for these `materials`.
fn read_stored(
    task: &helio_tasks::TaskContext,
    identity: Identity,
    store: &Store,
    materials: Materials,
    compress: bool,
) -> Result<(AtlasTexels, Identity), Failure> {
    // A shipped game has only what came with it, and reads no materials.
    let mut inputs_seen = String::new();
    let identity = if store.shipped {
        identity
    } else {
        task.set_phase("Reading the mesh's textures");
        let materials = materials.load().map_err(Failure::Failed)?;
        if let Some(reason) = crate::impostor_materials::refusal(&materials) {
            return Err(Failure::Failed(reason));
        }
        // Each material's definition and file count, for the log of a stale atlas.
        inputs_seen = materials
            .iter()
            .map(|m| {
                format!(
                    "{:016x}/{}",
                    twox_hash::XxHash3_64::oneshot(&m.definition),
                    m.files.len()
                )
            })
            .collect::<Vec<_>>()
            .join(" ");
        Identity {
            materials: fingerprint(&materials).map_err(Failure::Failed)?,
            ..identity
        }
    };
    task.set_phase("Reading the stored atlas");
    // The compressed form is what a renderer uploads: a read, no decode, no encode.
    if let Some(texels) = store.load_blocks(identity) {
        if compress {
            return Ok((texels, identity));
        }
        // A device that cannot sample BC still draws the stored atlas: decoded here, once a load.
        task.set_phase("Decoding the compressed atlas");
        let started = Instant::now();
        let compressed = texels.bytes();
        let texels = decoded_texels(texels);
        tracing::info!(
            "impostor: the device samples no BC, so the stored atlas was decoded to RGBA8 in {:.0} ms ({} KiB, {} KiB compressed)",
            started.elapsed().as_secs_f64() * 1000.0,
            texels.bytes() / 1024,
            compressed / 1024
        );
        return Ok((texels, identity));
    }
    match store.load(identity) {
        Some(impostor) => {
            task.set_phase("Compressing the atlas");
            let started = Instant::now();
            let texels = gpu_texels(&impostor, compress);
            drop(impostor);
            tracing::info!(
                "impostor: an RGBA8 atlas compressed in {:.0} ms",
                started.elapsed().as_secs_f64() * 1000.0
            );
            // Once: the next load reads the compressed file. A shipped game keeps what came.
            if compress && !store.shipped {
                store.save_blocks(&texels, identity);
            }
            Ok((texels, identity))
        }
        None if store.shipped => Err(Failure::Failed(NOT_PREPARED.into())),
        None => {
            // Which part of the identity moved: an atlas that keeps going stale names its cause.
            tracing::info!(
                "impostor: no current atlas: {} (materials {inputs_seen})",
                store.mismatch(identity)
            );
            Err(Failure::NotPrepared {
                materials: identity.materials,
                stale: store.has_stored(),
            })
        }
    }
}

/// The stored atlas of `origin` again, held from `base`.
fn read_again(origin: &Origin, base: u32) -> Option<AtlasTexels> {
    let Origin {
        store,
        identity,
        compress,
    } = origin;
    let texels = match store.load_blocks(*identity) {
        Some(texels) if *compress => texels,
        Some(texels) => decoded_texels(texels),
        None => gpu_texels(&store.load(*identity)?, *compress),
    };
    Some(texels.from_level(base))
}

/// One identity of `inputs`: each material's definition and the contents of
/// the files it samples, wherever the project is.
pub(crate) fn fingerprint(inputs: &[MaterialInputs]) -> Result<u128, String> {
    let materials = inputs
        .iter()
        .map(|material| {
            let files = material
                .files
                .iter()
                .map(|file| {
                    engine_fs::virtual_fs::read_file(file)
                        .map(|bytes| twox_hash::XxHash3_128::oneshot(&bytes).to_le_bytes())
                        .map_err(|error| format!("{}: {error}", file.display()))
                })
                .collect::<Result<Vec<_>, String>>()?;
            Ok((&material.definition, files))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut bytes = serde_json::to_vec(&materials).map_err(|error| error.to_string())?;
    if inputs.iter().any(|material| material.emits) {
        bytes.extend_from_slice(EMISSION_KEY);
    }
    Ok(twox_hash::XxHash3_128::oneshot(&bytes))
}

/// The options `mesh` is baked with under the project's `settings`.
pub(crate) fn options_for(
    mesh: &StaticMeshComponent,
    settings: &ImpostorBakeSettings,
) -> BakeOptions {
    settings.options_for(mesh.bounds_local[3])
}

/// `identity` for an atlas baked with `options`: the same as before for the
/// built-in options, so the atlases stored with them stay current; other
/// options are part of the shape (and so of everything stored).
pub(crate) fn baked_with(identity: Identity, options: &BakeOptions) -> Identity {
    if *options == BakeOptions::default() {
        return identity;
    }
    let mapping = matches!(options.mapping, helio_impostor_format::ViewMapping::Sphere);
    let words = (
        mapping,
        options.grid,
        options.resolution,
        options.supersample,
        options.occlusion_rays,
        options.occlusion_range.to_bits(),
        options.texel.to_bits(),
        options.max_resolution,
    );
    // Sky-visibility rays join the words only when there are some: atlases
    // baked before the option existed (none) keep their identity.
    let visibility = (options.visibility_rays > 0).then_some(options.visibility_rays);
    let mix = |part: u128| {
        let bytes = match visibility {
            None => serde_json::to_vec(&(part.to_le_bytes(), words)),
            Some(rays) => serde_json::to_vec(&(part.to_le_bytes(), words, rays)),
        }
        .unwrap_or_default();
        twox_hash::XxHash3_128::oneshot(&bytes).max(1)
    };
    Identity {
        content: mix(identity.content),
        shape: mix(identity.shape),
        materials: identity.materials,
    }
}

/// The texels of `impostor` as a renderer uploads them: block compressed
/// when `compress` (the device samples BC and every level is whole blocks),
/// raw RGBA8 otherwise. Compressed, an atlas takes 4 bytes a texel at level 0
/// (colour and material BC7, depth with coverage and the normal BC5) and the
/// material map starts a level down: 3.25 bytes a texel against 16.
pub fn gpu_texels(impostor: &Impostor, compress: bool) -> AtlasTexels {
    use helio_impostor_format::{MAP_COLOUR, MAP_DEPTH, MAP_NORMAL, MAP_SURFACE, MAPS};
    use helio_textures::cooked_texture::{CookFormat, compress_level};
    use rayon::prelude::*;
    let desc = impostor.desc;
    let levels = (impostor.levels.len() as u32).min(desc.mips);
    let whole_blocks = (0..levels).all(|l| {
        let [w, h] = desc.level_size(l);
        w % 4 == 0 && h % 4 == 0
    });
    if !compress || !whole_blocks || levels == 0 {
        return AtlasTexels::raw(impostor);
    }
    // Strips of 64 rows (whole blocks) compressed side by side.
    const STRIP: usize = 64;
    let encode = |texels: &[[u8; 4]], width: u32, format: CookFormat| -> Vec<u8> {
        let rgba: &[u8] = bytemuck::cast_slice(texels);
        let row = width as usize * 4;
        rgba.par_chunks(row * STRIP)
            .map(|strip| compress_level(strip, width, (strip.len() / row) as u32, format))
            .collect::<Vec<_>>()
            .concat()
    };
    let maps = std::array::from_fn(|map| {
        let (format, cook) = match map {
            MAP_COLOUR | MAP_SURFACE => (TexelFormat::Bc7, CookFormat::Bc7),
            MAP_DEPTH | MAP_NORMAL => (TexelFormat::Bc5, CookFormat::Bc5),
            _ => unreachable!("{MAPS} maps"),
        };
        let first = helio_pass_impostor::compressed_first_level(map, levels);
        AtlasMap {
            format,
            first_level: first,
            levels: (first..levels)
                .map(|l| {
                    encode(
                        &impostor.levels[l as usize][map],
                        desc.level_size(l)[0],
                        cook,
                    )
                })
                .collect(),
        }
    });
    AtlasTexels {
        desc,
        maps,
        bounds: helio_impostor_format::frame_bounds(impostor),
    }
}

/// `texels` as RGBA8 for a device that cannot sample BC, decoded on this thread: each level as the
/// hardware would sample it (a BC5 map reads red, green, 0, 1). The levels and the first level of each map
/// stay as stored. Four times the memory of the compressed form (one for BC7's 1 byte a texel), and the
/// shipped atlas is drawn instead of none.
pub(crate) fn decoded_texels(texels: AtlasTexels) -> AtlasTexels {
    use rayon::prelude::*;
    let desc = texels.desc;
    // `map` visits in order: which one this is says how many layers it has.
    let mut index = 0;
    let maps = texels.maps.map(|map| {
        let layers = desc.map_layers(index) as usize;
        index += 1;
        if !map.format.is_block_compressed() {
            return map;
        }
        let two = map.format == TexelFormat::Bc5;
        let levels = map
            .levels
            .par_iter()
            .enumerate()
            .map(|(i, bytes)| {
                let [w, h] = desc.level_size(map.first_level + i as u32);
                // Layers follow each other, each whole blocks high.
                let (w, h) = (w as usize, h as usize * layers);
                let blocks_wide = w.div_ceil(4);
                let mut out = vec![0u8; w * h * 4];
                for (index, block) in bytes.chunks_exact(16).enumerate() {
                    let (bx, by) = (index % blocks_wide, index / blocks_wide);
                    let mut rgba = [0u8; 64];
                    if two {
                        let mut rg = [0u8; 32];
                        bcdec_rs::bc5(block, &mut rg, 8, false);
                        for t in 0..16 {
                            rgba[t * 4] = rg[t * 2];
                            rgba[t * 4 + 1] = rg[t * 2 + 1];
                            rgba[t * 4 + 3] = 255;
                        }
                    } else {
                        bcdec_rs::bc7(block, &mut rgba, 16);
                    }
                    for t in 0..16 {
                        let (x, y) = (bx * 4 + t % 4, by * 4 + t / 4);
                        if x < w && y < h {
                            out[(y * w + x) * 4..][..4].copy_from_slice(&rgba[t * 4..][..4]);
                        }
                    }
                }
                out
            })
            .collect();
        AtlasMap {
            format: TexelFormat::Rgba8,
            first_level: map.first_level,
            levels,
        }
    });
    AtlasTexels { maps, ..texels }
}

/// Load `key`'s atlas of `mesh` as a background task, block compressed when
/// `compress` ([`gpu_texels`]).
fn spawn(
    key: u128,
    mesh: &StaticMeshComponent,
    atlas: Arc<Atlas>,
    materials: Materials,
    options: BakeOptions,
    compress: bool,
) {
    let name = atlas.name.clone();
    // The key came from this mesh, so it has an identity.
    let identity = baked_with(
        identity(mesh).unwrap_or(Identity {
            content: key,
            shape: key,
            materials: 0,
        }),
        &options,
    );
    let store = Store::of(mesh, identity);
    let ends = fails_unanswered(Arc::clone(&atlas));
    helio_tasks::submit(
        helio_tasks::JobSpec::new(format!("Load impostor: {name}")).owner("meshes"),
        move |task| {
            let _ends = ends;
            let result = read_stored(task, identity, &store, materials, compress).map(
                |(texels, identity)| {
                    tracing::info!("impostor: {name} {} KiB of texels", texels.bytes() / 1024);
                    let origin = Origin {
                        store,
                        identity,
                        compress,
                    };
                    Loaded::new(Arc::new(texels), Some(origin))
                },
            );
            match &result {
                Err(Failure::Failed(error)) => {
                    tracing::error!("the impostor of {name} could not be loaded: {error}");
                }
                Err(Failure::NotPrepared { .. }) => {
                    tracing::info!("impostor: {name} has no current atlas stored");
                }
                Ok(loaded) => {
                    let took = atlas.requested.elapsed();
                    let _ = atlas.took.set(took);
                    tracing::info!(
                        "impostor: {name} ready {:.0} ms after it was asked for ({} KiB)",
                        took.as_secs_f64() * 1000.0,
                        loaded.bytes() / 1024
                    );
                }
            }
            let _ = atlas.result.set(result);
        },
    );
}

/// Runs when dropped. A job holds one, so that its end answers whoever waits for it, even
/// when it panicked or never ran.
pub(crate) struct AtEnd<F: Fn()>(pub(crate) F);

impl<F: Fn()> Drop for AtEnd<F> {
    fn drop(&mut self) {
        (self.0)();
    }
}

/// Fails the load of `atlas` if it has no result yet when dropped.
fn fails_unanswered(atlas: Arc<Atlas>) -> AtEnd<impl Fn()> {
    AtEnd(move || {
        let why = "the job that loaded it ended without it";
        let failed = Err(Failure::Failed(why.into()));
        if atlas.result.set(failed).is_ok() {
            tracing::error!("the impostor of {} could not be loaded: {why}", atlas.name);
        }
    })
}

/// Answers that the file could not be read if `cell` has nothing yet when dropped.
fn unread_unanswered(cell: Reading) -> AtEnd<impl Fn()> {
    AtEnd(move || {
        let _ = cell.set(None);
    })
}

/// The preparation an atlas waits for, in a build that can prepare.
#[cfg(feature = "prepare")]
type Preparing = asset_preparation::Ticket;
#[cfg(not(feature = "prepare"))]
type Preparing = std::convert::Infallible;

/// Another resolution of an atlas as it is read; `None` when it cannot be.
type Reading = Arc<OnceLock<Option<Arc<AtlasTexels>>>>;

struct Wanted {
    atlas: Arc<Atlas>,
    /// Set while the atlas is being prepared.
    preparing: Option<Preparing>,
    /// Why there will be no atlas.
    failed: Option<String>,
    /// Taken: in the runtime, or failed and reported.
    settled: bool,
    /// The level its atlas is held from in the runtime.
    base: u32,
    /// The finest level the views sampled lately, and when.
    need: Option<(u32, Instant)>,
    /// Another resolution being read.
    loading: Option<(u32, Reading)>,
    /// Its file could not be read again: held as it is.
    stuck: bool,
}

impl Wanted {
    fn new(atlas: Arc<Atlas>) -> Self {
        Self {
            atlas,
            preparing: None,
            failed: None,
            settled: false,
            base: 0,
            need: None,
            loading: None,
            stuck: false,
        }
    }

    /// Texel bytes its atlas takes in the runtime.
    fn held_bytes(&self) -> u64 {
        match self.atlas.resident() {
            Some(loaded) if self.settled => loaded.bytes_from(self.base),
            _ => 0,
        }
    }
}

/// See the module doc. Owned by whoever owns the renderer.
#[derive(Default)]
pub struct ImpostorHost {
    runtime: ImpostorRuntime,
    /// The mean look of each resident atlas, published as `impostor_mean`.
    means: crate::impostor_mean_reduce::ImpostorMeans,
    /// The card of each resident atlas, for the ray-traced scene.
    cards: crate::plant_cards::PlantCards,
    /// The atlases owners without a mesh entity hold (`ImpostorWants`).
    owned: Owned,
    /// The instances that want an atlas, by key.
    instances: HashMap<Entity, u128>,
    by_key: HashMap<u128, HashSet<Entity>>,
    wanted: HashMap<u128, Wanted>,
    /// Keys whose materials are still loading, since when.
    loading_materials: HashMap<u128, Instant>,
    /// Keys prepared for this host: still missing after that is a failure.
    prepared: HashSet<u128>,
    /// `StaticMeshComponent`'s change journal (`None` until the first scan).
    cursor: Option<ChangeCursor>,
    changes: Vec<ComponentChange>,
    /// The material instances' change journal, for atlases whose materials
    /// changed under them.
    material_cursor: Option<ChangeCursor>,
    material_changes: Vec<ComponentChange>,
    /// The instances with `impostor` on, for the Problems panel.
    notes: HashMap<Entity, Note>,
    findings: findings::Source,
    /// The count behind the finding about many small virtual-geometry meshes.
    small_vg: crate::small_vg_findings::SmallVgMeshes,
    /// The project's bake and memory settings ([`Self::set_bake_settings`]).
    bake: ImpostorBakeSettings,
    /// The renderer's device samples BC: atlases are block compressed.
    block_compress: bool,
    /// The march's mip bias: which level a size on screen samples.
    mip_bias: f32,
    /// When the atlases' resolutions were last planned.
    planned: Option<Instant>,
    /// A level asked for changed since that plan: frames keep coming until the
    /// next, which [`PLAN_INTERVAL`] may put off.
    replan: bool,
    /// The atlases held softer than the views ask.
    softened: HashSet<u128>,
}

impl ImpostorHost {
    pub fn new() -> Self {
        Self {
            mip_bias: helio_pass_impostor::ImpostorSettings::default()
                .march
                .mip_bias,
            ..Self::default()
        }
    }

    /// The march's `impostors.mip_bias`.
    pub fn set_mip_bias(&mut self, mip_bias: f32) {
        self.mip_bias = mip_bias;
    }

    /// Takes the project's bake and memory settings. Other bake options give
    /// every atlas up, so each is loaded or baked again with them; a budget
    /// change plans the resolutions held again.
    pub fn set_bake_settings(&mut self, bake: ImpostorBakeSettings) {
        if bake == self.bake {
            return;
        }
        let rebake = bake.options != self.bake.options
            || bake.min_resolution != self.bake.min_resolution
            || bake.compress != self.bake.compress;
        let budget_changed = bake.budget_bytes != self.bake.budget_bytes;
        self.bake = bake;
        if rebake {
            tracing::info!("impostor: the bake settings changed; loading every atlas again");
            self.prepared.clear();
            for (key, wanted) in self.wanted.drain() {
                forget(key, &wanted.atlas);
                self.runtime.remove(key);
                self.means.forget(key);
                self.cards.forget(key);
            }
        } else if budget_changed {
            self.planned = None;
        }
    }

    /// Bytes of the atlases this host put in its runtime.
    fn resident_bytes(&self) -> u64 {
        self.wanted.values().map(Wanted::held_bytes).sum()
    }

    /// Keeps the resolutions held within the atlas memory budget
    /// ([`crate::impostor_residency`]): takes what the frames sampled, hands
    /// the runtime what was read, and reads the next atlas to change, one at
    /// a time. Each atlas stays drawn until its replacement is up. Whether
    /// the findings changed.
    fn residency(&mut self, now: Instant) -> bool {
        let budget = self.bake.budget_bytes;
        self.runtime.set_demand_wanted(budget != 0);
        for (&key, wanted) in &mut self.wanted {
            let Some((base, read)) = wanted
                .loading
                .as_ref()
                .and_then(|(base, cell)| Some((*base, cell.get()?.clone())))
            else {
                continue;
            };
            wanted.loading = None;
            match (read, wanted.atlas.resident()) {
                (Some(texels), Some(loaded)) => {
                    let source = AtlasSource::new(loaded.version_from(base), texels);
                    if self.runtime.replace(key, source) {
                        wanted.base = base;
                        wanted.atlas.reduced.store(base > 0, Ordering::Relaxed);
                    }
                }
                _ => {
                    wanted.stuck = true;
                    tracing::warn!(
                        "impostor: {} could not be read again; it is held as it is",
                        wanted.atlas.name
                    );
                }
            }
        }
        for (key, pixels) in self.runtime.take_demand() {
            let Some(wanted) = self.wanted.get_mut(&key) else {
                continue;
            };
            let Some(square) = wanted.atlas.resident().map(|l| l.desc.square) else {
                continue;
            };
            let level = residency::sampled_level(square, pixels, self.mip_bias);
            let held = wanted.need.map(|(level, _)| level);
            residency::observe(&mut wanted.need, level, now);
            self.replan |= budget != 0 && wanted.need.map(|(level, _)| level) != held;
        }
        if budget == 0 && self.wanted.values().all(|w| w.base == 0) && self.softened.is_empty() {
            return false;
        }
        if self
            .planned
            .is_some_and(|at| now.duration_since(at) < PLAN_INTERVAL)
            || self.wanted.values().any(|w| w.loading.is_some())
        {
            return false;
        }
        self.planned = Some(now);
        self.replan = false;
        let total = self.resident_bytes();
        let mut keys = Vec::new();
        let mut items = Vec::new();
        let mut fixed = 0u64;
        for (&key, wanted) in &self.wanted {
            let Some(loaded) = wanted.atlas.resident().filter(|_| wanted.settled) else {
                continue;
            };
            if wanted.stuck || loaded.origin.is_none() {
                fixed += wanted.held_bytes();
                continue;
            }
            keys.push(key);
            items.push(residency::Item {
                bytes: &loaded.levels,
                base: wanted.base,
                need: wanted.need,
            });
        }
        let room = match budget {
            0 => 0,
            budget => budget.saturating_sub(fixed).max(1),
        };
        let targets = residency::plan(&items, room, now);
        drop(items);
        // What frees memory first, so that what takes it finds room.
        let mut coarser = None;
        let mut finer = None;
        let mut softened = HashSet::new();
        for (&key, &target) in keys.iter().zip(&targets) {
            let wanted = &self.wanted[&key];
            let Some(loaded) = wanted.atlas.resident() else {
                continue;
            };
            if wanted.need.is_some_and(|(level, at)| {
                now.duration_since(at) < residency::HOLD && target > level.min(loaded.coarsest())
            }) {
                softened.insert(key);
            }
            wanted
                .atlas
                .reduced
                .store(wanted.base > 0, Ordering::Relaxed);
            let held = loaded.bytes_from(wanted.base);
            let after = loaded.bytes_from(target);
            if target > wanted.base {
                if coarser.is_none_or(|(_, _, freed)| held - after > freed) {
                    coarser = Some((key, target, held - after));
                }
            } else if target < wanted.base && (budget == 0 || total - held + after <= budget) {
                finer.get_or_insert((key, target));
            }
        }
        if let Some((key, target)) = coarser.map(|(key, target, _)| (key, target)).or(finer) {
            self.read(key, target);
        }
        let changed = softened != self.softened;
        self.softened = softened;
        changed
    }

    /// Reads `key`'s atlas from its file, held from `base`, as a background
    /// task.
    fn read(&mut self, key: u128, base: u32) {
        let Some(wanted) = self.wanted.get_mut(&key) else {
            return;
        };
        let cell = Arc::new(OnceLock::new());
        wanted.loading = Some((base, Arc::clone(&cell)));
        let atlas = Arc::clone(&wanted.atlas);
        let ends = unread_unanswered(Arc::clone(&cell));
        helio_tasks::submit(
            helio_tasks::JobSpec::new(format!("Stream impostor: {}", atlas.name)).owner("meshes"),
            move |_| {
                let _ends = ends;
                let texels = match atlas.result.get() {
                    Some(Ok(loaded)) => loaded
                        .origin
                        .as_ref()
                        .and_then(|origin| read_again(origin, base)),
                    _ => None,
                };
                let _ = cell.set(texels.map(Arc::new));
            },
        );
    }

    /// The atlases the passes draw, for `helio_pass_impostor::with_impostors`.
    pub fn runtime(&self) -> &ImpostorRuntime {
        &self.runtime
    }

    /// The cards of the resident atlases: each kind of plant as rays meet it.
    pub fn plant_cards(&self) -> crate::plant_cards::PlantCards {
        self.cards.clone()
    }

    /// The `impostor_mean` publisher: one row a slot, from the means of the resident atlases.
    /// Install it next to [`Self::ready_derivation`].
    pub fn mean_derivation(
        &self,
        device: &wgpu::Device,
    ) -> Box<crate::impostor_mean_reduce::ImpostorMeanPublisher> {
        Box::new(crate::impostor_mean_reduce::ImpostorMeanPublisher::new(
            device,
            self.runtime.clone(),
            self.means.clone(),
        ))
    }

    /// The `impostor_ready` publisher. Install it before the instance
    /// derivation that reads it.
    pub fn ready_derivation(&mut self, device: &wgpu::Device) -> Box<ImpostorReadyPublisher> {
        self.block_compress = device
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        Box::new(ImpostorReadyPublisher::new(device, self.runtime.clone()))
    }

    /// Per-frame service: follows the instances' changes, starts what a new
    /// key needs and hands loaded atlases to the runtime. Cheap when nothing
    /// changed: its work is what changed and what is not resident yet.
    pub fn sync(&mut self, world: &World) {
        let now = Instant::now();
        release_idle_atlases(helio_pass_impostor::RETAIN_IDLE, now);
        crate::impostor_owned::release_idle_meshes(helio_pass_impostor::RETAIN_IDLE, now);
        let mut report = self.follow(world);
        self.small_vg.update(world, small_vg_settings);
        report |= self.owned.follow(world);
        report |= self.owned.poll();
        if self.materials_changed(world) {
            report |= self.drop_repainted(world);
        }
        report |= self.reload_starved();
        if self.residency(now) {
            self.findings.publish(self.current_findings());
        }
        if !report
            && self.wanted.len() == self.distinct_keys()
            && self.wanted.values().all(|w| w.settled)
        {
            return;
        }
        self.wanted.retain(|key, wanted| {
            let used = self.by_key.contains_key(key) || self.owned.contains(*key);
            if !used && wanted.settled {
                self.runtime.remove(*key);
                self.means.forget(*key);
                self.cards.forget(*key);
            }
            used
        });
        self.start(world);
        let mut again = Vec::new();
        let budget = self.bake.budget_bytes;
        let mut used = self.resident_bytes();
        for (&key, wanted) in &mut self.wanted {
            if wanted.settled {
                continue;
            }
            match wanted.atlas.result.get() {
                Some(Ok(loaded)) => {
                    // Past the budget it comes up as its coarse tier, and
                    // the views' demand makes it finer.
                    let base = match budget {
                        0 => 0,
                        budget if used + loaded.bytes() <= budget => 0,
                        _ => loaded.coarsest(),
                    };
                    used += loaded.bytes_from(base);
                    wanted.atlas.reduced.store(base > 0, Ordering::Relaxed);
                    self.runtime.set_name(key, &wanted.atlas.name);
                    self.means.set(key, loaded.mean.clone());
                    self.cards.set(key, loaded.card.clone());
                    if self.runtime.insert(key, loaded.source(base)).is_none() {
                        tracing::warn!(
                            "impostor: every atlas slot is taken ({}); a mesh keeps its geometry",
                            helio_pass_impostor::MAX_SLOTS
                        );
                    }
                    wanted.base = base;
                    wanted.settled = true;
                }
                // Not asked for again until nobody wants it.
                Some(Err(Failure::Failed(reason))) => {
                    wanted.failed = Some(reason.clone());
                    wanted.settled = true;
                    report = true;
                }
                Some(Err(Failure::NotPrepared { materials, .. })) => {
                    let entity = self.by_key.get(&key).and_then(|set| set.iter().next());
                    let mesh = entity
                        .and_then(|&e| world.get::<StaticMeshComponent>(e))
                        .or_else(|| self.owned.mesh(key));
                    match prepare(wanted, mesh, self.bake, *materials, &mut self.prepared) {
                        Step::Waiting => {}
                        Step::Load => again.push(key),
                        Step::Failed(reason) => {
                            let _ = wanted.atlas.failed.set(reason.clone());
                            wanted.failed = Some(reason);
                            wanted.settled = true;
                            report = true;
                        }
                    }
                }
                None => {}
            }
        }
        for key in again {
            if let Some(wanted) = self.wanted.remove(&key) {
                forget(key, &wanted.atlas);
            }
        }
        if report {
            self.findings.publish(self.current_findings());
        }
    }

    /// Starts loading the atlases of keys that have none yet, a few at once.
    /// One waits until its materials have loaded: they are part of which
    /// atlas is current.
    fn start(&mut self, world: &World) {
        let mut loading = self
            .wanted
            .values()
            .filter(|w| !w.settled && w.preparing.is_none())
            .count();
        let shipped = pulsar_content::current().is_some_and(|content| content.is_packaged());
        for (&key, entities) in &self.by_key {
            if loading >= self.bake.at_once {
                break;
            }
            if self.wanted.contains_key(&key) {
                continue;
            }
            let Some((entity, mesh)) = entities
                .iter()
                .find_map(|&e| world.get::<StaticMeshComponent>(e).map(|mesh| (e, mesh)))
            else {
                continue;
            };
            let materials = if shipped {
                Ok(Vec::new())
            } else {
                match inputs(world, entity) {
                    Ok(materials) => Ok(materials),
                    Err(reason) => {
                        let since = self
                            .loading_materials
                            .entry(key)
                            .or_insert_with(Instant::now);
                        if since.elapsed() < MATERIALS_WAIT {
                            continue;
                        }
                        Err(reason)
                    }
                }
            };
            self.loading_materials.remove(&key);
            let atlas = request(
                key,
                mesh,
                Materials::Of(materials),
                options_for(mesh, &self.bake),
                self.block_compress && self.bake.compress,
            );
            let _ = atlas.materials.set(signature(world, entity));
            loading += 1;
            self.wanted.insert(key, Wanted::new(atlas));
        }
        // The atlases owners hold: their mesh is not in the world, so its materials are read
        // from its slots on the worker that loads the atlas.
        for key in self.owned.keys() {
            if loading >= self.bake.at_once {
                break;
            }
            if self.wanted.contains_key(&key) {
                continue;
            }
            let Some(mesh) = self.owned.mesh(key) else {
                continue;
            };
            let materials = if shipped {
                Materials::Of(Ok(Vec::new()))
            } else {
                Materials::Slots(mesh.material_slots.slots.clone())
            };
            let atlas = request(
                key,
                mesh,
                materials,
                options_for(mesh, &self.bake),
                self.block_compress && self.bake.compress,
            );
            loading += 1;
            self.wanted.insert(key, Wanted::new(atlas));
        }
    }

    /// Whether atlases are still being read or prepared, or wait for their
    /// materials: only [`Self::sync`] takes them in.
    pub(crate) fn pending(&self) -> bool {
        (self.replan && self.bake.budget_bytes != 0)
            || self
                .wanted
                .values()
                .any(|wanted| !wanted.settled || wanted.loading.is_some())
            || self
                .loading_materials
                .keys()
                // One wanted meanwhile (an owner asked for the same atlas)
                // no longer waits here: its entry is never taken out.
                .any(|key| self.by_key.contains_key(key) && !self.wanted.contains_key(key))
    }

    /// The keys some mesh object or owner wants an atlas of.
    fn distinct_keys(&self) -> usize {
        self.by_key.len()
            + self
                .owned
                .keys()
                .filter(|key| !self.by_key.contains_key(key))
                .count()
    }

    /// Whether any material instance changed since the last call.
    fn materials_changed(&mut self, world: &World) -> bool {
        let Some(cursor) = self.material_cursor.as_mut() else {
            self.material_cursor = Some(world.open_change_cursor::<MaterialInstanceComponent>());
            return false;
        };
        self.material_changes.clear();
        world.read_changes(cursor, &mut self.material_changes) == ChangeRead::Overflowed
            || !self.material_changes.is_empty()
    }

    /// Gives up the atlases whose materials are no longer what their meshes
    /// draw, so they are loaded or baked again; whether there were any.
    fn drop_repainted(&mut self, world: &World) -> bool {
        let repainted: Vec<u128> = self
            .wanted
            .iter()
            .filter(|(key, wanted)| {
                let entity = self.by_key.get(key).and_then(|set| set.iter().next());
                match (wanted.atlas.materials.get(), entity) {
                    (Some(&held), Some(&entity)) => signature(world, entity) != held,
                    _ => false,
                }
            })
            .map(|(&key, _)| key)
            .collect();
        for key in &repainted {
            if let Some(wanted) = self.wanted.remove(key) {
                forget(*key, &wanted.atlas);
                self.runtime.remove(*key);
                self.means.forget(*key);
                self.cards.forget(*key);
                self.prepared.remove(key);
            }
        }
        !repainted.is_empty()
    }

    /// Loads again the atlases a renderer could not draw: it had neither
    /// the textures on its device nor the texels (they were released once
    /// every renderer that had asked had them uploaded); whether there were
    /// any.
    fn reload_starved(&mut self) -> bool {
        let starved = self.runtime.take_starved();
        for key in &starved {
            if let Some(wanted) = self.wanted.remove(key) {
                tracing::warn!(
                    "impostor: {} has no textures or texels on this renderer; loading it again",
                    wanted.atlas.name
                );
                forget(*key, &wanted.atlas);
                self.runtime.remove(*key);
                self.means.forget(*key);
                self.cards.forget(*key);
            }
        }
        !starved.is_empty()
    }

    /// Adds this host's atlases to the frame statistics. Nothing is added
    /// while no mesh wants one.
    pub fn report(&self, stats: &helio_core::stats::FrameStats) {
        use helio_mesh_api::stats as named;
        if self.distinct_keys() == 0 {
            return;
        }
        let (mut resident, mut failed, mut bytes, mut took) = (0u64, 0u64, 0u64, Duration::ZERO);
        for wanted in self.wanted.values().filter(|w| w.settled) {
            match wanted.atlas.resident() {
                Some(_) => {
                    resident += 1;
                    bytes += wanted.held_bytes();
                    took = took.max(wanted.atlas.took.get().copied().unwrap_or_default());
                }
                None => failed += 1,
            }
        }
        let pending = (self.distinct_keys() as u64).saturating_sub(resident + failed);
        // The instances waiting: none once every key has settled.
        let waiting: usize = if pending == 0 {
            0
        } else {
            self.by_key
                .iter()
                .filter(|(key, _)| !self.wanted.get(key).is_some_and(|w| w.settled))
                .map(|(_, instances)| instances.len())
                .sum()
        };
        stats.add_named(named::IMPOSTOR_PENDING, waiting as u64);
        stats.add_named(named::IMPOSTOR_ATLASES, resident);
        stats.add_named(named::IMPOSTOR_ATLASES_PENDING, pending);
        stats.add_named(named::IMPOSTOR_ATLASES_FAILED, failed);
        stats.add_named(named::IMPOSTOR_ATLAS_BYTES, bytes);
        stats.add_named(named::IMPOSTOR_ATLAS_LIMIT_BYTES, self.bake.budget_bytes);
        stats.add_named(named::IMPOSTOR_ATLAS_LOAD_MS, took.as_millis() as u64);
    }

    fn current_findings(&self) -> Vec<pulsar_findings::Finding> {
        let failed = self.wanted.iter().filter_map(|(key, wanted)| {
            let reason = wanted.failed.as_ref()?;
            let entity = self.by_key.get(key)?.iter().next()?;
            Some((self.notes.get(entity)?, reason.as_str()))
        });
        let mut found = findings::findings(self.notes.values(), failed);
        let budget_mib = self.bake.budget_bytes >> 20;
        found.extend(
            self.softened
                .iter()
                .filter_map(|key| self.notes.get(self.by_key.get(key)?.iter().next()?))
                .map(|note| findings::softened(note, budget_mib)),
        );
        found
    }

    /// Brings the instances up to date from the change journal; whether the
    /// keys wanted may have changed.
    fn follow(&mut self, world: &World) -> bool {
        let rescan = match self.cursor.as_mut() {
            None => true,
            Some(cursor) => {
                self.changes.clear();
                world.read_changes(cursor, &mut self.changes) == ChangeRead::Overflowed
            }
        };
        if rescan {
            // Open first: a change made during the scan is read next frame.
            self.cursor = Some(world.open_change_cursor::<StaticMeshComponent>());
            self.instances.clear();
            self.by_key.clear();
            self.notes.clear();
            self.small_vg.clear();
            for (entity, mesh) in world.query::<&StaticMeshComponent>() {
                self.track(entity, impostor_key(mesh));
                self.note(entity, Note::of(mesh));
                self.small_vg.track(world, entity, Some(mesh));
            }
            return true;
        }
        let changes = std::mem::take(&mut self.changes);
        let mut changed = false;
        for change in &changes {
            let mesh = match change.kind {
                ComponentChangeKind::Removed => None,
                ComponentChangeKind::Inserted | ComponentChangeKind::Mutated => {
                    world.get::<StaticMeshComponent>(change.entity)
                }
            };
            changed |= self.track(change.entity, mesh.and_then(impostor_key));
            changed |= self.note(change.entity, mesh.and_then(Note::of));
            self.small_vg.track(world, change.entity, mesh);
        }
        self.changes = changes;
        changed
    }

    /// Records what the panel says of `entity`; whether that differs.
    fn note(&mut self, entity: Entity, note: Option<Note>) -> bool {
        if self.notes.get(&entity) == note.as_ref() {
            return false;
        }
        match note {
            Some(note) => self.notes.insert(entity, note),
            None => self.notes.remove(&entity),
        };
        true
    }

    /// Records the atlas `entity` wants; whether that differs.
    fn track(&mut self, entity: Entity, key: Option<u128>) -> bool {
        if self.instances.get(&entity).copied() == key {
            return false;
        }
        if let Some(old) = self.instances.remove(&entity)
            && let Some(set) = self.by_key.get_mut(&old)
        {
            set.remove(&entity);
            if set.is_empty() {
                self.by_key.remove(&old);
            }
        }
        if let Some(key) = key {
            self.instances.insert(entity, key);
            self.by_key.entry(key).or_default().insert(entity);
        }
        true
    }
}

/// (ordinary meshes are virtual geometry, Mesh Impostors are on), as the project's settings have
/// them, for [`crate::small_vg_findings`].
fn small_vg_settings() -> (bool, bool) {
    use engine_backend::subsystems::render::helio_renderer::project_settings;
    let vg = crate::vg_settings::VirtualGeometrySettings::from_settings(
        &project_settings::resolved(&crate::vg_settings::VIRTUAL_GEOMETRY),
    );
    let impostors = helio_pass_impostor::ImpostorSettings::from_settings(
        &project_settings::resolved(&helio_pass_impostor::IMPOSTORS),
    );
    (vg.mode.is_on(), impostors.enabled)
}

/// What an atlas with nothing stored does next.
#[cfg_attr(not(feature = "prepare"), allow(dead_code))]
enum Step {
    Waiting,
    /// Prepared: load it.
    Load,
    Failed(String),
}

/// Has the atlas `wanted` waits for prepared, and says how that stands.
#[cfg(feature = "prepare")]
fn prepare(
    wanted: &mut Wanted,
    mesh: Option<&StaticMeshComponent>,
    settings: ImpostorBakeSettings,
    materials: u128,
    prepared: &mut HashSet<u128>,
) -> Step {
    let key = wanted.atlas.key;
    if let Some(ticket) = &wanted.preparing {
        return match ticket.poll() {
            None => Step::Waiting,
            Some(Ok(())) => {
                prepared.insert(key);
                Step::Load
            }
            Some(Err(reason)) => Step::Failed(reason),
        };
    }
    if prepared.contains(&key) {
        return Step::Failed("it was prepared, but no current atlas was stored".into());
    }
    let Some(mesh) = mesh else {
        return Step::Waiting;
    };
    let job = crate::impostor_prepare::job(mesh.clone(), settings, materials);
    let _ = wanted.atlas.job.set(job.key.clone());
    wanted.preparing = Some(asset_preparation::request(job));
    Step::Waiting
}

/// A game prepares nothing.
#[cfg(not(feature = "prepare"))]
fn prepare(
    _: &mut Wanted,
    _: Option<&StaticMeshComponent>,
    _: ImpostorBakeSettings,
    _: u128,
    _: &mut HashSet<u128>,
) -> Step {
    Step::Failed(NOT_PREPARED.into())
}

/// Every atlas some host holds.
fn held() -> Vec<Arc<Atlas>> {
    let mut held: Vec<_> = atlases().values().filter_map(Weak::upgrade).collect();
    held.sort_by(|a, b| a.name.cmp(&b.name));
    held
}

/// The columns of [`memory_rows`].
pub const MEMORY_COLUMNS: &[&str] = &["Atlas in memory", "Atlas textures"];

/// Every impostor atlas, for the Memory Explorer: its texels still in memory
/// (none once every renderer has them uploaded) and its texture bytes on the
/// devices (one copy a device, however many renderers draw it). One still
/// loading or baking has neither.
pub fn memory_rows() -> Vec<engine_backend::services::memory_owners::MemoryRow> {
    held()
        .into_iter()
        .map(|atlas| {
            let (label, in_memory, on_devices) = match atlas.result.get() {
                Some(Ok(loaded)) => {
                    let on_devices = helio_pass_impostor::live_atlases()
                        .iter()
                        .filter(|live| {
                            live.key.content == atlas.key && live.key.version / 64 == loaded.version
                        })
                        .map(|live| live.bytes)
                        .sum();
                    (
                        format!(
                            "{} (ready in {:.0} ms)",
                            atlas.name,
                            atlas.took.get().map_or(0.0, |t| t.as_secs_f64() * 1000.0)
                        ),
                        loaded.held_bytes(),
                        on_devices,
                    )
                }
                Some(Err(_)) => (format!("{} (failed)", atlas.name), 0, 0),
                None => (format!("{} (loading)", atlas.name), 0, 0),
            };
            engine_backend::services::memory_owners::MemoryRow {
                label,
                bytes: vec![in_memory, on_devices],
            }
        })
        .collect()
}

/// The atlases' textures, each wholly in use, for the VRAM Map: one set a
/// device that holds the atlas.
pub fn vram_claims(owner: &'static str, out: &mut Vec<engine_backend::services::vram::VramClaim>) {
    let mut claims: std::collections::BTreeMap<String, u64> = Default::default();
    for live in helio_pass_impostor::live_atlases() {
        // The maps are of one format and size.
        let labels = helio_pass_impostor::atlas_texture_labels(&live.name);
        let each = live.bytes / labels.len() as u64;
        for label in labels {
            *claims.entry(label).or_default() += each;
        }
    }
    out.extend(
        claims
            .into_iter()
            .map(|(name, bytes)| engine_backend::services::vram::VramClaim {
                name,
                owner: owner.to_string(),
                capacity: bytes,
                used: Some(bytes),
            }),
    );
}

/// A row of `impostor_ready` (the [`impostor_key`] and the slot): a resident
/// atlas, as `helio_mesh_api` defines it.
pub use helio_mesh_api::ImpostorReadyRow;

fn ready_rows(mut ready: Vec<(u128, u32)>) -> Vec<ImpostorReadyRow> {
    ready.sort_unstable_by_key(|(key, _)| *key);
    ready
        .into_iter()
        .map(|(key, slot)| ImpostorReadyRow::new(key, slot))
        .collect()
}

/// Publishes `impostor_ready` from the runtime: sorted by key, padded.
pub struct ImpostorReadyPublisher {
    runtime: ImpostorRuntime,
    output: Output,
    revision: Option<u64>,
}

impl ImpostorReadyPublisher {
    pub fn new(device: &wgpu::Device, runtime: ImpostorRuntime) -> Self {
        Self {
            runtime,
            output: Output::new(device, "Impostor Ready", IMPOSTOR_READY_ROW_BYTES),
            revision: None,
        }
    }
}

impl SceneDerivation for ImpostorReadyPublisher {
    fn name(&self) -> &'static str {
        "ImpostorReadyPublisher"
    }

    fn derive(
        &mut self,
        ctx: &SceneDerivationContext<'_>,
        _encoder: &mut wgpu::CommandEncoder,
    ) -> SceneDerivationOutput {
        let revision = self.runtime.revision();
        if self.revision != Some(revision) {
            self.revision = Some(revision);
            let mut rows = ready_rows(self.runtime.ready());
            self.output.ensure(ctx.device, rows.len() as u32);
            rows.resize(self.output.rows as usize, ImpostorReadyRow::PADDING);
            ctx.queue
                .write_buffer(&self.output.buffer, 0, bytemuck::cast_slice(&rows));
            self.output.content_generation += 1;
        }
        SceneDerivationOutput {
            buffers: vec![(IMPOSTOR_READY_KEY, self.output.handle())],
            flushed: Vec::new(),
            recorded: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::MeshGeometryKey;
    use helio_mesh_api::PackedVertex;

    #[test]
    fn an_atlas_outlives_its_host_for_a_rebuilt_one_and_a_repainted_one_does_not() {
        let key = 0xA71A5_u128;
        let atlas = Arc::new(Atlas::new("retained.mesh".into(), key));
        retained_atlases().push((Arc::clone(&atlas), None));
        let weak = Arc::downgrade(&atlas);
        let idle = Duration::from_secs(60);
        let now = Instant::now();
        // A host holds it: nothing is let go.
        release_idle_atlases(idle, now + idle * 3);
        assert!(weak.upgrade().is_some());
        // The host goes: the retained copy keeps it for the next one.
        drop(atlas);
        release_idle_atlases(idle, now);
        release_idle_atlases(idle, now + idle / 2);
        assert!(weak.upgrade().is_some(), "kept for a rebuilt renderer");
        // Nobody wants it any more: let go after the idle time.
        release_idle_atlases(idle, now + idle * 2);
        assert!(weak.upgrade().is_none(), "released");

        // A repainted mesh's atlas is forgotten at once, not kept.
        let atlas = Arc::new(Atlas::new("repainted.mesh".into(), key + 1));
        retained_atlases().push((Arc::clone(&atlas), None));
        forget(key + 1, &atlas);
        let weak = Arc::downgrade(&atlas);
        drop(atlas);
        assert!(weak.upgrade().is_none());
    }

    fn mesh(content: u128, impostor: bool) -> StaticMeshComponent {
        StaticMeshComponent {
            impostor,
            geometry_key: MeshGeometryKey(content),
            vertices: vec![PackedVertex::default(); 3].into(),
            indices: vec![0, 1, 2].into(),
            ..Default::default()
        }
    }

    #[test]
    fn a_dead_load_job_fails_the_atlas_and_a_dead_read_reads_nothing() {
        let atlas = Arc::new(Atlas::new("lost.mesh".into(), 0x10_57));
        drop(fails_unanswered(Arc::clone(&atlas)));
        assert!(matches!(atlas.result.get(), Some(Err(Failure::Failed(_)))));

        let cell = Reading::default();
        drop(unread_unanswered(Arc::clone(&cell)));
        assert!(matches!(cell.get(), Some(None)));
    }

    #[test]
    fn the_key_covers_the_geometry_and_the_surfaces() {
        assert_eq!(impostor_key(&mesh(7, false)), None);
        let a = impostor_key(&mesh(7, true)).unwrap();
        assert_eq!(impostor_key(&mesh(7, true)), Some(a));
        assert_ne!(impostor_key(&mesh(8, true)), Some(a));
        let mut red = mesh(7, true);
        let mut slot = crate::components::StaticMeshMaterialSlot::default();
        slot.imported_surface.base_color = [1.0, 0.0, 0.0, 1.0];
        red.material_slots.slots.push(slot);
        assert_ne!(impostor_key(&red), Some(a));
        red.material_slots.slots[0].imported_surface.alpha = 0.5;
        assert_eq!(impostor_key(&red), None, "blended surfaces have none");
    }

    #[test]
    fn only_a_glowing_mesh_takes_another_identity() {
        let mut lit = mesh(7, true);
        lit.material_slots
            .slots
            .push(crate::components::StaticMeshMaterialSlot::default());
        let dark = identity(&lit).unwrap();
        // The key a mesh that gives off nothing had before there was emission.
        let slots = [("", lit.material_slots.slots[0].imported_surface)];
        let plain = serde_json::to_vec(&(dark.shape.to_le_bytes(), slots, place(&lit))).unwrap();
        assert_eq!(dark.content, twox_hash::XxHash3_128::oneshot(&plain).max(1));
        lit.material_slots.slots[0].imported_surface.emissive = [1.0; 3];
        lit.material_slots.slots[0]
            .imported_surface
            .emissive_intensity = 2.0;
        let surface = lit.material_slots.slots[0].imported_surface;
        let slots = [("", surface)];
        let plain = serde_json::to_vec(&(dark.shape.to_le_bytes(), slots, place(&lit))).unwrap();
        let glowing = identity(&lit).unwrap();
        assert_ne!(
            glowing.content,
            twox_hash::XxHash3_128::oneshot(&plain).max(1)
        );
        assert_eq!(
            glowing.shape, dark.shape,
            "a shipped game's check is of the geometry"
        );

        // A material's glow is in the fingerprint of what it is made of.
        let material = MaterialInputs {
            definition: vec![1],
            ..Default::default()
        };
        let before = serde_json::to_vec(&[(&material.definition, Vec::<[u8; 16]>::new())]).unwrap();
        let fingerprint_of = |m: &MaterialInputs| fingerprint(std::slice::from_ref(m)).unwrap();
        assert_eq!(
            fingerprint_of(&material),
            twox_hash::XxHash3_128::oneshot(&before)
        );
        let emits = MaterialInputs {
            emits: true,
            ..material.clone()
        };
        assert_ne!(fingerprint_of(&emits), fingerprint_of(&material));
    }

    #[test]
    fn the_built_in_bake_keeps_the_stored_identity_and_other_options_change_it() {
        let identity = identity(&mesh(7, true)).unwrap();
        // Atlases stored before the bake settings existed stay current.
        assert_eq!(baked_with(identity, &BakeOptions::default()), identity);
        let options = [
            BakeOptions {
                grid: 16,
                ..Default::default()
            },
            BakeOptions {
                resolution: 448,
                ..Default::default()
            },
            BakeOptions {
                mapping: helio_impostor_format::ViewMapping::Sphere,
                ..Default::default()
            },
            BakeOptions {
                supersample: 2,
                ..Default::default()
            },
            BakeOptions {
                occlusion_rays: 8,
                ..Default::default()
            },
            BakeOptions {
                occlusion_range: 0.5,
                ..Default::default()
            },
            BakeOptions {
                texel: 0.055,
                ..Default::default()
            },
            BakeOptions {
                texel: 0.055,
                max_resolution: 512,
                ..Default::default()
            },
            BakeOptions {
                visibility_rays: 12,
                ..Default::default()
            },
        ];
        let mut seen = std::collections::HashSet::new();
        for o in &options {
            let other = baked_with(identity, o);
            assert_ne!(other.content, identity.content, "{o:?}");
            assert_ne!(other.shape, identity.shape, "{o:?}");
            assert_eq!(other.materials, identity.materials);
            assert!(seen.insert(other.content), "{o:?} collides");
        }
    }

    #[test]
    fn a_plan_put_off_keeps_frames_coming_only_under_a_budget() {
        let mut host = ImpostorHost::new();
        host.replan = true;
        assert!(!host.pending(), "no budget: nothing is planned");
        host.bake.budget_bytes = 1;
        assert!(host.pending());
    }

    #[test]
    fn an_atlas_under_way_keeps_frames_coming_until_it_settles() {
        let mut host = ImpostorHost::new();
        assert!(!host.pending());
        let mut wanted = Wanted::new(Arc::new(Atlas::new("tree".into(), 9)));
        wanted.settled = false;
        host.wanted.insert(9, wanted);
        assert!(host.pending());
        host.wanted.get_mut(&9).unwrap().settled = true;
        assert!(!host.pending());
    }

    #[test]
    fn a_change_of_bake_options_gives_every_atlas_up_and_a_budget_change_does_not() {
        let mut host = ImpostorHost::new();
        let atlas = Arc::new(Atlas::new("tree".into(), 7));
        atlases().insert(7, Arc::downgrade(&atlas));
        let mut wanted = Wanted::new(atlas.clone());
        wanted.settled = true;
        host.wanted.insert(7, wanted);
        let budget = ImpostorBakeSettings {
            budget_bytes: 1 << 30,
            ..host.bake
        };
        host.set_bake_settings(budget);
        assert!(
            host.wanted.contains_key(&7),
            "a budget change keeps the atlas"
        );
        let rebake = ImpostorBakeSettings {
            options: BakeOptions {
                resolution: 448,
                ..Default::default()
            },
            ..budget
        };
        host.set_bake_settings(rebake);
        assert!(
            host.wanted.is_empty(),
            "other bake options load or bake again"
        );
        assert!(
            atlases().get(&7).and_then(Weak::upgrade).is_none(),
            "and are asked for afresh"
        );
    }

    #[test]
    fn the_instances_follow_the_change_journal() {
        let mut world = World::new();
        let a = world.spawn();
        world.insert(a, mesh(7, true));
        let mut host = ImpostorHost::new();
        assert!(host.follow(&world));
        assert_eq!(host.by_key.len(), 1);
        assert!(!host.follow(&world));
        world.get_mut::<StaticMeshComponent>(a).unwrap().impostor = false;
        assert!(host.follow(&world));
        assert!(host.by_key.is_empty());
    }

    #[test]
    fn ready_rows_are_sorted_by_key() {
        let rows = ready_rows(vec![(1 << 100, 0), (5, 1), (1 << 40, 2)]);
        assert_eq!(rows.iter().map(|r| r.slot).collect::<Vec<_>>(), [1, 2, 0]);
        assert_eq!(rows[0].key, [5, 0, 0, 0]);
    }

    fn impostor(frame: u32, mips: u32) -> Impostor {
        let desc = ImpostorDesc {
            mapping: helio_impostor_format::ViewMapping::Hemisphere,
            grid: 2,
            frame: [frame, frame],
            square: frame,
            mips,
            center: Vec3::ZERO,
            radius: 1.0,
            bounds_min: -Vec3::ONE,
            bounds_max: Vec3::ONE,
            emissive: 0.0,
            light_through: Default::default(),
        };
        Impostor {
            desc,
            levels: (0..mips)
                .map(|l| {
                    std::array::from_fn(|m| {
                        (0..desc.level_texels(l))
                            .map(|i| [(i * 7 + m * 40) as u8, (i * 3) as u8, 128, 200])
                            .collect()
                    })
                })
                .collect(),
        }
    }

    #[test]
    fn a_compressed_atlas_is_a_quarter_and_less_and_valid() {
        let i = impostor(256, 6);
        let raw = gpu_texels(&i, false);
        assert_eq!(raw.bytes(), i.bytes() as u64);
        let bc = gpu_texels(&i, true);
        bc.validate().unwrap();
        assert_eq!(bc.levels(), 6);
        assert_eq!(bc.surface_level(), 1);
        let ratio = bc.bytes() as f64 / raw.bytes() as f64;
        // 3.25 bytes a texel against 16 (the mips keep the ratio).
        assert!((ratio - 3.25 / 16.0).abs() < 0.01, "{ratio}");
    }

    /// A smooth atlas, as a bake's colour, depth and normal maps mostly are (BC is close on them).
    fn smooth(frame: u32, mips: u32) -> Impostor {
        let mut i = impostor(frame, mips);
        for (l, maps) in i.levels.iter_mut().enumerate() {
            let [w, _] = i.desc.level_size(l as u32);
            for (m, texels) in maps.iter_mut().enumerate() {
                for (n, t) in texels.iter_mut().enumerate() {
                    let (x, y) = (n as u32 % w, n as u32 / w);
                    *t = [
                        (x * 255 / w) as u8,
                        (y * 255 / w) as u8,
                        (40 * m) as u8,
                        255,
                    ];
                }
            }
        }
        i
    }

    #[test]
    fn a_compressed_atlas_decodes_to_what_a_device_without_bc_samples() {
        let i = smooth(64, 4);
        let bc = gpu_texels(&i, true);
        let decoded = decoded_texels(bc.clone());
        decoded.validate().unwrap();
        assert_eq!(decoded.levels(), bc.levels());
        assert_eq!(decoded.surface_level(), bc.surface_level());
        for (map, (d, c)) in decoded.maps.iter().zip(&bc.maps).enumerate() {
            assert_eq!(d.format, TexelFormat::Rgba8, "map {map}");
            assert_eq!(
                (d.first_level, d.levels.len()),
                (c.first_level, c.levels.len()),
                "map {map}"
            );
            let two = c.format == TexelFormat::Bc5;
            let level = d.first_level as usize;
            let original = &i.levels[level][map];
            for (t, o) in d.levels[0].chunks_exact(4).zip(original) {
                // Red and green as stored, within the codec's error.
                assert!(
                    (t[0] as i32 - o[0] as i32).abs() <= 6
                        && (t[1] as i32 - o[1] as i32).abs() <= 6,
                    "map {map}: {t:?} {o:?}"
                );
                // A BC5 map samples blue 0 and alpha 1, as the hardware gives them.
                if two {
                    assert_eq!((t[2], t[3]), (0, 255), "map {map}");
                }
            }
        }
        // Four bytes a texel: the extra memory a device without BC pays.
        assert!(decoded.bytes() > 3 * bc.bytes());
    }

    #[test]
    fn a_device_without_bc_takes_a_decoded_atlas() {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        // The software adapter where there is one; any adapter otherwise. Either way the device is made
        // without TEXTURE_COMPRESSION_BC, as on hardware that has none.
        let adapter = [true, false].into_iter().find_map(|fallback| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::None,
                compatible_surface: None,
                force_fallback_adapter: fallback,
                apply_limit_buckets: false,
            }))
            .ok()
        });
        let Some(adapter) = adapter else {
            eprintln!("no adapter: skipped");
            return;
        };
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("device");
        assert!(
            !device
                .features()
                .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
        );
        let bc = gpu_texels(&smooth(64, 4), true);
        assert!(!helio_pass_impostor::AtlasGpu::can_take(&device, &bc));
        let decoded = Arc::new(decoded_texels(bc));
        assert!(helio_pass_impostor::AtlasGpu::can_take(&device, &decoded));
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let gpu =
            helio_pass_impostor::AtlasGpu::new(&device, &queue, decoded, "decoded.mesh", None);
        gpu.advance(&queue, 0);
        assert!(gpu.is_complete());
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        assert!(pollster::block_on(scope.pop()).is_none());
    }

    /// The occupancy the march skips by is built from what the sampler reads, so it holds for a block
    /// compressed atlas at every resolution the streaming can have resident: no hit is lost or moved.
    #[test]
    fn a_compressed_atlas_s_occupancy_loses_no_hit_at_any_streamed_resolution() {
        use helio_pass_impostor::{
            AtlasGpu, BatchRay, BatchTracer, ImpostorAtlas, TileBuilder, coarsest_base,
        };

        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .ok()
        .filter(|adapter| {
            adapter
                .features()
                .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
        });
        let Some(adapter) = adapter else {
            eprintln!("no adapter with BC: skipped");
            return;
        };
        let features = helio::required_wgpu_features(
            adapter.features() - wgpu::Features::EXPERIMENTAL_RAY_QUERY,
        ) | wgpu::Features::TEXTURE_COMPRESSION_BC;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: features,
            required_limits: helio::required_wgpu_limits(adapter.limits()),
            experimental_features: helio::required_experimental_features(features),
            ..Default::default()
        }))
        .expect("device");

        // A few solid specks a view, each at its own depth: what block compression and an occupancy
        // bit are least forgiving of.
        let mut speckled = impostor(256, 4);
        let desc = speckled.desc;
        for (level, maps) in speckled.levels.iter_mut().enumerate() {
            let [w, _] = desc.level_size(level as u32);
            for (n, texel) in maps[helio_impostor_format::MAP_DEPTH]
                .iter_mut()
                .enumerate()
            {
                let (x, y) = (n as u32 % w, n as u32 / w);
                let solid = (x / 2 + y / 2 * 31) % 37 == 0;
                *texel = [
                    (x / 4 * 17 + y / 4 * 29) as u8,
                    if solid { 255 } else { 0 },
                    0,
                    255,
                ];
            }
        }
        let full = gpu_texels(&speckled, true);
        assert!(full.maps.iter().all(|m| m.format.is_block_compressed()));

        let tracer = BatchTracer::new(&device);
        let builder = TileBuilder::new(&device);
        let coarsest = coarsest_base(&desc);
        assert!(coarsest >= 1, "the atlas streams");
        for base in 0..=coarsest {
            let texels = full.from_level(base);
            let desc = texels.desc;
            let gpu = AtlasGpu::new(&device, &queue, Arc::new(texels), "", None);
            gpu.advance(&queue, 0);
            let atlas = ImpostorAtlas::bind(&device, tracer.atlas_layout(), gpu);
            let mut state = 5u32;
            let mut next = move || {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / (1u32 << 24) as f32
            };
            let rays: Vec<BatchRay> = (0..100_000u32)
                .map(|i| {
                    // From above, where the hemisphere atlas has its views.
                    let y = next();
                    let a = std::f32::consts::TAU * next();
                    let r = (1.0 - y * y).sqrt();
                    let origin =
                        desc.center + Vec3::new(r * a.cos(), y, r * a.sin()) * (3.0 * desc.radius);
                    let target = desc.center
                        + (Vec3::new(next(), next(), next()) * 2.0 - Vec3::ONE) * desc.radius;
                    BatchRay {
                        origin: origin.to_array(),
                        level: i % desc.mips,
                        direction: (target - origin).normalize().to_array(),
                        pad: 0,
                        xi: [next(), next(), next(), next()],
                    }
                })
                .collect();
            let (marched, _) = tracer.trace(&device, &queue, &atlas, &rays);

            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut cmds = helio_core::CommandRecorder::from_encoder(&mut encoder);
                let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: None,
                });
                assert!(builder.record(&device, &mut pass, atlas.gpu()));
            }
            queue.submit([encoder.finish()]);

            let (skipped, _) = tracer.trace(&device, &queue, &atlas, &rays);
            let hits = marched.iter().filter(|h| h.hit != 0).count();
            let dropped = marched
                .iter()
                .zip(&skipped)
                .filter(|(a, b)| a.hit != 0 && bytemuck::bytes_of(*a) != bytemuck::bytes_of(*b))
                .count();
            assert!(hits > 100, "base {base}: {hits} hits");
            assert_eq!(dropped, 0, "base {base}: the occupancy lost or moved a hit");
        }
    }

    #[test]
    fn levels_that_are_not_whole_blocks_stay_raw() {
        // One view of 6 x 6 texels: not whole 4 x 4 blocks.
        let mut i = impostor(6, 1);
        i.desc.grid = 1;
        for map in i.levels[0].iter_mut() {
            map.truncate(36);
        }
        let t = gpu_texels(&i, true);
        assert!(t.maps.iter().all(|m| m.format == TexelFormat::Rgba8));
        t.validate().unwrap();
    }

    #[test]
    fn block_compression_keeps_depth_and_coverage_close() {
        // A smooth depth ramp and a coverage edge, as a bake writes them.
        let mut i = impostor(64, 1);
        let [w, _] = i.desc.level_size(0);
        for (n, t) in i.levels[0][helio_impostor_format::MAP_DEPTH]
            .iter_mut()
            .enumerate()
        {
            let (x, y) = (n as u32 % w, n as u32 / w);
            *t = [(x * 2) as u8, if y % 64 < 32 { 255 } else { 0 }, 0, 255];
        }
        let bc = gpu_texels(&i, true);
        let blocks = &bc.maps[helio_impostor_format::MAP_DEPTH].levels[0];
        // Decode BC5 red and green of every block and compare.
        let decode = |b: &[u8], idx: usize| -> u8 {
            let (a, c) = (b[0] as i32, b[1] as i32);
            let bits = u64::from_le_bytes([b[2], b[3], b[4], b[5], b[6], b[7], 0, 0]);
            let k = ((bits >> (3 * idx)) & 7) as i32;
            let v = if a > c {
                match k {
                    0 => a,
                    1 => c,
                    _ => ((8 - k) * a + (k - 1) * c) / 7,
                }
            } else {
                match k {
                    0 => a,
                    1 => c,
                    6 => 0,
                    7 => 255,
                    _ => ((6 - k) * a + (k - 1) * c) / 5,
                }
            };
            v as u8
        };
        let bw = (w / 4) as usize;
        let mut worst = [0i32; 2];
        for (n, t) in i.levels[0][helio_impostor_format::MAP_DEPTH]
            .iter()
            .enumerate()
        {
            let (x, y) = (n % w as usize, n / w as usize);
            let block = &blocks[((y / 4) * bw + x / 4) * 16..][..16];
            let idx = (y % 4) * 4 + x % 4;
            for c in 0..2 {
                let got = decode(&block[c * 8..c * 8 + 8], idx) as i32;
                worst[c] = worst[c].max((got - t[c] as i32).abs());
            }
        }
        assert!(worst[0] <= 2 && worst[1] <= 2, "{worst:?}");
    }

    fn loaded() -> Loaded {
        Loaded::new(
            Arc::new(AtlasTexels::raw(&Impostor {
                desc: ImpostorDesc {
                    mapping: helio_impostor_format::ViewMapping::Sphere,
                    grid: 1,
                    frame: [4, 4],
                    square: 4,
                    mips: 1,
                    center: Vec3::ZERO,
                    radius: 1.0,
                    bounds_min: -Vec3::ONE,
                    bounds_max: Vec3::ONE,
                    emissive: 0.0,
                    light_through: Default::default(),
                },
                levels: vec![std::array::from_fn(|_| vec![[1, 2, 3, 4]; 16])],
            })),
            None,
        )
    }

    #[test]
    fn the_host_holds_the_texels_only_until_a_renderer_has_them() {
        let loaded = loaded();
        assert_eq!(loaded.bytes(), 4 * 16 * 4);
        assert_eq!(
            loaded.held_bytes(),
            loaded.bytes(),
            "held for the first renderer"
        );
        let first = loaded.source(0);
        assert!(first.data.is_some());
        assert_eq!(first.bytes, loaded.bytes());
        // A second renderer, while the first still uploads, gets them too.
        let second = loaded.source(0);
        assert!(second.data.is_some());
        drop((first, second));
        assert_eq!(loaded.held_bytes(), 0, "nothing keeps a copy any more");
        let late = loaded.source(0);
        assert!(
            late.data.is_none(),
            "a late renderer has the device's textures or reloads"
        );
        assert_eq!(late.version, loaded.version_from(0));
    }

    #[test]
    fn a_stored_atlas_is_read_again_without_its_finest_levels() {
        let folder = tempfile::tempdir().unwrap();
        let identity = Identity {
            content: 1,
            shape: 2,
            materials: 3,
        };
        let impostor = impostor(256, 4);
        let store = Store::beside(folder.path().join("tree.mesh.impostor"));
        store.save(&impostor, identity);
        let origin = Origin {
            store,
            identity,
            compress: false,
        };
        let whole = AtlasTexels::raw(&impostor);
        assert_eq!(read_again(&origin, 0).unwrap(), whole);
        assert_eq!(read_again(&origin, 2).unwrap(), whole.from_level(2));
    }

    #[test]
    fn every_load_has_its_own_version() {
        assert_ne!(loaded().version, loaded().version);
    }

    #[cfg(feature = "prepare")]
    #[test]
    fn packed_normals_unpack() {
        let vertex = PackedVertex::from_components(
            [0.0; 3],
            [0.0, -1.0, 0.0],
            [0.0; 2],
            [1.0, 0.0, 0.0],
            1.0,
        );
        assert!(unpack_normal(vertex.normal).dot(-Vec3::Y) > 0.999);
    }
}
