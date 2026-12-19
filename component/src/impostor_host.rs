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
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

#[cfg(feature = "prepare")]
use glam::{Vec2, Vec4};
#[cfg(any(feature = "prepare", test))]
use glam::Vec3;
use helio_core::{SceneDerivation, SceneDerivationContext, SceneDerivationOutput};
use helio_impostor_bake::BakeOptions;
use helio_pass_impostor::{AtlasMap, AtlasTexels, ImpostorBakeSettings, TexelFormat};
use helio_impostor_format::{Identity, Impostor, ImpostorDesc, FORMAT_VERSION};
use helio_mats::asset::MaterialInputs;
use helio_mats::instance::MaterialInstanceComponent;
use helio_pass_impostor::{AtlasSource, ImpostorRuntime};
use pulsar_scenedb::{
    ChangeCursor, ChangeRead, ComponentChange, ComponentChangeKind, Entity, World,
};

use crate::components::StaticMeshComponent;
use crate::impostor_findings::{self as findings, Note};
use crate::impostor_materials::{inputs, signature, slot_inputs};
use crate::impostor_owned::Owned;
use crate::components::StaticMeshMaterialSlot;
use crate::impostor_store::{place, Store};
use crate::virtual_geometry_instances::{Output, IMPOSTOR_READY_KEY, IMPOSTOR_READY_ROW_BYTES};

/// Bumps whenever the same mesh and surfaces would bake differently.
const BAKE_REVISION: u32 = 3;

/// The least opacity a slot may have in an atlas.
pub(crate) const OPAQUE_ALPHA: f32 = 0.999;

/// How long a mesh's materials may take to load before it is given up.
const MATERIALS_WAIT: Duration = Duration::from_secs(120);

/// What a shipped game, which prepares nothing, says of a missing atlas.
const NOT_PREPARED: &str =
    "no current atlas came with this mesh; open it in the editor and package again";

/// Whether `mesh` is to have an impostor, and may: rigid, opaque, with its
/// geometry bound.
fn eligible(mesh: &StaticMeshComponent) -> bool {
    mesh.impostor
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
    let content = serde_json::to_vec(&(shape.to_le_bytes(), slots, place(mesh))).ok()?;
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
enum Failure {
    /// No current atlas is stored for these material contents (their
    /// fingerprint).
    NotPrepared(u128),
    Failed(String),
}

/// An atlas that was loaded or baked: what a renderer needs to draw it, and
/// the texels only until each renderer has them on its device. The host keeps
/// no copy of them: a renderer that needs them after that (no atlas of this
/// load on its device) has the atlas loaded again from its file.
struct Loaded {
    /// Which load this is; the key alone does not tell two bakes of one mesh
    /// apart (its materials may have changed).
    version: u64,
    desc: ImpostorDesc,
    bytes: u64,
    /// Waiting for the first renderer to take them.
    handover: Mutex<Option<Arc<AtlasTexels>>>,
    /// The mean look of the atlas, taken once when it loaded: it outlives the texels, so a host
    /// built after a renderer rebuild still has it.
    mean: Arc<crate::impostor_mean_reduce::AtlasMean>,
    /// While any renderer still holds them.
    texels: Weak<AtlasTexels>,
}

impl Loaded {
    fn new(texels: Arc<AtlasTexels>) -> Self {
        static VERSIONS: AtomicU64 = AtomicU64::new(1);
        Self {
            version: VERSIONS.fetch_add(1, Ordering::Relaxed),
            desc: texels.desc,
            bytes: texels.bytes(),
            mean: Arc::new(crate::impostor_mean_reduce::reduce_mean(&texels)),
            texels: Arc::downgrade(&texels),
            handover: Mutex::new(Some(texels)),
        }
    }

    /// What a renderer draws the atlas from. The texels go to the first that
    /// asks and, while it is still uploading them, to others; after that
    /// only the textures remain.
    fn source(&self) -> AtlasSource {
        let taken = self
            .handover
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        AtlasSource {
            version: self.version,
            desc: self.desc,
            bytes: self.bytes,
            data: taken.or_else(|| self.texels.upgrade()),
        }
    }

    /// Bytes of texels this process holds in memory for the atlas.
    fn held_bytes(&self) -> u64 {
        if self.texels.strong_count() > 0 {
            self.bytes
        } else {
            0
        }
    }
}

/// One atlas being loaded, or the outcome. Shared by every renderer
/// that wants the same key.
struct Atlas {
    /// The mesh it is of.
    name: String,
    /// The [`impostor_key`] it is of.
    key: u128,
    requested: Instant,
    result: OnceLock<Result<Loaded, Failure>>,
    /// From the request until the result.
    took: OnceLock<Duration>,
    /// Which material contents it was loaded or baked for
    /// ([`signature`]), once they had loaded.
    materials: OnceLock<u64>,
}

impl Atlas {
    fn new(name: String, key: u128) -> Self {
        Self {
            name,
            key,
            requested: Instant::now(),
            result: OnceLock::new(),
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
fn atlases() -> std::sync::MutexGuard<'static, HashMap<u128, Weak<Atlas>>> {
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
) -> Result<AtlasTexels, Failure> {
    // A shipped game has only what came with it, and reads no materials.
    let mut inputs_seen = String::new();
    let identity = if store.shipped {
        identity
    } else {
        task.set_phase("Reading the mesh's textures");
        let materials = materials.load().map_err(Failure::Failed)?;
        // Each material's definition and file count, for the log of a stale atlas.
        inputs_seen = materials
            .iter()
            .map(|m| format!("{:016x}/{}", twox_hash::XxHash3_64::oneshot(&m.definition), m.files.len()))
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
            return Ok(texels);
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
        return Ok(texels);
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
            Ok(texels)
        }
        None if store.shipped => Err(Failure::Failed(NOT_PREPARED.into())),
        None => {
            // Which part of the identity moved: an atlas that keeps going stale names its cause.
            tracing::info!("impostor: no current atlas: {} (materials {inputs_seen})", store.mismatch(identity));
            Err(Failure::NotPrepared(identity.materials))
        }
    }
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
    let bytes = serde_json::to_vec(&materials).map_err(|error| error.to_string())?;
    Ok(twox_hash::XxHash3_128::oneshot(&bytes))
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
    use helio_component::cooked_texture::{compress_level, CookFormat};
    use helio_impostor_format::{MAPS, MAP_COLOUR, MAP_DEPTH, MAP_NORMAL, MAP_SURFACE};
    use rayon::prelude::*;
    let desc = impostor.desc;
    let levels = (impostor.levels.len() as u32).min(desc.mips);
    let whole_blocks = (0..levels).all(|l| {
        let [w, h] = desc.level_size(l);
        w % 4 == 0 && h % 4 == 0
    });
    if !compress || !whole_blocks || levels == 0 {
        return AtlasTexels::raw(impostor).with_coarse();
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
                .map(|l| encode(&impostor.levels[l as usize][map], desc.level_size(l)[0], cook))
                .collect(),
        }
    });
    AtlasTexels {
        desc,
        maps,
        bounds: helio_impostor_format::frame_bounds(impostor),
        coarse: None,
    }
    // From the blocks just made: what a device decodes is what the grids bound.
    .with_coarse()
}

/// `texels` as RGBA8 for a device that cannot sample BC, decoded on this thread: each level as the
/// hardware would sample it (a BC5 map reads red, green, 0, 1). The levels and the first level of each map
/// stay as stored. Four times the memory of the compressed form (one for BC7's 1 byte a texel), and the
/// shipped atlas is drawn instead of none.
pub(crate) fn decoded_texels(texels: AtlasTexels) -> AtlasTexels {
    use rayon::prelude::*;
    let desc = texels.desc;
    let maps = texels.maps.map(|map| {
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
                let (w, h) = (w as usize, h as usize);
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

/// An atlas as the CPU reference marches it (`helio_impostor_bake::reference`).
pub struct ReferenceAtlas {
    /// RGBA8; a map's levels below its first are zero.
    pub impostor: Impostor,
    pub bounds: Vec<helio_impostor_format::FrameBounds>,
    /// The texels' skip grids, made here when they came without.
    pub coarse: Option<helio_impostor_format::CoarseDepth>,
    /// Whether the texels came with their skip grids.
    pub stored_grids: bool,
}

/// `texels` as the CPU reference marches them: how a stored atlas is measured.
pub fn reference_atlas(texels: AtlasTexels) -> ReferenceAtlas {
    let stored_grids = texels.coarse.is_some();
    let coarse = texels.coarse.clone().or_else(|| texels.coarse_depth());
    let texels = decoded_texels(texels);
    let desc = texels.desc;
    let levels = (0..texels.levels())
        .map(|level| {
            std::array::from_fn(|map| {
                let map = &texels.maps[map];
                match level.checked_sub(map.first_level).and_then(|at| map.levels.get(at as usize)) {
                    Some(bytes) => bytes.as_chunks::<4>().0.to_vec(),
                    None => vec![[0; 4]; desc.level_texels(level)],
                }
            })
        })
        .collect();
    ReferenceAtlas {
        impostor: Impostor { desc, levels },
        bounds: texels.bounds,
        coarse,
        stored_grids,
    }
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
    helio_tasks::submit(
        helio_tasks::JobSpec::new(format!("Load impostor: {name}")).owner("meshes"),
        move |task| {
            let result = read_stored(task, identity, &store, materials, compress).map(|texels| {
                tracing::info!("impostor: {name} {} KiB on the GPU", texels.bytes() / 1024);
                Loaded::new(Arc::new(texels))
            });
            match &result {
                Err(Failure::Failed(error)) => {
                    tracing::error!("the impostor of {name} could not be loaded: {error}");
                }
                Err(Failure::NotPrepared(_)) => {
                    tracing::info!("impostor: {name} has no current atlas stored");
                }
                Ok(loaded) => {
                    let took = atlas.requested.elapsed();
                    let _ = atlas.took.set(took);
                    tracing::info!(
                        "impostor: {name} ready {:.0} ms after it was asked for ({} KiB)",
                        took.as_secs_f64() * 1000.0,
                        loaded.bytes / 1024
                    );
                }
            }
            let _ = atlas.result.set(result);
        },
    );
}

/// The preparation an atlas waits for, in a build that can prepare.
#[cfg(feature = "prepare")]
type Preparing = asset_preparation::Ticket;
#[cfg(not(feature = "prepare"))]
type Preparing = std::convert::Infallible;

struct Wanted {
    atlas: Arc<Atlas>,
    /// Set while the atlas is being prepared.
    preparing: Option<Preparing>,
    /// Why there will be no atlas.
    failed: Option<String>,
    /// Taken: in the runtime, or failed and reported.
    settled: bool,
    /// Ready, but left out of the runtime by the atlas memory budget.
    over_budget: bool,
}

/// See the module doc. Owned by whoever owns the renderer.
#[derive(Default)]
pub struct ImpostorHost {
    runtime: ImpostorRuntime,
    /// The mean look of each resident atlas, published as `impostor_mean`.
    means: crate::impostor_mean_reduce::ImpostorMeans,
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
    /// The project's bake and memory settings ([`Self::set_bake_settings`]).
    bake: ImpostorBakeSettings,
    /// The renderer's device samples BC: atlases are block compressed.
    block_compress: bool,
}

impl ImpostorHost {
    pub fn new() -> Self {
        Self::default()
    }

    /// Takes the project's bake and memory settings. Other bake options give
    /// every atlas up, so each is loaded or baked again with them; a budget
    /// change takes in what now fits and leaves out what no longer does.
    pub fn set_bake_settings(&mut self, bake: ImpostorBakeSettings) {
        if bake == self.bake {
            return;
        }
        let rebake = bake.options != self.bake.options || bake.compress != self.bake.compress;
        let budget_changed = bake.budget_bytes != self.bake.budget_bytes;
        self.bake = bake;
        if rebake {
            tracing::info!("impostor: the bake settings changed; loading every atlas again");
            self.prepared.clear();
            for (key, wanted) in self.wanted.drain() {
                forget(key, &wanted.atlas);
                self.runtime.remove(key);
                self.means.forget(key);
            }
        } else if budget_changed {
            self.apply_budget();
        }
    }

    /// Bytes of the atlases this host put in its runtime.
    fn resident_bytes(&self) -> u64 {
        self.wanted
            .values()
            .filter(|w| w.settled && !w.over_budget)
            .filter_map(|w| w.atlas.resident().map(|l| l.bytes))
            .sum()
    }

    /// After a budget change: leaves out resident atlases past the new budget
    /// (largest first), and asks for those left out that may fit now.
    fn apply_budget(&mut self) {
        let budget = self.bake.budget_bytes;
        if budget != 0 {
            let mut resident: Vec<(u128, u64)> = self
                .wanted
                .iter()
                .filter(|(_, w)| w.settled && !w.over_budget)
                .filter_map(|(&k, w)| w.atlas.resident().map(|l| (k, l.bytes)))
                .collect();
            resident.sort_by_key(|&(key, bytes)| (std::cmp::Reverse(bytes), key));
            let mut total: u64 = resident.iter().map(|&(_, b)| b).sum();
            for (key, bytes) in resident {
                if total <= budget {
                    break;
                }
                total -= bytes;
                self.runtime.remove(key);
                self.means.forget(key);
                if let Some(wanted) = self.wanted.get_mut(&key) {
                    wanted.over_budget = true;
                }
            }
        }
        for wanted in self.wanted.values_mut() {
            if wanted.over_budget {
                // Tried again on the next sync.
                wanted.settled = false;
                wanted.over_budget = false;
            }
        }
        self.findings.publish(self.current_findings());
    }

    /// The atlases the passes draw, for `helio_pass_impostor::with_impostors`.
    pub fn runtime(&self) -> &ImpostorRuntime {
        &self.runtime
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
        self.block_compress = device.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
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
        report |= self.owned.follow(world);
        report |= self.owned.poll();
        if self.materials_changed(world) {
            report |= self.drop_repainted(world);
        }
        report |= self.reload_starved();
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
            }
            used
        });
        self.start(world);
        let mut again = Vec::new();
        let mut room = match self.bake.budget_bytes {
            0 => u64::MAX,
            budget => budget.saturating_sub(self.resident_bytes()),
        };
        for (&key, wanted) in &mut self.wanted {
            if wanted.settled {
                continue;
            }
            match wanted.atlas.result.get() {
                Some(Ok(loaded)) if loaded.bytes > room => {
                    // Kept: tried again when the budget changes.
                    wanted.settled = true;
                    wanted.over_budget = true;
                    report = true;
                }
                Some(Ok(loaded)) => {
                    room = room.saturating_sub(loaded.bytes);
                    self.runtime.set_name(key, &wanted.atlas.name);
                    self.means.set(key, loaded.mean.clone());
                    if self.runtime.insert(key, loaded.source()).is_none() {
                        tracing::warn!(
                            "impostor: every atlas slot is taken ({}); a mesh keeps its geometry",
                            helio_pass_impostor::MAX_SLOTS
                        );
                    }
                    wanted.settled = true;
                }
                // Not asked for again until nobody wants it.
                Some(Err(Failure::Failed(reason))) => {
                    wanted.failed = Some(reason.clone());
                    wanted.settled = true;
                    report = true;
                }
                Some(Err(Failure::NotPrepared(materials))) => {
                    let entity = self.by_key.get(&key).and_then(|set| set.iter().next());
                    let mesh = entity
                        .and_then(|&e| world.get::<StaticMeshComponent>(e))
                        .or_else(|| self.owned.mesh(key));
                    match prepare(wanted, mesh, self.bake.options, *materials, &mut self.prepared) {
                        Step::Waiting => {}
                        Step::Load => again.push(key),
                        Step::Failed(reason) => {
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
                        let since = self.loading_materials.entry(key).or_insert_with(Instant::now);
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
                self.bake.options,
                self.block_compress && self.bake.compress,
            );
            let _ = atlas.materials.set(signature(world, entity));
            loading += 1;
            self.wanted.insert(
                key,
                Wanted {
                    atlas,
                    preparing: None,
                    failed: None,
                    settled: false,
                    over_budget: false,
                },
            );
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
                self.bake.options,
                self.block_compress && self.bake.compress,
            );
            loading += 1;
            self.wanted.insert(
                key,
                Wanted {
                    atlas,
                    preparing: None,
                    failed: None,
                    settled: false,
                    over_budget: false,
                },
            );
        }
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
        for wanted in self.wanted.values().filter(|w| w.settled && !w.over_budget) {
            match wanted.atlas.resident() {
                Some(loaded) => {
                    resident += 1;
                    bytes += loaded.bytes;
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
            self.wanted
                .iter()
                .filter(|(_, w)| w.over_budget)
                .filter_map(|(key, _)| self.notes.get(self.by_key.get(key)?.iter().next()?))
                .map(|note| findings::over_budget(note, budget_mib)),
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
            for (entity, mesh) in world.query::<&StaticMeshComponent>() {
                self.track(entity, impostor_key(mesh));
                self.note(entity, Note::of(mesh));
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
        if let Some(old) = self.instances.remove(&entity) {
            if let Some(set) = self.by_key.get_mut(&old) {
                set.remove(&entity);
                if set.is_empty() {
                    self.by_key.remove(&old);
                }
            }
        }
        if let Some(key) = key {
            self.instances.insert(entity, key);
            self.by_key.entry(key).or_default().insert(entity);
        }
        true
    }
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
    options: BakeOptions,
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
    let Some(mesh) = mesh else { return Step::Waiting };
    let job = crate::impostor_prepare::job(mesh.clone(), options, materials);
    wanted.preparing = Some(asset_preparation::request(job));
    Step::Waiting
}

/// A game prepares nothing.
#[cfg(not(feature = "prepare"))]
fn prepare(
    _: &mut Wanted,
    _: Option<&StaticMeshComponent>,
    _: BakeOptions,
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
                    let key = helio_pass_impostor::AtlasKey {
                        content: atlas.key,
                        version: loaded.version,
                    };
                    let on_devices = helio_pass_impostor::live_atlases()
                        .iter()
                        .filter(|live| live.key == key)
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
    out.extend(claims.into_iter().map(|(name, bytes)| {
        engine_backend::services::vram::VramClaim {
            name,
            owner: owner.to_string(),
            capacity: bytes,
            used: Some(bytes),
        }
    }));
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
    fn the_built_in_bake_keeps_the_stored_identity_and_other_options_change_it() {
        let identity = identity(&mesh(7, true)).unwrap();
        // Atlases stored before the bake settings existed stay current.
        assert_eq!(baked_with(identity, &BakeOptions::default()), identity);
        let options = [
            BakeOptions { grid: 16, ..Default::default() },
            BakeOptions { resolution: 448, ..Default::default() },
            BakeOptions { mapping: helio_impostor_format::ViewMapping::Sphere, ..Default::default() },
            BakeOptions { supersample: 2, ..Default::default() },
            BakeOptions { occlusion_rays: 8, ..Default::default() },
            BakeOptions { occlusion_range: 0.5, ..Default::default() },
            BakeOptions { texel: 0.055, ..Default::default() },
            BakeOptions { texel: 0.055, max_resolution: 512, ..Default::default() },
            BakeOptions { visibility_rays: 12, ..Default::default() },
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
    fn a_change_of_bake_options_gives_every_atlas_up_and_a_budget_change_does_not() {
        let mut host = ImpostorHost::new();
        let atlas = Arc::new(Atlas::new("tree".into(), 7));
        atlases().insert(7, Arc::downgrade(&atlas));
        host.wanted.insert(
            7,
            Wanted {
                atlas: atlas.clone(),
                preparing: None,
                failed: None,
                settled: true,
                over_budget: false,
            },
        );
        let budget = ImpostorBakeSettings { budget_bytes: 1 << 30, ..host.bake };
        host.set_bake_settings(budget);
        assert!(host.wanted.contains_key(&7), "a budget change keeps the atlas");
        let rebake = ImpostorBakeSettings {
            options: BakeOptions { resolution: 448, ..Default::default() },
            ..budget
        };
        host.set_bake_settings(rebake);
        assert!(host.wanted.is_empty(), "other bake options load or bake again");
        assert!(atlases().get(&7).and_then(Weak::upgrade).is_none(), "and are asked for afresh");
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
                    *t = [(x * 255 / w) as u8, (y * 255 / w) as u8, (40 * m) as u8, 255];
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
            assert_eq!((d.first_level, d.levels.len()), (c.first_level, c.levels.len()), "map {map}");
            let two = c.format == TexelFormat::Bc5;
            let level = d.first_level as usize;
            let original = &i.levels[level][map];
            for (t, o) in d.levels[0].chunks_exact(4).zip(original) {
                // Red and green as stored, within the codec's error.
                assert!((t[0] as i32 - o[0] as i32).abs() <= 6 && (t[1] as i32 - o[1] as i32).abs() <= 6, "map {map}: {t:?} {o:?}");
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
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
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
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
        assert!(!device.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC));
        let bc = gpu_texels(&smooth(64, 4), true);
        assert!(!helio_pass_impostor::AtlasGpu::can_take(&device, &bc));
        let decoded = Arc::new(decoded_texels(bc));
        assert!(helio_pass_impostor::AtlasGpu::can_take(&device, &decoded));
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let gpu = helio_pass_impostor::AtlasGpu::new(&device, &queue, decoded, "decoded.mesh", None);
        gpu.advance(&queue, 0);
        assert!(gpu.is_complete());
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        assert!(pollster::block_on(scope.pop()).is_none());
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
        for (n, t) in i.levels[0][helio_impostor_format::MAP_DEPTH].iter_mut().enumerate() {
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
                match k { 0 => a, 1 => c, _ => ((8 - k) * a + (k - 1) * c) / 7 }
            } else {
                match k { 0 => a, 1 => c, 6 => 0, 7 => 255, _ => ((6 - k) * a + (k - 1) * c) / 5 }
            };
            v as u8
        };
        let bw = (w / 4) as usize;
        let mut worst = [0i32; 2];
        for (n, t) in i.levels[0][helio_impostor_format::MAP_DEPTH].iter().enumerate() {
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

    /// Two views of a crown-like depth map: a disc of leaves with a domed, rippled depth and ragged,
    /// holed coverage, on uncovered texels of one depth.
    fn leafy(frame: u32, mips: u32) -> Impostor {
        let mut i = impostor(frame, mips);
        for (l, maps) in i.levels.iter_mut().enumerate() {
            let f = frame >> l;
            let [w, _] = i.desc.level_size(l as u32);
            for (n, t) in maps[helio_impostor_format::MAP_DEPTH].iter_mut().enumerate() {
                let (x, y) = (n as u32 % w, n as u32 / w);
                let view = (y / f) * 2 + x / f;
                let u = ((x % f) as f32 + 0.5) / f as f32 - 0.35 - 0.1 * view as f32;
                let v = ((y % f) as f32 + 0.5) / f as f32 - 0.5;
                let from = u.hypot(v) / 0.3;
                *t = if from < 1.0 {
                    let depth = 90.0 + 90.0 * (1.0 - from * from) + 12.0 * (u * 60.0).sin();
                    let hole = ((x >> l) * 7 + (y >> l) * 13) % 11 == 0;
                    let coverage = if hole { 0.0 } else { ((1.0 - from) * 900.0).min(255.0) };
                    [depth as u8, coverage as u8, 0, 255]
                } else {
                    [30, 0, 0, 255]
                };
            }
        }
        i
    }

    #[test]
    fn a_compressed_atlas_s_skip_grids_change_no_sample_of_what_it_decodes_to() {
        // The grids come from the blocks' exact palette values; the reference marches the eight bits
        // they decode to.
        let texels = gpu_texels(&leafy(128, 4), true);
        assert_eq!(texels.maps[helio_impostor_format::MAP_DEPTH].format, TexelFormat::Bc5);
        assert!(texels.coarse.is_some());
        let atlas = reference_atlas(texels);
        let found = helio_impostor_bake::reference::check_skip(&atlas.impostor, &atlas.bounds, &atlas.coarse.unwrap(), 200_000, 3)
            .unwrap_or_else(|error| panic!("{error}"));
        println!("{found:?}");
        assert!(found.hits > found.rays / 100 && found.samples_skipping < found.samples_plain, "{found:?}");
    }

    #[test]
    fn a_device_marches_a_compressed_atlas_the_same_with_its_skip_grids_and_without() {
        use helio_pass_impostor::{AtlasGpu, BatchRay, BatchTracer, ImpostorAtlas};
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }));
        let Some(adapter) = adapter.ok().filter(|a| a.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC)) else {
            eprintln!("no adapter that samples BC: skipped");
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::TEXTURE_COMPRESSION_BC,
            ..Default::default()
        }))
        .expect("device");
        let with = gpu_texels(&leafy(128, 4), true);
        assert!(with.coarse.is_some());
        let without = AtlasTexels { coarse: None, ..with.clone() };
        let tracer = BatchTracer::new(&device);
        let bind = |texels: AtlasTexels| {
            let gpu = AtlasGpu::new(&device, &queue, Arc::new(texels), "skip test", None);
            gpu.advance(&queue, 0);
            ImpostorAtlas::bind(&device, tracer.atlas_layout(), gpu)
        };
        let mut state = 9u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32
        };
        let rays: Vec<BatchRay> = (0..300_000u32)
            .map(|i| {
                let y = 2.0 * next() - 1.0;
                let a = std::f32::consts::TAU * next();
                let r = (1.0 - y * y).sqrt();
                let origin = Vec3::new(r * a.cos(), y, r * a.sin()) * (0.3 + 3.0 * next());
                let target = Vec3::new(next(), next(), next()) * 2.0 - 1.0;
                BatchRay {
                    origin: origin.to_array(),
                    level: i % 4,
                    direction: (target - origin).normalize_or(Vec3::NEG_Y).to_array(),
                    pad: 0,
                    xi: [next(), next(), next(), next()],
                }
            })
            .collect();
        let skipping = bind(with);
        let (plain, _) = tracer.trace(&device, &queue, &bind(without), &rays);
        let (skipped, _) = tracer.trace(&device, &queue, &skipping, &rays);
        let hits = plain.iter().filter(|hit| hit.hit != 0).count();
        assert!(hits > rays.len() / 100, "{hits} hits");
        let differing = plain
            .iter()
            .zip(&skipped)
            .filter(|(a, b)| bytemuck::bytes_of(*a) != bytemuck::bytes_of(*b))
            .count();
        assert_eq!(differing, 0, "of {} rays, {hits} hits", rays.len());
        // The setting off: the same atlas, the same answers.
        skipping.gpu().set_coarse_skip(&queue, false);
        let (off, _) = tracer.trace(&device, &queue, &skipping, &rays);
        assert!(bytemuck::cast_slice::<_, u8>(&off) == bytemuck::cast_slice::<_, u8>(&plain));
    }

    fn loaded() -> Loaded {
        Loaded::new(Arc::new(AtlasTexels::raw(&Impostor {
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
            },
            levels: vec![std::array::from_fn(|_| vec![[1, 2, 3, 4]; 16])],
        })))
    }

    #[test]
    fn the_host_holds_the_texels_only_until_a_renderer_has_them() {
        let loaded = loaded();
        assert_eq!(loaded.bytes, 4 * 16 * 4);
        assert_eq!(loaded.held_bytes(), loaded.bytes, "held for the first renderer");
        let first = loaded.source();
        assert!(first.data.is_some());
        assert_eq!(first.bytes, loaded.bytes);
        // A second renderer, while the first still uploads, gets them too.
        let second = loaded.source();
        assert!(second.data.is_some());
        drop((first, second));
        assert_eq!(loaded.held_bytes(), 0, "nothing keeps a copy any more");
        let late = loaded.source();
        assert!(late.data.is_none(), "a late renderer has the device's textures or reloads");
        assert_eq!(late.version, loaded.version);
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
