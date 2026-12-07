//! The CPU side of mesh impostors for a host: which meshes with `impostor`
//! set need an atlas, loading it or baking it as a background task, handing it
//! to the renderer's [`ImpostorRuntime`], and publishing which are ready to
//! the GPU.
//!
//! ```text
//! host frame          ImpostorHost::sync(world)
//!                       - StaticMeshComponent change journal -> the instances
//!                         with an atlas wanted, by [`impostor_key`]
//!                       - per wanted key: load or bake its atlas (a
//!                         `helio_tasks` job, shared by every renderer), then
//!                         ImpostorRuntime::insert
//!                       - a baking atlas is traced on this renderer's GPU
//!                         (`impostor_materials`)
//! host frame          ImpostorHost::stream(mirror)
//!                       - asks the texture residency for the levels the
//!                         bakes read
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
//! ([`crate::impostor_store`]), from where it ships with it; a shipped game
//! never bakes. Until a mesh's atlas is resident its instances draw their
//! geometry.
//!
//! What the atlases cost and how long they took is published as frame
//! statistics ([`ImpostorHost::report`]), a Memory Explorer table
//! ([`memory_rows`]) and video memory claims ([`vram_claims`]).

use std::collections::{HashMap, HashSet};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use glam::{Vec2, Vec3, Vec4};
use helio_component::texture_demand::{self, DemandEntry};
use helio_core::{SceneDerivation, SceneDerivationContext, SceneDerivationOutput};
use helio_impostor_bake::BakeOptions;
use helio_pass_impostor::{AtlasMap, AtlasTexels, ImpostorBakeSettings, TexelFormat};
use helio_impostor_format::{Identity, Impostor, ImpostorDesc, FORMAT_VERSION};
use helio_mats::asset::MaterialInputs;
use helio_mats::instance::MaterialInstanceComponent;
use helio_pass_impostor::{AtlasSource, BakeJob, ImpostorRuntime};
use pulsar_scenedb::gpu::GpuMirrorHandle;
use pulsar_scenedb::{
    ChangeCursor, ChangeRead, ComponentChange, ComponentChangeKind, Entity, World,
};

use crate::components::StaticMeshComponent;
use crate::impostor_findings::{self as findings, Note};
use crate::impostor_materials::{signature, BakeRequest, Evaluation, Request, Update};
use crate::impostor_store::{place, Store};
use crate::virtual_geometry_instances::{Output, IMPOSTOR_READY_KEY, IMPOSTOR_READY_ROW_BYTES};

/// Bumps whenever the same mesh and surfaces would bake differently.
const BAKE_REVISION: u32 = 3;

/// The least opacity a slot may have in an atlas.
pub(crate) const OPAQUE_ALPHA: f32 = 0.999;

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
fn identity(mesh: &StaticMeshComponent) -> Option<Identity> {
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

/// Why a key has no atlas.
#[derive(Debug)]
enum Failure {
    /// The host tracing its bake went away: another may bake it.
    Abandoned,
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

/// One atlas being loaded or baked, or the outcome. Shared by every renderer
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
    let mut held = atlases();
    if held
        .get(&key)
        .is_some_and(|weak| std::ptr::eq(weak.as_ptr(), Arc::as_ptr(atlas)))
    {
        held.remove(&key);
    }
}

/// The atlases some host holds, by key.
fn atlases() -> std::sync::MutexGuard<'static, HashMap<u128, Weak<Atlas>>> {
    static ATLASES: OnceLock<Mutex<HashMap<u128, Weak<Atlas>>>> = OnceLock::new();
    ATLASES
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The atlas of `key`, starting its load-or-bake from `mesh` if no host has;
/// the host that starts it also traces its bake.
fn request(
    key: u128,
    mesh: &StaticMeshComponent,
    runtime: &ImpostorRuntime,
    options: BakeOptions,
    compress: bool,
) -> (Arc<Atlas>, Option<Evaluation>) {
    let mut held = atlases();
    if let Some(atlas) = held.get(&key).and_then(Weak::upgrade) {
        return (atlas, None);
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
    let (requests, evaluation) = Evaluation::new(runtime);
    spawn(key, mesh, Arc::clone(&atlas), requests, options, compress);
    (atlas, Some(evaluation))
}

/// An owned copy of what a bake traces.
struct Source {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<Vec2>,
    tangents: Vec<Vec4>,
    indices: Vec<u32>,
    /// The slot of each triangle.
    materials: Vec<u32>,
}

fn unpack_normal(packed: u32) -> Vec3 {
    let [x, y, z, _] = packed
        .to_le_bytes()
        .map(|b| (b as i8 as f32 / 127.0).max(-1.0));
    Vec3::new(x, y, z).normalize_or(Vec3::Y)
}

impl Source {
    fn of(mesh: &StaticMeshComponent) -> Self {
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

fn load_or_bake(
    task: &helio_tasks::TaskContext,
    identity: Identity,
    store: &Store,
    source: &Source,
    requests: mpsc::Sender<Request>,
    options: &BakeOptions,
) -> Result<Arc<Impostor>, Failure> {
    // A shipped game has only what came with it, and reads no materials.
    let identity = if store.shipped {
        identity
    } else {
        Identity {
            materials: materials(task, &requests)?,
            ..identity
        }
    };
    task.set_phase("Reading the stored atlas");
    if let Some(impostor) = store.load(identity) {
        tracing::info!("impostor: using the stored atlas");
        return Ok(Arc::new(impostor));
    }
    if store.shipped {
        return Err(Failure::Failed(
            "no current atlas came with this mesh; bake it in the editor and package again".into(),
        ));
    }

    let started = std::time::Instant::now();
    let impostor = trace(task, source, &requests, options)?;
    tracing::info!(
        "impostor: baked {} triangles into {} KiB in {:.1} s",
        source.indices.len() / 3,
        impostor.bytes() / 1024,
        started.elapsed().as_secs_f64()
    );

    task.set_phase("Saving the atlas");
    store.save(&impostor, identity);
    Ok(Arc::new(impostor))
}

/// What the mesh's materials are made of, as one identity, asked of the host
/// at the other end of `requests` once they have loaded.
fn materials(
    task: &helio_tasks::TaskContext,
    requests: &mpsc::Sender<Request>,
) -> Result<u128, Failure> {
    task.set_phase("Waiting for the mesh's materials");
    let (reply, told) = mpsc::channel();
    requests
        .send(Request::Surfaces(reply))
        .map_err(|_| Failure::Abandoned)?;
    let inputs = loop {
        match task.wait(|| told.recv_timeout(Duration::from_millis(100))) {
            Ok(inputs) => break inputs.map_err(Failure::Failed)?,
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Err(Failure::Abandoned),
        }
        if task.stop_requested() {
            return Err(Failure::Failed("cancelled".into()));
        }
    };
    task.set_phase("Reading the mesh's textures");
    fingerprint(&inputs).map_err(Failure::Failed)
}

/// One identity of `inputs`: each material's definition and the contents of
/// the files it samples, wherever the project is.
fn fingerprint(inputs: &[MaterialInputs]) -> Result<u128, String> {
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

/// The atlas of `source`, traced by the host at the other end of `requests`.
fn trace(
    task: &helio_tasks::TaskContext,
    source: &Source,
    requests: &mpsc::Sender<Request>,
    options: &BakeOptions,
) -> Result<helio_impostor_format::Impostor, Failure> {
    task.set_phase("Laying the atlas out");
    let mesh = helio_impostor_bake::Mesh {
        positions: &source.positions,
        normals: &source.normals,
        uvs: &source.uvs,
        tangents: &source.tangents,
        indices: &source.indices,
        materials: &source.materials,
    };
    let job = Arc::new(BakeJob::new(&mesh, options).map_err(Failure::Failed)?);
    let (updates, told) = mpsc::channel();
    requests
        .send(Request::Bake(BakeRequest {
            job: job.clone(),
            updates,
        }))
        .map_err(|_| Failure::Abandoned)?;
    task.set_phase("Waiting for the mesh's materials");
    loop {
        match task.wait(|| told.recv_timeout(Duration::from_millis(100))) {
            Ok(Update::Progress(done, texels)) => {
                let percent = done * 100 / texels.max(1);
                task.set_phase(&format!("Baking the atlas: {percent}%"));
            }
            Ok(Update::Done(sheet, tally)) => {
                let sheet = sheet.map_err(Failure::Failed)?;
                tracing::info!(
                    "impostor: {} texels traced in {} batches, {} of them again",
                    job.plan.texels(),
                    tally.batches,
                    tally.again
                );
                task.set_phase("Building the atlas's mips");
                return Ok(job.plan.finish(sheet));
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Err(Failure::Abandoned),
        }
        if task.stop_requested() {
            return Err(Failure::Failed("cancelled".into()));
        }
    }
}

/// `identity` for an atlas baked with `options`: the same as before for the
/// built-in options, so the atlases stored with them stay current; other
/// options are part of the shape (and so of everything stored).
fn baked_with(identity: Identity, options: &BakeOptions) -> Identity {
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
    let mix = |part: u128| {
        let bytes = serde_json::to_vec(&(part.to_le_bytes(), words)).unwrap_or_default();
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
                .map(|l| encode(&impostor.levels[l as usize][map], desc.level_size(l)[0], cook))
                .collect(),
        }
    });
    AtlasTexels {
        desc,
        maps,
        bounds: helio_impostor_format::frame_bounds(impostor),
    }
}

/// Load or bake `key`'s atlas from `mesh` with `options` as a background
/// task, block compressed when `compress` ([`gpu_texels`]).
fn spawn(
    key: u128,
    mesh: &StaticMeshComponent,
    atlas: Arc<Atlas>,
    requests: mpsc::Sender<Request>,
    options: BakeOptions,
    compress: bool,
) {
    let name = atlas.name.clone();
    let source = Source::of(mesh);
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
        helio_tasks::JobSpec::new(format!("Bake impostor: {name}")).owner("meshes"),
        move |task| {
            let result = load_or_bake(task, identity, &store, &source, requests, &options).map(|impostor| {
                task.set_phase("Compressing the atlas");
                let started = Instant::now();
                let texels = gpu_texels(&impostor, compress);
                drop(impostor);
                tracing::info!(
                    "impostor: {name} {} KiB on the GPU, prepared in {:.0} ms",
                    texels.bytes() / 1024,
                    started.elapsed().as_secs_f64() * 1000.0
                );
                Loaded::new(Arc::new(texels))
            });
            match &result {
                Err(Failure::Failed(error)) => {
                    tracing::error!("the impostor of {name} could not be baked: {error}");
                }
                Err(Failure::Abandoned) => {
                    // The next host that wants it starts afresh.
                    forget(key, &atlas);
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

struct Wanted {
    atlas: Arc<Atlas>,
    /// This host's part in baking it.
    evaluation: Option<Evaluation>,
    /// Taken: in the runtime, or failed and reported.
    settled: bool,
    /// Ready, but left out of the runtime by the atlas memory budget.
    over_budget: bool,
}

/// See the module doc. Owned by whoever owns the renderer.
#[derive(Default)]
pub struct ImpostorHost {
    runtime: ImpostorRuntime,
    /// The instances that want an atlas, by key.
    instances: HashMap<Entity, u128>,
    by_key: HashMap<u128, HashSet<Entity>>,
    wanted: HashMap<u128, Wanted>,
    /// The texture levels the bakes read, to ask for ([`Self::stream`]).
    demand: Vec<DemandEntry>,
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
            tracing::info!("impostor: the bake settings changed; loading or baking every atlas again");
            for (key, wanted) in self.wanted.drain() {
                forget(key, &wanted.atlas);
                self.runtime.remove(key);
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

    /// The `impostor_ready` publisher. Install it before the instance
    /// derivation that reads it.
    pub fn ready_derivation(&mut self, device: &wgpu::Device) -> Box<ImpostorReadyPublisher> {
        self.block_compress = device.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        Box::new(ImpostorReadyPublisher::new(device, self.runtime.clone()))
    }

    /// Per-frame service: follows the instances' changes, starts what a new
    /// key needs, evaluates the materials of the bakes it started and hands
    /// finished atlases to the runtime. Cheap when nothing changed: its work
    /// is what changed and what is still baking.
    pub fn sync(&mut self, world: &World, mirror: &GpuMirrorHandle) {
        let mut report = self.follow(world);
        if self.materials_changed(world) {
            report |= self.drop_repainted(world);
        }
        report |= self.reload_starved();
        if !report
            && self.wanted.len() == self.by_key.len()
            && self.wanted.values().all(|w| w.settled)
        {
            return;
        }
        self.wanted.retain(|key, wanted| {
            let used = self.by_key.contains_key(key);
            if !used && wanted.settled {
                self.runtime.remove(*key);
            }
            used
        });
        let mut unsettled = self.wanted.values().filter(|w| !w.settled).count();
        for (&key, entities) in &self.by_key {
            if unsettled < self.bake.at_once && !self.wanted.contains_key(&key) {
                let mesh = entities
                    .iter()
                    .find_map(|entity| world.get::<StaticMeshComponent>(*entity));
                if let Some(mesh) = mesh {
                    let (atlas, evaluation) =
                        request(
                            key,
                            mesh,
                            &self.runtime,
                            self.bake.options,
                            self.block_compress && self.bake.compress,
                        );
                    unsettled += 1;
                    self.wanted.insert(
                        key,
                        Wanted {
                            atlas,
                            evaluation,
                            settled: false,
                            over_budget: false,
                        },
                    );
                }
            }
        }
        let mut abandoned = Vec::new();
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
                    wanted.evaluation = None;
                    report = true;
                }
                Some(Ok(loaded)) => {
                    room = room.saturating_sub(loaded.bytes);
                    self.runtime.set_name(key, &wanted.atlas.name);
                    if self.runtime.insert(key, loaded.source()).is_none() {
                        tracing::warn!(
                            "impostor: every atlas slot is taken ({}); a mesh keeps its geometry",
                            helio_pass_impostor::MAX_SLOTS
                        );
                    }
                    wanted.settled = true;
                    wanted.evaluation = None;
                }
                // Not asked for again until nobody wants it.
                Some(Err(Failure::Failed(_))) => {
                    wanted.settled = true;
                    wanted.evaluation = None;
                    report = true;
                }
                Some(Err(Failure::Abandoned)) => abandoned.push(key),
                None => {
                    let entity = self.by_key.get(&key).and_then(|set| set.iter().next());
                    if let (Some(evaluation), Some(&entity)) = (&mut wanted.evaluation, entity) {
                        evaluation.serve(&self.runtime, world, mirror, entity, &mut self.demand);
                        if let Some(materials) = evaluation.signature() {
                            let _ = wanted.atlas.materials.set(materials);
                        }
                    }
                }
            }
        }
        for key in abandoned {
            self.wanted.remove(&key);
        }
        if report {
            self.findings.publish(self.current_findings());
        }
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
            }
        }
        !starved.is_empty()
    }

    /// Adds this host's atlases to the frame statistics. Nothing is added
    /// while no mesh wants one.
    pub fn report(&self, stats: &helio_core::stats::FrameStats) {
        use helio_mesh_api::stats as named;
        if self.by_key.is_empty() {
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
        let pending = (self.by_key.len() as u64).saturating_sub(resident + failed);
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

    /// Asks the texture residency for the levels the bakes read. Call it each
    /// frame after [`Self::sync`], with the scene unlocked: it may start
    /// uploads.
    pub fn stream(&mut self, mirror: &GpuMirrorHandle) {
        if !self.demand.is_empty() {
            texture_demand::submit(mirror, &self.demand);
            self.demand.clear();
        }
    }

    fn current_findings(&self) -> Vec<pulsar_findings::Finding> {
        let failed = self.wanted.iter().filter_map(|(key, wanted)| {
            let Some(Err(Failure::Failed(reason))) = wanted.atlas.result.get() else {
                return None;
            };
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

/// A row of `impostor_ready`: a resident atlas.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ImpostorReadyRow {
    /// The [`impostor_key`], low word first.
    pub key: [u32; 4],
    pub slot: u32,
    pub _pad: [u32; 3],
}

impl ImpostorReadyRow {
    /// Past the last atlas: sorts last and matches nothing.
    const PADDING: Self = Self {
        key: [u32::MAX; 4],
        slot: 0,
        _pad: [0; 3],
    };
}

const _: () = assert!(std::mem::size_of::<ImpostorReadyRow>() as u64 == IMPOSTOR_READY_ROW_BYTES);

fn ready_rows(mut ready: Vec<(u128, u32)>) -> Vec<ImpostorReadyRow> {
    ready.sort_unstable_by_key(|(key, _)| *key);
    ready
        .into_iter()
        .map(|(key, slot)| ImpostorReadyRow {
            key: crate::components::key_words(key),
            slot,
            _pad: [0; 3],
        })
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
            Wanted { atlas: atlas.clone(), evaluation: None, settled: true, over_budget: false },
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
