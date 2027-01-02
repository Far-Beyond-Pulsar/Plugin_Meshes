//! The CPU side of virtual geometry for a host (editor, game): which meshes
//! need a `.vgeo`, loading it as a background task (and, in the editor,
//! having a missing one prepared first), handing it to the streaming runtime, cutting each mesh's error-bounded fallback and
//! swapping it in for the full classic geometry, and publishing which assets
//! are ready to the GPU.
//!
//! ```text
//! host frame          VirtualGeometryHost::sync(world, mirror, settings, fallback error)
//!                       - settings -> VgRuntime, VgInstanceControl
//!                       - StaticMeshComponent change journal -> the instances
//!                         with `virtual_geometry` set, by content, and the
//!                         instances showing a fallback
//!                       - per wanted content: load its stored `.vgeo` (a
//!                         `helio_tasks` job; none stored: have it
//!                         prepared on the preparation thread), then
//!                         VgRuntime::request_asset(content), and cut its
//!                         fallback (another job)
//!                       - the instances whose geometry must change
//!                     VirtualGeometryHost::apply(world)
//!                       - swap the fallback in, or the full geometry back
//! scene derivations   VgAssetReadyPublisher  -> `vg_asset_ready` (rows from the runtime)
//!                     VirtualGeometryInstances -> `vg_instances`, `lod_suppressed`,
//!                                                 `classic_suppressed`
//! graph passes        stream pages, cull, raster, shade (helio-presets)
//! ```
//!
//! **Incremental.** The instances are followed through SceneDB's change
//! journal for `StaticMeshComponent` (one full scan when the cursor opens or
//! the journal overflows, as on a world swap), so a frame's work scales with
//! what changed, never with every mesh in the world: an instance is looked at
//! again when it changes, when its content's fallback arrives, or when the
//! renderer starts or stops drawing virtual geometry; a content when its
//! instances change, when its load, preparation or cut ends, or when a setting
//! they read does. The binding of a mesh's geometry is a journaled write, so an
//! instance is seen again once its mesh has loaded. A content no instance asks
//! for any more is released: its pages leave the pool (`VgRuntime::release_asset`)
//! and its cluster data the memory, so a level change gives both back.
//!
//! **Where the cluster data lives.** A mesh with a native `.mesh` file keeps
//! its `.vgeo` as the file's embedded chunk (`mesh_cache::write_embedded_vgeo`),
//! checked against the mesh's content id and the builder's cook revision, so
//! it is built once and ships with the asset. Anything else (generated
//! geometry, a mesh read straight from a source model) is derived data in the
//! project's `.pulsar/cache/vgeo/`, keyed by content id and format version.
//!
//! **Loads and builds are tasks** named after their mesh: the editor shows
//! them in the Tasks window with their phases and log. A build is a
//! preparation job (`asset_preparation`), run by the editor when a mesh is
//! used and by packaging for every mesh it ships; **a game builds nothing**.
//! A failure is an error in the task's log, and the content is tried again
//! the next time an instance asks for it after none did (turning the toggle
//! off and on again). Each fallback cut is a task too.
//!
//! **Only the fallback stays on the GPU.** A mesh's fallback is one cut of its
//! cluster DAG at an explicit error bound (`helio_vg_stream::ProxyOptions::fallback`:
//! the mesh asset's `MeshAssetSettings::vg_fallback_error`, else the
//! project's `fallback_relative_error` of the radius, at most
//! `fallback_largest_error` metres where the mesh is placed, which gives way
//! only to the copies' memory budget: `crate::copy_budget`), with every
//! vertex's attributes and
//! the mesh's material sections. Once it is cut, every instance that uses
//! virtual geometry shows it in place of the full geometry
//! ([`StaticMeshComponent::show_fallback`]): the full geometry's interned GPU
//! ranges are released with their last reference, and its CPU copy is kept
//! once, shared ([`crate::components::FullGeometry`]: the world's asset
//! payload, or for generated geometry one copy for all its instances). What
//! draws classic geometry draws the fallback: the instance itself until its
//! clusters are resident (it never draws nothing), shadows, the world's
//! ray-traced scene (`crate::ray_scene`). Turning `virtual_geometry` off on an
//! instance shows its full geometry again (the property hook), as does the
//! project's mode `Off`, a renderer whose device cannot draw virtual geometry
//! (`VgRuntime::renderer_decision`), or a failed build. A mesh that stores its
//! cluster data is loaded with its fallback and bound to it, so its full
//! geometry is not uploaded at all. The fallback is
//! written into the world, which every renderer of it draws, so it is shown
//! only while all of them draw virtual geometry (`WorldRenderers`): a
//! second viewport with virtual geometry off keeps the full geometry for
//! both. A changed error
//! bound cuts a new fallback; instances keep the old one until it arrives.
//!
//! Until an asset's root pages are resident its instances are not VG-active:
//! they render classically and their authored LOD applies (plan section 3,
//! item 7). Voxels and foliage are other components and stay classic, as do
//! deforming (`Dynamic`) static meshes: clusters are built once, and what
//! moves them afterwards is a transform or a skeleton's joints.
//!
//! **Skinned meshes** (`SkeletalMeshComponent::virtual_geometry`) take part
//! with their finest level of detail and the joints that move it, kept in a
//! file beside the mesh's (`hero.skmesh.vgeo`), and are posed as they are
//! drawn (`crate::pose_table`). They have no fallback: shadows, rays and the
//! drawing before their clusters are resident take the skin cache's vertices,
//! whose level of detail follows the mesh's size on the screen.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use helio_core::{SceneDerivation, SceneDerivationContext, SceneDerivationOutput};
use helio_mesh_api::PackedVertex;
use helio_vg_format::{FORMAT_VERSION, VgAssetReadyRow};
use helio_vg_stream::{
    CutTable, ProxyOptions, VgAssetReport, VgRuntime, VgRuntimeSettings, VgeoBytes, VgeoSource,
    content_words,
};
use pulsar_findings::{Category, Finding, Severity};
#[cfg(feature = "prepare")]
use pulsar_scenedb::SharedSlice;
use pulsar_scenedb::gpu::GpuMirrorHandle;
use pulsar_scenedb::handle_ledger::HandleId;
use pulsar_scenedb::{
    ChangeCursor, ChangeRead, ComponentChange, ComponentChangeKind, Entity, World,
};

use crate::components::{
    Clusters, FallbackCut, FullGeometry, LoadedMesh, MeshAssetPath, MeshGeometry, MeshGeometryKey,
    SkeletalMeshComponent, StaticMeshComponent,
};
use crate::copy_budget::{
    Copy, CopyCuts, CopyMemory, CopySettings, choose, floor_error, ladder, level_of, scale_step,
};
use crate::mesh_cache::MeshSection;
#[cfg(feature = "prepare")]
use crate::virtual_geometry_build;
use crate::virtual_geometry_instances::{
    Output, VG_ASSET_READY_KEY, VG_ASSET_READY_ROW_BYTES, VgInstanceControl, VgInstanceKeys,
    VirtualGeometryInstances,
};

enum HostAsset {
    /// Reading the stored cluster data; `None`: nothing current is stored.
    Loading(mpsc::Receiver<Option<Arc<VgeoBytes>>>),
    NotPrepared,
    /// With where the job leaves what it built.
    #[cfg(feature = "prepare")]
    Preparing(
        asset_preparation::Ticket,
        Arc<std::sync::OnceLock<Arc<VgeoBytes>>>,
    ),
    Ready(Arc<VgeoBytes>),
    Failed,
}

impl HostAsset {
    fn is_running(&self) -> bool {
        match self {
            HostAsset::Loading(_) => true,
            #[cfg(feature = "prepare")]
            HostAsset::Preparing(..) => true,
            HostAsset::NotPrepared | HostAsset::Ready(_) | HostAsset::Failed => false,
        }
    }

    /// What a load or preparation that has ended left; `None` while it runs.
    fn ended(&self) -> Option<HostAsset> {
        match self {
            HostAsset::Loading(rx) => match rx.try_recv() {
                Ok(Some(bytes)) => Some(HostAsset::Ready(bytes)),
                Ok(None) => Some(HostAsset::NotPrepared),
                Err(mpsc::TryRecvError::Disconnected) => Some(HostAsset::Failed),
                Err(mpsc::TryRecvError::Empty) => None,
            },
            #[cfg(feature = "prepare")]
            HostAsset::Preparing(ticket, built) => ticket.poll().map(|outcome| match outcome {
                // Another renderer's job made it: read what it stored.
                Ok(()) => built.get().map_or(HostAsset::NotPrepared, |bytes| {
                    HostAsset::Ready(bytes.clone())
                }),
                Err(_) => HostAsset::Failed,
            }),
            HostAsset::NotPrepared | HostAsset::Ready(_) | HostAsset::Failed => None,
        }
    }
}

/// What a fallback cut job reports.
enum CutResult {
    /// The fallback at the bound asked for (the one in place where that is
    /// its error already).
    Cut(FallbackCut),
    Failed,
}

/// How a fallback is asked for: the project's bounds, and the error settled on
/// for it in the mesh's units (`None`: not yet, its floor).
#[derive(Clone, Copy, Debug, PartialEq)]
struct CutOrder {
    relative: f32,
    coarsest: f32,
    at: Option<f32>,
}

/// One content's fallback.
#[derive(Default)]
struct Fallback {
    /// The one in place.
    current: Option<FallbackCut>,
    /// A cut running.
    job: Option<mpsc::Receiver<CutResult>>,
    /// The error the copies' memory allows it ([`crate::copy_budget`]).
    settled: Option<f32>,
    /// What and at which settings revision the last cut was asked for.
    asked: Option<(CutOrder, u64)>,
}

/// One mesh content the host's instances use.
#[derive(Default)]
struct Content {
    /// The instances with virtual geometry wanted or a fallback shown.
    entities: HashSet<Entity>,
    /// Its `.vgeo`; `None` until an instance wants it (again).
    asset: Option<HostAsset>,
    /// The runtime was asked to stream it, and not told to stop.
    streaming: bool,
    fallback: Fallback,
    /// The largest scale its instances were placed at when they were last
    /// looked at ([`scale_step`]).
    scale: f32,
    /// Generated full geometry kept while its instances show the fallback,
    /// shared by them.
    full: Weak<MeshGeometry>,
}

impl Content {
    fn failed(&self) -> bool {
        matches!(self.asset, Some(HostAsset::Failed))
    }
}

/// One skinned mesh the host's instances use. It has no fallback: its own levels of detail,
/// posed by the skin cache, are what shadows and rays read of it.
struct Skinned {
    asset: HostAsset,
    /// The runtime was asked to stream it.
    streaming: bool,
}

/// What every content's state follows besides its own instances: a change
/// looks at all of them again.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Asked {
    on: bool,
    /// What the vote said of the world's renderers.
    drawn: Option<bool>,
    /// The project's bounds on fallbacks and the asset settings' revision.
    copies: CopySettings,
    revision: u64,
}

/// Frames the GPU bytes are measured for after a change: a component's write
/// reaches the interned pools when the frame's mirror is flushed, after the
/// sync that read it.
const MEASURED_FRAMES: u32 = 2;

/// A change [`VirtualGeometryHost::apply`] makes to an instance.
enum Swap {
    /// Show this fallback of the instance's content.
    Fallback(u128, Arc<MeshGeometry>),
    /// Show its full geometry again.
    Full,
}

/// What the host knows of one instance, from its component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Instance {
    /// The content id of its full geometry (`StaticMeshComponent::source_key`).
    content: u128,
    /// It asks for virtual geometry and may have it.
    wanted: bool,
    /// The key of the geometry it shows (its fallback's while one shows).
    shows: u128,
    /// Its component holds a fallback.
    showing_fallback: bool,
}

/// GPU bytes of the full geometry and of the fallback of the contents in
/// use, as the host last measured them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VgGeometryBytes {
    pub classic: u64,
    pub fallback: u64,
}

/// Whether each renderer of a world draws virtual geometry (`None` until its
/// graph is built), by world (its address) and host. The fallback replaces the
/// full geometry in the world
/// itself, which every renderer of the world draws, so it is shown only when
/// all of them draw virtual geometry; one that does not (its mode `Off`, a
/// device without the features) draws the full geometry, and so do the
/// others' instances until their clusters are resident. Without the
/// agreement two renderers that disagree would swap the same meshes back and
/// forth every frame.
struct WorldRenderers {
    votes: std::sync::Mutex<HashMap<usize, HashMap<u64, Option<bool>>>>,
    next_host: std::sync::atomic::AtomicU64,
}

impl WorldRenderers {
    /// Whether any renderer said it does not draw virtual geometry.
    fn any_declines(&self) -> bool {
        let votes = self
            .votes
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        votes
            .values()
            .any(|world| world.values().any(|draws| *draws == Some(false)))
    }
}

fn world_renderers() -> &'static WorldRenderers {
    static RENDERERS: std::sync::OnceLock<WorldRenderers> = std::sync::OnceLock::new();
    RENDERERS.get_or_init(|| WorldRenderers {
        votes: std::sync::Mutex::new(HashMap::new()),
        next_host: std::sync::atomic::AtomicU64::new(1),
    })
}

/// A host's place in [`WorldRenderers`]: the world it last drew; its vote
/// leaves with it.
struct WorldVote {
    host: u64,
    world: Option<usize>,
}

impl WorldVote {
    fn new() -> Self {
        Self {
            host: world_renderers()
                .next_host
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            world: None,
        }
    }

    /// Record whether this host's renderer `draws` virtual geometry of
    /// `world`; whether every renderer of that world does: `Some(false)` once
    /// one says no, `None` while none has and some have yet to say.
    fn vote(&mut self, world: &World, draws: Option<bool>) -> Option<bool> {
        let key = std::ptr::from_ref(world) as usize;
        let mut votes = world_renderers()
            .votes
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(old) = self.world.filter(|old| *old != key) {
            Self::leave(&mut votes, old, self.host);
        }
        self.world = Some(key);
        let world_votes = votes.entry(key).or_default();
        world_votes.insert(self.host, draws);
        if world_votes.values().any(|draws| *draws == Some(false)) {
            Some(false)
        } else if world_votes.values().all(|draws| *draws == Some(true)) {
            Some(true)
        } else {
            None
        }
    }

    fn leave(votes: &mut HashMap<usize, HashMap<u64, Option<bool>>>, world: usize, host: u64) {
        if let Some(world_votes) = votes.get_mut(&world) {
            world_votes.remove(&host);
            if world_votes.is_empty() {
                votes.remove(&world);
            }
        }
    }
}

impl Drop for WorldVote {
    fn drop(&mut self) {
        report_copies(self.host, None);
        if let Some(world) = self.world {
            let mut votes = world_renderers()
                .votes
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            Self::leave(&mut votes, world, self.host);
        }
    }
}

/// See the module doc. Owned by whoever owns the renderer.
pub struct VirtualGeometryHost {
    runtime: VgRuntime,
    /// This renderer's say in whether its world shows fallbacks.
    vote: WorldVote,
    control: Option<VgInstanceControl>,
    /// The contents in use, by mesh content id.
    contents: HashMap<u128, Content>,
    /// Contents to look at this frame.
    changed: HashSet<u128>,
    /// Contents with a load, a preparation or a cut running.
    busy: HashSet<u128>,
    /// The skinned meshes in use, by content id.
    skinned: HashMap<u128, Skinned>,
    /// A fallback or a scale changed since the copies were last settled
    /// ([`Self::settle_copies`]).
    copies_changed: bool,
    /// The instances with virtual geometry wanted or a fallback shown.
    instances: HashMap<Entity, Instance>,
    /// Instances to look at this frame.
    dirty: HashSet<Entity>,
    /// Changes for [`Self::apply`].
    swaps: VecDeque<(Entity, Swap)>,
    /// What the contents were last looked at for.
    asked: Option<Asked>,
    /// Frames left to measure ([`MEASURED_FRAMES`]).
    measure: u32,
    /// The GPU bytes of the contents in use ([`Self::geometry_bytes`]).
    bytes: VgGeometryBytes,
    /// `StaticMeshComponent`'s change journal (`None` until the first scan).
    cursor: Option<ChangeCursor>,
    changes: Vec<ComponentChange>,
}

impl Default for VirtualGeometryHost {
    fn default() -> Self {
        Self::new()
    }
}

impl VirtualGeometryHost {
    pub fn new() -> Self {
        Self {
            runtime: VgRuntime::new(VgRuntimeSettings::default()),
            vote: WorldVote::new(),
            control: None,
            contents: HashMap::new(),
            changed: HashSet::new(),
            busy: HashSet::new(),
            skinned: HashMap::new(),
            copies_changed: false,
            instances: HashMap::new(),
            dirty: HashSet::new(),
            swaps: VecDeque::new(),
            asked: None,
            measure: 0,
            bytes: VgGeometryBytes::default(),
            cursor: None,
            changes: Vec::new(),
        }
    }

    /// The streaming runtime, for `helio_pass_vg::with_virtual_geometry`.
    pub fn runtime(&self) -> &VgRuntime {
        &self.runtime
    }

    /// The GPU bytes of the full classic geometry and of the fallbacks of
    /// the contents in use, as last measured.
    pub fn geometry_bytes(&self) -> VgGeometryBytes {
        self.bytes
    }

    /// What this renderer's copies take and may take, as last settled.
    pub fn copy_memory(&self) -> CopyMemory {
        let all = COPIES.lock().unwrap_or_else(|e| e.into_inner());
        all.get(&self.vote.host)
            .map(|(memory, _)| *memory)
            .unwrap_or_default()
    }

    /// The `vg_asset_ready` publisher. Install it after the scene join and
    /// before [`Self::instances_derivation`].
    pub fn asset_ready_derivation(&self, device: &wgpu::Device) -> Box<VgAssetReadyPublisher> {
        Box::new(VgAssetReadyPublisher::new(device, self.runtime.clone()))
    }

    /// The instance derivation. Install it after [`Self::asset_ready_derivation`]
    /// and before the authored-LOD selection.
    pub fn instances_derivation(&mut self, device: &wgpu::Device) -> Box<VirtualGeometryInstances> {
        let derivation = Box::new(VirtualGeometryInstances::new(
            device,
            VgInstanceKeys::standard(),
        ));
        let control = derivation.control();
        let settings = self.runtime.settings();
        control.set_enabled(settings.mode != helio_vg_format::VgMode::Off && settings.meshes);
        self.control = Some(control);
        derivation
    }

    /// Per-frame (or per-tick) service: pushes `settings`, follows the
    /// instances' changes, collects finished builds and cuts, starts builds
    /// for contents that need one, offers the ready ones to the runtime, takes
    /// back those nobody asks for and decides which instances show their
    /// fallback (`copies`: the project's bounds on fallbacks). A frame in
    /// which nothing changed walks no content and no instance. The geometry swaps
    /// it decides are made by [`Self::apply`] ([`Self::has_swaps`]).
    pub fn sync(
        &mut self,
        world: &World,
        mirror: &GpuMirrorHandle,
        settings: VgRuntimeSettings,
        copies: CopySettings,
    ) {
        self.advance(world, settings, copies);
        if self.measure > 0 {
            self.measure -= 1;
            self.measure(world, mirror);
        }
    }

    /// [`Self::sync`] but for the GPU bytes.
    fn advance(&mut self, world: &World, settings: VgRuntimeSettings, copies: CopySettings) {
        self.runtime.set_settings(settings);
        // Ordinary meshes take part only when the settings say so (not while the machinery runs
        // for Clade alone).
        let on = settings.mode != helio_vg_format::VgMode::Off && settings.meshes;
        if let Some(control) = &self.control {
            control.set_enabled(on);
        }
        self.follow(world);
        self.follow_skinned(world, on);
        self.collect();
        self.follow_scales(world);

        // Fallbacks shown (this renderer and every other renderer of the
        // world draw virtual geometry) started or stopped: every instance may
        // swap.
        let drawn = self.vote.vote(world, self.runtime.renderer_decision());
        let asked = Asked {
            on,
            drawn,
            copies,
            revision: crate::mesh_cache::asset_settings_revision(),
        };
        let before = self.asked.replace(asked);
        if before.map(|before| before.drawn) != Some(drawn) {
            self.dirty.extend(self.instances.keys().copied());
        }
        if before != Some(asked) {
            self.changed.extend(self.contents.keys().copied());
        }
        let resettle = std::mem::take(&mut self.copies_changed);
        if resettle || before.map(|before| before.copies) != Some(copies) {
            self.settle_copies(copies);
        }
        for content in std::mem::take(&mut self.changed) {
            self.look_at(world, content, asked);
        }

        // The instances to look at: what they should show now.
        let dirty: Vec<Entity> = self.dirty.drain().collect();
        for entity in dirty {
            let Some(instance) = self.instances.get(&entity).copied() else {
                continue;
            };
            let content = self.contents.get(&instance.content);
            let show = if instance.wanted && !content.is_some_and(Content::failed) {
                drawn
            } else {
                Some(false)
            };
            match show {
                Some(true) => {
                    // No fallback yet: it keeps what it shows (its full
                    // geometry, or the previous fallback while a new one is
                    // cut).
                    if let Some(FallbackCut {
                        geometry: fallback, ..
                    }) = content.and_then(|content| content.fallback.current.as_ref())
                        && instance.shows != fallback.key.0
                    {
                        self.swaps.push_back((
                            entity,
                            Swap::Fallback(instance.content, fallback.clone()),
                        ));
                    }
                }
                Some(false) if instance.showing_fallback => {
                    self.swaps.push_back((entity, Swap::Full));
                }
                // No renderer has said yet: it keeps what it shows.
                _ => {}
            }
        }
    }

    /// Load, prepare and stream the cluster data of the skinned meshes that ask for it, and let
    /// go of the others'. A pose is a write to the component, so its journal says nothing here:
    /// each frame asks every skinned mesh, as the skin cache does.
    fn follow_skinned(&mut self, world: &World, on: bool) {
        let mut wanted: HashMap<u128, &SkeletalMeshComponent> = HashMap::new();
        for (_, mesh) in world.query::<&SkeletalMeshComponent>() {
            if let Some(clusters) = mesh.clusters() {
                wanted.entry(clusters.content).or_insert(mesh);
            }
        }
        let runtime = &self.runtime;
        self.skinned.retain(|id, held| {
            let keep = wanted.contains_key(id);
            if !keep && held.streaming {
                runtime.release_asset(*id);
            }
            keep
        });
        for (id, mesh) in wanted {
            let Some(clusters) = mesh.clusters() else {
                continue;
            };
            let Some(held) = self.skinned.get_mut(&id) else {
                if on {
                    let asset = HostAsset::Loading(spawn_load(Source::skinned(clusters)));
                    self.skinned.insert(
                        id,
                        Skinned {
                            asset,
                            streaming: false,
                        },
                    );
                }
                continue;
            };
            if let Some(next) = held.asset.ended() {
                held.asset = next;
            }
            match &held.asset {
                HostAsset::NotPrepared if on => held.asset = prepare_skinned(clusters, mesh),
                HostAsset::Ready(bytes) if !held.streaming => {
                    held.streaming = true;
                    self.runtime.request_asset(id, bytes.clone());
                    let name = Source::skinned(clusters).name;
                    self.runtime.report_asset(
                        id,
                        VgAssetReport {
                            name,
                            ..Default::default()
                        },
                    );
                }
                _ => {}
            }
        }
    }

    /// Whether the renderer draws virtual geometry, as far as it has said.
    pub fn draws(&self) -> bool {
        self.asked.is_some_and(|asked| asked.on) && self.runtime.renderer_decision() != Some(false)
    }

    /// Bring `id`'s state to what its instances ask for: load, prepare,
    /// stream and cut it while one wants it, let go of it when none does.
    fn look_at(&mut self, world: &World, id: u128, asked: Asked) {
        let Some(content) = self.contents.get_mut(&id) else {
            return;
        };
        let instances = &self.instances;
        // One instance that wants it: the one a load or a build reads.
        let wanted = content
            .entities
            .iter()
            .find(|entity| instances.get(entity).is_some_and(|i| i.wanted));
        let Some(&entity) = wanted else {
            // A failed one is tried again when it is asked for again.
            content.asset = None;
            if std::mem::take(&mut content.streaming) {
                self.runtime.release_asset(id);
            }
            if content.entities.is_empty() {
                self.copies_changed |= content.fallback.current.is_some();
                self.contents.remove(&id);
            }
            return;
        };
        let Some(mesh) = world.get::<StaticMeshComponent>(entity) else {
            return;
        };
        match &content.asset {
            None if asked.on => {
                content.asset = Some(HostAsset::Loading(spawn_load(Source::of(id, mesh))));
                self.busy.insert(id);
            }
            Some(HostAsset::NotPrepared) if asked.on => {
                content.asset = Some(prepare_static(id, mesh));
                if content.failed() {
                    self.dirty.extend(&content.entities);
                } else {
                    self.busy.insert(id);
                }
            }
            Some(HostAsset::Ready(bytes)) => {
                if !std::mem::replace(&mut content.streaming, true) {
                    let source: Arc<dyn VgeoSource> = bytes.clone();
                    self.runtime.request_asset(id, source);
                    self.measure = MEASURED_FRAMES;
                }
                if asked.drawn == Some(true) {
                    let bytes = bytes.clone();
                    self.ask_cut(world, id, mesh, bytes, asked);
                }
            }
            _ => {}
        }
    }

    /// Whether a load, a preparation or a cut runs, or a swap waits: only the
    /// next frame's sync and apply take it in.
    pub(crate) fn pending(&self) -> bool {
        !self.busy.is_empty() || self.has_swaps()
    }

    /// Whether [`Self::apply`] has geometry to swap.
    pub fn has_swaps(&self) -> bool {
        !self.swaps.is_empty()
    }

    /// The meshes wanted with virtual geometry whose cluster data is still
    /// being read or prepared: they draw their simple copy until it is there.
    #[cfg(feature = "prepare")]
    pub(crate) fn loading_meshes(&self) -> usize {
        self.busy
            .iter()
            .filter_map(|id| self.contents.get(id)?.asset.as_ref())
            .chain(self.skinned.values().map(|held| &held.asset))
            .filter(|asset| asset.is_running())
            .count()
    }

    /// Make the swaps the last [`Self::sync`] decided: each instance shows its
    /// fallback (its full geometry kept on the CPU, released from the GPU) or
    /// its full geometry again. An instance that changed meanwhile is left
    /// for the next sync, which sees its change.
    ///
    /// At most `budget` of swapping is done a call (always at least one swap,
    /// so progress never stops): each swap rewrites the instance's mesh
    /// component, and the whole forest swapping in one frame held the scene
    /// write lock for a minute. The swaps left stay queued, in order, for the
    /// next call ([`Self::has_swaps`]); an instance that is still showing its
    /// full geometry meanwhile draws it, as before the fallback existed.
    pub fn apply(&mut self, world: &mut World, budget: Duration) {
        let started = Instant::now();
        let mut applied = 0u32;
        let mut waiting = VecDeque::new();
        while !self.swaps.is_empty() {
            if applied > 0 && started.elapsed() >= budget {
                break;
            }
            let Some((entity, swap)) = self.swaps.pop_front() else {
                break;
            };
            applied += 1;
            match swap {
                Swap::Full => {
                    // Its file has to be read first: it keeps the fallback until then, and
                    // for good if the read was given up.
                    let unread = world.get::<StaticMeshComponent>(entity).and_then(|mesh| {
                        match &mesh.full_geometry {
                            Some(FullGeometry::Asset { mesh, .. }) if !mesh.ready_to_upload() => {
                                Some(mesh.read_failed())
                            }
                            _ => None,
                        }
                    });
                    match unread {
                        Some(false) => {
                            waiting.push_back((entity, Swap::Full));
                            continue;
                        }
                        Some(true) => continue,
                        None => {}
                    }
                    if let Some(mut mesh) = world.get_mut::<StaticMeshComponent>(entity) {
                        mesh.show_full_geometry();
                    }
                }
                Swap::Fallback(content, fallback) => {
                    let Some(mesh) = world.get::<StaticMeshComponent>(entity) else {
                        continue;
                    };
                    if mesh.source_key().0 != content {
                        continue;
                    }
                    // The asset's payload when it is the geometry shown (the
                    // world keeps it while the instance references it).
                    let payload = world
                        .asset_payload::<LoadedMesh>(mesh.mesh)
                        .filter(|loaded| {
                            (loaded.content_id == content || loaded.content_id == 0)
                                && loaded.vertices.len() == mesh.source_vertices().len()
                                && loaded.indices.len() == mesh.source_indices().len()
                        });
                    let shared = self.contents.get(&content).and_then(|c| c.full.upgrade());
                    let mut kept = None;
                    if let Some(mut mesh) = world.get_mut::<StaticMeshComponent>(entity) {
                        mesh.show_fallback(&fallback, |mesh| {
                            let key = MeshGeometryKey(content);
                            if let Some(loaded) = payload {
                                return FullGeometry::Asset { key, mesh: loaded };
                            }
                            let owned = shared.unwrap_or_else(|| {
                                Arc::new(MeshGeometry {
                                    key,
                                    vertices: std::mem::take(&mut mesh.vertices),
                                    indices: std::mem::take(&mut mesh.indices),
                                    sections: std::mem::take(&mut mesh.mesh_sections),
                                    surface_error: 0.0,
                                })
                            });
                            kept = Some(owned.clone());
                            FullGeometry::Owned(owned)
                        });
                    }
                    if let (Some(owned), Some(content)) = (kept, self.contents.get_mut(&content)) {
                        content.full = Arc::downgrade(&owned);
                    }
                }
            }
        }
        // Behind the others, for the next call.
        self.swaps.append(&mut waiting);
    }

    /// The scale of the instances about to be looked at, to their contents'
    /// largest: a fallback's length limit is measured in the world.
    fn follow_scales(&mut self, world: &World) {
        for entity in &self.dirty {
            let Some(instance) = self.instances.get(entity) else {
                continue;
            };
            let Some(content) = self.contents.get_mut(&instance.content) else {
                continue;
            };
            let scale = scale_step(placed_scale(world, *entity));
            if scale > content.scale {
                content.scale = scale;
                self.copies_changed = true;
            }
        }
    }

    /// Decide the error of every copy under `settings`. A content whose copy
    /// may have another error now is looked at again.
    fn settle_copies(&mut self, settings: CopySettings) {
        let mut settled = Vec::new();
        let mut ladders = Vec::new();
        for (&id, content) in &self.contents {
            let Some(cut) = &content.fallback.current else {
                continue;
            };
            let cuts = ladder(&cut.cuts, settings.largest_error, content.scale);
            settled.push((id, content.scale, level_of(&cuts, cut.error)));
            ladders.push(cuts);
        }
        let copies: Vec<Copy> = settled
            .iter()
            .zip(&ladders)
            .map(|(&(_, scale, current), cuts)| Copy {
                cuts,
                current,
                scale,
            })
            .collect();
        let choice = choose(&copies, settings);
        for ((&(id, ..), cuts), level) in settled.iter().zip(&ladders).zip(&choice.levels) {
            let error = cuts.get(*level).map(|cut| cut.error);
            let Some(content) = self.contents.get_mut(&id) else {
                continue;
            };
            if std::mem::replace(&mut content.fallback.settled, error) != error {
                self.changed.insert(id);
            }
        }
        report_copies(self.vote.host, Some((choice.memory, settings)));
    }

    /// Start a fallback cut for `content` when it has none, or when its error
    /// bound may have changed (the project's, what the copies' memory allows,
    /// or a mesh asset's settings).
    fn ask_cut(
        &mut self,
        world: &World,
        id: u128,
        mesh: &StaticMeshComponent,
        bytes: Arc<VgeoBytes>,
        asked: Asked,
    ) {
        let Some(content) = self.contents.get_mut(&id) else {
            return;
        };
        let fallback = &mut content.fallback;
        let order = CutOrder {
            relative: asked.copies.relative_error,
            coarsest: asked.copies.coarsest,
            at: fallback.settled,
        };
        let wanted = (order, asked.revision);
        if fallback.job.is_some() || fallback.asked == Some(wanted) {
            return;
        }
        // Settled on what it is: that needs no job.
        if let (Some((before, looked_at)), Some(cut)) = (fallback.asked, &fallback.current) {
            let same = CutOrder {
                at: order.at,
                ..before
            } == order
                && looked_at == asked.revision;
            if same && order.at.is_none_or(|error| error == cut.error) {
                fallback.asked = Some(wanted);
                return;
            }
        }
        // The cut the asset was loaded with: the job below then only checks
        // its error bound.
        if fallback.current.is_none() {
            fallback.current = world
                .asset_payload::<LoadedMesh>(mesh.mesh)
                .filter(|loaded| loaded.content_id == id)
                .and_then(|loaded| loaded.fallback.clone());
            if fallback.current.is_some() {
                self.copies_changed = true;
                self.dirty.extend(&content.entities);
            }
        }
        fallback.asked = Some(wanted);
        fallback.job = Some(spawn_cut(id, mesh, bytes, order, fallback.current.clone()));
        self.busy.insert(id);
    }

    /// Take the results of finished loads, preparations and fallback cuts.
    fn collect(&mut self) {
        let Self {
            busy,
            contents,
            changed,
            dirty,
            copies_changed,
            ..
        } = self;
        busy.retain(|id| {
            let Some(content) = contents.get_mut(id) else {
                return false;
            };
            if let Some(next) = content.asset.as_ref().and_then(HostAsset::ended) {
                content.asset = Some(next);
                changed.insert(*id);
                // The task logged why: its instances show their full geometry.
                if content.failed() {
                    dirty.extend(&content.entities);
                }
            }
            let fallback = &mut content.fallback;
            let cut = match fallback.job.as_ref().map(|job| job.try_recv()) {
                None | Some(Err(mpsc::TryRecvError::Empty)) => None,
                Some(Ok(result)) => Some(result),
                Some(Err(mpsc::TryRecvError::Disconnected)) => Some(CutResult::Failed),
            };
            if let Some(cut) = cut {
                fallback.job = None;
                // Its bound may have changed while it ran.
                changed.insert(*id);
                // Of a failed one the task logged why; its instances keep
                // what they show.
                if let CutResult::Cut(cut) = cut {
                    *copies_changed = true;
                    fallback.current = Some(cut);
                    dirty.extend(&content.entities);
                }
            }
            content.fallback.job.is_some()
                || content.asset.as_ref().is_some_and(HostAsset::is_running)
        });
    }

    /// Bring [`Self::instances`] up to date from the change journal, or by a
    /// full scan when there is no cursor yet or the journal cannot say what
    /// changed (overflow, another world). What changed is looked at again.
    fn follow(&mut self, world: &World) {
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
            for (&id, content) in &mut self.contents {
                content.entities.clear();
                self.changed.insert(id);
            }
            self.measure = MEASURED_FRAMES;
            for (entity, mesh) in world.query::<&StaticMeshComponent>() {
                self.track(entity, Some(mesh));
            }
            return;
        }
        let changes = std::mem::take(&mut self.changes);
        if !changes.is_empty() {
            self.measure = MEASURED_FRAMES;
        }
        for change in &changes {
            let mesh = match change.kind {
                ComponentChangeKind::Removed => None,
                ComponentChangeKind::Inserted | ComponentChangeKind::Mutated => {
                    world.get::<StaticMeshComponent>(change.entity)
                }
            };
            self.track(change.entity, mesh);
        }
        self.changes = changes;
    }

    /// Record what `entity`'s component (`None`: it has none) is to the host.
    fn track(&mut self, entity: Entity, mesh: Option<&StaticMeshComponent>) {
        let instance = mesh.and_then(|mesh| {
            let content = mesh.source_key().0;
            let wanted = wanted_content(mesh).is_some();
            let showing_fallback = mesh.full_geometry.is_some();
            (wanted || showing_fallback).then_some(Instance {
                content,
                wanted,
                shows: mesh.geometry_key.0,
                showing_fallback,
            })
        });
        let old = match instance {
            Some(instance) => {
                self.dirty.insert(entity);
                self.instances.insert(entity, instance)
            }
            None => self.instances.remove(&entity),
        };
        if old == instance {
            return;
        }
        if let Some(old) = old {
            if let Some(content) = self.contents.get_mut(&old.content) {
                content.entities.remove(&entity);
            }
            self.changed.insert(old.content);
        }
        if let Some(instance) = instance {
            self.contents
                .entry(instance.content)
                .or_default()
                .entities
                .insert(entity);
            self.changed.insert(instance.content);
        }
    }

    /// The GPU bytes of each content in use (its full classic geometry while
    /// any instance shows it, and its fallback), reported to the runtime for
    /// the Memory Explorer and summed for the frame stats. They change with
    /// the meshes' components, so it runs only after one did.
    fn measure(&mut self, world: &World, mirror: &GpuMirrorHandle) {
        let store = mirror.store();
        let vertices =
            store.interned_var_len_pool::<PackedVertex>(helio_mesh_api::MESH_VERTICES.key());
        let indices = store.interned_var_len_pool::<u32>(helio_mesh_api::MESH_INDICES.key());
        let resident = |key: u128| -> u64 {
            let count = |count: Option<(u32, u32)>, stride: usize| {
                count.map_or(0, |(_, count)| u64::from(count) * stride as u64)
            };
            count(
                vertices.as_ref().and_then(|p| p.resolve(HandleId(key))),
                std::mem::size_of::<PackedVertex>(),
            ) + count(indices.as_ref().and_then(|p| p.resolve(HandleId(key))), 4)
        };
        let mut total = VgGeometryBytes::default();
        for (&id, content) in &self.contents {
            let fallback = content
                .fallback
                .current
                .as_ref()
                .map_or(0, |cut| resident(cut.geometry.key.0));
            let classic = resident(id);
            total.classic += classic;
            total.fallback += fallback;
            let name = content
                .entities
                .iter()
                .find_map(|entity| world.get::<StaticMeshComponent>(*entity))
                .map_or_else(
                    || format!("{id:032x}"),
                    |mesh| display_name(&mesh.mesh_asset, id),
                );
            self.runtime.report_asset(
                id,
                VgAssetReport {
                    name,
                    classic_bytes: classic,
                    fallback_bytes: fallback,
                },
            );
        }
        self.bytes = total;
    }
}

/// Asks every live renderer to count its Clade frame report for `lease` and returns each one's
/// latest sample (its number, which grows with every sample, and the counts); `None` for a
/// renderer that has published none yet. Samples are a few frames old, and arrive only while the
/// renderer draws. For tools (the `clade_frame_report` MCP tool).
pub fn clade_frame_reports(
    lease: std::time::Duration,
) -> Vec<Option<(u64, helio_vg_format::report::CladeFrameReport)>> {
    VgRuntime::live()
        .into_iter()
        .map(|runtime| {
            runtime.request_report_for(lease);
            runtime.clade_report()
        })
        .collect()
}

/// The columns of [`memory_rows`].
pub const MEMORY_COLUMNS: &[&str] = &["Classic geometry", "Fallback", "Resident pages"];

/// Every virtual-geometry asset of every live runtime, for the Memory
/// Explorer: the GPU bytes of its full classic geometry (zero once only its
/// fallback is resident), of its fallback, and of its resident pages
/// (`VgRuntime::asset_memory`). Run at a tool's pace.
pub fn memory_rows() -> Vec<engine_backend::services::memory_owners::MemoryRow> {
    let mut rows = Vec::new();
    for runtime in VgRuntime::live() {
        for asset in runtime.asset_memory() {
            let label = if asset.report.name.is_empty() {
                format!("{:016x}{:016x}", asset.content[1], asset.content[0])
            } else {
                asset.report.name.clone()
            };
            rows.push(engine_backend::services::memory_owners::MemoryRow {
                label,
                bytes: vec![
                    asset.report.classic_bytes,
                    asset.report.fallback_bytes,
                    asset.page_bytes,
                ],
            });
        }
    }
    rows
}

/// The content a mesh asks virtual geometry for: its full geometry's key,
/// when `virtual_geometry` is set, its geometry is bound and it may be
/// virtual geometry at all.
pub(crate) fn wanted_content(mesh: &StaticMeshComponent) -> Option<u128> {
    let content = mesh.source_key().0;
    (mesh.virtual_geometry
        && !mesh.cut_away
        && content != 0
        && !mesh.source_vertices().is_empty()
        && mesh.source_indices().len() >= 3
        && is_vg_eligible(mesh))
    .then_some(content)
}

/// Whether a mesh may be virtual geometry. Blended (translucent) surfaces never
/// can: a mesh with a translucent surface slot stays classic. Alpha-TESTED
/// (masked) materials can: their rows carry `FLAG_ALPHA_TEST`, the cull routes
/// those clusters to the masked bins and the raster tiers evaluate the alpha
/// test (plan section 12, "Masked materials"). Masked-ness lives in the scene
/// material row, not in the surface, so nothing here needs to know about it.
/// A deforming (`Dynamic`) mesh cannot either: its clusters are built once
/// from geometry that would move on.
fn is_vg_eligible(mesh: &StaticMeshComponent) -> bool {
    !helio::Movability::from(mesh.movability).can_deform()
        && mesh.material_slots.slots.iter().all(|slot| {
            let surface = slot
                .surface_override
                .as_ref()
                .unwrap_or(&slot.imported_surface);
            crate::mesh_cache::vg_can_draw(surface)
        })
}

/// The largest scale `entity`'s mesh is placed with (1 while nothing places
/// it).
fn placed_scale(world: &World, entity: Entity) -> f32 {
    let owner = pulsar_scene_model::attachments::owner_of(world, entity).unwrap_or(entity);
    let Some(matrix) = pulsar_scene_model::hierarchy_transform::world_matrix_of(world, owner)
    else {
        return 1.0;
    };
    let axis = |axis: glam::DVec4| axis.truncate().length();
    axis(matrix.x_axis)
        .max(axis(matrix.y_axis))
        .max(axis(matrix.z_axis)) as f32
}

/// The key a fallback of `content` cut at `error` is interned under: a
/// stable mix of both, never zero and never the content's own.
fn fallback_key(content: u128, error: f32) -> u128 {
    let mix = |mut z: u64| {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let tag = u64::from(error.to_bits()) ^ 0x7667_6661_6c6c_6261; // "vgfallba"
    let low = mix(content as u64 ^ tag);
    let high = mix((content >> 64) as u64 ^ tag.rotate_left(17));
    let key = (u128::from(high) << 64) | u128::from(low);
    if key == 0 || key == content {
        key ^ 1
    } else {
        key
    }
}

/// `sections` with the first index and index count of each replaced.
fn with_ranges(sections: &[MeshSection], ranges: &[[u32; 2]]) -> Vec<MeshSection> {
    let empty = std::iter::repeat(&[0, 0]);
    sections
        .iter()
        .zip(ranges.iter().chain(empty))
        .map(|(section, &[first_index, index_count])| MeshSection {
            first_index,
            index_count,
            material_slot: section.material_slot,
        })
        .collect()
}

/// The cut's vertices and indices, and the first index and index count of each
/// of the mesh's `sections`.
fn cut_geometry(
    proxy: &helio_vg_stream::ProxyBuild,
    sections: usize,
) -> (Vec<PackedVertex>, Vec<u32>, Vec<[u32; 2]>) {
    let vertices: Vec<PackedVertex> = proxy
        .positions
        .iter()
        .zip(&proxy.records)
        .enumerate()
        .map(|(at, (position, record))| {
            let attr = helio_vg_format::VertexAttr::decode(record).unwrap_or(
                helio_vg_format::VertexAttr {
                    normal: [0.0, 0.0, 1.0],
                    tangent: [1.0, 0.0, 0.0],
                    bitangent_sign: 1.0,
                    uv0: [0.0; 2],
                    uv1: [0.0; 2],
                    color: helio_vg_format::VertexAttr::WHITE,
                },
            );
            let mut vertex = PackedVertex::from_components(
                *position,
                attr.normal,
                attr.uv0,
                attr.tangent,
                attr.bitangent_sign,
            );
            vertex.set_lightmap_uv(attr.uv1);
            if let Some(&color) = proxy.colors.get(at) {
                vertex.color = color;
            }
            vertex
        })
        .collect();
    // Cluster material slots are section ordinals (the build's
    // `tri_material`); a mesh without sections has one implicit section.
    let ranges = (0..sections as u32)
        .map(|ordinal| {
            let part = proxy.sections.iter().find(|p| p.material == ordinal);
            part.map_or([0, 0], |p| [p.first_index, p.index_count])
        })
        .collect();
    (vertices, proxy.indices.clone(), ranges)
}

/// How a mesh's fallback is cut when its file is loaded; `None` where virtual
/// geometry is off, a renderer declined it, or the mesh has no content id.
fn load_order(content: u128) -> Option<CutOrder> {
    use crate::vg_settings::{VirtualGeometryMode, VirtualGeometrySettings};
    if content == 0 || world_renderers().any_declines() {
        return None;
    }
    let settings =
        VirtualGeometrySettings::from_config(engine_state::settings::global_config()).sanitized();
    (settings.mode != VirtualGeometryMode::Off).then_some(CutOrder {
        relative: settings.fallback_relative_error,
        coarsest: settings.coarsest_copy_error,
        at: None,
    })
}

/// What is derived from the cluster data of the mesh file at `path` in the
/// derived-data cache: a fallback cut, or what the mesh's cuts cost.
fn derived<'a>(
    kind: &'a str,
    path: &'a Path,
    settings: &'a str,
) -> pulsar_scenedb::DerivedRequest<'a> {
    pulsar_scenedb::DerivedRequest {
        kind,
        source: path,
        settings,
        // Both follow the cluster format; the low byte counts changes of their own.
        version: FORMAT_VERSION << 8 | 3,
    }
}

const CUT: &str = "vg_fallback";
/// Renamed when what a table holds changes.
const CUT_TABLE: &str = "vg_cut_cover";

fn cut_settings(content: u128, error: f32) -> String {
    format!("{content:032x} {:08x}", error.to_bits())
}

/// An asset's own share of the radius, within its range.
fn own_share(asset_error: Option<f32>) -> Option<f32> {
    let (lo, hi) = crate::vg_settings::VirtualGeometrySettings::FALLBACK_RELATIVE_ERROR_RANGE;
    asset_error
        .filter(|error| error.is_finite())
        .map(|error| error.clamp(lo, hi))
}

/// How large the fallback [`load_fallback`] gives is, before it is cut.
pub(crate) enum FallbackSize {
    /// There will be none.
    None,
    /// It was not cut yet.
    Unknown,
    /// Vertices and indices.
    Known([u64; 2]),
}

/// The size of the fallback of the mesh file at `path`, which stores cluster
/// data: from its stored cut.
pub(crate) fn fallback_size(path: &Path, content: u128, asset_error: Option<f32>) -> FallbackSize {
    let Some(order) = load_order(content) else {
        return FallbackSize::None;
    };
    let known = || {
        let settings = format!("{content:032x}");
        let whole = [(0, std::mem::size_of::<CutTable>())];
        let bytes = pulsar_scenedb::derived_ranges(&derived(CUT_TABLE, path, &settings), &whole)?;
        let table = bytemuck::try_pod_read_unaligned(bytes.first()?).ok()?;
        let error = floor_error(
            &table,
            own_share(asset_error),
            order.relative,
            order.coarsest,
        );
        crate::stored_geometry::stored_counts(&derived(CUT, path, &cut_settings(content, error)))
    };
    known().map_or(FallbackSize::Unknown, FallbackSize::Known)
}

/// What the cuts of `content` cost, from the derived-data cache where `path`
/// is the mesh file that stores its clusters.
fn cut_table(
    clusters: &dyn Fn() -> Result<Arc<VgeoBytes>, String>,
    path: Option<&Path>,
    content: u128,
) -> Result<CutTable, String> {
    let measure = || helio_vg_stream::measure_cuts(clusters()?.as_ref(), None);
    let Some(path) = path else {
        return measure();
    };
    let settings = format!("{content:032x}");
    let request = derived(CUT_TABLE, path, &settings);
    let bytes = pulsar_scenedb::derive_cached(&request, || {
        measure().map(|table| bytemuck::bytes_of(&table).to_vec())
    })?;
    bytemuck::try_pod_read_unaligned(&bytes).or_else(|_| measure())
}

/// Cut the fallback of `content` as `order` says, or give back `current` where
/// that is its error already. `clusters` gives its cluster data, which `path`
/// stores (`None`: no file does). `asset_error` is the asset's own share of the
/// radius, which stands as it is.
fn cut_fallback(
    clusters: &dyn Fn() -> Result<Arc<VgeoBytes>, String>,
    path: Option<&Path>,
    content: u128,
    sections: &[MeshSection],
    asset_error: Option<f32>,
    order: CutOrder,
    current: Option<FallbackCut>,
) -> Result<FallbackCut, String> {
    let own = own_share(asset_error);
    let table = match &current {
        Some(cut) => cut.cuts.table,
        None => cut_table(clusters, path, content)?,
    };
    let floor = floor_error(&table, own, order.relative, order.coarsest);
    // What it has stands until the copies are settled again, unless it is too coarse.
    let held = order.at.or(current.as_ref().map(|cut| cut.error));
    let error = held.map_or(floor, |error| error.min(floor));
    let cuts = |bytes_per_triangle| CopyCuts {
        table,
        floor,
        own_error: own.is_some(),
        bytes_per_triangle,
    };
    let known = current.as_ref().map(|cut| cut.cuts.bytes_per_triangle);
    if let Some(cut) = current.filter(|cut| cut.error == error) {
        return Ok(FallbackCut {
            cuts: cuts(cut.cuts.bytes_per_triangle),
            ..cut
        });
    }
    let why = std::cell::RefCell::new(String::from("the stored cut could not be read"));
    let make = || {
        let options = ProxyOptions::fallback(1.0).at_most(error);
        let proxy = clusters()
            .and_then(|source| helio_vg_stream::build_proxy(source.as_ref(), &options, None))
            .inspect_err(|error| why.borrow_mut().clone_from(error))
            .ok()?;
        let (vertices, indices, ranges) = cut_geometry(&proxy, sections.len());
        Some(crate::stored_geometry::Made {
            vertices,
            indices,
            ranges,
        })
    };
    let stored = match path {
        Some(path) => {
            crate::stored_geometry::derive(&derived(CUT, path, &cut_settings(content, error)), make)
        }
        None => make().map(|made| crate::stored_geometry::Stored {
            vertices: made.vertices.into(),
            indices: made.indices.into(),
            ranges: made.ranges,
        }),
    }
    .ok_or_else(|| why.borrow().clone())?;
    // It is uploaded next, by a thread that must not wait for the disk.
    stored.vertices.touch();
    stored.indices.touch();
    let geometry = MeshGeometry {
        key: MeshGeometryKey(fallback_key(content, error)),
        vertices: stored.vertices,
        indices: stored.indices,
        sections: with_ranges(sections, &stored.ranges),
        surface_error: table.surface_error_at(error),
    };
    let measured = geometry.gpu_bytes() as f32 / (geometry.indices.len() / 3).max(1) as f32;
    Ok(FallbackCut {
        error,
        cuts: cuts(known.unwrap_or(measured)),
        geometry: Arc::new(geometry),
    })
}

/// The fallback of the mesh file at `path`, cut at its floor as the asset is
/// loaded (on a loader thread) from the cluster data it stores (the host cuts
/// it finer where the copies' memory allows): instances that draw virtual
/// geometry are bound to it, so their full geometry is never uploaded. `None`
/// where virtual geometry is off, a renderer declined it, or the mesh stores no
/// current cluster data (the host builds it and swaps).
pub(crate) fn load_fallback(
    path: &Path,
    content: u128,
    sections: &[MeshSection],
    asset_error: Option<f32>,
) -> Option<FallbackCut> {
    let order = load_order(content)?;
    let clusters = || {
        load_stored(&Store::Embedded(path.to_path_buf()), content)
            .map(Arc::new)
            .ok_or_else(|| "it stores no current cluster data".to_owned())
    };
    cut_fallback(
        &clusters,
        Some(path),
        content,
        sections,
        asset_error,
        order,
        None,
    )
    .ok()
}

/// Cut `content`'s fallback as a background task: read the mesh asset's own
/// error, and unless `current` (the fallback in place) is what `order` comes
/// to, cut the `.vgeo` there.
fn spawn_cut(
    content: u128,
    mesh: &StaticMeshComponent,
    bytes: Arc<VgeoBytes>,
    order: CutOrder,
    current: Option<FallbackCut>,
) -> mpsc::Receiver<CutResult> {
    let (tx, rx) = mpsc::channel();
    let name = display_name(&mesh.mesh_asset, content);
    let asset = mesh.mesh_asset.clone();
    let sections = mesh.source_sections().to_vec();
    helio_tasks::submit(
        helio_tasks::JobSpec::new(format!("Cut virtual geometry fallback: {name}")).owner("meshes"),
        move |task| {
            task.set_phase("Reading the mesh's settings");
            let own_error = crate::components::mesh_asset_settings(&asset).vg_fallback_error;
            task.set_phase("Cutting the fallback");
            let path = match store_for(&asset, content) {
                Store::Embedded(path) => Some(path),
                _ => None,
            };
            let before = current.as_ref().map(|cut| cut.error);
            let clusters = || Ok(bytes.clone());
            let result = cut_fallback(
                &clusters,
                path.as_deref(),
                content,
                &sections,
                own_error,
                order,
                current,
            );
            if let Some(cut) = result.as_ref().ok().filter(|cut| Some(cut.error) != before) {
                tracing::info!(
                    "virtual geometry fallback for {name}: {} triangles ({} KiB) at error {}, {} off the mesh",
                    cut.geometry.indices.len() / 3,
                    cut.geometry.gpu_bytes() >> 10,
                    cut.error,
                    cut.geometry.surface_error,
                );
            }
            let _ = tx.send(match result {
                Ok(cut) => CutResult::Cut(cut),
                Err(message) => {
                    tracing::error!(
                        "the virtual geometry fallback of {name} could not be cut ({message}); its instances keep their full geometry"
                    );
                    CutResult::Failed
                }
            });
        },
    );
    rx
}

/// What each renderer's host last settled its copies at.
static COPIES: std::sync::Mutex<std::collections::BTreeMap<u64, (CopyMemory, CopySettings)>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Record what `host` settled (`None`: it is gone) and publish the finding of
/// the scene that is missing most.
fn report_copies(host: u64, copies: Option<(CopyMemory, CopySettings)>) {
    let mut all = COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let before = copies_finding(&all);
    match copies {
        Some(copies) => all.insert(host, copies),
        None => all.remove(&host),
    };
    let after = copies_finding(&all);
    let text = |finding: &Option<Finding>| {
        finding
            .as_ref()
            .map(|f| (f.title.clone(), f.detail.clone()))
    };
    if text(&before) != text(&after) {
        pulsar_findings::publish("Shadow and ray copies", after.into_iter().collect());
    }
}

/// The finding for the copies that are missing, if it is worth one.
fn copies_finding(
    all: &std::collections::BTreeMap<u64, (CopyMemory, CopySettings)>,
) -> Option<Finding> {
    let (memory, _) = all
        .values()
        .filter(|(memory, settings)| memory.is_short(settings.largest_error))
        .max_by(|(a, _), (b, _)| a.worst.total_cmp(&b.worst))?;
    let mib = |bytes: u64| bytes.div_ceil(1 << 20);
    Some(
        Finding::new(
            "vg-copies-short",
            Category::Performance,
            Severity::Info,
            "Shadows and reflections of large meshes are rough",
        )
        .detail(format!(
            "Shadows and rays see simple copies of the meshes. {} of them are coarser than they should be, the worst by {:.1} m, because they may take {} MiB together. All of them at full accuracy take {} MiB: raise Simple Copies Memory (Project Settings, Virtual Geometry, Limits).",
            memory.coarser,
            memory.worst,
            mib(memory.limit.max(memory.floor)),
            mib(memory.asked),
        )),
    )
}

/// Where a mesh's `.vgeo` is kept: embedded in its native `.mesh`, or in a
/// file of its own, beside a skinned mesh or in the project cache (module doc).
enum Store {
    Embedded(PathBuf),
    File(PathBuf),
    /// No project to keep it in: built each run.
    None,
}

fn store_for(mesh: &MeshAssetPath, content: u128) -> Store {
    let Some(root) = engine_state::get_project_path() else {
        return Store::None;
    };
    if mesh.generated_content_id().is_none() && !mesh.as_str().trim().is_empty() {
        let source = PathBuf::from(crate::components::mesh_source(&root, mesh.as_str()));
        if source.extension().and_then(|e| e.to_str()) == Some("mesh") {
            return Store::Embedded(source);
        }
    }
    Store::File(
        Path::new(&root)
            .join(".pulsar")
            .join("cache")
            .join("vgeo")
            .join(format!("{content:032x}.v{FORMAT_VERSION}.vgeo")),
    )
}

/// One mesh's cluster data: what it is of, what it is called and where it is kept.
struct Source {
    content: u128,
    /// What tasks show.
    name: String,
    /// What reports know it by.
    asset: String,
    store: Store,
}

impl Source {
    fn of(content: u128, mesh: &StaticMeshComponent) -> Self {
        Self {
            content,
            name: display_name(&mesh.mesh_asset, content),
            asset: asset_name(&mesh.mesh_asset, content),
            store: store_for(&mesh.mesh_asset, content),
        }
    }

    fn skinned(clusters: &Clusters) -> Self {
        let file = clusters.mesh.file_name().unwrap_or_default();
        let root = engine_state::get_project_path().unwrap_or_default();
        let asset = clusters.mesh.strip_prefix(&root).unwrap_or(&clusters.mesh);
        Self {
            content: clusters.content,
            name: file.to_string_lossy().into_owned(),
            asset: asset.to_string_lossy().replace('\\', "/"),
            store: Store::File(clusters.file()),
        }
    }
}

/// The name a build task shows for `mesh`.
fn display_name(mesh: &MeshAssetPath, content: u128) -> String {
    if mesh.generated_content_id().is_some() || mesh.as_str().trim().is_empty() {
        return format!("generated mesh {:08x}", (content >> 96) as u32);
    }
    Path::new(mesh.as_str()).file_name().map_or_else(
        || mesh.as_str().to_owned(),
        |n| n.to_string_lossy().into_owned(),
    )
}

/// The `.vgeo` attribute records of `vertices` (`helio_vg_format::attr_record`).
/// Only the preparation builds them (`Build::run`); a game never does.
#[cfg(any(test, feature = "prepare"))]
fn attribute_bytes(vertices: &[PackedVertex], painted: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(vertices.len() * attribute_stride(painted));
    for v in vertices {
        out.extend_from_slice(&helio_vg_format::attr_record(
            v.normal,
            v.tangent,
            v.bitangent_sign(),
            v.tex_coords0,
            v.lightmap_uv(),
        ));
        if painted {
            out.extend_from_slice(&v.color.to_le_bytes());
        }
    }
    out
}

/// Bytes a vertex of [`attribute_bytes`].
fn attribute_stride(painted: bool) -> usize {
    (if painted {
        helio_vg_format::COLORED_STRIDE
    } else {
        helio_vg_format::ATTR_STRIDE
    }) as usize
}

/// What a mesh is known by in reports: its asset, or its content where it has none.
fn asset_name(mesh: &MeshAssetPath, content: u128) -> String {
    if mesh.generated_content_id().is_some() || mesh.as_str().trim().is_empty() {
        display_name(mesh, content)
    } else {
        mesh.as_str().to_owned()
    }
}

/// The meshes whose virtual geometry could not be built, by [`asset_name`], for
/// the Problems panel: such a mesh is drawn and casts shadows classically.
static FAILED_BUILDS: std::sync::Mutex<std::collections::BTreeMap<String, String>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Records how a build of `asset` ended and republishes the failures.
fn report_build(asset: &str, error: Option<&str>) {
    let mut failed = FAILED_BUILDS.lock().unwrap_or_else(|e| e.into_inner());
    let changed = match error {
        Some(error) => failed.insert(asset.to_owned(), error.to_owned()).as_deref() != Some(error),
        None => failed.remove(asset).is_some(),
    };
    if changed {
        let findings = failed
            .iter()
            .map(|(asset, error)| failed_build(asset, error))
            .collect();
        pulsar_findings::publish("Virtual geometry", findings);
    }
}

/// The finding for a mesh at `asset` that could not be built for the reason `error`.
fn failed_build(asset: &str, error: &str) -> Finding {
    let finding = Finding::new(
        format!("vg-build:{asset}"),
        Category::Performance,
        Severity::Warning,
        format!("Virtual geometry for {asset} could not be built"),
    )
    .detail(format!(
        "{}. Until then the mesh is drawn and casts shadows without virtual geometry, which costs far more for a detailed mesh.",
        error.trim_end_matches('.')
    ))
    .subject(asset);
    if asset.ends_with(".mesh") {
        finding.location(pulsar_findings::Location::Asset(asset.into()))
    } else {
        finding
    }
}

/// Read the mesh's stored `.vgeo` as a background task.
fn spawn_load(source: Source) -> mpsc::Receiver<Option<Arc<VgeoBytes>>> {
    let (tx, rx) = mpsc::channel();
    let Source {
        content,
        name,
        asset,
        store,
    } = source;
    helio_tasks::submit(
        helio_tasks::JobSpec::new(format!("Load virtual geometry: {name}")).owner("meshes"),
        move |task| {
            task.set_phase("Reading stored cluster data");
            let stored = load_to_draw(&store, content).map(Arc::new);
            if stored.is_some() {
                report_build(&asset, None);
            }
            let _ = tx.send(stored);
        },
    );
    rx
}

/// The cluster data to build of one mesh. A static mesh's geometry is shared
/// with the component, not copied.
#[cfg(feature = "prepare")]
struct Build {
    source: Source,
    vertices: SharedSlice<PackedVertex>,
    indices: SharedSlice<u32>,
    sections: Vec<(u32, u32)>,
    /// The joints that move a skinned mesh's vertices.
    skin: Option<Joints>,
}

/// `helio_vg_build::Skin`, owned.
#[cfg(feature = "prepare")]
struct Joints {
    influences: Vec<helio_vg_format::skin::Influences>,
    parents: Vec<u32>,
    pivots: Vec<[f32; 3]>,
}

#[cfg(feature = "prepare")]
impl Build {
    fn of(content: u128, mesh: &StaticMeshComponent) -> Self {
        Self {
            source: Source::of(content, mesh),
            vertices: mesh.source_shared_vertices(),
            indices: mesh.source_shared_indices(),
            sections: mesh
                .source_sections()
                .iter()
                .map(|s| (s.first_index, s.index_count))
                .collect(),
            skin: None,
        }
    }

    fn skinned(clusters: &Clusters, mesh: &SkeletalMeshComponent) -> Option<Self> {
        let input = mesh.cluster_input()?;
        Some(Self {
            source: Source::skinned(clusters),
            vertices: input.vertices.into(),
            indices: input.indices.into(),
            sections: input.sections,
            skin: Some(Joints {
                influences: input.influences,
                parents: input.parents,
                pivots: input.pivots,
            }),
        })
    }

    /// The preparation job, leaving what it built in `built`.
    fn job(self, built: Arc<std::sync::OnceLock<Arc<VgeoBytes>>>) -> asset_preparation::Job {
        let input =
            std::mem::size_of_val(&self.vertices[..]) + std::mem::size_of_val(&self.indices[..]);
        // A stored mesh is rewritten with the clusters in it.
        let file = match &self.source.store {
            Store::Embedded(path) => Some(path.clone()),
            _ => None,
        };
        let job = asset_preparation::Job::new(
            format!("vgeo:{:032x}", self.source.content),
            format!("Prepare virtual geometry: {}", self.source.name),
            move |task| {
                let result = self.run(task);
                // A cancelled build is not one that could not be made.
                if !(result.is_err() && task.is_cancelled()) {
                    report_build(
                        &self.source.asset,
                        result.as_ref().err().map(String::as_str),
                    );
                }
                let _ = built.set(result?);
                Ok(())
            },
        )
        .input_bytes(input as u64);
        match file {
            Some(file) => job.touches(&file),
            None => job,
        }
    }
}

/// Has cluster data prepared: what `build` gives.
#[cfg(feature = "prepare")]
fn prepare(build: Build) -> HostAsset {
    let built = Arc::new(std::sync::OnceLock::new());
    let job = build.job(built.clone());
    HostAsset::Preparing(asset_preparation::request(job), built)
}

/// A game prepares nothing.
#[cfg(not(feature = "prepare"))]
fn refuse(source: Source) -> HostAsset {
    let reason =
        "no current cluster data came with this mesh; open it in the editor and package again";
    tracing::error!("virtual geometry for {}: {reason}", source.name);
    report_build(&source.asset, Some(reason));
    HostAsset::Failed
}

/// Has the cluster data of a static mesh prepared, or refuses in a game.
fn prepare_static(content: u128, mesh: &StaticMeshComponent) -> HostAsset {
    #[cfg(feature = "prepare")]
    return prepare(Build::of(content, mesh));
    #[cfg(not(feature = "prepare"))]
    refuse(Source::of(content, mesh))
}

/// The same of a skinned one.
fn prepare_skinned(clusters: &Clusters, mesh: &SkeletalMeshComponent) -> HostAsset {
    #[cfg(feature = "prepare")]
    return Build::skinned(clusters, mesh).map_or(HostAsset::Failed, prepare);
    #[cfg(not(feature = "prepare"))]
    {
        let _ = mesh;
        refuse(Source::skinned(clusters))
    }
}

/// What the `.mesh` file at `asset` of `project` needs: nothing unless its
/// asset settings ask for virtual geometry and none current is stored in it.
#[cfg(feature = "prepare")]
pub fn jobs(
    task: &asset_preparation::TaskContext,
    project: &Path,
    asset: &Path,
) -> Result<Vec<asset_preparation::Job>, String> {
    if asset.extension().and_then(|e| e.to_str()) != Some("mesh")
        || !crate::mesh_cache::read_asset_settings(asset).virtual_geometry
    {
        return Ok(Vec::new());
    }
    let root = engine_state::get_project_path().ok_or("no project is open")?;
    let relative = asset
        .strip_prefix(project)
        .or_else(|_| asset.strip_prefix(&root))
        .map_err(|_| format!("{} is outside the project", asset.display()))?
        .to_string_lossy()
        .replace('\\', "/");
    mesh_jobs(task, StaticMeshComponent::for_mesh_asset(&relative))
}

/// What a placed mesh needs: cluster data for virtual geometry turned on for
/// the instance.
#[cfg(feature = "prepare")]
pub fn placed_jobs(
    task: &asset_preparation::TaskContext,
    _project: &Path,
    placed: &asset_preparation::Placed,
) -> Result<Vec<asset_preparation::Job>, String> {
    if placed.class_name == crate::components::SKELETAL_MESH_COMPONENT {
        return skinned_jobs(task, placed);
    }
    match crate::components::placed_static_mesh(placed, |mesh| mesh.virtual_geometry)? {
        Some(mesh) => mesh_jobs(task, mesh),
        None => Ok(Vec::new()),
    }
}

/// The cluster data `component`'s geometry is missing.
#[cfg(feature = "prepare")]
fn mesh_jobs(
    task: &asset_preparation::TaskContext,
    component: StaticMeshComponent,
) -> Result<Vec<asset_preparation::Job>, String> {
    let relative = component.mesh_asset.as_str().to_owned();
    task.set_phase(format!("{relative}: loading the mesh"));
    let mut world = World::new();
    let entity = world.spawn();
    world.insert(entity, component);
    if !world.resolve_assets_blocking(Duration::from_secs(120)) {
        return Err(format!("{relative} did not load"));
    }
    let mesh = world
        .get::<StaticMeshComponent>(entity)
        .ok_or("the mesh left its world")?;
    // Not eligible (deforming, no geometry): it draws its triangles.
    let Some(content) = wanted_content(mesh) else {
        return Ok(Vec::new());
    };
    if load_prepared(&store_for(&mesh.mesh_asset, content), content).is_some() {
        return Ok(Vec::new());
    }
    Ok(vec![Build::of(content, mesh).job(Default::default())])
}

/// The cluster data a placed skinned mesh is missing.
#[cfg(feature = "prepare")]
fn skinned_jobs(
    task: &asset_preparation::TaskContext,
    placed: &asset_preparation::Placed,
) -> Result<Vec<asset_preparation::Job>, String> {
    let component = crate::components::placed_skeletal_mesh(placed)?;
    // One without a mesh, or whose mesh is gone, is not this preparer's to report.
    if !component.virtual_geometry || component.mesh_asset_id.is_zero() {
        return Ok(Vec::new());
    }
    let name = component
        .mesh
        .as_ref()
        .map_or_else(String::new, |mesh| mesh.as_str().to_owned());
    task.set_phase(format!("{name}: loading the skinned mesh"));
    let mut world = World::new();
    let entity = world.spawn();
    world.insert(entity, component);
    if !world.resolve_assets_blocking(Duration::from_secs(120)) {
        return Err(format!("the skinned mesh {name} did not load"));
    }
    let mesh = world
        .get::<SkeletalMeshComponent>(entity)
        .ok_or("the mesh left its world")?;
    let missing = mesh.clusters().filter(|clusters| {
        load_prepared(&Source::skinned(clusters).store, clusters.content).is_none()
    });
    let build = missing.and_then(|clusters| Build::skinned(clusters, mesh));
    Ok(build
        .into_iter()
        .map(|build| build.job(Default::default()))
        .collect())
}

/// The stored `.vgeo` for `content`, if it is current (same content id and
/// cook revision).
fn load_stored(store: &Store, content: u128) -> Option<VgeoBytes> {
    // Read where it lies when the file system can, so a mesh's cluster data
    // costs its tables in memory, and each page only while it is uploaded.
    let streams = engine_fs::virtual_fs::open_read_streams;
    let loaded = match store {
        Store::Embedded(path) if streams(path) => {
            VgeoBytes::open_reader(crate::mesh_cache::EmbeddedVgeoReader::open(path)?)
        }
        Store::Embedded(path) => {
            let file = engine_fs::virtual_fs::read_file(path).ok()?;
            VgeoBytes::new(crate::mesh_cache::embedded_vgeo(&file)?.to_vec())
        }
        Store::File(path) if streams(path) => {
            VgeoBytes::open_reader(engine_fs::virtual_fs::open_read(path).ok()?)
        }
        Store::File(path) => VgeoBytes::new(engine_fs::virtual_fs::read_file(path).ok()?),
        Store::None => return None,
    }
    .ok()?;
    (loaded.header().content_id == content_words(content)
        && helio_vg_build::is_current_cook(&loaded.header()))
    .then_some(loaded)
}

/// The stored data a host takes as a mesh's own. A host that can prepare does
/// not take data made for the other value of Keep Thin Shapes, so the mesh is
/// prepared again; a game draws what it was shipped.
fn load_to_draw(store: &Store, content: u128) -> Option<VgeoBytes> {
    #[cfg(feature = "prepare")]
    return load_prepared(store, content);
    #[cfg(not(feature = "prepare"))]
    load_stored(store, content)
}

/// Whether the project has thin shapes keep what they cover.
#[cfg(feature = "prepare")]
fn keep_thin_shapes() -> bool {
    crate::vg_settings::VirtualGeometrySettings::from_config(engine_state::settings::global_config()).keep_thin_shapes
}

/// [`load_stored`], if it was also made as the project's settings ask.
#[cfg(feature = "prepare")]
fn load_prepared(store: &Store, content: u128) -> Option<VgeoBytes> {
    load_stored(store, content)
        .filter(|stored| helio_vg_build::keeps_cover(&stored.header()) == keep_thin_shapes())
}

#[cfg(feature = "prepare")]
impl Build {
    fn run(&self, task: &asset_preparation::TaskContext) -> Result<Arc<VgeoBytes>, String> {
        let Self {
            source,
            vertices,
            indices,
            sections,
            skin,
        } = self;
        let (content, store) = (source.content, &source.store);
        task.set_phase("Reading stored cluster data");
        if let Some(loaded) = load_prepared(store, content) {
            tracing::info!("virtual geometry: using the stored cluster data");
            return Ok(Arc::new(loaded));
        }

        // The build itself runs to its end once started.
        if task.is_cancelled() {
            return Err("cancelled".into());
        }
        task.set_phase("Building the cluster hierarchy");
        let started = std::time::Instant::now();
        // A pose moves no colour: a skeletal mesh has none.
        let painted = skin.is_none() && vertices.iter().any(|v| v.color != PackedVertex::WHITE);
        // One material section per `mesh_sections` entry: the scene join emits one
        // `static_objects` row per section in this order.
        let mut tri_material = Vec::new();
        if !sections.is_empty() {
            tri_material = vec![0u32; indices.len() / 3];
            for (section, &(first, count)) in sections.iter().enumerate() {
                let first_tri = (first / 3) as usize;
                let tris = (count / 3) as usize;
                for tri in tri_material.iter_mut().skip(first_tri).take(tris) {
                    *tri = section as u32;
                }
            }
        }
        let mesh = virtual_geometry_build::Mesh {
            positions: vertices.iter().map(|v| v.position).collect(),
            attributes: attribute_bytes(vertices, painted),
            attribute_stride: attribute_stride(painted) as u32,
            indices: indices[..indices.len() / 3 * 3].to_vec(),
            tri_material,
            skin: skin.as_ref().map(|joints| virtual_geometry_build::Joints {
                influences: joints
                    .influences
                    .iter()
                    .map(|v| (v.joints, v.weights))
                    .collect(),
                parents: joints.parents.clone(),
                pivots: joints.pivots.clone(),
            }),
            content_id: content_words(content),
            keep_cover: keep_thin_shapes(),
        };
        let bytes = virtual_geometry_build::build(
            format!("Virtual geometry: {}", source.name),
            &mesh,
            &|| task.is_cancelled(),
        )?;
        drop(mesh);
        tracing::info!(
            "virtual geometry: built {} triangles into {} KiB in {:.1} s",
            indices.len() / 3,
            bytes.len() / 1024,
            started.elapsed().as_secs_f64()
        );

        task.set_phase("Saving the cluster data");
        let saved = match store {
            // Keeps the classic geometry and material payload, replaces the file
            // atomically.
            Store::Embedded(path) => crate::mesh_cache::write_embedded_vgeo(path, content, &bytes)
                .map(|()| path.as_path()),
            // `save_file` creates the parent folders.
            Store::File(path) => engine_fs::virtual_fs::save_file(path, &bytes)
                .map(|()| path.as_path())
                .map_err(|e| e.to_string()),
            Store::None => Err("no project is open".into()),
        };
        match saved {
            Ok(path) => {
                tracing::info!("virtual geometry: saved to {}", path.display());
                // Read from the file from now on, not from the built image.
                if let Some(stored) = load_stored(store, content) {
                    return Ok(Arc::new(stored));
                }
            }
            // The data is still used this run (a read-only project, a mesh that
            // changed on disk meanwhile); it is built again next time.
            Err(error) => {
                tracing::warn!("virtual geometry: not saved ({error}); built again next run")
            }
        }
        VgeoBytes::new(bytes).map(Arc::new)
    }
}

/// Publishes `vg_asset_ready` from the runtime (sorted by interned vertex
/// offset, padded; see `virtual_geometry_instances`).
pub struct VgAssetReadyPublisher {
    runtime: VgRuntime,
    output: Output,
    last_version: Option<u64>,
}

impl VgAssetReadyPublisher {
    pub fn new(device: &wgpu::Device, runtime: VgRuntime) -> Self {
        Self {
            runtime,
            output: Output::new(device, "VG Asset Ready", VG_ASSET_READY_ROW_BYTES),
            last_version: None,
        }
    }
}

impl SceneDerivation for VgAssetReadyPublisher {
    fn name(&self) -> &'static str {
        "VgAssetReadyPublisher"
    }

    fn derive(
        &mut self,
        ctx: &SceneDerivationContext<'_>,
        _encoder: &mut wgpu::CommandEncoder,
    ) -> SceneDerivationOutput {
        if self.runtime.settings().mode != helio_vg_format::VgMode::Off {
            // Creates the store on first use and registers requested assets.
            helio_core::cpu_scope!("VgAssetReady: register assets");
            self.runtime.service(ctx.device, ctx.queue);
        }
        if self.last_version != Some(self.runtime.asset_ready_version()) {
            let (rows, version) = self.runtime.asset_ready_rows(1);
            self.output.ensure(ctx.device, rows.len() as u32);
            self.last_version = Some(version);
            let mut padded: Vec<VgAssetReadyRow> = rows;
            padded.resize(self.output.rows as usize, VgAssetReadyRow::PADDING);
            ctx.queue
                .write_buffer(&self.output.buffer, 0, bytemuck::cast_slice(&padded));
            self.output.content_generation += 1;
        }
        SceneDerivationOutput {
            buffers: vec![(VG_ASSET_READY_KEY, self.output.handle())],
            flushed: Vec::new(),
            recorded: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mesh_that_could_not_be_built_names_its_file_and_why() {
        let finding = failed_build(
            "assets/meshes/fern.mesh",
            "RootTooLarge: 40 pages. Split it",
        );
        assert!(finding.title.contains("assets/meshes/fern.mesh"));
        assert!(
            finding
                .detail
                .starts_with("RootTooLarge: 40 pages. Split it. Until then")
        );
        let file = pulsar_findings::Location::Asset("assets/meshes/fern.mesh".into());
        assert_eq!(finding.location, file);
        // A shape made in the editor has no file to show.
        let made = failed_build("generated mesh 0000abcd", "EmptyMesh");
        assert_eq!(made.location, pulsar_findings::Location::None);
    }

    fn vg_mesh(content: u128, on: bool) -> StaticMeshComponent {
        StaticMeshComponent {
            virtual_geometry: on,
            geometry_key: MeshGeometryKey(content),
            vertices: vec![PackedVertex::default(); 3].into(),
            indices: vec![0, 1, 2].into(),
            ..Default::default()
        }
    }

    /// The instances the host builds virtual geometry for, by content.
    fn wanted(host: &VirtualGeometryHost) -> HashMap<Entity, u128> {
        host.instances
            .iter()
            .filter(|(_, instance)| instance.wanted)
            .map(|(entity, instance)| (*entity, instance.content))
            .collect()
    }

    /// A fallback of `content` with `vertices` vertices in two sections.
    fn fallback(content: u128, vertices: usize) -> Arc<MeshGeometry> {
        Arc::new(MeshGeometry {
            key: MeshGeometryKey(fallback_key(content, 0.01)),
            vertices: vec![PackedVertex::default(); vertices].into(),
            indices: vec![0, 1, 2].into(),
            sections: vec![MeshSection {
                first_index: 0,
                index_count: 3,
                material_slot: 0,
            }],
            surface_error: 0.25,
        })
    }

    /// Fallbacks are shown only while every renderer of a world draws
    /// virtual geometry; a renderer's vote leaves with it, and votes of
    /// another world do not count.
    #[test]
    fn the_renderers_of_a_world_agree_on_fallbacks() {
        let world = World::new();
        let other_world = World::new();
        let mut vg = WorldVote::new();
        let mut classic = WorldVote::new();
        let mut elsewhere = WorldVote::new();
        let (yes, no) = (Some(true), Some(false));
        assert_eq!(
            vg.vote(&world, yes),
            yes,
            "a lone VG renderer shows fallbacks"
        );
        assert_eq!(elsewhere.vote(&other_world, no), no);
        assert_eq!(
            vg.vote(&world, yes),
            yes,
            "another world's renderer has no say"
        );
        assert_eq!(classic.vote(&world, None), None, "it has yet to say");
        assert_eq!(classic.vote(&world, no), no);
        assert_eq!(
            vg.vote(&world, yes),
            no,
            "a classic renderer of the world vetoes"
        );
        drop(classic);
        assert_eq!(vg.vote(&world, yes), yes, "the vote left with its renderer");
        // Drawing another world moves the vote.
        let mut moving = WorldVote::new();
        assert_eq!(moving.vote(&world, no), no);
        assert_eq!(
            moving.vote(&other_world, yes),
            no,
            "the other world's classic renderer vetoes"
        );
        assert_eq!(vg.vote(&world, yes), yes);
    }

    /// The swap and its way back: a generated mesh's instances show the
    /// fallback (its key, so the full geometry's interned GPU ranges lose
    /// their references), share one CPU copy of the full geometry, and show
    /// it again, as it was, when they stop using virtual geometry. Their
    /// asset identity never changes.
    #[test]
    fn instances_swap_to_the_fallback_and_back() {
        let mut world = World::new();
        let full = StaticMeshComponent {
            vertices: vec![PackedVertex::default(); 9].into(),
            indices: (0..9).collect(),
            mesh_sections: vec![MeshSection {
                first_index: 0,
                index_count: 9,
                material_slot: 0,
            }],
            ..vg_mesh(7, true)
        };
        let a = world.spawn();
        world.insert(a, full.clone());
        let b = world.spawn();
        world.insert(b, full.clone());
        let mut host = VirtualGeometryHost::new();
        host.follow(&world);
        let cut = fallback(7, 3);
        host.swaps = VecDeque::from(vec![
            (a, Swap::Fallback(7, cut.clone())),
            (b, Swap::Fallback(7, cut.clone())),
        ]);
        host.apply(&mut world, Duration::MAX);
        for entity in [a, b] {
            let mesh = world.get::<StaticMeshComponent>(entity).unwrap();
            assert_eq!(mesh.geometry_key, cut.key);
            assert_eq!(mesh.vertices.len(), 3);
            assert_eq!(mesh.source_key(), MeshGeometryKey(7));
            assert_eq!(mesh.source_vertices().len(), 9);
            assert_eq!(
                crate::components::StaticMeshDraw::of(&mesh).vg_asset,
                [7, 0, 0, 0],
                "the asset identity is the full geometry's"
            );
        }
        let shared = |entity| match &world
            .get::<StaticMeshComponent>(entity)
            .unwrap()
            .full_geometry
        {
            Some(FullGeometry::Owned(geometry)) => Arc::as_ptr(geometry),
            other => panic!("{other:?}"),
        };
        assert_eq!(shared(a), shared(b), "one CPU copy of the full geometry");

        // The host sees its own writes as showing a fallback.
        host.follow(&world);
        assert!(host.instances[&a].showing_fallback);
        assert_eq!(host.instances[&a].content, 7);

        host.swaps = [(a, Swap::Full)].into();
        host.apply(&mut world, Duration::MAX);
        let mesh = world.get::<StaticMeshComponent>(a).unwrap();
        assert_eq!(mesh.geometry_key, MeshGeometryKey(7));
        assert_eq!(mesh.vertices.len(), 9);
        assert_eq!(mesh.mesh_sections, full.mesh_sections);
        assert!(mesh.full_geometry.is_none());
    }

    /// A swap budget bounds the swaps made a call, always makes one, keeps
    /// the rest queued in order, and an unlimited budget empties the queue.
    #[test]
    fn a_swap_budget_spreads_the_swaps_over_calls() {
        let mut world = World::new();
        let full = StaticMeshComponent {
            vertices: vec![PackedVertex::default(); 9].into(),
            indices: (0..9).collect(),
            mesh_sections: vec![MeshSection {
                first_index: 0,
                index_count: 9,
                material_slot: 0,
            }],
            ..vg_mesh(7, true)
        };
        let entities: Vec<Entity> = (0..5)
            .map(|_| {
                let entity = world.spawn();
                world.insert(entity, full.clone());
                entity
            })
            .collect();
        let mut host = VirtualGeometryHost::new();
        host.follow(&world);
        let cut = fallback(7, 3);
        host.swaps = entities
            .iter()
            .map(|&entity| (entity, Swap::Fallback(7, cut.clone())))
            .collect();
        let shown = |world: &World| {
            entities
                .iter()
                .filter(|&&e| world.get::<StaticMeshComponent>(e).unwrap().vertices.len() == 3)
                .count()
        };
        host.apply(&mut world, Duration::ZERO);
        assert_eq!(shown(&world), 1, "a zero budget still makes one swap");
        assert!(host.has_swaps());
        host.apply(&mut world, Duration::ZERO);
        assert_eq!(shown(&world), 2);
        // In order: the first two entities are the ones swapped.
        for &entity in &entities[..2] {
            assert_eq!(
                world
                    .get::<StaticMeshComponent>(entity)
                    .unwrap()
                    .vertices
                    .len(),
                3
            );
        }
        host.apply(&mut world, Duration::MAX);
        assert_eq!(shown(&world), 5);
        assert!(!host.has_swaps());
    }

    /// The fallback keeps the full mesh's sections in order (an ordinal the
    /// cut has no triangles of becomes an empty section), each with its own
    /// material slot, and its vertices take the records' attributes.
    #[test]
    fn a_fallback_keeps_every_section_and_its_material() {
        let record = helio_vg_format::VertexAttr {
            normal: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0],
            bitangent_sign: -1.0,
            uv0: [0.25, 0.5],
            uv1: [0.75, 1.0],
            color: helio_vg_format::VertexAttr::WHITE,
        }
        .encode();
        let proxy = helio_vg_stream::ProxyBuild {
            error: 0.1,
            surface_error: 0.05,
            positions: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            uvs: vec![[0.25, 0.5]; 3],
            records: vec![record; 3],
            colors: vec![0xff00_00ff; 3],
            indices: vec![0, 1, 2, 0, 2, 1],
            sections: vec![
                helio_vg_stream::ProxySection {
                    material: 0,
                    first_index: 0,
                    index_count: 3,
                },
                helio_vg_stream::ProxySection {
                    material: 2,
                    first_index: 3,
                    index_count: 3,
                },
            ],
            source_triangles: 30,
            radius: 1.0,
        };
        let full = [5, 6, 7].map(|material_slot| MeshSection {
            first_index: 0,
            index_count: 30,
            material_slot,
        });
        let (vertices, indices, ranges) = cut_geometry(&proxy, full.len());
        assert_eq!(indices, proxy.indices);
        assert_eq!(
            with_ranges(&full, &ranges)
                .iter()
                .map(|s| (s.first_index, s.index_count, s.material_slot))
                .collect::<Vec<_>>(),
            [(0, 3, 5), (0, 0, 6), (3, 3, 7)]
        );
        let vertex = vertices[1];
        assert_eq!(vertex.position, [1.0, 0.0, 0.0]);
        assert_eq!(vertex.tex_coords0, [0.25, 0.5]);
        for (got, want) in vertex.lightmap_uv().into_iter().zip([0.75, 1.0]) {
            assert!((got - want).abs() <= 1.0 / 65535.0, "{got} {want}");
        }
        assert_eq!(vertex.bitangent_sign(), -1.0);
        assert_eq!(vertex.linear_color(), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!((vertex.normal >> 8) & 0xff, 127, "normal +y");
    }

    /// A fallback's key depends on its content and error, is never the
    /// content's own and never zero.
    #[test]
    fn fallback_keys_are_distinct_per_content_and_error() {
        let a = fallback_key(7, 0.01);
        assert_eq!(a, fallback_key(7, 0.01));
        assert_ne!(a, fallback_key(7, 0.02));
        assert_ne!(a, fallback_key(8, 0.01));
        assert_ne!(a, 7);
        assert_ne!(fallback_key(0, 0.0), 0);
    }

    /// A deforming mesh stays classic.
    #[test]
    fn deforming_meshes_are_not_wanted() {
        let mut mesh = vg_mesh(7, true);
        mesh.movability = helio_component::components::ObjectMovability::Dynamic;
        assert_eq!(wanted_content(&mesh), None);
        mesh.movability = helio_component::components::ObjectMovability::Movable;
        assert_eq!(wanted_content(&mesh), Some(7));
    }

    /// The host follows the instances through the change journal: one scan,
    /// then only what changed (toggle off and on, a new instance, a removal,
    /// a mesh whose geometry is not bound yet).
    #[test]
    fn instances_follow_the_change_journal() {
        let mut world = World::new();
        let a = world.spawn();
        world.insert(a, vg_mesh(7, true));
        let classic = world.spawn();
        world.insert(classic, vg_mesh(8, false));

        let mut host = VirtualGeometryHost::new();
        host.follow(&world);
        assert_eq!(wanted(&host), HashMap::from([(a, 7)]));

        // Turned off, then a second instance of the same mesh and an
        // unbound one (no geometry yet) are placed.
        world
            .get_mut::<StaticMeshComponent>(a)
            .unwrap()
            .virtual_geometry = false;
        let b = world.spawn();
        world.insert(b, vg_mesh(7, true));
        let unbound = world.spawn();
        world.insert(unbound, vg_mesh(0, true));
        host.follow(&world);
        assert_eq!(wanted(&host), HashMap::from([(b, 7)]));

        // The unbound mesh's geometry arrives (a journaled write); `b` goes.
        {
            let mut mesh = world.get_mut::<StaticMeshComponent>(unbound).unwrap();
            mesh.geometry_key = MeshGeometryKey(9);
        }
        world.remove::<StaticMeshComponent>(b);
        host.follow(&world);
        assert_eq!(wanted(&host), HashMap::from([(unbound, 9)]));

        // Nothing changed: nothing to do.
        host.follow(&world);
        assert!(host.changes.is_empty());
    }

    /// A frame looks at each wanted content once, however many instances
    /// share it, and the index follows instances changing and leaving.
    #[test]
    fn the_wanted_contents_are_one_entry_a_content() {
        let mut world = World::new();
        let entities: Vec<Entity> = (0..200u128)
            .map(|i| {
                let entity = world.spawn();
                world.insert(entity, vg_mesh(7 + i % 2, true));
                entity
            })
            .collect();
        let mut host = VirtualGeometryHost::new();
        host.follow(&world);
        let contents = |host: &VirtualGeometryHost| {
            let wanted = |e: &Entity| host.instances[e].wanted;
            let mut found: Vec<u128> = host
                .contents
                .iter()
                .filter(|(_, c)| c.entities.iter().any(wanted))
                .map(|(&content, _)| content)
                .collect();
            found.sort_unstable();
            found
        };
        assert_eq!(contents(&host), vec![7, 8]);

        // Every instance of content 8 goes: some removed, the rest off.
        for (i, &entity) in entities.iter().enumerate().skip(1).step_by(2) {
            if i < 100 {
                world.remove::<StaticMeshComponent>(entity);
            } else {
                world
                    .get_mut::<StaticMeshComponent>(entity)
                    .unwrap()
                    .virtual_geometry = false;
            }
        }
        host.follow(&world);
        assert_eq!(contents(&host), vec![7]);
        assert_eq!(host.contents[&7].entities.len(), 100);
    }

    /// A content streams while an instance wants it and is released with the
    /// last one, and a frame in which nothing changed looks at none.
    #[test]
    fn a_content_nobody_wants_is_released() {
        let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let bytes = helio_vg_build::build_vgeo(
            &helio_vg_build::MeshInput {
                positions: &positions,
                attributes: &attribute_bytes(&[PackedVertex::default(); 3], false),
                attribute_stride: helio_vg_format::ATTR_STRIDE as usize,
                indices: &[0, 1, 2],
                tri_material: &[],
            },
            &helio_vg_build::BuildOptions {
                content_id: content_words(7),
                resident_levels: 2,
            },
        )
        .expect("a triangle builds");
        let bytes = Arc::new(VgeoBytes::new(bytes).expect("reads back"));

        let mut world = World::new();
        let [a, b] = [(); 2].map(|()| {
            let entity = world.spawn();
            world.insert(entity, vg_mesh(7, true));
            entity
        });
        let mut host = VirtualGeometryHost::new();
        let settings = VgRuntimeSettings::default();
        let copies = crate::vg_settings::VirtualGeometrySettings::default().copies();
        host.follow(&world);
        host.contents.get_mut(&7).unwrap().asset = Some(HostAsset::Ready(bytes));
        host.advance(&world, settings, copies);
        assert!(host.runtime.has_asset(7));
        let version = host.runtime.assets_version();

        host.advance(&world, settings, copies);
        assert!(host.busy.is_empty() && host.changes.is_empty());

        // One instance less: still wanted.
        world.remove::<StaticMeshComponent>(a);
        host.advance(&world, settings, copies);
        assert!(host.runtime.has_asset(7));
        assert_eq!(host.runtime.assets_version(), version);

        world
            .get_mut::<StaticMeshComponent>(b)
            .unwrap()
            .virtual_geometry = false;
        host.advance(&world, settings, copies);
        assert!(!host.runtime.has_asset(7));
        assert!(host.contents.is_empty() && host.instances.is_empty());

        // Another world, as after a level change: nothing of the old one stays.
        world
            .get_mut::<StaticMeshComponent>(b)
            .unwrap()
            .virtual_geometry = true;
        host.advance(&world, settings, copies);
        assert_eq!(host.contents.len(), 1);
        host.advance(&World::new(), settings, copies);
        assert!(host.contents.is_empty() && host.instances.is_empty());
    }

    /// A translucent slot keeps the mesh classic.
    #[test]
    fn translucent_meshes_are_not_wanted() {
        let mut mesh = vg_mesh(7, true);
        assert_eq!(wanted_content(&mesh), Some(7));
        let mut slot = crate::components::StaticMeshMaterialSlot::default();
        slot.imported_surface.alpha = 0.5;
        mesh.material_slots.slots.push(slot);
        assert_eq!(wanted_content(&mesh), None);
    }

    /// The project setting is off here (its default), so data made with it on
    /// is not taken as the mesh's own: the host has it prepared again.
    #[cfg(feature = "prepare")]
    #[test]
    fn data_made_for_the_other_thin_shapes_setting_is_not_taken() {
        let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let folder = std::env::temp_dir().join(format!("vg-thin-shapes-{}", std::process::id()));
        std::fs::create_dir_all(&folder).expect("a folder");
        let load = |keep_cover: bool| {
            let bytes = helio_vg_build::build_vgeo_observed(
                &helio_vg_build::MeshInput {
                    positions: &positions,
                    attributes: &attribute_bytes(&[PackedVertex::default(); 3], false),
                    attribute_stride: helio_vg_format::ATTR_STRIDE as usize,
                    indices: &[0, 1, 2],
                    tri_material: &[],
                },
                None,
                &helio_vg_build::BuildOptions {
                    content_id: content_words(7),
                    resident_levels: 2,
                },
                keep_cover,
                &mut |_| {},
            )
            .expect("a triangle builds");
            let path = folder.join(format!("{keep_cover}.vgeo"));
            std::fs::write(&path, bytes).expect("written");
            let source = Source {
                content: 7,
                name: "a triangle".into(),
                asset: Default::default(),
                store: Store::File(path),
            };
            spawn_load(source)
                .recv_timeout(Duration::from_secs(60))
                .expect("the load ends")
        };
        let (other, same) = (load(true), load(false));
        let taken = (other.is_some(), same.is_some());
        drop((other, same));
        std::fs::remove_dir_all(&folder).expect("removed");
        assert_eq!(taken, (false, true));
    }
}
