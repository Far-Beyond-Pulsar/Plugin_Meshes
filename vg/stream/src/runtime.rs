//! The shared, host-facing handle to virtual-geometry streaming: the
//! [`VgAssetStore`] plus the settings the passes read each frame and the
//! assets the host asked for.
//!
//! One [`VgRuntime`] is created by the host (editor / game) before the
//! renderer. The host
//!
//! * pushes the global settings ([`VgRuntime::set_settings`]),
//! * registers each mesh whose `.vgeo` is built by its content id, the one
//!   identity a mesh instance carries on the GPU for its virtual geometry
//!   ([`VgRuntime::request_asset`]; `vg_asset_ready` rows are keyed by it),
//!
//! and the renderer side (the `vg_asset_ready` scene derivation and the graph
//! passes) service it: the store is created lazily on the first
//! [`VgRuntime::service`] call with the renderer's device, pending assets are
//! registered, and [`VgRuntime::update`] runs the streaming step once per
//! frame before the passes record. The graph says whether the renderer it
//! builds for can draw virtual geometry at all
//! ([`VgRuntime::set_renderer_support`]): a host keeps classic geometry
//! where it cannot.
//!
//! Everything is behind one mutex; every call is short and none blocks on the
//! GPU.

use crate::core::{VgStreamConfig, VgStreamError};
use crate::pool_size::CardMemory;
use crate::source::VgeoSource;
use crate::store::{VgAssetHandle, VgAssetStore};
use helio_vg_format::{VgAssetReadyRow, VgMode};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// Settings the passes read every frame (from `VirtualGeometrySettings`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VgRuntimeSettings {
    pub mode: VgMode,
    /// Screen-space error threshold in pixels: the one thing that drives LOD.
    /// In display pixels: the passes read it times their frame's scale
    /// (`helio_core::DisplayPixels`).
    pub tau_px: f32,
    /// Prefetch band: child pages are requested while the projected error exceeds
    /// `tau_px / prefetch_factor`, so fine pages are resident before the cut needs
    /// them (1 = request only when the cut needs the page).
    pub prefetch_factor: f32,
    /// The most the page pool may take, in MiB; 0: as much as the card has free
    /// ([`crate::pool_size`], from [`VgRuntime::set_card_memory`]).
    pub page_budget_mb: u32,
    /// Pages of 128 KiB uploaded a frame at the most (root pages come on top).
    pub page_uploads: u32,
    /// While the views need more pages than the pool may hold, `tau_px` rises for all meshes alike
    /// until they fit ([`crate::pressure`]), to this at the most. `None`: never.
    pub coarsest_tau_px: Option<f32>,
    /// Ceiling on visible clusters per frame (a ceiling, not an allocation).
    pub max_visible_clusters: u32,
    pub two_phase_occlusion: bool,
    /// Cut-out and two-sided clusters are drawn with the vertices their triangles need
    /// (`helio_pass_vg_cull::VgCullConfig::fit_surface_bins`).
    pub fit_surface_bins: bool,
    /// The least the stored errors of a crowded mesh count (`helio_pass_vg_cull::VgCullConfig::crowded_error`).
    pub crowded_error: f32,
    /// Ask for finer pages only where the asking cluster is in the view, widened on every side by
    /// this share of its size; `None`: every cluster of the cut asks, also those outside. See
    /// `helio_pass_vg_cull::VgCullConfig::ask_in_view`.
    pub ask_in_view: Option<f32>,
    /// The longest triangle edge on screen, in rendered pixels, the compute raster draws
    /// (`helio_pass_vg_cull::VgCullConfig::sw_edge_px`).
    pub sw_edge_px: f32,
    /// The same of cut-out and two-sided surfaces (`VgCullConfig::sw_edge_masked_px`).
    pub sw_edge_masked_px: f32,
    /// How far under the threshold a refined group is held (`VgCullConfig::level_hysteresis`).
    pub level_hysteresis: f32,
    /// Width of the cross-fade between levels (`VgCullConfig::level_fade_band`).
    pub level_fade_band: f32,
    /// Whether the scene's ordinary meshes draw with virtual geometry. False while the machinery
    /// runs only for owners that draw their own instances (Clade foliage with the project's mode
    /// off): the meshes keep their classic geometry and the renderer's decision for them is no.
    pub meshes: bool,
    /// What the cull tests of composed (Clade) plants (`clade.cull`). Everything else is always
    /// tested in full.
    pub foliage_cull: helio_vg_format::VgCullScope,
}

impl Default for VgRuntimeSettings {
    fn default() -> Self {
        Self {
            mode: VgMode::Auto,
            tau_px: 1.0,
            prefetch_factor: 2.0,
            page_budget_mb: 0,
            page_uploads: 16,
            coarsest_tau_px: None,
            max_visible_clusters: 4_194_304,
            two_phase_occlusion: true,
            fit_surface_bins: true,
            crowded_error: helio_vg_format::DEFAULT_CROWDED_ERROR,
            ask_in_view: None,
            sw_edge_px: 4.0,
            sw_edge_masked_px: 4.0,
            level_hysteresis: 0.25,
            level_fade_band: 0.0,
            meshes: true,
            foliage_cull: helio_vg_format::VgCullScope::Full,
        }
    }
}

struct AssetEntry {
    /// The [`VgRuntime::request_asset`] calls not released yet.
    requests: u32,
    source: Option<Arc<dyn VgeoSource>>,
    handle: Option<VgAssetHandle>,
    failed: bool,
    /// Its root pages did not fit the pool's limit: tried again under another.
    over_budget: bool,
    /// What its host last reported ([`VgRuntime::report_asset`]).
    report: VgAssetReport,
}

/// One asset of [`VgRuntime::assets`].
#[derive(Clone)]
pub struct VgAssetInfo {
    pub content: [u64; 2],
    pub source: Arc<dyn VgeoSource>,
}

/// What a host reports of one of its assets for [`VgRuntime::asset_memory`]:
/// a name to show, and the bytes of the asset's classic geometry the host
/// keeps on the GPU beside its pages.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VgAssetReport {
    pub name: String,
    /// The full classic geometry (vertices and indices), while any instance
    /// draws it.
    pub classic_bytes: u64,
    /// The error-bounded classic stand-in instances draw while their virtual
    /// geometry is not drawn, and that shadows and rays use.
    pub fallback_bytes: u64,
}

/// Where one asset's memory is ([`VgRuntime::asset_memory`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VgAssetMemory {
    pub content: [u64; 2],
    pub report: VgAssetReport,
    /// Its resident pages' share of the page pool.
    pub page_bytes: u64,
}

#[derive(Default)]
struct State {
    store: Option<VgAssetStore>,
    assets: BTreeMap<[u64; 2], AssetEntry>,
    /// Assets the store does not have yet.
    unregistered: Vec<[u64; 2]>,
    /// The host has loads or preparations only a drawn frame takes in.
    host_pending: bool,
    /// The pool's limit in bytes while no size is set, once the card's memory was read.
    automatic: Option<u64>,
}

impl State {
    /// The pool's limit under `settings`, in bytes.
    fn pool_limit(&self, settings: &VgRuntimeSettings) -> u64 {
        match settings.page_budget_mb {
            0 => self.automatic.unwrap_or(crate::pool_size::FLOOR),
            mb => u64::from(mb) << 20,
        }
    }
}

/// Whether the renderer a runtime's passes are built for draws virtual
/// geometry ([`VgRuntime::set_renderer_support`]).
const SUPPORT_UNKNOWN: u8 = 0;
const SUPPORT_YES: u8 = 1;
const SUPPORT_NO: u8 = 2;

struct Inner {
    settings: Mutex<VgRuntimeSettings>,
    state: Mutex<State>,
    /// Bumped on every host-side change to the asset list or settings.
    host_version: AtomicU64,
    /// Bumped whenever [`VgRuntime::assets`] may change.
    assets_version: AtomicU64,
    /// What `tau_px` is multiplied by now (`f32` bits).
    raise: std::sync::atomic::AtomicU32,
    support: AtomicU8,
    /// A graph's virtual-geometry node said its support since the last
    /// [`VgRuntime::graph_installed`].
    reported: std::sync::atomic::AtomicBool,
    /// Whether something wants the Clade frame report counted ([`VgRuntime::set_report_requested`]).
    report_requested: std::sync::atomic::AtomicBool,
    /// The cull was asked for a narrower scope of plants and uses the full one.
    foliage_cull_fell_back: std::sync::atomic::AtomicBool,
    /// Milliseconds (since the first report request in this process) until which a lease keeps the report counted.
    report_lease_until: AtomicU64,
    /// The latest Clade frame report sample and how many have been published.
    clade_report: Mutex<(u64, Option<helio_vg_format::report::CladeFrameReport>)>,
}

/// See the module doc. Cloning shares the same runtime.
#[derive(Clone)]
pub struct VgRuntime(Arc<Inner>);

impl Default for VgRuntime {
    fn default() -> Self {
        Self::new(VgRuntimeSettings::default())
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// Content id (`u128`) <-> the `[low, high]` words `.vgeo` headers carry.
pub fn content_words(content_id: u128) -> [u64; 2] {
    [content_id as u64, (content_id >> 64) as u64]
}

/// Milliseconds since this process first asked (a monotonic clock for report leases).
fn report_clock_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
        + 1
}

impl VgRuntime {
    pub fn new(settings: VgRuntimeSettings) -> Self {
        Self(Arc::new(Inner {
            settings: Mutex::new(settings),
            state: Mutex::new(State::default()),
            host_version: AtomicU64::new(1),
            assets_version: AtomicU64::new(1),
            raise: std::sync::atomic::AtomicU32::new(1f32.to_bits()),
            support: AtomicU8::new(SUPPORT_UNKNOWN),
            reported: Default::default(),
            report_requested: std::sync::atomic::AtomicBool::new(false),
            foliage_cull_fell_back: std::sync::atomic::AtomicBool::new(false),
            report_lease_until: AtomicU64::new(0),
            clade_report: Mutex::new((0, None)),
        }))
    }

    /// Set by the graph builder: whether the renderer it builds the passes
    /// for can draw virtual geometry (its device has what the passes need).
    pub fn set_renderer_support(&self, supported: bool) {
        self.0.support.store(
            if supported { SUPPORT_YES } else { SUPPORT_NO },
            Ordering::Relaxed,
        );
        self.0.reported.store(true, Ordering::Relaxed);
    }

    /// The renderer installed a render graph it built. One without a
    /// virtual-geometry node said nothing: it draws none.
    pub fn graph_installed(&self) {
        if !self.0.reported.swap(false, Ordering::Relaxed) {
            self.0.support.store(SUPPORT_NO, Ordering::Relaxed);
        }
    }

    /// Whether virtual geometry is drawn, once the renderer can say: the mode
    /// is not `Off`, the meshes take part ([`VgRuntimeSettings::meshes`]) and its passes were built on a device that supports them.
    /// `None` until a graph was built for the runtime (the mode `Off` says no
    /// at once).
    pub fn renderer_decision(&self) -> Option<bool> {
        if self.settings().mode == VgMode::Off || !self.settings().meshes {
            return Some(false);
        }
        match self.0.support.load(Ordering::Relaxed) {
            SUPPORT_YES => Some(true),
            SUPPORT_NO => Some(false),
            _ => None,
        }
    }

    pub fn settings(&self) -> VgRuntimeSettings {
        *lock(&self.0.settings)
    }

    /// The error threshold in force, in display pixels: `tau_px`, or more while memory is short
    /// ([`VgRuntimeSettings::coarsest_tau_px`]). What is drawn goes by this one; the copies shadows
    /// and rays see have their own error and never do.
    pub fn drawn_tau_px(&self) -> f32 {
        self.settings().tau_px * f32::from_bits(self.0.raise.load(Ordering::Relaxed))
    }

    pub fn set_settings(&self, settings: VgRuntimeSettings) {
        let mut current = lock(&self.0.settings);
        if *current != settings {
            *current = settings;
            self.0.host_version.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Ask for `content_id`'s `.vgeo` to be streamed. The content id is the
    /// asset's identity on the GPU: an instance names it, and the
    /// `vg_asset_ready` rows map it to the asset's slot. Everyone who uses the
    /// asset asks once and calls [`Self::release_asset`] once when done with
    /// it: it streams until the last of them has.
    pub fn request_asset(&self, content_id: u128, source: Arc<dyn VgeoSource>) {
        let content = content_words(content_id);
        let mut state = lock(&self.0.state);
        if let Some(entry) = state.assets.get_mut(&content) {
            entry.requests += 1;
            return;
        }
        state.assets.insert(
            content,
            AssetEntry {
                requests: 1,
                source: Some(source),
                handle: None,
                failed: false,
                over_budget: false,
                report: VgAssetReport::default(),
            },
        );
        state.unregistered.push(content);
        self.0.host_version.fetch_add(1, Ordering::Relaxed);
        self.0.assets_version.fetch_add(1, Ordering::Relaxed);
    }

    /// The host's report of `content_id` ([`VgAssetReport`]), shown by
    /// [`Self::asset_memory`]. Nothing for an asset nobody requested.
    pub fn report_asset(&self, content_id: u128, report: VgAssetReport) {
        let content = content_words(content_id);
        if let Some(entry) = lock(&self.0.state).assets.get_mut(&content) {
            entry.report = report;
        }
    }

    /// Every requested asset's memory: what its host reported and its
    /// resident pages, largest first. For tools (the Memory Explorer); it
    /// walks each asset's page range, so call it at a tool's pace, not per
    /// frame.
    pub fn asset_memory(&self) -> Vec<VgAssetMemory> {
        let state = lock(&self.0.state);
        let mut rows: Vec<VgAssetMemory> = state
            .assets
            .iter()
            .map(|(content, e)| VgAssetMemory {
                content: *content,
                report: e.report.clone(),
                page_bytes: match (e.handle, state.store.as_ref()) {
                    (Some(handle), Some(store)) => store.resident_page_bytes(handle),
                    _ => 0,
                },
            })
            .collect();
        rows.sort_by_key(|row| {
            std::cmp::Reverse(row.page_bytes + row.report.classic_bytes + row.report.fallback_bytes)
        });
        rows
    }

    /// The reports of the assets that are not in the pool because not even
    /// their coarsest pages fit its limit. They draw nothing here, so their
    /// host's own geometry stands in; a larger limit tries them again.
    pub fn assets_over_budget(&self) -> Vec<VgAssetReport> {
        lock(&self.0.state)
            .assets
            .values()
            .filter(|entry| entry.over_budget)
            .map(|entry| entry.report.clone())
            .collect()
    }

    /// Whether `content_id` was requested (registered or pending).
    pub fn has_asset(&self, content_id: u128) -> bool {
        let content = content_words(content_id);
        lock(&self.0.state).assets.contains_key(&content)
    }

    /// Whether any asset is requested, registered or pending.
    pub fn any_asset(&self) -> bool {
        !lock(&self.0.state).assets.is_empty()
    }

    /// Every requested asset that was not rejected, registered or pending:
    /// its content id and bytes. For consumers that read assets on the CPU,
    /// such as a scene TLAS's proxies.
    pub fn assets(&self) -> Vec<VgAssetInfo> {
        let state = lock(&self.0.state);
        state
            .assets
            .iter()
            .filter(|(_, e)| !e.failed)
            .filter_map(|(content, e)| {
                let source = match (&e.source, e.handle, state.store.as_ref()) {
                    (Some(source), _, _) => source.clone(),
                    (None, Some(handle), Some(store)) => {
                        store.core().asset_source(handle.slot())?.0
                    }
                    _ => return None,
                };
                Some(VgAssetInfo {
                    content: *content,
                    source,
                })
            })
            .collect()
    }

    /// Changes whenever [`Self::assets`] may have (assets requested or
    /// released).
    pub fn assets_version(&self) -> u64 {
        self.0.assets_version.load(Ordering::Relaxed)
    }

    /// Take back one [`Self::request_asset`] of `content_id`. The last one
    /// stops its streaming and frees its pages.
    pub fn release_asset(&self, content_id: u128) {
        let content = content_words(content_id);
        let mut state = lock(&self.0.state);
        let Some(entry) = state.assets.get_mut(&content) else {
            return;
        };
        entry.requests -= 1;
        if entry.requests > 0 {
            return;
        }
        let handle = entry.handle;
        state.assets.remove(&content);
        state.unregistered.retain(|c| *c != content);
        if let (Some(handle), Some(store)) = (handle, state.store.as_mut()) {
            store.release(handle);
        }
        self.0.host_version.fetch_add(1, Ordering::Relaxed);
        self.0.assets_version.fetch_add(1, Ordering::Relaxed);
    }

    /// Create the store on first use and register pending assets, at most
    /// [`VgAssetStore::registration_room`] a streaming step (the rest wait for
    /// the next [`VgAssetStore::update`]). Cheap when idle. Call from the
    /// renderer side (derivation or pass `prepare`).
    pub fn service(&self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let settings = self.settings();
        let mut state = lock(&self.0.state);
        if state.store.is_none() {
            let cfg = VgStreamConfig {
                budget_mb: (state.pool_limit(&settings) >> 20) as u32,
                uploads_per_frame: settings.page_uploads.max(1),
                ..VgStreamConfig::default()
            };
            state.store = Some(VgAssetStore::new(device, queue, cfg));
        }
        let State {
            store,
            assets,
            unregistered,
            ..
        } = &mut *state;
        let store = store.as_mut().expect("store created above");
        // Bounded a frame: a plant's hundreds of prototypes register over several.
        let room = unregistered.len().min(store.registration_room() as usize);
        for content in unregistered.drain(..room) {
            let Some(entry) = assets.get_mut(&content) else {
                continue;
            };
            let Some(source) = entry.source.clone() else {
                continue;
            };
            match store.register(source) {
                Ok(handle) => {
                    entry.handle = Some(handle);
                    // The CPU bytes live in the store now.
                    entry.source = None;
                }
                Err(error @ (VgStreamError::Source(_) | VgStreamError::Invalid(_))) => {
                    log::warn!("virtual geometry: asset rejected: {error}");
                    entry.failed = true;
                    self.0.assets_version.fetch_add(1, Ordering::Relaxed);
                }
                Err(error) => {
                    log::warn!("virtual geometry: asset not registered: {error}");
                    entry.failed = true;
                    entry.over_budget = matches!(error, VgStreamError::Budget { .. });
                    self.0.assets_version.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    /// The per-frame streaming step, before any pass records: last frame's
    /// readback is mapped, what finished is collected, and pages are uploaded
    /// under the pool size, uploads and error the settings ask for now. The one
    /// way a renderer steps the store: `VgAssetStore::update` alone knows no
    /// settings. `owns_device`: see [`VgAssetStore::set_device_polling`]. No-op
    /// before the store exists.
    pub fn update(&self, owns_device: bool) {
        let settings = self.settings();
        let mut state = lock(&self.0.state);
        let limit = state.pool_limit(&settings);
        let State {
            store: Some(store),
            assets,
            unregistered,
            ..
        } = &mut *state
        else {
            return;
        };
        let before = store.core().slot_limit();
        store.set_pool_limit(limit);
        if store.core().slot_limit() > before {
            for (content, entry) in assets.iter_mut().filter(|(_, e)| e.over_budget) {
                (entry.failed, entry.over_budget) = (false, false);
                unregistered.push(*content);
            }
        }
        store.set_uploads_per_frame(settings.page_uploads);
        store.set_device_polling(owns_device);
        store.after_submit();
        store.update();
        let most = settings
            .coarsest_tau_px
            .map_or(1.0, |px| px / settings.tau_px);
        let raise = store.core_mut().step_pressure(most);
        self.0.raise.store(raise.to_bits(), Ordering::Relaxed);
    }

    /// The host says whether it has loads, preparations or swaps under way:
    /// it looks only while frames are drawn.
    pub fn set_host_pending(&self, pending: bool) {
        lock(&self.0.state).host_pending = pending;
    }

    /// Whether the streaming step or the host has work left that only further
    /// frames finish.
    pub fn busy(&self) -> bool {
        let state = lock(&self.0.state);
        state.host_pending
            || !state.unregistered.is_empty()
            || state.store.as_ref().is_some_and(VgAssetStore::settling)
    }

    /// The card's memory as the system accounts it now (`None`: it cannot be
    /// read). A host reads it about once a second; it decides the pool's limit
    /// while the settings name none.
    pub fn set_card_memory(&self, card: Option<CardMemory>) {
        let mut state = lock(&self.0.state);
        let Some((pool, most)) = state
            .store
            .as_ref()
            .map(|s| (s.pool_bytes(), s.pool_ceiling_bytes()))
        else {
            return;
        };
        let now = state.automatic.unwrap_or(crate::pool_size::FLOOR);
        state.automatic = Some(crate::pool_size::automatic(now, card, pool, most));
    }

    /// Run `f` over the store, if it exists.
    pub fn with_store<R>(&self, f: impl FnOnce(&mut VgAssetStore) -> R) -> Option<R> {
        lock(&self.0.state).store.as_mut().map(f)
    }

    /// Whether the store exists.
    pub fn has_store(&self) -> bool {
        lock(&self.0.state).store.is_some()
    }

    /// Changes whenever [`Self::asset_ready_rows`] may have (assets added,
    /// ready or released, settings): asked first, a frame in which nothing
    /// did builds no rows.
    pub fn asset_ready_version(&self) -> u64 {
        self.ready_version(&lock(&self.0.state))
    }

    fn ready_version(&self, state: &State) -> u64 {
        let host = self.0.host_version.load(Ordering::Relaxed);
        match &state.store {
            None => host,
            Some(store) => host
                .wrapping_mul(0x9e37_79b9)
                .wrapping_add(store.content_version()),
        }
    }

    /// `vg_asset_ready` rows for the scene derivation, and their
    /// [`Self::asset_ready_version`].
    pub fn asset_ready_rows(&self, min_rows: usize) -> (Vec<VgAssetReadyRow>, u64) {
        let state = lock(&self.0.state);
        let version = self.ready_version(&state);
        let Some(store) = state.store.as_ref() else {
            return (vec![VgAssetReadyRow::PADDING; min_rows.max(1)], version);
        };
        let contents: Vec<[u64; 2]> = state
            .assets
            .iter()
            .filter(|(_, e)| e.handle.is_some())
            .map(|(content, _)| *content)
            .collect();
        (store.asset_ready_rows(&contents, min_rows), version)
    }
}

// ── Handle table ────────────────────────────────────────────────────────────
//
// `helio::RendererConfig` is `Copy`, so it carries a runtime as an opaque id
// (`RendererConfig::with_virtual_geometry`) that the graph builder resolves
// here. The table holds weak references: dropping the host's last
// [`VgRuntime`] ends the runtime.

use std::sync::{OnceLock, Weak};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn table() -> &'static Mutex<HashMap<u64, Weak<Inner>>> {
    static TABLE: OnceLock<Mutex<HashMap<u64, Weak<Inner>>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

impl VgRuntime {
    /// An id that [`VgRuntime::from_handle_id`] resolves back to this runtime
    /// while any clone of it is alive. Stable per runtime.
    pub fn handle_id(&self) -> u64 {
        let mut table = lock(table());
        table.retain(|_, weak| weak.strong_count() > 0);
        if let Some((&id, _)) = table.iter().find(|(_, weak)| {
            weak.upgrade()
                .is_some_and(|inner| Arc::ptr_eq(&inner, &self.0))
        }) {
            return id;
        }
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        table.insert(id, Arc::downgrade(&self.0));
        id
    }

    /// The runtime registered under `id` by [`VgRuntime::handle_id`], if it
    /// is still alive.
    pub fn from_handle_id(id: u64) -> Option<Self> {
        lock(table()).get(&id).and_then(Weak::upgrade).map(Self)
    }

    /// Every live runtime that has a [`Self::handle_id`] (the ones a
    /// renderer was configured with), for tools that report across
    /// renderers.
    pub fn live() -> Vec<Self> {
        let mut table = lock(table());
        table.retain(|_, weak| weak.strong_count() > 0);
        let mut ids: Vec<u64> = table.keys().copied().collect();
        ids.sort_unstable();
        ids.iter()
            .filter_map(|id| table.get(id).and_then(Weak::upgrade).map(Self))
            .collect()
    }

    /// Whether any registered asset has its root pages resident.
    pub fn any_ready(&self) -> bool {
        lock(&self.0.state)
            .store
            .as_ref()
            .is_some_and(VgAssetStore::any_ready)
    }
}

impl VgRuntime {
    /// Say whether the cull replaced the asked scope ([`Self::foliage_cull_fell_back`]).
    pub fn set_foliage_cull_fell_back(&self, fell_back: bool) {
        self.0
            .foliage_cull_fell_back
            .store(fell_back, Ordering::Relaxed);
    }

    /// Whether the cull tests plants in full although [`VgRuntimeSettings::foliage_cull`]
    /// asks for less (a bin or the queue would have changed the picture).
    pub fn foliage_cull_fell_back(&self) -> bool {
        self.0.foliage_cull_fell_back.load(Ordering::Relaxed)
    }

    /// Ask for the Clade frame report to be counted (an editor tab or the MCP is looking at it); with no one
    /// asking, the cull counts nothing for it.
    pub fn set_report_requested(&self, requested: bool) {
        self.0.report_requested.store(requested, Ordering::Relaxed);
    }

    /// Counts the report for the next `lease` (an editor panel that repaints calls this every time it draws, so the
    /// counters stop on their own once it is hidden).
    pub fn request_report_for(&self, lease: std::time::Duration) {
        let until = report_clock_ms() + lease.as_millis() as u64;
        self.0
            .report_lease_until
            .fetch_max(until, Ordering::Relaxed);
    }

    pub fn report_requested(&self) -> bool {
        self.0.report_requested.load(Ordering::Relaxed)
            || report_clock_ms() < self.0.report_lease_until.load(Ordering::Relaxed)
    }

    /// A new report sample (the frame's run's cull, a few frames old).
    pub fn publish_report(&self, report: helio_vg_format::report::CladeFrameReport) {
        let mut slot = lock(&self.0.clade_report);
        *slot = (slot.0.wrapping_add(1), Some(report));
    }

    /// The latest Clade frame report and its sample number (grows with every sample), once one arrived.
    pub fn clade_report(&self) -> Option<(u64, helio_vg_format::report::CladeFrameReport)> {
        let slot = lock(&self.0.clade_report);
        slot.1.map(|r| (slot.0, r))
    }
}
