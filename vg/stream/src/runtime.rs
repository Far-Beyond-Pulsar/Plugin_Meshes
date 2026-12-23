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
use crate::pool_size::{CardMemory, Reading, Sizing, FLOOR, USUAL_MOST};
use crate::source::VgeoSource;
use crate::store::{VgAssetHandle, VgAssetStore};
use helio_vg_format::{VgAssetReadyRow, VgMode};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// Settings the passes read every frame (from `VirtualGeometrySettings`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VgRuntimeSettings {
    pub mode: VgMode,
    /// Screen-space error threshold in pixels: the one thing that drives LOD.
    /// In display pixels: a graph's passes read it times their
    /// [`crate::VgSettings::render_scale`].
    pub tau_px: f32,
    /// Prefetch band: child pages are requested while the projected error exceeds
    /// `tau_px / prefetch_factor`, so fine pages are resident before the cut needs
    /// them (1 = request only when the cut needs the page).
    pub prefetch_factor: f32,
    /// Overdraw valve: triangles per covered pixel one 16x16 screen tile may hold
    /// before the groups covering it are coarsened (0 = off). Per tile, bounded
    /// (by at most `helio_pass_vg_cull::TILE_SCALE_MAX`); it only engages on
    /// pathological overdraw.
    pub tile_density_limit: f32,
    /// The most the page pool may take, in MiB; 0: as much as the card has free
    /// ([`crate::pool_size`], from [`VgRuntime::set_card_memory`]). A size past
    /// [`USUAL_MOST`] is a limit under what the card has free too.
    pub page_budget_mb: u32,
    /// The most the page pool may take in MiB while `page_budget_mb` is 0. One buffer
    /// holds [`USUAL_MOST`] on every card, more only on a device made for it.
    pub page_budget_most_mb: u32,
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
    /// What the stored errors of a mesh with leaves count (`helio_pass_vg_cull::VgCullConfig::leaf_error`).
    pub leaf_error: f32,
    /// Ask for finer pages only where the asking cluster is in the view, widened on every side by
    /// this share of its size; `None`: every cluster of the cut asks, also those outside. See
    /// `helio_pass_vg_cull::VgCullConfig::ask_in_view`.
    pub ask_in_view: Option<f32>,
    /// The longest triangle edge on screen, in rendered pixels, the compute raster draws
    /// (`helio_pass_vg_cull::VgCullConfig::sw_edge_px`).
    pub sw_edge_px: f32,
    /// Whether the scene's ordinary meshes draw with virtual geometry. False while the machinery
    /// runs only for owners that draw their own instances (Clade foliage with the project's mode
    /// off): the meshes keep their classic geometry and the renderer's decision for them is no.
    pub meshes: bool,
    /// What the foliage run's cull tests below a whole plant (`clade.cull`). Other runs always test
    /// everything.
    pub foliage_cull: helio_vg_format::VgCullScope,
}

impl Default for VgRuntimeSettings {
    fn default() -> Self {
        Self {
            mode: VgMode::Auto,
            tau_px: 1.0,
            prefetch_factor: 2.0,
            tile_density_limit: helio_vg_format::DEFAULT_TILE_DENSITY_LIMIT,
            page_budget_mb: 0,
            page_budget_most_mb: (USUAL_MOST >> 20) as u32,
            page_uploads: 16,
            coarsest_tau_px: None,
            max_visible_clusters: 4_194_304,
            two_phase_occlusion: true,
            fit_surface_bins: true,
            leaf_error: 1.0,
            ask_in_view: None,
            sw_edge_px: 4.0,
            meshes: true,
            foliage_cull: helio_vg_format::VgCullScope::Full,
        }
    }
}

impl VgRuntimeSettings {
    /// The most the page pool may take, in bytes, whatever the card has free.
    fn pool_most(&self) -> u64 {
        match self.page_budget_mb {
            0 => (u64::from(self.page_budget_most_mb) << 20).max(FLOOR),
            mb => u64::from(mb) << 20,
        }
    }

    /// Whether the pool's limit follows the card's free memory
    /// ([`VgRuntime::set_card_memory`]): it is automatic, or larger than what
    /// every card holds.
    pub fn follows_card(&self) -> bool {
        self.page_budget_mb == 0 || self.pool_most() > USUAL_MOST
    }
}

struct AssetEntry {
    content: [u64; 2],
    source: Option<Arc<dyn VgeoSource>>,
    handle: Option<VgAssetHandle>,
    failed: bool,
    /// Its root pages did not fit the pool's limit: tried again under another.
    over_budget: bool,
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
    assets: Vec<AssetEntry>,
    reports: HashMap<[u64; 2], VgAssetReport>,
    /// The pool's limit while it follows the card.
    sizing: Sizing,
}

impl State {
    /// The pool's limit under `settings`, in bytes.
    fn pool_limit(&self, settings: &VgRuntimeSettings) -> u64 {
        let most = settings.pool_most();
        if !settings.follows_card() {
            return most;
        }
        let unread = if settings.page_budget_mb == 0 { FLOOR } else { most };
        self.sizing.limit().unwrap_or(unread).min(most)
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
    /// The foliage run's cull asked for a narrower scope and uses the full one.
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
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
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
    /// `vg_asset_ready` rows map it to the asset's slot. Idempotent.
    pub fn request_asset(&self, content_id: u128, source: Arc<dyn VgeoSource>) {
        let content = content_words(content_id);
        let mut state = lock(&self.0.state);
        if state.assets.iter().any(|e| e.content == content) {
            return;
        }
        state.assets.push(AssetEntry {
            content,
            source: Some(source),
            handle: None,
            failed: false,
            over_budget: false,
        });
        self.0.host_version.fetch_add(1, Ordering::Relaxed);
        self.0.assets_version.fetch_add(1, Ordering::Relaxed);
    }

    /// The host's report of `content_id` ([`VgAssetReport`]), shown by
    /// [`Self::asset_memory`]. Cheap; an unchanged report changes nothing.
    pub fn report_asset(&self, content_id: u128, report: VgAssetReport) {
        let content = content_words(content_id);
        let mut state = lock(&self.0.state);
        if state.reports.get(&content) != Some(&report) {
            state.reports.insert(content, report);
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
            .map(|e| VgAssetMemory {
                content: e.content,
                report: state.reports.get(&e.content).cloned().unwrap_or_default(),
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

    /// Whether `content_id` was requested (registered or pending).
    pub fn has_asset(&self, content_id: u128) -> bool {
        let content = content_words(content_id);
        lock(&self.0.state)
            .assets
            .iter()
            .any(|e| e.content == content)
    }

    /// Every requested asset that was not rejected, registered or pending:
    /// its content id and bytes. For consumers that read assets on the CPU,
    /// such as a scene TLAS's proxies.
    pub fn assets(&self) -> Vec<VgAssetInfo> {
        let state = lock(&self.0.state);
        state
            .assets
            .iter()
            .filter(|e| !e.failed)
            .filter_map(|e| {
                let source = match (&e.source, e.handle, state.store.as_ref()) {
                    (Some(source), _, _) => source.clone(),
                    (None, Some(handle), Some(store)) => {
                        store.core().asset_source(handle.slot())?.0
                    }
                    _ => return None,
                };
                Some(VgAssetInfo {
                    content: e.content,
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

    /// Stop streaming `content_id` and free its pages.
    pub fn release_asset(&self, content_id: u128) {
        let content = content_words(content_id);
        let mut state = lock(&self.0.state);
        let Some(index) = state.assets.iter().position(|e| e.content == content) else {
            return;
        };
        let entry = state.assets.remove(index);
        state.reports.remove(&content);
        if let (Some(handle), Some(store)) = (entry.handle, state.store.as_mut()) {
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
        let State { store, assets, .. } = &mut *state;
        let store = store.as_mut().expect("store created above");
        for entry in assets
            .iter_mut()
            .filter(|e| e.handle.is_none() && !e.failed)
        {
            // Bounded a frame: a plant's hundreds of prototypes register over several.
            if store.registration_room() == 0 {
                break;
            }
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
        let State { store: Some(store), assets, .. } = &mut *state else {
            return;
        };
        let before = store.core().slot_limit();
        store.set_pool_limit(limit);
        if store.core().slot_limit() > before {
            for entry in assets.iter_mut().filter(|e| e.over_budget) {
                (entry.failed, entry.over_budget) = (false, false);
            }
        }
        store.set_uploads_per_frame(settings.page_uploads);
        store.set_device_polling(owns_device);
        store.after_submit();
        store.update();
        let most = settings.coarsest_tau_px.map_or(1.0, |px| px / settings.tau_px);
        let raise = store.core_mut().step_pressure(most);
        self.0.raise.store(raise.to_bits(), Ordering::Relaxed);
    }

    /// The card's memory as the system accounts it now (`None`: it cannot be
    /// read). A host reads it about once a second; it decides the pool's limit
    /// while the settings follow the card ([`VgRuntimeSettings::follows_card`]).
    /// Call it between frames: a pool past [`USUAL_MOST`] grows here.
    pub fn set_card_memory(&self, card: Option<CardMemory>) {
        let settings = self.settings();
        let mut state = lock(&self.0.state);
        let State { store: Some(store), sizing, .. } = &mut *state else {
            return;
        };
        let grow = sizing.step(Reading {
            card,
            pool: store.pool_bytes(),
            wanted: u64::from(store.core().wanted_pages()) * u64::from(helio_vg_format::PAGE_BYTES),
            most: settings.pool_most().min(store.pool_ceiling_bytes()),
            fixed: settings.page_budget_mb != 0,
        });
        if let Some(bytes) = grow {
            store.reserve_pool(bytes);
        }
    }

    /// Run `f` over the store, if it exists.
    pub fn with_store<R>(&self, f: impl FnOnce(&mut VgAssetStore) -> R) -> Option<R> {
        lock(&self.0.state).store.as_mut().map(f)
    }

    /// Whether the store exists.
    pub fn has_store(&self) -> bool {
        lock(&self.0.state).store.is_some()
    }

    /// `vg_asset_ready` rows for the scene derivation, and a version that
    /// changes whenever they may have (assets added/ready, settings).
    pub fn asset_ready_rows(&self, min_rows: usize) -> (Vec<VgAssetReadyRow>, u64) {
        let state = lock(&self.0.state);
        let host = self.0.host_version.load(Ordering::Relaxed);
        let Some(store) = state.store.as_ref() else {
            return (vec![VgAssetReadyRow::PADDING; min_rows.max(1)], host);
        };
        let contents: Vec<[u64; 2]> = state
            .assets
            .iter()
            .filter(|e| e.handle.is_some())
            .map(|e| e.content)
            .collect();
        (
            store.asset_ready_rows(&contents, min_rows),
            host.wrapping_mul(0x9e37_79b9)
                .wrapping_add(store.content_version()),
        )
    }
}

// ── Handle table ────────────────────────────────────────────────────────────
//
// `helio::RendererConfig` is `Copy`, so it carries a runtime as an opaque id
// (`RendererConfig::with_virtual_geometry`) that the graph builder resolves
// here. The table holds weak references: dropping the host's last
// [`VgRuntime`] ends the runtime.

use std::collections::HashMap;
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
        let state = lock(&self.0.state);
        let Some(store) = state.store.as_ref() else {
            return false;
        };
        state
            .assets
            .iter()
            .any(|e| e.handle.is_some_and(|h| store.is_ready(h)))
    }
}

impl VgRuntime {
    /// Ask for the Clade frame report to be counted (an editor tab or the MCP is looking at it); with no one
    /// asking, the cull counts nothing for it.
    pub fn set_foliage_cull_fell_back(&self, fell_back: bool) {
        self.0.foliage_cull_fell_back.store(fell_back, Ordering::Relaxed);
    }

    /// Whether the foliage run's cull tests everything although [`VgRuntimeSettings::foliage_cull`]
    /// asks for less (a bin, the queue or the overdraw valve would have changed the picture).
    pub fn foliage_cull_fell_back(&self) -> bool {
        self.0.foliage_cull_fell_back.load(Ordering::Relaxed)
    }

    pub fn set_report_requested(&self, requested: bool) {
        self.0.report_requested.store(requested, Ordering::Relaxed);
    }

    /// Counts the report for the next `lease` (an editor panel that repaints calls this every time it draws, so the
    /// counters stop on their own once it is hidden).
    pub fn request_report_for(&self, lease: std::time::Duration) {
        let until = report_clock_ms() + lease.as_millis() as u64;
        self.0.report_lease_until.fetch_max(until, Ordering::Relaxed);
    }

    pub fn report_requested(&self) -> bool {
        self.0.report_requested.load(Ordering::Relaxed) || report_clock_ms() < self.0.report_lease_until.load(Ordering::Relaxed)
    }

    /// A new report sample (the foliage run's cull, a few frames old).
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
