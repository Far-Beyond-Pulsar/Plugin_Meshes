//! CPU half of the asset store: asset slots, packed-array ranges, global page
//! ids, the residency-table shadow, the pages being loaded (SceneDB `Residency`)
//! and the scheduler. Everything the GPU half needs is returned as data
//! (ranges, table writes, uploads), so this is testable without a device.

use crate::feedback::Feedback;
use crate::feedback::CLASS_NEEDED;
use crate::pressure::{Demand, Pressure};
use crate::ranges::{Range, RangeAlloc};
use crate::scheduler::{Fetch, PageScheduler, PoolShrink, SchedulerConfig, SchedulerStats, Upload};
use crate::source::VgeoSource;
use helio_vg_format::*;
use pulsar_scenedb::{Prefetch, Residency};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// Residency-table value for a page that is not in the pool.
pub const PAGE_NOT_RESIDENT: u32 = 0xffff_ffff;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VgStreamError {
    /// The source returned an error or inconsistent data.
    Source(String),
    /// Structurally invalid asset.
    Invalid(String),
    /// Pinned root pages would not fit the page budget.
    Budget { needed_slots: u32, limit_slots: u32 },
}

impl std::fmt::Display for VgStreamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Source(s) => write!(f, "vg source error: {s}"),
            Self::Invalid(s) => write!(f, "invalid vg asset: {s}"),
            Self::Budget { needed_slots, limit_slots } => write!(
                f,
                "vg page budget exceeded: root pages need {needed_slots} slots, budget allows {limit_slots}"
            ),
        }
    }
}
impl std::error::Error for VgStreamError {}

#[derive(Clone, Debug)]
pub struct VgStreamConfig {
    /// Page pool budget in MiB (the pool grows lazily toward it).
    pub budget_mb: u32,
    /// Non-root pages uploaded per `update`.
    pub uploads_per_frame: u32,
    /// Root pages uploaded per `update` (eager, so larger than the above).
    pub root_uploads_per_frame: u32,
    /// Slots allocated up front.
    pub initial_slots: u32,
    /// The fewest slots added each time the pool grows (it grows by half).
    pub grow_chunk_slots: u32,
    /// Load page bytes on SceneDB loader threads (`Residency::prefetch`)
    /// instead of reading synchronously inside `update`.
    pub async_loads: bool,
    pub scheduler: SchedulerConfig,
}

impl Default for VgStreamConfig {
    fn default() -> Self {
        Self {
            budget_mb: 512,
            uploads_per_frame: 16,
            root_uploads_per_frame: 64,
            initial_slots: 64,
            grow_chunk_slots: 256,
            async_loads: true,
            scheduler: SchedulerConfig::default(),
        }
    }
}

/// CPU copy of one page, as cached by SceneDB's `Residency`.
pub struct PageBytes(pub Vec<u8>);

struct CacheEntry {
    residency: Residency<PageBytes>,
    prefetch: Option<Prefetch<PageBytes>>,
    /// Frame the scheduler last asked for it.
    asked: u64,
}

pub struct AssetEntry {
    pub content: [u64; 2],
    pub refs: u32,
    pub header: GpuAssetHeader,
    pub nodes: Range,
    pub group_refs: Range,
    pub pages: Range,
    pub root_pages: Vec<u32>,
    pub quant: GpuAssetQuant,
    pub ready: bool,
    pub source: Arc<dyn VgeoSource>,
}

#[derive(Debug, Clone)]
pub struct Registered {
    pub slot: u32,
    pub is_new: bool,
    pub nodes: Range,
    pub group_refs: Range,
    pub page_base: u32,
    pub quant: GpuAssetQuant,
    /// Hierarchy and group refs to upload (new assets only).
    pub data: Option<(Vec<GpuHierarchyNode>, Vec<GpuGroupRef>)>,
}

/// Work for the GPU half after a release.
#[derive(Debug, Default)]
pub struct Released {
    pub freed: bool,
    pub slot: u32,
    pub table_writes: Vec<(u32, u32)>,
}

/// Work for the GPU half after an update, in this order.
pub struct UpdateOps {
    /// The pool gave slots back: its pages move before anything is uploaded.
    pub shrink: Option<PoolShrink>,
    pub uploads: Vec<Upload<Arc<PageBytes>>>,
    /// `(global page, slot or PAGE_NOT_RESIDENT)`.
    pub table_writes: Vec<(u32, u32)>,
    /// `(asset slot, ready)` for assets whose readiness flipped.
    pub ready_changed: Vec<(u32, bool)>,
}

/// Updates with nothing to do before streaming counts as settled: longer than
/// a readback's way back, the eviction grace and the pressure's settle time.
pub const QUIET_UPDATES: u32 = 16;

pub struct StoreCore {
    pub cfg: VgStreamConfig,
    pub frame: u64,
    assets: Vec<Option<AssetEntry>>,
    free_slots: Vec<u32>,
    by_content: HashMap<[u64; 2], u32>,
    by_page_base: BTreeMap<u32, u32>,
    pub node_alloc: RangeAlloc,
    pub ref_alloc: RangeAlloc,
    pub page_alloc: RangeAlloc,
    table: Vec<u32>,
    sched: PageScheduler,
    caches: HashMap<u32, CacheEntry>,
    pub asset_slot_capacity: u32,
    table_version: u64,
    /// New assets registered since the last [`Self::update`] ([`Self::registration_room`]).
    registered: u32,
    /// Pages the last readback needed, root pages left out.
    needed: u32,
    /// Pages it asked for, loading ahead included, and those only something outside the view would have.
    asked: (u32, u32),
    /// The same readback's pages by error class, prefetches among them.
    demand: Demand,
    pressure: Pressure,
    /// Slots of the assets whose root pages are not all resident yet.
    unready: Vec<u32>,
    /// An asset was released since the last [`Self::update`].
    released: bool,
    /// Updates since one had something to do ([`Self::settling`]).
    quiet: u32,
}

fn validate_page(bytes: &[u8], local: u32) -> Result<(), String> {
    if bytes.len() < std::mem::size_of::<PageHeader>() || bytes.len() > PAGE_BYTES as usize {
        return Err(format!("page {local}: bad length {}", bytes.len()));
    }
    let h: PageHeader = bytemuck::pod_read_unaligned(&bytes[..std::mem::size_of::<PageHeader>()]);
    if h.magic != PAGE_MAGIC || h.page_id != local {
        return Err(format!("page {local}: bad page header"));
    }
    Ok(())
}

impl StoreCore {
    pub fn new(cfg: VgStreamConfig, slot_limit: u32) -> Self {
        let sched = PageScheduler::new(
            cfg.scheduler,
            cfg.initial_slots,
            cfg.grow_chunk_slots,
            slot_limit,
        );
        Self {
            cfg,
            frame: 0,
            assets: Vec::new(),
            free_slots: Vec::new(),
            by_content: HashMap::new(),
            by_page_base: BTreeMap::new(),
            node_alloc: RangeAlloc::new(256),
            ref_alloc: RangeAlloc::new(256),
            page_alloc: RangeAlloc::new(1024),
            table: vec![PAGE_NOT_RESIDENT; 1024],
            sched,
            caches: HashMap::new(),
            asset_slot_capacity: 16,
            table_version: 1,
            registered: 0,
            needed: 0,
            asked: (0, 0),
            demand: Demand::default(),
            pressure: Pressure::default(),
            unready: Vec::new(),
            released: false,
            quiet: 0,
        }
    }

    /// How many more new assets a host that spreads registration over frames registers before the
    /// next [`Self::update`]: as many as one update uploads root pages. Registering parses an
    /// asset's sections and writes them, and more assets than that gain nothing, as none draws
    /// before its root pages are up. [`Self::register`] itself does not enforce it.
    pub fn registration_room(&self) -> u32 {
        self.cfg
            .root_uploads_per_frame
            .max(1)
            .saturating_sub(self.registered)
    }

    pub fn asset(&self, slot: u32) -> Option<&AssetEntry> {
        self.assets.get(slot as usize).and_then(|a| a.as_ref())
    }
    pub fn assets(&self) -> impl Iterator<Item = (u32, &AssetEntry)> {
        self.assets
            .iter()
            .enumerate()
            .filter_map(|(i, a)| a.as_ref().map(|a| (i as u32, a)))
    }
    pub fn slot_of_content(&self, content: [u64; 2]) -> Option<u32> {
        self.by_content.get(&content).copied()
    }

    /// Rows of the `vg_asset_ready` buffer for the scene derivation, one per
    /// registered content of `contents`: sorted ascending by content id
    /// ([`VgAssetReadyRow::sort_key`]), padded with
    /// [`VgAssetReadyRow::PADDING`] to at least `min_rows` (and one) rows.
    /// Unregistered contents are skipped; an asset is flagged ready once its
    /// root pages are resident.
    pub fn asset_ready_rows(&self, contents: &[[u64; 2]], min_rows: usize) -> Vec<VgAssetReadyRow> {
        let mut rows: Vec<VgAssetReadyRow> = contents
            .iter()
            .filter_map(|&content| {
                let slot = self.slot_of_content(content)?;
                Some(VgAssetReadyRow {
                    content: VgAssetReadyRow::content_words(content),
                    asset_slot: slot,
                    flags: if self.is_ready(slot) {
                        VG_ASSET_READY_FLAG_READY
                    } else {
                        0
                    },
                    _pad: [0; 2],
                })
            })
            .collect();
        rows.sort_by_key(VgAssetReadyRow::sort_key);
        rows.dedup_by_key(|row| row.sort_key());
        rows.resize(rows.len().max(min_rows).max(1), VgAssetReadyRow::PADDING);
        rows
    }

    /// Pages of the asset in `slot` resident in the pool (root pages
    /// included): its share of the page pool is this times [`PAGE_BYTES`].
    pub fn resident_pages(&self, slot: u32) -> u32 {
        self.asset(slot).map_or(0, |a| {
            (a.pages.start..a.pages.start + a.pages.len)
                .filter(|&page| self.sched.is_resident(page))
                .count() as u32
        })
    }

    pub fn is_ready(&self, slot: u32) -> bool {
        self.asset(slot).is_some_and(|a| a.ready)
    }
    /// Whether any asset is ready.
    pub fn any_ready(&self) -> bool {
        self.by_content.len() > self.unready.len()
    }
    pub fn table(&self) -> &[u32] {
        &self.table
    }
    pub fn slot_of_page(&self, global: u32) -> Option<u32> {
        self.sched.slot_of(global)
    }
    /// Increments whenever any page residency changes (uploads, evictions,
    /// releases): caches of resolved pool slots are valid while it is unchanged.
    pub fn table_version(&self) -> u64 {
        self.table_version
    }

    /// Pool slot of asset-local page `local`, if resident.
    pub fn local_page_slot(&self, asset_slot: u32, local: u32) -> Option<u32> {
        let a = self.asset(asset_slot)?;
        self.sched.slot_of(a.pages.start + local)
    }

    /// Ask for asset-local pages, or keep them resident, at the smallest error
    /// the cut acts on: call it every frame while they are needed.
    pub fn request_local_pages(&mut self, asset_slot: u32, locals: &[u32]) {
        let frame = self.frame;
        let Some(base) = self.asset(asset_slot).map(|a| (a.pages.start, a.pages.len)) else {
            return;
        };
        for &l in locals {
            if l < base.1 {
                self.sched.hold(base.0 + l, frame);
            }
        }
    }

    /// The asset's source, content id and lattice (for proxy builds).
    pub fn asset_source(
        &self,
        asset_slot: u32,
    ) -> Option<(Arc<dyn VgeoSource>, [u64; 2], GpuAssetQuant)> {
        self.asset(asset_slot)
            .map(|a| (a.source.clone(), a.content, a.quant))
    }

    pub fn scheduler_stats(&self) -> SchedulerStats {
        self.sched.stats()
    }
    pub fn slot_capacity(&self) -> u32 {
        self.sched.slot_capacity()
    }
    pub fn slot_limit(&self) -> u32 {
        self.sched.slot_limit()
    }

    /// Pages the views' cuts need as of the last readback, in the pool or not, and every root page:
    /// the pool that would show the asked-for error everywhere.
    pub fn wanted_pages(&self) -> u32 {
        self.sched.pinned_roots() + self.needed
    }

    /// Pages the last readback asked for, loading ahead included, and the pages it left out because
    /// only something outside the view wants them (`VgCullConfig::ask_in_view`).
    pub fn asked_pages(&self) -> (u32, u32) {
        self.asked
    }

    /// One step of "Coarser When Memory Is Full" ([`crate::pressure`]), the error raised at most
    /// `most` times (1: off). Returns the factor on the asked-for error.
    pub fn step_pressure(&mut self, most: f32) -> f32 {
        let (roots, limit) = (self.sched.pinned_roots(), self.sched.slot_limit());
        let before = self.pressure.raise();
        self.pressure.step(&self.demand, roots, limit, most);
        // The views cull against the new error from the next frame on.
        if self.pressure.raise() != before {
            self.quiet = 0;
        }
        self.pressure.raise()
    }

    /// Whether pages are still on their way, or were within the last
    /// [`QUIET_UPDATES`]: a readback a few frames old can still ask for finer
    /// ones.
    pub fn settling(&self) -> bool {
        self.quiet < QUIET_UPDATES
    }

    /// Let the pool hold at most `slots` pages ([`PageScheduler::set_limit`]). Returns what to copy
    /// and the residency-table entries that changed.
    pub fn set_slot_limit(&mut self, slots: u32) -> (PoolShrink, Vec<(u32, u32)>) {
        let shrink = self.sched.set_limit(slots, self.frame + 1);
        let writes = self.follow(&shrink);
        (shrink, writes)
    }

    /// The residency-table entries a smaller pool changes, written to the shadow.
    fn follow(&mut self, shrink: &PoolShrink) -> Vec<(u32, u32)> {
        let evicted = shrink.evicted.iter().map(|&page| (page, PAGE_NOT_RESIDENT));
        let writes: Vec<(u32, u32)> = evicted
            .chain(shrink.moved.iter().map(|&(page, _, to)| (page, to)))
            .collect();
        for &(page, value) in &writes {
            self.table[page as usize] = value;
        }
        if !writes.is_empty() {
            self.table_version += 1;
        }
        writes
    }

    pub fn cached_pages(&self) -> usize {
        self.caches.len()
    }

    /// Register (or add a reference to) the asset with this source's content id.
    pub fn register(&mut self, source: Arc<dyn VgeoSource>) -> Result<Registered, VgStreamError> {
        let hdr = source.header();
        if hdr.magic != VGEO_MAGIC || hdr.version != FORMAT_VERSION {
            return Err(VgStreamError::Invalid("bad vgeo header".into()));
        }
        if let Some(&slot) = self.by_content.get(&hdr.content_id) {
            let a = self.assets[slot as usize].as_mut().expect("indexed asset");
            a.refs += 1;
            return Ok(Registered {
                slot,
                is_new: false,
                nodes: a.nodes,
                group_refs: a.group_refs,
                page_base: a.pages.start,
                quant: a.quant,
                data: None,
            });
        }
        let a = hdr.asset;
        let nodes = source.hierarchy().map_err(VgStreamError::Source)?;
        let refs = source.group_refs().map_err(VgStreamError::Source)?;
        if nodes.len() != a.node_count as usize || refs.len() != a.group_count as usize {
            return Err(VgStreamError::Invalid(
                "section lengths disagree with the header".into(),
            ));
        }
        if a.node_count == 0 || a.root_node >= a.node_count {
            return Err(VgStreamError::Invalid(
                "empty hierarchy or bad root node".into(),
            ));
        }
        if refs.iter().any(|r| r.page_id >= a.page_count) {
            return Err(VgStreamError::Invalid(
                "group ref names a page past page_count".into(),
            ));
        }
        let root_pages = source.root_pages();
        if root_pages.iter().any(|&p| p >= a.page_count)
            || root_pages.len() != a.root_page_count as usize
        {
            return Err(VgStreamError::Invalid(
                "root pages inconsistent with the header".into(),
            ));
        }
        let quant = source.quant();
        let page_deps = source.page_deps().map_err(VgStreamError::Source)?;
        if page_deps.len() != a.page_count as usize
            || page_deps.iter().flatten().any(|&d| d >= a.page_count)
        {
            return Err(VgStreamError::Invalid(
                "page dependency table inconsistent with the header".into(),
            ));
        }
        let needed = self.sched.pinned_roots() + root_pages.len() as u32;
        if needed > self.sched.slot_limit() {
            return Err(VgStreamError::Budget {
                needed_slots: needed,
                limit_slots: self.sched.slot_limit(),
            });
        }

        let node_r = self.node_alloc.alloc(a.node_count);
        let ref_r = self.ref_alloc.alloc(a.group_count);
        let page_r = self.page_alloc.alloc(a.page_count);
        if self.table.len() < self.page_alloc.capacity() as usize {
            self.table
                .resize(self.page_alloc.capacity() as usize, PAGE_NOT_RESIDENT);
        }
        let slot = self.free_slots.pop().unwrap_or_else(|| {
            self.assets.push(None);
            (self.assets.len() - 1) as u32
        });
        if self.assets.len() as u32 > self.asset_slot_capacity {
            self.asset_slot_capacity = (self.assets.len() as u32).next_power_of_two();
        }
        for (p, d) in page_deps.iter().enumerate() {
            self.sched.set_deps(
                page_r.start + p as u32,
                d.iter().map(|&x| page_r.start + x).collect(),
            );
        }
        for &p in &root_pages {
            self.sched.pin_root(page_r.start + p);
        }
        self.registered = self.registered.saturating_add(1);
        self.by_content.insert(hdr.content_id, slot);
        self.by_page_base.insert(page_r.start, slot);
        self.unready.push(slot);
        self.assets[slot as usize] = Some(AssetEntry {
            content: hdr.content_id,
            refs: 1,
            header: a,
            nodes: node_r,
            group_refs: ref_r,
            pages: page_r,
            root_pages,
            quant,
            ready: false,
            source,
        });
        Ok(Registered {
            slot,
            is_new: true,
            nodes: node_r,
            group_refs: ref_r,
            page_base: page_r.start,
            quant,
            data: Some((nodes, refs)),
        })
    }

    /// Drop one reference; frees everything at zero.
    pub fn release(&mut self, slot: u32) -> Released {
        let Some(a) = self.assets.get_mut(slot as usize).and_then(|a| a.as_mut()) else {
            return Released::default();
        };
        a.refs -= 1;
        if a.refs > 0 {
            return Released::default();
        }
        let a = self.assets[slot as usize].take().expect("asset");
        self.by_content.remove(&a.content);
        self.by_page_base.remove(&a.pages.start);
        let mut table_writes = Vec::new();
        for page in a.pages.start..a.pages.end() {
            self.caches.remove(&page);
            if self.sched.remove_page(page).is_some() {
                self.table[page as usize] = PAGE_NOT_RESIDENT;
                table_writes.push((page, PAGE_NOT_RESIDENT));
            }
        }
        self.node_alloc.free(a.nodes);
        self.ref_alloc.free(a.group_refs);
        self.page_alloc.free(a.pages);
        self.free_slots.push(slot);
        self.unready.retain(|&s| s != slot);
        self.released = true;
        self.table_version += 1;
        Released {
            freed: true,
            slot,
            table_writes,
        }
    }

    fn locate(&self, global: u32) -> Option<(u32, u32)> {
        let (&base, &slot) = self.by_page_base.range(..=global).next_back()?;
        let a = self.assets[slot as usize].as_ref()?;
        (global < a.pages.end()).then_some((slot, global - base))
    }

    /// Feed one decoded readback to the scheduler.
    pub fn ingest(&mut self, fb: &Feedback) {
        let frame = self.frame;
        self.needed = 0;
        self.asked = (fb.wanted.len() as u32, fb.left_out);
        self.demand = Demand::default();
        for &(page, class) in &fb.wanted {
            if self.locate(page).is_some() {
                let root = self.sched.want(page, class, frame);
                self.needed += u32::from(!root && class >= CLASS_NEEDED);
                self.demand[usize::from(class)] += u32::from(!root);
            }
        }
    }

    /// One scheduling step: choose uploads, keep the table shadow current,
    /// recompute readiness. Increments the frame counter.
    pub fn update(&mut self) -> UpdateOps {
        self.frame += 1;
        let registered = std::mem::take(&mut self.registered) > 0;
        let frame = self.frame;
        let shrink = std::mem::take(&mut self.released)
            .then(|| self.sched.give_back())
            .flatten();
        let mut table_writes = shrink.as_ref().map(|s| self.follow(s)).unwrap_or_default();
        let async_loads = self.cfg.async_loads;
        let (max_up, max_root) = (self.cfg.uploads_per_frame, self.cfg.root_uploads_per_frame);

        let Self {
            sched,
            caches,
            by_page_base,
            assets,
            ..
        } = self;
        let uploads = sched.plan(frame, max_up, max_root, |global| {
            let Some((&base, &slot)) = by_page_base.range(..=global).next_back() else {
                return Fetch::Failed;
            };
            let Some(a) = assets[slot as usize].as_ref() else {
                return Fetch::Failed;
            };
            let local = global - base;
            let entry = caches.entry(global).or_insert_with(|| {
                let src = a.source.clone();
                CacheEntry {
                    residency: Residency::lazy(
                        |p: &PageBytes| p.0.len(),
                        move || {
                            let bytes = src.read_page(local)?;
                            validate_page(&bytes, local)?;
                            Ok(PageBytes(bytes))
                        },
                    ),
                    prefetch: None,
                    asked: frame,
                }
            });
            entry.asked = frame;
            if !async_loads || entry.residency.is_resident() {
                return match entry.residency.get() {
                    Ok(b) => Fetch::Ready(b),
                    Err(e) => {
                        log::warn!("vg-stream: page {local} of asset slot {slot}: {e}");
                        Fetch::Failed
                    }
                };
            }
            let pf = entry
                .prefetch
                .get_or_insert_with(|| entry.residency.prefetch());
            if !pf.is_ready() {
                return Fetch::NotYet;
            }
            match entry.prefetch.take().expect("prefetch").wait() {
                Ok(b) => Fetch::Ready(b),
                Err(e) => {
                    log::warn!("vg-stream: page {local} of asset slot {slot}: {e}");
                    Fetch::Failed
                }
            }
        });

        for u in &uploads {
            if let Some(ev) = u.evicted {
                self.table[ev as usize] = PAGE_NOT_RESIDENT;
                table_writes.push((ev, PAGE_NOT_RESIDENT));
            }
        }
        for u in &uploads {
            self.table[u.page as usize] = u.slot;
            table_writes.push((u.page, u.slot));
            // The upload holds the bytes until they are written; a page the
            // pool drops later is read from its file again. No second copy of
            // a resident page stays in memory.
            self.caches.remove(&u.page);
        }
        // Nor do the bytes of a page that was read but is no longer next in line.
        let keep = self.cfg.scheduler.request_ttl_frames;
        self.caches.retain(|_, entry| frame - entry.asked <= keep);

        let mut ready_changed = Vec::new();
        let (assets, sched) = (&mut self.assets, &self.sched);
        self.unready.retain(|&slot| {
            let a = assets[slot as usize].as_mut().expect("registered asset");
            a.ready = a
                .root_pages
                .iter()
                .all(|&p| sched.is_resident(a.pages.start + p));
            if a.ready {
                ready_changed.push((slot, true));
            }
            !a.ready
        });
        if !table_writes.is_empty() {
            self.table_version += 1;
        }
        let busy = registered
            || shrink.is_some()
            || !table_writes.is_empty()
            || !ready_changed.is_empty()
            // A page being read from its file.
            || self
                .caches
                .values()
                .any(|entry| entry.asked == frame && entry.prefetch.is_some());
        self.quiet = if busy {
            0
        } else {
            self.quiet.saturating_add(1)
        };
        UpdateOps {
            shrink,
            uploads,
            table_writes,
            ready_changed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feedback::Feedback;
    use crate::source::testing::FakeSource;

    fn cfg(budget_slots: u32) -> VgStreamConfig {
        VgStreamConfig {
            async_loads: false,
            initial_slots: budget_slots,
            grow_chunk_slots: budget_slots,
            ..Default::default()
        }
    }

    #[test]
    fn streaming_settles_once_nothing_moves() {
        let mut c = StoreCore::new(cfg(8), 8);
        for _ in 0..QUIET_UPDATES {
            assert!(c.settling(), "a readback may still be on its way");
            c.update();
        }
        assert!(!c.settling());
        c.register(Arc::new(FakeSource::new(1, 6, 2))).unwrap();
        c.update();
        assert!(c.settling(), "the root pages went up");
        for _ in 0..QUIET_UPDATES {
            c.update();
        }
        assert!(!c.settling(), "resident pages ask for no frames");
    }

    #[test]
    fn root_pages_gate_readiness_and_are_pinned() {
        let mut c = StoreCore::new(cfg(8), 8);
        let src = Arc::new(FakeSource::new(1, 6, 2));
        let r = c.register(src.clone()).unwrap();
        assert!(r.is_new && !c.is_ready(r.slot));
        // Roots are slower than the per-frame cap: ready only when both land.
        c.cfg.root_uploads_per_frame = 1;
        let ops = c.update();
        assert_eq!(ops.uploads.len(), 1);
        assert!(!c.is_ready(r.slot));
        let ops = c.update();
        assert_eq!(ops.ready_changed, vec![(r.slot, true)]);
        assert!(c.is_ready(r.slot));
        for p in 0..2 {
            assert!(c.table()[(r.page_base + p) as usize] != PAGE_NOT_RESIDENT);
        }
        // Table entries point at the slots the uploads used; non-roots absent.
        assert_eq!(c.table()[(r.page_base + 3) as usize], PAGE_NOT_RESIDENT);
    }

    #[test]
    fn same_content_dedupes_and_release_frees() {
        let mut c = StoreCore::new(cfg(8), 8);
        let a = c.register(Arc::new(FakeSource::new(5, 4, 1))).unwrap();
        let b = c.register(Arc::new(FakeSource::new(5, 4, 1))).unwrap();
        assert_eq!((a.slot, b.is_new), (b.slot, false));
        c.update();
        assert!(c.release(a.slot).table_writes.is_empty()); // still referenced
        let rel = c.release(a.slot);
        assert!(rel.freed && rel.table_writes.len() == 1);
        assert_eq!(c.scheduler_stats().resident_pages, 0);
        // Slot ids and ranges are reused.
        let d = c.register(Arc::new(FakeSource::new(6, 4, 1))).unwrap();
        assert_eq!((d.slot, d.page_base), (a.slot, a.page_base));
    }

    #[test]
    fn requests_stream_pages_and_eviction_spares_roots() {
        // 3 slots: asset has 1 root + 8 other pages; budget is tiny.
        let mut c = StoreCore::new(cfg(3), 3);
        let r = c.register(Arc::new(FakeSource::new(9, 9, 1))).unwrap();
        c.update();
        assert!(c.is_ready(r.slot));
        let root = r.page_base;
        for round in 0..30u32 {
            let want = r.page_base + 1 + (round % 8);
            c.ingest(&Feedback {
                wanted: vec![(want, 1)],
                ..Default::default()
            });
            let ops = c.update();
            for _ in 0..6 {
                c.update();
            }
            assert!(
                c.table()[root as usize] != PAGE_NOT_RESIDENT,
                "root evicted"
            );
            assert!(c.scheduler_stats().resident_pages <= 3);
            for u in &ops.uploads {
                assert_eq!(c.table()[u.page as usize], u.slot);
            }
        }
        assert!(c.scheduler_stats().evictions > 0);
    }

    #[test]
    fn the_error_rises_until_what_is_wanted_fits_the_pool() {
        let mut c = StoreCore::new(cfg(8), 8);
        let r = c.register(Arc::new(FakeSource::new(9, 40, 1))).unwrap();
        // 30 pages at 1.5 times the threshold, 4 at 6 times it.
        let mut raise = 1.0;
        for _ in 0..100 {
            let wanted = (1..35).map(|p| (r.page_base + p, if p < 31 { 1.5 } else { 6.0 } / raise));
            c.ingest(&Feedback {
                wanted: wanted
                    .filter(|&(_, ratio)| ratio > 1.0)
                    .map(|(p, ratio)| (p, crate::feedback::error_class(ratio)))
                    .collect(),
                ..Default::default()
            });
            c.update();
            raise = c.step_pressure(16.0);
        }
        assert!(raise > 1.5 && raise < 6.0, "{raise}");
        assert_eq!(c.wanted_pages(), 5, "the root and the four worst");
        for _ in 0..200 {
            c.update();
            raise = c.step_pressure(1.0);
        }
        assert_eq!(raise, 1.0, "off");
    }

    #[test]
    fn a_smaller_limit_keeps_the_table_true_and_counts_what_is_wanted() {
        let mut c = StoreCore::new(cfg(8), 8);
        let r = c.register(Arc::new(FakeSource::new(9, 8, 1))).unwrap();
        c.update();
        c.ingest(&Feedback {
            wanted: (1..8).map(|p| (r.page_base + p, u8::from(p < 6))).collect(),
            ..Default::default()
        });
        c.update();
        assert_eq!(c.scheduler_stats().resident_pages, 8);
        assert_eq!(
            c.wanted_pages(),
            6,
            "the root and five; two are only loaded ahead"
        );
        let version = c.table_version();
        let (shrink, writes) = c.set_slot_limit(3);
        assert_eq!(shrink.evicted.len(), 5);
        assert_eq!(writes.len(), 5 + shrink.moved.len());
        assert_ne!(c.table_version(), version);
        for page in 0..8 {
            let global = r.page_base + page;
            let slot = c.slot_of_page(global).unwrap_or(PAGE_NOT_RESIDENT);
            assert_eq!(c.table()[global as usize], slot);
            assert!(slot == PAGE_NOT_RESIDENT || slot < 3);
        }
        assert_eq!(c.set_slot_limit(8).1, vec![]);
    }

    #[test]
    fn feedback_for_foreign_pages_is_ignored_and_bad_pages_fail() {
        let mut c = StoreCore::new(cfg(4), 4);
        let mut bad = FakeSource::new(2, 4, 1);
        bad.fail_page = Some(2);
        let r = c.register(Arc::new(bad)).unwrap();
        c.update();
        c.ingest(&Feedback {
            wanted: vec![(r.page_base + 2, 1), (900, 1), (901, 1)],
            ..Default::default()
        });
        let ops = c.update();
        assert!(ops.uploads.is_empty());
        assert_eq!(c.scheduler_stats().failures, 1);
    }

    #[test]
    fn root_budget_is_enforced_at_registration() {
        let mut c = StoreCore::new(cfg(2), 2);
        assert!(matches!(
            c.register(Arc::new(FakeSource::new(3, 8, 3))),
            Err(VgStreamError::Budget { .. })
        ));
    }

    #[test]
    fn async_loads_converge() {
        let mut c = StoreCore::new(
            VgStreamConfig {
                async_loads: true,
                ..cfg(4)
            },
            4,
        );
        let r = c.register(Arc::new(FakeSource::new(11, 4, 2))).unwrap();
        for _ in 0..2000 {
            c.update();
            if c.is_ready(r.slot) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        panic!("async root loads never completed");
    }
}
