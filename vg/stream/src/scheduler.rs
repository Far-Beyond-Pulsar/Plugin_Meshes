//! Page upload scheduler. A page is worth the error that shows on screen while
//! it is absent ([`crate::feedback::error_class`]), whether it is waiting or in
//! the pool: the largest error is served first, parents before children, and a
//! full pool gives up the page with the smallest. A page in use gives way only
//! to an error clearly larger ([`SchedulerConfig::replace_margin`]), so no two
//! pages take turns. Root pages are never evicted. Pure CPU (no wgpu): the
//! store applies the plan it returns.

use crate::feedback::CLASS_NEEDED;
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashSet};

/// Outcome of asking the CPU tier for a page's bytes.
pub enum Fetch<T> {
    Ready(T),
    /// A load was started (or is running); ask again later.
    NotYet,
    Failed,
}

#[derive(Clone, Copy, Debug)]
pub struct SchedulerConfig {
    /// A resident page counts as in use for this many frames after the GPU last
    /// wanted it (readback feedback lags the GPU by a few frames).
    pub eviction_grace_frames: u64,
    /// A request not renewed for this many frames is dropped. Every readback
    /// holds the whole demand, so a page missing from the last ones is no
    /// longer wanted: an old request must not outrank the present view.
    pub request_ttl_frames: u64,
    /// Error classes (half octaves) by which a request must exceed a page in
    /// use to take its place.
    pub replace_margin: u8,
    /// A failed page is not retried for this many frames.
    pub retry_after_frames: u64,
    /// How many candidates are inspected per plan (bounds fetch/prefetch work).
    pub lookahead: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            eviction_grace_frames: 4,
            request_ttl_frames: 8,
            replace_margin: 2,
            retry_after_frames: 240,
            lookahead: 64,
        }
    }
}

#[derive(Debug, Default, Clone)]
struct PageState {
    slot: Option<u32>,
    root: bool,
    /// Error class and frame of the last readback that wanted this page.
    seen: Option<(u8, u64)>,
    /// Last frame the host itself held this page ([`PageScheduler::hold`]).
    held: Option<u64>,
    /// Frame it entered the pool.
    loaded: u64,
    failed_until: u64,
    /// Pages that must be resident whenever this one is (parents of its clusters).
    deps: Vec<u32>,
    /// Resident pages that list this page as a dependency.
    dependents: u32,
}

impl PageState {
    /// The error class this page is wanted at, by a view or the host, within
    /// the last `window` frames.
    fn wanted(&self, frame: u64, window: u64) -> Option<u8> {
        let fresh = |f: u64| frame.saturating_sub(f) <= window;
        let seen = self.seen.filter(|&(_, f)| fresh(f)).map(|(class, _)| class);
        let held = self.held.filter(|&f| fresh(f)).map(|_| CLASS_NEEDED);
        seen.max(held)
    }
    fn last_wanted(&self) -> u64 {
        self.seen.map_or(0, |(_, f)| f).max(self.held.unwrap_or(0))
    }
}

/// Resident pages nothing depends on, least worth keeping first:
/// `(0 unused, else class + 1; last wanted; page)`.
type Victims = BinaryHeap<Reverse<(u8, u64, u32)>>;

/// What a smaller pool gives up ([`PageScheduler::set_limit`], [`PageScheduler::give_back`]).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PoolShrink {
    /// Slots the pool has now.
    pub capacity: u32,
    /// Pages that left the pool.
    pub evicted: Vec<u32>,
    /// Pages that stay but lived past the new end: `(page, from slot, to slot)`.
    pub moved: Vec<(u32, u32, u32)>,
}

/// One page to copy into a pool slot.
#[derive(Debug)]
pub struct Upload<T> {
    pub page: u32,
    pub slot: u32,
    /// Page that lost this slot; its residency-table entry must be cleared.
    pub evicted: Option<u32>,
    pub payload: T,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerStats {
    pub resident_pages: u32,
    pub root_pages_resident: u32,
    pub slot_capacity: u32,
    pub slot_limit: u32,
    pub uploads: u64,
    pub evictions: u64,
    pub failures: u64,
    /// Pages the cut needs that are not in the pool.
    pub waiting_pages: u32,
    /// The largest error class among them; `None` when none waits.
    pub waiting_class: Option<u8>,
}

/// A frame in which no page is wanted or missing costs nothing here: the
/// per-frame work follows the requests, never the pages there are.
pub struct PageScheduler {
    cfg: SchedulerConfig,
    limit: u32,
    capacity: u32,
    /// Slots an empty pool has.
    initial: u32,
    grow_chunk: u32,
    free: Vec<u32>,
    /// By global page id (ids are dense: `StoreCore` allocates them).
    pages: Vec<PageState>,
    /// The page in each slot.
    slots: Vec<Option<u32>>,
    /// Absent pages that were asked for.
    waiting: HashSet<u32>,
    roots_pending: BTreeSet<u32>,
    resident: u32,
    roots_resident: u32,
    uploads: u64,
    evictions: u64,
    failures: u64,
    waiting_pages: u32,
    waiting_class: Option<u8>,
}

impl PageScheduler {
    pub fn new(cfg: SchedulerConfig, initial_slots: u32, grow_chunk: u32, slot_limit: u32) -> Self {
        let capacity = initial_slots.min(slot_limit);
        Self {
            cfg,
            limit: slot_limit,
            capacity,
            initial: capacity,
            grow_chunk: grow_chunk.max(1),
            free: (0..capacity).rev().collect(),
            pages: Vec::new(),
            slots: vec![None; capacity as usize],
            waiting: HashSet::new(),
            roots_pending: BTreeSet::new(),
            resident: 0,
            roots_resident: 0,
            uploads: 0,
            evictions: 0,
            failures: 0,
            waiting_pages: 0,
            waiting_class: None,
        }
    }

    pub fn slot_capacity(&self) -> u32 {
        self.capacity
    }
    pub fn slot_limit(&self) -> u32 {
        self.limit
    }
    fn state(&self, page: u32) -> Option<&PageState> {
        self.pages.get(page as usize)
    }
    fn state_mut(&mut self, page: u32) -> &mut PageState {
        let index = page as usize;
        if index >= self.pages.len() {
            self.pages.resize_with(index + 1, PageState::default);
        }
        &mut self.pages[index]
    }
    pub fn slot_of(&self, page: u32) -> Option<u32> {
        self.state(page).and_then(|p| p.slot)
    }
    pub fn is_resident(&self, page: u32) -> bool {
        self.slot_of(page).is_some()
    }
    pub fn is_root(&self, page: u32) -> bool {
        self.state(page).is_some_and(|p| p.root)
    }
    pub fn stats(&self) -> SchedulerStats {
        SchedulerStats {
            resident_pages: self.resident,
            root_pages_resident: self.roots_resident,
            slot_capacity: self.capacity,
            slot_limit: self.limit,
            uploads: self.uploads,
            evictions: self.evictions,
            failures: self.failures,
            waiting_pages: self.waiting_pages,
            waiting_class: self.waiting_class,
        }
    }

    /// Number of root pages pinned (resident or not).
    pub fn pinned_roots(&self) -> u32 {
        self.roots_resident + self.roots_pending.len() as u32
    }

    /// Pin a page as a root: loaded with priority, never evicted.
    pub fn pin_root(&mut self, page: u32) {
        let st = self.state_mut(page);
        if st.root {
            return;
        }
        st.root = true;
        let resident = st.slot.is_some();
        self.waiting.remove(&page);
        if resident {
            self.roots_resident += 1;
        } else {
            self.roots_pending.insert(page);
        }
    }

    /// A view wants `page`, and shows an error of `class` without it. For a page
    /// in the pool this is what keeps it there; an absent one is requested.
    /// Returns whether it is a root page.
    pub fn want(&mut self, page: u32, class: u8, frame: u64) -> bool {
        let st = self.state_mut(page);
        let class = match st.seen {
            Some((c, f)) if f == frame => c.max(class),
            _ => class,
        };
        st.seen = Some((class, frame));
        let root = st.root;
        if st.slot.is_none() && !root {
            self.waiting.insert(page);
        }
        root
    }

    /// The host needs `page` whatever the views say (a coarser copy is made
    /// from it): as [`Self::want`] at the smallest error the cut acts on.
    pub fn hold(&mut self, page: u32, frame: u64) {
        let st = self.state_mut(page);
        st.held = Some(frame);
        if st.slot.is_none() && !st.root {
            self.waiting.insert(page);
        }
    }

    /// Forget a page (asset released). Returns its slot if it was resident.
    pub fn remove_page(&mut self, page: u32) -> Option<u32> {
        let st = std::mem::take(self.pages.get_mut(page as usize)?);
        self.roots_pending.remove(&page);
        self.waiting.remove(&page);
        let slot = st.slot?;
        self.release_deps(&st.deps);
        if st.root {
            self.roots_resident -= 1;
        }
        self.slots[slot as usize] = None;
        self.resident -= 1;
        self.free.push(slot);
        Some(slot)
    }

    /// The pages a full pool could give up. Built at most once a plan, only
    /// when the pool is full and something waits.
    fn victims(&self, frame: u64) -> Victims {
        self.slots
            .iter()
            .flatten()
            .filter_map(|&page| self.victim(page, frame))
            .collect()
    }

    /// `page` as a victim, unless it is a root, has dependents or was loaded
    /// in this plan.
    fn victim(&self, page: u32, frame: u64) -> Option<Reverse<(u8, u64, u32)>> {
        let st = self.state(page)?;
        if st.slot.is_none() || st.root || st.dependents > 0 || st.loaded == frame {
            return None;
        }
        let rank = st
            .wanted(frame, self.cfg.eviction_grace_frames)
            .map_or(0, |class| class + 1);
        Some(Reverse((rank, st.last_wanted(), page)))
    }

    /// Whether a request of `class` (`None`: a root) may take the place of a
    /// victim of `rank`: an unused page always gives way, a prefetched one to
    /// anything the cut needs, one the cut draws only to a clearly larger error.
    fn may_replace(&self, class: Option<u8>, rank: u8) -> bool {
        let Some(class) = class else { return true };
        match rank {
            0 => true,
            1 => class >= CLASS_NEEDED,
            _ => class > rank - 1 && class - (rank - 1) >= self.cfg.replace_margin,
        }
    }

    /// Whether [`Self::acquire_slot`] could succeed, so that nothing is read
    /// from disk for a page that has nowhere to go.
    fn has_room(&self, frame: u64, class: Option<u8>, victims: &mut Option<Victims>) -> bool {
        if !self.free.is_empty() || self.capacity < self.limit {
            return true;
        }
        victims
            .get_or_insert_with(|| self.victims(frame))
            .peek()
            .is_some_and(|&Reverse((rank, ..))| self.may_replace(class, rank))
    }

    /// A slot for a page of `class` (`None`: a root) that needs `deps` to stay.
    fn acquire_slot(
        &mut self,
        frame: u64,
        class: Option<u8>,
        deps: &[u32],
        victims: &mut Option<Victims>,
    ) -> Option<(u32, Option<u32>)> {
        if self.free.is_empty() && self.capacity < self.limit {
            // In proportion, so that filling a large pool copies it few times.
            let more = self.grow_chunk.max(self.capacity / 2);
            let new_cap = (self.capacity + more).min(self.limit);
            self.free.extend((self.capacity..new_cap).rev());
            self.slots.resize(new_cap as usize, None);
            self.capacity = new_cap;
        }
        if let Some(s) = self.free.pop() {
            return Some((s, None));
        }
        let mut heap = victims.take().unwrap_or_else(|| self.victims(frame));
        let mut spared = Vec::new();
        let page = loop {
            let Some(Reverse((rank, last, page))) = heap.pop() else {
                break None;
            };
            // A page that gained a dependent since the heap was built stays.
            if self.state(page).is_none_or(|s| s.dependents > 0) {
                continue;
            }
            if !self.may_replace(class, rank) {
                spared.push(Reverse((rank, last, page)));
                break None;
            }
            if deps.contains(&page) {
                spared.push(Reverse((rank, last, page)));
                continue;
            }
            break Some(page);
        };
        heap.extend(spared);
        let taken = page.map(|page| (self.evict(page, frame, &mut heap), Some(page)));
        *victims = Some(heap);
        taken
    }

    /// Take a victim out of the pool; its parents may now leave too. Returns its slot.
    fn evict(&mut self, page: u32, frame: u64, victims: &mut Victims) -> u32 {
        let st = self.state_mut(page);
        let slot = st.slot.take().expect("victim slot");
        let parents = st.deps.clone();
        self.release_deps(&parents);
        victims.extend(parents.iter().filter_map(|&d| self.victim(d, frame)));
        self.slots[slot as usize] = None;
        self.resident -= 1;
        self.evictions += 1;
        slot
    }

    /// Let the pool hold at most `limit` pages from the plan of `frame` on, and
    /// no fewer than its root pages. A pool that has more slots gives up
    /// the pages it is asked for least and closes the gaps: slots past the
    /// limit are empty when this returns, the caller copies `moved` and clears
    /// the table entries of `evicted`.
    pub fn set_limit(&mut self, limit: u32, frame: u64) -> PoolShrink {
        let limit = limit.max(self.pinned_roots()).max(1);
        self.limit = limit;
        let mut out = PoolShrink {
            capacity: self.capacity,
            ..PoolShrink::default()
        };
        if self.capacity <= limit {
            return out;
        }
        let mut victims = self.victims(frame);
        while self.resident > limit {
            let Some(Reverse((.., page))) = victims.pop() else {
                break;
            };
            self.evict(page, frame, &mut victims);
            out.evicted.push(page);
        }
        debug_assert!(
            self.resident <= limit,
            "only roots and their dependents are kept"
        );
        self.close_gaps(limit, &mut out);
        out
    }

    /// Give back the slots released pages left empty, once the resident pages
    /// (and room to grow by a chunk) take less than half the pool. The limit
    /// stays: a pool that is asked for more grows again.
    pub fn give_back(&mut self) -> Option<PoolShrink> {
        let capacity = (self.resident + self.grow_chunk).max(self.initial);
        if capacity > self.capacity / 2 {
            return None;
        }
        let mut out = PoolShrink::default();
        self.close_gaps(capacity, &mut out);
        Some(out)
    }

    /// End the pool at `capacity` slots, at least as many as pages are
    /// resident: pages past the end move into free slots below it.
    fn close_gaps(&mut self, capacity: u32, out: &mut PoolShrink) {
        let mut free: Vec<u32> = (0..capacity)
            .rev()
            .filter(|&slot| self.slots[slot as usize].is_none())
            .collect();
        for from in capacity..self.capacity {
            let Some(page) = self.slots[from as usize].take() else {
                continue;
            };
            let to = free.pop().expect("a slot for every resident page");
            self.slots[to as usize] = Some(page);
            self.state_mut(page).slot = Some(to);
            out.moved.push((page, from, to));
        }
        self.slots.truncate(capacity as usize);
        self.free = free;
        self.capacity = capacity;
        out.capacity = capacity;
    }

    fn release_deps(&mut self, deps: &[u32]) {
        for d in deps {
            if let Some(s) = self.pages.get_mut(*d as usize) {
                s.dependents = s.dependents.saturating_sub(1);
            }
        }
    }

    /// Declare the pages that must be resident whenever `page` is. A page is
    /// only ever uploaded after its dependencies, and a page with resident
    /// dependents is never evicted (the "upward closed" invariant the cull's
    /// cut rule relies on). Call before the page can become resident.
    pub fn set_deps(&mut self, page: u32, deps: Vec<u32>) {
        self.state_mut(page).deps = deps;
    }

    /// Non-resident pages that must be uploaded, in order, to make `page`
    /// resident (dependencies first, `page` last). `None` if any is parked.
    fn chain(&self, page: u32, frame: u64) -> Option<Vec<u32>> {
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        fn visit(
            s: &PageScheduler,
            p: u32,
            frame: u64,
            seen: &mut std::collections::HashSet<u32>,
            out: &mut Vec<u32>,
        ) -> bool {
            if !seen.insert(p) || s.is_resident(p) {
                return true;
            }
            let Some(st) = s.state(p) else {
                out.push(p);
                return true;
            };
            if st.failed_until > frame {
                return false;
            }
            for &d in &st.deps {
                if !visit(s, d, frame, seen, out) {
                    return false;
                }
            }
            out.push(p);
            true
        }
        visit(self, page, frame, &mut seen, &mut out).then_some(out)
    }

    fn install(&mut self, page: u32, slot: u32, frame: u64) {
        let deps = self.state_mut(page).deps.clone();
        for d in deps {
            self.state_mut(d).dependents += 1;
        }
        self.slots[slot as usize] = Some(page);
        self.waiting.remove(&page);
        let st = self.state_mut(page);
        st.slot = Some(slot);
        st.loaded = frame;
        let root = st.root;
        self.resident += 1;
        self.uploads += 1;
        if root {
            self.roots_pending.remove(&page);
            self.roots_resident += 1;
        }
    }

    /// Choose what to upload this frame. `fetch` supplies the CPU bytes (and
    /// may start background loads). Root pages use `max_root_uploads`, other
    /// pages `max_uploads`. Chosen pages are resident in the scheduler's view
    /// when this returns; the caller must perform the uploads.
    pub fn plan<T>(
        &mut self,
        frame: u64,
        max_uploads: u32,
        max_root_uploads: u32,
        mut fetch: impl FnMut(u32) -> Fetch<T>,
    ) -> Vec<Upload<T>> {
        let mut out: Vec<Upload<T>> = Vec::new();
        let mut victims: Option<Victims> = None;

        // Roots first.
        let roots: Vec<u32> = self
            .roots_pending
            .iter()
            .copied()
            .take(self.cfg.lookahead)
            .collect();
        let mut root_n = 0;
        for page in roots {
            if root_n >= max_root_uploads {
                break;
            }
            if self.state(page).is_some_and(|s| s.failed_until > frame) {
                continue;
            }
            match fetch(page) {
                Fetch::Ready(payload) => {
                    let Some((slot, evicted)) = self.acquire_slot(frame, None, &[], &mut victims)
                    else {
                        log::warn!(
                            "vg-stream: no slot for root page {page}; pool is full of root pages"
                        );
                        break;
                    };
                    self.install(page, slot, frame);
                    out.push(Upload {
                        page,
                        slot,
                        evicted,
                        payload,
                    });
                    root_n += 1;
                }
                Fetch::NotYet => {}
                Fetch::Failed => self.fail(page, frame),
            }
        }

        // Requested pages, largest error on screen first.
        let ttl = self.cfg.request_ttl_frames;
        let mut cands: Vec<(Reverse<u8>, u32)> = Vec::with_capacity(self.waiting.len());
        let pages = &self.pages;
        self.waiting.retain(|&page| {
            let st = &pages[page as usize];
            let Some(class) = st.wanted(frame, ttl) else {
                return false;
            };
            if st.failed_until <= frame {
                cands.push((Reverse(class), page));
            }
            true
        });
        // Twice what may go up: what is read from disk now is uploaded next.
        let lookahead = self.cfg.lookahead.max(max_uploads as usize * 2);
        let front = lookahead.min(cands.len());
        if front < cands.len() {
            cands.select_nth_unstable(front);
        }
        cands[..front].sort_unstable();
        let first = out.len();
        'cands: for &(Reverse(class), page) in &cands[..front] {
            let Some(chain) = self.chain(page, frame) else {
                continue;
            };
            // Dependencies first: every prefix of the chain is itself upward
            // closed, so stopping part way keeps the invariant.
            for p in chain {
                if (out.len() - first) as u32 >= max_uploads
                    || !self.has_room(frame, Some(class), &mut victims)
                {
                    break 'cands;
                }
                match fetch(p) {
                    Fetch::Ready(payload) => {
                        let st = self.state_mut(p);
                        // A parent is worth what waits below it.
                        if st.wanted(frame, 0).is_none_or(|c| c < class) {
                            st.seen = Some((class, frame));
                        }
                        let deps = st.deps.clone();
                        let Some((slot, evicted)) =
                            self.acquire_slot(frame, Some(class), &deps, &mut victims)
                        else {
                            break 'cands;
                        };
                        self.install(p, slot, frame);
                        out.push(Upload {
                            page: p,
                            slot,
                            evicted,
                            payload,
                        });
                    }
                    Fetch::NotYet => continue 'cands,
                    Fetch::Failed => {
                        self.fail(p, frame);
                        continue 'cands;
                    }
                }
            }
        }
        let still = || {
            cands
                .iter()
                .filter(|&&(Reverse(class), page)| class >= CLASS_NEEDED && !self.is_resident(page))
        };
        let (waiting_pages, waiting_class) = (
            still().count() as u32,
            still().map(|&(Reverse(class), _)| class).max(),
        );
        self.waiting_pages = waiting_pages;
        self.waiting_class = waiting_class;
        out
    }

    fn fail(&mut self, page: u32, frame: u64) {
        self.failures += 1;
        let retry = frame + self.cfg.retry_after_frames;
        let st = self.state_mut(page);
        st.failed_until = retry;
        st.seen = None;
        st.held = None;
        self.waiting.remove(&page);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn sched(slots: u32) -> PageScheduler {
        PageScheduler::new(
            SchedulerConfig {
                eviction_grace_frames: 2,
                ..Default::default()
            },
            slots,
            2,
            slots,
        )
    }
    fn ready(_: u32) -> Fetch<()> {
        Fetch::Ready(())
    }

    #[test]
    fn roots_load_first_and_are_never_evicted() {
        let mut s = sched(3);
        s.pin_root(0);
        s.pin_root(1);
        let up = s.plan(1, 4, 4, ready);
        assert_eq!(up.len(), 2);
        assert!(s.is_resident(0) && s.is_resident(1));
        for f in 2..40 {
            for p in 10..20 {
                s.want(p, 1, f);
            }
            s.plan(f, 8, 8, ready);
            assert!(
                s.is_resident(0) && s.is_resident(1),
                "root evicted at frame {f}"
            );
        }
        assert_eq!(s.stats().resident_pages, 3);
    }

    #[test]
    fn the_largest_error_loads_first_within_the_budget() {
        let mut s = sched(8);
        s.want(5, 1, 10);
        s.want(6, 7, 9);
        s.want(7, 3, 11);
        let pages = |up: Vec<Upload<()>>| up.iter().map(|u| u.page).collect::<Vec<_>>();
        assert_eq!(pages(s.plan(12, 2, 2, ready)), vec![6, 7]);
        assert_eq!(
            (s.stats().waiting_pages, s.stats().waiting_class),
            (1, Some(1))
        );
        assert_eq!(pages(s.plan(13, 2, 2, ready)), vec![5]);
        assert_eq!(
            (s.stats().waiting_pages, s.stats().waiting_class),
            (0, None)
        );
    }

    /// A pool made smaller keeps its roots and what is wanted most, every page it keeps with its
    /// parents, in slots under the new end; one made larger again fills up.
    #[test]
    fn a_smaller_pool_keeps_the_largest_errors_and_leaves_no_slot_past_its_end() {
        let mut s = PageScheduler::new(SchedulerConfig::default(), 16, 4, 16);
        s.pin_root(0);
        for page in 1..16 {
            // Pages 1..8 each need the page before them, as levels of one mesh do.
            s.set_deps(page, if page < 8 { vec![page - 1] } else { vec![] });
        }
        for page in 1..16 {
            s.want(page, if page < 8 { 9 } else { 2 }, 1);
        }
        assert_eq!(s.plan(1, 32, 32, ready).len(), 16);
        let before: HashMap<u32, u32> = (0..16).map(|p| (p, s.slot_of(p).unwrap())).collect();
        let shrink = s.set_limit(9, 2);
        assert_eq!(shrink.evicted.len(), 7);
        assert!(
            shrink.evicted.iter().all(|&p| p >= 8),
            "{:?}",
            shrink.evicted
        );
        assert_eq!((s.stats().resident_pages, s.slot_capacity()), (9, 9));
        let mut used = HashSet::new();
        for page in 0..16 {
            let Some(slot) = s.slot_of(page) else {
                continue;
            };
            assert!(slot < 9 && used.insert(slot), "page {page} in slot {slot}");
            match shrink.moved.iter().find(|m| m.0 == page) {
                Some(&(_, from, to)) => assert_eq!((from, to), (before[&page], slot)),
                None => assert_eq!(slot, before[&page]),
            }
        }
        assert!((0..8).all(|p| s.is_resident(p)));
        let larger = s.set_limit(12, 3);
        assert_eq!(
            (larger.capacity, larger.evicted.len(), larger.moved.len()),
            (9, 0, 0)
        );
        for page in 1..16 {
            s.want(page, if page < 8 { 9 } else { 2 }, 3);
        }
        s.plan(3, 32, 32, ready);
        assert_eq!(s.stats().resident_pages, 12);
        // Never under the roots.
        s.set_limit(0, 4);
        assert_eq!((s.slot_limit(), s.is_resident(0)), (1, true));
    }

    #[test]
    fn more_uploads_a_frame_load_more_pages() {
        let loaded = |uploads| {
            let mut s = PageScheduler::new(SchedulerConfig::default(), 512, 4, 512);
            for page in 0..300 {
                s.want(page, 3, 1);
            }
            s.plan(1, uploads, 0, ready).len()
        };
        assert_eq!((loaded(1), loaded(16), loaded(256)), (1, 16, 256));
    }

    #[test]
    fn an_unused_page_leaves_before_one_in_use() {
        let mut s = sched(2);
        s.want(1, 1, 1);
        s.want(2, 1, 1);
        assert_eq!(s.plan(1, 8, 8, ready).len(), 2);
        s.want(2, 1, 5);
        s.want(3, 1, 5);
        let up = s.plan(5, 8, 8, ready);
        assert_eq!(up.len(), 1);
        assert_eq!(up[0].evicted, Some(1));
        // Both in use and no worse than what is asked: the request waits.
        s.want(4, 1, 6);
        assert!(s
            .plan(6, 8, 8, |_| -> Fetch<()> {
                panic!("read a page with no place to go")
            })
            .is_empty());
        s.want(4, 1, 20);
        assert_eq!(s.plan(20, 8, 8, ready).len(), 1);
    }

    #[test]
    fn a_page_in_use_gives_way_only_to_a_clearly_larger_error() {
        let mut s = sched(2);
        s.want(1, 5, 1);
        s.want(2, 8, 1);
        s.plan(1, 8, 8, ready);
        for (class, evicted) in [(5, None), (6, None), (7, Some(1))] {
            s.want(1, 5, 2);
            s.want(2, 8, 2);
            s.want(3, class, 2);
            let up = s.plan(2, 8, 8, ready);
            assert_eq!(up.first().and_then(|u| u.evicted), evicted, "class {class}");
            s.state_mut(3).seen = None;
        }
        // A prefetched page gives way to anything needed, never to a prefetch.
        let mut s = sched(1);
        s.want(1, 0, 1);
        s.plan(1, 8, 8, ready);
        s.want(1, 0, 2);
        s.want(2, 0, 2);
        assert!(s.plan(2, 8, 8, ready).is_empty());
        s.want(3, 1, 2);
        assert_eq!(s.plan(2, 8, 8, ready)[0].evicted, Some(1));
    }

    #[test]
    fn parents_enter_first_and_leave_last() {
        let mut s = sched(3);
        s.set_deps(2, vec![1]);
        s.set_deps(3, vec![2]);
        s.want(3, 4, 1);
        let up = s.plan(1, 8, 8, ready);
        assert_eq!(up.iter().map(|u| u.page).collect::<Vec<_>>(), vec![1, 2, 3]);
        // Nothing wants them any more; two other pages come in one after the other.
        s.want(10, 1, 20);
        assert_eq!(s.plan(20, 8, 8, ready)[0].evicted, Some(3));
        s.want(10, 1, 21);
        s.want(11, 1, 21);
        s.want(12, 1, 21);
        let gone: Vec<_> = s.plan(21, 8, 8, ready).iter().map(|u| u.evicted).collect();
        assert_eq!(gone, vec![Some(2), Some(1)]);
    }

    /// Demand far beyond the pool, errors that flicker by a class every frame:
    /// once settled, pages stop changing places.
    #[test]
    fn a_full_pool_settles() {
        let mut s = sched(200);
        let mut settled = 0;
        for frame in 1..400u64 {
            for p in 0..1000u32 {
                let class = 1 + (p.wrapping_mul(2_654_435_761) >> 28) as u8 % 12;
                let flicker = (p as u64 * 7 + frame * 13).is_multiple_of(5) as u8;
                s.want(p, class + flicker, frame);
            }
            s.plan(frame, 16, 64, ready);
            if frame == 200 {
                settled = s.stats().evictions;
            }
        }
        assert_eq!(s.stats().evictions, settled, "pages still changing places");
    }

    #[test]
    fn root_may_evict_inside_grace() {
        let mut s = sched(1);
        s.want(1, 15, 1);
        s.plan(1, 8, 8, ready);
        s.pin_root(9);
        let up = s.plan(2, 8, 8, ready);
        assert_eq!(up.len(), 1);
        assert_eq!(up[0].evicted, Some(1));
        assert!(s.is_root(9) && s.is_resident(9));
    }

    #[test]
    fn not_yet_and_failed_fetches() {
        let mut s = sched(4);
        s.want(1, 1, 1);
        s.want(2, 1, 1);
        let up = s.plan(1, 8, 8, |p| {
            if p == 1 {
                Fetch::<()>::NotYet
            } else {
                Fetch::Failed
            }
        });
        assert!(up.is_empty());
        assert_eq!(s.stats().failures, 1);
        // Page 1 stays pending, page 2 is parked until the retry window.
        let up = s.plan(2, 8, 8, ready);
        assert_eq!(up.iter().map(|u| u.page).collect::<Vec<_>>(), vec![1]);
        s.want(2, 1, 3);
        assert!(s.plan(3, 8, 8, ready).is_empty());
    }

    #[test]
    fn remove_page_frees_slot_and_grows_lazily() {
        let mut s = PageScheduler::new(Default::default(), 1, 2, 4);
        assert_eq!(s.slot_capacity(), 1);
        for p in 0..4 {
            s.want(p, 1, 1);
        }
        assert_eq!(s.plan(1, 8, 8, ready).len(), 4);
        assert_eq!(s.slot_capacity(), 4);
        let slot = s.remove_page(2).unwrap();
        s.want(9, 1, 2);
        assert_eq!(s.plan(2, 8, 8, ready)[0].slot, slot);
    }

    /// Released pages give their slots back: the pool shrinks to what is
    /// resident plus a chunk, and the pages past the end move below it.
    #[test]
    fn a_mostly_empty_pool_shrinks_and_keeps_its_pages() {
        let mut s = PageScheduler::new(Default::default(), 2, 2, 64);
        for p in 0..40 {
            s.want(p, 1, 1);
        }
        s.plan(1, 64, 0, ready);
        assert_eq!(s.stats().resident_pages, 40);
        assert!(s.give_back().is_none(), "a full pool keeps its slots");
        for p in 0..37 {
            s.remove_page(p);
        }
        let before: Vec<u32> = (37..40).map(|p| s.slot_of(p).unwrap()).collect();
        let shrink = s.give_back().expect("most slots are empty");
        assert_eq!(
            (shrink.capacity, s.slot_capacity(), s.slot_limit()),
            (5, 5, 64)
        );
        for (page, old) in (37..40).zip(before) {
            let now = s.slot_of(page).unwrap();
            assert!(now < 5);
            assert!(old == now || shrink.moved.contains(&(page, old, now)));
        }
        let slots = |s: &PageScheduler, pages: Vec<u32>| {
            let slots: HashSet<u32> = pages.iter().map(|&p| s.slot_of(p).unwrap()).collect();
            slots.len()
        };
        assert_eq!(
            slots(&s, (37..40).collect()),
            3,
            "no two pages share a slot"
        );
        // The slots left are handed out once each, then the pool grows again.
        for p in 50..60 {
            s.want(p, 1, 2);
        }
        s.plan(2, 64, 0, ready);
        assert_eq!(slots(&s, (37..40).chain(50..60).collect()), 13);
        assert!(s.give_back().is_none());
    }

    #[test]
    fn the_pool_never_grows_past_its_limit() {
        let mut s = PageScheduler::new(Default::default(), 4, 4, 21);
        for p in 0..100 {
            s.want(p, 1, 1);
        }
        s.plan(1, 64, 0, ready);
        assert_eq!(s.slot_capacity(), 21);
        assert_eq!(s.stats().resident_pages, 21);
    }

    #[test]
    fn stale_requests_expire() {
        let mut s = PageScheduler::new(
            SchedulerConfig {
                request_ttl_frames: 5,
                ..Default::default()
            },
            4,
            4,
            4,
        );
        s.want(1, 1, 1);
        assert!(s.plan(100, 8, 8, ready).is_empty());
    }

    /// A rock beside the camera against a small mesh placed a thousand times far
    /// away, with a pool that holds a part of what both want.
    #[test]
    fn a_near_mesh_is_not_starved_by_a_thousand_far_ones() {
        const POOL: u32 = 512;
        // Far: 1,000 pages, wanted since long ago, two pixels off without them.
        // Near: 300 pages, wanted from frame 100, forty pixels off.
        let (far, near) = (0u32..1000, 1000u32..1300);
        let mut s = sched(POOL);
        let held = |s: &PageScheduler, r: &std::ops::Range<u32>| {
            r.clone().filter(|&p| s.is_resident(p)).count()
        };
        let mut done = None;
        for frame in 1..400u64 {
            for p in far.clone() {
                s.want(p, 2, frame);
            }
            for p in near.clone().filter(|_| frame >= 100) {
                s.want(p, 10, frame);
            }
            s.plan(frame, 16, 64, ready);
            if held(&s, &near) == 300 {
                done.get_or_insert(frame - 100);
            }
        }
        println!(
            "wanted near 300 far 1000; held near {} far {}; all near pages after {done:?} frames; evictions {}",
            held(&s, &near), held(&s, &far), s.stats().evictions,
        );
        assert_eq!((held(&s, &near), held(&s, &far)), (300, 212));
        assert_eq!(done, Some(18), "300 pages at 16 a frame");
        assert_eq!(
            s.stats().evictions,
            300,
            "each near page took one far page's place, once"
        );
        assert_eq!(s.stats().waiting_class, Some(2));
    }

    /// A camera that keeps moving along a row of pages, with a pool that holds a fraction of them: what is
    /// beside it is in the pool every frame, however much farther off is still waiting.
    #[test]
    fn a_moving_camera_never_waits_for_what_is_beside_it() {
        const PAGES: u32 = 2000;
        const POOL: u32 = 256;
        const NEAR: u32 = 20;
        const SEEN: u32 = 200;
        let mut s = sched(POOL);
        for frame in 1..900u64 {
            let at = 2 * frame as u32;
            let seen = at.saturating_sub(SEEN)..(at + SEEN).min(PAGES);
            for page in seen {
                let class = if page.abs_diff(at) <= NEAR { 10 } else { 2 };
                s.want(page, class, frame);
            }
            s.plan(frame, 16, 16, ready);
            // The first view fills the pool from nothing.
            if frame < 30 {
                continue;
            }
            for page in at.saturating_sub(NEAR)..(at + NEAR).min(PAGES) {
                assert!(
                    s.is_resident(page),
                    "frame {frame}: page {page}, camera at {at}, is missing"
                );
            }
        }
        assert!(s.stats().resident_pages <= POOL);
    }

    /// An edit viewport and a play session draw through one pool, a frame each in turn. Under memory
    /// pressure both keep what is near them without taking it from each other, what was evicted loads
    /// again when memory comes back, and a session that ended gives its pages to the one that is left.
    #[test]
    fn two_sessions_share_a_pool_under_pressure() {
        const POOL: u32 = 256;
        const TIGHT: u32 = 120;
        const NEAR: u32 = 30;
        let edit = 0..100u32;
        let play = 100..200u32;
        let mut s = PageScheduler::new(SchedulerConfig::default(), POOL, 16, POOL);
        let draw = |s: &mut PageScheduler, view: &std::ops::Range<u32>, frame: u64| {
            for page in view.clone() {
                let class = if page - view.start < NEAR { 10 } else { 2 };
                s.want(page, class, frame);
            }
            s.plan(frame, 16, 16, ready);
        };
        let held = |s: &PageScheduler, pages: std::ops::Range<u32>| {
            pages.filter(|&p| s.is_resident(p)).count() as u32
        };
        let near = |v: &std::ops::Range<u32>| v.start..v.start + NEAR;
        let both = |s: &mut PageScheduler, frames: std::ops::Range<u64>| {
            for frame in frames {
                draw(s, if frame % 2 == 0 { &play } else { &edit }, frame);
            }
        };

        both(&mut s, 1..100);
        assert_eq!((held(&s, edit.clone()), held(&s, play.clone())), (100, 100));

        // Memory runs short.
        s.set_limit(TIGHT, 100);
        both(&mut s, 100..200);
        let evictions = s.stats().evictions;
        both(&mut s, 200..400);
        assert_eq!(
            s.stats().evictions,
            evictions,
            "the sessions take pages from each other"
        );
        assert!(s.stats().resident_pages <= TIGHT);
        assert_eq!((held(&s, near(&edit)), held(&s, near(&play))), (NEAR, NEAR));

        // It comes back: what was evicted loads again.
        s.set_limit(POOL, 400);
        both(&mut s, 400..500);
        assert_eq!((held(&s, edit.clone()), held(&s, play.clone())), (100, 100));

        // Short again, and the play session ends: the viewport gets the room it needs.
        s.set_limit(TIGHT, 500);
        for frame in 500..700 {
            draw(&mut s, &edit, frame);
        }
        assert_eq!(held(&s, edit.clone()), 100);
        assert!(held(&s, play.clone()) <= TIGHT - 100);
    }
}
