//! Page upload scheduler. A page is worth the error that shows on screen while
//! it is absent ([`crate::feedback::error_class`]), whether it is waiting or in
//! the pool: the largest error is served first, parents before children, and a
//! full pool gives up the page with the smallest. A page in use gives way only
//! to an error clearly larger ([`SchedulerConfig::replace_margin`]), so no two
//! pages take turns. Root pages are never evicted. Pure CPU (no wgpu): the
//! store applies the plan it returns.

use crate::feedback::CLASS_NEEDED;
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap, HashSet};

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

/// What a smaller pool gives up ([`PageScheduler::set_limit`]).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PoolShrink {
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

pub struct PageScheduler {
    cfg: SchedulerConfig,
    limit: u32,
    /// Slots it may use of its limit ([`Self::set_room`]).
    room: u32,
    /// It gets no more than `room`: full there as it is at its limit.
    held: bool,
    /// Below the limit only pages wanted last before this frame give up their place; `None`: none.
    old: Option<u64>,
    /// See [`Self::blocked`].
    blocked: bool,
    capacity: u32,
    grow_chunk: u32,
    free: Vec<u32>,
    pages: HashMap<u32, PageState>,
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
            room: u32::MAX,
            held: false,
            old: None,
            blocked: false,
            capacity,
            grow_chunk: grow_chunk.max(1),
            free: (0..capacity).rev().collect(),
            pages: HashMap::new(),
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
    /// Let the pool grow to `slots` of its limit. Until it is `held` there, a
    /// page gives up its place only if it was wanted last before frame `old`
    /// (`None`: never); where none is that old, the pool is [`Self::blocked`].
    /// Slots it already has stay.
    pub fn set_room(&mut self, slots: u32, held: bool, old: Option<u64>) {
        (self.room, self.held, self.old) = (slots, held, old);
    }
    /// A page the cut needs found no place in the last plan, or, in a pool held
    /// below its limit, only another page's.
    pub fn blocked(&self) -> bool {
        self.blocked
    }
    /// Slots at which the pool is full.
    pub fn full_at(&self) -> u32 {
        if self.held {
            self.limit.min(self.room)
        } else {
            self.limit
        }
    }
    /// Pages in the pool that would stay if it gave up what was wanted last before frame `old`.
    pub fn kept_since(&self, old: u64) -> u32 {
        let stays = |page: &u32| {
            let st = &self.pages[page];
            st.root || st.dependents > 0 || st.last_wanted() >= old
        };
        self.slots.iter().flatten().filter(|page| stays(page)).count() as u32
    }
    /// Whether the pool may still get more slots.
    fn grows(&self) -> bool {
        self.capacity < self.limit.min(self.room)
    }
    pub fn slot_of(&self, page: u32) -> Option<u32> {
        self.pages.get(&page).and_then(|p| p.slot)
    }
    pub fn is_resident(&self, page: u32) -> bool {
        self.slot_of(page).is_some()
    }
    pub fn is_root(&self, page: u32) -> bool {
        self.pages.get(&page).is_some_and(|p| p.root)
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
        let st = self.pages.entry(page).or_default();
        if st.root {
            return;
        }
        st.root = true;
        self.waiting.remove(&page);
        if st.slot.is_some() {
            self.roots_resident += 1;
        } else {
            self.roots_pending.insert(page);
        }
    }

    /// A view wants `page`, and shows an error of `class` without it. For a page
    /// in the pool this is what keeps it there; an absent one is requested.
    /// Returns whether it is a root page.
    pub fn want(&mut self, page: u32, class: u8, frame: u64) -> bool {
        let st = self.pages.entry(page).or_default();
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
        let st = self.pages.entry(page).or_default();
        st.held = Some(frame);
        if st.slot.is_none() && !st.root {
            self.waiting.insert(page);
        }
    }

    /// Forget a page (asset released). Returns its slot if it was resident.
    pub fn remove_page(&mut self, page: u32) -> Option<u32> {
        let st = self.pages.remove(&page)?;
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
        let st = self.pages.get(&page)?;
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

    /// Whether a page of `class` may take the place of one of `rank` that was wanted last at
    /// frame `last`: by age while the pool may still grow, by [`Self::may_replace`] once it is full.
    fn gives_way(&self, class: Option<u8>, rank: u8, last: u64) -> bool {
        if class.is_none() || self.capacity >= self.full_at() {
            return self.may_replace(class, rank);
        }
        rank == 0 && self.old.is_some_and(|old| last < old)
    }

    /// Whether [`Self::acquire_slot`] could succeed, so that nothing is read
    /// from disk for a page that has nowhere to go.
    fn has_room(&self, frame: u64, class: Option<u8>, victims: &mut Option<Victims>) -> bool {
        if !self.free.is_empty() || self.grows() {
            return true;
        }
        victims
            .get_or_insert_with(|| self.victims(frame))
            .peek()
            .is_some_and(|&Reverse((rank, last, _))| self.gives_way(class, rank, last))
    }

    /// A slot for a page of `class` (`None`: a root) that needs `deps` to stay.
    fn acquire_slot(
        &mut self,
        frame: u64,
        class: Option<u8>,
        deps: &[u32],
        victims: &mut Option<Victims>,
    ) -> Option<(u32, Option<u32>)> {
        if self.free.is_empty() && self.grows() {
            let new_cap = (self.capacity + self.grow_chunk).min(self.limit.min(self.room));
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
            if self.pages.get(&page).is_none_or(|s| s.dependents > 0) {
                continue;
            }
            if !self.gives_way(class, rank, last) {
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
        self.blocked |= page.is_some() && self.capacity < self.limit && self.held;
        let taken = page.map(|page| (self.evict(page, frame, &mut heap), Some(page)));
        *victims = Some(heap);
        taken
    }

    /// Take a victim out of the pool; its parents may now leave too. Returns its slot.
    fn evict(&mut self, page: u32, frame: u64, victims: &mut Victims) -> u32 {
        let st = self.pages.get_mut(&page).expect("victim state");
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
        let mut out = PoolShrink::default();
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
        debug_assert!(self.resident <= limit, "only roots and their dependents are kept");
        let mut free: Vec<u32> = (0..limit)
            .rev()
            .filter(|&slot| self.slots[slot as usize].is_none())
            .collect();
        for from in limit..self.capacity {
            let Some(page) = self.slots[from as usize].take() else {
                continue;
            };
            let to = free.pop().expect("a slot for every resident page");
            self.slots[to as usize] = Some(page);
            self.pages.get_mut(&page).expect("resident page").slot = Some(to);
            out.moved.push((page, from, to));
        }
        self.slots.truncate(limit as usize);
        self.free = free;
        self.capacity = limit;
        out
    }

    fn release_deps(&mut self, deps: &[u32]) {
        for d in deps {
            if let Some(s) = self.pages.get_mut(d) {
                s.dependents = s.dependents.saturating_sub(1);
            }
        }
    }

    /// Declare the pages that must be resident whenever `page` is. A page is
    /// only ever uploaded after its dependencies, and a page with resident
    /// dependents is never evicted (the "upward closed" invariant the cull's
    /// cut rule relies on). Call before the page can become resident.
    pub fn set_deps(&mut self, page: u32, deps: Vec<u32>) {
        self.pages.entry(page).or_default().deps = deps;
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
            let Some(st) = s.pages.get(&p) else {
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
        let deps = self
            .pages
            .get(&page)
            .map(|s| s.deps.clone())
            .unwrap_or_default();
        for d in deps {
            self.pages.entry(d).or_default().dependents += 1;
        }
        self.slots[slot as usize] = Some(page);
        self.waiting.remove(&page);
        let st = self.pages.entry(page).or_default();
        st.slot = Some(slot);
        st.loaded = frame;
        self.resident += 1;
        self.uploads += 1;
        if st.root {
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
        self.blocked = false;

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
            if self
                .pages
                .get(&page)
                .is_some_and(|s| s.failed_until > frame)
            {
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
            let st = pages.get(&page);
            let Some(class) = st.and_then(|s| s.wanted(frame, ttl)) else {
                return false;
            };
            if st.is_some_and(|s| s.failed_until <= frame) {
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
                if (out.len() - first) as u32 >= max_uploads {
                    break 'cands;
                }
                if !self.has_room(frame, Some(class), &mut victims) {
                    // What is only loaded ahead waits, unless the pool keeps everything.
                    self.blocked |= self.capacity < self.limit && (class >= CLASS_NEEDED || self.old.is_none());
                    break 'cands;
                }
                match fetch(p) {
                    Fetch::Ready(payload) => {
                        let st = self.pages.entry(p).or_default();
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
        if let Some(st) = self.pages.get_mut(&page) {
            st.failed_until = frame + self.cfg.retry_after_frames;
            st.seen = None;
            st.held = None;
        }
        self.waiting.remove(&page);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!((s.stats().waiting_pages, s.stats().waiting_class), (1, Some(1)));
        assert_eq!(pages(s.plan(13, 2, 2, ready)), vec![5]);
        assert_eq!((s.stats().waiting_pages, s.stats().waiting_class), (0, None));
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
        assert!(shrink.evicted.iter().all(|&p| p >= 8), "{:?}", shrink.evicted);
        assert_eq!((s.stats().resident_pages, s.slot_capacity()), (9, 9));
        let mut used = HashSet::new();
        for page in 0..16 {
            let Some(slot) = s.slot_of(page) else { continue };
            assert!(slot < 9 && used.insert(slot), "page {page} in slot {slot}");
            match shrink.moved.iter().find(|m| m.0 == page) {
                Some(&(_, from, to)) => assert_eq!((from, to), (before[&page], slot)),
                None => assert_eq!(slot, before[&page]),
            }
        }
        assert!((0..8).all(|p| s.is_resident(p)));
        assert_eq!(s.set_limit(12, 3), PoolShrink::default());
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
        assert!(s.plan(6, 8, 8, |_| -> Fetch<()> { panic!("read a page with no place to go") })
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
            s.pages.get_mut(&3).unwrap().seen = None;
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
                let flicker = ((p as u64 * 7 + frame * 13) % 5 == 0) as u8;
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

    /// A pool that may still grow gives up only what was unseen for long enough, the longest first,
    /// and asks for room where nothing is.
    #[test]
    fn below_its_limit_a_pool_gives_up_only_old_pages() {
        let mut s = PageScheduler::new(Default::default(), 1, 2, 16);
        s.set_room(4, false, Some(0));
        for p in 0..4 {
            s.want(p, 1, 1 + u64::from(p));
        }
        assert_eq!(s.plan(4, 8, 8, ready).len(), 4);
        s.want(9, 5, 100);
        assert!(s.plan(100, 8, 8, ready).is_empty() && s.blocked(), "none is old");
        // Pages 0 and 1 were seen last before frame 3.
        s.set_room(4, false, Some(3));
        s.want(9, 1, 101);
        assert_eq!(s.plan(101, 8, 8, ready)[0].evicted, Some(0));
        assert!(!s.blocked());
        assert_eq!((s.slot_capacity(), s.kept_since(3)), (4, 3));
        // Kept for good: more room, or nothing.
        s.set_room(4, false, None);
        s.want(10, 0, 102);
        assert!(s.plan(102, 8, 8, ready).is_empty() && s.blocked());
        s.set_room(6, false, None);
        assert_eq!(s.plan(102, 8, 8, ready)[0].evicted, None);
        assert_eq!(s.slot_capacity(), 6);
    }

    /// Held below its limit, a pool is full: the page wanted least gives way as at the limit.
    #[test]
    fn a_held_pool_replaces_pages_and_says_that_it_would_grow() {
        let mut s = PageScheduler::new(Default::default(), 4, 2, 16);
        for p in 0..4 {
            s.want(p, 1, 1);
        }
        s.set_room(4, true, None);
        assert_eq!(s.plan(1, 8, 8, ready).len(), 4);
        assert!(!s.blocked());
        s.want(9, 1, 100);
        assert_eq!(s.plan(100, 8, 8, ready)[0].evicted, Some(0));
        assert!(s.blocked());
        assert_eq!((s.full_at(), s.slot_limit()), (4, 16));
    }

    /// A camera that moves on and never turns back, at two frame rates. With no time everything seen
    /// stays until the pool is at its limit; with one the pool stays near what the views want.
    #[test]
    fn a_moving_camera_fills_the_pool_only_without_a_time() {
        use crate::pool_size::{Ages, Ask, Growth};
        use std::time::Duration;
        const PAGE: u64 = helio_vg_format::PAGE_BYTES as u64;
        const LIMIT: u32 = 6000;
        // 1,200 pages are wanted, 240 others every second.
        let run = |fps: u32, keep: Option<Duration>| {
            let mut s = PageScheduler::new(Default::default(), 64, 256, LIMIT);
            let (mut growth, mut ages) = (Growth::default(), Ages::default());
            for frame in 1..=u64::from(50 * fps) {
                let first = (frame * 240 / u64::from(fps)) as u32;
                for page in first..first + 1200 {
                    s.want(page, 1, frame);
                }
                let now = Duration::from_secs_f64(frame as f64 / f64::from(fps));
                let old = keep.map(|keep| ages.mark(now, frame, keep));
                let room = growth.step(Ask {
                    wanted: 1200 * PAGE,
                    most: u64::from(LIMIT) * PAGE,
                    blocked: s.blocked(),
                    keeps_all: keep.is_none(),
                    ..Ask::default()
                });
                s.set_room((room / PAGE) as u32, growth.held(), old);
                s.plan(frame, 16, 64, ready);
                assert!(!growth.held());
                if keep.is_none() && s.slot_capacity() < LIMIT {
                    assert_eq!(s.stats().evictions, 0, "below the limit nothing leaves");
                }
            }
            assert_eq!(s.stats().waiting_pages, 0);
            s.slot_capacity()
        };
        assert_eq!(run(60, None), LIMIT);
        for fps in [30, 60] {
            assert_eq!(run(fps, Some(Duration::from_secs(1))), 2048);
            // 1,200 and what five seconds bring do not fit 2,048: a quarter more does.
            assert_eq!(run(fps, Some(Duration::from_secs(5))), 3072);
        }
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
        assert_eq!(s.stats().evictions, 300, "each near page took one far page's place, once");
        assert_eq!(s.stats().waiting_class, Some(2));
    }
}
