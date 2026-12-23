//! How large the page pool may get where the project names no size
//! ([`crate::VgRuntimeSettings::page_budget_mb`] 0): as much as the card has
//! left over a reserve, never less than [`FLOOR`] and never more than one
//! buffer can hold. The pool allocates only what the views ask for, so this is
//! a limit and not a size ([`Growth`] is the size).

use helio_vg_format::PAGE_BYTES;
use std::collections::VecDeque;
use std::time::Duration;

const MIB: u64 = 1 << 20;

/// The automatic limit where the card's memory is unknown, and its smallest
/// value everywhere.
pub const FLOOR: u64 = 512 * MIB;

/// Room the limit gains at the least when it rises: near the limit every rise
/// copies the pool into a larger buffer.
const RISE: u64 = 128 * MIB;

/// The video memory of the card a renderer draws on, as the system accounts it
/// for this process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CardMemory {
    /// What the process may use before the system moves its memory off the card.
    pub budget: u64,
    /// What it uses, the page pool included.
    pub used: u64,
}

/// What stays free for everything else that still grows (textures, targets).
fn reserve(budget: u64) -> u64 {
    (budget / 8).clamp(512 * MIB, 2048 * MIB)
}

/// The limit after a reading of the card, in bytes. `now` is the present limit,
/// `pool` what the pool's buffer holds of `card.used`, `most` the largest
/// buffer the device binds.
///
/// It rises at once where there is room, and falls below the pool's present
/// size (which gives pages up) only when less than half the reserve is left:
/// a limit that followed every reading would copy the pool back and forth.
pub fn automatic(now: u64, card: Option<CardMemory>, pool: u64, most: u64) -> u64 {
    let floor = FLOOR.min(most);
    let Some(card) = card else {
        return now.clamp(floor, most);
    };
    let free = card.budget.saturating_sub(card.used);
    let reserve = reserve(card.budget);
    // A larger buffer is filled from the old one: for a moment both exist.
    let fits = (pool + free).saturating_sub(reserve).min(pool.max(free));
    let fits = (fits / u64::from(PAGE_BYTES) * u64::from(PAGE_BYTES)).clamp(floor, most);
    if fits >= now {
        if fits - now >= RISE || fits == most {
            fits
        } else {
            now
        }
    } else if fits >= pool || free < reserve / 2 {
        fits
    } else {
        now.min(pool.max(floor))
    }
}

/// The size the pool doubles up to before the demand decides, and the step its
/// size is rounded up to.
const STEP: u64 = 128 * MIB;

/// Updates in a row the pool must lack room before it grows a second time: half
/// a second at 60 frames, so that a glance or a load does not copy it repeatedly.
const PATIENCE: u32 = 30;

/// The pool's size for a demand: a quarter more, rounded up to [`STEP`].
pub fn steady(demand: u64) -> u64 {
    (demand + demand / 4).next_multiple_of(STEP).max(STEP)
}

/// `target`, or all of `most` where that is no more than an eighth of it away:
/// the last bit would be another copy of the whole pool.
fn settled(target: u64, most: u64) -> u64 {
    if target >= most - most / 8 {
        most
    } else {
        target
    }
}

/// What one update of the pool knows ([`Growth::step`]), sizes in bytes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ask {
    /// Root pages: meshes are not drawn without them, so they wait for nothing.
    pub roots: u64,
    /// What the views want as of the last readback, root pages included.
    pub wanted: u64,
    /// The pool's limit.
    pub most: u64,
    /// What the card has free, the present buffer not counted; `None`: unknown.
    pub free: Option<u64>,
    /// A page found no place ([`crate::PageScheduler::blocked`]).
    pub blocked: bool,
    /// Pages nobody wants are kept until the pool is at its limit.
    pub keeps_all: bool,
}

/// How much of its limit the pool uses.
///
/// Growing copies the pool, so for a moment the card holds the old buffer and
/// the new one. The pool therefore goes from a small buffer to the demand and a
/// quarter more in one step, and not by doubling on the way there. It aims at
/// the demand and never at the limit, unless that is within an eighth. It grows
/// only when a page finds no place, so a demand that rises by less than the
/// quarter copies nothing; and only by a quarter of its size or more, where the
/// card has room for both buffers. Otherwise it is `held`: full below its limit.
/// A demand that falls leaves the size alone.
#[derive(Clone, Copy, Debug)]
pub struct Growth {
    room: u64,
    held: bool,
    /// The size that did not fit on the card beside the present one, or 0.
    unfit: u64,
    /// Updates in a row a page found no place.
    blocked: u32,
}

impl Default for Growth {
    fn default() -> Self {
        Self { room: STEP, held: false, unfit: 0, blocked: 0 }
    }
}

impl Growth {
    /// One update: what the pool may hold now, in bytes.
    pub fn step(&mut self, ask: Ask) -> u64 {
        let size = self.room.max(STEP).min(ask.most);
        self.room = size;
        self.unfit = 0;
        self.blocked = if ask.blocked { self.blocked.saturating_add(1) } else { 0 };
        if size >= ask.most {
            self.held = false;
            return size;
        }
        // The first step ends the loading into the small buffer and waits for nothing.
        let wait = if size <= STEP || self.held { 1 } else { PATIENCE };
        let roots_lack = ask.roots > size;
        if !roots_lack && self.blocked < wait {
            return size;
        }
        let least = size / 4;
        let more = if ask.keeps_all { size / 2 } else { least };
        let aim = steady(ask.wanted.max(ask.roots)).max((size + more).next_multiple_of(STEP));
        let free = ask.free.map_or(u64::MAX, |free| free / STEP * STEP);
        let next = settled(aim, ask.most.min(free.max(size)));
        if roots_lack || next >= size + least {
            self.room = next.max(ask.roots).min(ask.most);
            self.held = false;
            self.blocked = 0;
        } else {
            self.held = true;
            let wished = settled(aim, ask.most);
            if wished >= size + least {
                self.unfit = wished;
            }
        }
        self.room
    }

    /// The pool is full below its limit: growing would gain little or not fit.
    pub fn held(&self) -> bool {
        self.held
    }

    /// The size the pool would take now if it fitted on the card beside the
    /// present one, in bytes; 0 when it does or none is needed.
    pub fn unfit(&self) -> u64 {
        self.unfit
    }

    /// The pool was made smaller.
    pub fn shrink(&mut self, room: u64) {
        *self = Self { room, ..Self::default() };
    }
}

/// Which frame was drawn how long ago, to a quarter of a second.
#[derive(Debug, Default)]
pub struct Ages(VecDeque<(Duration, u64)>);

impl Ages {
    /// `frame` is drawn at `now`. Returns the frame before which a page must
    /// have been wanted last to be unseen for `keep`; 0 while no page can be.
    pub fn mark(&mut self, now: Duration, frame: u64, keep: Duration) -> u64 {
        const EVERY: Duration = Duration::from_millis(250);
        if self.0.back().is_none_or(|&(at, _)| now.saturating_sub(at) >= EVERY) {
            self.0.push_back((now, frame));
        }
        while self.0.get(1).is_some_and(|&(at, _)| at + keep <= now) {
            self.0.pop_front();
        }
        match self.0.front() {
            Some(&(at, frame)) if at + keep <= now => frame,
            _ => 0,
        }
    }
}

/// The size of the pool's next buffer, in bytes: `size` is the present one's,
/// `needed` what the next pages take, `room` what [`Growth::step`] gave.
pub fn next_size(size: u64, needed: u64, room: u64) -> u64 {
    if room > STEP {
        room.max(needed)
    } else {
        (size * 2).min(room).max(needed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const MOST: u64 = 2 * GIB - PAGE_BYTES as u64;

    fn card(budget: u64, used: u64) -> Option<CardMemory> {
        Some(CardMemory { budget, used })
    }

    #[test]
    fn a_large_card_lends_what_one_buffer_holds_and_a_full_one_the_floor() {
        assert_eq!(automatic(FLOOR, card(23 * GIB, 11 * GIB), 64 * MIB, MOST), MOST);
        assert_eq!(automatic(FLOOR, card(8 * GIB, 8 * GIB), 64 * MIB, MOST), FLOOR);
        assert_eq!(automatic(FLOOR, None, 64 * MIB, MOST), FLOOR, "a card nobody can read");
        assert_eq!(automatic(FLOOR, None, 0, 128 * MIB), 128 * MIB, "a device with small buffers");
    }

    #[test]
    fn a_middle_card_lends_its_free_memory_less_the_reserve() {
        let limit = automatic(FLOOR, card(8 * GIB, 5 * GIB), 256 * MIB, MOST);
        assert_eq!(limit, MOST.min(256 * MIB + 2 * GIB));
        let tight = automatic(FLOOR, card(8 * GIB, 6 * GIB), 256 * MIB, MOST);
        assert_eq!(tight, 256 * MIB + 2 * GIB - GIB);
    }

    /// The pool grows as it is asked to and textures move by a little: the limit settles.
    #[test]
    fn the_limit_settles_and_gives_way_only_when_the_card_runs_short() {
        let budget = 8 * GIB;
        let (mut limit, mut pool) = (FLOOR, 64 * MIB);
        let mut others = 6 * GIB;
        for _ in 0..20 {
            limit = automatic(limit, card(budget, others + pool), pool, MOST);
            pool = limit;
        }
        let settled = limit;
        assert!(settled > FLOOR && budget - others - pool >= reserve(budget) / 2);
        for step in 0..40u64 {
            let wobble = (step % 2) * 60 * MIB;
            limit = automatic(limit, card(budget, others + wobble + pool), pool, MOST);
            assert_eq!(limit, settled, "step {step}");
        }
        // Textures take most of what was left: the pool gives memory back, once.
        others += budget - others - pool - 100 * MIB;
        limit = automatic(limit, card(budget, others + pool), pool, MOST);
        assert!(limit < settled && limit >= FLOOR);
        pool = limit;
        let after = automatic(limit, card(budget, others + pool), pool, MOST);
        assert_eq!(after, limit);
    }

    /// A pool that loads 16 pages an update, as the scheduler fills it: slots come 256 at a time up
    /// to the room it has. The views look around, so there is always another page to load.
    struct Pool {
        growth: Growth,
        keeps_all: bool,
        sizes: Vec<u64>,
        capacity: u64,
        resident: u64,
        peak: u64,
    }

    impl Pool {
        fn new(keeps_all: bool) -> Self {
            let growth = Growth::default();
            Self { growth, keeps_all, sizes: vec![8 * MIB], capacity: 8 * MIB, resident: 0, peak: 8 * MIB }
        }

        fn size(&self) -> u64 {
            *self.sizes.last().unwrap()
        }

        /// `updates` updates of views that want `wanted`. A pool that does not keep everything
        /// gives up what they do not want at once here.
        fn run(&mut self, updates: u32, wanted: u64, most: u64) {
            for _ in 0..updates {
                let full = self.resident >= self.growth.room.min(most);
                let blocked = full && (self.keeps_all || wanted > self.resident);
                let room = self.growth.step(Ask { wanted, most, blocked, keeps_all: self.keeps_all, ..Ask::default() });
                self.resident = (self.resident + 2 * MIB).min(room);
                while self.capacity < self.resident {
                    self.capacity = (self.capacity + 32 * MIB).min(room);
                }
                let size = self.size();
                if self.capacity > size {
                    let new = next_size(size, self.capacity, room);
                    assert!((self.capacity..=most).contains(&new) && new % u64::from(PAGE_BYTES) == 0);
                    self.peak = self.peak.max(size + new);
                    self.sizes.push(new);
                }
            }
        }
    }

    /// Demands from 200 to 2,400 MiB under a limit of 2,000, with unseen detail given up. The size
    /// that stays is the demand and a quarter, rounded up to 128 MiB, however long the views look
    /// around; from 1,750 MiB on, an eighth below the limit, it is the limit. What a demand past
    /// the limit asks beyond it stays coarser, as before.
    #[test]
    fn without_unseen_detail_the_size_follows_the_demand() {
        let most = 2000 * MIB;
        for demand in (200..=2400).step_by(25).map(|mib| mib * MIB) {
            let mut pool = Pool::new(false);
            pool.run(4000, demand, most);
            let quarter_more = (demand + demand / 4).next_multiple_of(128 * MIB);
            let expected = if quarter_more >= 1750 * MIB { most } else { quarter_more };
            assert_eq!(pool.size(), expected, "{} MiB wanted", demand / MIB);
            // One step from the small buffer: 8, 40, 80, 128 MiB, then the size that stays.
            assert_eq!(pool.sizes.len(), 5, "{} MiB wanted", demand / MIB);
            assert_eq!(pool.peak, 128 * MIB + expected);
        }
    }

    /// The same demands with everything seen kept: the first step is the same one, and the pool
    /// grows on only as pages fill it, never by less than a quarter.
    #[test]
    fn with_unseen_detail_kept_the_pool_grows_as_pages_fill_it() {
        let most = 2000 * MIB;
        for demand in (200..=2400).step_by(25).map(|mib| mib * MIB) {
            let mut pool = Pool::new(true);
            pool.run(4000, demand, most);
            assert_eq!(pool.sizes[4], settled(steady(demand), most), "{} MiB wanted", demand / MIB);
            for step in pool.sizes.windows(2) {
                assert!(step[1] - step[0] >= step[0] / 4, "{:?}", pool.sizes);
            }
            assert!(pool.size() >= most * 4 / 5 && pool.peak < most * 9 / 5, "{:?}", pool.sizes);
        }
        // The forest that filled its 2,000 MiB pool, which held 1,280 and 2,000 MiB at once.
        let mut pool = Pool::new(true);
        pool.run(4000, 1515 * MIB, most);
        assert_eq!((pool.size(), pool.peak), (2000 * MIB, 2128 * MIB));
    }

    #[test]
    fn a_small_demand_stays_small() {
        let mut pool = Pool::new(false);
        pool.run(3000, 100 * MIB, 2000 * MIB);
        assert_eq!(pool.sizes, [8, 40, 80, 128].map(|mib| mib * MIB));
        let mut tiny = Pool::new(true);
        tiny.run(3000, 100 * MIB, 8 * MIB);
        assert_eq!(tiny.sizes, [8 * MIB]);
    }

    /// The camera turns: a small rise copies nothing, a short one neither, and a lasting one past
    /// the size is one more step.
    #[test]
    fn the_pool_grows_again_only_when_a_lasting_demand_exceeds_it() {
        let most = 2000 * MIB;
        let mut pool = Pool::new(false);
        pool.run(3000, 800 * MIB, most);
        assert_eq!(pool.size(), 1024 * MIB);
        for rise in 0..220 {
            pool.run(30, (800 + rise) * MIB, most);
        }
        assert_eq!((pool.size(), pool.sizes.len()), (1024 * MIB, 5));
        for _ in 0..10 {
            pool.run(PATIENCE - 1, 1300 * MIB, most);
            pool.run(1, 800 * MIB, most);
        }
        assert_eq!(pool.sizes.len(), 5, "a glance");
        pool.run(3000, 1100 * MIB, most);
        assert_eq!((pool.size(), pool.sizes.len()), (1408 * MIB, 6));
        pool.run(3000, 300 * MIB, most);
        assert_eq!((pool.size(), pool.sizes.len()), (1408 * MIB, 6), "a fall copies nothing");
    }

    /// 1,664 to 2,000 MiB gains a fifth and would hold 3,664 MiB for a moment.
    #[test]
    fn a_small_gain_is_no_step() {
        let mut growth = Growth { room: 1664 * MIB, ..Growth::default() };
        let ask = Ask { wanted: 1700 * MIB, most: 2000 * MIB, blocked: true, ..Ask::default() };
        for _ in 0..200 {
            assert_eq!(growth.step(ask), 1664 * MIB);
        }
        assert!(growth.held() && growth.unfit() == 0);
        assert_eq!(growth.step(Ask { most: 4000 * MIB, ..ask }), 2176 * MIB, "a higher limit");
        assert!(!growth.held());
    }

    /// A pool grows only where the card has room for the new buffer beside the old one, and says
    /// what did not fit; root pages are let in all the same.
    #[test]
    fn a_full_card_holds_the_pool_and_says_so() {
        let mut growth = Growth { room: 1024 * MIB, ..Growth::default() };
        let ask = Ask {
            wanted: 1200 * MIB,
            most: 4000 * MIB,
            free: Some(1100 * MIB),
            blocked: true,
            ..Ask::default()
        };
        for _ in 0..PATIENCE - 1 {
            growth.step(ask);
            assert!(!growth.held());
        }
        assert_eq!(growth.step(ask), 1024 * MIB);
        assert_eq!((growth.held(), growth.unfit()), (true, 1536 * MIB));
        growth.step(Ask { blocked: false, ..ask });
        assert_eq!((growth.held(), growth.unfit()), (true, 0), "nothing lacks room now");
        assert_eq!(growth.step(Ask { roots: 1100 * MIB, ..ask }), 1100 * MIB);
        let mut growth = Growth { room: 1024 * MIB, held: true, ..Growth::default() };
        assert_eq!(growth.step(Ask { free: Some(1300 * MIB), ..ask }), 1280 * MIB, "as much as fits");
        assert!(!growth.held());
    }

    /// Meshes are drawn once their root pages are there: those do not wait.
    #[test]
    fn root_pages_get_room_at_once() {
        let mut growth = Growth::default();
        let ask = Ask { roots: 300 * MIB, wanted: 300 * MIB, most: 2000 * MIB, ..Ask::default() };
        assert_eq!(growth.step(ask), 384 * MIB);
        assert_eq!(growth.step(Ask { wanted: 900 * MIB, ..ask }), 384 * MIB);
        assert_eq!(growth.step(Ask { most: 256 * MIB, ..ask }), 256 * MIB, "never past the limit");
    }

    #[test]
    fn a_page_is_old_once_it_was_unseen_for_the_time_asked() {
        let mut ages = Ages::default();
        let keep = Duration::from_secs(10);
        for frame in 0..2000u64 {
            let old = ages.mark(Duration::from_millis(frame * 10), frame, keep);
            // 100 frames a second: 1,000 of them are the time, and the marks are 25 apart.
            assert!(old <= frame.saturating_sub(1000), "frame {frame}: {old}");
            assert!(frame < 1025 || frame - old <= 1025, "frame {frame}: {old}");
        }
        assert!(ages.0.len() < 50);
    }
}
