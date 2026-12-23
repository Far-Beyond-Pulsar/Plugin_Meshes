//! How large the page pool may get where the project names no size
//! ([`crate::VgRuntimeSettings::page_budget_mb`] 0): as much as the card has
//! left over a reserve, never less than [`FLOOR`] and never more than one
//! buffer can hold or the project allows. The pool allocates only what the
//! views ask for, so this is a limit and not a size.
//!
//! Past [`USUAL_MOST`] a pool is a large part of the card, so there it grows
//! only on a reading of the card, to what the views need and a little more
//! ([`Sizing`]). A larger buffer is filled from the old one, and for a moment
//! both exist. Where they do not fit together the pool first gives up the
//! pages wanted least and moves into a smaller buffer, waits until the old
//! one's memory is free, and only then takes the large one: the pages given up
//! show coarser until they are read again, and no mesh disappears.

use helio_vg_format::PAGE_BYTES;

const MIB: u64 = 1 << 20;

/// The automatic limit where the card's memory is unknown, and its smallest
/// value everywhere.
pub const FLOOR: u64 = 512 * MIB;

/// What one buffer holds on every card: the most a pool takes unless the
/// project allows more, and the size up to which it grows by doubling.
pub const USUAL_MOST: u64 = 2048 * MIB;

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

/// Bytes a pool past [`USUAL_MOST`] gains at the least when it grows.
const LARGE_STEP: u64 = 256 * MIB;
/// Readings in a row the views must need more before pages are given up to grow.
const LACKING: u32 = 3;
/// Readings the old buffer has to leave the card.
const PATIENCE: u32 = 5;

/// What a [`Sizing`] goes by, a reading of the card about once a second.
#[derive(Clone, Copy, Debug)]
pub struct Reading {
    pub card: Option<CardMemory>,
    /// Bytes of the pool's buffer.
    pub pool: u64,
    /// Bytes the views need, in the pool or not.
    pub wanted: u64,
    /// The most the pool may take: the project's word, and what one buffer holds.
    pub most: u64,
    /// `most` is a size the project set: what it is where the card says nothing.
    pub fixed: bool,
}

/// The pool's limit while it follows the card, from reading to reading.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sizing {
    limit: Option<u64>,
    /// The size waited for with the pool made small, and the readings so far.
    room_for: Option<(u64, u32)>,
    /// Readings in a row that found the views short of a pool the card has room for.
    lacking: u32,
    /// The last reading gave the pool a new size.
    settling: bool,
    /// A size the card had no room for although the pool was made small.
    refused: u64,
}

fn whole_pages(bytes: u64) -> u64 {
    bytes / u64::from(PAGE_BYTES) * u64::from(PAGE_BYTES)
}

/// The next size of a pool of `pool` bytes past [`USUAL_MOST`] whose views need `wanted`.
fn grown(pool: u64, wanted: u64, most: u64) -> u64 {
    whole_pages((wanted + wanted / 8).max(pool + LARGE_STEP).min(most))
}

impl Sizing {
    /// The limit after the last reading, in bytes; `None` before the first.
    pub fn limit(&self) -> Option<u64> {
        self.limit
    }

    /// Whether the pool was made small and waits for room.
    pub fn waits_for_room(&self) -> bool {
        self.room_for.is_some()
    }

    /// Takes a reading. Returns the size the pool's buffer is to be given now,
    /// if it is to grow past [`USUAL_MOST`]; [`Self::limit`] is the new limit.
    pub fn step(&mut self, now: Reading) -> Option<u64> {
        let Reading {
            card,
            pool,
            wanted,
            most,
            fixed,
        } = now;
        let Some(memory) = card else {
            self.room_for = None;
            self.limit = Some(match self.limit {
                _ if fixed => most,
                limit => automatic(limit.unwrap_or(FLOOR), None, pool, most),
            });
            // A size set by hand is taken at its word.
            let grows = fixed
                && most > USUAL_MOST
                && pool >= USUAL_MOST / 2
                && wanted > pool
                && pool < most;
            return grows.then(|| grown(pool, wanted, most));
        };
        // The buffer replaced on the last reading may still count.
        if std::mem::take(&mut self.settling) {
            return None;
        }
        let free = memory.budget.saturating_sub(memory.used);
        let reserve = reserve(memory.budget);
        // Other parts of the engine move a little between two readings.
        let slack = reserve / 4;

        if let Some((size, readings)) = self.room_for {
            let size = size.min(whole_pages(most));
            if size > pool && free >= size + slack / 2 {
                self.room_for = None;
                self.limit = Some(size);
                self.settling = true;
                return Some(size);
            }
            if size > pool && readings < PATIENCE {
                self.room_for = Some((size, readings + 1));
                return None;
            }
            log::warn!(
                "virtual geometry: no room for {} MiB of detail memory; it stays at what fits",
                size >> 20
            );
            self.refused = size;
            self.room_for = None;
        }

        let before = self.limit.unwrap_or(if fixed { most } else { FLOOR });
        let limit = automatic(before, card, pool, most).min(most);
        self.limit = Some(limit);
        if most <= USUAL_MOST || wanted <= pool || pool >= most {
            self.lacking = 0;
            return None;
        }
        if pool + RISE < limit.min(USUAL_MOST) {
            // It still doubles by itself, as far as its limit.
            self.lacking = 0;
            return None;
        }
        let size = grown(pool, wanted, limit);
        if size > USUAL_MOST && size > pool && free >= size + slack {
            // Old and new fit beside each other.
            self.lacking = 0;
            self.settling = true;
            return Some(size);
        }
        // They do not: worth giving pages up for?
        let total = pool + free;
        let size = grown(pool, wanted, most.min(total.saturating_sub(reserve)));
        let kept = whole_pages(
            total
                .saturating_sub(size + slack)
                .min(free.saturating_sub(slack)),
        );
        let gains = size >= pool + RISE && size >= self.refused + LARGE_STEP;
        if size <= USUAL_MOST || !gains || kept < FLOOR || kept >= pool {
            self.lacking = 0;
            return None;
        }
        self.lacking += 1;
        if self.lacking >= LACKING {
            self.lacking = 0;
            self.room_for = Some((size, 0));
            self.limit = Some(kept);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A card, what else is on it, and a pool that does as it is told. A buffer it replaced has left
    /// the card by the next reading.
    struct Sim {
        budget: u64,
        others: u64,
        pool: u64,
        old: u64,
        most: u64,
        sizing: Sizing,
        /// The most that was on the card at once.
        peak: u64,
        /// The smallest pool after it first reached the usual size.
        smallest: u64,
    }

    impl Sim {
        fn new(budget: u64, others: u64, most: u64) -> Self {
            Sim {
                budget,
                others,
                pool: 64 * MIB,
                old: 0,
                most,
                sizing: Sizing::default(),
                peak: 0,
                smallest: u64::MAX,
            }
        }

        fn replace(&mut self, size: u64) {
            self.old += self.pool;
            self.pool = size;
            self.peak = self.peak.max(self.others + self.old + self.pool);
        }

        fn reading(&mut self, wanted: u64) {
            self.old = 0;
            let used = self.others + self.pool;
            let grow = self.sizing.step(Reading {
                card: card(self.budget, used),
                pool: self.pool,
                wanted,
                most: self.most,
                fixed: false,
            });
            if let Some(size) = grow {
                assert!(
                    size > USUAL_MOST && size <= self.most && size % u64::from(PAGE_BYTES) == 0
                );
                self.replace(size);
            }
            // What the store does by itself: below the usual size it doubles, over the limit it shrinks.
            let limit = self.sizing.limit().unwrap();
            if self.pool > limit {
                self.replace(limit);
            } else if grow.is_none() {
                while self.pool < wanted.min(limit).min(USUAL_MOST) {
                    self.replace((self.pool * 2).min(limit).min(USUAL_MOST));
                }
            }
            if self.pool >= USUAL_MOST || self.smallest != u64::MAX {
                self.smallest = self.smallest.min(self.pool);
            }
        }
    }

    const LARGE: u64 = 4 * GIB - PAGE_BYTES as u64;
    /// What the largest level measured is calculated to need.
    const WANTED: u64 = 2600 * MIB;

    #[test]
    fn with_room_the_pool_grows_to_the_need_and_gives_nothing_up() {
        let mut sim = Sim::new(23 * GIB, 12 * GIB, LARGE);
        for _ in 0..20 {
            sim.reading(WANTED);
        }
        assert_eq!(
            sim.pool,
            whole_pages(WANTED + WANTED / 8),
            "what is needed, not all there is"
        );
        assert_eq!(sim.smallest, USUAL_MOST, "never made smaller");
        assert!(sim.peak <= sim.budget);
        // A little more need is no new buffer, a lot more is one.
        let settled = sim.pool;
        sim.reading(settled);
        assert_eq!(sim.pool, settled);
        sim.reading(settled + MIB);
        assert!(sim.pool >= settled + LARGE_STEP);
    }

    #[test]
    fn without_room_for_both_it_moves_through_a_smaller_one_and_never_passes_the_budget() {
        // 2 GiB held and 2 GiB free: the old and a new one of 2.9 do not fit together.
        let mut sim = Sim::new(12 * GIB, 7 * GIB + 512 * MIB, LARGE);
        for _ in 0..30 {
            sim.reading(WANTED);
            assert!(
                sim.peak <= sim.budget,
                "{} MiB over",
                (sim.peak - sim.budget) >> 20
            );
        }
        assert!(sim.pool >= WANTED, "{} MiB", sim.pool >> 20);
        assert!(sim.smallest >= FLOOR && sim.smallest < USUAL_MOST);
        assert!(
            sim.budget - sim.others - sim.pool >= reserve(sim.budget),
            "the reserve stays"
        );
        // And stays there.
        let settled = sim.pool;
        for step in 0..20 {
            sim.others += if step % 2 == 0 { 50 * MIB } else { 0 };
            sim.others -= if step % 2 == 1 { 50 * MIB } else { 0 };
            sim.reading(WANTED);
            assert_eq!(sim.pool, settled, "step {step}");
        }
    }

    #[test]
    fn a_short_need_and_a_card_without_room_give_nothing_up() {
        let mut sim = Sim::new(12 * GIB, 7 * GIB + 512 * MIB, LARGE);
        for _ in 0..6 {
            sim.reading(USUAL_MOST);
        }
        for _ in 0..LACKING - 1 {
            sim.reading(WANTED);
        }
        sim.reading(GIB);
        assert_eq!(
            (sim.pool, sim.smallest),
            (USUAL_MOST, USUAL_MOST),
            "a turn of the head"
        );
        // The card holds the reserve and no more.
        let mut full = Sim::new(8 * GIB, 6 * GIB + 512 * MIB, LARGE);
        for _ in 0..20 {
            full.reading(WANTED);
        }
        assert!(full.pool < USUAL_MOST && !full.sizing.waits_for_room());
        assert_eq!(full.smallest, u64::MAX);
    }

    #[test]
    fn an_old_buffer_that_never_leaves_ends_the_wait_and_is_not_tried_again() {
        let reading = |pool, used| Reading {
            card: card(12 * GIB, used),
            pool,
            wanted: WANTED,
            most: LARGE,
            fixed: false,
        };
        let mut sizing = Sizing::default();
        let others = 7 * GIB + 512 * MIB;
        for _ in 0..LACKING {
            assert_eq!(sizing.step(reading(USUAL_MOST, others + USUAL_MOST)), None);
        }
        assert!(sizing.waits_for_room());
        let kept = sizing.limit().unwrap();
        let held = others + USUAL_MOST + kept;
        for _ in 0..40 {
            assert_eq!(sizing.step(reading(kept, held)), None);
        }
        assert!(!sizing.waits_for_room());
        assert!(sizing.limit().unwrap() >= FLOOR);
    }

    #[test]
    fn the_usual_most_changes_nothing_and_a_lower_one_is_obeyed() {
        let mut sizing = Sizing::default();
        let mut limit = FLOOR;
        for (pool, used) in [
            (64 * MIB, 5 * GIB),
            (GIB, 6 * GIB),
            (GIB, 7 * GIB),
            (GIB, 8 * GIB),
            (512 * MIB, 6 * GIB),
        ] {
            let read = Reading {
                card: card(8 * GIB, used),
                pool,
                wanted: 3 * GIB,
                most: MOST,
                fixed: false,
            };
            assert_eq!(sizing.step(read), None);
            limit = automatic(limit, card(8 * GIB, used), pool, MOST);
            assert_eq!(sizing.limit(), Some(limit));
        }
        let mut large = Sizing {
            limit: Some(3 * GIB),
            ..Default::default()
        };
        large.step(Reading {
            card: card(23 * GIB, 12 * GIB),
            pool: 3 * GIB,
            wanted: GIB,
            most: MOST,
            fixed: false,
        });
        assert_eq!(large.limit(), Some(MOST), "the project lowered it");
    }

    #[test]
    fn a_fixed_size_past_the_usual_one_stays_under_what_the_card_has() {
        let read = |card| Reading {
            card,
            pool: 64 * MIB,
            wanted: 0,
            most: 3 * GIB,
            fixed: true,
        };
        let mut sizing = Sizing::default();
        sizing.step(read(None));
        assert_eq!(sizing.limit(), Some(3 * GIB), "nobody can say better");
        let short = Reading {
            pool: USUAL_MOST,
            wanted: 3 * GIB,
            ..read(None)
        };
        assert_eq!(sizing.step(short), Some(3 * GIB));
        sizing.step(read(card(8 * GIB, 6 * GIB)));
        assert_eq!(sizing.limit(), Some(64 * MIB + 2 * GIB - GIB));
    }

    const GIB: u64 = 1 << 30;
    const MOST: u64 = 2 * GIB - PAGE_BYTES as u64;

    fn card(budget: u64, used: u64) -> Option<CardMemory> {
        Some(CardMemory { budget, used })
    }

    #[test]
    fn a_large_card_lends_what_one_buffer_holds_and_a_full_one_the_floor() {
        assert_eq!(
            automatic(FLOOR, card(23 * GIB, 11 * GIB), 64 * MIB, MOST),
            MOST
        );
        assert_eq!(
            automatic(FLOOR, card(8 * GIB, 8 * GIB), 64 * MIB, MOST),
            FLOOR
        );
        assert_eq!(
            automatic(FLOOR, None, 64 * MIB, MOST),
            FLOOR,
            "a card nobody can read"
        );
        assert_eq!(
            automatic(FLOOR, None, 0, 128 * MIB),
            128 * MIB,
            "a device with small buffers"
        );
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
}
