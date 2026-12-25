//! How large the page pool may get where the project names no size
//! ([`crate::VgRuntimeSettings::page_budget_mb`] 0): as much as the card has
//! left over a reserve, never less than [`FLOOR`] and never more than one
//! buffer can hold. The pool allocates only what the views ask for, so this is
//! a limit and not a size.

use helio_vg_format::PAGE_BYTES;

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
