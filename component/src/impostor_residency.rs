//! Which resolution of each impostor atlas to keep within the atlas memory
//! budget (`impostors.atlas_budget_mb`), from what the views sample.
//!
//! An atlas is held from a base level: 0 is all of it, the coarsest base
//! (`helio_pass_impostor::coarsest_base`) is the tier that always stays, so no
//! atlas is ever missing. Nothing is made coarser while everything fits: room
//! is only made when something needs it, first by the atlases no view has
//! drawn for a while (longest first), then by levels finer than sampled, last
//! by what is sampled.

use std::time::{Duration, Instant};

/// How long a level a view sampled counts as wanted: the texture streaming's
/// shrink delay.
pub(crate) const HOLD: Duration = helio_component::texture_demand::SHRINK_DELAY;

/// Levels finer than sampled that are asked for, so that a camera moving
/// closer finds them there.
const MARGIN: u32 = 1;

/// The finest level a view reads of an atlas with `square` texels across its
/// bounding sphere, drawn `pixels` wide, with the march's `mip_bias`
/// (`impostor_lod` of the shader).
pub(crate) fn sampled_level(square: u32, pixels: u32, mip_bias: f32) -> u32 {
    let lod = (square as f32 / pixels.max(1) as f32).log2() + mip_bias;
    lod.floor().max(0.0) as u32
}

/// Keeps the finest level sampled within [`HOLD`].
pub(crate) fn observe(need: &mut Option<(u32, Instant)>, level: u32, now: Instant) {
    match need {
        Some((held, at)) if level > *held && now.duration_since(*at) < HOLD => {}
        _ => *need = Some((level, now)),
    }
}

/// One resident atlas.
pub(crate) struct Item<'a> {
    /// Texel bytes by base level, finest first; the last always stays.
    pub bytes: &'a [u64],
    /// The base held now.
    pub base: u32,
    /// The level sampled lately and when; `None`: never drawn.
    pub need: Option<(u32, Instant)>,
}

/// The base each of `items` should be held from, within `budget` bytes (0: no
/// limit). The coarsest tiers stay even where they alone pass the budget.
pub(crate) fn plan(items: &[Item<'_>], budget: u64, now: Instant) -> Vec<u32> {
    let coarsest = |item: &Item<'_>| item.bytes.len().saturating_sub(1) as u32;
    if budget == 0 {
        return vec![0; items.len()];
    }
    let needed: Vec<Option<u32>> = items
        .iter()
        .map(|item| {
            item.need
                .filter(|(_, at)| now.duration_since(*at) < HOLD)
                .map(|(level, _)| level.min(coarsest(item)))
        })
        .collect();
    // Start from what is held, made finer where the views ask.
    let mut target: Vec<u32> = items
        .iter()
        .zip(&needed)
        .map(|(item, need)| {
            need.map_or(item.base, |level| {
                level.saturating_sub(MARGIN).min(item.base)
            })
        })
        .collect();
    let mut total: u64 = items
        .iter()
        .zip(&target)
        .map(|(item, &base)| item.bytes[base as usize])
        .sum();
    while total > budget {
        // (class, how long unseen, bytes freed): the greatest goes first.
        let next = items
            .iter()
            .enumerate()
            .filter(|(i, item)| target[*i] < coarsest(item))
            .map(|(i, item)| {
                let at = target[i] as usize;
                let freed = item.bytes[at] - item.bytes[at + 1];
                let (class, unseen) = match needed[i] {
                    None => (
                        2,
                        item.need
                            .map_or(Duration::MAX, |(_, seen)| now.duration_since(seen)),
                    ),
                    Some(level) if target[i] < level => (1, Duration::ZERO),
                    Some(_) => (0, Duration::ZERO),
                };
                ((class, unseen, freed), i)
            })
            .max();
        let Some(((_, _, freed), i)) = next else {
            break;
        };
        target[i] += 1;
        total -= freed;
    }
    target
}

#[cfg(test)]
mod tests {
    use super::*;

    const BYTES: [u64; 3] = [1600, 400, 100];

    fn item(base: u32, need: Option<(u32, Instant)>) -> Item<'static> {
        Item {
            bytes: &BYTES,
            base,
            need,
        }
    }

    #[test]
    fn nothing_is_made_coarser_while_everything_fits() {
        let now = Instant::now();
        let items = [item(0, None), item(0, Some((2, now)))];
        assert_eq!(plan(&items, 0, now), [0, 0]);
        assert_eq!(plan(&items, 3200, now), [0, 0]);
    }

    #[test]
    fn what_is_not_drawn_makes_room_first_and_keeps_its_coarse_tier() {
        let now = Instant::now() + HOLD * 3;
        // One drawn near, one not drawn lately, one never.
        let items = [
            item(2, Some((0, now))),
            item(0, Some((0, now - HOLD * 2))),
            item(0, None),
        ];
        assert_eq!(plan(&items, 1800, now), [0, 2, 2]);
    }

    #[test]
    fn under_pressure_the_margin_goes_before_what_is_sampled() {
        let now = Instant::now();
        let items = [item(2, Some((1, now))), item(2, Some((1, now)))];
        assert_eq!(plan(&items, 3200, now), [0, 0], "a level to spare");
        assert_eq!(plan(&items, 800, now), [1, 1]);
    }

    #[test]
    fn the_coarse_tiers_stay_past_the_budget() {
        let now = Instant::now();
        let items = [item(0, Some((0, now))), item(0, None)];
        assert_eq!(plan(&items, 1, now), [2, 2]);
    }

    #[test]
    fn the_level_follows_the_size_on_screen() {
        assert_eq!(sampled_level(256, 512, -0.75), 0);
        assert_eq!(sampled_level(256, 64, -0.75), 1);
        assert_eq!(sampled_level(256, 8, 0.0), 5);
    }

    #[test]
    fn a_finer_level_is_held_for_a_while() {
        let start = Instant::now();
        let mut need = None;
        observe(&mut need, 1, start);
        observe(&mut need, 3, start + HOLD / 2);
        assert_eq!(need, Some((1, start)));
        observe(&mut need, 3, start + HOLD * 2);
        assert_eq!(need.map(|n| n.0), Some(3));
    }
}
