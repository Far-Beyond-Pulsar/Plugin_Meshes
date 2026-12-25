//! "Coarser When Memory Is Full": while the views need more pages than the pool
//! may hold, the error every mesh may show rises, the same for all, until what
//! they need fits, and falls again when there is room. Without it the pool
//! serves the largest errors first and the rest stays as coarse as it is.
//!
//! The readback says for every page how far its error is over the threshold
//! ([`crate::feedback`]), so the threshold that fits is read off, not searched.

use crate::feedback::{class_error, CLASSES, CLASS_NEEDED};

/// The share of the limit the wanted pages may fill at the raised threshold:
/// a view that moves needs some room.
const FILL: f32 = 0.95;
/// And under which it may fall again.
const FILL_AGAIN: f32 = 0.85;
/// Pages gained by a step down where nothing was loaded ahead to count them: at
/// the most, as many as a surface has more triangles at that error. Less, and
/// the threshold would go down and up again for ever.
const STEP_GROWTH: f32 = 2.0;
/// Half an octave, the step down.
const STEP: f32 = std::f32::consts::SQRT_2;
/// Updates from a settled threshold until its readbacks are believed: older
/// ones, still on their way, count against the threshold before it.
const SETTLE: u32 = 8;
/// The longest wait before it falls: doubled whenever a fall had to be taken
/// back, so that a view on the edge is not tried again and again.
const PATIENCE: u32 = 1024;
/// The largest change of the threshold in one update, up and down. It falls
/// slowly: detail then arrives as it is asked for.
const RISE: f32 = 1.0905; // An octave in 8 updates.
const FALL: f32 = 0.9892; // An octave in 64.

/// Pages wanted by error class, root pages left out.
pub type Demand = [u32; CLASSES as usize];

/// What the threshold is multiplied by.
#[derive(Clone, Copy, Debug)]
pub struct Pressure {
    raise: f32,
    target: f32,
    settled: u32,
    /// Settled updates before the next fall, and whether the last change was one.
    patience: u32,
    fell: bool,
}

impl Default for Pressure {
    fn default() -> Self {
        Self {
            raise: 1.0,
            target: 1.0,
            settled: 0,
            patience: SETTLE,
            fell: false,
        }
    }
}

impl Pressure {
    /// The factor on the asked-for error, 1 or more.
    pub fn raise(&self) -> f32 {
        self.raise
    }

    /// One streaming step. `demand` is the last readback's, `roots` the root
    /// pages, `limit` the pages the pool may hold; the factor never passes
    /// `most` (1: off).
    pub fn step(&mut self, demand: &Demand, roots: u32, limit: u32, most: f32) {
        let most = most.max(1.0);
        self.target = self.target.min(most);
        if self.raise == self.target {
            self.settled += 1;
            if self.settled > SETTLE {
                let aim = self.aim(demand, roots, limit).clamp(1.0, most);
                if aim > self.raise {
                    self.patience = if self.fell {
                        (self.patience * 2).min(PATIENCE)
                    } else {
                        SETTLE
                    };
                    self.fell = false;
                    self.target = aim;
                } else if aim < self.raise && self.settled > self.patience {
                    self.fell = true;
                    self.target = aim;
                }
            }
        }
        if self.raise != self.target {
            self.settled = 0;
            let factor = (self.target / self.raise).clamp(FALL, RISE);
            self.raise *= factor;
            if (self.target / self.raise - 1.0).abs() < 1.0e-3 {
                self.raise = self.target;
            }
        }
    }

    fn aim(&self, demand: &Demand, roots: u32, limit: u32) -> f32 {
        let room = |fill: f32| (limit as f32 * fill - roots as f32).max(0.0);
        let over = |class: u8| demand[usize::from(class)..].iter().sum::<u32>() as f32;
        if over(CLASS_NEEDED) > room(1.0) {
            // The smallest class whose pages all fit; the last holds everything above it.
            let class = (CLASS_NEEDED + 1..CLASSES as u8)
                .find(|&class| over(class) <= room(FILL))
                .unwrap_or(CLASSES as u8 - 1);
            return self.raise * class_error(class);
        }
        let lower = over(0).max(over(CLASS_NEEDED) * STEP_GROWTH);
        if self.raise > 1.0 && lower <= room(FILL_AGAIN) {
            return self.raise / STEP;
        }
        self.raise
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feedback::error_class;

    /// Pages with the error each shows without it, as a multiple of the asked-for one: a view of a
    /// deep hierarchy, `count` pages, four times fewer at twice the error.
    fn view(count: u32) -> Vec<f32> {
        (0..count)
            .map(|i| 1.0 / ((i as f32 + 0.5) / count as f32).sqrt())
            .collect()
    }

    /// Run `steps` updates with readbacks three updates late; returns every factor.
    fn run(
        p: &mut Pressure,
        pages: &[f32],
        limit: u32,
        most: f32,
        prefetch: f32,
        steps: usize,
    ) -> Vec<f32> {
        let mut late = vec![[0; CLASSES as usize]; 3];
        (0..steps)
            .map(|_| {
                let mut demand = [0; CLASSES as usize];
                for &error in pages {
                    let ratio = error / p.raise();
                    if ratio * prefetch > 1.0 {
                        demand[usize::from(error_class(ratio))] += 1;
                    }
                }
                late.push(demand);
                p.step(&late.remove(0), 100, limit, most);
                p.raise()
            })
            .collect()
    }

    fn needed(pages: &[f32], raise: f32) -> usize {
        pages.iter().filter(|&&e| e > raise).count()
    }

    #[test]
    fn a_view_that_fits_is_never_coarser() {
        let mut p = Pressure::default();
        assert!(run(&mut p, &view(3000), 4096, 12.0, 2.0, 300)
            .iter()
            .all(|&r| r == 1.0));
    }

    #[test]
    fn a_view_too_large_settles_at_an_error_that_fits_and_stays_there() {
        for prefetch in [1.0, 2.0] {
            let (mut p, pages) = (Pressure::default(), view(20_000));
            let raises = run(&mut p, &pages, 4096, 12.0, prefetch, 400);
            let last = p.raise();
            assert!(needed(&pages, last) + 100 <= 4096, "{last}");
            assert!(
                needed(&pages, last / 2.0) > 4096,
                "no coarser than it has to be: {last}"
            );
            assert!(
                raises[40..].iter().all(|&r| r == last),
                "settled within 40 updates, prefetch {prefetch}"
            );
        }
    }

    #[test]
    fn a_fall_that_does_not_fit_is_tried_less_and_less() {
        // Nothing below the threshold is counted, and one step down brings ten times the pages.
        let mut pages = vec![4.0; 1000];
        pages.extend(vec![2.5; 9000]);
        let mut p = Pressure::default();
        let raises = run(&mut p, &pages, 4096, 12.0, 1.0, 8000);
        let falls = |r: &[f32]| r.windows(2).filter(|w| w[1] < w[0]).count();
        let (early, late) = raises.split_at(4000);
        assert!(
            falls(late) * 20 < 4000,
            "falling most of the time: {}",
            falls(late)
        );
        assert!(falls(late) <= falls(early));
    }

    #[test]
    fn it_returns_when_there_is_room_and_never_passes_its_bound() {
        let mut p = Pressure::default();
        run(&mut p, &view(20_000), 4096, 12.0, 2.0, 200);
        assert!(p.raise() > 2.0);
        run(&mut p, &view(1500), 4096, 12.0, 2.0, 800);
        assert_eq!(p.raise(), 1.0);
        let raises = run(&mut p, &view(400_000), 4096, 3.0, 2.0, 200);
        assert_eq!(raises.last(), Some(&3.0));
        assert!(raises.iter().all(|&r| r <= 3.0));
        run(&mut p, &view(400_000), 4096, 1.0, 2.0, 400);
        assert_eq!(p.raise(), 1.0, "switched off");
    }
}
