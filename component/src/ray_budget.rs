//! Which static meshes keep a ray structure when all of them together would take more video memory
//! than the project allows (`helio_pass_mesh_rays::RAY_TRACING`'s `structure_memory_mb`). No GPU.
//!
//! **One limit a device.** The structures are shared by the device's scenes ([`crate::shared_blas`]),
//! so each scene says what it wants ([`RayBudget::publish`]) and all are decided together. Scenes that
//! name different limits get the smallest.
//!
//! **What goes.** A structure is worth the largest angle one of its instances spans from the eye of
//! any scene: not the distance, because a mountain far away covers more of a reflection than a pebble
//! nearby. The most important ones that fit are kept, and one that does not fit is passed over for
//! smaller ones behind it. Alone that lets one huge mesh push out dozens of others, so a second choice
//! takes those over half the limit last ([`Order::HugeLast`]), and the choice whose meshes cover more of
//! the view in all (the squares of their angles) is the plan. A mesh that is left out is in no
//! reflection, ray-traced shadow or bounced light.
//!
//! **No flicker.** A kept structure counts for [`KEPT`] times its angle, in both choices and between
//! them, and a size once known is remembered while the structure is wanted. A plan made again from the
//! same wants is therefore the same plan.
//!
//! **Sizes.** What a structure takes is known once it is compacted. Until then it is estimated from
//! its triangles, at the rate of those that are known.

use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::time::{Duration, Instant};

/// How much more a kept structure counts than one that is left out.
const KEPT: f64 = 1.25;
/// Bytes a triangle takes while no size is known.
const BYTES_PER_TRIANGLE: f64 = 64.0;
/// How long builds wait for memory that dropped structures free, once nothing else will free any.
const PATIENCE: Duration = Duration::from_secs(1);

/// What a scene wants of a structure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Want {
    /// The largest angle an instance spans, radians. Infinite: it is always kept.
    pub(crate) importance: f64,
    pub(crate) triangles: u64,
}

/// Which structures are taken first ([`RayBudget`]'s module doc).
#[derive(Clone, Copy)]
enum Order {
    /// Those that span the largest angle.
    Largest,
    /// The same, but the structures that take over half the limit come after all others.
    HugeLast,
}

/// A structure a plan decides about.
struct Candidate<K> {
    key: K,
    want: Want,
    /// The angle it spans, more if it is kept already.
    worth: f64,
    bytes: Option<u64>,
    takes: u64,
}

/// Which of `of` are kept under `limit` bytes when taken in `order`, and how much of the view they cover.
fn choose<K>(of: &[Candidate<K>], limit: u64, order: Order) -> (Vec<bool>, f64) {
    let goes_last = |one: &Candidate<K>| match order {
        Order::Largest => false,
        Order::HugeLast => one.takes > limit / 2,
    };
    let mut ranked: Vec<usize> = (0..of.len()).collect();
    ranked.sort_by(|&a, &b| {
        let (a, b) = (&of[a], &of[b]);
        let last = goes_last(a).cmp(&goes_last(b));
        last.then(b.worth.total_cmp(&a.worth))
    });
    let (mut kept, mut covered, mut taken) = (vec![false; of.len()], 0.0, 0u64);
    // What must stay is in every choice, so it says nothing between them.
    for (at, one) in of.iter().enumerate() {
        if one.worth == f64::INFINITY {
            kept[at] = true;
            taken = taken.saturating_add(one.takes);
        }
    }
    for at in ranked {
        let one = &of[at];
        if !kept[at] && taken.saturating_add(one.takes) <= limit {
            kept[at] = true;
            taken = taken.saturating_add(one.takes);
            covered += one.worth * one.worth;
        }
    }
    (kept, covered)
}

struct Planned {
    /// Its size, once known.
    bytes: Option<u64>,
    triangles: u64,
    kept: bool,
}

/// What the last plan left out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LeftOut {
    pub(crate) structures: u64,
    pub(crate) bytes: u64,
}

/// See the module doc. `K` names a structure.
pub(crate) struct RayBudget<K> {
    /// Each scene's limit in bytes and what it wants.
    scenes: HashMap<u64, (u64, HashMap<K, Want>)>,
    planned: HashMap<K, Planned>,
    left_out: LeftOut,
    generation: u64,
    /// The manager's builds and compactions the last plan knew of; `None`: there is none.
    work: Option<u64>,
    bytes_per_triangle: f64,
    /// Since when a build waits for memory.
    full_since: Option<Instant>,
    /// The scenes that held a build back in their last frame.
    waiting: HashSet<u64>,
}

impl<K> Default for RayBudget<K> {
    fn default() -> Self {
        Self {
            scenes: HashMap::new(),
            planned: HashMap::new(),
            left_out: LeftOut::default(),
            generation: 0,
            work: None,
            bytes_per_triangle: BYTES_PER_TRIANGLE,
            full_since: None,
            waiting: HashSet::new(),
        }
    }
}

impl<K: Clone + Eq + Hash> RayBudget<K> {
    /// The limit in force, in bytes.
    pub(crate) fn limit(&self) -> Option<u64> {
        self.scenes.values().map(|(limit, _)| *limit).min()
    }

    /// Changes whenever another set of structures is left out.
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    pub(crate) fn leaves_out(&self, key: &K) -> bool {
        self.planned.get(key).is_some_and(|planned| !planned.kept)
    }

    pub(crate) fn left_out(&self) -> LeftOut {
        self.left_out
    }

    /// Whether structures were built or compacted since the last plan (`work`: how many ever were),
    /// so that a plan would know more sizes.
    pub(crate) fn is_stale(&self, work: u64) -> bool {
        self.work != Some(work)
    }

    /// `scene` wants `wants`, under `limit` bytes for all scenes: decides again. `size` is what a
    /// structure is known to take, `work` as in [`Self::is_stale`].
    pub(crate) fn publish(
        &mut self,
        scene: u64,
        limit: u64,
        wants: HashMap<K, Want>,
        work: u64,
        size: impl Fn(&K) -> Option<u64>,
    ) {
        self.scenes.insert(scene, (limit, wants));
        self.work = Some(work);
        self.plan(size);
    }

    /// `scene` wants nothing any more. The next plan of another one gives what that frees.
    pub(crate) fn withdraw(&mut self, scene: u64) {
        self.waiting.remove(&scene);
        if self.scenes.remove(&scene).is_none() {
            return;
        }
        self.work = None;
        if self.scenes.is_empty() {
            *self = Self {
                generation: self.generation + 1,
                ..Self::default()
            };
        }
    }

    fn plan(&mut self, size: impl Fn(&K) -> Option<u64>) {
        let Some(limit) = self.limit() else {
            return;
        };
        let mut wants: HashMap<&K, Want> = HashMap::new();
        for (key, want) in self.scenes.values().flat_map(|(_, wants)| wants) {
            let all = wants.entry(key).or_insert(*want);
            all.importance = all.importance.max(want.importance);
        }
        let mut of = Vec::with_capacity(wants.len());
        let (mut known_bytes, mut known_triangles) = (0u64, 0u64);
        for (key, want) in wants {
            let before = self.planned.get(key);
            let bytes = size(key).or_else(|| before.and_then(|planned| planned.bytes));
            if let Some(bytes) = bytes {
                known_bytes += bytes;
                known_triangles += want.triangles;
            }
            let kept = before.is_some_and(|planned| planned.kept);
            of.push(Candidate {
                key: key.clone(),
                want,
                worth: want.importance * if kept { KEPT } else { 1.0 },
                bytes,
                takes: 0,
            });
        }
        if known_triangles > 0 {
            self.bytes_per_triangle = known_bytes as f64 / known_triangles as f64;
        }
        for one in &mut of {
            one.takes = one.bytes.unwrap_or_else(|| self.guess(one.want.triangles));
        }
        let (largest, huge_last) = (
            choose(&of, limit, Order::Largest),
            choose(&of, limit, Order::HugeLast),
        );
        let kept = if huge_last.1 > largest.1 {
            huge_last.0
        } else {
            largest.0
        };
        let gone = |planned: &HashMap<K, Planned>| -> HashSet<K> {
            let left_out = planned.iter().filter(|(_, planned)| !planned.kept);
            left_out.map(|(key, _)| key.clone()).collect()
        };
        let before = gone(&self.planned);
        self.planned.clear();
        self.left_out = LeftOut::default();
        for (one, kept) in of.into_iter().zip(kept) {
            if !kept {
                self.left_out.structures += 1;
                self.left_out.bytes += one.takes;
            }
            let (bytes, triangles) = (one.bytes, one.want.triangles);
            self.planned.insert(
                one.key,
                Planned {
                    bytes,
                    triangles,
                    kept,
                },
            );
        }
        if gone(&self.planned) != before {
            self.generation += 1;
        }
    }

    fn guess(&self, triangles: u64) -> u64 {
        (triangles as f64 * self.bytes_per_triangle) as u64
    }

    /// Whether building `key` has to wait at `now`: beside the `held` bytes it would be over the
    /// limit, and some of those will go. `settling`: structures shrink, or a plan is due.
    /// Once nothing is on its way out the plan is trusted, so no build waits for ever.
    pub(crate) fn is_full(
        &mut self,
        key: &K,
        triangles: u64,
        held: u64,
        settling: bool,
        now: Instant,
    ) -> bool {
        let known = self.planned.get(key);
        let takes = known
            .and_then(|planned| planned.bytes)
            .unwrap_or_else(|| self.guess(known.map_or(triangles, |planned| planned.triangles)));
        if self
            .limit()
            .is_none_or(|limit| held.saturating_add(takes) <= limit)
        {
            self.full_since = None;
            return false;
        }
        let since = *self.full_since.get_or_insert(now);
        settling || now.saturating_duration_since(since) < PATIENCE
    }

    /// Whether `scene` held a build back for memory, as of its last frame's builds. Not read
    /// off [`Self::is_full`]: a queue that empties while waiting never asks it again.
    pub(crate) fn waits(&mut self, scene: u64, waits: bool) {
        if waits {
            self.waiting.insert(scene);
        } else {
            self.waiting.remove(&scene);
        }
    }

    /// Whether a build waits for memory: structures kept in case they are wanted again go now.
    pub(crate) fn is_waiting(&self) -> bool {
        !self.waiting.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wants(of: &[(u32, f64)]) -> HashMap<u32, Want> {
        of.iter()
            .map(|&(key, importance)| {
                let triangles = 10;
                (
                    key,
                    Want {
                        importance,
                        triangles,
                    },
                )
            })
            .collect()
    }

    fn left_out(budget: &RayBudget<u32>, keys: u32) -> Vec<u32> {
        (0..keys).filter(|key| budget.leaves_out(key)).collect()
    }

    #[test]
    fn what_looks_smallest_is_left_out_and_smaller_structures_fill_the_rest() {
        let mut budget = RayBudget::default();
        let sizes = [40u64, 50, 30, 10, 5];
        let of = wants(&[(0, 0.5), (1, 0.4), (2, 0.3), (3, 0.2), (4, 0.1)]);
        budget.publish(1, 100, of, 0, |key| Some(sizes[*key as usize]));
        // 40 + 50, then 30 does not fit, 10 does, and nothing is left for 5.
        assert_eq!(left_out(&budget, 5), [2, 4]);
        let expected = LeftOut {
            structures: 2,
            bytes: 35,
        };
        assert_eq!(budget.left_out(), expected);
        assert!(!budget.leaves_out(&9), "unknown: not decided yet");
    }

    /// The angles and sizes of two real levels, thinned out.
    #[test]
    fn a_huge_structure_goes_for_many_others_but_a_detailed_one_that_looks_large_stays() {
        let plan = |of: &[(f64, u64, u32)], limit| {
            let mut wants = HashMap::new();
            let mut sizes = Vec::new();
            for &(importance, bytes, count) in of {
                for _ in 0..count {
                    let want = Want {
                        importance,
                        triangles: bytes,
                    };
                    wants.insert(sizes.len() as u32, want);
                    sizes.push(bytes);
                }
            }
            let mut budget = RayBudget::default();
            let mut plan = |work| {
                budget.publish(1, limit, wants.clone(), work, |key| {
                    Some(sizes[*key as usize])
                });
                left_out(&budget, sizes.len() as u32)
            };
            let first = plan(0);
            assert_eq!(plan(1), first, "it settles at once");
            first
        };
        // Ivy that takes half of all, 50 meshes that look larger or like it, and 64 smaller ones.
        let ivy = [(1.55, 99_700, 1), (1.6, 960, 50), (0.29, 780, 64)];
        assert_eq!(plan(&ivy, 147_000), [0]);
        // Alone in the view but for pebbles, it stays.
        let gone = plan(&[(1.55, 99_700, 1), (0.02, 780, 64)], 100_000);
        assert_eq!(gone.len(), 64);
        assert!(!gone.contains(&0));
        // A pyramid four times as detailed as the trees around it.
        let trees = [(1.09, 7_790, 1), (1.5, 1_900, 30), (0.4, 1_900, 50)];
        assert!(!plan(&trees, 87_000).contains(&0));
    }

    #[test]
    fn a_plan_made_again_is_the_same_and_a_threshold_does_not_flicker() {
        let mut budget = RayBudget::default();
        let publish = |budget: &mut RayBudget<u32>, first, second| {
            budget.publish(1, 10, wants(&[(0, first), (1, second)]), 0, |_| Some(10));
        };
        publish(&mut budget, 0.30, 0.29);
        assert_eq!(left_out(&budget, 2), [1]);
        let generation = budget.generation();
        for step in 0..10 {
            let wobble = 0.29 + 0.03 * f64::from(step % 2);
            publish(&mut budget, 0.30, wobble);
        }
        assert_eq!(budget.generation(), generation, "it flickered");
        publish(&mut budget, 0.30, 0.40);
        assert_eq!(left_out(&budget, 2), [0], "clearly larger now");
        assert_eq!(budget.generation(), generation + 1);
    }

    #[test]
    fn scenes_share_one_limit_and_a_mesh_counts_for_the_eye_nearest_to_it() {
        let mut budget = RayBudget::default();
        budget.publish(1, 30, wants(&[(0, 0.5), (1, 0.1)]), 0, |_| Some(10));
        budget.publish(2, 20, wants(&[(1, 0.9), (2, 0.2)]), 0, |_| Some(10));
        assert_eq!(budget.limit(), Some(20), "the smallest");
        assert_eq!(left_out(&budget, 3), [2]);
        budget.withdraw(1);
        assert!(budget.is_stale(0), "what it freed is there to give");
        budget.publish(2, 20, wants(&[(1, 0.9), (2, 0.2)]), 0, |_| Some(10));
        assert_eq!(left_out(&budget, 3), [0u32; 0]);
        let generation = budget.generation();
        budget.withdraw(2);
        assert_eq!(budget.limit(), None);
        assert_ne!(budget.generation(), generation);
    }

    /// Estimates are too low: once the sizes are known the least important goes, and as its size is
    /// remembered it does not come back only to go again.
    #[test]
    fn a_size_once_known_is_remembered() {
        let mut budget = RayBudget::default();
        let of = || wants(&[(0, 0.5), (1, 0.1)]);
        budget.publish(1, 1500, of(), 0, |_| None);
        assert_eq!(
            left_out(&budget, 2),
            [0u32; 0],
            "640 each, as far as is known"
        );
        budget.publish(1, 1500, of(), 2, |_| Some(1000));
        assert_eq!(left_out(&budget, 2), [1]);
        let generation = budget.generation();
        budget.publish(1, 1500, of(), 2, |key| (*key == 0).then_some(1000));
        assert_eq!(budget.generation(), generation);
    }

    #[test]
    fn what_must_stay_stays_whatever_it_takes() {
        let mut budget = RayBudget::default();
        let of = wants(&[(0, f64::INFINITY), (1, f64::INFINITY), (2, 3.0)]);
        budget.publish(1, 10, of, 0, |_| Some(10));
        assert_eq!(left_out(&budget, 3), [2]);
    }

    #[test]
    fn builds_wait_while_memory_is_on_its_way_out_and_never_for_ever() {
        let mut budget = RayBudget::default();
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        assert!(!budget.is_full(&0, 10, u64::MAX, true, start), "no limit");
        budget.publish(1, 100, wants(&[(0, 1.0)]), 0, |_| Some(60));
        assert!(!budget.is_full(&0, 10, 40, true, start));
        assert!(budget.is_full(&0, 10, 41, true, at(0)));
        assert!(budget.is_full(&0, 10, 41, true, at(5000)), "still settling");
        assert!(
            !budget.is_full(&0, 10, 41, false, at(5001)),
            "nothing will go"
        );
        assert!(!budget.is_full(&0, 10, 40, false, at(5002)));
        assert!(budget.is_full(&0, 10, 41, false, at(5003)), "it waits anew");
    }

    #[test]
    fn a_scene_stops_waiting_once_it_holds_nothing_back() {
        let mut budget = RayBudget::<u32>::default();
        assert!(!budget.is_waiting());
        budget.waits(1, true);
        budget.waits(2, true);
        // Its queue emptied, with no other `is_full` call to say so.
        budget.waits(1, false);
        assert!(budget.is_waiting(), "the other still does");
        budget.waits(2, false);
        assert!(!budget.is_waiting());
        budget.waits(2, true);
        budget.withdraw(2);
        assert!(!budget.is_waiting(), "it is gone, planned or not");
    }
}
