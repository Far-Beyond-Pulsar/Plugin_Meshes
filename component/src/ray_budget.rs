//! Which static meshes keep a ray structure when all of them together would take more video memory
//! than the project allows (`helio_pass_mesh_rays::RAY_TRACING`'s `structure_memory_mb`). No GPU.
//!
//! **One limit a device.** The structures are shared by the device's scenes ([`crate::shared_blas`]),
//! so each scene says what it wants ([`RayBudget::publish`]) and all are decided together. Scenes that
//! name different limits get the smallest.
//!
//! **What goes.** A structure is worth the largest angle one of its instances spans from the eye of
//! any scene: not the distance, because a mountain far away covers more of a reflection than a pebble
//! nearby. Those that cover the most of the view for the memory they take are kept ([`rank`]), so that
//! one huge mesh does not push out dozens of small ones. One that does not fit is passed over for
//! smaller ones behind it. A mesh that is left out is in no reflection, ray-traced shadow or bounced
//! light.
//!
//! **No flicker.** A kept structure counts for [`KEPT`] times its rank, and a size once known is
//! remembered while the structure is wanted. A plan made again from the same wants is therefore the
//! same plan.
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

/// Which structures are kept first: the share of the view its largest instance covers (the square of
/// its angle) for each triangle. Of triangles, not bytes: those are known before it is built, so the
/// order does not change while a level loads.
fn rank(want: Want) -> f64 {
    // COMPARISON ONLY, never merged: PULSAR_RAY_RANK = angle | linear | square.
    static ORDER: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let order = ORDER.get_or_init(|| std::env::var("PULSAR_RAY_RANK").unwrap_or_default());
    let triangles = want.triangles.max(1) as f64;
    match order.as_str() {
        "angle" => want.importance,
        "linear" => want.importance / triangles,
        _ => want.importance * want.importance / triangles,
    }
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
        let mut ranked = Vec::with_capacity(wants.len());
        let (mut known_bytes, mut known_triangles) = (0u64, 0u64);
        for (key, want) in wants {
            let before = self.planned.get(key);
            let bytes = size(key).or_else(|| before.and_then(|planned| planned.bytes));
            if let Some(bytes) = bytes {
                known_bytes += bytes;
                known_triangles += want.triangles;
            }
            let kept = before.is_some_and(|planned| planned.kept);
            let rank = rank(want) * if kept { KEPT } else { 1.0 };
            ranked.push((rank, want, bytes, key.clone()));
        }
        if known_triangles > 0 {
            self.bytes_per_triangle = known_bytes as f64 / known_triangles as f64;
        }
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        let gone = |planned: &HashMap<K, Planned>| -> HashSet<K> {
            let left_out = planned.iter().filter(|(_, planned)| !planned.kept);
            left_out.map(|(key, _)| key.clone()).collect()
        };
        let before = gone(&self.planned);
        self.planned.clear();
        self.left_out = LeftOut::default();
        let mut taken = 0u64;
        for (_, want, bytes, key) in ranked {
            let takes = bytes.unwrap_or_else(|| self.guess(want.triangles));
            let kept = want.importance == f64::INFINITY || taken.saturating_add(takes) <= limit;
            if kept {
                taken = taken.saturating_add(takes);
            } else {
                self.left_out.structures += 1;
                self.left_out.bytes += takes;
            }
            let triangles = want.triangles;
            self.planned.insert(
                key,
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

    /// Whether a build waits for memory: structures kept in case they are wanted again go now.
    pub(crate) fn is_waiting(&self) -> bool {
        self.full_since.is_some()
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

    #[test]
    fn one_huge_structure_does_not_push_out_many_small_ones() {
        let mut budget = RayBudget::default();
        let want = |importance, triangles| Want {
            importance,
            triangles,
        };
        // The first looks largest and takes as much as twenty of the others.
        let mut of: HashMap<u32, Want> = (1..=20).map(|key| (key, want(0.5, 10))).collect();
        of.insert(0, want(1.5, 200));
        let bytes = |key: &u32| Some(if *key == 0 { 200 } else { 10 });
        budget.publish(1, 300, of.clone(), 0, bytes);
        assert_eq!(left_out(&budget, 21), [0]);
        // A light one that looks large goes before heavy ones that look small.
        of.insert(0, want(1.5, 50));
        budget.publish(1, 50, of, 0, |key| Some(if *key == 0 { 50 } else { 10 }));
        assert!(!budget.leaves_out(&0));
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
        assert!(!budget.is_waiting());
        assert!(budget.is_full(&0, 10, 41, true, at(0)));
        assert!(budget.is_waiting());
        assert!(budget.is_full(&0, 10, 41, true, at(5000)), "still settling");
        assert!(
            !budget.is_full(&0, 10, 41, false, at(5001)),
            "nothing will go"
        );
        assert!(!budget.is_full(&0, 10, 40, false, at(5002)));
        assert!(budget.is_full(&0, 10, 41, false, at(5003)), "it waits anew");
    }
}
