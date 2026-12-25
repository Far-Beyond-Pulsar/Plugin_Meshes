//! Several builds at once under a memory budget.

use std::sync::{Condvar, Mutex};

/// About the most memory [`crate::build_vgeo`] holds for a mesh of this size,
/// its input and the finished file included. Measured (`examples/cook_meshes.rs`)
/// and rounded up; it bounds how many builds run together, not a build.
pub fn build_memory(triangles: usize, vertices: usize) -> u64 {
    (64 << 20) + 560 * triangles as u64 + 110 * vertices as u64
}

/// Runs `job(i)` for every cost in `costs`, at most `at_once` together and
/// never with more than `budget` between those running: the largest that still
/// fits first. Returns the jobs that alone cost more than the budget; they do
/// not run.
pub fn run_within(
    costs: &[u64],
    budget: u64,
    at_once: usize,
    job: impl Fn(usize) + Sync,
) -> Vec<usize> {
    let mut waiting: Vec<usize> = (0..costs.len()).filter(|&i| costs[i] <= budget).collect();
    waiting.sort_by_key(|&i| (std::cmp::Reverse(costs[i]), i));
    let threads = at_once.clamp(1, waiting.len().max(1));
    // What waits, and what the running jobs cost.
    let state = Mutex::new((waiting, 0u64));
    let freed = Condvar::new();
    let lock = || state.lock().unwrap_or_else(|e| e.into_inner());
    // Gives the cost back when the job ends, by a panic too.
    struct Held<F: Fn()>(F);
    impl<F: Fn()> Drop for Held<F> {
        fn drop(&mut self) {
            (self.0)();
        }
    }
    let work = || loop {
        let mut now = lock();
        let i = loop {
            if now.0.is_empty() {
                return;
            }
            let free = budget - now.1;
            if let Some(at) = now.0.iter().position(|&i| costs[i] <= free) {
                break now.0.remove(at);
            }
            now = freed.wait(now).unwrap_or_else(|e| e.into_inner());
        };
        now.1 += costs[i];
        drop(now);
        let _held = Held(|| {
            lock().1 -= costs[i];
            freed.notify_all();
        });
        job(i);
    };
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(work);
        }
    });
    (0..costs.len()).filter(|&i| costs[i] > budget).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    #[test]
    fn jobs_stay_within_the_budget_and_run_once() {
        let costs: Vec<u64> = (0..200).map(|i| (i * 37) % 101 + 1).chain([500]).collect();
        let budget = 250;
        let (held, most) = (AtomicU64::new(0), AtomicU64::new(0));
        let runs: Vec<AtomicUsize> = costs.iter().map(|_| AtomicUsize::new(0)).collect();
        let too_large = run_within(&costs, budget, 16, |i| {
            most.fetch_max(
                held.fetch_add(costs[i], Ordering::SeqCst) + costs[i],
                Ordering::SeqCst,
            );
            std::thread::sleep(std::time::Duration::from_micros(200));
            held.fetch_sub(costs[i], Ordering::SeqCst);
            runs[i].fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(too_large, [200]);
        assert!(runs[..200].iter().all(|r| r.load(Ordering::SeqCst) == 1));
        assert_eq!(runs[200].load(Ordering::SeqCst), 0);
        let most = most.into_inner();
        assert!(most <= budget && most > budget / 2, "{most} of {budget}");
    }

    #[test]
    fn the_largest_goes_first() {
        let order = Mutex::new(Vec::new());
        run_within(&[3, 9, 1, 7], 100, 1, |i| order.lock().unwrap().push(i));
        assert_eq!(order.into_inner().unwrap(), [1, 3, 0, 2]);
    }
}
