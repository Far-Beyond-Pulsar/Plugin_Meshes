//! Static mesh BLASes shared by every ray-traced scene ([`crate::ray_scene`]) on a device.
//!
//! A static mesh's BLAS depends only on its geometry and its sections' opacity, so split
//! viewports of one level (or of levels sharing meshes) hold one. Each scene keeps its own TLAS.
//! Deforming and skinned BLASes stay with their scene.
//!
//! **Ownership.** As the impostor atlases: a weak registry by device, so a lost device's
//! structures go with the scenes that held them. A scene [`acquire`](SharedBlases::acquire)s a
//! structure once per geometry it traces and releases it when the last of its meshes leaves (or
//! the scene is dropped); the last scene's release frees it.
//!
//! **Order.** A scene's builds of a frame are recorded into one encoder of their own
//! ([`SharedInner::record`]) and submitted before any reads [`SharedState::Built`]
//! ([`SharedInner::submit`]), all under one lock. A TLAS only takes built structures, so whatever
//! scene builds one, a TLAS build that takes it is submitted after it. A scene that goes away
//! before building what it asked for leaves it [`SharedState::Pending`], and the next scene that
//! wants it builds it from its own pools.
//!
//! **Memory.** What all of them may take together, and which are left out for it, is decided here
//! for the device ([`RayBudget`]); each scene then stops tracing those.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::Instant;

use helio_core::{BlasManager, SHARED_BLAS_ID};

use crate::cut_out_micromaps::{CutOut, Micromaps};
use crate::ray_budget::{RayBudget, Want};

/// What one BLAS is: the loaded geometry, each traced section's first index, index count and
/// opacity, and what decides the parts of each that is a cut-out (empty: of none).
pub(crate) type SharedKey = (u128, Arc<[(u32, u32, bool)]>, Arc<[Option<CutOut>]>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SharedState {
    /// Asked for, not built yet.
    Pending,
    /// Built, its build submitted.
    Built,
    /// Its geometry could not be built.
    Failed,
}

struct Held {
    id: u64,
    users: u32,
    state: SharedState,
}

/// Who holds which shared structure. No GPU.
pub(crate) struct Ledger<K> {
    held: HashMap<K, Held>,
    next: u64,
    /// Recorded and not yet submitted.
    recorded: Vec<K>,
}

impl<K> Default for Ledger<K> {
    fn default() -> Self {
        Self {
            held: HashMap::new(),
            next: 0,
            recorded: Vec::new(),
        }
    }
}

impl<K: Clone + Eq + Hash> Ledger<K> {
    /// One more user of `key`; its id. An id is never given out twice.
    pub(crate) fn acquire(&mut self, key: &K) -> u64 {
        if let Some(held) = self.held.get_mut(key) {
            held.users += 1;
            return held.id;
        }
        let id = SHARED_BLAS_ID | self.next;
        self.next += 1;
        self.held.insert(
            key.clone(),
            Held {
                id,
                users: 1,
                state: SharedState::Pending,
            },
        );
        id
    }

    /// One user of `key` less. The id of the structure to free, when that was the last.
    pub(crate) fn release(&mut self, key: &K) -> Option<u64> {
        let held = self.held.get_mut(key)?;
        held.users -= 1;
        if held.users > 0 {
            return None;
        }
        self.held.remove(key).map(|held| held.id)
    }

    pub(crate) fn state(&self, key: &K) -> Option<SharedState> {
        self.held.get(key).map(|held| held.state)
    }

    fn id(&self, key: &K) -> Option<u64> {
        self.held.get(key).map(|held| held.id)
    }

    /// Records `key`'s build (by its id) with `build`. It reads built only after
    /// [`Self::commit`].
    pub(crate) fn record(
        &mut self,
        key: &K,
        build: impl FnOnce(u64) -> Result<(), String>,
    ) -> Result<(), String> {
        let Some(held) = self.held.get_mut(key) else {
            return Err("the structure is not held".into());
        };
        match build(held.id) {
            Ok(()) => {
                self.recorded.push(key.clone());
                Ok(())
            }
            Err(error) => {
                held.state = SharedState::Failed;
                Err(error)
            }
        }
    }

    /// Submits what was recorded with `submit`, and only then marks it built.
    pub(crate) fn commit(&mut self, submit: impl FnOnce()) {
        submit();
        for key in self.recorded.drain(..) {
            if let Some(held) = self.held.get_mut(&key) {
                held.state = SharedState::Built;
            }
        }
    }
}

/// A device's shared structures, under [`SharedBlases::lock`].
pub(crate) struct SharedInner {
    pub(crate) blas: BlasManager,
    pub(crate) ledger: Ledger<SharedKey>,
    /// How far each structure's micromaps are; none before they are asked for.
    pub(crate) micromaps: HashMap<SharedKey, Micromaps>,
    /// Which structures the project's memory limit leaves out.
    pub(crate) budget: RayBudget<SharedKey>,
    /// The builds recorded since the last [`Self::submit`].
    encoder: Option<wgpu::CommandEncoder>,
}

impl SharedInner {
    /// Records `key`'s BLAS build with `build` (given the manager, the id and the encoder of the
    /// shared builds). [`Self::submit`] before giving up the lock.
    pub(crate) fn record(
        &mut self,
        key: &SharedKey,
        device: &wgpu::Device,
        build: impl FnOnce(&mut BlasManager, u64, &mut wgpu::CommandEncoder) -> Result<(), String>,
    ) -> Result<(), String> {
        let blas = &mut self.blas;
        let encoder = self.encoder.get_or_insert_with(|| {
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Meshes: shared BLAS builds"),
            })
        });
        self.ledger.record(key, |id| build(blas, id, encoder))
    }

    /// Submits the recorded builds; their structures then read built.
    pub(crate) fn submit(&mut self, queue: &wgpu::Queue) {
        let encoder = self.encoder.take();
        self.ledger.commit(|| {
            if let Some(encoder) = encoder {
                queue.submit([encoder.finish()]);
            }
        });
    }

    /// Whether structures were built or compacted since the memory limit was last applied.
    pub(crate) fn plan_is_stale(&self) -> bool {
        self.budget.is_stale(self.work())
    }

    fn work(&self) -> u64 {
        let counters = self.blas.counters();
        counters.builds + counters.compactions
    }

    /// `scene` wants `wants`, under `limit` bytes for the device ([`RayBudget::publish`]).
    pub(crate) fn plan(&mut self, scene: u64, limit: u64, wants: HashMap<SharedKey, Want>) {
        let work = self.work();
        let (blas, ledger) = (&self.blas, &self.ledger);
        self.budget.publish(scene, limit, wants, work, |key| {
            ledger.id(key).and_then(|id| blas.final_bytes(id))
        });
    }

    /// Whether `key`'s build has to wait at `now` for memory that others are about to free.
    pub(crate) fn is_full(&mut self, key: &SharedKey, triangles: u64, now: Instant) -> bool {
        let settling = self.blas.is_compacting() || self.plan_is_stale();
        let held = self.blas.memory().bytes;
        self.budget.is_full(key, triangles, held, settling, now)
    }

    pub(crate) fn release(&mut self, key: &SharedKey) {
        if let Some(id) = self.ledger.release(key) {
            self.blas.remove_blas(id);
            self.micromaps.remove(key);
        }
    }
}

/// The shared structures of one device.
pub(crate) struct SharedBlases {
    device: wgpu::Device,
    inner: Mutex<SharedInner>,
}

impl SharedBlases {
    /// `device`'s structures: the ones its scenes already hold, or new ones.
    pub(crate) fn of(device: &Arc<wgpu::Device>) -> Arc<Self> {
        static STORES: Mutex<Vec<Weak<SharedBlases>>> = Mutex::new(Vec::new());
        let mut stores = STORES
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        stores.retain(|store| store.strong_count() > 0);
        if let Some(store) = stores
            .iter()
            .filter_map(Weak::upgrade)
            .find(|store| store.device == **device)
        {
            return store;
        }
        let store = Arc::new(Self {
            device: (**device).clone(),
            inner: Mutex::new(SharedInner {
                blas: BlasManager::new(device.clone()),
                ledger: Ledger::default(),
                micromaps: HashMap::new(),
                budget: RayBudget::default(),
                encoder: None,
            }),
        });
        stores.push(Arc::downgrade(&store));
        store
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, SharedInner> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// One more user of `key`; its id.
    pub(crate) fn acquire(&self, key: &SharedKey) -> u64 {
        self.lock().ledger.acquire(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_scenes_hold_one_structure_and_the_last_release_frees_it() {
        let mut ledger = Ledger::<u32>::default();
        let first = ledger.acquire(&7);
        assert_eq!(ledger.acquire(&7), first);
        assert_ne!(ledger.acquire(&8), first);
        assert!(first & SHARED_BLAS_ID != 0);

        assert_eq!(ledger.release(&7), None, "another scene still traces it");
        assert_eq!(ledger.release(&7), Some(first));
        assert_eq!(ledger.state(&7), None);
        assert_eq!(ledger.release(&7), None);
        // Held again, it is a new structure: a TLAS cannot take it for the freed one.
        assert_ne!(ledger.acquire(&7), first);
        assert_eq!(ledger.state(&7), Some(SharedState::Pending));
    }

    #[test]
    fn a_structure_reads_built_only_after_its_build_is_submitted() {
        let mut ledger = Ledger::<u32>::default();
        let id = ledger.acquire(&1);
        let order = std::cell::RefCell::new(Vec::new());
        ledger
            .record(&1, |built| {
                assert_eq!(built, id);
                order.borrow_mut().push("record");
                Ok(())
            })
            .unwrap();
        assert_eq!(
            ledger.state(&1),
            Some(SharedState::Pending),
            "not submitted"
        );
        ledger.commit(|| order.borrow_mut().push("submit"));
        assert_eq!(*order.borrow(), ["record", "submit"]);
        assert_eq!(ledger.state(&1), Some(SharedState::Built));
    }

    #[test]
    fn a_build_that_fails_or_never_happens_leaves_nothing_to_trace() {
        let mut ledger = Ledger::<u32>::default();
        ledger.acquire(&1);
        assert!(ledger.record(&1, |_| Err("bad".to_owned())).is_err());
        ledger.commit(|| {});
        assert_eq!(ledger.state(&1), Some(SharedState::Failed));

        // A scene that asked and went away before building: the next one builds it.
        ledger.acquire(&2);
        ledger.acquire(&2);
        ledger.release(&2);
        assert_eq!(ledger.state(&2), Some(SharedState::Pending));
    }

    /// Twelve real structures under a limit for about four of them, built two a frame as they come:
    /// what is held stays under it but for the structure that crosses it, and settles below it with
    /// the most important ones.
    #[test]
    fn real_structures_stay_under_the_limit_while_they_load() {
        use helio_core::{BlasGeometry, BlasSegment, Movability};
        use wgpu::util::DeviceExt;
        let Some((device, queue)) = crate::ray_scene::ray_device() else {
            return;
        };
        let buffer = |contents: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage: wgpu::BufferUsages::BLAS_INPUT,
            })
        };
        const SIDE: u32 = 48;
        let corner = |i: u32| [(i % SIDE) as f32, ((i * 7) % 5) as f32, (i / SIDE) as f32];
        let corners: Vec<[f32; 3]> = (0..SIDE * SIDE).map(corner).collect();
        let quads = (0..SIDE - 1).flat_map(|y| (0..SIDE - 1).map(move |x| y * SIDE + x));
        let quad = |a: u32| [a, a + 1, a + SIDE, a + 1, a + SIDE + 1, a + SIDE];
        let indices: Vec<u32> = quads.flat_map(quad).collect();
        let vertices = buffer(bytemuck::cast_slice(&corners));
        let index_buffer = buffer(bytemuck::cast_slice(&indices));
        let count = indices.len() as u32;
        let triangles = u64::from(count / 3);
        let store = SharedBlases::of(&device);
        let mut shared = store.lock();
        let key =
            |i: u32| -> SharedKey { (u128::from(i), [(0, count, true)].into(), Arc::default()) };
        let build = |shared: &mut SharedInner, i: u32| {
            shared.ledger.acquire(&key(i));
            let segments = vec![BlasSegment {
                geometry: BlasGeometry {
                    positions_revision: 0,
                    topology_revision: 0,
                    vertices: &vertices,
                    first_vertex: 0,
                    vertex_count: SIDE * SIDE,
                    vertex_stride: 12,
                    indices: Some(&index_buffer),
                    first_index: 0,
                    index_count: count,
                },
                opaque: true,
            }];
            let built = shared.record(&key(i), &device, |manager, id, encoder| {
                let built = manager.build(id, encoder, segments, Movability::Static);
                built.map(drop).map_err(|error| error.to_string())
            });
            built.unwrap();
        };
        // One to learn the sizes.
        build(&mut shared, 0);
        shared.submit(&queue);
        let built = shared.blas.memory().bytes;
        let settle = |shared: &mut SharedInner| {
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            shared.blas.maintain(&queue);
        };
        for _ in 0..4 {
            settle(&mut shared);
        }
        let size = shared.blas.memory().bytes;
        assert!(!shared.blas.is_compacting());
        let limit = size * 4 + size / 2;
        // The later ones are the more important.
        let wants = || {
            let want = |i| Want {
                importance: f64::from(i + 1),
                triangles,
            };
            (0..12)
                .map(|i| (key(i), want(i)))
                .collect::<HashMap<_, _>>()
        };
        let mut queued: Vec<u32> = (1..12).collect();
        let (start, mut most) = (Instant::now(), 0);
        for frame in 0..60u64 {
            let now = start + std::time::Duration::from_millis(100 * frame);
            settle(&mut shared);
            if frame == 3 || (frame > 3 && shared.plan_is_stale()) {
                shared.plan(1, limit, wants());
                for i in 0..12 {
                    if shared.budget.leaves_out(&key(i)) {
                        shared.release(&key(i));
                        queued.retain(|waits| *waits != i);
                    }
                }
            } else if frame < 3 {
                // The limit is known before what the level holds is.
                shared.plan(1, limit, [(key(0), wants()[&key(0)])].into());
            }
            for _ in 0..2 {
                let Some(&next) = queued.first() else { break };
                if shared.is_full(&key(next), triangles, now) {
                    break;
                }
                queued.remove(0);
                build(&mut shared, next);
            }
            shared.submit(&queue);
            most = most.max(shared.blas.memory().bytes);
        }
        assert!(queued.is_empty(), "{queued:?} wait for ever");
        assert!(most <= limit + built, "{most} of {limit} were held");
        let held: Vec<u32> = (0..12)
            .filter(|i| shared.ledger.id(&key(*i)).is_some())
            .collect();
        assert_eq!(held, [8, 9, 10, 11]);
        assert!(shared.blas.memory().bytes <= limit);
        eprintln!(
            "{triangles} triangles: {built} bytes, {size} compacted; most held {most} of {limit}"
        );
    }
}
