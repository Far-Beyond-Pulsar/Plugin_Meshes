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

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use helio_core::{BlasManager, SHARED_BLAS_ID};

use crate::cut_out_micromaps::{CutOut, Micromaps};

/// What one BLAS is: the loaded geometry, each traced section's first index, index count and
/// opacity, and what decides the parts of each that is a cut-out (empty: of none).
pub(crate) type SharedKey = (u128, Arc<[(u32, u32, bool)]>, Vec<Option<CutOut>>);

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
}
