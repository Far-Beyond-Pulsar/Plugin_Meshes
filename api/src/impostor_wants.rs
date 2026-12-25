//! Asking the meshes' impostor host for an atlas without a mesh entity.
//!
//! A mesh object with `impostor` set gets its atlas from the host. Some owners draw
//! many copies of a mesh without an object each (stored foliage: plants in a packed
//! file, a type of plant being a mesh asset and the material slots assigned over it).
//! They still need the atlas, baked or loaded from beside the `.mesh` exactly as an
//! object's is, and held resident for as long as they exist.
//!
//! The owner makes an [`ImpostorWant`] for each mesh it draws and puts them on its own
//! entity as [`ImpostorWants`]. The host follows that component as it follows the mesh
//! objects: it loads the mesh, works out the atlas's key (the key of an object of the same
//! mesh and materials, so an object and an owner share one atlas), has the atlas loaded
//! or baked, and keeps it while any owner holds a want of it. The key is written into the
//! want when it is known ([`ImpostorWant::key`]); the owner publishes it to its own
//! passes, which find the atlas's slot from it in [`crate::IMPOSTOR_READY`]. The host also
//! writes the loaded mesh's coarse shape into it ([`ImpostorWant::outline`]), for an owner
//! that answers rays (a click in the viewport) and holds no geometry of its own.
//!
//! The owner's entity going away, or its component being replaced, is the release: the
//! host counts a mesh's owners and lets its atlas go with the last.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::MeshOutline;

/// One mesh an owner wants an impostor atlas of. Clones are the same want.
#[derive(Clone)]
pub struct ImpostorWant(Arc<WantState>);

struct WantState {
    mesh_asset: String,
    materials: String,
    key: Mutex<Option<u128>>,
    revision: AtomicU64,
    /// Its own cell: a reader of outlines (a click) is not a reader of keys (every frame).
    outline: Mutex<Option<Arc<MeshOutline>>>,
}

impl ImpostorWant {
    /// A want of the atlas of the mesh asset at the project-relative `mesh_asset`, drawn
    /// with `materials`: the JSON of the mesh component's `material_slots` (what a level
    /// saves), empty for the mesh's own materials.
    pub fn new(mesh_asset: impl Into<String>, materials: impl Into<String>) -> Self {
        Self(Arc::new(WantState {
            mesh_asset: mesh_asset.into(),
            materials: materials.into(),
            key: Mutex::new(None),
            revision: AtomicU64::new(0),
            outline: Mutex::new(None),
        }))
    }

    /// The mesh asset, project-relative.
    pub fn mesh_asset(&self) -> &str {
        &self.0.mesh_asset
    }

    /// The material slots as the level saved them (JSON); empty: the mesh's own.
    pub fn materials(&self) -> &str {
        &self.0.materials
    }

    /// The key of the atlas, once the host knows it (its mesh has loaded and gets an
    /// impostor); the key [`crate::ImpostorReadyRow`] lists the atlas under while it is
    /// resident. `None` until then, and for a mesh that gets none.
    pub fn key(&self) -> Option<u128> {
        *self
            .0
            .key
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Moves whenever [`Self::key`] changes: an owner that publishes keys writes them
    /// again only when this differs from what it last saw.
    pub fn revision(&self) -> u64 {
        self.0.revision.load(Ordering::Acquire)
    }

    /// The host's side: records the atlas's key (or that there is none). Does nothing
    /// when it is the key already held.
    pub fn publish(&self, key: Option<u128>) {
        let mut held = self
            .0
            .key
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if *held != key {
            *held = key;
            self.0.revision.fetch_add(1, Ordering::Release);
        }
    }

    /// The mesh's coarse shape, once the host has loaded it; `None` until then. It stands
    /// whether or not the mesh gets an impostor.
    pub fn outline(&self) -> Option<Arc<MeshOutline>> {
        self.0
            .outline
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// The host's side: records the mesh's outline.
    pub fn publish_outline(&self, outline: Option<Arc<MeshOutline>>) {
        *self
            .0
            .outline
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = outline;
    }

    /// Whether `other` is this very want (not only the same mesh).
    pub fn is(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl std::fmt::Debug for ImpostorWant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImpostorWant")
            .field("mesh_asset", &self.0.mesh_asset)
            .field("key", &self.key())
            .finish()
    }
}

/// The impostor atlases an owner holds, as a component on the owner's own entity. The
/// host holds each atlas while a component names it; replacing the component or removing
/// the entity lets go of the ones it no longer names.
#[derive(Clone, Debug, Default)]
pub struct ImpostorWants(pub Vec<ImpostorWant>);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_is_published_once_and_moves_the_revision_only_when_it_changes() {
        let want = ImpostorWant::new("assets/tree.mesh", "");
        assert_eq!((want.key(), want.revision()), (None, 0));
        want.publish(Some(7));
        assert_eq!((want.key(), want.revision()), (Some(7), 1));
        want.publish(Some(7));
        assert_eq!(want.revision(), 1, "the same key is not a change");
        want.publish(None);
        assert_eq!((want.key(), want.revision()), (None, 2));
    }

    #[test]
    fn clones_are_the_same_want_and_equal_meshes_are_not() {
        let a = ImpostorWant::new("a.mesh", "{}");
        let b = a.clone();
        let c = ImpostorWant::new("a.mesh", "{}");
        assert!(a.is(&b) && !a.is(&c));
        a.publish(Some(3));
        assert_eq!(b.key(), Some(3), "a clone sees what the host wrote");
        assert_eq!(c.key(), None);
    }
}
