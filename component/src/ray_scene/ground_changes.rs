//! Where the ground foliage grows on changed: a mesh flagged ground
//! (`RAY_INSTANCE_GROUND`) joined the TLAS, left it, moved or was refit. The
//! meshes' ground pass hands the boxes to foliage placement, which places the
//! tiles under them again (`helio_mesh_api::RAY_GROUND_CHANGES`).
//!
//! What it scales with: the ground meshes that changed; nothing for the other
//! meshes, or for ground at rest.

use std::sync::Arc;

use glam::{DMat4, DVec3};
use helio_mesh_api::{RAY_INSTANCE_GROUND, RayGroundChanges};
use pulsar_scenedb::Entity;
use rustc_hash::FxHashMap as HashMap;

use super::{BlasKey, Entry, Traced, WorldRayScene};
use crate::entity_map::EntityMap;

/// The ground meshes in the TLAS, each where it stands there.
#[derive(Default)]
pub(super) struct Grounds {
    /// Its matrix and the world box around it.
    at: HashMap<Entity, (DMat4, [DVec3; 2])>,
    changes: Arc<RayGroundChanges>,
}

/// The matrix and world box of `traced`, if it is ground.
fn stand(traced: &Traced) -> Option<(DMat4, [DVec3; 2])> {
    let ground = traced
        .rows
        .iter()
        .any(|row| row.flags & RAY_INSTANCE_GROUND != 0);
    let reach = DVec3::splat(traced.radius);
    ground.then(|| (traced.world, [traced.center - reach, traced.center + reach]))
}

impl Grounds {
    /// `entity` joined the TLAS.
    pub(super) fn joined(&mut self, entity: Entity, traced: &Traced) {
        if let Some(now) = stand(traced) {
            self.changes.push(now.1);
            self.at.insert(entity, now);
        }
    }

    /// `entity` left the TLAS.
    pub(super) fn left(&mut self, entity: Entity) {
        if let Some((_, was)) = self.at.remove(&entity) {
            self.changes.push(was);
        }
    }

    /// `entity`, in the TLAS, was placed again: both where it was and where it
    /// is now changed, if it is elsewhere.
    pub(super) fn moved(&mut self, entity: Entity, traced: &Traced) {
        let (Some(before), Some(now)) = (self.at.get_mut(&entity), stand(traced)) else {
            return;
        };
        if *before != now {
            self.changes.push(before.1);
            self.changes.push(now.1);
            *before = now;
        }
    }

    /// The BLAS of `key` was refit under the meshes that trace it.
    pub(super) fn reshaped(&self, entries: &EntityMap<Entry>, key: &BlasKey) {
        for (entity, (_, around)) in &self.at {
            let traced = entries.get(entity).and_then(|e| e.state.as_ref().ok());
            if traced.is_some_and(|traced| traced.key == *key) {
                self.changes.push(*around);
            }
        }
    }
}

impl WorldRayScene {
    /// Where the traced ground changed (`helio_mesh_api::RAY_GROUND_CHANGES`),
    /// to publish with [`Self::scene_rays`].
    pub fn ground_changes(&self) -> Arc<RayGroundChanges> {
        self.ground.changes.clone()
    }
}
