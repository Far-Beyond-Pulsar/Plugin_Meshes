//! Mesh objects drawn as composed plants (`clade.mesh_objects`, off by default).
//!
//! ```text
//! mesh objects with a cooked Clade   (a .plantsrc beside the mesh, or one derived and stored)
//!   -> one composed want per mesh and materials (OwnedGeometryWants on an entity of this host's)
//!   -> crate::owned_geometry_host      holds the mesh, its sections and the plant's rows
//!   -> PlantTable (by instance row)    once the plant is resident and the run can draw
//!   -> the VG instance derivation      takes the object out of the other draws and lists it
//!   -> helio_pass_vg                   expands the list into the plants' run
//! ```
//!
//! Until all of that is so, and with the setting off, the object draws its mesh as before. Its
//! shadows come from the mesh either way. No plant source is derived for a mesh object: only
//! what is already cooked or authored is used.
//!
//! The work follows changes: the mesh components' journal, and each held mesh's readiness.

use std::collections::{HashMap, HashSet};

use engine_backend::scene::SharedScene;
use helio_mesh_api::{MeshPlantRun, OwnedGeometryWant, OwnedGeometryWants};
use pulsar_scene_model::attachments::ComponentOwner;
use pulsar_scenedb::{
    ChangeCursor, ChangeRead, ComponentChange, ComponentChangeKind, Entity, World,
};

use crate::clade_store::SourceState;
use crate::components::{StaticMeshComponent, key_words};
use crate::virtual_geometry_instances::PlantTable;

/// A mesh asset and the material overrides drawn with it.
type MeshKey = (String, String);

/// A mesh some object is drawn from, as a plant.
struct Mesh {
    want: OwnedGeometryWant,
    ready: bool,
    objects: HashSet<Entity>,
}

#[derive(Default)]
pub struct PlantObjectsHost {
    link: MeshPlantRun,
    table: PlantTable,
    cursor: Option<ChangeCursor>,
    changes: Vec<ComponentChange>,
    /// Per mesh object with a cooked Clade: its mesh and the content id of its geometry.
    objects: HashMap<Entity, (MeshKey, u128)>,
    meshes: HashMap<MeshKey, Mesh>,
    /// Whether a mesh asset has a cooked Clade, asked once until the next full scan.
    cooked: HashMap<String, bool>,
    /// Objects whose table row is to be written again.
    dirty: HashSet<Entity>,
    /// The entity the wants are on, and whether they changed.
    holder: Option<Entity>,
    wants_changed: bool,
    ran: bool,
    rebuild: bool,
}

/// Whether the mesh at `mesh_asset` has a plant source that is cooked or authored: nothing is
/// derived by asking.
fn has_cooked_clade(mesh_asset: &str) -> bool {
    crate::clade_store::source_for(mesh_asset)
        .is_some_and(|source| matches!(source.state, SourceState::Authored | SourceState::Ready))
}

/// The mesh and materials of `component`, as a want names them.
fn mesh_key(component: &StaticMeshComponent) -> MeshKey {
    let materials = if component.material_slots.slots.is_empty() {
        String::new()
    } else {
        serde_json::to_string(&component.material_slots).unwrap_or_default()
    };
    (component.mesh_asset.as_str().trim().to_owned(), materials)
}

impl PlantObjectsHost {
    pub fn link(&self) -> MeshPlantRun {
        self.link.clone()
    }

    /// The table the VG instance derivation reads ([`crate::virtual_geometry_instances`]).
    pub fn table(&self) -> PlantTable {
        self.table.clone()
    }

    /// Whether the graph has to be built again (the setting changed), once.
    pub fn takes_rebuild(&mut self) -> bool {
        std::mem::take(&mut self.rebuild)
    }

    pub fn sync(&mut self, scene: &SharedScene, wanted: bool) {
        self.rebuild |= self.link.set_wanted(wanted);
        if !wanted {
            if std::mem::take(&mut self.ran) {
                self.forget(scene);
            }
            return;
        }
        self.ran = true;
        {
            let scene = scene.read();
            self.follow(&scene.world);
        }
        self.hold_wants(scene);
        self.name_plants();
    }

    /// Drops everything: the objects draw their mesh.
    fn forget(&mut self, scene: &SharedScene) {
        for entity in self.objects.keys() {
            self.table.set(entity.index(), None);
        }
        self.objects.clear();
        self.meshes.clear();
        self.cooked.clear();
        self.dirty.clear();
        self.cursor = None;
        self.link.set_listed(false);
        if let Some(holder) = self.holder.take() {
            let mut scene = scene.write();
            if scene.world.is_alive(holder) {
                scene.world.despawn(holder);
            }
        }
    }

    fn follow(&mut self, world: &World) {
        let rescan = match self.cursor.as_mut() {
            None => true,
            Some(cursor) => {
                self.changes.clear();
                world.read_changes(cursor, &mut self.changes) == ChangeRead::Overflowed
            }
        };
        if rescan {
            // Opened first: a change made during the scan is read next frame.
            self.cursor = Some(world.open_change_cursor::<StaticMeshComponent>());
            self.cooked.clear();
            let gone: Vec<Entity> = self.objects.keys().copied().collect();
            for entity in gone {
                self.track(entity, None);
            }
            for (entity, mesh) in world.query::<&StaticMeshComponent>() {
                self.track_in(world, entity, Some(mesh));
            }
            return;
        }
        let changes = std::mem::take(&mut self.changes);
        for change in &changes {
            let mesh = match change.kind {
                ComponentChangeKind::Removed => None,
                ComponentChangeKind::Inserted | ComponentChangeKind::Mutated => {
                    world.get::<StaticMeshComponent>(change.entity)
                }
            };
            self.track_in(world, change.entity, mesh);
        }
        self.changes = changes;
    }

    /// [`Self::track`] for an object of the level: a mesh component no object owns (a holder
    /// of owned geometry) is none, and nor is one without a cooked Clade.
    fn track_in(&mut self, world: &World, entity: Entity, mesh: Option<&StaticMeshComponent>) {
        let object = mesh
            .filter(|_| world.get::<ComponentOwner>(entity).is_some())
            .and_then(|mesh| {
                let key = mesh_key(mesh);
                let content = mesh.source_key().0;
                if key.0.is_empty() || content == 0 {
                    return None;
                }
                let cooked = *self
                    .cooked
                    .entry(key.0.clone())
                    .or_insert_with(|| has_cooked_clade(&key.0));
                cooked.then_some((key, content))
            });
        self.track(entity, object);
    }

    /// Records what `entity` is now.
    fn track(&mut self, entity: Entity, object: Option<(MeshKey, u128)>) {
        if self.objects.get(&entity) == object.as_ref() {
            return;
        }
        if let Some((key, _)) = self.objects.remove(&entity) {
            if let Some(mesh) = self.meshes.get_mut(&key) {
                mesh.objects.remove(&entity);
                if mesh.objects.is_empty() {
                    self.meshes.remove(&key);
                    self.wants_changed = true;
                }
            }
        }
        let Some((key, content)) = object else {
            self.table.set(entity.index(), None);
            self.dirty.remove(&entity);
            return;
        };
        let changed = &mut self.wants_changed;
        self.meshes
            .entry(key.clone())
            .or_insert_with(|| {
                *changed = true;
                Mesh {
                    want: OwnedGeometryWant::composed(key.0.clone(), key.1.clone()),
                    ready: false,
                    objects: HashSet::new(),
                }
            })
            .objects
            .insert(entity);
        self.objects.insert(entity, (key, content));
        self.dirty.insert(entity);
    }

    /// Keeps the wants on an entity of the world, where the owned-geometry host finds them.
    fn hold_wants(&mut self, scene: &SharedScene) {
        let lost = self
            .holder
            .is_some_and(|holder| !scene.read().world.is_alive(holder));
        if lost {
            self.holder = None;
        }
        if self.meshes.is_empty() && self.holder.is_none() {
            self.wants_changed = false;
            return;
        }
        if !self.wants_changed && self.holder.is_some() {
            return;
        }
        self.wants_changed = false;
        let wants = self.meshes.values().map(|mesh| mesh.want.clone()).collect();
        let mut scene = scene.write();
        let holder = *self.holder.get_or_insert_with(|| scene.world.spawn());
        scene.world.insert(holder, OwnedGeometryWants(wants));
    }

    /// Writes the table rows of the objects whose plant's readiness changed.
    fn name_plants(&mut self) {
        let run_ready = self.link.ready();
        for mesh in self.meshes.values_mut() {
            let ready = run_ready && mesh.want.plant_ready();
            if ready != mesh.ready {
                mesh.ready = ready;
                self.dirty.extend(mesh.objects.iter().copied());
            }
        }
        for entity in self.dirty.drain() {
            let Some((key, content)) = self.objects.get(&entity) else {
                continue;
            };
            let plant = self
                .meshes
                .get(key)
                .filter(|mesh| mesh.ready)
                .map(|mesh| (key_words(mesh.want.key()), key_words(*content)));
            self.table.set(entity.index(), plant);
        }
        self.link.set_listed(self.table.named() != 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mesh_is_wanted_while_an_object_draws_it() {
        let mut host = PlantObjectsHost::default();
        // Made directly: a world needs the SceneDB library, and none is used here.
        let (a, b) = (Entity(1), Entity(2));
        let key = ("tree.mesh".to_owned(), String::new());
        host.track(a, Some((key.clone(), 7)));
        host.track(b, Some((key.clone(), 7)));
        assert_eq!(host.meshes.len(), 1);
        assert!(std::mem::take(&mut host.wants_changed));
        host.track(a, None);
        assert_eq!(host.meshes.len(), 1);
        assert!(!host.wants_changed);
        host.track(b, None);
        assert!(host.meshes.is_empty() && host.wants_changed);
        // Never named: the plant was not ready.
        assert_eq!(host.table.named(), 0);
    }
}
