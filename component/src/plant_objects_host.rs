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
//!
//! The plants drawn are held within the run's cluster budget: nearest the eye first, and an object
//! past it draws its mesh.
//!
//! A scene may be drawn by several renderers, each with its own host. A host names a plant once
//! its own renderer draws it (never by what another one has), and the entity its wants are on is
//! despawned by another renderer's owned-geometry host if it goes away without doing so itself.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::DVec3;

use engine_backend::scene::SharedScene;
use helio_mesh_api::{MeshPlantRun, OwnedGeometryWant, OwnedGeometryWants};
use pulsar_scene_model::attachments::ComponentOwner;
use pulsar_scene_model::hierarchy_transform::world_transform_of;
use pulsar_scenedb::{
    ChangeCursor, ChangeRead, ComponentChange, ComponentChangeKind, Entity, World,
};

use crate::clade_store::SourceState;
use crate::components::{StaticMeshComponent, key_words};
use crate::owned_geometry_host::{HeldBy, OwnedGeometryHost};
use crate::virtual_geometry_instances::PlantTable;

/// A mesh asset and the material overrides drawn with it.
type MeshKey = (String, String);

/// A mesh some object is drawn from, as a plant.
struct Mesh {
    want: OwnedGeometryWant,
    ready: bool,
    objects: HashSet<Entity>,
}

/// How often one mesh that had no plant source is asked for again: a source added while the level
/// is open is found, at the cost of one look at one mesh's files each time.
const ASK_AGAIN: Duration = Duration::from_millis(100);

/// How far the eye goes before objects past the budget are ordered again, so a camera that sways
/// does not swap the plants at the budget's edge.
const EYE_STEP: f64 = 1.0;

/// The first of `objects` (squared distance to the eye, entity, clusters) that fit `budget`
/// together, nearest first: the first that does not fit ends it, so no plant is left out for a
/// farther one. One whose cost is not known (0) is never among them.
fn nearest_within(mut objects: Vec<(f64, Entity, u32)>, budget: u32) -> HashSet<Entity> {
    objects.retain(|&(_, _, clusters)| clusters != 0);
    objects.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.index().cmp(&b.1.index())));
    let mut asked = 0u64;
    objects
        .into_iter()
        .take_while(|&(_, _, clusters)| {
            asked += u64::from(clusters);
            asked <= u64::from(budget)
        })
        .map(|(_, entity, _)| entity)
        .collect()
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
    /// The meshes without one, in the order they are asked for again, and when one last was.
    without: VecDeque<String>,
    asked: Option<Instant>,
    /// Objects whose table row is to be written again.
    dirty: HashSet<Entity>,
    /// The objects whose plant fits the budget; `None`: all of them.
    within: Option<HashSet<Entity>>,
    /// The budget and eye `within` was chosen for, and whether the objects changed since.
    chosen: Option<(u32, DVec3)>,
    unordered: bool,
    /// The entity the wants are on, and whether they changed.
    holder: Option<Entity>,
    /// Lives as long as this host ([`HeldBy`]).
    alive: Arc<()>,
    wants_changed: bool,
    ran: bool,
    rebuild: bool,
}

/// Whether `entity` is among the objects `within` the budget.
fn keeps(within: &Option<HashSet<Entity>>, entity: &Entity) -> bool {
    within.as_ref().is_none_or(|within| within.contains(entity))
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

    /// `owned` is this renderer's own holder of the wanted meshes, `budget` the clusters the
    /// plants may put in the run's cull at their coarsest, and `eye` where its camera was last.
    pub fn sync(
        &mut self,
        scene: &SharedScene,
        wanted: bool,
        owned: &OwnedGeometryHost,
        budget: u32,
        eye: DVec3,
    ) {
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
            if let Some(found) = self.found_source(Instant::now(), has_cooked_clade) {
                for (entity, mesh) in scene.world.query::<&StaticMeshComponent>() {
                    if mesh.mesh_asset.as_str().trim() == found {
                        self.track_in(&scene.world, entity, Some(mesh));
                    }
                }
            }
        }
        self.hold_wants(scene);
        self.name_plants(|key| owned.plant_drawn(key));
        let scene = scene.read();
        self.hold_budget(&scene.world, budget, eye, |key| owned.plant_clusters(key));
    }

    /// Drops everything: the objects draw their mesh.
    fn forget(&mut self, scene: &SharedScene) {
        for entity in self.objects.keys() {
            self.table.set(entity.index(), None);
        }
        self.objects.clear();
        self.meshes.clear();
        self.cooked.clear();
        self.without.clear();
        self.dirty.clear();
        self.within = None;
        self.chosen = None;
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
            self.without.clear();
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
                let without = &mut self.without;
                let cooked = *self.cooked.entry(key.0.clone()).or_insert_with(|| {
                    let cooked = has_cooked_clade(&key.0);
                    if !cooked {
                        without.push_back(key.0.clone());
                    }
                    cooked
                });
                cooked.then_some((key, content))
            });
        self.track(entity, object);
    }

    /// Asks for one mesh without a plant source again, where [`ASK_AGAIN`] has passed: its name
    /// if it has one now.
    fn found_source(&mut self, now: Instant, has: impl Fn(&str) -> bool) -> Option<String> {
        if self
            .asked
            .is_some_and(|at| now.duration_since(at) < ASK_AGAIN)
        {
            return None;
        }
        let mesh = self.without.pop_front()?;
        self.asked = Some(now);
        if !has(&mesh) {
            self.without.push_back(mesh);
            return None;
        }
        self.cooked.insert(mesh.clone(), true);
        Some(mesh)
    }

    /// Records what `entity` is now.
    fn track(&mut self, entity: Entity, object: Option<(MeshKey, u128)>) {
        if self.objects.get(&entity) == object.as_ref() {
            return;
        }
        self.unordered = true;
        if let Some((key, _)) = self.objects.remove(&entity)
            && let Some(mesh) = self.meshes.get_mut(&key)
        {
            mesh.objects.remove(&entity);
            if mesh.objects.is_empty() {
                self.meshes.remove(&key);
                self.wants_changed = true;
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
        scene
            .world
            .insert(holder, HeldBy(Arc::downgrade(&self.alive)));
    }

    /// Writes the table rows of the objects whose plant's readiness changed. `drawn`: whether
    /// this renderer draws the plant of the mesh with a want's key. The want's own
    /// `plant_ready` is shared by the scene's renderers, and one that named a plant it has not
    /// loaded would take the object out of its draws and draw nothing in its place.
    fn name_plants(&mut self, drawn: impl Fn(u128) -> bool) {
        let run_ready = self.link.ready();
        for mesh in self.meshes.values_mut() {
            let ready = run_ready && drawn(mesh.want.key());
            if ready != mesh.ready {
                mesh.ready = ready;
                self.unordered = true;
                self.dirty.extend(mesh.objects.iter().copied());
            }
        }
        self.write_rows();
    }

    /// Writes the dirty objects' table rows.
    fn write_rows(&mut self) {
        for entity in self.dirty.drain() {
            let Some((key, content)) = self.objects.get(&entity) else {
                continue;
            };
            let plant = self
                .meshes
                .get(key)
                .filter(|mesh| mesh.ready && keeps(&self.within, &entity))
                .map(|mesh| (key_words(mesh.want.key()), key_words(*content)));
            self.table.set(entity.index(), plant);
        }
        self.link.set_listed(self.table.named() != 0);
    }

    /// Keeps the named plants within `budget` clusters, counted with all their placements in view
    /// (so the run's cull can always hold them): the nearest to `eye` keep their plant and the rest
    /// draw their mesh. A sum over the meshes while everything fits; past that the objects are
    /// ordered again when they change or the eye has gone [`EYE_STEP`].
    fn hold_budget(
        &mut self,
        world: &World,
        budget: u32,
        eye: DVec3,
        clusters: impl Fn(u128) -> u32,
    ) {
        let (mut asked, mut known) = (0u64, true);
        for mesh in self.meshes.values().filter(|mesh| mesh.ready) {
            let cost = clusters(mesh.want.key());
            known &= cost != 0;
            asked += u64::from(cost) * mesh.objects.len() as u64;
        }
        let within = if known && asked <= u64::from(budget) {
            self.chosen = None;
            None
        } else {
            let holds = !self.unordered
                && self
                    .chosen
                    .is_some_and(|(of, at)| of == budget && at.distance(eye) <= EYE_STEP);
            if holds {
                return;
            }
            self.chosen = Some((budget, eye));
            let mut objects = Vec::new();
            for mesh in self.meshes.values().filter(|mesh| mesh.ready) {
                let cost = clusters(mesh.want.key());
                objects.extend(mesh.objects.iter().map(|&entity| {
                    let object = world
                        .get::<ComponentOwner>(entity)
                        .map_or(entity, ComponentOwner::entity);
                    let at = world_transform_of(world, object)
                        .map_or(DVec3::ZERO, |t| DVec3::from(t.position));
                    (at.distance_squared(eye), entity, cost)
                }));
            }
            Some(nearest_within(objects, budget))
        };
        self.unordered = false;
        if within == self.within {
            return;
        }
        for mesh in self.meshes.values() {
            self.dirty.extend(
                mesh.objects
                    .iter()
                    .filter(|entity| keeps(&within, entity) != keeps(&self.within, entity))
                    .copied(),
            );
        }
        self.within = within;
        self.write_rows();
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

    /// A host whose run can draw, with `object` drawing `tree.mesh`.
    fn host_with(object: Entity) -> PlantObjectsHost {
        let mut host = PlantObjectsHost::default();
        host.link.set_wanted(true);
        host.link.set_built();
        host.track(object, Some((("tree.mesh".to_owned(), String::new()), 7)));
        host
    }

    #[test]
    fn an_object_is_named_only_while_this_renderer_draws_its_plant() {
        let mut host = host_with(Entity(1));
        // Another renderer of the scene laid the plant out: the shared want says ready.
        for mesh in host.meshes.values() {
            mesh.want.set_plant_ready(true);
        }
        host.name_plants(|_| false);
        assert_eq!(host.table.named(), 0);
        host.name_plants(|_| true);
        assert_eq!(host.table.named(), 1);
        host.name_plants(|_| false);
        assert_eq!(host.table.named(), 0);
    }

    /// A rescan (the change journal overflowed) drops and tracks every object again: a plant
    /// this renderer draws stays named, so no frame falls back to the mesh.
    #[test]
    fn an_object_tracked_again_keeps_its_plant() {
        let mut host = host_with(Entity(1));
        host.name_plants(|_| true);
        host.track(Entity(1), None);
        host.track(
            Entity(1),
            Some((("tree.mesh".to_owned(), String::new()), 7)),
        );
        host.name_plants(|_| true);
        assert_eq!(host.table.named(), 1);
    }

    #[test]
    fn a_source_added_later_is_found_one_mesh_at_a_time() {
        let mut host = PlantObjectsHost::default();
        host.without = VecDeque::from(["rock.mesh".to_owned(), "tree.mesh".to_owned()]);
        let start = Instant::now();
        let tree = |mesh: &str| mesh == "tree.mesh";
        assert_eq!(host.found_source(start, tree), None, "the rock has none");
        assert_eq!(host.found_source(start, tree), None, "not yet due");
        let later = start + ASK_AGAIN;
        assert_eq!(host.found_source(later, tree), Some("tree.mesh".to_owned()));
        assert_eq!(host.cooked.get("tree.mesh"), Some(&true));
        assert_eq!(host.without, ["rock.mesh"]);
    }

    #[test]
    fn the_budget_keeps_the_nearest_and_leaves_out_none_for_a_farther_one() {
        let (a, b, c) = (Entity(1), Entity(2), Entity(3));
        let objects = vec![(9.0, c, 1), (1.0, a, 10), (4.0, b, 20)];
        assert_eq!(
            nearest_within(objects.clone(), 31),
            HashSet::from([a, b, c])
        );
        // `c` would still fit after `a`, but is farther than `b`.
        assert_eq!(nearest_within(objects, 15), HashSet::from([a]));
        assert!(
            nearest_within(vec![(1.0, a, 0)], 100).is_empty(),
            "cost not known"
        );
    }

    #[test]
    fn an_object_past_the_budget_draws_its_mesh_until_there_is_room() {
        let mut host = host_with(Entity(1));
        host.track(
            Entity(2),
            Some((("tree.mesh".to_owned(), String::new()), 7)),
        );
        host.name_plants(|_| true);
        let world = World::new();
        host.hold_budget(&world, 15, DVec3::ZERO, |_| 10);
        assert_eq!(host.table.named(), 1);
        host.hold_budget(&world, 20, DVec3::ZERO, |_| 10);
        assert_eq!(host.table.named(), 2);
        host.hold_budget(&world, 0, DVec3::ZERO, |_| 10);
        assert_eq!(host.table.named(), 0);
        assert!(!host.link.listed(), "nothing for the run to draw");
    }
}
