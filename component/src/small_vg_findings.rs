//! The Problems panel's finding for many small meshes drawn as virtual geometry
//! (Pulsar-Native#2232). The limits and their reasoning are in [`helio_mesh_api::vg_cost`].
//!
//! Counted incrementally: the host that follows the `StaticMeshComponent` change journal
//! ([`crate::impostor_host::ImpostorHost`]) hands each changed instance to [`SmallVgMeshes::track`],
//! so a frame's work is what changed, never a walk of every instance. An object's scale,
//! visibility and component toggle are followed through their own journals, and only the meshes
//! under what changed are looked at again. The stored foliage layers have their own
//! check in the foliage plugin.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

use helio_mesh_api::vg_cost::{MANY_SMALL_INSTANCES, SMALL_MESH_COST, SMALL_MESH_RADIUS_M};
use pulsar_findings::{Action, Category, Finding, Location, SettingsWindow, Severity};
use pulsar_scene_model::attachments::ComponentOwner;
use pulsar_scene_model::hierarchy_transform::world_transform_of;
use pulsar_scene_model::shown::is_shown;
use pulsar_scene_model::{Parent, Transform, Visibility};
use pulsar_scenedb::{ChangeCursor, ChangeRead, ComponentChange, Entity, World};

use crate::components::StaticMeshComponent;

/// How many meshes the finding names; the rest are counted.
const NAMED_MESHES: usize = 3;

/// One small instance on virtual geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Small {
    mesh_asset: String,
    /// It also has an impostor, which takes it over while the project's Mesh Impostors are on.
    impostor: bool,
}

impl Small {
    /// `None` when `mesh` (virtual geometry) is not small, or is hidden or switched off.
    fn of(world: &World, entity: Entity, mesh: &StaticMeshComponent) -> Option<Self> {
        if world
            .get::<ComponentOwner>(entity)
            .is_some_and(|owner| !owner.is_enabled())
        {
            return None;
        }
        let object = object_of(world, entity);
        if !is_shown(world, object) {
            return None;
        }
        let scale = world_transform_of(world, object).map_or(1.0, |t| {
            t.scale
                .iter()
                .fold(0.0f32, |largest, s| largest.max(s.abs()))
        });
        (mesh.bounds_local[3] * scale <= SMALL_MESH_RADIUS_M).then(|| Self {
            mesh_asset: mesh.mesh_asset.as_str().to_owned(),
            impostor: crate::impostor_host::impostor_key(mesh).is_some(),
        })
    }
}

/// How many small instances of one mesh are virtual geometry.
#[derive(Clone, Copy, Debug, Default)]
struct Count {
    without_impostor: usize,
    with_impostor: usize,
}

impl Count {
    fn slot(&mut self, impostor: bool) -> &mut usize {
        if impostor {
            &mut self.with_impostor
        } else {
            &mut self.without_impostor
        }
    }
}

/// The object a mesh instance is on (itself without one).
fn object_of(world: &World, entity: Entity) -> Entity {
    world
        .get::<ComponentOwner>(entity)
        .map_or(entity, ComponentOwner::entity)
}

/// `object` and every parent of it: what a mesh on it takes its scale and visibility from.
fn chain_of(world: &World, object: Entity) -> Vec<Entity> {
    let mut chain = vec![object];
    let mut at = object;
    while let Some(parent) = world.get::<Parent>(at).map(|parent| parent.0) {
        if chain.contains(&parent) {
            break;
        }
        chain.push(parent);
        at = parent;
    }
    chain
}

/// An instance on virtual geometry, whether or not it counts.
struct Candidate {
    /// [`chain_of`] its object, as [`SmallVgMeshes::below`] lists it.
    chain: Vec<Entity>,
    counted: Option<Small>,
}

/// The journals that change what an instance counts as without changing its mesh.
struct Cursors {
    owners: ChangeCursor,
    transforms: ChangeCursor,
    visibility: ChangeCursor,
    parents: ChangeCursor,
}

impl Cursors {
    fn open(world: &World) -> Self {
        Self {
            owners: world.open_change_cursor::<ComponentOwner>(),
            transforms: world.open_change_cursor_coalesced::<Transform>(),
            visibility: world.open_change_cursor::<Visibility>(),
            parents: world.open_change_cursor::<Parent>(),
        }
    }
}

/// One renderer's count of small virtual-geometry instances, and what it published.
pub(crate) struct SmallVgMeshes {
    source: String,
    candidates: HashMap<Entity, Candidate>,
    /// Each object's candidates: the ones whose chain holds it.
    below: HashMap<Entity, HashSet<Entity>>,
    cursors: Option<Cursors>,
    changes: Vec<ComponentChange>,
    counts: BTreeMap<String, Count>,
    /// All the instances counted, whatever their impostor.
    total: usize,
    changed: bool,
    /// (virtual geometry on, impostors on) the findings were last made with.
    seen: Option<(bool, bool)>,
}

impl Default for SmallVgMeshes {
    fn default() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        Self {
            source: format!(
                "Small virtual geometry meshes#{}",
                NEXT.fetch_add(1, Ordering::Relaxed)
            ),
            candidates: HashMap::new(),
            below: HashMap::new(),
            cursors: None,
            changes: Vec::new(),
            counts: BTreeMap::new(),
            total: 0,
            changed: false,
            seen: None,
        }
    }
}

impl Drop for SmallVgMeshes {
    fn drop(&mut self) {
        pulsar_findings::publish(&self.source, Vec::new());
    }
}

impl SmallVgMeshes {
    /// Forgets every instance, before a full scan.
    pub(crate) fn clear(&mut self) {
        self.changed |= self.total != 0;
        self.candidates.clear();
        self.below.clear();
        self.cursors = None;
        self.counts.clear();
        self.total = 0;
    }

    /// Records what `entity`'s mesh (`None`: it has none) is now.
    pub(crate) fn track(
        &mut self,
        world: &World,
        entity: Entity,
        mesh: Option<&StaticMeshComponent>,
    ) {
        let mesh = mesh.filter(|mesh| crate::virtual_geometry_host::wanted_content(mesh).is_some());
        let Some(mesh) = mesh else {
            if let Some(old) = self.candidates.remove(&entity) {
                self.unlist(entity, &old.chain);
                self.recount(old.counted.as_ref(), None);
            }
            return;
        };
        let chain = chain_of(world, object_of(world, entity));
        let counted = Small::of(world, entity, mesh);
        let old = self.candidates.remove(&entity);
        if old.as_ref().is_none_or(|old| old.chain != chain) {
            if let Some(old) = &old {
                self.unlist(entity, &old.chain);
            }
            for &above in &chain {
                self.below.entry(above).or_default().insert(entity);
            }
        }
        let before = old.and_then(|old| old.counted);
        if before != counted {
            self.recount(before.as_ref(), counted.as_ref());
        }
        self.candidates.insert(entity, Candidate { chain, counted });
    }

    fn unlist(&mut self, entity: Entity, chain: &[Entity]) {
        for above in chain {
            if let Some(set) = self.below.get_mut(above) {
                set.remove(&entity);
                if set.is_empty() {
                    self.below.remove(above);
                }
            }
        }
    }

    fn recount(&mut self, before: Option<&Small>, now: Option<&Small>) {
        if let Some(old) = before {
            if let Some(count) = self.counts.get_mut(&old.mesh_asset) {
                *count.slot(old.impostor) -= 1;
                if count.without_impostor + count.with_impostor == 0 {
                    self.counts.remove(&old.mesh_asset);
                }
            }
            self.total -= 1;
            self.changed = true;
        }
        if let Some(small) = now {
            *self
                .counts
                .entry(small.mesh_asset.clone())
                .or_default()
                .slot(small.impostor) += 1;
            self.total += 1;
            self.changed = true;
        }
    }

    /// Looks again at the instances under what moved, was hidden or shown, changed parent or had
    /// its component toggled: work for what changed only.
    fn follow(&mut self, world: &World) {
        let Some(cursors) = self.cursors.as_mut() else {
            self.cursors = Some(Cursors::open(world));
            return;
        };
        let mut affected = HashSet::new();
        let mut overflowed = false;
        for (cursor, is_owner) in [
            (&mut cursors.owners, true),
            (&mut cursors.transforms, false),
            (&mut cursors.visibility, false),
            (&mut cursors.parents, false),
        ] {
            self.changes.clear();
            overflowed |= world.read_changes(cursor, &mut self.changes) == ChangeRead::Overflowed;
            for change in &self.changes {
                if is_owner {
                    if self.candidates.contains_key(&change.entity) {
                        affected.insert(change.entity);
                    }
                } else if let Some(below) = self.below.get(&change.entity) {
                    affected.extend(below.iter().copied());
                }
            }
        }
        if overflowed {
            affected.extend(self.candidates.keys().copied());
        }
        for entity in affected {
            self.track(world, entity, world.get::<StaticMeshComponent>(entity));
        }
    }

    /// Publishes the finding, or withdraws it, when the count or a setting changed. `settings`
    /// gives (ordinary meshes are virtual geometry, Mesh Impostors are on); it is asked only
    /// while there are enough instances to matter.
    pub(crate) fn update(&mut self, world: &World, settings: impl FnOnce() -> (bool, bool)) {
        self.follow(world);
        let settings = if self.total >= MANY_SMALL_INSTANCES {
            Some(settings())
        } else {
            None
        };
        if !self.changed && settings == self.seen {
            return;
        }
        self.changed = false;
        self.seen = settings;
        let found = settings.and_then(|(vg, impostors)| self.finding(vg, impostors));
        pulsar_findings::publish(&self.source, found.into_iter().collect());
    }

    fn finding(&self, vg_on: bool, impostors_on: bool) -> Option<Finding> {
        if !vg_on {
            return None;
        }
        let mut meshes: Vec<(&str, usize)> = self
            .counts
            .iter()
            .map(|(mesh, count)| {
                let impostors_take = if impostors_on { 0 } else { count.with_impostor };
                (mesh.as_str(), count.without_impostor + impostors_take)
            })
            .filter(|(_, count)| *count > 0)
            .collect();
        let total: usize = meshes.iter().map(|(_, count)| count).sum();
        if total < MANY_SMALL_INSTANCES {
            return None;
        }
        // The most numerous first (the map's order breaks ties).
        meshes.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
        let named = meshes
            .iter()
            .take(NAMED_MESHES)
            .map(|(mesh, count)| format!("{} ({count})", file_name(mesh)))
            .collect::<Vec<_>>()
            .join(", ");
        let others = match meshes.len().saturating_sub(NAMED_MESHES) {
            0 => String::new(),
            more => format!(" and {more} more meshes"),
        };
        let switch_on = if impostors_on {
            ""
        } else {
            " Also turn on Mesh Impostors in the project settings."
        };
        let (top, _) = meshes[0];
        let finding = Finding::new(
            "small-vg:meshes",
            Category::Performance,
            Severity::Warning,
            format!("{total} small meshes are drawn as virtual geometry"),
        )
        .detail(format!(
            "{SMALL_MESH_COST} Here: {named}{others}. On these objects turn Virtual Geometry off and Impostor \
             on (this changes how they look from close up).{switch_on}"
        ))
        .subject(file_name(top))
        .metric(format!("{total} instances"))
        .location(Location::Asset(PathBuf::from(top)));
        Some(if impostors_on {
            finding
        } else {
            let page = helio_pass_impostor::IMPOSTORS.title;
            finding.action(
                format!("Open {page} settings"),
                Action::OpenSettings {
                    window: SettingsWindow::Project,
                    page: Some(page.into()),
                },
            )
        })
    }
}

fn file_name(path: &str) -> String {
    std::path::Path::new(path)
        .file_name()
        .map_or_else(|| "mesh".to_owned(), |n| n.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::components::{MeshAssetPath, MeshGeometryKey};
    use helio_mesh_api::PackedVertex;
    use pulsar_scene_model::TransformValue;
    use pulsar_scene_model::attachments::set_enabled;
    use pulsar_scene_model::hierarchy_transform::set_world_transform;

    /// A loaded virtual-geometry mesh of radius `radius`.
    fn mesh(asset: &str, radius: f32) -> StaticMeshComponent {
        StaticMeshComponent {
            mesh_asset: MeshAssetPath::new(asset),
            geometry_key: MeshGeometryKey(7),
            vertices: Arc::from(vec![PackedVertex::default(); 3]),
            indices: Arc::from(vec![0u32, 1, 2]),
            bounds_local: [0.0, 0.0, 0.0, radius],
            virtual_geometry: true,
            ..Default::default()
        }
    }

    fn placed(
        world: &mut World,
        found: &mut SmallVgMeshes,
        count: usize,
        mesh: &StaticMeshComponent,
    ) -> Vec<Entity> {
        (0..count)
            .map(|_| {
                let entity = world.spawn();
                found.track(world, entity, Some(mesh));
                entity
            })
            .collect()
    }

    #[test]
    fn many_small_virtual_geometry_meshes_are_reported_by_name() {
        let (mut world, mut found) = (World::new(), SmallVgMeshes::default());
        placed(
            &mut world,
            &mut found,
            MANY_SMALL_INSTANCES - 100,
            &mesh("assets/grass.mesh", 0.4),
        );
        assert!(found.finding(true, true).is_none(), "not enough yet");
        placed(&mut world, &mut found, 100, &mesh("assets/fern.mesh", 0.8));
        let finding = found.finding(true, true).expect("many");
        assert_eq!(finding.key, "small-vg:meshes");
        assert_eq!(finding.category, Category::Performance);
        assert_eq!(finding.subject.as_deref(), Some("grass.mesh"));
        assert!(found.finding(false, true).is_none(), "virtual geometry off");
    }

    #[test]
    fn large_meshes_classic_meshes_and_impostors_are_left_alone() {
        let (mut world, mut found) = (World::new(), SmallVgMeshes::default());
        placed(
            &mut world,
            &mut found,
            MANY_SMALL_INSTANCES,
            &mesh("assets/rock.mesh", SMALL_MESH_RADIUS_M * 2.0),
        );
        let classic = StaticMeshComponent {
            virtual_geometry: false,
            ..mesh("assets/grass.mesh", 0.4)
        };
        placed(&mut world, &mut found, MANY_SMALL_INSTANCES, &classic);
        assert!(found.finding(true, true).is_none());

        let impostor = StaticMeshComponent {
            impostor: true,
            ..mesh("assets/grass.mesh", 0.4)
        };
        placed(&mut world, &mut found, MANY_SMALL_INSTANCES, &impostor);
        assert!(
            found.finding(true, true).is_none(),
            "impostors take them over"
        );
        assert!(
            found.finding(true, false).is_some(),
            "unless the project's impostors are off"
        );
    }

    #[test]
    fn the_finding_clears_once_the_meshes_are_changed_or_gone() {
        let (mut world, mut found) = (World::new(), SmallVgMeshes::default());
        let grass = mesh("assets/grass.mesh", 0.4);
        let placed = placed(&mut world, &mut found, MANY_SMALL_INSTANCES, &grass);
        assert!(found.finding(true, true).is_some());
        let fixed = StaticMeshComponent {
            virtual_geometry: false,
            ..grass.clone()
        };
        found.track(&world, placed[0], Some(&fixed));
        assert!(found.finding(true, true).is_none());
        found.track(&world, placed[0], Some(&grass));
        assert!(found.finding(true, true).is_some());
        found.track(&world, placed[1], None);
        assert!(found.finding(true, true).is_none());
        assert_eq!(found.total, MANY_SMALL_INSTANCES - 1);
    }

    #[test]
    fn scaling_hiding_and_disabling_update_the_count() {
        let (mut world, mut found) = (World::new(), SmallVgMeshes::default());
        let grass = mesh("assets/grass.mesh", 0.4);
        let parent = world.spawn();
        let object = world.spawn();
        world.insert(parent, Transform::new(TransformValue::default()));
        world.insert(object, Transform::new(TransformValue::default()));
        world.insert(object, Parent(parent));
        let instances: Vec<Entity> = (0..MANY_SMALL_INSTANCES)
            .map(|_| {
                let instance = world.spawn();
                world.insert(instance, ComponentOwner::new(object, true));
                world.insert(instance, grass.clone());
                found.track(&world, instance, Some(&grass));
                instance
            })
            .collect();
        found.follow(&world);
        assert!(found.finding(true, true).is_some());

        for hidden in [object, parent] {
            world.insert(
                hidden,
                Visibility {
                    visible: false,
                    locked: false,
                },
            );
            found.follow(&world);
            assert!(found.finding(true, true).is_none(), "hidden");
            world.insert(hidden, Visibility::default());
            found.follow(&world);
            assert!(found.finding(true, true).is_some(), "shown again");
        }

        let scaled = TransformValue {
            scale: [10.0; 3],
            ..Default::default()
        };
        set_world_transform(&world, object, scaled);
        found.follow(&world);
        assert!(found.finding(true, true).is_none(), "no longer small");
        set_world_transform(&world, object, TransformValue::default());
        found.follow(&world);
        assert!(found.finding(true, true).is_some());

        set_enabled(&mut world, instances[0], false);
        found.follow(&world);
        assert!(found.finding(true, true).is_none(), "switched off");
        set_enabled(&mut world, instances[0], true);
        found.follow(&world);
        assert!(found.finding(true, true).is_some());
    }
}
