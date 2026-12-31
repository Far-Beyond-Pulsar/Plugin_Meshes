//! The impostor atlases of owners that have no mesh entity (`helio_mesh_api::ImpostorWants`):
//! stored foliage holds a type of plant as a mesh asset plus the material slots assigned
//! over it, draws it thousands of times and has no object to hang the atlas on.
//!
//! ```text
//! owner entity            ImpostorWants([want, ..])        (a component, the owner's own)
//! host, each frame        Owned::follow    the component's change journal -> who holds what
//!                         Owned::poll      a mesh that has loaded -> its atlas key -> the want
//! worker (helio_tasks)    load the mesh asset (SceneDB's residency cache, shared with the
//!                         objects), bind it to a component outside any world
//! ```
//!
//! A source is one distinct mesh asset with one set of material slots: owners that name the
//! same one share it (and the atlas, whose key is the key an object of that mesh gets, so an
//! object and an owner share the atlas too). Sources are counted by owner and let go with the
//! last; the host drops an atlas no source and no object wants.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use helio_mesh_api::{ImpostorWant, ImpostorWants, MeshOutline};
use pulsar_scenedb::{
    ChangeCursor, ChangeRead, ComponentChange, ComponentChangeKind, Entity, World,
};

use crate::components::{MeshAssetPath, StaticMeshComponent, mesh_asset_id, mesh_asset_residency};
use crate::impostor_host::{AtEnd, impostor_key};

/// A mesh asset (project-relative) and its material slots (JSON).
pub(crate) type SourceKey = (String, String);

/// The mesh of a source, once loaded.
type Resolved = Arc<OnceLock<Result<LoadedSource, String>>>;

/// A loaded mesh as a component outside any world, and its outline (made with it, on the
/// worker: it reads every triangle).
#[derive(Debug)]
pub(crate) struct LoadedSource {
    mesh: StaticMeshComponent,
    outline: Option<Arc<MeshOutline>>,
}

impl From<StaticMeshComponent> for LoadedSource {
    fn from(mesh: StaticMeshComponent) -> Self {
        let position = |index: u32| {
            mesh.vertices
                .get(index as usize)
                .map(|vertex| vertex.position)
        };
        let outline = MeshOutline::of_triangles(position, &mesh.indices).map(Arc::new);
        Self { mesh, outline }
    }
}

struct Source {
    resolved: Resolved,
    /// Whether the load has finished, well or not.
    settled: bool,
    key: Option<u128>,
    /// Every want of this source: each gets the key and the outline.
    wants: Vec<ImpostorWant>,
    /// Owners and how many of their wants name it.
    owners: HashMap<Entity, usize>,
}

impl Source {
    /// The mesh's outline, once it has loaded.
    fn outline(&self) -> Option<Arc<MeshOutline>> {
        self.resolved.get()?.as_ref().ok()?.outline.clone()
    }
}

/// What the owners hold. See the module doc.
pub(crate) struct Owned {
    /// Starts loading a source's mesh.
    resolve: Box<dyn Fn(&SourceKey) -> Resolved + Send>,
    sources: HashMap<SourceKey, Source>,
    held: HashMap<Entity, Vec<ImpostorWant>>,
    /// The sources an atlas key came of (equal keys are one atlas).
    keys: HashMap<u128, HashSet<SourceKey>>,
    /// Sources whose mesh has not finished loading.
    unsettled: usize,
    cursor: Option<ChangeCursor>,
    changes: Vec<ComponentChange>,
}

impl Default for Owned {
    fn default() -> Self {
        Self::with_resolver(Box::new(load_in_background))
    }
}

fn source_of(want: &ImpostorWant) -> SourceKey {
    (
        want.mesh_asset().trim().to_owned(),
        want.materials().trim().to_owned(),
    )
}

impl Owned {
    pub(crate) fn with_resolver(resolve: Box<dyn Fn(&SourceKey) -> Resolved + Send>) -> Self {
        Self {
            resolve,
            sources: HashMap::new(),
            held: HashMap::new(),
            keys: HashMap::new(),
            unsettled: 0,
            cursor: None,
            changes: Vec::new(),
        }
    }

    /// Brings the holders up to date from the component's change journal; whether what is
    /// held changed.
    pub(crate) fn follow(&mut self, world: &World) -> bool {
        let rescan = match self.cursor.as_mut() {
            None => true,
            Some(cursor) => {
                self.changes.clear();
                world.read_changes(cursor, &mut self.changes) == ChangeRead::Overflowed
            }
        };
        if rescan {
            // Open first: a change made during the scan is read next frame.
            self.cursor = Some(world.open_change_cursor::<ImpostorWants>());
            let now: HashMap<Entity, Vec<ImpostorWant>> = world
                .query::<&ImpostorWants>()
                .map(|(entity, wants)| (entity, wants.0.clone()))
                .collect();
            let gone: Vec<Entity> = self
                .held
                .keys()
                .filter(|e| !now.contains_key(e))
                .copied()
                .collect();
            let mut changed = false;
            for owner in gone {
                changed |= self.drop_owner(owner);
            }
            for (owner, wants) in now {
                changed |= self.set_owner(owner, wants);
            }
            return changed;
        }
        let changes = std::mem::take(&mut self.changes);
        let mut changed = false;
        for change in &changes {
            let wants = match change.kind {
                ComponentChangeKind::Removed => None,
                ComponentChangeKind::Inserted | ComponentChangeKind::Mutated => world
                    .get::<ImpostorWants>(change.entity)
                    .map(|wants| wants.0.clone()),
            };
            changed |= match wants {
                Some(wants) => self.set_owner(change.entity, wants),
                None => self.drop_owner(change.entity),
            };
        }
        self.changes = changes;
        changed
    }

    /// `owner` now holds exactly `wants`; whether that differs from what it held.
    pub(crate) fn set_owner(&mut self, owner: Entity, wants: Vec<ImpostorWant>) -> bool {
        if self.held.get(&owner).is_some_and(|old| {
            old.len() == wants.len() && old.iter().zip(&wants).all(|(a, b)| a.is(b))
        }) {
            return false;
        }
        // Take the new first: a source both hold is never let go and loaded again.
        for want in &wants {
            self.acquire(owner, want);
        }
        if let Some(old) = self.held.insert(owner, wants) {
            for want in &old {
                self.release(owner, want);
            }
        }
        true
    }

    /// `owner` holds nothing any more; whether it held anything.
    pub(crate) fn drop_owner(&mut self, owner: Entity) -> bool {
        let Some(old) = self.held.remove(&owner) else {
            return false;
        };
        for want in &old {
            self.release(owner, want);
        }
        true
    }

    fn acquire(&mut self, owner: Entity, want: &ImpostorWant) {
        let key = source_of(want);
        if !self.sources.contains_key(&key) {
            let resolved = (self.resolve)(&key);
            self.unsettled += 1;
            self.sources.insert(
                key.clone(),
                Source {
                    resolved,
                    settled: false,
                    key: None,
                    wants: Vec::new(),
                    owners: HashMap::new(),
                },
            );
        }
        let source = self.sources.get_mut(&key).expect("inserted above");
        *source.owners.entry(owner).or_default() += 1;
        if !source.wants.iter().any(|held| held.is(want)) {
            source.wants.push(want.clone());
        }
        // A source that has resolved already: its key and outline are known.
        want.publish(source.key);
        want.publish_outline(source.outline());
    }

    fn release(&mut self, owner: Entity, want: &ImpostorWant) {
        let key = source_of(want);
        let Some(source) = self.sources.get_mut(&key) else {
            return;
        };
        if let Some(count) = source.owners.get_mut(&owner) {
            *count -= 1;
            if *count == 0 {
                source.owners.remove(&owner);
            }
        }
        // A want only one owner held goes with it.
        if !self.held.values().flatten().any(|held| held.is(want)) {
            source.wants.retain(|held| !held.is(want));
        }
        if !source.owners.is_empty() {
            return;
        }
        let source = self.sources.remove(&key).expect("found above");
        // Kept as a gone host's are (`retained_meshes`): an owner that lets go and asks again (a layer
        // switched off and on) has its mesh at once, and its atlas with it, instead of loading both.
        if matches!(source.resolved.get(), Some(Ok(_))) {
            retained_meshes().insert(
                key.clone(),
                (source.resolved.clone(), std::time::Instant::now()),
            );
        }
        if !source.settled {
            self.unsettled -= 1;
        }
        if let Some(atlas) = source.key {
            if let Some(from) = self.keys.get_mut(&atlas) {
                from.remove(&key);
                if from.is_empty() {
                    self.keys.remove(&atlas);
                }
            }
        }
    }

    /// Takes in the meshes that have loaded: their keys go to their wants. Whether any did.
    /// Free when none is loading.
    pub(crate) fn poll(&mut self) -> bool {
        if self.unsettled == 0 {
            return false;
        }
        let mut settled = false;
        for (source_key, source) in &mut self.sources {
            if source.settled {
                continue;
            }
            let Some(result) = source.resolved.get() else {
                continue;
            };
            source.settled = true;
            self.unsettled -= 1;
            settled = true;
            source.key = match result {
                Ok(LoadedSource { mesh, .. }) => {
                    let key = impostor_key(mesh);
                    if key.is_none() {
                        tracing::warn!(
                            "impostor: '{}' gets none (blended or deforming, or no geometry)",
                            source_key.0
                        );
                    }
                    key
                }
                Err(reason) => {
                    tracing::warn!(
                        "impostor: the mesh '{}' could not be loaded: {reason}",
                        source_key.0
                    );
                    None
                }
            };
            for want in &source.wants {
                want.publish(source.key);
                want.publish_outline(source.outline());
            }
            if let Some(key) = source.key {
                self.keys.entry(key).or_default().insert(source_key.clone());
            }
        }
        settled
    }

    /// Whether some owner wants the atlas of `key`.
    pub(crate) fn contains(&self, key: u128) -> bool {
        self.keys.contains_key(&key)
    }

    /// The keys owners want.
    pub(crate) fn keys(&self) -> impl Iterator<Item = u128> + '_ {
        self.keys.keys().copied()
    }

    /// The mesh an atlas of `key` is of, outside any world.
    pub(crate) fn mesh(&self, key: u128) -> Option<&StaticMeshComponent> {
        self.keys.get(&key)?.iter().find_map(|source| {
            match self.sources.get(source)?.resolved.get()? {
                Ok(loaded) => Some(&loaded.mesh),
                Err(_) => None,
            }
        })
    }

    /// How many distinct meshes owners hold (loading or not).
    #[cfg(test)]
    pub(crate) fn sources(&self) -> usize {
        self.sources.len()
    }
}

type RetainedMeshes = HashMap<SourceKey, (Resolved, std::time::Instant)>;

/// Meshes loaded for owners whose host went (a renderer rebuilt for a graph setting makes a
/// new host that wants the same meshes at once), with when they were let go. They are read
/// again from the residency cache otherwise: 1.5 million vertices a mesh, 42 meshes, each
/// rebuild. Let go after `helio_pass_impostor::RETAIN_IDLE`.
fn retained_meshes() -> std::sync::MutexGuard<'static, RetainedMeshes> {
    static HELD: OnceLock<std::sync::Mutex<RetainedMeshes>> = OnceLock::new();
    HELD.get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl Drop for Owned {
    fn drop(&mut self) {
        let now = std::time::Instant::now();
        let mut held = retained_meshes();
        for (key, source) in self.sources.drain() {
            if matches!(source.resolved.get(), Some(Ok(_))) {
                held.insert(key, (source.resolved, now));
            }
        }
    }
}

/// Lets go of the retained meshes nobody took back within `idle` of `now`.
pub(crate) fn release_idle_meshes(idle: std::time::Duration, now: std::time::Instant) {
    let gone: Vec<_> = {
        let mut held = retained_meshes();
        let expired: Vec<SourceKey> = held
            .iter()
            .filter(|(_, (_, since))| now.duration_since(*since) >= idle)
            .map(|(key, _)| key.clone())
            .collect();
        expired.iter().filter_map(|key| held.remove(key)).collect()
    };
    drop(gone);
}

/// Starts loading the mesh of `source` on a worker: SceneDB's residency cache holds the
/// geometry, shared with every object of the mesh. A mesh a host let go of a moment ago is
/// taken back as it was.
fn load_in_background(source: &SourceKey) -> Resolved {
    if let Some((cell, _)) = retained_meshes().remove(source) {
        return cell;
    }
    let cell = Resolved::default();
    let out = Arc::clone(&cell);
    let (path, materials) = source.clone();
    let name = std::path::Path::new(&path)
        .file_name()
        .map_or_else(|| path.clone(), |name| name.to_string_lossy().into_owned());
    let ends = fails_unanswered(Arc::clone(&cell));
    helio_tasks::submit(
        helio_tasks::JobSpec::new(format!("Load mesh for impostor: {name}")).owner("meshes"),
        move |_task| {
            let _ends = ends;
            let _ = out.set(load_component(&path, &materials).map(LoadedSource::from));
        },
    );
    cell
}

/// Fails the load of `cell`'s mesh if it has no result yet when dropped
/// ([`Owned::poll`] says so).
fn fails_unanswered(cell: Resolved) -> AtEnd<impl Fn()> {
    AtEnd(move || {
        let _ = cell.set(Err("the job that loaded it ended without it".into()));
    })
}

fn load_component(path: &str, materials: &str) -> Result<StaticMeshComponent, String> {
    let asset = mesh_asset_id(&MeshAssetPath::new(path));
    let mesh = mesh_asset_residency(asset)
        .ok_or_else(|| format!("'{path}' is not a mesh asset of the open project"))?
        .get()
        .map_err(|error| error.to_string())?;
    Ok(StaticMeshComponent::for_loaded_mesh(path, materials, mesh))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::{LoadedMesh, MeshGeometryKey};
    use helio_mesh_api::PackedVertex;
    use std::sync::Mutex;

    /// A resolver that loads nothing itself: the test finishes each load by hand.
    fn manual() -> (Owned, Arc<Mutex<Vec<(SourceKey, Resolved)>>>) {
        let started: Arc<Mutex<Vec<(SourceKey, Resolved)>>> = Arc::default();
        let log = Arc::clone(&started);
        let owned = Owned::with_resolver(Box::new(move |key| {
            let cell = Resolved::default();
            log.lock().unwrap().push((key.clone(), Arc::clone(&cell)));
            cell
        }));
        (owned, started)
    }

    fn mesh(content: u128) -> StaticMeshComponent {
        StaticMeshComponent {
            impostor: true,
            geometry_key: MeshGeometryKey(content),
            vertices: vec![PackedVertex::default(); 3].into(),
            indices: vec![0, 1, 2].into(),
            ..Default::default()
        }
    }

    fn owners(n: usize) -> (World, Vec<Entity>) {
        let mut world = World::new();
        let entities = (0..n).map(|_| world.spawn()).collect();
        (world, entities)
    }

    #[test]
    fn a_dead_load_job_ends_the_waiting() {
        let (_world, e) = owners(1);
        let mut owned = Owned::with_resolver(Box::new(|_| {
            let cell = Resolved::default();
            // The job ends without a result.
            drop(fails_unanswered(Arc::clone(&cell)));
            cell
        }));
        let want = ImpostorWant::new("assets/lost.mesh", "");
        assert!(owned.set_owner(e[0], vec![want.clone()]));
        assert!(owned.poll(), "settled");
        assert_eq!(want.key(), None);
        assert!(!owned.poll(), "nothing is loading");
    }

    #[test]
    fn a_mesh_two_owners_want_is_loaded_once_and_let_go_with_the_last() {
        let (_world, e) = owners(2);
        let (mut owned, started) = manual();
        let a = ImpostorWant::new("assets/tree.mesh", "");
        let b = ImpostorWant::new("assets/tree.mesh", "");
        assert!(owned.set_owner(e[0], vec![a.clone()]));
        assert!(owned.set_owner(e[1], vec![b.clone()]));
        assert_eq!(
            started.lock().unwrap().len(),
            1,
            "one load for the one mesh"
        );
        assert_eq!(owned.sources(), 1);

        // The load finishes: both wants hear the key.
        started.lock().unwrap()[0]
            .1
            .set(Ok(mesh(7).into()))
            .unwrap();
        assert!(owned.poll());
        let key = a.key().expect("a key");
        assert_eq!(b.key(), Some(key));
        assert!(
            a.outline().is_some() && a.outline() == b.outline(),
            "and the mesh's outline"
        );
        assert!(owned.contains(key) && owned.mesh(key).is_some());
        assert!(!owned.poll(), "nothing is loading: free");

        assert!(owned.drop_owner(e[0]));
        assert!(owned.contains(key), "the other owner still holds it");
        assert!(owned.drop_owner(e[1]));
        assert!(
            !owned.contains(key) && owned.sources() == 0,
            "the last owner lets go"
        );
        assert!(!owned.drop_owner(e[1]), "letting go twice is nothing");
    }

    /// The retained meshes are one list for the process: a test that lets idle
    /// ones go at a later time would take those another test just kept.
    static RETAINED: Mutex<()> = Mutex::new(());

    #[test]
    fn a_loaded_mesh_outlives_its_host_for_a_rebuilt_one_and_is_then_let_go() {
        let _list = RETAINED.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        use std::time::{Duration, Instant};
        let (_world, e) = owners(1);
        let (mut owned, started) = manual();
        let path = "retained_test/tree.mesh";
        owned.set_owner(e[0], vec![ImpostorWant::new(path, "")]);
        started.lock().unwrap()[0]
            .1
            .set(Ok(mesh(11).into()))
            .unwrap();
        owned.poll();
        drop(owned);
        let key: SourceKey = (path.to_owned(), String::new());
        assert!(
            retained_meshes().contains_key(&key),
            "kept for the next host"
        );
        // The next host takes it back, loaded, without a load.
        let again = load_in_background(&key);
        assert!(matches!(again.get(), Some(Ok(_))));
        assert!(!retained_meshes().contains_key(&key));
        // One nobody takes back goes after the idle time.
        let held = again.clone();
        let mut owned = Owned::with_resolver(Box::new(move |_| held.clone()));
        owned.set_owner(e[0], vec![ImpostorWant::new(path, "")]);
        drop(owned);
        let now = Instant::now();
        release_idle_meshes(Duration::from_secs(60), now);
        assert!(retained_meshes().contains_key(&key), "not yet");
        release_idle_meshes(Duration::from_secs(60), now + Duration::from_secs(61));
        assert!(!retained_meshes().contains_key(&key), "let go");
    }

    #[test]
    fn a_mesh_let_go_by_its_last_owner_is_kept_for_the_next() {
        let _list = RETAINED.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let (_world, e) = owners(1);
        let (mut owned, started) = manual();
        let path = "released_test/tree.mesh";
        owned.set_owner(e[0], vec![ImpostorWant::new(path, "")]);
        started.lock().unwrap()[0]
            .1
            .set(Ok(mesh(13).into()))
            .unwrap();
        owned.poll();
        assert!(owned.drop_owner(e[0]));
        let key: SourceKey = (path.to_owned(), String::new());
        assert!(
            retained_meshes().contains_key(&key),
            "kept loaded, for `load_in_background` to take back"
        );
    }

    #[test]
    fn a_want_made_after_the_mesh_loaded_hears_the_key_at_once() {
        let (_world, e) = owners(2);
        let (mut owned, started) = manual();
        let first = ImpostorWant::new("a.mesh", "");
        owned.set_owner(e[0], vec![first.clone()]);
        started.lock().unwrap()[0]
            .1
            .set(Ok(mesh(3).into()))
            .unwrap();
        owned.poll();
        let late = ImpostorWant::new("a.mesh", "");
        owned.set_owner(e[1], vec![late.clone()]);
        assert_eq!(late.key(), first.key());
        assert_eq!(started.lock().unwrap().len(), 1, "not loaded again");
    }

    #[test]
    fn replacing_an_owners_wants_keeps_what_it_still_names_and_lets_go_of_the_rest() {
        let (_world, e) = owners(1);
        let (mut owned, started) = manual();
        let tree = ImpostorWant::new("tree.mesh", "");
        let rock = ImpostorWant::new("rock.mesh", "");
        owned.set_owner(e[0], vec![tree.clone(), rock.clone()]);
        assert_eq!(owned.sources(), 2);
        // The same wants again are no change.
        assert!(!owned.set_owner(e[0], vec![tree.clone(), rock.clone()]));
        // A new want of the tree: the tree stays loaded, the rock goes.
        let tree_again = ImpostorWant::new("tree.mesh", "");
        assert!(owned.set_owner(e[0], vec![tree_again]));
        assert_eq!(owned.sources(), 1);
        assert_eq!(started.lock().unwrap().len(), 2, "no third load");
    }

    #[test]
    fn the_same_mesh_with_other_materials_is_another_source() {
        let (_world, e) = owners(1);
        let (mut owned, started) = manual();
        owned.set_owner(
            e[0],
            vec![
                ImpostorWant::new("tree.mesh", ""),
                ImpostorWant::new("tree.mesh", "{\"slots\":[]}"),
                ImpostorWant::new(" tree.mesh ", ""),
            ],
        );
        assert_eq!(owned.sources(), 2, "padding is not a difference");
        assert_eq!(started.lock().unwrap().len(), 2);
    }

    #[test]
    fn a_mesh_that_fails_or_gets_no_impostor_publishes_no_key_and_is_not_wanted() {
        let (_world, e) = owners(1);
        let (mut owned, started) = manual();
        let missing = ImpostorWant::new("missing.mesh", "");
        let blended = ImpostorWant::new("glass.mesh", "");
        owned.set_owner(e[0], vec![missing.clone(), blended.clone()]);
        {
            let log = started.lock().unwrap();
            for (key, cell) in log.iter() {
                if key.0 == "missing.mesh" {
                    cell.set(Err("no such file".into())).unwrap();
                } else {
                    let mut glass = mesh(9);
                    glass.impostor = false;
                    cell.set(Ok(glass.into())).unwrap();
                }
            }
        }
        assert!(owned.poll());
        assert_eq!((missing.key(), blended.key()), (None, None));
        assert!(missing.outline().is_none(), "nothing loaded");
        assert!(
            blended.outline().is_some(),
            "a mesh that gets no impostor still has a shape"
        );
        assert_eq!(owned.keys().count(), 0);
        assert_eq!(owned.sources(), 2, "still held: released with their owner");
        owned.drop_owner(e[0]);
        assert_eq!(owned.sources(), 0);
    }

    #[test]
    fn a_source_let_go_while_it_loads_is_not_counted_as_loading() {
        let (_world, e) = owners(1);
        let (mut owned, _started) = manual();
        owned.set_owner(e[0], vec![ImpostorWant::new("a.mesh", "")]);
        owned.drop_owner(e[0]);
        assert!(!owned.poll(), "nothing left to wait for");
    }

    #[test]
    fn the_component_is_followed_through_the_world() {
        let (mut world, e) = owners(1);
        let (mut owned, started) = manual();
        assert!(!owned.follow(&world), "no owner yet");
        world.insert(e[0], ImpostorWants(vec![ImpostorWant::new("a.mesh", "")]));
        assert!(owned.follow(&world));
        assert_eq!(started.lock().unwrap().len(), 1);
        assert!(!owned.follow(&world), "nothing changed");
        world.remove::<ImpostorWants>(e[0]);
        assert!(owned.follow(&world));
        assert_eq!(owned.sources(), 0);
    }

    fn loaded(content: u128) -> Arc<LoadedMesh> {
        Arc::new(LoadedMesh {
            vertices: vec![PackedVertex::default(); 3].into(),
            indices: vec![0, 1, 2].into(),
            sections: Vec::new(),
            material_slots: vec![crate::mesh_cache::MeshMaterialSlot {
                name: "bark".into(),
                ..Default::default()
            }],
            bounds_local: [0.0, 0.0, 0.0, 1.0],
            content_id: content,
            tiled_key: 0,
            fallback: None,
            warmth: Default::default(),
        })
    }

    #[test]
    fn an_owners_key_is_the_key_an_object_of_the_same_mesh_gets_and_is_stable() {
        let owner = StaticMeshComponent::for_loaded_mesh("assets/tree.mesh", "", loaded(7));
        let key = impostor_key(&owner).expect("a key");
        assert_eq!(
            impostor_key(&StaticMeshComponent::for_loaded_mesh(
                "assets/tree.mesh",
                "",
                loaded(7)
            )),
            Some(key),
            "the same mesh and materials: the same key"
        );
        // An object bound to the same asset: the same fields a world binding sets.
        let object = StaticMeshComponent {
            mesh_asset: MeshAssetPath::new("assets/tree.mesh"),
            impostor: true,
            ..owner.clone()
        };
        assert_eq!(impostor_key(&object), Some(key));
        assert_ne!(
            impostor_key(&StaticMeshComponent::for_loaded_mesh(
                "assets/tree.mesh",
                "",
                loaded(8)
            )),
            Some(key),
            "other geometry"
        );
        assert_ne!(
            impostor_key(&StaticMeshComponent::for_loaded_mesh(
                "assets/other.mesh",
                "",
                loaded(7)
            )),
            Some(key),
            "another file is another atlas file"
        );
        let slots = "{\"slots\":[{\"name\":\"bark\",\"material_asset\":\"assets/bark.material\"}]}";
        let painted = StaticMeshComponent::for_loaded_mesh("assets/tree.mesh", slots, loaded(7));
        assert_eq!(
            painted.material_slots.slots.len(),
            1,
            "the level's slots are taken"
        );
        assert_ne!(impostor_key(&painted), Some(key), "other materials");
    }
}
