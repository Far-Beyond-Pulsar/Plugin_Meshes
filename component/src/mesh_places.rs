//! Where a renderer's meshes are in the world, found once a frame.
//!
//! The skin cache asks it of every skinned mesh and the ray-traced scene of
//! every mesh it traces, and a crowd that walks moves all of them every frame.
//! A place is a walk up the owner's ancestors with a matrix made at each, so it
//! is made here, once, on every core, and only for the meshes that moved: the
//! world's change journals say which.
//!
//! What it scales with. CPU: the meshes that moved since the last frame.
//! Memory: a matrix and the ancestors of each mesh held.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use glam::{DMat4, DVec3};
use pulsar_scene_model::attachments::ComponentOwner;
use pulsar_scene_model::hierarchy_transform::world_matrix_of;
use pulsar_scene_model::{Parent, Transform};
use pulsar_scenedb::{ChangeCursor, ChangeRead, ComponentChange, Entity, World};
use rayon::prelude::*;
// Entities by the ten thousand a frame, and nobody outside chooses the keys.
use rustc_hash::FxHashMap as HashMap;
use smallvec::{SmallVec, smallvec};

use crate::entity_map::EntityMap;

/// Ancestors followed from a mesh's owner (as the transform hierarchy).
const MAX_DEPTH: usize = 64;
/// Meshes a core places in one go: fewer are not worth waking another.
const TOGETHER: usize = 256;

/// The owner of a mesh and the owner's ancestors: none for most.
type Chain = SmallVec<[Entity; 1]>;

struct Place {
    /// `None` where nothing says where it is.
    matrix: Option<DMat4>,
    /// The frame it was last found in.
    found: AtomicU64,
    /// How many hold it.
    holders: u32,
    chain: Chain,
}

impl Place {
    fn find(&mut self, world: &World, frame: u64) {
        *self.found.get_mut() = frame;
        let owner = self.chain.first();
        self.matrix = owner.and_then(|owner| world_matrix_of(world, *owner));
    }
}

/// See the module docs.
#[derive(Default)]
pub(crate) struct MeshPlaces {
    places: EntityMap<Place>,
    /// Each entity's meshes: the meshes whose chain holds it.
    below: EntityMap<Below>,
    cursors: Option<Cursors>,
    changes: Vec<ComponentChange>,
    frame: u64,
    moved: Vec<Entity>,
    rehung: Vec<Entity>,
}

struct Cursors {
    owners: ChangeCursor,
    parents: ChangeCursor,
    transforms: ChangeCursor,
}

impl MeshPlaces {
    /// Bring the places held up to date with `world`. Once a frame, before
    /// anyone asks for one.
    pub fn update(&mut self, world: &World) {
        self.frame += 1;
        self.moved.clear();
        self.rehung.clear();
        let mut complete = self.cursors.is_some();
        if let Some(cursors) = &mut self.cursors {
            let changes = &mut self.changes;
            let mut read = |cursor: &mut ChangeCursor| {
                changes.clear();
                complete &= world.read_changes(cursor, changes) == ChangeRead::Complete;
                std::mem::take(changes)
            };
            let owners = read(&mut cursors.owners);
            let parents = read(&mut cursors.parents);
            let transforms = read(&mut cursors.transforms);
            let below = |change: &ComponentChange| self.below.get(&change.entity);
            self.rehung.extend(
                (owners.iter().map(|change| change.entity))
                    .filter(|mesh| self.places.contains_key(mesh)),
            );
            (self.rehung).extend(parents.iter().filter_map(below).flat_map(Below::meshes));
            // A crowd's change is thousands of lookups all over memory.
            let (places, frame) = (&self.places, self.frame);
            let first = |mesh: &&Entity| {
                let place = places.get(mesh);
                place.is_some_and(|place| place.found.swap(frame, Relaxed) != frame)
            };
            self.moved.par_extend(
                (transforms.par_iter().with_min_len(TOGETHER))
                    .filter_map(below)
                    .flat_map_iter(Below::meshes)
                    .filter(first)
                    .copied(),
            );
            self.changes = transforms;
        }
        if !complete {
            // The first frame, or more changed than the journals hold.
            self.cursors = Some(Cursors {
                owners: world.open_change_cursor::<ComponentOwner>(),
                parents: world.open_change_cursor::<Parent>(),
                transforms: world.open_change_cursor_coalesced::<Transform>(),
            });
            self.rehung.clear();
            self.rehung.extend_from_slice(self.places.keys());
        }
        self.rehung.sort_unstable_by_key(|mesh| mesh.index());
        self.rehung.dedup();
        for at in 0..self.rehung.len() {
            let mesh = self.rehung[at];
            self.hang(world, mesh);
            let place = self.places.get_mut(&mesh).expect("held");
            if std::mem::replace(place.found.get_mut(), self.frame) != self.frame {
                self.moved.push(mesh);
            }
        }
        let frame = self.frame;
        if self.moved.len() < TOGETHER {
            for mesh in &self.moved {
                let place = self.places.get_mut(mesh).expect("held");
                place.find(world, frame);
            }
        } else {
            (self.places.par_iter_mut().with_min_len(TOGETHER))
                .filter(|(_, place)| place.found.load(Relaxed) == frame)
                .for_each(|(_, place)| place.find(world, frame));
        }
    }

    /// Keep the place of `mesh` until it is let go of as often as it was held.
    pub fn hold(&mut self, world: &World, mesh: Entity) {
        if let Some(place) = self.places.get_mut(&mesh) {
            place.holders += 1;
            return;
        }
        let place = Place {
            matrix: None,
            found: AtomicU64::new(0),
            holders: 1,
            chain: Chain::new(),
        };
        self.places.insert(mesh, place);
        self.hang(world, mesh);
        let place = self.places.get_mut(&mesh).expect("held");
        place.find(world, self.frame);
    }

    pub fn let_go(&mut self, mesh: Entity) {
        let Some(place) = self.places.get_mut(&mesh) else {
            return;
        };
        place.holders -= 1;
        if place.holders == 0 {
            self.take_down(mesh);
            self.places.remove(&mesh);
        }
    }

    /// Where `mesh` is, if it is held and has a place.
    pub fn matrix(&self, mesh: &Entity) -> Option<DMat4> {
        self.places.get(mesh)?.matrix
    }

    /// Where `mesh` is if that was found this frame: it moved, or is new.
    pub fn moved_to(&self, mesh: &Entity) -> Option<Option<DMat4>> {
        let place = self.places.get(mesh)?;
        (place.found.load(Relaxed) == self.frame).then_some(place.matrix)
    }

    /// The meshes held that moved since the frame before, once each.
    pub fn moved(&self) -> &[Entity] {
        &self.moved
    }

    /// Those of them that are below other entities than before, or may be.
    pub fn rehung(&self) -> &[Entity] {
        &self.rehung
    }

    /// The meshes held whose owner is `entity` or below it.
    pub fn below(&self, entity: Entity) -> &[Entity] {
        self.below.get(&entity).map_or(&[], Below::meshes)
    }

    /// Put `mesh` below its owner and the owner's ancestors of now.
    fn hang(&mut self, world: &World, mesh: Entity) {
        self.take_down(mesh);
        let owner = world.get::<ComponentOwner>(mesh).map(|link| link.entity());
        let chain = owner.map_or_else(Chain::new, |owner| chain_of(world, owner));
        for ancestor in &chain {
            self.below.or_default(*ancestor).insert(mesh);
        }
        self.places.get_mut(&mesh).expect("held").chain = chain;
    }

    fn take_down(&mut self, mesh: Entity) {
        let place = self.places.get_mut(&mesh).expect("held");
        for ancestor in std::mem::take(&mut place.chain) {
            if let Some(below) = self.below.get_mut(&ancestor) {
                below.remove(mesh);
                if below.meshes().is_empty() {
                    self.below.remove(&ancestor);
                }
            }
        }
    }
}

/// `owner` and its ancestors.
fn chain_of(world: &World, owner: Entity) -> Chain {
    let mut chain: Chain = smallvec![owner];
    let mut at = world.get::<Parent>(owner).map(|parent| parent.0);
    while let Some(parent) = at {
        if chain.len() > MAX_DEPTH || chain.contains(&parent) {
            break;
        }
        chain.push(parent);
        at = world.get::<Parent>(parent).map(|p| p.0);
    }
    chain
}

/// A mesh's world bounding sphere: its local sphere (`[x, y, z, r]`) through
/// `matrix`, the radius by the largest axis scale.
pub(crate) fn world_sphere(matrix: DMat4, local: [f32; 4]) -> (DVec3, f64) {
    let [x, y, z, r] = local.map(f64::from);
    let center = matrix.transform_point3(DVec3::new(x, y, z));
    let scale = matrix
        .x_axis
        .truncate()
        .length()
        .max(matrix.y_axis.truncate().length())
        .max(matrix.z_axis.truncate().length());
    (center, r.max(0.0) * scale)
}

/// The meshes below an entity: one for most (a mesh's own object), and then no
/// allocation.
#[derive(Default)]
struct Below {
    /// Every one of them, in no order.
    meshes: smallvec::SmallVec<[Entity; 1]>,
    /// Where each is in `meshes`, once they are more than [`Below::FEW`].
    places: HashMap<Entity, u32>,
}

impl Below {
    const FEW: usize = 16;

    fn meshes(&self) -> &[Entity] {
        &self.meshes
    }

    fn place(&self, entity: Entity) -> Option<usize> {
        if self.meshes.len() > Self::FEW {
            return self.places.get(&entity).map(|at| *at as usize);
        }
        self.meshes.iter().position(|mesh| *mesh == entity)
    }

    fn insert(&mut self, entity: Entity) {
        if self.place(entity).is_some() {
            return;
        }
        self.meshes.push(entity);
        match self.meshes.len() {
            len if len <= Self::FEW => {}
            len if len == Self::FEW + 1 => {
                self.places = (self.meshes.iter().copied()).zip(0..).collect();
            }
            len => {
                self.places.insert(entity, len as u32 - 1);
            }
        }
    }

    fn remove(&mut self, entity: Entity) {
        let Some(at) = self.place(entity) else {
            return;
        };
        self.meshes.swap_remove(at);
        if self.meshes.len() <= Self::FEW {
            self.places = HashMap::default();
            return;
        }
        self.places.remove(&entity);
        if let Some(moved) = self.meshes.get(at) {
            self.places.insert(*moved, at as u32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pulsar_scene_model::TransformValue;

    /// A mesh's chain is its owner then each ancestor, and a parent cycle
    /// ends it.
    #[test]
    fn chains_follow_parents_and_stop_at_cycles() {
        let mut world = World::new();
        let root = world.spawn();
        let mid = world.spawn();
        let owner = world.spawn();
        world.insert(mid, Parent(root));
        world.insert(owner, Parent(mid));
        assert_eq!(chain_of(&world, owner)[..], [owner, mid, root]);
        world.insert(root, Parent(owner));
        assert_eq!(chain_of(&world, owner)[..], [owner, mid, root]);
    }

    fn at(x: f64) -> Transform {
        Transform::new(TransformValue {
            position: [x, 0.0, 0.0],
            ..Default::default()
        })
    }

    fn place(places: &MeshPlaces, mesh: Entity) -> Option<DVec3> {
        Some(places.matrix(&mesh)?.w_axis.truncate())
    }

    /// Only what is below an entity that moved is found again, one move of
    /// two of its ancestors is one, and a mesh nobody holds any more is
    /// forgotten.
    #[test]
    fn what_moved_is_found_once() {
        let mut world = World::new();
        let [root, car, tree] = [0; 3].map(|_| world.spawn());
        world.insert(root, at(100.0));
        world.insert(car, at(5.0));
        world.insert(car, Parent(root));
        world.insert(tree, at(1.0));
        let [wheel, leaf, loose] = [0; 3].map(|_| world.spawn());
        world.insert(wheel, ComponentOwner::new(car, true));
        world.insert(leaf, ComponentOwner::new(tree, true));

        let mut places = MeshPlaces::default();
        places.update(&world);
        for mesh in [wheel, leaf, loose] {
            places.hold(&world, mesh);
        }
        assert_eq!(place(&places, wheel), Some(DVec3::X * 105.0));
        assert_eq!(place(&places, leaf), Some(DVec3::X));
        assert_eq!(place(&places, loose), None, "it has no owner");
        assert_eq!(places.below(root), [wheel]);

        places.update(&world);
        assert_eq!(places.moved(), []);
        assert_eq!(places.moved_to(&wheel), None);

        world.insert(root, at(200.0));
        world.insert(car, at(6.0));
        places.update(&world);
        assert_eq!(places.moved(), [wheel]);
        assert_eq!(place(&places, wheel), Some(DVec3::X * 206.0));

        // It is taken from its parent, and another gets an owner.
        world.remove::<Parent>(car);
        world.insert(loose, ComponentOwner::new(tree, true));
        places.update(&world);
        let mut moved = places.moved().to_vec();
        moved.sort_unstable_by_key(|mesh| mesh.index());
        assert_eq!(moved, [wheel, loose]);
        assert_eq!(places.rehung(), moved);
        assert_eq!(place(&places, wheel), Some(DVec3::X * 6.0));
        assert_eq!(place(&places, loose), Some(DVec3::X));
        assert_eq!(places.below(root), []);

        places.hold(&world, leaf);
        places.let_go(leaf);
        world.insert(tree, at(3.0));
        places.update(&world);
        assert_eq!(place(&places, leaf), Some(DVec3::X * 3.0), "held once yet");
        places.let_go(leaf);
        places.let_go(loose);
        assert_eq!(place(&places, leaf), None);
        assert_eq!(places.below(tree), []);
    }

    /// A crowd is placed on every core, as one mesh is, and also when more
    /// moved than the journals tell of.
    #[test]
    fn a_crowd_is_where_its_owners_are() {
        let mut world = World::new();
        let crowd: Vec<(Entity, Entity)> = (0..2000)
            .map(|x| {
                let (owner, mesh) = (world.spawn(), world.spawn());
                world.insert(owner, at(f64::from(x)));
                world.insert(mesh, ComponentOwner::new(owner, true));
                (owner, mesh)
            })
            .collect();
        let mut places = MeshPlaces::default();
        places.update(&world);
        for (_, mesh) in &crowd {
            places.hold(&world, *mesh);
        }
        for step in 1..40 {
            for (x, (owner, _)) in crowd.iter().enumerate() {
                for part in 0..=step {
                    world.insert(*owner, at(x as f64 + f64::from(part)));
                }
            }
            places.update(&world);
            assert_eq!(places.moved().len(), crowd.len());
            for (x, (_, mesh)) in crowd.iter().enumerate() {
                let there = DVec3::X * (x as f64 + f64::from(step));
                assert_eq!(place(&places, *mesh), Some(there), "step {step}");
            }
        }
    }
}
