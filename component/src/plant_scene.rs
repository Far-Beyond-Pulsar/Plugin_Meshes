//! The plants of the ray-traced scene that are no entities (`helio_mesh_api::RayPlants`: stored foliage), each
//! as its kind's card ([`crate::plant_cards`]): three masked triangles.
//!
//! A group of plants (a stored cell) is baked once into one acceleration structure, a segment a kind, its
//! corners in the frame's proxy pool and its place one TLAS instance. So the cost of a still eye is nothing,
//! and of a moving one the groups that come into range: read, written and built within the ray scene's
//! triangle budget a frame, the nearest first. The plants do not sway for the rays (a card is met far from
//! the eye, or by a bounce).
//!
//! The groups hold the last slots of the TLAS, after every mesh and the mesh sets' instances: before a mesh joins or leaves the TLAS the
//! tail is taken off ([`PlantScene::detach`]), and it is put back ([`PlantScene::attach`]) when the baked
//! groups or the frame's origin changed, or after a mesh moved it. So the meshes' slot bookkeeping
//! (`ray_scene.rs`) never sees them: a group slot's entity is [`Entity::DANGLING`], which no entry has.

use std::collections::HashMap;
use std::sync::Arc;

use glam::{DVec3, Mat3, Vec3};
use helio_core::{BlasGeometry, BlasManager, BlasSegment, TlasInstanceInput};
use helio_mesh_api::{
    CARD_VIEWS, RAY_CARD_MASK, RAY_INSTANCE_CARD, RAY_INSTANCE_MASKED, RAY_INSTANCE_PROXY,
    RAY_INSTANCE_TWO_SIDED, RAY_PROXY_VERTEX_BYTES, RayInstance, RayPlant, RayPlantGroup,
    RayPlantSource, RayPlants,
};
use helio_vg_stream::ranges::Range;
use pulsar_scenedb::{Entity, World};

use crate::plant_cards::{PlantCard, PlantCards};
use crate::proxy_pool::{ProxyPool, Vertex};
use crate::ray_table::RayTable;

/// The share of the range the eye moves before the groups in it are looked for again.
const REGATHER: f64 = 0.05;
/// The most groups the TLAS holds (the nearest, when more are in range).
const MAX_GROUPS: usize = 4096;
/// Vertices a plant's card takes.
const CARD_VERTICES: usize = 3 * CARD_VIEWS;

/// The plants of one kind in a baked group: where their corners start among the group's, how many plants, and
/// the farthest one of them reaches from its axis, metres.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Segment {
    kind: u32,
    first: u32,
    plants: u32,
    reach: f32,
}

/// The corners of `plants` from their group's origin, a kind after another, and each kind's segment. A plant
/// whose kind has no card is left out.
fn bake(plants: &[RayPlant], cards: &[Option<Arc<PlantCard>>]) -> (Vec<Vertex>, Vec<Segment>) {
    let mut vertices = Vec::with_capacity(plants.len() * CARD_VERTICES);
    let mut segments = Vec::new();
    for (kind, card) in cards.iter().enumerate() {
        let Some(card) = card else { continue };
        let first = vertices.len() as u32;
        let mut largest = 0f32;
        for plant in plants.iter().filter(|p| p.kind as usize == kind) {
            let (axes, base) = (
                Mat3::from_cols_array_2d(&plant.axes),
                Vec3::from_array(plant.position),
            );
            largest = (0..3)
                .map(|axis| axes.col(axis).length())
                .fold(largest, f32::max);
            for (corner, uv) in card.triangles.iter().flatten() {
                let at = base + axes * *corner;
                vertices.push([at.x, at.y, at.z, uv.x, uv.y]);
            }
        }
        let plants = (vertices.len() as u32 - first) / CARD_VERTICES as u32;
        if plants > 0 {
            segments.push(Segment {
                kind: kind as u32,
                first,
                plants,
                reach: card.reach * largest,
            });
        }
    }
    (vertices, segments)
}

/// A kind's pictures in the pool, while a source names it.
struct Picture {
    card: Arc<PlantCard>,
    words: Range,
}

/// An owner's plants: its source, the cards its kinds have, and what those were read at.
struct Owner {
    entity: Entity,
    source: Arc<dyn RayPlantSource>,
    cards: Vec<Option<Arc<PlantCard>>>,
    /// The atlas of each kind.
    keys: Vec<Option<u128>>,
    /// The source's revision when its groups were last looked for.
    seen: u64,
}

impl Owner {
    fn is(&self, entity: Entity, plants: &RayPlants) -> bool {
        self.entity == entity && Arc::ptr_eq(&self.source, &plants.0)
    }
}

/// A group in the TLAS or on its way there.
struct Baked {
    group: RayPlantGroup,
    blas: u64,
    vertices: Range,
    rows: Vec<RayInstance>,
    plants: u32,
}

/// A group: its owner's entity and its name there.
type GroupKey = (Entity, u32);

/// See the module doc.
pub(crate) struct PlantScene {
    cards: PlantCards,
    owners: Vec<Owner>,
    /// The cards' revision the owners' were read at.
    cards_seen: u64,
    pictures: HashMap<u128, Picture>,
    baked: HashMap<GroupKey, Baked>,
    /// The groups in range that are not baked yet, the nearest last.
    queue: Vec<(GroupKey, RayPlantGroup)>,
    /// Where the groups in range were last looked for, and how far.
    gathered: Option<(DVec3, f64)>,
    /// The first row and row count of each slot of the tail.
    slots: Vec<(u32, usize)>,
    /// The frame origin the tail was placed for; `None`: it is off, or not what is baked.
    placed: Option<DVec3>,
}

/// The TLAS's slot lists the tail is put on the ends of.
pub(crate) struct Slots<'a> {
    pub(crate) entities: &'a mut Vec<Entity>,
    pub(crate) instances: &'a mut Vec<TlasInstanceInput>,
    pub(crate) masks: &'a mut Vec<u8>,
    pub(crate) table: &'a mut RayTable,
    pub(crate) moved: &'a mut Vec<usize>,
}

/// What a frame bakes with.
pub(crate) struct Baking<'a> {
    pub(crate) device: &'a wgpu::Device,
    pub(crate) queue: &'a wgpu::Queue,
    pub(crate) encoder: &'a mut wgpu::CommandEncoder,
    pub(crate) blas: &'a mut BlasManager,
    pub(crate) next_id: &'a mut u64,
    pub(crate) pool: &'a mut ProxyPool,
    /// Triangles built a frame, at least one group's.
    pub(crate) triangles: u64,
}

impl PlantScene {
    /// The plants whose cards are among `cards`.
    pub(crate) fn new(cards: PlantCards) -> Self {
        Self {
            cards,
            owners: Vec::new(),
            cards_seen: u64::MAX,
            pictures: HashMap::new(),
            baked: HashMap::new(),
            queue: Vec::new(),
            gathered: None,
            slots: Vec::new(),
            placed: None,
        }
    }

    /// Slots the tail holds.
    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    /// Plants traced.
    pub(crate) fn plants(&self) -> u64 {
        self.baked.values().map(|b| u64::from(b.plants)).sum()
    }

    /// Bytes the plants' corners and pictures take of `pool`.
    pub(crate) fn bytes(&self, pool: &ProxyPool) -> u64 {
        pool.buffers().map_or(0, |pool| {
            let corners: u64 = self
                .baked
                .values()
                .map(|baked| pool.vertices.bytes(&baked.vertices))
                .sum();
            let pictures: u64 = self
                .pictures
                .values()
                .map(|picture| pool.words.bytes(&picture.words))
                .sum();
            corners + pictures
        })
    }

    /// Brings the baked groups up to what `world`'s owners offer within `radius` of `eye` (none at 0).
    /// Afterwards the tail may have to be put back ([`Self::is_placed`]).
    pub(crate) fn sync(&mut self, world: &World, eye: DVec3, radius: f64, mut with: Baking<'_>) {
        self.follow(world, radius > 0.0, &mut with);
        if self.owners.is_empty() {
            self.queue.clear();
            self.gathered = None;
            return;
        }
        let told = self.owners.iter().any(|o| o.source.revision() != o.seen);
        if told
            || self
                .gathered
                .is_none_or(|(was, reach)| reach != radius || was.distance(eye) > radius * REGATHER)
        {
            self.gather(eye, radius, &mut with);
        }
        self.build(&mut with);
    }

    /// Follows the owners and the cards of their kinds: a group is baked from its source's kinds with a card,
    /// so another source or set of cards drops what was baked of it.
    fn follow(&mut self, world: &World, on: bool, with: &mut Baking<'_>) {
        let mut offered: Vec<(Entity, &RayPlants)> = if on {
            world.query::<&RayPlants>().collect()
        } else {
            Vec::new()
        };
        offered.sort_by_key(|(entity, _)| entity.index());
        let same = self.owners.len() == offered.len()
            && self
                .owners
                .iter()
                .zip(&offered)
                .all(|(owner, (entity, plants))| owner.is(*entity, plants));
        let revision = self.cards.revision();
        let same_cards = self.cards_seen == revision
            && self.owners.iter().all(|owner| {
                owner
                    .source
                    .kinds()
                    .iter()
                    .map(|kind| kind.key())
                    .eq(owner.keys.iter().copied())
            });
        if same && same_cards {
            return;
        }
        self.cards_seen = revision;
        let mut before = std::mem::take(&mut self.owners);
        for (entity, plants) in offered {
            let keys: Vec<Option<u128>> = plants.0.kinds().iter().map(|kind| kind.key()).collect();
            let cards: Vec<Option<Arc<PlantCard>>> = keys
                .iter()
                .map(|key| key.and_then(|key| self.cards.get(key)))
                .collect();
            if let Some(at) = before.iter().position(|owner| owner.is(entity, plants)) {
                let owner = before.swap_remove(at);
                let kept = owner.cards.iter().zip(&cards).all(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                    (None, None) => true,
                    _ => false,
                });
                if kept {
                    self.owners.push(Owner { keys, ..owner });
                    continue;
                }
                self.drop_groups(|(of, _), _| *of == entity, with);
            }
            self.owners.push(Owner {
                entity,
                source: plants.0.clone(),
                cards,
                keys,
                seen: 0,
            });
            self.gathered = None;
        }
        for owner in before {
            self.drop_groups(|(of, _), _| *of == owner.entity, with);
            self.gathered = None;
        }
        let owners = &self.owners;
        let named = |card: &Arc<PlantCard>| {
            owners
                .iter()
                .flat_map(|o| o.cards.iter().flatten())
                .any(|c| Arc::ptr_eq(c, card))
        };
        if let Some(pool) = with.pool.buffers_mut() {
            self.pictures.retain(|_, picture| {
                let kept = named(&picture.card);
                if !kept {
                    pool.words.free(picture.words);
                }
                kept
            });
        }
    }

    /// Drops the baked groups `gone` names.
    fn drop_groups(&mut self, gone: impl Fn(&GroupKey, &Baked) -> bool, with: &mut Baking<'_>) {
        let before = self.baked.len();
        self.baked.retain(|key, baked| {
            if !gone(key, baked) {
                return true;
            }
            with.blas.remove_blas(baked.blas);
            if let Some(pool) = with.pool.buffers_mut() {
                pool.vertices.free(baked.vertices);
            }
            false
        });
        if self.baked.len() != before {
            self.placed = None;
        }
    }

    /// Lists the groups in range: those out of it are dropped, those not baked are queued.
    fn gather(&mut self, eye: DVec3, radius: f64, with: &mut Baking<'_>) {
        self.gathered = Some((eye, radius));
        for owner in &mut self.owners {
            owner.seen = owner.source.revision();
        }
        let at = eye.to_array();
        let mut found = Vec::new();
        let mut wanted: Vec<(GroupKey, RayPlantGroup)> = Vec::new();
        for owner in self
            .owners
            .iter()
            .filter(|o| o.cards.iter().any(Option::is_some))
        {
            found.clear();
            owner.source.groups_near(at, radius as f32, &mut found);
            wanted.extend(
                found
                    .iter()
                    .filter(|g| g.count > 0)
                    .map(|g| ((owner.entity, g.id), *g)),
            );
        }
        // The nearest last: the queue is taken from its end.
        wanted.sort_by(|(_, a), (_, b)| b.distance_squared(at).total_cmp(&a.distance_squared(at)));
        wanted.drain(..wanted.len().saturating_sub(MAX_GROUPS));
        let keys: std::collections::HashSet<GroupKey> =
            wanted.iter().map(|(key, _)| *key).collect();
        self.drop_groups(|key, _| !keys.contains(key), with);
        wanted.retain(|(key, _)| !self.baked.contains_key(key));
        self.queue = wanted;
    }

    /// Bakes queued groups within the frame's triangles.
    fn build(&mut self, with: &mut Baking<'_>) {
        let mut left = with.triangles;
        let mut plants = Vec::new();
        while let Some((key, group)) = self.queue.pop() {
            let Some(owner) = self.owners.iter().find(|o| o.entity == key.0) else {
                continue;
            };
            plants.clear();
            owner.source.plants_of(key.1, &mut plants);
            let (vertices, segments) = bake(&plants, &owner.cards);
            let triangles = vertices.len() as u64 / 3;
            if segments.is_empty() {
                continue;
            }
            let pool = with.pool.open(with.device);
            let mut rows = Vec::with_capacity(segments.len());
            let range = pool
                .vertices
                .put(with.device, with.queue, bytemuck::cast_slice(&vertices));
            for (range, segment) in range
                .iter()
                .flat_map(|range| segments.iter().map(move |segment| (range, segment)))
            {
                let kind = segment.kind as usize;
                let (card, content) = (owner.cards[kind].as_ref(), owner.keys[kind]);
                let (card, content) = (
                    card.expect("baked with a card"),
                    content.expect("a card has a key"),
                );
                let words = match self.pictures.get(&content) {
                    Some(picture) => Some(picture.words),
                    None => {
                        pool.words
                            .put(with.device, with.queue, bytemuck::cast_slice(&card.words))
                    }
                };
                let Some(words) = words else { break };
                self.pictures.entry(content).or_insert_with(|| Picture {
                    card: card.clone(),
                    words,
                });
                rows.push(RayInstance {
                    first_index: 0,
                    base_vertex: range.start + segment.first,
                    flags: RAY_INSTANCE_CARD
                        | RAY_INSTANCE_PROXY
                        | RAY_INSTANCE_MASKED
                        | RAY_INSTANCE_TWO_SIDED,
                    material: words.start,
                    transmission: [0.0; 3],
                    instance: 0,
                    skinned_vertex: 0,
                    program: 0,
                    emitter: 0,
                    copy_error: segment.reach,
                });
            }
            let range = match range {
                Some(range) if rows.len() == segments.len() => range,
                range => {
                    // The groups farther off would find no more room: they are looked for again as the eye moves.
                    if let Some(range) = range {
                        pool.vertices.free(range);
                    }
                    let (left_out, held) = (self.queue.len() + 1, self.baked.len());
                    tracing::warn!(
                        "Meshes: the proxy pool is as large as this device allows; {held} groups of plants are traced, {left_out} are not"
                    );
                    self.queue.clear();
                    break;
                }
            };
            let blas = *with.next_id;
            *with.next_id += 1;
            let built = with.blas.build(
                blas,
                with.encoder,
                segments
                    .iter()
                    .map(|segment| BlasSegment {
                        geometry: BlasGeometry {
                            positions_revision: 0,
                            topology_revision: 0,
                            vertices: &pool.vertices.buffer,
                            first_vertex: range.start + segment.first,
                            vertex_count: segment.plants * CARD_VERTICES as u32,
                            vertex_stride: RAY_PROXY_VERTEX_BYTES,
                            indices: None,
                            first_index: 0,
                            index_count: 0,
                        },
                        opaque: false,
                    })
                    .collect(),
                helio_core::Movability::Static,
            );
            if let Err(error) = built {
                tracing::warn!(
                    "Meshes: a group of {} plants could not be built for the rays ({error}); it is not traced",
                    plants.len()
                );
                pool.vertices.free(range);
                continue;
            }
            let plants = segments.iter().map(|s| s.plants).sum();
            self.baked.insert(
                key,
                Baked {
                    group,
                    blas,
                    vertices: range,
                    rows,
                    plants,
                },
            );
            self.placed = None;
            left = left.saturating_sub(triangles);
            if left == 0 {
                break;
            }
        }
    }

    /// Takes the groups off the ends of `slots`: before a mesh joins or leaves them, or before they are put
    /// back. The last slot goes first, so no other instance's slot changes. Whether there was any.
    pub(crate) fn detach(&mut self, slots: Slots<'_>) -> bool {
        self.placed = None;
        if self.slots.is_empty() {
            return false;
        }
        let base = slots.entities.len() - self.slots.len();
        for (k, (first, count)) in std::mem::take(&mut self.slots)
            .into_iter()
            .enumerate()
            .rev()
        {
            slots.table.remove(base + k, first, count, 0);
        }
        slots.entities.truncate(base);
        slots.instances.truncate(base);
        slots.masks.truncate(base);
        slots.moved.retain(|&slot| slot < base);
        true
    }

    /// Puts the baked groups on the ends of `slots`, relative to the frame's `origin`. The tail must be off.
    pub(crate) fn attach(&mut self, origin: DVec3, slots: Slots<'_>) {
        debug_assert!(self.slots.is_empty(), "attach on an attached tail");
        for baked in self.baked.values() {
            let slot = slots.entities.len();
            let first = slots.table.add(&baked.rows, 0);
            self.slots.push((first, baked.rows.len()));
            let at = (DVec3::from_array(baked.group.origin) - origin).as_vec3();
            slots.entities.push(Entity::DANGLING);
            slots.instances.push(TlasInstanceInput {
                geometry_id: baked.blas,
                transform: [
                    1.0, 0.0, 0.0, at.x, 0.0, 1.0, 0.0, at.y, 0.0, 0.0, 1.0, at.z,
                ],
                custom_data: first,
            });
            slots.masks.push(RAY_CARD_MASK);
            slots.moved.push(slot);
        }
        self.placed = Some(origin);
    }

    /// Whether the tail is where a frame of `origin` has it.
    pub(crate) fn is_placed(&self, origin: DVec3) -> bool {
        self.placed == Some(origin) || (self.baked.is_empty() && self.slots.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec2;
    use helio_mesh_api::ImpostorWant;
    use std::sync::atomic::{AtomicU32, Ordering};

    fn card(reach: f32) -> Option<Arc<PlantCard>> {
        let triangle = |z: f32| {
            [
                (Vec3::new(0.0, 0.0, z), Vec2::ZERO),
                (Vec3::new(1.0, 0.0, z), Vec2::X),
                (Vec3::new(0.0, 1.0, z), Vec2::Y),
            ]
        };
        Some(Arc::new(PlantCard {
            words: vec![1, 1, 1, 0, 0, 0, 0, 0],
            triangles: [0.0, 1.0, 2.0].map(triangle),
            reach,
        }))
    }

    fn plant(x: f32, scale: f32, kind: u32) -> RayPlant {
        RayPlant {
            position: [x, 0.0, 0.0],
            axes: (Mat3::from_rotation_y(std::f32::consts::FRAC_PI_2) * scale).to_cols_array_2d(),
            kind,
        }
    }

    #[test]
    fn a_group_is_baked_kind_after_kind_without_the_plants_that_have_no_card() {
        let plants = [
            plant(0.0, 1.0, 1),
            plant(10.0, 2.0, 0),
            plant(20.0, 3.0, 1),
            plant(30.0, 1.0, 2),
            plant(40.0, 1.0, 9),
        ];
        let (vertices, segments) = bake(&plants, &[card(1.0), card(0.5), None]);
        assert_eq!(vertices.len(), 3 * CARD_VERTICES);
        assert_eq!(
            segments,
            [
                Segment {
                    kind: 0,
                    first: 0,
                    plants: 1,
                    reach: 2.0
                },
                Segment {
                    kind: 1,
                    first: CARD_VERTICES as u32,
                    plants: 2,
                    reach: 1.5
                },
            ]
        );
        // The plant of kind 0: twice the size, its x turned to -z.
        let [x, y, z, u, v] = vertices[1];
        assert!(
            Vec3::new(x, y, z).distance(Vec3::new(10.0, 0.0, -2.0)) < 1e-5 && (u, v) == (1.0, 0.0)
        );
        assert_eq!(vertices[CARD_VERTICES][0], 0.0, "then kind 1's first");
        assert!(vertices[2 * CARD_VERTICES][0] >= 20.0, "and its second");
    }

    /// A device that traces rays, if this machine has one.
    fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let rays = wgpu::Features::EXPERIMENTAL_RAY_QUERY;
        if !adapter.features().contains(rays) {
            return None;
        }
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: rays,
            required_limits: helio::required_wgpu_limits(adapter.limits()),
            // Acceleration structures are behind wgpu's experimental switch.
            // SAFETY: wgpu asks the caller to accept that an experimental feature may have
            // undefined behaviour in it; this scene accepts that for ray queries.
            experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
            ..Default::default()
        }))
        .ok()
    }

    /// Groups of one plant of one kind, 10 m apart: as many as it was last told.
    struct Coming {
        kinds: [ImpostorWant; 1],
        groups: AtomicU32,
    }

    impl RayPlantSource for Coming {
        fn kinds(&self) -> &[ImpostorWant] {
            &self.kinds
        }

        fn revision(&self) -> u64 {
            u64::from(self.groups.load(Ordering::Relaxed))
        }

        fn groups_near(&self, _: [f64; 3], _: f32, out: &mut Vec<RayPlantGroup>) {
            out.extend(
                (0..self.groups.load(Ordering::Relaxed)).map(|id| RayPlantGroup {
                    id,
                    origin: [10.0 * f64::from(id), 0.0, 0.0],
                    center: [10.0 * f64::from(id), 0.0, 0.0],
                    half_extents: [1.0; 3],
                    count: 1,
                }),
            );
        }

        fn plants_of(&self, _: u32, out: &mut Vec<RayPlant>) {
            out.push(plant(0.0, 1.0, 0));
        }
    }

    #[test]
    fn a_source_that_has_new_groups_is_gathered_again_and_keeps_what_is_baked() {
        let Some((device, queue)) = device() else {
            eprintln!("skipped: no adapter traces rays");
            return;
        };
        let device = Arc::new(device);
        let want = ImpostorWant::new("tree.mesh", "");
        want.publish(Some(7));
        let cards = PlantCards::default();
        cards.set(7, card(1.0));
        let source = Arc::new(Coming {
            kinds: [want],
            groups: AtomicU32::new(2),
        });
        let mut world = World::new();
        let entity = world.spawn();
        world.insert(entity, RayPlants(source.clone()));
        let mut scene = PlantScene::new(cards);
        let (mut blas, mut pool, mut next) =
            (BlasManager::new(device.clone()), ProxyPool::default(), 1);
        let mut frame = |scene: &mut PlantScene| {
            let mut encoder = device.create_command_encoder(&Default::default());
            scene.sync(
                &world,
                DVec3::ZERO,
                100.0,
                Baking {
                    device: &device,
                    queue: &queue,
                    encoder: &mut encoder,
                    blas: &mut blas,
                    next_id: &mut next,
                    pool: &mut pool,
                    triangles: u64::MAX,
                },
            );
            let mut baked: Vec<(u32, u64)> =
                scene.baked.iter().map(|(k, b)| (k.1, b.blas)).collect();
            baked.sort_unstable();
            baked
        };
        let first = frame(&mut scene);
        assert_eq!(first.len(), 2);
        assert_eq!(frame(&mut scene), first, "nothing new");
        source.groups.store(3, Ordering::Relaxed);
        let more = frame(&mut scene);
        assert_eq!((more.len(), &more[..2]), (3, &first[..]));
        source.groups.store(1, Ordering::Relaxed);
        assert_eq!(frame(&mut scene), first[..1], "what left is dropped");
    }

    /// The TLAS's slot lists.
    #[derive(Default)]
    struct Lists {
        entities: Vec<Entity>,
        instances: Vec<TlasInstanceInput>,
        masks: Vec<u8>,
        table: RayTable,
        moved: Vec<usize>,
    }

    impl Lists {
        fn slots(&mut self) -> Slots<'_> {
            Slots {
                entities: &mut self.entities,
                instances: &mut self.instances,
                masks: &mut self.masks,
                table: &mut self.table,
                moved: &mut self.moved,
            }
        }

        /// A mesh joins, of two sections.
        fn join(&mut self, geometry_id: u64) {
            let custom_data = self.table.add(&[RayInstance::default(); 2], 0);
            self.entities.push(Entity::DANGLING);
            self.instances.push(TlasInstanceInput {
                geometry_id,
                transform: [0.0; 12],
                custom_data,
            });
            self.masks.push(1);
        }

        fn geometry(&self) -> Vec<u64> {
            self.instances.iter().map(|i| i.geometry_id).collect()
        }
    }

    /// Two groups baked, BLAS 90 at x 100 and BLAS 91 at x 200.
    fn scene() -> PlantScene {
        let mut scene = PlantScene::new(PlantCards::default());
        for id in 0..2 {
            let group = RayPlantGroup {
                id,
                origin: [100.0 * f64::from(id + 1), 0.0, 0.0],
                center: [0.0; 3],
                half_extents: [1.0; 3],
                count: 1,
            };
            let rows = vec![
                RayInstance {
                    flags: RAY_INSTANCE_CARD,
                    ..RayInstance::default()
                };
                1 + id as usize
            ];
            let baked = Baked {
                group,
                blas: 90 + u64::from(id),
                vertices: Range { start: 0, len: 9 },
                rows,
                plants: 5,
            };
            scene.baked.insert((Entity::DANGLING, id), baked);
        }
        scene
    }

    #[test]
    fn the_tail_follows_the_meshes_and_leaves_them_as_they_were() {
        let mut lists = Lists::default();
        (0..3).for_each(|id| lists.join(id));
        let rows = lists.table.live();
        let mut plants = scene();
        let origin = DVec3::new(10.0, 0.0, 0.0);
        assert!(!plants.is_placed(origin));
        plants.attach(origin, lists.slots());
        assert!(
            plants.is_placed(origin) && !plants.is_placed(DVec3::ZERO),
            "another frame's origin is another place"
        );
        assert_eq!((plants.len(), plants.plants()), (2, 10));
        assert_eq!(lists.geometry()[..3], [0, 1, 2]);
        for slot in 3..5 {
            let instance = lists.instances[slot];
            let nth = instance.geometry_id - 90;
            assert_eq!(
                instance.transform[3],
                100.0 * (nth + 1) as f32 - 10.0,
                "from the frame's origin"
            );
            for row in 0..=nth as usize {
                let row = lists.table.rows()[instance.custom_data as usize + row];
                assert_eq!(
                    (row.instance as usize, row.flags),
                    (slot, RAY_INSTANCE_CARD),
                    "its rows name its slot"
                );
            }
            assert_eq!(
                (lists.masks[slot], lists.entities[slot]),
                (RAY_CARD_MASK, Entity::DANGLING)
            );
            assert!(lists.moved.contains(&slot));
        }

        lists.moved.push(0);
        assert!(plants.detach(lists.slots()));
        assert!(!plants.detach(lists.slots()), "nothing left to take off");
        assert_eq!(
            (lists.geometry(), lists.table.live()),
            (vec![0, 1, 2], rows),
            "its rows are free"
        );
        assert_eq!(
            (lists.masks.len(), lists.entities.len(), &lists.moved[..]),
            (3, 3, &[0][..])
        );
        // A mesh takes the next slot, the tail the ones after it.
        lists.join(3);
        plants.attach(origin, lists.slots());
        assert_eq!(lists.geometry()[..4], [0, 1, 2, 3]);
        assert_eq!(
            lists.table.rows()[lists.instances[4].custom_data as usize].instance,
            4
        );
    }
}
