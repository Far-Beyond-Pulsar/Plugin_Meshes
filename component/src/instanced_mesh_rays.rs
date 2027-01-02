//! Mesh instance sets in the ray-traced scene: the instances that matter most
//! at the eye, at most [`RaySets::most`] of all the sets together.
//!
//! ```text
//! InstancedMeshHost    RaySets          what is placed where, made when a set changes
//! a worker             gather           cells by size over distance, their records read from the file
//! WorldRayScene        a template       the mesh's holder: its BLAS, its rows; no slot of its own
//!                      NearInstances    the TLAS slots after the meshes, before the plants, which come and go without them
//! ```
//!
//! An instance has no entity: its slot's is [`Entity::DANGLING`], as a group of
//! plants' (`crate::plant_scene`), and it comes off the end of the lists before a mesh
//! joins or leaves. A new gathering takes over from the last once its meshes'
//! structures are built, so no instance leaves before those that follow it are
//! there. It is an instance of the holder's own BLAS, which holds the
//! mesh's fallback triangles where the mesh has clusters. An emissive section
//! shines on what a ray finds it from; it is no light that is sampled.
//!
//! What is left out can keep its shade as aggregate geometry
//! ([`crate::ray_standins`]), which holds its slots after these.

#![cfg_attr(test, expect(clippy::disallowed_methods))]

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use glam::{DMat4, DVec3, Mat3, Mat4, Vec3};
use helio_core::TlasInstanceInput;
use helio_mesh_api::RayInstance;
use pulsar_scenedb::Entity;

use crate::instanced_mesh_host::Placements;
use crate::ray_standins::{Brick, Shades, Standin, StandinSet, StandinSettings, Standins};
use crate::ray_table::RayTable;

/// The mask of the instances' and stand-ins' slots: the world's space, casters that never move.
const SET_MASK: u8 = helio_mesh_api::ray_instance_mask(0, false);

/// The sets as rays need them, made anew by the host when one changed.
#[derive(Default)]
pub(crate) struct RaySets {
    pub(crate) revision: u64,
    /// The most instances traced. Each is a TLAS instance and a row a section, and
    /// the TLAS is built from all of them when one of them changes.
    pub(crate) most: usize,
    /// Whether the last gathering left some out for that.
    pub(crate) beyond: AtomicBool,
    /// How many it kept.
    pub(crate) traced: AtomicUsize,
    /// What is kept of the instances past `most` (`crate::ray_standins`).
    pub(crate) standins: StandinSettings,
    pub(crate) sets: Vec<RaySet>,
}

#[derive(Clone)]
pub(crate) struct RaySet {
    pub(crate) placements: Arc<Placements>,
    /// The entity that holds its mesh.
    pub(crate) mesh: Entity,
    pub(crate) object: DMat4,
    /// The mesh's bounding sphere, in its own space.
    pub(crate) bounds: [f32; 4],
    /// Its draw distance, 0 for none.
    pub(crate) draw_distance: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct NearInstance {
    pub(crate) mesh: Entity,
    pub(crate) world: DMat4,
}

/// Whether a sphere so far away and so large is traced (the settings' criterion).
pub(crate) trait Traces: Fn(f64, f64) -> bool + Send + 'static {}
impl<F: Fn(f64, f64) -> bool + Send + 'static> Traces for F {}

/// What there is of a mesh to trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Structure {
    Built,
    Coming,
    /// Nothing to wait for: it could not be built, or has nothing a ray meets.
    Never,
}

/// How long a gathering waits for its structures; then it is traced without those.
const WAIT: Duration = Duration::from_secs(2);

/// What a gathering was made for.
#[derive(Clone, Copy, PartialEq)]
struct Asked {
    eye: DVec3,
    revision: u64,
    shades: u64,
}

/// What the stand-ins are gathered with: the set meshes' covering areas, their
/// revision and how far from the eye they reach.
#[derive(Clone, Default)]
pub(crate) struct StandinInput {
    pub(crate) shades: Shades,
    pub(crate) revision: u64,
    pub(crate) radius: f64,
}

#[derive(Default)]
pub(crate) struct NearInstances {
    near: Vec<NearInstance>,
    /// The sets' revision they are of.
    revision: u64,
    /// The ones to follow, their revision, and since when any have waited.
    next: Option<(Vec<NearInstance>, Standins, u64)>,
    waiting: Option<Instant>,
    /// The holders of the meshes in `near` and `next`.
    templates: HashSet<Entity>,
    asked: Option<Asked>,
    reading: Option<mpsc::Receiver<(Vec<NearInstance>, Standins)>>,
    standins: Standins,
    /// The slots held after the meshes': each one's first row and their count.
    rows: Vec<(u32, u32)>,
    stale: bool,
}

impl NearInstances {
    /// `count` instances of the mesh `holder` holds, about to be traced.
    #[cfg(test)]
    pub(crate) fn of(holder: Entity, count: usize) -> Self {
        Self {
            near: vec![
                NearInstance {
                    mesh: holder,
                    world: DMat4::IDENTITY
                };
                count
            ],
            templates: HashSet::from([holder]),
            stale: true,
            ..Default::default()
        }
    }

    /// Slots held.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether `entity` holds a mesh that is traced where the sets place it.
    pub(crate) fn is_template(&self, entity: Entity) -> bool {
        self.templates.contains(&entity)
    }

    /// Stand-ins among the slots held, and the cells left out.
    pub(crate) fn standins(&self) -> (usize, usize) {
        let held = if self.rows.is_empty() {
            0
        } else {
            self.standins.cells.len()
        };
        (held, self.standins.left_out)
    }

    /// The slots have to be made again: a template, its BLAS or the origin changed.
    pub(crate) fn invalidate(&mut self) {
        self.stale =
            !self.near.is_empty() || !self.standins.cells.is_empty() || !self.rows.is_empty();
    }

    pub(crate) fn is_stale(&self) -> bool {
        self.stale
    }

    /// Forgets where the eye was, so the next [`Self::gather`] looks again.
    pub(crate) fn retest(&mut self) {
        self.asked = None;
    }

    /// Takes what a worker gathered and sets the next one off when the sets changed
    /// or the eye went further than `far`. The holders whose meshes are newly wanted are
    /// returned; [`Self::advance`] traces them.
    pub(crate) fn gather(
        &mut self,
        sets: &Arc<RaySets>,
        standins: &StandinInput,
        eye: DVec3,
        far: f64,
        traces: impl Traces,
    ) -> Vec<Entity> {
        let mut changed = Vec::new();
        if let Some(reading) = &self.reading {
            let read = match reading.try_recv() {
                Err(mpsc::TryRecvError::Empty) => return changed,
                read => read.unwrap_or_default(),
            };
            let (read, cells) = read;
            self.reading = None;
            let revision = self.asked.map_or(0, |asked| asked.revision);
            // Even one alike replaces what waited before it.
            for mesh in read.iter().map(|near| near.mesh) {
                if self.templates.insert(mesh) {
                    changed.push(mesh);
                }
            }
            self.next = Some((read, cells, revision));
        }
        let now = Asked {
            eye,
            revision: sets.revision,
            shades: standins.revision,
        };
        if self.asked.is_some_and(|was| {
            (was.revision, was.shades) == (now.revision, now.shades) && was.eye.distance(eye) <= far
        }) {
            return changed;
        }
        self.asked = Some(now);
        if sets.sets.is_empty() && self.near.is_empty() && self.standins.cells.is_empty() {
            return changed;
        }
        let sets = Arc::clone(sets);
        let standins = standins.clone();
        let (tx, rx) = mpsc::channel();
        helio_tasks::submit(
            helio_tasks::JobSpec::new("Find mesh instances near the eye for rays".to_owned())
                .owner("meshes"),
            move |task| {
                task.set_phase("Reading instance records");
                let near = nearest(&sets, eye, &traces);
                task.set_phase("Gathering stand-ins");
                let cells = standins_of(&sets, &standins, &near, eye);
                let _ = tx.send((near, cells));
            },
        );
        self.reading = Some(rx);
        changed
    }

    /// Traces what was gathered last, once `structure` waits for none of its meshes. At
    /// once where the sets themselves changed (an edit shows) or nothing was traced. The
    /// holders that are no longer wanted are returned.
    pub(crate) fn advance(
        &mut self,
        now: Instant,
        structure: impl Fn(Entity) -> Structure,
    ) -> Vec<Entity> {
        let Some((next, _, revision)) = &self.next else {
            return Vec::new();
        };
        let wanted: HashSet<Entity> = next.iter().map(|near| near.mesh).collect();
        let since = *self.waiting.get_or_insert(now);
        let at_once = *revision != self.revision || self.near.is_empty();
        if !at_once
            && now.saturating_duration_since(since) < WAIT
            && wanted
                .iter()
                .any(|&mesh| structure(mesh) == Structure::Coming)
        {
            return Vec::new();
        }
        self.waiting = None;
        let Some((next, standins, revision)) = self.next.take() else {
            return Vec::new();
        };
        self.revision = revision;
        if next != self.near || standins != self.standins {
            (self.near, self.standins) = (next, standins);
            self.stale = true;
        }
        let left = self.templates.difference(&wanted).copied().collect();
        self.templates = wanted;
        left
    }

    /// Takes the slots off the ends of the lists; the last goes first, so no other changes place.
    pub(crate) fn detach(
        &mut self,
        slots: &mut Vec<Entity>,
        instances: &mut Vec<TlasInstanceInput>,
        masks: &mut Vec<u8>,
        table: &mut RayTable,
        moved_slots: &mut Vec<usize>,
    ) -> bool {
        if self.rows.is_empty() {
            return false;
        }
        let base = slots.len() - self.rows.len();
        while let Some((first, count)) = self.rows.pop() {
            table.remove(base + self.rows.len(), first, count as usize, 0);
        }
        slots.truncate(base);
        instances.truncate(base);
        masks.truncate(base);
        moved_slots.retain(|&slot| slot < base);
        self.stale = true;
        true
    }

    /// Puts the instances on the ends of the lists. `template` answers a holder's BLAS
    /// and rows once its BLAS is built.
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn attach<'a>(
        &mut self,
        template: impl Fn(Entity) -> Option<(u64, &'a [RayInstance])>,
        brick: impl Fn(u8) -> Option<(u64, Brick)>,
        transform: impl Fn(DMat4) -> [f32; 12],
        standin_transform: impl Fn(&Standin) -> [f32; 12],
        slots: &mut Vec<Entity>,
        instances: &mut Vec<TlasInstanceInput>,
        masks: &mut Vec<u8>,
        table: &mut RayTable,
        moved_slots: &mut Vec<usize>,
    ) {
        debug_assert!(self.rows.is_empty(), "attached twice");
        for near in &self.near {
            let Some((geometry_id, rows)) = template(near.mesh) else {
                continue;
            };
            let first = table.add(rows, 0);
            self.rows.push((first, rows.len() as u32));
            moved_slots.push(slots.len());
            slots.push(Entity::DANGLING);
            instances.push(TlasInstanceInput {
                geometry_id,
                transform: transform(near.world),
                custom_data: first,
            });
            masks.push(SET_MASK);
        }
        for cell in &self.standins.cells {
            let Some((geometry_id, brick)) = brick(cell.level) else {
                continue;
            };
            let first = table.add(&[cell.row(&brick)], 0);
            self.rows.push((first, 1));
            moved_slots.push(slots.len());
            slots.push(Entity::DANGLING);
            instances.push(TlasInstanceInput {
                geometry_id,
                transform: standin_transform(cell),
                custom_data: first,
            });
            masks.push(SET_MASK);
        }
        self.stale = false;
    }
}

/// The stand-ins of what `near` leaves of the sets.
fn standins_of(
    sets: &RaySets,
    input: &StandinInput,
    near: &[NearInstance],
    eye: DVec3,
) -> Standins {
    if !sets.standins.on {
        return Standins::default();
    }
    let clumps: Vec<_> = sets
        .sets
        .iter()
        .map(|set| {
            set.placements
                .clumps
                .read()
                .unwrap_or_else(|p| p.into_inner())
        })
        .collect();
    crate::ray_standins::gather(
        sets.sets
            .iter()
            .zip(&clumps)
            .map(|(set, clumps)| StandinSet {
                clumps,
                mesh: set.mesh,
                object: set.object,
                bounds: set.bounds,
                draw_distance: set.draw_distance,
            }),
        &input.shades,
        near.iter().map(|near| (near.mesh, near.world)),
        eye,
        input.radius,
        sets.standins,
    )
}

/// The instances that look largest from `eye`, of those `traces` keeps,
/// at most [`RaySets::most`]. Whole cells are read, those first that may hold the
/// largest-looking, until no cell left can hold one larger than the last one kept: a
/// cell around the eye promises more than its small pieces hold, and thousands of those
/// come before the cell of a cliff that shades everything.
fn nearest(sets: &RaySets, eye: DVec3, traces: &impl Fn(f64, f64) -> bool) -> Vec<NearInstance> {
    let mut cells: Vec<(f64, usize, usize)> = Vec::new();
    for (at, set) in sets.sets.iter().enumerate() {
        let offset = Vec3::from_slice(&set.bounds).length();
        let stretch = stretch_of(set.object);
        let reaches = set
            .placements
            .reach
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        for (cell_at, (cell, reach)) in set.placements.cells().iter().zip(&reaches).enumerate() {
            let (min, max) = (
                Vec3::from(cell.min).as_dvec3(),
                Vec3::from(cell.max).as_dvec3(),
            );
            // The largest piece a cell may hold, and how near its middle may be: a piece's
            // middle lies off its position, and the cell's box holds the positions.
            let reach = f64::from(Vec3::from(*reach).length()) * stretch;
            let radius = f64::from(set.bounds[3]) * reach;
            let center = set.object.transform_point3((min + max) * 0.5);
            let around = (max - min).length() * 0.5 * stretch + f64::from(offset) * reach;
            let distance = (center.distance(eye) - around).max(0.0);
            if traces(distance, radius)
                && (set.draw_distance <= 0.0 || distance < f64::from(set.draw_distance))
            {
                cells.push((radius / distance.max(1.0), at, cell_at));
            }
        }
    }
    cells.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
    let mut found: Vec<(f64, NearInstance)> = Vec::new();
    let (mut taken, mut dropped) = (0, false);
    while taken < cells.len() {
        let full = found.len() >= sets.most;
        if full
            && found
                .last()
                .is_none_or(|smallest| cells[taken].0 <= smallest.0)
        {
            break;
        }
        let (first, mut held) = (taken, 0);
        while taken < cells.len() && held < 2 * sets.most {
            let (_, set, cell) = cells[taken];
            held += sets.sets[set].placements.cells()[cell].count as usize;
            taken += 1;
        }
        // By set and place in the file: one open file, read forwards.
        cells[first..taken].sort_by_key(|(_, set, cell)| (*set, *cell));
        read_cells(sets, &cells[first..taken], eye, traces, &mut found);
        // Stable: the same eye gives the same list.
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        dropped |= found.len() > sets.most;
        found.truncate(sets.most);
    }
    sets.beyond
        .store(dropped || taken < cells.len(), Ordering::Relaxed);
    sets.traced.store(found.len(), Ordering::Relaxed);
    found.into_iter().map(|(_, near)| near).collect()
}

/// Adds the instances of `cells` (bound, set, cell) that `traces` keeps to `found`, each
/// with how large it looks from `eye`.
fn read_cells(
    sets: &RaySets,
    cells: &[(f64, usize, usize)],
    eye: DVec3,
    traces: &impl Fn(f64, f64) -> bool,
    found: &mut Vec<(f64, NearInstance)>,
) {
    let mut open = None;
    for &(_, at, cell) in cells {
        let set = &sets.sets[at];
        let placements = &set.placements;
        if open
            .as_ref()
            .is_none_or(|(path, _)| *path != &placements.path)
        {
            // A file that cannot be read is a finding of the host's.
            let Ok(file) = engine_fs::virtual_fs::open_read(&placements.path) else {
                continue;
            };
            open = Some((&placements.path, file));
        }
        let Some((_, file)) = &mut open else { continue };
        let cell = &placements.cells()[cell];
        let Ok(records) = placements
            .index
            .records(file, placements.set, cell.first, cell.count)
        else {
            continue;
        };
        for record in records {
            let local = Mat4::from_mat3_translation(
                Mat3::from_cols_array_2d(&record.columns()),
                record.position.into(),
            );
            let world = set.object * local.as_dmat4();
            let center = world.transform_point3(Vec3::from_slice(&set.bounds).as_dvec3());
            let distance = center.distance(eye);
            let radius = f64::from(set.bounds[3]) * stretch_of(world);
            if traces(distance, radius)
                && (set.draw_distance <= 0.0 || distance < f64::from(set.draw_distance))
            {
                found.push((
                    radius / distance.max(1.0),
                    NearInstance {
                        mesh: set.mesh,
                        world,
                    },
                ));
            }
        }
    }
}

/// A bound on how much `m` lengthens a vector.
fn stretch_of(m: DMat4) -> f64 {
    (m.x_axis.truncate().length_squared()
        + m.y_axis.truncate().length_squared()
        + m.z_axis.truncate().length_squared())
    .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_mesh_api::{MeshInstanceIndex, MeshInstanceRecord, write_mesh_instances};

    fn sets(path: std::path::PathBuf, count: usize) -> RaySets {
        let records: Vec<MeshInstanceRecord> = (0..count)
            .map(|i| {
                let mirror = if i % 2 == 0 { -1.0 } else { 1.0 };
                let axes = [[mirror, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.5]];
                MeshInstanceRecord::new(
                    [(i % 200) as f32 * 4.0, 0.0, (i / 200) as f32 * 4.0],
                    axes,
                    0,
                )
                .unwrap()
            })
            .collect();
        let mut sets = [("piece".to_owned(), records)];
        write_mesh_instances(&mut std::fs::File::create(&path).unwrap(), &mut sets).unwrap();
        let index = MeshInstanceIndex::read(&mut std::fs::File::open(&path).unwrap()).unwrap();
        let reach = vec![[1.0, 2.0, 0.5]; index.sets[0].cells.len()];
        let placements = Placements {
            path,
            index: Arc::new(index),
            set: 0,
            reach: reach.into(),
            clumps: Default::default(),
            mesh: Default::default(),
        };
        RaySets {
            revision: 1,
            most: 4096,
            beyond: AtomicBool::default(),
            traced: AtomicUsize::default(),
            standins: Default::default(),
            sets: vec![RaySet {
                placements: Arc::new(placements),
                mesh: Entity::DANGLING,
                object: DMat4::from_translation(DVec3::new(0.0, 5.0, 0.0)),
                bounds: [0.0, 0.0, 0.0, 1.0],
                draw_distance: 0.0,
            }],
        }
    }

    #[test]
    fn the_nearest_instances_are_traced_and_no_more_than_the_bound() {
        let dir = std::env::temp_dir().join(format!("pulsar_ray_sets_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut sets = sets(dir.join("near.meshinstances"), 40_000);
        let eye = DVec3::new(400.0, 5.0, 400.0);
        let near = nearest(&sets, eye, &|distance, _| distance < 40.0);
        // A disc of 40 m on a grid of 4 m.
        let expected = std::f64::consts::PI * 100.0;
        assert!(
            (near.len() as f64 - expected).abs() < 20.0,
            "{}",
            near.len()
        );
        assert!(
            near.iter()
                .all(|n| n.world.w_axis.truncate().distance(eye) < 40.0)
        );
        assert!(
            near.iter().any(|n| n.world.determinant() < 0.0),
            "mirrors stay mirrors"
        );
        let all = nearest(&sets, eye, &|_, _| true);
        assert_eq!(all.len(), 4096);
        assert!(sets.beyond.load(Ordering::Relaxed));
        let farthest = all
            .iter()
            .map(|n| n.world.w_axis.truncate().distance(eye))
            .fold(0.0, f64::max);
        assert!(farthest < 200.0, "the ones around the eye: {farthest}");
        sets.most = 100;
        assert_eq!(nearest(&sets, eye, &|_, _| true).len(), 100);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Thousands of small pieces around the eye, in cells tens of metres wide, and one large
    /// piece far behind them: it looks larger than any of them, though each cell around the
    /// eye might hold a piece right at it.
    #[test]
    fn a_large_instance_far_off_is_traced_before_small_ones_around_the_eye() {
        let dir =
            std::env::temp_dir().join(format!("pulsar_ray_sets_large_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("large.meshinstances");
        let at = |position, size: f32| {
            MeshInstanceRecord::new(
                position,
                [[size, 0.0, 0.0], [0.0, size, 0.0], [0.0, 0.0, size]],
                0,
            )
            .unwrap()
        };
        let pebbles = (0..40_000)
            .map(|i| at([(i % 200) as f32 * 4.0, 0.0, (i / 200) as f32 * 4.0], 0.5))
            .collect();
        let mut file = [
            ("pebble".to_owned(), pebbles),
            ("cliff".to_owned(), vec![at([402.0, 0.0, 582.0], 60.0)]),
        ];
        write_mesh_instances(&mut std::fs::File::create(&path).unwrap(), &mut file).unwrap();
        let index =
            Arc::new(MeshInstanceIndex::read(&mut std::fs::File::open(&path).unwrap()).unwrap());
        let of = |set: usize, size: f32| RaySet {
            placements: Arc::new(Placements {
                path: path.clone(),
                index: index.clone(),
                set,
                reach: vec![[size; 3]; index.sets[set].cells.len()].into(),
                clumps: Default::default(),
                mesh: Default::default(),
            }),
            mesh: Entity::DANGLING,
            object: DMat4::IDENTITY,
            bounds: [0.0, 0.0, 0.0, 1.0],
            draw_distance: 0.0,
        };
        let pebbles_first = index.sets[0].name == "pebble";
        let sizes = if pebbles_first {
            [0.5, 60.0]
        } else {
            [60.0, 0.5]
        };
        let sets = RaySets {
            revision: 1,
            most: 256,
            beyond: AtomicBool::default(),
            traced: AtomicUsize::default(),
            standins: Default::default(),
            sets: vec![of(0, sizes[0]), of(1, sizes[1])],
        };
        let eye = DVec3::new(402.0, 1.0, 402.0);
        let near = nearest(&sets, eye, &|_, _| true);
        assert_eq!(near.len(), 256);
        assert!(near[0].world.w_axis.z == 582.0, "the cliff looks largest");
        // And the pebbles kept are the nearest ones: 255 of a 4 m grid lie within 36 m.
        let farthest = near[1..]
            .iter()
            .map(|n| n.world.w_axis.truncate().distance(eye))
            .fold(0.0, f64::max);
        assert!(farthest < 40.0, "{farthest}");
        assert!(sets.beyond.load(Ordering::Relaxed));
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The next instances wait for their meshes' structures, but not for one that will not
    /// come, nor for ever, nor after an edit.
    #[test]
    fn the_old_instances_stay_until_the_new_ones_can_be_traced() {
        let mut world = pulsar_scenedb::World::new();
        let (a, b) = (world.spawn(), world.spawn());
        let of = |mesh| {
            vec![NearInstance {
                mesh,
                world: DMat4::IDENTITY,
            }]
        };
        let start = Instant::now();
        let waiting = |revision| NearInstances {
            near: of(a),
            revision: 1,
            next: Some((of(b), Standins::default(), revision)),
            templates: HashSet::from([a, b]),
            ..Default::default()
        };
        let mut near = waiting(1);
        assert!(near.advance(start, |_| Structure::Coming).is_empty());
        assert!(near.near == of(a) && near.is_template(b) && !near.is_stale());
        assert_eq!(near.advance(start, |_| Structure::Built), [a]);
        assert!(near.near == of(b) && !near.is_template(a) && near.is_stale());
        assert!(
            near.advance(start, |_| Structure::Built).is_empty(),
            "nothing waits"
        );

        assert_eq!(waiting(1).advance(start, |_| Structure::Never), [a]);
        assert_eq!(
            waiting(2).advance(start, |_| Structure::Coming),
            [a],
            "an edit"
        );
        let mut near = waiting(1);
        near.advance(start, |_| Structure::Coming);
        assert_eq!(near.advance(start + WAIT, |_| Structure::Coming), [a]);
    }

    #[test]
    fn slots_go_on_the_end_and_come_off_again() {
        let mut table = RayTable::default();
        let first = table.add(&[RayInstance::default()], 0);
        let mut slots = vec![Entity::DANGLING];
        let mut instances = vec![TlasInstanceInput {
            geometry_id: 1,
            transform: [0.0; 12],
            custom_data: first,
        }];
        let (mut masks, mut moved) = (vec![1u8], Vec::new());
        let mut near = NearInstances {
            near: vec![
                NearInstance {
                    mesh: Entity::DANGLING,
                    world: DMat4::IDENTITY
                };
                3
            ],
            stale: true,
            ..Default::default()
        };
        let rows = [RayInstance::default(); 2];
        near.attach(
            |_| Some((7, &rows[..])),
            |_| None,
            |_| [1.0; 12],
            |_| [0.0; 12],
            &mut slots,
            &mut instances,
            &mut masks,
            &mut table,
            &mut moved,
        );
        assert_eq!(
            (near.len(), slots.len(), masks.len(), near.is_stale()),
            (3, 4, 4, false)
        );
        assert!(instances[1..].iter().all(|i| i.geometry_id == 7));
        assert_eq!(table.live(), 7);
        assert!(near.detach(
            &mut slots,
            &mut instances,
            &mut masks,
            &mut table,
            &mut moved
        ));
        assert_eq!(
            (
                slots.len(),
                instances.len(),
                masks.len(),
                table.live(),
                moved.len()
            ),
            (1, 1, 1, 1, 0)
        );
        assert!(near.is_stale(), "they come back");
    }
}
