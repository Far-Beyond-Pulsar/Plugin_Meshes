//! The mesh instance sets of one renderer's scene
//! ([`InstancedMeshComponent`]): reads their files onto the GPU and keeps the
//! rows the passes draw them from.
//!
//! ```text
//! component instance   InstancedMeshComponent, and written here:
//!                      OwnedGeometryWants (its mesh, held by crate::owned_geometry_host;
//!                      withdrawn far away in a level that streams, see [`distance`])
//!                      InstancedMeshPlacements (what picking reads)
//! a file               a worker reads its index once: sets and cells
//! a set                gets a range of the records and one of the cells, then
//!                      workers read both, BATCH_RECORDS at a time, one batch in
//!                      flight, straight to the upload; no copy stays
//! InstancedMeshPublisher   MESH_SET_RECORDS, MESH_SET_CELLS, MESH_SETS, MESH_SET_DRAWS,
//!                          MESH_SET_PROXIES
//! MeshSetLink          the table the passes size their work by; their report back
//! ```
//!
//! A frame in which nothing changed compares counters. Objects that move cost a look
//! up each; when one of them places a set, the set rows are written again. Sets of
//! one mesh and materials share their draws. No work is ever done an instance outside
//! loading.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, RwLock, mpsc};
use std::time::{Duration, Instant};

use engine_backend::scene::SharedScene;
use helio_core::{SceneDerivation, SceneDerivationContext, SceneDerivationOutput};
use helio_mesh_api::instance_set_rows::*;
use helio_mesh_api::{
    DrawSegment, MeshInstanceCell, MeshInstanceIndex, MeshInstanceRecord, OwnedGeometryWant,
    OwnedGeometryWants, RASTER_FLAG_REVERSED_WINDING, ShadingBucket,
};
use helio_vg_format::VG_ASSET_READY_FLAG_READY;
use helio_vg_stream::VgRuntime;
use helio_vg_stream::ranges::{Range, RangeAlloc};
use pulsar_findings::{Category, Finding, Severity};
use pulsar_scene_model::attachments::{ComponentOwner, enabled_components};
use pulsar_scene_model::{Parent, Transform, Visibility};
use pulsar_scenedb::{ChangeCursor, ChangeRead, ComponentChange, Entity, World};

use crate::components::{InstancedMeshComponent, StaticMeshComponent};
use crate::instanced_mesh_rays::{RaySet, RaySets};
use crate::instanced_mesh_settings::ray_standins;
use crate::owned_geometry_host::OwnedGeometryHost;
use crate::virtual_geometry_instances::Output;

pub mod distance;

/// Records read and uploaded at a time (8 MiB).
const BATCH_RECORDS: u32 = 1 << 18;
/// The record and cell buffers grow in steps of this many rows, not by
/// doubling: they are the largest the sets own.
const STEP: u32 = 1 << 15;

/// Where a set's placements are, for what looks at them on the CPU (picking):
/// written by the host onto the component's own entity once its file is read.
#[derive(Clone)]
pub struct InstancedMeshPlacements(pub Arc<Placements>);

/// One loaded set of a file.
pub struct Placements {
    pub path: PathBuf,
    pub index: Arc<MeshInstanceIndex>,
    pub set: usize,
    /// How far a cell's records reach from their positions
    /// ([`MeshSetCell::reach`]), of the cells loaded so far.
    pub reach: RwLock<Vec<[f32; 3]>>,
    /// Where the instances of the cells loaded so far are and how much they
    /// cover, for the rays' stand-ins ([`crate::ray_standins`]).
    pub(crate) clumps: RwLock<Vec<crate::ray_standins::Clump>>,
    /// The entity holding the mesh.
    pub mesh: RwLock<Option<Entity>>,
}

impl Placements {
    pub fn count(&self) -> u32 {
        self.index.sets[self.set].record_count
    }

    pub fn cells(&self) -> &[MeshInstanceCell] {
        &self.index.sets[self.set].cells
    }
}

/// What a component asks for that its set is made from.
#[derive(Clone, PartialEq)]
struct Source {
    path: PathBuf,
    set: u32,
}

/// One component's set.
struct Set {
    owner: Entity,
    authored: InstancedMeshComponent,
    source: Source,
    want: OwnedGeometryWant,
    /// Its mesh is not asked for ([`distance`]): the set is not drawn or traced.
    released: bool,
    /// Where its object was when that was last decided.
    judged: MeshSetPlace,
    /// Tells this loading of the set from another in what a worker sends back.
    load: u64,
    state: Loading,
    object: MeshSetPlace,
    prev_object: MeshSetPlace,
    shown: bool,
}

enum Loading {
    /// Its file's index is not read, or the set has no room.
    Waiting,
    Placed {
        placements: Arc<Placements>,
        records: Range,
        cells: Range,
        cells_asked: u32,
        cells_held: u32,
    },
    Failed(String),
}

impl Set {
    fn holds_records(&self) -> bool {
        matches!(&self.state, Loading::Placed { cells_held, .. } if *cells_held > 0)
    }

    fn is_loading(&self) -> bool {
        match &self.state {
            Loading::Waiting => true,
            Loading::Placed {
                cells_held,
                placements,
                ..
            } => (*cells_held as usize) < placements.cells().len(),
            Loading::Failed(_) => false,
        }
    }
}

enum File {
    Reading(mpsc::Receiver<Result<MeshInstanceIndex, String>>),
    Read(Arc<MeshInstanceIndex>),
    Failed(String),
}

/// Consecutive cells of one set for a worker to read.
struct Piece {
    load: u64,
    placements: Arc<Placements>,
    row: u32,
    first_cell: u32,
    cell_count: u32,
    record_base: u32,
    cell_base: u32,
}

/// A piece as read, ready to be written.
struct Read {
    load: u64,
    cell_count: u32,
    records: Result<(u32, Vec<MeshInstanceRecord>), String>,
    cells: (u32, Vec<MeshSetCell>),
    clumps: Vec<crate::ray_standins::Clump>,
}

/// What the publisher has to write.
#[derive(Default)]
struct Pending {
    /// Rows the record and cell buffers have to hold.
    record_rows: u32,
    cell_rows: u32,
    records: Vec<(u32, Vec<MeshInstanceRecord>)>,
    cells: Vec<(u32, Vec<MeshSetCell>)>,
    sets: Option<Vec<MeshSetRow>>,
    draws: Option<Vec<MeshSetDraw>>,
    proxies: Option<Vec<MeshSetProxy>>,
}

/// The sets of one renderer's scene. See the module doc.
pub(crate) struct InstancedMeshHost {
    link: MeshSetLink,
    pending: Arc<Mutex<Pending>>,
    sets: HashMap<Entity, Set>,
    /// The entity each set row stands for.
    rows: Vec<Option<Entity>>,
    files: HashMap<PathBuf, File>,
    records: RangeAlloc,
    cells: RangeAlloc,
    /// The most rows either buffer may have; set with the device.
    most_records: u32,
    most_cells: u32,
    reading: Option<mpsc::Receiver<Vec<Read>>>,
    loads: u64,
    cursors: Option<[ChangeCursor; 2]>,
    changes: Vec<ComponentChange>,
    /// The wants and the clusters as the rows were last made from.
    seen: Option<(u64, u64)>,
    shadow_revision: u64,
    rebuild_asked: bool,
    findings: Findings,
    reported: Option<Reported>,
    rays: Arc<RaySets>,
    /// What moves or hides an object, and the objects the sets stand on with everything
    /// above them.
    places: Option<Places>,
    watched: HashSet<Entity>,
    arrivals: Arrivals,
    distance: distance::Distance,
}

struct Places {
    transforms: ChangeCursor,
    parents: ChangeCursor,
    visibility: ChangeCursor,
}

impl InstancedMeshHost {
    pub(crate) fn new() -> Self {
        Self {
            link: MeshSetLink::default(),
            pending: Arc::default(),
            sets: HashMap::new(),
            rows: Vec::new(),
            files: HashMap::new(),
            records: RangeAlloc::new(0),
            cells: RangeAlloc::new(0),
            most_records: 0,
            most_cells: 0,
            reading: None,
            loads: 0,
            cursors: None,
            changes: Vec::new(),
            seen: None,
            shadow_revision: 0,
            rebuild_asked: false,
            findings: Findings::default(),
            reported: None,
            rays: Arc::default(),
            places: None,
            watched: HashSet::new(),
            arrivals: Arrivals::default(),
            distance: Default::default(),
        }
    }

    /// What a renderer's configuration carries to the sets' passes.
    pub(crate) fn link(&self) -> MeshSetLink {
        self.link.clone()
    }

    pub(crate) fn derivation(&mut self, device: &wgpu::Device) -> Box<InstancedMeshPublisher> {
        let limits = device.limits();
        let binding = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let rows =
            |bytes: usize| u32::try_from(binding / bytes as u64).unwrap_or(u32::MAX) / STEP * STEP;
        self.most_records = rows(std::mem::size_of::<MeshInstanceRecord>());
        self.most_cells = rows(std::mem::size_of::<MeshSetCell>());
        Box::new(InstancedMeshPublisher::new(
            device,
            Arc::clone(&self.pending),
        ))
    }

    /// Adds what the passes counted to the frame's statistics.
    pub(crate) fn report(&self, stats: &helio_core::FrameStats) {
        use helio_mesh_api::stats;
        if self.sets.is_empty() {
            return;
        }
        let report = self.link.report();
        stats.add_named(stats::SET_INSTANCES_DRAWN, u64::from(report.drawn));
        stats.add_named(stats::SET_CLUSTERS_DRAWN, u64::from(report.clusters));
        stats.add_named(stats::SET_TRIANGLES_DRAWN, u64::from(report.triangles));
        stats.add_named(
            stats::SET_CLUSTERS_IN_COMPUTE,
            u64::from(report.compute_clusters),
        );
        stats.add_named(
            stats::SET_CASTERS_LEFT_OUT,
            u64::from(report.shadow_left_out),
        );
        stats.add_named(stats::SET_CASTER_TEXELS, u64::from(report.shadow_texels));
        stats.add_named(stats::SET_CASTERS_COARSE, u64::from(report.shadow_coarse));
        let limits = self.link.limits();
        stats.add_named(
            stats::SET_SHADOW_TRIANGLES,
            u64::from(report.shadow_triangles) * 64,
        );
        stats.add_named(
            stats::SET_SHADOW_TRIANGLES_LIMIT,
            u64::from(limits.shadow_triangles) * 64,
        );
        stats.add_named(stats::SET_INSTANCES_LIMIT, u64::from(limits.instances));
        stats.add_named(
            stats::SET_CLASSIC_TRIANGLES,
            u64::from(report.classic_triangles) * 64,
        );
        stats.add_named(
            stats::SET_CLASSIC_TRIANGLES_LIMIT,
            u64::from(limits.classic_triangles) * 64,
        );
        stats.add_named(
            stats::SET_MESHES_WAITING,
            self.arrivals.waiting.len() as u64,
        );
        stats.add_named(
            stats::SET_RAY_INSTANCES,
            self.rays.traced.load(std::sync::atomic::Ordering::Relaxed) as u64,
        );
        stats.add_named(stats::SET_RAY_INSTANCES_LIMIT, self.rays.most as u64);
    }

    /// The sets as the ray-traced scene needs them.
    pub(crate) fn ray_sets(&self) -> Arc<RaySets> {
        Arc::clone(&self.rays)
    }

    /// Whether the graph has to be built again for what the sets now need of it
    /// (they dissolve). True once for each time it is needed.
    pub(crate) fn takes_rebuild(&mut self) -> bool {
        let needed = self.link.needs_rebuild();
        !std::mem::replace(&mut self.rebuild_asked, needed) && needed
    }

    fn components_changed(&mut self, world: &World) -> bool {
        let Some(cursors) = &mut self.cursors else {
            self.cursors = Some([
                world.open_change_cursor::<InstancedMeshComponent>(),
                world.open_change_cursor::<ComponentOwner>(),
            ]);
            return true;
        };
        self.changes.clear();
        let mut overflowed = false;
        for cursor in cursors {
            overflowed |= matches!(
                world.read_changes(cursor, &mut self.changes),
                ChangeRead::Overflowed
            );
        }
        overflowed || !self.changes.is_empty()
    }

    /// Whether a file's index or a batch of records is being read: only the
    /// next frame's [`Self::sync`] takes it, which reads nothing without sets.
    pub(crate) fn pending(&self) -> bool {
        !self.sets.is_empty()
            && (self.reading.is_some()
                || self
                    .files
                    .values()
                    .any(|file| matches!(file, File::Reading(_))))
    }

    /// Brings the sets up to date. `owned` has been synced this frame or is
    /// synced after: a want is answered a frame or more later either way. `pixels`: how many
    /// pixels across a sphere of 1 m radius is at 1 m, once a camera has drawn.
    pub(crate) fn sync(
        &mut self,
        scene: &SharedScene,
        owned: &OwnedGeometryHost,
        runtime: &VgRuntime,
        pixels: Option<f32>,
    ) {
        let mut writes: Vec<(Entity, Write)> = Vec::new();
        let mut changed = false;
        use crate::instanced_mesh_settings::{MESH_INSTANCES, limits, ray_instances};
        let settings =
            engine_backend::subsystems::render::helio_renderer::project_settings::resolved(
                &MESH_INSTANCES,
            );
        self.link.set_limits(limits(&settings));
        if self.rays.most != ray_instances(&settings)
            || self.rays.standins != ray_standins(&settings)
        {
            let rays = &self.rays;
            self.rays = Arc::new(RaySets {
                revision: rays.revision + 1,
                most: ray_instances(&settings),
                standins: ray_standins(&settings),
                sets: rays.sets.clone(),
                ..Default::default()
            });
        }
        {
            let scene = scene.read();
            let world = &scene.world;
            if self.components_changed(world) {
                changed |= self.follow(world, &mut writes);
            }
            if self.sets.is_empty() && !changed {
                return;
            }
            changed |= self.take_indices();
            changed |= self.take_batch();
            changed |= self.place(&mut writes);
            self.ask();
            // What the sets hold, not where they are: a moving object is no reason to walk.
            let remade = changed;
            let placed = self.places_changed(world, changed);
            let (ready, version) = runtime.asset_ready_rows(0);
            let wants = self
                .sets
                .values()
                .fold(0u64, |sum, set| sum.wrapping_add(set.want.revision()));
            let now = (wants, version);
            // A set that moved last frame stands still in this one's rows.
            let moved = self.sets.values().any(|set| set.object != set.prev_object);
            let geometry = self.seen != Some(now);
            if placed || moved {
                changed |= self.follow_objects(world);
            }
            changed |= self.follow_distance(world, pixels, remade, &mut writes);
            if changed || moved || geometry {
                self.seen = Some(now);
                let slots: HashMap<[u32; 4], u32> = ready
                    .iter()
                    .filter(|row| row.flags & VG_ASSET_READY_FLAG_READY != 0)
                    .map(|row| (row.content, row.asset_slot))
                    .collect();
                self.publish(owned, &slots);
                self.rays = Arc::new(self.ray_sets_of(world));
                self.reported = None;
            }
        }
        if !writes.is_empty() {
            let mut scene = scene.write();
            for (entity, write) in writes {
                if !scene.world.is_alive(entity) {
                    continue;
                }
                match write {
                    Write::Want(want) => {
                        scene.world.insert(entity, OwnedGeometryWants(vec![want]));
                    }
                    Write::Placements(placements) => {
                        scene
                            .world
                            .insert(entity, InstancedMeshPlacements(placements));
                    }
                    Write::Release => {
                        scene.world.remove::<OwnedGeometryWants>(entity);
                    }
                    Write::Nothing => {
                        scene.world.remove::<OwnedGeometryWants>(entity);
                        scene.world.remove::<InstancedMeshPlacements>(entity);
                    }
                }
            }
        }
        // What a frame drew is no finding, and changes with every step.
        let untraced = self.rays.beyond.load(std::sync::atomic::Ordering::Relaxed);
        let report = MeshSetReport {
            shadow_triangles: 0,
            classic_triangles: 0,
            drawn: 0,
            clusters: 0,
            triangles: 0,
            compute_clusters: 0,
            ..self.link.report()
        };
        let now = (
            report,
            self.link.limits(),
            untraced.then_some(self.rays.most),
        );
        if self.reported != Some(now) {
            self.reported = Some(now);
            self.findings.update(now, self.sets.values());
        }
    }

    /// Adds, changes and drops sets as the enabled components say.
    fn follow(&mut self, world: &World, writes: &mut Vec<(Entity, Write)>) -> bool {
        let project = engine_state::get_project_path().unwrap_or_default();
        let mut changed = false;
        let mut gone: Vec<Entity> = self.sets.keys().copied().collect();
        for (entity, owner, component) in enabled_components::<InstancedMeshComponent>(world) {
            if component.instances.trim().is_empty()
                || component.mesh_asset.as_str().trim().is_empty()
            {
                continue;
            }
            gone.retain(|held| *held != entity);
            if self
                .sets
                .get(&entity)
                .is_some_and(|set| set.owner == owner && same(&set.authored, component))
            {
                continue;
            }
            changed = true;
            let source = Source {
                path: std::path::Path::new(&project).join(component.instances.trim()),
                set: component.set,
            };
            let want = want_of(component);
            let old = self.sets.remove(&entity);
            // A new set asks for its mesh once it is judged ([`distance`]).
            let released = old.as_ref().is_none_or(|set| set.released);
            let want = match &old {
                Some(set) if set.want.key() == want.key() => set.want.clone(),
                _ => {
                    if !released {
                        writes.push((entity, Write::Want(want.clone())));
                    }
                    want
                }
            };
            let (load, state) = match old {
                Some(set) if set.source == source => (set.load, set.state),
                old => {
                    if let Some(set) = old {
                        self.free(&set);
                    }
                    self.loads += 1;
                    (self.loads, Loading::Waiting)
                }
            };
            if !self.rows.contains(&Some(entity)) {
                match self.rows.iter_mut().find(|row| row.is_none()) {
                    Some(row) => *row = Some(entity),
                    None => self.rows.push(Some(entity)),
                }
            }
            let object = placed(world, owner);
            self.sets.insert(
                entity,
                Set {
                    owner,
                    authored: component.clone(),
                    source,
                    want,
                    released,
                    judged: object,
                    load,
                    state,
                    object,
                    prev_object: object,
                    shown: pulsar_scene_model::shown::is_shown(world, owner),
                },
            );
        }
        for entity in gone {
            if let Some(set) = self.sets.remove(&entity) {
                self.free(&set);
                writes.push((entity, Write::Nothing));
            }
            for row in self.rows.iter_mut().filter(|row| **row == Some(entity)) {
                *row = None;
            }
            changed = true;
        }
        while self.rows.last().is_some_and(Option::is_none) {
            self.rows.pop();
        }
        let sets = &self.sets;
        self.files
            .retain(|path, _| sets.values().any(|set| set.source.path == *path));
        changed
    }

    /// Returns a set's rows, its cells emptied before another set has them.
    fn free(&mut self, set: &Set) {
        if let Loading::Placed { records, cells, .. } = &set.state {
            self.records.free(*records);
            self.cells.free(*cells);
            let mut pending = self.pending.lock().unwrap_or_else(|p| p.into_inner());
            pending.cells.push((
                cells.start,
                vec![MeshSetCell::default(); cells.len as usize],
            ));
        }
    }

    /// Starts the readers of the files' indices and takes what they read.
    fn take_indices(&mut self) -> bool {
        for set in self
            .sets
            .values()
            .filter(|set| matches!(set.state, Loading::Waiting))
        {
            if self.files.contains_key(&set.source.path) {
                continue;
            }
            let (tx, rx) = mpsc::channel();
            let path = set.source.path.clone();
            helio_tasks::submit(
                helio_tasks::JobSpec::new(format!("Read mesh instances: {}", file_name(&path)))
                    .owner("meshes"),
                move |task| {
                    task.set_phase("Reading the sets and cells");
                    let read = engine_fs::virtual_fs::open_read(&path)
                        .map_err(|error| error.to_string())
                        .and_then(|mut file| {
                            MeshInstanceIndex::read(&mut file).map_err(|error| error.to_string())
                        });
                    let _ = tx.send(read);
                },
            );
            self.files
                .insert(set.source.path.clone(), File::Reading(rx));
        }
        let mut changed = false;
        for file in self.files.values_mut() {
            let File::Reading(rx) = file else { continue };
            let read = match rx.try_recv() {
                Ok(read) => read,
                Err(mpsc::TryRecvError::Empty) => continue,
                Err(mpsc::TryRecvError::Disconnected) => Err("the reader stopped".to_owned()),
            };
            changed = true;
            *file = match read {
                Ok(index) => File::Read(Arc::new(index)),
                Err(error) => File::Failed(error),
            };
        }
        changed
    }

    /// Gives the sets whose file is read their rows.
    fn place(&mut self, writes: &mut Vec<(Entity, Write)>) -> bool {
        let mut waiting: Vec<Entity> = self
            .sets
            .iter()
            .filter(|(_, set)| matches!(set.state, Loading::Waiting))
            .map(|(entity, _)| *entity)
            .collect();
        if waiting.is_empty() {
            return false;
        }
        waiting.sort_by_cached_key(|entity| self.rows.iter().position(|row| *row == Some(*entity)));
        let mut asked = (0u32, 0u32);
        let mut found = Vec::new();
        let mut changed = false;
        for entity in waiting {
            let Some(set) = self.sets.get_mut(&entity) else {
                continue;
            };
            let index = match self.files.get(&set.source.path) {
                Some(File::Read(index)) => Arc::clone(index),
                Some(File::Failed(error)) => {
                    set.state = Loading::Failed(error.clone());
                    changed = true;
                    continue;
                }
                _ => continue,
            };
            let at = set.source.set as usize;
            let Some(held) = index.sets.get(at) else {
                set.state = Loading::Failed(format!(
                    "the file has {} sets, there is no set {at}",
                    index.sets.len()
                ));
                changed = true;
                continue;
            };
            let sizes = (held.record_count, held.cells.len() as u32);
            // Room is given in order: a set that does not fit is said, and the smaller ones after it still load.
            let total = |now: u32, free: u32, asked: u32, more: u32| {
                u64::from(now - free) + u64::from(asked) + u64::from(more)
            };
            if total(
                self.records.capacity(),
                self.records.free_total(),
                asked.0,
                sizes.0,
            ) > u64::from(self.most_records)
                || total(
                    self.cells.capacity(),
                    self.cells.free_total(),
                    asked.1,
                    sizes.1,
                ) > u64::from(self.most_cells)
            {
                set.state = Loading::Failed(format!(
                    "its {} instances do not fit: one buffer of this graphics card holds {} instances of all sets",
                    sizes.0, self.most_records
                ));
                changed = true;
                continue;
            }
            asked = (asked.0 + sizes.0, asked.1 + sizes.1);
            found.push((entity, index, sizes));
        }
        // Grown once for all of them, by what they need.
        for (ranges, asked, most) in [
            (&mut self.records, asked.0, self.most_records),
            (&mut self.cells, asked.1, self.most_cells),
        ] {
            let missing = asked.saturating_sub(ranges.free_total());
            if missing > 0 {
                let rows = (ranges.capacity() + missing)
                    .div_ceil(STEP)
                    .saturating_mul(STEP)
                    .min(most);
                ranges.grow_to(rows);
            }
        }
        for (entity, index, (record_count, cell_count)) in found {
            let Some(set) = self.sets.get_mut(&entity) else {
                continue;
            };
            let placements = Arc::new(Placements {
                path: set.source.path.clone(),
                set: set.source.set as usize,
                index,
                reach: RwLock::default(),
                clumps: RwLock::default(),
                mesh: RwLock::default(),
            });
            writes.push((entity, Write::Placements(Arc::clone(&placements))));
            let (records, cells) = (
                self.records.alloc(record_count),
                self.cells.alloc(cell_count),
            );
            if self.records.capacity() > self.most_records
                || self.cells.capacity() > self.most_cells
            {
                // Free, but in pieces: only after many sets came and went.
                self.records.free(records);
                self.cells.free(cells);
                set.state =
                    Loading::Failed("the free room is in pieces: load the level again".to_owned());
            } else {
                set.state = Loading::Placed {
                    placements,
                    records,
                    cells,
                    cells_asked: 0,
                    cells_held: 0,
                };
            }
            changed = true;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|p| p.into_inner());
        pending.record_rows = self.records.capacity().min(self.most_records);
        pending.cell_rows = self.cells.capacity().min(self.most_cells);
        changed
    }

    /// Asks for the next batch, when the last is read and written.
    fn ask(&mut self) {
        if self.reading.is_some()
            || !self
                .pending
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .records
                .is_empty()
        {
            return;
        }
        let mut pieces = Vec::new();
        let mut left = BATCH_RECORDS;
        for (row, entity) in self.rows.iter().enumerate() {
            let Some(set) = entity.and_then(|entity| self.sets.get_mut(&entity)) else {
                continue;
            };
            let Loading::Placed {
                placements,
                records,
                cells,
                cells_asked,
                ..
            } = &mut set.state
            else {
                continue;
            };
            let held = placements.cells();
            let first = *cells_asked;
            let mut count = 0;
            for cell in &held[first as usize..] {
                if cell.count > left {
                    break;
                }
                left -= cell.count;
                count += 1;
            }
            if count > 0 {
                pieces.push(Piece {
                    load: set.load,
                    placements: Arc::clone(placements),
                    row: row as u32,
                    first_cell: first,
                    cell_count: count,
                    record_base: records.start,
                    cell_base: cells.start,
                });
                *cells_asked += count;
            }
            if (*cells_asked as usize) < held.len() {
                break;
            }
        }
        if pieces.is_empty() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        helio_tasks::submit(
            helio_tasks::JobSpec::new(format!("Read mesh instances: {} sets", pieces.len()))
                .owner("meshes"),
            move |task| {
                task.set_phase("Reading instance records");
                let _ = tx.send(read_pieces(&pieces));
            },
        );
        self.reading = Some(rx);
    }

    /// Hands a read batch to the publisher.
    fn take_batch(&mut self) -> bool {
        let Some(rx) = &self.reading else {
            return false;
        };
        let read = match rx.try_recv() {
            Ok(read) => read,
            Err(mpsc::TryRecvError::Empty) => return false,
            Err(mpsc::TryRecvError::Disconnected) => Vec::new(),
        };
        self.reading = None;
        let mut by_load: HashMap<u64, &mut Set> =
            self.sets.values_mut().map(|set| (set.load, set)).collect();
        let mut pending = self.pending.lock().unwrap_or_else(|p| p.into_inner());
        for piece in read {
            // A set that went while its records were read has no rows any more.
            let Some(set) = by_load.get_mut(&piece.load) else {
                continue;
            };
            let Loading::Placed {
                placements,
                cells_held,
                ..
            } = &mut set.state
            else {
                continue;
            };
            match piece.records {
                Ok(records) => {
                    *cells_held += piece.cell_count;
                    placements
                        .reach
                        .write()
                        .unwrap_or_else(|p| p.into_inner())
                        .extend(piece.cells.1.iter().map(|cell| cell.reach));
                    placements
                        .clumps
                        .write()
                        .unwrap_or_else(|p| p.into_inner())
                        .extend(piece.clumps);
                    pending.records.push(records);
                    pending.cells.push(piece.cells);
                }
                Err(error) => {
                    let Loading::Placed { records, cells, .. } =
                        std::mem::replace(&mut set.state, Loading::Failed(error))
                    else {
                        continue;
                    };
                    self.records.free(records);
                    self.cells.free(cells);
                    pending.cells.push((
                        cells.start,
                        vec![MeshSetCell::default(); cells.len as usize],
                    ));
                }
            }
        }
        true
    }

    /// Whether an object the sets stand on, or one above it, may have moved, been hidden or
    /// been put under another. `again`: the sets themselves changed.
    fn places_changed(&mut self, world: &World, again: bool) -> bool {
        let Some(places) = &mut self.places else {
            self.places = Some(Places {
                transforms: world.open_change_cursor_coalesced::<Transform>(),
                parents: world.open_change_cursor::<Parent>(),
                visibility: world.open_change_cursor::<Visibility>(),
            });
            self.watch(world);
            return true;
        };
        self.changes.clear();
        let mut complete =
            world.read_changes(&mut places.parents, &mut self.changes) == ChangeRead::Complete;
        let regrouped = !complete
            || again
            || self
                .changes
                .iter()
                .any(|change| self.watched.contains(&change.entity));
        self.changes.clear();
        complete &=
            world.read_changes(&mut places.transforms, &mut self.changes) == ChangeRead::Complete;
        complete &=
            world.read_changes(&mut places.visibility, &mut self.changes) == ChangeRead::Complete;
        let changed = regrouped
            || !complete
            || self
                .changes
                .iter()
                .any(|change| self.watched.contains(&change.entity));
        if regrouped {
            self.watch(world);
        }
        changed
    }

    fn watch(&mut self, world: &World) {
        self.watched.clear();
        for set in self.sets.values() {
            let mut at = Some(set.owner);
            // An entity already held has everything above it held, and ends a cycle.
            while let Some(entity) = at.filter(|entity| self.watched.insert(*entity)) {
                at = world.get::<Parent>(entity).map(|parent| parent.0);
            }
        }
    }

    /// Reads where the sets' objects are and whether they are shown.
    fn follow_objects(&mut self, world: &World) -> bool {
        let mut objects: HashMap<Entity, (MeshSetPlace, bool)> = HashMap::new();
        let mut changed = false;
        for set in self.sets.values_mut() {
            let owner = set.owner;
            let (object, shown) = *objects.entry(owner).or_insert_with(|| {
                (
                    placed(world, owner),
                    pulsar_scene_model::shown::is_shown(world, owner),
                )
            });
            set.prev_object = set.object;
            changed |= object != set.object || shown != set.shown;
            (set.object, set.shown) = (object, shown);
        }
        changed
    }

    fn ray_sets_of(&self, world: &World) -> RaySets {
        let sets = self
            .sets
            .values()
            .filter(|set| set.shown && !set.released && set.holds_records())
            .filter_map(|set| {
                let Loading::Placed { placements, .. } = &set.state else {
                    return None;
                };
                let mesh = (*placements.mesh.read().unwrap_or_else(|p| p.into_inner()))?;
                Some(RaySet {
                    placements: Arc::clone(placements),
                    mesh,
                    object: set.object.matrix(),
                    bounds: world.get::<StaticMeshComponent>(mesh)?.bounds_local,
                    draw_distance: set.authored.fade().1,
                })
            });
        RaySets {
            revision: self.rays.revision + 1,
            most: self.rays.most,
            standins: self.rays.standins,
            sets: sets.collect(),
            ..Default::default()
        }
    }

    /// Writes the set rows, the draws and the table.
    fn publish(&mut self, owned: &OwnedGeometryHost, slots: &HashMap<[u32; 4], u32>) {
        let mut rows = vec![MeshSetRow::default(); self.rows.len()];
        let mut draws: Vec<(Key, MeshSetDraw)> = Vec::new();
        // By group.
        let mut proxies: Vec<MeshSetProxy> = Vec::new();
        let mut table = MeshSetTable {
            cells: self.cells.capacity().min(self.most_cells),
            sets: rows.len() as u32,
            loading: self.sets.values().any(Set::is_loading),
            ..MeshSetTable::default()
        };
        if self
            .sets
            .values()
            .all(|set| !matches!(set.state, Loading::Placed { .. }))
        {
            table.cells = 0;
        }
        let mut groups: HashMap<u128, Group> = HashMap::new();
        let mut shown: HashMap<u128, (&str, bool)> = HashMap::new();
        for (at, row) in rows.iter_mut().enumerate() {
            let Some(set) = self.rows[at].and_then(|entity| self.sets.get(&entity)) else {
                continue;
            };
            if let Loading::Placed { placements, .. } = &set.state {
                *placements.mesh.write().unwrap_or_else(|p| p.into_inner()) =
                    owned.holder(set.want.key()).filter(|_| !set.released);
            }
            if set.released {
                continue;
            }
            let Some(info) = set.want.info().filter(|_| set.shown && set.holds_records()) else {
                continue;
            };
            let sections = info.sections.len().min(MESH_SET_MAX_SECTIONS as usize);
            let slot = set
                .want
                .content()
                .filter(|_| set.authored.virtual_geometry)
                .and_then(|content| {
                    slots.get(&std::array::from_fn::<u32, 4, _>(|i| {
                        (content >> (32 * i)) as u32
                    }))
                });
            let next = groups.len() as u32;
            let group = match groups.entry(set.want.key()) {
                std::collections::hash_map::Entry::Occupied(held) => *held.get(),
                std::collections::hash_map::Entry::Vacant(empty) => {
                    let first = draws.len();
                    for (section, template) in info
                        .sections
                        .iter()
                        .zip(owned.section_rows(set.want.key()))
                        .take(sections)
                    {
                        let opaque = section.bucket == ShadingBucket::Opaque;
                        draws.push((
                            Key {
                                material_class: section.material_class,
                                graph_hash: section.graph_hash,
                            },
                            MeshSetDraw {
                                draw: 0,
                                first_index: template.first_index,
                                index_count: if opaque { template.index_count } else { 0 },
                                base_vertex: template.vertex_offset,
                            },
                        ));
                    }
                    // A mesh whose sections are not laid out yet waits for them.
                    if draws.len() - first != sections {
                        draws.truncate(first);
                        continue;
                    }
                    let triangles = draws[first..]
                        .iter()
                        .map(|(_, draw)| draw.index_count / 3)
                        .sum();
                    let proxy = owned.shadow_proxy(set.want.key());
                    proxies.push(
                        proxy.map_or_else(MeshSetProxy::default, |proxy| MeshSetProxy {
                            corners: proxy.corners.map(|[x, y, z]| [x, y, z, 0.0]),
                        }),
                    );
                    *empty.insert(Group {
                        proxy_texels: proxy.map_or(0.0, |proxy| proxy.texels),
                        group: next,
                        draw_first: first as u32,
                        triangles,
                    })
                }
            };
            let (fade_start, draw_distance) = set.authored.fade();
            let moving = set.object != set.prev_object;
            let mut flags = MESH_SET_ENABLED;
            flags |= if slot.is_some() {
                MESH_SET_VIRTUAL_GEOMETRY
            } else {
                0
            };
            flags |= if set.authored.cast_shadows {
                MESH_SET_CASTS_SHADOW
            } else {
                0
            };
            flags |= if moving { MESH_SET_MOVING } else { 0 };
            flags |= if set.authored.reverse_culling {
                MESH_SET_REVERSED_FACES
            } else {
                0
            };
            flags |= if set.authored.receives_decals {
                0
            } else {
                MESH_SET_NO_DECALS
            };
            // The fallback stands in for the mesh's clusters: they reach past its box by its error.
            let grow = if set.authored.virtual_geometry {
                0.02 * (0..3).fold(0f32, |most, k| {
                    most.max(info.mesh.max[k] - info.mesh.min[k])
                })
            } else {
                0.0
            };
            *row = MeshSetRow {
                object: set.object,
                prev_object: set.prev_object,
                mesh_min: info.mesh.min.map(|v| v - grow),
                flags,
                mesh_max: info.mesh.max.map(|v| v + grow),
                asset_slot: slot.copied().unwrap_or(0),
                section_first: info.section_first,
                section_count: sections as u32,
                fade_start,
                draw_distance,
                draw_first: group.draw_first,
                triangles: group.triangles,
                group: group.group,
                proxy_texels: group.proxy_texels,
            };
            table.records += match &set.state {
                Loading::Placed { placements, .. } => placements.count(),
                _ => 0,
            };
            if set.authored.virtual_geometry {
                let mesh = shown
                    .entry(set.want.key())
                    .or_insert((set.authored.mesh_asset.as_str(), slot.is_some()));
                mesh.1 |= slot.is_some();
            }
            table.classic |= slot.is_none();
            table.virtual_geometry |= slot.is_some();
            table.casts |= set.authored.cast_shadows;
            if set.authored.cast_shadows && draw_distance > 0.0 {
                table.cast_distance = match table.cast_distance {
                    0.0 => draw_distance,
                    least => least.min(draw_distance),
                };
            }
            table.fades |= fade_start < draw_distance;
        }
        self.arrivals.follow(&shown, Instant::now());
        table.groups = groups.len() as u32;
        let (draws, segments) = grouped(draws);
        table.draws = draws.len() as u32;
        table.segments = segments.into();
        self.shadow_revision += 1;
        table.shadow_revision = self.shadow_revision;
        self.link.set_table(table);
        let mut pending = self.pending.lock().unwrap_or_else(|p| p.into_inner());
        pending.sets = Some(rows);
        pending.draws = Some(draws);
        pending.proxies = Some(proxies);
    }
}

/// How long the meshes of the sets draw without virtual geometry until their clusters are there.
#[derive(Default)]
struct Arrivals {
    waiting: HashMap<u128, Instant>,
    /// The meshes that waited since the last report.
    took: Vec<(Duration, String)>,
}

impl Arrivals {
    /// `shown`: the meshes with a set that is shown and wants virtual geometry: their file, and
    /// whether their clusters are there. One line in the log once none waits any more.
    fn follow(&mut self, shown: &HashMap<u128, (&str, bool)>, now: Instant) {
        self.waiting.retain(|key, _| shown.contains_key(key));
        for (key, (mesh, there)) in shown {
            if !there {
                self.waiting.entry(*key).or_insert(now);
            } else if let Some(since) = self.waiting.remove(key) {
                self.took
                    .push((now - since, file_name(std::path::Path::new(mesh))));
            }
        }
        if let Some((median, longest, mesh)) = self.report() {
            tracing::info!(
                "mesh instances: {} meshes drew without virtual geometry until their clusters arrived, half of them for up \
                 to {median} ms, the longest {longest} ms ({mesh})",
                self.took.len()
            );
            self.took.clear();
        }
    }

    fn report(&mut self) -> Option<(u128, u128, String)> {
        if !self.waiting.is_empty() || self.took.is_empty() {
            return None;
        }
        self.took.sort();
        let (longest, mesh) = self.took.last()?;
        Some((
            self.took[self.took.len() / 2].0.as_millis(),
            longest.as_millis(),
            mesh.clone(),
        ))
    }
}

/// The sets of one mesh and materials.
#[derive(Clone, Copy)]
struct Group {
    group: u32,
    draw_first: u32,
    triangles: u32,
    proxy_texels: f32,
}

enum Write {
    Want(OwnedGeometryWant),
    Placements(Arc<Placements>),
    /// Takes the set's want off its component.
    Release,
    Nothing,
}

/// What draws of one segment share.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    material_class: u32,
    graph_hash: u64,
}

/// Gives each draw its place in the list, the draws of a material together,
/// and the segments over that list: the plain ones, then the mirrored.
fn grouped(mut draws: Vec<(Key, MeshSetDraw)>) -> (Vec<MeshSetDraw>, Vec<DrawSegment>) {
    let mut order: Vec<usize> = (0..draws.len()).collect();
    order.sort_by_key(|&at| draws[at].0);
    let mut segments: Vec<DrawSegment> = Vec::new();
    for (place, &at) in order.iter().enumerate() {
        let key = draws[at].0;
        draws[at].1.draw = place as u32;
        match segments.last_mut() {
            Some(last)
                if (last.material_class, last.graph_hash)
                    == (key.material_class, key.graph_hash) =>
            {
                last.capacity += 1
            }
            _ => segments.push(DrawSegment {
                material_class: key.material_class,
                graph_hash: key.graph_hash,
                bucket: ShadingBucket::Opaque,
                first: place as u32,
                capacity: 1,
            }),
        }
    }
    let count = draws.len() as u32;
    let mirrored: Vec<DrawSegment> = segments
        .iter()
        .map(|segment| DrawSegment {
            material_class: segment.material_class | (RASTER_FLAG_REVERSED_WINDING << 16),
            first: segment.first + count,
            ..*segment
        })
        .collect();
    segments.extend(mirrored);
    (draws.into_iter().map(|(_, draw)| draw).collect(), segments)
}

/// Whether two components make the same set.
fn same(a: &InstancedMeshComponent, b: &InstancedMeshComponent) -> bool {
    a.mesh_asset == b.mesh_asset
        && a.material_slots == b.material_slots
        && a.instances == b.instances
        && a.set == b.set
        && a.virtual_geometry == b.virtual_geometry
        && a.cast_shadows == b.cast_shadows
        && a.reverse_culling == b.reverse_culling
        && a.receives_decals == b.receives_decals
        && a.fade() == b.fade()
}

fn want_of(component: &InstancedMeshComponent) -> OwnedGeometryWant {
    let materials = if component.material_slots.slots.is_empty() {
        String::new()
    } else {
        serde_json::to_string(&component.material_slots).unwrap_or_default()
    };
    let mesh = component.mesh_asset.as_str();
    if component.virtual_geometry {
        OwnedGeometryWant::virtual_geometry(mesh, materials)
    } else {
        OwnedGeometryWant::new(mesh, materials)
    }
}

/// Where the object is in the world.
fn placed(world: &World, object: Entity) -> MeshSetPlace {
    let matrix = pulsar_scene_model::hierarchy_transform::world_matrix_of(world, object)
        .unwrap_or(glam::DMat4::IDENTITY);
    MeshSetPlace::new(matrix)
}

fn read_pieces(pieces: &[Piece]) -> Vec<Read> {
    let mut open: Option<(PathBuf, Result<_, String>)> = None;
    pieces
        .iter()
        .map(|piece| {
            let placements = &piece.placements;
            if open
                .as_ref()
                .is_none_or(|(path, _)| *path != placements.path)
            {
                let file = engine_fs::virtual_fs::open_read(&placements.path)
                    .map_err(|error| error.to_string());
                open = Some((placements.path.clone(), file));
            }
            let cells = &placements.cells()
                [piece.first_cell as usize..(piece.first_cell + piece.cell_count) as usize];
            let first = cells.first().map_or(0, |cell| cell.first);
            let count = cells.iter().map(|cell| cell.count).sum();
            let records = match open.as_mut() {
                Some((_, Ok(file))) => placements
                    .index
                    .records(file, placements.set, first, count)
                    .map_err(|error| error.to_string()),
                Some((_, Err(error))) => Err(error.clone()),
                None => Err("not opened".to_owned()),
            };
            let rows = records.as_ref().map_or_else(
                |_| Vec::new(),
                |records| {
                    cells
                        .iter()
                        .map(|cell| {
                            let own =
                                &records[(cell.first - first) as usize..][..cell.count as usize];
                            MeshSetCell::new(cell, own, piece.record_base, piece.row)
                        })
                        .collect()
                },
            );
            let clumps = records.as_ref().map_or_else(
                |_| Vec::new(),
                |records| {
                    cells
                        .iter()
                        .flat_map(|cell| {
                            crate::ray_standins::clumps_of(
                                &records[(cell.first - first) as usize..][..cell.count as usize],
                            )
                        })
                        .collect()
                },
            );
            Read {
                clumps,
                load: piece.load,
                cell_count: piece.cell_count,
                records: records.map(|records| (piece.record_base + first, records)),
                cells: (piece.cell_base + piece.first_cell, rows),
            }
        })
        .collect()
}

fn file_name(path: &std::path::Path) -> String {
    path.file_name().map_or_else(
        || "instances".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// What the Problems panel says about the sets.
struct Findings {
    source: String,
    published: Vec<Finding>,
}

impl Default for Findings {
    fn default() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        Self {
            source: format!(
                "Mesh instance sets#{}",
                NEXT.fetch_add(1, Ordering::Relaxed)
            ),
            published: Vec::new(),
        }
    }
}

impl Drop for Findings {
    fn drop(&mut self) {
        pulsar_findings::publish(&self.source, Vec::new());
    }
}

impl Findings {
    fn update<'a>(
        &mut self,
        (report, limits, traced): Reported,
        sets: impl Iterator<Item = &'a Set>,
    ) {
        let mut found: std::collections::BTreeMap<String, Finding> = Default::default();
        let mut add = |key: String, severity, title: &str, detail: String, subject: String| {
            let finding = Finding::new(key.clone(), Category::Project, severity, title)
                .detail(detail)
                .subject(subject);
            found.insert(key, finding);
        };
        for set in sets {
            let mesh = file_name(std::path::Path::new(set.authored.mesh_asset.as_str()));
            if let Loading::Failed(error) = &set.state {
                let file = &set.authored.instances;
                add(
                    format!("load:{file}:{}", set.source.set),
                    Severity::Error,
                    "Mesh instances not loaded",
                    format!("Set {} of {file} is not drawn: {error}.", set.source.set),
                    mesh.clone(),
                );
            }
            let Some(info) = set.want.info() else {
                continue;
            };
            if info
                .sections
                .iter()
                .any(|section| section.bucket != ShadingBucket::Opaque)
            {
                add(
                    format!("transparent:{}", set.authored.mesh_asset.as_str()),
                    Severity::Warning,
                    "Mesh instances: a transparent section is not drawn",
                    format!(
                        "{mesh} has a section with a transparent or forward-only material. A mesh instance set draws \
                         opaque and cut-out materials: place this mesh as objects, or change the material."
                    ),
                    mesh.clone(),
                );
            }
            if info.sections.len() > MESH_SET_MAX_SECTIONS as usize {
                add(
                    format!("sections:{}", set.authored.mesh_asset.as_str()),
                    Severity::Warning,
                    "Mesh instances: some sections are not drawn",
                    format!(
                        "{mesh} has {} sections; an instance draws {MESH_SET_MAX_SECTIONS}.",
                        info.sections.len()
                    ),
                    mesh,
                );
            }
        }
        let millions = |units: u32| f64::from(units) * 64.0 / 1e6;
        let mut lost = |key: &str, count: u32, title: &str, detail: String| {
            if count > 0 {
                // To a power of two: the count changes with the view, the finding should not.
                add(
                    key.to_owned(),
                    Severity::Warning,
                    title,
                    format!("About {}{detail}", count.next_power_of_two()),
                    String::new(),
                );
            }
        };
        lost(
            "lost",
            report.lost,
            "Mesh instances not drawn: too many are visible",
            format!(
                " visible instances found no room on the graphics card. Give the sets a draw distance, or raise Most Instances \
                 Drawn (now {}) in the project's Mesh Instances settings.",
                limits.instances
            ),
        );
        lost(
            "classic",
            report.over_budget,
            "Mesh instances not drawn: too many triangles",
            format!(
                " visible instances are past the triangle budget of sets drawn without virtual geometry. Turn virtual geometry \
                 on for their meshes, give the sets a draw distance, or raise Triangles Without Virtual Geometry (now {} \
                 million) in the project's Mesh Instances settings.",
                millions(limits.classic_triangles)
            ),
        );
        lost(
            "shadow",
            report.shadow_lost,
            "Mesh instances cast no shadow: too many triangles",
            format!(
                " instances are past the shadow maps' triangle budget. Give the sets a draw distance, turn off their shadows, \
                 or raise Shadow Triangles (now {} million) in the project's Mesh Instances settings.",
                millions(limits.shadow_triangles)
            ),
        );
        if let Some(most) = traced {
            add(
                "rays".to_owned(),
                Severity::Info,
                "Some mesh instances are not ray traced",
                format!(
                    "Reflections and other traced light see the {most} mesh instances that look largest. If one is missing, \
                     raise Instances in Ray Tracing (now {most}) in the project's Mesh Instances settings; Stand-ins for \
                     Untraced Instances keeps the shade of the rest."
                ),
                String::new(),
            );
        }
        if report.shadow_texels > 0 {
            let (texels, others) = (
                report.shadow_texels,
                report.shadow_left_out.next_power_of_two(),
            );
            let (title, what) = if limits.share_shadows {
                (
                    "Small mesh instances share shadows: too many triangles",
                    format!(
                        "only some of the instances under {texels} of its texels cast a shadow, that wide, for the others too"
                    ),
                )
            } else {
                (
                    "Small mesh instances cast no shadow: too many triangles",
                    format!(
                        "the instances under {texels} of its texels cast no shadow (Share Shadows of Small Instances is off)"
                    ),
                )
            };
            let detail = format!(
                "A shadow map would draw more triangles than its budget, so {what}: about {others} are left out of the fullest \
                 one. If it shows, give the sets a draw distance, turn off their shadows, or raise Shadow Triangles (now {} \
                 million) in the project's Mesh Instances settings.",
                millions(limits.shadow_triangles)
            );
            add(
                "small casters".to_owned(),
                Severity::Warning,
                title,
                detail,
                String::new(),
            );
        }
        let found: Vec<Finding> = found.into_values().collect();
        if found != self.published {
            pulsar_findings::publish(&self.source, found.clone());
            self.published = found;
        }
    }
}

/// What the findings are made of: what the passes report, the limits they kept to, and the most
/// instances traced when some are left out for it.
type Reported = (MeshSetReport, helio_mesh_api::MeshSetLimits, Option<usize>);

/// Publishes the sets' rows, writing only what changed.
pub(crate) struct InstancedMeshPublisher {
    pending: Arc<Mutex<Pending>>,
    records: Output,
    cells: Output,
    sets: Output,
    draws: Output,
    proxies: Output,
}

impl InstancedMeshPublisher {
    fn new(device: &wgpu::Device, pending: Arc<Mutex<Pending>>) -> Self {
        Self {
            pending,
            records: Output::new(
                device,
                "Mesh Set Records",
                std::mem::size_of::<MeshInstanceRecord>() as u64,
            ),
            cells: Output::new(
                device,
                "Mesh Set Cells",
                std::mem::size_of::<MeshSetCell>() as u64,
            ),
            sets: Output::new(
                device,
                "Mesh Set Rows",
                std::mem::size_of::<MeshSetRow>() as u64,
            ),
            draws: Output::new(
                device,
                "Mesh Set Draws",
                std::mem::size_of::<MeshSetDraw>() as u64,
            ),
            proxies: Output::new(
                device,
                "Mesh Set Proxies",
                std::mem::size_of::<MeshSetProxy>() as u64,
            ),
        }
    }
}

/// Makes `output` hold exactly `rows` rows when it holds fewer, with what it
/// held copied over. Returns whether it recorded the copy.
fn enlarge(
    output: &mut Output,
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    rows: u32,
) -> bool {
    if rows <= output.rows {
        return false;
    }
    let buffer = Output::allocate(device, output.label, output.row_bytes, rows);
    encoder.copy_buffer_to_buffer(
        &output.buffer,
        0,
        &buffer,
        0,
        u64::from(output.rows) * output.row_bytes,
    );
    output.buffer = buffer;
    output.rows = rows;
    output.epoch += 1;
    output.content_generation += 1;
    true
}

fn write_all<T: bytemuck::Pod>(
    output: &mut Output,
    queue: &wgpu::Queue,
    parts: Vec<(u32, Vec<T>)>,
) {
    for (at, rows) in parts.into_iter().filter(|(_, rows)| !rows.is_empty()) {
        queue.write_buffer(
            &output.buffer,
            u64::from(at) * output.row_bytes,
            bytemuck::cast_slice(&rows),
        );
        output.content_generation += 1;
    }
}

impl SceneDerivation for InstancedMeshPublisher {
    fn name(&self) -> &'static str {
        "InstancedMeshPublisher"
    }

    fn derive(
        &mut self,
        ctx: &SceneDerivationContext<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> SceneDerivationOutput {
        let mut pending = self.pending.lock().unwrap_or_else(|p| p.into_inner());
        let mut recorded = enlarge(&mut self.records, ctx.device, encoder, pending.record_rows);
        recorded |= enlarge(&mut self.cells, ctx.device, encoder, pending.cell_rows);
        if !recorded {
            // A write is done before the frame's commands: with a copy among them it would be undone.
            write_all(
                &mut self.records,
                ctx.queue,
                std::mem::take(&mut pending.records),
            );
            write_all(
                &mut self.cells,
                ctx.queue,
                std::mem::take(&mut pending.cells),
            );
        }
        if let Some(sets) = pending.sets.take() {
            self.sets.ensure(ctx.device, sets.len() as u32);
            write_all(&mut self.sets, ctx.queue, vec![(0, sets)]);
        }
        if let Some(draws) = pending.draws.take() {
            self.draws.ensure(ctx.device, draws.len() as u32);
            write_all(&mut self.draws, ctx.queue, vec![(0, draws)]);
        }
        if let Some(proxies) = pending.proxies.take() {
            self.proxies.ensure(ctx.device, proxies.len() as u32);
            write_all(&mut self.proxies, ctx.queue, vec![(0, proxies)]);
        }
        SceneDerivationOutput {
            buffers: vec![
                (MESH_SET_RECORDS.key(), self.records.handle()),
                (MESH_SET_CELLS.key(), self.cells.handle()),
                (MESH_SETS.key(), self.sets.handle()),
                (MESH_SET_DRAWS.key(), self.draws.handle()),
                (MESH_SET_PROXIES.key(), self.proxies.handle()),
            ],
            flushed: Vec::new(),
            recorded,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_read_under_way_keeps_frames_coming_while_a_set_wants_it() {
        let mut host = InstancedMeshHost::new();
        let (_tx, rx) = mpsc::channel();
        host.reading = Some(rx);
        assert!(!host.pending(), "no set: sync would never take it");
        let mut world = World::new();
        let owner = world.spawn();
        host.sets.insert(
            owner,
            Set {
                owner,
                authored: InstancedMeshComponent::default(),
                source: Source {
                    path: PathBuf::from("forest.instances"),
                    set: 0,
                },
                want: OwnedGeometryWant::new("tree.mesh", ""),
                released: false,
                judged: Default::default(),
                load: 1,
                state: Loading::Waiting,
                object: Default::default(),
                prev_object: Default::default(),
                shown: true,
            },
        );
        assert!(host.pending());
        host.reading = None;
        assert!(!host.pending());
    }

    #[test]
    fn the_wait_for_clusters_is_reported_once_none_waits() {
        let mut arrivals = Arrivals::default();
        let start = Instant::now();
        let mut at = |ms: u64, a: bool, b: bool| {
            let shown = HashMap::from([
                (1, ("meshes/a.mesh", a)),
                (2, ("meshes/b.mesh", b)),
                (3, ("meshes/c.mesh", true)),
            ]);
            arrivals.follow(&shown, start + Duration::from_millis(ms));
            (arrivals.waiting.len(), arrivals.took.len())
        };
        assert_eq!(
            at(0, false, false),
            (2, 0),
            "one that has its clusters at once does not wait"
        );
        assert_eq!(at(40, true, false), (1, 1));
        assert_eq!(at(90, true, true), (0, 0), "reported and forgotten");
        arrivals.took = vec![
            (Duration::from_millis(90), "b".into()),
            (Duration::from_millis(40), "a".into()),
        ];
        assert_eq!(arrivals.report(), Some((90, 90, "b".into())));
        // A mesh that is hidden before its clusters come is not waited for.
        arrivals.follow(&HashMap::from([(1, ("meshes/a.mesh", false))]), start);
        arrivals.follow(&HashMap::new(), start);
        assert!(arrivals.waiting.is_empty());
    }
}
