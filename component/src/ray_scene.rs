//! The engine world's meshes as the frame's ray-traced scene
//! (`helio_frame_api::rays::SCENE_RAYS`): the TLAS, plus a `RayInstance`
//! surface per traced section (`ray_instances`), that the GI probes' mesh
//! tracer and ray-query shadows read.
//!
//! `helio_mesh_host::ray_tracing` projects Helio's standalone rows
//! (`StaticObjectComponent`/`MeshComponent`), which an engine world does not
//! hold: here a mesh is a [`StaticMeshComponent`] on a component entity, placed
//! by its owner object's transform hierarchy, its sections drawing with the
//! material instances of its [`MeshMaterials`]. This is that world's
//! projection.
//!
//! - **One TLAS instance per mesh, one BLAS per loaded mesh.** A mesh's
//!   traced sections are the segments of its BLAS (each with its own
//!   opacity), shared by every instance of the mesh; a hit's surface row is
//!   its instance's custom data (the mesh's first row) plus the hit's
//!   `geometry_index`. A mesh with `virtual_geometry` on is traced like any
//!   other, from the classic geometry its component holds: once its
//!   virtual geometry is drawn that is its fallback, an error-bounded cut of
//!   its cluster DAG (`crate::virtual_geometry_host`; the mesh asset's or the
//!   project's error bound), so rays see at most that error, and its BLAS
//!   reads the fallback's vertices already on the GPU (the full geometry is
//!   no longer there). Until then, and where virtual geometry is not drawn,
//!   it is the full geometry, exact.
//! - **Deforming meshes.** A static mesh whose movability is `Dynamic` may
//!   change its vertices in place (with no content key, in a private GPU
//!   range, or under a new one). It gets a BLAS of its own, built for
//!   refits; each change of the mesh (its journal) hashes its vertices and
//!   indices, as the standalone projection does: new positions refit the
//!   BLAS, new topology rebuilds it, and until that is recorded it is traced
//!   as it was. A rigid mesh's BLAS is shared and never re-read.
//! - **Incremental.** The world's change journals say what changed: a mesh,
//!   its materials or its enabled state re-evaluates that mesh; a transform
//!   or parent change re-places the meshes below that entity (an index of
//!   each entity's meshes, from their ancestor chains); a material change
//!   re-evaluates its users. A frame with no changes does no per-mesh work.
//!   The TLAS rewrites only the instances that changed
//!   (`TlasManager::build_masked`); the surface rows are rewritten only when
//!   the traced set or a surface changed, not when something moves. An
//!   origin shift re-places every instance from its cached world matrix.
//! - **Spread out.** New BLASes are built under a per-frame triangle budget
//!   (a mesh joins the TLAS once its BLAS is built), and mesh evaluations
//!   under a per-frame count, so a level loading does not stall one frame on
//!   thousands of builds. Built BLASes are compacted a few a frame
//!   (`BlasManager::maintain`): a level's BLASes shrink to their final size
//!   over the frames after it loads.
//!
//! - **Skinned meshes** ([`SkeletalMeshComponent`]) are traced from the skin
//!   cache ([`crate::skin_cache`]), the positions every drawer draws: a BLAS
//!   per instance (they deform independently), `Movability::Dynamic`, refit
//!   when the cache posed it (`positions_revision` is the cache's revision),
//!   rebuilt on the acceleration policy's schedule, nothing when its pose
//!   is unchanged. Refits are budgeted in triangles a frame
//!   (`helio_pass_mesh_rays::RAY_TRACING`'s `skinned_refit_triangles`), nearest
//!   first and the longest-waiting ahead of nearer ones; an instance over the
//!   budget keeps last frame's BLAS (a frame stale, not wrong). Their rows
//!   (`RAY_INSTANCE_SKINNED`) point the tracer at the cache, so a hit shades
//!   from the skinned normal.
//! - **Coordinate spaces.** Each row carries the space slot its owner is
//!   authored in (`pulsar_scene_model::frames::space_of`), and each TLAS
//!   instance's mask is its caster class in its space's group
//!   (`helio_mesh_api::RAY_SPACE_GROUPS`, published beside the TLAS, with
//!   each instance's transform, `RAY_INSTANCE_TRANSFORMS`): a ray
//!   restricted to a space sees that space's instances alone. A space slot
//!   assigned or taken (`SpaceSlot`'s journal) re-evaluates the meshes below.
//! - **Culled by distance and angle** (`RAY_TRACING`'s `culling_radius` and
//!   `culling_angle`, another engine's ray-tracing culling): an instance past the
//!   radius whose bounding sphere spans less than the angle from the eye
//!   leaves the TLAS (with a tenth of slack, so one at a threshold does not
//!   flicker). The eye's moves re-test the traced instances only after it
//!   has moved a twentieth of the radius.
//!
//! What it traces: every enabled, visible static or skinned mesh section
//! whose material is opaque or a cut-out, within the culling criterion.
//! Cut-outs are non-opaque segments flagged `RAY_INSTANCE_MASKED`, so a ray
//! query tests their alpha as the raster does. Blended sections (glass) are
//! left out: probe rays pass them. Each row names the program its material
//! instance is evaluated by at a hit (`RayInstance::program`: its class's
//! template and graph, from the instance's resolved key), an index of the
//! programs it publishes with the TLAS (`helio_mesh_api::RAY_PROGRAMS`), so
//! a hit is shaded by its material in full (the meshes' tracer's surface
//! passes), graphs included.
//!
//! How others do it: another engine's ray-tracing scene keeps one instance per
//! primitive with a BLAS per mesh LOD whose segments are its sections (hit
//! groups per segment), updated from primitive changes, BLAS builds
//! budgeted and compacted, and virtualized meshes traced through fallback
//! meshes; Lumen's hit lighting uses a surface cache instead of the material.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use glam::{DMat4, DVec3};
use helio_core::{BlasGeometry, BlasManager, BlasSegment, TlasInstanceInput, TlasManager};
use helio_mats::instance::{MaterialInstanceComponent, row_of};
use helio_mats::{MaterialProgram, MaterialPrograms};
use helio_mesh_api::{
    RAY_INSTANCE_EMITS, RAY_INSTANCE_GROUND, RAY_INSTANCE_MASKED, RAY_INSTANCE_SKINNED, RAY_INSTANCE_TWO_SIDED,
    RAY_SPACE_GROUP, RAY_SPACE_SLOTS, RayInstance, RayTransform,
};
use helio_pass_mesh_rays::RayTracingSettings;
use pulsar_scene_model::attachments::ComponentOwner;
use pulsar_scene_model::{Parent, SpaceSlot, Transform, Visibility};
use pulsar_scenedb::gpu::{GpuMirrorHandle, SceneGpuStore, VarLenHandle};
use pulsar_scenedb::{ChangeCursor, ChangeRead, ComponentChange, Entity, World};

use crate::components::{
    MeshGeometryKey, SkeletalMeshComponent, StaticMeshComponent, StaticMeshDraw,
};
use crate::mesh_materials::MeshMaterials;
use crate::skin_cache::{SkinCache, SkinCacheFrame};

/// Ancestors followed from a mesh's owner (as the transform hierarchy).
const MAX_DEPTH: usize = 64;
/// The finest level of each texture `handles` names, once each.
fn alpha_demand(
    handles: impl Iterator<Item = u32>,
) -> Vec<helio_component::texture_demand::DemandEntry> {
    let mut ids: Vec<u32> = handles
        .map(pulsar_scenedb::gpu::texture_entry::handle_id)
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids.into_iter()
        .map(|id| helio_component::texture_demand::DemandEntry { id, needed_mip: 0 })
        .collect()
}

/// How far past the culling thresholds a traced instance stays traced.
const CULLING_SLACK: f64 = 1.1;
/// The share of the culling radius the eye moves before the traced
/// instances are tested again.
const CULLING_RETEST: f64 = 0.05;

/// A BLAS: what geometry, and each segment's opacity.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum BlasKey {
    /// A loaded mesh's traced sections: first index (mesh-relative), index
    /// count and opacity each.
    Mesh {
        geometry: u128,
        sections: Vec<(u32, u32, bool)>,
    },
    /// A skinned instance's own deforming BLAS (its entity's bits), its
    /// mesh and traced sections as a mesh's.
    Skinned {
        entity: u64,
        geometry: u128,
        sections: Vec<(u32, u32, bool)>,
    },
    /// A deforming static mesh's own BLAS (its entity's bits; `Dynamic`
    /// movability): its vertices may change in place, so it is shared with
    /// no other instance, and its traced sections as a mesh's.
    Deforming {
        entity: u64,
        sections: Vec<(u32, u32, bool)>,
    },
}

/// Where a BLAS's triangles are, for its build.
#[derive(Clone, Copy, Debug)]
enum Source {
    /// A mesh's ranges of the mirror's vertex and index pools, and (for a
    /// deforming mesh) the content hashes of its vertices and indices: a
    /// new positions hash refits its BLAS, a new topology hash rebuilds it.
    Mesh {
        vertices: VarLenHandle,
        first_index: u32,
        revisions: (u64, u64),
    },
    /// A skinned instance's vertices in the skin cache (by its entity), its
    /// indices in the mesh pool from `first_index`.
    Skinned {
        first_index: u32,
    },
}

struct Blas {
    id: u64,
    /// Meshes tracing it.
    users: u32,
    state: BlasState,
    source: Source,
    triangles: u64,
    /// A skinned BLAS: the skin cache revision it was last built from, and
    /// the frames its refit has waited.
    revision: u64,
    waited: u32,
    /// A deforming mesh's BLAS whose vertices changed since it was built: it
    /// stays traced as it was until its refit (or rebuild) is recorded.
    refit_due: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlasState {
    Queued,
    Built,
    Failed,
}

/// What a ray sees of a material instance.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Surface {
    /// Blended (not glass): not traced.
    blended: bool,
    /// Glass (`helio_mats::MaterialGlass`): traced as a sheet, a non-opaque
    /// segment nearest-hit rays pass and occlusion rays are tinted by
    /// (`RayInstance::transmission`, this), the sun's rays too
    /// (`RAY_TRANSMISSION`).
    sheet: Option<[f32; 3]>,
    /// `RAY_INSTANCE_MASKED`, `RAY_INSTANCE_TWO_SIDED` and
    /// `RAY_INSTANCE_EMITS` bits.
    flags: u32,
    /// The program its material is evaluated by at a hit: an index of the
    /// published programs.
    program: u32,
    /// The texture a ray reads a cut-out's alpha from (its handle), if it
    /// is one.
    alpha: Option<u32>,
}

/// Why a mesh is not traced. The first four are retried every frame (they
/// clear without a journaled change of the mesh); the others wait for one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Skip {
    Unloaded,
    Unmirrored,
    NoMaterials,
    Disabled,
    Hidden,
    Glass,
}

impl Skip {
    fn retried(self) -> bool {
        matches!(
            self,
            Self::Unloaded | Self::Unmirrored | Self::NoMaterials
        )
    }

    fn label(self) -> &'static str {
        match self {
            Self::Unloaded => "not loaded",
            Self::Unmirrored => "not on the GPU yet",
            Self::NoMaterials => "without materials",
            Self::Disabled => "disabled",
            Self::Hidden => "hidden",
            Self::Glass => "only glass",
        }
    }
}

/// A traced mesh.
struct Traced {
    key: BlasKey,
    /// Its rows, a segment each, and the material instance of each.
    rows: Vec<RayInstance>,
    materials: Vec<Entity>,
    world: DMat4,
    movable: bool,
    /// The coordinate space slot its owner is authored in.
    space: u32,
    /// Its TLAS instance, once its BLAS is built.
    slot: Option<usize>,
    /// Its BLAS's triangles and their count, for the build.
    source_hint: (Source, u64),
    /// Its world bounding sphere (centre, radius), for the culling.
    center: DVec3,
    radius: f64,
    /// Its mesh-space bounding sphere.
    bounds_local: [f32; 4],
    /// Left out by the culling.
    culled: bool,
    skinned: bool,
}

/// A mesh the projection knows: its owner's ancestor chain (owner first),
/// and what it traces or why it does not.
struct Entry {
    chain: Vec<Entity>,
    state: Result<Traced, Skip>,
}

/// The journals the projection follows.
struct Cursors {
    meshes: ChangeCursor,
    skeletal: ChangeCursor,
    mesh_materials: ChangeCursor,
    owners: ChangeCursor,
    materials: ChangeCursor,
    visibility: ChangeCursor,
    parents: ChangeCursor,
    transforms: ChangeCursor,
    spaces: ChangeCursor,
}

impl Cursors {
    fn open(world: &World) -> Self {
        Self {
            meshes: world.open_change_cursor::<StaticMeshComponent>(),
            skeletal: world.open_change_cursor::<SkeletalMeshComponent>(),
            mesh_materials: world.open_change_cursor::<MeshMaterials>(),
            owners: world.open_change_cursor::<ComponentOwner>(),
            materials: world.open_change_cursor::<MaterialInstanceComponent>(),
            visibility: world.open_change_cursor::<Visibility>(),
            parents: world.open_change_cursor::<Parent>(),
            transforms: world.open_change_cursor::<Transform>(),
            spaces: world.open_change_cursor::<SpaceSlot>(),
        }
    }
}

/// What the projection holds, for its log line.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Stats {
    meshes: usize,
    traced: usize,
    rows: usize,
    blases: usize,
    queued: usize,
    failed: usize,
    /// Traced sections whose material may emit, and their triangles.
    emitting_sections: usize,
    emitting_triangles: u64,
    skipped: Vec<(&'static str, usize)>,
}

/// The ray-traced scene of an engine world's meshes; see the module doc.
pub struct WorldRayScene {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    blas: BlasManager,
    tlas: TlasManager,
    blases: HashMap<BlasKey, Blas>,
    build_queue: VecDeque<BlasKey>,
    next_id: u64,
    entries: HashMap<Entity, Entry>,
    /// Each entity's meshes: the meshes whose chain holds it.
    below: HashMap<Entity, HashSet<Entity>>,
    /// Meshes whose skip clears without a journaled change.
    waiting: HashSet<Entity>,
    /// Traced meshes whose BLAS is not built yet.
    awaiting_blas: HashSet<Entity>,
    /// TLAS order: the mesh of each instance, its input and shadow mask.
    slots: Vec<Entity>,
    instances: Vec<TlasInstanceInput>,
    masks: Vec<u8>,
    rows: Vec<RayInstance>,
    /// Each TLAS instance's sheet tint for the sun's rays
    /// (`helio_frame_api::rays::RAY_TRANSMISSION`: a header, then one row an
    /// instance; zero: opaque), while some instance is glass.
    transmission_rows: Vec<[f32; 4]>,
    transmission_buffer: Option<wgpu::Buffer>,
    /// Glass stops the sun like a solid (`TransparencySettings::opaque_shadows`):
    /// no sun rows are published, so the sun's rays take every hit as opaque.
    opaque_glass_shadows: bool,
    /// Rows flagged `RAY_INSTANCE_GROUND` (`RAY_GROUND_ROWS`), counted
    /// when the rows are laid out.
    ground_rows: u32,
    rows_dirty: bool,
    instances_buffer: Option<wgpu::Buffer>,
    /// Each TLAS instance's transform (`RAY_INSTANCE_TRANSFORMS`), and the
    /// slots whose transform changed since it was last written (every slot
    /// after the rows are laid out again or the origin moves).
    transforms_buffer: Option<wgpu::Buffer>,
    moved_slots: Vec<usize>,
    all_moved: bool,
    /// The spaces' mask groups (`RAY_SPACE_GROUPS`), as last uploaded.
    space_groups: [u32; RAY_SPACE_SLOTS],
    space_groups_buffer: Option<wgpu::Buffer>,
    origin: DVec3,
    cursors: Option<Cursors>,
    changes: Vec<ComponentChange>,
    /// Material instances' surfaces, until they change.
    surfaces: HashMap<Entity, Option<Surface>>,
    /// What [`Self::stream`] asks for, rebuilt when a surface changes.
    alpha_demand: Vec<helio_component::texture_demand::DemandEntry>,
    alpha_stale: bool,
    /// The programs rows name (`RAY_PROGRAMS`): every program a traced
    /// material was evaluated by since the scene began (an index, once
    /// given, stays that program's), published with the TLAS.
    programs: Arc<MaterialPrograms>,
    /// Meshes to re-evaluate past last frame's budget.
    pending: HashSet<Entity>,
    /// The material rows' and keys' flush sequences the surfaces were last
    /// read at ([`Self::refresh_surfaces`]).
    materials_seen: (u64, u64),
    tlas_ok: bool,
    logged: Option<Stats>,
    /// Something [`Self::stats`] counts may have changed since it was last
    /// counted: counting walks every mesh, so a still scene does not.
    stats_stale: bool,
    warned: bool,
    /// Traced skinned instances the culling keeps.
    skinned: HashSet<Entity>,
    /// The skin cache's vertices, published beside the TLAS.
    skinned_vertices: Option<wgpu::Buffer>,
    settings: RayTracingSettings,
    /// The eye this frame, and where the traced instances were last tested.
    eye: DVec3,
    tested_at: Option<DVec3>,
    culled: usize,
}

impl WorldRayScene {
    /// `None` without hardware ray queries on `device`.
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Option<Self> {
        let tlas = TlasManager::new(device.clone(), 1);
        if !tlas.is_rt_available() {
            return None;
        }
        Some(Self {
            blas: BlasManager::new(device.clone()),
            tlas,
            device,
            queue,
            blases: HashMap::new(),
            build_queue: VecDeque::new(),
            next_id: 0,
            entries: HashMap::new(),
            below: HashMap::new(),
            waiting: HashSet::new(),
            awaiting_blas: HashSet::new(),
            slots: Vec::new(),
            instances: Vec::new(),
            masks: Vec::new(),
            rows: Vec::new(),
            transmission_rows: Vec::new(),
            transmission_buffer: None,
            opaque_glass_shadows: false,
            ground_rows: 0,
            rows_dirty: true,
            instances_buffer: None,
            transforms_buffer: None,
            moved_slots: Vec::new(),
            all_moved: true,
            space_groups: [u32::MAX; RAY_SPACE_SLOTS],
            space_groups_buffer: None,
            origin: DVec3::ZERO,
            cursors: None,
            changes: Vec::new(),
            surfaces: HashMap::new(),
            alpha_demand: Vec::new(),
            alpha_stale: false,
            programs: Arc::new(MaterialPrograms::default()),
            pending: HashSet::new(),
            materials_seen: (0, 0),
            tlas_ok: false,
            logged: None,
            stats_stale: true,
            warned: false,
            skinned: HashSet::new(),
            skinned_vertices: None,
            settings: RayTracingSettings::default(),
            eye: DVec3::ZERO,
            tested_at: None,
            culled: 0,
        })
    }

    /// Bring the TLAS up to date with `world`, in the frame whose world
    /// origin is `origin` and whose eye is `eye` (world space), recording
    /// its builds into `encoder` after the skin cache's pass (`skins`, which
    /// did `skin_frame` this frame). Call after the world's GPU mirror is
    /// flushed (the BLASes read the mirrored geometry), then submit
    /// `encoder` and publish [`Self::scene_rays`] with [`Self::programs`].
    /// Adds the acceleration structures' stats to `stats`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        world: &World,
        origin: DVec3,
        eye: DVec3,
        settings: RayTracingSettings,
        skins: &SkinCache,
        skin_frame: &SkinCacheFrame,
        encoder: &mut wgpu::CommandEncoder,
        stats: &helio_core::FrameStats,
    ) {
        let Some(mirror) = world.gpu_mirror() else {
            return;
        };
        let store = mirror.store();
        // Compact the BLASes built in earlier frames (a few a frame).
        self.blas.maintain(&self.queue);
        // A new criterion re-tests every traced instance.
        if settings != self.settings {
            self.settings = settings;
            self.tested_at = None;
        }
        self.eye = eye;
        self.skinned_vertices = Some(skins.buffer().clone());
        let mut dirty = std::mem::take(&mut self.pending);
        let mut moved = HashSet::new();
        self.read_changes(world, &mut dirty, &mut moved);
        dirty.extend(self.waiting.drain());
        // Skinned instances the cache moved or dropped: their rows follow.
        dirty.extend(skin_frame.moved.iter().copied());
        // Material rows or keys the mirror flushed (an instance bound its
        // loaded material, a graph compiled): the surfaces read from them.
        self.refresh_surfaces(store, mirror, world, &mut dirty);
        // A budget of meshes a frame; the rest wait for the next frames (a
        // level loading spreads over them).
        let mut evaluated = 0;
        for entity in dirty {
            if evaluated >= self.settings.mesh_updates {
                self.pending.insert(entity);
                continue;
            }
            evaluated += 1;
            moved.remove(&entity);
            self.evaluate(world, mirror, store, skins, entity);
        }
        for entity in moved {
            if !self.pending.contains(&entity) {
                self.place(world, entity);
            }
        }
        // The eye moved far enough: test every traced instance again.
        let retest = (self.settings.culling_radius * CULLING_RETEST).max(1.0);
        let retested = self.tested_at.is_none_or(|at| at.distance(eye) > retest);
        if retested {
            self.tested_at = Some(eye);
            let traced: Vec<Entity> = self
                .entries
                .iter()
                .filter(|(_, e)| e.state.is_ok())
                .map(|(entity, _)| *entity)
                .collect();
            for entity in traced {
                self.cull(entity);
            }
        }
        if origin != self.origin {
            self.origin = origin;
            for (slot, entity) in self.slots.iter().enumerate() {
                if let Some(Ok(traced)) = self.entries.get(entity).map(|e| &e.state) {
                    self.instances[slot].transform = tlas_transform(traced.world, origin);
                }
            }
            self.all_moved = true;
        }
        self.stats_stale |=
            evaluated > 0 || retested || self.rows_dirty || !self.build_queue.is_empty();
        self.build_blases(store, encoder);
        self.refit_skinned(store, skins, encoder);
        self.admit_built();
        if self.rows_dirty {
            self.write_rows();
        }
        self.write_transforms();
        match self
            .tlas
            .build_masked(encoder, &self.instances, &self.blas, &self.masks)
        {
            Ok(()) => {
                self.tlas_ok = true;
                self.warned = false;
            }
            Err(error) => {
                self.tlas_ok = false;
                if !self.warned {
                    self.warned = true;
                    tracing::warn!(
                        "Meshes: the ray-traced scene's TLAS failed ({error}); rays see no meshes"
                    );
                }
            }
        }
        self.blas.report(stats);
        self.tlas.report(stats);
        stats.add_named(
            helio_mesh_api::stats::RAY_INSTANCES,
            self.slots.len() as u64,
        );
        stats.add_named(
            helio_mesh_api::stats::RAY_INSTANCES_CULLED,
            self.culled as u64,
        );
        stats.add_named(
            helio_mesh_api::stats::RAY_PROGRAMS,
            self.programs.programs().len() as u64,
        );
        self.log_stats();
    }

    /// The BLAS manager's counters (builds, refits, compactions).
    pub fn blas_counters(&self) -> helio_core::BlasCounters {
        self.blas.counters()
    }

    /// The TLAS manager's counters.
    pub fn tlas_counters(&self) -> helio_core::TlasCounters {
        self.tlas.counters()
    }

    /// How many instances the culling leaves out.
    pub fn culled_count(&self) -> usize {
        self.culled
    }

    /// The programs the rows name (`helio_mesh_api::RAY_PROGRAMS`), to
    /// publish with [`Self::scene_rays`].
    pub fn programs(&self) -> Arc<MaterialPrograms> {
        self.programs.clone()
    }

    /// Rows that are ground foliage grows on (`helio_mesh_api::RAY_GROUND_ROWS`),
    /// to publish with [`Self::scene_rays`].
    pub fn ground_rows(&self) -> u32 {
        self.ground_rows
    }

    /// The frame's ray-traced scene, after [`Self::prepare`].
    pub fn scene_rays(&self) -> Option<helio_frame_api::rays::SceneRays> {
        if !self.tlas_ok {
            return None;
        }
        let mut rays = helio_frame_api::rays::SceneRays::new(self.tlas.tlas()?.clone());
        if let Some(instances) = &self.instances_buffer {
            rays = rays.with(helio_mesh_api::RAY_INSTANCES, instances.clone());
        }
        if let Some(transforms) = &self.transforms_buffer {
            rays = rays.with(helio_mesh_api::RAY_INSTANCE_TRANSFORMS, transforms.clone());
        }
        if let Some(transmission) = self
            .transmission_buffer
            .as_ref()
            .filter(|_| !self.transmission_rows.is_empty())
        {
            rays = rays.with(helio_frame_api::rays::RAY_TRANSMISSION, transmission.clone());
        }
        if let Some(groups) = &self.space_groups_buffer {
            rays = rays.with(helio_mesh_api::RAY_SPACE_GROUPS, groups.clone());
        }
        if let Some(skinned) = self
            .skinned_vertices
            .as_ref()
            .filter(|_| !self.skinned.is_empty())
        {
            rays = rays.with(helio_mesh_api::RAY_SKINNED_VERTICES, skinned.clone());
        }
        Some(rays)
    }

    /// How many meshes the TLAS holds.
    pub fn instance_count(&self) -> usize {
        self.slots.len()
    }

    /// The journals' changes since last frame, as meshes to re-evaluate
    /// (`dirty`) and to re-place (`moved`); everything after an overflow.
    fn read_changes(
        &mut self,
        world: &World,
        dirty: &mut HashSet<Entity>,
        moved: &mut HashSet<Entity>,
    ) {
        let complete = match self.cursors.as_mut() {
            None => false,
            Some(cursors) => {
                let mut complete = true;
                let changes = &mut self.changes;
                let mut read = |cursor: &mut ChangeCursor| {
                    changes.clear();
                    complete &= world.read_changes(cursor, changes) == ChangeRead::Complete;
                    changes.iter().map(|c| c.entity).collect::<Vec<_>>()
                };
                let own = [
                    read(&mut cursors.meshes),
                    read(&mut cursors.mesh_materials),
                    read(&mut cursors.owners),
                ];
                // A skinned mesh's pose changes reach it through the skin
                // cache; its journal still says when it was added, removed
                // or re-pointed at another mesh (re-evaluated: cheap).
                let skeletal = read(&mut cursors.skeletal);
                let materials = read(&mut cursors.materials);
                // A space slot assigned or taken moves the meshes below
                // into another space.
                let placed = [
                    read(&mut cursors.visibility),
                    read(&mut cursors.parents),
                    read(&mut cursors.spaces),
                ];
                let transforms = read(&mut cursors.transforms);
                if complete {
                    dirty.extend(own.into_iter().flatten());
                    for entity in skeletal {
                        // A pose alone changes nothing here: only a new mesh
                        // (or one not traced yet) re-evaluates.
                        let geometry = world
                            .get::<SkeletalMeshComponent>(entity)
                            .map(|mesh| mesh.geometry_key.0);
                        let traced = match self.entries.get(&entity).map(|e| &e.state) {
                            Some(Ok(Traced {
                                key: BlasKey::Skinned { geometry: g, .. },
                                ..
                            })) => Some(*g),
                            _ => None,
                        };
                        if geometry.is_none() || traced != geometry {
                            dirty.insert(entity);
                        }
                    }
                    for entity in placed.into_iter().flatten() {
                        dirty.extend(self.below.get(&entity).into_iter().flatten());
                    }
                    for entity in transforms {
                        moved.extend(self.below.get(&entity).into_iter().flatten());
                    }
                    if !materials.is_empty() {
                        let changed: HashSet<_> = materials.into_iter().collect();
                        for entity in &changed {
                            self.surfaces.remove(entity);
                        }
                        for (mesh, entry) in &self.entries {
                            if let Ok(traced) = &entry.state {
                                if traced.materials.iter().any(|m| changed.contains(m)) {
                                    dirty.insert(*mesh);
                                }
                            }
                        }
                    }
                }
                complete
            }
        };
        if !complete {
            // A first frame or a journal overflow: every mesh, from a scan.
            self.cursors = Some(Cursors::open(world));
            self.surfaces.clear();
            dirty.extend(self.entries.keys().copied());
            dirty.extend(
                world
                    .query::<&StaticMeshComponent>()
                    .map(|(entity, _)| entity),
            );
            dirty.extend(
                world
                    .query::<&SkeletalMeshComponent>()
                    .map(|(entity, _)| entity),
            );
        }
    }

    /// Re-evaluate the mesh `entity` from the world: drop what it traced,
    /// trace what it now draws.
    fn evaluate(
        &mut self,
        world: &World,
        mirror: &GpuMirrorHandle,
        store: &SceneGpuStore,
        skins: &SkinCache,
        entity: Entity,
    ) {
        let old = self.entries.remove(&entity);
        let entry = self.entry(world, mirror, store, skins, entity);
        // A deforming mesh traced again under the same key keeps its BLAS
        // (its new vertices refit it): it is held across the forget.
        let kept = match (&old, &entry) {
            (
                Some(Entry {
                    state: Ok(before), ..
                }),
                Some(Entry {
                    state: Ok(after), ..
                }),
            ) if before.key == after.key && matches!(after.key, BlasKey::Deforming { .. }) => {
                Some(after.key.clone())
            }
            _ => None,
        };
        if let Some(blas) = kept.as_ref().and_then(|key| self.blases.get_mut(key)) {
            blas.users += 1;
        }
        if let Some(old) = old {
            self.forget(entity, old);
        }
        let Some(mut entry) = entry else {
            return;
        };
        if let Ok(traced) = &mut entry.state {
            traced.culled =
                !self
                    .settings
                    .traces(traced.center.distance(self.eye), traced.radius, 1.0);
            if traced.culled {
                self.culled += 1;
            }
        }
        for ancestor in &entry.chain {
            self.below.entry(*ancestor).or_default().insert(entity);
        }
        match &entry.state {
            Err(skip) if skip.retried() => {
                self.waiting.insert(entity);
            }
            Err(_) => {}
            Ok(traced) => {
                let source = traced.source_hint;
                let skinned = traced.skinned;
                let blas = match self.blases.entry(traced.key.clone()) {
                    std::collections::hash_map::Entry::Occupied(blas) => {
                        let blas = blas.into_mut();
                        if kept.is_some() {
                            // The hold above becomes this trace's use.
                            blas.users -= 1;
                            // Its vertices or indices changed in place: the
                            // next build refits (or rebuilds) it, and until
                            // then it is traced as it was.
                            let changed = match (blas.source, source.0) {
                                (
                                    Source::Mesh { revisions: was, .. },
                                    Source::Mesh { revisions: now, .. },
                                ) => was != now,
                                _ => false,
                            };
                            blas.source = source.0;
                            blas.triangles = source.1;
                            match blas.state {
                                BlasState::Built if changed && !blas.refit_due => {
                                    blas.refit_due = true;
                                    self.build_queue.push_back(traced.key.clone());
                                }
                                // A failed build is tried again on new data.
                                BlasState::Failed if changed => {
                                    blas.state = BlasState::Queued;
                                    self.build_queue.push_back(traced.key.clone());
                                }
                                _ => {}
                            }
                        }
                        blas
                    }
                    std::collections::hash_map::Entry::Vacant(slot) => {
                        let id = self.next_id;
                        self.next_id += 1;
                        // Skinned BLASes are built by the refit budget.
                        if !skinned {
                            self.build_queue.push_back(traced.key.clone());
                        }
                        slot.insert(Blas {
                            id,
                            users: 0,
                            state: BlasState::Queued,
                            source: source.0,
                            triangles: source.1,
                            revision: 0,
                            waited: 0,
                            refit_due: false,
                        })
                    }
                };
                blas.users += 1;
                if !traced.culled {
                    self.awaiting_blas.insert(entity);
                    if skinned {
                        self.skinned.insert(entity);
                    }
                }
            }
        }
        self.entries.insert(entity, entry);
    }

    /// Drop what `entity` traced.
    fn forget(&mut self, entity: Entity, old: Entry) {
        for ancestor in &old.chain {
            if let Some(meshes) = self.below.get_mut(ancestor) {
                meshes.remove(&entity);
                if meshes.is_empty() {
                    self.below.remove(ancestor);
                }
            }
        }
        self.waiting.remove(&entity);
        self.awaiting_blas.remove(&entity);
        self.skinned.remove(&entity);
        let Ok(traced) = old.state else {
            return;
        };
        if traced.culled {
            self.culled -= 1;
        }
        if let Some(slot) = traced.slot {
            self.leave_slot(slot);
        }
        if let Some(blas) = self.blases.get_mut(&traced.key) {
            blas.users -= 1;
            if blas.users == 0 {
                self.blas.remove_blas(blas.id);
                self.blases.remove(&traced.key);
            }
        }
    }

    /// Take TLAS slot `slot`'s instance out (the last slot's moves in).
    fn leave_slot(&mut self, slot: usize) {
        self.slots.swap_remove(slot);
        self.instances.swap_remove(slot);
        self.masks.swap_remove(slot);
        if let Some(&moved) = self.slots.get(slot) {
            if let Some(Ok(other)) = self.entries.get_mut(&moved).map(|e| &mut e.state) {
                other.slot = Some(slot);
            }
        }
        self.rows_dirty = true;
    }

    /// Test the traced instance `entity` against the culling criterion at
    /// this frame's eye: it leaves the TLAS when culled (a skinned one's own
    /// BLAS is dropped), and waits for its BLAS to join again when not.
    fn cull(&mut self, entity: Entity) {
        let eye = self.eye;
        let settings = self.settings;
        let Some(Ok(traced)) = self.entries.get_mut(&entity).map(|e| &mut e.state) else {
            return;
        };
        let slack = if traced.culled { 1.0 } else { CULLING_SLACK };
        let culled = !settings.traces(traced.center.distance(eye), traced.radius, slack);
        if culled == traced.culled {
            return;
        }
        traced.culled = culled;
        let (slot, skinned, key) = (traced.slot.take(), traced.skinned, traced.key.clone());
        if culled {
            self.culled += 1;
            if let Some(slot) = slot {
                self.leave_slot(slot);
            }
            self.awaiting_blas.remove(&entity);
            self.skinned.remove(&entity);
            if skinned {
                if let Some(blas) = self.blases.get_mut(&key) {
                    self.blas.remove_blas(blas.id);
                    blas.state = BlasState::Queued;
                }
            }
        } else {
            self.culled -= 1;
            self.awaiting_blas.insert(entity);
            if skinned {
                self.skinned.insert(entity);
            }
        }
    }

    /// What the mesh `entity` traces now (`None`: it is no mesh).
    fn entry(
        &mut self,
        world: &World,
        mirror: &GpuMirrorHandle,
        store: &SceneGpuStore,
        skins: &SkinCache,
        entity: Entity,
    ) -> Option<Entry> {
        let link = world.get::<ComponentOwner>(entity)?;
        let owner = link.entity();
        let mut state = if let Some(mesh) = world.get::<StaticMeshComponent>(entity) {
            self.trace(world, mirror, store, entity, mesh, link, owner)
        } else {
            let mesh = world.get::<SkeletalMeshComponent>(entity)?;
            self.trace_skinned(world, mirror, store, skins, entity, mesh, link, owner)
        };
        if let Ok(traced) = &mut state {
            traced.space = pulsar_scene_model::frames::space_of(world, owner);
            for row in &mut traced.rows {
                *row = row.in_space(traced.space);
            }
        }
        let chain = chain_of(world, owner);
        Some(Entry { chain, state })
    }

    /// Where `owner` places a mesh, if it draws: enabled, alive, visible.
    fn placed(world: &World, link: &ComponentOwner, owner: Entity) -> Result<DMat4, Skip> {
        if !link.is_enabled() || !world.is_alive(owner) {
            return Err(Skip::Disabled);
        }
        if world
            .get::<Visibility>(owner)
            .is_some_and(|visibility| !visibility.visible)
        {
            return Err(Skip::Hidden);
        }
        pulsar_scene_model::hierarchy_transform::world_matrix_of(world, owner).ok_or(Skip::Disabled)
    }

    /// What the skinned mesh `entity` traces now: its traced sections, from
    /// the skin cache (every section draws with the mesh's first material,
    /// as its draw rows do).
    #[allow(clippy::too_many_arguments)]
    fn trace_skinned(
        &mut self,
        world: &World,
        mirror: &GpuMirrorHandle,
        store: &SceneGpuStore,
        skins: &SkinCache,
        entity: Entity,
        mesh: &SkeletalMeshComponent,
        link: &ComponentOwner,
        owner: Entity,
    ) -> Result<Traced, Skip> {
        let world_matrix = Self::placed(world, link, owner)?;
        if mesh.geometry_key == MeshGeometryKey::NONE || mesh.indices.is_empty() {
            return Err(Skip::Unloaded);
        }
        let Some(indices) = SkeletalMeshComponent::indices_gpu_handle(store, entity.index()) else {
            return Err(Skip::Unmirrored);
        };
        if indices.count as usize != mesh.indices.len() {
            return Err(Skip::Unmirrored);
        }
        let Some(skin) = skins.instance(entity) else {
            return Err(Skip::Unmirrored);
        };
        let Some(instances) = world.get::<MeshMaterials>(entity) else {
            return Err(Skip::NoMaterials);
        };
        let material = *instances.0.first().ok_or(Skip::NoMaterials)?;
        let surface = self
            .surface(world, mirror, material)
            .ok_or(Skip::NoMaterials)?;
        if surface.blended {
            return Err(Skip::Glass);
        }
        let sections: Vec<_> = mesh
            .mesh_sections
            .iter()
            .filter(|s| {
                s.index_count > 0
                    && u64::from(s.first_index) + u64::from(s.index_count)
                        <= u64::from(indices.count)
            })
            .collect();
        if sections.is_empty() {
            return Err(Skip::Unloaded);
        }
        let opaque = surface.flags & RAY_INSTANCE_MASKED == 0 && surface.sheet.is_none();
        let (center, radius) = world_sphere(world_matrix, mesh.bounds_local);
        Ok(Traced {
            key: BlasKey::Skinned {
                entity: entity_bits(entity),
                geometry: mesh.geometry_key.0,
                sections: sections
                    .iter()
                    .map(|s| (s.first_index, s.index_count, opaque))
                    .collect(),
            },
            rows: sections
                .iter()
                .map(|s| RayInstance {
                    first_index: indices.offset + s.first_index,
                    base_vertex: skin.mesh_vertex,
                    flags: RAY_INSTANCE_SKINNED | surface.flags,
                    material: row_of(material),
                    transmission: surface.sheet.unwrap_or([0.0; 3]),
                    instance: 0,
                    skinned_vertex: skin.cache_vertex,
                    program: surface.program,
                    _pad: [0; 2],
                })
                .collect(),
            materials: vec![material; sections.len()],
            world: world_matrix,
            movable: true,
            space: 0,
            slot: None,
            source_hint: (
                Source::Skinned {
                    first_index: indices.offset,
                },
                sections.iter().map(|s| u64::from(s.index_count / 3)).sum(),
            ),
            center,
            radius,
            bounds_local: mesh.bounds_local,
            culled: false,
            skinned: true,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn trace(
        &mut self,
        world: &World,
        mirror: &GpuMirrorHandle,
        store: &SceneGpuStore,
        entity: Entity,
        mesh: &StaticMeshComponent,
        link: &ComponentOwner,
        owner: Entity,
    ) -> Result<Traced, Skip> {
        let world_matrix = Self::placed(world, link, owner)?;
        let movability = helio::Movability::from(mesh.movability);
        // A deforming mesh may hold geometry with no content key (written in
        // place, a private GPU range); any other needs its loaded geometry.
        let deforming = movability.can_deform();
        if (mesh.geometry_key == MeshGeometryKey::NONE && !deforming)
            || mesh.vertices.is_empty()
            || mesh.indices.is_empty()
        {
            return Err(Skip::Unloaded);
        }
        let (Some(vertices), Some(indices)) = (
            StaticMeshComponent::vertices_gpu_handle(store, entity.index()),
            StaticMeshComponent::indices_gpu_handle(store, entity.index()),
        ) else {
            return Err(Skip::Unmirrored);
        };
        if vertices.count as usize != mesh.vertices.len()
            || indices.count as usize != mesh.indices.len()
        {
            return Err(Skip::Unmirrored);
        }
        let Some(instances) = world.get::<MeshMaterials>(entity) else {
            return Err(Skip::NoMaterials);
        };
        // The traced sections: each with its material instance and surface.
        let mut sections = Vec::new();
        for section in StaticMeshDraw::of(mesh).sections {
            if section.index_count == 0
                || section.first_index as u64 + section.index_count as u64 > indices.count as u64
            {
                continue;
            }
            let material = *instances
                .0
                .get(section.material_slot as usize)
                .ok_or(Skip::NoMaterials)?;
            let surface = self
                .surface(world, mirror, material)
                .ok_or(Skip::NoMaterials)?;
            if !surface.blended {
                sections.push((section, material, surface));
            }
        }
        if sections.is_empty() {
            return Err(Skip::Glass);
        }
        let row =
            |first_index, base_vertex, flags, material: Entity, surface: &Surface| RayInstance {
                first_index,
                base_vertex,
                flags: flags | surface.flags,
                material: row_of(material),
                transmission: surface.sheet.unwrap_or([0.0; 3]),
                instance: 0,
                skinned_vertex: 0,
                program: surface.program,
                _pad: [0; 2],
            };
        let movable = movability.can_move();
        let traced_sections = sections
            .iter()
            .map(|(s, _, surface)| {
                (
                    s.first_index,
                    s.index_count,
                    surface.flags & RAY_INSTANCE_MASKED == 0 && surface.sheet.is_none(),
                )
            })
            .collect();
        // A deforming mesh: its own BLAS, and its geometry's content hashes
        // (positions, topology), taken when it changes, decide whether it is
        // refit or rebuilt, as the standalone projection does. A rigid mesh
        // shares its loaded geometry's BLAS, built once.
        let (key, revisions) = if deforming {
            let hash = |bytes: &[u8]| {
                use std::hash::Hasher;
                let mut hash = twox_hash::XxHash3_64::default();
                hash.write(bytes);
                hash.finish()
            };
            (
                BlasKey::Deforming {
                    entity: entity_bits(entity),
                    sections: traced_sections,
                },
                (
                    hash(bytemuck::cast_slice(&mesh.vertices)),
                    hash(bytemuck::cast_slice(&mesh.indices)),
                ),
            )
        } else {
            (
                BlasKey::Mesh {
                    geometry: mesh.geometry_key.0,
                    sections: traced_sections,
                },
                (0, 0),
            )
        };
        let rows = sections
            .iter()
            .map(|(s, material, surface)| {
                row(
                    indices.offset + s.first_index,
                    vertices.offset,
                    if mesh.foliage_ground {
                        RAY_INSTANCE_GROUND
                    } else {
                        0
                    },
                    *material,
                    surface,
                )
            })
            .collect();
        let materials = sections.iter().map(|(_, material, _)| *material).collect();
        let source_hint = (
            Source::Mesh {
                vertices,
                first_index: indices.offset,
                revisions,
            },
            sections
                .iter()
                .map(|(s, _, _)| u64::from(s.index_count / 3))
                .sum(),
        );
        let (center, radius) = world_sphere(world_matrix, mesh.bounds_local);
        Ok(Traced {
            key,
            rows,
            materials,
            world: world_matrix,
            movable,
            space: 0,
            slot: None,
            source_hint,
            center,
            radius,
            bounds_local: mesh.bounds_local,
            culled: false,
            skinned: false,
        })
    }

    /// Re-place the traced mesh `entity` after a transform change above it.
    fn place(&mut self, world: &World, entity: Entity) {
        let Some(Entry {
            chain,
            state: Ok(traced),
        }) = self.entries.get_mut(&entity)
        else {
            return;
        };
        let Some(matrix) = chain.first().and_then(|owner| {
            pulsar_scene_model::hierarchy_transform::world_matrix_of(world, *owner)
        }) else {
            return;
        };
        traced.world = matrix;
        (traced.center, traced.radius) = world_sphere(matrix, traced.bounds_local);
        if let Some(slot) = traced.slot {
            self.instances[slot].transform = tlas_transform(matrix, self.origin);
            self.moved_slots.push(slot);
        }
        self.cull(entity);
    }

    /// Build queued BLASes, up to the frame's triangle budget.
    fn build_blases(&mut self, store: &SceneGpuStore, encoder: &mut wgpu::CommandEncoder) {
        let vertex_pool = store.resolve_buffer_handle(helio_mesh_api::MESH_VERTICES.key());
        let index_pool = store.resolve_buffer_handle(helio_mesh_api::MESH_INDICES.key());
        let mut budget = self.settings.build_triangles;
        let mut built_any = false;
        while let Some(key) = self.build_queue.front() {
            let Some(blas) = self.blases.get(key) else {
                self.build_queue.pop_front();
                continue;
            };
            if blas.state != BlasState::Queued && !blas.refit_due {
                self.build_queue.pop_front();
                continue;
            }
            if built_any && blas.triangles > budget {
                break;
            }
            let key = self.build_queue.pop_front().expect("front");
            let blas = self.blases.get_mut(&key).expect("present");
            let refit = blas.refit_due;
            blas.refit_due = false;
            let (sections, movability) = match &key {
                BlasKey::Mesh { sections, .. } => (sections, helio_core::Movability::Static),
                BlasKey::Deforming { sections, .. } => (sections, helio_core::Movability::Dynamic),
                BlasKey::Skinned { sections, .. } => (sections, helio_core::Movability::Dynamic),
            };
            let result = match (&key, blas.source) {
                (
                    BlasKey::Mesh { .. } | BlasKey::Deforming { .. },
                    Source::Mesh {
                        vertices,
                        first_index,
                        revisions: (positions_revision, topology_revision),
                    },
                ) => match (&vertex_pool, &index_pool) {
                    (Some(vertex_pool), Some(index_pool)) => {
                        let segments =
                            sections
                                .iter()
                                .map(|&(first, count, opaque)| BlasSegment {
                                    geometry: BlasGeometry {
                                        positions_revision,
                                        topology_revision,
                                        vertices: &vertex_pool.buffer,
                                        first_vertex: vertices.offset,
                                        vertex_count: vertices.count,
                                        vertex_stride: std::mem::size_of::<
                                            helio_mesh_api::PackedVertex,
                                        >()
                                            as u64,
                                        indices: Some(&index_pool.buffer),
                                        first_index: first_index + first,
                                        index_count: count,
                                    },
                                    opaque,
                                })
                                .collect();
                        self.blas
                            .build(blas.id, encoder, segments, movability)
                            .map_err(|e| e.to_string())
                    }
                    _ => Err("the mesh pools are not registered".into()),
                },
                _ => Err("source does not match its key".into()),
            };
            let triangles = blas.triangles;
            match result {
                Ok(_) => blas.state = BlasState::Built,
                Err(error) => {
                    blas.state = BlasState::Failed;
                    tracing::warn!(
                        "Meshes: a ray-tracing BLAS could not be built ({error}); its meshes are not traced"
                    );
                    // A deforming mesh traced from its previous build: it
                    // leaves the TLAS (the failed build removed its BLAS).
                    if refit {
                        let traced: Vec<usize> = self
                            .slots
                            .iter()
                            .enumerate()
                            .filter(|(_, entity)| {
                                matches!(
                                    self.entries.get(entity).map(|e| &e.state),
                                    Some(Ok(traced)) if traced.key == key
                                )
                            })
                            .map(|(slot, _)| slot)
                            .collect();
                        for slot in traced.into_iter().rev() {
                            let entity = self.slots[slot];
                            if let Some(Ok(traced)) =
                                self.entries.get_mut(&entity).map(|e| &mut e.state)
                            {
                                traced.slot = None;
                            }
                            self.leave_slot(slot);
                            self.awaiting_blas.insert(entity);
                        }
                    }
                }
            }
            budget = budget.saturating_sub(triangles);
            built_any = true;
        }
    }

    /// Build or refit the skinned instances' BLASes whose pose the skin cache
    /// changed, up to the frame's triangle budget: nearest first, an instance
    /// that waited counting as nearer by its frames waited (none waits for
    /// ever). The rest keep last frame's BLAS. An unchanged pose costs
    /// nothing.
    fn refit_skinned(
        &mut self,
        store: &SceneGpuStore,
        skins: &SkinCache,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        if self.skinned.is_empty() {
            return;
        }
        let Some(index_pool) = store.resolve_buffer_handle(helio_mesh_api::MESH_INDICES.key())
        else {
            return;
        };
        let eye = self.eye;
        let mut due: Vec<(f64, Entity, BlasKey)> = Vec::new();
        for entity in &self.skinned {
            let (Some(Ok(traced)), Some(skin)) = (
                self.entries.get(entity).map(|e| &e.state),
                skins.instance(*entity),
            ) else {
                continue;
            };
            let Some(blas) = self.blases.get(&traced.key) else {
                continue;
            };
            let current = blas.state == BlasState::Built && blas.revision == skin.revision;
            if current || blas.state == BlasState::Failed {
                continue;
            }
            let priority = traced.center.distance(eye) / f64::from(1 + blas.waited);
            due.push((priority, *entity, traced.key.clone()));
        }
        due.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut budget = self.settings.skinned_refit_triangles;
        let mut built_any = false;
        for (_, entity, key) in due {
            let skin = skins.instance(entity).expect("held above");
            let Some(blas) = self.blases.get_mut(&key) else {
                continue;
            };
            if built_any && blas.triangles > budget {
                blas.waited = blas.waited.saturating_add(1);
                continue;
            }
            let (BlasKey::Skinned { sections, .. }, Source::Skinned { first_index }) =
                (&key, blas.source)
            else {
                continue;
            };
            let segments = sections
                .iter()
                .map(|&(first, count, opaque)| BlasSegment {
                    geometry: BlasGeometry {
                        positions_revision: skin.revision,
                        topology_revision: 0,
                        vertices: skins.buffer(),
                        first_vertex: skin.cache_vertex,
                        vertex_count: skin.vertex_count,
                        vertex_stride: std::mem::size_of::<helio_mesh_api::SkinnedVertex>() as u64,
                        indices: Some(&index_pool.buffer),
                        first_index: first_index + first,
                        index_count: count,
                    },
                    opaque,
                })
                .collect();
            match self
                .blas
                .build(blas.id, encoder, segments, helio_core::Movability::Dynamic)
            {
                Ok(_) => {
                    blas.state = BlasState::Built;
                    blas.revision = skin.revision;
                    blas.waited = 0;
                }
                Err(error) => {
                    blas.state = BlasState::Failed;
                    tracing::warn!(
                        "Meshes: a skinned mesh's BLAS could not be built ({error}); it is not traced"
                    );
                }
            }
            budget = budget.saturating_sub(blas.triangles);
            built_any = true;
        }
    }

    /// Meshes whose BLAS is built join the TLAS.
    fn admit_built(&mut self) {
        let ready: Vec<Entity> = self
            .awaiting_blas
            .iter()
            .copied()
            .filter(|entity| {
                matches!(
                    self.entries.get(entity).map(|e| &e.state),
                    Some(Ok(traced)) if self.blases.get(&traced.key).is_some_and(|b| b.state == BlasState::Built)
                )
            })
            .collect();
        for entity in ready {
            self.awaiting_blas.remove(&entity);
            let Some(Ok(traced)) = self.entries.get_mut(&entity).map(|e| &mut e.state) else {
                continue;
            };
            let id = self.blases[&traced.key].id;
            traced.slot = Some(self.slots.len());
            self.slots.push(entity);
            self.instances.push(TlasInstanceInput {
                geometry_id: id,
                transform: tlas_transform(traced.world, self.origin),
                custom_data: 0,
            });
            // Its mask: its caster class in its space's group, once the
            // rows are laid out (`write_rows`).
            self.masks.push(0);
            self.rows_dirty = true;
        }
    }

    /// The sun's rows (`RAY_TRANSMISSION`): an instance whose non-opaque
    /// segments are all glass lets the sun through by its glass's tint (the
    /// darkest of them); any other instance is opaque to it (a cut-out
    /// stops the sun, as before). Published only while some instance is
    /// glass; its BLAS opacity matches the rows (`RAY_TRANSMISSION_OPACITY_MATCHES`).
    fn write_transmission(&mut self) {
        if self.opaque_glass_shadows {
            self.transmission_rows.clear();
            return;
        }
        let mut rows = Vec::with_capacity(self.slots.len());
        let mut any = false;
        for entity in &self.slots {
            let tint = match self.entries.get(entity).map(|e| &e.state) {
                Some(Ok(traced)) => {
                    let masked = traced.rows.iter().any(|row| row.flags & RAY_INSTANCE_MASKED != 0);
                    let sheets: Vec<_> = traced
                        .rows
                        .iter()
                        .map(|row| row.transmission)
                        .filter(|t| t.iter().any(|c| *c > 0.0))
                        .collect();
                    if masked || sheets.is_empty() {
                        [0.0; 3]
                    } else {
                        sheets.iter().fold([1.0f32; 3], |a, t| [a[0].min(t[0]), a[1].min(t[1]), a[2].min(t[2])])
                    }
                }
                _ => [0.0; 3],
            };
            any |= tint.iter().any(|c| *c > 0.0);
            rows.push([tint[0], tint[1], tint[2], 0.0]);
        }
        if !any {
            self.transmission_rows.clear();
            return;
        }
        let size = ((rows.len() + 1) * 16).max(32) as u64;
        let fresh = self.transmission_buffer.as_ref().is_none_or(|buffer| buffer.size() < size);
        if fresh {
            self.transmission_buffer = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("World RT sheet transmission"),
                size: size.next_power_of_two(),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if fresh || self.transmission_rows != rows {
            let buffer = self.transmission_buffer.as_ref().expect("made above");
            let header = [1u32, rows.len() as u32, 0, 0];
            self.queue.write_buffer(buffer, 0, bytemuck::cast_slice(&header));
            self.queue.write_buffer(buffer, 16, bytemuck::cast_slice(&rows));
            self.transmission_rows = rows;
        }
    }

    /// Whether glass stops the sun like a solid (`TransparencySettings::opaque_shadows`);
    /// the rows are laid out again when it changes.
    pub fn set_opaque_glass_shadows(&mut self, opaque: bool) {
        if opaque != self.opaque_glass_shadows {
            self.opaque_glass_shadows = opaque;
            self.rows_dirty = true;
        }
    }

    /// Lay the traced meshes' rows out in TLAS order (each instance's custom
    /// data its first row, each row its instance), give the spaces their
    /// mask groups and each instance its mask, and upload them.
    fn write_rows(&mut self) {
        self.rows_dirty = false;
        self.all_moved = true;
        self.rows.clear();
        let traced_spaces: Vec<u32> = self
            .slots
            .iter()
            .filter_map(|entity| match self.entries.get(entity).map(|e| &e.state) {
                Some(Ok(traced)) => Some(traced.space),
                _ => None,
            })
            .collect();
        let groups = helio_mesh_api::ray_space_groups(traced_spaces);
        for (slot, entity) in self.slots.iter().enumerate() {
            let Some(Ok(traced)) = self.entries.get(entity).map(|e| &e.state) else {
                continue;
            };
            self.instances[slot].custom_data = self.rows.len() as u32;
            self.masks[slot] = helio_mesh_api::ray_instance_mask(
                groups[traced.space as usize % RAY_SPACE_SLOTS] & RAY_SPACE_GROUP,
                traced.movable,
            );
            self.rows.extend(traced.rows.iter().map(|row| RayInstance {
                instance: slot as u32,
                ..*row
            }));
        }
        self.write_transmission();
        self.ground_rows = self
            .rows
            .iter()
            .filter(|row| row.flags & RAY_INSTANCE_GROUND != 0)
            .count() as u32;
        if groups != self.space_groups || self.space_groups_buffer.is_none() {
            self.space_groups = groups;
            let buffer = self.space_groups_buffer.get_or_insert_with(|| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("World RT space groups"),
                    size: (RAY_SPACE_SLOTS * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            });
            self.queue
                .write_buffer(buffer, 0, bytemuck::cast_slice(&self.space_groups));
        }
        let size = (self.rows.len().max(1) * std::mem::size_of::<RayInstance>()) as u64;
        if self
            .instances_buffer
            .as_ref()
            .is_none_or(|buffer| buffer.size() < size)
        {
            self.instances_buffer = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("World RT surfaces"),
                size: size.next_power_of_two(),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if !self.rows.is_empty() {
            self.queue.write_buffer(
                self.instances_buffer.as_ref().expect("made above"),
                0,
                bytemuck::cast_slice(&self.rows),
            );
        }
    }

    /// Upload the transforms of the TLAS instances that moved
    /// (`RAY_INSTANCE_TRANSFORMS`): every one after the rows were laid out
    /// again or the origin moved, else the moved slots' runs.
    fn write_transforms(&mut self) {
        let bytes = std::mem::size_of::<RayTransform>();
        let size = (self.instances.len().max(1) * bytes) as u64;
        if self
            .transforms_buffer
            .as_ref()
            .is_none_or(|buffer| buffer.size() < size)
        {
            self.transforms_buffer = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("World RT transforms"),
                size: size.next_power_of_two(),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.all_moved = true;
        }
        let buffer = self.transforms_buffer.as_ref().expect("made above");
        let rows = |range: std::ops::Range<usize>| -> Vec<RayTransform> {
            self.instances[range]
                .iter()
                .map(|instance| RayTransform::from_rows(instance.transform))
                .collect()
        };
        if self.all_moved {
            self.all_moved = false;
            self.moved_slots.clear();
            if !self.instances.is_empty() {
                let all = rows(0..self.instances.len());
                self.queue
                    .write_buffer(buffer, 0, bytemuck::cast_slice(&all));
            }
            return;
        }
        let mut moved = std::mem::take(&mut self.moved_slots);
        moved.retain(|&slot| slot < self.instances.len());
        moved.sort_unstable();
        moved.dedup();
        let mut at = 0;
        while at < moved.len() {
            let first = moved[at];
            let mut last = first;
            while at + 1 < moved.len() && moved[at + 1] == last + 1 {
                at += 1;
                last = moved[at];
            }
            at += 1;
            let run = rows(first..last + 1);
            self.queue
                .write_buffer(buffer, (first * bytes) as u64, bytemuck::cast_slice(&run));
        }
        moved.clear();
        self.moved_slots = moved;
    }

    /// Re-reads the cached surfaces when the mirror flushed material rows or
    /// keys since they were read (`SceneGpuStore::flushed_rows`'s sequence):
    /// a material instance binds its loaded material (its row and its
    /// program change) without a journaled change of its component. The
    /// meshes whose surfaces changed are re-evaluated. Costs nothing on a
    /// frame that flushed no material; on one that did, a read of each
    /// cached instance's mirrored row and key.
    fn refresh_surfaces(
        &mut self,
        store: &SceneGpuStore,
        mirror: &GpuMirrorHandle,
        world: &World,
        dirty: &mut HashSet<Entity>,
    ) {
        let sequence = |name: &'static str| {
            store
                .flushed_rows(helio_core::BufferKey::of(name))
                .map_or(0, |rows| rows.sequence)
        };
        let seen = (
            sequence(helio_mats::MATERIALS.name()),
            sequence(helio_mats::instance::MATERIAL_KEYS),
        );
        if seen == self.materials_seen {
            return;
        }
        self.materials_seen = seen;
        let cached: Vec<(Entity, Option<Surface>)> =
            self.surfaces.iter().map(|(e, s)| (*e, *s)).collect();
        let mut changed = HashSet::new();
        for (entity, before) in cached {
            self.surfaces.remove(&entity);
            if self.surface(world, mirror, entity) != before {
                changed.insert(entity);
            }
        }
        if changed.is_empty() {
            return;
        }
        for (mesh, entry) in &self.entries {
            let users = match &entry.state {
                Ok(traced) => traced.materials.iter().any(|m| changed.contains(m)),
                // A mesh left out for its materials may trace now.
                Err(Skip::NoMaterials | Skip::Glass) => true,
                Err(_) => false,
            };
            if users {
                dirty.insert(*mesh);
            }
        }
    }

    /// What a ray sees of the material instance `entity` (cached until it
    /// changes).
    fn surface(
        &mut self,
        world: &World,
        mirror: &GpuMirrorHandle,
        entity: Entity,
    ) -> Option<Surface> {
        if let Some(surface) = self.surfaces.get(&entity) {
            return *surface;
        }
        // The row and key the materials plugin resolved when the instance
        // bound (`helio_mats::instance::resolved_row` / `resolved_key`, the
        // GPU mirror's CPU shadow). Never resolved here: resolving a graph
        // registers and uploads its textures (locks, cooks) and must not run
        // under the scene lock this projection holds.
        let alive = world.is_alive(entity);
        let row = alive
            .then(|| helio_mats::instance::resolved_row(mirror, entity))
            .flatten();
        let key = alive
            .then(|| helio_mats::instance::resolved_key(mirror, entity))
            .flatten();
        let surface = row.map(|row| {
            let masked = row.flags & helio_mats::FLAG_ALPHA_TEST != 0;
            let two_sided = row.flags & helio_mats::FLAG_DOUBLE_SIDED != 0;
            let emits = row.flags & helio_mats::FLAG_EMITS != 0;
            let program = key.map_or(MaterialProgram::TABLE, |key| MaterialProgram {
                template: key.material_class,
                graph_hash: key.graph_hash,
            });
            let programs = &mut self.programs;
            let index = match programs.programs().iter().position(|p| *p == program) {
                Some(index) => index as u32,
                None => Arc::make_mut(programs).index(program),
            };
            // Glass is a sheet even where it is also cut out (a broken pane):
            // as a cut-out it would block the sun and probe rays like a solid.
            let glass = helio_mats::MaterialRow::from(row).glass();
            let sheet = glass.map(|glass| {
                let base = row.base_color;
                glass.shadow_transmittance([base[0], base[1], base[2]])
            });
            let masked = masked && sheet.is_none();
            Surface {
                blended: sheet.is_none() && !masked && row.flags & helio_mats::FLAG_ALPHA_BLEND != 0,
                alpha: (masked && row.tex_base_color != helio_mats::GpuMaterial::NO_TEXTURE)
                    .then_some(row.tex_base_color),
                sheet,
                flags: if masked { RAY_INSTANCE_MASKED } else { 0 }
                    | if two_sided { RAY_INSTANCE_TWO_SIDED } else { 0 }
                    | if emits { RAY_INSTANCE_EMITS } else { 0 },
                program: index,
            }
        });
        self.surfaces.insert(entity, surface);
        self.alpha_stale = true;
        surface
    }

    /// Asks the texture residency for the finest level of every texture the
    /// rays alpha-test. Rays are no view, so no feedback names these: a leaf
    /// texture no raster had sampled for a while was dropped to the coarse
    /// tier, its thin leaves fell below the cutoff and their shadows vanished
    /// until the camera came near again. The budget still limits the level.
    /// Call it each frame with the scene unlocked: it may start uploads.
    pub fn stream(&mut self, mirror: &GpuMirrorHandle) {
        if std::mem::take(&mut self.alpha_stale) {
            self.alpha_demand = alpha_demand(self.surfaces.values().flatten().filter_map(|s| s.alpha));
        }
        if !self.alpha_demand.is_empty() {
            helio_component::texture_demand::submit(mirror, &self.alpha_demand);
        }
    }

    fn stats(&self) -> Stats {
        let mut skipped: HashMap<Skip, usize> = HashMap::new();
        for entry in self.entries.values() {
            if let Err(skip) = entry.state {
                *skipped.entry(skip).or_default() += 1;
            }
        }
        let mut skipped: Vec<_> = skipped
            .into_iter()
            .map(|(skip, n)| (skip.label(), n))
            .collect();
        skipped.sort();
        let (mut emitting_sections, mut emitting_triangles) = (0, 0);
        for entity in &self.slots {
            let Some(Ok(traced)) = self.entries.get(entity).map(|e| &e.state) else {
                continue;
            };
            let sections = match &traced.key {
                BlasKey::Mesh { sections, .. }
                | BlasKey::Deforming { sections, .. }
                | BlasKey::Skinned { sections, .. } => sections,
            };
            for (row, (_, index_count, _)) in traced.rows.iter().zip(sections) {
                if row.flags & RAY_INSTANCE_EMITS != 0 {
                    emitting_sections += 1;
                    emitting_triangles += u64::from(index_count / 3);
                }
            }
        }
        Stats {
            emitting_sections,
            emitting_triangles,
            meshes: self.entries.len(),
            traced: self.slots.len(),
            rows: self.rows.len(),
            blases: self.blases.len(),
            // Skinned BLASes of culled instances stay queued.
            queued: self
                .blases
                .iter()
                .filter(|(key, b)| {
                    b.state == BlasState::Queued && !matches!(key, BlasKey::Skinned { .. })
                })
                .count(),
            failed: self
                .blases
                .values()
                .filter(|b| b.state == BlasState::Failed)
                .count(),
            skipped,
        }
    }

    /// One line when what the scene traces settles on something new.
    fn log_stats(&mut self) {
        // Builds still queued: nothing has settled to report.
        if !self.stats_stale || !self.build_queue.is_empty() {
            return;
        }
        self.stats_stale = false;
        let stats = self.stats();
        if stats.queued > 0 || self.logged.as_ref() == Some(&stats) {
            return;
        }
        let skipped = stats
            .skipped
            .iter()
            .map(|(label, n)| format!("{n} {label}"))
            .collect::<Vec<_>>()
            .join(", ");
        tracing::info!(
            "Meshes: ray-traced scene: {} of {} meshes traced ({} sections, {} BLASes, {} failed; {} emitting sections, {} triangles){}",
            stats.traced,
            stats.meshes,
            stats.rows,
            stats.blases,
            stats.failed,
            stats.emitting_sections,
            stats.emitting_triangles,
            if skipped.is_empty() {
                String::new()
            } else {
                format!("; not traced: {skipped}")
            }
        );
        self.logged = Some(stats);
    }
}

/// `owner` and its ancestors.
fn chain_of(world: &World, owner: Entity) -> Vec<Entity> {
    let mut chain = vec![owner];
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
fn world_sphere(matrix: DMat4, local: [f32; 4]) -> (DVec3, f64) {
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

/// An entity as a key's bits (index and generation).
fn entity_bits(entity: Entity) -> u64 {
    (u64::from(entity.generation()) << 32) | u64::from(entity.index())
}

/// Row-major 3x4 TLAS transform of `matrix`, relative to `origin`.
fn tlas_transform(matrix: DMat4, origin: DVec3) -> [f32; 12] {
    let mut matrix = matrix;
    matrix.w_axis -= origin.extend(0.0);
    let m = matrix.as_mat4().to_cols_array();
    [
        m[0], m[4], m[8], m[12], m[1], m[5], m[9], m[13], m[2], m[6], m[10], m[14],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The TLAS transform is the world matrix moved into the frame whose
    /// origin is `origin`, row-major.
    #[test]
    fn transforms_are_relative_to_the_origin() {
        let matrix = DMat4::from_scale_rotation_translation(
            DVec3::new(2.0, 2.0, 2.0),
            glam::DQuat::IDENTITY,
            DVec3::new(1000.0, 5.0, -3.0),
        );
        let t = tlas_transform(matrix, DVec3::new(1000.0, 0.0, 0.0));
        assert_eq!(
            t,
            [2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 5.0, 0.0, 0.0, 2.0, -3.0]
        );
    }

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
        assert_eq!(chain_of(&world, owner), vec![owner, mid, root]);
        world.insert(root, Parent(owner));
        assert_eq!(chain_of(&world, owner), vec![owner, mid, root]);
    }
}

#[cfg(test)]
mod alpha_demand_tests {
    use pulsar_scenedb::gpu::texture_entry::pack_handle;

    /// Each alpha-tested texture is asked for once, at its finest level, by
    /// its id whatever generation the handle has.
    #[test]
    fn each_cut_out_texture_is_asked_for_once_at_full_detail() {
        let handles = [pack_handle(7, 1), pack_handle(3, 0), pack_handle(7, 2)];
        let asked = super::alpha_demand(handles.into_iter());
        let ids: Vec<(u32, u8)> = asked.iter().map(|e| (e.id, e.needed_mip)).collect();
        assert_eq!(ids, [(3, 0), (7, 0)]);
    }
}
