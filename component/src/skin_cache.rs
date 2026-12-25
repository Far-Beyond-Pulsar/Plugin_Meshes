//! The skin cache: every skinned instance's posed vertices, written once a
//! frame by one compute pass (`skin_cache.wgsl`) for the instances whose pose
//! changed, and read by everything that draws or traces a skinned mesh: the
//! G-buffer, shadow, forward, transparent and selection drawers
//! (`helio_mesh_api::SKINNING_SNIPPET`) and each skinned instance's deforming
//! BLAS (`crate::ray_scene`). What is rasterised is what is traced, and the
//! palette is blended in one place.
//!
//! - **What it holds.** A range of [`SkinnedVertex`]es for each skinned
//!   instance whose mesh is loaded and mirrored (`resident`), in one growable
//!   buffer, plus an instance table by entity row ([`SkinCacheRow`], the
//!   instance rows' `mesh_id`) the drawers find a range by.
//! - **What a frame costs.** The journal of [`SkeletalMeshComponent`] says
//!   which instances changed; one whose palette is bitwise the one it was
//!   posed with costs nothing (an animator showing the same pose each frame).
//!   A posed instance is skinned once: its current palette and the palette
//!   shown before it (both uploaded for this pass alone) are blended in the same
//!   pass, so previous positions for motion vectors cost no read of the cache
//!   (that read was a third of the pass, which is memory-bound), and
//!   on the frame after its last pose its row is marked settled (previous =
//!   current, a row write and no pass over its vertices, so a
//!   stopped pose stops moving in the velocity buffer). A frame with no
//!   change records nothing; no buffer or bind group is made unless the
//!   cache or a pool grows.
//! - **Shared poses.** Characters too small to tell apart show one pose
//!   together ([`ShownShared`]). Its vertices on a mesh are one range, skinned
//!   the first time an instance the frame wants shows it, from a palette
//!   uploaded for it alone; every instance that shows it points its row there,
//!   so a crowd costs a row a head and moving on to a pose the cache holds
//!   costs no pass. The range stays for a while when nobody shows it. It has
//!   no previous positions: at that size a pose's own motion is under a pixel,
//!   and the instance's comes from its transform. Rays follow a crowd's poses
//!   in turn ([`TRACED_CHANGES`]), and may be some frames behind what is drawn.
//! - **Virtual geometry.** An instance drawn as clusters is posed where it is
//!   drawn, from its matrices in [`helio_mesh_api::SKIN_POSES`]
//!   (`crate::pose_table`, which the cache fills with what each instance
//!   shows). Its vertices here are what shadows, rays and the other drawers
//!   read, at the level of detail the mesh shows.
//! - **What it scales with.** Memory: 32 bytes a vertex of every resident
//!   skinned instance with a pose of its own, and of every shared pose; the
//!   vertices are those of the level of detail the mesh shows. Compute: the
//!   vertices of what is posed this frame. CPU: the skinned instances (whether
//!   the frame sees each, and how large, which the mesh is told:
//!   [`SkeletalMeshComponent::drawn_as`]).
//! - **What is skinned.** What the camera frames or rays trace ([`SkinView`]),
//!   and what only its shadow shows: while a skinned instance is out of view,
//!   the meshes' shadow cull lists every movable skinned caster and marks the
//!   ones whose bounds reach a live shadow face
//!   ([`helio_mesh_api::SKIN_SHADOW_REACH`], the same per-face test that
//!   dirties and culls cached faces), and the cache reads that back a few
//!   frames later, so a shadow entering reach lags by those frames. A pose
//!   posed for a shadow bumps the row's `pose`, which redraws the cached
//!   faces it is on; an unchanged pose redraws nothing. Without skinned
//!   meshes nothing is asked, copied or mapped.
//! - **When it is full** (one storage binding's worth), what the camera frames
//!   or rays trace wins: it takes the ranges of shared poses nobody shows,
//!   then of instances nothing wants, then of shadow-only ones. A shadow-only
//!   instance takes only unwanted ranges.
//!   An instance with no range draws, and casts the shadow of, its rest pose
//!   until a range frees.
//!
//! How others do it: another engine's GPU skin cache (required by its ray tracing)
//! writes each skinned primitive's positions and tangents once a frame in
//! compute and keeps the previous frame's positions for velocity; the
//! raster and the ray-tracing geometry both read it. Frostbite and Decima
//! pre-skin in compute as well. another engine sizes its cache with a memory budget
//! and falls back to vertex-shader skinning past it (a second skinning path);
//! this cache has one path, and what bounds its memory is the skinned meshes'
//! level of detail and the poses a crowd shares.

use std::hash::Hasher;
use std::sync::{Arc, Mutex};

use helio_component::skinning::SharedPose;
use helio_core::{BufferHandle, BufferKey};
use helio_mesh_api::{SkinCacheRow, SkinReachEntry, SkinReachHeader, SkinnedVertex};
use pulsar_scenedb::gpu::SceneGpuStore;
use pulsar_scenedb::{
    ChangeCursor, ChangeRead, ComponentChange, ComponentChangeKind, Entity, World,
};
use rayon::prelude::*;
// As the ray-traced scene's: entities by the ten thousand a frame.
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};

use crate::components::{ShownShared, SkeletalMeshComponent, shared_palette};
use crate::pose_table::{PoseTable, Wanted};

/// Lanes of a workgroup of the skin pass (`LANES` in `skin_cache.wgsl`).
const LANES: u32 = 64;
/// Workgroups a dispatch row holds (the device limit every backend has).
const GROUPS_X: u32 = 65_535;
/// Vertices the cache holds before its first growth, and the least it
/// shrinks to.
const INITIAL_VERTICES: u32 = 1 << 14;
/// Frames an instance stays resident while nothing wants it (off-screen,
/// outside the traced range and every shadow face): a character that turns out of view and back
/// keeps its range; one left behind gives it back.
const EVICT_FRAMES: u32 = 300;
/// Frames the range of a shared pose is kept while nobody shows it.
const SHARED_KEPT: u64 = 300;
/// Instances whose shared pose changes for rays in a frame, about.
const TRACED_CHANGES: u64 = 100;
/// Marks a job whose range [`SkinCache::shrink`] has moved already.
const MOVED: u32 = 1 << 31;
const JOB_BYTES: u64 = std::mem::size_of::<SkinJob>() as u64;
const JOINT_BYTES: u64 = std::mem::size_of::<[[f32; 4]; 4]>() as u64;
const VERTEX_BYTES: u64 = std::mem::size_of::<SkinnedVertex>() as u64;
const ROW_BYTES: u64 = std::mem::size_of::<SkinCacheRow>() as u64;
const REACH_HEADER_BYTES: u64 = std::mem::size_of::<SkinReachHeader>() as u64;
const REACH_ENTRY_BYTES: u64 = std::mem::size_of::<SkinReachEntry>() as u64;

/// A job of the skin pass (`SkinJob` in `skin_cache.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct SkinJob {
    mesh_vertex: u32,
    skin_vertex: u32,
    palette: u32,
    joints: u32,
    cache: u32,
    count: u32,
    mode: u32,
    first_group: u32,
}

/// The skin pass's frame (`SkinFrame` in `skin_cache.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct SkinFrame {
    jobs: u32,
    groups: u32,
    groups_x: u32,
    _pad: u32,
}

/// `SKIN_FRESH`, `SKIN_POSE` in `skin_cache.wgsl`.
const FRESH: u32 = 0;
const POSE: u32 = 1;

/// A resident skinned instance as the ray-traced scene reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SkinnedInstance {
    /// Its first vertex in the cache, and their count.
    pub cache_vertex: u32,
    pub vertex_count: u32,
    /// Its first vertex in the mesh pool (UVs; the tracer's rows).
    pub mesh_vertex: u32,
    /// Changes whenever the skin pass wrote new positions (a BLAS refits).
    pub revision: u64,
    /// The number of the shared pose range it is in, with every other
    /// instance that shows the same.
    pub shared: Option<u64>,
}

struct Entry {
    cache: u32,
    count: u32,
    mesh_vertex: u32,
    skin_vertex: u32,
    palette_hash: u64,
    revision: u64,
    /// The frame it was last posed in.
    posed: u64,
    /// Its pose stopped: its row says previous = current.
    settled: bool,
}

/// The range of one shared pose on one mesh, written once.
struct Shared {
    /// Never another range's.
    serial: u64,
    cache: u32,
    count: u32,
    mesh_vertex: u32,
    /// The frame it was last shown or traced in.
    used: u64,
}

/// A mesh's geometry and a shared pose.
type SharedKey = (u128, u64);

/// An instance that shows a shared pose.
struct Follow {
    key: SharedKey,
    /// The one rays see: it follows `key` a little later.
    traced: SharedKey,
}

/// First-fit ranges of the cache's vertices.
#[derive(Default)]
pub(crate) struct Ranges {
    /// Free `(start, len)`, sorted, never adjacent.
    free: Vec<(u32, u32)>,
}

impl Ranges {
    pub(crate) fn take(&mut self, len: u32) -> Option<u32> {
        let at = self.free.iter().position(|&(_, l)| l >= len)?;
        let (start, l) = self.free[at];
        if l == len {
            self.free.remove(at);
        } else {
            self.free[at] = (start + len, l - len);
        }
        Some(start)
    }

    pub(crate) fn give(&mut self, start: u32, len: u32) {
        let at = self.free.partition_point(|&(s, _)| s < start);
        self.free.insert(at, (start, len));
        // Merge with the next, then the previous.
        if at + 1 < self.free.len() && start + len == self.free[at + 1].0 {
            self.free[at].1 += self.free[at + 1].1;
            self.free.remove(at + 1);
        }
        if at > 0 && self.free[at - 1].0 + self.free[at - 1].1 == start {
            self.free[at - 1].1 += self.free[at].1;
            self.free.remove(at);
        }
    }
}

/// What the frame sees: the cache skins the instances it wants (in the
/// camera's frustum, or within the ray-traced scene's culling criterion),
/// and those whose shadows it shows (the shadow cull's answer).
#[derive(Clone, Copy, Debug)]
pub struct SkinView {
    /// The eye, in world space.
    pub eye: glam::DVec3,
    /// The camera's view-projection relative to the eye
    /// (`helio::Camera::view_proj_in(eye)`).
    pub view_proj: glam::Mat4,
    /// The ray-traced scene's culling criterion.
    pub rays: helio_pass_mesh_rays::RayTracingSettings,
}

impl SkinView {
    /// Whether the ray-tracing culling keeps the sphere.
    fn traces(&self, center: glam::DVec3, radius: f64) -> bool {
        self.rays.traces(center.distance(self.eye), radius, 1.0)
    }

    /// Whether the sphere is inside the frustum's four side planes (one behind
    /// the eye fails one).
    fn frames(&self, center: glam::DVec3, radius: f64) -> bool {
        let c = (center - self.eye).as_vec3().extend(1.0);
        let m = self.view_proj;
        let row = |i: usize| glam::Vec4::new(m.x_axis[i], m.y_axis[i], m.z_axis[i], m.w_axis[i]);
        let (x, y, w) = (row(0), row(1), row(3));
        [w + x, w - x, w + y, w - y].iter().all(|plane| {
            let n = plane.truncate().length();
            plane.dot(c) >= -(radius as f32) * n
        })
    }

    /// How much of the view's height the sphere spans, wherever it is.
    fn span(&self, center: glam::DVec3, radius: f64) -> f32 {
        let row = |i: usize| {
            let m = self.view_proj;
            glam::Vec3::new(m.x_axis[i], m.y_axis[i], m.z_axis[i]).length()
        };
        let distance = center.distance(self.eye).max(radius).max(1e-6) as f32;
        // An orthographic view divides by nothing.
        let depth = if row(3) > 0.0 { distance } else { 1.0 };
        radius as f32 * row(1) / depth
    }
}

/// A skinned instance the cache knows, resident or not.
#[derive(Default)]
struct Known {
    /// Its component changed and it is not posed from it yet (it was not
    /// wanted, or its mesh was not mirrored).
    pending: bool,
    /// Its pose changed while nothing wanted it: posed fresh (no motion)
    /// when it is wanted, its previous pose being stale.
    missed: bool,
    /// Frames nothing has wanted it.
    unwanted: u32,
    /// It has no mesh to skin (until its component changes).
    idle: bool,
}

/// Residents whose range another instance may take when the cache is full.
#[derive(Default)]
struct Victims {
    /// Nothing wants them, the longest unwanted last (taken first).
    idle: Vec<(u32, Entity)>,
    /// Only their shadow shows: taken for a visible instance alone.
    shadow: Vec<Entity>,
}

/// Where the reach buffer's readback is.
enum ReachRead {
    Idle,
    /// The copy is recorded; mapped on the next update, once submitted.
    Copied,
    Mapping(Arc<Mutex<Option<bool>>>),
}

/// What the cache did this frame, for the ray-traced scene.
#[derive(Default)]
pub struct SkinCacheFrame {
    /// Instances whose cache range or mesh range changed (their ray rows and
    /// BLAS must follow), or that left the cache.
    pub moved: Vec<Entity>,
}

fn pool_vertices(device: &wgpu::Device, len: u32) -> wgpu::Buffer {
    helio_mesh_api::identity_buffer(device, "Mesh pool vertices", len)
}

/// The cache's buffers as the frame's scene buffers
/// ([`helio_mesh_api::SKIN_CACHE`], [`helio_mesh_api::SKIN_CACHE_ROWS`],
/// [`helio_mesh_api::MESH_POOL_VERTICES`]),
/// shared with the derivation that publishes them ([`SkinCacheBuffers`]).
type Published = Arc<Mutex<Vec<(BufferKey, BufferHandle)>>>;

/// The skin cache of one renderer; see the module docs.
pub struct SkinCache {
    device: Arc<wgpu::Device>,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    cache: wgpu::Buffer,
    capacity: u32,
    used: u32,
    ranges: Ranges,
    rows: wgpu::Buffer,
    /// What `rows` holds, and the part of it not uploaded yet.
    row_values: Vec<SkinCacheRow>,
    rows_stale: Option<(u32, u32)>,
    cache_usage: wgpu::BufferUsages,
    /// [`helio_mesh_api::MESH_POOL_VERTICES`].
    pool_vertices: wgpu::Buffer,
    entries: HashMap<Entity, Entry>,
    cursor: Option<ChangeCursor>,
    changes: Vec<ComponentChange>,
    /// Instances posed last frame.
    posed_last: Vec<Entity>,
    /// Every skinned instance the journal has shown, resident or not.
    known: HashMap<Entity, Known>,
    /// The shared poses it holds, and who shows them.
    shared: HashMap<SharedKey, Shared>,
    serials: HashMap<u64, SharedKey>,
    follows: HashMap<Entity, Follow>,
    serial: u64,
    /// What this frame skins, and the palettes it does it from: uploaded
    /// together, so an instance's pose costs its matrices and no write of its
    /// own.
    jobs: Vec<SkinJob>,
    joints: Vec<[[f32; 4]; 4]>,
    pass: SkinPass,
    /// The poses of those drawn as virtual geometry, while any may be.
    poses: PoseTable,
    clusters: bool,
    frame: u64,
    epoch: u64,
    generation: u64,
    published: Published,
    /// The reach buffer ([`helio_mesh_api::SKIN_SHADOW_REACH`]), its
    /// entries, and its readback.
    reach: wgpu::Buffer,
    reach_entries: u32,
    reach_staging: Option<wgpu::Buffer>,
    reach_read: ReachRead,
    /// Whether the head asks the shadow cull.
    reach_asked: bool,
    /// Instance rows the last answer found on a shadow face.
    reached: HashSet<u32>,
    /// The most vertices the cache holds (under the device's binding limit).
    vertex_limit: u32,
    warned_full: bool,
    // This frame's counts.
    updated: u64,
    vertices: u64,
}

impl SkinCache {
    pub fn new(device: Arc<wgpu::Device>) -> Self {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Skin cache"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, read),
                entry(2, read),
                entry(3, read),
                entry(4, read),
                entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let module = helio_core::shader::module_with(
            &device,
            "Skin cache",
            helio_core::include_wgsl!("skin_cache.wgsl"),
            &[
                helio_mesh_api::DRAW_ROWS_SNIPPET,
                helio_mesh_api::SKINNING_SNIPPET,
                helio_frame_api::rays::stream::SNIPPET,
            ],
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Skin cache"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Skin cache"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("skin"),
            compilation_options: Default::default(),
            cache: None,
        });
        // The deforming BLASes build from the cache directly.
        let mut cache_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        if device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
        {
            cache_usage |= wgpu::BufferUsages::BLAS_INPUT;
        }
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let cache = buffer(
            "Skin cache",
            u64::from(INITIAL_VERTICES) * VERTEX_BYTES,
            cache_usage,
        );
        let rows = buffer(
            "Skin cache rows",
            64 * ROW_BYTES,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );
        let pass = SkinPass::new(&device);
        let poses = PoseTable::new(&device.limits());
        let reach = reach_buffer(&device, 1);
        let pool_vertices = pool_vertices(&device, INITIAL_VERTICES);
        let this = Self {
            device,
            pipeline,
            layout,
            cache,
            capacity: INITIAL_VERTICES,
            used: 0,
            ranges: Ranges {
                free: vec![(0, INITIAL_VERTICES)],
            },
            rows,
            row_values: vec![SkinCacheRow::default(); 64],
            rows_stale: None,
            cache_usage,
            pool_vertices,
            entries: HashMap::default(),
            cursor: None,
            changes: Vec::new(),
            posed_last: Vec::new(),
            known: HashMap::default(),
            shared: HashMap::default(),
            serials: HashMap::default(),
            follows: HashMap::default(),
            serial: 0,
            jobs: Vec::new(),
            joints: Vec::new(),
            pass,
            poses,
            clusters: false,
            frame: 0,
            epoch: 0,
            generation: 0,
            published: Arc::new(Mutex::new(Vec::new())),
            reach,
            reach_entries: 1,
            reach_staging: None,
            reach_read: ReachRead::Idle,
            reach_asked: false,
            reached: HashSet::default(),
            vertex_limit: u32::MAX,
            warned_full: false,
            updated: 0,
            vertices: 0,
        };
        this.publish();
        this
    }

    /// Hold at most `vertices` (under the device's binding limit): what the
    /// tests fill.
    #[doc(hidden)]
    pub fn set_vertex_limit(&mut self, vertices: u32) {
        self.vertex_limit = vertices;
        if self.entries.is_empty() {
            self.capacity = INITIAL_VERTICES.min(vertices);
            self.ranges = Ranges {
                free: vec![(0, self.capacity)],
            };
        }
    }

    /// Whether the renderer draws virtual geometry: the instances that ask for it are posed for
    /// it too ([`helio_mesh_api::SKIN_POSES`]).
    pub fn set_clusters(&mut self, clusters: bool) {
        self.clusters = clusters;
    }

    /// The reach buffer the shadow cull fills.
    pub fn reach_buffer(&self) -> &wgpu::Buffer {
        &self.reach
    }

    /// The derivation that publishes the cache's buffers into each frame's
    /// scene buffers (where the drawers resolve them by key).
    pub fn derivation(&self) -> SkinCacheBuffers {
        SkinCacheBuffers(self.published.clone())
    }

    /// The cache's vertices (what deforming BLASes build from and the
    /// meshes' tracer reads skinned triangles from).
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.cache
    }

    /// The numbers of the mesh pool's vertices the drawers read
    /// ([`helio_mesh_api::MESH_POOL_VERTICES`]).
    pub fn pool_vertices(&self) -> &wgpu::Buffer {
        &self.pool_vertices
    }

    /// The instance table ([`SkinCacheRow`] by entity row).
    pub fn rows(&self) -> &wgpu::Buffer {
        &self.rows
    }

    /// The poses of the instances drawn as virtual geometry ([`helio_mesh_api::SKIN_POSES`]),
    /// once one was shown.
    pub fn poses(&self) -> Option<BufferHandle> {
        self.poses.handle()
    }

    /// `entity`'s range, if the cache holds it.
    pub fn instance(&self, entity: Entity) -> Option<SkinnedInstance> {
        if let Some(follow) = self.follows.get(&entity) {
            return self.shared.get(&follow.traced).map(Shared::instance);
        }
        self.entries.get(&entity).map(|e| SkinnedInstance {
            cache_vertex: e.cache,
            vertex_count: e.count,
            mesh_vertex: e.mesh_vertex,
            revision: e.revision,
            shared: None,
        })
    }

    /// Where the shared pose numbered `serial` is; `None` once it was let go.
    pub fn shared_pose(&self, serial: u64) -> Option<SkinnedInstance> {
        let key = self.serials.get(&serial)?;
        self.shared.get(key).map(Shared::instance)
    }

    /// The ranges the cache holds: an instance's own, and shared poses.
    pub fn len(&self) -> usize {
        self.entries.len() + self.shared.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bring the cache up to date with `world` (after the GPU mirror's
    /// flush): skin the instances whose pose changed into `encoder`, settle
    /// those posed last frame and not this one. With a `view`, only the
    /// instances it frames or traces, or whose shadow the last
    /// reach answer found are skinned: one posed while unwanted is skinned the frame it is wanted again (with no motion that
    /// frame: its previous pose is stale), and one unwanted for
    /// [`EVICT_FRAMES`] gives its range back. Without one every instance is.
    pub fn update(
        &mut self,
        world: &World,
        view: Option<&SkinView>,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
    ) -> SkinCacheFrame {
        self.frame += 1;
        self.updated = 0;
        self.vertices = 0;
        self.jobs.clear();
        self.joints.clear();
        let mut out = SkinCacheFrame::default();
        let Some(mirror) = world.gpu_mirror() else {
            return out;
        };
        let store = mirror.store();
        self.read_reach();
        let mut dirty = Vec::new();
        let complete = match self.cursor.as_mut() {
            Some(cursor) => {
                self.changes.clear();
                world.read_changes(cursor, &mut self.changes) == ChangeRead::Complete
            }
            None => false,
        };
        if complete {
            let changes = std::mem::take(&mut self.changes);
            for change in &changes {
                match change.kind {
                    ComponentChangeKind::Removed => {
                        self.known.remove(&change.entity);
                        self.poses.remove(change.entity);
                        if self.free(change.entity) | self.unfollow(change.entity) {
                            out.moved.push(change.entity);
                        }
                    }
                    _ => {
                        dirty.push(change.entity);
                    }
                }
            }
            self.changes = changes;
        } else {
            // First frame or a journal overflow: every instance, from a scan.
            self.cursor = Some(world.open_change_cursor::<SkeletalMeshComponent>());
            let alive: HashSet<Entity> = world
                .query::<&SkeletalMeshComponent>()
                .map(|(entity, _)| entity)
                .collect();
            let gone: Vec<Entity> = self
                .entries
                .keys()
                .chain(self.follows.keys())
                .copied()
                .filter(|e| !alive.contains(e))
                .collect();
            for entity in gone {
                self.free(entity);
                self.unfollow(entity);
                out.moved.push(entity);
            }
            self.known.retain(|entity, _| alive.contains(entity));
            self.poses.retain(|entity| alive.contains(&entity));
            dirty.extend(alive);
        }
        for entity in &dirty {
            let known = self.known.entry(*entity).or_default();
            known.pending = true;
            known.idle = false;
        }
        // Which instances the frame wants: every one it knows, a sphere test
        // each (a skinned instance costs its animation's CPU a frame anyway).
        let mut visible = Vec::new();
        let mut shadowed = Vec::new();
        let mut evict = Vec::new();
        let mut victims = Victims::default();
        // Instances only a shadow could show, and the entries the shadow cull
        // lists (one a section of every skinned instance).
        let (mut out_of_view, mut listed) = (0u32, 0u32);
        let mut sharing = Vec::new();
        let mut ended = Vec::new();
        let mut clustered = Vec::new();
        // Where each is and how large, on every core: a crowd is thousands.
        let instances: Vec<Entity> = self.known.keys().copied().collect();
        let looks: Vec<Look<'_>> = instances
            .par_iter()
            .map(|entity| look(world, view, *entity))
            .collect();
        for ((entity, known), look) in self.known.iter_mut().zip(looks) {
            let seen = look.seen;
            listed += look.sections;
            let casts = !seen && self.reached.contains(&entity.index());
            out_of_view += u32::from(!seen && !known.idle);
            if seen && look.clusters && self.clusters {
                let shared = look.shown;
                clustered.push(Wanted {
                    entity: *entity,
                    shared,
                });
            }
            if let Some(shown) = look.shown {
                if seen || casts {
                    sharing.push(Sharing {
                        entity: *entity,
                        seen,
                        geometry: look.geometry,
                        pose: shown,
                    });
                }
                // One of its own again starts where it is.
                known.pending = true;
                known.missed = true;
                known.idle = false;
                known.unwanted = 0;
                continue;
            }
            if self.follows.contains_key(entity) {
                ended.push(*entity);
            }
            let resident = self.entries.contains_key(entity);
            if seen || casts {
                known.unwanted = 0;
                if casts && resident {
                    victims.shadow.push(*entity);
                }
                if known.pending || (!known.idle && !resident) {
                    let item = (*entity, known.missed && resident);
                    if seen {
                        visible.push(item);
                    } else {
                        shadowed.push(item);
                    }
                    known.pending = false;
                    known.missed = false;
                }
            } else {
                known.missed |= known.pending;
                known.unwanted = known.unwanted.saturating_add(1);
                if resident {
                    if known.unwanted > EVICT_FRAMES {
                        evict.push(*entity);
                    } else {
                        victims.idle.push((known.unwanted, *entity));
                    }
                }
            }
        }
        for entity in evict.into_iter().chain(sharing.iter().map(|s| s.entity)) {
            if self.free(entity) {
                out.moved.push(entity);
            }
        }
        for entity in ended {
            self.unfollow(entity);
            out.moved.push(entity);
        }
        victims.idle.sort_unstable_by_key(|&(unwanted, _)| unwanted);
        // Those that show a shared pose are many and small: they go first,
        // since all of them together take the room of a few.
        sharing.sort_unstable_by_key(|s| !s.seen);
        self.show_shared(
            world,
            store,
            &sharing,
            &mut victims,
            &mut out.moved,
            encoder,
        );
        let mut posed = Vec::new();
        // Visible instances first: they win a full cache.
        let wanted = visible
            .into_iter()
            .map(|item| (item, true))
            .chain(shadowed.into_iter().map(|item| (item, false)));
        for ((entity, missed), seen) in wanted {
            let claim = Claim {
                seen,
                victims: &mut victims,
                moved: &mut out.moved,
            };
            // A pose that changed while unwanted has no previous pose to move
            // from: it is posed fresh.
            match self.pose(world, store, entity, encoder, missed, claim) {
                Pose::Unchanged => {}
                Pose::Posed { moved } => {
                    posed.push(entity);
                    if moved {
                        out.moved.push(entity);
                    }
                }
                Pose::Waiting => {
                    if let Some(known) = self.known.get_mut(&entity) {
                        known.pending = true;
                    }
                }
                Pose::Gone => {
                    if let Some(known) = self.known.get_mut(&entity) {
                        known.idle = true;
                    }
                    if self.free(entity) {
                        out.moved.push(entity);
                    }
                }
            }
        }
        if self.clusters {
            let changed = if clustered.is_empty() {
                &[]
            } else {
                &dirty[..]
            };
            let changed: HashSet<Entity> = changed.iter().copied().collect();
            self.poses.show(world, &clustered, &changed);
            self.poses.upload(&self.device, queue);
        }
        self.ask_reach(out_of_view > 0, listed, queue, encoder);
        // Posed last frame and not this one: settled (its row says the
        // previous position is the current one; no pass over its vertices).
        let posed_now: HashSet<Entity> = posed.iter().copied().collect();
        for entity in std::mem::take(&mut self.posed_last) {
            if posed_now.contains(&entity) {
                continue;
            }
            if let Some(e) = self.entries.get_mut(&entity) {
                e.settled = true;
                let row = SkinCacheRow {
                    offset: e.cache.wrapping_sub(e.mesh_vertex),
                    resident: 1,
                    pose: e.revision as u32,
                    settled: 1,
                };
                self.write_row(entity.index(), row);
            }
        }
        self.posed_last = posed;
        self.shrink(encoder, &mut out);
        self.upload_rows(queue);
        self.number_pool_vertices();
        self.dispatch(store, queue, encoder);
        self.publish();
        out
    }

    /// Take the shadow cull's answer, if its readback is in. Never waits.
    fn read_reach(&mut self) {
        match std::mem::replace(&mut self.reach_read, ReachRead::Idle) {
            ReachRead::Idle => return,
            ReachRead::Copied => {
                let done = Arc::new(Mutex::new(None));
                let Some(staging) = &self.reach_staging else {
                    return;
                };
                let signal = done.clone();
                staging
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |result| {
                        *signal.lock().expect("skin reach map") = Some(result.is_ok());
                    });
                self.reach_read = ReachRead::Mapping(done);
            }
            mapping => self.reach_read = mapping,
        }
        let _ = self.device.poll(wgpu::PollType::Poll);
        let ReachRead::Mapping(done) = &self.reach_read else {
            return;
        };
        let Some(ok) = *done.lock().expect("skin reach map") else {
            return;
        };
        self.reach_read = ReachRead::Idle;
        let Some(staging) = self.reach_staging.as_ref().filter(|_| ok) else {
            return;
        };
        if let Ok(data) = staging.slice(..).get_mapped_range() {
            let (head, entries) = data.split_at(REACH_HEADER_BYTES as usize);
            let head: SkinReachHeader = bytemuck::pod_read_unaligned(head);
            self.reached = entries
                .chunks_exact(REACH_ENTRY_BYTES as usize)
                .take(head.count as usize)
                .map(bytemuck::pod_read_unaligned::<SkinReachEntry>)
                .filter(|entry| entry.hit != 0)
                .map(|entry| entry.mesh_id)
                .collect();
        }
        staging.unmap();
    }

    /// Ask the shadow cull which skinned casters reach a shadow face while
    /// `ask` (an instance is out of view), with room for `listed` of them,
    /// and copy its last answer out. The copy is recorded before the frame's
    /// cull overwrites it.
    fn ask_reach(
        &mut self,
        ask: bool,
        listed: u32,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        if ask && listed > self.reach_entries {
            self.reach_entries = listed.next_power_of_two();
            self.reach = reach_buffer(&self.device, self.reach_entries);
            self.reach_staging = None;
            self.reach_read = ReachRead::Idle;
            self.reach_asked = false;
            self.epoch += 1;
        }
        if ask != self.reach_asked {
            self.reach_asked = ask;
            queue.write_buffer(&self.reach, 0, bytemuck::bytes_of(&u32::from(ask)));
        }
        if !ask {
            self.reached.clear();
            return;
        }
        if !matches!(self.reach_read, ReachRead::Idle) {
            return;
        }
        let size = self.reach.size();
        let staging = self.reach_staging.get_or_insert_with(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Skin shadow reach readback"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        encoder.copy_buffer_to_buffer(&self.reach, 0, staging, 0, size);
        // `count`: a frame without a shadow cull answers with none.
        encoder.clear_buffer(&self.reach, 4, Some(4));
        self.reach_read = ReachRead::Copied;
    }

    /// Pose `entity` from its component, if its palette or mesh changed.
    #[allow(clippy::too_many_arguments)] // The frame's state, passed down once.
    fn pose(
        &mut self,
        world: &World,
        store: &SceneGpuStore,
        entity: Entity,
        encoder: &mut wgpu::CommandEncoder,
        fresh: bool,
        claim: Claim<'_>,
    ) -> Pose {
        let Some(mesh) = world.get::<SkeletalMeshComponent>(entity) else {
            return Pose::Gone;
        };
        if mesh.vertices.is_empty() || mesh.bone_palette.is_empty() {
            return Pose::Gone;
        }
        let row = entity.index();
        let (Some(vertices), Some(skin)) = (
            SkeletalMeshComponent::vertices_gpu_handle(store, row),
            SkeletalMeshComponent::skin_vertices_gpu_handle(store, row),
        ) else {
            return Pose::Waiting;
        };
        let count = mesh.vertices.len() as u32;
        if vertices.count != count || skin.count != count {
            return Pose::Waiting;
        }
        let hash = {
            let mut h = twox_hash::XxHash3_64::default();
            h.write(bytemuck::cast_slice(&mesh.bone_palette));
            h.finish()
        };
        let (moved, mode) = match self.entries.get(&entity) {
            Some(e)
                if e.count == count
                    && e.mesh_vertex == vertices.offset
                    && e.skin_vertex == skin.offset
                    && e.palette_hash == hash =>
            {
                return Pose::Unchanged;
            }
            Some(e) if e.count == count => (
                e.mesh_vertex != vertices.offset,
                // A pose it did not move to from another has no motion.
                if fresh || mesh.previous_palette.is_empty() {
                    FRESH
                } else {
                    POSE
                },
            ),
            Some(_) => {
                self.free(entity);
                (true, FRESH)
            }
            None => (true, FRESH),
        };
        if !self.entries.contains_key(&entity) {
            let Some(cache) = self.claim(count, claim, encoder) else {
                return Pose::Waiting;
            };
            self.entries.insert(
                entity,
                Entry {
                    cache,
                    count,
                    mesh_vertex: vertices.offset,
                    skin_vertex: skin.offset,
                    palette_hash: hash,
                    revision: 0,
                    posed: 0,
                    settled: false,
                },
            );
        }
        let frame = self.frame;
        let e = self.entries.get_mut(&entity).expect("held");
        e.mesh_vertex = vertices.offset;
        e.skin_vertex = skin.offset;
        e.palette_hash = hash;
        e.revision += 1;
        e.posed = frame;
        e.settled = false;
        let (cache, count, mesh_vertex) = (e.cache, e.count, e.mesh_vertex);
        self.jobs.push(SkinJob {
            mesh_vertex,
            skin_vertex: skin.offset,
            palette: self.joints.len() as u32,
            joints: mesh.bone_palette.len() as u32,
            cache,
            count,
            mode,
            first_group: 0,
        });
        self.joints.extend_from_slice(&mesh.bone_palette);
        if mode == POSE {
            self.joints.extend_from_slice(&mesh.previous_palette);
        }
        self.updated += 1;
        self.vertices += u64::from(count);
        // The row on every pose: its `pose` is what caches of rendered
        // results (shadow pages) key a skinned caster on.
        let pose = self.entries[&entity].revision as u32;
        self.write_row(
            row,
            SkinCacheRow {
                offset: cache.wrapping_sub(mesh_vertex),
                resident: 1,
                pose,
                settled: 0,
            },
        );
        Pose::Posed { moved }
    }

    /// Repack the cache into a smaller buffer once a quarter of it is used
    /// (never below [`INITIAL_VERTICES`]): every resident range moves (its
    /// rows are rewritten and the ray-traced scene follows, `out.moved`).
    fn shrink(&mut self, encoder: &mut wgpu::CommandEncoder, out: &mut SkinCacheFrame) {
        if self.capacity <= INITIAL_VERTICES || self.used.saturating_mul(4) >= self.capacity {
            return;
        }
        let capacity = (self.used.max(1) * 2)
            .next_power_of_two()
            .max(INITIAL_VERTICES);
        if capacity >= self.capacity {
            return;
        }
        let packed = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Skin cache"),
            size: u64::from(capacity) * VERTEX_BYTES,
            usage: self.cache_usage,
            mapped_at_creation: false,
        });
        let own = self.entries.values_mut().map(|e| (&mut e.cache, e.count));
        let shared = self.shared.values_mut().map(|s| (&mut s.cache, s.count));
        let mut held: Vec<(&mut u32, u32)> = own.chain(shared).collect();
        held.sort_unstable_by_key(|(cache, _)| **cache);
        let mut at = 0u32;
        for (cache, count) in held {
            encoder.copy_buffer_to_buffer(
                &self.cache,
                u64::from(*cache) * VERTEX_BYTES,
                &packed,
                u64::from(at) * VERTEX_BYTES,
                u64::from(count) * VERTEX_BYTES,
            );
            // This frame's jobs were for where it was.
            (self.jobs.iter_mut())
                .filter(|job| job.cache == *cache && job.count & MOVED == 0)
                .for_each(|job| (job.cache, job.count) = (at, job.count | MOVED));
            *cache = at;
            at += count;
        }
        for job in &mut self.jobs {
            job.count &= !MOVED;
        }
        let mut rows = Vec::new();
        for (entity, e) in &mut self.entries {
            e.revision += 1;
            rows.push((
                entity.index(),
                SkinCacheRow {
                    offset: e.cache.wrapping_sub(e.mesh_vertex),
                    resident: 1,
                    pose: e.revision as u32,
                    settled: u32::from(e.settled),
                },
            ));
            out.moved.push(*entity);
        }
        for (entity, follow) in &self.follows {
            if let Some(shared) = self.shared.get(&follow.key) {
                rows.push((entity.index(), shared.row()));
            }
            out.moved.push(*entity);
        }
        for (row, value) in rows {
            self.write_row(row, value);
        }
        self.cache = packed;
        self.capacity = capacity;
        self.ranges = Ranges {
            free: (at < capacity)
                .then_some((at, capacity - at))
                .into_iter()
                .collect(),
        };
        self.epoch += 1;
    }

    /// Drop `entity`'s range; whether it held one.
    fn free(&mut self, entity: Entity) -> bool {
        let Some(e) = self.entries.remove(&entity) else {
            return false;
        };
        self.ranges.give(e.cache, e.count);
        self.used -= e.count;
        self.write_row(entity.index(), SkinCacheRow::default());
        true
    }

    /// `entity` shows no shared pose any more; whether it did.
    fn unfollow(&mut self, entity: Entity) -> bool {
        let followed = self.follows.remove(&entity).is_some();
        if followed {
            self.write_row(entity.index(), SkinCacheRow::default());
        }
        followed
    }

    /// Point each of `sharing` at the range of the pose it shows, skinning the
    /// poses nobody has shown yet. A pose nobody has shown for a while gives
    /// its range back.
    fn show_shared(
        &mut self,
        world: &World,
        store: &SceneGpuStore,
        sharing: &[Sharing<'_>],
        victims: &mut Victims,
        moved: &mut Vec<Entity>,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        // Rays see a crowd's poses change in turn: each change is a mesh of
        // theirs to look at again.
        let turns = (sharing.len() as u64).div_ceil(TRACED_CHANGES);
        for &Sharing {
            entity,
            seen,
            geometry,
            pose,
        } in sharing
        {
            let key = (geometry, pose.id());
            if !self.shared.contains_key(&key) {
                let Some(mesh) = world.get::<SkeletalMeshComponent>(entity) else {
                    continue;
                };
                let claim = Claim {
                    seen,
                    victims,
                    moved,
                };
                if !self.skin_shared(world, store, entity, mesh, pose, claim, encoder) {
                    // It shows the one before for as long as that is held.
                    if let Some(before) = self.follows.get(&entity)
                        && let Some(shared) = self.shared.get_mut(&before.key)
                    {
                        shared.used = self.frame;
                    }
                    continue;
                }
            }
            let shared = self.shared.get_mut(&key).expect("held or made above");
            shared.used = self.frame;
            let row = shared.row();
            let turn = (self.frame + u64::from(entity.index())).is_multiple_of(turns.max(1));
            let (changed, traced) = match self.follows.get(&entity) {
                None => (true, None),
                Some(f) => (f.key != key, Some(f.traced)),
            };
            let kept = traced.filter(|t| !turn && t.0 == key.0 && self.shared.contains_key(t));
            let traced_now = kept.unwrap_or(key);
            if let Some(shared) = self.shared.get_mut(&traced_now) {
                shared.used = self.frame;
            }
            if traced != Some(traced_now) {
                moved.push(entity);
            }
            if changed || traced != Some(traced_now) {
                let traced = traced_now;
                self.follows.insert(entity, Follow { key, traced });
            }
            if changed {
                self.write_row(entity.index(), row);
            }
        }
        self.drop_shared(SHARED_KEPT);
    }

    /// Give back the ranges of shared poses not shown for `frames`; whether
    /// there were any. Who still points at one (out of view since) draws its
    /// rest pose until it is seen again.
    fn drop_shared(&mut self, frames: u64) -> bool {
        let (frame, ranges, used) = (self.frame, &mut self.ranges, &mut self.used);
        let serials = &mut self.serials;
        let before = self.shared.len();
        self.shared.retain(|_, shared| {
            let keep = shared.used + frames >= frame;
            if !keep {
                ranges.give(shared.cache, shared.count);
                *used -= shared.count;
                serials.remove(&shared.serial);
            }
            keep
        });
        if self.shared.len() == before {
            return false;
        }
        let gone: Vec<Entity> = self
            .follows
            .iter()
            .filter(|(_, follow)| !self.shared.contains_key(&follow.key))
            .map(|(entity, _)| *entity)
            .collect();
        for entity in gone {
            self.unfollow(entity);
        }
        true
    }

    /// Skin `pose` on `mesh`, for every instance that shows it. False while
    /// the mesh is not mirrored yet, or there is no room.
    #[allow(clippy::too_many_arguments)] // The frame's state, passed down once.
    fn skin_shared(
        &mut self,
        world: &World,
        store: &SceneGpuStore,
        entity: Entity,
        mesh: &SkeletalMeshComponent,
        pose: &Arc<SharedPose>,
        claim: Claim<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> bool {
        let row = entity.index();
        let (Some(vertices), Some(skin)) = (
            SkeletalMeshComponent::vertices_gpu_handle(store, row),
            SkeletalMeshComponent::skin_vertices_gpu_handle(store, row),
        ) else {
            return false;
        };
        let count = mesh.vertices.len() as u32;
        if count == 0 || vertices.count != count || skin.count != count {
            return false;
        }
        let Some(palette) = shared_palette(world, mesh, pose) else {
            return false;
        };
        let Some(cache) = self.claim(count, claim, encoder) else {
            return false;
        };
        self.serial += 1;
        let key = (mesh.geometry_key.0, pose.id());
        self.serials.insert(self.serial, key);
        self.shared.insert(
            key,
            Shared {
                serial: self.serial,
                cache,
                count,
                mesh_vertex: vertices.offset,
                used: self.frame,
            },
        );
        self.jobs.push(SkinJob {
            mesh_vertex: vertices.offset,
            skin_vertex: skin.offset,
            palette: self.joints.len() as u32,
            joints: palette.joints.len() as u32,
            cache,
            count,
            mode: FRESH,
            first_group: 0,
        });
        self.joints.extend_from_slice(&palette.joints);
        self.updated += 1;
        self.vertices += u64::from(count);
        true
    }

    /// A range of `count` vertices for an instance the camera frames or rays
    /// trace (`claim.seen`), or for its shadow alone: a full cache gives up
    /// unwanted ranges first, then, to a seen instance, shadow-only ones.
    fn claim(
        &mut self,
        count: u32,
        claim: Claim<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Option<u32> {
        loop {
            if let Some(at) = self.allocate(count, encoder) {
                return Some(at);
            }
            // Shared poses are kept for whoever comes by: not when full.
            if self.drop_shared(1) {
                continue;
            }
            let victim = (u64::from(count) <= self.limit())
                .then(|| {
                    let idle = claim.victims.idle.pop().map(|(_, entity)| entity);
                    idle.or_else(|| claim.seen.then(|| claim.victims.shadow.pop()).flatten())
                })
                .flatten();
            let Some(victim) = victim else {
                // A shadow-only loser is expected under a full cache.
                if claim.seen && !self.warned_full {
                    self.warned_full = true;
                    tracing::warn!(
                        "Meshes: the skin cache cannot hold {count} more vertices; a skinned mesh in view draws its rest pose"
                    );
                }
                return None;
            };
            if self.free(victim) {
                claim.moved.push(victim);
            }
        }
    }

    /// The most vertices the cache may hold.
    fn limit(&self) -> u64 {
        (self.device.limits().max_storage_buffer_binding_size / VERTEX_BYTES)
            .min(u64::from(self.vertex_limit))
    }

    /// A range of `count` vertices, growing the cache (its contents copied
    /// in `encoder`) when none is free.
    fn allocate(&mut self, count: u32, encoder: &mut wgpu::CommandEncoder) -> Option<u32> {
        if let Some(at) = self.ranges.take(count) {
            self.used += count;
            return Some(at);
        }
        let needed = u64::from(self.used) + u64::from(count);
        let limit = self.limit();
        if needed > limit {
            return None;
        }
        let capacity =
            (needed.next_power_of_two().max(u64::from(self.capacity) * 2)).min(limit) as u32;
        // At the limit and fragmented: no buffer to grow into.
        if capacity <= self.capacity {
            return None;
        }
        let grown = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Skin cache"),
            size: u64::from(capacity) * VERTEX_BYTES,
            usage: self.cache_usage,
            mapped_at_creation: false,
        });
        let held = u64::from(self.capacity) * VERTEX_BYTES;
        encoder.copy_buffer_to_buffer(&self.cache, 0, &grown, 0, held);
        self.ranges.give(self.capacity, capacity - self.capacity);
        self.capacity = capacity;
        self.cache = grown;
        self.epoch += 1;
        let at = self.ranges.take(count)?;
        self.used += count;
        Some(at)
    }

    /// Number the mesh pool's vertices up to the end of what this frame skins.
    fn number_pool_vertices(&mut self) {
        let jobs = self.jobs.iter();
        let end = jobs.map(|job| job.mesh_vertex + job.count).max();
        let end = end.unwrap_or(0);
        if u64::from(end) * 4 > self.pool_vertices.size() {
            self.pool_vertices = pool_vertices(&self.device, end.next_power_of_two());
            self.epoch += 1;
        }
    }

    /// Set instance table row `row`; [`Self::upload_rows`] brings it to the
    /// GPU.
    fn write_row(&mut self, row: u32, value: SkinCacheRow) {
        let at = row as usize;
        if at >= self.row_values.len() {
            let capacity = (at + 1).next_power_of_two();
            self.row_values.resize(capacity, SkinCacheRow::default());
        }
        self.row_values[at] = value;
        let (first, last) = self.rows_stale.unwrap_or((row, row));
        self.rows_stale = Some((first.min(row), last.max(row)));
    }

    /// Upload the rows written this frame, as one range.
    fn upload_rows(&mut self, queue: &wgpu::Queue) {
        let Some((mut first, mut last)) = self.rows_stale.take() else {
            return;
        };
        let bytes = self.row_values.len() as u64 * ROW_BYTES;
        if self.rows.size() < bytes {
            self.rows = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Skin cache rows"),
                size: bytes,
                usage: self.rows.usage(),
                mapped_at_creation: false,
            });
            self.epoch += 1;
            (first, last) = (0, self.row_values.len() as u32 - 1);
        }
        queue.write_buffer(
            &self.rows,
            u64::from(first) * ROW_BYTES,
            bytemuck::cast_slice(&self.row_values[first as usize..=last as usize]),
        );
    }

    /// Record this frame's jobs.
    fn dispatch(
        &mut self,
        store: &SceneGpuStore,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        if self.jobs.is_empty() {
            return;
        }
        let pool = |key: BufferKey| store.resolve_buffer_handle(key).map(|h| h.buffer);
        let (Some(vertices), Some(skin)) = (
            pool(helio_mesh_api::MESH_VERTICES.key()),
            pool(helio_mesh_api::SKIN_VERTICES.key()),
        ) else {
            return;
        };
        let pools = [&vertices, &skin, &self.cache];
        let (jobs, joints) = (&mut self.jobs, &self.joints);
        let (groups, group) =
            (self.pass).prepare(&self.device, queue, &self.layout, jobs, joints, pools);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("SkinCache"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups.min(GROUPS_X), groups.div_ceil(GROUPS_X), 1);
        drop(pass);
        self.generation += 1;
    }

    fn publish(&self) {
        let handle = |buffer: &wgpu::Buffer, row_bytes| BufferHandle {
            buffer: buffer.clone(),
            epoch: self.epoch,
            row_bytes,
            content_generation: self.generation,
        };
        let poses = self
            .poses()
            .map(|handle| (helio_mesh_api::SKIN_POSES.key(), handle));
        let mut published = self.published.lock().expect("skin cache buffers");
        *published = vec![
            (
                helio_mesh_api::SKIN_CACHE.key(),
                handle(&self.cache, VERTEX_BYTES),
            ),
            (
                helio_mesh_api::SKIN_CACHE_ROWS.key(),
                handle(&self.rows, ROW_BYTES),
            ),
            (
                helio_mesh_api::MESH_POOL_VERTICES.key(),
                handle(&self.pool_vertices, 4),
            ),
            (
                helio_mesh_api::SKIN_SHADOW_REACH.key(),
                handle(&self.reach, REACH_ENTRY_BYTES),
            ),
        ];
        published.extend(poses);
    }

    /// Bytes of the cache's buffers.
    pub fn bytes(&self) -> u64 {
        let staging = self.reach_staging.as_ref().map_or(0, |b| b.size());
        let joints = self.pass.joints.size();
        let numbers = self.pool_vertices.size();
        let poses = self.poses.bytes();
        self.cache.size()
            + self.rows.size()
            + self.reach.size()
            + staging
            + joints
            + numbers
            + poses
    }

    /// Add this frame's cache stats (`helio_mesh_api::stats`) to `stats`.
    pub fn report(&self, stats: &helio_core::FrameStats) {
        use helio_mesh_api::stats;
        stats.add_named(stats::SKIN_CACHE_BYTES, self.bytes());
        stats.add_named(stats::SKIN_CACHE_INSTANCES, self.len() as u64);
        stats.add_named(stats::SKIN_CACHE_UPDATED, self.updated);
        stats.add_named(stats::SKIN_CACHE_VERTICES, self.vertices);
    }

    /// Instances posed this frame, and vertices the pass wrote.
    pub fn frame_counts(&self) -> (u64, u64) {
        (self.updated, self.vertices)
    }

    /// Vertices the cache holds room for, and how many are in use.
    pub fn capacity(&self) -> (u32, u32) {
        (self.capacity, self.used)
    }
}

/// A reach buffer of `entries`, its head not asking.
fn reach_buffer(device: &wgpu::Device, entries: u32) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Skin shadow reach"),
        size: REACH_HEADER_BYTES + u64::from(entries) * REACH_ENTRY_BYTES,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl Shared {
    fn instance(&self) -> SkinnedInstance {
        SkinnedInstance {
            cache_vertex: self.cache,
            vertex_count: self.count,
            mesh_vertex: self.mesh_vertex,
            revision: self.serial,
            shared: Some(self.serial),
        }
    }

    /// The row of an instance that shows it: it does not move by itself, so
    /// the previous position is the current one.
    fn row(&self) -> SkinCacheRow {
        SkinCacheRow {
            offset: self.cache.wrapping_sub(self.mesh_vertex),
            resident: 1,
            // No instance's own pose counts this high.
            pose: self.serial as u32 | 1 << 31,
            settled: 1,
        }
    }
}

/// The buffers a frame's dispatch of the skin pass reads.
struct SkinPass {
    frame: wgpu::Buffer,
    jobs: wgpu::Buffer,
    joints: wgpu::Buffer,
    group: helio_core::gpu_cache::BindGroupSlot,
}

impl SkinPass {
    fn new(device: &wgpu::Device) -> Self {
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            frame: buffer(
                "Skin cache frame",
                std::mem::size_of::<SkinFrame>() as u64,
                wgpu::BufferUsages::UNIFORM,
            ),
            jobs: buffer(
                "Skin cache jobs",
                64 * JOB_BYTES,
                wgpu::BufferUsages::STORAGE,
            ),
            joints: buffer(
                "Skin cache palettes",
                64 * JOINT_BYTES,
                wgpu::BufferUsages::STORAGE,
            ),
            group: Default::default(),
        }
    }

    /// Upload `jobs` and their palettes' `joints` over `pools` (the rest
    /// vertices, the influences and the cache). The workgroups they take and
    /// what they bind.
    fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        jobs: &mut [SkinJob],
        joints: &[[[f32; 4]; 4]],
        pools: [&wgpu::Buffer; 3],
    ) -> (u32, wgpu::BindGroup) {
        let mut groups = 0u32;
        for job in jobs.iter_mut() {
            job.first_group = groups;
            groups += job.count.div_ceil(LANES);
        }
        let upload = |buffer: &mut wgpu::Buffer, label, bytes: &[u8]| {
            if buffer.size() < bytes.len() as u64 {
                *buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: (bytes.len() as u64).next_power_of_two(),
                    usage: buffer.usage(),
                    mapped_at_creation: false,
                });
            }
            queue.write_buffer(buffer, 0, bytes);
        };
        upload(
            &mut self.jobs,
            "Skin cache jobs",
            bytemuck::cast_slice(jobs),
        );
        upload(
            &mut self.joints,
            "Skin cache palettes",
            bytemuck::cast_slice(joints),
        );
        let frame = SkinFrame {
            jobs: jobs.len() as u32,
            groups,
            groups_x: groups.min(GROUPS_X),
            _pad: 0,
        };
        queue.write_buffer(&self.frame, 0, bytemuck::bytes_of(&frame));
        let [vertices, skin, cache] = pools;
        let group = self.group.buffers(
            device,
            layout,
            "Skin cache",
            &[&self.frame, &self.jobs, vertices, skin, &self.joints, cache],
        );
        (groups, group)
    }
}

/// What a frame wants of an instance.
struct Look<'a> {
    /// The camera frames it, or rays trace it. Its shadow is the shadow
    /// cull's to say.
    seen: bool,
    /// The shared pose it shows.
    shown: Option<&'a Arc<SharedPose>>,
    /// Its mesh's sections, with a view.
    sections: u32,
    /// Its mesh's geometry.
    geometry: u128,
    /// It asks to be drawn as virtual geometry.
    clusters: bool,
}

/// An instance that shows a shared pose.
struct Sharing<'a> {
    entity: Entity,
    /// The camera or rays see it.
    seen: bool,
    geometry: u128,
    pose: &'a Arc<SharedPose>,
}

/// Look at `entity` through `view`, and tell its mesh how large it is there.
fn look<'a>(world: &'a World, view: Option<&SkinView>, entity: Entity) -> Look<'a> {
    let mesh = world.get::<SkeletalMeshComponent>(entity);
    let mut look = Look {
        seen: true,
        // Without a mesh there is nothing to pose.
        shown: mesh.and_then(|_| Some(&world.get::<ShownShared>(entity)?.0)),
        sections: 0,
        geometry: mesh.map_or(0, |mesh| mesh.geometry_key.0),
        clusters: mesh.is_some_and(|mesh| mesh.clusters().is_some()),
    };
    if let Some(view) = view
        && let Some(mesh) = mesh
    {
        let (center, radius) = bounds(world, entity, mesh);
        let framed = view.frames(center, radius);
        mesh.drawn_as(view.span(center, radius), framed);
        look.sections = mesh.mesh_sections.len() as u32;
        look.seen = framed || view.traces(center, radius);
    }
    look
}

/// The world bounding sphere of `mesh`, which `entity` shows: its local
/// sphere through its owner's world matrix, or as it is without an owner.
fn bounds(world: &World, entity: Entity, mesh: &SkeletalMeshComponent) -> (glam::DVec3, f64) {
    let [x, y, z, r] = mesh.bounds_local.map(f64::from);
    let matrix = world
        .get::<pulsar_scene_model::attachments::ComponentOwner>(entity)
        .and_then(|link| {
            pulsar_scene_model::hierarchy_transform::world_matrix_of(world, link.entity())
        })
        .unwrap_or(glam::DMat4::IDENTITY);
    let scale = matrix
        .x_axis
        .truncate()
        .length()
        .max(matrix.y_axis.truncate().length())
        .max(matrix.z_axis.truncate().length());
    (
        matrix.transform_point3(glam::DVec3::new(x, y, z)),
        r * scale,
    )
}

/// What a range is claimed with when the cache is full.
struct Claim<'a> {
    /// The camera frames it or rays trace it (not its shadow alone).
    seen: bool,
    victims: &'a mut Victims,
    /// The ray-traced scene's list of instances that left.
    moved: &'a mut Vec<Entity>,
}

enum Pose {
    Unchanged,
    Posed { moved: bool },
    Waiting,
    Gone,
}

/// Publishes the skin cache's buffers into each frame's scene buffers, so
/// the drawers resolve [`helio_mesh_api::SKIN_CACHE`] and
/// [`helio_mesh_api::SKIN_CACHE_ROWS`] by key. The cache itself is updated
/// before the frame (the meshes' host part), with the ray-traced scene that
/// refits from it.
pub struct SkinCacheBuffers(Published);

impl helio_core::SceneDerivation for SkinCacheBuffers {
    fn name(&self) -> &'static str {
        "meshes.skin_cache"
    }

    fn derive(
        &mut self,
        _ctx: &helio_core::SceneDerivationContext<'_>,
        _encoder: &mut wgpu::CommandEncoder,
    ) -> helio_core::SceneDerivationOutput {
        helio_core::SceneDerivationOutput {
            buffers: self.0.lock().expect("skin cache buffers").clone(),
            flushed: Vec::new(),
            recorded: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ranges are taken first fit and merge with their neighbours when given
    /// back.
    #[test]
    fn ranges_take_first_fit_and_merge() {
        let mut r = Ranges {
            free: vec![(0, 100)],
        };
        assert_eq!(r.take(30), Some(0));
        assert_eq!(r.take(30), Some(30));
        assert_eq!(r.take(50), None);
        r.give(0, 30);
        assert_eq!(r.free, vec![(0, 30), (60, 40)]);
        r.give(30, 30);
        assert_eq!(r.free, vec![(0, 100)]);
    }

    /// The pass's rows are the WGSL's.
    #[test]
    fn the_skin_pass_validates() {
        let source = helio_core::shader::resolve_with(
            include_str!("skin_cache.wgsl"),
            &[
                helio_mesh_api::DRAW_ROWS_SNIPPET,
                helio_mesh_api::SKINNING_SNIPPET,
                helio_frame_api::rays::stream::SNIPPET,
            ],
        );
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
        let size = |name: &str| {
            module
                .types
                .iter()
                .find_map(|(_, ty)| match ty.inner {
                    naga::TypeInner::Struct { span, .. } if ty.name.as_deref() == Some(name) => {
                        Some(span as usize)
                    }
                    _ => None,
                })
                .unwrap()
        };
        assert_eq!(size("SkinJob"), std::mem::size_of::<SkinJob>());
        assert_eq!(size("SkinFrame"), std::mem::size_of::<SkinFrame>());
        assert_eq!(
            size("SkinVertex"),
            std::mem::size_of::<helio_mesh_api::SkinVertex>()
        );
        assert_eq!(helio_mesh_api::PackedVertex::STRIDE, 32);
    }
}
