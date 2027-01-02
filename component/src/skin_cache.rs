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
//! - **Morph targets.** A job with morph targets at work adds them to its rest
//!   vertices before it blends the palette, now and in the pose before, so a
//!   face moves in the velocity buffer, casts its shadow and is traced like the
//!   body. One whose targets are all at 0 costs nothing more. What they cost
//!   follows the targets that can move a vertex, not only those at work.
//! - **Shared poses.** Characters too small to tell apart show one pose
//!   together ([`ShownShared`]). Its vertices on a mesh are one range, skinned
//!   the first time an instance the frame wants shows it, from a palette
//!   uploaded for it alone; every instance that shows it points its row there,
//!   so a crowd costs a row a head and moving on to a pose the cache holds
//!   costs no pass. The range stays for a while when nobody shows it. It has
//!   no previous positions: at that size a pose's own motion is under a pixel,
//!   and the instance's comes from its transform. Rays go on to a pose in the
//!   frame that draws it: a body traced in an earlier one shades itself black.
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

use helio_core::{BufferHandle, BufferKey};
use helio_mesh_api::{SkinCacheRow, SkinReachEntry, SkinReachHeader, SkinnedVertex};
use pulsar_scenedb::gpu::SceneGpuStore;
use pulsar_scenedb::{
    ChangeCursor, ChangeRead, ComponentChange, ComponentChangeKind, Entity, World,
};
use rayon::prelude::*;
// As the ray-traced scene's: entities by the ten thousand a frame.
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};

use crate::entity_map::EntityMap;

use crate::components::{ShownShared, SkeletalMeshComponent, shared_palette};
use crate::mesh_places::{MeshPlaces, world_sphere};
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
    /// First word of the mesh's morph targets in their pool, or [`UNMORPHED`].
    morphs: u32,
    /// First of the targets' weights among the frame's, and their count.
    weights: u32,
    targets: u32,
    _pad: u32,
}

/// `SKIN_UNMORPHED` in `skin_cache.wgsl`.
const UNMORPHED: u32 = u32::MAX;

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
    /// Of its morph targets, as it was last posed.
    weights: Vec<f32>,
    revision: u64,
    /// The frame it was last posed in.
    posed: u64,
    /// Its pose stopped: its row says previous = current.
    settled: bool,
}

/// The range of one shared pose on one mesh, written once.
struct Shared {
    key: SharedKey,
    /// Never another range's.
    serial: u64,
    cache: u32,
    count: u32,
    mesh_vertex: u32,
    /// The frame it was last shown or traced in.
    used: u64,
}

/// A mesh's geometry with what is set on its morph targets, and a shared pose.
type SharedKey = (u128, u64);

/// Which range of [`SharedPoses`], while it is held.
#[derive(Clone, Copy, PartialEq, Eq)]
struct SharedAt {
    slot: u32,
    serial: u64,
}

/// An instance that shows a shared pose.
#[derive(Clone, Copy)]
struct Follow {
    key: SharedKey,
    shown: SharedAt,
}

/// The ranges of the shared poses held. A crowd asks for the one each of it
/// showed the frame before, which takes no search.
#[derive(Default)]
struct SharedPoses {
    slots: Vec<Option<Shared>>,
    free: Vec<u32>,
    by_key: HashMap<SharedKey, SharedAt>,
    by_serial: HashMap<u64, SharedAt>,
    serial: u64,
}

impl SharedPoses {
    fn len(&self) -> usize {
        self.by_key.len()
    }

    fn get(&self, at: SharedAt) -> Option<&Shared> {
        let held = self.slots.get(at.slot as usize)?.as_ref();
        held.filter(|shared| shared.serial == at.serial)
    }

    fn get_mut(&mut self, at: SharedAt) -> Option<&mut Shared> {
        let held = self.slots.get_mut(at.slot as usize)?.as_mut();
        held.filter(|shared| shared.serial == at.serial)
    }

    fn insert(&mut self, key: SharedKey, cache: u32, count: u32, mesh_vertex: u32) -> SharedAt {
        self.serial += 1;
        let shared = Shared {
            key,
            serial: self.serial,
            cache,
            count,
            mesh_vertex,
            used: 0,
        };
        let slot = self.free.pop().unwrap_or(self.slots.len() as u32);
        if slot as usize == self.slots.len() {
            self.slots.push(None);
        }
        self.slots[slot as usize] = Some(shared);
        let at = SharedAt {
            slot,
            serial: self.serial,
        };
        self.by_key.insert(key, at);
        self.by_serial.insert(at.serial, at);
        at
    }

    fn iter_mut(&mut self) -> impl Iterator<Item = &mut Shared> {
        self.slots.iter_mut().flatten()
    }

    /// Lets go of those not `kept`, and gives each to `gone`; whether there
    /// were any.
    fn retain(&mut self, kept: impl Fn(&Shared) -> bool, mut gone: impl FnMut(Shared)) -> bool {
        let before = self.len();
        for (slot, held) in (0..).zip(&mut self.slots) {
            if let Some(shared) = held.take_if(|shared| !kept(shared)) {
                self.by_key.remove(&shared.key);
                self.by_serial.remove(&shared.serial);
                self.free.push(slot);
                gone(shared);
            }
        }
        self.len() != before
    }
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

/// A [`SkinView`], ready to be asked about thousands of spheres.
struct Sight {
    view: SkinView,
    /// The frustum's four side planes, their normals of length 1.
    sides: [glam::Vec4; 4],
    /// How much of the view's height a sphere of radius 1 spans, a metre away
    /// in a view with a perspective.
    height: f32,
    perspective: bool,
}

impl Sight {
    fn of(view: &SkinView) -> Self {
        let (m, length) = (view.view_proj, |row: glam::Vec4| row.truncate().length());
        let (x, y, w) = (m.row(0), m.row(1), m.row(3));
        Self {
            view: *view,
            sides: [w + x, w - x, w + y, w - y]
                .map(|side| side / length(side).max(f32::MIN_POSITIVE)),
            height: length(y),
            perspective: length(w) > 0.0,
        }
    }

    /// Whether the ray-tracing culling keeps the sphere.
    fn traces(&self, distance: f64, radius: f64) -> bool {
        self.view.rays.traces(distance, radius, 1.0)
    }

    /// Whether the sphere is inside the frustum's side planes (one behind the
    /// eye fails one).
    fn frames(&self, center: glam::DVec3, radius: f64) -> bool {
        let c = (center - self.view.eye).as_vec3().extend(1.0);
        let inside = |side: &glam::Vec4| side.dot(c) >= -(radius as f32);
        self.sides.iter().all(inside)
    }

    /// How much of the view's height the sphere spans, wherever it is.
    fn span(&self, distance: f64, radius: f64) -> f32 {
        let distance = distance.max(radius).max(1e-6) as f32;
        // An orthographic view divides by nothing.
        let depth = if self.perspective { distance } else { 1.0 };
        radius as f32 * self.height / depth
    }
}

/// A skinned instance the cache knows, resident or not. What a frame asks of
/// each is here, side by side for the whole crowd, and read from its component
/// when that changes.
#[derive(Default)]
struct Known {
    /// Its component changed and what is here is not from it yet.
    changed: bool,
    /// Its mesh's geometry ([`SharedKey`]), sphere and sections, and whether it asks to be
    /// drawn as virtual geometry.
    geometry: u128,
    bounds_local: [f32; 4],
    sections: u32,
    clusters: bool,
    /// It has a mesh component.
    mesh: bool,
    /// The world bounding sphere.
    center: glam::DVec3,
    radius: f64,
    /// The camera frames it, or rays trace it. Its shadow is the shadow
    /// cull's to say.
    seen: bool,
    /// The span and the time its mesh was last told of ([`Known::tell`]).
    told: (f32, u32),
    /// Its mesh is due another level of detail.
    level_due: bool,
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

/// What [`SkinCache::look`] found for [`SkinCache::skin`].
struct Looked {
    out: SkinCacheFrame,
    /// Those whose component changed.
    dirty: Vec<Entity>,
    wants: Wants,
}

/// What a frame wants of the instances looked at.
#[derive(Default)]
struct Wants {
    /// To be posed, and whether from a pose that is stale: seen, and with only
    /// their shadow seen.
    visible: Vec<(Entity, bool)>,
    shadowed: Vec<(Entity, bool)>,
    /// Those that give their range back.
    evict: Vec<Entity>,
    victims: Victims,
    sharing: Vec<Sharing>,
    /// Those that show a shared pose no more.
    ended: Vec<Entity>,
    clustered: Vec<Wanted>,
    /// Those due another level of detail.
    levels: Vec<Entity>,
    /// Instances only a shadow could show, and the entries the shadow cull
    /// lists (one a section of every skinned instance).
    out_of_view: u32,
    listed: u32,
}

/// What it takes to look at an instance.
struct Look<'a> {
    world: &'a World,
    places: &'a MeshPlaces,
    sight: Option<&'a Sight>,
    now: u32,
    clusters: bool,
    reached: &'a HashSet<u32>,
    entries: &'a EntityMap<Entry>,
    follows: &'a EntityMap<Follow>,
}

impl Wants {
    /// Look at `entity`, and add what the frame wants of it.
    fn add(&mut self, look: &Look<'_>, entity: Entity, known: &mut Known) {
        known.look(look.world, look.places, look.sight, entity, look.now);
        let seen = known.seen;
        if look.sight.is_some() {
            self.listed += known.sections;
        }
        if std::mem::take(&mut known.level_due) {
            self.levels.push(entity);
        }
        let casts = !seen && look.reached.contains(&entity.index());
        self.out_of_view += u32::from(!seen && !known.idle);
        // Without a mesh there is nothing to pose.
        let shown = look.world.get::<ShownShared>(entity).filter(|_| known.mesh);
        if seen && known.clusters && look.clusters {
            self.clustered.push(Wanted {
                entity,
                shares: shown.is_some(),
            });
        }
        if let Some(ShownShared(pose)) = shown {
            if seen || casts {
                self.sharing.push(Sharing {
                    entity,
                    seen,
                    key: (known.geometry, pose.id()),
                });
            }
            // One of its own again starts where it is.
            known.pending = true;
            known.missed = true;
            known.idle = false;
            known.unwanted = 0;
            return;
        }
        if look.follows.contains_key(&entity) {
            self.ended.push(entity);
        }
        let resident = look.entries.contains_key(&entity);
        if seen || casts {
            known.unwanted = 0;
            if casts && resident {
                self.victims.shadow.push(entity);
            }
            if known.pending || (!known.idle && !resident) {
                let item = (entity, known.missed && resident);
                if seen {
                    self.visible.push(item);
                } else {
                    self.shadowed.push(item);
                }
                known.pending = false;
                known.missed = false;
            }
        } else {
            known.missed |= known.pending;
            known.unwanted = known.unwanted.saturating_add(1);
            if resident {
                if known.unwanted > EVICT_FRAMES {
                    self.evict.push(entity);
                } else {
                    self.victims.idle.push((known.unwanted, entity));
                }
            }
        }
    }

    /// These and `more`, in that order.
    fn and(mut self, more: Self) -> Self {
        self.visible.extend(more.visible);
        self.shadowed.extend(more.shadowed);
        self.evict.extend(more.evict);
        self.victims.idle.extend(more.victims.idle);
        self.victims.shadow.extend(more.victims.shadow);
        self.sharing.extend(more.sharing);
        self.ended.extend(more.ended);
        self.clustered.extend(more.clustered);
        self.levels.extend(more.levels);
        self.out_of_view += more.out_of_view;
        self.listed += more.listed;
        self
    }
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
    entries: EntityMap<Entry>,
    cursor: Option<ChangeCursor>,
    changes: Vec<ComponentChange>,
    /// Instances posed last frame.
    posed_last: Vec<Entity>,
    /// Every skinned instance the journal has shown, resident or not.
    known: EntityMap<Known>,
    /// The shared poses it holds, and who shows them.
    shared: SharedPoses,
    follows: EntityMap<Follow>,
    /// Where they are, and the meshes the ray-traced scene traces.
    places: MeshPlaces,
    /// What this frame skins, and the palettes it does it from: uploaded
    /// together, so an instance's pose costs its matrices and no write of its
    /// own.
    jobs: Vec<SkinJob>,
    joints: Vec<[[f32; 4]; 4]>,
    weights: Vec<f32>,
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
    looked: Option<Looked>,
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
                entry(6, read),
                entry(7, read),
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
            entries: EntityMap::default(),
            cursor: None,
            changes: Vec::new(),
            posed_last: Vec::new(),
            known: EntityMap::default(),
            shared: SharedPoses::default(),
            follows: EntityMap::default(),
            places: MeshPlaces::default(),
            jobs: Vec::new(),
            joints: Vec::new(),
            weights: Vec::new(),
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
            looked: None,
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
            return self.shared.get(follow.shown).map(Shared::instance);
        }
        self.entries.get(&entity).map(|e| SkinnedInstance {
            cache_vertex: e.cache,
            vertex_count: e.count,
            mesh_vertex: e.mesh_vertex,
            revision: e.revision,
            shared: None,
        })
    }

    /// The first vertex `entity` is drawn from.
    #[cfg(test)]
    pub(crate) fn drawn_vertex(&self, entity: Entity) -> Option<u32> {
        let row = self.row_values.get(entity.index() as usize)?;
        let mesh = self.instance(entity)?.mesh_vertex;
        (row.resident != 0).then(|| row.offset.wrapping_add(mesh))
    }

    /// Where the shared pose numbered `serial` is; `None` once it was let go.
    pub fn shared_pose(&self, serial: u64) -> Option<SkinnedInstance> {
        let at = self.shared.by_serial.get(&serial)?;
        self.shared.get(*at).map(Shared::instance)
    }

    /// Where the renderer's meshes are, as of the last [`Self::update`]: the
    /// ray-traced scene holds there what it traces.
    pub(crate) fn places(&self) -> &MeshPlaces {
        &self.places
    }

    pub(crate) fn places_mut(&mut self) -> &mut MeshPlaces {
        &mut self.places
    }

    /// The ranges the cache holds: an instance's own, and shared poses.
    pub fn len(&self) -> usize {
        self.entries.len() + self.shared.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bring the cache up to date with `world` (after the GPU mirror's
    /// flush): [`Self::look`] and [`Self::skin`] in one.
    pub fn update(
        &mut self,
        world: &World,
        view: Option<&SkinView>,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
    ) -> SkinCacheFrame {
        self.look(world, view);
        self.skin(world, queue, encoder)
    }

    /// Whether a crowd is held: [`Self::look`] takes a while.
    pub fn holds_crowd(&self) -> bool {
        self.known.len() > LOOKED_TOGETHER
    }

    /// Whether [`Self::look`] was called and [`Self::skin`] not since.
    pub fn has_looked(&self) -> bool {
        self.looked.is_some()
    }

    /// Find what the frame wants of the cache: what changed in `world`, where
    /// everyone is and how large they look. It reads nothing of the GPU mirror,
    /// so it may run beside its flush.
    ///
    /// With a `view`, only the instances it frames or traces, or whose shadow the
    /// last reach answer found are skinned: one posed while unwanted is skinned
    /// the frame it is wanted again (with no motion that frame: its previous pose
    /// is stale), and one unwanted for [`EVICT_FRAMES`] gives its range back.
    /// Without one every instance is.
    pub fn look(&mut self, world: &World, view: Option<&SkinView>) {
        self.frame += 1;
        self.looked = None;
        if world.gpu_mirror().is_none() {
            return;
        }
        let mut out = SkinCacheFrame::default();
        self.read_reach();
        self.places.update(world);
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
                        if self.known.remove(&change.entity).is_some() {
                            self.places.let_go(change.entity);
                        }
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
                .iter()
                .chain(self.follows.keys())
                .copied()
                .filter(|e| !alive.contains(e))
                .collect();
            for entity in gone {
                self.free(entity);
                self.unfollow(entity);
                out.moved.push(entity);
            }
            let places = &mut self.places;
            self.known.retain(|entity, _| {
                let keep = alive.contains(entity);
                if !keep {
                    places.let_go(*entity);
                }
                keep
            });
            self.poses.retain(|entity| alive.contains(&entity));
            dirty.extend(alive);
        }
        for entity in &dirty {
            if !self.known.contains_key(entity) {
                self.places.hold(world, *entity);
            }
            let known = self.known.or_default(*entity);
            known.changed = true;
            known.pending = true;
            known.idle = false;
        }
        // Which instances the frame wants: every one it knows, a sphere test
        // each (a skinned instance costs its animation's CPU a frame anyway), on
        // every core: a crowd is thousands.
        let sight = view.map(Sight::of);
        let look = Look {
            world,
            places: &self.places,
            sight: sight.as_ref(),
            now: crate::components::now(),
            clusters: self.clusters,
            reached: &self.reached,
            entries: &self.entries,
            follows: &self.follows,
        };
        let wants: Vec<Wants> = (self.known.par_iter_mut())
            .fold_chunks(LOOKED_TOGETHER, Wants::default, |mut wants, one| {
                wants.add(&look, *one.0, one.1);
                wants
            })
            .collect();
        let mut wants = wants.into_iter().fold(Wants::default(), Wants::and);
        crate::components::ask_for_levels(world, std::mem::take(&mut wants.levels));
        self.looked = Some(Looked { out, dirty, wants });
    }

    /// Skin what the last [`Self::look`] found wanted, the instances whose pose
    /// changed, into `encoder`, after the GPU mirror's flush; settle those posed
    /// last frame and not this one.
    pub fn skin(
        &mut self,
        world: &World,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
    ) -> SkinCacheFrame {
        self.updated = 0;
        self.vertices = 0;
        self.jobs.clear();
        self.joints.clear();
        self.weights.clear();
        let (Some(looked), Some(mirror)) = (self.looked.take(), world.gpu_mirror()) else {
            return SkinCacheFrame::default();
        };
        let store = mirror.store();
        let Looked {
            mut out,
            dirty,
            wants,
        } = looked;
        let Wants {
            visible,
            shadowed,
            mut evict,
            mut victims,
            mut sharing,
            ended,
            clustered,
            out_of_view,
            listed,
            levels: _,
        } = wants;
        // Who shows a shared pose gives back the range of its own.
        let shares = sharing.iter().map(|s| s.entity);
        let own = shares.filter(|entity| self.entries.contains_key(entity));
        evict.extend(own);
        for entity in evict {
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
        let Some(morphs) = morphs_of(store, row, mesh) else {
            return Pose::Waiting;
        };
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
                    && e.palette_hash == hash
                    && e.weights == mesh.morph_weights() =>
            {
                return Pose::Unchanged;
            }
            Some(e) if e.count == count => (
                e.mesh_vertex != vertices.offset,
                // A pose it did not move to from another has no motion. One
                // with the same bones moved in its morph targets alone.
                if fresh || (e.palette_hash != hash && mesh.previous_palette.is_empty()) {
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
                    weights: Vec::new(),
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
        let before = if e.palette_hash == hash {
            &mesh.bone_palette
        } else {
            &mesh.previous_palette
        };
        e.palette_hash = hash;
        let weights = mesh.morph_weights();
        let weights_before = std::mem::replace(&mut e.weights, weights.to_vec());
        e.revision += 1;
        e.posed = frame;
        e.settled = false;
        let (cache, count, mesh_vertex) = (e.cache, e.count, e.mesh_vertex);
        let pose = e.revision as u32;
        let morphed = morphs.add(
            &mut self.weights,
            weights,
            (mode == POSE).then_some(&weights_before[..]),
        );
        self.jobs.push(SkinJob {
            mesh_vertex,
            skin_vertex: skin.offset,
            palette: self.joints.len() as u32,
            joints: mesh.bone_palette.len() as u32,
            cache,
            count,
            mode,
            ..morphed
        });
        self.joints.extend_from_slice(&mesh.bone_palette);
        if mode == POSE {
            self.joints.extend_from_slice(before);
        }
        self.updated += 1;
        self.vertices += u64::from(count);
        // The row on every pose: its `pose` is what caches of rendered
        // results (shadow pages) key a skinned caster on.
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
        let shared = self.shared.iter_mut().map(|s| (&mut s.cache, s.count));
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
        for (entity, e) in self.entries.iter_mut() {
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
        for (entity, follow) in self.follows.iter() {
            if let Some(shared) = self.shared.get(follow.shown) {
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
        sharing: &[Sharing],
        victims: &mut Victims,
        moved: &mut Vec<Entity>,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        for &Sharing { entity, seen, key } in sharing {
            let follow = self.follows.get(&entity).copied();
            let held = follow.filter(|f| f.key == key && self.shared.get(f.shown).is_some());
            let at = match held {
                Some(follow) => follow.shown,
                None => {
                    let claim = Claim {
                        seen,
                        victims,
                        moved,
                    };
                    let found = self.shared.by_key.get(&key).copied();
                    let made = || self.skin_shared(world, store, entity, key, claim, encoder);
                    let Some(at) = found.or_else(made) else {
                        // It shows the one before for as long as that is held.
                        if let Some(shared) = follow.and_then(|f| self.shared.get_mut(f.shown)) {
                            shared.used = self.frame;
                        }
                        continue;
                    };
                    at
                }
            };
            let shared = self.shared.get_mut(at).expect("held or made above");
            shared.used = self.frame;
            let row = shared.row();
            if follow.is_none_or(|f| f.shown != at) {
                moved.push(entity);
                self.follows.insert(entity, Follow { key, shown: at });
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
        let dropped = self.shared.retain(
            |shared| shared.used + frames >= frame,
            |shared| {
                ranges.give(shared.cache, shared.count);
                *used -= shared.count;
            },
        );
        if !dropped {
            return false;
        }
        let gone: Vec<Entity> = self
            .follows
            .iter()
            .filter(|(_, follow)| self.shared.get(follow.shown).is_none())
            .map(|(entity, _)| *entity)
            .collect();
        for entity in gone {
            self.unfollow(entity);
        }
        true
    }

    /// Skin the pose `entity` shows on its mesh, for every instance that shows
    /// it (`key`). `None` while the mesh is not mirrored yet, or there is no
    /// room.
    fn skin_shared(
        &mut self,
        world: &World,
        store: &SceneGpuStore,
        entity: Entity,
        key: SharedKey,
        claim: Claim<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Option<SharedAt> {
        let mesh = world.get::<SkeletalMeshComponent>(entity)?;
        let ShownShared(pose) = world.get::<ShownShared>(entity)?;
        let row = entity.index();
        let (Some(vertices), Some(skin)) = (
            SkeletalMeshComponent::vertices_gpu_handle(store, row),
            SkeletalMeshComponent::skin_vertices_gpu_handle(store, row),
        ) else {
            return None;
        };
        let count = mesh.vertices.len() as u32;
        if count == 0 || vertices.count != count || skin.count != count {
            return None;
        }
        let morphs = morphs_of(store, row, mesh)?;
        let palette = shared_palette(world, mesh, pose)?;
        let cache = self.claim(count, claim, encoder)?;
        let at = self.shared.insert(key, cache, count, vertices.offset);
        let morphed = morphs.add(&mut self.weights, &palette.weights, None);
        self.jobs.push(SkinJob {
            mesh_vertex: vertices.offset,
            skin_vertex: skin.offset,
            palette: self.joints.len() as u32,
            joints: palette.joints.len() as u32,
            cache,
            count,
            mode: FRESH,
            ..morphed
        });
        self.joints.extend_from_slice(&palette.joints);
        self.updated += 1;
        self.vertices += u64::from(count);
        Some(at)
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
        // Without a mesh that has morph targets there is no pool of them.
        let morphs = pool(helio_mesh_api::SKIN_MORPHS.key());
        let pools = [
            Some(&vertices),
            Some(&skin),
            Some(&self.cache),
            morphs.as_ref(),
        ];
        let poses = Poses {
            joints: &self.joints,
            weights: &self.weights,
        };
        let jobs = &mut self.jobs;
        let (groups, group) =
            (self.pass).prepare(&self.device, queue, &self.layout, jobs, poses, pools);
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
    weights: wgpu::Buffer,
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
            weights: buffer("Skin cache morph weights", 256, wgpu::BufferUsages::STORAGE),
            group: Default::default(),
        }
    }

    /// Upload `jobs` and their `poses` over `pools` (the rest vertices, the
    /// influences, the cache and the morph targets). The workgroups they take and
    /// what they bind.
    fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        jobs: &mut [SkinJob],
        poses: Poses<'_>,
        pools: [Option<&wgpu::Buffer>; 4],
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
            bytemuck::cast_slice(poses.joints),
        );
        if !poses.weights.is_empty() {
            upload(
                &mut self.weights,
                "Skin cache morph weights",
                bytemuck::cast_slice(poses.weights),
            );
        }
        let frame = SkinFrame {
            jobs: jobs.len() as u32,
            groups,
            groups_x: groups.min(GROUPS_X),
            _pad: 0,
        };
        queue.write_buffer(&self.frame, 0, bytemuck::bytes_of(&frame));
        // A pool there is none of is never read: any buffer stands in.
        let [vertices, skin, cache, morphs] = pools.map(|pool| pool.unwrap_or(&self.weights));
        // The mesh pool may be larger than one binding covers.
        let buffers = [
            &self.frame,
            &self.jobs,
            vertices,
            skin,
            &self.joints,
            cache,
            morphs,
            &self.weights,
        ];
        let entries: Vec<_> = (0..)
            .zip(buffers)
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: helio_mesh_api::bindable(device, buffer),
            })
            .collect();
        let group = self.group.get(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("Skin cache"),
                layout,
                entries: &entries,
            },
        );
        (groups, group)
    }
}

/// What the jobs of a frame pose their meshes by.
#[derive(Clone, Copy)]
struct Poses<'a> {
    joints: &'a [[[f32; 4]; 4]],
    weights: &'a [f32],
}

/// Where a mesh's morph targets are in their pool; [`UNMORPHED`] for none.
#[derive(Clone, Copy)]
struct MorphsAt(u32);

/// The morph targets of `mesh`, of entity row `row`; `None` until they are
/// mirrored.
fn morphs_of(store: &SceneGpuStore, row: u32, mesh: &SkeletalMeshComponent) -> Option<MorphsAt> {
    if mesh.morph_words.is_empty() {
        return Some(MorphsAt(UNMORPHED));
    }
    let held = SkeletalMeshComponent::morph_words_gpu_handle(store, row)?;
    (held.count as usize == mesh.morph_words.len()).then_some(MorphsAt(held.offset))
}

impl MorphsAt {
    /// The morph targets' part of a job: their weights `now`, and `before` for
    /// one with a previous pose, go to the end of `all`.
    fn add(self, all: &mut Vec<f32>, now: &[f32], before: Option<&[f32]>) -> SkinJob {
        let targets = now.len().max(before.map_or(0, <[f32]>::len));
        if self.0 == UNMORPHED || targets == 0 {
            return SkinJob {
                morphs: UNMORPHED,
                ..Default::default()
            };
        }
        let job = SkinJob {
            morphs: self.0,
            weights: all.len() as u32,
            targets: targets as u32,
            ..Default::default()
        };
        for weights in std::iter::once(now).chain(before) {
            let end = all.len() + targets;
            all.extend_from_slice(weights);
            all.resize(end, 0.0);
        }
        job
    }
}

/// An instance that shows a shared pose.
struct Sharing {
    entity: Entity,
    /// The camera or rays see it.
    seen: bool,
    key: SharedKey,
}

/// Instances a core looks at in one go: fewer are not worth waking another.
const LOOKED_TOGETHER: usize = 256;
/// How long, in milliseconds, a mesh is not told that it looks as large as
/// before: less than its answer holds. Each a little longer than another, so
/// that a crowd is not told all at once.
const TOLD_EVERY: std::ops::Range<u32> = 40..72;
/// A mesh is told at once when it looks this much larger or smaller.
const LOOKS_OTHER: f32 = 0.05;

impl Known {
    /// Look at `entity`, which this is of, through `sight`, and tell its mesh
    /// how large it is there.
    fn look(
        &mut self,
        world: &World,
        places: &MeshPlaces,
        sight: Option<&Sight>,
        entity: Entity,
        now: u32,
    ) {
        let changed = std::mem::take(&mut self.changed);
        if changed {
            let mesh = world.get::<SkeletalMeshComponent>(entity);
            self.mesh = mesh.is_some();
            // Morph targets set on it are another shape in the same pose.
            self.geometry = mesh.map_or(0, |mesh| {
                mesh.geometry_key.0 ^ (u128::from(mesh.morph_key()) << 64)
            });
            self.bounds_local = mesh.map_or([0.0; 4], |mesh| mesh.bounds_local);
            self.sections = mesh.map_or(0, |mesh| mesh.mesh_sections.len() as u32);
            self.clusters = mesh.is_some_and(|mesh| mesh.clusters().is_some());
        }
        let moved = places.moved_to(&entity);
        if changed || moved.is_some() {
            // It is as its mesh has it without an owner.
            let matrix = moved.unwrap_or_else(|| places.matrix(&entity));
            let matrix = matrix.unwrap_or(glam::DMat4::IDENTITY);
            (self.center, self.radius) = world_sphere(matrix, self.bounds_local);
        }
        let Some(sight) = sight.filter(|_| self.mesh) else {
            self.seen = true;
            return;
        };
        let distance = self.center.distance(sight.view.eye);
        let framed = sight.frames(self.center, self.radius);
        self.seen = framed || sight.traces(distance, self.radius);
        self.tell(
            world,
            entity,
            changed,
            sight.span(distance, self.radius),
            framed,
            now,
        );
    }

    /// Tell the mesh that it spans `span` of the view's height, or would were
    /// it `framed`. That reads and writes its component, which is far from
    /// everything else here: not every frame while it looks the same.
    fn tell(
        &mut self,
        world: &World,
        entity: Entity,
        changed: bool,
        span: f32,
        framed: bool,
        now: u32,
    ) {
        let span_told = if framed { span } else { -span };
        let (before, at) = self.told;
        let same = (span_told - before).abs() <= LOOKS_OTHER * before.abs()
            && span_told.is_sign_negative() == before.is_sign_negative();
        let every = TOLD_EVERY.start + entity.index() % TOLD_EVERY.len() as u32;
        if !changed && same && now.wrapping_sub(at) < every {
            return;
        }
        if let Some(mesh) = world.get::<SkeletalMeshComponent>(entity) {
            self.told = (span_told, now);
            self.level_due = mesh.drawn_as(span, framed);
        }
    }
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
    use crate::components::{ask_for_levels, choose_skinned_levels, mesh_of_levels};
    use pulsar_scene_model::attachments::ComponentOwner;
    use pulsar_scene_model::{Transform, TransformValue};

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
    /// A mesh hears of its size when that changed, and now and then while it
    /// has not, and shows the level of detail for it.
    #[test]
    fn a_mesh_is_told_how_large_it_looks_when_that_changes() {
        let mut world = World::new();
        let (owner, entity) = (world.spawn(), world.spawn());
        let mut mesh = mesh_of_levels(&[1.0, 0.5, 0.05]);
        mesh.bounds_local = [0.0, 0.0, 0.0, 1.0];
        world.insert(entity, ComponentOwner::new(owner, true));
        world.insert(entity, mesh);
        let sight = Sight::of(&SkinView {
            eye: glam::DVec3::ZERO,
            view_proj: glam::camera::rh::proj::directx::perspective(1.0, 1.0, 0.1, 1000.0),
            rays: Default::default(),
        });
        let mut places = MeshPlaces::default();
        places.update(&world);
        places.hold(&world, entity);
        let mut known = Known {
            changed: true,
            ..Default::default()
        };
        // Whether it was told, and the level it shows then.
        let mut at = |metres: f64, now: u32| {
            let value = TransformValue {
                position: [0.0, 0.0, -metres],
                ..Default::default()
            };
            world.insert(owner, Transform::new(value));
            places.update(&world);
            known.look(&world, &places, Some(&sight), entity, now);
            assert!(known.seen);
            if std::mem::take(&mut known.level_due) {
                ask_for_levels(&world, vec![entity]);
                choose_skinned_levels(&mut world);
            }
            let mesh = world.get::<SkeletalMeshComponent>(entity).unwrap();
            mesh.seen_forgotten();
            (known.told.1 == now, mesh.level())
        };
        assert_eq!(at(1.0, 1), (true, 0));
        assert_eq!(at(10.0, 2), (true, 1));
        assert_eq!(at(10.1, 3), (false, 1), "as large as before");
        assert_eq!(
            at(10.1, 3 + TOLD_EVERY.end),
            (true, 1),
            "its answer ran out"
        );
        assert_eq!(at(100.0, 4 + TOLD_EVERY.end), (true, 2));
        assert_eq!(at(1.0, 5 + TOLD_EVERY.end), (true, 0));
    }

    /// A skinned mesh under a scaled parent 100 km out is where the hierarchy
    /// puts it, to the millimetre, and is seen by an eye beside it.
    #[test]
    fn a_skinned_mesh_far_out_under_a_scaled_parent_is_placed_and_seen() {
        let mut world = World::new();
        let (parent, owner, entity) = (world.spawn(), world.spawn(), world.spawn());
        let at = |position: [f64; 3], scale: f32| {
            Transform::new(TransformValue {
                position,
                scale: [scale; 3],
                ..Default::default()
            })
        };
        world.insert(parent, at([100_000.0, 0.0, 0.0], 3.0));
        world.insert(owner, at([1.001, 0.0, 0.0], 1.0));
        world.insert(owner, pulsar_scene_model::Parent(parent));
        let mut mesh = mesh_of_levels(&[1.0]);
        mesh.bounds_local = [0.0, 1.0, 0.0, 1.0];
        world.insert(entity, ComponentOwner::new(owner, true));
        world.insert(entity, mesh);

        let mut places = MeshPlaces::default();
        places.update(&world);
        places.hold(&world, entity);
        let seen_from = |eye: glam::DVec3| {
            let sight = Sight::of(&SkinView {
                eye,
                view_proj: glam::camera::rh::proj::directx::perspective(1.0, 1.0, 0.1, 1000.0),
                rays: Default::default(),
            });
            let mut known = Known {
                changed: true,
                ..Default::default()
            };
            known.look(&world, &places, Some(&sight), entity, 1);
            (known.center, known.radius, known.seen)
        };
        let want = glam::DVec3::new(100_003.003, 3.0, 0.0);
        let (center, radius, seen) = seen_from(want + glam::DVec3::Z * 20.0);
        assert!(center.distance(want) < 1e-3, "{center}");
        assert!((radius - 3.0).abs() < 1e-6, "{radius}");
        assert!(seen);
        assert!(!seen_from(glam::DVec3::ZERO).2, "not from the origin");
    }
}
