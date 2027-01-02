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
//!   project's error bound), so rays see at most that error, which its rows
//!   carry (`RayInstance::copy_error`): a ray does not meet the copy of the
//!   very surface it leaves. Its BLAS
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
//!   its materials, its parents or its enabled state re-evaluates that mesh;
//!   one that moved is re-placed (`crate::mesh_places` says which, and where
//!   they are, to the skin cache too); a material change
//!   re-evaluates its users. A frame with no changes does no per-mesh work.
//!   The TLAS rewrites only the instances that changed
//!   (`TlasManager::build_masked`); an instance joining or leaving writes its
//!   own surface rows (`crate::ray_table`), and moving writes none. An
//!   origin shift re-places every instance from its cached world matrix.
//! - **Spread out.** New BLASes are built under a per-frame triangle budget
//!   (a mesh joins the TLAS once its BLAS is built), and mesh evaluations
//!   under a per-frame count, nearest first, so a level loading does not stall
//!   one frame on thousands of builds. What waits is still traced where it is
//!   now. Built BLASes are compacted a few a frame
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
//!   first and the longest-waiting ahead of nearer ones, and recorded
//!   together (`helio_core::BlasBatch`); an instance over the budget keeps the
//!   BLAS of an earlier pose, and the parts of it that moved since shadow
//!   each other where they should not. Their rows
//!   (`RAY_INSTANCE_SKINNED`) point the tracer at the cache, so a hit shades
//!   from the skinned normal. One drawn as clusters is a cut of its finest
//!   level and traced as the level it shows: its rows say so
//!   (`RAY_INSTANCE_CUT`), so a ray does not meet the traced one from under
//!   it. Characters that show a shared pose
//!   (`helio_component::skinning::SharedPose`) share its BLAS too, built once
//!   and kept while the skin cache holds the pose, so a crowd costs rays an
//!   instance each. It is built under the same budget, as near as the nearest
//!   who shows it; until then they are traced as they were, and from then on,
//!   in the same frame, in the new one. Going on to the next pose is no
//!   evaluation: only the instance's BLAS and its rows' vertices change.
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
//!   has moved a twentieth of the radius, over several frames, and applies
//!   what changed at once.
//!
//! - **Ray structures of traced meshes only** (`stream_structures`, off by
//!   default). A loaded mesh whose every instance is culled keeps no BLAS: it
//!   is dropped once none was near for [`STRUCTURE_GRACE`], and built again,
//!   under the build budget, while an instance is still [`PREFETCH`] short of
//!   the criterion. A structure is only ever dropped when no instance in the
//!   TLAS uses it, so what is traced is what a scene holding all of them
//!   traces, unless the eye outruns the build budget: then an instance joins
//!   late (`helio_mesh_api::stats::RAY_INSTANCES_WAITING`).
//!
//! - **A limit on their memory** (`structure_memory_mb`, off by default). The
//!   structures are streamed as above, and where those of the meshes within the
//!   criterion take more than the limit, the meshes that look smallest, or one that
//!   takes most of it, are left out as if culled ([`crate::ray_budget`] decides, for
//!   all scenes of the device). The re-test measures how large each structure's
//!   meshes look, so the choice is made again when the eye has moved, when meshes
//!   came, and when the size of a structure became known. Builds wait while the memory they need is
//!   still being given back, so while a level loads the limit is passed only
//!   by what new structures take before they are compacted.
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
//! - **Cut-outs' micromaps** (`cut_out_micromaps`, on by default). On a
//!   device with opacity micromaps, a rigid mesh's BLAS is built again with
//!   what its alpha maps decide ahead of the rays
//!   ([`crate::cut_out_micromaps`]) once that is made, within the build
//!   budget: a ray then asks the shader only about a leaf's edge. Its cut-outs'
//!   textures and tests are therefore part of what the BLAS is.
//!
//! - **Emitters** (`helio_mesh_api::RAY_EMITTERS`): every traced section of
//!   a rigid mesh whose material may emit (`RAY_INSTANCE_EMITS`) holds a
//!   stable emitter slot (an `EmitterTable`), culled or not, with its
//!   transform and its shape (the section's triangles, its material, the
//!   material's revision); its rows name the slot
//!   (`RayInstance::emitter`), so the meshes' light sampler keeps one record
//!   a section instance whatever the TLAS's layout. Skinned and deforming
//!   meshes are not emitters (their triangles move in the object).
//!
//! How others do it: another engine's ray-tracing scene keeps one instance per
//! primitive with a BLAS per mesh LOD whose segments are its sections (hit
//! groups per segment), updated from primitive changes, BLAS builds
//! budgeted and compacted, and virtualized meshes traced through fallback
//! meshes; Lumen's hit lighting uses a surface cache instead of the material.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::{DMat4, DVec3, Vec3};
use helio_core::{
    BlasCounters, BlasGeometry, BlasManager, BlasMemory, BlasSegment, LayeredBlas,
    TlasInstanceInput, TlasManager,
};
use helio_mats::instance::{MaterialInstanceComponent, row_of};
use helio_mats::{MaterialProgram, MaterialPrograms};
use helio_mesh_api::{
    CanopyVolumes, EmitterShapeKey, EmitterTable, RAY_INSTANCE_CONSTANT_EMISSION,
    RAY_INSTANCE_EMITS, RAY_INSTANCE_GROUND, RAY_INSTANCE_MASKED, RAY_INSTANCE_SKINNED,
    RAY_INSTANCE_TWO_SIDED, RAY_SPACE_GROUP, RAY_SPACE_SLOTS, RayEmitterShape, RayEmitters,
    RayInstance, RayTransform,
};
use helio_pass_mesh_rays::RayTracingSettings;
use pulsar_scene_model::attachments::ComponentOwner;
use pulsar_scene_model::{SpaceSlot, Visibility};
use pulsar_scenedb::gpu::{GpuMirrorHandle, SceneGpuStore, VarLenHandle};
use pulsar_scenedb::{ChangeCursor, ChangeRead, ComponentChange, Entity, World};
use rayon::prelude::*;
// A crowd looks its entities up by the ten thousand a frame, and nobody
// outside chooses the keys.
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};

use crate::entity_map::EntityMap;

use crate::components::{
    MeshGeometryKey, MeshSectionDraw, SkeletalMeshComponent, StaticMeshComponent, StaticMeshDraw,
};
use crate::cut_out_micromaps::{CutOut, CutOutMesh, CutOutSection, Micromaps, SectionMicromaps};
use crate::instanced_mesh_rays::{NearInstances, RaySets, StandinInput, Structure};
use crate::mesh_materials::MeshMaterials;
use crate::mesh_places::{MeshPlaces, world_sphere};
use crate::plant_cards::PlantCards;
use crate::plant_scene::{Baking, PlantScene, Slots};
use crate::proxy_pool::ProxyPool;
use crate::ray_budget::Want;
use crate::ray_standins::{Brick, MeshShade, Shades};
use crate::ray_table::{RayPrograms, RayTable, runs};
use crate::shared_blas::{SharedBlases, SharedInner, SharedKey, SharedState};
use crate::skin_cache::{SkinCache, SkinCacheFrame, SkinnedInstance};

/// The finest level of each texture `handles` names, once each.
fn alpha_demand(
    handles: impl Iterator<Item = u32>,
) -> Vec<helio_textures::texture_demand::DemandEntry> {
    let mut ids: Vec<u32> = handles
        .map(pulsar_scenedb::gpu::texture_entry::handle_id)
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids.into_iter()
        .map(|id| helio_textures::texture_demand::DemandEntry { id, needed_mip: 0 })
        .collect()
}

/// How far away a mesh that is not traced yet counts as, while more meshes
/// changed than a frame takes: behind those the eye is next to.
const NEW_AT: f64 = 10.0;

/// The `budget` meshes of `dirty` to take now, and the rest with the frames
/// each has `waited`: nearest first, a mesh that waited counting as nearer by
/// its frames waited (none waits for ever).
fn nearest_first(
    dirty: HashSet<Entity>,
    waited: &HashMap<Entity, u32>,
    budget: usize,
    distance: impl Fn(Entity) -> f64,
) -> (Vec<Entity>, HashMap<Entity, u32>) {
    if dirty.len() <= budget {
        return (dirty.into_iter().collect(), HashMap::default());
    }
    let frames = |entity: &Entity| waited.get(entity).copied().unwrap_or(0);
    let mut all: Vec<(f64, Entity)> = dirty
        .into_iter()
        .map(|entity| {
            (
                distance(entity) / f64::from(frames(&entity).saturating_add(1)),
                entity,
            )
        })
        .collect();
    all.select_nth_unstable_by(budget, |a, b| a.0.total_cmp(&b.0));
    let later = all.split_off(budget);
    let later = later
        .into_iter()
        .map(|(_, entity)| (entity, frames(&entity).saturating_add(1)))
        .collect();
    (all.into_iter().map(|(_, entity)| entity).collect(), later)
}

/// How far past the culling thresholds a traced instance stays traced.
const CULLING_SLACK: f64 = 1.1;
/// The share of the culling radius the eye moves before the traced
/// instances are tested again.
const CULLING_RETEST: f64 = 0.05;
/// Meshes a frame of such a re-test looks at. Those it finds on the other side
/// of the criterion change together once it has looked at all, so the TLAS is
/// built once a re-test, not once a frame of it.
const CULLING_SWEEP: usize = 16 * 1024;

/// The share of the culling radius the eye moves before that under a memory limit:
/// it decides about meshes next to the eye, whose size changes in a few steps.
const LIMITED_RETEST: f64 = 0.0125;
/// Meshes a frame of a re-test looks at then: each looks its BLAS up.
const LIMITED_SWEEP: usize = 4 * 1024;
/// The least time between re-tests that only new meshes or sizes ask for.
const REPLAN: Duration = Duration::from_millis(500);
/// How long meshes are left out for the memory limit before a finding says so, and
/// what its numbers are rounded to.
const SHORT: Duration = Duration::from_secs(5);
const SHORT_STEP: u64 = 64 << 20;

/// How far past the culling thresholds a mesh's BLAS is held or built ahead.
const PREFETCH: f64 = 1.25;
/// How long a BLAS no near instance uses is kept.
const STRUCTURE_GRACE: Duration = Duration::from_secs(10);
/// How long BLASes wanted again may wait for the build budget unreported.
const LATE: Duration = Duration::from_secs(2);

/// Frames between two counts of what is traced, for the log line.
const STATS_EVERY: u32 = 64;

/// Meshes a core places, or has follow their poses, in one go: fewer are not
/// worth waking another.
const TOGETHER: usize = 128;
/// Frames between two looks for BLASes of shared poses nobody shows.
const POSED_SWEEP: u32 = 64;

/// The segments of a BLAS: first index (mesh-relative), index count and opacity
/// each. Shared, since a crowd's keys are copied by the thousand.
type Segments = Arc<[(u32, u32, bool)]>;

/// A BLAS: what geometry, and each segment's opacity.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum BlasKey {
    /// A loaded mesh's traced sections: first index (mesh-relative), index
    /// count and opacity each.
    Mesh {
        geometry: u128,
        sections: Segments,
        /// What decides the parts of each section that is a cut-out, where
        /// micromaps are used; empty for a mesh of none.
        cut_outs: Vec<Option<CutOut>>,
    },
    /// A skinned instance's own deforming BLAS (its entity's bits), its
    /// mesh and traced sections as a mesh's.
    Skinned {
        entity: u64,
        geometry: u128,
        sections: Segments,
    },
    /// A shared pose on a mesh (its number in the skin cache), traced by
    /// every instance that shows it; its mesh and sections as a skinned one's.
    Posed {
        pose: u64,
        geometry: u128,
        sections: Segments,
    },
    /// A deforming static mesh's own BLAS (its entity's bits; `Dynamic`
    /// movability): its vertices may change in place, so it is shared with
    /// no other instance, and its traced sections as a mesh's.
    Deforming { entity: u64, sections: Segments },
}

impl BlasKey {
    /// A shared pose's, for `pose` in its place.
    fn in_pose(&self, pose: u64) -> Self {
        let mut key = self.clone();
        if let Self::Posed { pose: before, .. } = &mut key {
            *before = pose;
        }
        key
    }

    /// What this BLAS is to every scene of the device, when it depends on its geometry alone
    /// (`crate::shared_blas`). A deforming, skinned or posed one is its scene's own.
    fn shared(&self) -> Option<SharedKey> {
        match self {
            Self::Mesh {
                geometry,
                sections,
                cut_outs,
            } => Some((*geometry, sections.clone(), cut_outs.clone())),
            Self::Skinned { .. } | Self::Posed { .. } | Self::Deforming { .. } => None,
        }
    }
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
        index_count: u32,
        revisions: (u64, u64),
    },
    /// A skinned instance's vertices in the skin cache (by its entity), its
    /// indices in the mesh pool from `first_index`.
    Skinned { first_index: u32 },
}

/// A deforming mesh BLAS's own copy of its indices. A refit must read them
/// from the buffer and offset its last build read them from (wgpu builds anew
/// otherwise), and the pool does not keep them there: SceneDB writes a
/// rewritten mesh to new ranges, as the uploaded handles still name the old.
struct OwnIndices {
    /// The content hash of the indices copied.
    topology: u64,
    buffer: wgpu::Buffer,
}

impl OwnIndices {
    /// The buffer of `kept` holding the `count` indices of hash `topology`,
    /// copied from `pool` at `first_index` into a new one if it holds others.
    fn current(
        kept: &mut Option<Self>,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        pool: &wgpu::Buffer,
        first_index: u32,
        count: u32,
        topology: u64,
    ) -> wgpu::Buffer {
        if let Some(own) = kept.as_ref().filter(|own| own.topology == topology) {
            return own.buffer.clone();
        }
        let size = u64::from(count) * 4;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("deforming BLAS indices"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::BLAS_INPUT,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(pool, u64::from(first_index) * 4, &buffer, 0, size);
        *kept = Some(Self {
            topology,
            buffer: buffer.clone(),
        });
        buffer
    }
}

struct Blas {
    id: u64,
    /// Meshes tracing it, culled ones too, and those of them that want it built
    /// ([`WorldRayScene::wants_structure`]).
    users: u32,
    near: u32,
    /// When the last of the latter left, until one comes back.
    idle_since: Option<Instant>,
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
    /// A deforming mesh's BLAS's indices, from its first build on.
    own_indices: Option<OwnIndices>,
    /// What its micromaps are made from, when it has cut-outs.
    cut_outs: Option<Arc<CutOutMesh>>,
    /// The memory limit leaves it out, as this scene last heard.
    left_out: bool,
    /// The largest angle one of its meshes spans, and the re-test that found it.
    looks: (u64, f64),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlasState {
    /// A shared one no near mesh uses: this scene holds nothing.
    Dropped,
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
    /// The program its material is evaluated by at a hit (its row's index of
    /// the published programs is given as its mesh is traced).
    program: MaterialProgram,
    /// The texture a ray reads a cut-out's alpha from (its handle), if it
    /// is one.
    alpha: Option<u32>,
    /// What decides its parts ahead of the rays, on a device that can use it.
    cut_out: Option<CutOut>,
}

/// Why a mesh is not traced. The first four are retried every frame (they
/// clear without a journaled change of the mesh); the others wait for one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Skip {
    Unloaded,
    Unmirrored,
    NoMaterials,
    Disabled,
    Hidden,
    Glass,
    PastBinding,
}

impl Skip {
    fn retried(self) -> bool {
        matches!(self, Self::Unloaded | Self::Unmirrored | Self::NoMaterials)
    }

    fn label(self) -> &'static str {
        match self {
            Self::Unloaded => "not loaded",
            Self::Unmirrored => "not on the GPU yet",
            Self::NoMaterials => "without materials",
            Self::Disabled => "disabled",
            Self::Hidden => "hidden",
            Self::Glass => "only glass",
            Self::PastBinding => "past the GPU's buffer binding limit",
        }
    }

    /// The frame statistic that counts it.
    fn stat(self) -> &'static str {
        use helio_mesh_api::stats;
        match self {
            Self::Unloaded => stats::RAY_SKIPPED_UNLOADED,
            Self::Unmirrored => stats::RAY_SKIPPED_UNMIRRORED,
            Self::NoMaterials => stats::RAY_SKIPPED_NO_MATERIALS,
            Self::Disabled => stats::RAY_SKIPPED_DISABLED,
            Self::Hidden => stats::RAY_SKIPPED_HIDDEN,
            Self::Glass => stats::RAY_SKIPPED_GLASS,
            Self::PastBinding => stats::RAY_SKIPPED_PAST_BINDING,
        }
    }
}

/// Whether the `count` elements at `offset` of a mesh pool end past what a shader can bind of
/// it. Said once in the log: a level that large is traced without those meshes.
fn past_binding(device: &wgpu::Device, offset: u32, count: u32, stride: u64) -> bool {
    let end = (u64::from(offset) + u64::from(count)) * stride;
    let limit = helio_mesh_api::storage_binding_limit(device);
    if end <= limit {
        return false;
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            "Meshes: the level's geometry is larger than one storage binding of this GPU \
             ({limit} bytes); the meshes past it are not ray traced"
        );
    });
    true
}

/// A traced mesh.
struct Traced {
    key: BlasKey,
    /// Its rows, a segment each, and the material instance of each.
    rows: Vec<RayInstance>,
    materials: Vec<Entity>,
    /// Each row's program, which its `program` indexes.
    programs: Vec<MaterialProgram>,
    world: DMat4,
    movable: bool,
    /// The coordinate space slot its owner is authored in.
    space: u32,
    /// Its TLAS instance, once its BLAS is built.
    slot: Option<usize>,
    /// Its first row of the table, while it has a slot.
    first_row: u32,
    /// Its BLAS's triangles and their count, for the build.
    source_hint: (Source, u64),
    /// What its BLAS's micromaps are made from, when it has cut-outs.
    cut_outs: Option<Arc<CutOutMesh>>,
    /// Its world bounding sphere (centre, radius), for the culling.
    center: DVec3,
    radius: f64,
    /// Its mesh-space bounding sphere.
    bounds_local: [f32; 4],
    /// Left out by the culling.
    culled: bool,
    /// Counted in its BLAS's `near`.
    near: bool,
    skinned: bool,
    /// Holds the mesh of an instance set (`crate::instanced_mesh_rays`): its BLAS and rows are
    /// used by the set's instances, itself it is nowhere and stays culled.
    template: bool,
}

/// A mesh the projection knows: its owner's ancestor chain (owner first),
/// and what it traces or why it does not.
struct Entry {
    /// Its place is held ([`MeshPlaces`]).
    placed: bool,
    state: Result<Traced, Skip>,
}

/// What it takes everyone traced in one shared pose, on one mesh with the same
/// traced sections, to be traced in the next.
struct PoseStep {
    before: BlasKey,
    pose: u64,
    /// The next one's BLAS, its number and its state.
    key: BlasKey,
    id: u64,
    state: BlasState,
    /// Who took it, and those of them that are near.
    users: u32,
    near: u32,
}

/// Some of those who follow their shared poses ([`WorldRayScene::follow_poses`]),
/// as one core finds them.
#[derive(Default)]
struct Followers {
    /// Each one's first vertex in the skin cache, and which of `steps` it takes
    /// if its pose is another.
    who: Vec<(Entity, (u32, Option<u32>))>,
    /// The key each step starts from, the pose it goes to and the triangles.
    steps: Vec<(BlasKey, u64, (Source, u64))>,
    /// Those of whom more changed than the pose.
    others: Vec<Entity>,
}

impl Followers {
    /// Add `entity`, which `entry` is of; `None` when it is to be evaluated.
    fn add(
        &mut self,
        entry: Option<&Entry>,
        skin: Option<SkinnedInstance>,
        entity: Entity,
    ) -> Option<()> {
        let traced = entry?.state.as_ref().ok()?;
        let BlasKey::Posed { pose: before, .. } = &traced.key else {
            return None;
        };
        let skin = skin?;
        let pose = skin.shared?;
        if traced.rows.first().map(|row| row.base_vertex) != Some(skin.mesh_vertex) {
            return None;
        }
        let step = (pose != *before).then(|| {
            let known =
                (self.steps.iter()).position(|(from, to, _)| *to == pose && *from == traced.key);
            known.unwrap_or_else(|| {
                self.steps
                    .push((traced.key.clone(), pose, traced.source_hint));
                self.steps.len() - 1
            }) as u32
        });
        self.who.push((entity, (skin.cache_vertex, step)));
        Some(())
    }
}

/// What came of one who follows its shared pose.
enum Followed {
    /// It is traced in it: its TLAS instance and rows, if it has any, read from
    /// `vertex` of the skin cache now.
    Traced {
        step: Option<u32>,
        near: bool,
        rows: Option<(usize, u32, usize)>,
        vertex: u32,
    },
    /// The pose is not built yet.
    Waits(u32),
    /// It is to be evaluated.
    Not,
}

/// The shared pose a character shows and is not traced in yet.
struct PoseWait {
    key: BlasKey,
    /// More of it changed than the pose: it is evaluated once that is built.
    whole: bool,
}

/// Where a mesh that moved is now.
struct Placed {
    entity: Entity,
    slot: Option<usize>,
    /// Its matrix as the TLAS takes it.
    transform: [f32; 12],
    /// It has light sources among its rows.
    emits: bool,
    /// The culling traces it and did not before, or its BLAS is wanted and
    /// was not, or the other way round.
    changes_sides: bool,
}

/// The journals the projection follows.
struct Cursors {
    meshes: ChangeCursor,
    skeletal: ChangeCursor,
    mesh_materials: ChangeCursor,
    owners: ChangeCursor,
    materials: ChangeCursor,
    visibility: ChangeCursor,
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
    skipped: Vec<(Skip, usize)>,
}

/// The ray-traced scene of an engine world's meshes; see the module doc.
pub struct WorldRayScene {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    /// The deforming, skinned and volume box BLASes: this scene's own.
    blas: BlasManager,
    /// The static meshes' BLASes, shared with the device's other scenes.
    shared: Arc<SharedBlases>,
    tlas: TlasManager,
    blases: HashMap<BlasKey, Blas>,
    build_queue: VecDeque<BlasKey>,
    /// Built BLASes whose micromaps are to be asked for or are being made, and
    /// the count of bound images at which those with cut-outs were last asked.
    micromaps_due: Vec<BlasKey>,
    images_bound: u32,
    /// BLASes without a near mesh, by when that began, and this frame's time.
    idle: VecDeque<(Instant, BlasKey)>,
    now: Instant,
    /// How many of `blases` are [`BlasState::Dropped`].
    dropped: usize,
    /// Since when BLASes wanted again wait to be built, and the finding on it.
    late_since: Option<Instant>,
    late: LateFinding,
    /// This scene's name in the device's memory plan, the generation of the plan
    /// it follows, and the finding on what that leaves out.
    budget_id: u64,
    plan_seen: u64,
    short_since: Option<Instant>,
    short: ShortFinding,
    /// Meshes the plan does not know came, or one it leaves out moved; the plan
    /// changed; and when the last re-test began, by its number.
    unplanned: bool,
    replanned: bool,
    swept_at: Option<Instant>,
    sweep_number: u64,
    /// Builds wait for memory.
    held_back: bool,
    /// Shared poses whose BLAS is not built, and the frames since those
    /// nobody shows were dropped.
    posed_queue: Vec<BlasKey>,
    posed_swept: u32,
    next_id: u64,
    entries: EntityMap<Entry>,
    /// Meshes whose skip clears without a journaled change.
    waiting: HashSet<Entity>,
    /// Characters traced in the pose before until the BLAS of the shared one
    /// they show is built.
    pose_waits: HashMap<Entity, PoseWait>,
    /// Characters with a BLAS of their own that are traced in the pose before, and
    /// how far the nearest is.
    late_refits: (usize, f64),
    /// Traced meshes whose BLAS is not built yet.
    awaiting_blas: HashSet<Entity>,
    /// TLAS order: the mesh of each instance, its input and shadow mask.
    slots: Vec<Entity>,
    instances: Vec<TlasInstanceInput>,
    masks: Vec<u8>,
    /// The instances' surface rows and sheet tints (`crate::ray_table`).
    table: RayTable,
    /// The ground meshes in the TLAS and where it changed (`ground_changes`).
    ground: ground_changes::Grounds,
    /// Each TLAS instance's sheet tint for the sun's rays
    /// (`helio_frame_api::rays::RAY_TRANSMISSION`: a header, then one row an
    /// instance; zero: opaque), while some instance is glass.
    /// Whether the buffer is published and holds every slot's tint.
    sun_rows: bool,
    transmission_buffer: Option<wgpu::Buffer>,
    /// Glass stops the sun like a solid (`TransparencySettings::opaque_shadows`):
    /// no sun rows are published, so the sun's rays take every hit as opaque.
    opaque_glass_shadows: bool,
    /// Instances joined or left since the table was last uploaded.
    table_dirty: bool,
    /// The meshes the culling's current re-test has still to look at, and
    /// those it found on the other side of the criterion.
    sweep: Vec<Entity>,
    flips: Vec<Entity>,
    instances_buffer: Option<wgpu::Buffer>,
    /// Each TLAS instance's transform (`RAY_INSTANCE_TRANSFORMS`), and the
    /// slots whose transform changed since it was last written (every slot
    /// after the origin moves).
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
    alpha_demand: Vec<helio_textures::texture_demand::DemandEntry>,
    alpha_stale: bool,
    /// The programs rows name (`RAY_PROGRAMS`): those of the traced meshes'
    /// materials, published with the TLAS.
    programs: RayPrograms,
    /// Meshes to re-evaluate past last frame's budget.
    /// (each with the frames it has waited).
    pending: HashMap<Entity, u32>,
    /// The material rows', keys' and texture data's flush sequences the
    /// surfaces were last read at ([`Self::refresh_surfaces`]).
    materials_seen: (u64, u64, u64),
    tlas_ok: bool,
    logged: Option<Stats>,
    /// Something [`Self::stats`] counts may have changed since it was last
    /// counted: counting walks every mesh, so a still scene does not.
    stats_stale: bool,
    /// Frames until it is counted again.
    stats_wait: u32,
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
    /// The emitting sections' stable slots and shapes, and this frame's
    /// payload of them (`None`: no emitter).
    emitters: EmitterTable,
    emitters_payload: Option<Arc<RayEmitters>>,
    /// Each material instance's revision: bumped on every change of it, so
    /// an emitting shape of a changed material is a new shape (baked again).
    material_revisions: HashMap<Entity, u64>,
    /// The nearest instances of the mesh instance sets, in the slots before the plants'
    /// (`crate::instanced_mesh_rays`), and the sets they are of.
    near: NearInstances,
    ray_sets: Arc<RaySets>,
    /// The set meshes' covering areas for the stand-ins, those still to be
    /// measured, and what they were measured for.
    shades: Shades,
    shades_wanted: Vec<Entity>,
    shades_for: (u64, u32),
    shades_revision: u64,
    shades_waiting: u32,
    /// The stand-ins' bricks, made on first use.
    bricks: Option<Vec<StandinBrick>>,
    /// The plants that are no entities (`RayPlants`), at the end of the TLAS's slots (`crate::plant_scene`).
    plants: PlantScene,
    /// What the bricks' and the plants' triangles and pictures are in.
    proxies: ProxyPool,
    /// [`Self::prepare`] left something to [`Self::record`].
    prepared: bool,
    /// The canopy cover grid for the far sun (`crate::canopy_cover`), its buffer, and what it was built for.
    cover: Option<crate::canopy_cover::CoverGrid>,
    cover_buffer: Option<wgpu::Buffer>,
    cover_built: Option<(DVec3, u64, usize, f32)>,
    /// The frame origin and sky occlusion scale the buffer was uploaded for.
    cover_uploaded: Option<(DVec3, f32)>,
}

/// A depth's brick in the proxy pool and its BLAS (none where it could not be built).
type StandinBrick = (Option<u64>, Brick);

/// Triangles of set meshes measured for the stand-ins a frame, at least one mesh's.
const SHADE_TRIANGLES: usize = 1 << 20;
/// Frames the stand-ins wait for the last meshes before they are gathered without them.
const SHADE_WAIT: u32 = 60;

impl WorldRayScene {
    /// `None` without hardware ray queries on `device`.
    /// `plant_cards` are those of the plants that are no entities.
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        plant_cards: PlantCards,
    ) -> Option<Self> {
        let tlas = TlasManager::new(device.clone(), 1);
        if !tlas.is_rt_available() {
            return None;
        }
        Some(Self {
            blas: BlasManager::new(device.clone()),
            shared: SharedBlases::of(&device),
            tlas,
            device,
            queue,
            blases: HashMap::default(),
            build_queue: VecDeque::new(),
            micromaps_due: Vec::new(),
            images_bound: 0,
            idle: VecDeque::new(),
            now: Instant::now(),
            dropped: 0,
            late_since: None,
            late: LateFinding::default(),
            budget_id: next_scene(),
            plan_seen: 0,
            short_since: None,
            short: ShortFinding::default(),
            unplanned: false,
            replanned: false,
            swept_at: None,
            sweep_number: 0,
            held_back: false,
            posed_queue: Vec::new(),
            posed_swept: 0,
            next_id: 0,
            entries: EntityMap::default(),
            waiting: HashSet::default(),
            pose_waits: HashMap::default(),
            late_refits: (0, f64::INFINITY),
            awaiting_blas: HashSet::default(),
            slots: Vec::new(),
            instances: Vec::new(),
            masks: Vec::new(),
            table: RayTable::default(),
            ground: Default::default(),
            sun_rows: false,
            transmission_buffer: None,
            opaque_glass_shadows: false,
            table_dirty: true,
            sweep: Vec::new(),
            flips: Vec::new(),
            instances_buffer: None,
            transforms_buffer: None,
            moved_slots: Vec::new(),
            all_moved: true,
            space_groups: [u32::MAX; RAY_SPACE_SLOTS],
            space_groups_buffer: None,
            origin: DVec3::ZERO,
            cursors: None,
            changes: Vec::new(),
            surfaces: HashMap::default(),
            alpha_demand: Vec::new(),
            alpha_stale: false,
            programs: RayPrograms::default(),
            pending: HashMap::default(),
            materials_seen: (0, 0, 0),
            tlas_ok: false,
            logged: None,
            stats_stale: true,
            stats_wait: 0,
            warned: false,
            skinned: HashSet::default(),
            skinned_vertices: None,
            settings: RayTracingSettings::default(),
            eye: DVec3::ZERO,
            tested_at: None,
            culled: 0,
            emitters: EmitterTable::default(),
            emitters_payload: None,
            material_revisions: HashMap::default(),
            near: NearInstances::default(),
            ray_sets: Arc::default(),
            shades: Shades::default(),
            shades_wanted: Vec::new(),
            shades_for: (0, 0),
            shades_revision: 0,
            shades_waiting: 0,
            bricks: None,
            plants: PlantScene::new(plant_cards),
            proxies: ProxyPool::default(),
            cover: None,
            cover_buffer: None,
            cover_built: None,
            cover_uploaded: None,
            prepared: false,
        })
    }

    /// Bring the TLAS up to date with `world`, in the frame whose world
    /// origin is `origin` and whose eye is `eye` (world space), recording
    /// its BLASes' builds into `encoder` after the skin cache's pass (`skins`,
    /// which did `skin_frame` this frame). Call after the world's GPU mirror is
    /// flushed (the BLASes read the mirrored geometry), then let go of the
    /// world and [`Self::record`].
    #[expect(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        world: &World,
        origin: DVec3,
        eye: DVec3,
        settings: RayTracingSettings,
        skins: &mut SkinCache,
        skin_frame: &SkinCacheFrame,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        self.prepared = false;
        let Some(mirror) = world.gpu_mirror() else {
            return;
        };
        let store = mirror.store();
        // Compact the BLASes built in earlier frames (a few a frame).
        self.blas.maintain(&self.queue);
        self.shared.lock().blas.maintain(&self.queue);
        // A new criterion re-tests every traced instance.
        if settings != self.settings {
            if settings.cut_out_micromaps != self.settings.cut_out_micromaps {
                self.pending
                    .extend(self.entries.keys().iter().map(|entity| (*entity, 0)));
            }
            self.settings = settings;
            if settings.structure_bytes.is_none() {
                self.leave_plan();
            }
            self.tested_at = None;
            self.sweep.clear();
            self.flips.clear();
            self.near.retest();
        }
        self.eye = eye;
        self.now = Instant::now();
        self.skinned_vertices = Some(skins.buffer().clone());
        let waited = std::mem::take(&mut self.pending);
        let mut dirty: HashSet<Entity> = waited.keys().copied().collect();
        {
            profiling::profile_scope!("ray_scene: read changes");
            self.read_changes(world, store, skins.places(), &mut dirty);
        }
        dirty.extend(self.waiting.drain());
        let far = (settings.culling_radius * CULLING_RETEST).max(1.0);
        {
            profiling::profile_scope!("ray_scene: stand-in meshes");
            self.measure_shades(world, mirror);
        }
        let standins = StandinInput {
            shades: self.shades.clone(),
            revision: self.shades_revision,
            radius: settings.culling_radius,
        };
        dirty.extend(self.near.gather(
            &self.ray_sets,
            &standins,
            eye,
            far,
            move |distance, radius| settings.traces(distance, radius, 1.0),
        ));
        // Material rows or keys the mirror flushed (an instance bound its
        // loaded material, a graph compiled): the surfaces read from them.
        {
            profiling::profile_scope!("ray_scene: refresh surfaces");
            self.refresh_surfaces(store, mirror, world, &mut dirty);
        }
        // Skinned instances the cache moved or dropped: their rows follow. Most
        // only went on to the next shared pose.
        {
            profiling::profile_scope!("ray_scene: follow poses");
            let moved = skin_frame.moved.iter().copied();
            let followed: Vec<Entity> = moved.filter(|entity| !dirty.contains(entity)).collect();
            self.follow_poses(skins, &followed, |entity| {
                dirty.insert(entity);
            });
        }
        // A budget of meshes a frame; the rest wait for the next frames (a
        // level loading spreads over them).
        let evaluated = {
            profiling::profile_scope!("ray_scene: evaluate meshes");
            let distance = |entity| match self.entries.get(&entity).map(|entry| &entry.state) {
                Some(Ok(traced)) => traced.center.distance(eye),
                _ => NEW_AT,
            };
            let (now, later) = nearest_first(dirty, &waited, self.settings.mesh_updates, distance);
            self.pending = later;
            for &entity in &now {
                self.evaluate(world, mirror, store, skins, entity);
            }
            now.len()
        };
        self.release_unused_programs();
        {
            profiling::profile_scope!("ray_scene: place moved");
            // Those that wait too: what they were is traced where they are now.
            self.place(skins.places());
        }
        self.follow_plan();
        self.retest();
        self.drop_idle();
        if origin != self.origin {
            profiling::profile_scope!("ray_scene: rebase to the new origin");
            self.origin = origin;
            for (slot, entity) in self.slots.iter().enumerate() {
                if let Some(Ok(traced)) = self.entries.get(entity).map(|e| &e.state) {
                    self.instances[slot].transform = tlas_transform(traced.world, origin);
                }
            }
            self.all_moved = true;
            self.near.invalidate();
            // Every emitter, culled ones too, in the new frame.
            for (entity, entry) in self.entries.iter() {
                if let Ok(traced) = &entry.state {
                    let owner = entity_bits(*entity);
                    let transform = tlas_transform(traced.world, origin);
                    for section in 0..traced.rows.len() as u32 {
                        self.emitters.set_transform(owner, section, transform);
                    }
                }
            }
        }
        // A re-test's changes are left out: counting walks every mesh, and
        // the line it logs is about what is traced, not where the eye is.
        self.stats_stale |= evaluated > 0 || !self.build_queue.is_empty();
        {
            profiling::profile_scope!("ray_scene: build BLASes");
            self.build_blases(mirror, encoder);
        }
        {
            profiling::profile_scope!("ray_scene: refit skinned");
            self.refit_skinned(store, skins, encoder);
        }
        {
            profiling::profile_scope!("ray_scene: show built poses");
            self.show_built_poses(world, mirror, store, skins);
        }
        {
            profiling::profile_scope!("ray_scene: admit built");
            self.admit_built();
        }
        self.report_late();
        self.report_short();
        {
            profiling::profile_scope!("ray_scene: mesh instance sets");
            if self.ray_sets.standins.on {
                self.ensure_bricks(encoder);
            }
            self.sync_near();
        }
        {
            profiling::profile_scope!("ray_scene: plants");
            self.sync_plants(world, encoder);
            self.sync_cover(world);
        }
        self.prepared = true;
    }

    /// Uploads what [`Self::prepare`] changed: a crowd's worth of work that
    /// reads no world, so whoever waits to write to it need not wait for this.
    /// Then [`Self::record`].
    ///
    /// Whether [`Self::scene_rays`] is what it will be once the TLAS is
    /// recorded, so it may be published before that. Not for the first TLAS, one
    /// that has to grow, and one after a build that failed.
    pub fn upload(&mut self) -> bool {
        if !self.prepared {
            return true;
        }
        if self.table_dirty {
            profiling::profile_scope!("ray_scene: upload table");
            self.upload_table();
        }
        {
            profiling::profile_scope!("ray_scene: upload transforms");
            self.write_transforms();
        }
        self.emitters_payload = self.emitters.upload(&self.device, &self.queue);
        self.tlas_ok && self.tlas.holds(self.instances.len())
    }

    /// Records the TLAS into the `encoder` [`Self::prepare`] was given, on any
    /// thread. Submit it, and publish [`Self::scene_rays`] with
    /// [`Self::programs`]. Adds the acceleration structures' stats to `stats`.
    pub fn record(&mut self, encoder: &mut wgpu::CommandEncoder, stats: &helio_core::FrameStats) {
        if !self.prepared {
            return;
        }
        profiling::profile_scope!("ray_scene: TLAS and report");
        let published = self.tlas.shared().filter(|_| self.tlas_ok);
        // Every shared BLAS it takes was built and submitted before this records.
        let mut shared = self.shared.lock();
        let blases = LayeredBlas {
            own: &self.blas,
            shared: &shared.blas,
        };
        match self
            .tlas
            .build_masked(encoder, &self.instances, &blases, &self.masks)
        {
            Ok(()) => {
                self.tlas_ok = true;
                self.warned = false;
            }
            Err(error) => {
                self.tlas_ok = false;
                // The frame may trace it already: it finds nothing.
                encoder.build_acceleration_structures(
                    std::iter::empty::<&wgpu::BlasBuildEntry<'_>>(),
                    published.as_deref(),
                );
                if !self.warned {
                    self.warned = true;
                    tracing::warn!(
                        "Meshes: the ray-traced scene's TLAS failed ({error}); rays see no meshes"
                    );
                }
            }
        }
        shared.blas.report(stats);
        let (mut built, mut making) = (0, 0);
        for micromaps in shared.micromaps.values() {
            built += u64::from(micromaps.built);
            making += u64::from(micromaps.making.is_some());
        }
        let left_out = shared.budget.left_out();
        let limit = shared.budget.limit().unwrap_or(0);
        for (name, value) in [
            (
                helio_mesh_api::stats::RAY_STRUCTURES_LEFT_OUT,
                left_out.structures,
            ),
            (
                helio_mesh_api::stats::RAY_STRUCTURES_LEFT_OUT_BYTES,
                left_out.bytes,
            ),
            (helio_mesh_api::stats::RAY_STRUCTURES_LIMIT_BYTES, limit),
        ] {
            stats.add_named(name, value);
        }
        stats.add_named(helio_mesh_api::stats::RAY_MICROMAPS, built);
        stats.add_named(helio_mesh_api::stats::RAY_MICROMAPS_MAKING, making);
        drop(shared);
        self.blas.report(stats);
        self.tlas.report(stats);
        let (standins, standins_left_out) = self.near.standins();
        stats.add_named(
            helio_mesh_api::stats::RAY_INSTANCES,
            (self.slots.len() - self.plants.len() - standins) as u64,
        );
        stats.add_named(helio_mesh_api::stats::RAY_STANDINS, standins as u64);
        stats.add_named(
            helio_mesh_api::stats::RAY_STANDINS_LEFT_OUT,
            standins_left_out as u64,
        );
        let (groups, plants, bytes) = self.plants_traced();
        stats.add_named(helio_mesh_api::stats::RAY_PLANT_GROUPS, groups);
        stats.add_named(helio_mesh_api::stats::RAY_PLANTS, plants);
        stats.add_named(helio_mesh_api::stats::RAY_PLANT_BYTES, bytes);
        stats.add_named(
            helio_mesh_api::stats::RAY_INSTANCES_CULLED,
            self.culled as u64,
        );
        stats.add_named(
            helio_mesh_api::stats::RAY_STRUCTURES,
            (self.blases.len() - self.dropped) as u64,
        );
        stats.add_named(
            helio_mesh_api::stats::RAY_STRUCTURES_DROPPED,
            self.dropped as u64,
        );
        stats.add_named(
            helio_mesh_api::stats::RAY_INSTANCES_WAITING,
            self.awaiting_blas.len() as u64,
        );
        let (late, nearest) = self.late_poses();
        stats.add_named(helio_mesh_api::stats::RAY_POSES_LATE, late as u64);
        stats.add_named(
            helio_mesh_api::stats::RAY_POSES_LATE_NEAREST_CM,
            nearest.map_or(0, |metres| (metres * 100.0).ceil() as u64),
        );
        stats.add_named(
            helio_mesh_api::stats::RAY_PROGRAMS,
            self.programs.list().programs().len() as u64,
        );
        self.log_stats();
        stats.add_named(
            helio_mesh_api::stats::RAY_BUILDS_QUEUED,
            self.build_queue.len() as u64,
        );
        if let Some(settled) = &self.logged {
            stats.add_named(
                helio_mesh_api::stats::RAY_BUILDS_FAILED,
                settled.failed as u64,
            );
            for (skip, meshes) in &settled.skipped {
                stats.add_named(skip.stat(), *meshes as u64);
            }
        }
    }

    /// The culling's re-test: begun when the eye has moved far enough,
    /// looking at a slice of the meshes a frame, applied when it has looked
    /// at them all.
    fn retest(&mut self) {
        profiling::profile_scope!("ray_scene: culling re-test");
        let limited = self.settings.structure_bytes.is_some();
        let step = if limited {
            LIMITED_RETEST
        } else {
            CULLING_RETEST
        };
        let far = (self.settings.culling_radius * step).max(1.0);
        if self.sweep.is_empty()
            && (self.tested_at.is_none_or(|at| at.distance(self.eye) > far)
                || (limited && self.plan_is_due()))
        {
            self.tested_at = Some(self.eye);
            self.swept_at = Some(self.now);
            self.sweep_number += 1;
            (self.unplanned, self.replanned) = (false, false);
            self.flips.clear();
            self.sweep.extend(
                self.entries
                    .iter()
                    .filter(|(_, e)| e.state.is_ok())
                    .map(|(entity, _)| *entity),
            );
            if self.sweep.is_empty() {
                self.plan();
            }
        }
        if self.sweep.is_empty() {
            return;
        }
        let slice = if limited {
            LIMITED_SWEEP
        } else {
            CULLING_SWEEP
        };
        let rest = self.sweep.len().saturating_sub(slice);
        for at in rest..self.sweep.len() {
            let entity = self.sweep[at];
            if let Some(Ok(traced)) = self.entries.get(&entity).map(|e| &e.state) {
                if limited
                    && wants_built(&self.settings, self.eye, traced, false)
                    && let Some(blas) = self.blases.get_mut(&traced.key)
                {
                    let looks = looks(self.eye, traced);
                    blas.looks = match blas.looks {
                        (number, largest) if number == self.sweep_number => {
                            (number, largest.max(looks))
                        }
                        _ => (self.sweep_number, looks),
                    };
                }
                if self.culls(traced) != traced.culled
                    || self.wants_structure(traced) != traced.near
                {
                    self.flips.push(entity);
                }
            }
        }
        self.sweep.truncate(rest);
        if self.sweep.is_empty() {
            for entity in std::mem::take(&mut self.flips) {
                self.cull(entity);
            }
            self.plan();
        }
    }

    /// Whether the memory limit should be applied again though the eye is still.
    fn plan_is_due(&self) -> bool {
        self.replanned
            || (self
                .swept_at
                .is_none_or(|at| self.now.saturating_duration_since(at) >= REPLAN)
                && (self.unplanned || self.shared.lock().plan_is_stale()))
    }

    /// Tells the device's memory plan what the re-test that just ended found.
    fn plan(&mut self) {
        let Some(limit) = self.settings.structure_bytes else {
            return;
        };
        let wants = self
            .blases
            .iter()
            .filter(|(_, blas)| {
                blas.looks.0 == self.sweep_number && blas.state != BlasState::Failed
            })
            .filter_map(|(key, blas)| {
                let want = Want {
                    importance: blas.looks.1,
                    triangles: blas.triangles,
                };
                Some((key.shared()?, want))
            })
            .collect();
        self.shared.lock().plan(self.budget_id, limit, wants);
        self.follow_plan();
    }

    /// Takes over which BLASes the device's memory plan leaves out, if that changed
    /// (another scene may have changed it): the next re-test culls their meshes.
    fn follow_plan(&mut self) {
        if self.settings.structure_bytes.is_none() {
            return;
        }
        let shared = self.shared.lock();
        if shared.budget.generation() == self.plan_seen {
            return;
        }
        self.plan_seen = shared.budget.generation();
        self.replanned = true;
        for (key, blas) in &mut self.blases {
            blas.left_out = key
                .shared()
                .is_some_and(|key| shared.budget.leaves_out(&key));
        }
    }

    /// The memory limit is gone: nothing is left out for it.
    fn leave_plan(&mut self) {
        self.shared.lock().budget.withdraw(self.budget_id);
        self.plan_seen = 0;
        for blas in self.blases.values_mut() {
            blas.left_out = false;
        }
    }

    /// Says so while the memory limit has left meshes out for longer than [`SHORT`].
    fn report_short(&mut self) {
        let left_out = self.settings.structure_bytes.and_then(|limit| {
            let left_out = self.shared.lock().budget.left_out();
            let short = left_out.bytes.div_ceil(SHORT_STEP) * SHORT_STEP;
            (left_out.structures > 0).then_some((limit, short))
        });
        if left_out.is_none() {
            self.short_since = None;
        }
        let since = left_out.map(|_| *self.short_since.get_or_insert(self.now));
        let told = since.is_some_and(|since| self.now.saturating_duration_since(since) > SHORT);
        self.short.set(left_out.filter(|_| told));
    }

    /// Says so while BLASes wanted again have waited longer than [`LATE`].
    fn report_late(&mut self) {
        // One that waits for memory is no matter of the build budget.
        if self.build_queue.is_empty() || self.held_back {
            self.late_since = None;
        }
        let late = self
            .late_since
            .is_some_and(|since| self.now.saturating_duration_since(since) > LATE);
        self.late.set(late.then_some(self.settings.build_triangles));
    }

    /// Whether the criterion leaves `traced` out at this frame's eye.
    fn culls(&self, traced: &Traced) -> bool {
        leaves_out(&self.settings, self.eye, traced, self.no_memory(traced))
    }

    /// Whether `traced` wants its BLAS built at this frame's eye ([`wants_built`]).
    fn wants_structure(&self, traced: &Traced) -> bool {
        wants_built(&self.settings, self.eye, traced, self.no_memory(traced))
    }

    /// Whether the memory limit leaves `traced`'s BLAS out.
    fn no_memory(&self, traced: &Traced) -> bool {
        self.settings.structure_bytes.is_some()
            && self
                .blases
                .get(&traced.key)
                .is_some_and(|blas| blas.left_out)
    }

    /// One near mesh more for the BLAS `key`, whose triangles are at `source`: it
    /// is built if this scene holds none.
    fn want(&mut self, key: &BlasKey, source: (Source, u64)) {
        let Some(blas) = self.blases.get_mut(key) else {
            return;
        };
        blas.near += 1;
        blas.idle_since = None;
        if let (BlasState::Dropped, Some(shared)) = (blas.state, key.shared()) {
            blas.id = self.shared.acquire(&shared);
            blas.state = BlasState::Queued;
            // Where its triangles are now.
            (blas.source, blas.triangles) = source;
            self.dropped -= 1;
            self.build_queue.push_back(key.clone());
        }
    }

    /// One near mesh less for the BLAS `key`.
    fn unwant(&mut self, key: &BlasKey) {
        let Some(blas) = self.blases.get_mut(key) else {
            return;
        };
        blas.near -= 1;
        if blas.near == 0 {
            blas.idle_since = Some(self.now);
            if blas.left_out {
                self.drop_structure(key);
            } else {
                self.idle.push_back((self.now, key.clone()));
            }
        }
    }

    /// Lets go of the shared BLAS `key`, which no near mesh uses.
    fn drop_structure(&mut self, key: &BlasKey) {
        let (Some(blas), Some(shared)) = (self.blases.get_mut(key), key.shared()) else {
            return;
        };
        if matches!(blas.state, BlasState::Dropped | BlasState::Failed) {
            return;
        }
        blas.state = BlasState::Dropped;
        blas.idle_since = None;
        self.dropped += 1;
        self.shared.lock().release(&shared);
    }

    /// Drops the BLASes no near mesh has used for [`STRUCTURE_GRACE`], or at all while
    /// builds wait for memory.
    fn drop_idle(&mut self) {
        if self.idle.is_empty() {
            return;
        }
        let short =
            self.settings.structure_bytes.is_some() && self.shared.lock().budget.is_waiting();
        let grace = if short {
            Duration::ZERO
        } else {
            STRUCTURE_GRACE
        };
        while let Some((since, _)) = self.idle.front() {
            if self.now.saturating_duration_since(*since) < grace {
                return;
            }
            let Some((since, key)) = self.idle.pop_front() else {
                return;
            };
            let Some(blas) = self.blases.get_mut(&key) else {
                continue;
            };
            // Wanted again since, or gone idle once more; a shared pose's is
            // `sweep_posed`'s to drop.
            if blas.idle_since != Some(since) || matches!(key, BlasKey::Posed { .. }) {
                continue;
            }
            if blas.users == 0 {
                self.remove_structure(&key);
            } else {
                self.drop_structure(&key);
            }
        }
    }

    /// Forgets the BLAS `key`, freeing what this scene holds of it.
    fn remove_structure(&mut self, key: &BlasKey) {
        let Some(blas) = self.blases.remove(key) else {
            return;
        };
        match key.shared() {
            Some(_) if blas.state == BlasState::Dropped => self.dropped -= 1,
            Some(shared) => self.shared.lock().release(&shared),
            None => self.blas.remove_blas(blas.id),
        }
    }

    /// The counters (builds, refits, compactions) of the BLASes this scene traces: its own and
    /// the device's shared ones.
    pub fn blas_counters(&self) -> BlasCounters {
        let own = self.blas.counters();
        let shared = self.shared.lock().blas.counters();
        BlasCounters {
            builds: own.builds + shared.builds,
            refits: own.refits + shared.refits,
            policy_rebuilds: own.policy_rebuilds + shared.policy_rebuilds,
            compactions: own.compactions + shared.compactions,
            scratch_bytes: own.scratch_bytes + shared.scratch_bytes,
        }
    }

    /// The BLASes only this scene holds.
    pub fn own_blas_memory(&self) -> BlasMemory {
        self.blas.memory()
    }

    /// The plants traced that are no entities (`crate::plant_scene`): their groups, how many they are, and the
    /// bytes of their corners and pictures.
    pub fn plants_traced(&self) -> (u64, u64, u64) {
        (
            self.plants.len() as u64,
            self.plants.plants(),
            self.plants.bytes(&self.proxies),
        )
    }

    /// The static mesh BLASes of the device, shared by every scene on it.
    pub fn shared_blas_memory(&self) -> BlasMemory {
        self.shared.lock().blas.memory()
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
        self.programs.list().clone()
    }

    /// The emitting sections (`helio_mesh_api::RAY_EMITTERS`), to publish
    /// with [`Self::scene_rays`] (`None`: no emitter, publish none).
    pub fn emitters(&self) -> Option<Arc<RayEmitters>> {
        self.emitters_payload.clone()
    }

    /// Rows that are ground foliage grows on (`helio_mesh_api::RAY_GROUND_ROWS`),
    /// to publish with [`Self::scene_rays`].
    pub fn ground_rows(&self) -> u32 {
        self.table.ground()
    }

    /// The frame's ray-traced scene, after [`Self::prepare`].
    pub fn scene_rays(&self) -> Option<helio_frame_api::rays::SceneRays> {
        if !self.tlas_ok {
            return None;
        }
        let mut rays = helio_frame_api::rays::SceneRays::new(self.tlas.shared()?);
        if let Some(instances) = &self.instances_buffer {
            rays = rays.with(helio_mesh_api::RAY_INSTANCES, instances.clone());
        }
        if let Some(transforms) = &self.transforms_buffer {
            rays = rays.with(helio_mesh_api::RAY_INSTANCE_TRANSFORMS, transforms.clone());
        }
        if let Some(transmission) = self.transmission_buffer.as_ref().filter(|_| self.sun_rows) {
            rays = rays.with(
                helio_frame_api::rays::RAY_TRANSMISSION,
                transmission.clone(),
            );
        }
        if let Some(groups) = &self.space_groups_buffer {
            rays = rays.with(helio_mesh_api::RAY_SPACE_GROUPS, groups.clone());
        }
        let held = self.plants.len() > 0 || self.near.standins().0 > 0;
        if let Some(pool) = self.proxies.buffers().filter(|_| held) {
            rays = rays
                .with(
                    helio_mesh_api::RAY_PROXY_VERTICES,
                    pool.vertices.buffer.clone(),
                )
                .with(helio_mesh_api::RAY_PROXY_INDICES, pool.words.buffer.clone());
        }
        if let (Some(buffer), Some(_)) = (&self.cover_buffer, &self.cover) {
            rays = rays.with(helio_mesh_api::RAY_CANOPY_COVER, buffer.clone());
        }
        if let Some(skinned) = self
            .skinned_vertices
            .as_ref()
            .filter(|_| !self.skinned.is_empty() || self.follows_poses())
        {
            rays = rays.with(helio_mesh_api::RAY_SKINNED_VERTICES, skinned.clone());
        }
        Some(rays)
    }

    /// How many meshes the TLAS holds.
    pub fn instance_count(&self) -> usize {
        self.slots.len() - self.plants.len() - self.near.standins().0
    }

    /// The journals' changes since last frame, as meshes to re-evaluate
    /// (`dirty`) and to re-place (`moved`); everything after an overflow.
    fn read_changes(
        &mut self,
        world: &World,
        store: &SceneGpuStore,
        places: &MeshPlaces,
        dirty: &mut HashSet<Entity>,
    ) {
        // Traced skinned meshes written without a new mesh: their pose may
        // have moved their bounds.
        let mut posed = Vec::new();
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
                // A skinned mesh's vertices reach it through the skin cache;
                // its journal says when it was added, removed or re-pointed
                // at another mesh (re-evaluated: cheap) and when a pose may
                // have moved its bounds.
                let skeletal = read(&mut cursors.skeletal);
                let materials = read(&mut cursors.materials);
                // A space slot assigned or taken moves the meshes below
                // into another space.
                let above = [read(&mut cursors.visibility), read(&mut cursors.spaces)];
                if complete {
                    dirty.extend(own.into_iter().flatten());
                    for entity in skeletal {
                        // A pose alone changes only the bounds: a new mesh or
                        // the same one uploaded elsewhere, one drawn as clusters
                        // or no more, or one not traced yet re-evaluates.
                        let geometry = world.get::<SkeletalMeshComponent>(entity).map(|mesh| {
                            let row = entity.index();
                            let indices = SkeletalMeshComponent::indices_gpu_handle(store, row);
                            let first = indices.map(|indices| indices.offset);
                            (mesh.geometry_key.0, first, mesh.clusters().is_some())
                        });
                        let traced = match self.entries.get(&entity).map(|e| &e.state) {
                            Some(Ok(Traced {
                                key:
                                    BlasKey::Skinned { geometry: g, .. }
                                    | BlasKey::Posed { geometry: g, .. },
                                source_hint: (Source::Skinned { first_index }, _),
                                rows,
                                ..
                            })) => Some((*g, Some(*first_index), is_cut(rows))),
                            _ => None,
                        };
                        if geometry.is_none() || traced != geometry {
                            dirty.insert(entity);
                        } else if let Some(mesh) = world.get::<SkeletalMeshComponent>(entity) {
                            posed.push((entity, mesh.bounds_local));
                        }
                    }
                    for entity in above.into_iter().flatten() {
                        dirty.extend(places.below(entity));
                    }
                    dirty.extend(places.rehung());
                    if !materials.is_empty() {
                        let changed: HashSet<_> = materials.into_iter().collect();
                        for entity in &changed {
                            self.surfaces.remove(entity);
                            revise(&mut self.material_revisions, world, *entity);
                        }
                        for (mesh, entry) in self.entries.iter() {
                            if let Ok(traced) = &entry.state
                                && traced.materials.iter().any(|m| changed.contains(m))
                            {
                                dirty.insert(*mesh);
                            }
                        }
                    }
                }
                complete
            }
        };
        for (entity, bounds_local) in posed {
            self.rebound(entity, bounds_local);
        }
        if !complete {
            // A first frame or a journal overflow: every mesh, from a scan.
            self.cursors = Some(Cursors::open(world));
            self.surfaces.clear();
            dirty.extend(self.entries.keys());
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
        skins: &mut SkinCache,
        entity: Entity,
    ) {
        let entry = self.entry(world, mirror, store, skins, entity);
        if let Some(Entry {
            state: Ok(next), ..
        }) = &entry
            && matches!(next.key, BlasKey::Posed { .. })
        {
            let state = self.want_posed(&next.key, next.source_hint);
            // It is traced in the pose before until the new one is built.
            let before = self.entries.get(&entity).map(|e| &e.state);
            if state == BlasState::Queued
                && let Some(Ok(before)) = before
                && before.slot.is_some()
                && before.rows.first().map(|r| (r.base_vertex, r.first_index))
                    == next.rows.first().map(|r| (r.base_vertex, r.first_index))
            {
                let key = next.key.clone();
                self.pose_waits
                    .insert(entity, PoseWait { key, whole: true });
                return;
            }
        }
        self.pose_waits.remove(&entity);
        if self.near.is_template(entity) {
            self.near.invalidate();
        }
        let old = self.entries.remove(&entity);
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
            // A set's mesh that left the nearest instances comes back often.
            let left = entry.is_none() && self.settings.stream_structures;
            self.forget(skins.places_mut(), entity, old, left);
        }
        let Some(mut entry) = entry else {
            self.emitters.remove_owner(entity_bits(entity));
            return;
        };
        let mut left_out = false;
        if let Ok(traced) = &mut entry.state {
            for (row, program) in traced.rows.iter_mut().zip(&traced.programs) {
                row.program = self.programs.acquire(*program);
            }
            if self.settings.structure_bytes.is_some()
                && let Some(shared) = traced.key.shared()
            {
                left_out = match self.blases.get(&traced.key) {
                    Some(blas) => blas.left_out,
                    None => self.shared.lock().budget.leaves_out(&shared),
                };
                // Until the next plan it is taken for one that fits.
                self.unplanned = true;
            }
            traced.culled = traced.template
                || left_out
                || !self
                    .settings
                    .traces(traced.center.distance(self.eye), traced.radius, 1.0);
            traced.near = wants_built(&self.settings, self.eye, traced, left_out);
            if traced.culled {
                self.culled += 1;
            }
        }
        if entry.placed {
            skins.places_mut().hold(world, entity);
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
                        // A shared one is asked for by a mesh that wants it, below.
                        let shared = matches!(traced.key, BlasKey::Mesh { .. });
                        let id = if shared {
                            self.dropped += 1;
                            0
                        } else {
                            self.next_id += 1;
                            self.next_id - 1
                        };
                        // Skinned BLASes are built by the refit budget (a
                        // posed one is there already).
                        if !skinned && !shared {
                            self.build_queue.push_back(traced.key.clone());
                        }
                        slot.insert(Blas {
                            id,
                            users: 0,
                            near: 0,
                            idle_since: None,
                            state: if shared {
                                BlasState::Dropped
                            } else {
                                BlasState::Queued
                            },
                            source: source.0,
                            triangles: source.1,
                            revision: 0,
                            waited: 0,
                            refit_due: false,
                            own_indices: None,
                            cut_outs: traced.cut_outs.clone(),
                            left_out,
                            looks: (0, 0.0),
                        })
                    }
                };
                blas.users += 1;
                if traced.near {
                    self.want(&traced.key, source);
                }
                if !traced.culled {
                    self.awaiting_blas.insert(entity);
                    if skinned {
                        self.skinned.insert(entity);
                    }
                }
            }
        }
        self.set_emitters(entity, &mut entry);
        self.entries.insert(entity, entry);
    }

    /// Whether a traced instance may show a shared pose.
    fn follows_poses(&self) -> bool {
        self.blases
            .keys()
            .any(|key| matches!(key, BlasKey::Posed { .. }))
    }

    /// The state of the shared pose `key`'s BLAS, which is asked for if this scene
    /// holds none; its triangles are at `source`.
    fn want_posed(&mut self, key: &BlasKey, source: (Source, u64)) -> BlasState {
        if let Some(blas) = self.blases.get(key) {
            return blas.state;
        }
        self.next_id += 1;
        self.posed_queue.push(key.clone());
        let (source, triangles) = source;
        self.blases.insert(
            key.clone(),
            Blas {
                id: self.next_id - 1,
                users: 0,
                near: 0,
                idle_since: None,
                state: BlasState::Queued,
                source,
                triangles,
                revision: 0,
                waited: 0,
                refit_due: false,
                own_indices: None,
                cut_outs: None,
                left_out: false,
                looks: (0, 0.0),
            },
        );
        BlasState::Queued
    }

    /// Each of `who`, traced in a shared pose, is traced in the one it shows now,
    /// or waits for that one's BLAS ([`Self::pose_waits`]). Nothing else of it
    /// changes: its rows stay where they are, and so does it in the TLAS. Those
    /// of whom more changed go to `others`, to be evaluated.
    ///
    /// A crowd does this by the thousand in a frame, most of them together: they
    /// are read and written on every core, and what a step from one pose to the
    /// next takes is looked up once for all who take it ([`PoseStep`]).
    fn follow_poses(&mut self, skins: &SkinCache, who: &[Entity], mut others: impl FnMut(Entity)) {
        let (entries, waits) = (&self.entries, &self.pose_waits);
        let find = |who: &[Entity]| {
            let mut found = Followers::default();
            for &entity in who {
                let whole = waits.get(&entity).is_some_and(|wait| wait.whole);
                let entry = entries.get(&entity).filter(|_| !whole);
                let skin = skins.instance(entity);
                if found.add(entry, skin, entity).is_none() {
                    found.others.push(entity);
                }
            }
            found
        };
        let found: Vec<Followers> = if who.len() <= TOGETHER {
            vec![find(who)]
        } else {
            who.par_chunks(TOGETHER).map(find).collect()
        };

        let mut steps: Vec<PoseStep> = Vec::new();
        let mut known: HashMap<(BlasKey, u64), u32> = HashMap::default();
        let mut follows = Vec::with_capacity(who.len());
        for found in found {
            found.others.into_iter().for_each(&mut others);
            let at: Vec<u32> = (found.steps.into_iter())
                .map(|(before, pose, source)| {
                    *known
                        .entry((before, pose))
                        .or_insert_with_key(|(before, _)| {
                            let key = before.in_pose(pose);
                            steps.push(PoseStep {
                                pose,
                                state: self.want_posed(&key, source),
                                id: self.blases[&key].id,
                                before: before.clone(),
                                key,
                                users: 0,
                                near: 0,
                            });
                            steps.len() as u32 - 1
                        })
                })
                .collect();
            follows.extend((found.who.into_iter()).map(|(entity, (vertex, step))| {
                (entity, (vertex, step.map(|step| at[step as usize])))
            }));
        }

        let followed = self
            .entries
            .par_each(follows, TOGETHER, |entity, entry, (vertex, step)| {
                let Ok(traced) = &mut entry.state else {
                    return (*entity, Followed::Not);
                };
                if let Some(at) = step {
                    let step = &steps[at as usize];
                    match step.state {
                        BlasState::Queued if traced.slot.is_some() => {
                            return (*entity, Followed::Waits(at));
                        }
                        BlasState::Built | BlasState::Queued => {}
                        BlasState::Dropped | BlasState::Failed => {
                            return (*entity, Followed::Not);
                        }
                    }
                    // Not the step's key: a crowd's would all count the users of
                    // one list of sections.
                    if let BlasKey::Posed { pose, .. } = &mut traced.key {
                        *pose = step.pose;
                    }
                }
                for row in &mut traced.rows {
                    row.skinned_vertex = vertex;
                }
                let rows = (traced.slot).map(|slot| (slot, traced.first_row, traced.rows.len()));
                let near = traced.near;
                let traced = Followed::Traced {
                    step,
                    near,
                    rows,
                    vertex,
                };
                (*entity, traced)
            });
        for (entity, followed) in followed.into_iter().flatten() {
            match followed {
                Followed::Traced {
                    step,
                    near,
                    rows,
                    vertex,
                } => {
                    let step = step.map(|step| &mut steps[step as usize]);
                    if let Some((slot, first, count)) = rows {
                        if let Some(step) = &step {
                            self.instances[slot].geometry_id = step.id;
                        }
                        self.table.repose(first, count, vertex);
                        self.table_dirty = true;
                    }
                    if let Some(step) = step {
                        step.users += 1;
                        step.near += u32::from(near);
                    }
                    self.pose_waits.remove(&entity);
                }
                Followed::Waits(step) => {
                    let key = steps[step as usize].key.clone();
                    self.pose_waits
                        .insert(entity, PoseWait { key, whole: false });
                }
                Followed::Not => others(entity),
            }
        }
        for step in steps {
            // The one before stays for whoever shows it next (`sweep_posed`).
            if let Some(blas) = self.blases.get_mut(&step.before) {
                blas.users -= step.users;
                blas.near -= step.near;
            }
            if let Some(blas) = self.blases.get_mut(&step.key) {
                blas.users += step.users;
                blas.near += step.near;
            }
        }
    }

    /// Characters traced in an earlier pose than they show, and how far the
    /// nearest is from the eye.
    fn late_poses(&self) -> (usize, Option<f64>) {
        let (refits, nearest) = self.late_refits;
        let waits = self.pose_waits.keys().filter_map(|entity| {
            let traced = self.entries.get(entity)?.state.as_ref().ok()?;
            Some(traced.center.distance(self.eye))
        });
        let nearest = waits.fold(nearest, f64::min);
        let late = refits + self.pose_waits.len();
        (late, (late > 0).then_some(nearest))
    }

    /// Who waited for a shared pose this frame built is traced in it in the
    /// same frame.
    fn show_built_poses(
        &mut self,
        world: &World,
        mirror: &GpuMirrorHandle,
        store: &SceneGpuStore,
        skins: &mut SkinCache,
    ) {
        let blases = &self.blases;
        let state = |wait: &PoseWait| blases.get(&wait.key).map(|blas| blas.state);
        let waits = self.pose_waits.iter();
        let ready: Vec<(Entity, bool)> = waits
            .filter(|(_, wait)| state(wait) != Some(BlasState::Queued))
            .map(|(entity, wait)| (*entity, wait.whole))
            .collect();
        for (entity, _) in ready.iter().filter(|(_, whole)| *whole) {
            self.stats_stale = true;
            self.evaluate(world, mirror, store, skins, *entity);
        }
        let ready = ready.into_iter().filter(|(_, whole)| !whole);
        let ready: Vec<Entity> = ready.map(|(entity, _)| entity).collect();
        let mut others = Vec::new();
        self.follow_poses(skins, &ready, |entity| {
            others.push(entity);
        });
        for entity in others {
            self.pose_waits.remove(&entity);
            self.pending.insert(entity, 0);
        }
    }

    /// The shared poses to build and how near the nearest character is that
    /// would be traced in each. One that only culled ones show waits until
    /// that changes.
    fn posed_due(&mut self, skins: &SkinCache) -> HashMap<BlasKey, f64> {
        let mut due = HashMap::default();
        if self.posed_queue.is_empty() {
            return due;
        }
        let blases = &mut self.blases;
        self.posed_queue.retain(|key| {
            let (Some(blas), BlasKey::Posed { pose, .. }) = (blases.get_mut(key), key) else {
                return false;
            };
            if blas.state == BlasState::Queued && skins.shared_pose(*pose).is_none() {
                // Nobody shows it any more.
                blas.state = BlasState::Failed;
            }
            blas.state == BlasState::Queued
        });
        let (entries, eye) = (&self.entries, self.eye);
        let mut wants = |entity: &Entity, key: Option<&BlasKey>| {
            let Some(Ok(traced)) = entries.get(entity).map(|e| &e.state) else {
                return;
            };
            let key = key.unwrap_or(&traced.key);
            let queued = |blas: &Blas| blas.state == BlasState::Queued;
            if !matches!(key, BlasKey::Posed { .. }) || !blases.get(key).is_some_and(queued) {
                return;
            }
            let distance = traced.center.distance(eye);
            match due.get_mut(key) {
                Some(nearest) => *nearest = distance.min(*nearest),
                None => {
                    due.insert(key.clone(), distance);
                }
            }
        };
        for (entity, wait) in &self.pose_waits {
            wants(entity, Some(&wait.key));
        }
        for entity in &self.awaiting_blas {
            wants(entity, None);
        }
        due
    }

    /// Every [`POSED_SWEEP`] frames: drop the BLASes of shared poses that
    /// the skin cache let go of and nothing traces.
    fn sweep_posed(&mut self, skins: &SkinCache) {
        self.posed_swept += 1;
        if self.posed_swept < POSED_SWEEP {
            return;
        }
        self.posed_swept = 0;
        let own = &mut self.blas;
        self.blases.retain(|key, blas| {
            let BlasKey::Posed { pose, .. } = key else {
                return true;
            };
            let keep = blas.users > 0 || skins.shared_pose(*pose).is_some();
            if !keep {
                own.remove_blas(blas.id);
            }
            keep
        });
    }

    /// The emitting sections of mesh `entity` as `entry` traces it: a slot
    /// each (kept from before where the section emitted already), none for
    /// a skinned or deforming mesh or one not traced.
    fn set_emitters(&mut self, entity: Entity, entry: &mut Entry) {
        let owner = entity_bits(entity);
        let Ok(traced) = &mut entry.state else {
            self.emitters.remove_owner(owner);
            return;
        };
        let BlasKey::Mesh {
            geometry, sections, ..
        } = &traced.key
        else {
            self.emitters.remove_owner(owner);
            return;
        };
        if traced.template {
            self.emitters.remove_owner(owner);
            return;
        }
        let transform = tlas_transform(traced.world, self.origin);
        let mut emitting = Vec::new();
        for (index, (row, (first, count, _))) in traced.rows.iter().zip(sections.iter()).enumerate()
        {
            if row.flags & RAY_INSTANCE_EMITS == 0 || *count < 3 {
                continue;
            }
            let material = traced.materials[index];
            let key = EmitterShapeKey {
                geometry: *geometry,
                first_index: *first,
                index_count: *count,
                material: entity_bits(material),
                revision: self.material_revisions.get(&material).copied().unwrap_or(0),
            };
            let shape = RayEmitterShape {
                first_index: row.first_index,
                base_vertex: row.base_vertex,
                flags: row.flags,
                material: row.material,
                program: row.program,
                triangles: count / 3,
                serial: 0,
                _pad: 0,
            };
            let two_sided = row.flags & RAY_INSTANCE_TWO_SIDED != 0;
            self.emitters.set(
                owner,
                index as u32,
                key,
                shape,
                transform,
                traced.space,
                two_sided,
            );
            emitting.push(index as u32);
        }
        self.emitters.keep_sections(owner, &emitting);
        for (index, row) in traced.rows.iter_mut().enumerate() {
            row.emitter = self
                .emitters
                .slot(owner, index as u32)
                .map_or(0, |emitter| emitter + 1);
        }
    }

    /// Releases the programs no traced mesh names any more (a material
    /// repaired, replaced or gone), so none counts against what an evaluation
    /// takes or keeps an exact stream waiting: the rest are renumbered, and
    /// every row and emitting shape follows.
    fn release_unused_programs(&mut self) {
        let Some(remap) = self.programs.release_unused() else {
            return;
        };
        let mut entries = std::mem::take(&mut self.entries);
        for (entity, entry) in entries.iter_mut() {
            if let Ok(traced) = &mut entry.state {
                for row in &mut traced.rows {
                    row.program = remap.get(row.program as usize).copied().unwrap_or(0);
                }
            }
            self.set_emitters(*entity, entry);
        }
        self.entries = entries;
        self.table.remap_programs(&remap);
        self.table_dirty = true;
    }

    /// Drop what `entity` traced; `keep`: its BLAS no sooner than any idle one.
    fn forget(&mut self, places: &mut MeshPlaces, entity: Entity, old: Entry, keep: bool) {
        self.emitters.remove_owner(entity_bits(entity));
        if old.placed {
            places.let_go(entity);
        }
        self.waiting.remove(&entity);
        self.pose_waits.remove(&entity);
        self.awaiting_blas.remove(&entity);
        self.skinned.remove(&entity);
        let Ok(traced) = old.state else {
            return;
        };
        for row in &traced.rows {
            self.programs.release(row.program);
        }
        if traced.culled {
            self.culled -= 1;
        }
        if let Some(slot) = traced.slot {
            self.leave_slot(slot, traced.first_row, traced.rows.len(), traced.space);
        }
        if traced.near {
            self.unwant(&traced.key);
        }
        if let Some(blas) = self.blases.get_mut(&traced.key) {
            blas.users -= 1;
            // A shared pose's stays for whoever shows it next (`sweep_posed`).
            if blas.users == 0
                && !matches!(traced.key, BlasKey::Posed { .. })
                && !(keep && traced.template && blas.state != BlasState::Failed)
            {
                self.remove_structure(&traced.key);
            }
        }
    }

    /// Take TLAS slot `slot`'s instance out (the last slot's moves in): its
    /// `rows` rows of the table from `first_row`, in space `space`.
    fn leave_slot(&mut self, slot: usize, first_row: u32, rows: usize, space: u32) {
        self.detach_tails();
        self.ground.left(self.slots[slot]);
        self.table.remove(slot, first_row, rows, space);
        self.slots.swap_remove(slot);
        self.instances.swap_remove(slot);
        self.masks.swap_remove(slot);
        if let Some(&moved) = self.slots.get(slot) {
            if let Some(Ok(other)) = self.entries.get_mut(&moved).map(|e| &mut e.state) {
                other.slot = Some(slot);
                self.table.renumber(slot, other.first_row, other.rows.len());
            }
            self.moved_slots.push(slot);
        }
        self.table_dirty = true;
    }

    /// Test the traced instance `entity` against the culling criterion at
    /// this frame's eye: it leaves the TLAS when culled (a skinned one's own
    /// BLAS is dropped), and waits for its BLAS to join again when not. Its
    /// BLAS is wanted from a little before it joins ([`Self::wants_structure`]).
    fn cull(&mut self, entity: Entity) {
        let Some(Ok(traced)) = self.entries.get(&entity).map(|e| &e.state) else {
            return;
        };
        let culled = self.culls(traced);
        let near = self.wants_structure(traced);
        let Some(Ok(traced)) = self.entries.get_mut(&entity).map(|e| &mut e.state) else {
            return;
        };
        let turned = near != std::mem::replace(&mut traced.near, near);
        let changed = culled != std::mem::replace(&mut traced.culled, culled);
        if turned {
            let (key, source) = (traced.key.clone(), traced.source_hint);
            if near {
                self.want(&key, source);
                self.late_since.get_or_insert(self.now);
            } else {
                self.unwant(&key);
            }
        }
        if !changed {
            return;
        }
        let Some(Ok(traced)) = self.entries.get_mut(&entity).map(|e| &mut e.state) else {
            return;
        };
        let (slot, skinned, key) = (traced.slot.take(), traced.skinned, traced.key.clone());
        let (first_row, rows, space) = (traced.first_row, traced.rows.len(), traced.space);
        if culled {
            self.culled += 1;
            if let Some(slot) = slot {
                self.leave_slot(slot, first_row, rows, space);
            }
            self.awaiting_blas.remove(&entity);
            self.skinned.remove(&entity);
            if skinned && let Some(blas) = self.blases.get_mut(&key) {
                self.blas.remove_blas(blas.id);
                blas.state = BlasState::Queued;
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
        if self.near.is_template(entity) {
            let mesh = world.get::<StaticMeshComponent>(entity)?;
            let mut state = self.trace(world, mirror, store, entity, mesh, DMat4::IDENTITY);
            if let Ok(traced) = &mut state {
                traced.template = true;
            }
            return Some(Entry {
                placed: false,
                state,
            });
        }
        let link = world.get::<ComponentOwner>(entity)?;
        let owner = link.entity();
        let mut state = if let Some(mesh) = world.get::<StaticMeshComponent>(entity) {
            Self::placed(world, link, owner)
                .and_then(|placed| self.trace(world, mirror, store, entity, mesh, placed))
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
        Some(Entry {
            placed: true,
            state,
        })
    }

    /// Where `owner` places a mesh, if it draws: enabled, alive, shown.
    fn placed(world: &World, link: &ComponentOwner, owner: Entity) -> Result<DMat4, Skip> {
        if !link.is_enabled() || !world.is_alive(owner) {
            return Err(Skip::Disabled);
        }
        if !pulsar_scene_model::shown::is_shown(world, owner) {
            return Err(Skip::Hidden);
        }
        pulsar_scene_model::hierarchy_transform::world_matrix_of(world, owner).ok_or(Skip::Disabled)
    }

    /// The sections of a mesh of `index_count` indices a ray meets, each with
    /// the material instance and surface of its own slot: all but the empty
    /// ones and the blended ones ([`Skip::Glass`] when none is left).
    fn traced_sections(
        &mut self,
        world: &World,
        mirror: &GpuMirrorHandle,
        entity: Entity,
        sections: impl IntoIterator<Item = MeshSectionDraw>,
        index_count: u32,
    ) -> Result<Vec<(MeshSectionDraw, Entity, Surface)>, Skip> {
        let Some(instances) = world.get::<MeshMaterials>(entity) else {
            return Err(Skip::NoMaterials);
        };
        let mut traced = Vec::new();
        for section in sections {
            if section.index_count == 0
                || section.first_index as u64 + section.index_count as u64 > index_count as u64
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
                traced.push((section, material, surface));
            }
        }
        if traced.is_empty() {
            return Err(Skip::Glass);
        }
        Ok(traced)
    }

    /// What the skinned mesh `entity` traces now: its traced sections, from
    /// the skin cache.
    #[expect(clippy::too_many_arguments)]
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
        if past_binding(&self.device, indices.offset, indices.count, 4) {
            return Err(Skip::PastBinding);
        }
        let Some(skin) = skins.instance(entity) else {
            return Err(Skip::Unmirrored);
        };
        let sections = self.traced_sections(
            world,
            mirror,
            entity,
            mesh.mesh_sections.iter().map(Into::into),
            indices.count,
        )?;
        let (center, radius) = world_sphere(world_matrix, mesh.bounds_local);
        let geometry = mesh.geometry_key.0;
        let segments = segments_of(&sections);
        // Drawn as clusters it is a cut of its finest level, traced as the level it shows. That
        // one is shown where it is less than a pixel off the finest, as the cut is, so what a
        // ray passes for a cut covers both. How far a level is off at its worst place is no
        // `copy_error`: elsewhere a ray would pass a real shadow, of an arm on the body.
        let cut = if mesh.clusters().is_some() {
            helio_mesh_api::RAY_INSTANCE_CUT
        } else {
            0
        };
        Ok(Traced {
            key: match skin.shared {
                Some(pose) => BlasKey::Posed {
                    pose,
                    geometry,
                    sections: segments,
                },
                None => BlasKey::Skinned {
                    entity: entity_bits(entity),
                    geometry,
                    sections: segments,
                },
            },
            rows: sections
                .iter()
                .map(|(s, material, surface)| RayInstance {
                    first_index: indices.offset + s.first_index,
                    base_vertex: skin.mesh_vertex,
                    flags: RAY_INSTANCE_SKINNED | surface.flags | cut,
                    material: row_of(*material),
                    transmission: surface.sheet.unwrap_or([0.0; 3]),
                    instance: 0,
                    skinned_vertex: skin.cache_vertex,
                    program: 0,
                    emitter: 0,
                    copy_error: 0.0,
                })
                .collect(),
            materials: sections.iter().map(|(_, material, _)| *material).collect(),
            programs: sections
                .iter()
                .map(|(_, _, surface)| surface.program)
                .collect(),
            world: world_matrix,
            movable: true,
            space: 0,
            slot: None,
            first_row: 0,
            source_hint: (
                Source::Skinned {
                    first_index: indices.offset,
                },
                sections
                    .iter()
                    .map(|(s, _, _)| u64::from(s.index_count / 3))
                    .sum(),
            ),
            cut_outs: None,
            center,
            radius,
            bounds_local: mesh.bounds_local,
            culled: false,
            near: false,
            skinned: skin.shared.is_none(),
            template: false,
        })
    }

    fn trace(
        &mut self,
        world: &World,
        mirror: &GpuMirrorHandle,
        store: &SceneGpuStore,
        entity: Entity,
        mesh: &StaticMeshComponent,
        world_matrix: DMat4,
    ) -> Result<Traced, Skip> {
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
        // The tracers read the pools through a binding, which may cover less than they hold.
        let stride = std::mem::size_of::<helio_mesh_api::PackedVertex>() as u64;
        if past_binding(&self.device, vertices.offset, vertices.count, stride)
            || past_binding(&self.device, indices.offset, indices.count, 4)
        {
            return Err(Skip::PastBinding);
        }
        let sections = self.traced_sections(
            world,
            mirror,
            entity,
            StaticMeshDraw::of(mesh).sections,
            indices.count,
        )?;
        // Virtual geometry draws it: its classic geometry is the fallback.
        let cut = if mesh.full_geometry.is_some() {
            helio_mesh_api::RAY_INSTANCE_CUT
        } else {
            0
        };
        let row =
            |first_index, base_vertex, flags, material: Entity, surface: &Surface| RayInstance {
                first_index,
                base_vertex,
                flags: flags | surface.flags | cut,
                material: row_of(material),
                transmission: surface.sheet.unwrap_or([0.0; 3]),
                instance: 0,
                skinned_vertex: 0,
                program: 0,
                emitter: 0,
                copy_error: mesh.surface_error(),
            };
        let movable = movability.can_move();
        let traced_sections = segments_of(&sections);
        // A deforming mesh: its own BLAS, and its geometry's content hashes
        // (positions, topology), taken when it changes, decide whether it is
        // refit or rebuilt, as the standalone projection does. A rigid mesh
        // shares its loaded geometry's BLAS, built once.
        let mut cut_outs = None;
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
            if self.settings.cut_out_micromaps
                && sections
                    .iter()
                    .any(|(_, _, surface)| surface.cut_out.is_some())
            {
                cut_outs = Some(Arc::new(CutOutMesh {
                    geometry: mesh.geometry_key.0,
                    vertices: mesh.vertices.clone(),
                    indices: mesh.indices.clone(),
                    sections: sections
                        .iter()
                        .map(|(s, _, surface)| {
                            surface
                                .cut_out
                                .zip(surface.alpha)
                                .map(|(cut_out, texture)| CutOutSection {
                                    first_index: s.first_index,
                                    index_count: s.index_count,
                                    cut_out,
                                    texture,
                                })
                        })
                        .collect(),
                }));
            }
            (
                BlasKey::Mesh {
                    geometry: mesh.geometry_key.0,
                    sections: traced_sections,
                    cut_outs: cut_outs.as_ref().map_or(Vec::new(), |mesh| {
                        let sections = mesh.sections.iter();
                        sections.map(|s| s.as_ref().map(|s| s.cut_out)).collect()
                    }),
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
        let programs = sections
            .iter()
            .map(|(_, _, surface)| surface.program)
            .collect();
        let source_hint = (
            Source::Mesh {
                vertices,
                first_index: indices.offset,
                index_count: indices.count,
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
            programs,
            world: world_matrix,
            movable,
            space: 0,
            slot: None,
            first_row: 0,
            source_hint,
            cut_outs,
            center,
            radius,
            bounds_local: mesh.bounds_local,
            culled: false,
            near: false,
            skinned: false,
            template: false,
        })
    }

    /// The traced mesh `entity`'s mesh-space bounds are now `bounds_local`:
    /// move its bounding sphere and re-test its culling.
    fn rebound(&mut self, entity: Entity, bounds_local: [f32; 4]) {
        let Some(Ok(traced)) = self.entries.get_mut(&entity).map(|e| &mut e.state) else {
            return;
        };
        if traced.bounds_local == bounds_local {
            return;
        }
        traced.bounds_local = bounds_local;
        (traced.center, traced.radius) = world_sphere(traced.world, bounds_local);
        self.cull(entity);
    }

    /// Re-place the traced meshes that moved: each on whichever core is free
    /// (a crowd is thousands), then what they share in turn.
    fn place(&mut self, places: &MeshPlaces) {
        let (settings, eye, origin) = (&self.settings, self.eye, self.origin);
        let blases = settings.structure_bytes.map(|_| &self.blases);
        // One the memory limit leaves out moved: it may look larger now.
        let left_out_moved = std::sync::atomic::AtomicBool::new(false);
        let place = |entity: &Entity, entry: &mut Entry, ()| {
            let traced = entry.state.as_mut().ok()?;
            let matrix = places.matrix(entity)?;
            traced.world = matrix;
            (traced.center, traced.radius) = world_sphere(matrix, traced.bounds_local);
            let blas = blases.and_then(|blases| blases.get(&traced.key));
            let left_out = blas.is_some_and(|blas| blas.left_out);
            if left_out {
                left_out_moved.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            let changes_sides = leaves_out(settings, eye, traced, left_out) != traced.culled
                || wants_built(settings, eye, traced, left_out) != traced.near;
            // Its emitters move with it, culled or not.
            let emits = matches!(traced.key, BlasKey::Mesh { .. })
                && traced.rows.iter().any(|row| row.emitter != 0);
            (traced.slot.is_some() || emits || changes_sides).then(|| Placed {
                entity: *entity,
                slot: traced.slot,
                transform: tlas_transform(matrix, origin),
                emits,
                changes_sides,
            })
        };
        let moved = places.moved().iter().map(|entity| (*entity, ()));
        let placed = self.entries.par_each(moved, TOGETHER, place);
        self.unplanned |= left_out_moved.into_inner();
        let mut changed_sides = Vec::new();
        for placed in placed.into_iter().flatten().flatten() {
            if let Some(slot) = placed.slot {
                self.instances[slot].transform = placed.transform;
                self.moved_slots.push(slot);
                if let Some(Ok(traced)) = self.entries.get(&placed.entity).map(|e| &e.state) {
                    self.ground.moved(placed.entity, traced);
                }
            }
            if placed.emits {
                let entry = self.entries.get(&placed.entity);
                let traced = entry.and_then(|entry| entry.state.as_ref().ok());
                let rows = traced.into_iter().flat_map(|traced| &traced.rows);
                for (section, row) in rows.enumerate() {
                    if row.emitter != 0 {
                        self.emitters.set_transform(
                            entity_bits(placed.entity),
                            section as u32,
                            placed.transform,
                        );
                    }
                }
            }
            if placed.changes_sides {
                changed_sides.push(placed.entity);
            }
        }
        // After every slot found above was used: one that leaves gives its slot
        // to the last ([`Self::leave_slot`]).
        for entity in changed_sides {
            self.cull(entity);
        }
    }

    /// Build queued BLASes, up to the frame's triangle budget.
    fn build_blases(&mut self, mirror: &GpuMirrorHandle, encoder: &mut wgpu::CommandEncoder) {
        let store = mirror.store();
        let vertex_pool = store.resolve_buffer_handle(helio_mesh_api::MESH_VERTICES.key());
        let index_pool = store.resolve_buffer_handle(helio_mesh_api::MESH_INDICES.key());
        let mut budget = self.settings.build_triangles;
        let mut built_any = false;
        if !self.build_queue.is_empty() {
            // One of them may be a mesh the instance sets wait for.
            self.near.invalidate();
        }
        // Held until the static builds are submitted, so no scene sees one before.
        let shared_blases = Arc::clone(&self.shared);
        let mut shared = shared_blases.lock();
        // Those that wait for memory, in their order.
        let mut held_back = Vec::new();
        while let Some(key) = self.build_queue.front() {
            let Some(blas) = self.blases.get(key) else {
                self.build_queue.pop_front();
                continue;
            };
            if blas.state != BlasState::Queued && !blas.refit_due {
                self.build_queue.pop_front();
                continue;
            }
            let due = blas.triangles;
            // A static mesh another scene has built (or could not) costs this one nothing.
            let done = key
                .shared()
                .and_then(|shared_key| match shared.ledger.state(&shared_key) {
                    Some(SharedState::Built) => Some(BlasState::Built),
                    Some(SharedState::Failed) => Some(BlasState::Failed),
                    Some(SharedState::Pending) | None => None,
                });
            if let Some(state) = done {
                if let Some(blas) = self.blases.get_mut(key) {
                    blas.state = state;
                    if blas.cut_outs.is_some() {
                        self.micromaps_due.push(key.clone());
                    }
                }
                self.build_queue.pop_front();
                continue;
            }
            if built_any && due > budget {
                break;
            }
            if self.settings.structure_bytes.is_some()
                && let Some(shared_key) = key.shared()
                && (!held_back.is_empty() || shared.is_full(&shared_key, due, self.now))
            {
                held_back.extend(self.build_queue.pop_front());
                continue;
            }
            let key = self.build_queue.pop_front().expect("front");
            let blas = self.blases.get_mut(&key).expect("present");
            let refit = blas.refit_due;
            blas.refit_due = false;
            let (sections, movability) = match &key {
                BlasKey::Mesh { sections, .. } => (sections, helio_core::Movability::Static),
                BlasKey::Deforming { sections, .. } => (sections, helio_core::Movability::Dynamic),
                BlasKey::Skinned { sections, .. } | BlasKey::Posed { sections, .. } => {
                    (sections, helio_core::Movability::Dynamic)
                }
            };
            // A deforming mesh is built from indices that stay put, so that
            // a change of its positions alone is a refit.
            let (source, own_indices) = match (&key, blas.source, &index_pool) {
                (
                    BlasKey::Deforming { .. },
                    Source::Mesh {
                        vertices,
                        first_index,
                        index_count,
                        revisions,
                    },
                    Some(pool),
                ) => {
                    let own = OwnIndices::current(
                        &mut blas.own_indices,
                        &self.device,
                        encoder,
                        &pool.buffer,
                        first_index,
                        index_count,
                        revisions.1,
                    );
                    let source = Source::Mesh {
                        vertices,
                        first_index: 0,
                        index_count,
                        revisions,
                    };
                    (source, Some(own))
                }
                (_, source, _) => (source, None),
            };
            let result = match (&key, source) {
                (
                    BlasKey::Mesh { .. } | BlasKey::Deforming { .. },
                    source @ Source::Mesh { .. },
                ) => match (&vertex_pool, &index_pool) {
                    (Some(vertex_pool), Some(index_pool)) => {
                        let segments = mesh_segments(
                            source,
                            &vertex_pool.buffer,
                            own_indices.as_ref().unwrap_or(&index_pool.buffer),
                            sections,
                        );
                        match key.shared() {
                            // The shared builds' encoder, submitted below, before any
                            // TLAS can take it.
                            Some(shared_key) => {
                                shared.record(&shared_key, &self.device, |manager, id, encoder| {
                                    manager
                                        .build(id, encoder, segments, movability)
                                        .map(drop)
                                        .map_err(|e| e.to_string())
                                })
                            }
                            None => self
                                .blas
                                .build(blas.id, encoder, segments, movability)
                                .map(drop)
                                .map_err(|e| e.to_string()),
                        }
                    }
                    _ => Err("the mesh pools are not registered".into()),
                },
                _ => Err("source does not match its key".into()),
            };
            let triangles = blas.triangles;
            match result {
                Ok(_) => {
                    blas.state = BlasState::Built;
                    if blas.cut_outs.is_some() {
                        self.micromaps_due.push(key.clone());
                    }
                    // A deforming ground mesh has its new shape in the TLAS.
                    if refit {
                        self.ground.reshaped(&self.entries, &key);
                    }
                }
                Err(error) => {
                    blas.state = BlasState::Failed;
                    tracing::warn!(
                        "Meshes: a ray-tracing BLAS could not be built ({error}); its meshes are not traced"
                    );
                    // A deforming mesh traced from its previous build: it
                    // leaves the TLAS (the failed build removed its BLAS).
                    if refit {
                        #[expect(
                            clippy::needless_collect,
                            reason = "the loop changes what the filter reads"
                        )]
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
                                let (first_row, rows, space) =
                                    (traced.first_row, traced.rows.len(), traced.space);
                                self.leave_slot(slot, first_row, rows, space);
                            }
                            self.awaiting_blas.insert(entity);
                        }
                    }
                }
            }
            budget = budget.saturating_sub(triangles);
            built_any = true;
        }
        self.held_back = !held_back.is_empty();
        for key in held_back.into_iter().rev() {
            self.build_queue.push_front(key);
        }
        if let (Some(vertex_pool), Some(index_pool)) = (&vertex_pool, &index_pool) {
            let pools = (&vertex_pool.buffer, &index_pool.buffer);
            self.build_micromaps(mirror, &mut shared, pools, (!built_any).then_some(budget));
        }
        shared.submit(&self.queue);
    }

    /// Asks for the micromaps of the built BLASes with cut-outs, and builds
    /// those whose are made again with them, within `budget` triangles (one at
    /// least; `None`: not in this frame, which built others).
    fn build_micromaps(
        &mut self,
        mirror: &GpuMirrorHandle,
        shared: &mut SharedInner,
        (vertices, indices): (&wgpu::Buffer, &wgpu::Buffer),
        budget: Option<u64>,
    ) {
        // A texture's image changed (its full size loaded, its file was
        // edited), perhaps one of these.
        let bound = helio_textures::texture_assets::images_bound();
        if std::mem::replace(&mut self.images_bound, bound) != bound {
            self.micromaps_due = self
                .blases
                .iter()
                .filter(|(_, blas)| blas.cut_outs.is_some())
                .map(|(key, _)| key.clone())
                .collect();
        }
        let mut budget = budget;
        for key in std::mem::take(&mut self.micromaps_due) {
            let Some(blas) = self.blases.get(&key) else {
                continue;
            };
            let (BlasState::Built, Some(mesh), Some(shared_key)) =
                (blas.state, &blas.cut_outs, key.shared())
            else {
                continue;
            };
            // Not at its full size yet: asked again when it is bound.
            let Some(images) = mesh.images(mirror) else {
                continue;
            };
            let revision = images.revision();
            let made = match shared.micromaps.get_mut(&shared_key) {
                Some(micromaps) if micromaps.revision == revision => {
                    let fits = budget.is_some_and(|left| left > 0);
                    match micromaps.making.take_if(|made| fits && made.is_ready()) {
                        Some(made) => made.wait(),
                        None if micromaps.making.is_some() => {
                            self.micromaps_due.push(key);
                            continue;
                        }
                        // The BLAS has them, from this scene or another.
                        None => continue,
                    }
                }
                _ => {
                    // Until they are made, it is traced as it was.
                    let built = shared.micromaps.get(&shared_key).is_some_and(|m| m.built);
                    let micromaps = Micromaps {
                        revision,
                        making: Some(mesh.bake(images)),
                        built,
                    };
                    shared.micromaps.insert(shared_key, micromaps);
                    self.micromaps_due.push(key);
                    continue;
                }
            };
            let sections: Arc<SectionMicromaps> = made.unwrap_or_else(|error| {
                tracing::warn!(
                    "Meshes: the opacity micromaps of a cut-out mesh could not be made ({error}); rays test every part of it"
                );
                Arc::default()
            });
            let opacity: Vec<_> = sections.iter().map(Option::as_ref).collect();
            let segments = || mesh_segments(blas.source, vertices, indices, &shared_key.1);
            let result = shared.record(&shared_key, &self.device, |manager, id, encoder| {
                let fixed = helio_core::Movability::Static;
                manager
                    .build_with_opacity(id, encoder, segments(), &opacity, fixed)
                    .or_else(|error| {
                        tracing::warn!(
                            "Meshes: a cut-out mesh could not be built with its opacity micromaps ({error}); rays test every part of it"
                        );
                        manager.build(id, encoder, segments(), fixed)
                    })
                    .map(drop)
                    .map_err(|error| error.to_string())
            });
            if let Err(error) = result {
                tracing::warn!("Meshes: a cut-out mesh could not be built again ({error})");
            }
            if let Some(micromaps) = shared.micromaps.get_mut(&shared_key) {
                micromaps.built = sections.iter().any(Option::is_some);
            }
            budget = budget.map(|left| left.saturating_sub(blas.triangles));
        }
    }

    /// Refits (or builds) the BLASes of posed skinned instances whose cached
    /// pose moved, and builds those of the shared poses shown for the first
    /// time, under the frame's triangle budget (at least one). The nearest go
    /// first, a shared pose as near as the nearest who shows it, and each
    /// frame one waits brings it nearer (none waits for ever). Over the budget,
    /// an instance keeps the pose it was last traced in. An unchanged pose
    /// costs nothing.
    fn refit_skinned(
        &mut self,
        store: &SceneGpuStore,
        skins: &SkinCache,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        self.sweep_posed(skins);
        self.late_refits = (0, f64::INFINITY);
        if self.skinned.is_empty() && self.posed_queue.is_empty() {
            return;
        }
        let Some(index_pool) = store.resolve_buffer_handle(helio_mesh_api::MESH_INDICES.key())
        else {
            return;
        };
        let eye = self.eye;
        let mut due: Vec<(f64, f64, BlasKey, SkinnedInstance)> = Vec::new();
        for (key, nearest) in self.posed_due(skins) {
            if let BlasKey::Posed { pose, .. } = &key
                && let Some(skin) = skins.shared_pose(*pose)
            {
                let waited = f64::from(1 + self.blases[&key].waited);
                due.push((nearest / waited, nearest, key, skin));
            }
        }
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
            let distance = traced.center.distance(eye);
            let priority = distance / f64::from(1 + blas.waited);
            due.push((priority, distance, traced.key.clone(), skin));
        }
        due.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut budget = self.settings.skinned_refit_triangles;
        let mut built_any = false;
        let mut batch = self.blas.batch(encoder);
        for (_, distance, key, skin) in due {
            let Some(blas) = self.blases.get_mut(&key) else {
                continue;
            };
            if built_any && blas.triangles > budget {
                blas.waited = blas.waited.saturating_add(1);
                if matches!(key, BlasKey::Skinned { .. }) {
                    let (late, nearest) = self.late_refits;
                    self.late_refits = (late + 1, nearest.min(distance));
                }
                continue;
            }
            // A shared pose never changes, so its BLAS is compacted as a static
            // mesh's is.
            let (sections, movability) = match &key {
                BlasKey::Skinned { sections, .. } => (sections, helio_core::Movability::Dynamic),
                BlasKey::Posed { sections, .. } => (sections, helio_core::Movability::Static),
                _ => continue,
            };
            let Source::Skinned { first_index } = blas.source else {
                continue;
            };
            let vertices = skins.buffer();
            let segments =
                skinned_segments(&skin, vertices, &index_pool.buffer, first_index, sections);
            match batch.build(blas.id, segments, movability) {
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
        if !ready.is_empty() {
            self.detach_tails();
        }
        for entity in ready {
            self.awaiting_blas.remove(&entity);
            let Some(Ok(traced)) = self.entries.get_mut(&entity).map(|e| &mut e.state) else {
                continue;
            };
            let id = self.blases[&traced.key].id;
            let slot = self.slots.len();
            traced.slot = Some(slot);
            traced.first_row = self.table.add(&traced.rows, traced.space);
            self.ground.joined(entity, traced);
            self.slots.push(entity);
            self.instances.push(TlasInstanceInput {
                geometry_id: id,
                transform: tlas_transform(traced.world, self.origin),
                custom_data: traced.first_row,
            });
            self.masks.push(helio_mesh_api::ray_instance_mask(
                self.space_groups[traced.space as usize % RAY_SPACE_SLOTS] & RAY_SPACE_GROUP,
                traced.movable,
            ));
            self.moved_slots.push(slot);
            self.table_dirty = true;
        }
    }

    /// Takes the plants and the sets' instances off the end of the TLAS's slots (before a mesh joins
    /// or leaves them). Only before [`Self::sync_near`], which puts the instances back.
    fn detach_tails(&mut self) {
        self.detach_plants();
        if self.near.detach(
            &mut self.slots,
            &mut self.instances,
            &mut self.masks,
            &mut self.table,
            &mut self.moved_slots,
        ) {
            self.table_dirty = true;
        }
    }

    /// The mesh instance sets the nearest instances are of, for the frames from now on.
    pub(crate) fn set_instance_sets(&mut self, sets: Arc<RaySets>) {
        self.ray_sets = sets;
    }

    /// Puts the sets' nearest instances back after the meshes' slots when they changed or a mesh
    /// took them off. The plants come off with them and follow ([`Self::sync_plants`]).
    fn sync_near(&mut self) {
        // The instances gathered last take over once their meshes can be traced.
        let (entries, blases, pending) = (&self.entries, &self.blases, &self.pending);
        let left = self.near.advance(self.now, |mesh| {
            match entries.get(&mesh).map(|e| &e.state) {
                _ if pending.contains_key(&mesh) => Structure::Coming,
                Some(Ok(traced)) => match blases.get(&traced.key).map(|blas| blas.state) {
                    Some(BlasState::Built) => Structure::Built,
                    Some(BlasState::Queued) => Structure::Coming,
                    _ => Structure::Never,
                },
                Some(Err(skip)) if skip.retried() => Structure::Coming,
                _ => Structure::Never,
            }
        });
        self.pending
            .extend(left.into_iter().map(|entity| (entity, 0)));
        if !self.near.is_stale() {
            return;
        }
        self.detach_tails();
        let (entries, blases, origin) = (&self.entries, &self.blases, self.origin);
        let bricks = self.bricks.as_deref().unwrap_or_default();
        self.near.attach(
            |mesh| match &entries.get(&mesh)?.state {
                Ok(traced) => {
                    let blas = blases
                        .get(&traced.key)
                        .filter(|blas| blas.state == BlasState::Built)?;
                    Some((blas.id, traced.rows.as_slice()))
                }
                Err(_) => None,
            },
            |level| {
                bricks
                    .get(level as usize)
                    .and_then(|&(id, brick)| Some((id?, brick)))
            },
            |world| tlas_transform(world, origin),
            |cell| cell.transform(origin),
            &mut self.slots,
            &mut self.instances,
            &mut self.masks,
            &mut self.table,
            &mut self.moved_slots,
        );
        self.table_dirty = true;
    }

    /// Measures what the set meshes cover, for the stand-ins: a budget of
    /// triangles a frame, each mesh once. Meshes that are not loaded yet are
    /// tried again.
    fn measure_shades(&mut self, world: &World, mirror: &GpuMirrorHandle) {
        let settings = self.ray_sets.standins;
        let wanted_for = (self.ray_sets.revision, settings.coverage.to_bits());
        if !settings.on {
            self.shades_wanted.clear();
            self.shades_for = (0, 0);
            if !self.shades.is_empty() {
                self.shades = Shades::default();
                self.shades_revision += 1;
            }
            return;
        }
        if self.shades_for != wanted_for {
            if self.shades_for.1 != wanted_for.1 {
                self.shades = Shades::default();
                self.shades_revision += 1;
            }
            self.shades_for = wanted_for;
            let mut seen = HashSet::default();
            let held = self.shades.clone();
            self.shades_wanted = self
                .ray_sets
                .sets
                .iter()
                .map(|set| set.mesh)
                .filter(|mesh| !held.contains_key(mesh) && seen.insert(*mesh))
                .collect();
        }
        if self.shades_wanted.is_empty() {
            return;
        }
        let mut wanted = std::mem::take(&mut self.shades_wanted);
        let mut triangles = 0;
        let mut measured = Vec::new();
        wanted.retain(|&mesh| {
            if triangles >= SHADE_TRIANGLES {
                return true;
            }
            match self.mesh_shade(world, mirror, mesh) {
                Some((shade, counted)) => {
                    triangles += counted;
                    measured.push((mesh, shade));
                    false
                }
                None => true,
            }
        });
        self.shades_wanted = wanted;
        if !measured.is_empty() {
            Arc::make_mut(&mut self.shades).extend(measured);
        }
        // Gathered once all are measured, or with what there is after a wait.
        let held = self.shades.len();
        if self.shades_wanted.is_empty() {
            self.shades_revision += 1;
            self.shades_waiting = 0;
        } else if held > 0 {
            self.shades_waiting += 1;
            if self.shades_waiting == SHADE_WAIT {
                self.shades_revision += 1;
                self.shades_waiting = 0;
            }
        }
    }

    /// What the mesh `entity` covers and the triangles read for it, or `None`
    /// while it or its materials are not there.
    fn mesh_shade(
        &mut self,
        world: &World,
        mirror: &GpuMirrorHandle,
        entity: Entity,
    ) -> Option<(MeshShade, usize)> {
        let mesh = world.get::<StaticMeshComponent>(entity)?;
        if mesh.vertices.is_empty() || mesh.indices.is_empty() {
            return None;
        }
        let sections = match self.traced_sections(
            world,
            mirror,
            entity,
            StaticMeshDraw::of(mesh).sections,
            mesh.indices.len() as u32,
        ) {
            Ok(sections) => sections,
            // Nothing of it stops a ray: it covers nothing.
            Err(Skip::Glass) => {
                return Some((
                    MeshShade {
                        area: 0.0,
                        material: 0,
                    },
                    0,
                ));
            }
            Err(_) => return None,
        };
        let coverage = self.ray_sets.standins.coverage;
        let (mut area, mut most, mut material, mut triangles) = (0.0f32, 0.0f32, 0, 0);
        for (section, instance, surface) in &sections {
            if surface.sheet.is_some() {
                continue;
            }
            let indices =
                &mesh.indices[section.first_index as usize..][..section.index_count as usize];
            let surface_area: f32 = indices
                .chunks_exact(3)
                .map(|t| {
                    let [a, b, c] = [t[0], t[1], t[2]].map(|i| {
                        mesh.vertices
                            .get(i as usize)
                            .map_or(Vec3::ZERO, |v| Vec3::from_array(v.position))
                    });
                    (b - a).cross(c - a).length() * 0.5
                })
                .sum();
            triangles += indices.len() / 3;
            let covers = crate::ray_standins::projected_area(
                surface_area,
                surface.flags & RAY_INSTANCE_TWO_SIDED != 0,
                surface.flags & RAY_INSTANCE_MASKED != 0,
                coverage,
            );
            area += covers;
            if covers > most {
                (most, material) = (covers, row_of(*instance));
            }
        }
        Some((MeshShade { area, material }, triangles))
    }

    /// The stand-ins' bricks, made on first use: their triangles in the proxy pool, a BLAS each.
    fn ensure_bricks(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.bricks.is_some() {
            return;
        }
        let (mut points, mut order) = (Vec::new(), Vec::new());
        let bricks = crate::ray_standins::bricks(&mut points, &mut order);
        let pool = self.proxies.open(&self.device);
        let vertices = pool
            .vertices
            .put(&self.device, &self.queue, bytemuck::cast_slice(&points));
        let words = pool
            .words
            .put(&self.device, &self.queue, bytemuck::cast_slice(&order));
        let (Some(vertices), Some(words)) = (vertices, words) else {
            tracing::warn!(
                "Meshes: no room for the stand-ins' bricks in the proxy pool; they are not traced"
            );
            self.bricks = Some(Vec::new());
            return;
        };
        let build = |brick: Brick| {
            let brick = Brick {
                first_index: brick.first_index + words.start,
                base_vertex: brick.base_vertex + vertices.start,
                ..brick
            };
            let id = self.next_id;
            self.next_id += 1;
            let segment = BlasSegment {
                geometry: BlasGeometry {
                    positions_revision: 0,
                    topology_revision: 0,
                    vertices: &pool.vertices.buffer,
                    first_vertex: brick.base_vertex,
                    vertex_count: brick.vertex_count,
                    vertex_stride: helio_mesh_api::RAY_PROXY_VERTEX_BYTES,
                    indices: Some(&pool.words.buffer),
                    first_index: brick.first_index,
                    index_count: brick.index_count,
                },
                opaque: true,
            };
            match self
                .blas
                .build(id, encoder, vec![segment], helio_core::Movability::Static)
            {
                Ok(_) => (Some(id), brick),
                Err(error) => {
                    tracing::warn!("Meshes: a stand-in brick's BLAS could not be built ({error})");
                    (None, brick)
                }
            }
        };
        self.bricks = Some(bricks.map(build).into());
    }

    /// Takes the plants off the end of the TLAS's slots ; they come back the same frame, in
    /// [`Self::sync_plants`]. The sets' instances before them stay.
    fn detach_plants(&mut self) {
        self.table_dirty |= self.plants.detach(Slots {
            entities: &mut self.slots,
            instances: &mut self.instances,
            masks: &mut self.masks,
            table: &mut self.table,
            moved: &mut self.moved_slots,
        });
    }

    /// Bakes the plants that came into range (`crate::plant_scene`) and puts them at the end of the TLAS's
    /// slots, where they changed or a mesh moved them.
    fn sync_plants(&mut self, world: &World, encoder: &mut wgpu::CommandEncoder) {
        self.plants.sync(
            world,
            self.eye,
            self.settings.plant_radius,
            Baking {
                device: &self.device,
                queue: &self.queue,
                encoder,
                blas: &mut self.blas,
                next_id: &mut self.next_id,
                pool: &mut self.proxies,
                triangles: self.settings.build_triangles,
            },
        );
        if self.plants.is_placed(self.origin) {
            return;
        }
        self.detach_plants();
        self.plants.attach(
            self.origin,
            Slots {
                entities: &mut self.slots,
                instances: &mut self.instances,
                masks: &mut self.masks,
                table: &mut self.table,
                moved: &mut self.moved_slots,
            },
        );
        self.table_dirty = true;
    }

    /// Keeps the canopy cover grid (`crate::canopy_cover`) up to date: rebuilt from the sources' volumes
    /// within `canopy_cover_radius` when the eye moved a sixteenth of it or a source changed, uploaded when
    /// rebuilt or when the frame's origin or the sky occlusion scale (`canopy_sky_occlusion`) changed.
    /// Nothing is built with the radius 0.
    fn sync_cover(&mut self, world: &World) {
        let radius = self.settings.canopy_cover_radius;
        if radius <= 0.0 {
            self.cover = None;
            self.cover_built = None;
            return;
        }
        let (mut sources, mut revisions) = (0usize, 0u64);
        for (_, owner) in world.query::<&CanopyVolumes>() {
            sources += 1;
            revisions = revisions.wrapping_mul(31).wrapping_add(owner.0.revision());
        }
        let stale = self.cover_built.is_none_or(|(eye, rev, count, r)| {
            eye.distance(self.eye) > f64::from(radius) / 16.0
                || (rev, count, r) != (revisions, sources, radius)
        });
        if stale {
            let mut volumes = Vec::new();
            let eye = [self.eye.x, self.eye.y, self.eye.z];
            for (_, owner) in world.query::<&CanopyVolumes>() {
                owner
                    .0
                    .volumes_near(eye, radius * std::f32::consts::SQRT_2, &mut volumes);
            }
            let grid = crate::canopy_cover::CoverGrid::build(self.eye, radius, &volumes);
            self.cover = (!grid.is_empty()).then_some(grid);
            self.cover_built = Some((self.eye, revisions, sources, radius));
            self.cover_uploaded = None;
        }
        let Some(grid) = &self.cover else {
            return;
        };
        let sky = self.settings.canopy_sky_occlusion;
        if self.cover_uploaded == Some((self.origin, sky)) {
            return;
        }
        let words = grid.words(self.origin, sky);
        let bytes: &[u8] = bytemuck::cast_slice(&words);
        if self
            .cover_buffer
            .as_ref()
            .is_none_or(|b| b.size() < bytes.len() as u64)
        {
            self.cover_buffer = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("World RT canopy cover"),
                size: bytes.len() as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        self.queue
            .write_buffer(self.cover_buffer.as_ref().expect("made above"), 0, bytes);
        self.cover_uploaded = Some((self.origin, sky));
    }

    /// Whether glass stops the sun like a solid (`TransparencySettings::opaque_shadows`).
    pub fn set_opaque_glass_shadows(&mut self, opaque: bool) {
        if opaque != self.opaque_glass_shadows {
            self.opaque_glass_shadows = opaque;
            self.table_dirty = true;
        }
    }

    /// Upload what instances joining and leaving changed: the spaces' mask
    /// groups (and every mask when they move), their rows, and the sun's rows.
    fn upload_table(&mut self) {
        self.table_dirty = false;
        let groups = helio_mesh_api::ray_space_groups(self.table.spaces());
        if groups != self.space_groups || self.space_groups_buffer.is_none() {
            self.space_groups = groups;
            for (slot, entity) in self.slots.iter().enumerate() {
                if let Some(Ok(traced)) = self.entries.get(entity).map(|e| &e.state) {
                    self.masks[slot] = helio_mesh_api::ray_instance_mask(
                        groups[traced.space as usize % RAY_SPACE_SLOTS] & RAY_SPACE_GROUP,
                        traced.movable,
                    );
                }
            }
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
        let (mut changed_rows, mut changed_tints) = self.table.take_changed();
        let rows = self.table.rows();
        let bytes = std::mem::size_of::<RayInstance>();
        let size = (rows.len().max(1) * bytes) as u64;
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
            changed_rows = vec![0..rows.len()];
        }
        let buffer = self.instances_buffer.as_ref().expect("made above");
        for run in changed_rows.into_iter().filter(|run| !run.is_empty()) {
            self.queue.write_buffer(
                buffer,
                (run.start * bytes) as u64,
                bytemuck::cast_slice(&rows[run]),
            );
        }

        // Published only while some instance is glass; its BLAS opacity
        // matches the rows (`RAY_TRANSMISSION_OPACITY_MATCHES`).
        if self.opaque_glass_shadows || !self.table.any_glass() {
            self.sun_rows = false;
            return;
        }
        let tints = self.table.tints();
        let size = ((tints.len() + 1) * 16).max(32) as u64;
        if self
            .transmission_buffer
            .as_ref()
            .is_none_or(|buffer| buffer.size() < size)
        {
            self.transmission_buffer = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("World RT sheet transmission"),
                size: size.next_power_of_two(),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.sun_rows = false;
        }
        if !self.sun_rows {
            changed_tints = vec![0..tints.len()];
            self.sun_rows = true;
        }
        let buffer = self.transmission_buffer.as_ref().expect("made above");
        let header = [1u32, tints.len() as u32, 0, 0];
        self.queue
            .write_buffer(buffer, 0, bytemuck::cast_slice(&header));
        for run in changed_tints {
            self.queue.write_buffer(
                buffer,
                16 + run.start as u64 * 16,
                bytemuck::cast_slice(&tints[run]),
            );
        }
    }

    /// Upload the transforms of the TLAS instances that moved
    /// (`RAY_INSTANCE_TRANSFORMS`): every one after the origin moved or the
    /// buffer grew, else the changed slots' runs.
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
        for run in runs(&mut moved, self.instances.len()) {
            let first = run.start;
            self.queue.write_buffer(
                buffer,
                (first * bytes) as u64,
                bytemuck::cast_slice(&rows(run)),
            );
        }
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
            sequence(helio_mats::MATERIAL_TEXTURE_DATA.name()),
        );
        if seen == self.materials_seen {
            return;
        }
        self.materials_seen = seen;
        let cached: Vec<(Entity, Option<Surface>)> =
            self.surfaces.iter().map(|(e, s)| (*e, *s)).collect();
        let mut changed = HashSet::default();
        for (entity, before) in cached {
            self.surfaces.remove(&entity);
            if self.surface(world, mirror, entity) != before {
                changed.insert(entity);
            }
        }
        if changed.is_empty() {
            return;
        }
        for entity in &changed {
            revise(&mut self.material_revisions, world, *entity);
        }
        for (mesh, entry) in self.entries.iter() {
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
            // The table program's emission is the row's, times the emissive texture where there is one.
            let constant_emission = emits
                && program == MaterialProgram::TABLE
                && row.material_class == 0
                && row.flags & helio_mats::FLAG_HAS_CUSTOM_SHADER == 0
                && row.tex_emissive == helio_mats::GpuMaterial::NO_TEXTURE
                && (row.flags & helio_mats::FLAG_TEXTURE_DATA == 0
                    || helio_mats::instance::resolved_texture_data(mirror, entity).is_some_and(
                        |data| data.emissive.texture_index == helio_mats::GpuMaterial::NO_TEXTURE,
                    ));

            // Glass is a sheet even where it is also cut out (a broken pane):
            // as a cut-out it would block the sun and probe rays like a solid.
            let glass = helio_mats::MaterialRow::from(row).glass();
            let sheet = glass.map(|glass| {
                let base = row.base_color;
                glass.shadow_transmittance([base[0], base[1], base[2]])
            });
            let masked = masked && sheet.is_none();
            let cut_out = (masked && self.blas.is_opacity_available())
                .then(|| helio_mats::instance::resolved_texture_data(mirror, entity))
                .and_then(|data| helio_mats::CutOutTest::of(&row, data.as_ref()))
                .and_then(|test| CutOut::of(mirror, &test, two_sided));
            Surface {
                cut_out,
                blended: sheet.is_none()
                    && !masked
                    && row.flags & helio_mats::FLAG_ALPHA_BLEND != 0,
                alpha: (masked && row.tex_base_color != helio_mats::GpuMaterial::NO_TEXTURE)
                    .then_some(row.tex_base_color),
                sheet,
                flags: if masked { RAY_INSTANCE_MASKED } else { 0 }
                    | if two_sided { RAY_INSTANCE_TWO_SIDED } else { 0 }
                    | if emits { RAY_INSTANCE_EMITS } else { 0 }
                    | if constant_emission {
                        RAY_INSTANCE_CONSTANT_EMISSION
                    } else {
                        0
                    },
                program,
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
            self.alpha_demand =
                alpha_demand(self.surfaces.values().flatten().filter_map(|s| s.alpha));
        }
        if !self.alpha_demand.is_empty() {
            helio_textures::texture_demand::submit(mirror, &self.alpha_demand);
        }
    }

    fn stats(&self) -> Stats {
        let mut skipped: HashMap<Skip, usize> = HashMap::default();
        for entry in self.entries.values() {
            if let Err(skip) = entry.state {
                *skipped.entry(skip).or_default() += 1;
            }
        }
        let mut skipped: Vec<_> = skipped.into_iter().collect();
        skipped.sort_unstable();
        let (mut emitting_sections, mut emitting_triangles) = (0, 0);
        for entity in &self.slots {
            let Some(Ok(traced)) = self.entries.get(entity).map(|e| &e.state) else {
                continue;
            };
            let sections = match &traced.key {
                BlasKey::Mesh { sections, .. }
                | BlasKey::Deforming { sections, .. }
                | BlasKey::Skinned { sections, .. }
                | BlasKey::Posed { sections, .. } => sections,
            };
            for (row, (_, index_count, _)) in traced.rows.iter().zip(sections.iter()) {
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
            traced: self.slots.len() - self.plants.len() - self.near.standins().0,
            rows: self.table.live(),
            // A crowd's poses come and go.
            blases: self
                .blases
                .iter()
                .filter(|(key, blas)| {
                    blas.state != BlasState::Dropped && !matches!(key, BlasKey::Posed { .. })
                })
                .count(),
            // Skinned BLASes of culled instances stay queued.
            queued: self
                .blases
                .iter()
                .filter(|(key, b)| {
                    b.state == BlasState::Queued
                        && !matches!(key, BlasKey::Skinned { .. } | BlasKey::Posed { .. })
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
        self.stats_wait = self.stats_wait.saturating_sub(1);
        // Builds still queued: nothing has settled to report. In a crowd
        // something always changed: it is counted now and then.
        if !self.stats_stale || self.stats_wait > 0 || !self.build_queue.is_empty() {
            return;
        }
        self.stats_stale = false;
        self.stats_wait = STATS_EVERY;
        let stats = self.stats();
        if stats.queued > 0 || self.logged.as_ref() == Some(&stats) {
            return;
        }
        let skipped = stats
            .skipped
            .iter()
            .map(|(skip, n)| format!("{n} {}", skip.label()))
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

/// One scene's finding that streamed BLASes come late, withdrawn with it.
struct LateFinding {
    source: String,
    /// The build budget it was published for.
    published: Option<u64>,
}

impl Default for LateFinding {
    fn default() -> Self {
        use std::sync::atomic::{AtomicU32, Ordering};
        static NEXT: AtomicU32 = AtomicU32::new(0);
        Self {
            source: format!("Ray structures#{}", NEXT.fetch_add(1, Ordering::Relaxed)),
            published: None,
        }
    }
}

impl LateFinding {
    fn set(&mut self, budget: Option<u64>) {
        use pulsar_findings::{Category, Finding, Severity};
        if budget == self.published {
            return;
        }
        self.published = budget;
        let finding = budget.map(|triangles| {
            Finding::new(
                "ray-structures-late",
                Category::Performance,
                Severity::Info,
                "Meshes appear late in reflections and ray-traced shadows",
            )
            .detail(format!(
                "Their ray structures are built as the camera comes near, and {triangles} triangles a \
                 frame is not enough at this speed. Raise Build Budget, or turn Stream Ray Structures \
                 off to keep all of them (Project Settings, Ray Tracing)."
            ))
        });
        pulsar_findings::publish(&self.source, finding.into_iter().collect());
    }
}

impl Drop for LateFinding {
    fn drop(&mut self) {
        self.set(None);
    }
}

/// A name for a scene that no other has.
fn next_scene() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// One scene's finding that the memory limit leaves meshes out, withdrawn with it.
#[derive(Default)]
struct ShortFinding {
    source: Option<String>,
    /// The limit and what is missing, as published.
    published: Option<(u64, u64)>,
}

impl ShortFinding {
    fn set(&mut self, short: Option<(u64, u64)>) {
        use pulsar_findings::{Category, Finding, Severity};
        if short == self.published {
            return;
        }
        self.published = short;
        let finding = short.map(|(limit, missing)| {
            Finding::new(
                "ray-structures-memory",
                Category::Performance,
                Severity::Info,
                "Meshes are missing from reflections and ray-traced shadows",
            )
            .detail(format!(
                "Their ray structures do not fit in {} MiB; about {} MiB more would hold all that are in \
                 reach. The meshes that look smallest are left out, or one that takes most of it. Raise Ray Structures Memory (Project \
                 Settings, Ray Tracing), or set it to 0 for no limit.",
                limit >> 20,
                missing >> 20,
            ))
        });
        let source = self
            .source
            .get_or_insert_with(|| format!("Ray structures memory#{}", next_scene()));
        pulsar_findings::publish(source, finding.into_iter().collect());
    }
}

impl Drop for ShortFinding {
    fn drop(&mut self) {
        self.set(None);
    }
}

/// A scene going (its view closed, its renderer replaced, its device lost) releases what it
/// held of the device's shared BLASes.
impl Drop for WorldRayScene {
    fn drop(&mut self) {
        let mut shared = self.shared.lock();
        shared.budget.withdraw(self.budget_id);
        let held = self
            .blases
            .iter()
            .filter(|(_, blas)| blas.state != BlasState::Dropped);
        for key in held.filter_map(|(key, _)| key.shared()) {
            shared.release(&key);
        }
    }
}

/// The angle `traced` spans from `eye`; one that others are instances of counts as
/// everywhere.
fn looks(eye: DVec3, traced: &Traced) -> f64 {
    if traced.template {
        return f64::INFINITY;
    }
    RayTracingSettings::span(traced.center.distance(eye), traced.radius)
}

/// Whether the culling leaves out `traced` for an eye at `eye`; one it traces
/// it keeps a little longer. `no_memory`: the memory limit leaves its BLAS out.
fn leaves_out(settings: &RayTracingSettings, eye: DVec3, traced: &Traced, no_memory: bool) -> bool {
    let slack = if traced.culled { 1.0 } else { CULLING_SLACK };
    traced.template
        || no_memory
        || !settings.traces(traced.center.distance(eye), traced.radius, slack)
}

/// Whether `traced` wants its BLAS built for an eye at `eye`: it is traced or
/// will be soon. Always, where structures are not streamed or its BLAS is its
/// own; never while the memory limit leaves it out (`no_memory`).
fn wants_built(
    settings: &RayTracingSettings,
    eye: DVec3,
    traced: &Traced,
    no_memory: bool,
) -> bool {
    if no_memory && !traced.template {
        return false;
    }
    let slack = if traced.near {
        PREFETCH * CULLING_SLACK
    } else {
        PREFETCH
    };
    !settings.stream_structures
        || traced.template
        || !matches!(traced.key, BlasKey::Mesh { .. })
        || settings.traces(traced.center.distance(eye), traced.radius, slack)
}

/// The segments `sections` of the static mesh at `source` in the pools
/// `vertices` and `indices`.
fn mesh_segments<'a>(
    source: Source,
    vertices: &'a wgpu::Buffer,
    indices: &'a wgpu::Buffer,
    sections: &[(u32, u32, bool)],
) -> Vec<BlasSegment<'a>> {
    let Source::Mesh {
        vertices: range,
        first_index,
        revisions: (positions_revision, topology_revision),
        ..
    } = source
    else {
        return Vec::new();
    };
    sections
        .iter()
        .map(|&(first, count, opaque)| BlasSegment {
            geometry: BlasGeometry {
                positions_revision,
                topology_revision,
                vertices,
                first_vertex: range.offset,
                vertex_count: range.count,
                vertex_stride: std::mem::size_of::<helio_mesh_api::PackedVertex>() as u64,
                indices: Some(indices),
                first_index: first_index + first,
                index_count: count,
            },
            opaque,
        })
        .collect()
}

/// The segments `sections` of a mesh posed in the skin cache's `vertices` at
/// `skin`, its indices in `indices` from `first_index`.
fn skinned_segments<'a>(
    skin: &SkinnedInstance,
    vertices: &'a wgpu::Buffer,
    indices: &'a wgpu::Buffer,
    first_index: u32,
    sections: &[(u32, u32, bool)],
) -> Vec<BlasSegment<'a>> {
    sections
        .iter()
        .map(|&(first, count, opaque)| BlasSegment {
            geometry: BlasGeometry {
                positions_revision: skin.revision,
                topology_revision: 0,
                vertices,
                first_vertex: skin.cache_vertex,
                vertex_count: skin.vertex_count,
                vertex_stride: std::mem::size_of::<helio_mesh_api::SkinnedVertex>() as u64,
                indices: Some(indices),
                first_index: first_index + first,
                index_count: count,
            },
            opaque,
        })
        .collect()
}

/// Whether what is drawn of `rows`' instance is a cut of its geometry ([`helio_mesh_api::RAY_INSTANCE_CUT`]).
fn is_cut(rows: &[RayInstance]) -> bool {
    rows.first()
        .is_some_and(|row| row.flags & helio_mesh_api::RAY_INSTANCE_CUT != 0)
}

/// The BLAS segments of traced `sections` ([`BlasKey`]): first index
/// (mesh-relative), index count and opacity each.
fn segments_of(sections: &[(MeshSectionDraw, Entity, Surface)]) -> Segments {
    sections
        .iter()
        .map(|(s, _, surface)| {
            (
                s.first_index,
                s.index_count,
                surface.flags & RAY_INSTANCE_MASKED == 0 && surface.sheet.is_none(),
            )
        })
        .collect()
}

/// A material changed: the emitting shapes made with it are baked again. One
/// that left the world has no shapes to come, and no revision to keep.
fn revise(revisions: &mut HashMap<Entity, u64>, world: &World, material: Entity) {
    if world.is_alive(material) {
        *revisions.entry(material).or_default() += 1;
    } else {
        revisions.remove(&material);
    }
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

/// A device with ray queries, if there is one.
#[cfg(test)]
pub(crate) fn ray_device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    let device = pollster::block_on(async {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..helio_core::wgpu_instance_descriptor()
        });
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: wgpu::Features::EXPERIMENTAL_RAY_QUERY,
                required_limits: adapter.limits(),
                experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
                ..Default::default()
            })
            .await
            .ok()
    });
    if device.is_none() {
        eprintln!("skipping: no ray-query device");
    }
    device.map(|(device, queue)| (Arc::new(device), Arc::new(queue)))
}

#[cfg(test)]
mod crowd_tests;
mod ground_changes;
#[cfg(test)]
mod ground_tests;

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

    /// A crowd that changes every frame, four times what a frame takes: those
    /// next to the eye are taken every frame, and everyone's turn comes.
    #[test]
    fn the_nearest_changed_meshes_go_first_and_all_get_a_turn() {
        let mut world = World::new();
        let crowd: Vec<Entity> = (0..100).map(|_| world.spawn()).collect();
        let places: HashMap<Entity, f64> =
            crowd.iter().copied().zip((1..).map(f64::from)).collect();
        let (mut waited, mut turns) = (HashMap::default(), HashMap::<Entity, u32>::default());
        for _ in 0..40 {
            let dirty = crowd.iter().copied().collect();
            let (now, later) = nearest_first(dirty, &waited, 25, |entity| places[&entity]);
            assert_eq!((now.len(), later.len()), (25, 75));
            for entity in now {
                *turns.entry(entity).or_default() += 1;
            }
            waited = later;
        }
        assert!(crowd[..3].iter().all(|near| turns[near] == 40), "{turns:?}");
        assert_eq!(turns.len(), crowd.len(), "someone never had a turn");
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

#[cfg(test)]
mod culling_tests {
    use super::*;
    use wgpu::util::DeviceExt;

    fn blas(id: u64, users: u32, state: BlasState) -> Blas {
        Blas {
            id,
            users,
            near: users,
            idle_since: None,
            state,
            source: Source::Skinned { first_index: 0 },
            triangles: 1,
            revision: 0,
            waited: 0,
            refit_due: false,
            own_indices: None,
            cut_outs: None,
            left_out: false,
            looks: (0, 0.0),
        }
    }

    /// A mesh at `center`, traced once its BLAS is built.
    fn traced(key: BlasKey, rows: Vec<RayInstance>, center: DVec3, radius: f64) -> Traced {
        Traced {
            key,
            rows,
            materials: Vec::new(),
            programs: Vec::new(),
            world: DMat4::from_translation(center),
            movable: false,
            space: 0,
            slot: None,
            first_row: 0,
            source_hint: (Source::Skinned { first_index: 0 }, 1),
            cut_outs: None,
            center,
            radius,
            bounds_local: [0.0; 4],
            culled: false,
            near: true,
            skinned: false,
            template: false,
        }
    }

    /// Builds what is queued, as far as the bookkeeping goes.
    fn build_queued(rays: &mut WorldRayScene) {
        while let Some(key) = rays.build_queue.pop_front() {
            if let Some(blas) = rays.blases.get_mut(&key) {
                if blas.state == BlasState::Queued {
                    blas.state = BlasState::Built;
                }
            }
        }
    }

    /// A source of as many groups as it says, a plant each, side by side.
    struct Rows(Vec<helio_mesh_api::ImpostorWant>, u32);

    impl helio_mesh_api::RayPlantSource for Rows {
        fn kinds(&self) -> &[helio_mesh_api::ImpostorWant] {
            &self.0
        }
        fn groups_near(&self, _: [f64; 3], _: f32, out: &mut Vec<helio_mesh_api::RayPlantGroup>) {
            out.extend((0..self.1).map(|id| helio_mesh_api::RayPlantGroup {
                id,
                origin: [f64::from(id) * 10.0, 0.0, 0.0],
                center: [f64::from(id) * 10.0, 0.0, 0.0],
                half_extents: [4.0; 3],
                count: 1,
            }));
        }
        fn plants_of(&self, _: u32, out: &mut Vec<helio_mesh_api::RayPlant>) {
            out.push(helio_mesh_api::RayPlant {
                position: [0.0; 3],
                axes: glam::Mat3::IDENTITY.to_cols_array_2d(),
                kind: 0,
            });
        }
    }

    /// The instances of the mesh sets and the plants are traced side by side, whichever comes first
    /// and whichever changes: plants that come, change or go leave the instances in their slots.
    #[test]
    fn plants_leave_the_sets_instances_traced() {
        let Some((device, queue)) = ray_device() else {
            return;
        };
        let want = helio_mesh_api::ImpostorWant::new("tree.mesh", "");
        want.publish(Some(7));
        let cards = PlantCards::default();
        let corner = |x: f32, y: f32| (Vec3::new(x, y, 0.0), glam::Vec2::new(x, y));
        cards.set(
            7,
            Some(Arc::new(crate::plant_cards::PlantCard {
                words: vec![1, 1, 1, 0, 0, 0, 0, 0],
                triangles: [[corner(0.0, 0.0), corner(1.0, 0.0), corner(0.0, 1.0)]; 3],
                reach: 1.0,
            })),
        );
        let offers = |groups| helio_mesh_api::RayPlants(Arc::new(Rows(vec![want.clone()], groups)));
        for plants_first in [false, true] {
            let mut rays =
                WorldRayScene::new(device.clone(), queue.clone(), cards.clone()).unwrap();
            rays.settings.plant_radius = 1000.0;
            let mut world = World::new();
            let holder = world.spawn();
            let key = BlasKey::Mesh {
                geometry: 1,
                sections: [(0, 3, true)].into(),
                cut_outs: Vec::new(),
            };
            rays.blases
                .insert(key.clone(), blas(1 << 40, 1, BlasState::Built));
            let mut template = traced(key, vec![RayInstance::default(); 2], DVec3::ZERO, 1.0);
            (template.template, template.culled) = (true, true);
            rays.entries.insert(
                holder,
                Entry {
                    placed: false,
                    state: Ok(template),
                },
            );
            let owner = world.spawn();
            let mut encoder = device.create_command_encoder(&Default::default());
            // A frame's order, as in `prepare`.
            let mut frame =
                |rays: &mut WorldRayScene, world: &World, instances: usize, plants: usize| {
                    rays.sync_near();
                    rays.sync_plants(world, &mut encoder);
                    let of_mesh = rays
                        .instances
                        .iter()
                        .filter(|i| i.geometry_id == 1 << 40)
                        .count();
                    assert_eq!(
                        (of_mesh, rays.plants.len()),
                        (instances, plants),
                        "plants first: {plants_first}"
                    );
                    assert_eq!(rays.slots.len(), instances + plants);
                    assert_eq!(
                        (rays.instances.len(), rays.masks.len()),
                        (instances + plants, instances + plants)
                    );
                    for (slot, instance) in rays.instances.iter().enumerate() {
                        assert_eq!(
                            rays.table.rows()[instance.custom_data as usize].instance as usize,
                            slot
                        );
                    }
                };
            if plants_first {
                world.insert(owner, offers(3));
                frame(&mut rays, &world, 0, 3);
            }
            rays.near = NearInstances::of(holder, 5);
            if !plants_first {
                frame(&mut rays, &world, 5, 0);
                world.insert(owner, offers(3));
            }
            for _ in 0..3 {
                frame(&mut rays, &world, 5, 3);
            }
            world.insert(owner, offers(2));
            frame(&mut rays, &world, 5, 2);
            rays.near.invalidate();
            frame(&mut rays, &world, 5, 2);
            rays.settings.plant_radius = 0.0;
            frame(&mut rays, &world, 5, 0);
            frame(&mut rays, &world, 5, 0);
        }
    }

    /// The bricks and the plants share the frame's proxy pool: the bricks' triangles stay theirs when
    /// the plants' make it grow.
    #[test]
    fn the_bricks_keep_their_place_in_the_pool() {
        let Some((device, queue)) = ray_device() else {
            return;
        };
        let mut rays =
            WorldRayScene::new(device.clone(), queue.clone(), PlantCards::default()).unwrap();
        let taken = rays
            .proxies
            .open(&device)
            .words
            .put(&device, &queue, bytemuck::cast_slice(&[9u32; 5]))
            .unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        rays.ensure_bricks(&mut encoder);
        let bricks = rays.bricks.clone().unwrap();
        assert!(bricks.iter().all(|(blas, _)| blas.is_some()));
        assert_eq!(
            bricks[0].1.first_index,
            taken.start + taken.len,
            "after what was there"
        );
        for pair in bricks.windows(2) {
            assert_eq!(
                pair[1].1.first_index,
                pair[0].1.first_index + pair[0].1.index_count
            );
            assert_eq!(
                pair[1].1.base_vertex,
                pair[0].1.base_vertex + pair[0].1.vertex_count
            );
        }
        rays.ensure_bricks(&mut encoder);
        assert_eq!(rays.bricks.as_ref(), Some(&bricks), "made once");
    }

    /// A walk through 60 meshes in 6 km, with their structures streamed and with all of them
    /// held: both trace the same instances at every step, each with a structure its scene
    /// holds, and streaming holds a part of them. Turned off, it holds all again.
    #[test]
    fn a_walk_traces_what_a_scene_with_every_structure_does() {
        let Some((device, queue)) = ray_device() else {
            return;
        };
        let scene = |stream| {
            let mut rays =
                WorldRayScene::new(device.clone(), queue.clone(), PlantCards::default()).unwrap();
            rays.settings.culling_radius = 300.0;
            rays.settings.culling_angle = 1f64.to_radians();
            rays.settings.stream_structures = stream;
            rays
        };
        let mut scenes = [scene(false), scene(true)];
        let mut world = World::new();
        for i in 0..600u32 {
            let entity = world.spawn();
            // Ten of each mesh side by side.
            let center = DVec3::new(f64::from(i) * 10.0, 0.0, f64::from(i % 7) * 5.0);
            for rays in &mut scenes {
                let key = BlasKey::Mesh {
                    // The two scenes share no structure, so each has to hold its own.
                    geometry: u128::from(i / 10)
                        + if rays.settings.stream_structures {
                            1000
                        } else {
                            0
                        },
                    sections: [(0, 3, true)].into(),
                    cut_outs: Vec::new(),
                };
                let source = (Source::Skinned { first_index: 0 }, 1);
                let mut traced =
                    traced(key.clone(), vec![bytemuck::Zeroable::zeroed()], center, 0.5);
                traced.culled = !rays.settings.traces(center.distance(rays.eye), 0.5, 1.0);
                traced.near = rays.wants_structure(&traced);
                rays.culled += usize::from(traced.culled);
                if !traced.culled {
                    rays.awaiting_blas.insert(entity);
                }
                if !rays.blases.contains_key(&key) {
                    rays.dropped += 1;
                    rays.blases
                        .insert(key.clone(), blas(0, 0, BlasState::Dropped));
                }
                rays.blases.get_mut(&key).unwrap().users += 1;
                if traced.near {
                    rays.want(&key, source);
                }
                rays.entries.insert(
                    entity,
                    Entry {
                        placed: false,
                        state: Ok(traced),
                    },
                );
            }
        }
        let start = Instant::now();
        let step = |rays: &mut WorldRayScene, x: f64, second: u64| {
            rays.eye.x = x;
            rays.now = start + Duration::from_secs(second);
            rays.retest();
            rays.drop_idle();
            build_queued(rays);
            rays.admit_built();
            let mut traced: Vec<_> = rays.slots.clone();
            traced.sort_by_key(|entity| entity_bits(*entity));
            for (slot, entity) in rays.slots.iter().enumerate() {
                let Some(Ok(traced)) = rays.entries.get(entity).map(|e| &e.state) else {
                    panic!("slot {slot} traces no mesh");
                };
                let held = &rays.blases[&traced.key];
                assert!(held.state == BlasState::Built);
                assert_eq!(rays.instances[slot].geometry_id, held.id);
                let shared = rays.shared.lock();
                assert!(
                    shared.ledger.state(&traced.key.shared().unwrap()).is_some(),
                    "it was freed"
                );
            }
            traced
        };
        // Out and back, with a jump, at 20 m a second.
        let path = (0..300)
            .map(|i| f64::from(i) * 20.0)
            .chain([0.0])
            .chain((0..100).map(|i| 2000.0 - f64::from(i) * 20.0));
        let mut most = 0;
        let mut second = 0;
        for x in path {
            second += 1;
            let [all, streamed] = &mut scenes;
            assert_eq!(step(all, x, second), step(streamed, x, second), "at {x} m");
            assert_eq!(all.dropped, 0);
            if x > 1000.0 {
                most = most.max(streamed.blases.len() - streamed.dropped);
            }
        }
        assert!(most > 0 && most <= 30, "{most} of 60 held at once");
        let streamed = &mut scenes[1];
        let dropped = streamed
            .blases
            .values()
            .filter(|b| b.state == BlasState::Dropped)
            .count();
        assert_eq!(dropped, streamed.dropped);

        streamed.settings.stream_structures = false;
        streamed.tested_at = None;
        step(streamed, 20.0, second + 1);
        assert_eq!(streamed.dropped, 0);
        assert!(
            streamed
                .blases
                .values()
                .all(|b| b.state == BlasState::Built)
        );
    }

    /// A walk past 60 meshes of several sizes under a memory limit that holds ten of their
    /// structures: never more are held, what is traced is part of what is traced without a limit,
    /// and nothing left out looks clearly larger than what is kept. Without the limit all of them
    /// are traced again.
    #[test]
    fn under_a_memory_limit_the_meshes_that_look_largest_are_traced() {
        let Some((device, queue)) = ray_device() else {
            return;
        };
        const HOLDS: u64 = 10;
        let mut rays = WorldRayScene::new(device, queue, PlantCards::default()).unwrap();
        // No size is known without real builds: 64 bytes for each one's only triangle.
        rays.settings.structure_bytes = Some(HOLDS * 64);
        rays.settings.stream_structures = true;
        let mut world = World::new();
        for i in 0..60u32 {
            let entity = world.spawn();
            let center = DVec3::new(f64::from(i) * 20.0, 0.0, 10.0);
            let radius = [0.3, 1.0, 4.0][i as usize % 3];
            let key = BlasKey::Mesh {
                geometry: 5000 + u128::from(i),
                sections: [(0, 3, true)].into(),
                cut_outs: Vec::new(),
            };
            let mut traced = traced(
                key.clone(),
                vec![bytemuck::Zeroable::zeroed()],
                center,
                radius,
            );
            // Nothing is traced or built before the first plan.
            (traced.culled, traced.near) = (true, false);
            rays.culled += 1;
            rays.dropped += 1;
            let mut held = blas(0, 0, BlasState::Dropped);
            held.users = 1;
            rays.blases.insert(key, held);
            let state = Ok(traced);
            rays.entries.insert(
                entity,
                Entry {
                    placed: false,
                    state,
                },
            );
        }
        let start = Instant::now();
        let mut frames = 0;
        let mut frame = |rays: &mut WorldRayScene, x: f64| {
            frames += 1;
            rays.now = start + Duration::from_millis(100 * frames);
            rays.eye.x = x;
            rays.follow_plan();
            rays.retest();
            rays.drop_idle();
            build_queued(rays);
            rays.admit_built();
        };
        let meshes = |rays: &WorldRayScene| -> Vec<(bool, f64)> {
            let of = rays
                .entries
                .iter()
                .filter_map(|(_, e)| e.state.as_ref().ok());
            of.map(|traced| {
                let reached = !leaves_out(&rays.settings, rays.eye, traced, false);
                assert!(traced.slot.is_none() || reached);
                let span = if reached {
                    looks(rays.eye, traced)
                } else {
                    0.0
                };
                (traced.slot.is_some(), span)
            })
            .collect()
        };
        for x in (0..80).map(|i| f64::from(i) * 15.0) {
            for _ in 0..8 {
                frame(&mut rays, x);
            }
            let held = rays.blases.len() - rays.dropped;
            assert!(held as u64 <= HOLDS, "{held} held at {x} m");
            let meshes = meshes(&rays);
            let kept = meshes.iter().filter(|mesh| mesh.0).map(|mesh| mesh.1);
            let (count, least) = (kept.clone().count(), kept.fold(f64::INFINITY, f64::min));
            let missing = meshes.iter().filter(|mesh| !mesh.0).map(|mesh| mesh.1);
            let most = missing.fold(0.0, f64::max);
            assert!(
                count > 0 && most <= least * 1.3,
                "{most} is left out, {least} kept, at {x} m"
            );
        }
        assert!(rays.shared.lock().budget.left_out().structures > 0);
        let generation = rays.shared.lock().budget.generation();
        for _ in 0..50 {
            frame(&mut rays, 79.0 * 15.0);
        }
        let now = rays.shared.lock().budget.generation();
        assert_eq!(now, generation, "a still eye changes nothing");

        rays.settings.structure_bytes = None;
        rays.leave_plan();
        rays.tested_at = None;
        for _ in 0..3 {
            frame(&mut rays, 600.0);
        }
        assert!(
            meshes(&rays)
                .iter()
                .all(|(traced, span)| *traced == (*span > 0.0))
        );
    }

    /// Meshes join and leave as the eye travels, over more of them than a frame
    /// of the re-test looks at: every slot's custom data still names rows that
    /// name the slot, and what is traced is what the criterion keeps. Skipped on
    /// a device without ray queries.
    #[test]
    fn rows_follow_their_instances_as_the_eye_travels() {
        let Some((device, queue)) = ray_device() else {
            return;
        };
        let mut rays =
            WorldRayScene::new(device.clone(), queue.clone(), PlantCards::default()).unwrap();
        let vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&[0f32, 0., 0., 1., 0., 0., 0., 1., 0.]),
            usage: wgpu::BufferUsages::BLAS_INPUT,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        for id in 0..48u64 {
            rays.blas
                .build(
                    id,
                    &mut encoder,
                    vec![BlasSegment {
                        geometry: BlasGeometry {
                            positions_revision: 0,
                            topology_revision: 0,
                            vertices: &vertices,
                            first_vertex: 0,
                            vertex_count: 3,
                            vertex_stride: 12,
                            indices: None,
                            first_index: 0,
                            index_count: 0,
                        },
                        opaque: true,
                    }],
                    helio_core::Movability::Static,
                )
                .unwrap();
        }
        queue.submit([encoder.finish()]);
        let key = |id: u64| BlasKey::Mesh {
            geometry: u128::from(id),
            sections: [(0, 3, true)].into(),
            cut_outs: Vec::new(),
        };
        for id in 0..48u64 {
            rays.blases.insert(key(id), blas(id, 1, BlasState::Built));
        }
        let mut world = World::new();
        let mut seed = 7u64;
        let mut random = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as f64 / (1u64 << 31) as f64
        };
        for i in 0..40_000u64 {
            let entity = world.spawn();
            let center = DVec3::new(random() * 600.0 - 300.0, 0.0, random() * 600.0 - 300.0);
            let radius = if i % 4 == 0 { 8.0 } else { 0.6 };
            rays.entries.insert(
                entity,
                Entry {
                    placed: false,
                    state: Ok(traced(
                        key(i % 48),
                        // Told apart by their first index.
                        vec![
                            RayInstance {
                                first_index: i as u32,
                                ..bytemuck::Zeroable::zeroed()
                            };
                            1 + (i % 3) as usize
                        ],
                        center,
                        radius,
                    )),
                },
            );
            rays.awaiting_blas.insert(entity);
        }
        rays.settings.culling_radius = 300.0;
        rays.settings.culling_angle = 1f32.to_radians() as _;
        rays.eye = DVec3::new(0.0, 2.0, 0.0);
        rays.tested_at = Some(rays.eye);
        rays.admit_built();
        rays.upload_table();
        // There and back, so meshes leave and join again.
        for x in [60.0, 150.0, 40.0, -90.0, 0.0] {
            rays.eye.x = x;
            for _ in 0..40_000 / CULLING_SWEEP + 1 {
                rays.retest();
            }
            rays.admit_built();
            rays.upload_table();
            assert_eq!(rays.slots.len(), rays.instances.len());
            assert_eq!(rays.slots.len(), rays.masks.len());
            let mut rows = 0;
            for (slot, entity) in rays.slots.iter().enumerate() {
                let Some(Ok(traced)) = rays.entries.get(entity).map(|e| &e.state) else {
                    panic!("slot {slot} traces no mesh");
                };
                assert_eq!(traced.slot, Some(slot));
                let first = rays.instances[slot].custom_data as usize;
                rows += traced.rows.len();
                for (row, own) in rays.table.rows()[first..].iter().zip(&traced.rows) {
                    assert_eq!(
                        (row.instance, row.first_index),
                        (slot as u32, own.first_index)
                    );
                }
            }
            assert_eq!(rows, rays.table.live());
            assert_eq!(rays.slots.len() + rays.culled, 40_000);
        }
    }
}
