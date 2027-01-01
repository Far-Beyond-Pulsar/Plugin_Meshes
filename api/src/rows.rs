//! The rows the meshes' components author (objects, render groups) and the
//! mesh pools they address. The object batch projects
//! them into transient instance and coordinate-space inputs.

pub use crate::asset_types::SkinVertex;

/// Mesh vertices: a pool shared by every mesh. A [`StaticObjectRow`]'s
/// `vertex_offset` addresses it. Engines fill it (Helio's standalone hosts use
/// `helio_mesh_host::MeshComponent`).
pub const MESH_VERTICES: helio_core::PoolContract<crate::PackedVertex> =
    helio_core::PoolContract::new("builtin_mesh_vertex");

/// Mesh indices: a pool shared by every mesh, addressed by a
/// [`StaticObjectRow`]'s `first_index`/`index_count`.
pub const MESH_INDICES: helio_core::PoolContract<u32> =
    helio_core::PoolContract::new("builtin_mesh_index");

/// Stable group membership. `group_mask == 0` means always visible.
#[derive(bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct RenderGroupRow {
    pub group_mask: u64,
}

// SAFETY: a `#[repr(C)]` bytemuck `Pod` row: no padding bytes, any bit
// pattern valid. Lets an engine's SceneDB component embed it.
unsafe impl pulsar_scenedb::Pod for RenderGroupRow {}

/// The buffer the renderer reads [`RenderGroupRow`]s from. Engines produce it
/// (a SceneDB component stored under this key, or a scene derivation).
pub const RENDER_GROUPS: helio_core::BufferContract<RenderGroupRow> =
    helio_core::BufferContract::new("render_groups");

/// A single-mesh static-object placement: SceneDB-owned mesh/material row
/// indices, a world transform, a culling bound, and the static draw
/// parameters a GPU-driven instancing/culling pipeline needs to read this
/// row directly with no per-frame CPU involvement.
///
/// `SectionedObjectComponent` above covers the multi-material case, which
/// additionally needs the owning `MultiMeshId`/per-section materials tracked
/// elsewhere.
///
/// # Why the draw parameters are stored, not derived per frame
///
/// `index_count`/`first_index`/`vertex_offset` (the mesh's vertex/index
/// range), and `material_class`/`graph_hash` (the material's
/// pipeline-selection key) are authored alongside the row. They are not
/// resolved through a renderer API; the SceneDB asset/ingestion layer owns
/// that resolution before inserting this component.
///
/// `mesh_slot` and `material_slot` are indices into the keyed SceneDB asset
/// buffers. The draw pipeline consumes those plain indices; no renderer
/// handle type is stored or reconstructed here.
///
/// # What's NOT solved by this component alone
///
/// Building the *grouped* `draw_calls`/`instances`/`aabbs` arrays a
/// GPU-driven culling pass reads (batching same-mesh-same-material
/// instances into one indirect draw call, partitioned into contiguous
/// opaque/transparent/forward ranges by `material_class`) requires sorting
/// every live `StaticObjectRow` row by `(material_class, graph_hash,
/// mesh_id, material_id)` — a cross-entity operation, not a per-row one.
/// That GPU sort/group/dispatch pipeline is specified but not yet
/// implemented; see the Helio issue tracking it. Until it lands, a
/// consumer must still assemble those arrays itself from a `World` query
/// over this component (a per-frame CPU cost, same category as the
/// pre-existing shadow-atlas scoring — tracked, not silently hidden).
#[derive(bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct StaticObjectRow {
    pub mesh_slot: u32,
    pub mesh_generation: u32,
    pub material_slot: u32,
    pub material_generation: u32,
    pub transform: [[f32; 4]; 4],
    /// Previous frame's `transform`, for TAA/TSR motion vectors. Equal to
    /// `transform` (zero apparent velocity) the frame this row is first
    /// inserted or whenever a caller uses [`Self::with_transform`] without
    /// tracking real per-frame motion -- a quality simplification (a
    /// stationary-looking first frame), never a correctness one.
    pub prev_transform: [[f32; 4]; 4],
    /// Columns of the inverse transpose. The fourth words of the first two hold the crown sky
    /// occlusion of a plant's row (`crown_sky_words` of `crate::CROWN_SKY_SNIPPET`); 0: none.
    pub normal_mat: [[f32; 4]; 3],
    pub bounds: [f32; 4],
    /// Resolved once at spawn time from `Renderer::mesh_slice` -- see the
    /// struct doc's "Why the draw parameters are stored" section.
    pub index_count: u32,
    pub first_index: u32,
    pub vertex_offset: i32,
    /// Resolved once at spawn time from `Renderer::material_batch_key`.
    pub material_class: u32,
    pub graph_hash_lo: u32,
    pub graph_hash_hi: u32,
    /// See `crate::GpuInstanceData::flags`.
    pub flags: u32,
    /// Which section of its mesh the row draws (the scene join writes one
    /// row per section; the authored LOD reads it to pick the section).
    pub section_index: u32,
}

// SAFETY: a `#[repr(C)]` bytemuck `Pod` row: no padding bytes, any bit
// pattern valid. Lets an engine's SceneDB component embed it.
unsafe impl pulsar_scenedb::Pod for StaticObjectRow {}

/// The skinned meshes' per-vertex skin influences (a variable-length pool
/// the skinned drawers read by instance range).
pub const SKELETAL_SKIN_VERTICES: &str = "skeletal_skin_vertices";
/// The vertices the morph targets of the skinned meshes move (a
/// variable-length pool the skin cache reads by instance range).
pub const SKELETAL_MORPHS: &str = "skeletal_morphs";
/// The virtual-geometry instance rows (`GpuVgInstance`), one per VG-active
/// instance, which the VG host derives and the VG passes read.
pub const VG_INSTANCES: &str = "vg_instances";

/// [`SKELETAL_SKIN_VERTICES`] as a contract: a pool of [`SkinVertex`]es the
/// skinned drawers read by instance range.
pub const SKIN_VERTICES: helio_core::PoolContract<SkinVertex> =
    helio_core::PoolContract::new(SKELETAL_SKIN_VERTICES);

/// [`SKELETAL_MORPHS`] as a contract: a pool of words. A mesh's are where the
/// entries of each of its vertices begin and the last end, counted from the
/// mesh's first word, then the entries: the target, what it adds to the
/// position (3 x f32), and half of what it adds to the normal (3 signed
/// numbers of 10 bits).
pub const SKIN_MORPHS: helio_core::PoolContract<u32> =
    helio_core::PoolContract::new(SKELETAL_MORPHS);

/// A vertex of the skin cache ([`SKIN_CACHE`]): a skinned instance's vertex
/// as its pose places it this frame, in the mesh's space. 32 bytes, the
/// position first, so a deforming BLAS builds from the cache directly (a
/// `Float32x3` at stride 32).
///
/// The normal and tangent are octahedral, 16 bits an axis (the frame's
/// unit-vector packing, `helio_frame_api::rays::stream::pack_unit` /
/// `scene_pack_unit`): finer than the vertex shaders' float blend shows on a
/// specular lobe, as other engines' skin caches moved to 16-bit tangents. The
/// tangent's handedness stays the mesh vertex's bitangent sign. `previous`
/// is the position the cache held before this frame's pose, for motion
/// vectors.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SkinnedVertex {
    pub position: [f32; 3],
    pub normal: u32,
    pub previous: [f32; 3],
    pub tangent: u32,
}

/// A row of [`SKIN_CACHE_ROWS`], by mesh-instance entity row (the instance
/// rows' `mesh_id`): where that instance's vertices are in the cache.
/// Mesh-pool vertex `v` of the instance is cache vertex `v + offset`
/// (wrapping, as the instance rows' offsets are); `resident` is 0 for an
/// instance the cache does not hold (it draws its rest pose); `pose` changes
/// whenever the skin pass writes new positions for it (what a cache of
/// rendered results, such as a shadow page, keys a skinned caster on: its
/// transform alone does not change when it moves).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SkinCacheRow {
    pub offset: u32,
    pub resident: u32,
    pub pose: u32,
    /// Non-zero once the pose stopped: `previous` is `position` (motion
    /// vectors stop with the pose without a pass over the vertices).
    pub settled: u32,
}

/// The skin cache: every resident skinned instance's vertices this frame
/// ([`SkinnedVertex`]), written once a frame for the instances whose pose
/// changed by the meshes' skin pass and read by everything that draws or
/// traces a skinned mesh (the G-buffer, shadow, forward, transparent and
/// selection drawers, the deforming BLASes, the meshes' tracer). One
/// skinning path: what is rasterised is what is traced.
pub const SKIN_CACHE: helio_core::BufferContract<SkinnedVertex> =
    helio_core::BufferContract::new("skin_cache");

/// The skin cache's instance table ([`SkinCacheRow`] by mesh-instance
/// entity row).
pub const SKIN_CACHE_ROWS: helio_core::BufferContract<SkinCacheRow> =
    helio_core::BufferContract::new("skin_cache_rows");

/// The poses of the skinned instances drawn as virtual geometry (`helio_vg_format::skin`: a
/// row a mesh-instance entity row, then the joints' matrices). The skin cache's to write:
/// one owner decides what pose an instance shows, whichever way it is drawn.
pub const SKIN_POSES: helio_core::BufferContract<[u32; 4]> =
    helio_core::BufferContract::new("skin_poses");

/// The numbers of the mesh pool's vertices, `[0, 1, 2, …]` up to the end of the
/// last mesh the skin cache holds: what tells a drawer which vertex of the pool
/// it shades (`draw_slots`, [`crate::draw_vertices`]). A vertex past the end
/// belongs to no skinned mesh, and what is read for it is not used.
pub const MESH_POOL_VERTICES: helio_core::BufferContract<u32> =
    helio_core::BufferContract::new("mesh_pool_vertices");

/// The head of [`SKIN_SHADOW_REACH`], one row long (WGSL `SkinReach`,
/// `//!use mesh_skin_reach`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SkinReachHeader {
    /// The skin cache's: non-zero while a skinned instance is out of view, so
    /// its shadow may be the only thing of it the frame shows.
    pub enabled: u32,
    /// The shadow cull's: entries it listed this frame.
    pub count: u32,
    pub _pad: [u32; 6],
}

/// A skinned caster the shadow cull listed, after the head of
/// [`SKIN_SHADOW_REACH`] (WGSL `SkinReachEntry`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SkinReachEntry {
    /// Its bounding sphere (centre, radius), as the shadow cull tests it.
    pub sphere: [f32; 4],
    /// Its instance rows' `mesh_id` (the mesh-instance entity row).
    pub mesh_id: u32,
    /// Non-zero: the sphere reaches a live shadow face.
    pub hit: u32,
    pub _pad: [u32; 2],
}

/// Which skinned instances' shadows the frame shows: a [`SkinReachHeader`]
/// then [`SkinReachEntry`] rows. The skin cache owns it; the shadow cull
/// fills it while the head asks (each movable skinned caster against every
/// live shadow face), and the cache reads it back to skin the casters the
/// camera does not want.
pub const SKIN_SHADOW_REACH: helio_core::BufferContract<SkinReachEntry> =
    helio_core::BufferContract::new("skin_shadow_reach");

/// [`VG_INSTANCES`] as a contract: [`helio_vg_format::GpuVgInstance`] rows.
pub const VG_INSTANCE_ROWS: helio_core::BufferContract<helio_vg_format::GpuVgInstance> =
    helio_core::BufferContract::new(VG_INSTANCES);

/// The scene join's structure marker: a buffer whose `content_generation`
/// moves only when objects are added, removed or change what they are (mesh,
/// material, flags), not when they move. It carries no rows (handle
/// `row_bytes` 0), only the generation; consumers that sort and group on the
/// objects keep their work while it is unchanged.
pub const OBJECTS_STRUCTURE: helio_core::BufferContract<()> =
    helio_core::BufferContract::new("scene_objects_structure");

/// The object slots (rows of [`STATIC_OBJECTS`]) a frame that only moved
/// objects rewrote, as `[total, fresh, slot, ..]` words: this frame's moved
/// slots plus the previous frame's. Published only for a run whose list is
/// complete; like [`OBJECTS_STRUCTURE`] it has no row stride (handle
/// `row_bytes` 0).
pub const OBJECTS_MOVED: helio_core::BufferContract<()> =
    helio_core::BufferContract::new("scene_objects_moved");

/// One `u32` per [`STATIC_OBJECTS`] row: non-zero = the row belongs to a
/// virtual-geometry-active instance, so the main view's classic draw skips it
/// and the shadow drawer casts it from its clusters.
pub const CLASSIC_SUPPRESSED: helio_core::BufferContract<u32> =
    helio_core::BufferContract::new("classic_suppressed");

/// One `u32` per [`STATIC_OBJECTS`] row: the entity index of the object the
/// row's mesh instance is attached to, plus one (zero for a row no object
/// placed). Written by the scene join with the rows' structure, so it changes
/// when meshes are added, removed or reattached, never when objects move or
/// the selection changes. Per-object data a mesh pass needs is joined through
/// it (the editor's selection, `helio_frame_api::selection::OBJECT_SELECTED`).
pub const STATIC_OBJECT_OWNERS: helio_core::BufferContract<u32> =
    helio_core::BufferContract::new("static_object_owners");

/// The buffer the renderer reads [`StaticObjectRow`]s from. Engines produce it
/// (a SceneDB component stored under this key, or a scene derivation).
pub const STATIC_OBJECTS: helio_core::BufferContract<StaticObjectRow> =
    helio_core::BufferContract::new("static_objects");

impl StaticObjectRow {
    /// Construct an object row from already-resolved SceneDB asset metadata.
    ///
    /// `mesh_slot` and `material_slot` are plain SceneDB row indices. The
    /// renderer is intentionally absent: resolving those indices and the
    /// associated draw range belongs to the asset/component authoring side.
    #[expect(clippy::too_many_arguments)]
    pub fn new(
        mesh_slot: u32,
        mesh_generation: u32,
        material_slot: u32,
        material_generation: u32,
        transform: glam::Mat4,
        bounds: [f32; 4],
        index_count: u32,
        first_index: u32,
        vertex_offset: i32,
        material_class: u32,
        graph_hash: u64,
        flags: u32,
    ) -> Self {
        Self {
            mesh_slot,
            mesh_generation,
            material_slot,
            material_generation,
            transform: transform.to_cols_array_2d(),
            prev_transform: transform.to_cols_array_2d(),
            normal_mat: normal_matrix_cols(transform),
            bounds,
            index_count,
            first_index,
            vertex_offset,
            material_class,
            graph_hash_lo: graph_hash as u32,
            graph_hash_hi: (graph_hash >> 32) as u32,
            flags,
            section_index: 0,
        }
    }

    pub fn transform(&self) -> glam::Mat4 {
        glam::Mat4::from_cols_array_2d(&self.transform)
    }

    pub fn graph_hash(&self) -> u64 {
        (self.graph_hash_hi as u64) << 32 | self.graph_hash_lo as u64
    }

    /// Re-place this row at a new transform/bounds, recomputing `normal_mat`
    /// to match (it's derived from `transform`, so the two must never drift
    /// apart). `mesh`/`material` and their resolved draw parameters are
    /// static asset properties and are carried over unchanged -- moving an
    /// object never needs to re-resolve them.
    pub fn with_transform(mut self, transform: glam::Mat4, bounds: [f32; 4]) -> Self {
        self.prev_transform = self.transform;
        self.transform = transform.to_cols_array_2d();
        self.normal_mat = normal_matrix_cols(transform);
        self.bounds = bounds;
        self
    }
}

/// Inverse-transpose of `m`'s upper-left 3x3, as three padded columns
/// (matches `crate::GpuInstanceData::normal_mat`'s layout).
fn normal_matrix_cols(m: glam::Mat4) -> [[f32; 4]; 3] {
    let m3 = glam::Mat3::from_mat4(m);
    let inv_t = m3.inverse().transpose();
    let c0 = inv_t.x_axis;
    let c1 = inv_t.y_axis;
    let c2 = inv_t.z_axis;
    [
        [c0.x, c0.y, c0.z, 0.0],
        [c1.x, c1.y, c1.z, 0.0],
        [c2.x, c2.y, c2.z, 0.0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn component_layouts_are_stable() {
        assert_eq!(std::mem::size_of::<RenderGroupRow>(), 8);
    }
}
