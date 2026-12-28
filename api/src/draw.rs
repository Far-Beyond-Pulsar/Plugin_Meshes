//! GPU instance/draw-call/object-batch shapes: what `helio-pass-object-batch`
//! assembles every frame (see [`crate::ObjectBatchFrameData`]). Their WGSL is
//! [`crate::DRAW_ROWS_WGSL`].

use bytemuck::{Pod, Zeroable};

// ── Instance flags (`GpuInstanceData::flags`) ───────────────────────────────
//
// Distinct from a pass's own material `FLAG_*` constants (e.g.
// `GpuMaterial::flags` in `helio-mats`). Same names, different field — check
// which one you are setting.

/// This instance contributes to the shadow atlas.
pub const INSTANCE_FLAG_CASTS_SHADOW: u32 = 1 << 0;

/// This instance receives shadows.
pub const INSTANCE_FLAG_RECEIVES_SHADOW: u32 = 1 << 1;

/// Skip GPU culling for this instance: it is always considered visible.
///
/// Both the frustum test in `indirect_dispatch.wgsl` and the Hi-Z occlusion test in
/// `occlusion_cull.wgsl` pass unconditionally when this bit is set.
///
/// # When this is the right answer
///
/// Culling in this engine is driven by a single world-space bounding **sphere** per
/// instance ([`GpuInstanceData::bounds`]). That representation degrades badly for very
/// large or very flat geometry: a ground plane's sphere has a radius set by its diagonal,
/// so it is enormous relative to the geometry actually inside it, and it both fails to
/// cull anything useful *and* is easy to get wrong in the direction that deletes visible
/// geometry. For a handful of such objects — ground planes, skyboxes, an interior shell
/// the camera lives inside — testing them at all is worth less than the risk of testing
/// them wrongly.
///
/// # When it is not
///
/// This is an escape hatch, not a fix. An instance carrying this flag is submitted every
/// frame no matter where the camera looks, so setting it broadly gives back exactly the
/// GPU-driven culling this engine exists to do. If you find yourself setting it on many
/// objects, the real answer is almost always to split the geometry into pieces whose
/// bounding spheres are tight.
pub const INSTANCE_FLAG_ALWAYS_VISIBLE: u32 = 1 << 2;

/// This instance is `Movable` (participates in the dynamic shadow atlas and
/// per-frame movement bookkeeping) rather than `Static`/`Stationary`. Unset
/// (0) is the common case and matches a `Zeroable`-default row: an instance
/// nobody has ever tagged movable is treated as static, the cheaper and more
/// common case for this pass's shadow-partitioned indirect buffers -- see
/// this crate's module doc for how this bit feeds the static/movable shadow
/// split, computed from a CPU-side `Movability` enum per object.
pub const INSTANCE_FLAG_MOVABLE: u32 = 1 << 3;

/// Another renderer (virtual geometry) draws this instance in the main view:
/// the main-view frustum cull (`indirect_dispatch.wgsl`) skips it. The row
/// stays in the batch, and is how the shadow drawer knows the instance: it
/// casts from its clusters too ([`crate::ClusterCasterDrawer`]), or, where the
/// device cannot cull casters by face, from its classic geometry. Set by the object batch from the scene buffer
/// `classic_suppressed` (one `u32` per `static_objects` row).
pub const INSTANCE_FLAG_CLASSIC_SUPPRESSED: u32 = 1 << 4;

/// A skinned instance: its vertices this frame are in the skin cache
/// (`crate::SKIN_CACHE`, found by its `mesh_id` in `crate::SKIN_CACHE_ROWS`),
/// not the mesh pool. Set by the skinned mesh's draw rows.
pub const INSTANCE_FLAG_SKINNED: u32 = 1 << 5;

/// The instance asks to render through virtual geometry (the static mesh
/// component's `virtual_geometry` property, written by its draw rows). The
/// virtual-geometry instance derivation makes it VG-active only once the mesh's
/// cluster data is resident; until then, and whenever the flag is clear, the
/// instance draws classically. Nothing else reads it.
pub const INSTANCE_FLAG_VIRTUAL_GEOMETRY: u32 = 1 << 6;

/// A baked impostor of the instance's mesh is ready and takes the instance over
/// in views where it is small enough (`crate::REPRESENTATION_SNIPPET`): such an
/// instance's geometry is skipped by that view's cull. Set by the object batch
/// from the representation rows.
pub const INSTANCE_FLAG_IMPOSTOR_READY: u32 = 1 << 7;

/// The instance asks to be drawn as a baked impostor where it is small on
/// screen (the static mesh component's `impostor` property, written by its draw
/// rows). The impostor derivation marks it ready only once the mesh's atlas is
/// baked and resident; nothing else reads it.
pub const INSTANCE_FLAG_IMPOSTOR: u32 = 1 << 16;

/// The row's `mesh_id` is a tint seed (a stored plant has no mesh-instance entity; `mesh_id` is read otherwise
/// only with [`INSTANCE_FLAG_SKINNED`]): every drawer of the plant, its impostor and its classic geometry alike,
/// shades its leaves in its own shade of green (`impostor_tree_tint`), so a plant keeps its colour across the
/// switch. Set by the stored foliage's expansion and near drawer for a plant whose record carries a seed (its
/// variant, 0 = none).
pub const INSTANCE_FLAG_TINT_SEED: u32 = 1 << 17;

/// The row's `prev_model` holds the ground under the plant instead of a previous transform (a placed plant never
/// moves by itself, so its previous transform is its transform): the first nine floats are the ground's height over
/// a 3 x 3 grid across the row's bounding radius about its root, in frame metres, each relative to the grid's centre;
/// the vertex stage lifts each vertex by them, fading out over the plant's first metre of height
/// (`mesh_ground_conform` of `//!use mesh_draw_rows`), so a flat patch follows the ground it stands on. Set by the
/// stored foliage near drawer (`foliage.near_ground_conform`).
pub const INSTANCE_FLAG_GROUND_CONFORM: u32 = 1 << 18;

/// The row is drawn without the occlusion test against the previous frame's depth
/// (frustum and the other culls still apply). Set on tiles of a large mesh
/// (`meshes_component::mesh_tiling`, `mesh_tiles.occlusion_test` off), where a tile
/// appearing a frame late would show as a hole in the ground.
pub const INSTANCE_FLAG_NO_OCCLUSION: u32 = 1 << 19;

/// The row's impostor is the whole instance: no geometry of it is drawn this frame, so the switch's dissolve
/// band (`mesh_dissolve_level`) takes no pixel from it. Without the flag an impostor wider than the switch and its
/// band leaves every pixel to the geometry. Set by an owner that draws an impostor where the switch alone would
/// have drawn the geometry (the stored foliage: a plant past its cluster budget, or whose geometry is not resident).
pub const INSTANCE_FLAG_IMPOSTOR_ALONE: u32 = 1 << 20;

/// The instance can be cut away (the static mesh component's `cut_away`
/// property, written by its draw rows): the G-buffer and forward drawers
/// discard its fragments inside its box ([`MeshCutAway`], [`MESH_CUT_AWAY`]).
/// Only the camera's surface is cut: shadows, rays and picking keep the whole
/// mesh. Such an instance draws classically (no virtual geometry, no impostor,
/// which do not test the box).
pub const INSTANCE_FLAG_CUT_AWAY: u32 = 1 << 21;

/// The row is an instance set's ([`crate::instance_sets`]): no object owns it,
/// and it is at another place in the buffer each frame. An object row's
/// `vertex_offset` is then what a material's per-instance variation is keyed by
/// and its `first_index` (an instance row's `mesh_id`) the instance's dissolve
/// level (`mesh_dissolve_level`).
pub const INSTANCE_FLAG_SET: u32 = 1 << 22;

/// The row's triangles show the side a mirror would: its faces are culled the other way round.
pub const INSTANCE_FLAG_REVERSED_FACES: u32 = 1 << 23;

/// The object takes no decals. Every G-buffer drawer hands it on as the
/// surface's `SURFACE_FLAG_NO_OVERLAYS`, which the decal pass reads.
pub const INSTANCE_FLAG_NO_DECALS: u32 = 1 << 24;

/// With [`INSTANCE_FLAG_CLASSIC_SUPPRESSED`]: the portal occurrences still draw the instance,
/// because what draws it in the main view does not draw through portals.
pub const INSTANCE_FLAG_PORTAL_CLASSIC: u32 = 1 << 25;

/// Raster flag (in [`crate::DrawSegment::raster_flags`]) of a segment whose
/// instances can be cut away ([`INSTANCE_FLAG_CUT_AWAY`]): only its pipelines
/// hold the box test, so every other draw keeps early depth. The object batch
/// sets it (`SEGMENT_RASTER_CUT_AWAY` in the `mesh_object_row` snippet).
pub const RASTER_FLAG_CUT_AWAY: u32 = 1 << 13;

/// The override constant the drawers' shaders gate the box test on.
pub const CUT_AWAY_CONSTANT: &str = "MESH_CUT_AWAY";

/// One mesh instance's cut-away box, in the mesh's own space (before the
/// object's transform). A zero box cuts nothing. `MeshCutAway` in the
/// `mesh_draw_rows` snippet.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct MeshCutAway {
    pub center: [f32; 3],
    pub _pad0: u32,
    pub half_extent: [f32; 3],
    pub _pad1: u32,
}

/// Per mesh instance (the mesh component's entity row, an instance row's
/// `mesh_id`): its [`MeshCutAway`].
pub const MESH_CUT_AWAY: helio_core::BufferContract<MeshCutAway> =
    helio_core::BufferContract::new("static_mesh_draw_cut_away");

/// Bit offset of the coordinate-space id within [`GpuInstanceData::flags`].
///
/// # Coordinate spaces
///
/// Every instance is drawn through `coordinate_spaces[space_id] * transform`,
/// where `coordinate_spaces` is a small GPU array of rigid transforms owned
/// by whichever pass assembles the coordinate-space registry (portals/
/// sublevels). Slot 0 is always the identity, so an untagged instance (the
/// overwhelming common case) pays one constant-buffer read and one extra
/// `mat4x4` multiply per vertex — no new pass, no branch, no separate
/// pipeline.
pub const INSTANCE_COORDINATE_SPACE_SHIFT: u32 = 8;

/// Mask for the 8-bit coordinate-space id within [`GpuInstanceData::flags`].
///
/// 256 values are encodable and [`MAX_COORDINATE_SPACES`] (256) are
/// backed by GPU storage (slot 0 is the world, so 255 frames); running out is not a
/// realistic concern.
pub const INSTANCE_COORDINATE_SPACE_MASK: u32 = 0xFF << INSTANCE_COORDINATE_SPACE_SHIFT;

/// Number of coordinate-space slots backed by GPU storage. Slot 0 is always
/// the identity (world space). Mirrors `MAX_COORDINATE_SPACES` in
/// `coordinate_spaces.wgsl` / every shader that binds the buffer — keep in sync.
pub const MAX_COORDINATE_SPACES: u32 = 256;

/// Packs `space` (a coordinate-space slot, see [`INSTANCE_COORDINATE_SPACE_SHIFT`])
/// into `flags`, replacing whatever coordinate-space id was previously set.
///
/// # Panics
/// Debug-asserts `space < MAX_COORDINATE_SPACES`; release builds mask silently.
pub const fn set_coordinate_space(flags: u32, space: u32) -> u32 {
    debug_assert!(space < MAX_COORDINATE_SPACES);
    (flags & !INSTANCE_COORDINATE_SPACE_MASK)
        | ((space << INSTANCE_COORDINATE_SPACE_SHIFT) & INSTANCE_COORDINATE_SPACE_MASK)
}

/// Reads the coordinate-space id packed into `flags` by [`set_coordinate_space`].
/// `0` (world space / identity) for any instance that never had one set.
pub const fn coordinate_space(flags: u32) -> u32 {
    (flags & INSTANCE_COORDINATE_SPACE_MASK) >> INSTANCE_COORDINATE_SPACE_SHIFT
}

/// Per-instance data for GPU-driven rendering. 208 bytes.
///
/// Uploaded once when instances change (dirty tracking), then read-only on GPU.
/// The vertex shader uses `instance_index` to look up this data from a storage buffer.
///
/// # WGSL equivalent
/// ```wgsl
/// struct GpuInstanceData {
///     transform:    mat4x4<f32>,  // 64 bytes — model matrix
///     normal_mat_0: vec4<f32>,    // 16 bytes — row 0 of normal matrix
///     normal_mat_1: vec4<f32>,    // 16 bytes — row 1
///     normal_mat_2: vec4<f32>,    // 16 bytes — row 2
///     bounds:       vec4<f32>,    // 16 bytes — bounding sphere
///     prev_model:   mat4x4<f32>,  // 64 bytes — previous frame model matrix
///     mesh_id:      u32,          //  4 bytes
///     material_id:  u32,          //  4 bytes
///     flags:        u32,          //  4 bytes
///     object_row:   u32,          //  4 bytes — the object's `static_objects` row
/// }
/// ```
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuInstanceData {
    /// Model matrix columns 0–3 (column-major, 64 bytes)
    pub model: [f32; 16],
    /// Normal matrix (inverse-transpose of upper-left 3x3, padded to 3×vec4, 48 bytes)
    pub normal_mat: [f32; 12],
    /// Bounding sphere center in world space (xyz) + radius (w)
    pub bounds: [f32; 4],
    /// Previous frame model matrix (column-major, 64 bytes)
    pub prev_model: [f32; 16],
    /// Mesh index into the global mesh table
    pub mesh_id: u32,
    /// Material index into the global material table
    pub material_id: u32,
    /// Flags (bit 0 = casts_shadow, bit 1 = receives_shadow, bit 2 = always_visible,
    /// bits 8-15 = coordinate-space id, see [`set_coordinate_space`]/[`coordinate_space`])
    pub flags: u32,
    /// The object's `static_objects` row (its entity's index): what per-object
    /// data other kinds publish is indexed by (baked lighting's lightmap
    /// regions, `helio_bake_api::LIGHTMAP_REGIONS`).
    pub object_row: u32,
}

/// Per-instance AABB in world space for GPU culling. 32 bytes.
///
/// # WGSL equivalent
/// ```wgsl
/// struct GpuAabb {
///     min: vec3<f32>,
///     _pad0: f32,
///     max: vec3<f32>,
///     _pad1: f32,
/// }
/// ```
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuInstanceAabb {
    pub min: [f32; 3],
    pub _pad0: f32,
    pub max: [f32; 3],
    pub _pad1: f32,
}

/// A template draw call that the GPU culling compute uses to emit indirect commands.
///
/// Describes one batched draw — all instances in the batch share the same mesh geometry
/// (index range) and are stored consecutively in the instance buffer starting at
/// `first_instance`. Identical (mesh, material) pairs are automatically merged into
/// a single `GpuDrawCall` by this pass, enabling hardware instancing.
///
/// # WGSL equivalent
/// ```wgsl
/// struct GpuDrawCall {
///     index_count:    u32,
///     first_index:    u32,
///     vertex_offset:  i32,
///     first_instance: u32,  // first index into GpuInstance array for this batch
///     instance_count: u32,  // number of consecutive instances in the batch
/// }
/// ```
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuDrawCall {
    pub index_count: u32,
    pub first_index: u32,
    pub vertex_offset: i32,
    /// First index into the `GpuInstance` storage buffer for this instanced batch.
    pub first_instance: u32,
    /// Number of instances in the batch (≥ 1). Maximises GPU hardware instancing.
    pub instance_count: u32,
}

/// GPU-side indirect draw command (matches `wgpu::util::DrawIndexedIndirectArgs`).
///
/// The culling compute shader writes these. The render pass reads them via
/// `multi_draw_indexed_indirect`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DrawIndexedIndirectArgs {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
}

impl DrawIndexedIndirectArgs {
    /// Creates a culled (invisible) command — instance_count = 0.
    pub const fn culled(
        index_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    ) -> Self {
        Self {
            index_count,
            instance_count: 0,
            first_index,
            base_vertex,
            first_instance,
        }
    }
}
