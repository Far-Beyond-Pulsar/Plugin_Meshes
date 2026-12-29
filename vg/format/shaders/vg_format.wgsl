// Virtual geometry shared declarations. Mirrors `helio-vg-format/src/lib.rs`;
// a size or field-order change must be made in both (tests enforce sizes).

const VG_CLUSTER_MAX_TRIS: u32 = 128u;
const VG_CLUSTER_MAX_VERTS: u32 = 128u;
const VG_VIS_TRI_BITS: u32 = 7u;
const VG_VIS_TRI_MASK: u32 = 127u;
const VG_VIS_CLUSTER_BITS: u32 = 25u;
const VG_NODE_LEAF_BIT: u32 = 0x80000000u;
const VG_NODE_INVALID: u32 = 0xffffffffu;

const VG_INST_ENABLED: u32 = 1u;
const VG_INST_SHADOW_CASTER: u32 = 2u;
const VG_INST_FORCE_ROOT_ONLY: u32 = 4u;
const VG_INST_LOD_SUPPRESS: u32 = 8u;
const VG_INST_CONE_CULL: u32 = 16u;
// A baked impostor of the mesh is ready: a view it takes the instance over in
// draws no clusters of it (`mesh_impostor_takes`).
const VG_INST_IMPOSTOR: u32 = 32u;
// A composed instance: its clusters carry their part index
// (`helio_vg_format::INST_COMPOSED`).
const VG_INST_COMPOSED: u32 = 64u;
// `INST_SWAYS`: the instance's matrix is leaned in the wind and changes every
// frame, so its name must not come from where it stands (the cull's
// `inst_identity`).
const VG_INST_SWAYS: u32 = 1024u;
// `INST_REVERSED_FACES`.
const VG_INST_REVERSED_FACES: u32 = 2048u;
// `INST_SKINNED`: joints move the instance's vertices (`vg_skin.wgsl`).
const VG_INST_SKINNED: u32 = 4096u;
// Which of a cull's views the instance is for (`vg_inst_view`): 0 but in the seeds of a cull of
// several (the faces of a shadow atlas).
const VG_INST_VIEW_SHIFT: u32 = 13u;
const VG_INST_VIEWS: u32 = 8u;
// An owner published the instance: `object_row` indexes `vg_published_objects`
// (`helio_vg_format::INST_PUBLISHED`).
const VG_INST_PUBLISHED: u32 = 128u;
// `GpuCluster::PART_SHIFT`: the first part row in a cluster's `flags`.
const VG_CLUSTER_PART_SHIFT: u32 = 8u;
// `GpuCluster::FLAG_PARTS`: the cluster holds several parts, one byte a vertex
// naming each vertex's (`vgd_vertex_part`).
const VG_CLUSTER_FLAG_PARTS: u32 = 4u;
// `GpuCluster::FLAG_SKINNED`: a skin block follows the attribute records.
const VG_CLUSTER_FLAG_SKINNED: u32 = 8u;
// `GpuCluster::FLAG_CELLS`: the vertices are volume cells (`vg_cells.wgsl`), and the steps a
// doubling of their size and of their uv density has in `flags`.
const VG_CLUSTER_FLAG_CELLS: u32 = 16u;
const VG_CELL_SIZE_STEPS: f32 = 2048.0;
const VG_CELL_DENSITY_STEPS: f32 = 4.0;
// The steps of a cell's size in the length and the width of what is in it (`vg_cell_surface`).
const VG_CELL_SHAPE_STEPS: vec2<f32> = vec2<f32>(10.0, 7.0);
const VG_INST_TIER_SHIFT: u32 = 8u;
const VG_INST_TIER_MASK: u32 = 3u;
const VG_INST_SECTION_SHIFT: u32 = 16u;
const VG_INST_SECTION_MASK: u32 = 0x7fffu;

struct VgCluster {
    sphere: vec4<f32>,
    parent_sphere: vec4<f32>,
    cone: u32,
    self_error: f32,
    parent_error: f32,
    counts_material: u32,
    vertex_offset: u32,
    index_offset: u32,
    group_id: u32,
    flags: u32,
}

// `GpuClusterBounds` (28 bytes): what the cluster occupies. The bounds of a
// page's clusters are a stream right after its records
// (`PageHeader::bounds_offset`): `vg_load_cluster_bounds`,
// `vgd_load_cluster_bounds`. `VgCluster::sphere` is where the error is projected.
struct VgClusterBounds {
    center: vec3<f32>,
    // The longest triangle edge.
    max_edge: f32,
    half: vec3<f32>,
}
const VG_CLUSTER_WORDS: u32 = 16u;
const VG_CLUSTER_BOUNDS_WORDS: u32 = 7u;

struct VgHierarchyNode {
    spheres: array<vec4<f32>, 4>,
    max_parent_error: vec4<f32>,
    children: vec4<u32>,
    // `GpuNodeBox` of each child: centre, then half size.
    boxes: array<array<f32, 6>, 4>,
}

struct VgGroupRef {
    page_id: u32,
    first_cluster_count: u32,
    // The least error of its clusters; 0: they are tested one by one.
    min_self_error: f32,
    // Two pages of the asset a word (`VG_NO_FINER_PAGE` past the last): what
    // its clusters were simplified from.
    finer_pages: array<u32, VG_FINER_PAGE_WORDS>,
}

const VG_FINER_PAGE_WORDS: u32 = 4u;
const VG_NO_FINER_PAGE: u32 = 0xffffu;

struct VgAssetHeader {
    root_node: u32,
    node_count: u32,
    group_count: u32,
    page_count: u32,
    cluster_count: u32,
    root_page_count: u32,
    triangle_count: u32,
    flags: u32,
    // Object-space bounding sphere (xyz centre, w radius).
    bounds: vec4<f32>,
}

struct VgInstance {
    asset_slot: u32,
    flags: u32,
    lod_error_scale: f32,
    object_row: u32,
}

struct VgAssetQuant {
    origin: vec3<f32>,
    step: f32,
}

struct VgVisibleCluster {
    instance: u32,
    cluster_slot: u32,
}

// Whether an instance's object rows are composed rows (`object_row_wgsl`).
fn vg_inst_composed(inst: VgInstance) -> bool { return (inst.flags & VG_INST_COMPOSED) != 0u; }
fn vg_inst_view(flags: u32) -> u32 { return (flags >> VG_INST_VIEW_SHIFT) & (VG_INST_VIEWS - 1u); }
fn vg_inst_published(inst: VgInstance) -> bool { return (inst.flags & VG_INST_PUBLISHED) != 0u; }
// The asset-local part row a cluster's parts start at (`GpuCluster::part_index`).
fn vg_cluster_part(c: VgCluster) -> u32 { return c.flags >> VG_CLUSTER_PART_SHIFT; }
// About how many triangles the asset is drawn with for every pixel it covers, at an
// error of one pixel (`helio_vg_format::crowding`).
fn vg_asset_crowding(h: VgAssetHeader) -> f32 { return bitcast<f32>(h.triangle_count); }

const VG_PAGE_CLUSTER_SHIFT: u32 = 11u;
const VG_PAGE_CLUSTER_MASK: u32 = 2047u;

fn vg_vis_pack(cluster: u32, tri: u32) -> u32 {
    return (cluster << VG_VIS_TRI_BITS) | (tri & VG_VIS_TRI_MASK);
}
fn vg_vis_cluster(id: u32) -> u32 { return id >> VG_VIS_TRI_BITS; }
fn vg_vis_tri(id: u32) -> u32 { return id & VG_VIS_TRI_MASK; }
// `raster_key` (Rust) as two words: the 64-bit key `depth_bits << 32 | id`
// stored little-endian, so `.x` is the id and `.y` the depth bits (a zero
// depth word is "empty"). The software raster's per-pixel key buffer uses it.
fn vg_raster_key(depth: f32, id: u32) -> vec2<u32> { return vec2<u32>(id, bitcast<u32>(depth)); }
fn vg_raster_key_depth(key: vec2<u32>) -> f32 { return bitcast<f32>(key.y); }
fn vg_raster_key_id(key: vec2<u32>) -> u32 { return key.x; }

// `run::INSTANCE_COUNT_WORD`: the word of a run's instance count buffer
// (`VgPublished::count`) holding the instance rows its producer wrote this
// frame. A reader clamps it to the instance buffer's length.
const VG_INSTANCE_COUNT_WORD: u32 = 0u;

// `GpuVgInstanceContext` (80 bytes): what every job and stage below an instance
// needs of it, resolved once (the run's cull writes one row an instance it
// walks, under `VgRun::instance_context`, indexed like the instances), so no
// later stage reads the instance's object row again. Read it through the
// accessor of `helio_vg_format::instance_context_wgsl`, which builds the same
// row from the object row while no cull has written one.
struct VgInstanceContext {
    // Rows of the instance's 3x4 affine model matrix (`vg_context_matrix`).
    model: array<vec4<f32>, 3>,
    // The largest scale of the model's axes.
    scale: f32,
    // The instance's `lod_error_scale`, floored above zero.
    err_scale: f32,
    // The pixel error the instance's cut is taken under, as its cull resolved
    // it; 0 in a row no cull wrote (only the cull reads it).
    tau: f32,
    // The instance's `VG_INST_*` flags as its cull resolved them, always with
    // `VG_INST_ENABLED` in a written row (`vg_context_written`).
    flags: u32,
    asset_slot: u32,
    // The instance's first object row (`VgInstance::object_row`).
    object_row: u32,
    // A composed instance's first part row and thinning rank offset (the two
    // words of its object row, `VgComposedRef(parts_base, rank_base)`). A
    // skinned instance's pose row in the first (`vg_context_pose_row`). 0 for
    // any other.
    parts_base: u32,
    rank_base: u32,
}

// Whether a cull wrote the row this frame's instance reads (a stand-in row and
// a row never written are all zero).
fn vg_context_written(c: VgInstanceContext) -> bool { return (c.flags & VG_INST_ENABLED) != 0u; }

// The context's model matrix (columns).
fn vg_context_matrix(c: VgInstanceContext) -> mat4x4<f32> {
    let r = c.model;
    return mat4x4<f32>(
        vec4<f32>(r[0].x, r[1].x, r[2].x, 0.0),
        vec4<f32>(r[0].y, r[1].y, r[2].y, 0.0),
        vec4<f32>(r[0].z, r[1].z, r[2].z, 0.0),
        vec4<f32>(r[0].w, r[1].w, r[2].w, 1.0),
    );
}

// The row of the pose table a skinned instance's context names (`vg_pose_of`).
fn vg_context_pose_row(c: VgInstanceContext) -> u32 { return c.parts_base; }

// Columns this far from orthogonal (the largest of their dot products over the
// longest column's squared length) make the model a shear.
const VG_SKEW_TOLERANCE: f32 = 0.001;

// A bound of the most the model stretches a length, sheared or not
// (Gershgorin's, of m^T m): the longest column when they are orthogonal.
fn vg_stretch_bound(m: mat4x4<f32>) -> f32 {
    let xy = abs(dot(m[0].xyz, m[1].xyz));
    let yz = abs(dot(m[1].xyz, m[2].xyz));
    let zx = abs(dot(m[2].xyz, m[0].xyz));
    let rows = vec3<f32>(dot(m[0].xyz, m[0].xyz) + xy + zx, dot(m[1].xyz, m[1].xyz) + xy + yz, dot(m[2].xyz, m[2].xyz) + yz + zx);
    return sqrt(max(rows.x, max(rows.y, rows.z)));
}

// What the culls scale an instance's spheres by: its longest column where the
// columns are orthogonal (to the tolerance), the bound above for a sheared model
// (a plant leaning in the wind), so that spheres stay bounds.
fn vg_model_stretch(m: mat4x4<f32>) -> f32 {
    let longest = max(length(m[0].xyz), max(length(m[1].xyz), length(m[2].xyz)));
    let xy = abs(dot(m[0].xyz, m[1].xyz));
    let yz = abs(dot(m[1].xyz, m[2].xyz));
    let zx = abs(dot(m[2].xyz, m[0].xyz));
    if !(max(xy, max(yz, zx)) > VG_SKEW_TOLERANCE * longest * longest) {
        return longest;
    }
    return vg_stretch_bound(m);
}

// The context of `inst` placed by the affine `m`, with the words of its object
// row that a composed instance uses (`parts_base`, `rank_base`) and a skinned
// one does (`pose_row`, the mesh instance it is of): what a cull writes before it sets
// `tau` and resolves the flags, and what a reader builds while none is written.
fn vg_context_of(inst: VgInstance, m: mat4x4<f32>, parts_base: u32, rank_base: u32, pose_row: u32) -> VgInstanceContext {
    var c: VgInstanceContext;
    c.model = array<vec4<f32>, 3>(
        vec4<f32>(m[0].x, m[1].x, m[2].x, m[3].x),
        vec4<f32>(m[0].y, m[1].y, m[2].y, m[3].y),
        vec4<f32>(m[0].z, m[1].z, m[2].z, m[3].z),
    );
    c.scale = vg_model_stretch(m);
    c.err_scale = max(inst.lod_error_scale, 1.0e-4);
    c.tau = 0.0;
    c.flags = inst.flags;
    c.asset_slot = inst.asset_slot;
    c.object_row = inst.object_row;
    c.parts_base = select(select(0u, pose_row, (inst.flags & VG_INST_SKINNED) != 0u), parts_base, vg_inst_composed(inst));
    c.rank_base = select(0u, rank_base, vg_inst_composed(inst));
    return c;
}
