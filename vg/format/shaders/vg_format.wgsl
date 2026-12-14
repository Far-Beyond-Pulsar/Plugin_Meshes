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
// A composed instance: `object_row` indexes `vg_composed_objects`, and its
// clusters carry their part index (`helio_vg_format::INST_COMPOSED`).
const VG_INST_COMPOSED: u32 = 64u;
// `GpuCluster::PART_SHIFT`: the first part row in a cluster's `flags`.
const VG_CLUSTER_PART_SHIFT: u32 = 8u;
// `GpuCluster::FLAG_PARTS`: the cluster holds several parts, one byte a vertex
// naming each vertex's (`vgd_vertex_part`).
const VG_CLUSTER_FLAG_PARTS: u32 = 4u;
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

struct VgHierarchyNode {
    spheres: array<vec4<f32>, 4>,
    max_parent_error: vec4<f32>,
    children: vec4<u32>,
}

struct VgGroupRef {
    page_id: u32,
    first_cluster_count: u32,
}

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
// The asset-local part row a cluster's parts start at (`GpuCluster::part_index`).
fn vg_cluster_part(c: VgCluster) -> u32 { return c.flags >> VG_CLUSTER_PART_SHIFT; }

const VG_PAGE_CLUSTER_SHIFT: u32 = 11u;
const VG_PAGE_CLUSTER_MASK: u32 = 2047u;

fn vg_vis_pack(cluster: u32, tri: u32) -> u32 {
    return (cluster << VG_VIS_TRI_BITS) | (tri & VG_VIS_TRI_MASK);
}
fn vg_vis_cluster(id: u32) -> u32 { return id >> VG_VIS_TRI_BITS; }
fn vg_vis_tri(id: u32) -> u32 { return id & VG_VIS_TRI_MASK; }
// `raster_key` (Rust) as two words: the 64-bit key `depth_bits << 32 | id`
// stored little-endian, so `.x` is the id and `.y` the depth bits (a zero
// depth word is "empty"). Every per-pixel key buffer (software, dense) uses it.
fn vg_raster_key(depth: f32, id: u32) -> vec2<u32> { return vec2<u32>(id, bitcast<u32>(depth)); }
fn vg_raster_key_depth(key: vec2<u32>) -> f32 { return bitcast<f32>(key.y); }
fn vg_raster_key_id(key: vec2<u32>) -> u32 { return key.x; }
