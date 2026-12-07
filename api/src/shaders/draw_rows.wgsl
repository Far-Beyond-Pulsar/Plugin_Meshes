// The meshes' batch rows in WGSL (helio-mesh-api `DRAW_ROWS_SNIPPET`,
// `//!use mesh_draw_rows`), for what reads the object batch on the GPU: an
// instance's row, a draw group, the indirect draw a group is issued as, and
// the instance flags.

// `helio_mesh_api::GpuInstanceData` (208 bytes).
struct GpuInstanceData {
    transform:      mat4x4<f32>,
    normal_mat_0:   vec4<f32>,
    normal_mat_1:   vec4<f32>,
    normal_mat_2:   vec4<f32>,
    // Bounding sphere: frame-space centre, radius.
    bounds:         vec4<f32>,
    prev_model:     mat4x4<f32>,
    mesh_id:        u32,
    material_id:    u32,
    // `INSTANCE_FLAG_*` bits and the coordinate space
    // (`instance_coordinate_space`).
    flags:          u32,
    // The object's `static_objects` row (`GpuInstanceData::object_row`).
    object_row: u32,
}

// `helio_mesh_api::GpuDrawCall`: a draw group, its instances contiguous.
struct GpuDrawCall {
    index_count:    u32,
    first_index:    u32,
    vertex_offset:  i32,
    first_instance: u32,
    instance_count: u32,
}

// `helio_mesh_api::DrawIndexedIndirectArgs`.
struct DrawIndexedIndirect {
    index_count:    u32,
    instance_count: u32,
    first_index:    u32,
    base_vertex:    i32,
    first_instance: u32,
}

// `helio_mesh_api::INSTANCE_FLAG_*`.
const INSTANCE_FLAG_CASTS_SHADOW: u32 = 1u;
const INSTANCE_FLAG_RECEIVES_SHADOW: u32 = 2u;
const INSTANCE_FLAG_ALWAYS_VISIBLE: u32 = 4u;
const INSTANCE_FLAG_MOVABLE: u32 = 8u;
const INSTANCE_FLAG_CLASSIC_SUPPRESSED: u32 = 16u;
const INSTANCE_FLAG_SKINNED: u32 = 32u;
const INSTANCE_FLAG_VIRTUAL_GEOMETRY: u32 = 64u;
const INSTANCE_FLAG_IMPOSTOR_READY: u32 = 128u;
const INSTANCE_FLAG_IMPOSTOR: u32 = 65536u;
// `helio_mesh_api::INSTANCE_COORDINATE_SPACE_SHIFT`.
const INSTANCE_COORDINATE_SPACE_SHIFT: u32 = 8u;

// The coordinate space an instance lives in (`helio_mesh_api::coordinate_space`):
// its row in the frame's `coordinate_spaces`, 0 the frame's own.
fn instance_coordinate_space(flags: u32) -> u32 {
    return (flags >> INSTANCE_COORDINATE_SPACE_SHIFT) & 0xFFu;
}

// Whether the instance's transform mirrors (a negative determinant): its
// triangles wind the other way, so `front_facing` is reversed for it. Batched
// draws get this from their segment's front face
// (`helio_mesh_api::RASTER_FLAG_REVERSED_WINDING`); a pass that draws every
// instance with one pipeline tests it itself.
fn instance_mirrors(inst: GpuInstanceData) -> bool {
    let t = inst.transform;
    return dot(cross(t[0].xyz, t[1].xyz), t[2].xyz) < 0.0;
}
