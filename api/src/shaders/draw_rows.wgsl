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
// `helio_mesh_api::INSTANCE_FLAG_PORTAL_CLASSIC`.
const INSTANCE_FLAG_PORTAL_CLASSIC: u32 = 33554432u;
// `helio_mesh_api::INSTANCE_FLAG_CUT_AWAY`.
const INSTANCE_FLAG_CUT_AWAY: u32 = 2097152u;
const INSTANCE_FLAG_SET: u32 = 4194304u;
const INSTANCE_FLAG_REVERSED_FACES: u32 = 8388608u;
const INSTANCE_FLAG_NO_DECALS: u32 = 16777216u;
const INSTANCE_FLAG_SKINNED: u32 = 32u;
const INSTANCE_FLAG_VIRTUAL_GEOMETRY: u32 = 64u;
const INSTANCE_FLAG_IMPOSTOR_READY: u32 = 128u;
const INSTANCE_FLAG_IMPOSTOR: u32 = 65536u;
// `helio_mesh_api::INSTANCE_FLAG_NO_OCCLUSION`.
const INSTANCE_FLAG_NO_OCCLUSION: u32 = 524288u;
const INSTANCE_FLAG_TINT_SEED: u32 = 131072u;
const INSTANCE_FLAG_GROUND_CONFORM: u32 = 262144u;
const INSTANCE_FLAG_IMPOSTOR_ALONE: u32 = 1048576u;
// `helio_mesh_api::INSTANCE_COORDINATE_SPACE_SHIFT`.
const INSTANCE_COORDINATE_SPACE_SHIFT: u32 = 8u;

// The previous transform of a row. A `INSTANCE_FLAG_GROUND_CONFORM` row's field holds the ground, so its
// previous transform is its transform, sheared by how much a lean about the root changed since last frame
// (`prev_model[2].yz`, metres a metre of height; zero for a still row, which gives the transform bit for bit).
fn instance_prev_model(inst: GpuInstanceData) -> mat4x4<f32> {
    if (inst.flags & INSTANCE_FLAG_GROUND_CONFORM) != 0u {
        let change = inst.prev_model[2].yz;
        let m = inst.transform;
        if all(change == vec2<f32>(0.0)) {
            return m;
        }
        return mat4x4<f32>(
            m[0] + vec4<f32>(change.x * m[0].y, 0.0, change.y * m[0].y, 0.0),
            m[1] + vec4<f32>(change.x * m[1].y, 0.0, change.y * m[1].y, 0.0),
            m[2] + vec4<f32>(change.x * m[2].y, 0.0, change.y * m[2].y, 0.0),
            m[3],
        );
    }
    return inst.prev_model;
}

// How far a vertex at frame-space `p` of a ground-conforming row (`INSTANCE_FLAG_GROUND_CONFORM`) is lifted to
// follow the ground (metres, along +y; 0 for any other row): the ground's 3 x 3 heights about the root (in
// `prev_model`), bilinear across the bounding radius, fading out from the root to a metre (or the plant's height).
fn mesh_ground_conform(inst: GpuInstanceData, p: vec3<f32>) -> f32 {
    if (inst.flags & INSTANCE_FLAG_GROUND_CONFORM) == 0u {
        return 0.0;
    }
    let root = inst.transform[3].xyz;
    let reach = max(inst.bounds.w, 1e-3);
    let fall = clamp(2.0 * (inst.bounds.y - root.y), 0.05, 1.0);
    let g = clamp((p.xz - root.xz) / reach, vec2<f32>(-1.0), vec2<f32>(1.0)) + vec2<f32>(1.0);
    let c = min(vec2<u32>(g), vec2<u32>(1u));
    let f = g - vec2<f32>(c);
    let m = inst.prev_model;
    var h: array<f32, 9>;
    h[0] = m[0].x; h[1] = m[0].y; h[2] = m[0].z; h[3] = m[0].w; h[4] = m[1].x;
    h[5] = m[1].y; h[6] = m[1].z; h[7] = m[1].w; h[8] = m[2].x;
    let i = c.y * 3u + c.x;
    let top = mix(h[i], h[i + 1u], f.x);
    let bottom = mix(h[i + 3u], h[i + 4u], f.x);
    return mix(top, bottom, f.y) * clamp(1.0 - (p.y - root.y) / fall, 0.0, 1.0);
}

// The coordinate space an instance lives in (`helio_mesh_api::coordinate_space`):
// its row in the frame's `coordinate_spaces`, 0 the frame's own.
fn instance_coordinate_space(flags: u32) -> u32 {
    return (flags >> INSTANCE_COORDINATE_SPACE_SHIFT) & 0xFFu;
}

// The bounding sphere `sphere` of what is in the coordinate space `space` (its row of
// `coordinate_spaces`), in the frame: a space turns, moves and scales what it holds.
fn placed_sphere(space: mat4x4<f32>, sphere: vec4<f32>) -> vec4<f32> {
    let scale = max(length(space[0].xyz), max(length(space[1].xyz), length(space[2].xyz)));
    return vec4<f32>((space * vec4<f32>(sphere.xyz, 1.0)).xyz, sphere.w * scale);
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

// The bitangent's sign of a vertex with the packed `tangent`, in the world. A
// mirrored instance's bitangent lies on the other side of its normal and
// tangent, so that bumps stay bumps.
fn instance_bitangent_sign(inst: GpuInstanceData, tangent: u32) -> f32 {
    let sign = unpack4x8snorm(tangent).w;
    return select(sign, -sign, instance_mirrors(inst));
}

// A mesh instance's cut-away box (`helio_mesh_api::MeshCutAway`), in the
// mesh's own space; by the mesh instance's entity row (`mesh_id`).
struct MeshCutAway {
    center: vec3<f32>,
    pad0: u32,
    half_extent: vec3<f32>,
    pad1: u32,
}

// Whether the box cuts away the mesh-space point `p`. A zero box cuts nothing.
fn mesh_cut_away_hides(cut: MeshCutAway, p: vec3<f32>) -> bool {
    return all(abs(p - cut.center) < cut.half_extent);
}
