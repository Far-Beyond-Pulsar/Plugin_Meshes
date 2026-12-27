// The mesh instance sets' rows in WGSL (helio-mesh-api
// `MESH_INSTANCE_SETS_SNIPPET`, `//!use mesh_instance_sets`): mirrors
// `instance_set_rows.rs`. Their records are `instance_record.wgsl`'s.

struct MeshSetCell {
    lo: vec3<f32>,
    first: u32,
    hi: vec3<f32>,
    count: u32,
    reach: vec3<f32>,
    owner: u32,
}

struct MeshSetRow {
    // The matrices by rows.
    object: array<vec4<f32>, 3>,
    prev_object: array<vec4<f32>, 3>,
    mesh_min: vec3<f32>,
    flags: u32,
    mesh_max: vec3<f32>,
    asset_slot: u32,
    section_first: u32,
    section_count: u32,
    fade_start: f32,
    draw_distance: f32,
    draw_first: u32,
    triangles: u32,
    group: u32,
    proxy_texels: f32,
}

struct MeshSetDraw {
    draw: u32,
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
}

const MESH_SET_VIRTUAL_GEOMETRY: u32 = 1u;
const MESH_SET_ENABLED: u32 = 2u;
const MESH_SET_CASTS_SHADOW: u32 = 4u;
const MESH_SET_MOVING: u32 = 8u;
const MESH_SET_REVERSED_FACES: u32 = 16u;
const MESH_SET_NO_DECALS: u32 = 32u;
const MESH_SET_MAX_SECTIONS: u32 = 256u;

// A set's object matrix (its rows), with the frame's origin taken off.
fn mesh_set_object(rows: array<vec4<f32>, 3>, origin: vec3<f32>) -> mat4x4<f32> {
    return mat4x4<f32>(
        vec4<f32>(rows[0].x, rows[1].x, rows[2].x, 0.0),
        vec4<f32>(rows[0].y, rows[1].y, rows[2].y, 0.0),
        vec4<f32>(rows[0].z, rows[1].z, rows[2].z, 0.0),
        vec4<f32>(rows[0].w - origin.x, rows[1].w - origin.y, rows[2].w - origin.z, 1.0));
}

// A box: its middle and half its size.
struct MeshSetBox {
    middle: vec3<f32>,
    half_size: vec3<f32>,
}

// The axis-aligned box of `b` under `m`.
fn mesh_set_box_under(m: mat4x4<f32>, b: MeshSetBox) -> MeshSetBox {
    return MeshSetBox(
        (m * vec4<f32>(b.middle, 1.0)).xyz,
        abs(m[0].xyz) * b.half_size.x + abs(m[1].xyz) * b.half_size.y + abs(m[2].xyz) * b.half_size.z);
}

fn mesh_set_mesh_box(s: MeshSetRow) -> MeshSetBox {
    return MeshSetBox((s.mesh_min + s.mesh_max) * 0.5, (s.mesh_max - s.mesh_min) * 0.5);
}

// The box every instance of a cell lies in, in the set's space.
fn mesh_set_cell_box(cell: MeshSetCell, s: MeshSetRow) -> MeshSetBox {
    let farthest = length(max(abs(s.mesh_min), abs(s.mesh_max)));
    return MeshSetBox((cell.lo + cell.hi) * 0.5, (cell.hi - cell.lo) * 0.5 + cell.reach * farthest);
}

// How far `p` is from the box.
fn mesh_set_box_distance(b: MeshSetBox, p: vec3<f32>) -> f32 {
    return length(max(abs(p - b.middle) - b.half_size, vec3<f32>(0.0)));
}

// The normal matrix of `m`: the inverse transpose of its axes, to a positive
// scale. The cross products alone point inwards for a mirror.
fn mesh_set_normal_matrix(m: mat4x4<f32>) -> mat3x3<f32> {
    let n = mat3x3<f32>(cross(m[1].xyz, m[2].xyz), cross(m[2].xyz, m[0].xyz), cross(m[0].xyz, m[1].xyz));
    let most = max(dot(n[0], n[0]), max(dot(n[1], n[1]), dot(n[2], n[2])));
    let turn = select(1.0, -1.0, dot(n[0], m[0].xyz) < 0.0) / sqrt(max(most, 1e-30));
    return mat3x3<f32>(n[0] * turn, n[1] * turn, n[2] * turn);
}

// A bound on how much `m` lengthens a vector.
fn mesh_set_stretch(m: mat4x4<f32>) -> f32 {
    let x = dot(m[0].xyz, m[0].xyz);
    let y = dot(m[1].xyz, m[1].xyz);
    let z = dot(m[2].xyz, m[2].xyz);
    let square = vec3<f32>(abs(dot(m[0].xyz, m[1].xyz)), abs(dot(m[1].xyz, m[2].xyz)), abs(dot(m[2].xyz, m[0].xyz)));
    // The largest row sum of the axes' products bounds their largest eigenvalue.
    return sqrt(max(x + square.x + square.z, max(y + square.x + square.y, z + square.y + square.z)));
}
