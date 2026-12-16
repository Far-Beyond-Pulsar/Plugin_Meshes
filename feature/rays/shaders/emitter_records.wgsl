//!use frame_ray_stream
//!use frame_ray_surface
//!use frame_surface
//!use frame_hash
//!use frame_light_samples
//!use frame_light_records
//!use frame_light_bottom
//!use mesh_ray_rows
//!use mesh_vertex_decode
//!use mesh_ray_surface
// The emissive meshes' records (`helio_pass_mesh_rays::emitters`): what the
// meshes publish to the frame's light tree.
//
// - `emitter_rows`: each emitting section instance's row as the meshes' hit
//   program reads a hit (`RayInstance`, its transform the instance's), so a
//   point on it can be shaded exactly where a light sample lands.
// - `bake_rows` and `bake_power`: a shape's triangles' power, the
//   importance of its bottom-level tree: `BAKE_POINTS` stratified points a
//   triangle as hits of a private stream, shaded by the meshes' hit programs
//   (the material's emission at each point, at the footprint of its
//   stratum), then each triangle's record (object space): its box, its
//   outside's normal, its area times its points' mean emitted luminance.
// - `emitter_records`: each instance's record: its shape's bottom tree's
//   root taken to the frame by its transform (`light_bottom_in_frame`, the
//   power scaled by the transform's area scale), `LIGHT_RECORD_INSTANCE`,
//   compared with what the slot held (moved by an origin move) and listed
//   when it changed.

// `slots`: emitter slots. `sampler`: this sampler's number. `moved`: 1 on
// an origin move (`delta` its shift). `batch`: bake entries; `rows`: bake
// rows.
struct Params {
    slots: u32,
    sampler: u32,
    moved: u32,
    batch: u32,
    rows: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    delta: vec4<f32>,
}

// A shape's bottom tree in the sampler's buffers (`EmitterTree`): its first
// node and record slot, its triangles, and whether it is built.
struct EmitterTree {
    node_base: u32,
    record_base: u32,
    triangles: u32,
    built: u32,
}

const BAKE_POINTS: u32 = 16u;
const BAKE_SIDE: u32 = 4u;
// Words between two bottom trees' infos (`BOTTOM_INFO_STRIDE` / 4); the root
// is word 2.
const INFO_WORDS: u32 = 64u;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> emitters: array<RayEmitter>;
@group(0) @binding(2) var<storage, read> shapes: array<RayEmitterShape>;
@group(0) @binding(3) var<storage, read> trees: array<EmitterTree>;
@group(0) @binding(4) var<storage, read> bottom_infos: array<u32>;
@group(0) @binding(5) var<storage, read> light_bottom_nodes: array<LightTreeNode>;
@group(0) @binding(6) var<storage, read> light_bottom_leaves: array<u32>;
@group(0) @binding(7) var<storage, read_write> records: array<LightRecord>;
@group(0) @binding(8) var<storage, read_write> changes: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> resolve_rows: array<RayInstance>;
@group(0) @binding(10) var<storage, read_write> resolve_transforms: array<RayTransform>;
@group(0) @binding(11) var<storage, read> instances: array<RayInstance>;
@group(0) @binding(12) var<storage, read> vertices: array<u32>;
@group(0) @binding(13) var<storage, read> indices: array<u32>;
@group(0) @binding(14) var<storage, read> proxy_vertices: array<f32>;
@group(0) @binding(15) var<storage, read> proxy_indices: array<u32>;
@group(0) @binding(16) var<storage, read> skinned_vertices: array<u32>;
// Bake entries: shape slot, first triangle, triangles, first row.
@group(0) @binding(17) var<storage, read> bake_batch: array<vec4<u32>>;
@group(0) @binding(18) var<storage, read_write> bake_rays: array<SceneRay>;
@group(0) @binding(19) var<storage, read_write> bake_hits: array<SceneHit>;
@group(0) @binding(20) var<storage, read> bake_surfaces: array<SceneSurface>;
@group(0) @binding(21) var<storage, read_write> tri_records: array<LightRecord>;

// ── Rows ───────────────────────────────────────────────────────────────────

@compute @workgroup_size(64)
fn emitter_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = id.x;
    if e >= params.slots { return; }
    let emitter = emitters[e];
    var row: RayInstance;
    if (emitter.info & RAY_EMITTER_LIVE) != 0u && emitter.shape < arrayLength(&shapes) {
        let shape = shapes[emitter.shape];
        row.first_index = shape.first_index;
        row.base_vertex = shape.base_vertex;
        row.flags = shape.flags | (((emitter.info >> RAY_EMITTER_SPACE_SHIFT) & 0xffu) << RAY_INSTANCE_SPACE_SHIFT);
        row.material = shape.material;
        row.program = shape.program;
    }
    row.instance = e;
    row.emitter = e + 1u;
    resolve_rows[e] = row;
    resolve_transforms[e] = emitter.transform;
}

// ── The bake ───────────────────────────────────────────────────────────────

// The bake entry holding bake row `r` (entries are few: a linear search).
fn bake_entry(r: u32) -> u32 {
    var k = 0u;
    for (var i = 1u; i < params.batch; i++) {
        if bake_batch[i].w <= r { k = i; }
    }
    return k;
}

// Triangle `t` of shape row `s` in object space.
fn shape_triangle(s: RayInstance, t: u32) -> RayTriangle {
    return ray_triangle(s, t);
}

// The triangle's outside (its face's normal on the side its vertex normals
// say is outside), unit, and its area.
fn triangle_face(tri: RayTriangle) -> vec4<f32> {
    let c = cross(tri.corners[1] - tri.corners[0], tri.corners[2] - tri.corners[0]);
    let len = length(c);
    if !(len > 0.0) { return vec4<f32>(0.0, 0.0, 1.0, 0.0); }
    var n = c / len;
    let outside = mesh_ray_outside(tri, vec3<f32>(1.0 / 3.0));
    if dot(outside, outside) > 1e-12 && dot(n, outside) < 0.0 { n = -n; }
    return vec4<f32>(n, 0.5 * len);
}

// Stratum `k`'s point of a triangle as barycentrics (uniform by area: the
// unit square's cell centre warped onto the triangle).
fn stratum(k: u32) -> vec3<f32> {
    let u = (vec2<f32>(f32(k % BAKE_SIDE), f32(k / BAKE_SIDE)) + 0.5) / f32(BAKE_SIDE);
    let s = sqrt(u.x);
    return vec3<f32>(1.0 - s, s * (1.0 - u.y), s * u.y);
}

@compute @workgroup_size(64)
fn bake_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    let r = id.x;
    if r >= params.rows { return; }
    let entry = bake_batch[bake_entry(r)];
    let local = r - entry.w;
    let t = entry.y + local / BAKE_POINTS;
    let k = local % BAKE_POINTS;
    let s = instances[entry.x];
    let tri = shape_triangle(s, t);
    let face = triangle_face(tri);
    let b = stratum(k);
    let at = tri.corners[0] * b.x + tri.corners[1] * b.y + tri.corners[2] * b.z;
    // As wide as the stratum: its texels at that footprint.
    let width = sqrt(face.w / f32(BAKE_POINTS));
    let n = face.xyz;
    bake_rays[r] = SceneRay(at + n, 2.0, -n, scene_ray_cone(width, 0.0, RAY_MASK_ALL));
    bake_hits[r] = scene_nearest(1u, 1.0, false, entry.x, t, pack2x16unorm(b.yz));
}

@compute @workgroup_size(64)
fn bake_power(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let triangles = params.rows / BAKE_POINTS;
    if i >= triangles { return; }
    let r0 = i * BAKE_POINTS;
    let entry = bake_batch[bake_entry(r0)];
    let t = entry.y + (r0 - entry.w) / BAKE_POINTS;
    let s = instances[entry.x];
    let tri = shape_triangle(s, t);
    let face = triangle_face(tri);
    var lum = 0.0;
    for (var k = 0u; k < BAKE_POINTS; k++) {
        lum += light_luminance(scene_surface_unpack(bake_surfaces[r0 + k]).emissive);
    }
    let power = face.w * lum / f32(BAKE_POINTS);
    let lo = min(tri.corners[0], min(tri.corners[1], tri.corners[2]));
    let hi = max(tri.corners[0], max(tri.corners[1], tri.corners[2]));
    let two_sided = (s.flags & RAY_INSTANCE_TWO_SIDED) != 0u;
    let flags = select(0u, LIGHT_RECORD_TWO_SIDED, two_sided);
    let base = trees[entry.x].record_base;
    tri_records[base + t] = LightRecord(lo, select(0.0, power, power > 0.0), hi, LIGHT_RECORD_FAR, scene_pack_unit(face.xyz), light_record_cones(1.0, 0.0), t, light_record_info(flags, 0u));
}

// ── The instances' records ─────────────────────────────────────────────────

// Whether two positions are one, up to the rounding an origin move gives.
fn same_place(a: vec3<f32>, b: vec3<f32>) -> bool {
    if params.moved == 0u { return all(a == b); }
    let scale = max(max(abs(a), abs(b)), vec3<f32>(1.0));
    return all(abs(a - b) <= 2e-6 * scale);
}

fn record_of(e: u32) -> LightRecord {
    let none = LightRecord(vec3<f32>(0.0), 0.0, vec3<f32>(0.0), LIGHT_RECORD_FAR, 0u, light_record_cones(-1.0, 0.0), light_id(params.sampler, e), light_record_info(LIGHT_RECORD_INSTANCE, 0u));
    let emitter = emitters[e];
    if (emitter.info & RAY_EMITTER_LIVE) == 0u || emitter.shape >= arrayLength(&trees) { return none; }
    let tree = trees[emitter.shape];
    if tree.built == 0u { return none; }
    let root = bottom_infos[emitter.shape * INFO_WORDS + 2u];
    if root == LIGHT_TREE_NONE { return none; }
    let x = LightBottomTransform(emitter.transform.rows);
    let n = light_bottom_in_frame(light_bottom_nodes[tree.node_base + root], x);
    let power = n.power * light_bottom_area_scale(x);
    if !(power > 0.0) { return none; }
    var flags = LIGHT_RECORD_INSTANCE;
    if (emitter.info & RAY_EMITTER_TWO_SIDED) != 0u { flags |= LIGHT_RECORD_TWO_SIDED; }
    let slot = (emitter.info >> RAY_EMITTER_SPACE_SHIFT) & 0xffu;
    return LightRecord(n.lo, power, n.hi, LIGHT_RECORD_FAR, n.axis, n.cones, light_id(params.sampler, e), light_record_info(flags, slot));
}

@compute @workgroup_size(64)
fn emitter_records(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = id.x;
    if e >= params.slots { return; }
    let fresh = record_of(e);
    var held = records[e];
    if params.moved != 0u {
        held.lo += params.delta.xyz;
        held.hi += params.delta.xyz;
    }
    records[e] = fresh;
    let same = same_place(held.lo, fresh.lo) && same_place(held.hi, fresh.hi) && held.power == fresh.power
        && held.range == fresh.range && held.axis == fresh.axis && held.cones == fresh.cones
        && held.light == fresh.light && held.info == fresh.info;
    if same { return; }
    if (held.power > 0.0) != (fresh.power > 0.0) {
        atomicStore(&changes[1], 1u);
    }
    let at = atomicAdd(&changes[0], 1u);
    atomicStore(&changes[4u + at], e);
}
