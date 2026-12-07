//!use helio_prelude
//!use light_list
//!use mesh_draw_rows
//!use mesh_representation_rows
//!use mesh_traced_shadows
// Builds the grid of the traced sun shadows (`traced_core.wgsl`) on the GPU,
// from the static casters: picks the sun, and when it, the window round the
// eye or the casters changed, lists in every cell of the plane across the sun
// the instances `mesh_traced_caster` names whose box covers it. Comes after
// `impostor_views.wgsl` and `impostor_proxy.wgsl`.

const GRID_SIDE: u32 = 512u;
const GRID_CELL: f32 = 8.0;
// The window moves by this many cells at a time.
const GRID_SNAP: f32 = 64.0;
const GRID_CELLS: u32 = GRID_SIDE * GRID_SIDE;
// Most cells along a side one caster may cover (a box past
// `MESH_TRACED_MAX_RADIUS` is not traced).
const GRID_SPAN: u32 = 32u;

const COUNT_BEST: u32 = 0u;
const COUNT_ROW: u32 = 1u;
const COUNT_TREES: u32 = 2u;
const COUNT_REFS: u32 = 3u;
const COUNT_DROPPED: u32 = 4u;
const COUNT_NOT_READY: u32 = 5u;
const COUNT_NOT_TRACED: u32 = 6u;
const COUNT_BUILDS: u32 = 7u;
const COUNT_CELLS: u32 = 8u;
const COUNT_LONGEST: u32 = 9u;

struct GridParams {
    // Moves when the casters or their proxies change; y proxy slots; z the
    // static casters the lists hold; w forces a build.
    revision: vec4<u32>,
    // The frame's statistics: trees, references, dropped references, rows
    // waiting for an atlas, casters left to the shadow maps, cells used, the
    // longest list, builds.
    stats: array<vec4<u32>, 2>,
    // x: the first cascade the traced casters leave (`MeshTracedSun::cascades`).
    cascades: vec4<u32>,
}

struct TracedFrame {
    toward: vec4<f32>,
    cascades: vec4<u32>,
    u: vec4<f32>,
    v: vec4<f32>,
    window: vec4<f32>,
    key: vec4<u32>,
}

struct GridCell {
    offset: u32,
    count: atomic<u32>,
}

struct TracedTree {
    center: vec3<f32>,
    radius: f32,
    instance: u32,
    slot: u32,
    lo: u32,
    hi: u32,
}

@group(0) @binding(0) var<uniform> params: GridParams;
@group(0) @binding(1) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(2) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(3) var<storage, read> casters: array<DrawIndexedIndirect>;
@group(0) @binding(4) var<storage, read> batch_counts: array<u32>;
@group(0) @binding(5) var<storage, read> instances: array<GpuInstanceData>;
@group(0) @binding(6) var<storage, read> coordinate_spaces: array<mat4x4<f32>>;
@group(0) @binding(7) var<storage, read> representation: array<u32>;
@group(0) @binding(8) var<storage, read> traced_descs: array<ImpostorDesc>;
@group(0) @binding(9) var<storage, read_write> traced_frame: TracedFrame;
@group(0) @binding(10) var<storage, read_write> counts: array<atomic<u32>, 16>;
@group(0) @binding(11) var<storage, read_write> cells: array<GridCell>;
@group(0) @binding(12) var<storage, read_write> trees: array<TracedTree>;
@group(0) @binding(13) var<storage, read_write> refs: array<u32>;
// Three dispatches: over the cells, over the casters, over the cells.
@group(0) @binding(14) var<storage, read_write> dispatches: array<u32, 9>;
@group(0) @binding(15) var<storage, read_write> stats: array<atomic<u32>>;

var<private> impostor: ImpostorDesc;

fn sun_candidate(row: u32) -> bool {
    if row >= arrayLength(&lights) { return false; }
    let light = lights[row];
    return light.light_type == LIGHT_DIRECTIONAL && light.shadow_index != LIGHT_NO_SHADOW
        && light.color_intensity.w > 0.0 && light_space(light) == 0u;
}

fn brightness(row: u32) -> u32 {
    let c = lights[row].color_intensity;
    return bitcast<u32>(max(c.w * max(c.x, max(c.y, c.z)), 1e-20));
}

@compute @workgroup_size(1)
fn begin() {
    atomicStore(&counts[COUNT_BEST], 0u);
    atomicStore(&counts[COUNT_ROW], 0xffffffffu);
}

@compute @workgroup_size(64)
fn pick_brightest(@builtin(global_invocation_id) id: vec3<u32>) {
    if sun_candidate(id.x) { atomicMax(&counts[COUNT_BEST], brightness(id.x)); }
}

@compute @workgroup_size(64)
fn pick_row(@builtin(global_invocation_id) id: vec3<u32>) {
    if sun_candidate(id.x) && brightness(id.x) == atomicLoad(&counts[COUNT_BEST]) {
        atomicMin(&counts[COUNT_ROW], id.x);
    }
}

fn mix_key(h: u32, v: u32) -> u32 {
    var x = (h ^ v) * 0x7feb352du;
    x ^= x >> 15u;
    return x;
}

// Last build's totals into the frame's statistics, then this frame's window
// and whether the grid is built again.
@compute @workgroup_size(1)
fn decide() {
    let counted = array<u32, 8>(COUNT_TREES, COUNT_REFS, COUNT_DROPPED, COUNT_NOT_READY, COUNT_NOT_TRACED, COUNT_CELLS, COUNT_LONGEST, COUNT_BUILDS);
    for (var i = 0u; i < 8u; i++) {
        atomicAdd(&stats[params.stats[i / 4u][i % 4u]], atomicLoad(&counts[counted[i]]));
    }
    for (var i = 0u; i < 9u; i++) { dispatches[i] = 0u; }
    let row = atomicLoad(&counts[COUNT_ROW]);
    let live = min(batch_counts[1], params.revision.z);
    if row >= arrayLength(&lights) || params.revision.y == 0u {
        traced_frame.toward = vec4<f32>(0.0);
        traced_frame.cascades = vec4<u32>(0u);
        traced_frame.key = vec4<u32>(0u);
        return;
    }
    traced_frame.cascades = params.cascades;
    let toward = -normalize(lights[row].direction_outer.xyz);
    let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(toward.y) < 0.99);
    let u = normalize(cross(helper, toward));
    let v = cross(toward, u);
    let eye = cameras[0].position_near.xyz;
    let step = GRID_SNAP * GRID_CELL;
    let centre = round(vec2<f32>(dot(eye, u), dot(eye, v)) / step) * step;
    let lower = centre - vec2<f32>(0.5 * f32(GRID_SIDE) * GRID_CELL);
    let bits = bitcast<vec3<u32>>(toward);
    let window = bitcast<vec2<u32>>(lower);
    let key = vec4<u32>(
        mix_key(mix_key(bits.x, bits.y), bits.z),
        mix_key(window.x, window.y),
        mix_key(mix_key(params.revision.x, params.revision.y), live),
        1u,
    );
    if all(key == traced_frame.key) && params.revision.w == 0u {
        return;
    }
    traced_frame.toward = vec4<f32>(toward, 1.0);
    traced_frame.u = vec4<f32>(u, GRID_CELL);
    traced_frame.v = vec4<f32>(v, 0.0);
    traced_frame.window = vec4<f32>(lower, f32(GRID_SIDE), f32(arrayLength(&refs)));
    traced_frame.key = key;
    for (var i = COUNT_TREES; i < COUNT_BUILDS; i++) { atomicStore(&counts[i], 0u); }
    atomicStore(&counts[COUNT_CELLS], 0u);
    atomicStore(&counts[COUNT_LONGEST], 0u);
    atomicAdd(&counts[COUNT_BUILDS], 1u);
    let over_cells = GRID_CELLS / 64u;
    dispatches[0] = over_cells;
    dispatches[3] = (live + 63u) / 64u;
    dispatches[6] = over_cells;
    for (var i = 0u; i < 3u; i++) {
        dispatches[3u * i + 1u] = 1u;
        dispatches[3u * i + 2u] = 1u;
    }
}

@compute @workgroup_size(64)
fn clear(@builtin(global_invocation_id) id: vec3<u32>) {
    atomicStore(&cells[id.x].count, 0u);
}

// The cells a tree covers, or hi below lo outside the window.
fn cell_at(c: u32) -> vec2<u32> {
    return vec2<u32>(c & 0xffffu, c >> 16u);
}

@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= min(batch_counts[1], params.revision.z) { return; }
    let index = casters[id.x].first_instance;
    let inst = instances[index];
    if inst.object_row >= arrayLength(&representation) { return; }
    let bits = representation[inst.object_row];
    if (inst.flags & INSTANCE_FLAG_IMPOSTOR) != 0u && (inst.flags & INSTANCE_FLAG_IMPOSTOR_READY) == 0u {
        atomicAdd(&counts[COUNT_NOT_READY], 1u);
        return;
    }
    // One caster a mesh instance, from its first section's row.
    if (bits & REPRESENTATION_IMPOSTOR_FIRST) == 0u { return; }
    let slot = bits >> REPRESENTATION_SLOT_SHIFT;
    let space = coordinate_spaces[instance_coordinate_space(inst.flags)];
    let radius = inst.bounds.w * max(length(space[0].xyz), max(length(space[1].xyz), length(space[2].xyz)));
    var texels = 0u;
    if slot < min(params.revision.y, MESH_TRACED_SLOTS) { texels = traced_descs[slot].square; }
    if !mesh_traced_caster(inst.flags, bits, radius, texels) {
        atomicAdd(&counts[COUNT_NOT_TRACED], 1u);
        return;
    }
    impostor = traced_descs[slot];
    let world = impostor_world(inst);
    let pad = vec3<f32>(2.0 * impostor.radius / f32(impostor.square));
    let low = impostor.bounds_min - pad;
    let high = impostor.bounds_max + pad;
    let center = (world * vec4<f32>(0.5 * (low + high), 1.0)).xyz;
    var reach = 0.0;
    var lowest = vec2<f32>(1e30);
    var to = vec2<f32>(-1e30);
    for (var k = 0u; k < 8u; k++) {
        let pick = vec3<f32>(f32(k & 1u), f32((k >> 1u) & 1u), f32((k >> 2u) & 1u));
        let corner = (world * vec4<f32>(mix(low, high, pick), 1.0)).xyz;
        let at = vec2<f32>(dot(corner, traced_frame.u.xyz), dot(corner, traced_frame.v.xyz));
        lowest = min(lowest, at);
        to = max(to, at);
        reach = max(reach, distance(corner, center));
    }
    let lo = floor((lowest - traced_frame.window.xy) / GRID_CELL);
    let hi = floor((to - traced_frame.window.xy) / GRID_CELL);
    if any(hi < vec2<f32>(0.0)) || any(lo >= vec2<f32>(f32(GRID_SIDE))) { return; }
    let first = vec2<u32>(max(lo, vec2<f32>(0.0)));
    let last = min(vec2<u32>(min(hi, vec2<f32>(f32(GRID_SIDE - 1u)))), first + vec2<u32>(GRID_SPAN - 1u));
    let tree = atomicAdd(&counts[COUNT_TREES], 1u);
    if tree >= arrayLength(&trees) { return; }
    trees[tree] = TracedTree(center, reach * 1.0001 + 0.001, index, slot, first.x | (first.y << 16u), last.x | (last.y << 16u));
    for (var y = first.y; y <= last.y; y++) {
        for (var x = first.x; x <= last.x; x++) {
            atomicAdd(&cells[y * GRID_SIDE + x].count, 1u);
        }
    }
}

// Each cell's place in the list; its count starts again for the fill.
@compute @workgroup_size(64)
fn allot(@builtin(global_invocation_id) id: vec3<u32>) {
    let count = atomicExchange(&cells[id.x].count, 0u);
    if count == 0u { return; }
    cells[id.x].offset = atomicAdd(&counts[COUNT_REFS], count);
    atomicAdd(&counts[COUNT_CELLS], 1u);
    atomicMax(&counts[COUNT_LONGEST], count);
}

// Dispatched as `gather` was: thread i fills tree i.
@compute @workgroup_size(64)
fn fill(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= min(atomicLoad(&counts[COUNT_TREES]), arrayLength(&trees)) { return; }
    let tree = trees[id.x];
    let first = cell_at(tree.lo);
    let last = cell_at(tree.hi);
    for (var y = first.y; y <= last.y; y++) {
        for (var x = first.x; x <= last.x; x++) {
            let c = y * GRID_SIDE + x;
            let place = cells[c].offset + atomicAdd(&cells[c].count, 1u);
            if place < arrayLength(&refs) {
                refs[place] = id.x;
            } else {
                atomicAdd(&counts[COUNT_DROPPED], 1u);
            }
        }
    }
}
