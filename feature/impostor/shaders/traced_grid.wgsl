//!use helio_prelude
//!use mesh_draw_rows
//!use mesh_representation_rows
//!use mesh_traced_shadows
//!use light_list
// Builds the grid of the traced sun shadows (`traced_core.wgsl`) on the GPU,
// from the static casters: takes the primary sun, and when it, the window round the
// eye or the casters changed, lists in every cell of the plane across the sun
// the instances `mesh_traced_caster` names whose box covers it. Comes after
// `impostor_views.wgsl` and `impostor_proxy.wgsl`.

const GRID_SIDE: u32 = 512u;
// The window moves by this many cells at a time.
const GRID_SNAP: f32 = 64.0;
const GRID_CELLS: u32 = GRID_SIDE * GRID_SIDE;

const COUNT_TREES: u32 = MESH_TRACED_COUNT_TREES;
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
    // x: the first cascade the traced casters leave (`MeshTracedSun::cascades`); y: a cell's side in metres, f32 bits
    // (`impostors.traced_cell_metres`: the window is `GRID_SIDE` of them across).
    cascades: vec4<u32>,
}

struct GridCell {
    offset: u32,
    count: atomic<u32>,
}

@group(0) @binding(0) var<uniform> params: GridParams;
@group(0) @binding(1) var<storage, read> cameras: array<Camera, 2>;
// The lights' directional lights (`helio_light_api::DIRECTIONAL_LIGHTS`) as raw vec4s: the primary sun's
// toward (w 1; 0 without one), then its radiance (w: its row of the light list + 1). The lights pick the sun
// once; a reader never scans the list.
@group(0) @binding(2) var<storage, read> directional: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> casters: array<DrawIndexedIndirect>;
// The object batch's `SHADOW_CASTER_COUNTS`, written this frame: word 0 the
// static casters' count, word 5 which instance row each of them is in (the
// trees list rows, so the grid builds again when it moves), word 6 how often
// one of them has been moved (the trees hold where they stand).
@group(0) @binding(4) var<storage, read> caster_counts: array<u32>;
@group(0) @binding(5) var<storage, read> instances: array<GpuInstanceData>;
@group(0) @binding(6) var<storage, read> coordinate_spaces: array<mat4x4<f32>>;
@group(0) @binding(7) var<storage, read> representation: array<u32>;
@group(0) @binding(8) var<storage, read> traced_descs: array<ImpostorDesc>;
@group(0) @binding(9) var<storage, read_write> traced_frame: TracedFrame;
@group(0) @binding(10) var<storage, read_write> counts: array<atomic<u32>, 16>;
@group(0) @binding(11) var<storage, read_write> cells: array<GridCell>;
@group(0) @binding(12) var<storage, read_write> trees: array<TracedTree>;
@group(0) @binding(13) var<storage, read_write> refs: array<u32>;
// Four dispatches: over the cells (clear), over the instance casters (gather), over the cells (allot), over
// every caster the list can hold (fill: the sources' too, `helio_mesh_api::TracedCasterSource`).
@group(0) @binding(14) var<storage, read_write> dispatches: array<u32, MESH_TRACED_DISPATCH_WORDS>;
@group(0) @binding(15) var<storage, read_write> stats: array<atomic<u32>>;
// The light list (`helio_light_api::LIGHT_LIST`): whether the sun casts shadows.
@group(0) @binding(16) var<storage, read> lights: array<GpuLight>;

var<private> impostor: ImpostorDesc;

// Whether there is a primary sun that casts shadows.
fn sun_present() -> bool {
    if arrayLength(&directional) < 2u || directional[0].w <= 0.5 || dot(directional[0].xyz, directional[0].xyz) <= 0.0 {
        return false;
    }
    let row = bitcast<u32>(directional[1].w);
    return row != 0u && row <= arrayLength(&lights) && light_traces_shadows(lights[row - 1u]);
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
    for (var i = 0u; i < MESH_TRACED_DISPATCH_WORDS; i++) { dispatches[i] = 0u; }
    let live = min(caster_counts[0], params.revision.z);
    if !sun_present() || params.revision.y == 0u {
        traced_frame.toward = vec4<f32>(0.0);
        traced_frame.cascades = vec4<u32>(0u);
        traced_frame.key = vec4<u32>(0u);
        return;
    }
    traced_frame.cascades = vec4<u32>(params.cascades.x, bitcast<u32>(directional[1].w), 0u, 0u);
    let cell = bitcast<f32>(params.cascades.y);
    let toward = normalize(directional[0].xyz);
    let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(toward.y) < 0.99);
    let u = normalize(cross(helper, toward));
    let v = cross(toward, u);
    let eye = cameras[0].position_near.xyz;
    let step = GRID_SNAP * cell;
    let centre = round(vec2<f32>(dot(eye, u), dot(eye, v)) / step) * step;
    let lower = centre - vec2<f32>(0.5 * f32(GRID_SIDE) * cell);
    let bits = bitcast<vec3<u32>>(toward);
    let window = bitcast<vec2<u32>>(lower);
    let key = vec4<u32>(
        mix_key(mix_key(bits.x, bits.y), bits.z),
        mix_key(mix_key(window.x, window.y), params.cascades.y),
        mix_key(mix_key(mix_key(mix_key(params.revision.x, params.revision.y), live), caster_counts[5]), caster_counts[6]),
        1u,
    );
    if all(key == traced_frame.key) && params.revision.w == 0u {
        return;
    }
    traced_frame.toward = vec4<f32>(toward, 1.0);
    traced_frame.u = vec4<f32>(u, cell);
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
    dispatches[9] = (arrayLength(&trees) + 63u) / 64u;
    for (var i = 0u; i < 4u; i++) {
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
    if id.x >= min(caster_counts[0], params.revision.z) { return; }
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
    let covered = mesh_traced_cells(traced_frame, lowest, to);
    let first = cell_at(covered.x);
    let last = cell_at(covered.y);
    if any(last < first) { return; }
    let tree = atomicAdd(&counts[COUNT_TREES], 1u);
    if tree >= arrayLength(&trees) { return; }
    trees[tree] = TracedTree(center, reach * 1.0001 + 0.001, index, slot, covered.x, covered.y, vec3<f32>(0.0), 0.0, vec4<u32>(0u));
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

// Over every caster the list can hold: thread i fills tree i.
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
