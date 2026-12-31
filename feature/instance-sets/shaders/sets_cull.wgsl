//!use helio_prelude
//!use helio_vg_format
//!use helio_vg_cull_bounds
//!use mesh_object_row
//!use mesh_draw_rows
//!use mesh_representation
//!use mesh_instance_record
//!use scene_join_common
//!use mesh_instance_sets
// The mesh instance sets of a view (`helio_pass_instance_sets::cull`):
//
//   cs_cells      a lane a cell: frustum, distance, size, last frame's depth
//   cs_args       one lane: the next stages' dispatches
//   cs_instances  a workgroup a kept cell, a lane an instance: the same tests on
//                 its own box; the kept ones' rows for the virtual-geometry run,
//                 or their place in the classic list
//   cs_admit      a lane a classic instance: the largest on screen that fit the
//                 triangle budget stay in the list
//   cs_layout     the classic list's ranges and draws
//   cs_rows       a lane a classic instance: its rows
//   cs_late       between the run's halves: what last frame's depth hid, against
//                 this frame's
//
// What last frame's depth hides is not dropped: the cell and a bit an instance go
// into `deferred`, at most one entry a cell, so nothing is ever a frame late.

struct Params {
    origin_hi: vec4<f32>,
    origin_lo: vec3<f32>,
    cells: u32,
    // The view's left, right, bottom, top and near planes, frame space.
    planes: array<vec4<f32>, 5>,
    height: f32,
    // An instance narrower than this many pixels draws nothing.
    min_px: f32,
    flags: u32,
    instance_rows: u32,
    object_rows: u32,
    classic_instances: u32,
    classic_rows: u32,
    // Sets by mesh and materials (`MeshSetRow::group`), and their draws.
    groups: u32,
    draws: u32,
    // Triangles of the classic list, in units of `TRIANGLE_UNIT`.
    classic_triangles: u32,
    // Jobs the run's deferred queue holds.
    queue: u32,
    pad: u32,
}

// Last frame's depth is there and was drawn from this origin.
const FLAG_LAST_DEPTH: u32 = 1u;
// The virtual-geometry run draws; without it its sets draw classic.
const FLAG_RUN: u32 = 2u;

const TRIANGLE_UNIT: u32 = 64u;
const GROUP: u32 = 64u;
const MAX_GROUPS: u32 = 65535u;

// The dispatches (words 0, 4 and 8, three each), then the counters.
const W_CELLS: u32 = 0u;
const W_LATE: u32 = 4u;
const W_CLASSIC: u32 = 8u;
const W_KEPT_CELLS: u32 = 12u;
const W_DEFERRED: u32 = 13u;
const W_INSTANCES: u32 = 14u;
const W_OBJECTS: u32 = 15u;
const W_CLASSIC_ASKED: u32 = 16u;
const W_CLASSIC_TRIANGLES: u32 = 17u;
const W_ROWS_ASKED: u32 = 18u;
const W_LOST: u32 = 19u;
const W_OVER_BUDGET: u32 = 20u;
const W_DRAWN: u32 = 21u;
// The classic candidates' triangles by size on screen, two words (low, high) a class, exact: the
// budget is cut by them, so they must not depend on the order of the lanes. Not read back.
const W_SIZES: u32 = 26u;
const SIZE_CLASSES: u32 = 64u;
// What the budget holds: every class above `W_CUT`, and of that one the share `W_SHARE` (a float).
const W_CUT: u32 = 154u;
const W_SHARE: u32 = 155u;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(2) var<storage, read> cells: array<MeshSetCell>;
@group(0) @binding(3) var<storage, read> sets: array<MeshSetRow>;
@group(0) @binding(4) var<storage, read> records: array<MeshInstanceRecord>;
@group(0) @binding(5) var<storage, read> sections: array<StaticObjectRow>;
@group(0) @binding(6) var<storage, read> draws: array<MeshSetDraw>;
@group(0) @binding(7) var<storage, read_write> work: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> kept_cells: array<u32>;
// The cell, then a bit an instance.
@group(0) @binding(9) var<storage, read_write> deferred: array<array<u32, 4>>;
@group(0) @binding(10) var<storage, read_write> out_instances: array<VgInstance>;
@group(0) @binding(11) var<storage, read_write> out_objects: array<StaticObjectRow>;
@group(0) @binding(12) var<storage, read_write> out_count: array<u32>;
// The record, and twice its set plus one if its faces are drawn the other way round.
@group(0) @binding(13) var<storage, read_write> classic: array<vec2<u32>>;
// Four words a list (a group's plain or mirrored instances): how many, where its
// rows start, how many are written, one of its sets.
@group(0) @binding(14) var<storage, read_write> lists: array<array<atomic<u32>, 4>>;
@group(0) @binding(15) var<storage, read_write> out_draws: array<DrawIndexedIndirect>;
@group(0) @binding(16) var<storage, read_write> out_rows: array<GpuInstanceData>;
// The pyramid a phase tests: last frame's, or in `cs_late` this frame's.
@group(0) @binding(17) var hiz_tex: texture_2d<f32>;

// The run's cull: its counters and its queues (`vg_cull.wgsl`).
@group(1) @binding(0) var<storage, read_write> vg_state: array<atomic<u32>>;
@group(1) @binding(1) var<storage, read_write> vg_queues: array<atomic<u32>>;
// `helio_pass_vg_cull::state::Q_TAIL` of the late phase's queue.
override VG_LATE_TAIL: u32 = 25u;

var<workgroup> hidden: array<atomic<u32>, 2>;

// ── Tests ───────────────────────────────────────────────────────────────────

// The box `b` under `m`: its own axes are used, not the axis-aligned box around it, so a turned plank is not
// kept by empty corners.
fn placed_box(m: mat4x4<f32>, b: MeshSetBox) -> VgBound {
    return bound_cluster(VgClusterBounds(b.middle, 0.0, b.half_size), m, 0.0);
}

fn in_view(m: mat4x4<f32>, b: MeshSetBox) -> bool {
    let bound = placed_box(m, b);
    for (var i = 0u; i < 5u; i++) {
        if bound_outside(bound, params.planes[i]) { return false; }
    }
    return true;
}

// Pixels a metre covers at the nearest point of the world box `b`.
fn pixels_a_metre(b: MeshSetBox) -> f32 {
    let forward = cameras[0].forward_far.xyz;
    let nearest = dot(forward, b.middle - cameras[0].position_near.xyz) - dot(abs(forward), b.half_size);
    return abs(cameras[0].proj[1][1]) * 0.5 * params.height / max(nearest, cameras[0].position_near.w);
}

// Whether the pyramid's depth, drawn with `vp`, hides the whole of the box `b` under `m`, taken a pixel wider
// each way: the depth was jittered.
fn hides(vp: mat4x4<f32>, m: mat4x4<f32>, b: MeshSetBox) -> bool {
    var r = bound_rect(placed_box(m, b), vp);
    let pixel = vec2<f32>(1.0) / vec2<f32>(textureDimensions(hiz_tex, 0));
    r.lo -= pixel;
    r.hi += pixel;
    return hiz_hides(hiz_tex, r);
}

fn set_draws(s: MeshSetRow) -> bool {
    return (s.flags & MESH_SET_ENABLED) != 0u && s.section_count > 0u;
}

// Whether the virtual-geometry run draws the set this frame.
fn in_run(s: MeshSetRow) -> bool {
    return (s.flags & MESH_SET_VIRTUAL_GEOMETRY) != 0u && (params.flags & FLAG_RUN) != 0u;
}

// ── Cells ───────────────────────────────────────────────────────────────────

@compute @workgroup_size(64)
fn cs_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if id >= params.cells || id >= arrayLength(&cells) { return; }
    let cell = cells[id];
    if cell.count == 0u || cell.owner >= arrayLength(&sets) { return; }
    let s = sets[cell.owner];
    if !set_draws(s) { return; }
    let m = mesh_set_object(s.object, params.origin_hi, params.origin_lo);
    let local = mesh_set_cell_box(cell, s);
    if !in_view(m, local) { return; }
    let world = mesh_set_box_under(m, local);
    if s.draw_distance > 0.0 && mesh_set_box_distance(world, cameras[0].position_near.xyz) > s.draw_distance { return; }
    let farthest = length(max(abs(s.mesh_min), abs(s.mesh_max)));
    let widest = 2.0 * length(cell.reach) * farthest * mesh_set_stretch(m);
    if widest * pixels_a_metre(world) < params.min_px { return; }
    if in_run(s) && (params.flags & FLAG_LAST_DEPTH) != 0u
        && hides(cameras[0].prev_view_proj, mesh_set_object(s.prev_object, params.origin_hi, params.origin_lo), local) {
        let slot = atomicAdd(&work[W_DEFERRED], 1u);
        if slot < arrayLength(&deferred) { deferred[slot] = array<u32, 4>(id, 0xffffffffu, 0xffffffffu, 1u); }
        return;
    }
    let slot = atomicAdd(&work[W_KEPT_CELLS], 1u);
    if slot < arrayLength(&kept_cells) { kept_cells[slot] = id; }
}

fn dispatch_over(at: u32, groups: u32) {
    // Past one row of workgroups, whole rows: the kernels end early past `groups`.
    atomicStore(&work[at], min(groups, MAX_GROUPS));
    atomicStore(&work[at + 1u], (groups + MAX_GROUPS - 1u) / MAX_GROUPS);
    atomicStore(&work[at + 2u], 1u);
}

// What of the classic candidates the triangle budget holds, the largest on screen first.
fn cut_classic() {
    var left = f32(params.classic_triangles);
    for (var i = SIZE_CLASSES; i > 0u; i--) {
        let at = W_SIZES + 2u * (i - 1u);
        let asked = f32(atomicLoad(&work[at + 1u])) * 4294967296.0 + f32(atomicLoad(&work[at]));
        if asked > left {
            atomicStore(&work[W_CUT], i - 1u);
            atomicStore(&work[W_SHARE], bitcast<u32>(left / asked));
            return;
        }
        left -= asked;
    }
    atomicStore(&work[W_CUT], 0u);
    atomicStore(&work[W_SHARE], bitcast<u32>(1.0));
}

@compute @workgroup_size(1)
fn cs_args() {
    dispatch_over(W_CELLS, min(atomicLoad(&work[W_KEPT_CELLS]), arrayLength(&kept_cells)));
    dispatch_over(W_LATE, min(atomicLoad(&work[W_DEFERRED]), arrayLength(&deferred)));
    dispatch_over(W_CLASSIC, (min(atomicLoad(&work[W_CLASSIC_ASKED]), params.classic_instances) + GROUP - 1u) / GROUP);
    cut_classic();
    out_count[VG_INSTANCE_COUNT_WORD] = min(atomicLoad(&work[W_INSTANCES]), params.instance_rows);
}

// ── Instances ───────────────────────────────────────────────────────────────

struct Placed {
    draws: bool,
    // The mesh to frame space.
    m: mat4x4<f32>,
    local: mat4x4<f32>,
    record: MeshInstanceRecord,
    // Its bounding sphere.
    sphere: vec4<f32>,
    // Its width on screen.
    pixels: f32,
    // `MESH_DISSOLVE_ONE` where it does not dissolve.
    level: u32,
}

// Record `at` of set `s` and everything but the depth tests on it.
fn place(at: u32, s: MeshSetRow) -> Placed {
    var p: Placed;
    p.draws = false;
    if at >= arrayLength(&records) { return p; }
    p.record = records[at];
    p.local = mesh_record_matrix(p.record);
    p.m = mesh_set_object(s.object, params.origin_hi, params.origin_lo) * p.local;
    let mesh = mesh_set_mesh_box(s);
    if !in_view(p.m, mesh) { return p; }
    let world = mesh_set_box_under(p.m, mesh);
    let radius = length(world.half_size);
    p.sphere = vec4<f32>(world.middle, radius);
    p.pixels = 2.0 * radius * pixels_a_metre(world);
    if p.pixels < params.min_px { return p; }
    p.level = MESH_DISSOLVE_ONE;
    if s.draw_distance > 0.0 {
        let distance_ = distance(world.middle, cameras[0].position_near.xyz);
        if distance_ >= s.draw_distance { return p; }
        if distance_ > s.fade_start {
            let left = (s.draw_distance - distance_) / max(s.draw_distance - s.fade_start, 1e-3);
            p.level = u32(clamp(left, 0.0, 1.0) * f32(MESH_DISSOLVE_ONE));
        }
    }
    p.draws = true;
    return p;
}

fn last_matrix(s: MeshSetRow, p: Placed) -> mat4x4<f32> {
    if (s.flags & MESH_SET_MOVING) == 0u { return p.m; }
    return mesh_set_object(s.prev_object, params.origin_hi, params.origin_lo) * p.local;
}

fn columns(m: mat4x4<f32>) -> array<array<f32, 4>, 4> {
    return array<array<f32, 4>, 4>(
        array<f32, 4>(m[0].x, m[0].y, m[0].z, 0.0), array<f32, 4>(m[1].x, m[1].y, m[1].z, 0.0),
        array<f32, 4>(m[2].x, m[2].y, m[2].z, 0.0), array<f32, 4>(m[3].x, m[3].y, m[3].z, 1.0));
}

// The set's sections drawn, bounded.
fn sections_of(s: MeshSetRow) -> u32 {
    return min(s.section_count, MESH_SET_MAX_SECTIONS);
}

// What every row of the set says of it, whichever drawer reads it.
fn set_row_flags(s: MeshSetRow) -> u32 {
    return INSTANCE_FLAG_SET | select(0u, INSTANCE_FLAG_NO_DECALS, (s.flags & MESH_SET_NO_DECALS) != 0u);
}

const NO_ROW: u32 = 0xffffffffu;

// Writes the instance's rows for the run. Returns its row, or `NO_ROW` when there is no room (counted: the
// buffers grow from the counts).
fn write_run(s: MeshSetRow, p: Placed) -> u32 {
    let count = sections_of(s);
    let row = atomicAdd(&work[W_INSTANCES], 1u);
    let first = atomicAdd(&work[W_OBJECTS], count);
    if row >= params.instance_rows {
        atomicAdd(&work[W_LOST], 1u);
        return NO_ROW;
    }
    if first + count > params.object_rows || s.section_first + count > arrayLength(&sections) {
        // The row is inside the count the run reads: it has to say it holds nothing.
        out_instances[row] = VgInstance(0u, 0u, 0.0, 0u);
        atomicAdd(&work[W_LOST], 1u);
        return NO_ROW;
    }
    let now = columns(p.m);
    let last = columns(last_matrix(s, p));
    let normal = mesh_set_normal_matrix(p.m);
    let reversed = (s.flags & MESH_SET_REVERSED_FACES) != 0u;
    for (var i = 0u; i < count; i++) {
        var out = sections[s.section_first + i];
        out.transform = now;
        out.prev_transform = last;
        out.normal_mat = array<array<f32, 4>, 3>(
            array<f32, 4>(normal[0].x, normal[0].y, normal[0].z, 0.0),
            array<f32, 4>(normal[1].x, normal[1].y, normal[1].z, 0.0),
            array<f32, 4>(normal[2].x, normal[2].y, normal[2].z, 0.0));
        out.bounds = array<f32, 4>(p.sphere.x, p.sphere.y, p.sphere.z, p.sphere.w);
        out.flags = out.flags | set_row_flags(s) | select(0u, INSTANCE_FLAG_REVERSED_FACES, reversed);
        out.vertex_offset = bitcast<i32>(mesh_record_random(p.record));
        out.first_index = p.level;
        out_objects[first + i] = out;
    }
    out_instances[row] = VgInstance(s.asset_slot,
        VG_INST_ENABLED | select(VG_INST_CONE_CULL, VG_INST_REVERSED_FACES, reversed) | (min(count, VG_INST_SECTION_MASK) << VG_INST_SECTION_SHIFT), 1.0, first);
    atomicAdd(&work[W_DRAWN], 1u);
    return row;
}

// An instance's triangles, in units of `TRIANGLE_UNIT`.
fn triangles_of(s: MeshSetRow) -> u32 {
    return s.triangles / TRIANGLE_UNIT + 1u;
}

// Four classes an octave of the width on screen, from a pixel.
fn size_class(pixels: f32) -> u32 {
    return u32(clamp(4.0 * log2(max(pixels, 1.0)), 0.0, f32(SIZE_CLASSES - 1u)));
}

// Whether the budget holds the instance. By its size and its record alone, so a still view keeps
// the same ones every frame.
fn admitted(record: u32, pixels: f32) -> bool {
    let class_ = size_class(pixels);
    let cut = atomicLoad(&work[W_CUT]);
    if class_ != cut { return class_ > cut; }
    var h = record * 0x9e3779b1u;
    h = (h ^ (h >> 15u)) * 0x85ebca77u;
    h = h ^ (h >> 13u);
    return f32(h >> 8u) < bitcast<f32>(atomicLoad(&work[W_SHARE])) * 16777216.0;
}

// Makes the instance a candidate of the classic list.
fn list_classic(owner: u32, s: MeshSetRow, record: u32, p: Placed) {
    let triangles = triangles_of(s);
    let at = W_SIZES + 2u * size_class(p.pixels);
    let before = atomicAdd(&work[at], triangles);
    if before + triangles < before { atomicAdd(&work[at + 1u], 1u); }
    let slot = atomicAdd(&work[W_CLASSIC_ASKED], 1u);
    if slot >= params.classic_instances {
        atomicAdd(&work[W_LOST], 1u);
        return;
    }
    let mirrors = dot(cross(p.m[0].xyz, p.m[1].xyz), p.m[2].xyz) < 0.0;
    let turned = select(0u, 1u, mirrors != ((s.flags & MESH_SET_REVERSED_FACES) != 0u));
    classic[slot] = vec2<u32>(record, owner * 2u + turned);
}

@compute @workgroup_size(64)
fn cs_instances(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = group.y * MAX_GROUPS + group.x;
    let listed = at < atomicLoad(&work[W_KEPT_CELLS]) && at < arrayLength(&kept_cells);
    var id = 0u;
    if listed { id = kept_cells[at]; }
    let cell = cells[id];
    if listed && lane < cell.count {
        let s = sets[cell.owner];
        let record = cell.first + lane;
        let p = place(record, s);
        if p.draws {
            if !in_run(s) {
                list_classic(cell.owner, s, record, p);
            } else if (params.flags & FLAG_LAST_DEPTH) != 0u
                && hides(cameras[0].prev_view_proj, last_matrix(s, p), mesh_set_mesh_box(s)) {
                atomicOr(&hidden[lane / 32u], 1u << (lane % 32u));
            } else {
                write_run(s, p);
            }
        }
    }
    workgroupBarrier();
    if lane == 0u {
        let low = atomicLoad(&hidden[0]);
        let high = atomicLoad(&hidden[1]);
        if (low | high) != 0u {
            let slot = atomicAdd(&work[W_DEFERRED], 1u);
            if slot < arrayLength(&deferred) { deferred[slot] = array<u32, 4>(id, low, high, 0u); }
        }
    }
}

// ── The late half ───────────────────────────────────────────────────────────

@compute @workgroup_size(64)
fn cs_late(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = group.y * MAX_GROUPS + group.x;
    if at >= atomicLoad(&work[W_DEFERRED]) || at >= arrayLength(&deferred) { return; }
    let entry = deferred[at];
    let cell = cells[entry[0]];
    if lane >= cell.count || (entry[1u + lane / 32u] & (1u << (lane % 32u))) == 0u { return; }
    let s = sets[cell.owner];
    // A cell deferred whole is asked for whole first: most stay hidden.
    if entry[3] != 0u && hides(cameras[0].view_proj, mesh_set_object(s.object, params.origin_hi, params.origin_lo), mesh_set_cell_box(cell, s)) { return; }
    let p = place(cell.first + lane, s);
    if !p.draws || hides(cameras[0].view_proj, p.m, mesh_set_mesh_box(s)) { return; }
    let row = write_run(s, p);
    if row == NO_ROW { return; }
    // The run's late phase takes it from its queue of deferred work, as an instance job. A tail past the queue
    // is what that queue grows by.
    let slot = atomicAdd(&vg_state[VG_LATE_TAIL], 1u);
    if slot >= params.queue {
        atomicAdd(&work[W_LOST], 1u);
        return;
    }
    let word = 2u * (params.queue + slot);
    atomicStore(&vg_queues[word], ~row);
    atomicStore(&vg_queues[word + 1u], ~(3u << 30u));
}

// ── The classic list ────────────────────────────────────────────────────────

// An entry of the list the budget does not hold.
const LEFT_OUT: u32 = 0xffffffffu;

@compute @workgroup_size(64)
fn cs_admit(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = (group.y * MAX_GROUPS + group.x) * GROUP + lane;
    if at >= min(atomicLoad(&work[W_CLASSIC_ASKED]), params.classic_instances) { return; }
    let entry = classic[at];
    let owner = entry.y / 2u;
    let s = sets[owner];
    if !admitted(entry.x, place(entry.x, s).pixels) {
        classic[at].y = LEFT_OUT;
        atomicAdd(&work[W_OVER_BUDGET], 1u);
        return;
    }
    let list = s.group * 2u + (entry.y & 1u);
    atomicAdd(&lists[list][0], 1u);
    atomicStore(&lists[list][3], owner);
    atomicAdd(&work[W_CLASSIC_TRIANGLES], triangles_of(s));
    atomicAdd(&work[W_DRAWN], 1u);
}

var<workgroup> scan: array<u32, 256>;

@compute @workgroup_size(256)
fn cs_layout(@builtin(local_invocation_index) lane: u32) {
    let all = min(params.groups * 2u, arrayLength(&lists));
    var base = 0u;
    for (var start = 0u; start < all; start += 256u) {
        let list = start + lane;
        var count = 0u;
        var s: MeshSetRow;
        if list < all {
            count = atomicLoad(&lists[list][0]);
            if count > 0u { s = sets[atomicLoad(&lists[list][3])]; }
        }
        let own = count * sections_of(s);
        scan[lane] = own;
        workgroupBarrier();
        for (var offset = 1u; offset < 256u; offset = offset << 1u) {
            var add = 0u;
            if lane >= offset { add = scan[lane - offset]; }
            workgroupBarrier();
            scan[lane] += add;
            workgroupBarrier();
        }
        if count > 0u {
            let first = base + scan[lane] - own;
            atomicStore(&lists[list][1], first);
            for (var i = 0u; i < sections_of(s); i++) {
                let start_at = first + i * count;
                let row = s.draw_first + i;
                if row >= arrayLength(&draws) || start_at >= params.classic_rows { break; }
                let d = draws[row];
                let slot = d.draw + (list & 1u) * params.draws;
                if slot < arrayLength(&out_draws) && d.index_count > 0u {
                    out_draws[slot] = DrawIndexedIndirect(d.index_count, min(count, params.classic_rows - start_at),
                        d.first_index, d.base_vertex, start_at);
                }
            }
        }
        let total = scan[255];
        workgroupBarrier();
        base += total;
    }
    if lane == 0u { atomicStore(&work[W_ROWS_ASKED], base); }
}

@compute @workgroup_size(64)
fn cs_rows(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = (group.y * MAX_GROUPS + group.x) * GROUP + lane;
    if at >= min(atomicLoad(&work[W_CLASSIC_ASKED]), params.classic_instances) { return; }
    let entry = classic[at];
    if entry.y == LEFT_OUT { return; }
    let s = sets[entry.y / 2u];
    let p = place(entry.x, s);
    let list = s.group * 2u + (entry.y & 1u);
    let count = atomicLoad(&lists[list][0]);
    let first = atomicLoad(&lists[list][1]) + atomicAdd(&lists[list][2], 1u);
    let last = last_matrix(s, p);
    let normal = mesh_set_normal_matrix(p.m);
    for (var i = 0u; i < sections_of(s); i++) {
        let row = first + i * count;
        if row >= params.classic_rows || s.section_first + i >= arrayLength(&sections) { return; }
        var out: GpuInstanceData;
        out.transform = p.m;
        out.prev_model = last;
        out.normal_mat_0 = vec4<f32>(normal[0], 0.0);
        out.normal_mat_1 = vec4<f32>(normal[1], 0.0);
        out.normal_mat_2 = vec4<f32>(normal[2], 0.0);
        out.bounds = p.sphere;
        out.mesh_id = p.level;
        out.material_id = sections[s.section_first + i].material_slot;
        out.flags = INSTANCE_FLAG_RECEIVES_SHADOW | set_row_flags(s);
        out.object_row = NO_ROW;
        out_rows[row] = out;
    }
}
