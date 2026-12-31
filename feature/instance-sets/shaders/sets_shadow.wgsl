//!use helio_prelude
//!use frame_hash
//!use shadow_atlas
//!use mesh_object_row
//!use mesh_draw_rows
//!use mesh_instance_record
//!use scene_join_common
//!use mesh_instance_sets
// The mesh instance sets' casters of a batch of shadow faces
// (`helio_pass_instance_sets::shadow`): the cells, then the instances each face's
// frustum reaches, laid out as one indexed draw a section and face. All faces go
// through each stage together, so a batch in which nothing is due costs the
// stages once and draws nothing. All but `cuts` is written anew for each batch.
//
//   cs_cells -> cs_args -> cs_measure -> cs_cut -> cs_instances -> cs_args -> cs_layout -> cs_entries
//
// A face draws its `triangles` at most. Past that, casters whose mesh has a box that stands for it at their
// size (`proxy_texels`) are drawn as that box, 12 triangles instead of the mesh's (`coarse`). Where the face
// still does not fit, a width is found under which only
// some casters are drawn: one half as wide as it with a chance of a quarter, as its
// share of the area is, and as wide as that width when it is. The shade on the
// ground stays what it was, of fewer and coarser casters. `cs_measure` adds the
// triangles up by the width from which on each caster is drawn, `cs_cut` finds the
// one at which they fit. It stays while what it leaves draws three quarters to all
// of the budget, so a cascade that moves on by a step draws the casters it drew.

struct FaceJob {
    // Its row in the shadow views.
    face: u32,
    // The bit of `face_dirty` the list waits for; 0: none.
    gate: u32,
    // The most triangles, in units of `TRIANGLE_UNIT`.
    triangles: u32,
    // Its row in `cuts`.
    cut: u32,
}

struct Faces {
    origin_hi: vec4<f32>,
    origin_lo: vec3<f32>,
    cells: u32,
    // What draw distances are measured from.
    eye: vec3<f32>,
    // How many of `each` there are.
    faces: u32,
    // Sets by mesh and materials (`MeshSetRow::group`).
    groups: u32,
    draws: u32,
    // What the lists hold, of all faces.
    instances: u32,
    entries: u32,
    // Texels a caster has to span: of an orthographic face, of a perspective one.
    min_texels: f32,
    min_texels_local: f32,
    // 0: a caster under the cut is left out by its width alone, and none is enlarged.
    share: u32,
    // 0: casters are never drawn as their boxes.
    coarse: u32,
    each: array<FaceJob, FACES>,
}

// Faces of a batch: 3 bits of the lists' words.
const FACES: u32 = 8u;
const TRIANGLE_UNIT: u32 = 64u;
const GROUP: u32 = 64u;
const MAX_GROUPS: u32 = 65535u;

const W_CELLS: u32 = 0u;
const W_ENTRIES: u32 = 4u;
const W_KEPT_CELLS: u32 = 8u;
const W_KEPT: u32 = 9u;
const W_ENTRIES_ASKED: u32 = 10u;
// Each face's counters start here, `FACE_WORDS` apart.
const W_FACES: u32 = 16u;
const FACE_WORDS: u32 = 16u;
const F_KEPT: u32 = 0u;
const F_TRIANGLES: u32 = 1u;
const F_LOST: u32 = 2u;
const F_OVER_BUDGET: u32 = 3u;
const F_LEFT_OUT: u32 = 4u;
// The first class of widths that is drawn; 0: all are.
const F_CUT: u32 = 5u;
// 1: the face draws boxes where it may; and how many casters it draws so.
const F_COARSE: u32 = 6u;
const F_COARSE_KEPT: u32 = 7u;
// Each face's triangles by class of widths, in units of `TRIANGLE_UNIT`, start here.
const W_CLASSES: u32 = W_FACES + FACES * FACE_WORDS;

// Classes of widths, eight an octave from 1/16 texel up.
const CLASSES: u32 = 128u;
// The same sums with every caster that may be its box counted as one.
const W_COARSE: u32 = W_CLASSES + FACES * CLASSES;
// A box's 12 triangles, in units of `TRIANGLE_UNIT`.
const BOX_UNITS: u32 = 1u;
// Set in `cuts`: the face drew boxes the last time.
const DREW_COARSE: u32 = 256u;

@group(0) @binding(0) var<uniform> params: Faces;
@group(0) @binding(1) var<storage, read> shadow_matrices: array<LightMatrix>;
@group(0) @binding(2) var<storage, read> face_dirty: array<u32>;
@group(0) @binding(3) var<storage, read> cells: array<MeshSetCell>;
@group(0) @binding(4) var<storage, read> sets: array<MeshSetRow>;
@group(0) @binding(5) var<storage, read> records: array<MeshInstanceRecord>;
@group(0) @binding(6) var<storage, read> draws: array<MeshSetDraw>;
@group(0) @binding(7) var<storage, read_write> work: array<atomic<u32>>;
// The cell over its face's place in the batch (3 bits).
@group(0) @binding(8) var<storage, read_write> kept_cells: array<u32>;
// The record, its set over the face (3 bits), and what it is enlarged by (`f32`).
@group(0) @binding(9) var<storage, read_write> kept: array<vec4<u32>>;
// A face's and in it a group's: how many, where they start, how many are written, one of its sets.
@group(0) @binding(10) var<storage, read_write> lists: array<array<atomic<u32>, 4>>;
@group(0) @binding(11) var<storage, read_write> out_draws: array<DrawIndexedIndirect>;
// The record, its set over the face (3 bits) over the section (8 bits), and what
// it is enlarged by (`f32`).
@group(0) @binding(12) var<storage, read_write> entries: array<vec4<u32>>;
// By `FaceJob.cut`: the face's `F_CUT` the last time it was drawn, with `DREW_COARSE`.
@group(0) @binding(13) var<storage, read_write> cuts: array<u32>;

fn counter(at: u32, which: u32) -> u32 {
    return W_FACES + at * FACE_WORDS + which;
}

fn due(at: u32) -> bool {
    let job = params.each[at];
    return at < params.faces && (job.gate == 0u || (face_dirty[job.face] & job.gate) != 0u);
}

// Whether the box `b` under `m` reaches the face.
fn in_face(face: u32, m: mat4x4<f32>, b: MeshSetBox) -> bool {
    let view = transpose(shadow_matrices[face].mat);
    let at = m * vec4<f32>(b.middle, 1.0);
    for (var i = 0u; i < 6u; i++) {
        var plane: vec4<f32>;
        switch i {
            case 0u: { plane = view[3] + view[0]; }
            case 1u: { plane = view[3] - view[0]; }
            case 2u: { plane = view[3] + view[1]; }
            case 3u: { plane = view[3] - view[1]; }
            case 4u: { plane = view[2]; }
            default: { plane = view[3] - view[2]; }
        }
        let reach = abs(dot(plane.xyz, m[0].xyz)) * b.half_size.x + abs(dot(plane.xyz, m[1].xyz)) * b.half_size.y
            + abs(dot(plane.xyz, m[2].xyz)) * b.half_size.z;
        if dot(plane, at) < -reach { return false; }
    }
    return true;
}

// The texels of the face something `width` wide around `at` spans.
fn texels_of(face: u32, width: f32, at: vec3<f32>, radius: f32) -> f32 {
    let m = shadow_matrices[face].mat;
    let along = vec3<f32>(m[0][3], m[1][3], m[2][3]);
    if dot(along, along) <= 1e-12 {
        return width / max(shadow_texel_world(face, vec3<f32>(0.0)), 1e-9);
    }
    // A local light's texel grows with the distance: taken at the nearest point.
    return width / max(shadow_texel_world(face, at - normalize(along) * radius), 1e-9);
}

// Whether something that wide is too small to leave a mark on the face.
fn too_small(face: u32, texels: f32) -> bool {
    let m = shadow_matrices[face].mat;
    let along = vec3<f32>(m[0][3], m[1][3], m[2][3]);
    return texels < select(params.min_texels_local, params.min_texels, dot(along, along) <= 1e-12);
}

fn casts(s: MeshSetRow) -> bool {
    let both = MESH_SET_ENABLED | MESH_SET_CASTS_SHADOW;
    return (s.flags & both) == both && s.section_count > 0u;
}

fn sections_of(s: MeshSetRow) -> u32 {
    return min(s.section_count, MESH_SET_MAX_SECTIONS);
}

@compute @workgroup_size(64)
fn cs_cells(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>) {
    if !due(group.y) { return; }
    let face = params.each[group.y].face;
    let id = gid.x;
    if id >= params.cells || id >= arrayLength(&cells) { return; }
    let cell = cells[id];
    if cell.count == 0u || cell.owner >= arrayLength(&sets) { return; }
    let s = sets[cell.owner];
    if !casts(s) { return; }
    let m = mesh_set_object(s.object, params.origin_hi, params.origin_lo);
    let local = mesh_set_cell_box(cell, s);
    if !in_face(face, m, local) { return; }
    let world = mesh_set_box_under(m, local);
    if s.draw_distance > 0.0 && mesh_set_box_distance(world, params.eye) > s.draw_distance { return; }
    let widest = 2.0 * length(cell.reach) * length(max(abs(s.mesh_min), abs(s.mesh_max))) * mesh_set_stretch(m);
    if too_small(face, texels_of(face, widest, world.middle, length(world.half_size))) { return; }
    let slot = atomicAdd(&work[W_KEPT_CELLS], 1u);
    if slot < arrayLength(&kept_cells) { kept_cells[slot] = (id << 3u) | group.y; }
}

fn dispatch_over(at: u32, groups: u32) {
    atomicStore(&work[at], min(groups, MAX_GROUPS));
    atomicStore(&work[at + 1u], (groups + MAX_GROUPS - 1u) / MAX_GROUPS);
    atomicStore(&work[at + 2u], 1u);
}

@compute @workgroup_size(1)
fn cs_args() {
    dispatch_over(W_CELLS, min(atomicLoad(&work[W_KEPT_CELLS]), arrayLength(&kept_cells)));
    dispatch_over(W_ENTRIES, (min(atomicLoad(&work[W_KEPT]), params.instances) + GROUP - 1u) / GROUP);
}

struct Caster {
    // Whether it reaches the face at all.
    held: bool,
    // The face's place in the batch.
    at: u32,
    record: u32,
    owner: u32,
    group: u32,
    // In units of `TRIANGLE_UNIT`.
    triangles: u32,
    texels: f32,
    // The class of the widest cut it is still drawn at.
    class_at: u32,
    // Whether its box may stand for it on this face.
    boxed: bool,
}

// A number above 0 and up to 1 that is the placement's own. From where it stands in its set, not from where its
// record lies in the buffer: that changes when sets are split, joined or loaded in another order.
fn lot(placed: MeshInstanceRecord) -> f32 {
    return 1.0 - frame_unit(frame_hash3(bitcast<vec3<u32>>(vec3<f32>(placed.x, placed.y, placed.z))).x);
}

fn caster(group: vec3<u32>, lane: u32) -> Caster {
    var out: Caster;
    let row = group.y * MAX_GROUPS + group.x;
    if row >= atomicLoad(&work[W_KEPT_CELLS]) || row >= arrayLength(&kept_cells) { return out; }
    let at = kept_cells[row] & 7u;
    let face = params.each[at].face;
    let cell = cells[kept_cells[row] >> 3u];
    let record = cell.first + lane;
    if lane >= cell.count || record >= arrayLength(&records) { return out; }
    let s = sets[cell.owner];
    let placed = records[record];
    let m = mesh_set_object(s.object, params.origin_hi, params.origin_lo) * mesh_record_matrix(placed);
    let mesh = mesh_set_mesh_box(s);
    if !in_face(face, m, mesh) { return out; }
    let world = mesh_set_box_under(m, mesh);
    let radius = length(world.half_size);
    if s.draw_distance > 0.0 && distance(world.middle, params.eye) >= s.draw_distance { return out; }
    let texels = texels_of(face, 2.0 * radius, world.middle, radius);
    if too_small(face, texels) { return out; }
    // Drawn at a cut `c` with a chance of `(texels / c)^2`.
    let widest = select(texels, texels / sqrt(lot(placed)), params.share != 0u);
    let octave = log2(clamp(widest, 0.0625, 4096.0)) + 4.0;
    return Caster(true, at, record, cell.owner, s.group, min(s.triangles / TRIANGLE_UNIT + 1u, 1u << 17u), texels,
        min(u32(octave * 8.0), CLASSES - 1u),
        params.coarse != 0u && s.triangles > 12u && texels <= s.proxy_texels);
}

@compute @workgroup_size(64)
fn cs_measure(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let c = caster(group, lane);
    if !c.held { return; }
    atomicAdd(&work[W_CLASSES + c.at * CLASSES + c.class_at], c.triangles);
    atomicAdd(&work[W_COARSE + c.at * CLASSES + c.class_at], select(c.triangles, BOX_UNITS, c.boxed));
}

// Whether the casters of a face, drawn as they are, pass `most` triangles.
fn passes(at: u32, most: u32) -> bool {
    var held = 0u;
    for (var i = 0u; i < CLASSES; i++) {
        let own = atomicLoad(&work[W_CLASSES + at * CLASSES + i]);
        if own > most - held { return true; }
        held += own;
    }
    return false;
}

// The first class from which on `most` triangles of the sums at `sums` are not passed.
fn cut_for(sums: u32, at: u32, most: u32) -> u32 {
    var held = 0u;
    for (var i = CLASSES; i > 0u; i--) {
        let own = atomicLoad(&work[sums + at * CLASSES + i - 1u]);
        if own > most - held { return min(i, CLASSES - 1u); }
        held += own;
    }
    return 0u;
}

@compute @workgroup_size(1)
fn cs_cut(@builtin(workgroup_id) group: vec3<u32>) {
    let at = group.x;
    if !due(at) { return; }
    let own = params.each[at].cut;
    let most = params.each[at].triangles;
    var cut = cuts[own] & (DREW_COARSE - 1u);
    // Boxes once the whole does not fit, and until it leaves a quarter of the budget free.
    let drew = (cuts[own] & DREW_COARSE) != 0u;
    let boxes = params.coarse != 0u && passes(at, select(most, most / 4u * 3u, drew));
    let sums = select(W_CLASSES, W_COARSE, boxes);
    if cut < cut_for(sums, at, most) || cut > cut_for(sums, at, most / 4u * 3u) {
        cut = cut_for(sums, at, most / 8u * 7u);
    }
    cuts[own] = cut | select(0u, DREW_COARSE, boxes);
    atomicStore(&work[counter(at, F_CUT)], cut);
    atomicStore(&work[counter(at, F_COARSE)], u32(boxes));
}

@compute @workgroup_size(64)
fn cs_instances(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let c = caster(group, lane);
    if !c.held { return; }
    let first = atomicLoad(&work[counter(c.at, F_CUT)]);
    if c.class_at < first {
        atomicAdd(&work[counter(c.at, F_LEFT_OUT)], 1u);
        return;
    }
    // Counted before it is held against the budget: the sum of a face that fits is exact.
    let most = params.each[c.at].triangles;
    let boxed = c.boxed && atomicLoad(&work[counter(c.at, F_COARSE)]) != 0u;
    let cost = select(c.triangles, BOX_UNITS, boxed);
    if atomicLoad(&work[counter(c.at, F_TRIANGLES)]) >= most
        || atomicAdd(&work[counter(c.at, F_TRIANGLES)], cost) >= most {
        atomicAdd(&work[counter(c.at, F_OVER_BUDGET)], 1u);
        return;
    }
    let slot = atomicAdd(&work[W_KEPT], 1u);
    if slot >= params.instances {
        atomicAdd(&work[counter(c.at, F_LOST)], 1u);
        return;
    }
    let width = select(exp2(f32(first) / 8.0 - 4.0), 0.0, first == 0u || params.share == 0u);
    kept[slot] = vec4<u32>(c.record, (c.owner << 3u) | c.at, bitcast<u32>(max(width / c.texels, 1.0)), u32(boxed));
    atomicAdd(&work[counter(c.at, F_KEPT)], 1u);
    if boxed { atomicAdd(&work[counter(c.at, F_COARSE_KEPT)], 1u); }
    let list = c.at * 2u * params.groups + select(0u, params.groups, boxed) + c.group;
    atomicAdd(&lists[list][0], 1u);
    atomicStore(&lists[list][3], c.owner);
}

var<workgroup> scan: array<u32, 256>;

@compute @workgroup_size(256)
fn cs_layout(@builtin(local_invocation_index) lane: u32) {
    // A face's lists: its groups drawn as their meshes, then the same as boxes. Its draws: one a section of
    // a group, then one a group of boxes.
    let all = min(2u * params.groups * params.faces, arrayLength(&lists));
    let stride = params.draws + params.groups;
    var base = 0u;
    for (var start = 0u; start < all; start += 256u) {
        let list = start + lane;
        var count = 0u;
        var s: MeshSetRow;
        if list < all {
            count = atomicLoad(&lists[list][0]);
            if count > 0u { s = sets[atomicLoad(&lists[list][3])]; }
        }
        let boxed = list % max(2u * params.groups, 1u) >= params.groups;
        let own = count * select(sections_of(s), 1u, boxed);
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
            let face = list / (2u * params.groups);
            let out_box = face * stride + params.draws + list % params.groups;
            if boxed && out_box < arrayLength(&out_draws) && first < params.entries {
                out_draws[out_box] = DrawIndexedIndirect(36u, min(count, params.entries - first), 0u, 0, first);
            }
            for (var i = 0u; i < select(sections_of(s), 0u, boxed); i++) {
                let start_at = first + i * count;
                let row = s.draw_first + i;
                let out = face * stride + row;
                if row >= arrayLength(&draws) || out >= arrayLength(&out_draws) || start_at >= params.entries { break; }
                let d = draws[row];
                if d.index_count > 0u {
                    out_draws[out] = DrawIndexedIndirect(d.index_count, min(count, params.entries - start_at),
                        d.first_index, d.base_vertex, start_at);
                }
            }
        }
        let total = scan[255];
        workgroupBarrier();
        base += total;
    }
    if lane == 0u { atomicStore(&work[W_ENTRIES_ASKED], base); }
}

@compute @workgroup_size(64)
fn cs_entries(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = (group.y * MAX_GROUPS + group.x) * GROUP + lane;
    if at >= min(atomicLoad(&work[W_KEPT]), params.instances) { return; }
    let own = kept[at];
    let s = sets[own.y >> 3u];
    let boxed = own.w != 0u;
    let list = (own.y & 7u) * 2u * params.groups + select(0u, params.groups, boxed) + s.group;
    let count = atomicLoad(&lists[list][0]);
    let first = atomicLoad(&lists[list][1]) + atomicAdd(&lists[list][2], 1u);
    // A box is drawn once, with the material of the first section: none of them cuts out.
    for (var i = 0u; i < select(sections_of(s), 1u, boxed); i++) {
        let slot = first + i * count;
        if slot >= params.entries { return; }
        entries[slot] = vec4<u32>(own.x, (own.y << 8u) | i, own.z, own.w);
    }
}
