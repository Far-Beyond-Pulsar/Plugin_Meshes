//!use helio_prelude
//!use shadow_atlas
//!use mesh_object_row
//!use mesh_draw_rows
//!use mesh_instance_record
//!use mesh_instance_sets
// The mesh instance sets' casters of one shadow face
// (`helio_pass_instance_sets::shadow`): the cells, then the instances the face's
// frustum reaches, laid out as one indexed draw a section. Everything here is
// written anew for each face.
//
//   cs_cells -> cs_args -> cs_instances -> cs_args -> cs_layout -> cs_entries

struct Face {
    origin: vec3<f32>,
    cells: u32,
    // What draw distances are measured from.
    eye: vec3<f32>,
    // Its row in the shadow views.
    face: u32,
    // The bit of `face_dirty` the list waits for; 0: none.
    gate: u32,
    // Sets by mesh and materials (`MeshSetRow::group`).
    groups: u32,
    instances: u32,
    entries: u32,
    // Texels a caster has to span: of an orthographic face, of a perspective one.
    min_texels: f32,
    min_texels_local: f32,
    // The most triangles, in units of `TRIANGLE_UNIT`.
    triangles: u32,
    // 1: over its budget, `min_texels` is raised.
    thinned: u32,
}

const TRIANGLE_UNIT: u32 = 64u;
const GROUP: u32 = 64u;
const MAX_GROUPS: u32 = 65535u;

const W_CELLS: u32 = 0u;
const W_ENTRIES: u32 = 4u;
const W_KEPT_CELLS: u32 = 8u;
const W_KEPT: u32 = 9u;
const W_TRIANGLES: u32 = 10u;
const W_ENTRIES_ASKED: u32 = 11u;
const W_LOST: u32 = 12u;
const W_OVER_BUDGET: u32 = 13u;
const W_LEFT_OUT: u32 = 14u;

@group(0) @binding(0) var<uniform> params: Face;
@group(0) @binding(1) var<storage, read> shadow_matrices: array<LightMatrix>;
@group(0) @binding(2) var<storage, read> face_dirty: array<u32>;
@group(0) @binding(3) var<storage, read> cells: array<MeshSetCell>;
@group(0) @binding(4) var<storage, read> sets: array<MeshSetRow>;
@group(0) @binding(5) var<storage, read> records: array<MeshInstanceRecord>;
@group(0) @binding(6) var<storage, read> draws: array<MeshSetDraw>;
@group(0) @binding(7) var<storage, read_write> work: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> kept_cells: array<u32>;
// The record and its set.
@group(0) @binding(9) var<storage, read_write> kept: array<vec2<u32>>;
// A group's: how many, where they start, how many are written, one of its sets.
@group(0) @binding(10) var<storage, read_write> lists: array<array<atomic<u32>, 4>>;
@group(0) @binding(11) var<storage, read_write> out_draws: array<DrawIndexedIndirect>;
// The record, and its set over the section (8 bits).
@group(0) @binding(12) var<storage, read_write> entries: array<vec2<u32>>;

// Whether the box `b` under `m` reaches the face.
fn in_face(m: mat4x4<f32>, b: MeshSetBox) -> bool {
    let view = transpose(shadow_matrices[params.face].mat);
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

// Whether something `width` wide around `at` is too small to leave a mark on the face.
fn too_small(width: f32, at: vec3<f32>, radius: f32) -> bool {
    let m = shadow_matrices[params.face].mat;
    let along = vec3<f32>(m[0][3], m[1][3], m[2][3]);
    if dot(along, along) <= 1e-12 {
        return width < params.min_texels * shadow_texel_world(params.face, vec3<f32>(0.0));
    }
    // A local light's texel grows with the distance: taken at the nearest point.
    return width < params.min_texels_local * shadow_texel_world(params.face, at - normalize(along) * radius);
}

fn casts(s: MeshSetRow) -> bool {
    let both = MESH_SET_ENABLED | MESH_SET_CASTS_SHADOW;
    return (s.flags & both) == both && s.section_count > 0u;
}

fn sections_of(s: MeshSetRow) -> u32 {
    return min(s.section_count, MESH_SET_MAX_SECTIONS);
}

@compute @workgroup_size(64)
fn cs_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    if params.gate != 0u && (face_dirty[params.face] & params.gate) == 0u { return; }
    let id = gid.x;
    if id >= params.cells || id >= arrayLength(&cells) { return; }
    let cell = cells[id];
    if cell.count == 0u || cell.owner >= arrayLength(&sets) { return; }
    let s = sets[cell.owner];
    if !casts(s) { return; }
    let m = mesh_set_object(s.object, params.origin);
    let local = mesh_set_cell_box(cell, s);
    if !in_face(m, local) { return; }
    let world = mesh_set_box_under(m, local);
    if s.draw_distance > 0.0 && mesh_set_box_distance(world, params.eye) > s.draw_distance { return; }
    let widest = 2.0 * length(cell.reach) * length(max(abs(s.mesh_min), abs(s.mesh_max))) * mesh_set_stretch(m);
    if too_small(widest, world.middle, length(world.half_size)) {
        if params.thinned != 0u { atomicAdd(&work[W_LEFT_OUT], cell.count); }
        return;
    }
    let slot = atomicAdd(&work[W_KEPT_CELLS], 1u);
    if slot < arrayLength(&kept_cells) { kept_cells[slot] = id; }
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

@compute @workgroup_size(64)
fn cs_instances(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = group.y * MAX_GROUPS + group.x;
    if at >= atomicLoad(&work[W_KEPT_CELLS]) || at >= arrayLength(&kept_cells) { return; }
    let cell = cells[kept_cells[at]];
    let record = cell.first + lane;
    if lane >= cell.count || record >= arrayLength(&records) { return; }
    let s = sets[cell.owner];
    let placed = records[record];
    let m = mesh_set_object(s.object, params.origin) * mesh_record_matrix(placed);
    let mesh = mesh_set_mesh_box(s);
    if !in_face(m, mesh) { return; }
    let world = mesh_set_box_under(m, mesh);
    let radius = length(world.half_size);
    if s.draw_distance > 0.0 && distance(world.middle, params.eye) >= s.draw_distance { return; }
    // Over the budget a caster counts for a quarter to all of its width, by its own random value:
    // among pieces of one size some go at a time, not all at once.
    var width = 2.0 * radius;
    if params.thinned != 0u { width *= 0.25 + 0.75 * f32(mesh_record_random(placed)) / 255.0; }
    if too_small(width, world.middle, radius) {
        if params.thinned != 0u { atomicAdd(&work[W_LEFT_OUT], 1u); }
        return;
    }
    let triangles = min(s.triangles / TRIANGLE_UNIT + 1u, 1u << 17u);
    if atomicLoad(&work[W_TRIANGLES]) >= params.triangles
        || atomicAdd(&work[W_TRIANGLES], triangles) >= params.triangles {
        atomicAdd(&work[W_OVER_BUDGET], 1u);
        return;
    }
    let slot = atomicAdd(&work[W_KEPT], 1u);
    if slot >= params.instances {
        atomicAdd(&work[W_LOST], 1u);
        return;
    }
    kept[slot] = vec2<u32>(record, cell.owner);
    atomicAdd(&lists[s.group][0], 1u);
    atomicStore(&lists[s.group][3], cell.owner);
}

var<workgroup> scan: array<u32, 256>;

@compute @workgroup_size(256)
fn cs_layout(@builtin(local_invocation_index) lane: u32) {
    let all = min(params.groups, arrayLength(&lists));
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
                if row >= arrayLength(&draws) || row >= arrayLength(&out_draws) || start_at >= params.entries { break; }
                let d = draws[row];
                if d.index_count > 0u {
                    out_draws[row] = DrawIndexedIndirect(d.index_count, min(count, params.entries - start_at),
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
    let s = sets[own.y];
    let count = atomicLoad(&lists[s.group][0]);
    let first = atomicLoad(&lists[s.group][1]) + atomicAdd(&lists[s.group][2], 1u);
    for (var i = 0u; i < sections_of(s); i++) {
        let slot = first + i * count;
        if slot >= params.entries { return; }
        entries[slot] = vec2<u32>(own.x, (own.y << 8u) | i);
    }
}
