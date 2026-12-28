// Moved mesh join: rewrites only the placement of the object rows whose
// owner's transform row or whose own bounds row was flushed this frame, so the
// cost follows what moved and not how many objects exist. Everything that is
// not a placement (mesh, material, flags, visibility) is a structural input
// and unchanged on this path, so those rows and the materials stay as the last
// full join left them.
//
// Four entry points run in order:
// - `cs_join_moved`: one thread per flushed owner row; walks the owner's
//   placed instances (the lists the full join linked), rewrites their object
//   rows' transform, previous transform, normal matrix and bounds, stamps the
//   slots and appends them to this frame's moved list.
// - `cs_join_reshaped`: one thread per flushed bounds row (a posed mesh);
//   the same for that one instance, unless its owner moved too.
// - `cs_moved_finish`: one thread; records how many slots are this frame's own
//   and sizes the carry dispatch, and the one that settles this frame's rows
//   in the next if nothing moves then (`cs_settle_moved`).
// - `cs_moved_carry`: one thread per slot of the previous frame's own list not
//   moved again this frame: its previous transform is now its transform, and
//   it is appended so the object batch settles its copy too.
//
// The moved list is `[total, fresh, slot, slot, ..]`.

// `StaticObjectRow`: prepended (`helio_mesh_api::OBJECT_ROW_SNIPPET`).

struct MovedUniforms {
    output_rows: u32,
    link_base: u32,
    run: u32,
    _pad: u32,
    origin_hi: vec4<f32>,
    origin_lo: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: MovedUniforms;
@group(0) @binding(1) var<storage, read> transforms: array<ObjectTransform>;
@group(0) @binding(2) var<storage, read> section_handles: array<Handle>;
@group(0) @binding(3) var<storage, read> mesh_bounds: array<array<f32, 4>>;
@group(0) @binding(4) var<storage, read_write> objects_out: array<StaticObjectRow>;
// `[count, rows..]`, SceneDB's rows of the last flush: the transforms'
// (owners) for `cs_join_moved`, the bounds' (instances) for `cs_join_reshaped`.
@group(0) @binding(5) var<storage, read> flushed: array<u32>;
@group(0) @binding(6) var<storage, read_write> link: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> stamp: array<u32>;
@group(0) @binding(8) var<storage, read_write> moved_new: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read> moved_prev: array<u32>;
@group(0) @binding(10) var<storage, read> sections: array<Section>;
// The full join's owner (plus one) of each placed object row, else zero.
@group(0) @binding(11) var<storage, read> slot_owners: array<u32>;
@group(0) @binding(12) var<storage, read_write> carry_args: array<u32>;

fn safe_inverse(v: f32) -> f32 {
    if v == 0.0 {
        return 0.0;
    }
    return 1.0 / v;
}

fn push_slot(slot: u32) {
    let at = atomicAdd(&moved_new[0], 1u);
    if 2u + at < arrayLength(&moved_new) {
        atomicStore(&moved_new[2u + at], slot);
    }
}

/// Where an owner's instances are placed, but for the position: what that is
/// relative to is the row's (`place_instance`), so the model has none yet.
struct Placement {
    owner: u32,
    model: array<array<f32, 4>, 4>,
    normal_mat: array<array<f32, 4>, 3>,
    rotation: mat3x3<f32>,
    scale: vec3<f32>,
}

fn placement_of(owner: u32) -> Placement {
    let t = transforms[owner];
    let rotation = object_rotation(t);
    let scale = object_scale(t);
    let c0 = rotation[0] * scale.x;
    let c1 = rotation[1] * scale.y;
    let c2 = rotation[2] * scale.z;
    let n0 = rotation[0] * safe_inverse(scale.x);
    let n1 = rotation[1] * safe_inverse(scale.y);
    let n2 = rotation[2] * safe_inverse(scale.z);
    return Placement(
        owner,
        array<array<f32, 4>, 4>(
            array<f32, 4>(c0.x, c0.y, c0.z, 0.0),
            array<f32, 4>(c1.x, c1.y, c1.z, 0.0),
            array<f32, 4>(c2.x, c2.y, c2.z, 0.0),
            array<f32, 4>(0.0, 0.0, 0.0, 1.0),
        ),
        array<array<f32, 4>, 3>(
            array<f32, 4>(n0.x, n0.y, n0.z, 0.0),
            array<f32, 4>(n1.x, n1.y, n1.z, 0.0),
            array<f32, 4>(n2.x, n2.y, n2.z, 0.0),
        ),
        rotation,
        scale,
    );
}

/// Rewrites the object rows of instance `row`, but those already rewritten
/// this frame.
fn place_instance(row: u32, at: Placement) {
    if row >= arrayLength(&section_handles) {
        return;
    }
    let abs_scale = abs(at.scale);
    let largest = max(abs_scale.x, max(abs_scale.y, abs_scale.z));
    let draws = section_handles[row];
    var local = array<f32, 4>(0.0, 0.0, 0.0, 0.5);
    if row < arrayLength(&mesh_bounds) {
        local = mesh_bounds[row];
    }
    for (var s = 0u; s < draws.count; s = s + 1u) {
        let slot = draws.offset + s;
        if slot >= arrayLength(&objects_out) || slot >= u.output_rows {
            break;
        }
        if stamp[slot] == u.run {
            continue;
        }
        // A tile's own sphere, or the instance's (as the full join).
        var sphere = local;
        if slot < arrayLength(&sections) && sections[slot].bounds[3] > 0.0 {
            sphere = sections[slot].bounds;
        }
        // The row's space is structure: the last full join wrote it.
        let space = instance_coordinate_space(objects_out[slot].flags);
        let position = row_position(transforms[at.owner], space, u.origin_hi, u.origin_lo);
        var model = at.model;
        model[3] = array<f32, 4>(position.x, position.y, position.z, 1.0);
        let center = at.rotation * (vec3<f32>(sphere[0], sphere[1], sphere[2]) * at.scale)
            + position;
        let radius = max(sphere[3] * largest, 0.0);
        objects_out[slot].prev_transform = objects_out[slot].transform;
        objects_out[slot].transform = model;
        objects_out[slot].normal_mat = at.normal_mat;
        objects_out[slot].bounds = array<f32, 4>(center.x, center.y, center.z, radius);
        stamp[slot] = u.run;
        push_slot(slot);
    }
}

@compute @workgroup_size(64)
fn cs_join_moved(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= flushed[0] {
        return;
    }
    let owner = flushed[1u + gid.x];
    if owner >= u.link_base || owner >= arrayLength(&transforms) {
        return;
    }
    let at = placement_of(owner);
    var next = atomicLoad(&link[owner]);
    var guard = 0u;
    while next != 0u && guard < 4096u {
        guard = guard + 1u;
        let row = next - 1u;
        next = atomicLoad(&link[u.link_base + row]);
        place_instance(row, at);
    }
}

@compute @workgroup_size(64)
fn cs_join_reshaped(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= flushed[0] {
        return;
    }
    let row = flushed[1u + gid.x];
    if row >= arrayLength(&section_handles) {
        return;
    }
    let draws = section_handles[row];
    if draws.count == 0u || draws.offset >= arrayLength(&slot_owners) {
        return;
    }
    let owner = slot_owners[draws.offset];
    if owner == 0u || owner > arrayLength(&transforms) {
        return;
    }
    place_instance(row, placement_of(owner - 1u));
}

@compute @workgroup_size(1)
fn cs_moved_finish() {
    atomicStore(&moved_new[1], atomicLoad(&moved_new[0]));
    carry_args[0] = (moved_prev[1] + 63u) / 64u;
    carry_args[1] = 1u;
    carry_args[2] = 1u;
    carry_args[4] = (atomicLoad(&moved_new[1]) + 63u) / 64u;
    carry_args[5] = 1u;
    carry_args[6] = 1u;
}

@compute @workgroup_size(64)
fn cs_moved_carry(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= moved_prev[1] {
        return;
    }
    let slot = moved_prev[2u + gid.x];
    if slot >= arrayLength(&stamp) || stamp[slot] == u.run {
        return;
    }
    objects_out[slot].prev_transform = objects_out[slot].transform;
    push_slot(slot);
}
