// Where the object rows were last frame (`StaticObjectRow::prev_transform`),
// for whoever draws from the rows themselves and writes motion vectors
// (virtual geometry). A row's transform is last frame's until a join rewrites
// it, so the joins keep it; these kernels do the rest.
//
// - `cs_retire`, before a full join: every live row is taken down, its
//   transform kept as the previous one, relative to this frame's origin as the
//   previous projection is (a rigid frame's member stays relative to its
//   frame), and its generation in `index_count`.
//   The join takes the transform over when it places the same instance in the
//   slot again (`kept_transform`); a slot it leaves stays down.
// - `cs_settle`, a frame after a full join: nothing has moved since.
// - `cs_settle_moved`, a frame after a moved-owner join: the same for the
//   rows it moved, `[_, fresh, slot, ..]` of its list.

// `StaticObjectRow`: prepended (`helio_mesh_api::OBJECT_ROW_SNIPPET`).

@group(0) @binding(0) var<storage, read_write> objects: array<StaticObjectRow>;
@group(0) @binding(1) var<storage, read> moved: array<u32>;
// Last frame's world origin from this frame's.
@group(0) @binding(2) var<uniform> origin_from: vec4<f32>;

@compute @workgroup_size(256)
fn cs_retire(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if slot >= arrayLength(&objects) {
        return;
    }
    objects[slot].index_count = objects[slot].mesh_generation;
    objects[slot].mesh_generation = 0u;
    var before = objects[slot].transform;
    if instance_coordinate_space(objects[slot].flags) == 0u {
        for (var axis = 0u; axis < 3u; axis++) {
            before[3][axis] += origin_from[axis];
        }
    }
    objects[slot].prev_transform = before;
}

@compute @workgroup_size(256)
fn cs_settle(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x < arrayLength(&objects) {
        objects[gid.x].prev_transform = objects[gid.x].transform;
    }
}

@compute @workgroup_size(64)
fn cs_settle_moved(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= moved[1] {
        return;
    }
    let slot = moved[2u + gid.x];
    if slot < arrayLength(&objects) {
        objects[slot].prev_transform = objects[slot].transform;
    }
}
