// The ground of the traced scene (`//!use mesh_ray_ground`, with `mesh_ray_rows` and the frame's ray stream in front;
// the including module enables `wgpu_ray_query`): the rows flagged `RAY_INSTANCE_GROUND` (the static mesh component's
// `foliage_ground`) in the world's own space, so a query along a segment meets the terrain under a tree, never its
// crown. The reader binds `acc_struct: acceleration_structure` (the frame's TLAS) and
// `instances: array<RayInstance>` (`helio_mesh_api::RAY_INSTANCES`).

// The world's casters, both classes (`helio_mesh_api::ray_instance_mask(0, _)`).
const MESH_GROUND_CULL_MASK: u32 = 0x03u;
const MESH_GROUND_FORCE_NON_OPAQUE: u32 = 0x02u;

// The traced row of a candidate or committed intersection.
fn mesh_ground_row(c: RayIntersection) -> u32 {
    return c.instance_custom_data + c.geometry_index;
}

fn mesh_is_ground(i: u32) -> bool {
    return i < arrayLength(&instances)
        && (instances[i].flags & RAY_INSTANCE_GROUND) != 0u
        && ray_instance_space(instances[i]) == 0u;
}

// The nearest ground along `length` metres from `start` towards `direction` (unit): the committed intersection, its
// kind `RAY_QUERY_INTERSECTION_NONE` where there is none. Every candidate goes to the any-hit loop (the ground test
// is per row), which a short segment keeps short.
fn mesh_ground_hit(start: vec3<f32>, direction: vec3<f32>, length: f32) -> RayIntersection {
    var rq: ray_query;
    rayQueryInitialize(&rq, acc_struct, RayDesc(MESH_GROUND_FORCE_NON_OPAQUE, MESH_GROUND_CULL_MASK, 0.0, length, start, direction));
    while rayQueryProceed(&rq) {
        let candidate = rayQueryGetCandidateIntersection(&rq);
        if candidate.kind == RAY_QUERY_INTERSECTION_TRIANGLE && mesh_is_ground(mesh_ground_row(candidate)) {
            rayQueryConfirmIntersection(&rq);
        }
    }
    return rayQueryGetCommittedIntersection(&rq);
}
