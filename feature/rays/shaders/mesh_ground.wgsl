//!use frame_ray_stream
//!use mesh_ray_rows
//!use mesh_ray_surface
//!use helio_foliage_ground
enable wgpu_ray_query;
// The meshes' answer to foliage placement's ground queries
// (`helio_foliage_api::ground`): each query is a segment from `start` down
// `-up` for `length` metres, traced against the frame's TLAS. Only rows
// flagged `RAY_INSTANCE_GROUND` (the static mesh component's
// `foliage_ground`) are confirmed, so a blade lands on the terrain mesh
// under a tree, never on its crown. A hit gives the distance, the mesh's
// smooth normal turned to the query's up, ground id 0 and no colour (the
// blade keeps its type's); no ground along the segment gives a miss.
//
// One thread a query, an indirect dispatch over placement's header
// (`GROUND_ARGS`). Every candidate goes to the any-hit loop (the ground test
// is per row), which the segment's few metres keep short.

@group(0) @binding(0) var<storage, read> queries: array<GroundQuery>;
@group(0) @binding(1) var<storage, read_write> ground_hits: array<GroundHit>;
@group(0) @binding(2) var<storage, read> args: GroundArgs;
@group(0) @binding(3) var acc_struct: acceleration_structure;
@group(0) @binding(4) var<storage, read> instances: array<RayInstance>;
@group(0) @binding(5) var<storage, read> vertices: array<u32>;
@group(0) @binding(6) var<storage, read> indices: array<u32>;
@group(0) @binding(7) var<storage, read> proxy_vertices: array<f32>;
@group(0) @binding(8) var<storage, read> proxy_indices: array<u32>;
@group(0) @binding(9) var<storage, read> skinned_vertices: array<u32>;

// The world's casters, both classes (`helio_mesh_api::ray_instance_mask(0, _)`).
const GROUND_CULL_MASK: u32 = 0x03u;
const FORCE_NON_OPAQUE: u32 = 0x02u;

fn ground_row(c: RayIntersection) -> u32 {
    return c.instance_custom_data + c.geometry_index;
}

fn is_ground(i: u32) -> bool {
    return i < arrayLength(&instances)
        && (instances[i].flags & RAY_INSTANCE_GROUND) != 0u
        && ray_instance_space(instances[i]) == 0u;
}

// `helio_foliage_api::pack_octahedral`.
fn pack_ground_normal(n_in: vec3<f32>) -> u32 {
    let n = n_in / max(abs(n_in.x) + abs(n_in.y) + abs(n_in.z), 1e-20);
    var p = n.xy;
    if n.z < 0.0 {
        p = (vec2<f32>(1.0) - abs(p.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0));
    }
    return pack2x16snorm(p);
}

@compute @workgroup_size(64)
fn mesh_ground(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= args.count || id.x >= arrayLength(&queries) || id.x >= arrayLength(&ground_hits) {
        return;
    }
    let q = queries[id.x];
    let up = normalize(q.up);
    if !(q.length > 0.0) {
        ground_hits[id.x] = ground_miss();
        return;
    }
    var rq: ray_query;
    rayQueryInitialize(&rq, acc_struct, RayDesc(FORCE_NON_OPAQUE, GROUND_CULL_MASK, 0.0, q.length, q.start, -up));
    while rayQueryProceed(&rq) {
        let candidate = rayQueryGetCandidateIntersection(&rq);
        if candidate.kind == RAY_QUERY_INTERSECTION_TRIANGLE && is_ground(ground_row(candidate)) {
            rayQueryConfirmIntersection(&rq);
        }
    }
    let c = rayQueryGetCommittedIntersection(&rq);
    if c.kind == RAY_QUERY_INTERSECTION_NONE {
        ground_hits[id.x] = ground_miss();
        return;
    }
    let row = instances[ground_row(c)];
    let t = ray_triangle(row, c.primitive_index);
    let b = vec3<f32>(1.0 - c.barycentrics.x - c.barycentrics.y, c.barycentrics.x, c.barycentrics.y);
    // Object to frame by the inverse transpose: the world-to-object matrix's
    // rotation part, transposed.
    let w2o = mat3x3<f32>(c.world_to_object[0], c.world_to_object[1], c.world_to_object[2]);
    var n = transpose(w2o) * mesh_ray_outside(t, b);
    if dot(n, n) < 1e-24 {
        n = up;
    }
    n = normalize(n);
    if dot(n, up) < 0.0 {
        n = -n;
    }
    var hit: GroundHit;
    hit.distance = bitcast<u32>(c.t);
    hit.normal = pack_ground_normal(n);
    hit.ground = 0u;
    hit.colour = 0u;
    ground_hits[id.x] = hit;
}
