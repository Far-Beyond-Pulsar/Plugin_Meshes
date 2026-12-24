// What the meshes let through along a ray (helio-mesh-api
// `RAY_OCCLUSION_SNIPPET`, `//!use mesh_ray_occlusion`, with
// `//!use frame_ray_stream`, `//!use mesh_ray_rows`, `//!use mesh_ray_surface`
// and `//!use mesh_ray_cut_out`): the one shadow ray against the frame's TLAS.
// The meshes' tracer answers occlusion streams with it, and a pass that lights
// points no stream row stands for (a glass layer's fragment, a froxel of fog)
// asks it inline. The reader declares, besides `mesh_ray_surface`'s storage:
//   acc_struct: acceleration_structure   (`RenderEnvironment::tlas`)
//   space_groups: array<u32>             (`helio_mesh_api::RAY_SPACE_GROUPS`)
// (`helio_mesh_api::RayOccluders` binds them all) and enables
// `wgpu_ray_query`, which only a module's own source can.

// Ray flags: every candidate to the any-hit loop; an occlusion ray ends at
// its first opaque hit.
const MESH_RAY_FORCE_NON_OPAQUE: u32 = 0x02u;
const MESH_RAY_FIRST_HIT: u32 = 0x04u;

// Candidates one ray looks at, at most: the loop's length is the scene's
// otherwise (every canopy volume and sheet along the ray), and a driver resets
// the device on a dispatch that runs too long. A ray that meets more is
// stopped there and says so (`MeshRayThrough::cut`).
const MESH_RAY_CANDIDATES: u32 = 1024u;
const_assert MESH_RAY_CANDIDATES > MAX_CUT_OUTS;

// How ray `ray` queries the TLAS: x its cull mask (0: nothing of the meshes
// in its space), y 1 where its candidates are tested by space.
fn mesh_ray_cull(ray: SceneRay) -> vec2<u32> {
    let space = scene_ray_space(ray);
    let slot = min(max(space, 1u) - 1u, arrayLength(&space_groups) - 1u);
    return ray_space_cull(scene_ray_mask(ray), space, space_groups[slot]);
}

// Whether candidate row `i` is of another coordinate space than `ray`'s.
fn mesh_ray_other_space(ray: SceneRay, i: u32) -> bool {
    return i >= arrayLength(&instances) || ray_instance_space(instances[i]) + 1u != scene_ray_space(ray);
}

// The normals of the triangle hit `c` met along unit `dir`, and whether it
// met a back (`mesh_ray_normals`).
fn mesh_ray_hit_normals(c: RayIntersection, dir: vec3<f32>) -> MeshRayNormals {
    let instance = instances[ray_row(c)];
    let t = ray_triangle(instance, c.primitive_index);
    let p0 = c.object_to_world * vec4<f32>(t.corners[0], 1.0);
    let p1 = c.object_to_world * vec4<f32>(t.corners[1], 1.0);
    let p2 = c.object_to_world * vec4<f32>(t.corners[2], 1.0);
    let w = c.world_to_object;
    let local = mesh_ray_outside(t, vec3<f32>(1.0 - c.barycentrics.x - c.barycentrics.y, c.barycentrics));
    return mesh_ray_normals(instance, cross(p1 - p0, p2 - p0), vec3<f32>(dot(w[0], local), dot(w[1], local), dot(w[2], local)), dir);
}

// Whether hit `c` along unit `dir` is the traced stand-in of the drawn
// surface the ray leaves. Rays may trace a simplified copy of what the raster
// draws (`RayInstance::error`), and where the copy's face lies in front of the
// drawn one, a ray leaving the drawn one starts behind it and meets its back.
// From outside a solid a back is met only past its front, so a back whose
// plane is no farther from the origin than the copy may be off is that face.
// A two-sided surface has no back to tell its own copy from a neighbour by:
// its hits are kept.
fn mesh_ray_leaves(c: RayIntersection, dir: vec3<f32>) -> bool {
    let row = ray_row(c);
    if row >= arrayLength(&instances) || instances[row].error <= 0.0 { return false; }
    let m = c.object_to_world;
    let error = instances[row].error * max(length(m[0]), max(length(m[1]), length(m[2])));
    let met = mesh_ray_hit_normals(c, dir);
    return met.inside && c.t * abs(dot(met.face, dir)) <= error;
}

// The share of light that gets along a ray past the meshes, and how far along
// it was stopped (the ray's length where it was not); `cut`: a bound stopped
// it (`MESH_RAY_CANDIDATES`, `MAX_CUT_OUTS`), not a surface.
struct MeshRayThrough {
    through: vec3<f32>,
    t: f32,
    cut: bool,
    // An opaque hit was the stand-in of the surface the ray leaves.
    left: bool,
}

// None past an opaque mesh or a cut-out's surface (from either side:
// `cut_out_shadow`), tinted by each sheet it crosses (its candidates;
// traversal order does not matter for a product). A ray tested by space
// passes rows of another space, and its forced opaque triangles (no
// transmission) stop it. Coarse volumes dim only a ray that asks for them
// (`RAY_MASK_VOLUMES`): the TLAS mask has no bit left for them, and they are
// candidates (sheets) anyway. `cull` is `mesh_ray_cull(ray)`.
fn mesh_ray_through(ray: SceneRay, seed: u32, cull: vec2<u32>) -> MeshRayThrough {
    return mesh_ray_query(ray, seed, cull, cull.y != 0u, false);
}

// `mesh_ray_through` for a ray leaving a drawn surface
// (`SCENE_ORIGIN_SURFACE`): it passes that surface's own stand-in
// (`mesh_ray_leaves`). The hardware's first opaque hit answers most rays; one
// it stops at the stand-in is traced again with every candidate tested, as
// the first hit need not be the nearest.
fn mesh_ray_through_leaving(ray: SceneRay, seed: u32, cull: vec2<u32>) -> MeshRayThrough {
    let first = mesh_ray_query(ray, seed, cull, cull.y != 0u, true);
    if !first.left { return first; }
    return mesh_ray_query(ray, seed, cull, true, true);
}

// One query of `mesh_ray_through`: `tested`, opaque triangles are candidates
// too; `leaves`, the ray leaves a drawn surface.
fn mesh_ray_query(ray: SceneRay, seed: u32, cull: vec2<u32>, tested: bool, leaves: bool) -> MeshRayThrough {
    let by_space = cull.y != 0u;
    let volumes = (scene_ray_mask(ray) & RAY_MASK_VOLUMES) != 0u;
    var q: ray_query;
    rayQueryInitialize(&q, acc_struct, RayDesc(MESH_RAY_FIRST_HIT | select(0u, MESH_RAY_FORCE_NON_OPAQUE, tested), cull.x, 0.0, ray.t_max, ray.origin, ray.dir));
    var through = vec3<f32>(1.0);
    var cut_outs = 0u;
    var candidates = 0u;
    while rayQueryProceed(&q) {
        let sheet = rayQueryGetCandidateIntersection(&q);
        candidates++;
        if candidates > MESH_RAY_CANDIDATES {
            rayQueryTerminate(&q);
            return MeshRayThrough(vec3<f32>(0.0), sheet.t, true, false);
        }
        let row = ray_row(sheet);
        if by_space && mesh_ray_other_space(ray, row) { continue; }
        if leaves && mesh_ray_leaves(sheet, ray.dir) { continue; }
        if is_cut_out(row) {
            cut_outs++;
            if cut_outs <= MAX_CUT_OUTS && !cut_out_shadow(sheet, ray.dir, scene_ray_footprint(ray, sheet.t), seed) { continue; }
            rayQueryTerminate(&q);
            return MeshRayThrough(vec3<f32>(0.0), sheet.t, cut_outs > MAX_CUT_OUTS, false);
        }
        let known = row < arrayLength(&instances);
        if !volumes && known && (instances[row].flags & RAY_INSTANCE_VOLUME) != 0u { continue; }
        through *= select(vec3<f32>(0.0), instances[row].transmission.rgb, known);
        if all(through <= vec3<f32>(0.0)) {
            rayQueryTerminate(&q);
            return MeshRayThrough(vec3<f32>(0.0), sheet.t, false, false);
        }
    }
    let committed = rayQueryGetCommittedIntersection(&q);
    if committed.kind != RAY_QUERY_INTERSECTION_NONE {
        return MeshRayThrough(vec3<f32>(0.0), committed.t, false, leaves && mesh_ray_leaves(committed, ray.dir));
    }
    return MeshRayThrough(through, ray.t_max, false, false);
}
