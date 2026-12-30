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
// otherwise (every cut-out and sheet along the ray), and a driver resets
// the device on a dispatch that runs too long. A ray that meets more is
// stopped there and says so (`MeshRayThrough::cut`).
const MESH_RAY_CANDIDATES: u32 = 1024u;
// Light below this share of what a ray set out with is none: half a step of the
// 10 bits an occlusion row holds (`scene_occlusion_at`).
const MESH_RAY_NONE: f32 = 1.0 / 2048.0;
const_assert MESH_RAY_CANDIDATES > MAX_CUT_OUTS;

// Times a ray starts again past its own surface's copy, at most: a mesh of
// several shells (a stone course on a wall) stands over one place more than
// once.
const MESH_RAY_RESTARTS: u32 = 3u;

// How far along a ray the copy of the surface it leaves is looked for, in
// errors of the copy: down to 2 degrees from the triangle. A longer hit is
// something in the way whatever plane it lies in, and costs no vertex reads.
const MESH_RAY_COPY_REACH: f32 = 32.0;
// The same of a plant's card, whose plane reaches past the plant: a ray that
// left the plant met its cards within the plant's width.
const MESH_RAY_CARD_REACH: f32 = 2.0;

// `drawn` of a ray that leaves no drawn surface.
const MESH_RAY_LEAVES_NONE: f32 = -1.0;

// Whether `hit` is on the simplified copy of the very surface `ray` leaves: the
// ray goes out through the hit's triangle from behind, and that triangle,
// extended, passes within the error between the two of the ray's origin. A
// triangle met from its front is something in the way however near its plane:
// the floor, for a ray from the foot of a wall. A cut-out or a sheet (a leaf, a
// pane) is thin and left from either side, so its copy is passed both ways. The
// error is the copy's own (`RayInstance::copy_error`) and, where the ray leaves a
// drawn surface that is a cut (`RAY_INSTANCE_CUT`), the cut's: `drawn` times the
// ray's footprint there (what the tracer publishes, `RAY_DRAWN_ERROR`). Neither
// surface can say more about that place than that a surface is there, which the
// ray's origin already says. A plant is drawn as its leaves and traced as cards
// (`RAY_INSTANCE_CARD`) that error, its width, apart: only a ray that leaves a
// drawn surface may have left the plant, any other meets its cards. In object space, where the copy's error holds
// however the instance is scaled.
fn mesh_ray_own_copy(ray: SceneRay, hit: RayIntersection, drawn: f32) -> bool {
    let row = ray_row(hit);
    if row >= arrayLength(&instances) { return false; }
    let card = (instances[row].flags & RAY_INSTANCE_CARD) != 0u;
    if card && drawn < 0.0 { return false; }
    let way = hit.world_to_object * vec4<f32>(ray.dir * hit.t, 0.0);
    var error = instances[row].copy_error;
    if (instances[row].flags & RAY_INSTANCE_CUT) != 0u {
        error += max(drawn, 0.0) * scene_ray_width(ray) * length(way) / max(hit.t, 1e-6);
    }
    if error <= 0.0 { return false; }
    let reach = select(MESH_RAY_COPY_REACH, MESH_RAY_CARD_REACH, card) * error;
    if dot(way, way) > reach * reach { return false; }
    let corners = ray_triangle(instances[row], hit.primitive_index).corners;
    let n = cross(corners[1] - corners[0], corners[2] - corners[0]);
    let off = dot(way, n);
    let thin = is_cut_out(row) || any(instances[row].transmission > vec3<f32>(0.0));
    return (off > 0.0 || thin) && off * off <= error * error * dot(n, n);
}

// Where a ray that met its own surface's copy at `t` starts again.
fn mesh_ray_past(t: f32) -> f32 {
    return t + max(1e-4, t * 1e-5);
}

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

// The share of light that gets along a ray past the meshes, and how far along
// it was stopped (the ray's length where it was not); `cut`: a bound stopped
// it (`MESH_RAY_CANDIDATES`), not a surface.
struct MeshRayThrough {
    through: vec3<f32>,
    t: f32,
    cut: bool,
}

// None past an opaque mesh or a cut-out's surface (from either side:
// `cut_out_shadow`; past MAX_CUT_OUTS of them, dimmed by what each covers on
// average), tinted by each sheet it crosses (its candidates;
// traversal order does not matter for a product). A ray tested by space
// passes rows of another space, and its forced opaque triangles (no
// transmission) stop it. `cull` is `mesh_ray_cull(ray)`.
fn mesh_ray_through(ray: SceneRay, seed: u32, cull: vec2<u32>) -> MeshRayThrough {
    return mesh_ray_through_from(ray, seed, cull, MESH_RAY_LEAVES_NONE);
}

// The same for a ray that leaves a drawn surface, which may be `drawn` of the
// ray's footprints off its mesh (`mesh_ray_own_copy`), or that leaves none
// (`MESH_RAY_LEAVES_NONE`).
fn mesh_ray_through_from(ray: SceneRay, seed: u32, cull: vec2<u32>, drawn: f32) -> MeshRayThrough {
    var candidates = 0u;
    var start = 0.0;
    var got = MeshRayThrough(vec3<f32>(0.0), ray.t_max, false);
    for (var restart = 0u; restart <= MESH_RAY_RESTARTS; restart++) {
        let own = mesh_ray_attempt(ray, seed, cull, drawn, start, &candidates, &got);
        if !own { return got; }
        // Opaque triangles commit without asking, so the ray goes on past it.
        // What it met before is met again or lies within the copy's error.
        start = mesh_ray_past(got.t);
        if start >= ray.t_max { return MeshRayThrough(got.through, ray.t_max, false); }
    }
    return MeshRayThrough(vec3<f32>(0.0), got.t, false);
}

// The ray from `start` on, into `got`; whether what stopped it is the copy of the surface it leaves
// (then `through` is of what it met until there). `candidates` counts on. A query of its own each
// time: one that is begun again is one more thing a driver can get wrong.
fn mesh_ray_attempt(ray: SceneRay, seed: u32, cull: vec2<u32>, drawn: f32, start: f32, candidates: ptr<function, u32>, got: ptr<function, MeshRayThrough>) -> bool {
    let by_space = cull.y != 0u;
    var q: ray_query;
    rayQueryInitialize(&q, acc_struct, RayDesc(MESH_RAY_FIRST_HIT | select(0u, MESH_RAY_FORCE_NON_OPAQUE, by_space), cull.x, start, ray.t_max, ray.origin, ray.dir));
    var through = vec3<f32>(1.0);
    var cut_outs = 0u;
    while rayQueryProceed(&q) {
        let sheet = rayQueryGetCandidateIntersection(&q);
        *candidates += 1u;
        if *candidates > MESH_RAY_CANDIDATES {
            rayQueryTerminate(&q);
            *got = MeshRayThrough(vec3<f32>(0.0), sheet.t, true);
            return false;
        }
        let row = ray_row(sheet);
        if by_space && mesh_ray_other_space(ray, row) { continue; }
        if mesh_ray_own_copy(ray, sheet, drawn) { continue; }
        if is_cut_out(row) {
            cut_outs++;
            if cut_outs <= MAX_CUT_OUTS {
                if !cut_out_shadow(sheet, ray.dir, scene_ray_footprint(ray, sheet.t), seed) { continue; }
            } else {
                through *= 1.0 - cut_out_mean(row);
                if any(through > vec3<f32>(MESH_RAY_NONE)) { continue; }
            }
            rayQueryTerminate(&q);
            *got = MeshRayThrough(vec3<f32>(0.0), sheet.t, false);
            return false;
        }
        let known = row < arrayLength(&instances);
        through *= select(vec3<f32>(0.0), instances[row].transmission.rgb, known);
        if all(through <= vec3<f32>(0.0)) {
            rayQueryTerminate(&q);
            *got = MeshRayThrough(vec3<f32>(0.0), sheet.t, false);
            return false;
        }
    }
    let committed = rayQueryGetCommittedIntersection(&q);
    if committed.kind == RAY_QUERY_INTERSECTION_NONE {
        *got = MeshRayThrough(through, ray.t_max, false);
        return false;
    }
    if !mesh_ray_own_copy(ray, committed, drawn) {
        *got = MeshRayThrough(vec3<f32>(0.0), committed.t, false);
        return false;
    }
    *got = MeshRayThrough(through, committed.t, false);
    return true;
}
