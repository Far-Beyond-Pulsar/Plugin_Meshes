//!use frame_ray_stream
//!use mesh_ray_rows
//!use mesh_vertex_decode
//!use mesh_ray_surface
//!use frame_hash
//!use mesh_ray_cut_out
enable wgpu_ray_query;
// The meshes' tracer of a ray stream (`helio_frame_api::rays::stream`,
// crate docs): each ray queries the frame's TLAS from its origin up to the
// nearest hit its row already holds (another tracer's), with its caster
// mask and its coordinate space's mask group (`ray_space_cull`). Opaque
// triangles commit. Thin transmitting sheets (glass: non-opaque in their
// BLAS, `RayInstance::transmission`) are passed by nearest-hit rays and tint
// occlusion rays. Cut-outs (`RAY_INSTANCE_MASKED`: alpha-tested materials,
// non-opaque too) stop a ray only where their alpha says the surface is
// (`cut_out_surface`; occlusion rays from either side, `cut_out_shadow`).
//
// A ray restricted to a coordinate space whose mask group other spaces
// share (`RAY_SPACE_SHARED`: more traced spaces than the mask has groups) is
// traced with every candidate forced to the any-hit loop, where a row of
// another space (`ray_instance_space`) is passed; every other ray keeps the
// hardware's opaque path.
//
// A nearest-hit ray the meshes stop writes its hit (`mesh_rays_nearest`);
// once every tracer traced, the surface passes (`mesh_hit_surface.wgsl`)
// evaluate the material of the hits that stayed the meshes'.
//
// The ray is traced from its origin exactly (`t` from 0): offsetting an
// origin off the surface it leaves is the consumer's, which knows that
// surface.

@group(0) @binding(0) var<storage, read> header: RayStreamHeader;
@group(0) @binding(1) var<storage, read> rays: array<SceneRay>;
@group(0) @binding(2) var<storage, read_write> hits: array<SceneHit>;
@group(0) @binding(3) var<uniform> trace: MeshRayFrame;
@group(0) @binding(4) var acc_struct: acceleration_structure;
// The meshes' surfaces (`mesh_ray_surface`, helio-mesh-api): their
// instance rows by TLAS instance, the scene's mesh pools (`PackedVertex`
// words, mesh-local indices) and the proxy pool.
@group(0) @binding(5) var<storage, read> instances: array<RayInstance>;
@group(0) @binding(6) var<storage, read> vertices: array<u32>;
@group(0) @binding(7) var<storage, read> indices: array<u32>;
@group(0) @binding(8) var<storage, read> proxy_vertices: array<f32>;
@group(0) @binding(9) var<storage, read> proxy_indices: array<u32>;
// The skin cache (`helio_mesh_api::RAY_SKINNED_VERTICES`, `SkinnedVertex`
// words): skinned instances' corners and normals.
@group(0) @binding(11) var<storage, read> skinned_vertices: array<u32>;
// The coordinate spaces' mask groups (`helio_mesh_api::RAY_SPACE_GROUPS`).
@group(0) @binding(12) var<storage, read> space_groups: array<u32>;
// Group 1: the material rows and the texture table for cut-outs' alpha
// (`helio_mats::vg_alpha`, spliced in before this file, from binding 1).

struct MeshRayFrame {
    // x: this frame's seed, y: this tracer's id in the stream's hits.
    info: vec4<u32>,
}

// Ray flags: every candidate to the any-hit loop; an occlusion ray ends at
// its first opaque hit. (`MAX_CUT_OUTS`, `ray_row`, `is_cut_out`, `hash`,
// `cut_out_surface` and `cut_out_shadow` are the meshes api's
// `mesh_ray_cut_out`.)
const FORCE_NON_OPAQUE: u32 = 0x02u;
const FIRST_HIT: u32 = 0x04u;

// Whether row `i` lets light through (a sheet) rather than stopping it.
fn is_sheet(i: u32) -> bool {
    return i < arrayLength(&instances) && any(instances[i].transmission > vec3<f32>(0.0));
}

// How ray `ray` queries the TLAS: x its cull mask (0: nothing of the meshes
// in its space), y 1 where its candidates are tested by space.
fn ray_cull(ray: SceneRay) -> vec2<u32> {
    let space = scene_ray_space(ray);
    let slot = min(max(space, 1u) - 1u, arrayLength(&space_groups) - 1u);
    return ray_space_cull(scene_ray_mask(ray), space, space_groups[slot]);
}

// Whether candidate row `i` is of another coordinate space than `ray`'s.
fn other_space(ray: SceneRay, i: u32) -> bool {
    return i >= arrayLength(&instances) || ray_instance_space(instances[i]) + 1u != scene_ray_space(ray);
}


// Ray `index`'s seed this frame: the frame's, never the stream's, so two
// consumers' rays through one canopy draw independently of each other.
fn ray_seed(index: u32) -> u32 {
    return frame_hash(index ^ trace.info.x);
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn mesh_rays_nearest(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= header.count || row >= arrayLength(&rays) { return; }
    let ray = rays[row];
    if ray.t_max <= 0.0 { return; }
    let cull = ray_cull(ray);
    if cull.x == 0u { return; }
    let by_space = cull.y != 0u;
    let reach = scene_hit_reach(ray, hits[row]);
    let seed = ray_seed(row);
    // Sheets are candidates, never confirmed: nearest-hit rays see through
    // glass. Cut-outs are confirmed where their surface is; a ray tested by
    // space confirms an opaque triangle of its own space and passes others.
    var q: ray_query;
    rayQueryInitialize(&q, acc_struct, RayDesc(select(0u, FORCE_NON_OPAQUE, by_space), cull.x, 0.0, reach, ray.origin, ray.dir));
    var cut_outs = 0u;
    while rayQueryProceed(&q) {
        let candidate = rayQueryGetCandidateIntersection(&q);
        let row = ray_row(candidate);
        if by_space && other_space(ray, row) { continue; }
        if !is_cut_out(row) {
            if by_space && !is_sheet(row) { rayQueryConfirmIntersection(&q); }
            continue;
        }
        cut_outs++;
        if cut_outs > MAX_CUT_OUTS || cut_out_surface(candidate, ray.dir, scene_ray_footprint(ray, candidate.t), seed) {
            rayQueryConfirmIntersection(&q);
        }
    }
    let c = rayQueryGetCommittedIntersection(&q);
    if c.kind == RAY_QUERY_INTERSECTION_NONE || ray_row(c) >= arrayLength(&instances) { return; }
    // A hit no nearer than the row's stays the row's (the query reaches up
    // to it, and a tie keeps the earlier tracer's).
    let held = hits[row];
    if held.t > 0.0 && c.t >= held.t { return; }
    // Its inside: the back of a single-sided surface (the ray starts in a
    // wall or a solid), as the surface pass orients it again.
    let instance = instances[ray_row(c)];
    let t = ray_triangle(instance, c.primitive_index);
    let p0 = c.object_to_world * vec4<f32>(t.corners[0], 1.0);
    let p1 = c.object_to_world * vec4<f32>(t.corners[1], 1.0);
    let p2 = c.object_to_world * vec4<f32>(t.corners[2], 1.0);
    let w = c.world_to_object;
    let local = mesh_ray_outside(t, vec3<f32>(1.0 - c.barycentrics.x - c.barycentrics.y, c.barycentrics));
    let inside = mesh_ray_normals(instance, cross(p1 - p0, p2 - p0), vec3<f32>(dot(w[0], local), dot(w[1], local), dot(w[2], local)), ray.dir).inside;
    // A hit at the origin itself is still a hit (t 0 means none).
    hits[row] = scene_nearest(trace.info.y, max(c.t, 1e-6), inside, ray_row(c), c.primitive_index, pack2x16unorm(c.barycentrics));
}

// The share of light that gets along `ray` (its whole length) past the
// meshes: none past an opaque mesh or a cut-out's surface, tinted by each
// sheet it crosses (its candidates; traversal order does not matter for a
// product). A ray tested by space passes rows of another space, and its
// forced opaque triangles (no transmission) stop it.
struct Transmittance {
    through: vec3<f32>,
    t: f32,
}

fn transmittance(ray: SceneRay, seed: u32, cull: vec2<u32>) -> Transmittance {
    let by_space = cull.y != 0u;
    var q: ray_query;
    rayQueryInitialize(&q, acc_struct, RayDesc(FIRST_HIT | select(0u, FORCE_NON_OPAQUE, by_space), cull.x, 0.0, ray.t_max, ray.origin, ray.dir));
    var through = vec3<f32>(1.0);
    var cut_outs = 0u;
    while rayQueryProceed(&q) {
        let sheet = rayQueryGetCandidateIntersection(&q);
        let row = ray_row(sheet);
        if by_space && other_space(ray, row) { continue; }
        if is_cut_out(row) {
            cut_outs++;
            // A shadow ray: a cut-out casts from both sides (`cut_out_shadow`).
            if cut_outs <= MAX_CUT_OUTS && !cut_out_shadow(sheet, ray.dir, scene_ray_footprint(ray, sheet.t), seed) { continue; }
            rayQueryTerminate(&q);
            return Transmittance(vec3<f32>(0.0), sheet.t);
        }
        through *= select(vec3<f32>(0.0), instances[row].transmission.rgb, row < arrayLength(&instances));
        if all(through <= vec3<f32>(0.0)) {
            rayQueryTerminate(&q);
            return Transmittance(vec3<f32>(0.0), sheet.t);
        }
    }
    let committed = rayQueryGetCommittedIntersection(&q);
    if committed.kind != RAY_QUERY_INTERSECTION_NONE {
        return Transmittance(vec3<f32>(0.0), committed.t);
    }
    return Transmittance(through, ray.t_max);
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn mesh_rays_occlusion(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= header.count || row >= arrayLength(&rays) { return; }
    let ray = rays[row];
    if ray.t_max <= 0.0 { return; }
    let held = hits[row];
    // Already blocked by another tracer: nothing left to stop.
    if held.t > 0.0 { return; }
    let cull = ray_cull(ray);
    if cull.x == 0u { return; }
    let res = transmittance(ray, ray_seed(row), cull);
    // Nothing of the meshes on the way: the row stays as it is.
    if all(res.through >= vec3<f32>(1.0)) { return; }
    hits[row] = scene_occlusion_at(held, res.through, res.t);
}
