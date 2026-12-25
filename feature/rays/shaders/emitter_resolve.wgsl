//!use frame_ray_stream
//!use frame_surface
//!use frame_ray_surface
//!use frame_hash
//!use frame_light_samples
//!use frame_light_records
//!use frame_light_bottom
//!use mesh_ray_rows
//!use mesh_vertex_decode
//!use mesh_emitter_math
//!use material_row

// Exact textured emission resolve (`helio_pass_mesh_rays::emitters::EmitterResolvePass`):
// for every row of a `LightBatch` whose sample names this sampler, replaces
// the triangle's mean emission (`tri_records`) with the material's exact
// emission shaded by `MeshHitSurfaces`. A shape of constant emission
// (`RAY_INSTANCE_CONSTANT_EMISSION`) traces no point: apply reads its row.

struct Params {
    info: vec4<u32>,
}

const RESOLVE_TRACER: u32 = 1u;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> emitters: array<RayEmitter>;
@group(0) @binding(2) var<storage, read> shapes: array<RayEmitterShape>;
@group(0) @binding(3) var<storage, read> trees: array<EmitterTree>;
@group(0) @binding(4) var<storage, read> bottom_infos: array<u32>;
@group(0) @binding(5) var<storage, read> light_bottom_nodes: array<LightTreeNode>;
@group(0) @binding(6) var<storage, read> light_bottom_leaves: array<u32>;
@group(0) @binding(7) var<storage, read> vertices: array<u32>;
@group(0) @binding(8) var<storage, read> indices: array<u32>;
@group(0) @binding(9) var<storage, read> header: RayStreamHeader;
@group(0) @binding(10) var<storage, read> queries: array<LightQuery>;
@group(0) @binding(11) var<storage, read_write> samples: array<LightSample>;
@group(0) @binding(12) var<storage, read_write> resolve_rays: array<SceneRay>;
@group(0) @binding(13) var<storage, read_write> resolve_hits: array<SceneHit>;
@group(0) @binding(14) var<storage, read> resolve_surfaces: array<SceneSurface>;
@group(0) @binding(15) var<storage, read> tri_records: array<LightRecord>;
@group(0) @binding(16) var<storage, read> materials: array<GpuMaterial>;

@compute @workgroup_size(RAY_STREAM_GROUP)
fn emitter_resolve_prep(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = ray_stream_row(id);
    if i >= header.count { return; }
    resolve_hits[i] = SceneHit(0.0, 0u, 0u, 0u);
    let s = samples[i];
    if light_id_sampler(s.light) != params.info.x { return; }
    let e = light_id_local(s.light);
    let p = placed(e);
    if !p.found { return; }
    if (p.shape.flags & RAY_INSTANCE_CONSTANT_EMISSION) != 0u { return; }
    let ep = emitter_point_of(s.point, p.shape.triangles);
    if ep.t >= p.shape.triangles { return; }
    let tri = frame_triangle(p, ep.t);
    let y = tri.corners[0] * ep.b.x + tri.corners[1] * ep.b.y + tri.corners[2] * ep.b.z;
    let gap = y - queries[i].position;
    let d = length(gap);
    if !(d > 0.0) { return; }
    let L = gap / d;
    resolve_rays[i] = SceneRay(queries[i].position, d, L, scene_ray_cone(0.0, 0.0, RAY_MASK_ALL));
    resolve_hits[i] = scene_nearest(RESOLVE_TRACER, d, false, e, ep.t, pack2x16unorm(ep.b.yz));
}

// Row `i`'s sample `s` of emitter `p`'s triangle `tri_index`, with the
// material's exact emission there.
fn resolve_apply_row(i: u32, s: LightSample, p: Placed, tri_index: u32, exact_emission: vec3<f32>) {
    let tri = frame_triangle(p, tri_index);
    let record = tri_records[p.tree.record_base + tri_index];
    let mean = emitter_mean_emission(record, p, tri).x;
    if !(mean > 0.0) || !any(exact_emission > vec3<f32>(0.0)) {
        samples[i] = LightSample(vec3<f32>(0.0), 0.0, 0u, 0.0, 0u, 0u);
        return;
    }
    samples[i].radiance = exact_emission * (s.radiance.x / mean);
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn emitter_resolve_apply(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = ray_stream_row(id);
    if i >= header.count { return; }
    let s = samples[i];
    if light_id_sampler(s.light) != params.info.x { return; }
    let p = placed(light_id_local(s.light));
    if p.found && (p.shape.flags & RAY_INSTANCE_CONSTANT_EMISSION) != 0u {
        // As `emitter_resolve_prep` chooses the point, and the hit's surface
        // would round its emission.
        let ep = emitter_point_of(s.point, p.shape.triangles);
        if ep.t >= p.shape.triangles { return; }
        let tri = frame_triangle(p, ep.t);
        let y = tri.corners[0] * ep.b.x + tri.corners[1] * ep.b.y + tri.corners[2] * ep.b.z;
        if !(length(y - queries[i].position) > 0.0) { return; }
        var emissive = vec3<f32>(0.0);
        if p.shape.material < arrayLength(&materials) {
            let row = materials[p.shape.material].emissive;
            emissive = row.rgb * row.w;
        }
        resolve_apply_row(i, s, p, ep.t, scene_unpack_radiance(scene_pack_radiance(emissive)));
        return;
    }
    let hit = resolve_hits[i];
    if hit.t <= 0.0 { return; }
    if !p.found || hit.b >= p.shape.triangles {
        samples[i] = LightSample(vec3<f32>(0.0), 0.0, 0u, 0.0, 0u, 0u);
        return;
    }
    resolve_apply_row(i, s, p, hit.b, scene_surface_unpack(resolve_surfaces[i]).emissive);
}
