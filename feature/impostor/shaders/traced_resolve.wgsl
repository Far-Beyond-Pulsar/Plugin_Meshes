//!use helio_prelude
//!use mesh_draw_rows
//!use mesh_representation_rows
//!use mesh_traced_shadows
//!use frame_hash
//!use frame_ray_stream
//!use frame_light_samples
// The traced shadow term to the occluders' sun visibility
// (`directional_visibility`: rgb the share of the sun's light that arrives, a 1
// where it holds a term): a pixel with little history takes its neighbours' on the
// same surface, and what an occluder before this one published for the same
// sun multiplies in. The term is one layer, the sun's, with the sun's light
// listed beside it (`directional_visibility_lights`: count, three pad words,
// then one light id a layer).

struct ResolveParams {
    size: vec2<u32>,
    // History at which a pixel stands alone.
    settled: f32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: ResolveParams;
@group(0) @binding(1) var<storage, read> traced_sun: MeshTracedSun;
@group(0) @binding(2) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(3) var scene_depth: texture_depth_2d;
@group(0) @binding(4) var scene_normal: texture_2d<u32>;
@group(0) @binding(5) var history: texture_2d<u32>;
@group(0) @binding(6) var prior: texture_2d_array<f32>;
@group(0) @binding(7) var visibility: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(8) var<storage, read_write> sun_list: array<u32>;
// The lights `prior`'s layers are for; none listed where no occluder came
// before.
@group(0) @binding(9) var<storage, read> prior_list: array<u32>;

fn surface_point(pixel: vec2<i32>, depth: f32) -> vec3<f32> {
    let uv = (vec2<f32>(pixel) + 0.5) / vec2<f32>(params.size);
    let h = cameras[0].view_proj_inv * vec4<f32>(helio_uv_to_ndc(uv), depth, 1.0);
    return h.xyz / h.w;
}

@compute @workgroup_size(8, 8)
fn resolve(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= params.size) { return; }
    let at = vec2<i32>(id.xy);
    let row_id = traced_sun.cascades.y;
    let traces = traced_sun.toward.w >= 0.5;
    let before_id = select(0u, prior_list[4], prior_list[0] != 0u);
    if all(id.xy == vec2<u32>(0u)) {
        let own_id = select(0u, (row_id - 1u) | 0x80000000u, row_id != 0u);
        let named = select(before_id, own_id, traces);
        sun_list[0] = select(0u, 1u, named != 0u);
        sun_list[4] = named;
    }
    // Nothing traced this frame (no sun, or no caster has an atlas): the term
    // an earlier occluder published goes on unchanged, so the frame's sun
    // shadows are what they would be without this tracer.
    if !traces {
        let unoccluded = vec4<f32>(1.0, 1.0, 1.0, 0.0);
        textureStore(visibility, at, 0, select(unoccluded, textureLoad(prior, at, 0, 0), before_id != 0u));
        return;
    }
    let depth = textureLoad(scene_depth, at, 0);
    let held = unpack2x16float(textureLoad(history, at, 0).x);
    var value = held.x;
    if !helio_is_sky(depth) && held.y > 0.0 && held.y < params.settled {
        let point = surface_point(at, depth);
        let normal = helio_gbuffer_normal(textureLoad(scene_normal, at, 0));
        let near = 0.02 * distance(point, cameras[0].position_near.xyz) + 0.05;
        var sum = held.x * held.y;
        var weight = held.y;
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let q = at + vec2<i32>(x, y);
                if (x == 0 && y == 0) || any(q < vec2<i32>(0)) || any(q >= vec2<i32>(params.size)) { continue; }
                let other = unpack2x16float(textureLoad(history, q, 0).x);
                let d = textureLoad(scene_depth, q, 0);
                if other.y <= 0.0 || helio_is_sky(d) { continue; }
                if abs(dot(surface_point(q, d) - point, normal)) > near || dot(helio_gbuffer_normal(textureLoad(scene_normal, q, 0)), normal) < 0.5 { continue; }
                let w = 0.5 * other.y;
                sum += other.x * w;
                weight += w;
            }
        }
        value = sum / weight;
    }
    var arrives = vec3<f32>(value);
    if before_id != 0u && light_id_local(before_id) + 1u == row_id {
        let before = textureLoad(prior, at, 0, 0);
        if before.a > 0.5 { arrives *= saturate(before.rgb); }
    }
    textureStore(visibility, at, 0, vec4<f32>(arrives, 1.0));
}
