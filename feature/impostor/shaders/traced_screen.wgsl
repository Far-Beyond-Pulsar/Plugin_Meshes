//!use helio_prelude
//!use mesh_draw_rows
//!use mesh_representation_rows
//!use mesh_traced_shadows
//!use frame_history
//!use light_list
//!use shadow_atlas
//!use shadow_lookup
// The traced sun shadows per pixel: from each surface of the G-buffer a ray
// towards the sun against the grid, averaged over frames where the pixel keeps
// its surface, and written as the occluders' sun visibility
// (`directional_visibility`). Comes after `impostor_views.wgsl`,
// `impostor_proxy.wgsl` and `traced_core.wgsl`.

struct ScreenParams {
    size: vec2<u32>,
    frame: u32,
    // 1: every pixel traces every frame; 2: one pixel of each 2x2 a frame,
    // the others keep their history.
    rate: u32,
    // A pixel's width a metre of distance.
    pixel: f32,
    // Receivers farther than this read no traced shadow (the cascades' end).
    reach: f32,
    // Frames the average reaches back over.
    history: f32,
    // 1: write the debug image.
    debug: u32,
    // How many of the sun's nearest cascades keep every caster.
    kept_cascades: u32,
    // The frame statistics' counters (`helio_core::stats`): lookups cut at a
    // bound (`impostors.traced_lookups_cut`), and the most march steps a pixel
    // took (`impostors.traced_pixel_steps_most`).
    cut_stat: u32,
    steps_stat: u32,
    _pad0: u32,
}

@group(1) @binding(0) var<uniform> params: ScreenParams;
@group(1) @binding(1) var<storage, read> cameras: array<Camera, 2>;
@group(1) @binding(2) var scene_depth: texture_depth_2d;
@group(1) @binding(3) var scene_normal: texture_2d<u32>;
@group(1) @binding(4) var history_where: texture_2d<f32>;
@group(1) @binding(5) var history_previous: texture_2d<u32>;
@group(1) @binding(6) var history_out: texture_storage_2d<r32uint, write>;
// x refs in the pixel's cell, y casters marched, z march steps, w the cell.
@group(1) @binding(7) var debug_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(8) var<storage, read_write> stats: array<atomic<u32>>;
@group(1) @binding(9) var<storage, read> shadow_matrices: array<LightMatrix>;
@group(1) @binding(10) var<storage, read> lights: array<GpuLight>;

// Receivers nearer than this read cascades that keep every caster: the tracer
// leaves the instances' casters to the maps there. The split the maps' readers
// use this frame (`shadow_csm_splits`; it moves with what the view shows),
// half way through their blend, so the two halves err by half the band each.
fn traced_near() -> f32 {
    if params.kept_cascades == 0u { return 0.0; }
    let splits = shadow_csm_splits(lights[traced_frame.cascades.y - 1u].shadow_index);
    return splits[min(params.kept_cascades, 4u) - 1u];
}

// The workgroup's cut lookups and its most steps, added to the frame's
// statistics once a workgroup rather than once a pixel.
var<workgroup> group_cut: atomic<u32>;
var<workgroup> group_steps: atomic<u32>;

fn surface_point(pixel: vec2<u32>, depth: f32) -> vec3<f32> {
    let uv = (vec2<f32>(pixel) + 0.5) / vec2<f32>(params.size);
    let h = cameras[0].view_proj_inv * vec4<f32>(helio_uv_to_ndc(uv), depth, 1.0);
    return h.xyz / h.w;
}

// The pixel of its 2x2 that traces in `frame`.
fn traced_turn(pixel: vec2<u32>) -> bool {
    if params.rate < 2u { return true; }
    var order = array<vec2<u32>, 4>(vec2<u32>(0u, 0u), vec2<u32>(1u, 1u), vec2<u32>(1u, 0u), vec2<u32>(0u, 1u));
    return all((pixel & vec2<u32>(1u)) == order[params.frame & 3u]);
}

@compute @workgroup_size(8, 8)
fn trace(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    var work = vec2<u32>(0u);
    if all(id.xy < params.size) {
        work = trace_pixel(id.xy);
    }
    if work.x != 0u {
        atomicAdd(&group_cut, 1u);
    }
    atomicMax(&group_steps, work.y);
    workgroupBarrier();
    if lane == 0u {
        let cut = atomicLoad(&group_cut);
        if cut != 0u {
            atomicAdd(&stats[params.cut_stat], cut);
        }
        atomicMax(&stats[params.steps_stat], atomicLoad(&group_steps));
    }
}

// One pixel's trace; x 1 when its lookup was cut, y the march steps it took.
fn trace_pixel(pixel: vec2<u32>) -> vec2<u32> {
    var work = vec2<u32>(0u);
    let at = vec2<i32>(pixel);
    let depth = textureLoad(scene_depth, at, 0);
    var kept = vec2<f32>(1.0, 0.0);
    let where_ = history_pixel(textureLoad(history_where, at, 0), pixel);
    if (where_.flags & HISTORY_PIXEL_HAS_PREVIOUS) != 0u {
        let taps = history_taps(where_);
        var sum = vec2<f32>(0.0);
        var weight = 0.0;
        for (var i = 0u; i < 4u; i++) {
            let q = history_tap(taps, i);
            if taps.weights[i] <= 0.0 || any(q < vec2<i32>(0)) || any(q >= vec2<i32>(params.size)) { continue; }
            let held = unpack2x16float(textureLoad(history_previous, q, 0).x);
            if held.y <= 0.0 { continue; }
            sum += held * taps.weights[i];
            weight += taps.weights[i];
        }
        if weight > 0.2 { kept = sum / weight; }
    }
    var debug = vec4<f32>(0.0);
    var out = vec2<f32>(1.0, 0.0);
    if !helio_is_sky(depth) {
        let point = surface_point(pixel, depth);
        let distance_ = distance(point, cameras[0].position_near.xyz);
        if distance_ < params.reach {
            if !traced_turn(pixel) && kept.y > 0.0 {
                out = kept;
            } else {
                let toward = traced_frame.toward.xyz;
                let normal = helio_gbuffer_normal(textureLoad(scene_normal, at, 0));
                // Off the surface, then towards the sun: a crown shades its
                // own inside, not the leaf the ray starts on.
                let side = select(-1.0, 1.0, dot(normal, toward) >= 0.0);
                let start = point + normal * (side * (0.01 + distance_ * 1.5e-4)) + toward * (0.05 + distance_ * 2e-4);
                let ray = traced_lookup(start, distance_ * params.pixel, vec3<u32>(pixel, params.frame), distance_ >= traced_near());
                let visible = 1.0 - f32(countOneBits(ray.mask)) / 16.0;
                let count = min(kept.y + 1.0, params.history);
                out = vec2<f32>(mix(kept.x, visible, 1.0 / count), count);
                debug = vec4<f32>(f32(ray.references), f32(ray.entered), f32(ray.steps), 0.0);
                work = vec2<u32>(ray.cut, ray.steps);
            }
        }
    }
    textureStore(history_out, at, vec4<u32>(pack2x16float(out), 0u, 0u, 0u));
    if params.debug != 0u {
        if !helio_is_sky(depth) {
            let p = surface_point(pixel, depth);
            let cell = floor((vec2<f32>(dot(p, traced_frame.u.xyz), dot(p, traced_frame.v.xyz)) - traced_frame.window.xy) / max(traced_frame.u.w, 1e-3));
            debug.w = 1.0 + f32((u32(abs(cell.x)) + u32(abs(cell.y))) & 1u);
        }
        textureStore(debug_out, at, debug);
    }
    return work;
}
