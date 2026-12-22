// How an impostor atlas lays out its views (`helio_impostor_format::ViewMapping`): the octahedral map of a
// direction to the view grid, and the three views around a direction with their sharpened weights. Shared by
// whatever reads an atlas by view: the march (`impostor_views.wgsl` puts this file in front of itself) and a
// reader of the per-view mean look (`//!use mesh_impostor_view_mapping`). And the draws those readers pick a view
// and decide a pixel's coverage by (`impostor_stratified`).
//
// Follows SmartImposter's `impostor.rint` (MIT License, Copyright (c) 2026 SamG-Coder).

const IMPOSTOR_SPHERE: u32 = 1u;

fn impostor_sign(v: f32) -> f32 {
    return select(-1.0, 1.0, v >= 0.0);
}

fn impostor_oct_encode(mapping: u32, direction: vec3<f32>) -> vec2<f32> {
    var d = direction;
    if mapping != IMPOSTOR_SPHERE {
        d.y = max(d.y, 0.0);
        d /= max(abs(d.x) + d.y + abs(d.z), 1e-8);
        return vec2<f32>(d.x + d.z, d.x - d.z) * 0.5 + 0.5;
    }
    d /= max(abs(d.x) + abs(d.y) + abs(d.z), 1e-8);
    var p = d.xz;
    if d.y < 0.0 {
        p = vec2<f32>((1.0 - abs(d.z)) * impostor_sign(d.x), (1.0 - abs(d.x)) * impostor_sign(d.z));
    }
    return p * 0.5 + 0.5;
}

fn impostor_oct_decode(mapping: u32, uv: vec2<f32>) -> vec3<f32> {
    let o = uv * 2.0 - 1.0;
    if mapping != IMPOSTOR_SPHERE {
        let p = vec2<f32>(o.x + o.y, o.x - o.y) * 0.5;
        return normalize(vec3<f32>(p.x, 1.0 - abs(p.x) - abs(p.y), p.y));
    }
    var d = vec3<f32>(o.x, 1.0 - abs(o.x) - abs(o.y), o.y);
    if d.y < 0.0 {
        let x = d.x;
        let z = d.z;
        d.x = (1.0 - abs(z)) * impostor_sign(x);
        d.z = (1.0 - abs(x)) * impostor_sign(z);
    }
    return normalize(d);
}

// The three views of a `grid` x `grid` atlas around `direction` (towards the viewer, the plant's own space):
// their cells, their barycentric weights, and those weights sharpened (the fourth power) and normalised.
struct ImpostorViewBlend {
    cells: array<vec2<u32>, 3>,
    weights: vec3<f32>,
    sharpened: vec3<f32>,
}

fn impostor_view_blend(mapping: u32, grid: u32, direction: vec3<f32>) -> ImpostorViewBlend {
    let last = f32(grid - 1u);
    let at = impostor_oct_encode(mapping, direction) * last;
    let base = clamp(floor(at), vec2<f32>(0.0), vec2<f32>(last - 1.0));
    let f = at - base;
    let b = vec2<u32>(base);
    var out: ImpostorViewBlend;
    if f.x + f.y < 1.0 {
        out.cells = array<vec2<u32>, 3>(b, b + vec2<u32>(1u, 0u), b + vec2<u32>(0u, 1u));
        out.weights = vec3<f32>(1.0 - f.x - f.y, f.x, f.y);
    } else {
        out.cells = array<vec2<u32>, 3>(b + vec2<u32>(1u, 1u), b + vec2<u32>(1u, 0u), b + vec2<u32>(0u, 1u));
        out.weights = vec3<f32>(f.x + f.y - 1.0, 1.0 - f.y, 1.0 - f.x);
    }
    let w = max(out.weights, vec3<f32>(0.0));
    let s = w * w * w * w;
    out.sharpened = s / max(s.x + s.y + s.z, 1e-20);
    return out;
}

// Which of the blend's views (an index of its `cells`) by their sharpened weights, `random` in 0..1.
fn impostor_view_drawn(blend: ImpostorViewBlend, random: f32) -> u32 {
    var left = random;
    if left < blend.sharpened.x {
        return 0u;
    }
    left -= blend.sharpened.x;
    if left < blend.sharpened.y {
        return 1u;
    }
    left -= blend.sharpened.y;
    if left < blend.sharpened.z {
        return 2u;
    }
    // Rounding left nothing: the heaviest view.
    let weights = blend.weights;
    if weights.z >= weights.x && weights.z >= weights.y {
        return 2u;
    }
    return select(0u, 1u, weights.y >= weights.x);
}

// What a frame adds to a pixel's draws: 1 / golden ratio and sqrt(3) - 1. Not the steps of the camera's jitter
// (`helio_core::temporal::r1_r2_jitter`: 0.7548776662, 0.5698402909), nor sums of its multiples: a temporal
// upscaler builds an output pixel from the frames whose jitter puts a sample near it, and draws that step with
// the jitter are nearly the same number in all of those frames. The pixel then settles on one view and one
// threshold (a grain that never averages out, the coarser the render scale), not on their mean.
const IMPOSTOR_DRAW_STEP: vec2<f32> = vec2<f32>(0.6180339887, 0.7320508076);

// Two draws in 0..1 for a pixel that, over the frames, cover 0..1 evenly instead of by chance: the
// pixel's interleaved-gradient value (neighbouring pixels differ like blue noise, not like white),
// moved on every frame by `IMPOSTOR_DRAW_STEP`, so that a pixel's draws after a few frames are spread
// over the range and the temporal resolve's average reaches the expectation sooner than random draws
// do. `key` (the instance) offsets the pattern so two plants over one pixel do not draw alike. Same
// cost as a hash.
fn impostor_stratified(pixel: vec2<u32>, frame: u32, key: u32) -> vec2<f32> {
    let p = vec2<f32>(pixel);
    let shift = fract(f32(key & 0xffffu) * 0.7548776662);
    let a = fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
    let b = fract(52.9829189 * fract(dot(p.yx + vec2<f32>(37.0, 17.0), vec2<f32>(0.06711056, 0.00583715))));
    return fract(vec2<f32>(a, b) + shift + f32(frame & 0xffffu) * IMPOSTOR_DRAW_STEP);
}
