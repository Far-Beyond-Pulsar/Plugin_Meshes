// How an impostor atlas lays out its views (`helio_impostor_format::ViewMapping`): the octahedral map of a
// direction to the view grid, and the three views around a direction with their sharpened weights. Shared by
// whatever reads an atlas by view: the march (`impostor_views.wgsl` puts this file in front of itself) and a
// reader of the per-view mean look (`//!use mesh_impostor_view_mapping`).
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
