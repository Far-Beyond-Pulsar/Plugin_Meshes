// The mesh impostor march: one ray against one atlas, in mesh space.
//
// The CPU twin is `helio_impostor_bake::reference`, which the parity test
// compares this against ray for ray. The march follows SmartImposter's
// `impostor.rint` (MIT License, Copyright (c) 2026 SamG-Coder): front
// crossings only, a foliage shell behind the surface, one stochastic view and
// one coverage decision per crossing.
//
// The including shader owns bind group 1 as declared here. Before it comes
// `impostor_views.wgsl` (`MARCH_WGSL`).

@group(1) @binding(0) var<uniform> impostor: ImpostorDesc;
@group(1) @binding(1) var impostor_colour: texture_2d<f32>;
@group(1) @binding(2) var impostor_depth: texture_2d<f32>;
@group(1) @binding(3) var impostor_normal: texture_2d<f32>;
@group(1) @binding(4) var impostor_surface: texture_2d<f32>;
@group(1) @binding(5) var impostor_sampler: sampler;
// Two a view (`FrameBounds`): where its covered texels are (uv min, uv max)
// and the range of their depths.
@group(1) @binding(6) var<storage, read> impostor_bounds: array<vec4<f32>>;
// The occupancy of each view's frame at each level (`impostor_tile_row`); word 0
// is 0 until it is built, and nothing is skipped until then.
@group(1) @binding(7) var<storage, read> impostor_tiles: array<u32>;
// Skip the march of a ray whose span passes only empty tiles
// (`impostors.skip_empty_tiles`). The image is the same either way.
override IMPOSTOR_SKIP_EMPTY: bool = true;

// The part of `frame`'s ray within `range` that can meet the view's
// content: its covered texels, padded by two texels of the level marched
// (the spread of a coarser level's filter), and its depths with the shell
// behind them. The padding keeps both ends of the range free, so a surface
// at the range's start is still met as a crossing.
fn impostor_content_range(frame: ImpostorFrame, range: vec2<f32>) -> vec2<f32> {
    let view = frame.cell.y * impostor.grid + frame.cell.x;
    let a = impostor_bounds[2u * view];
    let b = impostor_bounds[2u * view + 1u];
    let pad = 2.0 * f32(1u << frame.level) / vec2<f32>(impostor.frame);
    // Block compression moves a depth by up to two levels of 255.
    let lo = vec3<f32>(a.xy - pad, b.x - IMPOSTOR_SHELL - 0.03);
    let hi = vec3<f32>(a.zw + pad, b.y + 0.03);
    let safe = select(frame.step, vec3<f32>(1e-20), abs(frame.step) < vec3<f32>(1e-20));
    let inverse = 1.0 / safe;
    let p = (lo - frame.start) * inverse;
    let q = (hi - frame.start) * inverse;
    let near = min(p, q);
    let far = max(p, q);
    return vec2<f32>(max(range.x, max(near.x, max(near.y, near.z))), min(range.y, min(far.x, min(far.y, far.z))));
}

// The project settings `impostors.max_march_steps` and `refine_steps`
// (`ImpostorMarch`).
override IMPOSTOR_MAX_STEPS: u32 = 40u;
override IMPOSTOR_REFINE_STEPS: u32 = 6u;

struct ImpostorHit {
    hit: bool,
    // Distance along the ray, in the ray direction's units.
    t: f32,
    albedo: vec3<f32>,
    occlusion: f32,
    // Object space, one draw of the texel's distribution.
    normal: vec3<f32>,
    // The length of the texel's mean normal (1: every leaf faces one way, 0: every way at once).
    spread: f32,
    roughness: f32,
    metallic: f32,
    transmission: f32,
    // What the march did, for the debug views and counts: the atlas depth
    // samples it took, the view it picked and where a hit read the atlas.
    steps: u32,
    cell: vec2<u32>,
    uv: vec2<f32>,
};

// The coverage of the point at `t` where it is within the baked shell, else 0:
// the point is solid where this is over 0.02.
fn impostor_coverage(frame: ImpostorFrame, t: f32) -> f32 {
    let s = frame.start + frame.step * t;
    if any(s.xy < vec2<f32>(0.0)) || any(s.xy > vec2<f32>(1.0)) {
        return 0.0;
    }
    let texel = textureSampleLevel(impostor_depth, impostor_sampler, impostor_atlas_uv(frame.level, frame.cell, s.xy), f32(frame.level)).rg;
    let depth = texel.r * 2.0 - 1.0;
    return select(0.0, texel.g, s.z <= depth && s.z >= depth - IMPOSTOR_SHELL);
}

// Whether no sample of `t0..t1` can be solid: the frame tiles the span passes
// over hold no coverage at the frame's level. Exact rejection: where it is true
// the march would miss. The span is taken row by row, so a slanted ray tests
// only the tiles near it, and every bound is widened past rounding.
fn impostor_empty_span(frame: ImpostorFrame, t0: f32, t1: f32) -> bool {
    if !IMPOSTOR_SKIP_EMPTY || impostor_tiles[0] == 0u {
        return false;
    }
    let side = f32(IMPOSTOR_TILE_SIDE);
    let pad = 1.0 / 1024.0;
    let span_a = frame.start.xy + frame.step.xy * t0;
    let span_b = frame.start.xy + frame.step.xy * t1;
    let lo = min(span_a, span_b) - pad;
    let hi = max(span_a, span_b) + pad;
    if any(hi < vec2<f32>(0.0)) || any(lo > vec2<f32>(1.0)) {
        return true;
    }
    let first = min(u32(saturate(lo.y) * side), IMPOSTOR_TILE_SIDE - 1u);
    let last = min(u32(saturate(hi.y) * side), IMPOSTOR_TILE_SIDE - 1u);
    let view = frame.cell.y * impostor.grid + frame.cell.x;
    for (var row = first; row <= last; row++) {
        // The part of the span within this row's band.
        var a = t0;
        var b = t1;
        if abs(frame.step.y) > 1e-9 {
            let u = (f32(row) / side - pad - frame.start.y) / frame.step.y;
            let v = (f32(row + 1u) / side + pad - frame.start.y) / frame.step.y;
            a = max(t0, min(u, v));
            b = min(t1, max(u, v));
        }
        if a > b {
            continue;
        }
        let xa = frame.start.x + frame.step.x * a;
        let xb = frame.start.x + frame.step.x * b;
        let x_lo = min(xa, xb) - pad;
        let x_hi = max(xa, xb) + pad;
        if x_hi < 0.0 || x_lo > 1.0 {
            continue;
        }
        let c0 = min(u32(saturate(x_lo) * side), IMPOSTOR_TILE_SIDE - 1u);
        let c1 = min(u32(saturate(x_hi) * side), IMPOSTOR_TILE_SIDE - 1u);
        let mask = (0xffffffffu >> (31u - (c1 - c0))) << c0;
        if (impostor_tiles[impostor_tile_row(frame.level, view, row)] & mask) != 0u {
            return false;
        }
    }
    return true;
}

// A normal of a texel whose normals average to `axis * length`: uniform on the
// cap around `axis` with that mean.
fn impostor_spread_normal(axis: vec3<f32>, length_: f32, random: vec2<f32>) -> vec3<f32> {
    let cosine = 1.0 - random.x * (2.0 - 2.0 * clamp(length_, 0.0, 1.0));
    let sine = sqrt(max(1.0 - cosine * cosine, 0.0));
    let phi = 6.2831853071795865 * random.y;
    // Duff et al.'s basis, as the CPU reference builds it.
    let s = impostor_sign(axis.z);
    let a = -1.0 / (s + axis.z);
    let b = axis.x * axis.y * a;
    let x = vec3<f32>(1.0 + s * axis.x * axis.x * a, s * b, -s * axis.x);
    let y = vec3<f32>(b, s + axis.y * axis.y * a, -axis.y);
    return axis * cosine + (x * cos(phi) + y * sin(phi)) * sine;
}

// One sample of the impostor along `origin + direction * t` (mesh space,
// `direction` unit length) at mip `level`. `xi` picks the view, the coverage
// threshold and the normal; with temporal accumulation each frame draws new
// values.
fn impostor_trace(level: u32, origin: vec3<f32>, direction: vec3<f32>, xi: vec4<f32>) -> ImpostorHit {
    return impostor_trace_lod(level, f32(level), origin, direction, xi);
}

// [`impostor_trace`], reading the hit's colour, normal and material at `lod`
// (`impostor_shade_lod`) while the march reads depth at `level`.
fn impostor_trace_lod(level: u32, lod: f32, origin: vec3<f32>, direction: vec3<f32>, xi: vec4<f32>) -> ImpostorHit {
    var out: ImpostorHit;
    let range = impostor_box_range(origin, direction);
    if !(range.x < range.y) {
        return out;
    }

    let cell = impostor_pick_view(-direction, xi.x);
    out.cell = cell;
    let frame = impostor_frame(level, cell, origin, direction);
    let content = impostor_content_range(frame, range);
    let t0 = content.x;
    let t1 = content.y;
    if !(t0 < t1) || impostor_empty_span(frame, t0, t1) {
        return out;
    }

    // No step crosses most of the shell in depth.
    let span = abs(frame.step.z) * (t1 - t0);
    let steps = clamp(u32(ceil(span / (0.8 * IMPOSTOR_SHELL))), 6u, IMPOSTOR_MAX_STEPS);
    let dt = (t1 - t0) / f32(steps);
    let threshold = 0.03 + 0.94 * xi.y;
    var previous = t0;
    var was_solid = false;
    for (var i = 0u; i <= steps; i++) {
        let t = t0 + dt * f32(i);
        let covered = impostor_coverage(frame, t);
        let is_solid = covered > 0.02;
        out.steps += 1u;
        // Only a free-to-solid crossing is a surface: a ray that enters the
        // box behind the baked depth would otherwise hit extruded walls.
        if is_solid && !was_solid && i > 0u {
            var low = previous;
            var high = t;
            out.steps += IMPOSTOR_REFINE_STEPS;
            // The coverage at `high`, read once with the depth that placed it.
            var at_high = covered;
            for (var k = 0u; k < IMPOSTOR_REFINE_STEPS; k++) {
                let mid = 0.5 * (low + high);
                let c = impostor_coverage(frame, mid);
                if c > 0.02 {
                    high = mid;
                    at_high = c;
                } else {
                    low = mid;
                }
            }
            if at_high > threshold {
                let s = frame.start + frame.step * high;
                let uv = impostor_atlas_uv(level, cell, s.xy);
                // A blended read keeps inside the frame at its finer level.
                let at = impostor_atlas_uv(u32(floor(lod)), cell, s.xy);
                let colour = textureSampleLevel(impostor_colour, impostor_sampler, at, lod);
                let n = textureSampleLevel(impostor_normal, impostor_sampler, at, lod).rg;
                let surface = textureSampleLevel(impostor_surface, impostor_sampler, at, impostor_surface_lod(lod));
                out.hit = true;
                out.uv = uv;
                out.t = high;
                out.albedo = colour.rgb * colour.rgb;
                out.occlusion = colour.a;
                out.normal = impostor_spread_normal(impostor_oct_decode(IMPOSTOR_SPHERE, n), surface.r, xi.zw);
                out.spread = surface.r;
                out.roughness = surface.g;
                out.metallic = surface.b;
                out.transmission = surface.a;
                return out;
            }
        }
        was_solid = is_solid;
        previous = t;
    }
    return out;
}
