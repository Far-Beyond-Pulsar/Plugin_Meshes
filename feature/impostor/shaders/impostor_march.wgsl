// The mesh impostor march: one ray against one atlas, in mesh space.
//
// The CPU twin is `helio_impostor_bake::reference`, which the parity test
// compares this against ray for ray. The march follows SmartImposter's
// `impostor.rint` (MIT License, Copyright (c) 2026 SamG-Coder) in taking one
// stochastic view and one coverage decision a sample.
//
// A view is a picture with one depth a texel, and leaves lie at depths that
// have nothing to do with their neighbours'. So the ray is taken through the
// picture texel by texel and meets a texel only at that texel's own depth: a
// depth filtered between two leaves is a surface that is not there, and draws
// the crown as smeared sheets. A ray that a leaf of the view hides goes on to
// the other views, which see behind it.
//
// Before it come `impostor_views.wgsl` and one of the two binding files
// (`impostor_bindings.wgsl`, `impostor_bindings_array.wgsl`), which declare
// `impostor` and the reads of the atlas.

// Skip the march of a ray whose span passes only empty tiles
// (`impostors.skip_empty_tiles`). The image is the same either way.
override IMPOSTOR_SKIP_EMPTY: bool = true;
// Take the ray only through the part of a view that occupied tiles leave
// (`impostors.march_range_clamp`): 0 all of it, 1 by the tiles the ray passes
// over, 2 by their depths too. The image is the same.
override IMPOSTOR_RANGE_CLAMP: u32 = 2u;

// The part of `frame`'s ray within `range` that can meet the view's
// content: its covered texels, padded by two texels of the level marched
// (the spread of a coarser level's filter), and its depths with the shell
// behind them. The padding keeps both ends of the range free, so a surface
// at the range's start is still met as a crossing.
fn impostor_content_range(frame: ImpostorFrame, range: vec2<f32>) -> vec2<f32> {
    let view = frame.cell.y * impostor.grid + frame.cell.x;
    let a = impostor_view_bounds(2u * view);
    let b = impostor_view_bounds(2u * view + 1u);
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

// The most texels a ray takes through one view: past the longest slant between
// neighbouring views (16 degrees across the depth of a 448 texel frame).
const IMPOSTOR_MAX_TEXELS: u32 = 192u;
// How deep a texel's surface is, in radii: the step of its 8-bit depth and a
// leaf seen aslant.
const IMPOSTOR_THICKNESS: f32 = 0.012;
// How many of the three views around a ray it may go through.
override IMPOSTOR_VIEWS: u32 = 3u;
// Plants narrower on screen than this many pixels take the first view only
// (`impostors.small_plant_size`); 0: none do.
override IMPOSTOR_SMALL_PIXELS: f32 = 0.0;
// Plants narrower than this take one coverage sample on the view's mid plane
// (`impostors.flat_below_size`); 0: none do.
override IMPOSTOR_FLAT_PIXELS: f32 = 0.0;
// One view a plant instead of one drawn per pixel
// (`impostors.coherent_view_pick`).
override IMPOSTOR_COHERENT_VIEW: bool = false;

// How a ray ended (`ImpostorHit::outcome`), for the counts.
const IMPOSTOR_OUT_BOX: u32 = 0u;
const IMPOSTOR_OUT_CONTENT: u32 = 1u;
const IMPOSTOR_OUT_TILES: u32 = 2u;
const IMPOSTOR_OUT_MARCH: u32 = 3u;
const IMPOSTOR_OUT_HIT: u32 = 4u;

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
    // The radiance it gives off.
    emissive: vec3<f32>,
    // What the march did, for the debug views and counts: the atlas depth
    // samples it took, the view it picked and where a hit read the atlas.
    steps: u32,
    // Which of the three views around the ray (`ImpostorViewBlend`), and its cell.
    view: u32,
    cell: vec2<u32>,
    uv: vec2<f32>,
    // Of `steps`, the samples of a second or third view; surfaces found and
    // refused by the coverage threshold; and `IMPOSTOR_OUT_*`.
    other_steps: u32,
    refused: u32,
    outcome: u32,
};

// The part of `t0..t1` that can be solid, as far as the occupancy tells: the
// hull of the ray's passes over occupied tiles at the frame's level and, with
// `depth_too`, of where its depth lies within those tiles' surfaces and their
// shell. x above y where no sample of the span can be solid: the march would
// miss. The span is taken row by row, so a slanted ray tests only the tiles
// near it, and every bound is widened past rounding.
fn impostor_occupied_span(frame: ImpostorFrame, t0: f32, t1: f32, depth_too: bool) -> vec2<f32> {
    var found = vec2<f32>(t1 + 1.0, t0 - 1.0);
    let side = f32(IMPOSTOR_TILE_SIDE);
    let pad = 1.0 / 1024.0;
    let span_a = frame.start.xy + frame.step.xy * t0;
    let span_b = frame.start.xy + frame.step.xy * t1;
    let lo = min(span_a, span_b) - pad;
    let hi = max(span_a, span_b) + pad;
    if any(hi < vec2<f32>(0.0)) || any(lo > vec2<f32>(1.0)) {
        return found;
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
        let bits = impostor_tile_word(impostor_tile_row(frame.level, view, row)) & mask;
        if bits == 0u {
            continue;
        }
        // The row's occupied columns.
        let left = firstTrailingBit(bits);
        let right = firstLeadingBit(bits);
        if abs(frame.step.x) > 1e-9 {
            let u = (f32(left) / side - pad - frame.start.x) / frame.step.x;
            let v = (f32(right + 1u) / side + pad - frame.start.x) / frame.step.x;
            a = max(a, min(u, v));
            b = min(b, max(u, v));
        }
        if depth_too && abs(frame.step.z) > 1e-9 {
            // The depths of the column segments that hold an occupied tile.
            var near = 0u;
            var far = 255u;
            for (var segment = left / IMPOSTOR_TILE_SEGMENT; segment <= right / IMPOSTOR_TILE_SEGMENT; segment++) {
                if ((bits >> (segment * IMPOSTOR_TILE_SEGMENT)) & 0xffu) == 0u {
                    continue;
                }
                let range_word = impostor_tile_word(impostor_tile_depth(frame.level, view, row) + segment / 2u)
                    >> (16u * (segment & 1u));
                far = min(far, range_word & 0xffu);
                near = max(near, (range_word >> 8u) & 0xffu);
            }
            // A filtered depth lies between the texels it blends.
            let z_lo = f32(far) / 255.0 * 2.0 - 1.0 - IMPOSTOR_SHELL - 1.0 / 128.0;
            let z_hi = f32(near) / 255.0 * 2.0 - 1.0 + 1.0 / 128.0;
            let u = (z_lo - frame.start.z) / frame.step.z;
            let v = (z_hi - frame.start.z) / frame.step.z;
            a = max(a, min(u, v));
            b = min(b, max(u, v));
        }
        if a <= b {
            found = vec2<f32>(min(found.x, a), max(found.y, b));
        }
    }
    return found;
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

// The surface at `t` of `frame`'s ray, read at `lod` with the normal drawn by
// `xi.zw`, written into `found` as a hit.
fn impostor_read_hit(frame: ImpostorFrame, t: f32, lod: f32, xi: vec4<f32>, found: ptr<function, ImpostorHit>) {
    let s = frame.start + frame.step * t;
    let uv = impostor_atlas_uv(frame.level, frame.cell, s.xy);
    // A blended read keeps inside the frame at its finer level.
    let at = impostor_atlas_uv(u32(floor(lod)), frame.cell, s.xy);
    let colour = impostor_colour_texel(at, lod);
    let n = impostor_normal_texel(at, lod);
    let surface = impostor_surface_texel(at, impostor_surface_lod(lod));
    (*found).hit = true;
    (*found).outcome = IMPOSTOR_OUT_HIT;
    (*found).cell = frame.cell;
    (*found).uv = uv;
    (*found).t = t;
    (*found).albedo = colour.rgb * colour.rgb;
    (*found).occlusion = colour.a;
    (*found).normal = impostor_spread_normal(impostor_oct_decode(IMPOSTOR_SPHERE, n), surface.r, xi.zw);
    (*found).spread = surface.r;
    (*found).roughness = surface.g;
    (*found).metallic = surface.b;
    (*found).transmission = surface.a;
    if impostor.emissive > 0.0 {
        let glow = impostor_emissive_texel(at, lod).rgb;
        (*found).emissive = glow * glow * impostor.emissive;
    }
}

// One sample of the impostor along `origin + direction * t` (mesh space,
// `direction` unit length) at mip `level`. `xi` picks the view, the coverage
// threshold and the normal; with temporal accumulation each frame draws new
// values.
fn impostor_trace(level: u32, origin: vec3<f32>, direction: vec3<f32>, xi: vec4<f32>) -> ImpostorHit {
    return impostor_march(level, f32(level), origin, direction, xi, IMPOSTOR_VIEWS, IMPOSTOR_NO_REACH);
}

// [`impostor_trace`], reading the hit's colour, normal and material at `lod`
// (`impostor_shade_lod`) while the march reads depth at `level`.
fn impostor_trace_lod(level: u32, lod: f32, origin: vec3<f32>, direction: vec3<f32>, xi: vec4<f32>) -> ImpostorHit {
    return impostor_march(level, lod, origin, direction, xi, IMPOSTOR_VIEWS, IMPOSTOR_NO_REACH);
}

// How a ray went through one view.
struct ImpostorWalk {
    hit: bool,
    // It passed close behind a surface of the view: what it would have met
    // there, the view does not hold.
    hidden: bool,
    t: f32,
    steps: u32,
    refused: u32,
}

// The ray of `frame` through the part `within` of its span `t0..t1`, texel by
// texel, front to back: the first texel covered over `threshold` whose depth
// the ray passes while over it. Every place on the ray is counted from `t0`, so
// that where the walk begins does not move what it finds.
fn impostor_walk(frame: ImpostorFrame, t0: f32, t1: f32, within: vec2<f32>, threshold: f32) -> ImpostorWalk {
    var out: ImpostorWalk;
    let size = vec2<f32>(impostor.frame >> vec2<u32>(frame.level));
    let to_atlas = 1.0 / (size * f32(impostor.grid));
    let corner = vec2<f32>(frame.cell) * size + 0.5;
    // In texels, over 0..1 of the span.
    let from_ = (frame.start.xy + frame.step.xy * t0) * size;
    let across = frame.step.xy * (t1 - t0) * size;
    let z0 = frame.start.z + frame.step.z * t0;
    let dz = frame.step.z * (t1 - t0);
    let ahead = across >= vec2<f32>(0.0);
    let turn = select(vec2<f32>(-1.0), vec2<f32>(1.0), ahead);
    let pace = 1.0 / max(abs(across), vec2<f32>(1e-6));
    let first = saturate((within.x - t0) / (t1 - t0));
    let last = saturate((within.y - t0) / (t1 - t0));
    var texel = floor(from_ + across * first);
    var enter = z0 + dz * first;
    for (var i = 0u; i < IMPOSTOR_MAX_TEXELS; i++) {
        // Where the ray leaves the texel, along each axis.
        let next = select(from_ - texel, texel + 1.0 - from_, ahead) * pace;
        let at = min(min(next.x, next.y), 1.0);
        let leave = z0 + dz * at;
        if all(texel >= vec2<f32>(0.0)) && all(texel < size) {
            out.steps += 1u;
            let stored = impostor_depth_texel((corner + texel) * to_atlas, f32(frame.level));
            let depth = stored.r * 2.0 - 1.0;
            let near = max(enter, leave);
            if stored.g > 0.002 && min(enter, leave) <= depth && near >= depth - IMPOSTOR_SHELL {
                if stored.g <= threshold {
                    out.refused += 1u;
                } else if near >= depth - IMPOSTOR_THICKNESS {
                    out.hit = true;
                    // Where it passes the depth, within the texel.
                    let met = clamp(depth, min(enter, leave), near);
                    let share = select((met - z0) / dz, at, abs(dz) < 1e-9);
                    out.t = t0 + (t1 - t0) * clamp(share, 0.0, at);
                    return out;
                } else {
                    out.hidden = true;
                }
            }
        }
        if at >= last {
            break;
        }
        enter = leave;
        if next.x < next.y {
            texel.x += turn.x;
        } else {
            texel.y += turn.y;
        }
    }
    return out;
}

// The reach of a ray nothing is drawn in front of.
const IMPOSTOR_NO_REACH: f32 = 1e30;

// [`impostor_trace_lod`] through at most `views` views. A surface past `reach` along the ray is hidden by what
// is drawn already, so nothing is looked for there.
fn impostor_march(level: u32, lod: f32, origin: vec3<f32>, direction: vec3<f32>, xi: vec4<f32>, views: u32, reach: f32) -> ImpostorHit {
    var out: ImpostorHit;
    let range = impostor_box_range(origin, direction);
    if !(range.x < range.y) || range.x > reach {
        out.outcome = IMPOSTOR_OUT_BOX;
        return out;
    }
    let blend = impostor_view_blend(impostor.mapping, impostor.grid, -direction);
    let picked = impostor_view_drawn(blend, xi.x);
    // The other two, the heavier first.
    let a = (picked + 1u) % 3u;
    let b = (picked + 2u) % 3u;
    let order = select(vec3<u32>(picked, b, a), vec3<u32>(picked, a, b), blend.weights[a] >= blend.weights[b]);
    let threshold = 0.03 + 0.94 * xi.y;
    out.view = picked;
    out.cell = blend.cells[picked];
    for (var k = 0u; k < min(views, 3u); k++) {
        let view = order[k];
        let frame = impostor_frame(level, blend.cells[view], origin, direction);
        let span = impostor_content_range(frame, range);
        var within = span;
        if !(span.x < span.y) || span.x > reach {
            out.outcome = max(out.outcome, IMPOSTOR_OUT_CONTENT);
            return out;
        }
        // The part of the content range that occupied tiles leave.
        if (IMPOSTOR_SKIP_EMPTY || IMPOSTOR_RANGE_CLAMP != 0u) && impostor_tile_word(0u) != 0u {
            let occupied = impostor_occupied_span(frame, span.x, span.y, IMPOSTOR_RANGE_CLAMP >= 2u);
            if occupied.x > occupied.y {
                out.outcome = max(out.outcome, IMPOSTOR_OUT_TILES);
                return out;
            }
            if IMPOSTOR_RANGE_CLAMP != 0u {
                within = occupied;
            }
        }
        if within.x > reach {
            out.outcome = max(out.outcome, IMPOSTOR_OUT_TILES);
            return out;
        }
        within.y = min(within.y, reach);
        let walk = impostor_walk(frame, span.x, span.y, within, threshold);
        out.outcome = IMPOSTOR_OUT_MARCH;
        out.steps += walk.steps;
        out.other_steps += select(walk.steps, 0u, k == 0u);
        out.refused += walk.refused;
        if walk.hit {
            out.view = view;
            impostor_read_hit(frame, walk.t, lod, xi, &out);
            return out;
        }
        if !walk.hidden {
            return out;
        }
    }
    return out;
}

// A plant too small on screen to march: one coverage sample of the picked view
// where the ray meets the middle of the view's depths, which is the hit's
// depth.
fn impostor_flat(level: u32, lod: f32, origin: vec3<f32>, direction: vec3<f32>, xi: vec4<f32>) -> ImpostorHit {
    var out: ImpostorHit;
    let range = impostor_box_range(origin, direction);
    if !(range.x < range.y) {
        out.outcome = IMPOSTOR_OUT_BOX;
        return out;
    }
    let blend = impostor_view_blend(impostor.mapping, impostor.grid, -direction);
    out.view = impostor_view_drawn(blend, xi.x);
    let cell = blend.cells[out.view];
    out.cell = cell;
    let frame = impostor_frame(level, cell, origin, direction);
    let b = impostor_view_bounds(2u * (cell.y * impostor.grid + cell.x) + 1u);
    out.outcome = IMPOSTOR_OUT_CONTENT;
    if abs(frame.step.z) < 1e-9 {
        return out;
    }
    let t = (0.5 * (b.x + b.y) - frame.start.z) / frame.step.z;
    let s = frame.start + frame.step * t;
    if t < range.x || t > range.y || any(s.xy < vec2<f32>(0.0)) || any(s.xy > vec2<f32>(1.0)) {
        return out;
    }
    out.outcome = IMPOSTOR_OUT_MARCH;
    out.steps = 1u;
    let coverage = impostor_depth_texel(impostor_atlas_uv(level, cell, s.xy), f32(level)).g;
    if coverage > 0.03 + 0.94 * xi.y {
        impostor_read_hit(frame, t, lod, xi, &out);
    }
    return out;
}
