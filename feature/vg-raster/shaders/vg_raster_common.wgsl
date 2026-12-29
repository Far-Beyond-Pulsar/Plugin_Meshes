// Shared micro-polygon triangle setup and coverage test, used by the 64-bit
// atomic kernel (`vg_sw_raster.wgsl`), the tile binner (`vg_sw_bin.wgsl`) and
// the tile raster kernel (`vg_tile_raster.wgsl`). The CPU mirror is
// `helio_pass_vg_raster::reference`.
//
// Requires vg_format.wgsl, vg_bindings.wgsl, vg_decode.wgsl.
//
// Screen vertices are vec4(x_px, y_px, z_ndc, w_clip), y pointing down.
//
// Exactness: when the triangle bbox is <= VG_INT_EXTENT px the vertices are
// snapped to 1/256 px and edge functions are evaluated in i32 (differences
// are small, so no overflow): coverage is then exact and watertight between
// neighbouring triangles. Larger triangles (which should have been routed to
// Tier 1) use f32 edge functions: coverage is still correct but not
// bit-watertight across shared edges. Both use an inclusive (>= 0)
// pixel-center test, so shared edges may be hit twice (harmless for a depth
// race) but never missed on the integer path.
//
// Bounded work: one thread walks one triangle's pixel box, so the box is
// capped. A triangle whose box on screen (after the viewport clamp) is wider
// or taller than VG_SW_MAX_EXTENT pixels is VG_TRI_OVERSIZE: no software
// kernel draws it, each counts it (`VG_STAT_OVERSIZE_TRIS`). The cull's edge
// rule keeps a software cluster's whole sphere far under the cap
// (`abi::SW_MAX_EXTENT_PX` and its test), so only a cluster locked to the
// software tier, or one the rule misjudged, can reach it.

const VG_SNAP: f32 = 256.0;
const VG_INT_EXTENT: f32 = 64.0;
const VG_GUARD: f32 = 1048576.0;

const VG_TRI_EMPTY: u32 = 0u;   // culled / no pixel center covered
const VG_TRI_INT: u32 = 1u;
const VG_TRI_FLOAT: u32 = 2u;
const VG_TRI_CLIPPED: u32 = 3u; // crosses a clip plane: not handled by SW
const VG_TRI_OVERSIZE: u32 = 4u; // pixel box over the cap: not handled by SW

// `abi::SW_MAX_EXTENT_PX`: the widest and tallest pixel box one thread walks.
const VG_SW_MAX_EXTENT: i32 = 256;
// `abi::SW_MAX_TILE_SPAN`: the 16 px tiles such a box touches on one axis.
const VG_SW_MAX_TILE_SPAN: u32 = 17u;

// Whether a kernel walks the triangle's pixel box.
fn vg_tri_draws(s: VgTriSetup) -> bool {
    return s.kind == VG_TRI_INT || s.kind == VG_TRI_FLOAT;
}

struct VgTriSetup {
    kind: u32,
    // snapped ints (VG_TRI_INT) or bitcast<i32>(f32) screen coords (VG_TRI_FLOAT)
    x0: i32, y0: i32, x1: i32, y1: i32, x2: i32, y2: i32,
    // signed doubled area: i32 (INT) or bitcast<i32>(f32) (FLOAT)
    a2: i32,
    z0: f32, z1: f32, z2: f32,
    // inclusive pixel bbox clamped to the viewport
    px0: i32, py0: i32, px1: i32, py1: i32,
}

fn vg_edge_i(ux: i32, uy: i32, vx: i32, vy: i32, px: i32, py: i32) -> i32 {
    return (vx - ux) * (py - uy) - (vy - uy) * (px - ux);
}
fn vg_edge_f(ux: f32, uy: f32, vx: f32, vy: f32, px: f32, py: f32) -> f32 {
    return (vx - ux) * (py - uy) - (vy - uy) * (px - ux);
}

fn vg_vertex_valid(v: vec4<f32>) -> bool {
    return v.w > 0.0 && v.z > 0.0 && v.z <= 1.000001;
}

// Project a clip-space vertex to the screen vec4 described above.
// Invalid (behind the eye / outside the depth range) vertices get w = -1.
fn vg_to_screen(clip: vec4<f32>, size: vec2<f32>) -> vec4<f32> {
    if (clip.w <= 0.0) { return vec4<f32>(0.0, 0.0, 0.0, -1.0); }
    let ndc = clip.xyz / clip.w;
    let v = vec4<f32>(
        (ndc.x * 0.5 + 0.5) * size.x,
        (0.5 - ndc.y * 0.5) * size.y,
        ndc.z,
        clip.w,
    );
    if (!vg_vertex_valid(v)) { return vec4<f32>(0.0, 0.0, 0.0, -1.0); }
    return v;
}

// The square of `reach` pixels each way around `at`, drawn whole (`VG_TRI_FLOAT`): every pixel
// whose centre is in it, so that squares side by side share none.
fn vg_cell_setup(at: vec4<f32>, reach: vec2<f32>, size: vec2<i32>) -> VgTriSetup {
    var s = VgTriSetup();
    let lo = at.xy - reach;
    let hi = at.xy + reach;
    if (at.w <= 0.0 || !(max(max(abs(lo.x), abs(hi.x)), max(abs(lo.y), abs(hi.y))) < VG_GUARD)) {
        s.kind = VG_TRI_CLIPPED;
        return s;
    }
    s.z0 = at.z;
    s.px0 = max(i32(ceil(lo.x - 0.5)), 0);
    s.py0 = max(i32(ceil(lo.y - 0.5)), 0);
    s.px1 = min(i32(ceil(hi.x - 0.5)) - 1, size.x - 1);
    s.py1 = min(i32(ceil(hi.y - 0.5)) - 1, size.y - 1);
    if (s.px0 > s.px1 || s.py0 > s.py1) { return s; }
    s.kind = select(VG_TRI_FLOAT, VG_TRI_OVERSIZE, s.px1 - s.px0 >= VG_SW_MAX_EXTENT || s.py1 - s.py0 >= VG_SW_MAX_EXTENT);
    return s;
}

fn vg_tri_setup(va: vec4<f32>, vb: vec4<f32>, vc: vec4<f32>, size: vec2<i32>, cull_back: bool, mirrored: bool) -> VgTriSetup {
    var s = VgTriSetup();
    if (va.w <= 0.0 || vb.w <= 0.0 || vc.w <= 0.0) {
        s.kind = VG_TRI_CLIPPED;
        return s;
    }
    var b = vb;
    var c = vc;
    if (mirrored) { b = vc; c = vb; }
    let a = va;

    let minx = min(a.x, min(b.x, c.x));
    let maxx = max(a.x, max(b.x, c.x));
    let miny = min(a.y, min(b.y, c.y));
    let maxy = max(a.y, max(b.y, c.y));
    let guard = max(max(abs(minx), abs(maxx)), max(abs(miny), abs(maxy)));
    if (!(guard < VG_GUARD)) {            // also catches NaN
        s.kind = VG_TRI_CLIPPED;
        return s;
    }
    if (maxx < 0.0 || maxy < 0.0 || minx > f32(size.x) || miny > f32(size.y)) {
        return s;
    }
    s.z0 = a.z; s.z1 = b.z; s.z2 = c.z;
    let extent = max(maxx - minx, maxy - miny);

    if (extent <= VG_INT_EXTENT) {
        let ax = i32(round(a.x * VG_SNAP)); let ay = i32(round(a.y * VG_SNAP));
        let bx = i32(round(b.x * VG_SNAP)); let by = i32(round(b.y * VG_SNAP));
        let cx = i32(round(c.x * VG_SNAP)); let cy = i32(round(c.y * VG_SNAP));
        let a2 = vg_edge_i(ax, ay, bx, by, cx, cy);
        if (a2 == 0) { return s; }
        // Screen y points down, so a counter-clockwise (front) triangle has a2 < 0.
        if (cull_back && a2 > 0) { return s; }
        let mnx = min(ax, min(bx, cx)); let mxx = max(ax, max(bx, cx));
        let mny = min(ay, min(by, cy)); let mxy = max(ay, max(by, cy));
        // Pixel centers sit at (p*256 + 128): ceil / floor of the bbox in pixels.
        s.px0 = max((mnx + 127) >> 8u, 0);
        s.py0 = max((mny + 127) >> 8u, 0);
        s.px1 = min((mxx - 128) >> 8u, size.x - 1);
        s.py1 = min((mxy - 128) >> 8u, size.y - 1);
        if (s.px0 > s.px1 || s.py0 > s.py1) { return s; }
        s.kind = VG_TRI_INT;
        s.x0 = ax; s.y0 = ay; s.x1 = bx; s.y1 = by; s.x2 = cx; s.y2 = cy;
        s.a2 = a2;
        return s;
    }

    let a2 = vg_edge_f(a.x, a.y, b.x, b.y, c.x, c.y);
    if (a2 == 0.0) { return s; }
    if (cull_back && a2 > 0.0) { return s; }
    s.px0 = max(i32(ceil(minx - 0.5)), 0);
    s.py0 = max(i32(ceil(miny - 0.5)), 0);
    s.px1 = min(i32(floor(maxx - 0.5)), size.x - 1);
    s.py1 = min(i32(floor(maxy - 0.5)), size.y - 1);
    if (s.px0 > s.px1 || s.py0 > s.py1) { return s; }
    if (s.px1 - s.px0 >= VG_SW_MAX_EXTENT || s.py1 - s.py0 >= VG_SW_MAX_EXTENT) {
        s.kind = VG_TRI_OVERSIZE;
        return s;
    }
    s.kind = VG_TRI_FLOAT;
    s.x0 = bitcast<i32>(a.x); s.y0 = bitcast<i32>(a.y);
    s.x1 = bitcast<i32>(b.x); s.y1 = bitcast<i32>(b.y);
    s.x2 = bitcast<i32>(c.x); s.y2 = bitcast<i32>(c.y);
    s.a2 = bitcast<i32>(a2);
    return s;
}

// Depth (reversed-Z, > 0) of the triangle at the center of pixel (px, py),
// or -1.0 if the center is not covered.
fn vg_tri_depth_at(s: VgTriSetup, px: i32, py: i32) -> f32 {
    if (!vg_tri_draws(s)) { return -1.0; }
    if (px < s.px0 || px > s.px1 || py < s.py0 || py > s.py1) { return -1.0; }
    var l0: f32;
    var l1: f32;
    var l2: f32;
    if (s.kind == VG_TRI_INT) {
        let cx = px * 256 + 128;
        let cy = py * 256 + 128;
        let w0 = vg_edge_i(s.x1, s.y1, s.x2, s.y2, cx, cy);
        let w1 = vg_edge_i(s.x2, s.y2, s.x0, s.y0, cx, cy);
        let w2 = vg_edge_i(s.x0, s.y0, s.x1, s.y1, cx, cy);
        let sg = select(1, -1, s.a2 < 0);
        if (w0 * sg < 0 || w1 * sg < 0 || w2 * sg < 0) { return -1.0; }
        let inv = 1.0 / f32(s.a2);
        l0 = f32(w0) * inv; l1 = f32(w1) * inv; l2 = f32(w2) * inv;
    } else {
        let x0 = bitcast<f32>(s.x0); let y0 = bitcast<f32>(s.y0);
        let x1 = bitcast<f32>(s.x1); let y1 = bitcast<f32>(s.y1);
        let x2 = bitcast<f32>(s.x2); let y2 = bitcast<f32>(s.y2);
        let a2 = bitcast<f32>(s.a2);
        let cx = f32(px) + 0.5;
        let cy = f32(py) + 0.5;
        let w0 = vg_edge_f(x1, y1, x2, y2, cx, cy);
        let w1 = vg_edge_f(x2, y2, x0, y0, cx, cy);
        let w2 = vg_edge_f(x0, y0, x1, y1, cx, cy);
        let sg = select(1.0, -1.0, a2 < 0.0);
        if (w0 * sg < 0.0 || w1 * sg < 0.0 || w2 * sg < 0.0) { return -1.0; }
        let inv = 1.0 / a2;
        l0 = w0 * inv; l1 = w1 * inv; l2 = w2 * inv;
    }
    return max(l0 * s.z0 + l1 * s.z1 + l2 * s.z2, 1e-30);
}

// Incremental walk of an integer (VG_TRI_INT) triangle's pixel box. The three edge
// functions of `vg_tri_depth_at` are linear in the pixel, so the values at
// (px0, py0) and their steps per pixel and per row give every pixel's values by
// integer adds: exactly the numbers `vg_tri_depth_at` computes (integers do not
// round), without its three edge products, bbox test and division per pixel.
// The values are multiplied by the winding sign, so "covered" is "none negative"
// (the sign bit of their OR) and the barycentric scale is the positive 1 / |a2|:
// (-w) * (1 / |a2|) is bit-for-bit w * (1 / a2).
struct VgIntWalk {
    e: vec3<i32>,   // sign-normalised edge values at the pixel center (px0, py0)
    dx: vec3<i32>,  // per pixel in x
    dy: vec3<i32>,  // per pixel in y
    inv: f32,
    // Pixels each edge takes to cross one unit of its value; 0 for a level edge.
    cross: vec3<f32>,
}

// The walk of `s`; all zero for a triangle that is not VG_TRI_INT.
fn vg_int_walk_begin(s: VgTriSetup) -> VgIntWalk {
    var w = VgIntWalk();
    if (s.kind != VG_TRI_INT) { return w; }
    let cx = s.px0 * 256 + 128;
    let cy = s.py0 * 256 + 128;
    let sg = select(1, -1, s.a2 < 0);
    w.e = vec3<i32>(
        vg_edge_i(s.x1, s.y1, s.x2, s.y2, cx, cy),
        vg_edge_i(s.x2, s.y2, s.x0, s.y0, cx, cy),
        vg_edge_i(s.x0, s.y0, s.x1, s.y1, cx, cy),
    ) * sg;
    w.dx = vec3<i32>(
        -(s.y2 - s.y1), -(s.y0 - s.y2), -(s.y1 - s.y0),
    ) * (256 * sg);
    w.dy = vec3<i32>(
        s.x2 - s.x1, s.x0 - s.x2, s.x1 - s.x0,
    ) * (256 * sg);
    w.inv = 1.0 / f32(abs(s.a2));
    w.cross = select(vec3<f32>(0.0), 1.0 / vec3<f32>(select(vec3<i32>(1), w.dx, w.dx != vec3<i32>(0))), w.dx != vec3<i32>(0));
    return w;
}

// A box this many pixels wide or less is walked whole: its misses cost less than
// finding each row's span.
const VG_SPAN_MIN: i32 = 4;
// Pixels a span is widened by at each end, over what rounding can move it: an
// edge's crossing within the box (VG_INT_EXTENT) is off by some 1e-4.
const VG_SPAN_SLACK: f32 = 0.004;

// The first and last pixel (x) of a row of the box that the triangle can cover,
// where its edge values at px0 are `e`: each edge that rises along the row bounds
// it below where it crosses zero, each that falls above. It only leaves out
// pixels `vg_int_walk_cover` misses; what it keeps is still tested, so the
// covered pixels are the same ones.
fn vg_int_walk_span(s: VgTriSetup, w: VgIntWalk, e: vec3<i32>) -> vec2<i32> {
    if (s.px1 - s.px0 < VG_SPAN_MIN) { return vec2<i32>(s.px0, s.px1); }
    let width = f32(s.px1 - s.px0);
    let at = -vec3<f32>(e) * w.cross;
    let rise = select(vec3<f32>(0.0), ceil(at - VG_SPAN_SLACK), w.dx > vec3<i32>(0));
    let fall = select(vec3<f32>(width), floor(at + VG_SPAN_SLACK), w.dx < vec3<i32>(0));
    let first = clamp(max(rise.x, max(rise.y, rise.z)), 0.0, width + 1.0);
    let last = clamp(min(fall.x, min(fall.y, fall.z)), -1.0, width);
    return vec2<i32>(s.px0 + i32(first), s.px0 + i32(last));
}

// (l0, l1, l2, depth) at the pixel whose normalised edge values are `e`, depth < 0
// when its center is not covered (as `vg_tri_cover_at`).
fn vg_int_walk_cover(s: VgTriSetup, w: VgIntWalk, e: vec3<i32>) -> vec4<f32> {
    if ((e.x | e.y | e.z) < 0) { return vec4<f32>(0.0, 0.0, 0.0, -1.0); }
    let l0 = f32(e.x) * w.inv;
    let l1 = f32(e.y) * w.inv;
    let l2 = f32(e.z) * w.inv;
    return vec4<f32>(l0, l1, l2, max(l0 * s.z0 + l1 * s.z1 + l2 * s.z2, 1e-30));
}

// A thread's place in the pixel box of what it draws.
//
// The threads that share an instruction wait for each other at the end of a loop. With one loop over
// rows and one over a row's pixels, each row takes as long as the slowest thread's, and each thread's
// few covered pixels fall in other turns than its neighbours'. So a kernel walks a box in one loop,
// whose body is a pixel that is drawn: before it, each thread steps past the pixels it misses, which
// costs some integer adds. A box takes as many turns as the most pixels a thread draws.
struct VgBoxWalk {
    at: vec2<i32>,
    // The last pixel of this row to look at; before `at.x` in a row with none.
    last: i32,
    // The triangle's edge values at the pixel (`VgIntWalk::e`); 0 for one that has none.
    e: vec3<i32>,
}

// The first pixel of row `y` that `s` can cover.
fn vg_box_row(s: VgTriSetup, w: VgIntWalk, y: i32) -> VgBoxWalk {
    let e = w.e + w.dy * (y - s.py0);
    var span = vec2<i32>(s.px0, s.px1);
    if (s.kind == VG_TRI_INT) {
        span = vg_int_walk_span(s, w, e);
    }
    return VgBoxWalk(vec2<i32>(span.x, y), span.y, e + w.dx * (span.x - s.px0));
}

// The pixel after this one, in its row or the next.
fn vg_box_next(s: VgTriSetup, w: VgIntWalk, p: VgBoxWalk) -> VgBoxWalk {
    if (p.at.x < p.last) {
        return VgBoxWalk(p.at + vec2<i32>(1, 0), p.last, p.e + w.dx);
    }
    return vg_box_row(s, w, p.at.y + 1);
}

fn vg_box_done(s: VgTriSetup, p: VgBoxWalk) -> bool {
    return p.at.y > s.py1;
}

// Whether the pixel is one of the box that no edge value excludes.
fn vg_box_has(p: VgBoxWalk) -> bool {
    return p.at.x <= p.last && (p.e.x | p.e.y | p.e.z) >= 0;
}

// Transform one cluster vertex to screen space (`m` its `vg_vertex_transform`).
fn vg_screen_vertex(m: mat4x4<f32>, h: VgdPos, i: u32, size: vec2<f32>) -> vec4<f32> {
    return vg_to_screen(vg_placed_clip(vg_placed_point(m, h, i)), size);
}

// Statistic slots in the `stats` buffer.
const VG_STAT_FLOAT_TRIS: u32 = 0u;
const VG_STAT_CLIPPED_TRIS: u32 = 1u;
const VG_STAT_BIN_OVERFLOW: u32 = 2u;
const VG_STAT_OVERSIZE_TRIS: u32 = 3u;
