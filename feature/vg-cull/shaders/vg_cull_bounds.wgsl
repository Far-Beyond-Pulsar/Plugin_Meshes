// What a culled thing occupies, and the tests every kind of it goes through:
// against the frustum, on the screen, in a depth pyramid, and how large its
// triangles are there. One set of functions for the spheres the hierarchy
// stores and for the boxes of clusters and instance tree nodes.
//
// Requires the helio prelude and vg_format.wgsl. No bindings: the tests
// (`tests/bounds_gpu.rs`) run these functions against brute force.

// A sphere (`r` >= 0) or a box (`r` < 0) in world space: `c` its centre, `x`,
// `y`, `z` the box's half axes. The axes need be neither unit nor orthogonal,
// so a cluster's box under any transform is exact.
struct VgBound {
    c: vec3<f32>,
    r: f32,
    x: vec3<f32>,
    y: vec3<f32>,
    z: vec3<f32>,
}

fn bound_sphere(c: vec3<f32>, r: f32) -> VgBound {
    return VgBound(c, max(r, 0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
}

fn bound_aabb(mn: vec3<f32>, mx: vec3<f32>) -> VgBound {
    let h = (mx - mn) * 0.5;
    return VgBound((mn + mx) * 0.5, -1.0,
        vec3<f32>(h.x, 0.0, 0.0), vec3<f32>(0.0, h.y, 0.0), vec3<f32>(0.0, 0.0, h.z));
}

// The box of a cluster placed by `m`, holding also everything within `growth`
// (world units) of it. Each pair of faces moves out by `growth` along its
// normal; in the box's own units that is `growth` times the length of the
// matching row of m's inverse, the cross product of the other two columns over
// the determinant. (A flat cluster has a zero half size on an axis, so the
// directions are the matrix's, not the box's.)
fn bound_cluster(b: VgClusterBounds, m: mat4x4<f32>, growth: f32) -> VgBound {
    var h = b.half;
    if growth > 0.0 {
        let yz = cross(m[1].xyz, m[2].xyz);
        let volume = max(abs(dot(m[0].xyz, yz)), 1.0e-30);
        let rows = vec3<f32>(
            length(yz), length(cross(m[2].xyz, m[0].xyz)), length(cross(m[0].xyz, m[1].xyz)));
        h += rows * (growth / volume);
    }
    return VgBound((m * vec4<f32>(b.center, 1.0)).xyz, -1.0,
        m[0].xyz * h.x, m[1].xyz * h.y, m[2].xyz * h.z);
}

// How far the bound reaches from its centre along `n` (times n's length).
fn bound_reach(b: VgBound, n: vec3<f32>) -> f32 {
    if b.r >= 0.0 { return b.r * length(n); }
    return abs(dot(n, b.x)) + abs(dot(n, b.y)) + abs(dot(n, b.z));
}

// Normalised frustum plane `i` of 5 of the view-projection `vp`, inside when
// dot(n, p) + d >= 0. No far plane (infinite reversed-Z projection); mirrors
// helio_core::depth::frustum_planes. `reach`: how far out the sides are, 1 for
// the view's own.
fn frustum_plane(vp: mat4x4<f32>, i: u32, reach: f32) -> vec4<f32> {
    let rows = transpose(vp);
    let w = rows[3] * select(1.0, reach, i < 4u);
    var p: vec4<f32>;
    switch i {
        case 0u: { p = w + rows[0]; }
        case 1u: { p = w - rows[0]; }
        case 2u: { p = w + rows[1]; }
        case 3u: { p = w - rows[1]; }
        default: { p = w - rows[2]; }
    }
    return p / length(p.xyz);
}

// The radius of the bound around its centre: a box's farthest corner.
fn bound_radius(b: VgBound) -> f32 {
    if b.r >= 0.0 { return b.r; }
    // |x +- y +- z|^2 is the three lengths squared and twice the products of the
    // axes with those signs (all zero where the axes are orthogonal).
    let across = 2.0 * vec3<f32>(dot(b.x, b.y), dot(b.y, b.z), dot(b.z, b.x));
    let widest = max(
        max(across.x + across.y + across.z, across.x - across.y - across.z),
        max(across.y - across.z - across.x, across.z - across.x - across.y));
    return sqrt(dot(b.x, b.x) + dot(b.y, b.y) + dot(b.z, b.z) + widest);
}

// Whether all of the bound is on the outer side of `plane` (inside when
// dot(n, p) + d >= 0).
fn bound_outside(b: VgBound, plane: vec4<f32>) -> bool {
    return dot(plane.xyz, b.c) + plane.w < -bound_reach(b, plane.xyz);
}

// Whether the bound reaches both sides of `plane`.
fn bound_crosses(b: VgBound, plane: vec4<f32>) -> bool {
    return abs(dot(plane.xyz, b.c) + plane.w) <= bound_reach(b, plane.xyz);
}

// Where a bound is on the screen seen through a view-projection: the rectangle
// (uv, 0..1 is the screen, not clamped to it) that holds its projection, and
// its nearest depth. `ok` false: it reaches the eye's plane or is off screen.
struct VgRect {
    ok: bool,
    lo: vec2<f32>,
    hi: vec2<f32>,
    near_z: f32,
}

// One coordinate of a face's four corners, from its centre's and its half axes'.
fn face_corners(c: f32, x: f32, y: f32) -> vec4<f32> {
    return c + vec4<f32>(x + y, x - y, y - x, -x - y);
}

fn least(v: vec4<f32>) -> f32 {
    return min(min(v.x, v.y), min(v.z, v.w));
}

fn nearest(z: vec4<f32>) -> f32 {
    return helio_depth_nearest(helio_depth_nearest(z.x, z.y), helio_depth_nearest(z.z, z.w));
}

// (Both axes at once: the DirectX compiler FXC rejects a loop that writes a
// vector by index.)
fn bound_rect(b: VgBound, vp: mat4x4<f32>) -> VgRect {
    var out: VgRect;
    out.ok = false;
    let forward = vec3<f32>(vp[0][3], vp[1][3], vp[2][3]);
    let clip = vp * vec4<f32>(b.c, 1.0);
    if !(clip.w - bound_reach(b, forward) > 0.0) { return out; }
    var lo = vec2<f32>(3.0e38);
    var hi = vec2<f32>(-3.0e38);
    if b.r >= 0.0 {
        // The slopes, across each screen axis, of the two planes through the eye
        // that touch the sphere, from its depth `d` and its offset `s`. An
        // off-centre projection adds a multiple of w to clip.xy: it only
        // shifts the result.
        let f = length(forward);
        let across = vec3<f32>(vp[0][0], vp[1][0], vp[2][0]);
        let up = vec3<f32>(vp[0][1], vp[1][1], vp[2][1]);
        if f <= 1.0e-6 {
            let k = b.r * vec2<f32>(length(across), length(up));
            lo = (clip.xy - k) / clip.w;
            hi = (clip.xy + k) / clip.w;
        } else {
            let shift = vec2<f32>(dot(across, forward), dot(up, forward)) / (f * f);
            let k = max(vec2<f32>(length(across - forward * shift.x), length(up - forward * shift.y)), vec2<f32>(1.0e-20));
            let d = clip.w / f;
            let s = (clip.xy - shift * clip.w) / k;
            let den = d * d - b.r * b.r;
            let root = b.r * sqrt(max(s * s + den, vec2<f32>(0.0)));
            lo = (s * d - root) / den * (k / f) + shift;
            hi = (s * d + root) / den * (k / f) + shift;
        }
        let near = clip - vp * vec4<f32>(forward * (b.r / max(f, 1.0e-20)), 0.0);
        out.near_z = near.z / near.w;
    } else {
        let x = vp * vec4<f32>(b.x, 0.0);
        let y = vp * vec4<f32>(b.y, 0.0);
        let z = vp * vec4<f32>(b.z, 0.0);
        // The four corners of the face at -z, then those of the face at +z.
        let wa = 1.0 / face_corners(clip.w - z.w, x.w, y.w);
        let wb = 1.0 / face_corners(clip.w + z.w, x.w, y.w);
        let xa = face_corners(clip.x - z.x, x.x, y.x) * wa;
        let xb = face_corners(clip.x + z.x, x.x, y.x) * wb;
        let ya = face_corners(clip.y - z.y, x.y, y.y) * wa;
        let yb = face_corners(clip.y + z.y, x.y, y.y) * wb;
        lo = vec2<f32>(least(min(xa, xb)), least(min(ya, yb)));
        hi = vec2<f32>(-least(min(-xa, -xb)), -least(min(-ya, -yb)));
        let za = face_corners(clip.z - z.z, x.z, y.z) * wa;
        let zb = face_corners(clip.z + z.z, x.z, y.z) * wb;
        out.near_z = helio_depth_nearest(nearest(za), nearest(zb));
    }
    out.near_z = clamp(out.near_z, 0.0, 1.0);
    if any(hi < vec2<f32>(-1.0)) || any(lo > vec2<f32>(1.0)) { return out; }
    let a = helio_ndc_to_uv(lo);
    let c = helio_ndc_to_uv(hi);
    out.lo = min(a, c);
    out.hi = max(a, c);
    out.ok = true;
    return out;
}

// Whether the depth pyramid `hiz` (farthest depth; the last texel of a level
// covers the odd rest of the one below) hides everything behind `r`: the
// farthest depth of the pixels the rectangle touches is nearer than it. Read
// first at the finest level where those pixels are two texels a side at most,
// and where that does not hide it, two levels finer: at most eight texels a side,
// up to the first that shows it. A coarse texel holds the farthest depth of all it
// covers, so one gap beside the rectangle keeps what is behind a trunk or a crown.
// Addressed by pixel, so it holds at any size of screen.
fn hiz_hides(hiz: texture_2d<f32>, r: VgRect) -> bool {
    if !r.ok { return false; }
    let size = vec2<i32>(textureDimensions(hiz, 0));
    let lo = clamp(vec2<i32>(floor(clamp(r.lo, vec2<f32>(0.0), vec2<f32>(1.0)) * vec2<f32>(size))),
        vec2<i32>(0), size - 1);
    let hi = clamp(vec2<i32>(ceil(clamp(r.hi, vec2<f32>(0.0), vec2<f32>(1.0)) * vec2<f32>(size))) - 1,
        lo, size - 1);
    let span = u32(max(hi.x - lo.x, hi.y - lo.y));
    var mip = 0u;
    if span > 1u {
        // `span` <= 2^mip: at most two texels. One level finer when the
        // rectangle happens to line up with it.
        mip = firstLeadingBit(span - 1u) + 1u;
        let finer = vec2<u32>(mip - 1u);
        if all((hi >> finer) - (lo >> finer) <= vec2<i32>(1)) { mip -= 1u; }
    }
    if mip >= textureNumLevels(hiz) { return false; }
    if hiz_level_hides(hiz, lo, hi, mip, r.near_z) { return true; }
    return mip > 0u && hiz_level_hides(hiz, lo, hi, mip - min(mip, HIZ_FINER_LEVELS), r.near_z);
}

// How many levels finer than its first look `hiz_hides` looks again: 2, so four
// times as many texels a side.
const HIZ_FINER_LEVELS: u32 = 2u;

// Whether every texel of `level` that the pixels `lo ..= hi` touch is nearer
// than `near_z`. `hiz_hides` picks the level, so there are eight a side at most.
fn hiz_level_hides(hiz: texture_2d<f32>, lo: vec2<i32>, hi: vec2<i32>, level: u32, near_z: f32) -> bool {
    let last = max(vec2<i32>(textureDimensions(hiz, 0)) >> vec2<u32>(level), vec2<i32>(1)) - 1;
    let a = min(lo >> vec2<u32>(level), last);
    let b = min(hi >> vec2<u32>(level), last);
    for (var y = a.y; y <= b.y; y++) {
        for (var x = a.x; x <= b.x; x++) {
            if !helio_hiz_occludes(textureLoad(hiz, vec2<i32>(x, y), i32(level)).r, near_z) { return false; }
        }
    }
    return true;
}

// The most pixels a world unit inside the bound covers on the screen, whatever
// its direction, seen from `eye` through `vp` with `px` pixels a unit of slope.
// At a point of depth w and distance l that is px / w * l / w (it lies across
// the view ray, and the screen is slanted to it), taken at the least depth and
// the greatest distance the bound has. Without a bound (it reaches `near`, or
// the view is orthographic, which no software raster takes) a huge number.
fn bound_px_per_unit(b: VgBound, vp: mat4x4<f32>, eye: vec3<f32>, near: f32, px: f32) -> f32 {
    let forward = vec3<f32>(vp[0][3], vp[1][3], vp[2][3]);
    let w = dot(forward, b.c) + vp[3][3] - bound_reach(b, forward);
    if dot(forward, forward) <= 1.0e-12 || !(w > near) { return 3.0e38; }
    return px / w * ((distance(b.c, eye) + bound_radius(b)) / w);
}
