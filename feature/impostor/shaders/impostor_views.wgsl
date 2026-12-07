// What every march of an impostor atlas shares, the drawers' and the traced
// sun shadow's: the atlas's description, the view mapping, the frame of a view
// and a ray in it. The including shader declares `impostor`, the description
// of the atlas read, as a binding or a private variable.
//
// Follows SmartImposter's `impostor.rint` (MIT License, Copyright (c) 2026
// SamG-Coder).

struct ImpostorDesc {
    center: vec3<f32>,
    radius: f32,
    bounds_min: vec3<f32>,
    // 0: upper hemisphere, 1: sphere.
    mapping: u32,
    bounds_max: vec3<f32>,
    // Views per side.
    grid: u32,
    // Texels of one frame at level 0.
    frame: vec2<u32>,
    // Texels of the uncropped square frame.
    square: u32,
    mips: u32,
    // The atlas level the material map's first level is (a block-compressed
    // atlas keeps it one level coarser).
    surface_level: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

// The material map's level for an atlas level `lod`.
fn impostor_surface_lod(lod: f32) -> f32 {
    return max(lod - f32(impostor.surface_level), 0.0);
}

// Depth of the solid behind a baked surface, in radii (the project setting
// `impostors.depth_shell`, `ImpostorMarch`).
override IMPOSTOR_SHELL: f32 = 0.3;
// Added to the level a pixel's size reads (`impostors.mip_bias`).
override IMPOSTOR_LOD_BIAS: f32 = -0.75;
// Colour, normal and material read between two levels (`impostors.trilinear`);
// the march's depth stays on the nearest whole level.
override IMPOSTOR_TRILINEAR: bool = true;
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

// One of the three views around `direction` (towards the viewer), by their
// sharpened barycentric weights.
fn impostor_pick_view(direction: vec3<f32>, random: f32) -> vec2<u32> {
    let last = f32(impostor.grid - 1u);
    let at = impostor_oct_encode(impostor.mapping, direction) * last;
    let base = clamp(floor(at), vec2<f32>(0.0), vec2<f32>(last - 1.0));
    let f = at - base;
    let b = vec2<u32>(base);
    var cells: array<vec2<u32>, 3>;
    var weights: vec3<f32>;
    if f.x + f.y < 1.0 {
        cells = array<vec2<u32>, 3>(b, b + vec2<u32>(1u, 0u), b + vec2<u32>(0u, 1u));
        weights = vec3<f32>(1.0 - f.x - f.y, f.x, f.y);
    } else {
        cells = array<vec2<u32>, 3>(b + vec2<u32>(1u, 1u), b + vec2<u32>(1u, 0u), b + vec2<u32>(0u, 1u));
        weights = vec3<f32>(f.x + f.y - 1.0, 1.0 - f.y, 1.0 - f.x);
    }
    let w = max(weights, vec3<f32>(0.0));
    let sharpened = w * w * w * w;
    var left = random * (sharpened.x + sharpened.y + sharpened.z);
    if left < sharpened.x {
        return cells[0];
    }
    left -= sharpened.x;
    if left < sharpened.y {
        return cells[1];
    }
    left -= sharpened.y;
    if left < sharpened.z {
        return cells[2];
    }
    // Rounding left nothing: the heaviest view.
    if weights.z >= weights.x && weights.z >= weights.y {
        return cells[2];
    }
    if weights.y >= weights.x {
        return cells[1];
    }
    return cells[0];
}

// Atlas coordinates of `uv` within view `cell`, kept inside the frame's texel
// centres so bilinear filtering never reads a neighbouring view.
fn impostor_atlas_uv(level: u32, cell: vec2<u32>, uv: vec2<f32>) -> vec2<f32> {
    let frame = vec2<f32>(impostor.frame >> vec2<u32>(level));
    let texel = clamp(uv * frame, vec2<f32>(0.5), frame - 0.5);
    return (vec2<f32>(cell) * frame + texel) / (frame * f32(impostor.grid));
}

struct ImpostorFrame {
    level: u32,
    cell: vec2<u32>,
    // The ray in frame space: x, y in 0..1 across the view, z the depth in
    // radii; linear in t.
    start: vec3<f32>,
    step: vec3<f32>,
};

// The level, with its fraction, whose texels are as large as `footprint` (a
// pixel's size in mesh units at the mesh), biased by the setting and kept
// within the atlas's levels.
fn impostor_lod(footprint: f32) -> f32 {
    let texel = 2.0 * impostor.radius / f32(impostor.square);
    let lod = log2(max(footprint / texel, 1e-6)) + IMPOSTOR_LOD_BIAS;
    return clamp(lod, 0.0, f32(impostor.mips - 1u));
}

// The whole level the march reads depth from: the one whose texels are no
// larger than the footprint, or with blended levels the nearest.
fn impostor_level(footprint: f32) -> u32 {
    let lod = impostor_lod(footprint);
    if IMPOSTOR_TRILINEAR {
        return min(u32(floor(lod + 0.5)), impostor.mips - 1u);
    }
    return min(u32(floor(lod)), impostor.mips - 1u);
}

// The level colour, normal and material are read at for a march at `level`.
fn impostor_shade_lod(footprint: f32, level: u32) -> f32 {
    if IMPOSTOR_TRILINEAR {
        return impostor_lod(footprint);
    }
    return f32(level);
}


// The ray's range inside the mesh's box, with a texel of margin so that flat
// meshes have one; x not below y where it misses.
fn impostor_box_range(origin: vec3<f32>, direction: vec3<f32>) -> vec2<f32> {
    let pad = vec3<f32>(2.0 * impostor.radius / f32(impostor.square));
    let safe = select(direction, vec3<f32>(1e-20), abs(direction) < vec3<f32>(1e-20));
    let inverse = 1.0 / safe;
    let a = (impostor.bounds_min - pad - origin) * inverse;
    let b = (impostor.bounds_max + pad - origin) * inverse;
    let lo = min(a, b);
    let hi = max(a, b);
    return vec2<f32>(max(max(lo.x, lo.y), max(lo.z, 0.0)), min(hi.x, min(hi.y, hi.z)));
}

// The ray `origin + direction * t` in the frame of view `cell`.
fn impostor_frame(level: u32, cell: vec2<u32>, origin: vec3<f32>, direction: vec3<f32>) -> ImpostorFrame {
    let last = f32(impostor.grid - 1u);
    let f = impostor_oct_decode(impostor.mapping, vec2<f32>(cell) / last);
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, -1.0), abs(f.y) > 0.999);
    let right = normalize(cross(up, f));
    let top = cross(f, right);
    let texel = 2.0 * impostor.radius / f32(impostor.square);
    let half_extent = 0.5 * vec2<f32>(impostor.frame) * texel;
    let scale = 0.5 / half_extent;
    let q = origin - impostor.center;
    var frame: ImpostorFrame;
    frame.level = level;
    frame.cell = cell;
    frame.start = vec3<f32>(dot(q, right) * scale.x + 0.5, dot(q, top) * scale.y + 0.5, dot(q, f) / impostor.radius);
    frame.step = vec3<f32>(dot(direction, right) * scale.x, dot(direction, top) * scale.y, dot(direction, f) / impostor.radius);
    return frame;
}
