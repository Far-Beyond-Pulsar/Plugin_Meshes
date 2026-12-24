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
    // The radiance the colour map's second layer is stored over; 0: the atlas
    // has no such layer, and the mesh gives off nothing.
    emissive: f32,
    // `impostor_light_through`: 0, the light through is the colour's.
    light_through: u32,
    _pad0: u32,
};

// The material map's level for an atlas level `lod`.
fn impostor_surface_lod(lod: f32) -> f32 {
    return max(lod - f32(impostor.surface_level), 0.0);
}

// How far behind a baked surface, in radii, a ray counts as hidden by it, so that another view is asked
// (the project setting `impostors.depth_shell`, `ImpostorMarch`).
override IMPOSTOR_SHELL: f32 = 0.12;
// Added to the level a pixel's size reads (`impostors.mip_bias`).
override IMPOSTOR_LOD_BIAS: f32 = -0.75;
// An upscaled view's further bias (`camera.view_info.x`), set by its rays.
var<private> impostor_scale_bias: f32;
// Colour, normal and material read between two levels (`impostors.trilinear`);
// the march's depth stays on the nearest whole level.
override IMPOSTOR_TRILINEAR: bool = true;
// Pull a random coverage threshold to its middle as a pixel gets smaller than an atlas texel
// (`impostors.settle_magnified_coverage`).
override IMPOSTOR_SETTLE_MAGNIFIED: bool = true;
// The view mapping (`impostor_oct_encode`, `impostor_view_blend`, ...) is the
// meshes api's `impostor_view_mapping.wgsl`, put in front of this file.

// An atlas's occupancy (`impostor_tiles.wgsl` builds it, the march reads it):
// word 0 is 1 once built, then per level and view, `IMPOSTOR_TILE_SIDE` rows of
// one word, bit c of row r set where a march at that level could find coverage
// in the frame's tile (c, r). `TILE_SIDE` of `tiles.rs`.
const IMPOSTOR_TILE_SIDE: u32 = 32u;
// Columns a depth range of the occupancy covers.
const IMPOSTOR_TILE_SEGMENT: u32 = 8u;

// The word of row `row` of view `view`'s tiles at `level`.
fn impostor_tile_row(level: u32, view: u32, row: u32) -> u32 {
    return 1u + (level * impostor.grid * impostor.grid + view) * IMPOSTOR_TILE_SIDE + row;
}

// The first of the two words of row `row`'s depth ranges, after every
// occupancy word: a half word a segment of `IMPOSTOR_TILE_SEGMENT` columns,
// the least depth texel of its occupied tiles low, the most high (255 and 0
// for none).
fn impostor_tile_depth(level: u32, view: u32, row: u32) -> u32 {
    let views = impostor.grid * impostor.grid;
    let rows = impostor.mips * views * IMPOSTOR_TILE_SIDE;
    return 1u + rows + 2u * ((level * views + view) * IMPOSTOR_TILE_SIDE + row);
}

// How deep a texel's surface is, in radii: the step of its 8-bit depth and a
// leaf seen aslant.
const IMPOSTOR_THICKNESS: f32 = 0.012;

// The near hulls of an atlas (`impostor_hull_build.wgsl` builds them,
// `impostor_hull_proxy.wgsl` reads them): word 0 is 1 once built, then per
// level, square block of views and corner cell, a vertex count and three words
// a vertex (mesh space). `hull.rs`.
const IMPOSTOR_HULL_LEVELS: u32 = 3u;
// Block sizes, from `IMPOSTOR_HULL_MIN_BLOCK` views a side.
const IMPOSTOR_HULL_BLOCKS: u32 = 3u;
const IMPOSTOR_HULL_MIN_BLOCK: u32 = 2u;
const IMPOSTOR_HULL_VERTICES: u32 = 48u;
const IMPOSTOR_HULL_WORDS: u32 = 145u;
const IMPOSTOR_HULL_UNUSABLE: u32 = 0xffffffffu;

fn impostor_hull_offset(level: u32, block: u32, cell: vec2<u32>) -> u32 {
    let grid = impostor.grid;
    let slot = (level * IMPOSTOR_HULL_BLOCKS + block - IMPOSTOR_HULL_MIN_BLOCK) * grid * grid
        + cell.y * grid + cell.x;
    return 1u + slot * IMPOSTOR_HULL_WORDS;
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

// The coverage threshold of a pixel whose size at the mesh is `footprint`, from the random draw
// `random` in 0..1. A pixel smaller than an atlas texel (a plant nearer than its atlas was baked for)
// reads a coverage that is only the bilinear ramp across the texel, not sub-texel detail; a random
// threshold on that ramp is a dither band as wide as the texel is in pixels, which a moving camera never
// resolves, and the ramp's middle is its edge. From one texel a pixel the threshold is the random one the
// temporal resolve averages.
fn impostor_settled_random(random: f32, footprint: f32) -> f32 {
    if !IMPOSTOR_SETTLE_MAGNIFIED {
        return random;
    }
    return mix(0.5, random, saturate(footprint * f32(impostor.square) / (2.0 * impostor.radius)));
}

// The random draw that sets how far a normal strays from its texel's axis, from `random` in 0..1.
// A pixel smaller than an atlas texel sees one spot of a texel whose spread stands for detail
// finer than the atlas holds: a normal drawn across the whole spread per pixel is salt-and-pepper
// shading (dark pixels where it faces away from the sun) that one frame never resolves. The
// spread narrows in proportion to the pixel's size in texels (a pixel a fifth of a texel draws
// within a fifth of it); from one texel a pixel it is the whole spread.
fn impostor_settled_spread(random: f32, footprint: f32) -> f32 {
    if !IMPOSTOR_SETTLE_MAGNIFIED {
        return random;
    }
    return random * saturate(footprint * f32(impostor.square) / (2.0 * impostor.radius));
}

// The level, with its fraction, whose texels are as large as `footprint` (a
// pixel's size in mesh units at the mesh), biased by the setting and kept
// within the atlas's levels.
fn impostor_lod(footprint: f32) -> f32 {
    let texel = 2.0 * impostor.radius / f32(impostor.square);
    let lod = log2(max(footprint / texel, 1e-6)) + IMPOSTOR_LOD_BIAS + impostor_scale_bias;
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

// The axes of view `cell`: across it, up it and towards its viewer.
fn impostor_view_basis(cell: vec2<u32>) -> mat3x3<f32> {
    let last = f32(impostor.grid - 1u);
    let f = impostor_oct_decode(impostor.mapping, vec2<f32>(cell) / last);
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, -1.0), abs(f.y) > 0.999);
    let right = normalize(cross(up, f));
    return mat3x3<f32>(right, cross(f, right), f);
}

// The ray `origin + direction * t` in the frame of view `cell`.
fn impostor_frame(level: u32, cell: vec2<u32>, origin: vec3<f32>, direction: vec3<f32>) -> ImpostorFrame {
    let basis = impostor_view_basis(cell);
    let right = basis[0];
    let top = basis[1];
    let f = basis[2];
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
