// Clade thinning rules, the GPU twin of `helio_clade_format::thinning` (one owner: that
// module; this snippet is included by the passes that cull plant pieces). Every function here
// returns exactly what its Rust twin returns for the same inputs (tested on a software adapter).
//
// WGSL has no 64-bit integers in the core language, so the rank's 64-bit mixer runs on pairs of
// 32-bit words (x = low, y = high).

fn mp_add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}

// The full 64-bit product of two 32-bit words.
fn mp_mul32(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let lo = (p00 & 0xffffu) | (mid << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return vec2<u32>(lo, hi);
}

// The low 64 bits of a 64 x 64-bit product.
fn mp_mul64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let low = mp_mul32(a.x, b.x);
    return vec2<u32>(low.x, low.y + a.x * b.y + a.y * b.x);
}

// x ^ (x >> s), 0 < s < 32.
fn mp_xorshift64(x: vec2<u32>, s: u32) -> vec2<u32> {
    let shifted = vec2<u32>((x.x >> s) | (x.y << (32u - s)), x.y >> s);
    return x ^ shifted;
}

// `rank_of`: the stable thinning rank of instance `i` (splitmix64's high word).
fn mp_rank_of(i: u32) -> u32 {
    var x = mp_add64(vec2<u32>(i, 0u), vec2<u32>(0x7f4a7c15u, 0x9e3779b9u));
    x = mp_mul64(mp_xorshift64(x, 30u), vec2<u32>(0x1ce4e5b9u, 0xbf58476du));
    x = mp_mul64(mp_xorshift64(x, 27u), vec2<u32>(0x133111ebu, 0x94d049bbu));
    x = mp_xorshift64(x, 31u);
    return x.y;
}

// `part_rank`: the rank of piece `piece` of a prototype in a placement whose offset is `offset`
// (`placement_offset`, hashed where the placement is written).
fn mp_part_rank(piece: u32, offset: u32) -> u32 {
    return mp_rank_of(piece) + offset;
}

// `threshold`: a density in (0, 1] as the rank below which an instance is drawn; 0 draws none.
fn mp_threshold(density: f32) -> u32 {
    return u32(clamp(density, 0.0, 1.0) * 4294967040.0);
}

// `survives_at`: whether an instance of rank `rank` is drawn at `density` in frame `frame`, the
// rank rotated by `frame` golden-ratio steps of 2^32 (`temporal` false: the same set every frame).
fn mp_survives_at(rank: u32, density: f32, frame: u32, temporal: bool) -> bool {
    if density >= 1.0 {
        return true;
    }
    let u = select(rank, rank + frame * 0x9e3779b9u, temporal);
    return u < mp_threshold(density);
}

// `span_survives_at`: whether any rank of the span `start ..= start + extent` (wrapping) may be
// drawn at `density` in frame `frame`. The drawn ranks are `0 .. t`: the span starts among them,
// or passes 2^32 and reaches 0.
fn mp_span_survives_at(start: u32, extent: u32, density: f32, frame: u32, temporal: bool) -> bool {
    if density >= 1.0 {
        return true;
    }
    let u = select(start, start + frame * 0x9e3779b9u, temporal);
    let t = mp_threshold(density);
    return t != 0u && (u < t || extent > ~u);
}

// `density_for`: the density at which pieces of projected size `piece_px` are thinned so survivors
// stay at `min_px`, at least 1 / max_boost^2.
fn mp_density_for(piece_px: f32, min_px: f32, max_boost: f32) -> f32 {
    let r = piece_px / max(min_px, 1.0e-3);
    return clamp(r * r, 1.0 / max(max_boost * max_boost, 1.0), 1.0);
}

// `Tuning`: the draw-time settings of the decision (32 bytes).
struct MpTuning {
    pixel_error: f32,
    solid_error_scale: f32,
    min_part_px: f32,
    max_boost: f32,
    min_twig_px: f32,
    max_twig_len_px: f32,
    max_twig_widen: f32,
    _pad: f32,
}

const MP_KIND_NEEDLE: u32 = 1u;
const MP_KIND_SOLID: u32 = 2u;
const MP_KIND_FOLIAGE: u32 = 4u;

// `PieceKind` (16 bytes): bounding radius and tube radius in the piece's units, `MP_KIND_*` flags.
struct MpPieceKind {
    radius: f32,
    tube_radius: f32,
    flags: u32,
    // What the cook chose for the piece's plant (`thinning::PlantTuning::word`; 0: the settings
    // alone). Read through `mp_exponents`, `mp_twig_cap`, `mp_part_px` and `mp_twig_px`.
    plant: u32,
}

// One exponent code (9 bits: its 1/256 grid index XOR 128; 0 is 1). Integers only: no float16.
fn mp_exponent(code: u32) -> f32 {
    return 0.5 + f32((code & 0x1ffu) ^ 128u) * 0.00390625;
}

// `PlantTuning::exponents`: (leaves, twigs).
fn mp_exponents(kind: MpPieceKind) -> vec2<f32> {
    return vec2<f32>(mp_exponent(kind.plant), mp_exponent(kind.plant >> 9u));
}

// `PlantTuning::twig_cap`: the setting, or the smaller of it and the plant's (code c: 2 << c).
fn mp_twig_cap(kind: MpPieceKind, t: MpTuning) -> f32 {
    let c = (kind.plant >> 18u) & 3u;
    return select(t.max_twig_widen, min(t.max_twig_widen, f32(2u << c)), c != 0u);
}

// `PlantTuning::part_px`: the setting, or it scaled by the plant's choice over 2 (code c: 2.25 - 0.25 c).
fn mp_part_px(kind: MpPieceKind, t: MpTuning) -> f32 {
    let c = (kind.plant >> 20u) & 7u;
    return select(t.min_part_px, t.min_part_px * (2.25 - 0.25 * f32(c)) / 2.0, c != 0u);
}

// `PlantTuning::max_boost`: the setting, or it scaled by the plant's choice over 3 (code c: 2 + 2 c).
// A setting of 1 (no growth) stays 1.
fn mp_max_boost(kind: MpPieceKind, t: MpTuning) -> f32 {
    let c = (kind.plant >> 25u) & 3u;
    return select(t.max_boost, t.max_boost * (2.0 + 2.0 * f32(c)) / 3.0, c != 0u && t.max_boost > 1.0);
}

// `PlantTuning::twig_px`: the setting, or it scaled by the plant's choice (code c: 1.25 - 0.25 c).
fn mp_twig_px(kind: MpPieceKind, t: MpTuning) -> f32 {
    let c = (kind.plant >> 23u) & 3u;
    return select(t.min_twig_px, t.min_twig_px * (1.25 - 0.25 * f32(c)), c != 0u);
}

// What `mp_thin` decides: enlargement (0: thinned out), tube widening, `across` (1: the
// enlargement is across a needle's axis only).
struct MpThinned {
    scale: f32,
    widen: f32,
    across: u32,
}

// `pixel_error_of`: the projected error a piece's level is chosen under. A caller picks the level
// as `decide` does: the first level with the fewest triangles among those with
// `error * px_per_unit <= mp_pixel_error(..)`, level 0 when none.
fn mp_pixel_error(kind: MpPieceKind, t: MpTuning) -> f32 {
    return select(t.pixel_error, t.pixel_error * t.solid_error_scale, (kind.flags & MP_KIND_SOLID) != 0u);
}

// `thin`: the thinning after the level is chosen (`level_widen` its own tube widening).
fn mp_thin(kind: MpPieceKind, level_widen: f32, px_per_unit: f32, rank: u32, frame: u32, temporal: bool, t: MpTuning) -> MpThinned {
    var out = MpThinned(1.0, level_widen, 0u);
    let diameter_px = 2.0 * kind.radius * px_per_unit;
    if t.min_part_px > 0.0 && (kind.flags & MP_KIND_FOLIAGE) != 0u {
        let density = mp_density_for(diameter_px, mp_part_px(kind, t), mp_max_boost(kind, t));
        let across = (kind.flags & MP_KIND_NEEDLE) != 0u && density < 1.0;
        out.across = select(0u, 1u, across);
        let e = mp_exponents(kind);
        let area_grown = select(1.0 / sqrt(clamp(density, 1.0e-4, 1.0)), 1.0 / density, across);
        let grown = select(area_grown, pow(area_grown, e.x), e.x != 1.0);
        out.scale = select(0.0, grown, mp_survives_at(rank, density, frame, temporal));
    }
    if t.min_twig_px > 0.0 && kind.tube_radius > 0.0 && diameter_px <= t.max_twig_len_px {
        let width_px = 2.0 * kind.tube_radius * out.widen * px_per_unit;
        let density = clamp(width_px / mp_twig_px(kind, t), 1.0 / max(mp_twig_cap(kind, t), 1.0), 1.0);
        if mp_survives_at(rank, density, frame, temporal) {
            let e = mp_exponents(kind);
            out.widen = select(out.widen / density, out.widen * pow(1.0 / density, e.y), e.y != 1.0);
        } else {
            out.scale = 0.0;
        }
    }
    return out;
}

// `thin_density`: the lower of a piece's foliage and tube densities, 1 where neither rule thins
// it. `mp_thin` draws a piece exactly when `mp_survives_at(rank, this, ..)`.
fn mp_thin_density(kind: MpPieceKind, level_widen: f32, px_per_unit: f32, t: MpTuning) -> f32 {
    let diameter_px = 2.0 * kind.radius * px_per_unit;
    var density = 1.0;
    if t.min_part_px > 0.0 && (kind.flags & MP_KIND_FOLIAGE) != 0u {
        density = mp_density_for(diameter_px, mp_part_px(kind, t), mp_max_boost(kind, t));
    }
    if t.min_twig_px > 0.0 && kind.tube_radius > 0.0 && diameter_px <= t.max_twig_len_px {
        let width_px = 2.0 * kind.tube_radius * level_widen * px_per_unit;
        density = min(density, clamp(width_px / mp_twig_px(kind, t), 1.0 / max(mp_twig_cap(kind, t), 1.0), 1.0));
    }
    return density;
}

// `SPAN_SLACK`: more than the rounding by which a piece's own evaluation may differ from a span's.
const MP_SPAN_SLACK: f32 = 1.0001;

// `span_density`: a density no piece of a group is drawn over. `kind` describes the group: the
// largest radius; the largest tube radius times level widening, 0 when some piece is no tube;
// `MP_KIND_FOLIAGE` only when every piece has it. `px_per_unit` is at least any piece's.
fn mp_span_density(kind: MpPieceKind, px_per_unit: f32, t: MpTuning) -> f32 {
    let ppu = px_per_unit * MP_SPAN_SLACK;
    let diameter_px = 2.0 * kind.radius * ppu;
    var density = 1.0;
    if t.min_part_px > 0.0 && (kind.flags & MP_KIND_FOLIAGE) != 0u {
        density = mp_density_for(diameter_px, mp_part_px(kind, t), mp_max_boost(kind, t));
    }
    // Every piece is at most this long on screen, so where this holds the rule thins every one.
    if t.min_twig_px > 0.0 && kind.tube_radius > 0.0 && diameter_px <= t.max_twig_len_px {
        let width_px = 2.0 * kind.tube_radius * ppu;
        density = min(density, clamp(width_px / mp_twig_px(kind, t), 1.0 / max(mp_twig_cap(kind, t), 1.0), 1.0));
    }
    return density * MP_SPAN_SLACK;
}
