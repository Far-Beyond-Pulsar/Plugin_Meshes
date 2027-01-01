// Composed instances (`helio_vg_format::INST_COMPOSED`; Rust mirror and docs:
// `helio_vg_format::composed`). Prepend `helio_vg_format::WGSL` and
// `helio_clade_format::THINNING_WGSL` (the part rules: one owner), and
// declare `vg_composed_parts: VgComposedTable` before this text.
//
// A composed instance places an asset cooked from parts with their own level
// chains (`helio_vg_build::build_part_chains`): each cluster holds some parts
// of a bundle at one level (`VG_CLUSTER_FLAG_PARTS`); a vertex's part row is the
// cluster's first row (`vg_cluster_part`) plus the vertex's byte
// (`vgd_vertex_part`). A cluster's first row is its own
// (`VG_COMPOSED_KIND_CLUSTER`): the span of its parts' ranks and what bounds
// their sizes, so the cull drops a cluster none of whose parts is drawn this
// frame with one row read (`vg_composed_cluster_survives`). Its object row (in
// `vg_published_objects`) names where the asset's part rows start (word
// `VG_COMPOSED_ROW_PARTS_WORD`) and the placement's rank offset (word
// `VG_COMPOSED_ROW_RANK_WORD`).
// Thinning and enlargement are per part, so per vertex: every stage that places
// a vertex applies `vg_composed_place` of its part row (the enlargement, or the
// part collapsed to its centre when thinned out this frame), recomputed from
// the same row; the cull tests a cluster grown by `vg_composed_growth_px`.
//
// Dither (`composed::dither_flags`, off by default): the cull and the rasters
// draw `dither` times a density's pieces (`vg_composed_place_at`), and each
// pixel of one is kept with the share that makes the expected covered area the
// undithered set's (`vg_composed_keep`, tested per pixel by the rasters with the
// hand-over's mask). The dense tier keeps every pixel, so it draws the
// undithered set.

// `ComposedHeader`: the part rules' settings and this frame's rotation. 48 B (a row of the
// table: the parts follow at the same stride).
struct VgComposedHeader {
    tuning: MpTuning,
    frame: u32,
    flags: u32,
    // 0: levels by error; n > 0: level n - 1 of every piece (`ComposedHeader::forced_level`).
    forced_level: u32,
    // The highlighted prototype's first part row + 1; 0: none (`ComposedHeader::highlight`).
    highlight: u32,
}

// `ComposedPart`: one part at one level, in its asset's space; or, with
// `VG_COMPOSED_KIND_CLUSTER`, what a cluster's parts are together (the second
// line of each field that differs). 48 B.
struct VgComposedPart {
    // The point the part is enlarged about, and its bounding radius.
    // A cluster: the centre of a sphere holding its parts' spheres, and the
    // largest of their radii.
    centre: vec3<f32>,
    radius: f32,
    // Unit axis of an elongated part (needle, tube); zero for none.
    // A cluster: x is the radius of the sphere at `centre`.
    axis: vec3<f32>,
    // A tube's mean radius; 0 for anything else.
    // A cluster: the largest mean radius times widening, 0 unless all are tubes.
    tube_radius: f32,
    // The part's index among the asset's parts (its thinning rank is
    // `mp_part_rank(piece, offset)`).
    // A cluster: the lowest `mp_rank_of(piece)` of its parts.
    piece: u32,
    // `MP_KIND_*` flags, `VG_COMPOSED_KIND_CLUSTER`, the row's level from bit
    // `VG_COMPOSED_KIND_LEVEL_SHIFT` (8 bits).
    // A cluster: the extent of its ranks from bit `VG_COMPOSED_KIND_EXTENT_SHIFT`.
    kind: u32,
    // The level's own tube widening, already in its geometry (a cluster: 1).
    level_widen: f32,
    // The plant's kind word (`PlantTuning::word`: exponents, twig cap, thinning size; 0 the settings alone).
    exponents: u32,
}

struct VgComposedTable {
    header: VgComposedHeader,
    parts: array<VgComposedPart>,
}

// `ComposedHeader::flags`: survivors rotate every frame (temporal thinning).
const VG_COMPOSED_TEMPORAL: u32 = 1u;
// `composed::DITHER_SHIFT`: the dither factor in the flags, in sixteenths (8 bits; 0: off).
const VG_COMPOSED_DITHER_SHIFT: u32 = 8u;
// `composed::SHADE_LIFT_SHIFT`: the lifted share of the baked shade in the flags, in 63rds (6 bits).
const VG_COMPOSED_SHADE_LIFT_SHIFT: u32 = 2u;
// The share of the baked shade the flags leave (`composed::shade_kept`).
fn vg_composed_shade_kept(flags: u32) -> f32 {
    return 1.0 - f32((flags >> VG_COMPOSED_SHADE_LIFT_SHIFT) & 63u) / 63.0;
}
// `composed::FORCED_LEVEL_MASK` / `HASHED_CUT_OUT`: the level in `forced_level`, and the
// rasters' hashed cut-out above it.
const VG_COMPOSED_FORCED_LEVEL_MASK: u32 = 0xffu;
const VG_COMPOSED_HASHED_CUT_OUT: u32 = 0x100u;
// A keep word (`vg_composed_keep`) whose part keeps every pixel.
const VG_COMPOSED_KEEP_ALL: u32 = 0xffffffffu;
// The whole of a pixel in a keep word's level (`MESH_DISSOLVE_ONE`).
const VG_COMPOSED_KEEP_ONE: u32 = 32768u;
// Words of a composed object row (`StaticObjectRow::first_index`,
// `StaticObjectRow::index_count`, which a composed row does not use for a
// mesh range): the first part row of its asset, and the placement's rank offset
// (`placement_offset`).
const VG_COMPOSED_ROW_PARTS_WORD: u32 = 53u;
const VG_COMPOSED_ROW_RANK_WORD: u32 = 52u;
// `composed::KIND_LEVEL_SHIFT`: a part row's level in its `kind` word.
const VG_COMPOSED_KIND_LEVEL_SHIFT: u32 = 8u;
// `composed::KIND_CLUSTER`: the row describes a cluster, not a part.
const VG_COMPOSED_KIND_CLUSTER: u32 = 8u;
// `composed::KIND_EXTENT_SHIFT`: a cluster row's rank extent, in units of 2^16
// rounded up (`VG_COMPOSED_EXTENT_ALL`: the whole circle of ranks).
const VG_COMPOSED_KIND_EXTENT_SHIFT: u32 = 16u;
const VG_COMPOSED_EXTENT_ALL: u32 = 0xffffu;
// Nearest view depth a part's pixel size is taken at (metres).
const VG_COMPOSED_MIN_DEPTH: f32 = 0.01;
// What the rounding of a point placed and projected may be, over the size of the
// terms it is summed from (`composed::DEPTH_ROUNDING`).
const VG_COMPOSED_DEPTH_ROUNDING: f32 = 1.9073486e-6;

// Where a composed cluster's part is, from its object row's two words.
struct VgComposedRef {
    parts: u32,
    rank: u32,
}

fn vg_composed_part(r: VgComposedRef, part: u32) -> VgComposedPart {
    return vg_composed_parts.parts[r.parts + part];
}

// Pixels one asset unit of `part` covers at the part's nearest point to the
// eye (the decision's `px_per_unit`), placed by `m` and seen through the
// view-projection `vp` (any pass has it; its row y has length proj[1][1] and
// clip w is the view depth). The depth stops at `VG_COMPOSED_MIN_DEPTH`. An
// orthographic `vp` (a shadow view) covers as many pixels at every depth.
fn vg_composed_px_per_unit(m: mat4x4<f32>, part: VgComposedPart, vp: mat4x4<f32>, screen_height: f32) -> f32 {
    let scale = max(length(m[0].xyz), max(length(m[1].xyz), length(m[2].xyz)));
    let c = (m * vec4<f32>(part.centre, 1.0)).xyz;
    let depth = (vp * vec4<f32>(c, 1.0)).w;
    let ly = length(vec3<f32>(vp[0][1], vp[1][1], vp[2][1]));
    let d = select(max(depth - part.radius * scale, VG_COMPOSED_MIN_DEPTH), 1.0, vg_composed_orthographic(vp));
    return scale * ly * 0.5 * screen_height / d;
}

// Whether `vp` projects without depth (its clip w row has no direction).
fn vg_composed_orthographic(vp: mat4x4<f32>) -> bool {
    return all(vec3<f32>(vp[0][3], vp[1][3], vp[2][3]) == vec3<f32>(0.0));
}

fn vg_composed_kind(part: VgComposedPart) -> MpPieceKind {
    return MpPieceKind(part.radius, part.tube_radius, part.kind, part.exponents);
}

// How many times the thinned set's pieces are drawn by drawers that keep each
// pixel with the matching share (`composed::dither_factor`): 1 off.
fn vg_composed_dither() -> f32 {
    return max(f32((vg_composed_parts.header.flags >> VG_COMPOSED_DITHER_SHIFT) & 0xffu) * 0.0625, 1.0);
}

// Whether the part is drawn this frame when `dither` times its density of the
// pieces are (1: `mp_thin` with its rank and the frame's rotation).
fn vg_composed_drawn(r: VgComposedRef, part: VgComposedPart, m: mat4x4<f32>, vp: mat4x4<f32>, screen_height: f32, dither: f32) -> bool {
    let h = vg_composed_parts.header;
    let ppu = vg_composed_px_per_unit(m, part, vp, screen_height);
    let rank = mp_part_rank(part.piece, r.rank);
    let temporal = (h.flags & VG_COMPOSED_TEMPORAL) != 0u;
    if dither <= 1.0 {
        return mp_thin(vg_composed_kind(part), part.level_widen, ppu, rank, h.frame, temporal, h.tuning).scale > 0.0;
    }
    let density = mp_thin_density(vg_composed_kind(part), part.level_widen, ppu, h.tuning);
    return mp_survives_at(rank, min(density * dither, 1.0), h.frame, temporal);
}

// Whether some drawer draws the part this frame (the cull's test): with the
// dither, the wider set.
fn vg_composed_survives(r: VgComposedRef, part: VgComposedPart, m: mat4x4<f32>, vp: mat4x4<f32>, screen_height: f32) -> bool {
    return vg_composed_drawn(r, part, m, vp, screen_height, vg_composed_dither());
}

// What a drawer of the wider set keeps of part row `row`'s pixels, packed: the
// share in the low 16 bits (of `VG_COMPOSED_KEEP_ONE`), the part's dither key
// above; `VG_COMPOSED_KEEP_ALL` when every pixel is its own. The pieces drawn
// times this share is the part's density, so the expected covered area is the
// undithered set's.
fn vg_composed_keep(r: VgComposedRef, row: u32, m: mat4x4<f32>, vp: mat4x4<f32>, screen_height: f32) -> u32 {
    let dither = vg_composed_dither();
    if dither <= 1.0 {
        return VG_COMPOSED_KEEP_ALL;
    }
    let part = vg_composed_part(r, row);
    let density = mp_thin_density(vg_composed_kind(part), part.level_widen,
        vg_composed_px_per_unit(m, part, vp, screen_height), vg_composed_parts.header.tuning);
    let drawn = min(density * dither, 1.0);
    if density >= drawn {
        return VG_COMPOSED_KEEP_ALL;
    }
    let level = u32(density / drawn * f32(VG_COMPOSED_KEEP_ONE) + 0.5);
    if level >= VG_COMPOSED_KEEP_ONE {
        return VG_COMPOSED_KEEP_ALL;
    }
    // Hashed again: the ranks drawn are a short arc, their high bits alike.
    return level | (mp_rank_of(mp_part_rank(part.piece, r.rank)) & 0xffff0000u);
}

// At least the pixels one asset unit covers at the nearest point of any part of
// the cluster row `row` (`vg_composed_px_per_unit` of each): taken at the nearest
// point of the sphere that holds them all. The sphere is placed by a bound of
// the matrix's largest stretch (`vg_stretch_bound`), and the depth gives way by the
// rounding of its terms.
fn vg_composed_cluster_px_per_unit(m: mat4x4<f32>, row: VgComposedPart, vp: mat4x4<f32>, screen_height: f32) -> f32 {
    let xx = dot(m[0].xyz, m[0].xyz);
    let yy = dot(m[1].xyz, m[1].xyz);
    let zz = dot(m[2].xyz, m[2].xyz);
    let scale = sqrt(max(xx, max(yy, zz)));
    let stretch = vg_stretch_bound(m);
    let reach = row.axis.x * stretch;
    let c = (m * vec4<f32>(row.centre, 1.0)).xyz;
    let depth = (vp * vec4<f32>(c, 1.0)).w;
    let terms = length(vec3<f32>(vp[0][3], vp[1][3], vp[2][3])) * (length(m[3].xyz) + length(row.centre) * stretch + reach) + abs(vp[3][3]);
    let ly = length(vec3<f32>(vp[0][1], vp[1][1], vp[2][1]));
    let d = select(max(depth - reach - terms * VG_COMPOSED_DEPTH_ROUNDING, VG_COMPOSED_MIN_DEPTH), 1.0, vg_composed_orthographic(vp));
    return scale * ly * 0.5 * screen_height / d;
}

// Whether any part of the cluster row `row` (`VG_COMPOSED_KIND_CLUSTER`) may be
// drawn this frame: its span of ranks, rotated by the placement and the frame,
// against the ranks drawn at the largest density its parts can have. Never
// false while `vg_composed_survives` holds for one of them.
fn vg_composed_cluster_survives(r: VgComposedRef, row: VgComposedPart, m: mat4x4<f32>, vp: mat4x4<f32>, screen_height: f32) -> bool {
    let h = vg_composed_parts.header;
    var density = mp_span_density(vg_composed_kind(row), vg_composed_cluster_px_per_unit(m, row, vp, screen_height), h.tuning);
    let dither = vg_composed_dither();
    if dither > 1.0 {
        density = min(density * dither, 1.0);
    }
    let code = row.kind >> VG_COMPOSED_KIND_EXTENT_SHIFT;
    let extent = select(code << 16u, 0xffffffffu, code == VG_COMPOSED_EXTENT_ALL);
    return mp_span_survives_at(row.piece + r.rank, extent, density, h.frame, (h.flags & VG_COMPOSED_TEMPORAL) != 0u);
}

// The enlargement of a surviving part: `mp_thin` asked as if it survives (rank
// 0, no rotation: what it enlarges by does not depend on the rank), as the
// asset-space matrix about the part's centre. Foliage grows uniformly, a
// needle across its axis, a thin tube's radius by its widening over the
// level's own (across its axis; exact for a straight tube, its mean radius on
// a tapered one).
// The enlargement's two factors: along the part's axis (x) and across it (y).
fn vg_composed_factors(part: VgComposedPart, m: mat4x4<f32>, vp: mat4x4<f32>, screen_height: f32) -> vec2<f32> {
    return vg_composed_factors_at(part, vg_composed_px_per_unit(m, part, vp, screen_height));
}

// The same at `ppu` pixels a unit.
fn vg_composed_factors_at(part: VgComposedPart, ppu: f32) -> vec2<f32> {
    let h = vg_composed_parts.header;
    let t = mp_thin(vg_composed_kind(part), part.level_widen, ppu, 0u, 0u, false, h.tuning);
    let tube = t.widen / max(part.level_widen, 1.0e-6);
    var along = t.scale;
    var across = t.scale * tube;
    if t.across != 0u {
        along = 1.0;
    }
    if dot(part.axis, part.axis) == 0.0 {
        across = along;
    }
    return vec2<f32>(along, across);
}

fn vg_composed_enlargement(part: VgComposedPart, m: mat4x4<f32>, vp: mat4x4<f32>, screen_height: f32) -> mat4x4<f32> {
    let f = vg_composed_factors(part, m, vp, screen_height);
    let along = f.x;
    let across = f.y;
    // L = across * I + (along - across) * a a^T; p' = c + L (p - c).
    let a = part.axis;
    let k = along - across;
    let l = mat3x3<f32>(
        vec3<f32>(across, 0.0, 0.0) + k * a.x * a,
        vec3<f32>(0.0, across, 0.0) + k * a.y * a,
        vec3<f32>(0.0, 0.0, across) + k * a.z * a,
    );
    let t3 = part.centre - l * part.centre;
    return mat4x4<f32>(vec4<f32>(l[0], 0.0), vec4<f32>(l[1], 0.0), vec4<f32>(l[2], 0.0), vec4<f32>(t3, 1.0));
}

// The asset-space matrix that places the vertices of part row `row` with
// `dither` times the pieces drawn: its enlargement, or, when the part is thinned
// out this frame, the part collapsed to its centre (its triangles cover
// nothing, so no stage draws or shades them).
fn vg_composed_place_at(r: VgComposedRef, row: u32, m: mat4x4<f32>, vp: mat4x4<f32>, screen_height: f32, dither: f32) -> mat4x4<f32> {
    let part = vg_composed_part(r, row);
    if !vg_composed_drawn(r, part, m, vp, screen_height, dither) {
        return mat4x4<f32>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(part.centre, 1.0));
    }
    return vg_composed_enlargement(part, m, vp, screen_height);
}

// The placement for a drawer that keeps every pixel of what it draws (the dense
// tier): the undithered set.
fn vg_composed_place(r: VgComposedRef, row: u32, m: mat4x4<f32>, vp: mat4x4<f32>, screen_height: f32) -> mat4x4<f32> {
    return vg_composed_place_at(r, row, m, vp, screen_height, 1.0);
}

// The matrix that places a composed vertex of part row `row`: the object's
// `m` times `vg_composed_place`.
fn vg_composed_matrix(r: VgComposedRef, row: u32, m: mat4x4<f32>, vp: mat4x4<f32>, screen_height: f32) -> mat4x4<f32> {
    return m * vg_composed_place(r, row, m, vp, screen_height);
}

// The same for a drawer that applies `vg_composed_keep` to each pixel: the
// wider set of the dither.
fn vg_composed_matrix_dithered(r: VgComposedRef, row: u32, m: mat4x4<f32>, vp: mat4x4<f32>, screen_height: f32) -> mat4x4<f32> {
    return m * vg_composed_place_at(r, row, m, vp, screen_height, vg_composed_dither());
}

// How far, in pixels, an enlarged part of a cluster reaches at most, `row` the
// cluster's first row (its parts share one class, so one row's rules hold for
// all): the rules
// enlarge a part only while it is smaller on screen than their target
// (`mp_part_px`, `mp_twig_px`) and to about that, more by the boost an
// exponent above 1 adds (`max_boost` or the twig cap to the excess power), a
// needle across its axis up to `max_boost` squared. The cull grows a cluster's
// bounds by this many pixels at its distance; thinned parts collapse inside.
fn vg_composed_growth_px(r: VgComposedRef, row: u32) -> f32 {
    return vg_composed_growth_px_of(vg_composed_part(r, row));
}

fn vg_composed_growth_px_of(part: VgComposedPart) -> f32 {
    let t = vg_composed_parts.header.tuning;
    let kind = vg_composed_kind(part);
    let e = max(mp_exponents(kind), vec2<f32>(1.0));
    let b = max(mp_max_boost(kind, t), 1.0);
    let leaf_power = select(e.x - 1.0, 2.0 * e.x - 1.0, (part.kind & MP_KIND_NEEDLE) != 0u);
    let leaf = mp_part_px(kind, t) * pow(b, leaf_power);
    let twig = mp_twig_px(kind, t) * pow(max(mp_twig_cap(kind, t), 1.0), e.y - 1.0);
    return max(leaf, twig);
}

// What a composed vertex's normals (part row `row`) are multiplied by before the object's
// normal matrix (then normalized): the inverse transpose of its part's
// enlargement up to scale, I + (across / along - 1) a a^T (L is symmetric).
// Exact for an affine enlargement; a tapered tube's taper is scaled with it,
// so its slope changes by across / along, which this keeps exact.
fn vg_composed_normal(r: VgComposedRef, row: u32, m: mat4x4<f32>, vp: mat4x4<f32>, screen_height: f32) -> mat3x3<f32> {
    let part = vg_composed_part(r, row);
    let f = vg_composed_factors(part, m, vp, screen_height);
    let k = f.y / max(f.x, 1.0e-6) - 1.0;
    let a = part.axis;
    return mat3x3<f32>(
        vec3<f32>(1.0, 0.0, 0.0) + k * a.x * a,
        vec3<f32>(0.0, 1.0, 0.0) + k * a.y * a,
        vec3<f32>(0.0, 0.0, 1.0) + k * a.z * a,
    );
}
