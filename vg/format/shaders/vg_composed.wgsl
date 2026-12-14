// Composed instances (`helio_vg_format::INST_COMPOSED`; Rust mirror and docs:
// `helio_vg_format::composed`). Prepend `helio_vg_format::WGSL` and
// `helio_clade_format::THINNING_WGSL` (the part rules: one owner), and
// declare `vg_composed_parts: VgComposedTable` before this text.
//
// A composed instance places an asset cooked from parts with their own level
// chains (`helio_vg_build::build_part_chains`): each cluster holds a bundle of
// parts at one level (`VG_CLUSTER_FLAG_PARTS`); a vertex's part row is the
// cluster's first row (`vg_cluster_part`) plus the vertex's byte
// (`vgd_vertex_part`). Its object row (in `vg_composed_objects`) names where
// the asset's part rows start (word `VG_COMPOSED_ROW_PARTS_WORD`) and the
// first thinning rank of the placement (word `VG_COMPOSED_ROW_RANK_WORD`).
// Thinning and enlargement are per part, so per vertex: every stage that places
// a vertex applies `vg_composed_place` of its part row (the enlargement, or the
// part collapsed to its centre when thinned out this frame), recomputed from
// the same row; the cull tests a cluster grown by `vg_composed_growth_bound`.

// `ComposedHeader`: the part rules' settings and this frame's rotation. 48 B (a row of the
// table: the parts follow at the same stride).
struct VgComposedHeader {
    tuning: MpTuning,
    frame: u32,
    flags: u32,
    // 0: levels by error; n > 0: level n - 1 of every piece (`ComposedHeader::forced_level`).
    forced_level: u32,
    _pad1: u32,
}

// `ComposedPart`: one part at one level, in its asset's space. 48 B.
struct VgComposedPart {
    // The point the part is enlarged about, and its bounding radius.
    centre: vec3<f32>,
    radius: f32,
    // Unit axis of an elongated part (needle, tube); zero for none.
    axis: vec3<f32>,
    // A tube's mean radius; 0 for anything else.
    tube_radius: f32,
    // The part's index among the asset's parts (its thinning rank is
    // `mp_rank_of(rank_base + piece)`).
    piece: u32,
    // `MP_KIND_*` flags, and the row's level from bit `VG_COMPOSED_KIND_LEVEL_SHIFT`.
    kind: u32,
    // The level's own tube widening, already in its geometry.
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
// Words of a composed object row (`StaticObjectRow::first_index`,
// `StaticObjectRow::index_count`, which a composed row does not use for a
// mesh range): the first part row of its asset, and its first thinning rank.
const VG_COMPOSED_ROW_PARTS_WORD: u32 = 53u;
const VG_COMPOSED_ROW_RANK_WORD: u32 = 52u;
// `composed::KIND_LEVEL_SHIFT`: a part row's level in its `kind` word.
const VG_COMPOSED_KIND_LEVEL_SHIFT: u32 = 8u;
// Nearest view depth a part's pixel size is taken at (metres).
const VG_COMPOSED_MIN_DEPTH: f32 = 0.01;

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
// clip w is the view depth). The depth stops at `VG_COMPOSED_MIN_DEPTH`.
fn vg_composed_px_per_unit(m: mat4x4<f32>, part: VgComposedPart, vp: mat4x4<f32>, screen_height: f32) -> f32 {
    let scale = max(length(m[0].xyz), max(length(m[1].xyz), length(m[2].xyz)));
    let c = (m * vec4<f32>(part.centre, 1.0)).xyz;
    let depth = (vp * vec4<f32>(c, 1.0)).w;
    let ly = length(vec3<f32>(vp[0][1], vp[1][1], vp[2][1]));
    let d = max(depth - part.radius * scale, VG_COMPOSED_MIN_DEPTH);
    return scale * ly * 0.5 * screen_height / d;
}

fn vg_composed_kind(part: VgComposedPart) -> MpPieceKind {
    return MpPieceKind(part.radius, part.tube_radius, part.kind, part.exponents);
}

// Whether the part survives this frame's thinning (`mp_thin` with its rank and
// the frame's rotation).
fn vg_composed_survives(r: VgComposedRef, part: VgComposedPart, m: mat4x4<f32>, vp: mat4x4<f32>, screen_height: f32) -> bool {
    let h = vg_composed_parts.header;
    let ppu = vg_composed_px_per_unit(m, part, vp, screen_height);
    let t = mp_thin(vg_composed_kind(part), part.level_widen, ppu, mp_rank_of(r.rank + part.piece),
        h.frame, (h.flags & VG_COMPOSED_TEMPORAL) != 0u, h.tuning);
    return t.scale > 0.0;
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

// The asset-space matrix that places the vertices of part row `row`: its
// enlargement, or, when the part is thinned out this frame, the part collapsed
// to its centre (its triangles cover nothing, so no stage draws or shades them).
fn vg_composed_place(r: VgComposedRef, row: u32, m: mat4x4<f32>, vp: mat4x4<f32>, screen_height: f32) -> mat4x4<f32> {
    let part = vg_composed_part(r, row);
    if !vg_composed_survives(r, part, m, vp, screen_height) {
        return mat4x4<f32>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(part.centre, 1.0));
    }
    return vg_composed_enlargement(part, m, vp, screen_height);
}

// The matrix that places a composed vertex of part row `row`: the object's
// `m` times `vg_composed_place`.
fn vg_composed_matrix(r: VgComposedRef, row: u32, m: mat4x4<f32>, vp: mat4x4<f32>, screen_height: f32) -> mat4x4<f32> {
    return m * vg_composed_place(r, row, m, vp, screen_height);
}

// How far, in pixels, an enlarged part of row `row`'s bundle reaches at most
// (its parts share one class, so the first row's rules hold for all): the rules
// enlarge a part only while it is smaller on screen than their target
// (`mp_part_px`, `min_twig_px`) and to about that, more by the boost an
// exponent above 1 adds (`max_boost` or the twig cap to the excess power), a
// needle across its axis up to `max_boost` squared. The cull grows a cluster's
// bounds by this many pixels at its distance; thinned parts collapse inside.
fn vg_composed_growth_px(r: VgComposedRef, row: u32) -> f32 {
    let part = vg_composed_part(r, row);
    let t = vg_composed_parts.header.tuning;
    let kind = vg_composed_kind(part);
    let e = max(mp_exponents(kind), vec2<f32>(1.0));
    let b = max(t.max_boost, 1.0);
    let leaf_power = select(e.x - 1.0, 2.0 * e.x - 1.0, (part.kind & MP_KIND_NEEDLE) != 0u);
    let leaf = mp_part_px(kind, t) * pow(b, leaf_power);
    let twig = t.min_twig_px * pow(max(mp_twig_cap(kind, t), 1.0), e.y - 1.0);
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
