// Shared helpers of the virtual-geometry shade modules. The includer declares
// `static_objects: array<vec4<u32>>` (the scene join's 240-byte rows as words
// by fours), `vg_published_words: array<vec4<u32>>` (the published rows, same layout),
// `vg_composed_parts: VgComposedTable`, `cameras: array<Camera, 2>` and
// `coordinate_spaces: array<mat4x4<f32>>`; `lib.rs` composes the row accessor
// (`vgs_row`, `vgs_row_read4`, `vgs_row_read`: `helio_vg_format::object_words_wgsl`) and the
// composed parts' rules before this text. A row word is tagged: read it only
// through those (`vgs_row_read4`: the four that hold the word).

const VGS_OBJ_WORDS: u32 = 60u;     // 240-byte StaticObjectRow
const VGS_OBJ_MATERIAL_SLOT: u32 = 2u;
const VGS_OBJ_TRANSFORM: u32 = 4u;
const VGS_OBJ_PREV_TRANSFORM: u32 = 20u;
// The normal matrix's columns; the fourth words of the first two are the crown
// sky occlusion's (`crown_sky_words`).
const VGS_OBJ_NORMAL_MAT: u32 = 36u;
// The bounding sphere: frame-space centre, radius.
const VGS_OBJ_BOUNDS: u32 = 48u;
// The material key: template class (raster flags above bit 16), graph hash.
const VGS_OBJ_VERTEX_OFFSET: u32 = 54u;
const VGS_OBJ_MATERIAL_CLASS: u32 = 55u;
const VGS_OBJ_GRAPH_LO: u32 = 56u;
const VGS_OBJ_GRAPH_HI: u32 = 57u;
const VGS_OBJ_FLAGS: u32 = 58u;
// `helio_mesh_api::INSTANCE_FLAG_SET` in them.
const VGS_OBJ_SET: u32 = 4194304u;
// `helio_mesh_api::INSTANCE_FLAG_REVERSED_FACES` in them.
const VGS_OBJ_REVERSED: u32 = 8388608u;
// `helio_mesh_api::INSTANCE_FLAG_NO_DECALS` in them.
const VGS_OBJ_NO_DECALS: u32 = 16777216u;
// `helio_mesh_api::INSTANCE_FLAG_TINT_SEED` in the row's flags: `vertex_offset` is a plant's tint seed.
const VGS_ROW_TINT_SEED: u32 = 131072u;
const VGS_INVALID: u32 = 0xffffffffu;
// What produced a pixel's surface, recorded by `vis_resolve` from the candidate
// that actually won the pixel (`helio_vg_format::debug_view::pixel_source`).
const VGS_SRC_NONE: u32 = 0u;  // not virtual geometry (classic raster, voxel, sky)
const VGS_SRC_HW: u32 = 1u;    // hardware raster
const VGS_SRC_SW: u32 = 2u;    // software raster

// The shade's points are the screen's pixels in this order: tiles of
// `VGS_POINT_TILE` pixels a side, row by row, each tile's own pixels row by row
// (the tiles of the last column and row are cut to the screen, so the order is
// a bijection of 0 .. width * height at any size). The materials' binning keeps
// runs of 64 consecutive points together, and a shade workgroup takes 64: in
// this order they are a square of the screen, which meets few clusters, rows,
// pages and texels, where a row of 64 pixels meets many.
// `cpu_ref::{POINT_TILE, point_of, point_pixel}` are the twins.
const VGS_POINT_TILE: u32 = 8u;

/// The point of pixel `px` of a target of `size` pixels.
fn vgs_point_of(px: vec2<u32>, size: vec2<u32>) -> u32 {
    let tile = px / VGS_POINT_TILE;
    let rows = min(VGS_POINT_TILE, size.y - tile.y * VGS_POINT_TILE);
    let cols = min(VGS_POINT_TILE, size.x - tile.x * VGS_POINT_TILE);
    return tile.y * VGS_POINT_TILE * size.x + tile.x * VGS_POINT_TILE * rows
        + (px.y % VGS_POINT_TILE) * cols + px.x % VGS_POINT_TILE;
}

/// The pixel of point `point` (less than `size.x * size.y`): `vgs_point_of`'s
/// inverse.
fn vgs_point_pixel(point: u32, size: vec2<u32>) -> vec2<u32> {
    let band = point / (VGS_POINT_TILE * size.x);
    let rows = min(VGS_POINT_TILE, size.y - band * VGS_POINT_TILE);
    let in_band = point - band * VGS_POINT_TILE * size.x;
    let column = in_band / (VGS_POINT_TILE * rows);
    let cols = min(VGS_POINT_TILE, size.x - column * VGS_POINT_TILE);
    let in_tile = in_band - column * VGS_POINT_TILE * rows;
    return vec2<u32>(column * VGS_POINT_TILE + in_tile % cols, band * VGS_POINT_TILE + in_tile / cols);
}

fn vgs_obj_mat4(base: u32) -> mat4x4<f32> {
    return mat4x4<f32>(vgs_obj_vec4(base), vgs_obj_vec4(base + 4u), vgs_obj_vec4(base + 8u), vgs_obj_vec4(base + 12u));
}

fn vgs_obj_vec4(base: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(vgs_row_read4(base));
}

fn vgs_space_id(row_word: u32) -> u32 {
    return vgs_flags_space(vgs_row_read(row_word + VGS_OBJ_FLAGS));
}

/// The coordinate space named by a row's flags.
fn vgs_flags_space(flags: u32) -> u32 {
    return (flags >> 8u) & 0xffu;
}

/// The part row of a triangle of cluster `cluster` (slot `cs`) whose first
/// local vertex is `v`: its cluster's first row plus the vertex's byte (a
/// triangle's vertices name one part; `vgd_vertex_part`). Read only for a
/// composed instance.
fn vgs_part_row(cs: u32, cluster: VgCluster, v: u32) -> u32 {
    return vg_cluster_part(cluster) + vgd_vertex_part(cs, cluster, v);
}

/// The matrix placing the vertices of instance `inst` (row `row_word`) of a
/// triangle of part row `part_row` (`vgs_part_row`): the object's transform,
/// times the part's enlargement for a composed instance.
fn vgs_model(inst: VgInstance, row_word: u32, part_row: u32, screen_height: f32) -> mat4x4<f32> {
    let m = vgs_obj_mat4(row_word + VGS_OBJ_TRANSFORM);
    if !vg_inst_composed(inst) { return m; }
    return m * vgs_enlargement(row_word, m, part_row, screen_height);
}

/// A composed part's enlargement in asset space, `m` its row's transform. These
/// modules place triangles a raster drew, so the part survived this frame's
/// thinning: this is what the raster's `vg_composed_place` applied, without
/// asking again whether it does.
fn vgs_enlargement(row_word: u32, m: mat4x4<f32>, part_row: u32, screen_height: f32) -> mat4x4<f32> {
    let part = vg_composed_part(vgs_composed_ref(row_word), part_row);
    return vg_composed_enlargement(part, m, cameras[0].view_proj, screen_height);
}

/// What a triangle's normals are multiplied by before the row's normal
/// matrix: identity, or its composed part's enlargement's (`vg_composed_normal`).
/// `m` is the row's transform, as `vgs_enlargement` takes it (not enlarged).
fn vgs_normal_pre(inst: VgInstance, row_word: u32, m: mat4x4<f32>, part_row: u32, screen_height: f32) -> mat3x3<f32> {
    if !vg_inst_composed(inst) {
        return mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    }
    return vg_composed_normal(vgs_composed_ref(row_word), part_row, m, cameras[0].view_proj, screen_height);
}

fn vgs_composed_ref(row_word: u32) -> VgComposedRef {
    let four = vgs_row_read4(row_word + VG_COMPOSED_ROW_RANK_WORD);
    return VgComposedRef(four[VG_COMPOSED_ROW_PARTS_WORD & 3u], four[VG_COMPOSED_ROW_RANK_WORD & 3u]);
}

/// Asset-space point to world space (`m` from `vgs_model`, then the row's
/// coordinate space).
fn vgs_world_pos(row_word: u32, m: mat4x4<f32>, p: vec3<f32>) -> vec3<f32> {
    let space = coordinate_spaces[vgs_space_id(row_word)];
    return (space * (m * vec4<f32>(p, 1.0))).xyz;
}

/// Exact perspective-correct barycentrics of the pixel whose NDC xy is `ndc`
/// in the (possibly near-plane-straddling) triangle with clip-space vertices
/// c0..c2. Solves `sum(b_i * (c_i.xy - ndc * c_i.w)) = 0` with `sum(b) = 1`:
/// the homogeneous weights ARE the perspective-correct ones, so no per-vertex
/// divide (and no clipping) is needed and the pixel ray is implicit.
fn vgs_bary(c0: vec4<f32>, c1: vec4<f32>, c2: vec4<f32>, ndc: vec2<f32>) -> vec3<f32> {
    let e0 = c0.xy - ndc * c0.w;
    let e1 = c1.xy - ndc * c1.w;
    let e2 = c2.xy - ndc * c2.w;
    let b = vec3<f32>(
        e1.x * e2.y - e2.x * e1.y,
        e2.x * e0.y - e0.x * e2.y,
        e0.x * e1.y - e1.x * e0.y,
    );
    let s = b.x + b.y + b.z;
    if abs(s) < 1e-30 {
        return vec3<f32>(1.0, 0.0, 0.0);
    }
    return b / s;
}

/// `vgs_bary` at a pixel, and how far it moves to the next pixel along +x and
/// +y: the difference of the solves there, from this one alone.
struct VgsBary {
    at: vec3<f32>,
    dx: vec3<f32>,
    dy: vec3<f32>,
}

/// `step`: the NDC a pixel moves along +x and along +y. A weight's numerator is
/// linear in the pixel's NDC (its quadratic terms cancel), so the neighbour's is
/// this one's plus `step` times its slope, exactly; the perspective divide is
/// then done there, not linearised. The difference is taken before the divide:
/// two solves subtracted lose their digits in a triangle far larger than a
/// pixel.
fn vgs_bary_steps(c0: vec4<f32>, c1: vec4<f32>, c2: vec4<f32>, ndc: vec2<f32>, step: vec2<f32>) -> VgsBary {
    let e0 = c0.xy - ndc * c0.w;
    let e1 = c1.xy - ndc * c1.w;
    let e2 = c2.xy - ndc * c2.w;
    let n = vec3<f32>(
        e1.x * e2.y - e2.x * e1.y,
        e2.x * e0.y - e0.x * e2.y,
        e0.x * e1.y - e1.x * e0.y,
    );
    let along_x = vec3<f32>(
        c2.w * e1.y - c1.w * e2.y,
        c0.w * e2.y - c2.w * e0.y,
        c1.w * e0.y - c0.w * e1.y,
    ) * step.x;
    let along_y = vec3<f32>(
        c1.w * e2.x - c2.w * e1.x,
        c2.w * e0.x - c0.w * e2.x,
        c0.w * e1.x - c1.w * e0.x,
    ) * step.y;
    let s = n.x + n.y + n.z;
    var at = vec3<f32>(1.0, 0.0, 0.0);
    if abs(s) >= 1e-30 { at = n / s; }
    return VgsBary(at, vgs_bary_step(n, s, at, along_x), vgs_bary_step(n, s, at, along_y));
}

// The weights a step away, whose numerators are `n + along`, less those here
// (`at`, the numerators `n` over their sum `s`; `vgs_bary`'s stand-in where a
// sum is nothing).
fn vgs_bary_step(n: vec3<f32>, s: f32, at: vec3<f32>, along: vec3<f32>) -> vec3<f32> {
    let more = along.x + along.y + along.z;
    let there = s + more;
    if abs(there) < 1e-30 { return vec3<f32>(1.0, 0.0, 0.0) - at; }
    if abs(s) < 1e-30 { return (n + along) / there - at; }
    return (along - at * more) / there;
}

fn vgs_pixel_ndc(pixel: vec2<f32>, size: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(pixel.x / size.x * 2.0 - 1.0, 1.0 - pixel.y / size.y * 2.0);
}

/// The barycentrics a pixel is shaded at: `exact` (`vgs_bary` at its centre) kept
/// inside the triangle. The raster snaps vertices to a sub-pixel grid, so a
/// centre it covers can lie just outside the exact edge, where a sliver's
/// weights grow without bound.
fn vgs_covered_bary(exact: vec3<f32>) -> vec3<f32> {
    let uv = clamp(exact.yz, vec2<f32>(0.0), vec2<f32>(1.0));
    return vec3<f32>(1.0 - uv.x - uv.y, uv.x, uv.y);
}
