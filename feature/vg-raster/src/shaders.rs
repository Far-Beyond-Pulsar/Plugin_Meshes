//! WGSL source assembly. There is no `#include`: each kernel is the
//! concatenation of the shared declarations and its own file.

pub const FORMAT: &str = helio_vg_format::WGSL;
pub const BINDINGS: &str = include_str!("../shaders/vg_bindings.wgsl");
/// THE position/index/attribute decode, shared by every VG pass
/// (`helio_vg_format::DECODE_WGSL`).
pub const DECODE: &str = helio_vg_format::DECODE_WGSL;
/// A skinned instance's vertices ([`helio_vg_format::skin`]), after [`DECODE`].
pub const SKIN: &str = helio_vg_format::skin::WGSL;
/// Volume cells ([`helio_vg_format::GpuCluster::FLAG_CELLS`]), and how the cut-out rasters draw
/// one: every cluster of them is in their bins (`vg_cull.wgsl`).
pub const CELLS: &str = helio_vg_format::CELLS_WGSL;
pub const CELL_PLACE: &str = include_str!("../shaders/vg_cell_place.wgsl");
pub const RASTER_COMMON: &str = include_str!("../shaders/vg_raster_common.wgsl");
pub const HW_RASTER: &str = include_str!("../shaders/vg_hw_raster.wgsl");
pub const SW_RASTER: &str = include_str!("../shaders/vg_sw_raster.wgsl");
pub const SW_BIN: &str = include_str!("../shaders/vg_sw_bin.wgsl");
/// Tiled shared-memory raster kernel (the software raster without 64-bit atomics).
pub const TILE_RASTER: &str = include_str!("../shaders/vg_tile_raster.wgsl");
/// Alpha-masked Tier 1 (`vs_masked`, `fs_masked`).
pub const HW_RASTER_MASKED: &str = include_str!("../shaders/vg_hw_raster_masked.wgsl");
/// The cut-out test of a depth map (`fs_depth_masked`), after [`HW_RASTER_MASKED`].
pub const DEPTH_MASKED: &str = include_str!("../shaders/vg_depth_masked.wgsl");
/// Several depth maps of one atlas in one pass (`vg_in_tile`), after [`HW_RASTER`] or
/// [`HW_RASTER_MASKED`].
pub const DEPTH_TILES: &str = include_str!("../shaders/vg_depth_tiles.wgsl");
/// Alpha-masked Tier 2, 64-bit atomic kernel (`sw_raster_masked_main`).
pub const SW_RASTER_MASKED: &str = include_str!("../shaders/vg_sw_raster_masked.wgsl");
/// A composed cluster's part placements, computed once a part in workgroup memory (the kernels
/// that hold one cluster a workgroup: [`SW_RASTER`], [`SW_RASTER_MASKED`], [`SW_BIN`]).
pub const CLUSTER_PLACE: &str = include_str!("../shaders/vg_cluster_place.wgsl");
/// `vg_tri_cover_at`: coverage plus barycentrics (masked software kernel only).
pub const TRI_COVER: &str = include_str!("../shaders/vg_tri_cover.wgsl");
/// The 64-bit software kernels' tile counters, summed in workgroup memory and written once a
/// tile a workgroup ([`SW_RASTER`], [`SW_RASTER_MASKED`]).
pub const TILE_COUNT: &str = include_str!("../shaders/vg_tile_count.wgsl");
/// `vg_chain_clipped` of a run drawn through another space (group 3,
/// `//!use portal_chain`; `VgRasterConfig::chain_clip`).
pub const CHAIN_CLIP: &str = include_str!("../shaders/vg_chain_clip.wgsl");
/// `vg_chain_clipped` of a run drawn where its instances are: never clipped
/// (no bindings, compiled away).
pub const CHAIN_CLIP_NONE: &str = "fn vg_chain_clipped(instance: u32, world: vec3<f32>, pixel: vec2<i32>) -> bool {\n    return false;\n}\n";

/// `embedded`, or its file's text on disk while shaders start from disk
/// (`helio_core::shader::hot::source_text`).
fn file(name: &str, embedded: &'static str) -> std::borrow::Cow<'static, str> {
    helio_core::shader::hot::source_text(
        env!("CARGO_MANIFEST_DIR"),
        &format!("shaders/{name}"),
        embedded,
    )
}

fn chain_clip(enabled: bool) -> &'static str {
    if enabled {
        CHAIN_CLIP
    } else {
        CHAIN_CLIP_NONE
    }
}

/// Group 0 ([`BINDINGS`]) with its object accessor `vg_object` (plain and
/// composed rows, `helio_vg_format::object_row_wgsl`), its instance-context
/// accessor `vg_context` (the cull's row when it wrote one, else the same row
/// built from the object row: `helio_vg_format::instance_context_wgsl`, the
/// one owner of that choice) and the composed parts' rules
/// (`helio_vg_format::composed`).
pub fn scene_bindings() -> String {
    format!(
        "{BINDINGS}\n{}\n{}\n{}",
        helio_vg_format::object_row_wgsl(
            "vg_object",
            "VgObject",
            "vg_objects",
            "vg_published_objects"
        ),
        helio_vg_format::instance_context_wgsl(
            "vg_context",
            "vg_instances",
            "vg_contexts",
            "vg_object",
            "vg_object_matrix(row)",
            // The two words of a composed row, in `VgObject::rest` (the row's words from 20).
            "row.rest[VG_COMPOSED_ROW_PARTS_WORD - 20u]",
            "row.rest[VG_COMPOSED_ROW_RANK_WORD - 20u]",
            "row.head[0]",
        ),
        helio_vg_format::composed::wgsl()
    )
}

/// Group 0 bindings 1 (page pool) and 2 (asset quant) read by [`DECODE`], and 10 (the
/// poses) read by [`SKIN`].
pub fn decode_bindings() -> String {
    helio_vg_format::decode_bindings_wgsl(0, 1, 2)
        + &helio_vg_format::skin::poses_binding_wgsl(0, 10)
}

fn join(parts: &[&str]) -> String {
    parts.join("\n")
}

fn scene(extra: &[&str], clip: bool) -> String {
    let db = decode_bindings();
    let sb = scene_bindings();
    let mut parts: Vec<&str> = vec![FORMAT, &sb, &db, DECODE, SKIN, chain_clip(clip)];
    parts.extend_from_slice(extra);
    join(&parts)
}

/// Tier 1 vertex + fragment module (`clip`: a run drawn through another
/// space, [`CHAIN_CLIP`]).
pub fn hw_raster_source(clip: bool) -> String {
    scene(&[HW_RASTER], clip)
}
/// Tier 2 with 64-bit atomics (`sw_raster_main`).
pub fn sw_raster_source(clip: bool) -> String {
    scene(&[RASTER_COMMON, CLUSTER_PLACE, TILE_COUNT, SW_RASTER], clip)
}
/// Tier 2 fallback binner (`sw_bin_main`; bins triangles, writes no pixel).
pub fn sw_bin_source() -> String {
    scene(&[RASTER_COMMON, CLUSTER_PLACE, SW_BIN], false)
}
/// Tiled raster kernel (`tile_raster_main`).
pub fn tile_raster_source(clip: bool) -> String {
    scene(&[RASTER_COMMON, TILE_RASTER], clip)
}
/// Tier 1 masked module; the alpha bindings are group 1 starting at binding 0.
pub fn hw_masked_source(binding: helio_mats::MaterialBindingConfig, clip: bool) -> String {
    let db = decode_bindings();
    let sb = scene_bindings();
    let alpha = helio_mats::vg_alpha::drawing_bindings_wgsl(binding, 1, 0);
    format!(
        "{}{}",
        helio_mats::vg_alpha::module_header(binding),
        join(&[
            FORMAT,
            &sb,
            &db,
            DECODE,
            SKIN,
            CELLS,
            CELL_PLACE,
            chain_clip(clip),
            &alpha,
            helio_mats::vg_alpha::WGSL,
            helio_mats::vg_alpha::UV_WGSL,
            helio_mesh_api::HASHED_ALPHA_WGSL,
            &file("vg_hw_raster_masked.wgsl", HW_RASTER_MASKED)
        ])
    )
}
/// [`hw_masked_source`] with the fragment stage of a depth map ([`crate::depth`]), and with
/// `tiles` a vertex stage that draws several in one pass (`vs_depth_tiles`).
pub fn depth_masked_source(binding: helio_mats::MaterialBindingConfig, tiles: bool) -> String {
    let source = hw_masked_source(binding, false) + &file("vg_depth_masked.wgsl", DEPTH_MASKED);
    if !tiles {
        return source;
    }
    depth_tiles_source(
        source,
        "let v = hw_masked_vertex(vi, draw_instance + bin_first);
    var out = vg_in_tile(v.pos);
    out.uv = v.uv;
    out.material = v.material;
    out.keep = v.keep;
    out.square = v.square;
    return out;",
    )
}
/// The solid surfaces of a depth map: Tier 1's vertex stage, or with `tiles` the one that draws
/// several maps in one pass (`vs_depth_tiles`).
pub fn depth_solid_source(tiles: bool) -> String {
    let source = hw_raster_source(false);
    if !tiles {
        return source;
    }
    depth_tiles_source(
        source,
        "return vg_in_tile(hw_vertex(vi, draw_instance + bin_first).pos);",
    )
}
/// `source` with [`DEPTH_TILES`] and its entry point, whose text is `body`.
fn depth_tiles_source(source: String, body: &str) -> String {
    let tiles = file("vg_depth_tiles.wgsl", DEPTH_TILES);
    format!(
        "enable clip_distances;
{source}
{tiles}
@vertex
fn vs_depth_tiles(
    @builtin(vertex_index) vi: u32,
    @builtin(instance_index) draw_instance: u32,
    @location(0) bin_first: u32,
) -> TileVsOut {{
    {body}
}}
"
    )
}
/// Tier 2 masked module (64-bit atomics); the alpha bindings are group 2 starting at binding 0.
pub fn sw_masked_source(binding: helio_mats::MaterialBindingConfig, clip: bool) -> String {
    let own = |name: &str, embedded: &str| match std::env::var("VG_SW_SOURCE") {
        Ok(dir) => std::fs::read_to_string(format!("{dir}/{name}")).unwrap(),
        Err(_) => embedded.to_string(),
    };
    let (cells, place, common) = (own("vg_cells.wgsl", CELLS), own("vg_cell_place.wgsl", CELL_PLACE), own("vg_raster_common.wgsl", RASTER_COMMON));
    let db = decode_bindings();
    let sb = scene_bindings();
    let alpha = helio_mats::vg_alpha::bindings_wgsl(binding, 2, 0);
    format!(
        "{}{}",
        helio_mats::vg_alpha::module_header(binding),
        join(&[
            FORMAT,
            &sb,
            &db,
            DECODE,
            SKIN,
            &cells,
            &place,
            chain_clip(clip),
            &common,
            CLUSTER_PLACE,
            TILE_COUNT,
            TRI_COVER,
            &alpha,
            helio_mats::vg_alpha::WGSL,
            helio_mats::vg_alpha::UV_WGSL,
            helio_mesh_api::HASHED_ALPHA_WGSL,
            &own("vg_sw_raster_masked.wgsl", SW_RASTER_MASKED)
        ])
    )
}
/// Every module with a label, for validation.
pub fn all_sources() -> Vec<(&'static str, String)> {
    let bindless = helio_mats::MaterialBindingConfig {
        mode: helio_mats::MaterialBindingMode::BindingArray,
        max_textures: 256,
    };
    let expanded = helio_mats::MaterialBindingConfig {
        mode: helio_mats::MaterialBindingMode::Expanded,
        max_textures: 11,
    };
    let mut sources = vec![
        ("vg_sw_bin", sw_bin_source()),
        (
            "vg_depth_masked (bindless)",
            depth_masked_source(bindless, false),
        ),
        (
            "vg_depth_masked (expanded)",
            depth_masked_source(expanded, false),
        ),
    ];
    for (clip, suffix) in [(false, ""), (true, " (chain clip)")] {
        let label =
            |name: &str| -> &'static str { Box::leak(format!("{name}{suffix}").into_boxed_str()) };
        sources.extend([
            (
                label("vg_hw_raster_masked (bindless)"),
                hw_masked_source(bindless, clip),
            ),
            (
                label("vg_hw_raster_masked (expanded)"),
                hw_masked_source(expanded, clip),
            ),
            (
                label("vg_sw_raster_masked (bindless)"),
                sw_masked_source(bindless, clip),
            ),
            (
                label("vg_sw_raster_masked (expanded)"),
                sw_masked_source(expanded, clip),
            ),
            (label("vg_hw_raster"), hw_raster_source(clip)),
            (label("vg_sw_raster"), sw_raster_source(clip)),
            (label("vg_tile_raster"), tile_raster_source(clip)),
        ]);
    }
    sources
}
