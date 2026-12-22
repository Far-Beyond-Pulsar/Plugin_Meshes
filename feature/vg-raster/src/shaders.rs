//! WGSL source assembly. There is no `#include`: each kernel is the
//! concatenation of the shared declarations and its own file.

pub const FORMAT: &str = helio_vg_format::WGSL;
pub const BINDINGS: &str = include_str!("../shaders/vg_bindings.wgsl");
/// THE position/index/attribute decode, shared by every VG pass
/// (`helio_vg_format::DECODE_WGSL`).
pub const DECODE: &str = helio_vg_format::DECODE_WGSL;
pub const RASTER_COMMON: &str = include_str!("../shaders/vg_raster_common.wgsl");
pub const HW_RASTER: &str = include_str!("../shaders/vg_hw_raster.wgsl");
pub const SW_RASTER: &str = include_str!("../shaders/vg_sw_raster.wgsl");
pub const SW_BIN: &str = include_str!("../shaders/vg_sw_bin.wgsl");
/// Reusable tiled shared-memory raster kernel (Tier 2 fallback, Tier 3 base).
pub const TILE_RASTER: &str = include_str!("../shaders/vg_tile_raster.wgsl");
pub const TILE_CLASSIFY: &str = include_str!("../shaders/vg_tile_classify.wgsl");
/// Alpha-masked Tier 1 (`vs_masked`, `fs_masked`).
pub const HW_RASTER_MASKED: &str = include_str!("../shaders/vg_hw_raster_masked.wgsl");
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
    helio_core::shader::hot::source_text(env!("CARGO_MANIFEST_DIR"), &format!("shaders/{name}"), embedded)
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
        helio_vg_format::object_row_wgsl("vg_object", "VgObject", "vg_objects", "vg_composed_objects"),
        helio_vg_format::instance_context_wgsl(
            "vg_context",
            "vg_instances",
            "vg_contexts",
            "vg_object",
            "vg_object_matrix(row)",
            // The two words of a composed row, in `VgObject::rest` (the row's words from 20).
            "row.rest[VG_COMPOSED_ROW_PARTS_WORD - 20u]",
            "row.rest[VG_COMPOSED_ROW_RANK_WORD - 20u]",
        ),
        helio_vg_format::composed::wgsl()
    )
}

/// Group 0 bindings 1 (page pool) and 2 (asset quant) read by [`DECODE`].
pub fn decode_bindings() -> String {
    helio_vg_format::decode_bindings_wgsl(0, 1, 2)
}

fn join(parts: &[&str]) -> String {
    parts.join("\n")
}

fn scene(extra: &[&str], clip: bool) -> String {
    let db = decode_bindings();
    let sb = scene_bindings();
    let mut parts: Vec<&str> = vec![FORMAT, &sb, &db, DECODE, chain_clip(clip)];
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
    let alpha = helio_mats::vg_alpha::bindings_wgsl(binding, 1, 0);
    format!(
        "{}{}",
        helio_mats::vg_alpha::module_header(binding),
        join(&[
            FORMAT,
            &sb,
            &db,
            DECODE,
            chain_clip(clip),
            &alpha,
            helio_mats::vg_alpha::WGSL,
            helio_mats::vg_alpha::UV_WGSL,
            &file("vg_hw_raster_masked.wgsl", HW_RASTER_MASKED)
        ])
    )
}
/// Tier 2 masked module (64-bit atomics); the alpha bindings are group 2 starting at binding 0.
pub fn sw_masked_source(binding: helio_mats::MaterialBindingConfig, clip: bool) -> String {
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
            chain_clip(clip),
            RASTER_COMMON,
            CLUSTER_PLACE,
            TILE_COUNT,
            TRI_COVER,
            &alpha,
            helio_mats::vg_alpha::WGSL,
            helio_mats::vg_alpha::UV_WGSL,
            &file("vg_sw_raster_masked.wgsl", SW_RASTER_MASKED)
        ])
    )
}
/// `classify_kept_main`, `classify_new_main` and `dense_args_main` (standalone,
/// no scene bindings; the cull's tile-block constants are prepended).
pub fn tile_classify_source() -> String {
    format!("{}{}", helio_pass_vg_cull::tile_block_wgsl(), TILE_CLASSIFY)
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
        ("vg_tile_classify", tile_classify_source()),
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
