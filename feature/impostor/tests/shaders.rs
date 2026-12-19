//! The frame shaders compose and validate.

use helio_pass_impostor::pass::{conservative_draw_source, cull_source, draw_source, snippets};
use helio_pass_impostor::{shadow_snippets, shadow_source};

fn validate(name: &str, source: &str) {
    let source = helio_core::shader::resolve_with(source, snippets());
    validate_resolved(name, &source);
}

fn validate_resolved(name: &str, source: &str) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("{name}: {error:?}"));
}

#[test]
fn the_cull_shader_is_valid() {
    validate("impostor_cull", cull_source());
}

#[test]
fn the_gbuffer_shader_is_valid() {
    validate("impostor_gbuffer", &draw_source());
}

#[test]
fn the_conservative_gbuffer_shader_declares_early_depth() {
    let source = conservative_draw_source();
    assert!(source.contains("@early_depth_test(less_equal)"), "fs_main lost its declaration");
    validate("impostor_gbuffer_conservative", &source);
}

#[test]
fn the_bake_trace_shader_is_valid() {
    const DECLARED: &str = "override OCCLUSION: bool = false;";
    let source = helio_pass_impostor::bake::trace_source();
    assert!(source.contains(DECLARED));
    for (name, value) in [("surface", false), ("occlusion", true)] {
        validate_resolved(
            &format!("impostor_bake_trace_{name}"),
            &source.replace(DECLARED, &format!("const OCCLUSION: bool = {value};")),
        );
    }
}

#[test]
fn the_shadow_caster_shader_is_valid() {
    let source = helio_core::shader::resolve_with(&shadow_source(), shadow_snippets()).into_owned();
    validate_resolved("impostor_shadow", &source);
}

#[cfg(windows)]
#[test]
fn the_shadow_caster_shader_compiles_under_fxc() {
    let Some(fxc_exe) = fxc::find_fxc() else {
        eprintln!("fxc not found; skipping");
        return;
    };
    let source = helio_core::shader::resolve_with(&shadow_source(), shadow_snippets()).into_owned();
    let failures = fxc::fxc_failures(&fxc_exe, "impostor_shadow", &source);
    assert!(
        failures.is_empty(),
        "FXC rejected:
{}",
        failures.join(
            "
"
        )
    );
}

#[cfg(windows)]
#[path = "../../../test-support/fxc.rs"]
mod fxc;

/// Windows on ARM has no DXC. Slow.
#[cfg(windows)]
#[test]
fn the_cull_shader_compiles_under_fxc() {
    let Some(fxc_exe) = fxc::find_fxc() else {
        eprintln!("fxc not found; skipping");
        return;
    };
    let failures = fxc::fxc_failures(
        &fxc_exe,
        "impostor_cull",
        &helio_core::shader::resolve_with(cull_source(), snippets()),
    );
    assert!(
        failures.is_empty(),
        "FXC rejected:\n{}",
        failures.join("\n")
    );
}

/// The bake runs on the machine that cooks the asset, which may be a Windows
/// on ARM one. FXC takes no overrides, so both values are compiled.
#[cfg(windows)]
#[test]
fn the_bake_trace_shader_compiles_under_fxc() {
    let Some(fxc_exe) = fxc::find_fxc() else {
        eprintln!("fxc not found; skipping");
        return;
    };
    const DECLARED: &str = "override OCCLUSION: bool = false;";
    let source = helio_pass_impostor::bake::trace_source();
    assert!(source.contains(DECLARED));
    let mut failures = Vec::new();
    for (name, value) in [("surface", false), ("occlusion", true)] {
        failures.extend(fxc::fxc_failures(
            &fxc_exe,
            &format!("impostor_bake_trace_{name}"),
            &source.replace(DECLARED, &format!("const OCCLUSION: bool = {value};")),
        ));
    }
    assert!(
        failures.is_empty(),
        "FXC rejected:\n{}",
        failures.join("\n")
    );
}

/// `DIRECTIONAL_VISIBILITY` is a 2D array (`helio_frame_api::lighting`): the
/// tracer reads an earlier occluder's and writes its own as one, or the
/// lighting's and the clouds' bind groups are rejected.
#[test]
fn the_traced_resolve_keeps_the_directional_visibility_an_array() {
    use helio_pass_impostor::traced;
    let source = helio_core::shader::resolve_with(traced::resolve_source(), &traced::traced_snippets())
        .into_owned();
    let module = naga::front::wgsl::parse_str(&source).expect("the resolve shader parses");
    for wanted in ["prior", "visibility"] {
        let (_, global) = module
            .global_variables
            .iter()
            .find(|(_, global)| global.name.as_deref() == Some(wanted))
            .unwrap_or_else(|| panic!("no `{wanted}` binding"));
        assert!(
            matches!(
                module.types[global.ty].inner,
                naga::TypeInner::Image { arrayed: true, .. }
            ),
            "`{wanted}` is not a texture array"
        );
    }
}

#[test]
fn the_traced_shadow_shaders_are_valid() {
    use helio_pass_impostor::traced;
    let snippets = traced::traced_snippets();
    for (name, source) in [
        ("impostor_trace_grid", traced::grid_source()),
        ("impostor_trace", traced::screen_source()),
        (
            "impostor_trace_resolve",
            traced::resolve_source().to_owned(),
        ),
        (
            "impostor_trace_debug",
            include_str!("../shaders/traced_debug.wgsl").to_owned(),
        ),
    ] {
        let source = helio_core::shader::resolve_with(&source, &snippets).into_owned();
        validate_resolved(name, &source);
    }
}

/// The march's skip walk (`impostor_coarse_test`, binding 7 of the atlas's group) is in every program
/// that marches an atlas through `impostor_trace`, each of which validates above or here, and its
/// constants are the format crate's, which the grids are built with.
#[test]
fn every_marching_shader_has_the_skip_walk_with_the_format_s_constants() {
    use helio_impostor_format::{COARSE_DEPTH_SLACK, COARSE_GUARD, COARSE_TOP};
    use helio_pass_impostor::{views, BatchTracer};
    let march = helio_pass_impostor::MARCH_WGSL;
    for line in [
        "@group(1) @binding(7) var<storage, read> impostor_coarse: array<u32>;".to_owned(),
        format!("const IMPOSTOR_COARSE_TOP: u32 = {COARSE_TOP}u;"),
        format!("const IMPOSTOR_COARSE_GUARD: f32 = {COARSE_GUARD:?};"),
        format!("const IMPOSTOR_COARSE_SLACK: f32 = {COARSE_DEPTH_SLACK:?};"),
        // `ImpostorDesc::coarse`, which `AtlasGpu::set_coarse_skip` writes.
        "    coarse: u32,".to_owned(),
    ] {
        assert!(march.contains(&line), "{line}");
    }
    let batch = BatchTracer::shader_source();
    validate_resolved("impostor_batch", &batch);
    let shadow = helio_core::shader::resolve_with(&shadow_source(), shadow_snippets()).into_owned();
    for (name, source) in [
        ("impostor_gbuffer", draw_source()),
        ("impostor_gbuffer_conservative", conservative_draw_source()),
        ("impostor_gbuffer_debug", views::debug_draw_source()),
        ("impostor_gbuffer_debug_conservative", views::conservative_debug_source()),
        ("impostor_overlay", views::march_source()),
        ("impostor_shadow", shadow),
        ("impostor_batch", batch),
    ] {
        assert!(source.contains("fn impostor_coarse_test("), "{name} marches without the skip walk");
        assert!(source.contains("impostor_coarse[2u * level]"), "{name}");
    }
    // The debug programs count the walk's work.
    let debug = helio_core::shader::resolve_with(&views::debug_draw_source(), &views::view_snippets()).into_owned();
    assert!(debug.contains("STAT_COARSE_LOOKUPS") && debug.contains("STAT_COARSE_DISMISSED"));
    validate_resolved("impostor_gbuffer_debug", &debug);
    let conservative =
        helio_core::shader::resolve_with(&views::conservative_debug_source(), &views::view_snippets()).into_owned();
    validate_resolved("impostor_gbuffer_debug_conservative", &conservative);
}
