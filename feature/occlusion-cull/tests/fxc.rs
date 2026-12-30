//! Compute shaders compile under FXC (see `test-support/fxc.rs`): Windows on ARM has no DXC. Slow.

#![cfg(windows)]

#[path = "../../../test-support/fxc.rs"]
mod fxc;

#[test]
fn compute_shaders_compile_under_fxc() {
    let Some(fxc_exe) = fxc::find_fxc() else {
        eprintln!("fxc not found; skipping");
        return;
    };
    let sources: Vec<(&str, String)> = vec![
        (
            "occlusion_cull",
            helio_core::shader::resolve_with(
                include_str!("../shaders/occlusion_cull.wgsl"),
                &[helio_mesh_api::DRAW_ROWS_SNIPPET],
            )
            .to_string(),
        ),
        (
            "compact_ranges",
            helio_core::shader::resolve(include_str!("../shaders/compact_ranges.wgsl")).to_string(),
        ),
    ];
    let mut failures = Vec::new();
    for (name, src) in sources {
        failures.extend(fxc::fxc_failures(&fxc_exe, name, &src));
    }
    // The occurrences through portal chains, with the snippets it composes.
    failures.extend(fxc::fxc_failures(
        &fxc_exe,
        "portal_occurrences",
        &helio_core::shader::resolve_with(
            include_str!("../shaders/portal_occurrences.wgsl"),
            &[
                helio_mesh_api::DRAW_ROWS_SNIPPET,
                helio_portal_api::PORTAL_CHAIN_SNIPPET,
            ],
        ),
    ));
    assert!(
        failures.is_empty(),
        "FXC rejected:\n{}",
        failures.join("\n")
    );
}
