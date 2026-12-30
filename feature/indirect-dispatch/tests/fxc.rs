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
    let sources: Vec<(&str, String)> = vec![(
        "indirect_dispatch",
        helio_core::shader::resolve_with(
            include_str!("../shaders/indirect_dispatch.wgsl"),
            &[
                helio_mesh_api::DRAW_ROWS_SNIPPET,
                helio_mesh_api::REPRESENTATION_SNIPPET,
            ],
        )
        .to_string(),
    )];
    let mut failures = Vec::new();
    for (name, src) in sources {
        failures.extend(fxc::fxc_failures(&fxc_exe, name, &src));
    }
    assert!(
        failures.is_empty(),
        "FXC rejected:\n{}",
        failures.join("\n")
    );
}
