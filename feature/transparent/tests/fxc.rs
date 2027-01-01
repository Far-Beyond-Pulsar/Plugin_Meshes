//! The transparent drawer's programs compile under FXC (see
//! `test-support/fxc.rs`: Windows on ARM has no DXC): the shading program
//! with the default surface template and a material graph, the expanded
//! binding tier, unshadowed and with shadow maps (rays
//! need DXC), and the composite and blur programs. Slow.

#![cfg(windows)]

#[path = "../../../test-support/fxc.rs"]
mod fxc;

use helio_pass_transparent::{MediumDetail, SurfaceShadows, SurroundingLight};

const GRAPH: &str = "/*RADIANT_GRAPH_DECLARATIONS*/\nfn graph_tint() -> vec3<f32> { return vec3<f32>(0.5, 0.7, 1.0); }\n/*RADIANT_GRAPH_BODY*/\nalbedo = vec4<f32>(graph_tint(), 0.4);\nalpha = 0.4;\nmaterial_graph_transmission = 0.5;\n";

#[test]
fn transparent_programs_compile_under_fxc() {
    let Some(fxc_exe) = fxc::find_fxc() else {
        eprintln!("fxc not found; skipping");
        return;
    };
    let registry = helio_mats::RadiantTemplateRegistry::new();
    let template = registry.get(0).expect("class 0");
    let mut sources = vec![
        (
            "composite".to_string(),
            helio_core::shader::resolve(include_str!("../shaders/oit_composite.wgsl")).to_string(),
        ),
        (
            "blur".to_string(),
            include_str!("../shaders/background_blur.wgsl").to_string(),
        ),
    ];
    let lamps = helio_light_api::ForwardLampModel::Full;
    for (shadows, medium) in [
        (SurfaceShadows::None, MediumDetail::Grid),
        (SurfaceShadows::Maps, MediumDetail::Front),
    ] {
        for graph in ["", GRAPH] {
            // The expanded tier: the binding-array tier's texture array needs
            // wgpu's register assignment, which naga's fake bindings (one
            // register a binding) do not give (FXC X4610, overlapping ranges).
            {
                let mode = helio_mats::MaterialBindingMode::Expanded;
                let binding = helio_mats::MaterialBindingConfig {
                    mode,
                    max_textures: 4,
                };
                sources.push((
                    format!(
                        "transparent_{:?}_g{}_{mode:?}",
                        shadows,
                        u8::from(!graph.is_empty())
                    ),
                    helio_mats::compose_program(
                        template,
                        &helio_pass_transparent::shadowed_program(
                            shadows,
                            lamps,
                            SurroundingLight::Probes,
                            medium,
                            true,
                            binding,
                        ),
                        graph,
                        &helio_pass_transparent::program_snippets(shadows, lamps, true),
                        binding,
                        helio_mats::ProgramRole::Shading,
                    ),
                ));
            }
        }
    }
    let mut failures = Vec::new();
    for (name, src) in sources {
        // The pipeline constants at their defaults, as a pipeline built
        // without them sets them.
        let src: String = src
            .lines()
            .map(|line| match line.trim_start().strip_prefix("override ") {
                Some(rest) if rest.contains('=') => format!("const {rest}"),
                _ => line.to_string(),
            })
            .collect::<Vec<_>>()
            .join(
                "
",
            );
        failures.extend(fxc::fxc_failures_all_stages(&fxc_exe, &name, &src));
    }
    assert!(
        failures.is_empty(),
        "FXC rejected:\n{}",
        failures.join("\n")
    );
}
