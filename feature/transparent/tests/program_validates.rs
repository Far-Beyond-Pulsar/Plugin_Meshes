//! The transparent drawer's programs as the pass compiles them (its program
//! with the media composite, every built-in surface template and the demo's
//! custom ones, with and without a material graph, both binding tiers, the
//! shading and feedback roles, unshadowed, with shadow maps and traced, lit in full and as points), and
//! the composite and blur programs, validate with naga.

use helio_light_api::ForwardLampModel;
use helio_mats::{ProgramRole, RadiantTemplateRegistry};
use helio_pass_transparent::{program_snippets, shadowed_program, MediumDetail, SurfaceShadows};

fn validate(name: &str, source: &str) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("{name}: {error:?}"));
}

/// A material graph's two parts as `materials_component` emits them: one
/// module-scope declaration and a body over the template's locals.
const GRAPH: &str = "/*RADIANT_GRAPH_DECLARATIONS*/\nfn graph_tint() -> vec3<f32> { return vec3<f32>(0.5, 0.7, 1.0); }\n/*RADIANT_GRAPH_BODY*/\nalbedo = vec4<f32>(graph_tint(), 0.4);\nalpha = 0.4;\nmaterial_graph_transmission = 0.5;\nroughness = 0.1;\n";

#[test]
fn the_transparent_program_composes_with_every_template_and_validates() {
    let mut registry = RadiantTemplateRegistry::new();
    for (name, source) in [
        ("opal", helio_mats::templates::OPAL),
        ("glass", helio_mats::templates::GLASS),
        ("water", helio_mats::templates::WATER),
    ] {
        registry.register_str(name, source.to_string());
    }
    use MediumDetail::{Front, Grid};
    for (shadows, lamps, medium) in [
        (SurfaceShadows::None, ForwardLampModel::Point, Grid),
        (SurfaceShadows::None, ForwardLampModel::Full, Grid),
        (SurfaceShadows::Maps, ForwardLampModel::Point, Front),
        (SurfaceShadows::Maps, ForwardLampModel::Full, Grid),
        (SurfaceShadows::Maps, ForwardLampModel::Full, Front),
        (SurfaceShadows::Rays, ForwardLampModel::Full, Front),
    ] {
        let snippets = program_snippets(shadows, lamps);
        for role in [ProgramRole::Shading, ProgramRole::Feedback] {
            for class in registry.keys() {
                let template = registry.get(class).unwrap();
                // A graph material's class is its own (custom), which shades
                // with class 0, its graph composed in.
                let graphs: &[&str] = if class == 0 { &["", GRAPH] } else { &[""] };
                for graph in graphs.iter().copied() {
                    for mode in [
                        helio_mats::MaterialBindingMode::BindingArray,
                        helio_mats::MaterialBindingMode::Expanded,
                    ] {
                        let binding = helio_mats::MaterialBindingConfig {
                            mode,
                            max_textures: 4,
                        };
                        let source = helio_mats::compose_program(
                            template,
                            &shadowed_program(shadows, lamps, medium, binding),
                            graph,
                            &snippets,
                            binding,
                            role,
                        );
                        validate(
                            &format!(
                                "transparent {role:?} / {} shadows {shadows:?} lamps {lamps:?} medium {medium:?} graph {} {mode:?}",
                                template.name,
                                !graph.is_empty()
                            ),
                            &source,
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn the_composite_and_blur_programs_validate() {
    validate("composite", include_str!("../shaders/oit_composite.wgsl"));
    validate("blur", include_str!("../shaders/background_blur.wgsl"));
}
