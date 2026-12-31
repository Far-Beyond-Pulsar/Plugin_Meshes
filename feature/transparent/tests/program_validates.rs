//! The transparent drawer's programs as the pass compiles them (its program
//! with the media composite, every built-in surface template and the demo's
//! custom ones, with and without a material graph, both binding tiers, the
//! shading and feedback roles, unshadowed, with shadow maps and traced, lit in full and as points,
//! their indirect light the sky's or the probes', with and without portals), and
//! the composite and blur programs, validate with naga.

use helio_light_api::ForwardLampModel;
use helio_mats::{ProgramRole, RadiantTemplateRegistry};
use helio_pass_transparent::{
    program_snippets, shadowed_program, MediumDetail, SurfaceShadows, SurroundingLight,
};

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

/// A card that fades where it meets the scene, as the `depth_behind` node
/// compiles: the graph function sees the pixel as `frag_coord`.
const FADE: &str = "/*RADIANT_GRAPH_DECLARATIONS*/\nfn graph_fade(frag_coord: vec4<f32>) -> f32 { return clamp(material_depth_behind(frag_coord) / 2.0, 0.0, 1.0); }\n/*RADIANT_GRAPH_BODY*/\nalpha = graph_fade(input.clip_position);\n";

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
    use SurroundingLight::{Probes, Sky};
    for (shadows, lamps, surroundings, medium, portals) in [
        (
            SurfaceShadows::None,
            ForwardLampModel::Point,
            Sky,
            Grid,
            false,
        ),
        (
            SurfaceShadows::None,
            ForwardLampModel::Full,
            Sky,
            Grid,
            true,
        ),
        (
            SurfaceShadows::Maps,
            ForwardLampModel::Point,
            Probes,
            Front,
            true,
        ),
        (
            SurfaceShadows::Maps,
            ForwardLampModel::Full,
            Sky,
            Grid,
            false,
        ),
        (
            SurfaceShadows::Maps,
            ForwardLampModel::Full,
            Probes,
            Front,
            true,
        ),
        (
            SurfaceShadows::Rays,
            ForwardLampModel::Full,
            Sky,
            Front,
            true,
        ),
        (
            SurfaceShadows::Rays,
            ForwardLampModel::Full,
            Probes,
            Front,
            true,
        ),
    ] {
        let snippets = program_snippets(shadows, lamps, portals);
        for role in [ProgramRole::Shading, ProgramRole::Feedback] {
            for class in registry.keys() {
                let template = registry.get(class).unwrap();
                // A graph material's class is its own (custom), which shades
                // with class 0, its graph composed in.
                let graphs: &[&str] = if class == 0 {
                    &["", GRAPH, FADE]
                } else {
                    &[""]
                };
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
                            &shadowed_program(
                                shadows,
                                lamps,
                                surroundings,
                                medium,
                                portals,
                                binding,
                            ),
                            graph,
                            &snippets,
                            binding,
                            role,
                        );
                        assert_eq!(
                            source.contains("fn material_depth_behind("),
                            graph == FADE,
                            "only a graph that reads it carries it"
                        );
                        validate(
                            &format!(
                                "transparent {role:?} / {} shadows {shadows:?} lamps {lamps:?} light {surroundings:?} medium {medium:?} portals {portals} {mode:?} graph {graph}",
                                template.name,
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
fn the_light_grid_program_validates() {
    let source = helio_core::shader::resolve_with(
        helio_pass_transparent::LIGHT_GRID_PROGRAM,
        &[
            helio_gi_api::GI_COMMON_SNIPPET,
            helio_gi_api::GI_SAMPLE_SNIPPET,
        ],
    );
    validate("light grid", &source);
}

#[test]
fn the_composite_and_blur_programs_validate() {
    let composite = helio_core::shader::resolve(include_str!("../shaders/oit_composite.wgsl"));
    validate("composite", &composite);
    validate("blur", include_str!("../shaders/background_blur.wgsl"));
}
