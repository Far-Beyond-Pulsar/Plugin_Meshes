//! The meshes' drawer programs compose with every material template (the
//! materials' built-in classes and the demo's custom ones) and validate,
//! natively and with WebGPU's expanded texture bindings.

use helio_core::shader::ShaderSnippet;
use helio_mats::{ProgramRole, RadiantTemplateRegistry};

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

/// `registry` (with `custom` templates registered too) composed into
/// `program` for each of `roles`, every class, both binding tiers.
fn validate_program(
    name: &str,
    program: &str,
    snippets: &[ShaderSnippet],
    mut registry: RadiantTemplateRegistry,
    custom: &[(&str, &str)],
    roles: &[ProgramRole],
) {
    for (custom_name, source) in custom {
        registry.register_str(custom_name, source.to_string());
    }
    for role in roles {
        // A shading pass records nothing; the feedback pass's program is as
        // written.
        let program = match role {
            ProgramRole::Shading => helio_mats::without_texture_demand(program),
            ProgramRole::Feedback => program.to_string(),
        };
        for class in registry.keys() {
            let template = registry.get(class).unwrap();
            let native_binding = helio_mats::MaterialBindingConfig {
                mode: helio_mats::MaterialBindingMode::BindingArray,
                max_textures: 4,
            };
            let native = template.compose(&program, "", native_binding, snippets);
            validate(&format!("{name} {role:?} / {}", template.name), &native);
            let expanded = template.compose(
                &program,
                "",
                helio_mats::MaterialBindingConfig {
                    mode: helio_mats::MaterialBindingMode::Expanded,
                    max_textures: 4,
                },
                snippets,
            );
            validate(
                &format!("{name} {role:?} / {} (expanded)", template.name),
                &expanded,
            );
        }
    }
}

#[test]
fn every_material_class_composes_into_every_mesh_program() {
    let rows = helio_pass_gbuffer::GBUFFER_PROGRAM_SNIPPETS;
    let lit = [
        helio_mesh_api::DRAW_ROWS_SNIPPET,
        helio_mesh_api::SKINNING_SNIPPET,
        helio_frame_api::rays::stream::SNIPPET,
        helio_light_api::LIGHT_LIST_SNIPPET,
        helio_light_api::LIGHT_FORWARD_SNIPPET,
        helio_light_api::LIGHT_UNSHADOWED_SNIPPET,
        // The forward drawers light through the frame's BSDF (as
        // `helio_pass_forward` and `helio_pass_transparent` compose them).
        helio_frame_api::gbuffer::BSDF_SNIPPET,
        helio_frame_api::media::SNIPPET,
        helio_frame_api::lighting::sky::SKY_SNIPPET,
        helio_frame_api::lighting::sky::SKY_TABLE_SNIPPET,
        helio_frame_api::lighting::sky::SURFACE_AMBIENT_SNIPPET,
    ];
    let opaque_custom = [
        ("opal", helio_mats::templates::OPAL),
        ("glass", helio_mats::templates::GLASS),
        ("water", helio_mats::templates::WATER),
        (
            "iridescent",
            include_str!("../../../examples/shaders/radiant_iridescent.wgsl"),
        ),
    ];
    validate_program(
        "gbuffer",
        helio_pass_gbuffer::GBUFFER_PROGRAM,
        &rows,
        RadiantTemplateRegistry::new(),
        &opaque_custom,
        &[ProgramRole::Shading, ProgramRole::Feedback],
    );
    validate_program(
        "forward",
        include_str!("../../forward/shaders/forward_lit.wgsl"),
        &lit,
        RadiantTemplateRegistry::new(),
        &opaque_custom,
        &[ProgramRole::Shading, ProgramRole::Feedback],
    );
    validate_program(
        "transparent",
        include_str!("../../transparent/shaders/transparent.wgsl"),
        &lit,
        RadiantTemplateRegistry::new_transparent(),
        &[
            (
                "glass_transparent",
                helio_mats::templates::GLASS_TRANSPARENT,
            ),
            (
                "water_transparent",
                helio_mats::templates::WATER_TRANSPARENT,
            ),
        ],
        &[ProgramRole::Shading, ProgramRole::Feedback],
    );
    // The transparent drawer on a device with room for its shadows
    // (`helio_light_api::ForwardShadows`).
    let shadowed: Vec<ShaderSnippet> = lit
        .iter()
        .filter(|snippet| snippet.source != helio_light_api::LIGHT_UNSHADOWED_SNIPPET.source)
        .copied()
        .chain([
            helio_light_api::SHADOW_ATLAS_SNIPPET,
            helio_light_api::SHADOW_LOOKUP_SNIPPET,
            helio_light_api::SHADOW_FILTER_SNIPPET,
            helio_light_api::FORWARD_SHADOWS_SNIPPET,
        ])
        .collect();
    validate_program(
        "shadowed transparent",
        include_str!("../../transparent/shaders/transparent.wgsl"),
        &shadowed,
        RadiantTemplateRegistry::new_transparent(),
        &[],
        &[ProgramRole::Shading],
    );
}

#[test]
fn depth_cutouts_validate_for_native_and_expanded_texture_bindings() {
    let material = include_str!("../shaders/depth_material.wgsl");
    for geometry in [include_str!("../../shadow/shaders/shadow.wgsl")] {
        // The casters read the lights' shadow views (`//!use shadow_atlas`)
        // and skin with the meshes' snippet (`//!use mesh_skinning`), as
        // `helio_pass_shadow::caster_geometry` resolves them.
        let geometry = helio_core::shader::resolve_with(
            geometry,
            &[
                helio_light_api::SHADOW_ATLAS_SNIPPET,
                helio_mesh_api::DRAW_ROWS_SNIPPET,
                helio_mesh_api::SKINNING_SNIPPET,
                helio_frame_api::rays::stream::SNIPPET,
            ],
        );
        let program = helio_mats::without_texture_demand(&format!("{material}\n{geometry}"));
        let resolved = helio_core::shader::resolve_with(&program, &helio_mats::MATERIAL_SNIPPETS);
        for mode in [
            helio_mats::MaterialBindingMode::BindingArray,
            helio_mats::MaterialBindingMode::Expanded,
        ] {
            let source = helio_mats::MaterialBindingConfig { mode, max_textures: 4 }
                .lower_scene_texture_table(&resolved);
            validate("shadow cut-outs", &source);
        }
    }
}
