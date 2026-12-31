//! The forward program composed for each role (the shading pass, the texture
//! feedback pass) and light (with the shadow maps, without) with every material template, in the native and the
//! baseline-WebGPU (expanded) texture bindings: it validates, and each entry
//! point reaches only bindings its pass's layout holds, at the positions the
//! layout puts them. The feedback pass also binds far fewer
//! storage buffers than the shading pass, within baseline WebGPU's limit.

use helio_light_api::{ForwardLightParts, ForwardLighting, FORWARD_LIGHT_GROUP};
use helio_mats::{
    MaterialBindingConfig, MaterialBindingMode, ProgramRole, RadiantTemplateRegistry,
};
use helio_pass_forward_lit::{
    forward_program, forward_program_snippets, material_layout_entries, scene_layout_entries,
};
use wgpu::{BindingType, BufferBindingType, ShaderStages};

/// Baseline WebGPU's `maxStorageBuffersPerShaderStage`.
const BASELINE_STORAGE_BUFFERS_PER_STAGE: usize = 8;

const MAX_TEXTURES: usize = 4;

fn configs() -> [MaterialBindingConfig; 2] {
    [
        MaterialBindingConfig {
            mode: MaterialBindingMode::BindingArray,
            max_textures: MAX_TEXTURES,
        },
        MaterialBindingConfig {
            mode: MaterialBindingMode::Expanded,
            max_textures: MAX_TEXTURES,
        },
    ]
}

/// The light with no room for more, with the shadow maps, and with the probes too.
const BARE: ForwardLightParts = ForwardLightParts {
    shadows: false,
    probes: false,
};
const SHADOWED: ForwardLightParts = ForwardLightParts {
    shadows: true,
    probes: false,
};
const FULL: ForwardLightParts = ForwardLightParts {
    shadows: true,
    probes: true,
};

/// The layout of every group of a pass of `role`, the shading pass's light with
/// `parts`: `(group, entry)`.
fn layout(
    config: MaterialBindingConfig,
    role: ProgramRole,
    parts: ForwardLightParts,
) -> Vec<(u32, wgpu::BindGroupLayoutEntry)> {
    let light = match role {
        ProgramRole::Shading => ForwardLighting::layout_entries(parts, &Default::default()),
        ProgramRole::Feedback => Vec::new(),
    };
    scene_layout_entries()
        .into_iter()
        .map(|entry| (0, entry))
        .chain(
            material_layout_entries(config, role)
                .into_iter()
                .map(|entry| (1, entry)),
        )
        .chain(light.into_iter().map(|entry| (FORWARD_LIGHT_GROUP, entry)))
        .collect()
}

fn storage_buffers(layout: &[(u32, wgpu::BindGroupLayoutEntry)], stage: ShaderStages) -> usize {
    layout
        .iter()
        .filter(|(_, entry)| {
            entry.visibility.contains(stage)
                && matches!(
                    entry.ty,
                    BindingType::Buffer {
                        ty: BufferBindingType::Storage { .. },
                        ..
                    }
                )
        })
        .count()
}

/// Composes `forward_program` with every class of the materials' registry
/// (and the demo's custom ones) for `role` in `config`, as the pass does.
fn programs(
    config: MaterialBindingConfig,
    role: ProgramRole,
    parts: ForwardLightParts,
) -> Vec<(String, String)> {
    let mut registry = RadiantTemplateRegistry::new();
    for (name, source) in [
        ("opal", helio_mats::templates::OPAL),
        ("glass", helio_mats::templates::GLASS),
        ("water", helio_mats::templates::WATER),
        (
            "iridescent",
            include_str!("../../../examples/shaders/radiant_iridescent.wgsl"),
        ),
    ] {
        registry.register_str(name, source.to_string());
    }
    registry
        .keys()
        .into_iter()
        .map(|class| {
            let template = registry.get(class).unwrap();
            let source = helio_mats::radiant::compose_program(
                template,
                forward_program(),
                "",
                &forward_program_snippets(ForwardLighting::snippets(parts, &Default::default())),
                config,
                role,
            );
            (template.name.to_string(), source)
        })
        .collect()
}

/// The `(group, binding)` and name of every global an entry point reaches, by
/// entry point name.
fn reached(source: &str, name: &str) -> Vec<(String, Vec<(u32, u32, String)>)> {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(source)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("{name}: {error:?}"));
    module
        .entry_points
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            let function = info.get_entry_point(index);
            let globals = module
                .global_variables
                .iter()
                .filter(|(handle, _)| !function[*handle].is_empty())
                .filter_map(|(_, variable)| {
                    let binding = variable.binding?;
                    Some((
                        binding.group,
                        binding.binding,
                        variable.name.clone().unwrap_or_default(),
                    ))
                })
                .collect();
            (entry.name.clone(), globals)
        })
        .collect()
}

#[test]
fn every_entry_point_reaches_only_what_its_layout_binds() {
    for config in configs() {
        for (role, parts) in [
            (ProgramRole::Shading, FULL),
            (ProgramRole::Shading, SHADOWED),
            (ProgramRole::Shading, BARE),
            (ProgramRole::Feedback, BARE),
        ] {
            let layout = layout(config, role, parts);
            let entries = match role {
                ProgramRole::Shading => [
                    ("vs_main", ShaderStages::VERTEX),
                    ("fs_main", ShaderStages::FRAGMENT),
                ],
                ProgramRole::Feedback => [
                    ("vs_main", ShaderStages::VERTEX),
                    ("fs_feedback", ShaderStages::FRAGMENT),
                ],
            };
            for (class, source) in programs(config, role, parts) {
                let name = format!("forward {role:?} {parts:?} / {class} / {:?}", config.mode);
                let reached = reached(&source, &name);
                for (entry_point, stage) in entries {
                    let (_, globals) = reached
                        .iter()
                        .find(|(entry, _)| entry == entry_point)
                        .unwrap_or_else(|| panic!("{name}: no {entry_point}"));
                    for (group, binding, global) in globals {
                        let held = layout
                            .iter()
                            .find(|(g, entry)| g == group && entry.binding == *binding)
                            .unwrap_or_else(|| {
                                panic!("{name}: {entry_point} reaches {global} at @group({group}) @binding({binding}), which the layout lacks")
                            });
                        assert!(
                            held.1.visibility.contains(stage),
                            "{name}: {global} is bound without {stage:?} for {entry_point}"
                        );
                    }
                    // Where the demand buffer and the guard's inputs are.
                    for (global, at) in [
                        ("texture_demand", config.demand_binding(2)),
                        ("texture_feedback_depth", config.feedback_depth_binding(2)),
                        ("texture_feedback", config.feedback_params_binding(2)),
                    ] {
                        if let Some((group, binding, _)) =
                            globals.iter().find(|(_, _, n)| n == global)
                        {
                            assert_eq!((*group, *binding), (1, at), "{name}: {global}");
                        }
                    }
                }
                // The feedback entry records behind its guard; nothing else does.
                let touches = |entry_point: &str, global: &str| {
                    reached
                        .iter()
                        .find(|(entry, _)| entry == entry_point)
                        .is_some_and(|(_, globals)| globals.iter().any(|(_, _, n)| n == global))
                };
                match role {
                    ProgramRole::Feedback => {
                        assert!(touches("fs_feedback", "texture_demand"), "{name}");
                        assert!(touches("fs_feedback", "texture_feedback_depth"), "{name}");
                        assert!(touches("fs_feedback", "texture_feedback"), "{name}");
                        // No lighting: not one of the shading pass's bindings.
                        for global in ["lights", "light_zbin_data", "sky_frame"] {
                            assert!(!touches("fs_feedback", global), "{name}: {global}");
                        }
                    }
                    ProgramRole::Shading => {
                        assert!(!touches("fs_main", "texture_demand"), "{name}");
                        for global in ["lights", "sky_table", "sky_radiance"] {
                            assert!(touches("fs_main", global), "{name}: {global}");
                        }
                        assert_eq!(touches("fs_main", "shadow_atlas"), parts.shadows, "{name}");
                        assert_eq!(touches("fs_main", "gi_probes"), parts.probes, "{name}");
                    }
                }
            }
        }
    }
}

#[test]
fn the_feedback_pass_binds_far_fewer_storage_buffers() {
    for config in configs() {
        let shading = layout(config, ProgramRole::Shading, BARE);
        let feedback = layout(config, ProgramRole::Feedback, BARE);
        for stage in [ShaderStages::VERTEX, ShaderStages::FRAGMENT] {
            let (shading_count, feedback_count) = (
                storage_buffers(&shading, stage),
                storage_buffers(&feedback, stage),
            );
            assert!(
                shading_count <= BASELINE_STORAGE_BUFFERS_PER_STAGE,
                "shading {stage:?}"
            );
            assert!(
                feedback_count <= BASELINE_STORAGE_BUFFERS_PER_STAGE,
                "feedback {stage:?}"
            );
            if stage == ShaderStages::FRAGMENT {
                // The lights' list and binning are the shading pass's alone (the feedback pass binds the
                // material rows and metadata, the demand buffer and the guard's parameters). The table's entry
                // buffer (`scene_texture_entries`) is one of each pass's.
                assert_eq!(shading_count, 8, "{:?}", config.mode);
                assert_eq!(feedback_count, 7, "{:?}", config.mode);
            }
        }
        // The shadow maps and the probes take one more each: only a device with
        // room for them binds them (`ForwardLighting::parts_that_fit`).
        for (parts, count) in [(SHADOWED, 9), (FULL, 10)] {
            let layout = layout(config, ProgramRole::Shading, parts);
            assert_eq!(storage_buffers(&layout, ShaderStages::FRAGMENT), count);
        }
    }
}

#[test]
fn the_shading_group_binds_no_recording() {
    for config in configs() {
        let shading: Vec<u32> = material_layout_entries(config, ProgramRole::Shading)
            .iter()
            .map(|entry| entry.binding)
            .collect();
        let feedback: Vec<u32> = material_layout_entries(config, ProgramRole::Feedback)
            .iter()
            .map(|entry| entry.binding)
            .collect();
        for binding in [
            config.demand_binding(2),
            config.feedback_depth_binding(2),
            config.feedback_params_binding(2),
        ] {
            assert!(!shading.contains(&binding), "{:?}", config.mode);
            assert!(feedback.contains(&binding), "{:?}", config.mode);
        }
    }
}

/// A material graph that sets its transmission (`GRAPH_TRANSMISSION_BODY`)
/// composes into the default template's override point and validates in every
/// binding mode and role: the surface it makes is the frame's two-sided one.
#[test]
fn a_transmitting_graph_composes_into_the_default_template() {
    let registry = RadiantTemplateRegistry::new();
    let template = registry
        .get(helio_mats::MATERIAL_CLASS_DEFAULT)
        .expect("the default template");
    let graph = format!(
        "/*RADIANT_GRAPH_DECLARATIONS*/\n\n/*RADIANT_GRAPH_BODY*/\nalbedo = vec4<f32>(0.2, 0.5, 0.1, 1.0);{}",
        helio_mats::radiant::GRAPH_TRANSMISSION_BODY
    );
    for config in configs() {
        for role in [ProgramRole::Shading, ProgramRole::Feedback] {
            let source = helio_mats::radiant::compose_program(
                template,
                forward_program(),
                &graph,
                &forward_program_snippets(ForwardLighting::snippets(FULL, &Default::default())),
                config,
                role,
            );
            assert!(
                source.contains("SURFACE_FLAG_TWO_SIDED"),
                "the override body is composed in"
            );
            reached(&source, "a transmitting graph");
        }
    }
}
