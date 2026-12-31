//! Both roles' pipelines of the forward program create on a real device at
//! baseline WebGPU's limits (the device's defaults: 8 storage buffers per
//! stage, no binding arrays): the expanded texture bindings, the
//! feedback pass without a colour target, the shading pass lit without shadows
//! (its light has no room for them there). A
//! validation error here is a layout the shader does not fit.

use helio_light_api::{ForwardLightParts, ForwardLighting};
use helio_mats::{
    MaterialBindingConfig, MaterialBindingMode, ProgramRole, RadiantTemplateRegistry,
};
use helio_pass_forward_lit::{
    forward_program, forward_program_snippets, material_layout_entries, scene_layout_entries,
};

fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
}

#[test]
fn both_roles_create_their_pipelines_at_baseline_limits() {
    let Some((device, _queue)) = gpu() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let config = MaterialBindingConfig {
        mode: MaterialBindingMode::Expanded,
        max_textures: 8,
    };
    let registry = RadiantTemplateRegistry::new();
    let template = registry.get(0).expect("the default template");
    for role in [ProgramRole::Shading, ProgramRole::Feedback] {
        let feedback = role == ProgramRole::Feedback;
        let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let group = |entries: Vec<wgpu::BindGroupLayoutEntry>| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &entries,
            })
        };
        let scene = group(scene_layout_entries());
        let material = group(material_layout_entries(config, role));
        let light = (!feedback).then(|| {
            group(ForwardLighting::layout_entries(
                ForwardLightParts::default(),
                &Default::default(),
            ))
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&scene), Some(&material), None, light.as_ref()],
            immediate_size: 0,
        });
        let source = helio_mats::radiant::compose_program(
            template,
            forward_program(),
            "",
            &forward_program_snippets(ForwardLighting::snippets(
                ForwardLightParts::default(),
                &Default::default(),
            )),
            config,
            role,
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("forward program"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let mut constants = vec![("SPECULAR_AA_VARIANCE", 0.15), ("SPECULAR_AA_CLAMP", 0.2)];
        constants.extend(
            helio_mats::feedback::fragment_constants_for(helio_mats::FeedbackLayout::default())
                .into_iter()
                .filter(|_| feedback),
        );
        let color_targets =
            helio_frame_api::forward::color_targets(wgpu::TextureFormat::Rgba16Float);
        let _pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("forward program"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: helio_mesh_api::PackedVertex::STRIDE,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &helio_mesh_api::PackedVertex::ATTRIBUTES,
                    }),
                    Some(helio_mesh_api::DRAW_SLOT_LAYOUT),
                    Some(helio_mesh_api::DRAW_VERTEX_LAYOUT),
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(if feedback { "fs_feedback" } else { "fs_main" }),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                targets: if feedback { &[] } else { &color_targets },
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(if feedback {
                helio_mats::feedback::depth_stencil_state()
            } else {
                wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(helio_core::depth::NEARER_EQUAL),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let error = pollster::block_on(errors.pop());
        assert!(error.is_none(), "{role:?}: {error:?}");
    }
}
