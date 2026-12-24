//! Coloured shadow transmittance drawer for translucent mesh casters (stained glass).
//!
//! Draws transparent-only static mesh casters into the transmittance atlas
//! owned and cleared by `lights`'s `ShadowAtlasPass`. With the lights' glass
//! shadow thickness setting the atlas also has an optical depth layer, which a
//! second draw of the same casters fills (`fs_thickness`); without it nothing
//! here is built or drawn for it.

use helio_core::{CommandRecorder, RenderCmds};

pub const TRANSMITTANCE_KEY: &str = helio_light_api::SHADOW_TRANSMITTANCE;
pub const TRANSMITTANCE_FORMAT: wgpu::TextureFormat = helio_light_api::SHADOW_TRANSMITTANCE_FORMAT;

/// Which layer of the transmittance atlas a pipeline draws.
#[derive(Clone, Copy)]
enum Draw {
    /// The surfaces' tint and nearest depth (layer 0).
    Tint,
    /// The volumes' signed optical depth (layer 1).
    Thickness,
}

fn create_pipeline(
    device: &wgpu::Device,
    bgl_0: &wgpu::BindGroupLayout,
    bgl_1: &wgpu::BindGroupLayout,
    draw: Draw,
) -> helio_core::shader::DeferredRender {
    let (label, vertex, fragment) = match draw {
        Draw::Tint => ("MeshShadow/Transmittance Pipeline", "vs_main", "fs_main"),
        Draw::Thickness => (
            "MeshShadow/Thickness Pipeline",
            "vs_thickness",
            "fs_thickness",
        ),
    };
    let blend = match draw {
        Draw::Tint => wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::OneMinusDst,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Max,
            },
        },
        // The faces of a closed volume add and subtract its two depths.
        Draw::Thickness => wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        },
    };
    let shader = helio_core::shader::module_with(
        device,
        "MeshShadow/Transmittance",
        helio_core::include_wgsl!("../shaders/shadow_transmittance.wgsl"),
        &[
            helio_mats::MATERIAL_ROW_SNIPPET,
            helio_light_api::SHADOW_ATLAS_SNIPPET,
            helio_mesh_api::DRAW_ROWS_SNIPPET,
            helio_mesh_api::SKINNING_SNIPPET,
            helio_frame_api::rays::stream::SNIPPET,
        ],
    );
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("MeshShadow/Transmittance PL"),
        bind_group_layouts: &[Some(bgl_0), Some(bgl_1)],
        immediate_size: 0,
    });
    helio_core::shader::create_render_pipeline_deferred(
        device,
        wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some(vertex),
                compilation_options: Default::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: helio_mesh_api::PackedVertex::STRIDE,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[helio_mesh_api::PackedVertex::POSITION],
                    }),
                    Some(helio_mesh_api::DRAW_SLOT_LAYOUT),
                    Some(helio_mesh_api::DRAW_VERTEX_LAYOUT),
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(fragment),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: TRANSMITTANCE_FORMAT,
                    blend: Some(blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        },
    )
}

pub(crate) struct TransmittanceDrawer {
    pipeline: helio_core::shader::DeferredRender,
    /// The optical depth draw, built the first time the atlas has its layer.
    thickness: Option<helio_core::shader::DeferredRender>,
    bgl_0: wgpu::BindGroupLayout,
    bgl_1: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    depth_scale_written: f32,
    bg_1: Option<wgpu::BindGroup>,
    bg_1_key: Option<(wgpu::Buffer, wgpu::TextureView)>,
}

impl TransmittanceDrawer {
    pub(crate) fn new(device: &wgpu::Device, bgl_0: &wgpu::BindGroupLayout) -> Self {
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("MeshShadow/TransmittanceParams"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let fs = wgpu::ShaderStages::FRAGMENT;
        let bgl_1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("MeshShadow/Transmittance BGL 1"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: fs,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: fs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: fs,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline = create_pipeline(device, bgl_0, &bgl_1, Draw::Tint);

        Self {
            pipeline,
            thickness: None,
            bgl_0: bgl_0.clone(),
            bgl_1,
            params,
            depth_scale_written: 0.0,
            bg_1: None,
            bg_1_key: None,
        }
    }

    fn open_target<'e>(
        target_view: &wgpu::TextureView,
        cmds: &'e mut CommandRecorder<'_>,
    ) -> RenderCmds<'e> {
        cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("MeshShadow/Transmittance"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_face(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cmds: &mut CommandRecorder<'_>,
        atlas_size: u32,
        target_view: &wgpu::TextureView,
        thickness_view: Option<&wgpu::TextureView>,
        materials: Option<&wgpu::Buffer>,
        bg_0: &wgpu::BindGroup,
        dyn_offset: u32,
        static_depth: &wgpu::TextureView,
        indirect: &wgpu::Buffer,
        draw_count: u32,
        gpu_count: Option<helio_mesh_api::GpuDrawCount<'_>>,
        vertices: &wgpu::Buffer,
        slots: &wgpu::Buffer,
        numbers: &wgpu::Buffer,
        indices: &wgpu::Buffer,
        tile: [u32; 3],
    ) {
        let (Some(materials), true) = (materials, draw_count > 0) else {
            return;
        };
        let half_size = (atlas_size / 2).max(1);
        let depth_scale = atlas_size as f32 / half_size as f32;
        if (self.depth_scale_written - depth_scale).abs() > 1e-6 {
            queue.write_buffer(
                &self.params,
                0,
                bytemuck::cast_slice(&[depth_scale, 0.0, 0.0, 0.0]),
            );
            self.depth_scale_written = depth_scale;
        }
        let key = (materials.clone(), static_depth.clone());
        if self.bg_1_key.as_ref() != Some(&key) {
            self.bg_1 = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("MeshShadow/Transmittance BG 1"),
                layout: &self.bgl_1,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: materials.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(static_depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.params.as_entire_binding(),
                    },
                ],
            }));
            self.bg_1_key = Some(key);
        }
        if thickness_view.is_some() && self.thickness.is_none() {
            self.thickness = Some(create_pipeline(
                device,
                &self.bgl_0,
                &self.bgl_1,
                Draw::Thickness,
            ));
        }
        let [x, y, size] = tile;
        let layers = [
            (Some(target_view), Some(&self.pipeline)),
            (thickness_view, self.thickness.as_ref()),
        ];
        for (view, pipeline) in layers {
            let (Some(view), Some(pipeline)) = (view, pipeline) else {
                continue;
            };
            let mut pass = Self::open_target(view, cmds);
            pass.set_viewport(
                (x / 2) as f32,
                (y / 2) as f32,
                (size / 2) as f32,
                (size / 2) as f32,
                0.0,
                1.0,
            );
            pass.set_scissor_rect(x / 2, y / 2, (size / 2).max(1), (size / 2).max(1));
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg_0, &[dyn_offset]);
            pass.set_bind_group(1, self.bg_1.as_ref().unwrap(), &[]);
            pass.set_vertex_buffer(0, vertices.slice(..));
            pass.set_vertex_buffer(1, slots.slice(..));
            pass.set_vertex_buffer(2, numbers.slice(..));
            pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
            helio_mesh_api::multi_draw_indexed_indirect(
                &mut pass, indirect, 0, draw_count, gpu_count,
            );
        }
    }
}
