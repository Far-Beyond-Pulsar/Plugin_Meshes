pub mod feature;
pub use feature::ForwardDrawers;

use bytemuck::{Pod, Zeroable};
use helio_core::graph::{ResourceBuilder, ResourceSize};
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_frame_api::lighting::sky::{SKY_FRAME, SKY_FRAME_BYTES};
use helio_light_api::{BoundLamps, ForwardLampModel, ForwardLamps};
use helio_mats::radiant::RadiantShaderKey;

/// The meshes' forward program (`shaders/forward_lit.wgsl`): the vertex
/// layout and instance rows, lit by the lights' forward function; a
/// template's surface function is composed after it.
pub const FORWARD_PROGRAM: &str = include_str!("../shaders/forward_lit.wgsl");

/// The snippets [`FORWARD_PROGRAM`] composes with: the meshes' draw rows and
/// skin cache, the lights' list and forward function, and the frame's BSDF and
/// sky.
pub fn forward_program_snippets() -> Vec<helio_core::shader::ShaderSnippet> {
    let mut snippets = vec![
        helio_mesh_api::DRAW_ROWS_SNIPPET,
        helio_mesh_api::SKINNING_SNIPPET,
        helio_frame_api::rays::stream::SNIPPET,
        helio_light_api::LIGHT_LIST_SNIPPET,
        helio_light_api::LIGHT_ZBINS_SNIPPET,
        helio_light_api::SUN_OCCLUSION_SNIPPET,
        helio_light_api::LIGHT_FORWARD_SNIPPET,
        helio_light_api::LIGHT_UNSHADOWED_SNIPPET,
        helio_frame_api::gbuffer::BSDF_SNIPPET,
        helio_frame_api::lighting::sky::SKY_SNIPPET,
    ];
    snippets.extend(ForwardLampModel::Full.snippets());
    snippets
}

/// Where the lamps' bindings begin in the scene group: [`ForwardLamps`]'s,
/// after the sky's frame.
const LAMPS_FIRST_BINDING: u32 = 13;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ForwardLitGlobals {
    frame: u32,
    delta_time: f32,
    light_count: u32,
    ambient_intensity: f32,
    ambient_color: [f32; 4],
    screen_width: f32,
    screen_height: f32,
    /// The host-driven frame clock (`PrepareContext::time`): the
    /// shader-graph `time` node.
    time: f32,
    _pad: u32,
}

type ForwardBindGroup0Key = (
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    usize,
    Option<wgpu::Buffer>,
    wgpu::TextureView,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    Option<(wgpu::Buffer, BoundLamps)>,
);

pub struct ForwardLitPass {
    /// What the pass is for: lighting the meshes, or the texture feedback pass
    /// that notes which mip of each material texture the visible surfaces
    /// read ([`Self::feedback`], `helio_mats::feedback`).
    role: helio_mats::ProgramRole,
    /// How its materials' specular anti-aliasing widens roughness.
    specular_aa: helio_mats::SpecularAa,
    /// The feedback pass's resolution (`helio_mats::FeedbackLayout`, the table's).
    feedback_layout: helio_mats::FeedbackLayout,
    /// The draw slots the vertex shader reads (see `helio_mesh_api::DrawSlots`).
    draw_slots: helio_mesh_api::DrawSlots,
    material_binding: helio_mats::MaterialBindingConfig,
    /// The material variants' pipelines, compiled off the frame.
    pipelines: helio_core::compile::Variants<RadiantShaderKey, helio_core::shader::DeferredRender>,
    /// The built-in material classes, when the shared registry is
    /// absent or lacks a class.
    local_templates: helio_mats::RadiantTemplateRegistry,
    /// The material bindings without the materials plugin (default grey
    /// PBR), made on first use.
    stand_in: Option<helio_mats::MaterialStandIn>,
    /// User-registered custom templates (from `FIRST_CUSTOM_MATERIAL_CLASS` up), shared with the renderer
    /// and other passes — never deep-cloned (see `SharedTemplateRegistry`).
    shared_registry: Option<helio_mats::radiant::SharedTemplateRegistry>,
    pipeline_layout: wgpu::PipelineLayout,
    bind_group_layout_0: wgpu::BindGroupLayout,
    bind_group_layout_1: wgpu::BindGroupLayout,
    bind_group_0: Option<wgpu::BindGroup>,
    bind_group_0_key: Option<ForwardBindGroup0Key>,
    /// Empty z-bin buffer bound while the lights publish no binning.
    no_zbins: wgpu::Buffer,
    /// Bound while no mesh has published a cut-away box: nothing is cut.
    no_cut_away: wgpu::Buffer,
    no_sun_maps: wgpu::TextureView,
    no_sun_pages: wgpu::Buffer,
    no_sun_frame: wgpu::Buffer,
    /// Zeroed: no atmosphere.
    no_sky: wgpu::Buffer,
    /// What its lamps' evaluation reads (the shading pass).
    lamps: ForwardLamps,
    bind_group_1: Option<wgpu::BindGroup>,
    /// What bind group 1 was made from: the texture table's version, the
    /// material rows' epoch and, for the feedback pass, the frame depth it
    /// samples.
    groups_1:
        helio_mats::feedback::DepthGroups<(u64, u64), Option<wgpu::TextureView>, wgpu::BindGroup>,
    globals_buf: wgpu::Buffer,
    surface_format: wgpu::TextureFormat,
    /// When true, renders the opaque draw segments (all opaque draws)
    /// instead of the forward ones (only FLAG_FORWARD_SHADING).
    pub render_all_opaque: bool,
    /// The view the pass draws (`helio_core::view`): its winding and clip.
    pub view: helio_core::ViewDescription,
}

impl ForwardLitPass {
    /// Build the material pipelines with the host's specular anti-aliasing.
    pub fn with_specular_aa(mut self, specular_aa: helio_mats::SpecularAa) -> Self {
        self.specular_aa = specular_aa;
        self
    }

    /// Light its surfaces with the graph's profiles and media.
    pub fn with_lamps(mut self, lamps: ForwardLamps) -> Self {
        self.lamps = lamps;
        self
    }

    /// The feedback pass's layout (`helio_mats::FeedbackLayout`).
    pub fn with_feedback_layout(mut self, layout: helio_mats::FeedbackLayout) -> Self {
        self.feedback_layout = layout;
        self
    }

    pub fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> Self {
        Self::build(device, surface_format, helio_mats::ProgramRole::Shading)
    }

    /// The texture feedback pass of the forward drawer (`helio_mats::feedback`):
    /// the same geometry again at a fraction of the frame's resolution, into no
    /// target, with a fragment that only evaluates the material, noting the
    /// textures it reads where its surface is the frame's visible one. Its
    /// bind groups hold only what that evaluation reads (no lights, no
    /// clusters), so it binds far fewer buffers than the shading pass.
    pub fn feedback(device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> Self {
        Self::build(device, surface_format, helio_mats::ProgramRole::Feedback)
    }

    fn build(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        role: helio_mats::ProgramRole,
    ) -> Self {
        let material_binding = helio_mats::MaterialBindingConfig::for_device(device);
        let globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ForwardLitGlobals"),
            size: std::mem::size_of::<ForwardLitGlobals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group_layout_0 =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("ForwardLit BGL 0"),
                entries: &scene_layout_entries(role),
            });

        let bind_group_layout_1 = create_material_bgl(device, material_binding, role);

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ForwardLit PL"),
            bind_group_layouts: &[Some(&bind_group_layout_0), Some(&bind_group_layout_1)],
            immediate_size: 0,
        });

        let (no_sun_maps, no_sun_pages, no_sun_frame) =
            helio_light_api::sun_occlusion_stand_in(device);
        let no_zbins = helio_light_api::zbin_stand_in(device);
        let no_sky = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ForwardLit: no sky"),
            size: SKY_FRAME_BYTES,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        // Zeroed: a box with no size.
        let no_cut_away = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("No cut-away boxes"),
            size: std::mem::size_of::<helio_mesh_api::MeshCutAway>() as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        Self {
            role,
            draw_slots: Default::default(),
            material_binding,
            specular_aa: Default::default(),
            feedback_layout: Default::default(),
            pipelines: Default::default(),
            local_templates: helio_mats::RadiantTemplateRegistry::new(),
            stand_in: None,
            shared_registry: None,
            pipeline_layout,
            bind_group_layout_0,
            bind_group_layout_1,
            bind_group_0: None,
            bind_group_0_key: None,
            bind_group_1: None,
            groups_1: Default::default(),
            globals_buf,
            no_zbins,
            no_cut_away,
            no_sun_maps,
            no_sun_pages,
            no_sun_frame,
            no_sky,
            lamps: Default::default(),
            surface_format,
            render_all_opaque: false,
            view: helio_core::ViewDescription::PRIMARY,
        }
    }

    /// The pipeline to draw `key`'s segment with: its own once compiled, else
    /// the default material's of the same raster state, else none (the
    /// segment is skipped until one is ready; the frame never waits for a
    /// compile).
    fn drawable_pipeline(
        &mut self,
        device: &wgpu::Device,
        key: RadiantShaderKey,
        write_depth: bool,
    ) -> Option<&helio_core::shader::DeferredRender> {
        self.request_pipeline(device, key, write_depth);
        let stand_in = RadiantShaderKey {
            template_id: 0,
            graph_hash: 0,
            feature_flags: key.feature_flags,
        };
        let drawn = if self.pipelines.ready(&key).is_some() {
            key
        } else {
            self.request_pipeline(device, stand_in, write_depth);
            stand_in
        };
        self.pipelines.ready(&drawn)
    }

    /// Starts compiling the pipeline of `key` (its program composed from the
    /// material's template and graph) when nobody asked for it yet.
    fn request_pipeline(
        &mut self,
        device: &wgpu::Device,
        key: RadiantShaderKey,
        write_depth: bool,
    ) {
        if self.pipelines.contains(&key) {
            return;
        }
        // Ids from `FIRST_CUSTOM_MATERIAL_CLASS` up are user-registered custom
        // templates that live in the shared scene-wide registry; anything else
        // (including a miss) falls back to this pass's own class-0 override.
        let shared = if key.template_id >= helio_mats::FIRST_CUSTOM_MATERIAL_CLASS {
            self.shared_registry.clone()
        } else {
            None
        };
        let guard = shared.as_ref().map(|shared| shared.read().unwrap());
        let template = guard
            .as_ref()
            .and_then(|guard| guard.get(key.template_id))
            .or_else(|| self.local_templates.get(key.template_id))
            .unwrap_or_else(|| {
                log::debug!(
                    "[ForwardLit] template class {} not found, falling back to class 0",
                    key.template_id
                );
                self.local_templates
                    .get(0)
                    .expect("the default template (class 0)")
            })
            .clone();
        drop(guard);
        let graph_wgsl = if key.graph_hash != 0 {
            helio_mats::graph_source(key.graph_hash).unwrap_or_default()
        } else {
            String::new()
        };
        let layout = self.pipeline_layout.clone();
        let material_binding = self.material_binding;
        let specular_aa = self.specular_aa.constants();
        let feedback_layout = self.feedback_layout;
        let clipped = self.view.clipped;
        let surface_format = self.surface_format;
        let front_face = helio_mesh_api::front_face(self.view.front_face(), key.feature_flags);
        let double_sided = key.feature_flags & helio_mats::FLAG_DOUBLE_SIDED != 0;
        // Only the segments of cut-away instances test their box: every other
        // pipeline keeps early depth.
        let cut_away = if key.feature_flags & helio_mesh_api::RASTER_FLAG_CUT_AWAY != 0 {
            1.0
        } else {
            0.0
        };
        let role = self.role;
        let feedback = role == helio_mats::ProgramRole::Feedback;
        let label = format!(
            "ForwardLit{} template {} graph {:x} flags {:x}",
            if feedback { " feedback" } else { "" },
            key.template_id,
            key.graph_hash,
            key.feature_flags,
        );
        self.pipelines.get(
            device,
            &key,
            || label,
            move |device| {
                let mut fragment_constants = vec![
                    (
                        helio_frame_api::view::CLIP_CONSTANT,
                        if clipped { 1.0 } else { 0.0 },
                    ),
                    specular_aa[0],
                    specular_aa[1],
                    (helio_mesh_api::CUT_AWAY_CONSTANT, cut_away),
                ];
                if feedback {
                    // The pass's pixels are larger than the frame's.
                    fragment_constants.extend(helio_mats::feedback::fragment_constants_for(
                        feedback_layout,
                    ));
                }
                let color_targets = [Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: if write_depth {
                        None
                    } else {
                        Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::Zero,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent::OVER,
                        })
                    },
                    write_mask: wgpu::ColorWrites::ALL,
                })];
                let source = helio_mats::radiant::compose_program(
                    &template,
                    FORWARD_PROGRAM,
                    &graph_wgsl,
                    &forward_program_snippets(),
                    material_binding,
                    role,
                );
                let module = helio_core::shader::module(device, "ForwardLit Shader", &source);
                helio_core::shader::create_render_pipeline_deferred(
                    device,
                    wgpu::RenderPipelineDescriptor {
                        label: Some("ForwardLit Pipeline"),
                        layout: Some(&layout),
                        vertex: wgpu::VertexState {
                            module: &module,
                            entry_point: Some("vs_main"),
                            compilation_options: wgpu::PipelineCompilationOptions {
                                constants: &[(helio_mesh_api::CUT_AWAY_CONSTANT, cut_away)],
                                ..Default::default()
                            },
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
                                constants: &fragment_constants,
                                ..Default::default()
                            },
                            // The feedback pass draws into no target.
                            targets: if feedback { &[] } else { &color_targets },
                        }),
                        primitive: wgpu::PrimitiveState {
                            topology: wgpu::PrimitiveTopology::TriangleList,
                            front_face,
                            cull_mode: if double_sided {
                                None
                            } else {
                                Some(wgpu::Face::Back)
                            },
                            ..Default::default()
                        },
                        depth_stencil: Some(if feedback {
                            helio_mats::feedback::depth_stencil_state()
                        } else {
                            wgpu::DepthStencilState {
                                format: wgpu::TextureFormat::Depth32Float,
                                depth_write_enabled: Some(write_depth),
                                depth_compare: Some(helio_core::depth::NEARER_EQUAL),
                                stencil: wgpu::StencilState::default(),
                                bias: wgpu::DepthBiasState::default(),
                            }
                        }),
                        multisample: wgpu::MultisampleState::default(),
                        multiview_mask: None,
                        cache: None,
                    },
                )
            },
        );
    }
}

impl RenderPass for ForwardLitPass {
    fn scene_buffers(&self) -> &'static [&'static str] {
        const LIST: &[&str] = &[
            helio_mesh_api::MESH_INDICES.name(),
            helio_mesh_api::MESH_VERTICES.name(),
            helio_mats::MATERIALS.name(),
            helio_light_api::SCENE_LIGHTS.name(),
            helio_mesh_api::SKIN_CACHE_ROWS.name(),
            helio_mesh_api::SKIN_CACHE.name(),
            helio_mesh_api::MESH_POOL_VERTICES.name(),
            helio_mesh_api::MESH_CUT_AWAY.name(),
        ];
        LIST
    }

    /// The material variants on the screen, before the graph is.
    fn prewarm(&mut self, device: &wgpu::Device, drawing: &dyn RenderPass) {
        let Some(drawing) = drawing.as_any().downcast_ref::<Self>() else {
            return;
        };
        for key in drawing.pipelines.in_use() {
            self.request_pipeline(device, key, self.render_all_opaque);
        }
    }

    fn prewarmed(&self, wait: bool) -> Result<bool, String> {
        self.pipelines.settled(wait)
    }

    fn name(&self) -> &'static str {
        match self.role {
            helio_mats::ProgramRole::Shading => "ForwardLit",
            helio_mats::ProgramRole::Feedback => "ForwardLitFeedback",
        }
    }

    fn reads(&self) -> &'static [&'static str] {
        match self.role {
            helio_mats::ProgramRole::Shading => &[
                helio_mats::MATERIAL_TEXTURES,
                helio_core::resource_keys::RENDER_ENVIRONMENT,
                helio_frame_api::gbuffer::DEPTH,
                helio_frame_api::color::SCENE_COLOR,
                helio_light_api::LIGHT_ZBINS,
                helio_light_api::LIGHT_ZBIN_DATA,
                "object_batch",
                "culled_batch",
            ],
            helio_mats::ProgramRole::Feedback => &[
                helio_mats::MATERIAL_TEXTURES,
                helio_frame_api::gbuffer::DEPTH,
                helio_frame_api::color::SCENE_COLOR,
                "object_batch",
                "culled_batch",
            ],
        }
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        if self.role == helio_mats::ProgramRole::Feedback {
            // The complete frame: the pass draws after the forward phase's
            // drawers (the scene colour they wrote orders it), into no target
            // of its own (it attaches the frame's depth, read-only, and
            // samples it). It reads no lighting input.
            builder.read(helio_frame_api::color::SCENE_COLOR);
            builder.read(helio_frame_api::gbuffer::DEPTH);
            builder.read("object_batch");
            builder.read("culled_batch");
            return;
        }
        builder.read(helio_frame_api::gbuffer::DEPTH);
        builder.read(helio_light_api::LIGHT_ZBINS);
        builder.read(helio_light_api::LIGHT_ZBIN_DATA);
        builder.read_optional(helio_light_api::SUN_OCCLUSION_MAPS);
        builder.read_optional(helio_light_api::SUN_OCCLUSION_PAGES);
        builder.read_optional(helio_light_api::SUN_OCCLUSION_FRAME);
        builder.read_optional(SKY_FRAME);
        self.lamps.declare(builder);
        builder.read("object_batch");
        builder.read("culled_batch");
        builder.write_color_raw(
            helio_frame_api::color::SCENE_COLOR,
            self.surface_format,
            ResourceSize::MatchSurface,
        );
    }

    fn publish<'a>(&self, _frame: &mut helio_core::ResourceRegistry<'a>) {}

    fn render_pass_descriptor_with_storage<'a>(
        &'a self,
        _target: &'a wgpu::TextureView,
        depth: &'a wgpu::TextureView,
        resources: &'a helio_core::ResourceRegistry<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        if self.role == helio_mats::ProgramRole::Feedback {
            // A render the pass does not run in opens no render pass at all.
            if helio_mats::feedback::skips(resources) {
                return None;
            }
            // No target: the frame's depth, read-only (the pass samples it as
            // its guard), is the one attachment a pass needs.
            return Some(wgpu::RenderPassDescriptor {
                label: Some("ForwardLit Feedback"),
                color_attachments: &[],
                depth_stencil_attachment: Some(helio_mats::feedback::depth_attachment(depth)),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        let pre_aa_view = resources.read(
            helio_core::ResourceKey::new(helio_frame_api::color::SCENE_COLOR),
            "ForwardLit",
        )?;
        let color_attachments: &'a [Option<wgpu::RenderPassColorAttachment<'a>>] = storage
            .retain_boxed_slice(Box::new([Some(wgpu::RenderPassColorAttachment {
                view: pre_aa_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })]));
        Some(wgpu::RenderPassDescriptor {
            label: Some("ForwardLit"),
            color_attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations {
                    load: if self.render_all_opaque {
                        wgpu::LoadOp::Clear(helio_core::depth::CLEAR)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let (ambient_color, ambient_intensity) = if let Some(environment) = ctx
            .registry
            .get::<helio_core::RenderEnvironment>(helio_core::resource_keys::render_environment())
            .as_ref()
        {
            (environment.ambient_color, environment.ambient_intensity)
        } else {
            ([0.1, 0.1, 0.15], 0.1)
        };

        // The lights' light list (its live rows).
        let scene_lights = ctx.scene_buffers.get(helio_light_api::SCENE_LIGHTS.key());
        let light_count = scene_lights.map_or(0, |lights| lights.row_capacity());

        let globals = ForwardLitGlobals {
            frame: ctx.frame_num as u32,
            delta_time: ctx.delta_time,
            light_count,
            ambient_intensity,
            ambient_color: [ambient_color[0], ambient_color[1], ambient_color[2], 1.0],
            screen_width: ctx.width as f32,
            screen_height: ctx.height as f32,
            time: ctx.time,
            _pad: 0,
        };
        ctx.write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&globals));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(batch) = ctx
            .registry
            .get::<helio_mesh_api::ObjectBatchFrameData<'_>>(helio_core::ResourceKey::new(
                "object_batch",
            ))
        else {
            return Ok(());
        };
        let Some(culled) = ctx
            .registry
            .get::<helio_mesh_api::CulledBatchFrameData<'_>>(helio_core::ResourceKey::new(
                "culled_batch",
            ))
        else {
            return Ok(());
        };
        let (max_draws, draw_count) = batch.all_draws();
        if max_draws == 0 {
            return Ok(());
        }
        // The materials' texture table, or the stand-in without them.
        let stand_in = self
            .stand_in
            .get_or_insert_with(|| helio_mats::MaterialStandIn::new(ctx.device, ctx.queue));
        let material_textures = ctx
            .registry
            .get::<helio_mats::MaterialTextureBindings<'_>>(helio_mats::material_textures())
            .unwrap_or_else(|| stand_in.textures());
        if self.role == helio_mats::ProgramRole::Feedback
            && helio_mats::feedback::skips(ctx.registry)
        {
            // Not a render the feedback pass runs in (its cadence, off, or a
            // multiview frame).
            return Ok(());
        }
        let Some(vertices_handle) = ctx.scene_buffers.get(helio_mesh_api::MESH_VERTICES.key())
        else {
            return Ok(());
        };
        let Some(indices_handle) = ctx.scene_buffers.get(helio_mesh_api::MESH_INDICES.key()) else {
            return Ok(());
        };
        let vertices = &vertices_handle.buffer;
        let indices = &indices_handle.buffer;

        // Material rows are SceneDB component data.  Resolve the column by
        // key so the renderer never becomes the material authority again.
        let materials_handle = ctx.scene_buffers.get(helio_mats::MATERIALS.key());
        let materials_buf = materials_handle
            .map(|handle| &handle.buffer)
            .unwrap_or(stand_in.rows());
        let materials_epoch = materials_handle.map(|handle| handle.epoch).unwrap_or(0);

        let feedback = self.role == helio_mats::ProgramRole::Feedback;
        // The feedback pass binds no lights and no light binning: its keys
        // hold nothing of them, so they never rebuild its group.
        let lights_handle = (!feedback)
            .then(|| ctx.scene_buffers.get(helio_light_api::SCENE_LIGHTS.key()))
            .flatten();
        let lights_buf = lights_handle
            .map(|handle| &handle.buffer)
            .unwrap_or(batch.instances);

        // SceneDB epoch, not this frame's handle address: a reallocated
        // lights buffer can land at the same address.
        let lights_ptr = lights_handle.map_or(usize::MAX, |handle| handle.epoch as usize);
        let skin_buffer = ctx
            .scene_buffers
            .get(helio_mesh_api::SKIN_CACHE.key())
            .map(|h| h.buffer.clone())
            .unwrap_or_else(|| batch.instances.clone());
        let palette_buffer = ctx
            .scene_buffers
            .get(helio_mesh_api::SKIN_CACHE_ROWS.key())
            .map(|h| h.buffer.clone())
            .unwrap_or_else(|| batch.instances.clone());

        let cut_away_buffer = ctx
            .scene_buffers
            .get(helio_mesh_api::MESH_CUT_AWAY.key())
            .map(|h| h.buffer.clone())
            .unwrap_or_else(|| self.no_cut_away.clone());

        let zbins = (!feedback)
            .then(|| {
                ctx.registry.get::<helio_light_api::LightZBinGrid<'_>>(
                    helio_core::ResourceKey::new(helio_light_api::LIGHT_ZBINS),
                )
            })
            .flatten();
        let (sun_maps, sun_pages, sun_frame) = if !feedback {
            match (
                ctx.registry
                    .texture_binding(helio_light_api::SUN_OCCLUSION_MAPS),
                ctx.registry
                    .buffer_binding(helio_light_api::SUN_OCCLUSION_PAGES),
                ctx.registry
                    .buffer_binding(helio_light_api::SUN_OCCLUSION_FRAME),
            ) {
                (Some(m), Some(p), Some(f)) => (m.clone(), p.clone(), f.clone()),
                _ => (
                    self.no_sun_maps.clone(),
                    self.no_sun_pages.clone(),
                    self.no_sun_frame.clone(),
                ),
            }
        } else {
            (
                self.no_sun_maps.clone(),
                self.no_sun_pages.clone(),
                self.no_sun_frame.clone(),
            )
        };

        let bg0_key = (
            ctx.camera.clone(),
            batch.instances.clone(),
            culled.compacted_indices.clone(),
            lights_ptr,
            zbins.map(|z| z.data.clone()),
            sun_maps.clone(),
            sun_pages.clone(),
            sun_frame.clone(),
            skin_buffer.clone(),
            palette_buffer.clone(),
            cut_away_buffer.clone(),
            (!feedback).then(|| {
                let sky = ctx
                    .registry
                    .buffer_binding(SKY_FRAME)
                    .unwrap_or(&self.no_sky)
                    .clone();
                (sky, self.lamps.bound(ctx))
            }),
        );
        if self.bind_group_0_key.as_ref() != Some(&bg0_key) {
            // Without the lights' binning (no lights installed) every tile
            // is empty: empty z-bin header, never another buffer's words.
            let zbin_data = zbins.map(|z| z.data).unwrap_or(&self.no_zbins);

            log::debug!("ForwardLit: rebuilding bind group 0 (buffers changed)");
            let mut entries = vec![
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ctx.camera.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.globals_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: batch.instances.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: culled.compacted_indices.as_entire_binding(),
                },
            ];
            if !feedback {
                entries.extend([
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: lights_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: zbin_data.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(&sun_maps),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: sun_pages.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: sun_frame.as_entire_binding(),
                    },
                ]);
            }
            entries.extend([
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: skin_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: palette_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: cut_away_buffer.as_entire_binding(),
                },
            ]);
            if let Some((sky, lamps)) = &bg0_key.11 {
                entries.push(wgpu::BindGroupEntry {
                    binding: 12,
                    resource: sky.as_entire_binding(),
                });
                entries.extend(lamps.entries(LAMPS_FIRST_BINDING));
            }
            self.bind_group_0 = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ForwardLit BG 0"),
                layout: &self.bind_group_layout_0,
                entries: &entries,
            }));
            self.bind_group_0_key = Some(bg0_key);
        }

        // Rebuilt when the material textures change (or, for the feedback
        // pass, when the frame depth it samples is another view).
        let bound = (
            material_textures.version,
            materials_epoch,
            feedback.then(|| ctx.depth.clone()),
        );
        let cached = self.groups_1.get((bound.0, bound.1), &bound.2);
        if let Some(group) = cached {
            self.bind_group_1 = Some(group);
        } else {
            log::debug!("ForwardLit: rebuilding bind group 1 (material textures version changed)");
            let mut entries = vec![
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: materials_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: material_textures.material_textures.as_entire_binding(),
                },
            ];
            self.material_binding.append_bind_group_entries(
                &mut entries,
                2,
                material_textures.texture_views,
                material_textures.sampler,
                material_textures.entries,
                material_textures.graph_textures,
            );
            if feedback {
                // The demand buffer and the guard's inputs: only the feedback
                // pass records.
                self.material_binding.append_feedback_bind_group_entries(
                    &mut entries,
                    2,
                    &material_textures,
                    ctx.depth,
                );
            }
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ForwardLit BG 1"),
                layout: &self.bind_group_layout_1,
                entries: &entries,
            });
            self.groups_1
                .insert((bound.0, bound.1), bound.2, group.clone());
            self.bind_group_1 = Some(group);
        }

        let indirect = culled.indirect;
        // The slot indexes `compacted_indices`.
        let slots = self
            .draw_slots
            .buffer(
                ctx.device,
                helio_mesh_api::DrawSlots::len_of(culled.compacted_indices.size(), 4),
            )
            .clone();
        let numbers = helio_mesh_api::draw_vertices(ctx.scene_buffers, &slots).clone();
        let mut pass = ctx.render_cmds().unwrap();
        pass.set_bind_group(0, self.bind_group_0.as_ref().unwrap(), &[]);
        pass.set_bind_group(1, self.bind_group_1.as_ref().unwrap(), &[]);
        if feedback {
            // A fraction of the frame's resolution, each pixel standing for
            // one texel of its block this frame (`helio_mats::feedback`).
            let [x, y, width, height] = helio_mats::feedback::viewport_for(
                self.feedback_layout,
                ctx.width,
                ctx.height,
                material_textures.feedback_origin,
            );
            pass.set_viewport(x, y, width, height, 0.0, 1.0);
        }
        pass.set_vertex_buffer(0, vertices.slice(..));
        pass.set_vertex_buffer(1, slots.slice(..));
        pass.set_vertex_buffer(2, numbers.slice(..));
        pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);

        // One draw per material segment of the bucket this pass renders (see
        // `DrawSegments`).
        let segments = culled.segments;
        let bucket = if self.render_all_opaque {
            helio_mesh_api::ShadingBucket::Opaque
        } else {
            helio_mesh_api::ShadingBucket::Forward
        };
        if segments.is_empty() {
            // No material key read back yet (the first frames): draw every
            // group with the default pipeline.
            let key = RadiantShaderKey {
                template_id: 0,
                graph_hash: 0,
                feature_flags: if self.render_all_opaque { 1 << 31 } else { 0 },
            };
            if let Some(pipeline) = self.drawable_pipeline(ctx.device, key, self.render_all_opaque)
            {
                pass.set_pipeline(pipeline);
                helio_mesh_api::multi_draw_indexed_indirect(
                    &mut pass, indirect, 0, max_draws, draw_count,
                );
                if feedback {
                    helio_mats::feedback::note_drawn_at(ctx.registry, self.feedback_layout.divisor);
                }
            }
        } else {
            for (index, segment) in segments.in_bucket(bucket) {
                let mut key = RadiantShaderKey {
                    template_id: segment.template_class(),
                    graph_hash: segment.graph_hash,
                    feature_flags: segment.raster_flags(),
                };
                if self.render_all_opaque {
                    key.feature_flags |= 1 << 31;
                }
                if let Some(pipeline) =
                    self.drawable_pipeline(ctx.device, key, self.render_all_opaque)
                {
                    pass.set_pipeline(pipeline);
                    segments.draw(&mut pass, index);
                    if feedback {
                        helio_mats::feedback::note_drawn_at(
                            ctx.registry,
                            self.feedback_layout.divisor,
                        );
                    }
                }
            }
        }
        Ok(())
    }
}

/// A read-only storage buffer's layout entry.
fn storage_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// The scene group (group 0) of a pass of `role`. The shading pass binds the
/// lights' list and binning for its lighting. The feedback pass evaluates the
/// material only, so it binds what the vertex stage and that evaluation read
/// (the cameras, the frame counter, the instance rows and their skinning):
/// the numbers are not contiguous, and the layout holds nothing else.
pub fn scene_layout_entries(role: helio_mats::ProgramRole) -> Vec<wgpu::BindGroupLayoutEntry> {
    use wgpu::ShaderStages as Stage;
    let mut entries = vec![
        storage_entry(0, Stage::VERTEX | Stage::FRAGMENT),
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: Stage::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        storage_entry(2, Stage::VERTEX),
        storage_entry(3, Stage::VERTEX),
    ];
    if role == helio_mats::ProgramRole::Shading {
        entries.extend([
            storage_entry(4, Stage::FRAGMENT),
            storage_entry(5, Stage::FRAGMENT),
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: Stage::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            storage_entry(7, Stage::FRAGMENT),
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: Stage::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ]);
    }
    entries.extend([
        storage_entry(9, Stage::VERTEX),
        storage_entry(10, Stage::VERTEX),
        storage_entry(11, Stage::VERTEX),
    ]);
    if role == helio_mats::ProgramRole::Shading {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 12,
            visibility: Stage::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(SKY_FRAME_BYTES),
            },
            count: None,
        });
        entries.extend(ForwardLamps::layout_entries(LAMPS_FIRST_BINDING));
    }
    entries
}

/// The material group (group 1) of a pass of `role`: the table, and for the
/// feedback pass the demand buffer and the guard's inputs (a shading pass
/// records nothing and binds none of them).
pub fn material_layout_entries(
    material_binding: helio_mats::MaterialBindingConfig,
    role: helio_mats::ProgramRole,
) -> Vec<wgpu::BindGroupLayoutEntry> {
    let mut entries = vec![
        storage_entry(0, wgpu::ShaderStages::FRAGMENT),
        storage_entry(1, wgpu::ShaderStages::FRAGMENT),
    ];
    material_binding.append_layout_entries(&mut entries, 2, wgpu::ShaderStages::FRAGMENT);
    if role == helio_mats::ProgramRole::Feedback {
        material_binding.append_feedback_layout_entries(
            &mut entries,
            2,
            wgpu::ShaderStages::FRAGMENT,
        );
    }
    entries
}

fn create_material_bgl(
    device: &wgpu::Device,
    material_binding: helio_mats::MaterialBindingConfig,
    role: helio_mats::ProgramRole,
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ForwardLit BGL 1"),
        entries: &material_layout_entries(material_binding, role),
    })
}
