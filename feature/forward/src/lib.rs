pub mod feature;
pub use feature::ForwardDrawers;

use bytemuck::{Pod, Zeroable};
use helio_core::graph::ports::PortDecl;
use helio_core::graph::DescriptorContext;
use helio_core::{
    Demands, PassContext, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_light_api::{ForwardLightParts, ForwardLighting, FragmentRoom};

mod ports;
use helio_mats::radiant::RadiantShaderKey;
pub use ports::ForwardLitPorts;
use ports::{declare, ForwardIo};

/// The meshes' forward program (`shaders/forward_lit.wgsl`) behind the
/// markers of the light it takes: the vertex layout and instance rows, lit by
/// the lights' `forward_light`; a template's surface function is composed
/// after it.
pub fn forward_program() -> &'static str {
    static PROGRAM: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    PROGRAM.get_or_init(|| {
        [
            ForwardLighting::MARKERS,
            include_str!("../shaders/forward_lit.wgsl"),
        ]
        .concat()
    })
}

/// The snippets [`forward_program`] composes with: the meshes' draw rows and
/// skin cache, the frame's outputs and all of the lights' (`light`,
/// [`ForwardLighting::program_snippets`]).
pub fn forward_program_snippets(
    light: Vec<helio_core::shader::ShaderSnippet>,
) -> Vec<helio_core::shader::ShaderSnippet> {
    let mut snippets = vec![
        helio_mesh_api::DRAW_ROWS_SNIPPET,
        helio_mesh_api::FACETS_SNIPPET,
        helio_mesh_api::SKINNING_SNIPPET,
        helio_mesh_api::MESH_VERTEX_COLOR_SNIPPET,
        helio_mesh_api::HASHED_ALPHA_SNIPPET,
        helio_frame_api::gbuffer::MOTION_SNIPPET,
        helio_frame_api::forward::OUTPUT_SNIPPET,
    ];
    snippets.extend(light);
    snippets
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ForwardLitGlobals {
    frame: u32,
    delta_time: f32,
    screen_width: f32,
    screen_height: f32,
    /// The host-driven frame clock (`PrepareContext::time`): the
    /// shader-graph `time` node.
    time: f32,
    _pad: [u32; 3],
}

/// The buffers of bind group 0 after its globals: the camera, instances,
/// compacted indices, skin cache, skin rows, cut-away boxes, coordinate spaces
/// and last frame's.
type SceneBuffers = [wgpu::Buffer; 8];

pub struct ForwardLitPass {
    decls: Vec<PortDecl>,
    io: ForwardIo,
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
    bind_group_0_key: Option<SceneBuffers>,
    /// The light of its surfaces (the shading pass).
    light: Option<ForwardLighting>,
    bind_group_1: Option<wgpu::BindGroup>,
    /// What bind group 1 was made from: the texture table's version, the
    /// material rows' epoch and, for the feedback pass, the frame depth it
    /// samples.
    groups_1:
        helio_mats::feedback::DepthGroups<(u64, u64), Option<wgpu::TextureView>, wgpu::BindGroup>,
    globals_buf: wgpu::Buffer,
    surface_format: wgpu::TextureFormat,
    /// The view the pass draws (`helio_core::view`): its winding and clip.
    pub view: helio_core::ViewDescription,
}

impl ForwardLitPass {
    /// Build the material pipelines with the host's specular anti-aliasing.
    pub fn with_specular_aa(mut self, specular_aa: helio_mats::SpecularAa) -> Self {
        self.specular_aa = specular_aa;
        self
    }

    /// Compiles surfaces from `templates` (custom template classes included)
    /// instead of the built-in templates alone.
    pub fn with_template_registry(
        mut self,
        templates: helio_mats::radiant::SharedTemplateRegistry,
    ) -> Self {
        self.shared_registry = Some(templates);
        self
    }

    /// What the shading fragment binds beside its light: the cameras and the
    /// materials' rows, texture metadata, texture entries and graph texture
    /// lists, and the material textures where they are no binding array.
    pub fn fragment_room(device: &wgpu::Device) -> FragmentRoom {
        let materials = helio_mats::MaterialBindingConfig::for_device(device);
        FragmentRoom {
            storage_buffers: 5,
            sampled_textures: if materials.uses_binding_arrays() {
                0
            } else {
                materials.max_textures as u32
            },
        }
    }

    /// The feedback pass's layout (`helio_mats::FeedbackLayout`).
    pub fn with_feedback_layout(mut self, layout: helio_mats::FeedbackLayout) -> Self {
        self.feedback_layout = layout;
        self
    }

    /// The drawer, its surfaces lit by `light` (made for
    /// [`Self::fragment_room`]).
    pub fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        light: ForwardLighting,
    ) -> Self {
        Self::build(device, surface_format, Some(light))
    }

    /// The texture feedback pass of the forward drawer (`helio_mats::feedback`):
    /// the same geometry again at a fraction of the frame's resolution, into no
    /// target, with a fragment that only evaluates the material, noting the
    /// textures it reads where its surface is the frame's visible one. Its
    /// bind groups hold only what that evaluation reads (no lights, no
    /// clusters), so it binds far fewer buffers than the shading pass.
    pub fn feedback(device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> Self {
        Self::build(device, surface_format, None)
    }

    fn build(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        light: Option<ForwardLighting>,
    ) -> Self {
        let role = match light {
            Some(_) => helio_mats::ProgramRole::Shading,
            None => helio_mats::ProgramRole::Feedback,
        };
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
                entries: &scene_layout_entries(),
            });

        let bind_group_layout_1 = create_material_bgl(device, material_binding, role);

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ForwardLit PL"),
            bind_group_layouts: &[
                Some(&bind_group_layout_0),
                Some(&bind_group_layout_1),
                None,
                light.as_ref().map(|light| light.layout()),
            ],
            immediate_size: 0,
        });

        let (decls, io) = declare(role);

        Self {
            decls,
            io,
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
            light,
            surface_format,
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
    ) -> Option<&helio_core::shader::DeferredRender> {
        self.request_pipeline(device, key);
        let stand_in = RadiantShaderKey {
            template_id: 0,
            graph_hash: 0,
            feature_flags: key.feature_flags,
        };
        let drawn = if self.pipelines.ready(&key).is_some() {
            key
        } else {
            self.request_pipeline(device, stand_in);
            stand_in
        };
        self.pipelines.ready(&drawn)
    }

    /// Starts compiling the pipeline of `key` (its program composed from the
    /// material's template and graph) when nobody asked for it yet.
    fn request_pipeline(&mut self, device: &wgpu::Device, key: RadiantShaderKey) {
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
        let hashed_alpha = key.feature_flags & helio_mesh_api::RASTER_FLAG_HASHED_ALPHA != 0;
        let role = self.role;
        // The feedback pass evaluates materials only, in the same program.
        let light = self.light.as_ref().map_or_else(
            || ForwardLighting::snippets(ForwardLightParts::default(), &Default::default()),
            ForwardLighting::program_snippets,
        );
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
                    ("MESH_HASHED_ALPHA", if hashed_alpha { 1.0 } else { 0.0 }),
                    (helio_mesh_api::CUT_AWAY_CONSTANT, cut_away),
                ];
                if feedback {
                    // The pass's pixels are larger than the frame's.
                    fragment_constants.extend(helio_mats::feedback::fragment_constants_for(
                        feedback_layout,
                    ));
                }
                let color_targets = helio_frame_api::forward::color_targets(surface_format);
                let source = helio_mats::radiant::compose_program(
                    &template,
                    forward_program(),
                    &graph_wgsl,
                    &forward_program_snippets(light),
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
                                depth_write_enabled: Some(true),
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
    /// The material variants on the screen, before the graph is.
    fn prewarm(&mut self, device: &wgpu::Device, drawing: &dyn RenderPass) {
        let Some(drawing) = drawing.as_any().downcast_ref::<Self>() else {
            return;
        };
        for key in drawing.pipelines.in_use() {
            self.request_pipeline(device, key);
        }
    }

    fn prewarmed(&self, wait: bool) -> Result<bool, String> {
        self.pipelines.settled(wait)
    }

    /// A material variant compiles off the frame: the frame that draws with it
    /// has to come even where nothing else changes.
    fn needs_frame(&self) -> bool {
        self.pipelines
            .compiles()
            .any(|compile| compile.is_pending())
    }

    fn name(&self) -> &'static str {
        match self.role {
            helio_mats::ProgramRole::Shading => "ForwardLit",
            helio_mats::ProgramRole::Feedback => "ForwardLitFeedback",
        }
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        ctx: &DescriptorContext<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        let Some((targets, _)) = &self.io.lit else {
            // The feedback pass. A render it does not run in opens no render
            // pass at all.
            if helio_mats::feedback::skips(
                ctx.ports.texture(self.io.depth),
                ctx.ports.try_value(self.io.table).as_deref(),
            ) {
                return None;
            }
            // No target: the frame's depth, read-only (the pass samples it as
            // its guard), is the one attachment a pass needs.
            return Some(wgpu::RenderPassDescriptor {
                label: Some("ForwardLit Feedback"),
                color_attachments: &[],
                depth_stencil_attachment: Some(helio_mats::feedback::depth_attachment(
                    ctx.ports.view(self.io.depth),
                )),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        };
        // The background cleared the colour. The motion and the depth are
        // cleared here, unless something drew through the G-buffer before.
        let color_attachments: &'a [Option<wgpu::RenderPassColorAttachment<'a>>] = storage
            .retain_boxed_slice(Box::new(targets.ports().map(|target| {
                Some(wgpu::RenderPassColorAttachment {
                    view: ctx.ports.view(target),
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: ctx.load_op(target, wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })
            })));
        Some(wgpu::RenderPassDescriptor {
            label: Some("ForwardLit"),
            color_attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: ctx.ports.view(self.io.depth),
                depth_ops: Some(wgpu::Operations {
                    load: ctx.load_op(self.io.depth, helio_core::depth::CLEAR),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn declare_frame_demands(&mut self, _ctx: &PrepareContext, demands: &mut Demands<'_>) {
        if let (Some(light), Some((_, ports))) = (&self.light, &self.io.lit) {
            light.demand(ports, demands);
        }
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        if let (Some(light), Some((_, ports))) = (&mut self.light, &self.io.lit) {
            light.prepare(ctx, ports);
        }
        let globals = ForwardLitGlobals {
            frame: ctx.frame_num as u32,
            delta_time: ctx.delta_time,
            screen_width: ctx.width as f32,
            screen_height: ctx.height as f32,
            time: ctx.time,
            _pad: [0; 3],
        };
        ctx.write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&globals));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let batch = ctx.value(self.io.batch);
        let culled = ctx.value(self.io.culled);
        let (max_draws, draw_count) = batch.all_draws();
        if max_draws == 0 {
            return Ok(());
        }
        // The materials' texture table, or the stand-in without them.
        let stand_in = self
            .stand_in
            .get_or_insert_with(|| helio_mats::MaterialStandIn::new(ctx.device, ctx.queue));
        let table = ctx.try_value(self.io.table);
        let feedback = self.role == helio_mats::ProgramRole::Feedback;
        if feedback
            && helio_mats::feedback::skips(ctx.texture(self.io.depth).as_ref(), table.as_deref())
        {
            // Not a render the feedback pass runs in (its cadence, off, or a
            // multiview frame).
            return Ok(());
        }
        let (Some(vertices_handle), Some(indices_handle)) =
            (ctx.rows(self.io.vertices), ctx.rows(self.io.indices))
        else {
            return Ok(());
        };
        let vertices = &vertices_handle.buffer;
        let indices = &indices_handle.buffer;

        // Material rows are SceneDB component data.
        let materials_handle = ctx.rows(self.io.materials);
        let materials_buf = materials_handle
            .as_ref()
            .map_or(stand_in.rows(), |handle| &handle.buffer);
        let materials_epoch = materials_handle.as_ref().map_or(0, |handle| handle.epoch);

        let scene: SceneBuffers = [
            ctx.camera.clone(),
            batch.instances.clone(),
            culled.compacted_indices.clone(),
            ctx.buffer(self.io.skin),
            ctx.buffer(self.io.skin_rows),
            ctx.buffer(self.io.cut_away),
            ctx.buffer(self.io.spaces),
            ctx.buffer(self.io.spaces_prev),
        ];
        if self.bind_group_0_key.as_ref() != Some(&scene) {
            log::debug!("ForwardLit: rebuilding bind group 0 (buffers changed)");
            let mut entries = vec![wgpu::BindGroupEntry {
                binding: 1,
                resource: self.globals_buf.as_entire_binding(),
            }];
            entries.extend([0u32, 2, 3, 4, 5, 6, 7, 8].into_iter().zip(&scene).map(
                |(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                },
            ));
            self.bind_group_0 = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ForwardLit BG 0"),
                layout: &self.bind_group_layout_0,
                entries: &entries,
            }));
            self.bind_group_0_key = Some(scene);
        }

        // Rebuilt when the material textures change (or, for the feedback
        // pass, when the frame depth it samples is another view).
        let depth_view = feedback.then(|| ctx.view(self.io.depth));
        let (version, feedback_origin) = table.as_deref().map_or_else(
            || {
                let textures = stand_in.textures();
                (textures.version, textures.feedback_origin)
            },
            |table| (table.version, table.feedback_origin),
        );
        let cached = self.groups_1.get((version, materials_epoch), &depth_view);
        if let Some(group) = cached {
            self.bind_group_1 = Some(group);
        } else {
            log::debug!("ForwardLit: rebuilding bind group 1 (material textures version changed)");
            let views = table.as_deref().map(|table| table.view_refs());
            let material_textures = match (table.as_deref(), views.as_deref()) {
                (Some(table), Some(views)) => table.bindings(views),
                _ => stand_in.textures(),
            };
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
            if let Some(depth_view) = depth_view.as_ref() {
                // The demand buffer and the guard's inputs: only the feedback
                // pass records.
                self.material_binding.append_feedback_bind_group_entries(
                    &mut entries,
                    2,
                    &material_textures,
                    depth_view,
                );
            }
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ForwardLit BG 1"),
                layout: &self.bind_group_layout_1,
                entries: &entries,
            });
            self.groups_1
                .insert((version, materials_epoch), depth_view, group.clone());
            self.bind_group_1 = Some(group);
        }

        let indirect = &culled.indirect;
        // The slot indexes `compacted_indices`.
        let slots = self
            .draw_slots
            .buffer(
                ctx.device,
                helio_mesh_api::DrawSlots::len_of(culled.compacted_indices.size(), 4),
            )
            .clone();
        let pool_vertices = ctx.rows(self.io.pool_vertices).map(|handle| handle.buffer);
        let numbers = helio_mesh_api::draw_vertices(pool_vertices.as_ref(), &slots).clone();
        let light = match (&mut self.light, &self.io.lit) {
            (Some(light), Some((_, ports))) => Some(light.bind_group(ctx, ports).clone()),
            _ => None,
        };
        let mut pass = ctx.render_cmds().unwrap();
        pass.set_bind_group(0, self.bind_group_0.as_ref().unwrap(), &[]);
        pass.set_bind_group(1, self.bind_group_1.as_ref().unwrap(), &[]);
        if let Some(light) = &light {
            pass.set_bind_group(helio_light_api::FORWARD_LIGHT_GROUP, light, &[]);
        }
        if feedback {
            // A fraction of the frame's resolution, each pixel standing for
            // one texel of its block this frame (`helio_mats::feedback`).
            let [x, y, width, height] = helio_mats::feedback::viewport_for(
                self.feedback_layout,
                ctx.width,
                ctx.height,
                feedback_origin,
            );
            pass.set_viewport(x, y, width, height, 0.0, 1.0);
        }
        pass.set_vertex_buffer(0, vertices.slice(..));
        pass.set_vertex_buffer(1, slots.slice(..));
        pass.set_vertex_buffer(2, numbers.slice(..));
        pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);

        // One draw per material segment of the bucket this pass renders (see
        // `DrawSegments`).
        let segments = &culled.segments;
        if segments.is_empty() {
            // No material key read back yet (the first frames): draw every
            // group with the default pipeline.
            let key = RadiantShaderKey {
                template_id: 0,
                graph_hash: 0,
                feature_flags: 0,
            };
            if let Some(pipeline) = self.drawable_pipeline(ctx.device, key) {
                pass.set_pipeline(pipeline);
                helio_mesh_api::multi_draw_indexed_indirect(
                    &mut pass, indirect, 0, max_draws, draw_count,
                );
                if feedback {
                    helio_mats::feedback::note_drawn_at(
                        table.as_deref(),
                        self.feedback_layout.divisor,
                    );
                }
            }
        } else {
            for (index, segment) in segments.in_bucket(helio_mesh_api::ShadingBucket::Opaque) {
                let key = RadiantShaderKey {
                    template_id: segment.template_class(),
                    graph_hash: segment.graph_hash,
                    feature_flags: segment.raster_flags(),
                };
                if let Some(pipeline) = self.drawable_pipeline(ctx.device, key) {
                    pass.set_pipeline(pipeline);
                    segments.draw(&mut pass, index);
                    if feedback {
                        helio_mats::feedback::note_drawn_at(
                            table.as_deref(),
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

/// The scene group (group 0), of either role: what the vertex stage reads of
/// the instances, the cameras and the frame counter. The light has a group of
/// its own.
pub fn scene_layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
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
    ];
    entries.extend((2..=8).map(|binding| storage_entry(binding, Stage::VERTEX)));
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
