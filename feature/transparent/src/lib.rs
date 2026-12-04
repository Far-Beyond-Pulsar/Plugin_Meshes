//! Transparent geometry pass with weighted blended order-independent
//! transparency, read-only depth, and Radiant template support.
//!
//! The pass's program ([`TRANSPARENT_PROGRAM`]: the meshes' vertex layout and
//! instance rows, lit by the lights' forward function, each fragment through
//! the frame's media) hosts a material's transparent template
//! (`radiant_eval_transparent`, `RadiantTemplate::compose`). The materials'
//! transparent registry (`helio_mats::MaterialTemplates::transparent`) does
//! not reach this pass yet: it draws with the built-in default template
//! (`helio_mats::templates::TRANSPARENT_DEFAULT`), which reads the material's
//! tint, alpha and emission.

pub mod feature;
pub use feature::TransparentDrawers;

use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};
use helio_core::graph::{ResourceBuilder, ResourceSize};
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_mats::radiant::RadiantShaderKey;

/// The meshes' transparent program (`shaders/transparent.wgsl`): a
/// material's transparent template (its `radiant_eval_transparent`) is
/// composed after it.
pub const TRANSPARENT_PROGRAM: &str = include_str!("../shaders/transparent.wgsl");

/// Per-frame weighted blended OIT accumulation and revealage targets.
pub const OIT_ACCUMULATION: &str = "mesh_transparency_accumulation";
pub const OIT_REVEALAGE: &str = "mesh_transparency_revealage";

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TransparentGlobals {
    frame: u32,
    delta_time: f32,
    light_count: u32,
    ambient_intensity: f32,
    ambient_color: [f32; 4],
    csm_splits: [f32; 4],
    num_tiles_x: u32,
    num_tiles_y: u32,
    screen_width: f32,
    screen_height: f32,
    _pad0: u32,
    /// The host-driven frame clock (`PrepareContext::time`): the
    /// shader-graph `time` node.
    time: f32,
    _pad1: u32,
    _pad2: u32,
}

/// A uniform of the frame's sky, `size` bytes, at `binding` of group 0.
fn sky_entry(binding: u32, size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(size),
        },
        count: None,
    }
}

pub struct TransparentPass {
    /// How its materials' specular anti-aliasing widens roughness.
    specular_aa: helio_mats::SpecularAa,
    /// The feedback pass's resolution (`helio_mats::FeedbackLayout`, the table's).
    feedback_layout: helio_mats::FeedbackLayout,
    /// The frame's integrated medium (`helio_frame_api::media`), when a
    /// media feature published one.
    media: Option<helio_frame_api::media::MediaResources>,
    medium_layout: wgpu::BindGroupLayout,
    medium_group: Option<wgpu::BindGroup>,
    medium_key: Option<(wgpu::TextureView, wgpu::Buffer)>,
    medium_fallback: wgpu::TextureView,
    medium_fallback_parameters: wgpu::Buffer,
    medium_sampler: wgpu::Sampler,
    /// A zeroed sky frame and table, bound without a sky: no atmosphere.
    no_sky: [wgpu::Buffer; 2],
    /// The shadows of the surfaces it lights, on a device whose limits have
    /// room for them beside the pass's own bindings; without, they are lit
    /// unshadowed.
    shadows: Option<helio_light_api::ForwardShadows>,
    /// The material variants' pipelines, compiled off the frame.
    pipelines: helio_core::compile::Variants<RadiantShaderKey, helio_core::shader::DeferredRender>,
    /// This pass's own class-0 override (the transparent base — never
    /// synced from the scene).
    /// [`TRANSPARENT_PROGRAM`] with the media composite.
    program: &'static str,
    /// The built-in transparent template (class 0).
    local_templates: helio_mats::RadiantTemplateRegistry,
    /// User-registered custom templates (from `FIRST_CUSTOM_MATERIAL_CLASS` up), shared with the renderer
    /// and other passes — never deep-cloned (see `SharedTemplateRegistry`).
    shared_registry: Option<helio_mats::radiant::SharedTemplateRegistry>,
    pipeline_layout: wgpu::PipelineLayout,
    bind_group_layout_0: wgpu::BindGroupLayout,
    /// Rebuilt per-frame in `execute()` — its `instances` source
    /// (`object_batch.instances`) is a `GrowableBuffer` that can reallocate
    /// across frames, so this can't be built once at construction time (see
    /// `bind_group_key`).
    bind_group: Option<wgpu::BindGroup>,
    bind_group_key: Option<[wgpu::Buffer; 6]>,
    bind_group_layout_1: wgpu::BindGroupLayout,
    bind_group_1: Option<wgpu::BindGroup>,
    /// What the feedback role's group 1 was built from: the material rows' epoch, the
    /// table's version and the frame depth it samples.
    feedback_groups: helio_mats::feedback::DepthGroups<(usize, u64), wgpu::TextureView, wgpu::BindGroup>,
    bind_group_1_key: Option<(usize, Option<wgpu::Buffer>, Option<wgpu::Buffer>, usize, u64)>,
    globals_buf: wgpu::Buffer,
    material_binding: helio_mats::MaterialBindingConfig,
    /// What the pass is for: accumulating the transparent surfaces, or the
    /// texture feedback pass that re-draws them at a reduced resolution to
    /// measure which mip each texture is read at ([`Self::feedback`],
    /// `helio_mats::feedback`). The accumulation records nothing, so it binds
    /// no demand buffer and its fragment stage stays within WebGPU's default of
    /// 8 storage buffers.
    role: helio_mats::ProgramRole,
    stand_in: Option<helio_mats::MaterialStandIn>,
    reactive_mask: bool,
    timing_query: Option<wgpu::QuerySet>,
    draw_slots: helio_mesh_api::DrawSlots,
}

impl TransparentPass {
    /// Build the material pipelines with the host's specular anti-aliasing.
    pub fn with_specular_aa(mut self, specular_aa: helio_mats::SpecularAa) -> Self {
        self.specular_aa = specular_aa;
        self
    }

    /// The feedback pass's layout (`helio_mats::FeedbackLayout`).
    pub fn with_feedback_layout(mut self, layout: helio_mats::FeedbackLayout) -> Self {
        self.feedback_layout = layout;
        self
    }

    pub fn new(device: &wgpu::Device, _surface_format: wgpu::TextureFormat) -> Self {
        Self::build(device, helio_mats::ProgramRole::Shading)
    }

    /// The texture feedback pass of the transparent surfaces
    /// (`helio_mats::feedback`): the same culled transparent draws and material
    /// programs, drawn at a reduced resolution into no target, noting the
    /// textures their materials read where they are in front of the frame's
    /// opaque depth.
    pub fn feedback(device: &wgpu::Device) -> Self {
        Self::build(device, helio_mats::ProgramRole::Feedback)
    }

    fn build(device: &wgpu::Device, role: helio_mats::ProgramRole) -> Self {
        let material_binding = helio_mats::MaterialBindingConfig::for_device(device);
        let globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Transparent Globals"),
            size: std::mem::size_of::<TransparentGlobals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bgl_0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Transparent BGL 0"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                sky_entry(5, helio_frame_api::lighting::sky::SKY_FRAME_BYTES),
                sky_entry(6, helio_frame_api::lighting::sky::SKY_TABLE_BYTES),
            ],
        });
        let no_sky = [
            helio_frame_api::lighting::sky::SKY_FRAME_BYTES,
            helio_frame_api::lighting::sky::SKY_TABLE_BYTES,
        ]
        .map(|size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Transparent: no sky"),
                size,
                usage: wgpu::BufferUsages::UNIFORM,
                mapped_at_creation: false,
            })
        });

        let mut material_entries = vec![
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // Bindings 3 and 4 are unused (see `transparent.wgsl`).
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // Material texture metadata table (`material_textures` in WGSL).
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ];
        let feedback = role == helio_mats::ProgramRole::Feedback;
        if feedback {
            // The feedback pass lights nothing: it keeps the material rows and
            // texture metadata (bindings 5 and 6) and drops the lights, cluster
            // lists and transforms, so its fragment stage binds a few storage
            // buffers (binding numbers need not be contiguous).
            material_entries.retain(|entry| entry.binding >= 5);
        }
        material_binding.append_layout_entries(
            &mut material_entries,
            7,
            wgpu::ShaderStages::FRAGMENT,
        );
        if feedback {
            // The demand buffer and the guard's inputs: only the feedback pass
            // records.
            material_binding.append_feedback_layout_entries(
                &mut material_entries,
                7,
                wgpu::ShaderStages::FRAGMENT,
            );
        }
        let bgl_1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Transparent BGL 1"),
            entries: &material_entries,
        });

        let medium_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Transparent medium BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let medium_fallback = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Transparent neutral medium"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let medium_fallback_parameters = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Transparent neutral medium parameters"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let medium_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Transparent medium sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let shadows = (!feedback && Self::shadows_fit(device))
            .then(|| {
                helio_light_api::ForwardShadows::new(
                    device,
                    helio_light_api::ShadowSettings::default().quality,
                )
            });
        let pipeline_layout = Self::pipeline_layout(
            device,
            &bgl_0,
            &bgl_1,
            (!feedback).then_some(&medium_layout),
            shadows.as_ref(),
        );

        // The program with each fragment composited through the frame's
        // media at its own depth.
        static PROGRAM: OnceLock<String> = OnceLock::new();
        let program: &'static str = PROGRAM
            .get_or_init(|| {
                TRANSPARENT_PROGRAM.replace(
                    "// HELIO_VIEW_SURFACE_EFFECT",
                    "surface = apply_medium(surface, input.world_position);",
                ) + include_str!("../shaders/medium.wgsl")
            })
            .as_str();

        Self {
            no_sky,
            shadows,
            media: None,
            medium_layout,
            medium_group: None,
            medium_key: None,
            medium_fallback,
            medium_fallback_parameters,
            medium_sampler,
            specular_aa: Default::default(),
            feedback_layout: Default::default(),
            pipelines: Default::default(),
            program,
            local_templates: helio_mats::RadiantTemplateRegistry::new_transparent(),
            shared_registry: None,
            pipeline_layout,
            bind_group_layout_0: bgl_0,
            bind_group: None,
            bind_group_key: None,
            bind_group_layout_1: bgl_1,
            bind_group_1: None,
            bind_group_1_key: None,
            feedback_groups: Default::default(),
            globals_buf,
            material_binding,
            role,
            stand_in: None,
            reactive_mask: false,
            timing_query: None,
            draw_slots: Default::default(),
        }
    }

    /// Storage buffers its shading fragment stage binds without shadows: the
    /// cameras, the lights and their two tile lists, and the materials' rows,
    /// texture metadata, texture entries and graph texture lists.
    const FRAGMENT_STORAGE_BUFFERS: u32 = 8;

    /// Whether `device` has room for the surfaces' shadows beside the pass's
    /// own bindings. Without binding arrays the material table already fills
    /// the sampled textures up to the reserve it leaves its readers.
    fn shadows_fit(device: &wgpu::Device) -> bool {
        let materials = helio_mats::MaterialBindingConfig::for_device(device);
        let table = if materials.uses_binding_arrays() {
            0
        } else {
            materials.max_textures as u32
        };
        helio_light_api::ForwardShadows::fits(
            &device.limits(),
            Self::FRAGMENT_STORAGE_BUFFERS,
            // The medium's volume.
            table + 1,
        )
    }

    fn pipeline_layout(
        device: &wgpu::Device,
        scene: &wgpu::BindGroupLayout,
        materials: &wgpu::BindGroupLayout,
        medium: Option<&wgpu::BindGroupLayout>,
        shadows: Option<&helio_light_api::ForwardShadows>,
    ) -> wgpu::PipelineLayout {
        let mut groups = vec![Some(scene), Some(materials), medium];
        groups.extend(shadows.map(|shadows| Some(shadows.layout())));
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Transparent PL"),
            bind_group_layouts: &groups,
            immediate_size: 0,
        })
    }

    /// Filter the surfaces' shadows as `quality` asks, where the device has
    /// room for them.
    pub fn with_shadow_quality(
        mut self,
        device: &wgpu::Device,
        quality: helio_light_api::ShadowQuality,
    ) -> Self {
        if self.shadows.is_some() {
            let shadows = helio_light_api::ForwardShadows::new(device, quality);
            self.pipeline_layout = Self::pipeline_layout(
                device,
                &self.bind_group_layout_0,
                &self.bind_group_layout_1,
                Some(&self.medium_layout),
                Some(&shadows),
            );
            self.shadows = Some(shadows);
        }
        self
    }

    /// Composite each fragment through `media` at its own depth (over a
    /// scene colour the media were already composited into).
    pub fn with_media(mut self, media: Option<helio_frame_api::media::MediaResources>) -> Self {
        self.media = media;
        self
    }

    /// Publish R8 transparency coverage for temporal AA. Custom templates can
    /// opt in with HELIO_TRANSPARENT_REACTIVITY and a vec4 alpha at location 2.
    pub fn with_reactive_mask(mut self) -> Self {
        self.reactive_mask = true;
        self
    }

    /// Optional GPU timestamps around the transparent render pass.
    pub fn enable_timing(&mut self, device: &wgpu::Device) -> bool {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return false;
        }
        self.timing_query = Some(device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("Transparent pass timings"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        }));
        true
    }

    pub fn timing_query(&self) -> Option<&wgpu::QuerySet> {
        self.timing_query.as_ref()
    }
}

/// Resolves weighted accumulation and revealage into the colour chain. The
/// intermediate targets are graph-owned and therefore resize and alias with
/// the frame like every other transient render resource.
pub struct TransparentCompositePass {
    input: &'static str,
    input_alias: Option<&'static str>,
    output: &'static str,
    format: wgpu::TextureFormat,
    pipeline: helio_core::shader::DeferredRender,
    layout: wgpu::BindGroupLayout,
    bindings: Option<([wgpu::TextureView; 3], wgpu::BindGroup)>,
}

impl TransparentCompositePass {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        input: &'static str,
        input_alias: Option<&'static str>,
        output: &'static str,
    ) -> Self {
        let entries = [0, 1, 2].map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Transparent OIT Composite BGL"),
            entries: &entries,
        });
        let module = helio_core::shader::module(
            device,
            "Transparent OIT Composite",
            include_str!("../shaders/oit_composite.wgsl"),
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Transparent OIT Composite PL"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Transparent OIT Composite Pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            },
        );
        Self {
            input,
            input_alias,
            output,
            format,
            pipeline,
            layout,
            bindings: None,
        }
    }
}

impl RenderPass for TransparentCompositePass {
    fn name(&self) -> &'static str {
        "TransparentCompositePass"
    }

    fn reads(&self) -> &'static [&'static str] {
        let mut reads = vec![self.input, OIT_ACCUMULATION, OIT_REVEALAGE];
        reads.extend(self.input_alias);
        helio_frame_api::static_names(&reads)
    }

    fn writes(&self) -> &'static [&'static str] {
        helio_frame_api::static_names(&[self.output])
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        builder.read(self.input);
        if let Some(alias) = self.input_alias {
            builder.read(alias);
        }
        builder.read(OIT_ACCUMULATION);
        builder.read(OIT_REVEALAGE);
        builder.write_color_raw(self.output, self.format, ResourceSize::MatchSurface);
    }

    fn render_pass_descriptor_with_storage<'a>(
        &'a self,
        _target: &'a wgpu::TextureView,
        _depth: &'a wgpu::TextureView,
        resources: &'a helio_core::ResourceRegistry<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        let target = resources.texture_view(helio_core::ResourceKey::new(self.output))?;
        let attachments: &'a [Option<wgpu::RenderPassColorAttachment<'a>>] = storage
            .retain_boxed_slice(Box::new([Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })]));
        Some(wgpu::RenderPassDescriptor {
            label: Some("Transparent OIT Composite"),
            color_attachments: attachments,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let views = [
            ctx.registry
                .get::<&wgpu::TextureView>(helio_core::ResourceKey::new(self.input))
                .ok_or_else(|| helio_core::Error::ResourceNotFound(self.input.to_string()))?
                .clone(),
            ctx.registry
                .get::<&wgpu::TextureView>(helio_core::ResourceKey::new(OIT_ACCUMULATION))
                .ok_or_else(|| helio_core::Error::ResourceNotFound(OIT_ACCUMULATION.to_string()))?
                .clone(),
            ctx.registry
                .get::<&wgpu::TextureView>(helio_core::ResourceKey::new(OIT_REVEALAGE))
                .ok_or_else(|| helio_core::Error::ResourceNotFound(OIT_REVEALAGE.to_string()))?
                .clone(),
        ];
        if self.bindings.as_ref().map(|(old, _)| old) != Some(&views) {
            let entries: Vec<_> = views
                .iter()
                .enumerate()
                .map(|(binding, view)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: wgpu::BindingResource::TextureView(view),
                })
                .collect();
            self.bindings = Some((
                views.clone(),
                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Transparent OIT Composite BG"),
                    layout: &self.layout,
                    entries: &entries,
                }),
            ));
        }
        let mut pass = ctx.render_cmds().unwrap();
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings.as_ref().unwrap().1, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }
}

impl RenderPass for TransparentPass {
    fn scene_buffers(&self) -> &'static [&'static str] {
        const LIST: &[&str] = &[
            helio_mesh_api::MESH_INDICES.name(),
            helio_mesh_api::MESH_VERTICES.name(),
            helio_mats::MATERIALS.name(),
            helio_light_api::SCENE_LIGHTS.name(),
            helio_mesh_api::SKIN_CACHE_ROWS.name(),
            helio_mesh_api::SKIN_CACHE.name(),
        ];
        LIST
    }

    fn name(&self) -> &'static str {
        match self.role {
            helio_mats::ProgramRole::Shading => "TransparentPass",
            helio_mats::ProgramRole::Feedback => "TransparentFeedbackPass",
        }
    }

    fn reads(&self) -> &'static [&'static str] {
        if self.role == helio_mats::ProgramRole::Feedback {
            return &[
                helio_mats::MATERIAL_TEXTURES,
                helio_frame_api::gbuffer::DEPTH,
                "object_batch",
                "culled_batch",
            ];
        }
        // The scene colour drawn over and the medium are named when the pass
        // is built, so declared once per distinct list.
        let mut reads = Vec::with_capacity(8);
        reads.push(helio_mats::MATERIAL_TEXTURES);
        if let Some(media) = self.media {
            reads.extend([media.grid, media.parameters]);
        }
        reads.extend([
            helio_frame_api::gbuffer::DEPTH,
            helio_light_api::CLUSTER_LIGHT_GRID,
            helio_core::resource_keys::RENDER_ENVIRONMENT,
            "object_batch",
            "culled_batch",
        ]);
        helio_frame_api::static_names(&reads)
    }

    fn writes(&self) -> &'static [&'static str] {
        if self.role == helio_mats::ProgramRole::Feedback {
            return &[];
        }
        let mut writes = Vec::with_capacity(3);
        writes.extend([OIT_ACCUMULATION, OIT_REVEALAGE]);
        if self.reactive_mask {
            writes.push(helio_frame_api::color::REACTIVE_MASK);
        }
        helio_frame_api::static_names(&writes)
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        if self.role == helio_mats::ProgramRole::Feedback {
            // Draws into no target: the frame's depth, read-only, and the draws.
            builder.read(helio_mats::MATERIAL_TEXTURES);
            builder.read(helio_frame_api::gbuffer::DEPTH);
            builder.read("object_batch");
            builder.read("culled_batch");
            return;
        }
        builder.write_color_raw(
            OIT_ACCUMULATION,
            wgpu::TextureFormat::Rgba16Float,
            ResourceSize::MatchSurface,
        );
        builder.write_color_raw(
            OIT_REVEALAGE,
            wgpu::TextureFormat::R16Float,
            ResourceSize::MatchSurface,
        );
        if self.reactive_mask {
            builder.write_color_raw(
                helio_frame_api::color::REACTIVE_MASK,
                wgpu::TextureFormat::R8Unorm,
                helio_core::graph::ResourceSize::MatchSurface,
            );
        }
        builder.read(helio_mats::MATERIAL_TEXTURES);
        if let Some(media) = self.media {
            builder.read(media.grid);
            builder.read(media.parameters);
        }
        builder.read(helio_frame_api::gbuffer::DEPTH);
        builder.read(helio_light_api::CLUSTER_LIGHT_GRID);
        builder.read_optional(helio_frame_api::lighting::sky::SKY_FRAME);
        builder.read_optional(helio_frame_api::lighting::sky::SKY_TABLE);
        if self.shadows.is_some() {
            helio_light_api::ForwardShadows::declare(builder);
        }
        builder.read("object_batch");
        builder.read("culled_batch");
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        // The environment's ambient, as the opaque lighting takes it.
        let (ambient_color, ambient_intensity) = ctx
            .registry
            .get::<helio_core::RenderEnvironment>(helio_core::resource_keys::render_environment())
            .map_or(([0.0; 3], 0.0), |environment| {
                (environment.ambient_color, environment.ambient_intensity)
            });
        let num_tiles_x = ctx.width.div_ceil(16);
        let num_tiles_y = ctx.height.div_ceil(16);
        let scene_lights = ctx.scene_buffers.get(helio_light_api::SCENE_LIGHTS.key());
        let light_count = scene_lights.map_or(0, |lights| lights.row_capacity());
        ctx.write_buffer(
            &self.globals_buf,
            0,
            bytemuck::bytes_of(&TransparentGlobals {
                frame: ctx.frame_num as u32,
                delta_time: 0.0,
                light_count,
                ambient_intensity,
                ambient_color: [ambient_color[0], ambient_color[1], ambient_color[2], 1.0],
                csm_splits: helio_light_api::CSM_SPLITS,
                num_tiles_x,
                num_tiles_y,
                screen_width: ctx.width as f32,
                screen_height: ctx.height as f32,
                _pad0: 0,
                time: ctx.time,
                _pad1: 0,
                _pad2: 0,
            }),
        );
        Ok(())
    }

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
            // No target: the frame's depth, read-only (the pass samples it as its
            // guard), is the one attachment a pass needs.
            return Some(wgpu::RenderPassDescriptor {
                label: Some("Transparent Feedback"),
                color_attachments: &[],
                depth_stencil_attachment: Some(helio_mats::feedback::depth_attachment(depth)),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        let accumulation =
            resources.texture_view(helio_core::ResourceKey::new(OIT_ACCUMULATION))?;
        let revealage = resources.texture_view(helio_core::ResourceKey::new(OIT_REVEALAGE))?;
        let mut attachments = vec![
            Some(wgpu::RenderPassColorAttachment {
                view: accumulation,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            }),
            Some(wgpu::RenderPassColorAttachment {
                view: revealage,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                    store: wgpu::StoreOp::Store,
                },
            }),
        ];
        if self.reactive_mask {
            attachments.push(Some(wgpu::RenderPassColorAttachment {
                view: resources.texture_view(helio_core::ResourceKey::new(
                    helio_frame_api::color::REACTIVE_MASK,
                ))?,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            }));
        }
        let color_attachments = storage.retain_boxed_slice(attachments.into_boxed_slice());
        Some(wgpu::RenderPassDescriptor {
            label: Some("Transparent"),
            color_attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                // The graph-provided depth view matches the active scene
                // resolution. FULL_RES_DEPTH can be larger when rendering
                // the scene at a reduced scale.
                view: depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: self.timing_query.as_ref().map(|query| {
                wgpu::RenderPassTimestampWrites {
                    query_set: query,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                }
            }),
            occlusion_query_set: None,
            multiview_mask: None,
        })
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
        let segments = culled.segments;
        if segments
            .in_bucket(helio_mesh_api::ShadingBucket::Transparent)
            .next()
            .is_none()
        {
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

        // Rebuild bind group 1 (lights + transforms + cluster data) when
        // buffer pointers change. Lights are always read from the SceneDB
        // component buffer; the camera buffer is a valid binding fallback
        // when no light component has been authored yet.
        let cluster = ctx.registry.get::<helio_light_api::ClusterLightGrid<'_>>(
            helio_core::ResourceKey::new(helio_light_api::CLUSTER_LIGHT_GRID),
        );
        let lights_handle = ctx.scene_buffers.get(helio_light_api::SCENE_LIGHTS.key());
        let lights_buf = lights_handle
            .map(|handle| &handle.buffer)
            .unwrap_or(batch.instances);
        let stand_in = self
            .stand_in
            .get_or_insert_with(|| helio_mats::MaterialStandIn::new(&ctx.device, ctx.queue));
        let material_textures = ctx
            .registry
            .get::<helio_mats::MaterialTextureBindings<'_>>(helio_mats::material_textures())
            .unwrap_or_else(|| stand_in.textures());
        if self.role == helio_mats::ProgramRole::Feedback && helio_mats::feedback::skips(ctx.registry) {
            // Not a render the feedback pass runs in (its cadence, off, or a
            // multiview frame).
            return Ok(());
        }
        let materials_handle = ctx.scene_buffers.get(helio_mats::MATERIALS.key());
        let materials_buf = materials_handle
            .map(|handle| &handle.buffer)
            .unwrap_or(stand_in.rows());
        let materials_epoch = materials_handle.map_or(0, |handle| handle.epoch as usize);
        // SceneDB epoch, not this frame's handle address: a reallocated
        // lights buffer can land at the same address.
        let lights_ptr = lights_handle.map_or(usize::MAX, |handle| handle.epoch as usize);
        let bg1_key = (
            lights_ptr,
            cluster.map(|c| c.tile_light_lists.clone()),
            cluster.map(|c| c.tile_light_counts.clone()),
            materials_epoch,
            material_textures.version,
        );
        let feedback = self.role == helio_mats::ProgramRole::Feedback;
        if feedback {
            // The material rows, their texture metadata and the table, with the
            // demand buffer and the guard's inputs; no lights.
            let key = (materials_epoch, material_textures.version, ctx.depth.clone());
            let epoch = (key.0, key.1);
            if let Some(group) = self.feedback_groups.get(epoch, &key.2) {
                self.bind_group_1 = Some(group);
            } else {
                let mut entries = vec![
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: materials_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: material_textures.material_textures.as_entire_binding(),
                    },
                ];
                self.material_binding.append_bind_group_entries(
                    &mut entries,
                    7,
                    material_textures.texture_views,
                    material_textures.sampler,
                    material_textures.entries,
                    material_textures.graph_textures,
                );
                self.material_binding.append_feedback_bind_group_entries(
                    &mut entries,
                    7,
                    &material_textures,
                    ctx.depth,
                );
                let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Transparent Feedback BG 1"),
                    layout: &self.bind_group_layout_1,
                    entries: &entries,
                });
                self.feedback_groups.insert(epoch, key.2, group.clone());
                self.bind_group_1 = Some(group);
            }
        } else if self.bind_group_1_key.as_ref() != Some(&bg1_key) {
            let fallback = batch.instances;
            let tile_lists = cluster.map(|c| c.tile_light_lists).unwrap_or(fallback);
            let tile_counts = cluster.map(|c| c.tile_light_counts).unwrap_or(fallback);
            let mut entries = vec![
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: lights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: tile_lists.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: tile_counts.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: materials_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: material_textures.material_textures.as_entire_binding(),
                },
            ];
            self.material_binding.append_bind_group_entries(
                &mut entries,
                7,
                material_textures.texture_views,
                material_textures.sampler,
                material_textures.entries,
                material_textures.graph_textures,
            );
            self.bind_group_1 = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Transparent BG 1"),
                layout: &self.bind_group_layout_1,
                entries: &entries,
            }));
            self.bind_group_1_key = Some(bg1_key);
        }

        // Rebuild bind group 0 (camera + globals + instances) when buffer
        // handles change -- `batch.instances` is a `GrowableBuffer` that can
        // reallocate across frames as the scene grows, so this can't be
        // built once at construction time (mirrors `bind_group_1`'s pattern).
        let skin_buf = ctx
            .scene_buffers
            .get(helio_mesh_api::SKIN_CACHE.key())
            .map(|h| h.buffer.clone())
            .unwrap_or_else(|| batch.instances.clone());
        let palette_buf = ctx
            .scene_buffers
            .get(helio_mesh_api::SKIN_CACHE_ROWS.key())
            .map(|h| h.buffer.clone())
            .unwrap_or_else(|| batch.instances.clone());
        let sky = |name, absent: &wgpu::Buffer| {
            ctx.registry
                .get::<&wgpu::Buffer>(helio_core::ResourceKey::new(name))
                .unwrap_or(absent)
                .clone()
        };
        let bg0_key = [
            ctx.camera.clone(),
            batch.instances.clone(),
            skin_buf,
            palette_buf,
            sky(helio_frame_api::lighting::sky::SKY_FRAME, &self.no_sky[0]),
            sky(helio_frame_api::lighting::sky::SKY_TABLE, &self.no_sky[1]),
        ];
        if self.bind_group_key.as_ref() != Some(&bg0_key) {
            self.bind_group = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Transparent BG 0"),
                layout: &self.bind_group_layout_0,
                entries: &[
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
                        resource: bg0_key[2].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: bg0_key[3].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: bg0_key[4].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: bg0_key[5].as_entire_binding(),
                    },
                ],
            }));
            self.bind_group_key = Some(bg0_key);
        }

        // The medium belongs to its producer; retain only borrowed GPU handles
        // in this derived binding cache. Without one, a zero-range bypass.
        let medium_view = self
            .media
            .and_then(|media| {
                ctx.registry
                    .get::<&wgpu::TextureView>(helio_core::ResourceKey::new(media.grid))
            })
            .unwrap_or(&self.medium_fallback);
        let medium_parameters = self
            .media
            .and_then(|media| {
                ctx.registry
                    .get::<&wgpu::Buffer>(helio_core::ResourceKey::new(media.parameters))
            })
            .unwrap_or(&self.medium_fallback_parameters);
        let medium_key = (medium_view.clone(), medium_parameters.clone());
        if self.medium_key.as_ref() != Some(&medium_key) {
            self.medium_group = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Transparent medium"),
                layout: &self.medium_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(medium_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.medium_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: medium_parameters.as_entire_binding(),
                    },
                ],
            }));
            self.medium_key = Some(medium_key);
        }
        let slots = self
            .draw_slots
            .buffer(
                &ctx.device,
                helio_mesh_api::DrawSlots::len_of(
                    batch.instances.size(),
                    helio_mesh_api::draw_slots::INSTANCE_BYTES,
                ),
            )
            .clone();
        let shadow_group = self.shadows.as_mut().map(|shadows| shadows.bind_group(ctx).clone());
        let mut rp = ctx.render_cmds().unwrap();
        rp.set_bind_group(0, self.bind_group.as_ref().unwrap(), &[]);
        rp.set_bind_group(1, self.bind_group_1.as_ref().unwrap(), &[]);
        if feedback {
            // A fraction of the frame's resolution, each pixel standing for one
            // texel of its block this frame (`helio_mats::feedback`).
            let [x, y, width, height] = helio_mats::feedback::viewport_for(
                self.feedback_layout,
                ctx.width,
                ctx.height,
                material_textures.feedback_origin,
            );
            rp.set_viewport(x, y, width, height, 0.0, 1.0);
        } else {
            rp.set_bind_group(2, self.medium_group.as_ref().unwrap(), &[]);
            if let Some(group) = shadow_group.as_ref() {
                rp.set_bind_group(helio_light_api::FORWARD_SHADOWS_GROUP, group, &[]);
            }
        }
        rp.set_vertex_buffer(0, vertices.slice(..));
        rp.set_vertex_buffer(1, slots.slice(..));
        rp.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);

        // One draw per transparent material segment (see `DrawSegments`).
        for (index, segment) in segments.in_bucket(helio_mesh_api::ShadingBucket::Transparent) {
            let key = RadiantShaderKey {
                template_id: segment.template_class(),
                graph_hash: segment.graph_hash,
                feature_flags: segment.raster_flags(),
            };
            if let Some(pipeline) = self.drawable_pipeline(&ctx.device, key) {
                rp.set_pipeline(pipeline);
                segments.draw(&mut rp, index);
                if feedback {
                    helio_mats::feedback::note_drawn_at(ctx.registry, self.feedback_layout.divisor);
                }
            }
        }
        Ok(())
    }
}

impl TransparentPass {
    /// The pipeline to draw `key`'s segment with: its own once compiled, else
    /// the default transparent material's of the same raster state, else none
    /// (the segment is skipped until one is ready; the frame never waits for a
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
        // templates that live in the shared scene-wide registry; class 0 is
        // this pass's own transparent base.
        let shared = if key.template_id >= helio_mats::FIRST_CUSTOM_MATERIAL_CLASS {
            self.shared_registry.clone()
        } else {
            None
        };
        let guard = shared.as_ref().map(|shared| shared.read().unwrap());
        let template = guard
            .as_ref()
            .and_then(|guard| guard.get(key.template_id))
            .unwrap_or_else(|| {
                if key.template_id >= helio_mats::FIRST_CUSTOM_MATERIAL_CLASS {
                    log::debug!(
                        "[Transparent] template class {} not found, falling back to class 0",
                        key.template_id
                    );
                }
                self.local_templates
                    .get(0)
                    .expect("the default transparent template (class 0)")
            })
            .clone();
        drop(guard);
        let graph_wgsl = if key.graph_hash != 0 {
            helio_mats::graph_source(key.graph_hash).unwrap_or_default()
        } else {
            String::new()
        };
        let program = self.program;
        let supports_reactivity = program.contains("HELIO_TRANSPARENT_REACTIVITY");
        let reactive_mask = self.reactive_mask;
        let layout = self.pipeline_layout.clone();
        let material_binding = helio_mats::MaterialBindingConfig::for_device(device);
        let role = self.role;
        let feedback = role == helio_mats::ProgramRole::Feedback;
        let shadowed = self.shadows.is_some();
        let specular_aa = self.specular_aa.constants();
        let feedback_layout = self.feedback_layout;
        let label = format!(
            "Transparent template {} graph {:x} flags {:x}",
            key.template_id, key.graph_hash, key.feature_flags,
        );
        self.pipelines.get(
            device,
            &key,
            || label,
            move |device| {
                let mut fragment_constants = specular_aa.to_vec();
                if feedback {
                    // The pass's pixels are larger than the frame's.
                    fragment_constants.extend(helio_mats::feedback::fragment_constants_for(feedback_layout));
                }
                let mut snippets = vec![
                    helio_mesh_api::DRAW_ROWS_SNIPPET,
                    helio_mesh_api::SKINNING_SNIPPET,
                    helio_frame_api::rays::stream::SNIPPET,
                    helio_light_api::LIGHT_LIST_SNIPPET,
                    helio_light_api::LIGHT_FORWARD_SNIPPET,
                    helio_frame_api::gbuffer::BSDF_SNIPPET,
                    helio_frame_api::media::SNIPPET,
                    helio_frame_api::lighting::sky::SKY_SNIPPET,
                    helio_frame_api::lighting::sky::SKY_TABLE_SNIPPET,
                    helio_frame_api::lighting::sky::SURFACE_AMBIENT_SNIPPET,
                ];
                if shadowed {
                    snippets.extend([
                        helio_light_api::SHADOW_ATLAS_SNIPPET,
                        helio_light_api::SHADOW_LOOKUP_SNIPPET,
                        helio_light_api::SHADOW_FILTER_SNIPPET,
                        helio_light_api::FORWARD_SHADOWS_SNIPPET,
                    ]);
                } else {
                    snippets.push(helio_light_api::LIGHT_UNSHADOWED_SNIPPET);
                }
                let source = helio_mats::radiant::compose_program(
                    &template,
                    program,
                    &graph_wgsl,
                    &snippets,
                    material_binding,
                    role,
                );
                // Runtime-generated WGSL (template + material graph + webgpu
                // fixups): there is no source file to watch, so it cannot go
                // through `helio_core::shader::module`'s registered path.
                #[allow(clippy::disallowed_methods)]
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("Transparent Shader"),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
                let additive = wgpu::BlendState {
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
                };
                let reveal = wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::Zero,
                        dst_factor: wgpu::BlendFactor::OneMinusSrc,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::Zero,
                        dst_factor: wgpu::BlendFactor::OneMinusSrc,
                        operation: wgpu::BlendOperation::Add,
                    },
                };
                let mut targets = vec![
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: Some(additive),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R16Float,
                        blend: Some(reveal),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ];
                if feedback {
                    // The feedback pass draws into no target.
                    targets.clear();
                }
                if reactive_mask && !feedback {
                    targets.push(Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R8Unorm,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent::OVER,
                        }),
                        write_mask: if supports_reactivity {
                            wgpu::ColorWrites::RED
                        } else {
                            wgpu::ColorWrites::empty()
                        },
                    }));
                }
                helio_core::shader::create_render_pipeline_deferred(
                    device,
                    wgpu::RenderPipelineDescriptor {
                        label: Some("Transparent Pipeline"),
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
                            ],
                        },
                        fragment: Some(wgpu::FragmentState {
                            module: &module,
                            entry_point: Some(if feedback { "fs_feedback" } else { "fs_main" }),
                            compilation_options: wgpu::PipelineCompilationOptions {
                                constants: &fragment_constants,
                                ..Default::default()
                            },
                            targets: &targets,
                        }),
                        primitive: wgpu::PrimitiveState {
                            topology: wgpu::PrimitiveTopology::TriangleList,
                            cull_mode: None,
                            ..Default::default()
                        },
                        depth_stencil: Some(if feedback {
                            helio_mats::feedback::depth_stencil_state()
                        } else {
                            wgpu::DepthStencilState {
                                format: wgpu::TextureFormat::Depth32Float,
                                depth_write_enabled: Some(false),
                                depth_compare: Some(helio_core::depth::NEARER),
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

#[cfg(test)]
mod reactivity_tests;
