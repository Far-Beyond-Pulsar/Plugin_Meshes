//! G-Buffer pass.
//!
//! Renders opaque geometry to 8 render targets (albedo, normal, ORM, emissive,
//! surface, sss, extra, velocity) + depth.
//! O(1) CPU: single `multi_draw_indexed_indirect` call regardless of scene size.
//!
//! # Render Targets (owned by this pass)
//!
//! | Slot | Name           | Format        | Contents                          |
//! |------|----------------|---------------|-----------------------------------|
//! | 0    | albedo         | Rgba8Unorm    | albedo.rgb + alpha                |
//! | 1    | normal         | Rgba16Float   | world normal.xyz + F0.r           |
//! | 2    | orm            | Rgba8Unorm    | AO, roughness, metallic, F0.g     |
//! | 3    | emissive       | Rgba16Float   | emissive.rgb + F0.b               |
//! | 7    | gbuffer_velocity | Rgba16Float  | motion.xy + depth residual.z / validity.w  |
//!
//! # Material Bind Group
//!
//! Group 1 is the materials' table (`helio_mats`): the material rows, the
//! texture metadata and the texture table the materials' feature publishes
//! (`MATERIAL_TEXTURES`), or the stand-in without the materials plugin
//! (`MaterialStandIn`: default grey PBR):
//!  - binding 0: materials storage buffer
//!  - binding 1: material_textures storage buffer (MaterialTextureData array)
//!  - native: binding arrays for scene textures and samplers
//!  - WebGPU: 16 fixed texture bindings followed by 16 fixed sampler bindings
//!
//! # Program
//!
//! [`GBUFFER_PROGRAM`] is the meshes' vertex layout, instance rows and
//! G-buffer packing; a material class's template (its surface function)
//! and graph are composed into it (`RadiantTemplate::compose`).
//!
//! # Vertex / Index Buffers
//!
//! This pass owns no mesh data.  The caller must bind the shared mesh vertex
//! buffer (slot 0) and index buffer before this pass executes.

pub mod feature;
pub use feature::{GBufferDrawers, SelectionDrawers};
pub mod selection;

use bytemuck::{Pod, Zeroable};

pub mod depth_material;
use helio_mats::radiant::RadiantShaderKey;
use helio_mesh_api::{
    multi_draw_indexed_indirect, CulledBatchFrameData, DrawSlots, ObjectBatchFrameData,
    DRAW_SLOT_LAYOUT, DRAW_VERTEX_LAYOUT,
};

/// Debug mode id of the wireframe view (needs `POLYGON_MODE_LINE`).
const WIREFRAME_DEBUG_MODE: u32 = 40;
use helio_core::graph::{ResourceBuilder, ResourceSize};
use helio_core::{
    DebugViewDescriptor, PassContext, PrepareContext, RenderPass, Result as HelioResult,
};

// ── Uniform types ─────────────────────────────────────────────────────────────

/// Per-frame globals uploaded to the GPU each frame (matches `Globals` in gbuffer.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GBufferGlobals {
    pub frame: u32,
    pub delta_time: f32,
    pub light_count: u32,
    pub ambient_intensity: f32,
    pub ambient_color: [f32; 4],
    pub debug_mode: u32,
    pub screen_width: f32,
    pub screen_height: f32,
    /// The host-driven frame clock (`PrepareContext::time`): the
    /// shader-graph `time` node.
    pub time: f32,
}

// ── Pass struct ───────────────────────────────────────────────────────────────

pub struct GBufferPass {
    /// What the pass is for: shading the G-buffer, or the texture feedback pass
    /// that re-draws it at a reduced resolution to measure which mip each
    /// texture is read at ([`Self::feedback`], `helio_mats::feedback`).
    role: helio_mats::ProgramRole,
    /// How its materials' specular anti-aliasing widens roughness.
    specular_aa: helio_mats::SpecularAa,
    /// The feedback pass's resolution and whether it runs (`helio_mats::FeedbackLayout`:
    /// the table's, from the same project settings). The default without one.
    feedback_layout: helio_mats::FeedbackLayout,
    /// The draw slots the vertex shader reads (see [`DrawSlots`]).
    draw_slots: DrawSlots,
    timing_query: Option<wgpu::QuerySet>,
    material_binding: helio_mats::MaterialBindingConfig,
    /// The material variants' pipelines, compiled off the frame.
    pipelines: helio_core::compile::Variants<RadiantShaderKey, helio_core::shader::DeferredRender>,
    /// Device supports `POLYGON_MODE_LINE`, so the wireframe debug view is offered.
    wireframe_supported: bool,
    /// The view the pass draws (`helio_core::view`): its winding and clip.
    view: helio_core::ViewDescription,
    /// Draws the meshes' occurrences through the frame's portal chains
    /// instead of the culled instances (`Self::portal_occurrences`): loads
    /// the G-buffer the phase's opener cleared.
    occurrences: Option<Occurrences>,
    /// Draws the instances other plugins offer (`Self::classic_sources`) instead of the object
    /// batch's: loads the G-buffer the phase's opener cleared. A member only while an offered
    /// source is live.
    classic: Option<helio_mesh_api::ClassicSources>,
    /// The materials' opaque templates (`helio_mats::MaterialTemplates`),
    /// shared, never deep-cloned (see `SharedTemplateRegistry`). `None`: the
    /// built-in templates.
    template_registry: Option<helio_mats::radiant::SharedTemplateRegistry>,
    pipeline_layout: wgpu::PipelineLayout,
    bind_group_layout_0: wgpu::BindGroupLayout,
    bind_group_layout_1: wgpu::BindGroupLayout,
    /// Shared UV reference image used by the UV visualization mode
    /// ([`UV_DEBUG_MODE`]); a white texel while that mode is off.
    uv_grid_texture: wgpu::Texture,
    /// Pixels waiting for their upload in `prepare` (empty once uploaded).
    uv_grid_pixels: Vec<u8>,
    uv_grid_extent: (u32, u32),
    uv_grid_bind_group_layout: wgpu::BindGroupLayout,
    uv_grid_bind_group: wgpu::BindGroup,
    uv_grid_uploaded: bool,
    /// Whether `uv_grid_texture` holds the reference image (not the texel).
    uv_grid_full: bool,
    /// Group 0: camera + globals + instance_data. Rebuilt when buffer pointers change.
    bind_group_0: Option<wgpu::BindGroup>,
    bind_group_0_key: Option<[wgpu::Buffer; 9]>,
    /// Group 1: materials + material_textures + bindless texture arrays.
    bind_group_1: Option<wgpu::BindGroup>,
    /// What bind group 1 was built from: the table's version, the material rows'
    /// epoch and, for the feedback pass, the frame depth it samples.
    groups_1:
        helio_mats::feedback::DepthGroups<(u64, u64), Option<wgpu::TextureView>, wgpu::BindGroup>,
    /// Per-frame globals uploaded in `prepare()`.
    globals_buf: wgpu::Buffer,
    /// Debug visualisation mode forwarded to the GBuffer shader (0 = off).
    pub debug_mode: u32,
    /// Bound for baked lighting's lightmap regions while no bake publishes
    /// them (one region with no lightmap).
    no_lightmap_regions: wgpu::Buffer,
    /// Whether the graph requested baked lighting's lightmap UV as the
    /// G-buffer's surface payload (`LIGHTMAP_PAYLOAD` in gbuffer.wgsl).
    lightmap_payload: bool,
    /// [`Self::with_impostor_switch`].
    impostor_switch: helio_mesh_api::ImpostorSwitch,
    /// Offered instances may carry a dissolve level ([`Self::classic_sources`]).
    row_dissolve: bool,
    /// Zeroed sentinel storage for scenes without skeletal assets.
    fallback_skeletal_storage: wgpu::Buffer,
    /// What the material bind group holds without the materials plugin's
    /// texture table or material rows (default grey PBR), made on first use.
    stand_in: Option<helio_mats::MaterialStandIn>,
}

/// The meshes' G-buffer program (`shaders/gbuffer.wgsl`): the vertex
/// layout, the instance rows (`//!use mesh_draw_rows`) and the G-buffer
/// packing, over the materials' snippets; a template's surface function is
/// composed after it.
pub const GBUFFER_PROGRAM: &str = include_str!("../shaders/gbuffer.wgsl");
/// The snippets [`GBUFFER_PROGRAM`] composes with: the meshes' draw rows and
/// skin cache, and the frame's G-buffer output.
pub const GBUFFER_PROGRAM_SNIPPETS: [helio_core::shader::ShaderSnippet; 10] = [
    helio_frame_api::gbuffer::MOTION_SNIPPET,
    helio_mesh_api::DRAW_ROWS_SNIPPET,
    helio_mesh_api::IMPOSTOR_MEAN_SNIPPET,
    helio_mesh_api::REPRESENTATION_SNIPPET,
    helio_mesh_api::REPRESENTATION_DEBUG_SNIPPET,
    helio_mesh_api::SKINNING_SNIPPET,
    helio_frame_api::rays::stream::SNIPPET,
    helio_frame_api::gbuffer::OUTPUT_SNIPPET,
    helio_bake_api::LIGHTMAP_REGIONS_SNIPPET,
    helio_portal_api::PORTAL_CHAIN_SNIPPET,
];

/// What the occurrence mode adds (`GBufferPass::portal_occurrences`): the
/// layout of group 3 (per occurrence its chain, the chains, their stages,
/// the aperture mask), the pipeline layout with it, and the group.
struct Occurrences {
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    group: helio_core::CachedBindGroup,
    /// Whether the frame publishes portal chains (a member only then).
    live: bool,
}

impl GBufferPass {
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

    /// The graph's impostor switch, for the switch band debug view.
    pub fn with_impostor_switch(mut self, switch: helio_mesh_api::ImpostorSwitch) -> Self {
        self.impostor_switch = switch;
        self
    }

    /// Draws `view` (`helio_frame_api::view::view_of`): a mirrored view's
    /// winding and a clipped view's plane.
    pub fn with_view(mut self, view: helio_core::ViewDescription) -> Self {
        self.view = view;
        self
    }

    /// Draws the meshes again through the frame's portal chains
    /// (`helio_portal_api`): the occurrences the occlusion cull's portal pass
    /// found (`helio_mesh_api::PortalOccurrenceFrameData`), with the same
    /// program's occurrence entry points, after the portals' aperture mask
    /// (`helio_portal_api::OCCURRENCE_ORDER`), into the open G-buffer.
    pub fn portal_occurrences(mut self, device: &wgpu::Device) -> Self {
        let storage = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GBuffer Occurrences BGL 3"),
            entries: &[
                storage(0, wgpu::ShaderStages::VERTEX),
                storage(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
                storage(2, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("GBuffer Occurrences PL"),
            bind_group_layouts: &[
                Some(&self.bind_group_layout_0),
                Some(&self.bind_group_layout_1),
                // The feedback pass draws no debug view, so no reference image.
                (self.role == helio_mats::ProgramRole::Shading)
                    .then_some(&self.uv_grid_bind_group_layout),
                Some(&layout),
            ],
            immediate_size: 0,
        });
        self.occurrences = Some(Occurrences {
            layout,
            pipeline_layout,
            group: helio_core::CachedBindGroup::default(),
            live: false,
        });
        self
    }

    /// Draws the instances of the sources offered to `sources` (`helio_mesh_api::ClassicSources`)
    /// with the same program and pipelines as the batch, after it, into the open G-buffer.
    pub fn classic_sources(mut self, sources: helio_mesh_api::ClassicSources) -> Self {
        self.classic = Some(sources);
        self
    }

    /// Dissolves the offered instances whose row carries a level (a mesh instance
    /// set that fades out).
    pub fn with_row_dissolve(mut self, on: bool) -> Self {
        self.row_dissolve = on;
        self
    }

    /// Create the GBuffer pass.
    /// Compiles surfaces from `templates` (custom template classes
    /// included) instead of the built-in templates alone.
    pub fn with_template_registry(
        mut self,
        templates: helio_mats::radiant::SharedTemplateRegistry,
    ) -> Self {
        self.template_registry = Some(templates);
        self
    }

    pub fn new(device: &wgpu::Device) -> Self {
        Self::build(device, helio_mats::ProgramRole::Shading)
    }

    /// The texture feedback pass of the G-buffer (`helio_mats::feedback`): the
    /// same culled draws, program and pipelines per material variant, drawn at
    /// a reduced resolution into no target, with fragment shaders that only
    /// note the textures they read and only where the fragment is the frame's
    /// visible surface. A shading pass records nothing, so it keeps early
    /// depth rejection.
    pub fn feedback(device: &wgpu::Device) -> Self {
        Self::build(device, helio_mats::ProgramRole::Feedback)
    }

    fn build(device: &wgpu::Device, role: helio_mats::ProgramRole) -> Self {
        let material_binding = helio_mats::MaterialBindingConfig::for_device(device);
        // ── Globals buffer ────────────────────────────────────────────────────
        let globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GBufferGlobals"),
            size: std::mem::size_of::<GBufferGlobals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // ── Bind Group Layout 0 ───────────────────────────────────────────────
        let bind_group_layout_0 =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("GBuffer BGL 0"),
                entries: &[
                    // binding 0: camera (storage, VERTEX | FRAGMENT)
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
                    // binding 1: globals (uniform, VERTEX | FRAGMENT)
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
                    // binding 2: instance_data (storage read, VERTEX)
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
                    // binding 3: baked lighting's lightmap regions (storage read, VERTEX)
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
                    // binding 4: compacted_indices_2 (storage read, VERTEX) — per-group
                    // surviving instance slots after frustum + Hi-Z occlusion culling
                    // (IndirectDispatchPass, then OcclusionCullPass).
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
                    // binding 5: coordinate_spaces (storage read, VERTEX) — current-frame
                    // per-space transforms (sublevels/portals), slot 0 = identity.
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // binding 6: coordinate_spaces_prev (storage read, VERTEX) — same
                    // indexing, previous frame, for correct per-space motion vectors.
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // binding 7: four joint indices + weights per vertex.
                    wgpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // binding 8: shared skinning palette as column-major mat4 rows.
                    wgpu::BindGroupLayoutEntry {
                        binding: 8,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // binding 9: the mesh instances' cut-away boxes (storage read,
                    // FRAGMENT): the vertex stage has no storage buffer left at
                    // baseline WebGPU's limit of 8.
                    wgpu::BindGroupLayoutEntry {
                        binding: 9,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        // ── Bind Group Layout 1: material + textures ──────────────────────────
        let bind_group_layout_1 = create_material_bgl(device, material_binding, role);
        let uv_grid_bind_group_layout = uv_grid_layout(device);
        let (uv_grid_texture, uv_grid_pixels, uv_grid_extent, uv_grid_bind_group) =
            create_uv_grid(device, &uv_grid_bind_group_layout, false);

        // ── Pipeline layout (shared by all pipeline variants) ─────────────────
        let shading = role == helio_mats::ProgramRole::Shading;
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("GBuffer PL"),
            bind_group_layouts: &[
                Some(&bind_group_layout_0),
                Some(&bind_group_layout_1),
                // The debug views' reference image: the feedback pass draws none.
                shading.then_some(&uv_grid_bind_group_layout),
            ],
            immediate_size: 0,
        });

        // Zeroed: one region with no lightmap.
        let no_lightmap_regions = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("No lightmap regions"),
            size: std::mem::size_of::<helio_bake_api::LightmapRegion>() as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let fallback_skeletal_storage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Empty skeletal storage"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            role,
            draw_slots: DrawSlots::default(),
            timing_query: None,
            material_binding,
            specular_aa: Default::default(),
            feedback_layout: Default::default(),
            pipelines: Default::default(),
            wireframe_supported: device
                .features()
                .contains(wgpu::Features::POLYGON_MODE_LINE),
            view: helio_core::ViewDescription::PRIMARY,
            occurrences: None,
            classic: None,
            template_registry: None,
            pipeline_layout,
            bind_group_layout_0,
            bind_group_layout_1,
            uv_grid_texture,
            uv_grid_pixels,
            uv_grid_extent,
            uv_grid_bind_group_layout,
            uv_grid_bind_group,
            uv_grid_uploaded: false,
            uv_grid_full: false,
            bind_group_0: None,
            bind_group_0_key: None,
            bind_group_1: None,
            groups_1: Default::default(),
            globals_buf,
            debug_mode: 0,
            no_lightmap_regions,
            lightmap_payload: false,
            impostor_switch: Default::default(),
            row_dissolve: false,
            fallback_skeletal_storage,
            stand_in: None,
        }
    }

    /// Optional GPU timestamps around rasterizing the GBuffer.
    pub fn enable_timing(&mut self, device: &wgpu::Device) -> bool {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return false;
        }
        self.timing_query = Some(device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("GBuffer timings"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        }));
        true
    }

    pub fn timing_query(&self) -> Option<&wgpu::QuerySet> {
        self.timing_query.as_ref()
    }
}

impl RenderPass for GBufferPass {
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
        self.set_debug_mode(drawing.debug_mode);
        for key in drawing.pipelines.in_use() {
            self.request_pipeline(device, key);
        }
    }

    fn prewarmed(&self, wait: bool) -> Result<bool, String> {
        self.pipelines.settled(wait)
    }

    fn name(&self) -> &'static str {
        match (self.role, self.occurrences.is_some()) {
            (helio_mats::ProgramRole::Shading, false) if self.classic.is_some() => {
                "GBufferClassicSources"
            }
            (helio_mats::ProgramRole::Feedback, false) if self.classic.is_some() => {
                "GBufferClassicSourcesFeedback"
            }
            (helio_mats::ProgramRole::Shading, true) => "GBufferPortalOccurrences",
            (helio_mats::ProgramRole::Shading, false) => "GBuffer",
            (helio_mats::ProgramRole::Feedback, true) => "GBufferPortalOccurrencesFeedback",
            (helio_mats::ProgramRole::Feedback, false) => "GBufferFeedback",
        }
    }

    /// The occurrence mode is a member while the frame publishes portal
    /// chains; the direct draw always.
    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        if let Some(sources) = self.classic.as_ref() {
            return sources.any_live();
        }
        let Some(occurrences) = self.occurrences.as_mut() else {
            return true;
        };
        if let Some(buffers) = scene.scene_buffers() {
            occurrences.live = helio_portal_api::portal_chain_set(buffers).is_some();
        }
        occurrences.live
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        if self.classic.is_some() {
            // The opener's G-buffer (and, for the feedback pass, the finished frame's depth),
            // loaded: the sources draw into what the batch drew.
            builder.read(helio_frame_api::gbuffer::GROUP);
            if self.role == helio_mats::ProgramRole::Feedback {
                builder.read(helio_frame_api::gbuffer::DEPTH);
            }
            return;
        }
        builder.read("object_batch");
        if self.role == helio_mats::ProgramRole::Feedback {
            // The complete frame: the pass draws after the G-buffer phase's
            // drawers, into no target of its own (it attaches the frame's
            // depth, read-only, and samples it).
            builder.read(helio_frame_api::gbuffer::GROUP);
            builder.read(helio_frame_api::gbuffer::DEPTH);
            if self.occurrences.is_some() {
                builder.read(helio_mesh_api::PORTAL_OCCURRENCES);
                builder.read(helio_portal_api::PORTAL_MASK);
            } else {
                builder.read("culled_batch");
            }
            return;
        }
        if self.occurrences.is_some() {
            // The opener's G-buffer, loaded (a second writer would allocate a
            // second set), the occurrences and the aperture mask.
            builder.read(helio_frame_api::gbuffer::GROUP);
            builder.read(helio_mesh_api::PORTAL_OCCURRENCES);
            builder.read(helio_portal_api::PORTAL_MASK);
            return;
        }
        builder.read("culled_batch");
        // The 4 bundled G-buffer targets consumed together downstream as one
        // `Tracked<GBufferViews>` (see `publish_group` below) — declared as a
        // single named group so the generic allocator combines them itself,
        // rather than as 4 independent `write_color_raw` calls. See
        // `docs/helio_3_0_spec.md` §5.
        builder.write_group(
            helio_frame_api::gbuffer::GROUP,
            helio_frame_api::gbuffer::GROUP_MEMBERS,
            ResourceSize::MatchSurface,
        );
        builder.with_group_extra_usage(
            helio_frame_api::gbuffer::GROUP,
            wgpu::TextureUsages::STORAGE_BINDING,
        );
        // The remaining 4 G-buffer targets are each read independently
        // downstream (no bundling) — plain single-view declarations.
        builder.write_color_raw(
            helio_frame_api::gbuffer::SURFACE,
            helio_frame_api::gbuffer::SURFACE_FORMAT.to_wgpu(),
            ResourceSize::MatchSurface,
        );
        builder.write_color_raw(
            helio_frame_api::gbuffer::SSS,
            helio_frame_api::gbuffer::SSS_FORMAT.to_wgpu(),
            ResourceSize::MatchSurface,
        );
        // `gbuffer_sss`, `gbuffer_extra` and `gbuffer_velocity` are also written
        // by storage texture when virtual geometry shades its pixels
        // (`helio-pass-vg-shade`). Not `gbuffer_surface`: Rg16Float is not a
        // storage format (the VG depth pass writes it as an attachment).
        builder.with_extra_usage(wgpu::TextureUsages::STORAGE_BINDING);
        builder.write_color_raw(
            helio_frame_api::gbuffer::EXTRA,
            helio_frame_api::gbuffer::EXTRA_FORMAT.to_wgpu(),
            ResourceSize::MatchSurface,
        );
        builder.with_extra_usage(wgpu::TextureUsages::STORAGE_BINDING);
        builder.write_color_raw(
            helio_frame_api::gbuffer::VELOCITY,
            // XY remain pixel motion. Z is the FP16 view-depth residual and W=2
            // marks a valid correction for precise ray-query receiver origins.
            wgpu::TextureFormat::Rgba16Float,
            ResourceSize::MatchSurface,
        );
        builder.with_extra_usage(wgpu::TextureUsages::STORAGE_BINDING);
    }

    fn publish<'a>(&self, _frame: &mut helio_core::ResourceRegistry<'a>) {}

    fn publish_group<'a>(
        &self,
        group_name: &'static str,
        views: &[&'a wgpu::TextureView],
        frame: &mut helio_core::ResourceRegistry<'a>,
    ) {
        // Turns the generically-resolved "gbuffer" write_group into the
        // stable bundled contract downstream passes (DeferredLight, SSAO,
        // SSR, VirtualGeometry, …) read as `frame.gbuffer`. Order matches
        // the `write_group` call in `declare_resources` above.
        if group_name == helio_frame_api::gbuffer::GROUP {
            if let [albedo, normal, orm, emissive] = *views {
                frame.write(
                    helio_core::ResourceKey::new(helio_frame_api::gbuffer::GROUP),
                    helio_core::ViewGroup::<4> {
                        views: [albedo, normal, orm, emissive],
                    },
                    "GBufferPass",
                );
            }
        }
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
            // No target: the frame's depth, read-only (the pass samples it as
            // its guard), is the one attachment a pass needs.
            return Some(wgpu::RenderPassDescriptor {
                label: Some(if self.classic.is_some() {
                    "GBuffer Classic Sources Feedback"
                } else if self.occurrences.is_some() {
                    "GBuffer Portal Occurrences Feedback"
                } else {
                    "GBuffer Feedback"
                }),
                color_attachments: &[],
                depth_stencil_attachment: Some(helio_mats::feedback::depth_attachment(depth)),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        let gbuffer = resources.read::<helio_core::ViewGroup<'_, 4>>(
            helio_core::ResourceKey::new(helio_frame_api::gbuffer::GROUP),
            "GBuffer",
        )?;
        let surface = resources.read(
            helio_core::ResourceKey::new(helio_frame_api::gbuffer::SURFACE),
            "GBuffer",
        )?;
        let sss_target = resources.read(
            helio_core::ResourceKey::new(helio_frame_api::gbuffer::SSS),
            "GBuffer",
        )?;
        let extra_target = resources.read(
            helio_core::ResourceKey::new(helio_frame_api::gbuffer::EXTRA),
            "GBuffer",
        )?;
        let velocity_target = resources.read(
            helio_core::ResourceKey::new(helio_frame_api::gbuffer::VELOCITY),
            "GBuffer",
        )?;
        // The occurrences draw into the G-buffer the phase's opener cleared
        // (and its depth, cleared behind the openings by the portals' mask).
        let loads = self.occurrences.is_some() || self.classic.is_some();
        let open = |clear: wgpu::Color| {
            if loads {
                wgpu::LoadOp::Load
            } else {
                wgpu::LoadOp::Clear(clear)
            }
        };
        let color_attachments: &'a [Option<wgpu::RenderPassColorAttachment<'a>>] = storage
            .retain_boxed_slice(Box::new([
                Some(wgpu::RenderPassColorAttachment {
                    view: gbuffer.views[0],
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: open(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: gbuffer.views[1],
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: open(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: gbuffer.views[2],
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: open(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: gbuffer.views[3],
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: open(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: surface,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: open(helio_frame_api::gbuffer::SURFACE_CLEAR),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: sss_target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: open(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: extra_target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: open(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: velocity_target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: open(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ]));
        Some(wgpu::RenderPassDescriptor {
            label: Some(if self.classic.is_some() {
                "GBuffer Classic Sources"
            } else if loads {
                "GBuffer Portal Occurrences"
            } else {
                "GBuffer"
            }),
            color_attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations {
                    load: if loads {
                        wgpu::LoadOp::Load
                    } else {
                        wgpu::LoadOp::Clear(helio_core::depth::CLEAR)
                    },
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

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        // The reference image exists only while its debug view is selected
        // (the feedback pass draws no debug view).
        let uv_view =
            self.debug_mode == UV_DEBUG_MODE && self.role == helio_mats::ProgramRole::Shading;
        if uv_view != self.uv_grid_full {
            (
                self.uv_grid_texture,
                self.uv_grid_pixels,
                self.uv_grid_extent,
                self.uv_grid_bind_group,
            ) = create_uv_grid(ctx.device, &self.uv_grid_bind_group_layout, uv_view);
            self.uv_grid_full = uv_view;
            self.uv_grid_uploaded = false;
        }
        if !self.uv_grid_uploaded {
            let (width, height) = self.uv_grid_extent;
            ctx.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.uv_grid_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &self.uv_grid_pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            self.uv_grid_uploaded = true;
            self.uv_grid_pixels = Vec::new();
        }
        // Read per-scene values from the frame registry so the GBuffer globals match
        // what the renderer configured (ambient light).
        let (ambient_color, ambient_intensity) = if let Some(ref environment) = ctx
            .registry
            .get::<helio_core::RenderEnvironment>(helio_core::resource_keys::render_environment())
            .as_ref()
        {
            (
                [
                    environment.ambient_color[0],
                    environment.ambient_color[1],
                    environment.ambient_color[2],
                    1.0,
                ],
                environment.ambient_intensity,
            )
        } else {
            // Fallback for headless / test usage without a full renderer.
            ([0.1, 0.1, 0.15, 1.0], 0.1)
        };

        // Upload per-frame globals (O(1) — fixed-size struct).
        let globals = GBufferGlobals {
            frame: ctx.frame_num as u32,
            delta_time: ctx.delta_time,
            light_count: ctx
                .scene_buffers
                .get(helio_light_api::SCENE_LIGHTS.key())
                .map_or(0, |lights| lights.row_capacity()),
            ambient_intensity,
            ambient_color,
            debug_mode: self.debug_mode,
            screen_width: ctx.width as f32,
            screen_height: ctx.height as f32,
            time: ctx.time,
        };
        ctx.write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&globals));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        // The classic-source mode draws each live source's lists in turn, with the batch's
        // program and pipelines; every other mode draws the batch once.
        let lists: Vec<helio_mesh_api::ClassicSourceBuffers> = self
            .classic
            .as_ref()
            .map(|sources| {
                sources
                    .sources()
                    .iter()
                    .filter_map(|source| source.buffers())
                    .collect()
            })
            .unwrap_or_default();
        if self.classic.is_some() && lists.is_empty() {
            return Ok(());
        }
        let rounds = if self.classic.is_some() {
            lists.len()
        } else {
            1
        };
        for round in 0..rounds {
            let source = self.classic.is_some().then(|| &lists[round]);
            let batch =
                ctx.registry
                    .get::<crate::ObjectBatchFrameData<'_>>(helio_core::ResourceKey::new(
                        "object_batch",
                    ));
            if source.is_none() && batch.is_none() {
                return Ok(());
            }
            // What to draw: the culled instances, or their occurrences through
            // the portal chains (with the chains' group).
            let (instances_buffer, compacted_indices, indirect, segments, occurrence_group) =
                if let Some(list) = source {
                    let segments = helio_mesh_api::DrawSegments {
                        indirect: &list.indirect,
                        counts: None,
                        segments: &list.segments,
                        table: &list.indirect,
                    };
                    (
                        &list.instances,
                        &list.visible,
                        &list.indirect,
                        segments,
                        None,
                    )
                } else if let Some(occurrences) = self.occurrences.as_mut() {
                    let Some(found) = ctx
                        .registry
                        .get::<helio_mesh_api::PortalOccurrenceFrameData<'_>>(
                            helio_core::ResourceKey::new(helio_mesh_api::PORTAL_OCCURRENCES),
                        )
                    else {
                        return Ok(());
                    };
                    let (Some(chains), Some(stages), Some(mask)) = (
                        ctx.registry.buffer_binding(helio_portal_api::PORTAL_CHAINS),
                        ctx.registry.buffer_binding(helio_portal_api::PORTAL_STAGES),
                        ctx.registry.texture_view(helio_core::ResourceKey::new(
                            helio_portal_api::PORTAL_MASK,
                        )),
                    ) else {
                        return Ok(());
                    };
                    let group = occurrences
                        .group
                        .get_or_create(
                            &ctx.device,
                            &wgpu::BindGroupDescriptor {
                                label: Some("GBuffer Occurrences BG 3"),
                                layout: &occurrences.layout,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: found.chains.as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: chains.as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 2,
                                        resource: stages.as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 3,
                                        resource: wgpu::BindingResource::TextureView(mask),
                                    },
                                ],
                            },
                        )
                        .clone();
                    (
                        batch.expect("the batch").instances,
                        found.instances,
                        found.indirect,
                        found.segments,
                        Some(group),
                    )
                } else {
                    let Some(culled) = ctx.registry.get::<crate::CulledBatchFrameData<'_>>(
                        helio_core::ResourceKey::new("culled_batch"),
                    ) else {
                        return Ok(());
                    };
                    (
                        batch.expect("the batch").instances,
                        culled.compacted_indices,
                        culled.indirect,
                        culled.segments,
                        None,
                    )
                };
            let (max_draws, draw_count) = batch.map_or((0, None), |batch| batch.all_draws());
            if max_draws == 0 && source.is_none() {
                return Ok(());
            }
            if source.is_some() && segments.is_empty() {
                continue;
            }
            // The materials' texture table, or the stand-in without them.
            let stand_in = self
                .stand_in
                .get_or_insert_with(|| helio_mats::MaterialStandIn::new(&ctx.device, ctx.queue));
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
            let Some(indices_handle) = ctx.scene_buffers.get(helio_mesh_api::MESH_INDICES.key())
            else {
                return Ok(());
            };
            let vertices = &vertices_handle.buffer;
            let indices = &indices_handle.buffer;

            // Rebuild bind group 0 when camera or instances buffers change (GrowableBuffer realloc).
            let coord_spaces = ctx
                .registry
                .get::<helio_core::CoordinateSpacesFrameData<'_>>(
                    helio_core::resource_keys::coordinate_spaces(),
                );
            let coordinate_spaces_buf = coord_spaces
                .map(|c| c.coordinate_spaces)
                .unwrap_or(ctx.camera);
            let coordinate_spaces_prev_buf = coord_spaces
                .map(|c| c.coordinate_spaces_prev)
                .unwrap_or(ctx.camera);
            let skin_handle = ctx.scene_buffers.get(helio_mesh_api::SKIN_CACHE.key());
            let palette_handle = ctx.scene_buffers.get(helio_mesh_api::SKIN_CACHE_ROWS.key());
            let skin_buf = skin_handle
                .map(|handle| &handle.buffer)
                .unwrap_or(&self.fallback_skeletal_storage);
            let palette_buf = palette_handle
                .map(|handle| &handle.buffer)
                .unwrap_or(&self.fallback_skeletal_storage);
            // The mesh instances' cut-away boxes; zeroes (nothing cut)
            // while no mesh has published one.
            let cut_away_buf = ctx
                .scene_buffers
                .get(helio_mesh_api::MESH_CUT_AWAY.key())
                .map(|handle| &handle.buffer)
                .unwrap_or(&self.fallback_skeletal_storage);
            // Baked lighting's lightmap regions, while a bake publishes them.
            let lightmap_regions = ctx
                .registry
                .buffer_binding(helio_bake_api::LIGHTMAP_REGIONS)
                .unwrap_or(&self.no_lightmap_regions);
            let key = [
                ctx.camera.clone(),
                instances_buffer.clone(),
                lightmap_regions.clone(),
                compacted_indices.clone(),
                coordinate_spaces_buf.clone(),
                coordinate_spaces_prev_buf.clone(),
                skin_buf.clone(),
                palette_buf.clone(),
                cut_away_buf.clone(),
            ];
            if self.bind_group_0_key.as_ref() != Some(&key) {
                log::debug!("GBuffer: rebuilding bind group 0 (buffers changed)");
                self.bind_group_0 =
                    Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("GBuffer BG 0"),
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
                                resource: instances_buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: lightmap_regions.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: compacted_indices.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: coordinate_spaces_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: coordinate_spaces_prev_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: skin_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 8,
                                resource: palette_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 9,
                                resource: cut_away_buf.as_entire_binding(),
                            },
                        ],
                    }));
                self.bind_group_0_key = Some(key);
            }

            // Material rows are SceneDB component data.  The pass resolves the
            // component column by key; it must not consume a renderer-owned
            // material table hidden inside ResourceRegistry.
            let materials_handle = ctx.scene_buffers.get(helio_mats::MATERIALS.key());
            let materials_buf = materials_handle
                .map(|handle| &handle.buffer)
                .unwrap_or(stand_in.rows());
            let materials_epoch = materials_handle.map(|handle| handle.epoch).unwrap_or(0);

            // Rebuild bind group 1 when material textures version changes (or the
            // frame depth the feedback pass samples is another view).
            let feedback = self.role == helio_mats::ProgramRole::Feedback;
            let bound = (
                material_textures.version,
                materials_epoch,
                feedback.then(|| ctx.depth.clone()),
            );
            let cached = self.groups_1.get((bound.0, bound.1), &bound.2);
            if let Some(group) = cached {
                self.bind_group_1 = Some(group);
            } else {
                log::debug!("GBuffer: rebuilding bind group 1 (material textures version changed)");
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
                    label: Some("GBuffer BG 1"),
                    layout: &self.bind_group_layout_1,
                    entries: &entries,
                });
                self.groups_1
                    .insert((bound.0, bound.1), bound.2, group.clone());
                self.bind_group_1 = Some(group);
            }

            // The slot indexes `compacted_indices`.
            let slots = self
                .draw_slots
                .buffer(&ctx.device, DrawSlots::len_of(compacted_indices.size(), 4))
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
            } else {
                pass.set_bind_group(2, &self.uv_grid_bind_group, &[]);
            }
            if let Some(group) = occurrence_group.as_ref() {
                pass.set_bind_group(3, group, &[]);
            }
            pass.set_vertex_buffer(0, vertices.slice(..));
            pass.set_vertex_buffer(1, slots.slice(..));
            pass.set_vertex_buffer(2, numbers.slice(..));
            pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);

            // One draw per material segment, at its fixed offset with this
            // frame's GPU count (see `DrawSegments`).
            if segments.is_empty() {
                // No material key read back yet (the first frames): draw every
                // group with the default PBR pipeline.
                let key = RadiantShaderKey {
                    template_id: 0,
                    graph_hash: 0,
                    feature_flags: 0,
                };
                if let Some(pipeline) = self.drawable_pipeline(&ctx.device, key) {
                    pass.set_pipeline(pipeline);
                    multi_draw_indexed_indirect(&mut pass, indirect, 0, max_draws, draw_count);
                    if feedback {
                        helio_mats::feedback::note_drawn_at(
                            ctx.registry,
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
                    // A variant still compiling draws with the default material's
                    // pipeline, and with nothing before that one is ready.
                    if let Some(pipeline) = self.drawable_pipeline(&ctx.device, key) {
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
        }
        Ok(())
    }

    fn set_debug_mode(&mut self, mode: u32) {
        // Wireframe changes the pipeline's polygon mode, so cached pipelines
        // must be rebuilt when entering or leaving it.
        if (mode == WIREFRAME_DEBUG_MODE) != (self.debug_mode == WIREFRAME_DEBUG_MODE) {
            self.pipelines.clear();
        }
        self.debug_mode = mode;
    }

    /// The UV grid and raw texture views are albedo.
    fn debug_view_unlit(&self, debug_mode: u32) -> bool {
        matches!(debug_mode, 1 | 2)
    }

    fn debug_views(&self) -> &'static [DebugViewDescriptor] {
        static WIREFRAME_VIEW: DebugViewDescriptor = DebugViewDescriptor {
            name: "Wireframe",
            debug_mode: WIREFRAME_DEBUG_MODE,
            description: "Rasterise geometry as unculled triangle edges",
        };
        static VIEWS_WITH_WIREFRAME: &[DebugViewDescriptor] = &[
            DebugViewDescriptor {
                name: "UV Visualisation",
                debug_mode: 1,
                description: "Sample the shared UV reference grid with UV0",
            },
            DebugViewDescriptor {
                name: "Raw Texture",
                debug_mode: 2,
                description: "Raw texture sample without material multiply",
            },
            DebugViewDescriptor {
                name: "Geometry Normals",
                debug_mode: 3,
                description: "Geometry normals only (skip normal mapping)",
            },
            WIREFRAME_VIEW,
        ];
        if self.wireframe_supported {
            return VIEWS_WITH_WIREFRAME;
        }
        static VIEWS: &[DebugViewDescriptor] = &[
            DebugViewDescriptor {
                name: "UV Visualisation",
                debug_mode: 1,
                description: "Sample the shared UV reference grid with UV0",
            },
            DebugViewDescriptor {
                name: "Raw Texture",
                debug_mode: 2,
                description: "Raw texture sample without material multiply",
            },
            DebugViewDescriptor {
                name: "Geometry Normals",
                debug_mode: 3,
                description: "Geometry normals only (skip normal mapping)",
            },
        ];
        VIEWS
    }

    fn reads(&self) -> &'static [&'static str] {
        &[
            helio_mats::MATERIAL_TEXTURES,
            helio_core::resource_keys::RENDER_ENVIRONMENT,
            "object_batch",
            "culled_batch",
        ]
    }
}

impl GBufferPass {
    /// Write baked lighting's lightmap UV into the G-buffer's surface payload
    /// (the graph requested `helio_bake_api::LIGHTMAP_UV`).
    pub fn with_lightmap_payload(mut self, on: bool) -> Self {
        self.lightmap_payload = on;
        self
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
        let wireframe = self.wireframe_supported
            && self.debug_mode == WIREFRAME_DEBUG_MODE
            && self.role == helio_mats::ProgramRole::Shading;
        let lightmap_payload = self.lightmap_payload;
        let graph_wgsl = if key.graph_hash != 0 {
            helio_mats::graph_source(key.graph_hash).unwrap_or_default()
        } else {
            String::new()
        };
        // The renderer only ever hands us a shared registry when a caller
        // actually registers custom (from `FIRST_CUSTOM_MATERIAL_CLASS` up)
        // templates. Rather than hard-require it for every draw (panicking on
        // the overwhelming majority of scenes that only ever use the built-in
        // classes, 0 = default_pbr .. 4 = skin), fall back to a local registry
        // that has those same built-ins, mirroring TransparentPass's
        // `local_class0` fallback for the identical situation.
        let template = match self.template_registry.as_ref() {
            Some(shared) => {
                let registry = shared.read().unwrap();
                match registry.get(key.template_id) {
                    Some(template) => template.clone(),
                    None => {
                        log::warn!(
                            "Radiant: template class {} not found, falling back to class 0",
                            key.template_id,
                        );
                        registry
                            .get(0)
                            .expect("Default PBR template (class 0) missing")
                            .clone()
                    }
                }
            }
            None => {
                if key.template_id != 0 {
                    log::warn!(
                        "Radiant: no shared template registry synced yet; class {} unavailable, using class 0",
                        key.template_id,
                    );
                }
                helio_mats::radiant::RadiantTemplateRegistry::new()
                    .get(0)
                    .expect("Default PBR template (class 0) missing")
                    .clone()
            }
        };
        let role = self.role;
        let feedback = role == helio_mats::ProgramRole::Feedback;
        let (layout, vertex_entry, fragment_entry) = match (self.occurrences.as_ref(), feedback) {
            (Some(occurrences), false) => (
                occurrences.pipeline_layout.clone(),
                "vs_occurrence",
                "fs_occurrence",
            ),
            (Some(occurrences), true) => (
                occurrences.pipeline_layout.clone(),
                "vs_occurrence",
                "fs_occurrence_feedback",
            ),
            (None, false) => (self.pipeline_layout.clone(), "vs_main", "fs_main"),
            (None, true) => (self.pipeline_layout.clone(), "vs_main", "fs_feedback"),
        };
        let material_binding = self.material_binding;
        let specular_aa = self.specular_aa.constants();
        let feedback_layout = self.feedback_layout;
        let clipped = self.view.clipped;
        let switch_pixels = self.impostor_switch.pixels;
        let dissolve_band = self.impostor_switch.dissolve_band;
        let row_dissolve = if self.row_dissolve { 1.0 } else { 0.0 };
        let front_face = helio_mesh_api::front_face(self.view.front_face(), key.feature_flags);
        let double_sided = key.feature_flags & helio_mats::FLAG_DOUBLE_SIDED != 0;
        let hashed_alpha = key.feature_flags & helio_mesh_api::RASTER_FLAG_HASHED_ALPHA != 0;
        // Only the segments of cut-away instances test their box: every other
        // pipeline keeps early depth.
        let cut_away = key.feature_flags & helio_mesh_api::RASTER_FLAG_CUT_AWAY != 0;
        let label = format!(
            "{} template {} graph {:x} flags {:x}",
            match (self.occurrences.is_some(), feedback) {
                (true, false) => "GBuffer portal occurrences",
                (true, true) => "GBuffer portal occurrences feedback",
                (false, false) => "GBuffer",
                (false, true) => "GBuffer feedback",
            },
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
                    ("MESH_DISSOLVE_BAND", f64::from(dissolve_band)),
                    ("MESH_ROW_DISSOLVE", row_dissolve),
                    ("MESH_HASHED_ALPHA", if hashed_alpha { 1.0 } else { 0.0 }),
                    (
                        helio_mesh_api::CUT_AWAY_CONSTANT,
                        if cut_away { 1.0 } else { 0.0 },
                    ),
                ];
                if feedback {
                    // The pass's pixels are larger than the frame's.
                    fragment_constants.extend(helio_mats::feedback::fragment_constants_for(
                        feedback_layout,
                    ));
                }
                let color_targets = helio_frame_api::gbuffer::color_targets();
                let source = helio_mats::radiant::compose_program(
                    &template,
                    GBUFFER_PROGRAM,
                    &graph_wgsl,
                    &GBUFFER_PROGRAM_SNIPPETS,
                    material_binding,
                    role,
                );
                let module = helio_core::shader::module(device, "GBuffer Shader", &source);
                helio_core::shader::create_render_pipeline_deferred(
                    device,
                    wgpu::RenderPipelineDescriptor {
                        label: Some("GBuffer Pipeline"),
                        layout: Some(&layout),
                        vertex: wgpu::VertexState {
                            module: &module,
                            entry_point: Some(vertex_entry),
                            compilation_options: wgpu::PipelineCompilationOptions {
                                constants: &[
                                    ("LIGHTMAP_PAYLOAD", if lightmap_payload { 1.0 } else { 0.0 }),
                                    ("MESH_SWITCH_PIXELS", f64::from(switch_pixels)),
                                    ("MESH_DISSOLVE_BAND", f64::from(dissolve_band)),
                                    ("MESH_ROW_DISSOLVE", row_dissolve),
                                ],
                                ..Default::default()
                            },
                            // The shared mesh pool's whole vertex.
                            buffers: &[
                                Some(wgpu::VertexBufferLayout {
                                    array_stride: helio_mesh_api::PackedVertex::STRIDE,
                                    step_mode: wgpu::VertexStepMode::Vertex,
                                    attributes: &helio_mesh_api::PackedVertex::ATTRIBUTES,
                                }),
                                Some(crate::DRAW_SLOT_LAYOUT),
                                Some(crate::DRAW_VERTEX_LAYOUT),
                            ],
                        },
                        fragment: Some(wgpu::FragmentState {
                            module: &module,
                            entry_point: Some(fragment_entry),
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
                            cull_mode: if wireframe || double_sided {
                                None
                            } else {
                                Some(wgpu::Face::Back)
                            },
                            polygon_mode: if wireframe {
                                wgpu::PolygonMode::Line
                            } else {
                                wgpu::PolygonMode::Fill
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

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Build the BGL for group 1 (bindless materials + textures).
// TODO: Generalize material BGL creation to avoid cross-pass deps.
// Both GBufferPass and TransparentPass need the same material bind group layout.
// This should be moved to a shared crate (helio-core or a shared pass crate) so neither
// pass depends on the other for basic infrastructure.
/// The debug mode that samples the UV reference image.
const UV_DEBUG_MODE: u32 = 1;

/// The UV reference image (`full`) or a white texel, its pixels (uploaded by
/// `prepare`), size and bind group.
fn create_uv_grid(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    full: bool,
) -> (wgpu::Texture, Vec<u8>, (u32, u32), wgpu::BindGroup) {
    const UV_GRID_BYTES: &[u8] = include_bytes!("../assets/UV_Grid_Sm.jpg");
    let (pixels, (width, height)) = if full {
        let decoded = image::load_from_memory(UV_GRID_BYTES)
            .expect("embedded UV reference image is valid")
            .to_rgba8();
        let extent = decoded.dimensions();
        (decoded.into_raw(), extent)
    } else {
        (vec![255; 4], (1, 1))
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("GBuffer UV reference image"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("GBuffer UV reference sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("GBuffer UV reference bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    });
    (texture, pixels, (width, height), bind_group)
}

fn uv_grid_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("GBuffer UV reference layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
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
        ],
    })
}

/// The material group of a mesh drawing pass of `role`: the table, and for the
/// feedback pass the demand buffer and the guard's inputs (a shading pass
/// records nothing and binds none of them).
pub fn create_material_bgl(
    device: &wgpu::Device,
    material_binding: helio_mats::MaterialBindingConfig,
    role: helio_mats::ProgramRole,
) -> wgpu::BindGroupLayout {
    let mut entries = vec![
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
    ];
    material_binding.append_layout_entries(&mut entries, 2, wgpu::ShaderStages::FRAGMENT);
    if role == helio_mats::ProgramRole::Feedback {
        material_binding.append_feedback_layout_entries(
            &mut entries,
            2,
            wgpu::ShaderStages::FRAGMENT,
        );
    }

    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("GBuffer BGL 1"),
        entries: &entries,
    })
}
