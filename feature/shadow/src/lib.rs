//! Packed, budgeted shadow atlases with persistent static and dynamic caches.
//! CPU scheduling scans a fixed resident pool. GPU dirty bits gate cached draws.
//! Which faces to visit comes from the dirty bits themselves, read back
//! without waiting (`DIRTY_LINGER_FRAMES`) beside what the CPU knows (a face
//! never drawn, a light or a static caster that changed): a face nothing has
//! dirtied costs no commands, and a frame with none opens no pass. The visited
//! faces' pages are cleared in one draw per layer (`depth_clear.wgsl`), their
//! casters drawn into the tile (a viewport, the face's constants and one
//! multi-draw each), and their matrices published and dirty state cleared in
//! one dispatch (`retire.wgsl`), only after the matching depth commands.
//! A static layer's casters are culled to its face first (`caster_cull`),
//! which also picks those the face draws from a proxy instead
//! (`helio_mesh_api::ShadowProxies`: a mesh's impostor), drawn after them.
//! Pending dirty bits survive deferral.
//! A static layer whose casters hold more triangles than the frame's budget is
//! redrawn over several frames into a back tile, while the published one stays
//! in use (`spread`).
//! A change of the material table's textures (streaming moving a mip in or
//! out) is not such a change: a cached face is still a valid shadow, drawn
//! with the cut-out levels resident then, and is redrawn once the table has
//! settled (`material_refresh`), not on every change.

mod caster_cull;
pub mod feature;
mod material_refresh;
mod spread;
pub use feature::ShadowDrawers;

use helio_core::graph::ResourceBuilder;
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

mod transmittance;
pub use transmittance::{TRANSMITTANCE_FORMAT, TRANSMITTANCE_KEY};

// ── Constants ─────────────────────────────────────────────────────────────────

/// Maximum logical faces in the bounded residency pool.
const MAX_SHADOW_FACES: usize = helio_light_api::MAX_SHADOW_FACES;

/// Byte stride between consecutive face-index entries in `face_idx_buf`.
///
/// Must satisfy `device.limits().min_uniform_buffer_offset_alignment`, which is
/// guaranteed to be ≤ 256 on every wgpu backend (Metal, Vulkan, DX12, WebGPU).
const FACE_BUF_STRIDE: u64 = 256;
/// Faces serviced each frame outside the shadow update budget: those whose
/// cached static layer is current, so only the GPU's dirty flags decide
/// whether they draw anything.
const MAX_UNMETERED_FACES_PER_FRAME: usize = 192;
/// Frames a face stays in the serviced set after the GPU's dirty bits last
/// showed it pending. Which faces are dirty is decided on the GPU
/// (`ShadowDirty`) and reaches the CPU through a readback that trails by about
/// two frames (the copy, then the map), so a face is first visited that late.
/// A dirty bit stays set until its face is serviced, so nothing is lost by
/// the delay; a face that keeps being dirtied (a moving caster, a sun cascade
/// following the camera) stays in the set and is drawn the frame the GPU
/// dirties it. Twice the readback's latency, so one missed sample does not
/// drop a face that is still moving.
const DIRTY_LINGER_FRAMES: u8 = 4;

/// Regions of the face-index buffer, each `MAX_SHADOW_FACES` slots. The slot's
/// second word is the `ShadowDirty` bit its layer draws only when set (see
/// `FACE_REGION_GATES`); `0` draws unconditionally.
const FACE_REGIONS: usize = 3;
/// Pages per face (an 8x8 grid): the instances of the depth-clear draw.
const PAGES_PER_FACE: u32 = 64;
/// Threads of one workgroup of the retire dispatch (`retire.wgsl`).
const RETIRE_WORKGROUP: u32 = 64;
/// Region 0: ungated (the face's cached static layer is being rebuilt).
/// Region 1: gated on the dynamic bit. Region 2: gated on the static bit.
const FACE_REGION_GATES: [u32; FACE_REGIONS] = [0, 1, 2];

/// Dynamic offset into the face-index buffer for one layer of `face`. A face
/// whose static layer is being rebuilt draws both layers unconditionally;
/// otherwise each layer draws only if `ShadowDirty` marked that layer, so a
/// moving movable caster redraws the dynamic layer and leaves the cached
/// static layer (and glass, which follows it) alone.
fn face_idx_offset(face: usize, static_dirty: bool, static_layer: bool) -> u32 {
    let region = if static_dirty {
        0
    } else if static_layer {
        2
    } else {
        1
    };
    ((region * MAX_SHADOW_FACES + face) as u64 * FACE_BUF_STRIDE) as u32
}

/// Regions of `ShadowDirty`'s per-face draw counts (`face_geom_count_buf`),
/// each `MAX_SHADOW_FACES` `u32`s.
const MOVABLE_COUNTS: usize = 0;
const STATIC_COUNTS: usize = 1;
const TRANSMISSIVE_COUNTS: usize = 2;

/// How a serviced face is drawn, as `retire.wgsl` reads it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Service {
    /// Its layers are drawn in place, from the matrix the light has now.
    InPlace,
    /// Its static layer is redrawn over frames (`spread`): only the dynamic
    /// layer is drawn, against the published matrix.
    Held,
    /// A spread redraw reaches the atlas: the dynamic layer is redrawn against
    /// the matrix it was built with, which is published.
    Swapped,
}

/// Byte offset of `face`'s count in a region of `face_geom_count_buf`.
fn face_count_offset(region: usize, face: usize) -> u64 {
    (region * MAX_SHADOW_FACES + face) as u64 * 4
}

/// Bytes of one job of the depth-clear draw: face, gate, tile origin, tile size.
const CLEAR_JOB_BYTES: u64 = 16;
/// Jobs of the clear draw: both layers of every face, after a header entry.
const CLEAR_JOB_CAPACITY: u64 = 1 + 2 * MAX_SHADOW_FACES as u64;
/// Words of the retire list: the count, the region size, then every face.
const RETIRE_WORD_CAPACITY: u64 = 2 + MAX_SHADOW_FACES as u64;

/// A copy of `face_dirty_buf` on its way to the CPU: the buffer, whether its
/// map finished, and whether the map was started (it is, the frame after the
/// copy was submitted).
struct DirtyReadback {
    /// The frame whose pending bits it copies.
    frame: u64,
    buffer: helio_core::gpu_cache::PooledBuffer,
    ready: Arc<AtomicBool>,
    mapping: bool,
}

/// The lists a frame builds, owned by the pass so they are allocated once.
#[derive(Default)]
struct Scratch {
    /// (face, rebuilds the static layer, spread, urgency), then ranked.
    candidates: Vec<(usize, bool, bool, f32)>,
    /// The faces serviced this frame, whether each redraws all it is drawn
    /// with, and how.
    selected: Vec<(usize, bool, Service)>,
    /// The depth-clear draw's jobs, as written to `clear_jobs`.
    clear: Vec<[u32; 4]>,
    /// The retire dispatch's words, as written to `retire_jobs`.
    retire: Vec<u32>,
    /// The serviced faces by how much a culled caster list saves them:
    /// (face, gate bit, rank).
    cull: Vec<(usize, u32, u64)>,
    /// The faces drawing proxies and their tiles (origin, size).
    proxies: Vec<(helio_mesh_api::ShadowProxyFace, [u32; 3])>,
    /// The faces the caster sources list this frame.
    source_jobs: Vec<helio_mesh_api::ShadowSourceJob>,
}

// ── Pass struct ───────────────────────────────────────────────────────────────

/// The caster program's geometry (`shadow.wgsl`) with the lights' shadow
/// views (`//!use shadow_atlas`: `LightMatrix`) resolved, ahead of the depth
/// materials (`DepthMaterialBindings::shader_source`).
pub fn caster_geometry() -> String {
    helio_core::shader::resolve_with(
        include_str!("../shaders/shadow.wgsl"),
        &[
            helio_light_api::SHADOW_ATLAS_SNIPPET,
            helio_mesh_api::DRAW_ROWS_SNIPPET,
            helio_mesh_api::SKINNING_SNIPPET,
            helio_frame_api::rays::stream::SNIPPET,
        ],
    )
    .into_owned()
}

pub struct ShadowPass {
    depth_materials: helio_pass_gbuffer::depth_material::DepthMaterialBindings,
    /// Shadow geometry pipeline (depth-only, both faces, no raster bias).
    pipeline: helio_core::shader::DeferredRender,
    face_static_gen: Vec<u64>,
    /// Which faces' static layers are behind the material table's textures.
    material_refresh: material_refresh::MaterialRefresh,
    face_light_gen: Vec<u64>,
    face_last_update: Vec<u64>,
    face_strength: Vec<f32>,
    /// The strength last written to the GPU for each face, and the caster
    /// generation it was written under: a fade is the only reason to write
    /// it again, but a residency change rewrites it behind our back.
    face_strength_written: Vec<(f32, u64)>,
    face_ownership: Vec<(u32, helio_light_api::ShadowTile)>,
    schedule_frame: u64,
    last_work: (u32, u32),
    /// Faces serviced last frame: (metered by the budget, unmetered GPU-gated).
    last_visits: (usize, usize),

    /// Depth-clear pipeline: one draw per layer clears the pages of every
    /// serviced face to z = 1.0 (`DepthCompare::Always`) before geometry.
    depth_clear_pipeline: helio_core::shader::DeferredRender,
    /// The clear draw's jobs (`depth_clear.wgsl`), rewritten each frame, and
    /// the group that binds them with the dirty state it gates on.
    clear_jobs: wgpu::Buffer,
    clear_group: wgpu::BindGroup,
    /// Retires the serviced faces in one dispatch (`retire.wgsl`): the faces,
    /// rewritten each frame, and the group over them and the matrix buffers
    /// (rebuilt when either grows).
    retire_pipeline: helio_core::shader::DeferredCompute,
    retire_layout: wgpu::BindGroupLayout,
    retire_jobs: wgpu::Buffer,
    retire_group: Option<wgpu::BindGroup>,
    retire_group_key: Option<[wgpu::Buffer; 2]>,
    /// The GPU's pending-dirty bits, read back without waiting: the faces that
    /// may need servicing are the ones this shows (`recently_dirty`).
    readbacks: helio_core::gpu_cache::ReadbackPool,
    dirty_readback: Option<DirtyReadback>,
    /// Frames each face stays in the serviced set (`DIRTY_LINGER_FRAMES`).
    recently_dirty: Vec<u8>,
    /// Each face's pending dirty bits as the last readback showed them (the
    /// bits `ShadowDirty` set and no service has cleared yet): whether any
    /// serviced face has static work, which decides if the static layer's pass
    /// opens at all.
    pending_bits: Vec<u32>,
    /// The frame `pending_bits` shows.
    pending_frame: u64,
    /// Static redraws spread over frames; needs a GPU draw count.
    spread: Option<spread::Spread>,
    /// Each face's caster triangles as its last cull measured them.
    triangles: Vec<u64>,
    /// The frame each face last took a spread redraw: pending bits read back
    /// from before it are the ones that redraw answered.
    face_swapped: Vec<u64>,
    /// The frame's lists, kept between frames so a frame allocates nothing.
    scratch: Scratch,
    /// Edge of both atlases in texels.
    atlas_size: u32,

    #[allow(dead_code)]
    bgl_0: wgpu::BindGroupLayout,

    /// Per-face face-index values, written once at construction and never touched again.
    face_idx_buf: wgpu::Buffer,

    // ── Dynamic shadow atlas (Movable objects only) ───────────────────────────
    face_views: Box<[wgpu::TextureView]>,
    bg_0: Option<wgpu::BindGroup>,
    bg_0_key: Option<[wgpu::Buffer; 6]>,
    /// `bg_0` over the published matrices, and over a spread redraw's frozen
    /// ones.
    bg_published: Option<wgpu::BindGroup>,
    bg_spread: Option<wgpu::BindGroup>,

    // ── Static shadow atlas (Static/Stationary objects only) ─────────────────
    static_face_views: Box<[wgpu::TextureView]>,
    /// Whole-array view of the static atlas, for the transmittance depth test.
    static_array_view: Option<wgpu::TextureView>,
    dynamic_array_view: wgpu::TextureView,
    /// Coloured transmittance of translucent static casters.
    transmittance: transmittance::Transmittance,
    /// Translucent casters were drawn: the layer is published only then, so
    /// receivers skip RGB visibility entirely in scenes without glass.
    has_glass: bool,

    pub compare_sampler: wgpu::Sampler,

    // ── GPU dirty buffers (shared with ShadowDirtyPass) ───────────────────────
    /// `array<u32, 256>` — 0 = clean, 1 = dirty (written by ShadowDirtyPass).
    /// Used as indirect draw count for the depth-clear triangle (0 = no clear, 1 = clear).
    face_dirty_buf: Arc<wgpu::Buffer>,
    /// Per-face draw counts written by ShadowDirtyPass, in movable, static and
    /// transmissive regions: 0 = clean, the list's live count = dirty. Used as
    /// the indirect draw count (`multi_draw_indexed_indirect_count`) for faces
    /// not known to be dirty on the CPU.
    #[allow(dead_code)]
    face_geom_count_buf: Arc<wgpu::Buffer>,
    /// Per-face 8x8 page masks of the dynamic layer written by ShadowDirtyPass
    /// (two words per face); a serviced face's words are cleared.
    face_pages_buf: Arc<wgpu::Buffer>,

    /// True when the device supports MULTI_DRAW_INDIRECT_COUNT (Vulkan 1.2+, DX12 tier2).
    /// False on macOS Metal, WASM, and older Vulkan/DX12.  When false the ObjectDirty path
    /// falls back to a full LoadOp::Clear + multi_draw_indexed_indirect (no per-face GPU culling).
    supports_multi_draw_count: bool,
    draw_slots: helio_mesh_api::DrawSlots,
    /// Per-face static caster lists; needs a GPU draw count.
    caster_cull: Option<caster_cull::CasterCull>,
    /// The graph's offer of caster proxies.
    proxies: helio_mesh_api::ShadowProxies,
    /// What the cached faces chose proxies by: their state, the view's
    /// projection scale, kind and height, and the caster sources' revisions.
    proxy_key: Option<(helio_mesh_api::ShadowProxyState, [u32; 3], u64)>,
    /// Whether proxies cast this frame (the proxy drawer's switch is on): the condition of the
    /// caster sources, which have no geometry to cast instead.
    sources_cast: bool,
}

impl ShadowPass {
    /// Casts through `proxies` where a face may (`caster_cull`).
    pub fn with_proxies(mut self, proxies: helio_mesh_api::ShadowProxies) -> Self {
        self.proxies = proxies;
        self
    }

    /// Reserved atlas operations and texels in the last frame; GPU dirty gates may reduce actual work.
    pub fn last_update_work(&self) -> (u32, u32) {
        self.last_work
    }

    /// Faces serviced in the last frame: (metered by the update budget,
    /// unmetered because only the GPU's dirty flags decide their work).
    pub fn last_face_visits(&self) -> (usize, usize) {
        self.last_visits
    }

    /// The faces whose static casters were culled in the last frame, in region
    /// order, and the buffer of how many draws each kept (one `u32` a face).
    /// `None` on a device without a GPU draw count.
    pub fn last_caster_cull(&self) -> Option<(&[usize], &wgpu::Buffer)> {
        self.caster_cull
            .as_ref()
            .map(caster_cull::CasterCull::regions)
    }

    /// The movable casters' depth atlas, one layer.
    pub fn dynamic_atlas(&self) -> &wgpu::TextureView {
        &self.dynamic_array_view
    }

    /// The cached static layer's depth atlas, one layer.
    pub fn static_atlas(&self) -> Option<&wgpu::TextureView> {
        self.static_array_view.as_ref()
    }

    /// The spread redraw in progress: its face, the slices drawn and how many
    /// it takes.
    pub fn spreading(&self) -> Option<(usize, u32, u32)> {
        let redraw = self.spread.as_ref()?.active?;
        Some((redraw.began.face, redraw.next, redraw.slices))
    }

    /// Allocate persistent atlas resources.
    ///
    /// `face_dirty_buf` and `face_geom_count_buf` are shared with `ShadowDirtyPass`
    /// which writes them each frame; they arrive via `Arc`.
    /// Compatibility constructor. Physical storage is now one packed layer.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        face_dirty_buf: Arc<wgpu::Buffer>,
        face_geom_count_buf: Arc<wgpu::Buffer>,
        face_pages_buf: Arc<wgpu::Buffer>,
        _face_cull_indirect: Arc<wgpu::Buffer>,
        _face_cull_counts: Arc<wgpu::Buffer>,
        atlas_size: u32,
        _atlas_layers: u32,
    ) -> Self {
        Self::new_tiled(
            device,
            queue,
            face_dirty_buf,
            face_geom_count_buf,
            face_pages_buf,
            atlas_size,
        )
    }
    pub fn new_tiled(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        face_dirty_buf: Arc<wgpu::Buffer>,
        face_geom_count_buf: Arc<wgpu::Buffer>,
        face_pages_buf: Arc<wgpu::Buffer>,
        atlas_size: u32,
    ) -> Self {
        let atlas_layers = 1;
        // ── Shader ────────────────────────────────────────────────────────────
        let depth_materials =
            helio_pass_gbuffer::depth_material::DepthMaterialBindings::new(device);
        let source = depth_materials.shader_source(&caster_geometry());
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Shadow cutout"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });

        let clear_shader = helio_core::shader::module(
            device,
            "Shadow/DepthClear",
            helio_core::include_wgsl!("../shaders/depth_clear.wgsl"),
        );

        // ── Bind Group Layout 0 ───────────────────────────────────────────────
        let bgl_0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Shadow BGL 0"),
            entries: &[
                // binding 0: shadow_matrices — array of mat4x4 light-space transforms
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // binding 1: instances — per-instance world transforms
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // binding 2: face index — 16-byte uniform, dynamic offset selects face
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // binding 3: coordinate_spaces — current-frame per-space transforms
                // (sublevels/portals), slot 0 = identity. See gbuffer.wgsl for the
                // full mechanism; shadows only need the current-frame copy.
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
                // binding 7: per-face dirty page masks of the dynamic layer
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
            ],
        });

        // ── Pipeline ──────────────────────────────────────────────────────────
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Shadow PL"),
            bind_group_layouts: &[Some(&bgl_0), Some(&depth_materials.layout)],
            immediate_size: 0,
        });

        let pipeline = helio_core::shader::create_render_pipeline_deferred(
            &device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Shadow Pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    // The shared mesh vertex pool (`PackedVertex`), as the GBuffer pass binds it.
                    // Position for depth projection, UV0 for cutouts.
                    buffers: &[
                        Some(wgpu::VertexBufferLayout {
                            array_stride: helio_mesh_api::PackedVertex::STRIDE,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &[
                                helio_mesh_api::PackedVertex::POSITION,
                                wgpu::VertexAttribute {
                                    shader_location: 1,
                                    ..helio_mesh_api::PackedVertex::UV0
                                },
                            ],
                        }),
                        Some(helio_mesh_api::DRAW_SLOT_LAYOUT),
                    ],
                },
                // Depth-only: no colour outputs, no fragment shader.
                // The GPU writes depth from the vertex clip position automatically.
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    // Both faces cast (see `shadow.wgsl`).
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: wgpu::StencilState::default(),
                    // No bias: the casters write their own depth. What a texel cannot say of
                    // the surface across it is the receivers' (`shadow_receiver_depth`,
                    // `sample_cascade_shadow_sun`'s plane), once; a caster's depth pushed
                    // away from the light by the slope pulled every shadow off its
                    // contact.
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );

        // ── Depth-clear pipeline ───────────────────────────────────────────────
        // GPU-clear the serviced faces' pages: one draw per layer of quads at
        // depth = 1.0 (far plane) using DepthCompare::Always to overwrite
        // existing depth values, placed in the atlas from the jobs the pass
        // writes each frame. No vertex buffer, no fragment shader, no bias.
        let storage_entry = |binding, read_only, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let clear_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Shadow/DepthClear BGL"),
            entries: &[
                storage_entry(0, true, wgpu::ShaderStages::VERTEX),
                storage_entry(1, true, wgpu::ShaderStages::VERTEX),
                storage_entry(2, true, wgpu::ShaderStages::VERTEX),
            ],
        });
        let depth_clear_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Shadow/DepthClear PL"),
                bind_group_layouts: &[Some(&clear_layout)],
                immediate_size: 0,
            });
        let clear_jobs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Shadow/DepthClear jobs"),
            size: CLEAR_JOB_CAPACITY * CLEAR_JOB_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let clear_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Shadow/DepthClear group"),
            layout: &clear_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: clear_jobs.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: face_dirty_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: face_pages_buf.as_entire_binding(),
                },
            ],
        });

        let depth_clear_pipeline = helio_core::shader::create_render_pipeline_deferred(
            &device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Shadow/DepthClear Pipeline"),
                layout: Some(&depth_clear_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &clear_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: None,
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );

        // ── Retire dispatch ────────────────────────────────────────────────────
        let retire_shader = helio_core::shader::module(
            device,
            "Shadow/Retire",
            helio_core::include_wgsl!("../shaders/retire.wgsl"),
        );
        let compute = wgpu::ShaderStages::COMPUTE;
        let retire_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Shadow/Retire BGL"),
            entries: &[
                storage_entry(0, true, compute),
                storage_entry(1, true, compute),
                storage_entry(2, false, compute),
                storage_entry(3, false, compute),
                storage_entry(4, false, compute),
                storage_entry(5, false, compute),
                storage_entry(6, true, compute),
            ],
        });
        let retire_pipeline = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Shadow/Retire Pipeline"),
                layout: Some(
                    &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("Shadow/Retire PL"),
                        bind_group_layouts: &[Some(&retire_layout)],
                        immediate_size: 0,
                    }),
                ),
                module: &retire_shader,
                entry_point: Some("retire"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let retire_jobs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Shadow/Retire jobs"),
            size: RETIRE_WORD_CAPACITY * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // One u32 per face at FACE_BUF_STRIDE byte intervals.
        // The CPU never touches this buffer after construction.
        let mut face_idx_data =
            vec![0u8; FACE_REGIONS * MAX_SHADOW_FACES * FACE_BUF_STRIDE as usize];
        for i in 0..FACE_REGIONS * MAX_SHADOW_FACES {
            let offset = i * FACE_BUF_STRIDE as usize;
            face_idx_data[offset..offset + 4]
                .copy_from_slice(&((i % MAX_SHADOW_FACES) as u32).to_ne_bytes());
            face_idx_data[offset + 4..offset + 8]
                .copy_from_slice(&FACE_REGION_GATES[i / MAX_SHADOW_FACES].to_ne_bytes());
        }
        let face_idx_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Shadow/FaceIdx"),
            size: (FACE_REGIONS * MAX_SHADOW_FACES) as u64 * FACE_BUF_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&face_idx_buf, 0, &face_idx_data);

        // ── Face views (lazily initialized from graph-owned textures) ──────────

        // Comparison sampler for PCF shadow lookups in the lighting pass.
        let compare_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Shadow/Compare"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let transmittance =
            transmittance::Transmittance::new(device, queue, &bgl_0, atlas_size, atlas_layers);

        let make_atlas = |label| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: atlas_size,
                    height: atlas_size,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let dynamic_atlas = make_atlas("Dynamic shadow atlas");
        let static_atlas = make_atlas("Static shadow atlas");
        let array_view = |tex: &wgpu::Texture| {
            tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        };
        let face_views = Self::create_face_views(&dynamic_atlas, "Dynamic tiles", 1);
        let static_face_views = Self::create_face_views(&static_atlas, "Static tiles", 1);
        Self {
            depth_materials,
            last_work: (0, 0),
            last_visits: (0, 0),
            dynamic_array_view: array_view(&dynamic_atlas),
            face_ownership: vec![(0, Default::default()); MAX_SHADOW_FACES],
            pipeline,
            face_static_gen: vec![u64::MAX; MAX_SHADOW_FACES],
            material_refresh: material_refresh::MaterialRefresh::new(MAX_SHADOW_FACES),
            face_light_gen: vec![u64::MAX; MAX_SHADOW_FACES],
            face_last_update: vec![0; MAX_SHADOW_FACES],
            face_strength: vec![0.0; MAX_SHADOW_FACES],
            face_strength_written: vec![(f32::NAN, u64::MAX); MAX_SHADOW_FACES],
            schedule_frame: 0,
            depth_clear_pipeline,
            clear_jobs,
            clear_group,
            retire_pipeline,
            retire_layout,
            retire_jobs,
            retire_group: None,
            retire_group_key: None,
            readbacks: helio_core::gpu_cache::ReadbackPool::new("Shadow dirty readback"),
            dirty_readback: None,
            recently_dirty: vec![0; MAX_SHADOW_FACES],
            pending_bits: vec![0; MAX_SHADOW_FACES],
            scratch: Scratch::default(),
            atlas_size,
            static_array_view: Some(array_view(&static_atlas)),
            transmittance,
            has_glass: false,
            bgl_0,
            bg_0: None,
            bg_0_key: None,
            face_idx_buf,
            face_views,
            static_face_views,
            compare_sampler,
            face_dirty_buf,
            face_geom_count_buf,
            face_pages_buf,
            supports_multi_draw_count: device
                .features()
                .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT),
            draw_slots: Default::default(),
            caster_cull: device
                .features()
                .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
                .then(|| caster_cull::CasterCull::new(device, caster_cull::CULL_REGIONS)),
            spread: device
                .features()
                .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
                .then(|| spread::Spread::new(device, MAX_SHADOW_FACES)),
            pending_frame: 0,
            triangles: vec![0; MAX_SHADOW_FACES],
            face_swapped: vec![0; MAX_SHADOW_FACES],
            bg_published: None,
            bg_spread: None,
            proxies: Default::default(),
            proxy_key: None,
            sources_cast: false,
        }
    }

    fn create_face_views(
        texture: &wgpu::Texture,
        label: &str,
        layer_count: u32,
    ) -> Box<[wgpu::TextureView]> {
        (0..layer_count)
            .map(|i| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some(label),
                    format: Some(wgpu::TextureFormat::Depth32Float),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: i,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect()
    }
}

// ── RenderPass impl ───────────────────────────────────────────────────────────

impl RenderPass for ShadowPass {
    fn declare_frame_demands(
        &mut self,
        _ctx: &helio_core::PrepareContext,
        demands: &mut helio_core::FrameDemands,
    ) {
        // Tinted casters colour the traced sun through their maps.
        if self.has_glass {
            demands.demand(helio_light_api::SUN_SHADOW_MAPS);
        }
    }

    fn scene_buffers(&self) -> &'static [&'static str] {
        const LIST: &[&str] = &[
            helio_mesh_api::MESH_INDICES.name(),
            helio_mesh_api::MESH_VERTICES.name(),
            helio_mats::MATERIALS.name(),
            helio_mesh_api::CLASSIC_SUPPRESSED.name(),
            helio_mesh_api::SKIN_CACHE_ROWS.name(),
            helio_mesh_api::SKIN_CACHE.name(),
        ];
        LIST
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        _target: &'a wgpu::TextureView,
        _depth: &'a wgpu::TextureView,
        _resources: &'a helio_core::ResourceRegistry<'a>,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        None
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        // Pass-owned one-layer array views, preserving the sampling ABI at one physical layer.
        builder.write_buffer(helio_light_api::SHADOW_ATLAS);
        builder.write_buffer(helio_light_api::STATIC_SHADOW_ATLAS);
        builder.read("object_batch");
        builder.read(helio_light_api::SHADOW_MATRICES);
        builder.read("shadow_dirty");
        builder.read(helio_mats::MATERIAL_TEXTURES);
        // Pass-owned (it caches with the static atlas): declared for ordering,
        // routed in `publish`.
        builder.write_buffer(TRANSMITTANCE_KEY);
    }

    fn name(&self) -> &'static str {
        "Shadow"
    }

    fn writes(&self) -> &'static [&'static str] {
        &[
            helio_light_api::SHADOW_ATLAS,
            helio_light_api::SHADOW_SAMPLER,
            helio_light_api::STATIC_SHADOW_ATLAS,
            TRANSMITTANCE_KEY,
        ]
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        frame.route_named_texture(
            helio_light_api::SHADOW_ATLAS,
            &self.dynamic_array_view,
            self.name(),
        );
        if let Some(view) = self.static_array_view.as_ref() {
            frame.route_named_texture(helio_light_api::STATIC_SHADOW_ATLAS, view, self.name());
        }
        if self.has_glass {
            frame.route_named_texture(TRANSMITTANCE_KEY, &self.transmittance.view, self.name());
        }
    }

    fn prepare(&mut self, _ctx: &PrepareContext) -> HelioResult<()> {
        helio_core::cpu_scope!("Shadow: prepare");
        if let Some(cull) = self.caster_cull.as_mut() {
            cull.measured(&mut self.triangles);
        }
        if let Some(spread) = self.spread.as_mut() {
            spread.cull.measured(&mut self.triangles);
        }
        // Last frames' pending bits: map the copy once it has been submitted,
        // and read it once mapped. A face with a bit set stays serviced for a
        // few frames (`DIRTY_LINGER_FRAMES`); the rest are not visited.
        if let Some(readback) = self.dirty_readback.as_mut() {
            if !readback.mapping {
                readback.buffer.map_read(Arc::clone(&readback.ready));
                readback.mapping = true;
            } else if readback.ready.load(Ordering::Acquire) {
                {
                    let view = readback
                        .buffer
                        .slice(..MAX_SHADOW_FACES as u64 * 4)
                        .get_mapped_range();
                    if let Ok(bytes) = view.map(|bytes| bytes.to_vec()) {
                        self.pending_frame = readback.frame;
                        for (face, word) in bytes.chunks_exact(4).enumerate() {
                            let bits = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
                            self.pending_bits[face] = bits;
                            if bits != 0 {
                                self.recently_dirty[face] = DIRTY_LINGER_FRAMES;
                            }
                        }
                    }
                }
                readback.buffer.unmap();
                self.dirty_readback = None;
            }
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        helio_core::cpu_scope!("Shadow: execute");
        self.last_work = (0, 0);
        self.last_visits = (0, 0);
        if let Some(stats) = ctx.stats() {
            let casters = self.caster_cull.as_ref().map_or(0, |cull| cull.proxy_casters)
                + self.spread.as_ref().map_or(0, |spread| spread.cull.proxy_casters);
            stats.add_named(helio_mesh_api::stats::IMPOSTOR_SHADOW_CASTERS, casters);
        }
        // Noted before anything can return: a rebinding is reported once. The
        // frame is the one this execute schedules.
        if self.depth_materials.update(ctx) {
            self.material_refresh
                .textures_changed(self.schedule_frame + 1);
        }
        if self.depth_materials.group.is_none() {
            return Ok(());
        }
        let Some(batch) = ctx
            .registry
            .get::<helio_mesh_api::ObjectBatchFrameData<'_>>(helio_core::ResourceKey::new(
                "object_batch",
            ))
        else {
            return Ok(());
        };
        let Some(data) =
            ctx.registry
                .get::<helio_light_api::ShadowMatricesFrameData<'_>>(
                    helio_light_api::shadow_matrices(),
                )
        else {
            return Ok(());
        };
        let Some(residency) = data.residency else {
            return Ok(());
        };
        let Some(coords) = ctx
            .registry
            .get::<helio_core::CoordinateSpacesFrameData<'_>>(
                helio_core::resource_keys::coordinate_spaces(),
            )
        else {
            return Ok(());
        };
        let Some(vertices) = ctx.scene_buffers.get(helio_mesh_api::MESH_VERTICES.key()) else {
            return Ok(());
        };
        let Some(indices) = ctx.scene_buffers.get(helio_mesh_api::MESH_INDICES.key()) else {
            return Ok(());
        };
        let desired = data.desired_matrices.unwrap_or(data.shadow_matrices);
        let skin = ctx.scene_buffers.get(helio_mesh_api::SKIN_CACHE.key());
        let palette = ctx.scene_buffers.get(helio_mesh_api::SKIN_CACHE_ROWS.key());
        let key = [
            desired.clone(),
            batch.instances.clone(),
            coords.coordinate_spaces.clone(),
            skin.map_or_else(|| batch.instances.clone(), |h| h.buffer.clone()),
            palette.map_or_else(|| batch.instances.clone(), |h| h.buffer.clone()),
            data.shadow_matrices.clone(),
        ];
        if self.bg_0_key.as_ref() != Some(&key) {
            helio_core::cpu_scope!("Shadow: rebuild bind group");
            let tiles = |matrices: &wgpu::Buffer| {
                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Shadow tiles"),
                    layout: &self.bgl_0,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: matrices.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: batch.instances.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &self.face_idx_buf,
                                offset: 0,
                                size: std::num::NonZeroU64::new(16),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: coords.coordinate_spaces.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: self.face_dirty_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: key[3].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: key[4].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: self.face_pages_buf.as_entire_binding(),
                        },
                    ],
                })
            };
            self.bg_0 = Some(tiles(desired));
            self.bg_published = Some(tiles(data.shadow_matrices));
            self.bg_spread = self.spread.as_ref().map(|spread| tiles(&spread.matrices));
            self.bg_0_key = Some(key);
        }
        // A cached face holds the proxies it chose: redraw them all when what
        // the choice reads changes.
        let proxy_drawer = self.proxies.drawer();
        let representation = ctx
            .scene_buffers
            .get(helio_mesh_api::CLASSIC_SUPPRESSED.key());
        if let Some(cull) = self.caster_cull.as_mut() {
            let state = cull.proxies(proxy_drawer.as_deref().filter(|_| representation.is_some()));
            self.sources_cast = state.switch_pixels > 0.0;
            let camera = &ctx.camera_data.proj;
            let view = if state.switch_pixels > 0.0 {
                [camera[5].to_bits(), camera[15].to_bits(), ctx.height]
            } else {
                [0; 3]
            };
            // A source's casters are in the cached faces too: a revision of theirs redraws them.
            let sources_revision = self
                .proxies
                .sources()
                .iter()
                .fold(0u64, |all, source| all.rotate_left(7) ^ source.revision());
            if self
                .proxy_key
                .replace((state, view, sources_revision))
                .is_some_and(|held| held != (state, view, sources_revision))
            {
                self.face_static_gen.fill(u64::MAX);
                // A redraw in progress chose by the old state: it starts over.
                if let Some(spread) = self.spread.as_mut() {
                    spread.active = None;
                }
            }
        }
        if let Some(spread) = self.spread.as_mut() {
            spread
                .cull
                .proxies(proxy_drawer.as_deref().filter(|_| representation.is_some()));
        }
        // Redraws spread over frames need the pending matrices apart from the
        // published ones, and the static casters' own list.
        let limit = if self.spread.is_some()
            && data.desired_matrices.is_some()
            && batch.shadow_static_draws().0 > 0
        {
            u64::from(data.budget.static_triangles_per_frame)
        } else {
            0
        };
        // A redraw whose face lost its place is dropped.
        if let Some(spread) = self.spread.as_mut() {
            if spread.active.is_some_and(|redraw| {
                let r = &residency.residents[redraw.began.face / 6];
                limit == 0
                    || r.owner != redraw.began.owner
                    || r.tiles[redraw.began.face % 6] != redraw.began.tile
                    || self.face_light_gen[redraw.began.face]
                        != data.per_caster_dirty_gen[redraw.began.face / 6]
            }) {
                spread.active = None;
            }
        }
        helio_core::cpu_scope!("Shadow: gather candidates");
        self.schedule_frame += 1;
        for frames in &mut self.recently_dirty {
            *frames = frames.saturating_sub(1);
        }
        self.has_glass = batch.readback_shadow_transmissive_draw_count > 0;
        let mut candidates = std::mem::take(&mut self.scratch.candidates);
        candidates.clear();
        let fade_step = 1.0 / data.budget.fade_frames.max(1) as f32;
        for (slot, r) in residency.residents.iter().enumerate() {
            for (f, t) in r.tiles.iter().enumerate() {
                let face = slot * 6 + f;
                if r.owner == 0 || t.size == 0 {
                    self.face_strength[face] = 0.0;
                    continue;
                }
                if self.face_ownership[face] != (r.owner, *t) {
                    self.face_strength[face] = 0.0;
                    self.face_last_update[face] = 0;
                    self.face_ownership[face] = (r.owner, *t);
                }
                let changed = self.face_light_gen[face] != data.per_caster_dirty_gen[slot];

                let target = if self.face_last_update[face] == 0 {
                    0.0
                } else {
                    r.strength
                };
                self.face_strength[face] +=
                    (target - self.face_strength[face]).clamp(-fade_step, fade_step);
                let written = (self.face_strength[face], data.per_caster_dirty_gen[slot]);
                if self.face_strength_written[face] != written {
                    ctx.write_buffer(
                        data.shadow_matrices,
                        face as u64 * 96 + 76,
                        bytemuck::bytes_of(&self.face_strength[face]),
                    );
                    self.face_strength_written[face] = written;
                }
                let static_dirty = changed
                    || self.face_static_gen[face] != batch.shadow_static_generation
                    || self.material_refresh.due(face, self.schedule_frame);
                // A face that holds a shadow and costs more than a frame's
                // budget to redraw is redrawn over frames (`spread`). A new or
                // re-placed face has nothing to show meanwhile.
                let spread = !changed
                    && self.face_last_update[face] != 0
                    && r.flags & 16 == 0
                    && spread::slices(self.triangles[face], limit) > 1;
                // A face nothing has dirtied is not visited: its cached layers
                // are current and its tile costs no commands.
                if !static_dirty && self.recently_dirty[face] == 0 {
                    continue;
                }
                // Aging guarantees low-priority pending faces are eventually serviced.
                let age = self
                    .schedule_frame
                    .saturating_sub(self.face_last_update[face]) as f32;
                let urgency = if changed { 1.0e6 } else { r.score + age * 0.01 };
                candidates.push((face, static_dirty, spread, urgency));
            }
        }
        {
            helio_core::cpu_scope!("Shadow: rank candidates");
            candidates.sort_by(|a, b| b.3.total_cmp(&a.3).then(a.0.cmp(&b.0)));
        }
        let mut updates = 0u32;
        let mut texels = 0u32;
        let mut free_visits = 0usize;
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
        let bg = self.bg_0.as_ref().unwrap();

        // ── Select the faces to service this frame ───────────────────────────
        helio_core::cpu_scope!("Shadow: select faces");
        let mut selected = std::mem::take(&mut self.scratch.selected);
        selected.clear();
        // The redraw to spread next: of the faces that need one, the one whose
        // last redraw is oldest (then the most urgent), so that none starves
        // while another's light keeps moving.
        if let Some(spread) = self.spread.as_mut().filter(|s| s.active.is_none()) {
            let next = candidates
                .iter()
                .filter(|&&(face, static_dirty, spread, _)| {
                    spread
                        && (static_dirty
                            || (self.pending_bits[face] & FACE_REGION_GATES[2] != 0
                                && self.pending_frame > self.face_swapped[face]))
                })
                .min_by_key(|&&(face, ..)| self.face_swapped[face]);
            if let Some(&(face, ..)) = next {
                let r = &residency.residents[face / 6];
                spread.active = Some(spread::Redraw {
                    began: spread::Began {
                        face,
                        owner: r.owner,
                        tile: r.tiles[face % 6],
                        static_generation: batch.shadow_static_generation,
                        light_generation: data.per_caster_dirty_gen[face / 6],
                        material_epoch: self.material_refresh.epoch(),
                    },
                    slices: spread::slices(self.triangles[face], limit),
                    next: 0,
                });
            }
        }
        let redraw = self.spread.as_ref().and_then(|s| s.active);
        let swap = redraw.filter(|r| r.next + 1 == r.slices).map(|r| r.began);
        for &(face, static_dirty, spread, _) in &candidates {
            // A face being spread draws only its dynamic layer, when that is
            // pending; nothing of its static layer is drawn in place.
            if spread || redraw.is_some_and(|r| r.began.face == face) {
                if self.recently_dirty[face] > 0
                    && swap.is_none_or(|s| s.face != face)
                    && free_visits < MAX_UNMETERED_FACES_PER_FRAME
                {
                    free_visits += 1;
                    selected.push((face, false, Service::Held));
                }
                continue;
            }
            let r = &residency.residents[face / 6];
            let tile = r.tiles[face % 6];
            let layers = 3;
            let cost = tile.size * tile.size * layers;
            // Without GPU-side draw counts a face that is not rebuilding its
            // static layer still draws the whole caster lists (the vertex
            // shader discards them), so it is real work to the budget.
            if static_dirty || !self.supports_multi_draw_count {
                // A rebuild of the cached static layer: real work known to the
                // CPU, so it is metered.
                if updates + layers > data.budget.updates_per_frame
                    || texels + cost > data.budget.update_texels_per_frame
                {
                    continue;
                }
                updates += layers;
                texels += cost;
            } else {
                // Anything else is driven by the GPU's own dirty flags
                // (`ShadowDirty`: a movable caster moved, a light changed): a
                // clean face runs no vertices, a dirty one redraws only its
                // dynamic layer. The CPU cannot tell which is which, so
                // charging these to the budget let clean faces starve the
                // dirty ones and a moving object's shadow updated in steps.
                // They are visited every frame, up to a safety cap.
                if free_visits >= MAX_UNMETERED_FACES_PER_FRAME {
                    continue;
                }
                free_visits += 1;
            }
            selected.push((face, static_dirty, Service::InPlace));
        }
        self.last_visits = (selected.len() - free_visits, free_visits);
        if let Some(began) = swap {
            selected.push((began.face, true, Service::Swapped));
        }

        self.scratch.candidates = candidates;

        // ── The depth-clear draw's jobs: both layers of every serviced face ──
        // (header first), written once so each layer clears all its faces in
        // one draw with no per-face state.
        let serviced = selected.len() as u32;
        let mut clear_jobs = std::mem::take(&mut self.scratch.clear);
        clear_jobs.clear();
        clear_jobs.push([self.atlas_size, 0, 0, 0]);
        // The static jobs first, then the dynamic ones.
        let mut static_jobs = 0u32;
        for is_static in [true, false] {
            for &(face, static_dirty, service) in &selected {
                if is_static {
                    if service != Service::InPlace {
                        continue;
                    }
                    static_jobs += 1;
                }
                let tile = residency.residents[face / 6].tiles[face % 6];
                // The dirty bit the layer is gated on (1 dynamic, 2 static);
                // 0 clears it unconditionally (its static layer is rebuilt).
                let gate = if static_dirty {
                    0
                } else if is_static {
                    2
                } else {
                    1
                };
                clear_jobs.push([face as u32, gate, tile.x | (tile.y << 16), tile.size]);
            }
        }
        if serviced > 0 {
            ctx.write_buffer(&self.clear_jobs, 0, bytemuck::cast_slice(&clear_jobs));
        }
        self.scratch.clear = clear_jobs;

        // ── Both depth layers: one render pass each. The pages of every
        // serviced face are cleared in one draw, then each face's casters are
        // drawn into its tile (a viewport, the face's constants and one
        // multi-draw), so a clean face costs three commands and no pass
        // boundary. The layers are separate textures, so they are timed apart.
        let mut cmds = ctx.graphics_cmds();
        // The pending bits as they stand now, after `ShadowDirty` has marked
        // this frame's changes and before the faces serviced below clear
        // theirs: what the next frames' selection reads (one copy in flight).
        if self.dirty_readback.is_none() {
            let buffer = self.readbacks.get(ctx.device, MAX_SHADOW_FACES as u64 * 4);
            cmds.copy_buffer_to_buffer(
                &self.face_dirty_buf,
                0,
                &buffer,
                0,
                MAX_SHADOW_FACES as u64 * 4,
            );
            self.dirty_readback = Some(DirtyReadback {
                frame: self.schedule_frame,
                buffer,
                ready: Arc::new(AtomicBool::new(false)),
                mapping: false,
            });
        }
        // No face to service: no pass at all (a pass costs wgpu's validation of
        // everything it binds, whatever it draws).
        // The static layer's pass is opened only when a serviced face has
        // static work: rebuilding its cached layer (known here), or a pending
        // static bit the readback showed. A visit that is only a movable
        // caster's (the dynamic layer) must not pay for the pass: it cost
        // 1.1 ms of GPU time with nothing drawn, in every frame that
        // a character walked through a cascade.
        let static_bit = FACE_REGION_GATES[2];
        let static_work = !self.supports_multi_draw_count
            || selected.iter().any(|&(face, rebuilding, service)| {
                service == Service::InPlace
                    && (rebuilding || self.pending_bits[face] & static_bit != 0)
            });
        // ── Casters no object batch holds (stored foliage): each source lists them a face at a
        // time, for the faces whose static layer is drawn this frame, and the proxy drawer draws
        // them (a source has no geometry: it casts through its impostor, or not at all). ───────
        let sources = if self.sources_cast && proxy_drawer.is_some() {
            self.proxies.sources()
        } else {
            Vec::new()
        };
        let mut source_jobs = std::mem::take(&mut self.scratch.source_jobs);
        source_jobs.clear();
        if !sources.is_empty() {
            let room = |jobs: &Vec<helio_mesh_api::ShadowSourceJob>| jobs.len() < helio_mesh_api::MAX_SOURCE_FACES;
            for &(face, rebuilding, service) in &selected {
                if static_work
                    && service == Service::InPlace
                    && residency.residents[face / 6].flags & 16 == 0
                    && (rebuilding || self.pending_bits[face] & static_bit != 0)
                    && room(&source_jobs)
                {
                    source_jobs.push(helio_mesh_api::ShadowSourceJob {
                        face: face as u32,
                        gate: if rebuilding { 0 } else { static_bit },
                    });
                }
            }
            // A spread redraw draws its faces' casters on its first slice.
            if let Some(redraw) = redraw.filter(|redraw| redraw.next == 0) {
                if room(&source_jobs) {
                    source_jobs.push(helio_mesh_api::ShadowSourceJob {
                        face: redraw.began.face as u32,
                        gate: 0,
                    });
                }
            }
            if !source_jobs.is_empty() {
                let write = |buffer: &wgpu::Buffer, offset: u64, data: &[u8]| ctx.write_buffer(buffer, offset, data);
                let frame = helio_mesh_api::ShadowSourceFrame {
                    device: ctx.device,
                    shadow_matrices: desired,
                    face_dirty: &self.face_dirty_buf,
                    origin: [
                        ctx.world_origin.x as f32,
                        ctx.world_origin.y as f32,
                        ctx.world_origin.z as f32,
                        0.0,
                    ],
                    write: &write,
                };
                for source in &sources {
                    source.prepare_faces(&frame, &source_jobs);
                }
            }
        }
        // ── Each static face's casters: its own list where a region is free,
        // the rebuilds and the pending static faces first, then the largest
        // tiles. ────────────────────────────────────────────────────────────
        if let Some(cull) = self.caster_cull.as_mut() {
            let mut order = std::mem::take(&mut self.scratch.cull);
            order.clear();
            if static_work && batch.shadow_static_draws().0 > 0 {
                for &(face, rebuilding, service) in &selected {
                    let r = &residency.residents[face / 6];
                    if r.flags & 16 != 0 || service != Service::InPlace {
                        continue;
                    }
                    let pending = self.pending_bits[face] & static_bit != 0;
                    let rank = (u64::from(rebuilding) << 41)
                        | (u64::from(pending) << 40)
                        | u64::from(r.tiles[face % 6].size);
                    let gate = if rebuilding { 0 } else { static_bit };
                    order.push((face, gate, rank));
                }
                order.sort_unstable_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));
            }
            cull.prepare(
                ctx,
                caster_cull::CullInputs {
                    shadow_matrices: desired,
                    instances: batch.instances,
                    coordinate_spaces: coords.coordinate_spaces,
                    casters: batch.shadow_static_indirect,
                    batch_counts: batch.draw_counts_gpu,
                    face_dirty: &self.face_dirty_buf,
                    camera: ctx.camera,
                    representation: representation.map(|rows| &rows.buffer),
                    view_height: ctx.height,
                },
                order.iter().map(|&(face, gate, _)| caster_cull::CullFace {
                    face,
                    gate,
                    // Faces 0..4 of a directional light are its cascades;
                    // other lights' faces are perspective and take no proxy.
                    nearest_receiver: helio_light_api::csm_nearest_receiver(face % 6),
                    slice: (0, 1),
                }),
            );
            if !order.is_empty() {
                ctx.begin_gpu_scope(&mut cmds, "Shadow: caster cull");
                cull.record(ctx.device, &mut cmds);
                ctx.end_gpu_scope(&mut cmds, "Shadow: caster cull");
            }
            self.scratch.cull = order;
        }
        // ── The slice of a spread redraw, and its swap into the atlas ────────
        if let (Some(spread), Some(redraw), Some(bg_spread)) =
            (self.spread.as_mut(), redraw, self.bg_spread.as_ref())
        {
            helio_core::cpu_scope!("Shadow: static spread");
            ctx.begin_gpu_scope(&mut cmds, "Shadow: static spread");
            let spread::Redraw {
                began,
                slices: count,
                next,
            } = redraw;
            let (face, tile) = (began.face, began.tile);
            if next == 0 {
                let row = face as u64 * spread::MATRIX_ROW;
                cmds.copy_buffer_to_buffer(desired, row, &spread.matrices, row, spread::MATRIX_ROW);
            }
            spread.cull.prepare(
                ctx,
                caster_cull::CullInputs {
                    shadow_matrices: &spread.matrices,
                    instances: batch.instances,
                    coordinate_spaces: coords.coordinate_spaces,
                    casters: batch.shadow_static_indirect,
                    batch_counts: batch.draw_counts_gpu,
                    face_dirty: &self.face_dirty_buf,
                    camera: ctx.camera,
                    representation: representation.map(|rows| &rows.buffer),
                    view_height: ctx.height,
                },
                std::iter::once(caster_cull::CullFace {
                    face,
                    gate: 0,
                    nearest_receiver: helio_light_api::csm_nearest_receiver(face % 6),
                    slice: (next, count),
                }),
            );
            spread.cull.record(ctx.device, &mut cmds);
            // The sources' casters of the face, listed on the first slice.
            let source_lists: Vec<helio_mesh_api::ShadowSourceLists> = match source_jobs
                .iter()
                .position(|job| job.face as usize == face)
                .filter(|_| next == 0)
            {
                Some(job) => sources
                    .iter()
                    .filter_map(|source| source.list_face(ctx.device, &mut cmds, job))
                    .collect(),
                None => Vec::new(),
            };
            let back = spread.back(ctx.device, tile).clone();
            {
                let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Shadow: static spread"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &back,
                        depth_ops: Some(wgpu::Operations {
                            load: if next == 0 {
                                wgpu::LoadOp::Clear(1.0)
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
                });
                pass.set_viewport(
                    tile.x as f32,
                    tile.y as f32,
                    tile.size as f32,
                    tile.size as f32,
                    0.0,
                    1.0,
                );
                let offset = face_idx_offset(face, true, true);
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, bg_spread, &[offset]);
                pass.set_bind_group(1, self.depth_materials.group.as_ref().unwrap(), &[]);
                pass.set_vertex_buffer(0, vertices.buffer.slice(..));
                pass.set_vertex_buffer(1, slots.slice(..));
                pass.set_index_buffer(indices.buffer.slice(..), wgpu::IndexFormat::Uint32);
                match spread.cull.list(face) {
                    Some(list) => helio_mesh_api::multi_draw_indexed_indirect(
                        &mut pass,
                        list.indirect,
                        list.first,
                        list.capacity,
                        Some(list.count),
                    ),
                    // A list too large to cull: the whole of it, in one slice.
                    None if next == 0 => helio_mesh_api::multi_draw_indexed_indirect(
                        &mut pass,
                        batch.shadow_static_indirect,
                        0,
                        batch.shadow_static_draws().0,
                        batch.shadow_static_draws().1,
                    ),
                    None => {}
                }
                if let (Some(drawer), Some(lists), Some(proxy)) = (
                    &proxy_drawer,
                    spread.cull.proxy_lists(),
                    spread.cull.proxy_face(face, offset),
                ) {
                    drawer.draw(
                        ctx.device,
                        &mut pass,
                        &helio_mesh_api::ShadowProxyBuffers {
                            shadow_matrices: &spread.matrices,
                            instances: batch.instances,
                            coordinate_spaces: coords.coordinate_spaces,
                            face: &self.face_idx_buf,
                            visible: lists.visible,
                            args: lists.args,
                        },
                        &[(proxy, [tile.x, tile.y, tile.size])],
                        lists.slots,
                    );
                }
                if let Some(drawer) = &proxy_drawer {
                    for lists in &source_lists {
                        drawer.draw(
                            ctx.device,
                            &mut pass,
                            &helio_mesh_api::ShadowProxyBuffers {
                                shadow_matrices: desired,
                                instances: &lists.instances,
                                coordinate_spaces: coords.coordinate_spaces,
                                face: &self.face_idx_buf,
                                visible: &lists.visible,
                                args: &lists.args,
                            },
                            &[(
                                helio_mesh_api::ShadowProxyFace {
                                    face_offset: offset,
                                    args_offset: 0,
                                },
                                [tile.x, tile.y, tile.size],
                            )],
                            lists.slots,
                        );
                    }
                }
            }
            if swap.is_some() {
                spread.swap_in(&mut cmds, &self.static_face_views[0], tile);
                spread.active = None;
            } else if let Some(active) = spread.active.as_mut() {
                active.next += 1;
            }
            ctx.end_gpu_scope(&mut cmds, "Shadow: static spread");
        }
        for is_static in [true, false]
            .into_iter()
            .filter(|&is_static| serviced > 0 && (!is_static || (static_work && static_jobs > 0)))
        {
            let scope = if is_static {
                "Shadow: static layer"
            } else {
                "Shadow: dynamic layer"
            };
            helio_core::cpu_scope!(scope);
            ctx.begin_gpu_scope(&mut cmds, scope);
            {
                let view = if is_static {
                    &self.static_face_views[0]
                } else {
                    &self.face_views[0]
                };
                let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(scope),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                if serviced > 0 {
                    let (first, jobs) = if is_static {
                        (0, static_jobs)
                    } else {
                        (static_jobs * PAGES_PER_FACE, serviced)
                    };
                    pass.set_pipeline(&self.depth_clear_pipeline);
                    pass.set_bind_group(0, &self.clear_group, &[]);
                    pass.draw(0..6, first..first + jobs * PAGES_PER_FACE);
                    let (max_draws, count) = if is_static {
                        batch.shadow_static_draws()
                    } else {
                        batch.shadow_movable_draws()
                    };
                    // Nothing to draw anywhere: the clear above is all a
                    // layer without casters needs.
                    if max_draws > 0 {
                        let indirect = if is_static {
                            batch.shadow_static_indirect
                        } else {
                            batch.shadow_movable_indirect
                        };
                        let counts_region = if is_static {
                            STATIC_COUNTS
                        } else {
                            MOVABLE_COUNTS
                        };
                        pass.set_pipeline(&self.pipeline);
                        pass.set_bind_group(1, self.depth_materials.group.as_ref().unwrap(), &[]);
                        pass.set_vertex_buffer(0, vertices.buffer.slice(..));
                        pass.set_vertex_buffer(1, slots.slice(..));
                        pass.set_index_buffer(indices.buffer.slice(..), wgpu::IndexFormat::Uint32);
                        for &(face, static_dirty, service) in &selected {
                            let r = &residency.residents[face / 6];
                            if r.flags & if is_static { 16 } else { 32 } != 0
                                || (is_static && service != Service::InPlace)
                            {
                                continue;
                            }
                            let bg = match service {
                                Service::InPlace => bg,
                                Service::Held => self.bg_published.as_ref().unwrap(),
                                Service::Swapped => self.bg_spread.as_ref().unwrap(),
                            };
                            let tile = r.tiles[face % 6];
                            pass.set_viewport(
                                tile.x as f32,
                                tile.y as f32,
                                tile.size as f32,
                                tile.size as f32,
                                0.0,
                                1.0,
                            );
                            pass.set_bind_group(
                                0,
                                bg,
                                &[face_idx_offset(face, static_dirty, is_static)],
                            );
                            // With GPU counts, every list is bounded by its
                            // capacity and drawn to this frame's live count,
                            // so a caster spawned or despawned this frame is
                            // already (or no longer) in it. A face not known
                            // to be dirty draws the list only if `ShadowDirty`
                            // dirtied it on the GPU (a light's matrix changed
                            // or a movable caster moved): its per-face count
                            // is the live count then, else 0.
                            let count = if self.supports_multi_draw_count && !static_dirty {
                                Some(helio_mesh_api::GpuDrawCount {
                                    buffer: &self.face_geom_count_buf,
                                    offset: face_count_offset(counts_region, face),
                                })
                            } else {
                                count
                            };
                            let culled = self
                                .caster_cull
                                .as_ref()
                                .filter(|_| is_static)
                                .and_then(|cull| cull.list(face));
                            match culled {
                                Some(list) => helio_mesh_api::multi_draw_indexed_indirect(
                                    &mut pass,
                                    list.indirect,
                                    list.first,
                                    list.capacity,
                                    Some(list.count),
                                ),
                                None => helio_mesh_api::multi_draw_indexed_indirect(
                                    &mut pass, indirect, 0, max_draws, count,
                                ),
                            }
                        }
                        // The casters the faces draw from a proxy instead.
                        let lists = self
                            .caster_cull
                            .as_ref()
                            .filter(|_| is_static)
                            .and_then(|cull| Some((cull, cull.proxy_lists()?)));
                        if let (Some(drawer), Some((cull, lists))) = (&proxy_drawer, lists) {
                            let faces = &mut self.scratch.proxies;
                            faces.clear();
                            faces.extend(selected.iter().filter_map(
                                |&(face, static_dirty, service)| {
                                    let r = &residency.residents[face / 6];
                                    if r.flags & 16 != 0 || service != Service::InPlace {
                                        return None;
                                    }
                                    let tile = r.tiles[face % 6];
                                    let offset = face_idx_offset(face, static_dirty, true);
                                    Some((
                                        cull.proxy_face(face, offset)?,
                                        [tile.x, tile.y, tile.size],
                                    ))
                                },
                            ));
                            drawer.draw(
                                ctx.device,
                                &mut pass,
                                &helio_mesh_api::ShadowProxyBuffers {
                                    shadow_matrices: desired,
                                    instances: batch.instances,
                                    coordinate_spaces: coords.coordinate_spaces,
                                    face: &self.face_idx_buf,
                                    visible: lists.visible,
                                    args: lists.args,
                                },
                                faces,
                                lists.slots,
                            );
                        }
                    }
                }
            }
            // The sources' casters, a face at a time (each face's lists are listed, then drawn in
            // its own pass: the next face reuses the buffers).
            if let (true, Some(drawer)) = (is_static, &proxy_drawer) {
                for (job, face, rebuilding) in source_jobs.iter().enumerate().filter_map(|(job, planned)| {
                    let &(_, rebuilding, service) = selected.iter().find(|(face, ..)| *face == planned.face as usize)?;
                    (service == Service::InPlace).then_some((job, planned.face as usize, rebuilding))
                }) {
                    let tile = residency.residents[face / 6].tiles[face % 6];
                    for source in &sources {
                        let Some(lists) = source.list_face(ctx.device, &mut cmds, job) else {
                            continue;
                        };
                        let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("Shadow: source casters"),
                            color_attachments: &[],
                            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                                view: &self.static_face_views[0],
                                depth_ops: Some(wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                }),
                                stencil_ops: None,
                            }),
                            timestamp_writes: None,
                            occlusion_query_set: None,
                            multiview_mask: None,
                        });
                        drawer.draw(
                            ctx.device,
                            &mut pass,
                            &helio_mesh_api::ShadowProxyBuffers {
                                shadow_matrices: desired,
                                instances: &lists.instances,
                                coordinate_spaces: coords.coordinate_spaces,
                                face: &self.face_idx_buf,
                                visible: &lists.visible,
                                args: &lists.args,
                            },
                            &[(
                                helio_mesh_api::ShadowProxyFace {
                                    face_offset: face_idx_offset(face, rebuilding, true),
                                    args_offset: 0,
                                },
                                [tile.x, tile.y, tile.size],
                            )],
                            lists.slots,
                        );
                    }
                }
            }
            ctx.end_gpu_scope(&mut cmds, scope);
        }
        // ── Glass transmittance (follows the static layer) ───────────────────
        if let Some(depth) = self.static_array_view.as_ref() {
            helio_core::cpu_scope!("Shadow: transmittance");
            ctx.begin_gpu_scope(&mut cmds, "Shadow: transmittance");
            let materials = ctx.scene_buffers.get(helio_mats::MATERIALS.key());
            for &(face, static_dirty, service) in &selected {
                // Glass is cached with the static layer: with none in the
                // scene, only a rebuild has a stale tile to clear.
                if service == Service::Held || (!static_dirty && !self.has_glass) {
                    continue;
                }
                let bg = match service {
                    Service::Swapped => self.bg_spread.as_ref().unwrap(),
                    _ => bg,
                };
                let r = &residency.residents[face / 6];
                let tile = r.tiles[face % 6];
                let face_count = |region| helio_mesh_api::GpuDrawCount {
                    buffer: &self.face_geom_count_buf,
                    offset: face_count_offset(region, face),
                };
                self.transmittance.render_face(
                    ctx.device,
                    &mut cmds,
                    materials.map(|m| &m.buffer),
                    bg,
                    0,
                    face_idx_offset(face, static_dirty, true),
                    depth,
                    batch.shadow_transmissive_indirect,
                    // Static layer: whether there is glass at all
                    // follows the readback, like the rest of it.
                    if r.flags & 16 == 0 && self.has_glass {
                        batch.shadow_transmissive_draws().0
                    } else {
                        0
                    },
                    // As the static layer: a clean face draws no glass.
                    if self.supports_multi_draw_count && !static_dirty {
                        Some(face_count(TRANSMISSIVE_COUNTS))
                    } else {
                        batch.shadow_transmissive_draws().1
                    },
                    &vertices.buffer,
                    &slots,
                    &indices.buffer,
                    Some([tile.x, tile.y, tile.size]),
                );
            }
            ctx.end_gpu_scope(&mut cmds, "Shadow: transmittance");
        }

        // ── Retire each serviced face ─────────────────────────────────────────
        // Only after its matching depth has been rendered: publish its matrix
        // and clear its dirty state, in one dispatch for all of them.
        helio_core::cpu_scope!("Shadow: retire faces");
        if serviced > 0 {
            let mut retire = std::mem::take(&mut self.scratch.retire);
            retire.clear();
            retire.push(serviced);
            retire.push(MAX_SHADOW_FACES as u32);
            retire.extend(
                selected
                    .iter()
                    .map(|&(face, _, service)| face as u32 | ((service as u32) << 16)),
            );
            ctx.write_buffer(&self.retire_jobs, 0, bytemuck::cast_slice(&retire));
            self.scratch.retire = retire;
            let frozen = self.spread.as_ref().map_or(desired, |s| &s.matrices);
            let key = [desired.clone(), data.shadow_matrices.clone()];
            if self.retire_group_key.as_ref() != Some(&key) {
                self.retire_group =
                    Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("Shadow/Retire group"),
                        layout: &self.retire_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.retire_jobs.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: desired.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: data.shadow_matrices.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: self.face_dirty_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: self.face_pages_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: self.face_geom_count_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: frozen.as_entire_binding(),
                            },
                        ],
                    }));
                self.retire_group_key = Some(key);
            }
            ctx.begin_gpu_scope(&mut cmds, "Shadow: activate faces");
            {
                let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Shadow/Retire"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.retire_pipeline);
                pass.set_bind_group(0, self.retire_group.as_ref().unwrap(), &[]);
                pass.dispatch_workgroups(serviced.div_ceil(RETIRE_WORKGROUP), 1, 1);
            }
            ctx.end_gpu_scope(&mut cmds, "Shadow: activate faces");
        }
        for &(face, static_dirty, service) in &selected {
            if service == Service::Held {
                self.face_last_update[face] = self.schedule_frame;
                continue;
            }
            // The "ready" marker only changes when the face was (re)assigned:
            // a rebuild of its static layer, or its first service.
            if static_dirty || self.face_last_update[face] == 0 {
                ctx.write_buffer(
                    data.shadow_matrices,
                    face as u64 * 96 + 92,
                    bytemuck::bytes_of(&2u32),
                );
            }
            // What the static layer now holds: as of this frame, or as of
            // when a spread redraw began.
            let began = swap.filter(|_| service == Service::Swapped);
            if static_dirty {
                let epoch =
                    began.map_or_else(|| self.material_refresh.epoch(), |b| b.material_epoch);
                self.material_refresh
                    .drawn(face, self.schedule_frame, epoch);
            }
            if began.is_some() {
                self.face_swapped[face] = self.schedule_frame;
            }
            self.face_static_gen[face] =
                began.map_or(batch.shadow_static_generation, |b| b.static_generation);
            self.face_light_gen[face] =
                began.map_or(data.per_caster_dirty_gen[face / 6], |b| b.light_generation);
            self.face_last_update[face] = self.schedule_frame;
        }
        self.scratch.selected = selected;
        self.scratch.source_jobs = source_jobs;
        self.last_work = (updates, texels);
        Ok(())
    }
}
