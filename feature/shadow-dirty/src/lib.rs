//! GPU invalidation of cached shadow faces. Hashes all instances in each draw,
//! including transforms and coordinate spaces, and tests both old and new bounds.
//! Dirty bits remain set until the bounded shadow scheduler renders their tile.

use bytemuck::{Pod, Zeroable};
use helio_core::frame_values::COORDINATE_SPACES;
use helio_core::graph::ports::{Buffer, Io, Port, PortDecl, Ports, Value};
use helio_core::{PassContext, PassIo, PortReads, RenderPass, Result as HelioResult};
use helio_light_api::ShadowMatricesFrameData;
use std::sync::Arc;

// ── Constants ─────────────────────────────────────────────────────────────────

/// Maximum shadow atlas faces.  Must match `MAX_FACES` in the WGSL shader and
/// `MAX_SHADOW_FACES` in `helio-pass-shadow`.
const MAX_SHADOW_FACES: usize = helio_light_api::MAX_SHADOW_FACES;

/// Regions of `face_geom_count_buf`, each `MAX_SHADOW_FACES` `u32`s: the
/// movable, static and transmissive caster counts, in that order.
pub const FACE_GEOM_COUNT_REGIONS: usize = helio_light_api::FACE_GEOM_COUNT_REGIONS;

const WORKGROUP_SIZE: u32 = 64;

/// Bytes of one `Changed` entry in the shader (three 16-byte vectors).
const CHANGED_BYTES: usize = 48;

// ── Uniforms ──────────────────────────────────────────────────────────────────

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShadowDirtyUniforms {
    face_count: u32,
    /// Non-zero: track which pages of a face a moved caster touches
    /// (`ShadowBudget::page_invalidation`). Zero dirties every page.
    pages: u32,
    /// Non-zero: the movable casters are drawn with a count read back late, and
    /// that count changed.
    late_count_changed: u32,
    _pad: u32,
}

/// The pass's ports.
#[derive(Clone, Copy)]
pub struct ShadowDirtyPorts {
    batch: Port<Value<helio_mesh_api::ObjectBatchFrameData>>,
    views: Port<Value<ShadowMatricesFrameData>>,
    spaces: Port<Buffer>,
    skin_rows: Port<Buffer>,
    skin_reach: Port<Buffer>,
    dirty: Port<Buffer>,
}

impl Ports for ShadowDirtyPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            batch: io.read("object_batch", helio_mesh_api::OBJECT_BATCH),
            views: io.read("shadow_views", helio_light_api::SHADOW_VIEWS),
            spaces: io.host(COORDINATE_SPACES.name, COORDINATE_SPACES),
            skin_rows: io.scene(helio_mesh_api::SKIN_CACHE_ROWS),
            skin_reach: io.scene(helio_mesh_api::SKIN_SHADOW_REACH),
            dirty: io.publish("shadow_dirty", helio_light_api::SHADOW_DIRTY),
        }
    }
}

/// Whether the count the movable casters are drawn with, read back late, is
/// another than `last`, which becomes it. Never where the GPU counts the draws.
fn late_count_changed(last: &mut u32, count: u32, on_gpu: bool) -> bool {
    let late = if on_gpu { 0 } else { count };
    std::mem::replace(last, late) != late
}

// ── Pass struct ───────────────────────────────────────────────────────────────

pub struct ShadowDirtyPass {
    decls: Vec<PortDecl>,
    ports: ShadowDirtyPorts,
    /// The [`STAGES`], run in that order.
    pipelines: [helio_core::shader::DeferredCompute; STAGES.len()],
    #[allow(dead_code)]
    bgl: wgpu::BindGroupLayout,

    /// Uniform buffer holding per-frame parameters.
    uniform_buf: wgpu::Buffer,

    /// Previous-frame bounds and hash of each movable draw call.
    /// Layout: `array<Previous>` indexed by draw-call index (NOT instance index),
    /// sized for every draw the batch can produce; only the first live-count
    /// entries are valid.
    prev_positions_buf: wgpu::Buffer,

    /// The movable caster count the last dispatch saw (one `u32`, GPU-only):
    /// a change dirties every face.
    last_movable_count_buf: wgpu::Buffer,

    /// Per-face dirty flag: 0 = clean, 1 = dirty (atomic u32 array, MAX_SHADOW_FACES entries).
    /// Shared with `ShadowPass` — published via `Arc` so the shadow pass can bind it.
    pub face_dirty_buf: Arc<wgpu::Buffer>,

    /// Per-face geometry draw counts (atomic u32 array, [`FACE_GEOM_COUNT_REGIONS`]
    /// regions of MAX_SHADOW_FACES entries: movable, static, transmissive).
    /// ShadowPass uses these as the `count_buffer` argument to
    /// `multi_draw_indexed_indirect_count`: 0 for a clean face.
    pub face_geom_count_buf: Arc<wgpu::Buffer>,

    /// Per-face 8x8 page mask of the dynamic layer that must be redrawn, two
    /// `u32`s per face (rows 0-3, then rows 4-7; bit `row * 8 + column`, with
    /// rows counted up from the bottom of clip space). Accumulates with
    /// `face_dirty_buf` until `ShadowPass` services the face.
    pub face_pages_buf: Arc<wgpu::Buffer>,

    /// The movable caster count the shadow drawer last drew with, on a device
    /// without a GPU draw count (else 0).
    late_movable_count: u32,

    /// Per-caster flags written by ShadowMatrixPass when a light matrix changes.
    light_dirty_buf: Arc<wgpu::Buffer>,
    /// Kind-neutral control channel back to `ShadowAtlasPass`.
    control: helio_light_api::ShadowAtlasControl,

    /// Bind group (lazy; rebuilt whenever the `instances` or `shadow_mats` buffer
    /// pointer changes due to `GrowableBuffer` reallocation).
    bind_group: Option<wgpu::BindGroup>,
    bind_group_key: Option<[wgpu::Buffer; 9]>,

    /// Movable draws whose instances changed this frame (`Changed` in the
    /// shader), one entry each, and how many.
    changed_buf: wgpu::Buffer,
    changed_count_buf: wgpu::Buffer,
    /// How many workgroups `touch` and `reach` take, written by `pairs` from
    /// what changed this frame, and the bind group it writes them through.
    pair_args: wgpu::Buffer,
    pair_args_bind_group: wgpu::BindGroup,
    /// The reach buffer when no skin cache publishes one: never asks.
    no_skin_reach: wgpu::Buffer,
}

/// The entry points of `shadow_dirty.wgsl`, in the order they run.
const STAGES: [&str; 7] = [
    "casters", "detect", "faces", "pairs", "touch", "reach", "finish",
];
/// The stage that binds `pair_args` to write it.
const PAIRS: usize = 3;

/// How many workgroups a stage takes.
enum Groups {
    Count(u32),
    /// The arguments at this offset of `pair_args`.
    Pairs(u64),
}

impl ShadowDirtyPass {
    /// Creates the dirty-face detector over the lights plugin's shared dirty
    /// buffers and atlas control channel.
    pub fn new(
        device: &wgpu::Device,
        light_dirty_buf: Arc<wgpu::Buffer>,
        dirty_buffers: helio_light_api::ShadowDirtyBuffers,
        control: helio_light_api::ShadowAtlasControl,
    ) -> Self {
        // ── Shader ────────────────────────────────────────────────────────────
        let shader = helio_core::shader::module_with(
            device,
            "ShadowDirty Shader",
            helio_core::include_wgsl!("../shaders/shadow_dirty.wgsl"),
            &[
                helio_light_api::SHADOW_ATLAS_SNIPPET,
                helio_mesh_api::DRAW_ROWS_SNIPPET,
                helio_mesh_api::SKINNING_SNIPPET,
                helio_mesh_api::SKIN_REACH_SNIPPET,
                helio_mesh_api::FRUSTUM_SNIPPET,
                helio_mesh_api::SHADOW_PAGES_SNIPPET,
                helio_frame_api::rays::stream::SNIPPET,
            ],
        );

        // ── Bind Group Layout ─────────────────────────────────────────────────
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ShadowDirty BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 0: instances (read-only storage)
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 1: movable_draws (read-only storage)
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 2: prev_positions (read-write storage)
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 3: shadow_mats (read-only storage)
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 4: face_dirty (read-write storage, atomic)
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 5: face_geom_count (read-write storage)
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 6: uniforms
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 7: per-caster light dirty flags from ShadowMatrixPass
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 9: Object Batch's GPU counts (movable caster count at word 2)
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 10: the movable count the last dispatch saw
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 12: movable draws that changed this frame
                wgpu::BindGroupLayoutEntry {
                    binding: 12,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 13: how many of them
                wgpu::BindGroupLayoutEntry {
                    binding: 13,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 14: the skin cache's instance table (skinned casters' poses)
                wgpu::BindGroupLayoutEntry {
                    binding: 14,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 16: the skinned casters a shadow can reach
                wgpu::BindGroupLayoutEntry {
                    binding: 16,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 11: per-face dirty page masks
                wgpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        // ── Pipeline ──────────────────────────────────────────────────────────
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ShadowDirty PL"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        // `pairs` alone binds the dispatch arguments: a dispatch may not bind
        // for writing what it is sized by.
        let pair_args_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ShadowDirty Pairs BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pairs_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ShadowDirty Pairs PL"),
            bind_group_layouts: &[Some(&bgl), Some(&pair_args_bgl)],
            immediate_size: 0,
        });

        let pipelines = std::array::from_fn(|stage| {
            let entry_point = STAGES[stage];
            helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(entry_point),
                    layout: Some(if stage == PAIRS { &pairs_pl } else { &pl }),
                    module: &shader,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        });

        // ── Buffers ───────────────────────────────────────────────────────────

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ShadowDirty/Uniforms"),
            size: std::mem::size_of::<ShadowDirtyUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // prev_positions: one vec4f per movable draw slot.
        // MAX_SHADOW_FACES is a safe upper bound — scenes rarely have
        // more than a few dozen movable shadow casters.
        let prev_positions_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ShadowDirty/PrevPositions"),
            size: (MAX_SHADOW_FACES * 32) as u64, // 256 × vec4f
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Starts at u32::MAX, which no live count equals: the first dispatch
        // dirties every face.
        let last_movable_count_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("ShadowDirty/LastMovableCount"),
                contents: &u32::MAX.to_le_bytes(),
                usage: wgpu::BufferUsages::STORAGE,
            },
        );

        let face_dirty_buf = dirty_buffers.face_dirty;
        let face_geom_count_buf = dirty_buffers.face_geom_count;
        let face_pages_buf = dirty_buffers.face_pages;

        // One `Changed` (48 bytes) per movable draw slot; grown with the draw
        // capacity in `execute`.
        let changed_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ShadowDirty/Changed"),
            size: (MAX_SHADOW_FACES * CHANGED_BYTES) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let changed_count_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ShadowDirty/ChangedCount"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let pair_args = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ShadowDirty/PairArgs"),
            size: 24,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        let pair_args_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ShadowDirty Pairs BG"),
            layout: &pair_args_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: pair_args.as_entire_binding(),
            }],
        });

        let (decls, ports) = ShadowDirtyPorts::declared(Vec::new());
        Self {
            decls,
            ports,
            pipelines,
            changed_buf,
            changed_count_buf,
            pair_args,
            pair_args_bind_group,
            no_skin_reach: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ShadowDirty/NoSkinReach"),
                size: (std::mem::size_of::<helio_mesh_api::SkinReachHeader>()
                    + std::mem::size_of::<helio_mesh_api::SkinReachEntry>())
                    as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            bgl,
            uniform_buf,
            prev_positions_buf,
            last_movable_count_buf,
            face_dirty_buf,
            face_geom_count_buf,
            face_pages_buf,
            late_movable_count: 0,
            light_dirty_buf,
            control,
            bind_group: None,
            bind_group_key: None,
        }
    }
}

// ── RenderPass impl ───────────────────────────────────────────────────────────

impl RenderPass for ShadowDirtyPass {
    fn name(&self) -> &'static str {
        "ShadowDirty"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish_buffer(self.ports.dirty, &self.face_dirty_buf);
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        helio_core::cpu_scope!("ShadowDirty: execute");
        let batch = ctx.value(self.ports.batch);
        // Publish caster generation and translucency hints before `ShadowAtlasPass` schedules.
        self.control
            .set_static_generation(batch.shadow_static_generation);
        self.control
            .set_has_transmissive(batch.readback_shadow_transmissive_draw_count > 0);
        self.control
            .set_spread_capable(batch.shadow_static_draws().0 > 0);
        if batch.structure_changed {
            self.control.notify_casters_changed();
        }

        // Every movable draw the batch can produce this frame; the live count
        // is read on the GPU.
        let draw_capacity = batch.group_capacity;
        let spaces = ctx.buffer(self.ports.spaces);
        let required = u64::from(draw_capacity.max(1)) * 32;
        if required > self.prev_positions_buf.size() {
            self.prev_positions_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Shadow draw history"),
                size: required.next_power_of_two(),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.bind_group_key = None;
        }
        let changed_required = (u64::from(draw_capacity.max(1)) + 1) * CHANGED_BYTES as u64;
        if changed_required > self.changed_buf.size() {
            self.changed_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ShadowDirty/Changed"),
                size: changed_required.next_power_of_two(),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            self.bind_group_key = None;
        }
        let shadow_data = ctx.value(self.ports.views);
        let face_count = shadow_data.shadow_count;

        if face_count == 0 {
            return Ok(());
        }
        // The live movable caster count, and whether it changed, are GPU-only:
        // see `last_movable_count_buf`.
        let (count, on_gpu) = batch.shadow_movable_draws();
        let late_count_changed =
            late_count_changed(&mut self.late_movable_count, count, on_gpu.is_some());
        ctx.write_buffer(
            &self.uniform_buf,
            0,
            bytemuck::bytes_of(&ShadowDirtyUniforms {
                face_count: face_count.min(MAX_SHADOW_FACES as u32),
                pages: u32::from(shadow_data.budget.page_invalidation),
                late_count_changed: u32::from(late_count_changed),
                _pad: 0,
            }),
        );
        let matrices = shadow_data
            .desired_matrices
            .as_ref()
            .unwrap_or(&shadow_data.shadow_matrices);

        // Skinned casters' poses (one zero row without skinned meshes).
        let skin_rows = ctx.buffer(self.ports.skin_rows);
        // The skin cache asks which skinned casters a shadow can reach. This
        // pass writes it, so without one it has a buffer of its own.
        let skin_reach = ctx
            .rows(self.ports.skin_reach)
            .map_or_else(|| self.no_skin_reach.clone(), |handle| handle.buffer);

        // ── Lazy bind group rebuild on GrowableBuffer reallocation ─────────────
        let key = [
            batch.instances.clone(),
            batch.shadow_movable_indirect.clone(),
            matrices.clone(),
            (*self.light_dirty_buf).clone(),
            spaces.clone(),
            batch.draw_counts_gpu.clone(),
            self.changed_buf.clone(),
            skin_rows.clone(),
            skin_reach.clone(),
        ];

        if self.bind_group_key.as_ref() != Some(&key) {
            helio_core::cpu_scope!("ShadowDirty: rebuild bind group");
            self.bind_group = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ShadowDirty BG"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: spaces.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: skin_rows.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 16,
                        resource: skin_reach.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: batch.instances.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: batch.shadow_movable_indirect.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.prev_positions_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: matrices.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.face_dirty_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.face_geom_count_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: self.light_dirty_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: batch.draw_counts_gpu.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: self.last_movable_count_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: self.face_pages_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: self.changed_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: self.changed_count_buf.as_entire_binding(),
                    },
                ],
            }));
            self.bind_group_key = Some(key);
        }

        let bg = self.bind_group.as_ref().unwrap();

        // Reset the complete output arrays before dispatch. Doing this as
        // encoder commands avoids the cross-workgroup race that occurs when
        // invocation zero clears storage while other workgroups write it.
        let mut cmds = ctx.graphics_cmds();
        // Pending dirty bits survive until ShadowPass services their tile.

        // Dispatch enough threads to cover every movable draw the batch can
        // produce; threads past this frame's live count return at once.
        // At least one thread, so a change to an empty movable set still
        // passes through the force-dirty path.
        let draw_groups = draw_capacity.max(1).div_ceil(WORKGROUP_SIZE);
        let face_groups = face_count.div_ceil(WORKGROUP_SIZE).max(1);
        let caster_groups = face_count.div_ceil(6).div_ceil(WORKGROUP_SIZE).max(1);

        // The changed-draw list starts empty each frame.
        cmds.clear_buffer(&self.changed_count_buf, 0, None);
        // The listed casters too (`SkinReachHeader::count`); the head's
        // `enabled` is the skin cache's.
        cmds.clear_buffer(&skin_reach, 4, Some(4));
        ctx.begin_gpu_scope(&mut cmds, "Shadow Dirty: detect");
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ShadowDirty"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, bg, &[]);
            // Dispatches in one pass run in order with their storage writes
            // visible to the next.
            let groups = [
                Groups::Count(caster_groups),
                Groups::Count(draw_groups),
                Groups::Count(face_groups),
                Groups::Count(1),
                Groups::Pairs(0),
                Groups::Pairs(12),
                Groups::Count(1),
            ];
            for (stage, (pipeline, groups)) in self.pipelines.iter().zip(groups).enumerate() {
                pass.set_pipeline(pipeline);
                if stage == PAIRS {
                    pass.set_bind_group(1, &self.pair_args_bind_group, &[]);
                }
                match groups {
                    Groups::Count(groups) => pass.dispatch_workgroups(groups, 1, 1),
                    Groups::Pairs(at) => pass.dispatch_workgroups_indirect(&self.pair_args, at),
                }
            }
        }
        ctx.end_gpu_scope(&mut cmds, "Shadow Dirty: detect");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::late_count_changed;

    #[test]
    fn a_late_caster_count_dirties_the_faces_once_it_changes() {
        let mut last = 0;
        for (count, changed) in [(0, false), (2, true), (2, false), (1, true), (0, true)] {
            assert_eq!(
                late_count_changed(&mut last, count, false),
                changed,
                "{count}"
            );
        }
        // The GPU's own count is never late.
        for count in [3, 4, 0] {
            assert!(!late_count_changed(&mut last, count, true));
        }
    }

    /// The pass's shader resolves and validates with the snippets it is
    /// built with (`ShadowDirtyPass::new`).
    #[test]
    fn the_shadow_dirty_shader_validates() {
        let source = helio_core::shader::resolve_with(
            include_str!("../shaders/shadow_dirty.wgsl"),
            &[
                helio_light_api::SHADOW_ATLAS_SNIPPET,
                helio_mesh_api::DRAW_ROWS_SNIPPET,
                helio_mesh_api::SKINNING_SNIPPET,
                helio_mesh_api::SKIN_REACH_SNIPPET,
                helio_mesh_api::FRUSTUM_SNIPPET,
                helio_mesh_api::SHADOW_PAGES_SNIPPET,
                helio_frame_api::rays::stream::SNIPPET,
            ],
        );
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
        // The reach buffer's layout is the api's rows.
        let size = |name: &str| {
            module.types.iter().find_map(|(_, ty)| match ty.inner {
                naga::TypeInner::Struct { span, .. } if ty.name.as_deref() == Some(name) => {
                    Some(span as usize)
                }
                _ => None,
            })
        };
        assert_eq!(
            size("SkinReachEntry"),
            Some(std::mem::size_of::<helio_mesh_api::SkinReachEntry>())
        );
        let entries_at = module.types.iter().find_map(|(_, ty)| match &ty.inner {
            naga::TypeInner::Struct { members, .. } if ty.name.as_deref() == Some("SkinReach") => {
                members
                    .iter()
                    .find(|m| m.name.as_deref() == Some("entries"))
                    .map(|m| m.offset as usize)
            }
            _ => None,
        });
        assert_eq!(
            entries_at,
            Some(std::mem::size_of::<helio_mesh_api::SkinReachHeader>())
        );
    }
}
