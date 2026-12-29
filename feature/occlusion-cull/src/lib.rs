//! Hi-Z occlusion-culling and visible-range compaction pass.
//!
//! Runs AFTER IndirectDispatchPass (frustum cull) each frame, using the PREVIOUS
//! frame's Hi-Z pyramid (temporal approach). One workgroup per draw-call group
//! cooperatively Hi-Z-tests each instance that already survived frustum culling
//! (read from `compacted_indices`) and compacts real survivors into
//! `compacted_indices_2`, updating the source indirect instance counts. A
//! second GPU dispatch packs non-empty indirect draw records inside each
//! material range and writes survivor counts for indirect-count rendering.
//!
//! The first frame that actually has live instances has no Hi-Z pyramid yet,
//! so instead of testing anything it copies `compacted_indices` straight
//! through to `compacted_indices_2` unchanged (see `hiz_warmed_up`'s doc for
//! why this is gated on "first frame with real instances", not `frame_num ==
//! 0` -- the two are not the same frame). Bind-group is rebuilt lazily when
//! buffer pointers change (e.g. scene grows).

use std::sync::Arc;

pub mod feature;
pub use feature::MeshCulling;
mod portal_occurrences;
mod recover;
pub use portal_occurrences::{PortalOccurrencePass, PortalOccurrencePorts};
pub use recover::{OcclusionRecoverPass, RecoverPorts, RECOVER_HIZ};

use bytemuck::{Pod, Zeroable};
use helio_core::frame_values::{fold_depth_draws, COORDINATE_SPACES, DEPTH_DRAW_SIGNATURE};
use helio_core::graph::ports::{Access, Buffer, Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_frame_api::depth::{HIZ, HIZ_SAMPLER};

use helio_mesh_api::{CulledBatchFrameData, DrawSegments, ObjectBatchFrameData};
use helio_mesh_api::{DrawSegment, ShadingBucket};
use helio_pass_indirect_dispatch::{IndirectDispatchFrameData, INDIRECT_DISPATCH};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CullParams {
    screen_width: u32,
    screen_height: u32,
    /// Rows `draw_calls` holds; the dispatch itself covers the live groups.
    draw_capacity: u32,
    hiz_mip_count: u32,
    /// Baked PVS grid (`occlusion_cull.wgsl` documents the layout); 0 = none.
    pvs_available: u32,
    pvs_grid: [u32; 3],
    pvs_min: [f32; 3],
    pvs_cell_size: f32,
    /// u32 words per source cell: the baker's u64 words × 2.
    pvs_words_per_cell: u32,
    /// What the pyramid hides is tested again (`recover`).
    two_pass: u32,
    _pad: [u32; 2],
}

/// The baked PVS grid shape last uploaded, and the bitfield it came from.
#[derive(Clone, Copy, PartialEq)]
struct PvsGrid {
    grid: [u32; 3],
    min: [f32; 3],
    cell_size: f32,
    words_per_cell: u32,
    /// Identity of the baked bitfield (address, length): re-upload on change.
    source: (usize, usize),
}

/// Below this many instances, `compacted_indices_2_buf` still allocates at
/// this floor -- matches `ObjectBatchPass`'s own `MIN_SCRATCH_CAPACITY` idiom.
const MIN_CAPACITY: u32 = 256;

/// Smallest draw segment, in indirect records.
const MIN_SEGMENT_CAPACITY: u32 = 64;
/// A material key absent from the range tables this many frames loses its
/// segment. Editing a material graph makes a new key, so keys must expire.
const SEGMENT_EVICT_FRAMES: u64 = 300;

/// The occlusion cull's ports.
#[derive(Clone, Copy)]
pub struct OcclusionPorts {
    batch: Port<Value<ObjectBatchFrameData>>,
    dispatch: Port<Value<IndirectDispatchFrameData>>,
    spaces: Port<Buffer>,
    hiz: Port<Texture>,
    hiz_sampler: Port<Value<wgpu::Sampler>>,
    /// The baked potentially-visible set, when a bake published one.
    pvs: Opt<Value<Arc<helio_bake_api::BakedPvsData>>>,
    culled: Port<Value<CulledBatchFrameData>>,
    signature: Port<Value<u64>>,
    rejected: Port<Value<recover::Rejected>>,
}

impl Ports for OcclusionPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            batch: io.read("object_batch", helio_mesh_api::OBJECT_BATCH),
            dispatch: io.read("indirect_dispatch", INDIRECT_DISPATCH),
            spaces: io.host(COORDINATE_SPACES.name, COORDINATE_SPACES),
            hiz: io.read("hiz", HIZ),
            hiz_sampler: io.read("hiz_sampler", HIZ_SAMPLER),
            pvs: io.maybe("baked_pvs", helio_bake_api::BAKED_PVS),
            culled: io.publish("culled_batch", helio_mesh_api::CULLED_BATCH),
            signature: io.contribute("depth_draw_signature", DEPTH_DRAW_SIGNATURE, Access::Cpu),
            rejected: io.publish("occlusion_rejected", recover::REJECTED),
        }
    }
}

/// `compact_ranges.wgsl`'s `RangeCapacity`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct RangeCompactParams {
    pub slots: u32,
    pub bucket: u32,
    pub segment_count: u32,
    pub _pad: u32,
}

/// The range compaction (`compact_ranges.wgsl`): packs the visible indirect
/// records of each material range and appends them to their key's draw
/// segment. The occlusion cull runs it over the culled draws, the portal
/// occurrences over theirs.
pub(crate) struct RangeCompaction {
    pub layout: wgpu::BindGroupLayout,
    pub pipeline: helio_core::shader::DeferredCompute,
    /// Three `RangeCompactParams`, one per bucket, 256 bytes apart (bound
    /// with a dynamic offset).
    pub params: wgpu::Buffer,
}

impl RangeCompaction {
    pub fn new(device: &wgpu::Device, label: &'static str) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                storage_layout_entry(0, true),
                storage_layout_entry(1, false),
                storage_layout_entry(2, true),
                storage_layout_entry(3, true),
                storage_layout_entry(4, true),
                storage_layout_entry(5, true),
                storage_layout_entry(6, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_layout_entry(8, true),
                storage_layout_entry(9, false),
                storage_layout_entry(10, false),
            ],
        });
        let shader = helio_core::shader::module_with(
            device,
            "RangeCompaction Shader",
            helio_core::include_wgsl!("../shaders/compact_ranges.wgsl"),
            &[],
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("compact_ranges"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: 768,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            layout,
            pipeline,
            params,
        }
    }

    /// The group over `buffers`: the source records, the compacted records,
    /// the batch's range counts and its three range tables, the per-range
    /// counts, the segment table, the segments' records and their counts.
    pub fn bind_group<'g>(
        &self,
        device: &wgpu::Device,
        cache: &'g mut helio_core::CachedBindGroup,
        buffers: [&wgpu::Buffer; 10],
    ) -> &'g wgpu::BindGroup {
        let [source, compacted, range_counts, opaque, transparent, forward, draw_counts, table, segment_indirect, segment_counts] =
            buffers;
        cache.get_or_create(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("RangeCompaction BG"),
                layout: &self.layout,
                entries: &[
                    buffer_entry(0, source),
                    buffer_entry(1, compacted),
                    buffer_entry(2, range_counts),
                    buffer_entry(3, opaque),
                    buffer_entry(4, transparent),
                    buffer_entry(5, forward),
                    buffer_entry(6, draw_counts),
                    uniform_range_entry(
                        7,
                        &self.params,
                        std::mem::size_of::<RangeCompactParams>() as u64,
                    ),
                    buffer_entry(8, table),
                    buffer_entry(9, segment_indirect),
                    buffer_entry(10, segment_counts),
                ],
            },
        )
    }
}

/// `compact_ranges.wgsl`'s `Segment`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSegment {
    material_class: u32,
    graph_hash_lo: u32,
    graph_hash_hi: u32,
    bucket: u32,
    first: u32,
    capacity: u32,
    _pad: [u32; 2],
}

/// Room for a key with `groups` draw groups before culling: twice that,
/// rounded up, so a key grows a while before its segment must.
fn segment_capacity(groups: u32) -> u32 {
    groups
        .saturating_mul(2)
        .next_power_of_two()
        .max(MIN_SEGMENT_CAPACITY)
}

/// The material keys that have draw segments, and where each segment lies.
#[derive(Default)]
struct SegmentKeys {
    segments: Vec<DrawSegment>,
    /// Frame each segment's key was last in the range tables.
    last_seen: Vec<u64>,
    frame: u64,
}

type RangeTuple = (u32, u64, u32, u32);

impl SegmentKeys {
    /// Adds the keys in this frame's (read-back) range tables, grows segments
    /// they outgrew and drops keys unseen for `SEGMENT_EVICT_FRAMES`. Returns
    /// whether any segment moved, so the table is re-uploaded only then and
    /// unchanged frames record the same commands.
    fn observe(&mut self, tables: [(ShadingBucket, &[RangeTuple]); 3]) -> bool {
        self.frame += 1;

        // A key's groups before culling bound its survivors. One key can span
        // several ranges, so sum them.
        let mut groups: Vec<((u32, u64, ShadingBucket), u32)> = Vec::new();
        for (bucket, ranges) in tables {
            for &(class, hash, _start, count) in ranges {
                let key = (class, hash, bucket);
                match groups.iter_mut().find(|(k, _)| *k == key) {
                    Some((_, total)) => *total += count,
                    None => groups.push((key, count)),
                }
            }
        }

        let mut changed = false;
        for (key, count) in groups {
            let existing = self
                .segments
                .iter()
                .position(|s| (s.material_class, s.graph_hash, s.bucket) == key);
            match existing {
                Some(index) => {
                    self.last_seen[index] = self.frame;
                    if count > self.segments[index].capacity {
                        self.segments[index].capacity = segment_capacity(count);
                        changed = true;
                    }
                }
                None => {
                    self.segments.push(DrawSegment {
                        material_class: key.0,
                        graph_hash: key.1,
                        bucket: key.2,
                        first: 0,
                        capacity: segment_capacity(count),
                    });
                    self.last_seen.push(self.frame);
                    changed = true;
                }
            }
        }
        let frame = self.frame;
        let live = |seen: &u64| frame - seen <= SEGMENT_EVICT_FRAMES;
        let mut keep = self
            .last_seen
            .iter()
            .map(live)
            .collect::<Vec<_>>()
            .into_iter();
        let before = self.segments.len();
        self.segments.retain(|_| keep.next().unwrap());
        self.last_seen.retain(live);
        changed |= self.segments.len() != before;

        if changed {
            let mut first = 0u32;
            for segment in &mut self.segments {
                segment.first = first;
                first += segment.capacity;
            }
        }
        changed
    }

    /// Indirect records all segments take.
    fn records(&self) -> u32 {
        self.segments.last().map_or(0, |s| s.first + s.capacity)
    }
}

/// Per-material draw segments (see `helio_mesh_api::DrawSegments`): the
/// keys, the table's GPU copy, and the buffers range compaction fills.
struct SegmentTable {
    keys: SegmentKeys,
    /// `GpuSegment` rows; sized to a power of two of segments.
    table_buf: wgpu::Buffer,
    indirect_buf: wgpu::Buffer,
    counts_buf: wgpu::Buffer,
    /// Indirect records `indirect_buf` holds.
    record_capacity: u32,
    /// Whether draws can read `counts_buf` (`MULTI_DRAW_INDIRECT_COUNT`).
    counts_supported: bool,
    /// Bumped whenever the table changes.
    generation: u64,
    /// The keys' segments as published, shared until the table changes.
    published: Arc<[DrawSegment]>,
}

impl SegmentTable {
    fn new(device: &wgpu::Device) -> Self {
        Self {
            keys: SegmentKeys::default(),
            table_buf: create_segment_buf(device, "OcclusionCull Segment Table", 32, false),
            indirect_buf: create_segment_buf(device, "OcclusionCull Segment Indirect", 20, true),
            counts_buf: create_segment_buf(device, "OcclusionCull Segment Counts", 4, true),
            record_capacity: 1,
            counts_supported: false,
            generation: 0,
            published: Arc::default(),
        }
    }

    fn segments(&self) -> &[DrawSegment] {
        &self.keys.segments
    }

    /// What draws and compacting passes take for this frame.
    fn published(&self) -> DrawSegments {
        DrawSegments {
            indirect: self.indirect_buf.clone(),
            counts: self.counts_supported.then(|| self.counts_buf.clone()),
            segments: self.published.clone(),
            table: self.table_buf.clone(),
        }
    }

    /// Follows `batch`'s range tables (see [`SegmentKeys::observe`]) and
    /// uploads the table when it changed.
    fn update(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, batch: &ObjectBatchFrameData) {
        self.counts_supported = batch.draw_counts.is_some();
        let changed = self.keys.observe([
            (ShadingBucket::Opaque, &batch.opaque_ranges[..]),
            (ShadingBucket::Transparent, &batch.transparent_ranges[..]),
            (ShadingBucket::Forward, &batch.forward_ranges[..]),
        ]);
        if !changed {
            return;
        }
        self.generation += 1;
        self.published = self.keys.segments.as_slice().into();

        let records = self.keys.records();
        if records > self.record_capacity {
            self.record_capacity = records.next_power_of_two();
            self.indirect_buf = create_segment_buf(
                device,
                "OcclusionCull Segment Indirect",
                self.record_capacity as u64 * 20,
                true,
            );
        }
        let count_bytes = (self.keys.segments.len().max(1) as u64 * 4).next_power_of_two();
        if count_bytes > self.counts_buf.size() {
            self.counts_buf =
                create_segment_buf(device, "OcclusionCull Segment Counts", count_bytes, true);
        }
        let rows: Vec<GpuSegment> = self
            .keys
            .segments
            .iter()
            .map(|s| GpuSegment {
                material_class: s.material_class,
                graph_hash_lo: s.graph_hash as u32,
                graph_hash_hi: (s.graph_hash >> 32) as u32,
                bucket: s.bucket as u32,
                first: s.first,
                capacity: s.capacity,
                _pad: [0; 2],
            })
            .collect();
        let table_bytes = (rows.len().max(1) as u64 * 32).next_power_of_two();
        if table_bytes > self.table_buf.size() {
            self.table_buf =
                create_segment_buf(device, "OcclusionCull Segment Table", table_bytes, false);
        }
        if !rows.is_empty() {
            queue.write_buffer(&self.table_buf, 0, bytemuck::cast_slice(&rows));
        }
    }
}

fn create_segment_buf(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    indirect: bool,
) -> wgpu::Buffer {
    let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    if indirect {
        usage |= wgpu::BufferUsages::INDIRECT;
    }
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(32),
        usage,
        mapped_at_creation: false,
    })
}

/// One of the entry points of `occlusion_cull.wgsl`, and the group they share the shape of.
pub(crate) struct CullProgram {
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    group: helio_core::CachedBindGroup,
}

/// What [`CullProgram`] binds.
pub(crate) struct CullInputs<'a> {
    pub camera: &'a wgpu::Buffer,
    pub params: &'a wgpu::Buffer,
    pub instances: &'a wgpu::Buffer,
    pub draw_calls: &'a wgpu::Buffer,
    pub hiz: &'a wgpu::TextureView,
    pub sampler: &'a wgpu::Sampler,
    pub indirect: &'a wgpu::Buffer,
    pub pvs: &'a wgpu::Buffer,
    pub stats: &'a wgpu::Buffer,
    pub frustum_survivors: &'a wgpu::Buffer,
    pub survivors: &'a wgpu::Buffer,
    pub spaces: &'a wgpu::Buffer,
    pub rejected: &'a recover::Rejected,
}

impl CullProgram {
    pub fn new(device: &wgpu::Device, stats: &helio_core::FrameStats, entry: &str) -> Self {
        let shader = helio_core::shader::module_with(
            device,
            "OcclusionCull Shader",
            helio_core::include_wgsl!("../shaders/occlusion_cull.wgsl"),
            &[helio_mesh_api::DRAW_ROWS_SNIPPET],
        );

        // Bind group layout must match occlusion_cull.wgsl binding declarations.
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("OcclusionCull BGL"),
            entries: &[
                // 0: Camera storage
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
                // 1: CullParams uniform
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 2: GpuInstanceData[] (read-only)
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 3: GpuDrawCall[] (read-only) — for mapping draw index → first instance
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
                // 4: Hi-Z texture
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // 5: Hi-Z sampler (non-filtering, nearest)
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
                // 6: indirect draw buffer (read + write, u32 raw view)
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 7: Baked PVS bitfield (read-only storage)
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 9: the frame stats (read_write, atomic counters)
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 10: compacted_indices (read-only) — frustum-stage survivors
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 11: compacted_indices_2 (read_write) — final surviving set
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
                // 13, 14: what the first test hid, and the draws found of it (read_write)
                storage_layout_entry(13, false),
                storage_layout_entry(14, false),
                // 12: coordinate_spaces (read-only) — see occlusion_cull.wgsl
                wgpu::BindGroupLayoutEntry {
                    binding: 12,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("OcclusionCull PL"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        use helio_core::stats::{DRAW_CALLS, INSTANCES, VERTICES};
        use helio_mesh_api::stats as mesh;
        let constants = stats.slot_constants(&[
            ("STAT_BATCHES_OCCLUDED", mesh::BATCHES_OCCLUDED),
            ("STAT_DRAWS", mesh::DRAWS),
            ("STAT_DRAW_CALLS", DRAW_CALLS),
            ("STAT_VERTICES", VERTICES),
            ("STAT_INSTANCES", INSTANCES),
        ]);
        let pipeline = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("OcclusionCull Pipeline"),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                cache: None,
            },
        );
        Self {
            layout: bgl,
            pipeline,
            group: Default::default(),
        }
    }

    /// One workgroup for each live draw-call group, counted on the GPU this frame.
    pub fn dispatch(
        &mut self,
        ctx: &mut PassContext,
        batch: &ObjectBatchFrameData,
        of: &CullInputs,
        label: &str,
    ) {
        let texture = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let group = self.group.get_or_create(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("OcclusionCull BG"),
                layout: &self.layout,
                entries: &[
                    buffer_entry(0, of.camera),
                    buffer_entry(1, of.params),
                    buffer_entry(2, of.instances),
                    buffer_entry(3, of.draw_calls),
                    texture(4, of.hiz),
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(of.sampler),
                    },
                    buffer_entry(6, of.indirect),
                    buffer_entry(7, of.pvs),
                    buffer_entry(9, of.stats),
                    buffer_entry(10, of.frustum_survivors),
                    buffer_entry(11, of.survivors),
                    buffer_entry(12, of.spaces),
                    buffer_entry(13, &of.rejected.instances),
                    buffer_entry(14, &of.rejected.draws),
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups_indirect(
            &batch.group_dispatch.buffer,
            batch.group_dispatch.offset,
        );
    }
}

pub struct OcclusionCullPass {
    program: CullProgram,
    range_compaction: RangeCompaction,
    range_compact_group: helio_core::CachedBindGroup,
    segments: SegmentTable,
    cull_params_buf: wgpu::Buffer,
    decls: Vec<PortDecl>,
    ports: OcclusionPorts,
    /// The frame stats' counters (`FrameStats::buffer`) its shader adds to.
    stats_buf: wgpu::Buffer,
    /// This pass's own output -- no longer a central `GpuScene` field (see
    /// `CulledBatchFrameData`'s doc, now in this crate): final (frustum +
    /// occlusion) surviving instance slots, one `u32` per live instance
    /// (worst case).
    compacted_indices_2_buf: wgpu::Buffer,
    /// Packed indirect records consumed by render passes after occlusion.
    compacted_indirect_buf: wgpu::Buffer,
    instance_capacity: u32,

    /// The baked PVS bitfield on the GPU (Helio#256), uploaded once per bake
    /// from the `baked_pvs` frame input. Four zero bytes when none is baked
    /// (`pvs_available = 0` then keeps the shader from reading it).
    pvs_buf: wgpu::Buffer,
    pvs_grid: Option<PvsGrid>,

    /// What the test hides, for [`OcclusionRecoverPass`].
    rejected: recover::Rejected,
    /// Whether the graph has that pass and the draw of what it finds.
    recovery: helio_mesh_api::Recovery,
    /// True once this pass has actually run its real Hi-Z test against a
    /// depth buffer built from a frame that drew real geometry. `frame_num
    /// == 0` is NOT an equivalent condition. The dispatches follow the GPU's
    /// live group count, but only `ObjectBatchPass`'s async readback tells
    /// the CPU that instances exist, frames later, so the bypass below runs
    /// until `batch.readback_instance_count` is non-zero: by then the frames
    /// the readback describes have drawn real geometry into depth.
    ///
    /// History: this pass used to early-out while the read-back draw count
    /// was 0, which on frame 0 it always is. The bypass then never executed,
    /// `compacted_indices_2_buf` stays zeroed, and the very first real
    /// dispatch (frame 1) Hi-Z-tests against a pyramid built from frame 0's
    /// EMPTY depth buffer (nothing was drawn, so nothing was written to
    /// it) -- in reversed-Z that background clears to 0.0/far, so every
    /// real object's near-depth reads as "closer than the empty
    /// background" and gets marked occluded. Occlusion culling mutates
    /// `indirect_dispatch.indirect` in place, so that zeroes every
    /// instance count; the next frame's depth buffer is then ALSO empty
    /// (nothing drew), and the cycle never recovers -- a permanent
    /// deadlock, not a one-frame glitch. Gating the bypass on "have I ever
    /// dispatched a real test" instead of "is this frame_num 0" fixes it:
    /// the bypass now runs on whichever frame is actually first to see
    /// `draw_count > 0`, guaranteeing real geometry lands in depth before
    /// Hi-Z testing ever reads from it.
    hiz_warmed_up: bool,
    /// A single-phase temporal query is valid only against unchanged inputs.
    /// Moving views need current-depth recovery before history may reject them.
    history_inputs: Option<(u64, u64, u64, u32, u32)>,
    screen_width: u32,
    screen_height: u32,
}

impl OcclusionCullPass {
    /// Create the occlusion-cull pass.
    ///
    /// The HiZ pyramid and its sampler are the pass's `hiz` and
    /// `hiz_sampler` inputs.
    pub fn new(
        device: &wgpu::Device,
        screen_width: u32,
        screen_height: u32,
        stats: &helio_core::FrameStats,
    ) -> Self {
        let cull_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("OcclusionCull CullParams"),
            size: std::mem::size_of::<CullParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let pvs_buf = create_pvs_buf(device, 4);

        let program = CullProgram::new(device, stats, "main");
        let compacted_indices_2_buf = create_compacted_indices_2_buf(device, MIN_CAPACITY);
        let compacted_indirect_buf = create_compacted_indirect_buf(device, MIN_CAPACITY);

        let (decls, ports) = OcclusionPorts::declared(Vec::new());
        Self {
            decls,
            ports,
            program,
            range_compaction: RangeCompaction::new(device, "OcclusionCull RangeCompaction"),
            range_compact_group: helio_core::CachedBindGroup::default(),
            segments: SegmentTable::new(device),
            cull_params_buf,
            stats_buf: stats.buffer().clone(),
            compacted_indices_2_buf,
            compacted_indirect_buf,
            instance_capacity: MIN_CAPACITY,
            pvs_buf,
            pvs_grid: None,
            rejected: recover::Rejected::new(device, MIN_CAPACITY, stats),
            recovery: Default::default(),
            hiz_warmed_up: false,
            history_inputs: None,
            screen_width,
            screen_height,
        }
    }

    /// Hides what last frame's depth hid in a moving view too, once `recovery` says that the graph
    /// makes up for it.
    pub fn with_recovery(mut self, recovery: helio_mesh_api::Recovery) -> Self {
        self.recovery = recovery;
        self
    }

    /// Grows `compacted_indices_2_buf` and `compacted_indirect_buf` to at
    /// least `capacity` rows (next-power-of-two, floor `MIN_CAPACITY`).
    /// Returns `true` if they reallocated (the caller must then rebuild the
    /// bind group).
    fn ensure_capacity(&mut self, device: &wgpu::Device, capacity: u32) -> bool {
        if capacity <= self.instance_capacity {
            return false;
        }
        self.instance_capacity = capacity.next_power_of_two().max(MIN_CAPACITY);
        self.compacted_indices_2_buf =
            create_compacted_indices_2_buf(device, self.instance_capacity);
        self.compacted_indirect_buf = create_compacted_indirect_buf(device, self.instance_capacity);
        self.rejected.fit(device, self.instance_capacity);
        true
    }

    fn record_range_compaction(
        &mut self,
        ctx: &mut PassContext,
        batch: &ObjectBatchFrameData,
        source_indirect: &wgpu::Buffer,
    ) {
        let mut cmds = ctx.graphics_cmds();
        // Every group the GPU can produce; the live count is GPU-only.
        let bytes = source_indirect
            .size()
            .min(self.compacted_indirect_buf.size());
        cmds.copy_buffer_to_buffer(source_indirect, 0, &self.compacted_indirect_buf, 0, bytes);

        // Legacy/test frames can have no GPU range slots; preserve the
        // copied list unchanged in that case.
        let slots = batch.range_slot_capacity;
        if slots == 0 {
            return;
        }
        let group = self
            .range_compaction
            .bind_group(
                &ctx.device,
                &mut self.range_compact_group,
                [
                    source_indirect,
                    &self.compacted_indirect_buf,
                    &batch.range_counts_gpu,
                    &batch.opaque_ranges_gpu,
                    &batch.transparent_ranges_gpu,
                    &batch.forward_ranges_gpu,
                    &batch.draw_counts_gpu,
                    &self.segments.table_buf,
                    &self.segments.indirect_buf,
                    &self.segments.counts_buf,
                ],
            )
            .clone();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("OcclusionCull RangeCompaction"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.range_compaction.pipeline);
        for bucket in 0..3u32 {
            pass.set_bind_group(0, &group, &[bucket * 256]);
            pass.dispatch_workgroups_indirect(&batch.range_counts_gpu, 16 + bucket as u64 * 12);
        }
    }

    /// Takes the frame's resolution after a resize: the cull's mip choice and
    /// footprint are in pixels of the pyramid, which the graph reallocates.
    fn follow_resize(&mut self, ctx: &PrepareContext) {
        if ctx.resize {
            self.set_screen_size(ctx.width.max(1), ctx.height.max(1));
        }
    }

    /// Update internal-resolution dimensions used by cull uniforms.
    pub fn set_screen_size(&mut self, width: u32, height: u32) {
        self.screen_width = width;
        self.screen_height = height;
    }

    /// Test-only observability for `set_screen_size`'s effect -- lets an
    /// integration test assert this pass's cull-uniform resolution actually
    /// tracks the graph's real resolution across a resize, instead of only
    /// being inferable indirectly from occlusion-test outcomes.
    pub fn screen_size(&self) -> (u32, u32) {
        (self.screen_width, self.screen_height)
    }

    /// Whether a baked PVS is currently uploaded and used by the cull.
    pub fn pvs_active(&self) -> bool {
        self.pvs_grid.is_some()
    }

    /// Follow the `baked_pvs` input: upload its bitfield when a bake
    /// arrives or changes, drop it when it goes away.
    fn sync_pvs(&mut self, ctx: &PrepareContext) {
        let baked = ctx.try_value(self.ports.pvs);
        let Some(pvs) = baked
            .filter(|pvs| pvs.cell_size > 0.0 && pvs.words_per_cell > 0 && !pvs.bits.is_empty())
        else {
            self.pvs_grid = None;
            return;
        };
        let grid = PvsGrid {
            grid: pvs.grid_dims,
            min: pvs.world_min,
            cell_size: pvs.cell_size,
            words_per_cell: pvs.words_per_cell * 2,
            source: (pvs.bits.as_ptr() as usize, pvs.bits.len()),
        };
        if self.pvs_grid == Some(grid) {
            return;
        }
        let bytes: &[u8] = bytemuck::cast_slice(&pvs.bits);
        if self.pvs_buf.size() < bytes.len() as u64 {
            self.pvs_buf = create_pvs_buf(ctx.device, bytes.len() as u64);
        }
        ctx.write_buffer(&self.pvs_buf, 0, bytes);
        self.pvs_grid = Some(grid);
    }
}

fn create_pvs_buf(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("OcclusionCull Baked PVS"),
        size: size.max(4).next_multiple_of(4),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_compacted_indices_2_buf(device: &wgpu::Device, capacity: u32) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("OcclusionCull CompactedIndices2"),
        size: (capacity as u64 * 4).max(4),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_compacted_indirect_buf(device: &wgpu::Device, capacity: u32) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("OcclusionCull CompactedIndirect"),
        size: (capacity as u64 * 20).max(20),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::INDIRECT
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub(crate) fn storage_layout_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(crate) fn buffer_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn uniform_range_entry(binding: u32, buffer: &wgpu::Buffer, size: u64) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset: 0,
            size: std::num::NonZeroU64::new(size),
        }),
    }
}

impl RenderPass for OcclusionCullPass {
    fn name(&self) -> &'static str {
        "OcclusionCull"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        // The source indirect records are refined by Hi-Z, then copied and
        // compacted into this pass's output buffer for downstream geometry.
        ports.publish(
            self.ports.culled,
            CulledBatchFrameData {
                indirect: self.compacted_indirect_buf.clone(),
                compacted_indices: self.compacted_indices_2_buf.clone(),
                segments: self.segments.published(),
            },
        );
        ports.publish(
            self.ports.rejected,
            recover::Rejected {
                pvs: self.pvs_buf.clone(),
                params: self.cull_params_buf.clone(),
                segment_counts: self.segments.counts_buf.clone(),
                ..self.rejected.clone()
            },
        );
        // Draws switch pipelines and offsets when the table changes, so
        // depth can change with it while nothing else does.
        let prior = if ports.read().written(self.ports.signature) {
            *ports.read().value(self.ports.signature)
        } else {
            0
        };
        ports.publish(
            self.ports.signature,
            fold_depth_draws(prior, self.segments.generation),
        );
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.follow_resize(ctx);

        let batch = ctx.value(self.ports.batch);
        let draw_capacity = batch.group_capacity;
        let range_slots = batch.range_slot_capacity;
        self.segments.update(ctx.device, ctx.queue, &batch);
        for bucket in 0..3u32 {
            let params = RangeCompactParams {
                slots: range_slots,
                bucket,
                segment_count: self.segments.segments().len() as u32,
                _pad: 0,
            };
            ctx.write_buffer(
                &self.range_compaction.params,
                bucket as u64 * 256,
                bytemuck::bytes_of(&params),
            );
        }
        // Sized for every group and instance the GPU can produce this frame:
        // the live counts only exist on the GPU.
        self.ensure_capacity(ctx.device, draw_capacity);

        // The PVS is optional: published by helio-bake's BakeInjectPass
        // only after a bake that included a PVS (`BakeConfig::with_pvs`).
        self.sync_pvs(ctx);
        let pvs = self.pvs_grid;
        let p = CullParams {
            screen_width: self.screen_width,
            screen_height: self.screen_height,
            draw_capacity,
            hiz_mip_count: mip_levels(self.screen_width, self.screen_height),
            pvs_available: pvs.is_some() as u32,
            pvs_grid: pvs.map_or([0; 3], |p| p.grid),
            pvs_min: pvs.map_or([0.0; 3], |p| p.min),
            pvs_cell_size: pvs.map_or(1.0, |p| p.cell_size),
            pvs_words_per_cell: pvs.map_or(0, |p| p.words_per_cell),
            two_pass: self.recovery.complete() as u32,
            _pad: [0; 2],
        };
        ctx.write_buffer(&self.cull_params_buf, 0, bytemuck::bytes_of(&p));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let batch = ctx.value(self.ports.batch);
        let indirect_dispatch = ctx.value(self.ports.dispatch);
        let coordinate_spaces = ctx.buffer(self.ports.spaces);
        // This frame's segments start empty: counts at zero, and records past
        // each count with zero `instance_count` for non-count draws.
        if !self.segments.segments().is_empty() {
            let mut cmds = ctx.graphics_cmds();
            cmds.clear_buffer(&self.segments.counts_buf, 0, None);
            cmds.clear_buffer(&self.segments.indirect_buf, 0, None);
        }
        let two_pass = self.recovery.complete();
        if two_pass {
            ctx.graphics_cmds()
                .clear_buffer(&self.rejected.draws, 0, None);
        }
        // Temporal Hi-Z: the first frame with real instances has no valid
        // pyramid yet (see `hiz_warmed_up`'s doc for why this is NOT the
        // same as `frame_num == 0`) — skip real occlusion testing, but
        // downstream draws always read `compacted_indices_2`, so pass the
        // frustum-culled list through unchanged instead of leaving it
        // stale/uninitialized.
        let inputs = (
            ctx.camera_generation,
            ctx.scene_signature,
            self.segments.generation,
            self.screen_width,
            self.screen_height,
        );
        let history_matches = self.history_inputs.replace(inputs) == Some(inputs);
        if !self.hiz_warmed_up || !(history_matches || two_pass) {
            // The live instance count is GPU-only: copy the whole list.
            let bytes = indirect_dispatch
                .compacted_indices
                .size()
                .min(self.compacted_indices_2_buf.size());
            ctx.graphics_cmds().copy_buffer_to_buffer(
                &indirect_dispatch.compacted_indices,
                0,
                &self.compacted_indices_2_buf,
                0,
                bytes,
            );
            // Only declare Hi-Z warmed up once the readback confirms real
            // instances -- that's what guarantees GBuffer has drawn real
            // geometry into depth, which is the one thing the next frame's
            // Hi-Z pyramid actually needs to be valid. Until then, stay
            // un-warmed and retry the bypass next frame instead of moving on
            // to a real test with nothing real backing it.
            if batch.readback_instance_count > 0 {
                self.hiz_warmed_up = true;
            }
            self.record_range_compaction(ctx, &batch, &indirect_dispatch.indirect);
            return Ok(());
        }

        let hiz = ctx.view(self.ports.hiz);
        let sampler = ctx.value(self.ports.hiz_sampler);
        self.program.dispatch(
            ctx,
            &batch,
            &CullInputs {
                camera: &ctx.camera.clone(),
                params: &self.cull_params_buf,
                instances: &batch.instances,
                draw_calls: &batch.draw_calls,
                hiz: &hiz,
                sampler: &sampler,
                indirect: &indirect_dispatch.indirect,
                pvs: &self.pvs_buf,
                stats: &self.stats_buf,
                frustum_survivors: &indirect_dispatch.compacted_indices,
                survivors: &self.compacted_indices_2_buf,
                spaces: &coordinate_spaces,
                rejected: &self.rejected,
            },
            "OcclusionCull",
        );
        self.record_range_compaction(ctx, &batch, &indirect_dispatch.indirect);
        Ok(())
    }
}

fn mip_levels(w: u32, h: u32) -> u32 {
    let max_dim = w.max(h);
    (u32::BITS - max_dim.leading_zeros()).max(1)
}

#[cfg(test)]
mod segment_tests {
    use super::{segment_capacity, SegmentKeys, ShadingBucket, SEGMENT_EVICT_FRAMES};

    fn observe(keys: &mut SegmentKeys, opaque: &[(u32, u64, u32, u32)]) -> bool {
        keys.observe([
            (ShadingBucket::Opaque, opaque),
            (ShadingBucket::Transparent, &[]),
            (ShadingBucket::Forward, &[]),
        ])
    }

    #[test]
    fn keys_sharing_ranges_get_one_segment_sized_for_their_sum() {
        let mut keys = SegmentKeys::default();
        // Class 7 spans two ranges; class 3 one.
        assert!(observe(
            &mut keys,
            &[(7, 1, 0, 40), (3, 0, 40, 5), (7, 1, 45, 30)]
        ));
        let segments = &keys.segments;
        assert_eq!(segments.len(), 2);
        assert_eq!(
            (segments[0].material_class, segments[0].capacity),
            (7, segment_capacity(70))
        );
        assert_eq!(segments[0].first, 0);
        assert_eq!(segments[1].material_class, 3);
        assert_eq!(segments[1].first, segments[0].capacity);
    }

    #[test]
    fn an_unchanged_frame_moves_nothing_even_if_the_layout_shifts() {
        let mut keys = SegmentKeys::default();
        observe(&mut keys, &[(7, 0, 0, 10), (3, 0, 10, 10)]);
        let before = keys.segments.clone();
        // Same keys, different starts and order, counts within capacity.
        assert!(!observe(&mut keys, &[(3, 0, 0, 20), (7, 0, 20, 1)]));
        assert_eq!(keys.segments, before);
    }

    #[test]
    fn a_key_that_outgrows_its_segment_grows_and_later_ones_move() {
        let mut keys = SegmentKeys::default();
        observe(&mut keys, &[(7, 0, 0, 10), (3, 0, 10, 10)]);
        let capacity = keys.segments[0].capacity;
        assert!(observe(
            &mut keys,
            &[(7, 0, 0, capacity + 1), (3, 0, 0, 10)]
        ));
        assert_eq!(keys.segments[0].capacity, segment_capacity(capacity + 1));
        assert_eq!(keys.segments[1].first, keys.segments[0].capacity);
    }

    #[test]
    fn unseen_keys_expire_and_buckets_are_separate_keys() {
        let mut keys = SegmentKeys::default();
        keys.observe([
            (ShadingBucket::Opaque, &[(1, 0, 0, 1)]),
            (ShadingBucket::Transparent, &[(1, 0, 1, 1)]),
            (ShadingBucket::Forward, &[]),
        ]);
        assert_eq!(
            keys.segments.len(),
            2,
            "same material in two buckets: two segments"
        );
        for _ in 0..SEGMENT_EVICT_FRAMES {
            assert!(!observe(&mut keys, &[(1, 0, 0, 1)]));
        }
        assert!(
            observe(&mut keys, &[(1, 0, 0, 1)]),
            "the transparent key expires"
        );
        assert_eq!(keys.segments.len(), 1);
        assert_eq!(keys.segments[0].bucket, ShadingBucket::Opaque);
        assert_eq!(keys.segments[0].first, 0);
    }
}

#[cfg(test)]
mod resize_tests {
    use super::*;
    use helio_core::{GpuCameraUniforms, StandalonePorts};

    /// A resize the graph reports must reach the cull's uniforms: the pyramid
    /// is reallocated, and a stale size picks the wrong mips.
    #[test]
    fn the_cull_follows_a_resize() {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: occlusion-cull resize");
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .expect("adapter must create a device");
        let stats = helio_core::FrameStats::new(&device);
        let mut pass = OcclusionCullPass::new(&device, 64, 48, &stats);
        let camera = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let camera_data: GpuCameraUniforms = bytemuck::Zeroable::zeroed();
        let ports = StandalonePorts::new(RenderPass::ports(&pass));
        for (resize, width, height, expected) in [
            (false, 64, 48, (64, 48)),
            (true, 128, 96, (128, 96)),
            (false, 128, 96, (128, 96)),
        ] {
            pass.follow_resize(&PrepareContext {
                device: &device,
                queue: &queue,
                frame_num: 0,
                camera: &camera,
                camera_data: &camera_data,
                camera_generation: 0,
                scene_signature: 0,
                ports: ports.read(),
                resize,
                width,
                height,
                display: [width, height],
                delta_time: 0.0,
                time: 0.0,
                time_delta: 0.0,
                world_origin: Default::default(),
                owns_device: true,
                uploads: None,
            });
            assert_eq!(pass.screen_size(), expected);
        }
    }
}
