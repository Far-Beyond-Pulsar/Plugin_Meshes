//! The second half of the cull: what last frame's depth hid is tested again against the depth this
//! frame has once the rest is drawn, so that nothing appears a frame late, and what a moving view
//! still does not see is not drawn.
//!
//! What it finds goes two ways: as draws of their own ([`RECOVERED_BATCH`]), for the G-buffer, and
//! into the frame's culled batch, for every pass after it.

use helio_core::frame_values::COORDINATE_SPACES;
use helio_core::graph::ports::{
    Access, Buffer, Contract, Io, Port, PortDecl, Ports, Texture, TextureType, Value,
};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_frame_api::depth::HIZ_SAMPLER;
use helio_mesh_api::{
    CulledBatchFrameData, DrawSegments, ObjectBatchFrameData, CULLED_BATCH, OBJECT_BATCH,
    RECOVERED_BATCH,
};
use helio_pass_indirect_dispatch::{IndirectDispatchFrameData, INDIRECT_DISPATCH};

use crate::{
    create_compacted_indirect_buf, create_segment_buf, CullInputs, CullProgram, RangeCompactParams,
    RangeCompaction,
};

/// The depth pyramid of the frame as it stands before the hidden meshes are tested again.
pub const RECOVER_HIZ: Contract<Texture> = {
    let mut ty = TextureType::internal(wgpu::TextureFormat::R32Float);
    ty.mips = TextureType::FULL_MIPS;
    Contract::texture("mesh_recover_hiz", ty)
};

/// What the first test hid ([`Rejected`]).
pub(crate) const REJECTED: Contract<Value<Rejected>> =
    Contract::value("occlusion_rejected", "helio.meshes.occlusion_rejected");

/// What the first test hid, and what of its own the second needs.
#[derive(Clone)]
pub(crate) struct Rejected {
    /// Their slots, packed per group as the culled batch's.
    pub instances: wgpu::Buffer,
    /// A draw for each group, of as many as were hidden, then of as many as were found.
    pub draws: wgpu::Buffer,
    pub params: wgpu::Buffer,
    pub pvs: wgpu::Buffer,
    pub stats: wgpu::Buffer,
    /// The culled batch's counts for each segment, there on every device.
    pub segment_counts: wgpu::Buffer,
}

impl Rejected {
    pub fn new(device: &wgpu::Device, capacity: u32, stats: &helio_core::FrameStats) -> Self {
        let stats = stats.buffer();
        Self {
            instances: Self::instances(device, capacity),
            draws: Self::draws(device, capacity),
            params: stats.clone(),
            pvs: stats.clone(),
            stats: stats.clone(),
            segment_counts: stats.clone(),
        }
    }

    pub fn fit(&mut self, device: &wgpu::Device, capacity: u32) {
        self.instances = Self::instances(device, capacity);
        self.draws = Self::draws(device, capacity);
    }

    fn instances(device: &wgpu::Device, capacity: u32) -> wgpu::Buffer {
        create_segment_buf(
            device,
            "OcclusionCull Rejected",
            u64::from(capacity) * 4,
            false,
        )
    }

    fn draws(device: &wgpu::Device, capacity: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("OcclusionCull Rejected Draws"),
            size: u64::from(capacity) * 20,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }
}

/// The pass's ports.
#[derive(Clone, Copy)]
pub struct RecoverPorts {
    batch: Port<Value<ObjectBatchFrameData>>,
    dispatch: Port<Value<IndirectDispatchFrameData>>,
    culled: Port<Value<CulledBatchFrameData>>,
    rejected: Port<Value<Rejected>>,
    spaces: Port<Buffer>,
    hiz: Port<Texture>,
    sampler: Port<Value<wgpu::Sampler>>,
    found: Port<Value<CulledBatchFrameData>>,
}

impl Ports for RecoverPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            batch: io.read("object_batch", OBJECT_BATCH),
            dispatch: io.read("indirect_dispatch", INDIRECT_DISPATCH),
            culled: io.read("culled_batch", CULLED_BATCH),
            rejected: io.read("occlusion_rejected", REJECTED),
            spaces: io.host(COORDINATE_SPACES.name, COORDINATE_SPACES),
            hiz: io.read("depth_pyramid", RECOVER_HIZ),
            sampler: io.read("hiz_sampler", HIZ_SAMPLER),
            found: io.publish("recovered_batch", RECOVERED_BATCH),
        }
    }
}

/// The node's: the pyramid it builds, and the pass's.
pub(crate) struct RecoverNodePorts;

impl Ports for RecoverNodePorts {
    fn declare(io: &mut Io) -> Self {
        io.read_as("depth", helio_frame_api::gbuffer::DEPTH, Access::CopySrc);
        io.write(RECOVER_HIZ.name, RECOVER_HIZ, Access::StorageReadWrite);
        RecoverPorts::declare(io);
        Self
    }
}

/// The records of a range compaction, and where it leaves them.
struct Records {
    compacted: wgpu::Buffer,
    draw_counts: wgpu::Buffer,
    segment_indirect: wgpu::Buffer,
    segment_counts: wgpu::Buffer,
    group: helio_core::CachedBindGroup,
}

/// See the module's documentation.
pub struct OcclusionRecoverPass {
    decls: Vec<PortDecl>,
    ports: RecoverPorts,
    program: CullProgram,
    compaction: RangeCompaction,
    /// The draws of what is found.
    found: Records,
    /// The frame's whole batch again, with them.
    whole: helio_core::CachedBindGroup,
}

impl OcclusionRecoverPass {
    pub fn new(device: &wgpu::Device, stats: &helio_core::FrameStats) -> Self {
        let (decls, ports) = RecoverPorts::declared(Vec::new());
        Self {
            decls,
            ports,
            program: CullProgram::new(device, stats, "recover"),
            compaction: RangeCompaction::new(device, "OcclusionRecover"),
            found: Records {
                compacted: create_compacted_indirect_buf(device, 1),
                draw_counts: create_segment_buf(device, "OcclusionRecover Range Counts", 16, true),
                segment_indirect: create_segment_buf(
                    device,
                    "OcclusionRecover Segment Indirect",
                    20,
                    true,
                ),
                segment_counts: create_segment_buf(
                    device,
                    "OcclusionRecover Segment Counts",
                    4,
                    true,
                ),
                group: Default::default(),
            },
            whole: Default::default(),
        }
    }

    /// Sizes what it writes as the cull's.
    fn fit(
        &mut self,
        device: &wgpu::Device,
        batch: &ObjectBatchFrameData,
        culled: &CulledBatchFrameData,
        rejected: &Rejected,
    ) {
        let fit = |buffer: &mut wgpu::Buffer, like: &wgpu::Buffer, label: &str| {
            if buffer.size() < like.size() {
                *buffer = create_segment_buf(device, label, like.size(), true);
            }
        };
        let found = &mut self.found;
        if found.compacted.size() < rejected.draws.size() {
            let capacity = (rejected.draws.size() / 20) as u32;
            found.compacted = create_compacted_indirect_buf(device, capacity);
        }
        fit(
            &mut found.draw_counts,
            &batch.draw_counts_gpu,
            "OcclusionRecover Range Counts",
        );
        fit(
            &mut found.segment_indirect,
            &culled.segments.indirect,
            "OcclusionRecover Segment Indirect",
        );
        fit(
            &mut found.segment_counts,
            &rejected.segment_counts,
            "OcclusionRecover Segment Counts",
        );
    }
}

impl RenderPass for OcclusionRecoverPass {
    fn name(&self) -> &'static str {
        "OcclusionRecover"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        let culled = ports.read().value(self.ports.culled);
        let data = CulledBatchFrameData {
            indirect: self.found.compacted.clone(),
            compacted_indices: culled.compacted_indices.clone(),
            segments: DrawSegments {
                indirect: self.found.segment_indirect.clone(),
                counts: culled
                    .segments
                    .counts
                    .is_some()
                    .then(|| self.found.segment_counts.clone()),
                segments: culled.segments.segments.clone(),
                table: culled.segments.table.clone(),
            },
        };
        ports.publish(self.ports.found, data);
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let batch = ctx.value(self.ports.batch);
        let culled = ctx.value(self.ports.culled);
        let rejected = ctx.value(self.ports.rejected);
        self.fit(ctx.device, &batch, &culled, &rejected);
        for bucket in 0..3u32 {
            ctx.write_buffer(
                &self.compaction.params,
                u64::from(bucket) * 256,
                bytemuck::bytes_of(&RangeCompactParams {
                    slots: batch.range_slot_capacity,
                    bucket,
                    segment_count: culled.segments.segments.len() as u32,
                    _pad: 0,
                }),
            );
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let batch = ctx.value(self.ports.batch);
        let dispatch = ctx.value(self.ports.dispatch);
        let culled = ctx.value(self.ports.culled);
        let rejected = ctx.value(self.ports.rejected);
        let spaces = ctx.buffer(self.ports.spaces);
        let hiz = ctx.view(self.ports.hiz);
        let sampler = ctx.value(self.ports.sampler);
        self.program.dispatch(
            ctx,
            &batch,
            &CullInputs {
                camera: &ctx.camera.clone(),
                params: &rejected.params,
                instances: &batch.instances,
                draw_calls: &batch.draw_calls,
                hiz: &hiz,
                sampler: &sampler,
                indirect: &dispatch.indirect,
                pvs: &rejected.pvs,
                stats: &rejected.stats,
                frustum_survivors: &dispatch.compacted_indices,
                survivors: &culled.compacted_indices,
                spaces: &spaces,
                rejected: &rejected,
            },
            "OcclusionRecover",
        );

        let ranges = |source: &'_ wgpu::Buffer, to: [&'_ wgpu::Buffer; 4]| {
            let [compacted, draw_counts, segment_indirect, segment_counts] = to.map(Clone::clone);
            [
                source.clone(),
                compacted,
                batch.range_counts_gpu.clone(),
                batch.opaque_ranges_gpu.clone(),
                batch.transparent_ranges_gpu.clone(),
                batch.forward_ranges_gpu.clone(),
                draw_counts,
                culled.segments.table.clone(),
                segment_indirect,
                segment_counts,
            ]
        };
        let found = &mut self.found;
        let runs = [
            (
                ranges(
                    &rejected.draws,
                    [
                        &found.compacted,
                        &found.draw_counts,
                        &found.segment_indirect,
                        &found.segment_counts,
                    ],
                ),
                &mut found.group,
                // Only the G-buffer draws them apart.
                1,
            ),
            (
                ranges(
                    &dispatch.indirect,
                    [
                        &culled.indirect,
                        &batch.draw_counts_gpu,
                        &culled.segments.indirect,
                        &rejected.segment_counts,
                    ],
                ),
                &mut self.whole,
                3,
            ),
        ];
        for (buffers, cache, buckets) in runs {
            let mut cmds = ctx.graphics_cmds();
            let bytes = buffers[0].size().min(buffers[1].size());
            cmds.copy_buffer_to_buffer(&buffers[0], 0, &buffers[1], 0, bytes);
            if batch.range_slot_capacity == 0 {
                continue;
            }
            cmds.clear_buffer(&buffers[8], 0, None);
            cmds.clear_buffer(&buffers[9], 0, None);
            let group = self
                .compaction
                .bind_group(ctx.device, cache, buffers.each_ref());
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("OcclusionRecover RangeCompaction"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.compaction.pipeline);
            for bucket in 0..buckets {
                pass.set_bind_group(0, group, &[bucket * 256]);
                pass.dispatch_workgroups_indirect(
                    &batch.range_counts_gpu,
                    16 + u64::from(bucket) * 12,
                );
            }
        }
        Ok(())
    }
}
