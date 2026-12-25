//! What the batch's texture feedback draws ([`FeedbackDrawsPass`]): of every
//! culled record, the part of its instances this run measures
//! (`helio_mats::feedback::FeedbackSlice`), so the pass costs a share of the
//! geometry it mirrors, the same in every frame.

use helio_core::graph::ports::{Contract, Io, Opt, Port, PortDecl, Ports, Value};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_mesh_api::{CulledBatchFrameData, DrawSegments, CULLED_BATCH};

/// Bytes of one indirect draw (`DrawIndexedIndirectArgs`).
const DRAW_BYTES: u64 = std::mem::size_of::<helio_mesh_api::DrawIndexedIndirectArgs>() as u64;
/// `cs_slice`'s workgroup.
const WORKGROUP: u32 = 64;

/// The culled batch's segments over this run's part of their instances.
pub const FEEDBACK_DRAWS: Contract<Value<DrawSegments>> =
    Contract::value("mesh_feedback_draws", "helio.meshes.feedback_draws");

/// [`FeedbackDrawsPass`]'s ports.
#[derive(Clone, Copy)]
pub struct FeedbackDrawsPorts {
    culled: Port<Value<CulledBatchFrameData>>,
    table: Opt<Value<helio_mats::table::MaterialTable>>,
    out: Port<Value<DrawSegments>>,
}

impl Ports for FeedbackDrawsPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            culled: io.read("culled_batch", CULLED_BATCH),
            table: io.maybe("material_textures", helio_mats::MATERIAL_TABLE),
            out: io.publish("mesh_feedback_draws", FEEDBACK_DRAWS),
        }
    }
}

/// `feedback_draws.wgsl`'s `Params`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    records: u32,
    slice: u32,
    share: u32,
    _pad: u32,
}

/// The compute program: records in, their sliced copy out.
pub struct SliceProgram {
    pipeline: helio_core::shader::DeferredCompute,
    params: wgpu::Buffer,
    bind: helio_core::CachedBindGroup,
}

impl SliceProgram {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = helio_core::shader::module_with(
            device,
            "Mesh Feedback Draws",
            helio_core::include_wgsl!("../shaders/feedback_draws.wgsl"),
            &[],
        );
        Self {
            pipeline: helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some("Mesh Feedback Draws"),
                    layout: None,
                    module: &shader,
                    entry_point: Some("cs_slice"),
                    compilation_options: Default::default(),
                    cache: None,
                },
            ),
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Mesh Feedback Draws Params"),
                size: std::mem::size_of::<Params>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            bind: Default::default(),
        }
    }

    /// The parameters of a run over `records` records.
    pub fn write(
        &self,
        queue: &wgpu::Queue,
        records: u32,
        slice: helio_mats::feedback::FeedbackSlice,
    ) {
        let params = Params {
            records,
            slice: slice.index,
            share: slice.of.max(1),
            _pad: 0,
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
    }

    /// Records the copy of `records` records of `draws` into `sliced`.
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        pass: &mut helio_core::ComputeCmds<'_>,
        records: u32,
        draws: &wgpu::Buffer,
        sliced: &wgpu::Buffer,
    ) {
        let group = self.bind.get_or_create(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("Mesh Feedback Draws"),
                layout: &self.pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: draws.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: sliced.as_entire_binding(),
                    },
                ],
            },
        );
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(records.div_ceil(WORKGROUP), 1, 1);
    }
}

/// A buffer of `records` indirect draws `cs_slice` writes.
pub fn sliced_buffer(device: &wgpu::Device, records: u32) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Mesh Feedback Draws"),
        size: DRAW_BYTES * u64::from(records.max(1).next_power_of_two()),
        usage: wgpu::BufferUsages::INDIRECT
            | wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

/// Writes [`FEEDBACK_DRAWS`]: compute before the G-buffer's feedback pass.
pub struct FeedbackDrawsPass {
    decls: Vec<PortDecl>,
    ports: FeedbackDrawsPorts,
    program: SliceProgram,
    /// The sliced records, grown with the segments.
    sliced: wgpu::Buffer,
    /// This frame's output.
    out: Option<DrawSegments>,
}

impl FeedbackDrawsPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let (decls, ports) = FeedbackDrawsPorts::declared(Vec::new());
        Self {
            decls,
            ports,
            program: SliceProgram::new(device),
            sliced: sliced_buffer(device, 1),
            out: None,
        }
    }
}

impl RenderPass for FeedbackDrawsPass {
    fn name(&self) -> &'static str {
        "GBufferFeedbackDraws"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        if let Some(out) = &self.out {
            ports.publish(self.ports.out, out.clone());
        }
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let segments = ctx.ports.value(self.ports.culled).segments.clone();
        let records = segments.records();
        if DRAW_BYTES * u64::from(records) > self.sliced.size() {
            self.sliced = sliced_buffer(ctx.device, records);
        }
        self.out = Some(DrawSegments {
            indirect: self.sliced.clone(),
            ..segments
        });
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let table = ctx.try_value(self.ports.table);
        if helio_mats::feedback::skips(None, table.as_deref()) {
            return Ok(());
        }
        let culled = ctx.value(self.ports.culled);
        let records = culled.segments.records();
        if records == 0 {
            return Ok(());
        }
        let slice = table.map(|table| table.feedback_slice).unwrap_or_default();
        self.program.write(ctx.queue, records, slice);
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Mesh Feedback Draws"),
            timestamp_writes: None,
        });
        self.program.record(
            &ctx.device,
            &mut pass,
            records,
            &culled.segments.indirect,
            &self.sliced,
        );
        Ok(())
    }
}
