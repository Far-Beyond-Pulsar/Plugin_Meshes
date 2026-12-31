//! The sets of a view: `shaders/sets_cull.wgsl` and the passes that record it.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use helio_core::gpu_cache::BindGroupSlot;
use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::graph::DescriptorContext;
use helio_core::{
    CommandRecorder, PassContext, PassIo, PortReads, PrepareContext, RenderPass,
    Result as HelioResult,
};
use helio_frame_api::depth::HIZ;
use helio_mesh_api::{
    vg_run_instances, ClassicInstanceSource, ClassicSourceBuffers, GpuInstanceData, GpuVgInstance,
    MeshSetLimits, MeshSetLink, MeshSetRun, MeshSetTable, StaticObjectRow, VgRun,
    DRAW_INDEXED_INDIRECT_STRIDE, MESH_SETS, MESH_SET_CELLS, MESH_SET_DRAWS, MESH_SET_RECORDS,
    OWNED_GEOMETRY_SECTIONS,
};
use helio_pass_vg_cull::{run_columns, VgCullFrameData};

use crate::stages::{
    self, dispatch, grown, layout, numbered, rows_bound, storage, Counters, Groups, Slot,
};

pub const SOURCE: &str = include_str!("../shaders/sets_cull.wgsl");

/// The snippets [`SOURCE`] is compiled with.
pub const SNIPPETS: [helio_core::shader::ShaderSnippet; 8] = [
    helio_mesh_api::VG_FORMAT_SNIPPET,
    helio_pass_vg_cull::BOUNDS_SNIPPET,
    helio_mesh_api::OBJECT_ROW_SNIPPET,
    helio_mesh_api::DRAW_ROWS_SNIPPET,
    helio_mesh_api::REPRESENTATION_SNIPPET,
    helio_mesh_api::MESH_INSTANCE_RECORD_SNIPPET,
    helio_scene_join::SCENE_JOIN_COMMON_SNIPPET,
    helio_mesh_api::MESH_INSTANCE_SETS_SNIPPET,
];

/// `Params` of the shader. 160 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Params {
    /// The frame's world origin (`helio_scene_join::origin_pair`).
    pub origin_hi: [f32; 4],
    pub origin_lo: [f32; 3],
    pub cells: u32,
    pub planes: [[f32; 4]; 5],
    pub height: f32,
    pub min_px: f32,
    pub flags: u32,
    pub instance_rows: u32,
    pub object_rows: u32,
    pub classic_instances: u32,
    pub classic_rows: u32,
    pub groups: u32,
    pub draws: u32,
    pub classic_triangles: u32,
    pub queue: u32,
    pub pad: u32,
}

const _: () = assert!(std::mem::size_of::<Params>() == 160);

pub const FLAG_LAST_DEPTH: u32 = 1;
pub const FLAG_RUN: u32 = 2;

/// Words of the work buffer (`W_*` of the shader).
pub mod word {
    pub const CELLS: u64 = 0;
    pub const LATE: u64 = 4;
    pub const CLASSIC: u64 = 8;
    pub const KEPT_CELLS: usize = 12;
    pub const DEFERRED: usize = 13;
    pub const INSTANCES: usize = 14;
    pub const OBJECTS: usize = 15;
    pub const CLASSIC_ASKED: usize = 16;
    pub const CLASSIC_TRIANGLES: usize = 17;
    pub const ROWS_ASKED: usize = 18;
    pub const LOST: usize = 19;
    pub const OVER_BUDGET: usize = 20;
    pub const DRAWN: usize = 21;
    /// Clusters and triangles the run drew the frame before (`SetCull::count_run`).
    pub const CLUSTERS: usize = 22;
    pub const TRIANGLES: usize = 23;
    /// Of those clusters the ones the compute raster drew: one-sided, then the others.
    pub const COMPUTE: usize = 24;
    /// The words read back.
    pub const COUNT: u64 = 26;
    /// The words of the buffer: behind the counters what the triangle budget is cut by.
    pub const ALL: u64 = 156;
}

/// An instance under this many pixels draws nothing: the cluster cull's own rule
/// (`helio_pass_vg_cull::INSTANCE_MIN_PX`).
const MIN_PX: f32 = helio_pass_vg_cull::INSTANCE_MIN_PX;

/// How many of each kind of row the buffers hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capacity {
    pub instances: u32,
    pub objects: u32,
    pub classic_instances: u32,
    pub classic_rows: u32,
}

impl Capacity {
    pub const START: Self = Self {
        instances: 1 << 14,
        objects: 1 << 15,
        classic_instances: 1 << 12,
        classic_rows: 1 << 13,
    };

    /// The most the device binds, and the most that is worth its memory.
    pub fn most(device: &wgpu::Device, instances: u32) -> Self {
        let objects =
            rows_bound(device, std::mem::size_of::<StaticObjectRow>() as u64).min(instances);
        let classic =
            rows_bound(device, std::mem::size_of::<GpuInstanceData>() as u64).min(instances);
        Self {
            instances: objects,
            objects,
            classic_instances: classic,
            classic_rows: classic,
        }
    }

    /// What the counters `words` of a frame ask for.
    pub fn after(self, words: &[u32], most: Self) -> Self {
        Self {
            instances: grown(self.instances, words[word::INSTANCES], most.instances),
            objects: grown(self.objects, words[word::OBJECTS], most.objects),
            classic_instances: grown(
                self.classic_instances,
                words[word::CLASSIC_ASKED],
                most.classic_instances,
            ),
            classic_rows: grown(
                self.classic_rows,
                words[word::ROWS_ASKED],
                most.classic_rows,
            ),
        }
        .within(most)
    }

    /// No more of each than `most`, which may have become less.
    fn within(self, most: Self) -> Self {
        Self {
            instances: self.instances.min(most.instances),
            objects: self.objects.min(most.objects),
            classic_instances: self.classic_instances.min(most.classic_instances),
            classic_rows: self.classic_rows.min(most.classic_rows),
        }
    }
}

/// What the stages write.
#[derive(Clone)]
pub struct Buffers {
    pub capacity: Capacity,
    cells: u32,
    lists_held: u32,
    draws_held: u32,
    pub work: wgpu::Buffer,
    dispatch: wgpu::Buffer,
    kept_cells: wgpu::Buffer,
    deferred: wgpu::Buffer,
    pub instances: wgpu::Buffer,
    pub objects: wgpu::Buffer,
    pub count: wgpu::Buffer,
    classic: wgpu::Buffer,
    lists: wgpu::Buffer,
    pub draws: wgpu::Buffer,
    pub rows: wgpu::Buffer,
    /// `0, 1, 2, ...`: the classic rows are written in the order they are drawn.
    pub visible: wgpu::Buffer,
}

fn identity(device: &wgpu::Device, rows: u32) -> wgpu::Buffer {
    let numbers: Vec<u32> = (0..rows.max(4)).collect();
    wgpu::util::DeviceExt::create_buffer_init(
        device,
        &wgpu::util::BufferInitDescriptor {
            label: Some("Mesh Sets Visible"),
            contents: bytemuck::cast_slice(&numbers),
            usage: wgpu::BufferUsages::STORAGE,
        },
    )
}

impl Buffers {
    pub fn new(device: &wgpu::Device, capacity: Capacity, table: &MeshSetTable) -> Self {
        let size = std::mem::size_of::<StaticObjectRow>() as u64;
        // Without a set that draws the classic way its rows are not held.
        let classic = if table.classic {
            capacity
        } else {
            Capacity {
                classic_instances: 1,
                classic_rows: 1,
                ..capacity
            }
        };
        let cells = table.cells.max(1).next_power_of_two();
        let lists = (table.groups.max(1) * 2).next_power_of_two();
        let draws = (table.draws.max(1) * 2).next_power_of_two();
        Self {
            capacity,
            cells,
            lists_held: lists,
            draws_held: draws,
            work: storage(device, "Mesh Sets Work", word::ALL * 4),
            dispatch: storage(device, "Mesh Sets Dispatch", 48),
            kept_cells: storage(device, "Mesh Sets Kept Cells", u64::from(cells) * 4),
            deferred: storage(device, "Mesh Sets Deferred", u64::from(cells) * 16),
            instances: storage(
                device,
                "Mesh Sets Instances",
                u64::from(capacity.instances) * std::mem::size_of::<GpuVgInstance>() as u64,
            ),
            objects: storage(
                device,
                "Mesh Sets Objects",
                u64::from(capacity.objects) * size,
            ),
            count: storage(device, "Mesh Sets Instance Count", 16),
            classic: storage(
                device,
                "Mesh Sets Classic List",
                u64::from(classic.classic_instances) * 8,
            ),
            lists: storage(device, "Mesh Sets Classic Ranges", u64::from(lists) * 16),
            draws: storage(
                device,
                "Mesh Sets Classic Draws",
                u64::from(draws) * DRAW_INDEXED_INDIRECT_STRIDE,
            ),
            rows: storage(
                device,
                "Mesh Sets Classic Rows",
                u64::from(classic.classic_rows) * std::mem::size_of::<GpuInstanceData>() as u64,
            ),
            visible: identity(device, classic.classic_rows),
        }
    }

    /// Whether they are large enough for `table` under `capacity`.
    fn holds(&self, capacity: Capacity, table: &MeshSetTable) -> bool {
        self.capacity == capacity
            && table.cells <= self.cells
            && table.groups * 2 <= self.lists_held
            && table.draws * 2 <= self.draws_held
            && (!table.classic
                || self.rows.size()
                    >= u64::from(capacity.classic_rows)
                        * std::mem::size_of::<GpuInstanceData>() as u64)
    }
}

/// The scene's rows the stages read.
pub struct Inputs<'a> {
    pub cameras: &'a wgpu::Buffer,
    pub cells: &'a wgpu::Buffer,
    pub sets: &'a wgpu::Buffer,
    pub records: &'a wgpu::Buffer,
    pub sections: &'a wgpu::Buffer,
    pub draws: &'a wgpu::Buffer,
}

/// The stages and their buffers, apart from the graph: what the passes record
/// and the tests drive.
pub struct SetCull {
    cells: wgpu::ComputePipeline,
    args: wgpu::ComputePipeline,
    instances: wgpu::ComputePipeline,
    admit: wgpu::ComputePipeline,
    ranges: wgpu::ComputePipeline,
    rows: wgpu::ComputePipeline,
    late: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    run_bgl: wgpu::BindGroupLayout,
    early_group: BindGroupSlot,
    late_group: BindGroupSlot,
    run_group: BindGroupSlot,
    uniforms: wgpu::Buffer,
    no_pyramid: wgpu::TextureView,
    pub buffers: Buffers,
    pub most: Capacity,
    /// The most triangles the classic drawer is given, in units of 64: what is drawn this way is
    /// every triangle of a mesh, however far, so without a bound a large set takes the device down
    /// while its clusters are still being built. The largest on screen are kept, the same ones
    /// every frame of a still view (`cs_admit`).
    classic_triangles: u32,
    counters: Counters,
    /// The counters of the last frame read back.
    pub read: Vec<u32>,
}

impl SetCull {
    pub fn new(device: &wgpu::Device) -> Self {
        use Slot::*;
        let bgl = layout(
            device,
            "Mesh Sets BGL",
            wgpu::ShaderStages::COMPUTE,
            &[
                Uniform(false),
                Read,
                Read,
                Read,
                Read,
                Read,
                Read,
                Write,
                Write,
                Write,
                Write,
                Write,
                Write,
                Write,
                Write,
                Write,
                Write,
                Pyramid,
            ],
        );
        let run_bgl = layout(
            device,
            "Mesh Sets Run BGL",
            wgpu::ShaderStages::COMPUTE,
            &[Write, Write],
        );
        let module = helio_core::shader::module_with(device, "Mesh Sets Shader", SOURCE, &SNIPPETS);
        let over = |groups: &[Option<&wgpu::BindGroupLayout>]| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Mesh Sets Layout"),
                bind_group_layouts: groups,
                immediate_size: 0,
            })
        };
        let (one, two) = (over(&[Some(&bgl)]), over(&[Some(&bgl), Some(&run_bgl)]));
        let stage = |entry| stages::pipeline(device, &module, &one, entry, &[]);
        // Nothing was drawn at depth 0: a pyramid that hides nothing.
        let no_pyramid = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Mesh Sets No Pyramid"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
        Self {
            cells: stage("cs_cells"),
            args: stage("cs_args"),
            instances: stage("cs_instances"),
            admit: stage("cs_admit"),
            ranges: stage("cs_layout"),
            rows: stage("cs_rows"),
            late: stages::pipeline(
                device,
                &module,
                &two,
                "cs_late",
                &[(
                    "VG_LATE_TAIL",
                    f64::from(helio_pass_vg_cull::state::Q_TAIL + 1),
                )],
            ),
            bgl,
            run_bgl,
            early_group: Default::default(),
            late_group: Default::default(),
            run_group: Default::default(),
            uniforms: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Mesh Sets Uniforms"),
                size: std::mem::size_of::<Params>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            no_pyramid,
            buffers: Buffers::new(device, Capacity::START, &MeshSetTable::default()),
            most: Capacity::most(device, MeshSetLimits::default().instances),
            classic_triangles: MeshSetLimits::default().classic_triangles,
            counters: Counters::new("Mesh Sets Counters", 1),
            read: vec![0; word::COUNT as usize],
        }
    }

    /// Takes the counters of an earlier frame and makes the buffers hold what they
    /// ask for and what `table` needs. Returns whether counters arrived.
    pub fn follow(&mut self, device: &wgpu::Device, table: &MeshSetTable) -> bool {
        let arrived = match self.counters.take() {
            Some((words, _)) if words.len() >= word::COUNT as usize => {
                self.read = words;
                true
            }
            _ => false,
        };
        let capacity = self.buffers.capacity.after(&self.read, self.most);
        if !self.buffers.holds(capacity, table) {
            helio_core::cpu_scope!("Mesh sets: grow buffers");
            self.buffers = Buffers::new(device, capacity, table);
        }
        arrived
    }

    /// The project's limits, from the next [`Self::follow`] on.
    pub fn limit(&mut self, device: &wgpu::Device, limits: MeshSetLimits) {
        self.most = Capacity::most(device, limits.instances);
        self.classic_triangles = limits.classic_triangles;
    }

    /// This frame's parameters, but for the run's queue.
    pub fn params(
        &self,
        table: &MeshSetTable,
        view_proj: [f32; 16],
        origin: glam::DVec3,
        height: u32,
        flags: u32,
    ) -> Params {
        let (origin_hi, [x, y, z, _]) = helio_scene_join::origin_pair(origin);
        let planes = helio_core::depth::frustum_planes(view_proj);
        let capacity = self.buffers.capacity;
        Params {
            origin_hi,
            origin_lo: [x, y, z],
            cells: table.cells,
            planes: [planes[0], planes[1], planes[2], planes[3], planes[4]],
            height: height as f32,
            min_px: MIN_PX,
            flags,
            instance_rows: capacity.instances,
            object_rows: capacity.objects,
            classic_instances: capacity.classic_instances,
            classic_rows: capacity.classic_rows,
            groups: table.groups,
            draws: table.draws,
            classic_triangles: self.classic_triangles,
            queue: 0,
            pad: 0,
        }
    }

    pub fn uniforms(&self) -> &wgpu::Buffer {
        &self.uniforms
    }

    fn group(
        &self,
        device: &wgpu::Device,
        slot: &BindGroupSlot,
        inputs: &Inputs<'_>,
        pyramid: Option<&wgpu::TextureView>,
    ) -> wgpu::BindGroup {
        let b = &self.buffers;
        let mut resources: Vec<wgpu::BindingResource<'_>> = [
            &self.uniforms,
            inputs.cameras,
            inputs.cells,
            inputs.sets,
            inputs.records,
            inputs.sections,
            inputs.draws,
            &b.work,
            &b.kept_cells,
            &b.deferred,
            &b.instances,
            &b.objects,
            &b.count,
            &b.classic,
            &b.lists,
            &b.draws,
            &b.rows,
        ]
        .into_iter()
        .map(|buffer| buffer.as_entire_binding())
        .collect();
        resources.push(wgpu::BindingResource::TextureView(
            pyramid.unwrap_or(&self.no_pyramid),
        ));
        slot.get(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("Mesh Sets BG"),
                layout: &self.bgl,
                entries: &numbered(resources),
            },
        )
    }

    /// Records everything before the G-buffer. `last` is the last frame's pyramid.
    pub fn record(
        &self,
        device: &wgpu::Device,
        cmds: &mut CommandRecorder<'_>,
        inputs: &Inputs<'_>,
        table: &MeshSetTable,
        last: Option<&wgpu::TextureView>,
    ) {
        let b = &self.buffers;
        cmds.clear_buffer(&b.work, 0, None);
        cmds.clear_buffer(&b.count, 0, None);
        if table.classic {
            cmds.clear_buffer(&b.lists, 0, None);
            cmds.clear_buffer(&b.draws, 0, None);
        }
        let group = self.group(device, &self.early_group, inputs, last);
        let bound: [(&wgpu::BindGroup, &[u32]); 1] = [(&group, &[])];
        let args = |cmds: &mut CommandRecorder<'_>| {
            dispatch(
                cmds,
                "Mesh Sets Args",
                &self.args,
                &bound,
                Groups::Direct(1, 1),
            );
            cmds.copy_buffer_to_buffer(&b.work, 0, &b.dispatch, 0, 48);
        };
        let groups = table.cells.div_ceil(64).min(65_535);
        dispatch(
            cmds,
            "Mesh Sets Cells",
            &self.cells,
            &bound,
            Groups::Direct(groups, 1),
        );
        args(cmds);
        dispatch(
            cmds,
            "Mesh Sets Instances",
            &self.instances,
            &bound,
            Groups::Indirect(&b.dispatch, word::CELLS * 4),
        );
        args(cmds);
        if table.classic {
            dispatch(
                cmds,
                "Mesh Sets Classic Budget",
                &self.admit,
                &bound,
                Groups::Indirect(&b.dispatch, word::CLASSIC * 4),
            );
            dispatch(
                cmds,
                "Mesh Sets Classic Ranges",
                &self.ranges,
                &bound,
                Groups::Direct(1, 1),
            );
            dispatch(
                cmds,
                "Mesh Sets Classic Rows",
                &self.rows,
                &bound,
                Groups::Indirect(&b.dispatch, word::CLASSIC * 4),
            );
        }
    }

    /// Records the late half: `now` is the pyramid of the frame's depth
    /// with the run's first half over it.
    #[allow(clippy::too_many_arguments)] // The run's own resources, bound once.
    pub fn record_late(
        &self,
        device: &wgpu::Device,
        cmds: &mut CommandRecorder<'_>,
        inputs: &Inputs<'_>,
        now: Option<&wgpu::TextureView>,
        state: &wgpu::Buffer,
        queues: &wgpu::Buffer,
    ) {
        let group = self.group(device, &self.late_group, inputs, now);
        let run = self.run_group.get(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("Mesh Sets Run BG"),
                layout: &self.run_bgl,
                entries: &numbered(vec![state.as_entire_binding(), queues.as_entire_binding()]),
            },
        );
        dispatch(
            cmds,
            "Mesh Sets Late",
            &self.late,
            &[(&group, &[]), (&run, &[])],
            Groups::Indirect(&self.buffers.dispatch, word::LATE * 4),
        );
    }

    /// Reads this frame's counters back, after the last stage of it.
    pub fn count(&mut self, device: &wgpu::Device, cmds: &mut CommandRecorder<'_>) {
        self.counters.copy(
            device,
            cmds,
            &self.buffers.work,
            word::COUNT * 4,
            Vec::new(),
        );
    }

    /// Adds to this frame's counters what the run whose cull left `state` drew. Before that cull
    /// starts over, after [`Self::record`].
    fn count_run(&self, cmds: &mut CommandRecorder<'_>, state: &wgpu::Buffer) {
        use helio_pass_vg_cull::{
            state::{BINS, STATS},
            stats, BIN_SW, BIN_SW_MASKED,
        };
        for (from, to) in [
            (STATS + stats::EMITTED, word::CLUSTERS),
            (STATS + stats::TRIANGLES, word::TRIANGLES),
            (BINS + BIN_SW, word::COMPUTE),
            (BINS + BIN_SW_MASKED, word::COMPUTE + 1),
        ] {
            cmds.copy_buffer_to_buffer(
                state,
                u64::from(from) * 4,
                &self.buffers.work,
                to as u64 * 4,
                4,
            );
        }
    }

    /// Instances the last frame read back could not draw although the buffers
    /// are as large as they get.
    pub fn lost(&self) -> u32 {
        let held = self.buffers.capacity;
        let full = held.instances >= self.most.instances
            || held.objects >= self.most.objects
            || held.classic_instances >= self.most.classic_instances;
        if full {
            self.read[word::LOST]
        } else {
            0
        }
    }
}

/// What the classic drawer is offered.
#[derive(Default)]
pub struct SetSource(Mutex<Option<ClassicSourceBuffers>>);

impl SetSource {
    fn set(&self, offer: Option<ClassicSourceBuffers>) {
        *self.0.lock().unwrap_or_else(|p| p.into_inner()) = offer;
    }
}

impl ClassicInstanceSource for SetSource {
    fn live(&self) -> bool {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).is_some()
    }

    fn buffers(&self) -> Option<ClassicSourceBuffers> {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }
}

/// The sets' scene rows.
#[derive(Clone, Copy)]
struct SceneRows {
    cells: Port<Buffer>,
    sets: Port<Buffer>,
    records: Port<Buffer>,
    sections: Port<Buffer>,
    draws: Port<Buffer>,
}

impl SceneRows {
    fn declare(io: &mut Io) -> Self {
        Self {
            cells: io.scene(MESH_SET_CELLS),
            sets: io.scene(MESH_SETS),
            records: io.scene(MESH_SET_RECORDS),
            sections: io.scene(OWNED_GEOMETRY_SECTIONS),
            draws: io.scene(MESH_SET_DRAWS),
        }
    }

    /// The buffers, when the scene publishes all of them.
    fn buffers(self, ctx: &PassContext) -> Option<[wgpu::Buffer; 5]> {
        let held = [
            self.cells,
            self.sets,
            self.records,
            self.sections,
            self.draws,
        ]
        .map(|port| ctx.rows(port).map(|handle| handle.buffer));
        let [Some(cells), Some(sets), Some(records), Some(sections), Some(draws)] = held else {
            return None;
        };
        Some([cells, sets, records, sections, draws])
    }
}

fn inputs<'a>(cameras: &'a wgpu::Buffer, rows: &'a [wgpu::Buffer; 5]) -> Inputs<'a> {
    let [cells, sets, records, sections, draws] = rows;
    Inputs {
        cameras,
        cells,
        sets,
        records,
        sections,
        draws,
    }
}

/// The ports of [`MeshSetCullPass`]: the sets' rows, the last frame's depth
/// pyramid and the run's instance columns ([`VgRun::SETS`]).
#[derive(Clone, Copy)]
pub struct MeshSetCullPorts {
    scene: SceneRows,
    hiz_last: Port<Texture>,
    instances: Port<Buffer>,
    objects: Port<Buffer>,
    count: Port<Buffer>,
}

impl Ports for MeshSetCullPorts {
    fn declare(io: &mut Io) -> Self {
        let run = const { vg_run_instances(&VgRun::SETS).expect("the sets' run is published") };
        let count = const {
            let run = vg_run_instances(&VgRun::SETS).expect("the sets' run is published");
            run.count.expect("the sets' run is counted")
        };
        Self {
            scene: SceneRows::declare(io),
            hiz_last: io.previous("hiz_last", HIZ),
            instances: io.publish("instances_out", run.instances),
            objects: io.publish("objects_out", run.objects),
            count: io.publish("instance_count_out", count),
        }
    }
}

/// The ports of [`MeshSetLatePass`]: the sets' rows, the run's first half and
/// the pyramid of its depth.
#[derive(Clone, Copy)]
pub struct MeshSetLatePorts {
    scene: SceneRows,
    cull: Opt<Value<VgCullFrameData>>,
    hiz_late: Opt<Texture>,
}

impl Ports for MeshSetLatePorts {
    fn declare(io: &mut Io) -> Self {
        let run = const { run_columns(&VgRun::SETS) };
        Self {
            scene: SceneRows::declare(io),
            cull: io.maybe("cull_early", run.cull_early),
            hiz_late: io.maybe("hiz_late", run.hiz_late),
        }
    }
}

/// What the two passes of a view share.
struct View {
    cull: SetCull,
    link: MeshSetLink,
    table: Arc<MeshSetTable>,
    run: MeshSetRun,
    /// The run draws this frame, its parameters without the queue.
    params: Option<Params>,
    /// Since when the sets are drawn classic for the run's pipelines alone.
    compiling: Option<Instant>,
    /// Where the run's cull counted the last frame.
    state: Option<wgpu::Buffer>,
}

/// Culls the sets before the G-buffer.
pub struct MeshSetCullPass {
    decls: Vec<PortDecl>,
    io: MeshSetCullPorts,
    view: Arc<Mutex<View>>,
    buffers: Buffers,
    source: Arc<SetSource>,
    last_origin: Option<glam::DVec3>,
}

/// Lists what the last frame's depth hid and this frame's does not, between the
/// halves of the run.
pub struct MeshSetLatePass {
    decls: Vec<PortDecl>,
    io: MeshSetLatePorts,
    view: Arc<Mutex<View>>,
}

/// The two passes and what the classic drawer is offered. `run` is what
/// the feature that builds the sets' run is offered.
pub fn passes(
    device: &wgpu::Device,
    link: MeshSetLink,
    run: MeshSetRun,
) -> (MeshSetCullPass, MeshSetLatePass, Arc<SetSource>) {
    run.gate.set(false);
    let cull = SetCull::new(device);
    let buffers = cull.buffers.clone();
    let view = Arc::new(Mutex::new(View {
        cull,
        link,
        table: Arc::default(),
        run,
        params: None,
        compiling: None,
        state: None,
    }));
    let source = Arc::<SetSource>::default();
    let (decls, io) = MeshSetCullPorts::declared(Vec::new());
    let early = MeshSetCullPass {
        decls,
        io,
        view: Arc::clone(&view),
        buffers,
        source: Arc::clone(&source),
        last_origin: None,
    };
    let (decls, io) = MeshSetLatePorts::declared(Vec::new());
    (early, MeshSetLatePass { decls, io, view }, source)
}

fn lock(view: &Mutex<View>) -> std::sync::MutexGuard<'_, View> {
    view.lock().unwrap_or_else(|p| p.into_inner())
}

impl RenderPass for MeshSetCullPass {
    fn name(&self) -> &'static str {
        "MeshSetCull"
    }

    fn is_member(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        let mut view = lock(&self.view);
        view.table = view.link.table();
        let member = view.table.cells > 0;
        // While its pipelines compile the sets are drawn classic.
        let run = member && view.run.tests_depth().is_some() && view.table.virtual_geometry;
        view.run.gate.set(run);
        let ready = view.run.gate.pipelines_ready();
        if run && !ready {
            view.compiling.get_or_insert_with(Instant::now);
        } else if let Some(since) = view.compiling.take() {
            log::info!("mesh instances: drawn without virtual geometry for {} ms, until its pipelines had compiled", since.elapsed().as_millis());
        }
        if member && !view.table.classic && !(run && ready) {
            view.table = Arc::new(MeshSetTable {
                classic: true,
                ..(*view.table).clone()
            });
        }
        if !member {
            self.source.set(None);
        }
        member
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        lock(&self.view).run.gate.set(false);
        self.source.set(None);
        self.last_origin = None;
    }

    fn needs_frame(&self) -> bool {
        lock(&self.view).link.table().loading
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish_buffer(self.io.instances, &self.buffers.instances);
        ports.publish_buffer(self.io.objects, &self.buffers.objects);
        ports.publish_buffer(self.io.count, &self.buffers.count);
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        _ctx: &DescriptorContext<'a>,
        _storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        None
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let mut view = lock(&self.view);
        let view = &mut *view;
        view.cull.limit(ctx.device, view.link.limits());
        if view.cull.follow(ctx.device, &view.table) {
            let read = &view.cull.read;
            let (drawn, lost, over) =
                (read[word::DRAWN], view.cull.lost(), read[word::OVER_BUDGET]);
            view.link.edit_report(|report| {
                report.drawn = drawn;
                (report.clusters, report.triangles) = (read[word::CLUSTERS], read[word::TRIANGLES]);
                report.compute_clusters =
                    read[word::COMPUTE].saturating_add(read[word::COMPUTE + 1]);
                report.lost = lost;
                report.over_budget = over;
                report.classic_triangles =
                    read[word::CLASSIC_TRIANGLES].min(view.cull.classic_triangles);
            });
        }
        self.buffers = view.cull.buffers.clone();
        // Offered before it is written: the drawer asks whether a source is live before this pass runs.
        self.source
            .set(view.table.classic.then(|| ClassicSourceBuffers {
                instances: self.buffers.rows.clone(),
                visible: self.buffers.visible.clone(),
                indirect: self.buffers.draws.clone(),
                segments: Arc::clone(&view.table.segments),
            }));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let mut view = lock(&self.view);
        let view = &mut *view;
        view.params = None;
        let mut cmds = ctx.graphics_cmds();
        let Some(rows) = self.io.scene.buffers(ctx) else {
            // Nothing to list from: the drawers still read this frame's counts.
            cmds.clear_buffer(&self.buffers.count, 0, None);
            cmds.clear_buffer(&self.buffers.draws, 0, None);
            cmds.clear_buffer(&self.buffers.dispatch, 0, None);
            self.last_origin = None;
            return Ok(());
        };
        let run = view.run.gate.is_open() && view.run.gate.pipelines_ready();
        let pyramid = ctx
            .written(self.io.hiz_last)
            .then(|| ctx.view(self.io.hiz_last));
        // The pyramid holds the last frame's depth from the last frame's origin, and what it hides is
        // only put off: where nothing looks again (no run) it is not asked.
        let last = run
            && view.run.tests_depth() == Some(true)
            && ctx.frame_num > 0
            && self.last_origin == Some(ctx.world_origin)
            && pyramid.is_some();
        self.last_origin = Some(ctx.world_origin);
        let flags = if last { FLAG_LAST_DEPTH } else { 0 } | if run { FLAG_RUN } else { 0 };
        let params = view.cull.params(
            &view.table,
            ctx.camera_data.view_proj,
            ctx.world_origin,
            ctx.height,
            flags,
        );
        ctx.write_buffer(view.cull.uniforms(), 0, bytemuck::bytes_of(&params));
        view.params = run.then_some(params);
        view.cull.record(
            ctx.device,
            &mut cmds,
            &inputs(ctx.camera, &rows),
            &view.table,
            pyramid.as_ref().filter(|_| last),
        );
        if let Some(state) = view.state.take() {
            view.cull.count_run(&mut cmds, &state);
        }
        if !run {
            view.cull.count(ctx.device, &mut cmds);
        }
        Ok(())
    }
}

impl RenderPass for MeshSetLatePass {
    fn name(&self) -> &'static str {
        "MeshSetLate"
    }

    fn is_member(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        lock(&self.view).run.gate.is_open()
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        _ctx: &DescriptorContext<'a>,
        _storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        None
    }

    fn prepare(&mut self, _ctx: &PrepareContext) -> HelioResult<()> {
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let mut view = lock(&self.view);
        let view = &mut *view;
        let Some(params) = view.params.take() else {
            return Ok(());
        };
        let mut cmds = ctx.graphics_cmds();
        let run = ctx.try_value(self.io.cull);
        if let (Some(run), Some(rows)) = (run, self.io.scene.buffers(ctx)) {
            // The queue's size is known since the run's first half was prepared. Both halves of the
            // cull read one block; only this half reads the queue.
            ctx.write_buffer(
                view.cull.uniforms(),
                0,
                bytemuck::bytes_of(&Params {
                    queue: run.queue_capacity,
                    ..params
                }),
            );
            let hiz_late = ctx.try_view(self.io.hiz_late);
            view.cull.record_late(
                ctx.device,
                &mut cmds,
                &inputs(ctx.camera, &rows),
                hiz_late.as_ref(),
                &run.state,
                &run.queues,
            );
            view.state = Some(run.state.clone());
        }
        view.cull.count(ctx.device, &mut cmds);
        Ok(())
    }
}
