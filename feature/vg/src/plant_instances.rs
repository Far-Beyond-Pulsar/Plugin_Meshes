//! Mesh objects drawn as composed plants: the instances of their run
//! ([`helio_mesh_api::VG_PLANTS`]).
//!
//! The meshes' scene derivation lists the objects whose plant is ready
//! (`helio_mesh_api::MESH_PLANT_LIST`) and takes them out of the other draws.
//! While it lists any, [`VgPlantInstancesPass`] expands each, per view: a plant
//! small on screen as one instance of its proxy, any other as one composed
//! instance a placement in view, each with its object rows. The run culls,
//! rasterizes and shades them against the depth the frame holds, in the one
//! cluster store (its page requests join the frame's feedback).
//!
//! The work follows the plants listed and their placements. The buffers grow
//! from the totals the GPU found (read back a frame or two later); a frame that
//! finds more than they hold draws the ones that fit.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bytemuck::{Pod, Zeroable};
use helio_core::graph::ports::{Buffer, Io, Port, PortDecl, Ports};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_vg_format::GpuVgInstance;

/// `vg_plant_instances.wgsl`'s `PlantParams`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    instance_capacity: u32,
    object_capacity: u32,
    job_capacity: u32,
    view_height: u32,
    limits: [f32; 4],
}

/// The fewest instances, object rows and composed plants the buffers hold.
const MIN_INSTANCES: u32 = 1024;
const MIN_OBJECTS: u32 = 4096;
const MIN_JOBS: u32 = 256;
const OBJECT_ROW_BYTES: u64 = std::mem::size_of::<helio_mesh_api::StaticObjectRow>() as u64;
const INSTANCE_BYTES: u64 = std::mem::size_of::<GpuVgInstance>() as u64;
const JOB_BYTES: u64 = 8;
/// The projected error, in pixels, under which a plant may draw as its proxy.
const PROXY_MAX_ERROR_PIXELS: f32 = 1.0;
/// How far, in pixels, a placement's parts may reach past its sphere (the part rules'
/// enlargement).
const PLACEMENT_GROWTH_PIXELS: f32 = 8.0;
/// `work`'s words: the list dispatch, instances, object rows, jobs, overflow, the compose
/// dispatch.
const WORK_WORDS: u64 = 12;
const W_INSTANCES: u64 = 3;
const W_COMPOSE_DISPATCH: u64 = 7;
/// Words read back, from [`W_INSTANCES`]: instances, object rows, jobs, overflow.
const READBACK_WORDS: u64 = 4;
/// Read-backs in a row that must find dropped rows before it is a finding.
const DROPS_PERSIST: u32 = 30;

/// The ports of [`VgPlantInstancesPass`].
#[derive(Clone, Copy)]
pub(crate) struct VgPlantInstancesPorts {
    list: Port<Buffer>,
    count: Port<Buffer>,
    scene_objects: Port<Buffer>,
    geometry: Port<Buffer>,
    sections: Port<Buffer>,
    composed: Port<Buffer>,
    placements: Port<Buffer>,
    parts: Port<Buffer>,
    out_instances: Port<Buffer>,
    out_objects: Port<Buffer>,
    out_count: Port<Buffer>,
    out_parts: Port<Buffer>,
}

impl Ports for VgPlantInstancesPorts {
    fn declare(io: &mut Io) -> Self {
        let out = const {
            match helio_mesh_api::vg_run_instances(&helio_mesh_api::VG_PLANTS) {
                Some(columns) => columns,
                None => panic!("the plants' run reads published instances"),
            }
        };
        let count = match out.count {
            Some(count) => count,
            None => panic!("the plants' run counts its rows"),
        };
        let out_parts = helio_mesh_api::vg_run_composed_parts(&helio_mesh_api::VG_PLANTS)
            .expect("the plants' run draws composed instances");
        Self {
            list: io.scene(helio_mesh_api::MESH_PLANT_LIST),
            count: io.scene(helio_mesh_api::MESH_PLANT_COUNT),
            scene_objects: io.scene(helio_mesh_api::STATIC_OBJECTS),
            geometry: io.scene(helio_mesh_api::OWNED_GEOMETRY),
            sections: io.scene(helio_mesh_api::OWNED_GEOMETRY_SECTIONS),
            composed: io.scene(helio_mesh_api::OWNED_COMPOSED),
            placements: io.scene(helio_mesh_api::OWNED_PLACEMENTS),
            parts: io.scene(helio_mesh_api::OWNED_COMPOSED_PARTS),
            out_instances: io.publish("plant_instances_out", out.instances),
            out_objects: io.publish("plant_objects_out", out.objects),
            out_count: io.publish("plant_count_out", count),
            out_parts: io.publish("plant_parts_out", out_parts),
        }
    }
}

fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage,
        mapped_at_creation: false,
    })
}

fn storage(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    buffer(
        device,
        label,
        size,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
    )
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// One compute stage over the bound group: a dispatch of one workgroup, or of `indirect`'s.
fn stage(
    cmds: &mut helio_core::CommandRecorder<'_>,
    group: &wgpu::BindGroup,
    label: &str,
    pipeline: &helio_core::shader::DeferredCompute,
    indirect: Option<&wgpu::Buffer>,
) {
    let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    match indirect {
        Some(args) => pass.dispatch_workgroups_indirect(args, 0),
        None => pass.dispatch_workgroups(1, 1, 1),
    }
}

/// The capacity that holds `asked` rows, within what the device binds.
fn grown(held: u32, asked: u32, min: u32, most: u32) -> u32 {
    let wanted = if asked > held {
        asked.checked_next_power_of_two().unwrap_or(u32::MAX)
    } else {
        held
    };
    wanted.max(min).min(most)
}

struct Stages {
    args: helio_core::shader::DeferredCompute,
    list: helio_core::shader::DeferredCompute,
    compose_args: helio_core::shader::DeferredCompute,
    compose: helio_core::shader::DeferredCompute,
    finish: helio_core::shader::DeferredCompute,
}

/// Publishes [`helio_mesh_api::VG_PLANTS`]'s instances.
pub struct VgPlantInstancesPass {
    decls: Vec<PortDecl>,
    ports: VgPlantInstancesPorts,
    stages: Stages,
    layout: wgpu::BindGroupLayout,
    bind_group: helio_core::CachedBindGroup,
    params: wgpu::Buffer,
    work: wgpu::Buffer,
    dispatch: wgpu::Buffer,
    compose_dispatch: wgpu::Buffer,
    instances: wgpu::Buffer,
    objects: wgpu::Buffer,
    jobs: wgpu::Buffer,
    out_count: wgpu::Buffer,
    /// The composed part table this frame (published as the run's).
    parts: Option<wgpu::Buffer>,
    parts_stand_in: wgpu::Buffer,
    /// Instances, object rows, jobs.
    capacity: [u32; 3],
    most: [u32; 3],
    readback: Option<(helio_core::gpu_cache::PooledBuffer, Arc<AtomicBool>, bool)>,
    readbacks: helio_core::gpu_cache::ReadbackPool,
    dropped_streak: u32,
    run: helio_mesh_api::MeshPlantRun,
}

impl VgPlantInstancesPass {
    /// The snippets [`Self::SOURCE`] uses.
    pub const SNIPPETS: [helio_core::shader::ShaderSnippet; 8] = [
        helio_mesh_api::VG_FORMAT_SNIPPET,
        helio_mesh_api::OBJECT_ROW_SNIPPET,
        helio_mesh_api::IMPOSTOR_READY_SNIPPET,
        helio_mesh_api::OWNED_GEOMETRY_SNIPPET,
        helio_mesh_api::OWNED_COMPOSED_SNIPPET,
        helio_mesh_api::CROWN_SKY_SNIPPET,
        helio_mesh_api::CLADE_FORM_SNIPPET,
        helio_mesh_api::FRUSTUM_SNIPPET,
    ];

    /// The kernels' WGSL before its snippets resolve.
    pub const SOURCE: &'static str = include_str!("../shaders/vg_plant_instances.wgsl");

    /// The pass, opening `run`'s gate while it is a member.
    pub fn new(device: &wgpu::Device, run: helio_mesh_api::MeshPlantRun) -> Self {
        run.gate().set(false);
        let module = helio_core::shader::module_with(
            device,
            "VgPlantInstances",
            Self::SOURCE,
            &Self::SNIPPETS,
        );
        // 0 the uniforms, 1..=8 inputs, 9..=13 written.
        let entries: Vec<wgpu::BindGroupLayoutEntry> = (0..14)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: match binding {
                        0 => wgpu::BufferBindingType::Uniform,
                        1..=8 => wgpu::BufferBindingType::Storage { read_only: true },
                        _ => wgpu::BufferBindingType::Storage { read_only: false },
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("VgPlantInstances"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("VgPlantInstances"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry_point: &str| {
            helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(entry_point),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };
        let stages = Stages {
            args: pipeline("cs_args"),
            list: pipeline("cs_list"),
            compose_args: pipeline("cs_compose_args"),
            compose: pipeline("cs_compose"),
            finish: pipeline("cs_finish"),
        };
        let limits = device.limits();
        let bound = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let most = |bytes: u64| u32::try_from(bound / bytes).unwrap_or(u32::MAX);
        let most = [
            most(INSTANCE_BYTES),
            most(OBJECT_ROW_BYTES),
            most(JOB_BYTES),
        ];
        let capacity = [MIN_INSTANCES, MIN_OBJECTS, MIN_JOBS];
        let [instances, objects, jobs] = Self::rows(device, capacity);
        let indirect = wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST;
        let (decls, ports) = VgPlantInstancesPorts::declared(Vec::new());
        Self {
            decls,
            ports,
            stages,
            layout,
            bind_group: helio_core::CachedBindGroup::default(),
            params: buffer(
                device,
                "VgPlantInstances Params",
                std::mem::size_of::<Params>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            work: storage(device, "VgPlantInstances Work", WORK_WORDS * 4),
            dispatch: buffer(device, "VgPlantInstances Dispatch", 16, indirect),
            compose_dispatch: buffer(device, "VgPlantInstances Compose Dispatch", 16, indirect),
            instances,
            objects,
            jobs,
            out_count: storage(
                device,
                "VgPlantInstances Count",
                u64::from(helio_vg_format::INSTANCE_COUNT_WORDS) * 4,
            ),
            parts: None,
            // A header and one part row, zero (`helio_vg_format::composed::stand_in`).
            parts_stand_in: storage(device, "VgPlantInstances Parts Stand-in", 96),
            capacity,
            most,
            readback: None,
            readbacks: helio_core::gpu_cache::ReadbackPool::new("VgPlantInstances Readback"),
            dropped_streak: 0,
            run,
        }
    }

    fn rows(device: &wgpu::Device, [instances, objects, jobs]: [u32; 3]) -> [wgpu::Buffer; 3] {
        [
            storage(
                device,
                "VgPlantInstances Instances",
                u64::from(instances) * INSTANCE_BYTES,
            ),
            storage(
                device,
                "VgPlantInstances Objects",
                u64::from(objects) * OBJECT_ROW_BYTES,
            ),
            storage(device, "VgPlantInstances Jobs", u64::from(jobs) * JOB_BYTES),
        ]
    }

    /// Grows the buffers to the totals last asked for, once their copy is read.
    fn follow_totals(&mut self, device: &wgpu::Device) {
        let Some((buffer, ready, mapping)) = self.readback.as_mut() else {
            return;
        };
        if !*mapping {
            buffer.map_read(Arc::clone(ready));
            *mapping = true;
            return;
        }
        if !ready.load(Ordering::Acquire) {
            return;
        }
        let totals = {
            let view = buffer.slice(..READBACK_WORDS * 4).get_mapped_range();
            view.map(|bytes| {
                let word = |i: usize| {
                    u32::from_le_bytes([
                        bytes[i * 4],
                        bytes[i * 4 + 1],
                        bytes[i * 4 + 2],
                        bytes[i * 4 + 3],
                    ])
                };
                [word(0), word(1), word(2), word(3)]
            })
            .unwrap_or([0; 4])
        };
        buffer.unmap();
        self.readback = None;
        let [instances, objects, jobs, dropped] = totals;
        self.dropped_streak = if dropped > 0 {
            self.dropped_streak.saturating_add(1)
        } else {
            0
        };
        let [held, most] = [self.capacity, self.most];
        let capacity = [
            grown(held[0], instances, MIN_INSTANCES, most[0]),
            grown(held[1], objects, MIN_OBJECTS, most[1]),
            grown(held[2], jobs, MIN_JOBS, most[2]),
        ];
        if capacity != held {
            [self.instances, self.objects, self.jobs] = Self::rows(device, capacity);
            self.capacity = capacity;
        }
    }
}

impl RenderPass for VgPlantInstancesPass {
    fn name(&self) -> &'static str {
        "VgPlantInstances"
    }

    /// A member while the scene lists plants; the run's passes are members exactly then (the
    /// graph asks this pass before them, in build order).
    fn is_member(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        let listed = self.run.listed();
        self.run.gate().set(listed);
        listed
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        self.run.gate().set(false);
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn diagnostics(&self) -> Option<String> {
        (self.dropped_streak >= DROPS_PERSIST).then(|| {
            "WARNING: Some parts of nearby plants are not drawn: there are more of them than the graphics card has room \
             for. Use fewer plants as mesh objects, or lower Near Tree Detail."
                .to_string()
        })
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.follow_totals(ctx.device);
        self.parts = ctx
            .ports
            .rows(self.ports.parts)
            .map(|rows| rows.buffer.clone());
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        // Every row starts disabled and the count at zero, so a frame that cannot look leaves
        // none of last frame's.
        {
            let mut cmds = ctx.graphics_cmds();
            cmds.clear_buffer(&self.instances, 0, None);
            cmds.clear_buffer(&self.out_count, 0, None);
            cmds.clear_buffer(&self.work, 0, None);
        }
        let ports = self.ports;
        let rows = |port: Port<Buffer>| ctx.rows(port).map(|rows| rows.buffer.clone());
        let (
            Some(list),
            Some(count),
            Some(objects),
            Some(geometry),
            Some(sections),
            Some(composed),
            Some(placements),
        ) = (
            rows(ports.list),
            rows(ports.count),
            rows(ports.scene_objects),
            rows(ports.geometry),
            rows(ports.sections),
            rows(ports.composed),
            rows(ports.placements),
        )
        else {
            return Ok(());
        };
        let camera = ctx.camera.clone();
        ctx.queue.write_buffer(
            &self.params,
            0,
            bytemuck::bytes_of(&Params {
                instance_capacity: self.capacity[0],
                object_capacity: self.capacity[1],
                job_capacity: self.capacity[2],
                view_height: ctx.height,
                limits: [PROXY_MAX_ERROR_PIXELS, PLACEMENT_GROWTH_PIXELS, 0.0, 0.0],
            }),
        );
        let group = self
            .bind_group
            .get_or_create(
                ctx.device,
                &wgpu::BindGroupDescriptor {
                    label: Some("VgPlantInstances"),
                    layout: &self.layout,
                    entries: &[
                        entry(0, &self.params),
                        entry(1, &list),
                        entry(2, &count),
                        entry(3, &objects),
                        entry(4, &geometry),
                        entry(5, &sections),
                        entry(6, &composed),
                        entry(7, &placements),
                        entry(8, &camera),
                        entry(9, &self.work),
                        entry(10, &self.instances),
                        entry(11, &self.objects),
                        entry(12, &self.jobs),
                        entry(13, &self.out_count),
                    ],
                },
            )
            .clone();
        let mut cmds = ctx.graphics_cmds();
        stage(&mut cmds, &group, "VgPlants Args", &self.stages.args, None);
        cmds.copy_buffer_to_buffer(&self.work, 0, &self.dispatch, 0, 12);
        stage(
            &mut cmds,
            &group,
            "VgPlants List",
            &self.stages.list,
            Some(&self.dispatch),
        );
        stage(
            &mut cmds,
            &group,
            "VgPlants Compose Args",
            &self.stages.compose_args,
            None,
        );
        cmds.copy_buffer_to_buffer(
            &self.work,
            W_COMPOSE_DISPATCH * 4,
            &self.compose_dispatch,
            0,
            12,
        );
        stage(
            &mut cmds,
            &group,
            "VgPlants Compose",
            &self.stages.compose,
            Some(&self.compose_dispatch),
        );
        stage(
            &mut cmds,
            &group,
            "VgPlants Finish",
            &self.stages.finish,
            None,
        );
        // The totals, read back to grow the buffers.
        if self.readback.is_none() {
            let bytes = READBACK_WORDS * 4;
            let buffer = self.readbacks.get(ctx.device, bytes);
            cmds.copy_buffer_to_buffer(&self.work, W_INSTANCES * 4, &buffer, 0, bytes);
            self.readback = Some((buffer, Arc::new(AtomicBool::new(false)), false));
        }
        Ok(())
    }

    fn publish(&self, io: &mut PassIo) {
        io.publish_buffer(self.ports.out_instances, &self.instances);
        io.publish_buffer(self.ports.out_objects, &self.objects);
        io.publish_buffer(self.ports.out_count, &self.out_count);
        io.publish_buffer(
            self.ports.out_parts,
            self.parts.as_ref().unwrap_or(&self.parts_stand_in),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernels parse and validate (no device needed), and the uniforms are the Rust size.
    #[test]
    fn the_shader_validates_and_its_uniforms_match() {
        let source = helio_core::shader::resolve_with(
            VgPlantInstancesPass::SOURCE,
            &VgPlantInstancesPass::SNIPPETS,
        );
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
        let size = module.types.iter().find_map(|(_, ty)| match &ty.inner {
            naga::TypeInner::Struct { span, .. } if ty.name.as_deref() == Some("PlantParams") => {
                Some(*span as usize)
            }
            _ => None,
        });
        assert_eq!(size, Some(std::mem::size_of::<Params>()));
    }

    #[test]
    fn capacities_grow_to_a_power_of_two_within_the_device() {
        assert_eq!(grown(MIN_JOBS, 0, MIN_JOBS, u32::MAX), MIN_JOBS);
        assert_eq!(grown(MIN_JOBS, 300, MIN_JOBS, u32::MAX), 512);
        assert_eq!(grown(512, 10, MIN_JOBS, u32::MAX), 512);
        assert_eq!(grown(MIN_JOBS, 5000, MIN_JOBS, 4096), 4096);
    }
}
