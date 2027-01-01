//! The coarse sun map (`helio_light_api::coarse_sun`): the traced casters' sun
//! transmittance over a square window of the plane across the sun, for readers
//! that sample the sun in mid-air (ray fog's march, setting
//! `impostors.fog_shadows`). One bounded lookup a texel over the tracer's
//! grid, built again only when the grid's key, the snapped window or the
//! snapped start of its lines changes,
//! decided on the GPU. Built only while a reader demands the frame row.

use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Ports, Value};
use helio_core::{PassContext, PassIo, PortReads, RenderPass, Result as HelioResult};
use helio_light_api::{CoarseSunFrame, COARSE_SUN_FRAME, COARSE_SUN_MAP, COARSE_SUN_TEXEL_BYTES};
use helio_mesh_api::{ObjectBatchFrameData, OBJECT_BATCH};

use super::*;

/// Passes of a graph that reads the map would be nothing without the grid.
const WITHOUT_MAP: &str = "the coarse sun map is unavailable, fog reads no traced shadows";

/// `MAP_SNAP` of `traced_map.wgsl`: the window moves by this many texels.
pub const MAP_SNAP_TEXELS: f32 = 64.0;

/// The builder's shader as given to the shader loader.
pub fn map_source() -> String {
    format!(
        "enable wgpu_binding_array;\n{}\n{}",
        include_str!("../../shaders/traced_map.wgsl"),
        core_source()
    )
}

/// `MapParams` of `traced_map.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct MapParams {
    /// Texels along a side, a multiple of 8.
    pub side: u32,
    /// How many of the sun's nearest cascades keep every caster.
    pub kept_cascades: u32,
    /// 1 while the traced casters are left out of the sun's faces.
    pub traced: u32,
    /// Half the window's side (m).
    pub reach: f32,
}

/// What a build reads of the frame.
pub struct MapInputs<'a> {
    pub camera: &'a wgpu::Buffer,
    /// The light list (`helio_light_api::LIGHT_LIST`).
    pub lights: &'a wgpu::Buffer,
    pub matrices: &'a wgpu::Buffer,
    pub grid: &'a GridBuffers,
    pub instances: &'a wgpu::Buffer,
    pub coordinate_spaces: &'a wgpu::Buffer,
    /// Moves with the atlases; [`Self::depths`] is asked again when it does.
    pub atlas_revision: u64,
    /// The depth view of every traced slot (`TRACED_SLOTS`), a stand-in where
    /// nothing is resident; `None` for [`CoarseSunBuilder::no_atlas`].
    pub depths: &'a dyn Fn(u32) -> Option<wgpu::TextureView>,
}

/// The GPU map build, apart from the graph (the pass and its test).
pub struct CoarseSunBuilder {
    core_layout: wgpu::BindGroupLayout,
    map_layout: wgpu::BindGroupLayout,
    decide: wgpu::ComputePipeline,
    build: wgpu::ComputePipeline,
    sampler: wgpu::Sampler,
    /// Stands in for a slot with nothing resident.
    pub no_atlas: wgpu::TextureView,
    no_matrices: wgpu::Buffer,
    params: wgpu::Buffer,
    state: wgpu::Buffer,
    dispatch: wgpu::Buffer,
    indirect: wgpu::Buffer,
    core: Option<(u64, [wgpu::Buffer; 7], wgpu::BindGroup)>,
    held: Option<([wgpu::Buffer; 5], wgpu::BindGroup)>,
}

impl CoarseSunBuilder {
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_coverage_once(device, false)
    }

    /// [`Self::new`], taking a crown's coverage once if `coverage_once`
    /// (`impostors.traced_coverage_once`).
    pub fn with_coverage_once(device: &wgpu::Device, coverage_once: bool) -> Self {
        use Bind::{Read, Uniform, Write};
        let core_layout = core_layout(device);
        let map_layout = layout(
            device,
            "Coarse Sun Map",
            &[Uniform, Read, Read, Read, Write, Write, Write, Write],
        );
        let source = map_source();
        let module = helio_core::shader::module_with(
            device,
            "Coarse Sun Map",
            source.as_str(),
            &traced_snippets(),
        );
        let [decide, build] = ["decide", "build"].map(|entry| {
            compute(
                device,
                &module,
                &[&core_layout, &map_layout],
                entry,
                &march_constants(coverage_once),
            )
        });
        let storage = wgpu::BufferUsages::STORAGE;
        Self {
            core_layout,
            map_layout,
            decide,
            build,
            sampler: atlas_sampler(device),
            no_atlas: atlas_stand_in(device),
            no_matrices: buffer(
                device,
                "Coarse Sun No Shadow Matrices",
                std::mem::size_of::<helio_light_api::GpuShadowMatrix>() as u64,
                storage,
            ),
            params: buffer(
                device,
                "Coarse Sun Params",
                std::mem::size_of::<MapParams>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            state: buffer(
                device,
                "Coarse Sun State",
                36,
                storage | wgpu::BufferUsages::COPY_SRC,
            ),
            dispatch: buffer(
                device,
                "Coarse Sun Dispatch",
                12,
                storage | wgpu::BufferUsages::COPY_SRC,
            ),
            indirect: buffer(
                device,
                "Coarse Sun Indirect",
                12,
                wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            ),
            core: None,
            held: None,
        }
    }

    /// The build state's words: what the map was built from, and word 7 how
    /// often.
    pub fn state(&self) -> &wgpu::Buffer {
        &self.state
    }

    /// The frame row and the map a graph publishes, `side` texels a side.
    pub fn outputs(device: &wgpu::Device, side: u32) -> (wgpu::Buffer, wgpu::Buffer) {
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        (
            buffer(
                device,
                "Coarse Sun Frame",
                std::mem::size_of::<CoarseSunFrame>() as u64,
                storage,
            ),
            buffer(
                device,
                "Coarse Sun Map",
                u64::from(side) * u64::from(side) * COARSE_SUN_TEXEL_BYTES,
                storage,
            ),
        )
    }

    /// Records this frame's decision and, when the key changed, the build into
    /// `map`; `frame` is written every time.
    #[expect(clippy::too_many_arguments)] // The frame's inputs, its writer and the two outputs.
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        cmds: &mut helio_core::CommandRecorder<'_>,
        write: &dyn Fn(&wgpu::Buffer, u64, &[u8]),
        inputs: &MapInputs<'_>,
        params: MapParams,
        frame: &wgpu::Buffer,
        map: &wgpu::Buffer,
    ) {
        write(&self.params, 0, bytemuck::bytes_of(&params));
        let core_key = [
            &inputs.grid.frame,
            &inputs.grid.cells,
            &inputs.grid.refs,
            &inputs.grid.trees,
            inputs.instances,
            inputs.coordinate_spaces,
            &inputs.grid.descs,
        ]
        .map(wgpu::Buffer::clone);
        if self
            .core
            .as_ref()
            .is_none_or(|(revision, key, _)| *revision != inputs.atlas_revision || *key != core_key)
        {
            let bound = core_group(
                device,
                &self.core_layout,
                &core_key,
                &self.no_atlas,
                &self.sampler,
                inputs.depths,
            );
            self.core = Some((inputs.atlas_revision, core_key, bound));
        }
        let matrices = inputs.matrices;
        let key = [inputs.camera, inputs.lights, matrices, frame, map].map(wgpu::Buffer::clone);
        if self.held.as_ref().is_none_or(|(held, _)| *held != key) {
            let bound = group(
                device,
                &self.map_layout,
                [
                    &self.params,
                    &key[0],
                    &key[1],
                    &key[2],
                    &key[3],
                    &key[4],
                    &self.state,
                    &self.dispatch,
                ]
                .iter()
                .map(|b| b.as_entire_binding())
                .collect(),
            );
            self.held = Some((key, bound));
        }
        let (Some((_, _, core)), Some((_, bound))) = (self.core.as_ref(), self.held.as_ref())
        else {
            return;
        };
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Coarse Sun Map: decide"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.decide);
            pass.set_bind_group(0, core, &[]);
            pass.set_bind_group(1, bound, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        cmds.copy_buffer_to_buffer(&self.dispatch, 0, &self.indirect, 0, 12);
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Coarse Sun Map: build"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.build);
        pass.set_bind_group(0, core, &[]);
        pass.set_bind_group(1, bound, &[]);
        pass.dispatch_workgroups_indirect(&self.indirect, 0);
    }

    /// The matrices bound where the frame has none.
    pub fn no_matrices(&self) -> &wgpu::Buffer {
        &self.no_matrices
    }
}

/// The ports of [`CoarseSunPass`].
#[derive(Clone, Copy)]
pub struct CoarseSunPorts {
    draws: Opt<Value<SharedDraws>>,
    grid: [Opt<Buffer>; 5],
    batch: Opt<Value<ObjectBatchFrameData>>,
    coords: Opt<Buffer>,
    lights: Port<Buffer>,
    matrices: Opt<Buffer>,
    frame: Port<Buffer>,
    map: Port<Buffer>,
}

impl Ports for CoarseSunPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            draws: io.maybe("impostor_draws", DRAWS),
            grid: GRID.map(|column| io.maybe(column.name, column)),
            batch: io.maybe("object_batch", OBJECT_BATCH),
            coords: io.host_maybe("coordinate_spaces", COORDINATE_SPACES),
            lights: io.scene(helio_light_api::SCENE_LIGHTS),
            matrices: io.maybe("shadow_matrices", helio_light_api::SHADOW_MATRICES),
            frame: io.publish("coarse_sun_frame", COARSE_SUN_FRAME),
            map: io.publish("coarse_sun_map", COARSE_SUN_MAP),
        }
    }
}

/// Publishes the map for the frame's readers.
pub struct CoarseSunPass {
    decls: Vec<PortDecl>,
    ports: CoarseSunPorts,
    runtime: ImpostorRuntime,
    traced: SharedTraced,
    kit: Lazy<CoarseSunBuilder>,
    frame: wgpu::Buffer,
    map: wgpu::Buffer,
    side: u32,
    reach: f32,
    /// One coverage decision a crown (`impostors.traced_coverage_once`).
    coverage_once: bool,
}

impl CoarseSunPass {
    pub fn new(
        device: &wgpu::Device,
        runtime: ImpostorRuntime,
        traced: SharedTraced,
        side: u32,
        reach: f32,
    ) -> Self {
        let (decls, ports) = CoarseSunPorts::declared(Vec::new());
        let (frame, map) = CoarseSunBuilder::outputs(device, side);
        Self {
            decls,
            ports,
            runtime,
            traced,
            kit: Lazy::new(),
            frame,
            map,
            side,
            reach,
            coverage_once: false,
        }
    }

    /// Whether a ray takes a crown's coverage once
    /// (`impostors.traced_coverage_once`).
    pub fn coverage_once(mut self, once: bool) -> Self {
        self.coverage_once = once;
        self
    }
}

impl RenderPass for CoarseSunPass {
    fn name(&self) -> &'static str {
        "ImpostorCoarseSun"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish_buffer(self.ports.frame, &self.frame);
        ports.publish_buffer(self.ports.map, &self.map);
    }

    /// Its programs are made off the frame.
    fn needs_frame(&self) -> bool {
        self.kit.compiling()
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let ports = self.ports;
        // No reader this frame: nothing to keep current.
        if !ctx.demanded(ports.frame) {
            return Ok(());
        }
        let device = ctx.device;
        let once = self.coverage_once;
        let kit = self.kit.poll(
            device,
            "Compile coarse sun map",
            WITHOUT_MAP,
            move |device| CoarseSunBuilder::with_coverage_once(device, once),
        );
        let draws = ctx.try_value(ports.draws);
        let grid = ports.grid.map(|port| ctx.try_buffer(port));
        let batch = ctx.try_value(ports.batch);
        let coords = ctx.try_buffer(ports.coords);
        let lights = ctx.rows(ports.lights);
        let matrices = ctx.try_buffer(ports.matrices);
        let (
            Some(kit),
            Some(shared),
            [Some(frame), Some(cells), Some(refs), Some(trees), Some(descs)],
            Some(batch),
            Some(coords),
            Some(lights),
        ) = (kit, draws, grid, batch, coords, lights)
        else {
            // No grid, so no map: readers see none.
            ctx.graphics_cmds().clear_buffer(&self.frame, 0, None);
            return Ok(());
        };
        let grid = GridBuffers {
            frame,
            cells,
            refs,
            trees,
            descs,
        };
        let traced = self.runtime.traced_shadows() && self.traced.casters_left_out();
        let matrices = matrices.unwrap_or_else(|| kit.no_matrices().clone());
        let draws = lock(&shared);
        let depths = |slot: u32| {
            draws
                .atlas(slot)
                .map(|atlas| atlas.textures()[1].create_view(&Default::default()))
        };
        let inputs = MapInputs {
            camera: ctx.camera,
            lights: &lights.buffer,
            matrices: &matrices,
            grid: &grid,
            instances: &batch.instances,
            coordinate_spaces: &coords,
            atlas_revision: draws.revision().unwrap_or(0),
            depths: &depths,
        };
        let params = MapParams {
            side: self.side,
            kept_cascades: self.runtime.traced_first_cascade(),
            traced: u32::from(traced),
            reach: self.reach,
        };
        let mut cmds = ctx.graphics_cmds();
        kit.record(
            device,
            &mut cmds,
            &|buffer, offset, data| ctx.write_buffer(buffer, offset, data),
            &inputs,
            params,
            &self.frame,
            &self.map,
        );
        Ok(())
    }
}
