//! Render-graph wrappers of the raster: [`VgRasterEarlyPass`] (phase 0),
//! [`VgHizPass::late`] (Hi-Z of the frame's depth with phase 0 drawn over it,
//! published as `vg_hiz_late` for the late cull) and [`VgRasterLatePass`] (phase 1 delta). The three
//! share one [`VgRasterShared`].
//!
//! Graph order (see `helio-presets`):
//!
//! ```text
//! VgCullEarly -> VgRasterEarly -> VgHizLate -> VgCullLate -> VgRasterLate
//! ```
//!
//! A pass whose cull inputs are not published this frame (virtual geometry
//! idle) records nothing.

use std::sync::{Arc, Mutex, MutexGuard};

use helio_core::graph::ports::{Access, Buffer, Contract, Io, Opt, Port, PortDecl, Texture, Value};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_pass_vg_cull::{
    range_offset, run_columns, state, sw_dispatch_args_offset, sw_masked_dispatch_args_offset,
    VgCullFrameData, VgCullInputsData, ARGS_BYTE_OFFSET, ARGS_PHASE_BYTES, BIN_COUNT, BIN_SW,
    BIN_SW_MASKED,
};
use helio_vg_format::VgRun;
use wgpu::util::DeviceExt;

use crate::{
    VgChainClip, VgMaskedInputs, VgMaskedShare, VgRaster, VgRasterConfig, VgRasterInputs,
    VgRasterStage, VgTargets,
};

/// One run's raster columns.
#[derive(Clone, Copy)]
pub struct VgRasterColumns {
    /// What the shading reads, after phase 0.
    pub raster_early: Contract<Value<VgRasterFrameData>>,
    /// The same after phase 1 (final).
    pub raster: Contract<Value<VgRasterFrameData>>,
    /// The run's [`VgRasterShared`], offered to hosts.
    pub handle: Contract<Value<VgRasterShared>>,
}

/// `run`'s columns.
pub const fn raster_columns(run: &VgRun) -> VgRasterColumns {
    VgRasterColumns {
        raster_early: Contract::<Value<VgRasterFrameData>>::value(
            run.raster_early,
            "helio.vg.raster_frame",
        ),
        raster: Contract::<Value<VgRasterFrameData>>::value(run.raster, "helio.vg.raster_frame"),
        handle: Contract::<Value<VgRasterShared>>::value(
            run.names.raster_early,
            "helio.vg.raster_handle",
        ),
    }
}

/// What the shading reads.
#[derive(Clone)]
pub struct VgRasterFrameData {
    /// `R32Uint` Tier 1 ids, meaningful where [`Self::depth`] is not 0.
    pub vis: wgpu::TextureView,
    /// Tier 1 `Depth32Float` (reversed-Z), 0 where nothing was drawn.
    pub depth: wgpu::TextureView,
    /// Tier 2 keys, `width * height` of `vec2<u32>{id, depth bits}`.
    pub sw_keys: wgpu::Buffer,
    /// Per-tile software-raster counters, `vec2<u32>{triangles, pixel hits}`
    /// (row-major, [`abi::TILE_SIZE`] pixels square); valid after the late pass.
    pub tile_counters: wgpu::Buffer,
    pub width: u32,
    pub height: u32,
    pub tiles: [u32; 2],
}

impl VgRasterFrameData {
    fn of(t: &VgTargets) -> Self {
        Self {
            vis: t.vis_view.clone(),
            depth: t.depth_view.clone(),
            sw_keys: t.sw_keys.clone(),
            tile_counters: t.tile_counters.clone(),
            width: t.width,
            height: t.height,
            tiles: [t.tiles_x, t.tiles_y],
        }
    }
}

/// The frame's portal chains, as a run drawn through them reads them.
#[derive(Clone, Copy)]
struct ChainPorts {
    chains: Opt<Buffer>,
    stages: Opt<Buffer>,
    mask: Opt<Texture>,
    view_remaps: Opt<Buffer>,
}

/// What both raster phases read.
#[derive(Clone, Copy)]
struct RecordPorts {
    inputs: Opt<Value<VgCullInputsData>>,
    instance_context: Opt<Buffer>,
    materials: Port<Buffer>,
    material_table: Opt<Value<helio_mats::MaterialTable>>,
    chain: Option<ChainPorts>,
}

impl RecordPorts {
    fn declare(io: &mut Io, run: &VgRun) -> Self {
        let columns = run_columns(run);
        Self {
            inputs: io.maybe("cull_inputs", columns.inputs),
            instance_context: io.maybe("instance_context", columns.instance_context),
            materials: io.scene(helio_mats::MATERIALS),
            material_table: io.maybe("material_table", helio_mats::MATERIAL_TABLE),
            chain: run.chained().then(|| ChainPorts {
                chains: io.maybe("portal_chains", helio_portal_api::PORTAL_CHAINS),
                stages: io.maybe("portal_stages", helio_portal_api::PORTAL_STAGES),
                mask: io.maybe("portal_mask", helio_portal_api::PORTAL_MASK),
                view_remaps: io.maybe("view_remaps", helio_frame_api::lighting::VIEW_REMAPS),
            }),
        }
    }
}

/// The ports of [`VgRasterEarlyPass`].
#[derive(Clone, Copy)]
pub struct VgRasterEarlyPorts {
    record: RecordPorts,
    cull: Opt<Value<VgCullFrameData>>,
    out: Port<Value<VgRasterFrameData>>,
    handle: Port<Value<VgRasterShared>>,
}

impl VgRasterEarlyPorts {
    pub fn declare(io: &mut Io, run: &VgRun) -> Self {
        let columns = raster_columns(run);
        Self {
            record: RecordPorts::declare(io, run),
            cull: io.maybe("cull_early_data", run_columns(run).cull_early),
            out: io.publish("raster_early_out", columns.raster_early),
            handle: io.offer("raster_handle", columns.handle),
        }
    }
}

/// The ports of [`VgRasterLatePass`].
#[derive(Clone, Copy)]
pub struct VgRasterLatePorts {
    record: RecordPorts,
    early: Opt<Value<VgRasterFrameData>>,
    cull: Opt<Value<VgCullFrameData>>,
    out: Port<Value<VgRasterFrameData>>,
}

impl VgRasterLatePorts {
    pub fn declare(io: &mut Io, run: &VgRun) -> Self {
        let columns = raster_columns(run);
        Self {
            record: RecordPorts::declare(io, run),
            early: io.maybe("raster_early_data", columns.raster_early),
            cull: io.maybe("cull_late_data", run_columns(run).cull),
            out: io.publish("raster_out", columns.raster),
        }
    }
}

fn declared<P>(declare: impl FnOnce(&mut Io) -> P) -> (Vec<PortDecl>, P) {
    let mut io = Io::default();
    let ports = declare(&mut io);
    (io.into_ports(), ports)
}

struct Shared {
    raster: VgRaster,
    targets: Option<VgTargets>,
}

/// The raster and its targets, shared by the three passes.
#[derive(Clone)]
pub struct VgRasterShared(Arc<Mutex<Shared>>);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

impl VgRasterShared {
    pub fn new(device: &wgpu::Device, config: VgRasterConfig) -> Self {
        Self(Arc::new(Mutex::new(Shared {
            raster: VgRaster::new(device, config),
            targets: None,
        })))
    }

    /// Shares the masked pipelines ([`VgRaster::share_masked`]).
    pub fn share_masked(&self, share: &VgMaskedShare) {
        lock(&self.0).raster.share_masked(share);
    }

    /// Starts the masked pipelines' compile ([`VgRaster::start_masked_compile`]).
    pub fn start_pipelines(&self) {
        lock(&self.0).raster.start_masked_compile();
    }

    /// Whether the masked pipelines landed ([`VgRaster::masked_probe`]).
    pub fn masked_probe(&self) -> impl Fn() -> bool + Send + Sync + 'static {
        lock(&self.0).raster.masked_probe()
    }

    /// Whether the masked pipelines are being built now
    /// ([`VgRaster::masked_compiling`]).
    pub fn compiling(&self) -> bool {
        lock(&self.0).raster.masked_compiling()
    }

    /// A virtual geometry debug view is active: its per-tile views read the
    /// software kernels' tile counters, which are written only then.
    pub fn set_debug_view(&self, on: bool) {
        lock(&self.0).raster.config.count_tiles = on;
    }

    /// (Re)create the targets for `width x height`.
    pub fn ensure_targets(&self, device: &wgpu::Device, width: u32, height: u32) {
        let mut shared = lock(&self.0);
        let (w, h) = (width.max(1), height.max(1));
        if shared
            .targets
            .as_ref()
            .is_some_and(|t| t.width == w && t.height == h)
        {
            return;
        }
        let targets = VgTargets::new(device, w, h, &shared.raster);
        shared.targets = Some(targets);
    }

    pub fn uses_tile_fallback(&self) -> bool {
        lock(&self.0).raster.uses_tile_fallback()
    }

    /// Diagnostics (capture / calibration tools only: it BLOCKS on the GPU).
    /// The per-tile Tier 2 counters of the last recorded frame as
    /// `[triangles, depth-passing hits]` per tile, row-major, plus the tile grid.
    pub fn tile_counters_blocking(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<(Vec<[u32; 2]>, [u32; 2])> {
        let (buffer, tiles) = {
            let shared = lock(&self.0);
            let t = shared.targets.as_ref()?;
            (t.tile_counters.clone(), [t.tiles_x, t.tiles_y])
        };
        let bytes = tiles[0] as u64 * tiles[1] as u64 * 8;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("VG tile counters readback"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&buffer, 0, &staging, 0, bytes);
        queue.submit(Some(enc.finish()));
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.expect("map tile counters"));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let data: Vec<u32> = bytemuck::cast_slice(&slice.get_mapped_range().ok()?).to_vec();
        staging.unmap();
        Some((data.chunks_exact(2).map(|c| [c[0], c[1]]).collect(), tiles))
    }
}

/// What a stage's GPU time is listed as: the pass it is part of, then the stage.
fn stage_name(run: &VgRun, phase: u32, stage: VgRasterStage) -> &'static str {
    macro_rules! stages {
        ($pass:literal) => {
            match stage {
                VgRasterStage::Hardware => concat!($pass, ": hardware, one-sided"),
                VgRasterStage::HardwareTwoSided => concat!($pass, ": hardware, two-sided"),
                VgRasterStage::HardwareCutOut => concat!($pass, ": hardware, cut-out"),
                VgRasterStage::Compute => concat!($pass, ": compute, one-sided"),
                VgRasterStage::ComputeCutOut => concat!($pass, ": compute, two-sided and cut-out"),
            }
        };
    }
    match (
        if phase == 0 {
            run.names.raster_early
        } else {
            run.names.raster_late
        },
        phase,
    ) {
        ("VgRasterEarly", _) => stages!("VgRasterEarly"),
        ("VgRasterLate", _) => stages!("VgRasterLate"),
        ("VgRasterEarlySecondary", _) => stages!("VgRasterEarlySecondary"),
        ("VgRasterLateSecondary", _) => stages!("VgRasterLateSecondary"),
        ("VgRasterEarlyFoliage", _) => stages!("VgRasterEarlyFoliage"),
        ("VgRasterLateFoliage", _) => stages!("VgRasterLateFoliage"),
        ("VgRasterEarlySets", _) => stages!("VgRasterEarlySets"),
        ("VgRasterLateSets", _) => stages!("VgRasterLateSets"),
        (_, 0) => stages!("Other run, early raster"),
        _ => stages!("Other run, late raster"),
    }
}

fn record_phase(
    shared: &VgRasterShared,
    ctx: &mut PassContext,
    run: &VgRun,
    ports: &RecordPorts,
    cull: Opt<Value<VgCullFrameData>>,
    phase: u32,
) -> Option<VgRasterFrameData> {
    let data = ctx.try_value(ports.inputs)?;
    let inputs = data.as_inputs();
    let cull = ctx.try_value(cull)?;
    let mut guard = lock(&shared.0);
    let Shared {
        raster, targets, ..
    } = &mut *guard;
    let targets = targets.as_mut()?;
    raster.classic_while_compiling = inputs.classic_while_compiling;
    let hw_offset = ARGS_BYTE_OFFSET + u64::from(phase) * ARGS_PHASE_BYTES;
    // Cut-out clusters need the material table; without it the cull emits none
    // either (it gets the same `materials` buffer).
    let material_rows = ctx.rows(ports.materials);
    let table = ctx.try_value(ports.material_table);
    let views = table.as_ref().map(|table| table.view_refs());
    let textures = table
        .as_ref()
        .zip(views.as_ref())
        .map(|(table, views)| table.bindings(views));
    let masked = match (material_rows.as_ref(), textures) {
        (Some(materials), Some(material_textures)) => Some(VgMaskedInputs {
            materials: &materials.buffer,
            material_textures,
            sw_meta_offset_words: state::RANGES + phase * BIN_COUNT * 2 + BIN_SW_MASKED * 2,
            sw_dispatch_offset: sw_masked_dispatch_args_offset(phase),
        }),
        (materials, textures) => {
            // The cull bins cut-out clusters (and software-class two-sided ones) apart whenever the
            // scene has a material table; with no masked inputs they would vanish unreported.
            static WARNED: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
            let mut warned = WARNED.lock().unwrap_or_else(|p| p.into_inner());
            if !warned.contains(&run.names.raster_early) {
                warned.push(run.names.raster_early);
                log::warn!(
                    "{}: no masked raster inputs (materials {}, material textures {}): masked clusters draw nothing",
                    run.names.raster_early,
                    materials.is_some(),
                    textures.is_some()
                );
            }
            None
        }
    };
    // A run drawn through portal chains: the chains it clips to, as the
    // portals published them this frame.
    let chain = ports.chain.and_then(|chain| {
        Some((
            ctx.try_buffer(chain.chains)?,
            ctx.try_buffer(chain.stages)?,
            ctx.try_view(chain.mask)?,
            ctx.try_buffer(chain.view_remaps)?,
        ))
    });
    let clip =
        inputs
            .remaps
            .zip(chain.as_ref())
            .map(
                |(remaps, (chains, stages, mask, view_remaps))| VgChainClip {
                    remaps,
                    chains,
                    stages,
                    mask,
                    view_remaps,
                },
            );
    let contexts = ctx.try_buffer(ports.instance_context);
    let raster_inputs = VgRasterInputs {
        frame: ctx.frame_num as u32,
        fade_base: cull.fade_base,
        render_scale: ctx.render_scale(),
        camera: ctx.camera,
        view_index: 0,
        pages: inputs.stream.page_pool,
        asset_quant: inputs.stream.asset_quant,
        visible: &cull.visible_clusters,
        vg_instances: inputs.instances,
        objects: inputs.objects,
        published: inputs.published_objects.zip(inputs.composed_parts),
        // The contexts the run's cull wrote this frame, when it publishes them.
        contexts: contexts.as_ref(),
        poses: inputs.poses,
        spaces: inputs.spaces,
        hw_indirect: &cull.state,
        hw_indirect_offset: hw_offset,
        hw_ranges: &cull.state,
        hw_ranges_offset: range_offset(phase, 0),
        sw_meta: &cull.state,
        sw_meta_offset_words: state::RANGES + phase * BIN_COUNT * 2 + BIN_SW * 2,
        sw_dispatch: &cull.state,
        sw_dispatch_offset: sw_dispatch_args_offset(phase),
        masked,
        clip,
    };
    let mut rec = ctx.graphics_cmds();
    let (device, queue) = (ctx.device, ctx.queue);
    // While the renderer times its passes, each stage apart (`stage_name`).
    let timed = ctx.gpu_scopes_enabled();
    let mut time =
        |cmds: &mut helio_core::CommandRecorder<'_>, stage: VgRasterStage, begins: bool| {
            let name = stage_name(run, phase, stage);
            if begins {
                ctx.begin_gpu_scope(cmds, name);
            } else {
                ctx.end_gpu_scope(cmds, name);
            }
        };
    let timer: Option<crate::VgRasterTimer<'_>> = if timed { Some(&mut time) } else { None };
    raster.encode_phase(
        device,
        queue,
        &mut rec,
        targets,
        &raster_inputs,
        phase,
        timer,
    );
    if phase == 1 && crate::probe::enabled(run.names.raster_early) {
        crate::probe::record(
            ctx.device,
            &mut rec,
            run.names.raster_early,
            &cull.state,
            &cull.visible_clusters,
            inputs.instances,
            inputs.published_objects.zip(inputs.composed_parts),
            inputs.stream.asset_quant,
            cull.bin_capacity,
        );
    }
    Some(VgRasterFrameData::of(targets))
}

/// Phase 0: draw what the early cull selected.
pub struct VgRasterEarlyPass {
    decls: Vec<PortDecl>,
    ports: VgRasterEarlyPorts,
    shared: VgRasterShared,
    published: Option<VgRasterFrameData>,
    run: &'static VgRun,
    gate: Option<helio_vg_format::VgRunGate>,
}

impl VgRasterEarlyPass {
    pub fn shared(&self) -> &VgRasterShared {
        &self.shared
    }

    pub fn new(shared: VgRasterShared, run: &'static VgRun) -> Self {
        let (decls, ports) = declared(|io| VgRasterEarlyPorts::declare(io, run));
        Self {
            decls,
            ports,
            shared,
            published: None,
            run,
            gate: None,
        }
    }

    /// Schedule this pass only while `gate` is open (a run whose content
    /// another pass decides, [`helio_vg_format::VgRunGate`]).
    pub fn with_gate(mut self, gate: helio_vg_format::VgRunGate) -> Self {
        self.gate = Some(gate);
        self
    }
}

impl RenderPass for VgRasterEarlyPass {
    /// A gated run's pass is a member only while its gate is open.
    fn is_member(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.gate.as_ref().is_none_or(|gate| gate.is_open())
    }

    fn name(&self) -> &'static str {
        self.run.names.raster_early
    }

    /// Masked geometry is not drawn until its pipelines are built.
    fn needs_frame(&self) -> bool {
        self.shared.compiling()
    }

    /// The painted virtual geometry views read the tile counters.
    fn set_debug_mode(&mut self, mode: u32) {
        self.shared
            .set_debug_view(helio_vg_format::debug_view::VgDebugView::from_id(mode).is_some());
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn offer(&self, io: &mut PassIo) {
        io.publish(self.ports.handle, self.shared.clone());
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        if ctx.ports.try_value(self.ports.record.inputs).is_some() {
            self.shared
                .ensure_targets(ctx.device, ctx.width, ctx.height);
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.published = record_phase(
            &self.shared,
            ctx,
            self.run,
            &self.ports.record,
            self.ports.cull,
            0,
        );
        Ok(())
    }

    fn publish(&self, io: &mut PassIo) {
        if let Some(published) = &self.published {
            io.publish(self.ports.out, published.clone());
        }
    }
}

/// Phase 1: draw the late cull's delta.
pub struct VgRasterLatePass {
    decls: Vec<PortDecl>,
    ports: VgRasterLatePorts,
    shared: VgRasterShared,
    published: Option<VgRasterFrameData>,
    run: &'static VgRun,
    gate: Option<helio_vg_format::VgRunGate>,
}

impl VgRasterLatePass {
    pub fn new(shared: VgRasterShared, run: &'static VgRun) -> Self {
        let (decls, ports) = declared(|io| VgRasterLatePorts::declare(io, run));
        Self {
            decls,
            ports,
            shared,
            published: None,
            run,
            gate: None,
        }
    }

    /// Schedule this pass only while `gate` is open (a run whose content
    /// another pass decides, [`helio_vg_format::VgRunGate`]).
    pub fn with_gate(mut self, gate: helio_vg_format::VgRunGate) -> Self {
        self.gate = Some(gate);
        self
    }
}

impl RenderPass for VgRasterLatePass {
    /// A gated run's pass is a member only while its gate is open.
    fn is_member(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.gate.as_ref().is_none_or(|gate| gate.is_open())
    }

    fn name(&self) -> &'static str {
        self.run.names.raster_late
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.published = None;
        if ctx.try_value(self.ports.early).is_none() {
            return Ok(());
        }
        self.published = record_phase(
            &self.shared,
            ctx,
            self.run,
            &self.ports.record,
            self.ports.cull,
            1,
        );
        Ok(())
    }

    fn publish(&self, io: &mut PassIo) {
        if let Some(published) = &self.published {
            io.publish(self.ports.out, published.clone());
        }
    }
}

// ── Hi-Z of the phase-0 depth ───────────────────────────────────────────────

/// The pyramid's base: the frame's depth so far (`mip0`), or the nearest of it
/// and of what the run's phase 0 drew, in hardware and in compute
/// (`mip0_with_run`; reversed-Z, a pixel nothing covers is 0).
const HIZ_MIP0_WGSL: &str = r#"
struct P { dst: vec2<u32>, pad: vec2<u32> }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var frame_depth: texture_depth_2d;
@group(0) @binding(2) var dst: texture_storage_2d<r32float, write>;
@group(0) @binding(3) var hw_depth: texture_depth_2d;
// {id, depth bits} a pixel, row by row (`VgTargets::sw_keys`).
@group(0) @binding(4) var<storage, read> sw_keys: array<vec2<u32>>;

@compute @workgroup_size(8, 8)
fn mip0(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid.xy >= p.dst)) { return; }
    textureStore(dst, gid.xy, vec4<f32>(textureLoad(frame_depth, gid.xy, 0), 0.0, 0.0, 1.0));
}

@compute @workgroup_size(8, 8)
fn mip0_with_run(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid.xy >= p.dst)) { return; }
    let hw = max(textureLoad(frame_depth, gid.xy, 0), textureLoad(hw_depth, gid.xy, 0));
    let sw = bitcast<f32>(sw_keys[gid.y * p.dst.x + gid.x].y);
    textureStore(dst, gid.xy, vec4<f32>(max(hw, sw), 0.0, 0.0, 1.0));
}
"#;

struct HizLevel {
    group: wgpu::BindGroup,
    groups: (u32, u32),
}

/// What a [`VgHizPass`] builds its pyramid from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VgHizSource {
    /// The frame's depth with what the run's phase 0 drew over it, into the
    /// run's `hiz_late` (the late cull's).
    PhaseZero,
    /// The frame's depth as the drawers before the run left it, into the run's
    /// `hiz_early` (a run drawn after other drawers, `VgRun::builds_hiz_early`).
    FrameDepth,
}

/// What a pyramid's base is read from.
#[derive(Clone, PartialEq)]
struct HizBase {
    frame_depth: wgpu::TextureView,
    /// The run's phase-0 targets: `VgTargets::depth_view` and `sw_keys`.
    run: Option<(wgpu::TextureView, wgpu::Buffer)>,
}

/// The ports of [`VgHizPass`].
#[derive(Clone, Copy)]
pub struct VgHizPorts {
    inputs: Opt<Value<VgCullInputsData>>,
    depth: Port<Texture>,
    /// What phase 0 drew ([`VgHizSource::PhaseZero`]).
    early: Option<Opt<Value<VgRasterFrameData>>>,
    out: Port<Texture>,
}

impl VgHizPorts {
    pub fn declare(io: &mut Io, run: &VgRun, source: VgHizSource) -> Self {
        let columns = run_columns(run);
        let (label, out) = match source {
            VgHizSource::PhaseZero => ("hiz_late_out", columns.hiz_late),
            VgHizSource::FrameDepth => ("hiz_early_out", columns.hiz_early),
        };
        Self {
            inputs: io.maybe("cull_inputs", columns.inputs),
            depth: io.host("depth", helio_frame_api::gbuffer::DEPTH),
            early: (source == VgHizSource::PhaseZero)
                .then(|| io.maybe("raster_early_data", raster_columns(run).raster_early)),
            out: io.write(label, out, Access::StorageWrite),
        }
    }
}

/// Builds a Hi-Z pyramid ([`VgHizSource`]) into a graph texture the run's cull
/// samples.
pub struct VgHizPass {
    decls: Vec<PortDecl>,
    ports: VgHizPorts,
    run: &'static VgRun,
    source: VgHizSource,
    gate: Option<helio_vg_format::VgRunGate>,
    /// False while the run's cull tests no depth: no pyramid is built.
    wanted: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    mip0: helio_core::shader::DeferredCompute,
    mip0_bgl: wgpu::BindGroupLayout,
    mipn: helio_core::shader::DeferredCompute,
    mipn_bgl: wgpu::BindGroupLayout,
    levels: Vec<HizLevel>,
    /// The size and base sources the level groups were built for.
    built_for: Option<(HizBase, u32, u32)>,
    mip_views: Vec<wgpu::TextureView>,
}

impl VgHizPass {
    /// Schedule this pass only while `gate` is open (a run whose content
    /// another pass decides, [`helio_vg_format::VgRunGate`]).
    pub fn with_gate(mut self, gate: helio_vg_format::VgRunGate) -> Self {
        self.gate = Some(gate);
        self
    }

    /// Schedule this pass only while `wanted` holds (the run's cull says whether it tests depth,
    /// `helio_pass_vg_cull::VgCullEarlyPass::tests_depth`).
    pub fn while_wanted(mut self, wanted: std::sync::Arc<std::sync::atomic::AtomicBool>) -> Self {
        self.wanted = Some(wanted);
        self
    }

    /// The late cull's Hi-Z: the frame's depth with the run's phase 0.
    pub fn late(device: &wgpu::Device, run: &'static VgRun) -> Self {
        Self::new(device, run, VgHizSource::PhaseZero)
    }

    pub fn new(device: &wgpu::Device, run: &'static VgRun, source: VgHizSource) -> Self {
        let cs = wgpu::ShaderStages::COMPUTE;
        let uniform = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: cs,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_tex = wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: cs,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::R32Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let sampled = |binding, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: cs,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bgl = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let with_run = source == VgHizSource::PhaseZero;
        let mut mip0_entries = vec![
            uniform(0),
            sampled(1, wgpu::TextureSampleType::Depth),
            storage_tex,
        ];
        if with_run {
            mip0_entries.push(sampled(3, wgpu::TextureSampleType::Depth));
            mip0_entries.push(wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: cs,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }
        let mip0_bgl = bgl("VG Hiz mip0", &mip0_entries);
        let mipn_bgl = bgl(
            "VG Hiz mipN",
            &[
                uniform(0),
                sampled(1, wgpu::TextureSampleType::Float { filterable: false }),
                storage_tex,
            ],
        );
        let pipeline = |label: &str, source: &str, entry: &str, bgl: &wgpu::BindGroupLayout| {
            let module = helio_core::shader::module(device, label, source);
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };
        let (decls, ports) = declared(|io| VgHizPorts::declare(io, run, source));
        Self {
            decls,
            ports,
            run,
            source,
            gate: None,
            wanted: None,
            mip0: pipeline(
                "VG Hiz mip0",
                HIZ_MIP0_WGSL,
                if with_run { "mip0_with_run" } else { "mip0" },
                &mip0_bgl,
            ),
            mipn: pipeline(
                "VG Hiz mipN",
                helio_pass_hiz::HIZ_REDUCE,
                "main_farthest",
                &mipn_bgl,
            ),
            mip0_bgl,
            mipn_bgl,
            levels: Vec::new(),
            built_for: None,
            mip_views: Vec::new(),
        }
    }

    fn rebuild(
        &mut self,
        device: &wgpu::Device,
        texture: &wgpu::Texture,
        base: HizBase,
        width: u32,
        height: u32,
    ) {
        self.mip_views = (0..texture.mip_level_count())
            .map(|mip| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("VG Hiz mip"),
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        self.levels.clear();
        let mut size = (width.max(1), height.max(1));
        for (mip, dst_view) in self.mip_views.iter().enumerate() {
            let (layout, source, params): (_, wgpu::BindingResource<'_>, [u32; 4]) = if mip == 0 {
                (
                    &self.mip0_bgl,
                    wgpu::BindingResource::TextureView(&base.frame_depth),
                    [size.0, size.1, 0, 0],
                )
            } else {
                (
                    &self.mipn_bgl,
                    wgpu::BindingResource::TextureView(&self.mip_views[mip - 1]),
                    // The level below, then this one.
                    [
                        (width.max(1) >> (mip - 1)).max(1),
                        (height.max(1) >> (mip - 1)).max(1),
                        size.0,
                        size.1,
                    ],
                )
            };
            let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("VG Hiz params"),
                contents: bytemuck::cast_slice(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let mut entries = vec![
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: source,
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(dst_view),
                },
            ];
            if let Some((hw_depth, sw_keys)) = base.run.as_ref().filter(|_| mip == 0) {
                entries.push(wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(hw_depth),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: 4,
                    resource: sw_keys.as_entire_binding(),
                });
            }
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("VG Hiz level"),
                layout,
                entries: &entries,
            });
            self.levels.push(HizLevel {
                group,
                groups: (size.0.div_ceil(8), size.1.div_ceil(8)),
            });
            size = ((size.0 >> 1).max(1), (size.1 >> 1).max(1));
        }
        self.built_for = Some((base, width, height));
    }

    /// Records the pyramid of `frame_depth`, and for the late cull's of `run`
    /// (what the run's phase 0 drew), into `texture`. All are `width x height`.
    #[expect(clippy::too_many_arguments)] // The sources of one pyramid.
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        cmds: &mut helio_core::CommandRecorder<'_>,
        texture: &wgpu::Texture,
        frame_depth: &wgpu::TextureView,
        run: Option<(&wgpu::TextureView, &wgpu::Buffer)>,
        width: u32,
        height: u32,
    ) {
        debug_assert_eq!(run.is_some(), self.source == VgHizSource::PhaseZero);
        let base = HizBase {
            frame_depth: frame_depth.clone(),
            run: run.map(|(depth, keys)| (depth.clone(), keys.clone())),
        };
        if self
            .built_for
            .as_ref()
            .is_none_or(|(built, w, h)| *built != base || (*w, *h) != (width, height))
        {
            self.rebuild(device, texture, base, width, height);
        }
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(self.pass_name()),
            timestamp_writes: None,
        });
        for (mip, level) in self.levels.iter().enumerate() {
            pass.set_pipeline(if mip == 0 { &self.mip0 } else { &self.mipn });
            pass.set_bind_group(0, &level.group, &[]);
            pass.dispatch_workgroups(level.groups.0, level.groups.1, 1);
        }
    }
}

impl VgHizPass {
    fn pass_name(&self) -> &'static str {
        match self.source {
            VgHizSource::PhaseZero => self.run.names.hiz_late,
            VgHizSource::FrameDepth => self.run.names.hiz_early,
        }
    }
}

impl RenderPass for VgHizPass {
    /// A gated run's pass is a member only while its gate is open and its pyramid is wanted.
    fn is_member(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.gate.as_ref().is_none_or(|gate| gate.is_open())
            && self
                .wanted
                .as_ref()
                .is_none_or(|wanted| wanted.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The pyramid's texture is given back while the pass is out, so its views are stale on the way in.
    fn on_leave(&mut self, _device: &wgpu::Device) {
        self.levels.clear();
        self.mip_views.clear();
        self.built_for = None;
    }

    fn name(&self) -> &'static str {
        self.pass_name()
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::RenderSize) {
        self.levels.clear();
        self.mip_views.clear();
        self.built_for = None;
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        // Nothing to cull this frame: no pyramid.
        if ctx.try_value(self.ports.inputs).is_none() {
            return Ok(());
        }
        let early = match self.ports.early {
            Some(port) => {
                let Some(early) = ctx.try_value(port) else {
                    return Ok(());
                };
                Some(early)
            }
            None => None,
        };
        let Some(texture) = ctx.texture(self.ports.out) else {
            return Ok(());
        };
        let depth = ctx.view(self.ports.depth);
        let (device, width, height) = (ctx.device, ctx.width, ctx.height);
        self.record(
            device,
            &mut ctx.graphics_cmds(),
            &texture,
            &depth,
            early.as_ref().map(|e| (&e.depth, &e.sw_keys)),
            width,
            height,
        );
        Ok(())
    }
}

/// The three passes of `run`, sharing one [`VgRasterShared`].
pub struct VgRasterPasses {
    pub shared: VgRasterShared,
    pub early: VgRasterEarlyPass,
    pub hiz_late: VgHizPass,
    pub late: VgRasterLatePass,
}

impl VgRasterPasses {
    pub fn new(device: &wgpu::Device, config: VgRasterConfig, run: &'static VgRun) -> Self {
        let shared = VgRasterShared::new(device, config);
        Self {
            early: VgRasterEarlyPass::new(shared.clone(), run),
            hiz_late: VgHizPass::late(device, run),
            late: VgRasterLatePass::new(shared.clone(), run),
            shared,
        }
    }
}
