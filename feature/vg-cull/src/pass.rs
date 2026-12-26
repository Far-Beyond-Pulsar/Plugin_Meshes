//! Render-graph wrappers: the cull is two passes (early / late) so the Hi-Z
//! build can sit between them.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Texture, Value};
use helio_core::{
    DisplayPixels, PassContext, PassIo, PortReads, PrepareContext, RenderPass,
    Result as HelioResult,
};
use helio_vg_format::VgRun;

use crate::columns::run_columns;
use crate::core::{
    VgCullBuffers, VgCullConfig, VgCullCore, VgCullFrame, VgCullInputsData, VgCullShare,
};

/// What the raster tiers and shading read.
#[derive(Clone)]
pub struct VgCullFrameData {
    /// `array<vec2<u32>>` `{instance_id, cluster_slot}`; bin `b` entry `k` is
    /// at `b * bin_capacity + k` (the vis-buffer visible cluster index).
    pub visible_clusters: wgpu::Buffer,
    /// See [`crate::state`]: counts, stats, ranges, indirect args.
    pub state: wgpu::Buffer,
    /// The job queues, [`Self::queue_capacity`] slots each: the late phase's
    /// is the second. A pass between the halves may add work to it.
    pub queues: wgpu::Buffer,
    pub queue_capacity: u32,
    pub bin_capacity: u32,
    /// The first element of `visible_clusters` holding level fade words (0: no fade,
    /// [`VgCullBuffers::fade_base`]).
    pub fade_base: u32,
    /// 0 after the early pass, 1 after the late pass: the args/ranges block
    /// to draw (the late block is the delta).
    pub phase: u32,
}

fn frame_data(buffers: &VgCullBuffers, phase: u32) -> VgCullFrameData {
    VgCullFrameData {
        visible_clusters: buffers.visible.clone(),
        state: buffers.state.clone(),
        queues: buffers.queues.clone(),
        queue_capacity: buffers.queue_capacity,
        bin_capacity: buffers.bin_capacity,
        fade_base: buffers.fade_base(),
        phase,
    }
}

/// The ports of [`VgCullEarlyPass`].
#[derive(Clone, Copy)]
pub struct VgCullEarlyPorts {
    inputs: Opt<Value<VgCullInputsData>>,
    hiz_early: Opt<Texture>,
    hiz_last: Opt<Texture>,
    cull: Port<Value<VgCullFrameData>>,
    instance_context: Port<Buffer>,
    handle: Port<Value<VgCullHandle>>,
}

impl VgCullEarlyPorts {
    pub fn declare(io: &mut Io, run: &VgRun) -> Self {
        let columns = run_columns(run);
        Self {
            inputs: io.maybe("cull_inputs", columns.inputs),
            hiz_early: io.maybe("hiz_early", columns.hiz_early),
            hiz_last: io.maybe("hiz_last", columns.hiz_last),
            cull: io.publish("cull_early_out", columns.cull_early),
            instance_context: io.publish("instance_context_out", columns.instance_context),
            handle: io.offer("cull_status", columns.handle),
        }
    }
}

/// The ports of [`VgCullLatePass`].
#[derive(Clone, Copy)]
pub struct VgCullLatePorts {
    inputs: Opt<Value<VgCullInputsData>>,
    hiz_late: Opt<Texture>,
    cull: Port<Value<VgCullFrameData>>,
}

impl VgCullLatePorts {
    pub fn declare(io: &mut Io, run: &VgRun) -> Self {
        let columns = run_columns(run);
        // Ordering after the early half.
        io.maybe("cull_early_data", columns.cull_early);
        Self {
            inputs: io.maybe("cull_inputs", columns.inputs),
            hiz_late: io.maybe("hiz_late", columns.hiz_late),
            cull: io.publish("cull_out", columns.cull),
        }
    }
}

/// What a host reads of a run's cull while the graph owns it.
#[derive(Clone)]
pub struct VgCullHandle(Arc<Mutex<VgCullCore>>);

impl VgCullHandle {
    /// Latest asynchronously completed GPU sample; never waits for the GPU.
    pub fn selected_triangle_count(&self) -> Option<u32> {
        self.0.lock().ok()?.last_state_words().and_then(|words| {
            words
                .get((crate::state::STATS + crate::stats::TRIANGLES) as usize)
                .copied()
        })
    }

    /// Latest asynchronously completed stats sample (never waits for the GPU).
    pub fn stats_snapshot(&self) -> Option<crate::VgCullStats> {
        crate::VgCullStats::from_state_words(self.0.lock().ok()?.last_state_words()?)
    }

    /// Read back the overdraw valve's tile block at the end of each of the next
    /// `frames` frames, without waiting ([`VgCullCore::watch_tile_valve`]).
    pub fn watch_tile_valve(&self, frames: u32) {
        if let Ok(mut core) = self.0.lock() {
            core.watch_tile_valve(frames);
        }
    }

    /// Completed tile-valve samples, oldest first; never waits for the GPU.
    pub fn take_tile_valve_samples(&self) -> Vec<crate::TileValveSample> {
        self.0
            .lock()
            .map(|mut core| core.take_tile_valve_samples())
            .unwrap_or_default()
    }

    /// Diagnostics (capture and tests only: it BLOCKS on the GPU). Every watched
    /// frame's sample, after the frames are submitted
    /// ([`VgCullCore::tile_valve_samples_blocking`]).
    pub fn tile_valve_samples_blocking(
        &self,
        device: &wgpu::Device,
    ) -> Vec<crate::TileValveSample> {
        self.0
            .lock()
            .map(|mut core| core.tile_valve_samples_blocking(device))
            .unwrap_or_default()
    }
}

pub(crate) fn make_passes(
    device: &wgpu::Device,
    config: VgCullConfig,
    run: &'static helio_vg_format::VgRun,
    share: &VgCullShare,
) -> (VgCullEarlyPass, VgCullLatePass) {
    let reads_last_pyramid = config.current_hiz && config.two_pass_over_current_hiz;
    let core = VgCullCore::new_sharing(device, config, share);
    let buffers = core.buffers().clone();
    let core = Arc::new(Mutex::new(core));
    let (early_decls, early_ports) = {
        let mut io = Io::default();
        let ports = VgCullEarlyPorts::declare(&mut io, run);
        (io.into_ports(), ports)
    };
    let (late_decls, late_ports) = {
        let mut io = Io::default();
        let ports = VgCullLatePorts::declare(&mut io, run);
        (io.into_ports(), ports)
    };
    (
        VgCullEarlyPass {
            decls: early_decls,
            ports: early_ports,
            core: core.clone(),
            buffers: buffers.clone(),
            settings: None,
            report_sink: None,
            report_revision: 0,
            fallback_sink: None,
            tests_depth: Arc::new(AtomicBool::new(true)),
            reads_last_pyramid,
            run,
            gate: None,
        },
        VgCullLatePass {
            decls: late_decls,
            ports: late_ports,
            core,
            buffers,
            run,
            gate: None,
        },
    )
}

impl VgCullEarlyPass {
    /// The handle the graph offers on [`crate::VgRunColumns::handle`], for a
    /// host that owns the pass itself.
    pub fn handle(&self) -> VgCullHandle {
        VgCullHandle(self.core.clone())
    }

    /// Both halves of the cull sharing one core, for the frame's own instances
    /// ([`helio_vg_format::VgRun::DIRECT`]). Put the early pass before the
    /// early raster, the late pass after the Hi-Z rebuild.
    pub fn pair(device: &wgpu::Device, config: VgCullConfig) -> (VgCullEarlyPass, VgCullLatePass) {
        make_passes(
            device,
            config,
            &helio_vg_format::VgRun::DIRECT,
            &VgCullShare::default(),
        )
    }

    /// [`Self::pair`] for `run`'s instances, keys and Hi-Z.
    pub fn pair_for(
        device: &wgpu::Device,
        config: VgCullConfig,
        run: &'static helio_vg_format::VgRun,
    ) -> (VgCullEarlyPass, VgCullLatePass) {
        make_passes(device, config, run, &VgCullShare::default())
    }

    /// [`Self::pair_for`] with the pipelines the graph build's other runs use.
    pub fn pair_sharing(
        device: &wgpu::Device,
        config: VgCullConfig,
        run: &'static helio_vg_format::VgRun,
        share: &VgCullShare,
    ) -> (VgCullEarlyPass, VgCullLatePass) {
        make_passes(device, config, run, share)
    }

    /// Schedule this pass only while `gate` is open (a run whose content
    /// another pass decides, [`helio_vg_format::VgRunGate`]).
    pub fn with_gate(mut self, gate: helio_vg_format::VgRunGate) -> Self {
        self.gate = Some(gate);
        self
    }

    /// Re-read threshold, mode, occlusion and the visible-cluster ceiling from
    /// `source` at the start of every frame.
    pub fn with_settings_source(mut self, source: VgCullSettingsSource) -> Self {
        self.settings = Some(source);
        self
    }

    /// Whether the run's depth pyramids are wanted (false while `two_phase_occlusion` is off), as of
    /// the last prepared frame. For [`helio_vg_format::VgRun`]'s pyramid passes.
    pub fn tests_depth(&self) -> Arc<AtomicBool> {
        self.tests_depth.clone()
    }

    /// Tell `sink` each frame whether the asked scope was replaced by the full one
    /// ([`crate::VgCullCore::fell_back`]).
    pub fn with_fallback_sink(mut self, sink: VgCullFallbackSink) -> Self {
        self.fallback_sink = Some(sink);
        self
    }

    /// Hand every new Clade frame report sample (read back asynchronously, a few frames old) to `sink`,
    /// while [`VgCullDynamic::report`] is on.
    pub fn with_report_sink(mut self, sink: VgCullReportSink) -> Self {
        self.report_sink = Some(sink);
        self
    }
}

/// Settings that change at runtime (project settings), re-read every frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VgCullDynamic {
    /// The error threshold: [`crate::VgCullConfig::tau_px`] is this one in the frame's pixels.
    pub tau: DisplayPixels,
    /// Prefetch band: see [`crate::VgCullConfig::prefetch_factor`].
    pub prefetch_factor: f32,
    /// Overdraw valve limit: see [`crate::VgCullConfig::tile_density_limit`].
    pub tile_density_limit: f32,
    pub mode: helio_vg_format::VgMode,
    /// See [`crate::VgCullConfig::scope`].
    pub scope: helio_vg_format::VgCullScope,
    pub two_phase_occlusion: bool,
    /// See [`crate::VgCullConfig::fit_surface_bins`].
    pub fit_surface_bins: bool,
    /// See [`crate::VgCullConfig::crowded_error`].
    pub crowded_error: f32,
    /// See [`crate::VgCullConfig::ask_in_view`].
    pub ask_in_view: Option<f32>,
    /// See [`crate::VgCullConfig::sw_edge_px`].
    pub sw_edge_px: f32,
    /// See [`crate::VgCullConfig::sw_edge_masked_px`].
    pub sw_edge_masked_px: f32,
    /// See [`crate::VgCullConfig::level_hysteresis`].
    pub level_hysteresis: f32,
    /// See [`crate::VgCullConfig::level_fade_band`].
    pub level_fade_band: f32,
    /// Ceiling on visible clusters per frame.
    pub max_visible_clusters: u32,
    /// Count the Clade frame report ([`crate::VgCullConfig::report`]).
    pub report: bool,
}

/// Where [`VgCullEarlyPass::with_fallback_sink`] reports.
pub type VgCullFallbackSink = Arc<dyn Fn(bool) + Send + Sync>;

/// Where a new Clade frame report sample goes (see [`VgCullEarlyPass::with_report_sink`]).
pub type VgCullReportSink = Arc<dyn Fn(helio_vg_format::report::CladeFrameReport) + Send + Sync>;

/// Source of [`VgCullDynamic`] values.
pub type VgCullSettingsSource = Arc<dyn Fn() -> VgCullDynamic + Send + Sync>;

/// Phase 0: re-draw last frame's visible set against last frame's Hi-Z.
pub struct VgCullEarlyPass {
    decls: Vec<PortDecl>,
    ports: VgCullEarlyPorts,
    core: Arc<Mutex<VgCullCore>>,
    buffers: Arc<VgCullBuffers>,
    settings: Option<VgCullSettingsSource>,
    report_sink: Option<VgCullReportSink>,
    /// The read-back revision whose report was last handed to the sink.
    report_revision: u64,
    fallback_sink: Option<VgCullFallbackSink>,
    /// Whether the last frame's cull tests depth, for the run's pyramid passes.
    tests_depth: Arc<AtomicBool>,
    /// The run culls two-pass over this frame's depth: it reads last frame's pyramid beside it.
    reads_last_pyramid: bool,
    run: &'static helio_vg_format::VgRun,
    gate: Option<helio_vg_format::VgRunGate>,
}

/// Phase 1: retest deferred work against the Hi-Z of the frame's depth with phase 0 drawn over it.
pub struct VgCullLatePass {
    decls: Vec<PortDecl>,
    ports: VgCullLatePorts,
    core: Arc<Mutex<VgCullCore>>,
    buffers: Arc<VgCullBuffers>,
    run: &'static helio_vg_format::VgRun,
    gate: Option<helio_vg_format::VgRunGate>,
}

impl VgCullLatePass {
    /// Schedule this pass only while `gate` is open (a run whose content
    /// another pass decides, [`helio_vg_format::VgRunGate`]).
    pub fn with_gate(mut self, gate: helio_vg_format::VgRunGate) -> Self {
        self.gate = Some(gate);
        self
    }
}

impl RenderPass for VgCullEarlyPass {
    /// A gated run's pass is a member only while its gate is open.
    fn is_member(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.gate.as_ref().is_none_or(|gate| gate.is_open())
    }

    fn name(&self) -> &'static str {
        self.run.names.cull_early
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn offer(&self, io: &mut PassIo) {
        io.publish(self.ports.handle, self.handle());
    }

    fn publish(&self, io: &mut PassIo) {
        io.publish(self.ports.cull, frame_data(&self.buffers, 0));
        io.publish_buffer(self.ports.instance_context, &self.buffers.contexts);
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let Some(data) = ctx.ports.try_value(self.ports.inputs) else {
            return Ok(());
        };
        let inputs = data.as_inputs();
        let mut core = self.core.lock().unwrap();
        core.config.render_scale = ctx.render_scale();
        if let Some(source) = &self.settings {
            let s = source();
            let tau_px = s.tau.at(core.config.render_scale);
            core.config.tau_px = if tau_px.is_finite() {
                tau_px.clamp(0.01, 1.0e6)
            } else {
                1.0
            };
            core.config.prefetch_factor = if s.prefetch_factor.is_finite() {
                s.prefetch_factor.clamp(1.0, 16.0)
            } else {
                2.0
            };
            core.config.tile_density_limit = if s.tile_density_limit.is_finite() {
                s.tile_density_limit.clamp(0.0, 1.0e6)
            } else {
                16.0
            };
            core.config.mode = s.mode;
            core.config.scope = s.scope;
            core.config.report = s.report;
            core.config.two_phase_occlusion = s.two_phase_occlusion;
            core.config.fit_surface_bins = s.fit_surface_bins;
            core.config.crowded_error = if s.crowded_error.is_finite() {
                s.crowded_error.clamp(0.01, 1.0)
            } else {
                1.0
            };
            core.config.ask_in_view = s.ask_in_view.map(|margin| {
                if margin.is_finite() {
                    margin.clamp(0.0, 1.0)
                } else {
                    0.0
                }
            });
            let edge = |px: f32| {
                if px.is_finite() {
                    px.clamp(0.0, crate::SW_MAX_EDGE_PX)
                } else {
                    4.0
                }
            };
            core.config.sw_edge_px = edge(s.sw_edge_px);
            core.config.sw_edge_masked_px = edge(s.sw_edge_masked_px);
            core.config.level_hysteresis = if s.level_hysteresis.is_finite() {
                s.level_hysteresis.clamp(0.0, 1.0)
            } else {
                crate::TAU_HYST
            };
            core.config.level_fade_band = if s.level_fade_band.is_finite() {
                s.level_fade_band.clamp(0.0, 1.0)
            } else {
                0.0
            };
            // One bin may hold a quarter of the visible-cluster budget (distant crowds put
            // nearly everything in the smallest hardware class; an even 1/8 split
            // dropped 475k clusters of a 100k-instance view). Clamped to MAX_BIN_CAPACITY
            // by the core, so bin * capacity stays under the 24-bit visible index.
            core.config.max_bin_capacity = (s.max_visible_clusters / 4).max(16).next_power_of_two();
            // Whether a run culling against this frame's Hi-Z has a second phase is the
            // core's to say (`VgCullCore::two_phase`).
        }
        core.begin_frame(
            ctx.device,
            ctx.queue,
            &VgCullFrame {
                width: ctx.width,
                height: ctx.height,
            },
            &inputs,
        );
        if core.config.report && core.stats_revision() != self.report_revision {
            self.report_revision = core.stats_revision();
            if let (Some(sink), Some(words)) = (&self.report_sink, core.last_state_words()) {
                if let Some(report) = crate::VgCullStats::report_from_state_words(words) {
                    sink(report);
                }
            }
        }
        self.tests_depth
            .store(core.config.two_phase_occlusion, Ordering::Relaxed);
        if let Some(sink) = &self.fallback_sink {
            sink(core.fell_back());
        }
        self.buffers = core.buffers().clone();
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(data) = ctx.try_value(self.ports.inputs) else {
            return Ok(());
        };
        let inputs = data.as_inputs();
        let hiz = ctx.try_view(self.ports.hiz_early);
        let mut core = self.core.lock().unwrap();
        if !core.prepared() {
            return Ok(());
        }
        // A run that culls two-pass over this frame's depth defers what last frame's pyramid
        // (the frame's own Hi-Z, built from last frame's depth) hides.
        let aux = if core.config.current_hiz && core.two_phase() {
            ctx.try_view(self.ports.hiz_last)
        } else {
            None
        };
        let mut rec = ctx.graphics_cmds();
        core.record_phase_over(
            &mut rec,
            ctx.device,
            ctx.queue,
            ctx.camera,
            &inputs,
            hiz.as_ref(),
            aux.as_ref(),
            0,
        );
        Ok(())
    }
}

impl RenderPass for VgCullLatePass {
    /// A gated run's pass is a member only while its gate is open.
    fn is_member(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.gate.as_ref().is_none_or(|gate| gate.is_open())
    }

    fn name(&self) -> &'static str {
        self.run.names.cull_late
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn publish(&self, io: &mut PassIo) {
        io.publish(self.ports.cull, frame_data(&self.buffers, 1));
    }

    fn prepare(&mut self, _ctx: &PrepareContext) -> HelioResult<()> {
        self.buffers = self.core.lock().unwrap().buffers().clone();
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(data) = ctx.try_value(self.ports.inputs) else {
            return Ok(());
        };
        let inputs = data.as_inputs();
        let mut core = self.core.lock().unwrap();
        if !core.prepared() || !core.two_phase() {
            return Ok(());
        }
        let hiz = ctx.try_view(self.ports.hiz_late);
        let mut rec = ctx.graphics_cmds();
        core.record_phase_over(
            &mut rec,
            ctx.device,
            ctx.queue,
            ctx.camera,
            &inputs,
            hiz.as_ref(),
            None,
            1,
        );
        Ok(())
    }
}
