//! Render-graph wrappers: the cull is two passes (early / late) so the Hi-Z
//! build can sit between them.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use helio_core::{PassContext, PrepareContext, RenderPass, ResourceKey, Result as HelioResult};

use crate::core::{VgCullBuffers, VgCullConfig, VgCullCore, VgCullFrame, VgCullInputs};

/// What the raster tiers and shading read. `Copy` so it can live in the frame
/// registry.
#[derive(Clone, Copy)]
pub struct VgCullFrameData<'a> {
    /// `array<vec2<u32>>` `{instance_id, cluster_slot}`; bin `b` entry `k` is
    /// at `b * bin_capacity + k` (the vis-buffer visible cluster index).
    pub visible_clusters: &'a wgpu::Buffer,
    /// See [`crate::state`]: counts, stats, ranges, indirect args.
    pub state: &'a wgpu::Buffer,
    /// The job queues, [`Self::queue_capacity`] slots each: the late phase's
    /// is the second. A pass between the halves may add work to it.
    pub queues: &'a wgpu::Buffer,
    pub queue_capacity: u32,
    pub bin_capacity: u32,
    /// 0 after the early pass, 1 after the late pass: the args/ranges block
    /// to draw (the late block is the delta).
    pub phase: u32,
    /// The per-tile triangle estimate of this frame's clusters (complete after
    /// the late phase): what the dense-tile classifier reads.
    pub tile_estimate: VgTileEstimate<'a>,
}

/// The cull's per-tile estimate of the triangles its emitted clusters put in each
/// 16x16 screen tile, hardware-class clusters included (a cheap projection of
/// their bounding spheres; the software raster's counters are exact but only see
/// the software class). `buffer[base_words + tile * TILE_WORDS + tile_word::TRIANGLES]`
/// is the tile's estimated triangles times [`crate::TILE_FIXED`]
/// ([`crate::TileValve`] decodes every word of a tile); tiles are row-major over
/// `tiles` = `[tiles_x, tiles_y]`.
#[derive(Clone, Copy)]
pub struct VgTileEstimate<'a> {
    pub buffer: &'a wgpu::Buffer,
    pub base_words: u32,
    pub tiles: [u32; 2],
}

fn frame_data<'a>(buffers: &'a VgCullBuffers, phase: u32) -> VgCullFrameData<'a> {
    VgCullFrameData {
        visible_clusters: &buffers.visible,
        state: &buffers.state,
        queues: &buffers.queues,
        queue_capacity: buffers.queue_capacity,
        bin_capacity: buffers.bin_capacity,
        phase,
        tile_estimate: VgTileEstimate {
            buffer: &buffers.state,
            base_words: buffers.tile_base(),
            tiles: buffers.tiles,
        },
    }
}

pub(crate) fn make_passes(
    device: &wgpu::Device,
    config: VgCullConfig,
    run: &'static helio_vg_format::VgRun,
) -> (VgCullEarlyPass, VgCullLatePass) {
    let core = VgCullCore::new(device, config);
    let buffers = core.buffers().clone();
    let core = Arc::new(Mutex::new(core));
    (
        VgCullEarlyPass {
            core: core.clone(),
            buffers: buffers.clone(),
            settings: None,
            report_sink: None,
            report_revision: 0,
            fallback_sink: None,
            tests_depth: Arc::new(AtomicBool::new(true)),
            run,
            gate: None,
        },
        VgCullLatePass {
            core,
            buffers,
            run,
            gate: None,
        },
    )
}

impl VgCullEarlyPass {
    /// Latest asynchronously completed GPU sample; never waits for the GPU.
    pub fn selected_triangle_count(&self) -> Option<u32> {
        self.core.lock().ok()?.last_state_words().and_then(|words| {
            words
                .get((crate::state::STATS + crate::stats::TRIANGLES) as usize)
                .copied()
        })
    }

    /// Latest asynchronously completed stats sample (never waits for the GPU).
    pub fn stats_snapshot(&self) -> Option<crate::VgCullStats> {
        crate::VgCullStats::from_state_words(self.core.lock().ok()?.last_state_words()?)
    }

    /// Read back the overdraw valve's tile block at the end of each of the next
    /// `frames` frames, without waiting ([`VgCullCore::watch_tile_valve`]).
    pub fn watch_tile_valve(&self, frames: u32) {
        if let Ok(mut core) = self.core.lock() {
            core.watch_tile_valve(frames);
        }
    }

    /// Completed tile-valve samples, oldest first; never waits for the GPU.
    pub fn take_tile_valve_samples(&self) -> Vec<crate::TileValveSample> {
        self.core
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
        self.core
            .lock()
            .map(|mut core| core.tile_valve_samples_blocking(device))
            .unwrap_or_default()
    }

    /// Both halves of the cull sharing one core, for the frame's own instances
    /// ([`helio_vg_format::VgRun::DIRECT`]). Put the early pass before the
    /// early raster, the late pass after the Hi-Z rebuild.
    pub fn pair(device: &wgpu::Device, config: VgCullConfig) -> (VgCullEarlyPass, VgCullLatePass) {
        make_passes(device, config, &helio_vg_format::VgRun::DIRECT)
    }

    /// [`Self::pair`] for `run`'s instances, keys and Hi-Z.
    pub fn pair_for(
        device: &wgpu::Device,
        config: VgCullConfig,
        run: &'static helio_vg_format::VgRun,
    ) -> (VgCullEarlyPass, VgCullLatePass) {
        make_passes(device, config, run)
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

    /// Whether the run's depth pyramids are wanted (false under a scope without depth tests), as of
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
    pub tau_px: f32,
    /// Prefetch band: see [`crate::VgCullConfig::prefetch_factor`].
    pub prefetch_factor: f32,
    /// Overdraw valve limit: see [`crate::VgCullConfig::tile_density_limit`].
    pub tile_density_limit: f32,
    pub mode: helio_vg_format::VgMode,
    /// See [`crate::VgCullConfig::scope`].
    pub scope: helio_vg_format::VgCullScope,
    pub two_phase_occlusion: bool,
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
    core: Arc<Mutex<VgCullCore>>,
    buffers: Arc<VgCullBuffers>,
    settings: Option<VgCullSettingsSource>,
    report_sink: Option<VgCullReportSink>,
    /// The read-back revision whose report was last handed to the sink.
    report_revision: u64,
    fallback_sink: Option<VgCullFallbackSink>,
    /// Whether the scope of the last frame tests depth, for the run's pyramid passes.
    tests_depth: Arc<AtomicBool>,
    run: &'static helio_vg_format::VgRun,
    gate: Option<helio_vg_format::VgRunGate>,
}

/// Phase 1: retest deferred work against the Hi-Z of the phase-0 depth.
pub struct VgCullLatePass {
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

fn inputs<'a>(
    registry: &'a helio_core::ResourceRegistry<'a>,
    run: &helio_vg_format::VgRun,
) -> Option<VgCullInputs<'a>> {
    registry.get::<VgCullInputs<'a>>(ResourceKey::new(run.inputs))
}

impl RenderPass for VgCullEarlyPass {
    /// A gated run's pass is a member only while its gate is open.
    fn is_member(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.gate.as_ref().is_none_or(|gate| gate.is_open())
    }

    fn name(&self) -> &'static str {
        self.run.names.cull_early
    }

    fn declare_resources(&self, builder: &mut helio_core::graph::ResourceBuilder) {
        // The integration publishes `VgCullInputs` before this pass.
        builder.read(self.run.inputs);
        builder.write_buffer(self.run.cull_early);
        // The contexts of the instances this cull walks, for the run's later stages.
        builder.write_buffer(self.run.instance_context);
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        // Same frame-scoped lifetime bridge as the other passes that publish
        // pass-owned buffers.
        let buffers: &'a VgCullBuffers = unsafe { std::mem::transmute(&*self.buffers) };
        frame.write(
            ResourceKey::new(self.run.cull_early),
            frame_data(buffers, 0),
            self.run.names.cull_early,
        );
        frame.write_buffer(
            ResourceKey::new(self.run.instance_context),
            &buffers.contexts,
            self.run.names.cull_early,
        );
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let Some(inputs) = inputs(ctx.registry, self.run) else {
            return Ok(());
        };
        let mut core = self.core.lock().unwrap();
        if let Some(source) = &self.settings {
            let s = source();
            core.config.tau_px = if s.tau_px.is_finite() {
                s.tau_px.clamp(0.01, 1.0e6)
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
        let tests_depth = core.config.two_phase_occlusion && core.active_scope().tests_depth();
        self.tests_depth.store(tests_depth, Ordering::Relaxed);
        if let Some(sink) = &self.fallback_sink {
            sink(core.fell_back());
        }
        self.buffers = core.buffers().clone();
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(inputs) = inputs(ctx.registry, self.run) else {
            return Ok(());
        };
        let hiz = ctx
            .registry
            .texture_view(ResourceKey::new(self.run.hiz_early));
        let mut core = self.core.lock().unwrap();
        if !core.prepared() {
            return Ok(());
        }
        // A run that culls two-pass over this frame's depth defers what last frame's pyramid
        // (the frame's own Hi-Z, built from last frame's depth) hides.
        let aux = if core.config.current_hiz && core.two_phase() {
            ctx.registry.texture_view(ResourceKey::new(crate::KEY_HIZ_EARLY))
        } else {
            None
        };
        let mut rec = ctx.graphics_cmds();
        core.record_phase_over(&mut rec, ctx.device, ctx.queue, ctx.camera, &inputs, hiz, aux, 0);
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

    fn declare_resources(&self, builder: &mut helio_core::graph::ResourceBuilder) {
        builder.read(self.run.cull_early);
        builder.write_buffer(self.run.cull);
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        let buffers: &'a VgCullBuffers = unsafe { std::mem::transmute(&*self.buffers) };
        frame.write(
            ResourceKey::new(self.run.cull),
            frame_data(buffers, 1),
            self.run.names.cull_late,
        );
    }

    fn prepare(&mut self, _ctx: &PrepareContext) -> HelioResult<()> {
        self.buffers = self.core.lock().unwrap().buffers().clone();
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(inputs) = inputs(ctx.registry, self.run) else {
            return Ok(());
        };
        let mut core = self.core.lock().unwrap();
        if !core.prepared() || !core.two_phase() {
            return Ok(());
        }
        let hiz = ctx
            .registry
            .texture_view(ResourceKey::new(self.run.hiz_late));
        // The late phase of a run drawn after other drawers also retests against the depth they
        // left (the run's early Hi-Z): its own phase-0 pyramid holds only what the run drew.
        let aux = if core.config.current_hiz {
            ctx.registry.texture_view(ResourceKey::new(self.run.hiz_early))
        } else {
            None
        };
        let mut rec = ctx.graphics_cmds();
        core.record_phase_over(&mut rec, ctx.device, ctx.queue, ctx.camera, &inputs, hiz, aux, 1);
        Ok(())
    }
}
