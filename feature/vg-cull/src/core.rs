//! GPU resources and command recording of the cull. Independent of the render
//! graph so tests and offline tools can drive it with a plain encoder; the
//! passes in `pass.rs` are thin wrappers.

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex, OnceLock};

use bytemuck::{Pod, Zeroable};
use helio_core::compile::Compiling;
use helio_core::CommandRecorder;
use helio_vg_format::{VgCullScope, VgMode};

use crate::{
    mode_bits, state, stats, FLAG_CURRENT_HIZ, FLAG_MASKED, FLAG_NO_ROOT_SHORTCUT, FLAG_STATS,
    FLAG_SW_MASKED, FLAG_TWO_PHASE, MAX_BIN_CAPACITY,
};

/// Stride of the per-phase uniform blocks (dynamic-offset alignment).
const ROUND_STRIDE: u64 = 256;
/// Job queues: the early phase's, and the deferred work the late phase starts
/// from (see the crate docs, "Traversal").
const QUEUES: u64 = 2;
/// Entries a bin or queue starts with.
const INITIAL_CAPACITY: u32 = 1 << 12;
/// The most a queue grows ahead of a frame. The bound on a frame's jobs is far
/// above what its live frontier reaches, so a queue grows past this only once
/// the GPU reports it full.
pub const QUEUE_DEMAND_CEILING: u32 = 1 << 20;
/// The most a queue ever grows.
const MAX_QUEUE_CAPACITY: u32 = 1 << 24;

/// The most one frame of a run can ask of the cull, as far as the CPU knows it
/// before recording: what the bins and queues grow to ahead of the frame, so
/// they never overflow below their ceilings. Zero means unknown: the buffers
/// then grow only after the GPU reports them filling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VgCullDemand {
    /// Visible clusters, all bins together; any one bin may take all of them.
    pub clusters: u64,
    /// Traversal jobs.
    pub jobs: u64,
}

impl VgCullDemand {
    /// The bound for `instances` rows of assets that have at most `largest`.
    /// A frame emits each cluster of an instance at most once (over both
    /// phases), and queues each of its nodes, groups and clusters at most once,
    /// besides the instance itself and its share of the instance BVH.
    pub fn for_instances(instances: u32, largest: helio_vg_format::GpuAssetHeader) -> Self {
        let rows = u64::from(instances);
        let clusters = u64::from(largest.cluster_count);
        let jobs = clusters + u64::from(largest.node_count) + u64::from(largest.group_count);
        if clusters == 0 {
            return Self::default();
        }
        Self {
            clusters: rows.saturating_mul(clusters),
            jobs: rows.saturating_mul(jobs.saturating_add(3)),
        }
    }
}

/// The most the error threshold is raised to make a cut fit.
const MAX_BUDGET_SCALE: f32 = 4096.0;

/// How far the demand may move from what a parked budget scale held before it is released.
const BUDGET_PARK_BAND: f32 = 1.5;

/// What [`next_budget_scale`] remembers between read-backs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct BudgetMemory {
    /// The scale and the demand before the last relax step (the step that may have found the cliff).
    relaxed_from: Option<(f32, u32)>,
    /// The demand the parked scale was holding when it parked (0: not parked).
    parked_demand: u32,
}

/// The next frame's budget scale, from how many clusters the fullest bin was
/// asked to hold. A full bin drops whichever clusters arrive last, which
/// leaves holes anywhere in the frame; a coarser cut draws every surface. It
/// rises while a bin that cannot grow overflows (by the square root of the
/// excess: the read-back is a few frames old), falls back slowly once the
/// fullest bin is under half full, and holds in between.
///
/// The cut is discrete: coarsening merges whole groups, so the demand falls off a cliff
/// (far under half the capacity) and the slow relax then walks the scale back until the
/// demand jumps over the capacity again. A controller with no memory cycles there for ever
/// (coarsen, relax, overflow, coarsen: leaves flashing in and out on a still camera), as the
/// tile valve did. So a relax step that is followed by an overflow has found the cliff: the
/// scale returns to the one that fit and parks there ([`BudgetMemory`]), holding while the
/// demand stays within [`BUDGET_PARK_BAND`] of what it was at the park; a content change
/// (camera, streaming, edits) beyond that releases it.
fn next_budget_scale(
    mem: &mut BudgetMemory,
    scale: f32,
    asked: u32,
    capacity: u32,
    cannot_grow: bool,
) -> f32 {
    if cannot_grow && asked > capacity {
        let before = mem.relaxed_from.take();
        mem.parked_demand = 0;
        if let Some((fit_scale, fit_asked)) = before {
            // The relax step overshot the cliff: back to the scale that fit, and hold.
            mem.parked_demand = fit_asked.max(1);
            return fit_scale;
        }
        let excess = asked as f32 / capacity.max(1) as f32;
        return (scale * excess.sqrt().clamp(1.1, 2.0)).min(MAX_BUDGET_SCALE);
    }
    mem.relaxed_from = None;
    if mem.parked_demand != 0 {
        let parked = mem.parked_demand as f32;
        let held = (asked as f32) <= parked * BUDGET_PARK_BAND
            && (asked as f32) >= parked / BUDGET_PARK_BAND;
        if held {
            return scale;
        }
        mem.parked_demand = 0;
    }
    if asked < capacity / 2 && scale > 1.0 {
        mem.relaxed_from = Some((scale, asked));
        (scale / 1.05).max(1.0)
    } else {
        scale
    }
}

#[cfg(test)]
mod scope_tests {
    use super::{active_scope, narrowed_scope_broke, MAX_QUEUE_CAPACITY};
    use crate::{state, stats, stats_ext};
    use helio_vg_format::VgCullScope::{self, Frustum, Full, Plant};

    #[test]
    fn a_narrower_scope_is_used_only_while_it_draws_the_same_picture() {
        for asked in [Full, Frustum, Plant] {
            assert_eq!(active_scope(asked, None, 1.0, true, true), asked);
            // A cut coarsened to fit, or a valve nobody counts: everything is tested.
            assert_eq!(active_scope(asked, None, 1.5, true, true), Full);
            assert_eq!(active_scope(asked, None, 1.0, false, true), Full);
            assert_eq!(active_scope(asked, Some(asked), 1.0, true, true), Full);
        }
        let other: VgCullScope = Plant;
        assert_eq!(
            active_scope(Frustum, Some(other), 1.0, true, true),
            Frustum,
            "another scope's failure"
        );
        assert_eq!(
            active_scope(Plant, None, 1.0, true, false),
            Full,
            "its pipeline is still compiling"
        );
        assert_eq!(active_scope(Frustum, None, 1.0, true, false), Frustum);
    }

    #[test]
    fn overflow_and_the_valve_end_a_narrower_scope() {
        let words = |bin: u32, lost: u32, valve: u32| {
            let mut w = vec![0u32; state::WORDS as usize];
            w[3] = bin;
            w[(state::STATS + stats::JOB_OVERFLOW) as usize] = lost;
            w[(state::STATS_EXT + stats_ext::VALVE_ACTED) as usize] = valve;
            w
        };
        assert!(!narrowed_scope_broke(&words(100, 0, 0), 100, 100, 64));
        assert!(
            narrowed_scope_broke(&words(101, 0, 0), 100, 100, 64),
            "a full bin that cannot grow"
        );
        assert!(
            !narrowed_scope_broke(&words(101, 0, 0), 100, 200, 64),
            "it grows instead"
        );
        assert!(
            !narrowed_scope_broke(&words(0, 1, 0), 100, 100, 64),
            "the queue grows instead"
        );
        assert!(narrowed_scope_broke(
            &words(0, 1, 0),
            100,
            100,
            MAX_QUEUE_CAPACITY
        ));
        assert!(narrowed_scope_broke(&words(0, 0, 1), 100, 100, 64));
    }
}

#[cfg(test)]
mod budget_tests {
    use super::{next_budget_scale, BudgetMemory, MAX_BUDGET_SCALE};

    fn step(scale: f32, asked: u32, capacity: u32, cannot_grow: bool) -> f32 {
        next_budget_scale(
            &mut BudgetMemory::default(),
            scale,
            asked,
            capacity,
            cannot_grow,
        )
    }

    #[test]
    fn rises_only_when_a_full_bin_cannot_grow() {
        assert_eq!(step(1.0, 4000, 1000, false), 1.0);
        assert_eq!(step(1.0, 4000, 1000, true), 2.0);
        assert_eq!(step(MAX_BUDGET_SCALE, 4000, 1000, true), MAX_BUDGET_SCALE);
    }

    #[test]
    fn holds_when_nearly_full_and_relaxes_when_slack() {
        assert_eq!(step(8.0, 800, 1000, true), 8.0);
        assert!(step(8.0, 100, 1000, true) < 8.0);
        assert_eq!(step(1.0, 0, 1000, true), 1.0);
    }

    /// A cut whose demand falls off a cliff: `demand(scale)` is what the fullest bin is asked
    /// for at that scale. Still camera, so the same function every frame.
    fn cliff_demand(scale: f32) -> u32 {
        if scale >= 3.0 {
            300
        } else {
            5000
        }
    }

    /// The scale a still camera settles on must not cycle: after the warm-up the whole window
    /// of read-backs sees one scale (the leaves' level choice is then identical frame to frame).
    #[test]
    fn a_still_camera_settles_on_one_scale_across_a_demand_cliff() {
        let capacity = 1000;
        let mut mem = BudgetMemory::default();
        let mut scale = 1.0_f32;
        let mut history = Vec::new();
        for _ in 0..400 {
            scale = next_budget_scale(&mut mem, scale, cliff_demand(scale), capacity, true);
            history.push(scale);
        }
        let tail = &history[200..];
        assert!(
            tail.iter().all(|s| *s == tail[0]),
            "scale still moving: {tail:?}"
        );
        assert!(
            cliff_demand(tail[0]) <= capacity,
            "settled on a scale that overflows"
        );
    }

    /// A content change releases the park: demand far under what it held relaxes again, and
    /// demand over the capacity rises.
    #[test]
    fn a_content_change_releases_the_park() {
        let capacity = 1000;
        let mut mem = BudgetMemory::default();
        let mut scale = 1.0_f32;
        for _ in 0..200 {
            scale = next_budget_scale(&mut mem, scale, cliff_demand(scale), capacity, true);
        }
        let parked = scale;
        assert!(mem.parked_demand != 0, "the cliff was never found");
        // The scene empties: far under the parked demand.
        let relaxed = next_budget_scale(&mut mem, parked, 10, capacity, true);
        assert!(relaxed < parked);
        assert_eq!(mem.parked_demand, 0);
    }
}

/// The scope a frame runs with, given the one asked for. A narrower scope lets more through than the
/// full one, so it is used only while nothing that depends on how much gets through can change the
/// picture: it has not overflowed a bin or the queue or met the overdraw valve (`fallback`), the cut
/// is not already coarsened to fit (`budget_scale`), and the counters that show the valve are on.
/// [`VgCullScope::Plant`] also needs its traversal pipeline (`plant_ready`); the full one draws the
/// same picture meanwhile.
fn active_scope(
    asked: VgCullScope,
    fallback: Option<VgCullScope>,
    budget_scale: f32,
    stats: bool,
    plant_ready: bool,
) -> VgCullScope {
    if asked == VgCullScope::Full || fallback == Some(asked) || budget_scale > 1.0 || !stats {
        return VgCullScope::Full;
    }
    if asked == VgCullScope::Plant && !plant_ready {
        return VgCullScope::Full;
    }
    asked
}

/// Whether a read-back of a narrower scope shows its picture differing from the full scope's: a bin or
/// the queue that cannot grow lost work, or the overdraw valve coarsened (it counts what is emitted,
/// hidden clusters included when there is no depth test).
fn narrowed_scope_broke(
    words: &[u32],
    bin_capacity: u32,
    bin_ceiling: u32,
    queue_capacity: u32,
) -> bool {
    let most = words[..crate::BIN_COUNT as usize]
        .iter()
        .copied()
        .max()
        .unwrap_or(0);
    let jobs_lost = words[(state::STATS + stats::JOB_OVERFLOW) as usize] > 0
        && queue_capacity >= MAX_QUEUE_CAPACITY;
    let valve = words[(state::STATS_EXT + crate::stats_ext::VALVE_ACTED) as usize] > 0;
    (most > bin_capacity && bin_capacity >= bin_ceiling) || jobs_lost || valve
}

/// `capacity` grown to hold `demand` entries, in powers of two, no further than
/// `ceiling`. Never smaller than it was.
fn grown_to(capacity: u32, demand: u64, ceiling: u32) -> u32 {
    let wanted = (demand.min(u64::from(ceiling)) as u32)
        .next_power_of_two()
        .min(ceiling);
    capacity.max(wanted)
}

/// Tunables. Defaults match the plan (tau 1 px, SW at <= 2 px edges).
#[derive(Clone, Debug)]
pub struct VgCullConfig {
    /// When a ready impostor takes an instance over, which this cull then
    /// skips: only on a view whose graph draws the impostors.
    pub impostor_switch: helio_mesh_api::ImpostorSwitch,
    /// The share of the display's resolution the frame renders at
    /// (`PrepareContext::render_scale`), which sizes on the display are
    /// converted with.
    pub render_scale: f32,
    /// Screen-space error threshold in pixels.
    pub tau_px: f32,
    /// A cluster none of whose triangle edges is longer than this on screen, in pixels, takes the
    /// software raster (at most [`crate::SW_MAX_EDGE_PX`]).
    /// Measured at 1920x1080 on an RTX 3060 over seven views: 4 draws them fastest, 0 (hardware only)
    /// is 9% slower, 8 is 12%, 16 is 52% and 32 takes over twice as long (means over the views).
    pub sw_edge_px: f32,
    /// The same of cut-out and two-sided surfaces, whose software kernel reads the material for
    /// every pixel it covers. Their measured share of the means above is not known.
    pub sw_edge_masked_px: f32,
    /// The least the stored errors of a crowded mesh count, 0 to 1: one that would be drawn with
    /// more triangles than it has pixels ([`helio_vg_format::crowding`]) counts them down to this,
    /// until it is drawn with about one a pixel. 1: as stored. A plant's stored error is that of the
    /// worst leaf of each group: 99 % of the surface is within about 0.3 of it (measured on two
    /// plants). Composed plants have their own error.
    pub crowded_error: f32,
    /// Hysteresis of the cut, 0 to 1: a group refined last frame stays refined until its
    /// projected error drops under `tau / (1 + level_hysteresis)`, so a camera that wavers about a
    /// level change does not change level back and forth. 0: the level is a pure function of the
    /// view. Default [`crate::TAU_HYST`].
    pub level_hysteresis: f32,
    /// Width of the cross-fade between two levels, as a share of tau ([`crate::FADE_ONE`]):
    /// while a group's projected error is in `[tau, tau * (1 + level_fade_band)]`, both levels
    /// draw complementary pixels. It replaces the hysteresis, a step it has no use for. 0 (the
    /// default): a level change is a step.
    pub level_fade_band: f32,
    /// Ask for finer pages only where the asking cluster is in the view, widened on every side by
    /// this share of its size; `None`: every cluster of the cut asks, also those outside.
    pub ask_in_view: Option<f32>,
    /// Overdraw valve: triangles per covered pixel one 16x16 tile may hold before
    /// the groups covering it are coarsened (0 turns the valve off). Per tile, never
    /// screen-wide; see the crate docs.
    pub tile_density_limit: f32,
    /// Prefetch band: child pages are requested while the projected error exceeds
    /// `tau / prefetch_factor` (1 = request only when the cut needs the page).
    pub prefetch_factor: f32,
    pub mode: VgMode,
    /// What is tested below a whole plant (the project's `clade.cull`, the foliage run). The scope a
    /// frame runs with is [`VgCullCore::active_scope`].
    pub scope: VgCullScope,
    /// Last-frame-visible-first occlusion with a Hi-Z hook between phases.
    pub two_phase_occlusion: bool,
    /// Persistent workgroups of a phase's traversal dispatch. Any value is
    /// correct (workgroups that do not fit on the GPU at once start late and
    /// find the work done); more than fit only adds idle polling. A wave is
    /// mostly waiting for memory, so a wide GPU needs several workgroups a core
    /// to stay busy: 256 is two a core on one with 128.
    pub max_groups: u32,
    /// Entries per bin before anything is drawn (8 bytes each). The bins grow
    /// ahead of each frame to what it can emit ([`VgCullDemand`]), up to
    /// [`Self::max_bin_capacity`], so a run with little or nothing to draw
    /// stays this small. A bin that overflows drops clusters for that frame,
    /// which is why growth goes by that bound and not by what the GPU reports
    /// afterwards: a read-back arrives frames late and reads as flicker.
    pub initial_bin_capacity: u32,
    /// Entries per job queue ([`QUEUES`] queues, 8 bytes each) before anything
    /// is drawn. Jobs past a queue are lost work, so the queues grow ahead of
    /// the frame like the bins, up to [`QUEUE_DEMAND_CEILING`]; past that, only
    /// a queue the GPU reports full grows further.
    pub initial_queue_capacity: u32,
    /// Bits of the visible-last-frame hash set (power of two).
    pub history_bits: u32,
    /// Maintain the stats counters (small atomic cost).
    pub stats: bool,
    /// Upper bound on entries per bin (a ceiling, never an allocation): the
    /// visible-cluster ceiling of the settings divided over the bins.
    pub max_bin_capacity: u32,
    /// Alpha-tested clusters of the software class may be routed to the software
    /// masked bin (the raster must have the 64-bit atomic kernel). Default false:
    /// they use the hardware masked bin.
    pub sw_masked: bool,
    /// Cut-out and two-sided clusters go to the hardware bin of their surface family and
    /// triangle class. Off: all of them to the cut-out family's largest class, 384 vertices
    /// each ([`crate::FLAG_ONE_CUT_OUT_BIN`]); the same picture, for comparing.
    pub fit_surface_bins: bool,
    /// Draw the root clusters of an instance whose whole-asset root error projects
    /// under tau directly, without walking its hierarchy (exactly the same cut).
    /// `HELIO_VG_NO_ROOT_SHORTCUT=1` turns it off for A/B measurements.
    pub root_shortcut: bool,
    /// The early Hi-Z is this frame's depth so far, not last frame's (a run drawn
    /// after other drawers, `helio_vg_format::VgRun::builds_hiz_early`): one
    /// exact occlusion phase, no deferral, no late phase ([`crate::FLAG_CURRENT_HIZ`]).
    pub current_hiz: bool,
    /// Count the Clade frame report ([`crate::FLAG_REPORT`]); off by default, set while an editor tab or the
    /// MCP asks for it.
    pub report: bool,
    /// An instance that is not composed and whose whole bound is narrower on screen than this
    /// many pixels, at its nearest point, draws nothing (0: every instance draws). Default
    /// [`crate::INSTANCE_MIN_PX`].
    pub min_instance_px: f32,
    /// A [`Self::current_hiz`] run also culls against itself, in two passes (while
    /// [`Self::two_phase_occlusion`] is on): the early phase keeps what was visible last frame
    /// and last frame's pyramid does not hide, the late phase retests the rest against this
    /// frame's depth, the run's own early depth included (the crate docs, "Two phases"). Off: one
    /// exact phase against the depth the drawers before the run left.
    pub two_pass_over_current_hiz: bool,
    /// The cut's thresholds hold what last frame chose (hysteresis). Off: every record decides on
    /// its own view alone, for a cull that sees another view each time it is recorded (the faces
    /// of a shadow map). Needs [`Self::two_phase_occlusion`] off.
    pub history: bool,
}

impl Default for VgCullConfig {
    fn default() -> Self {
        Self {
            impostor_switch: Default::default(),
            render_scale: 1.0,
            tau_px: 1.0,
            sw_edge_px: 4.0,
            sw_edge_masked_px: 4.0,
            crowded_error: 1.0,
            level_hysteresis: crate::TAU_HYST,
            level_fade_band: 0.0,
            ask_in_view: None,
            tile_density_limit: helio_vg_format::DEFAULT_TILE_DENSITY_LIMIT,
            prefetch_factor: 2.0,
            mode: VgMode::Auto,
            scope: VgCullScope::Full,
            two_phase_occlusion: true,
            max_groups: std::env::var("VGX_GROUPS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(512),
            initial_bin_capacity: INITIAL_CAPACITY,
            initial_queue_capacity: INITIAL_CAPACITY,
            history_bits: 1 << 22,
            stats: true,
            max_bin_capacity: MAX_BIN_CAPACITY,
            sw_masked: false,
            fit_surface_bins: true,
            root_shortcut: std::env::var_os("HELIO_VG_NO_ROOT_SHORTCUT").is_none(),
            current_hiz: false,
            report: false,
            min_instance_px: crate::INSTANCE_MIN_PX,
            two_pass_over_current_hiz: false,
            history: true,
        }
    }
}

/// Everything the cull reads that other crates own. Cheap to copy; buffers are
/// borrowed for the frame. Binding contract (all `read-only storage` except
/// the stream's feedback):
///
/// | field | element |
/// |---|---|
/// | `instances` (`"vg_instances"`) | [`helio_vg_format::GpuVgInstance`] |
/// | `objects` (`"static_objects"`) | 240-byte (60-word) scene-join row; `transform` is read via `GpuVgInstance::object_row` |
/// | `stream` | the eight `helio-vg-stream` buffers (pool, residency, nodes, group refs, headers, bases, quant, feedback); the cull records the pages it wants straight into `feedback` |
/// | `tree` | `helio-pass-vg-bvh` outputs (`vg_gcbvh_*`); `None` when every instance is seeded ([`VgCullInputs::first_seeded`]) |
#[derive(Clone, Copy)]
pub struct VgCullInputs<'a> {
    pub instances: &'a wgpu::Buffer,
    pub objects: &'a wgpu::Buffer,
    pub stream: helio_vg_stream::VgStreamBuffers<'a>,
    pub tree: Option<VgCullTree<'a>>,
    /// The scene's `materials` table (`GpuMaterial` rows, 24 words). `Some` turns on
    /// alpha-mask routing; `None` is the opaque-only path with no material loads.
    pub materials: Option<&'a wgpu::Buffer>,
    /// Rows of `instances` (the traversal ignores BVH leaves beyond it).
    pub instance_count: u32,
    /// The first row of `instances` that is a spatial query's result, few and every one a
    /// candidate: the traversal starts from each of the live ones, beside the root of `tree`,
    /// which holds the rows before it. [`Self::instance_count`] when there are none.
    pub first_seeded: u32,
    /// The most this frame can ask of the bins and queues.
    pub demand: VgCullDemand,
    /// Per `instances` row, the surface remap its pixels carry
    /// (`helio_vg_format::VgInstanceSource::Registry::remaps`): a run drawn
    /// through another space. The raster clips to it and the shading tags
    /// it; `None` for a run drawn where its instances are.
    pub remaps: Option<&'a wgpu::Buffer>,
    /// `vg_published_objects`: the object rows `INST_PUBLISHED` instances
    /// index (`StaticObjectRow` layout); `None` when the run has none (a
    /// one-row stand-in is bound, never read).
    pub published_objects: Option<&'a wgpu::Buffer>,
    /// `vg_composed_parts` (`helio_vg_format::composed`): the composed
    /// instances' part rows and this frame's thinning; `None` with
    /// `published_objects` (a header-only stand-in is bound, never read).
    pub composed_parts: Option<&'a wgpu::Buffer>,
    /// The pose table of the skinned instances (`helio_vg_format::skin`); `None` shows them at
    /// rest (a zero row is bound).
    pub poses: Option<&'a wgpu::Buffer>,
    /// The run holds only an owner's instances, which the owner draws classic
    /// until the run's long pipelines landed: a stage whose pipelines did not
    /// starts them and draws nothing. Otherwise nothing else would draw these
    /// instances, and the stage waits for what is left of the compile.
    pub classic_while_compiling: bool,
    /// The seeded instances' count buffer (`helio_vg_format::VgPublished::count` and the `count`
    /// of a registry run:
    /// `INSTANCE_COUNT_WORDS` words, word `INSTANCE_COUNT_WORD` the rows the producer wrote
    /// this frame): only those rows are seeded. `None`: every row from
    /// [`Self::first_seeded`] on.
    pub instance_count_words: Option<&'a wgpu::Buffer>,
}

/// [`VgCullInputs`] as a run's inputs pass publishes it on its column
/// ([`crate::VgRunColumns::inputs`]): the same fields, the buffers held by
/// value (they are handles).
#[derive(Clone)]
pub struct VgCullInputsData {
    pub instances: wgpu::Buffer,
    pub objects: wgpu::Buffer,
    /// [`helio_vg_stream::VgStreamBuffers::as_array`].
    pub stream: [wgpu::Buffer; 8],
    /// `[nodes, header, items]` of the run's instance BVH.
    pub tree: Option<[wgpu::Buffer; 3]>,
    pub materials: Option<wgpu::Buffer>,
    pub instance_count: u32,
    pub first_seeded: u32,
    pub demand: VgCullDemand,
    pub remaps: Option<wgpu::Buffer>,
    pub published_objects: Option<wgpu::Buffer>,
    pub composed_parts: Option<wgpu::Buffer>,
    pub poses: Option<wgpu::Buffer>,
    pub classic_while_compiling: bool,
    pub instance_count_words: Option<wgpu::Buffer>,
}

impl VgCullInputsData {
    /// The borrowed form the cull and the raster record with.
    pub fn as_inputs(&self) -> VgCullInputs<'_> {
        let [page_pool, residency, nodes, group_refs, asset_headers, asset_bases, asset_quant, feedback] =
            &self.stream;
        VgCullInputs {
            instances: &self.instances,
            objects: &self.objects,
            stream: helio_vg_stream::VgStreamBuffers {
                page_pool,
                residency,
                nodes,
                group_refs,
                asset_headers,
                asset_bases,
                asset_quant,
                feedback,
            },
            tree: self.tree.as_ref().map(|[nodes, header, items]| VgCullTree {
                nodes,
                header,
                items,
            }),
            materials: self.materials.as_ref(),
            instance_count: self.instance_count,
            first_seeded: self.first_seeded,
            demand: self.demand,
            remaps: self.remaps.as_ref(),
            published_objects: self.published_objects.as_ref(),
            composed_parts: self.composed_parts.as_ref(),
            poses: self.poses.as_ref(),
            classic_while_compiling: self.classic_while_compiling,
            instance_count_words: self.instance_count_words.as_ref(),
        }
    }
}

/// A run's instance BVH as the cull reads it (`helio-pass-vg-bvh`).
#[derive(Clone, Copy)]
pub struct VgCullTree<'a> {
    pub nodes: &'a wgpu::Buffer,
    pub header: &'a wgpu::Buffer,
    pub items: &'a wgpu::Buffer,
}

/// Per-frame values the graph knows.
#[derive(Clone, Copy, Debug)]
pub struct VgCullFrame {
    pub width: u32,
    pub height: u32,
}

/// Buffers sized for the current capacities. Replaced (new `Arc`) when one of
/// them grows; pass wrappers and the passes after them re-read it each frame
/// and keep no bind group across frames.
pub struct VgCullBuffers {
    pub visible: wgpu::Buffer,
    /// Every word the cull writes with atomics: the counters, ranges and args
    /// ([`crate::state`], words `0..state::WORDS`), then from
    /// [`state::HISTORY`] this frame's visibility/hysteresis marks
    /// (`history_words`) and the tile block at [`Self::tile_base`]
    /// ([`crate::TILE_WORDS`] words per tile, see the crate docs).
    pub state: wgpu::Buffer,
    pub queues: wgpu::Buffer,
    /// What the traversal only reads, copied from `state` at the start of the
    /// early phase: last frame's marks (`history_words`), then the tile block
    /// with this frame's valve scales (at word `history_words`). Bound
    /// read-only, so the per-job lookups are cached loads, not L2 atomics.
    pub history_ro: wgpu::Buffer,
    pub bin_capacity: u32,
    pub queue_capacity: u32,
    /// `u32` words of the visibility/hysteresis mark set.
    pub history_words: u32,
    /// The 16x16 tile grid of the screen the tile block is sized for.
    pub tiles: [u32; 2],
    /// The run's instance contexts (`helio_vg_format::VgRun::instance_context`):
    /// [`helio_vg_format::GpuVgInstanceContext`] rows indexed like the run's instances. The
    /// instance job writes the row of every instance it walks, in the frame its clusters are
    /// emitted; the cull's jobs below it and the raster read it. A row of an instance not
    /// walked this frame is stale and is read by nobody.
    pub contexts: wgpu::Buffer,
    /// Rows `contexts` holds (at least the instance rows of the frame it was sized for).
    pub context_rows: u32,
    /// `visible` holds every entry's fade word after its bins (a level fade is on).
    pub fade: bool,
}

impl VgCullBuffers {
    /// Word offset of the tile block in `state`.
    pub fn tile_base(&self) -> u32 {
        state::HISTORY + self.history_words
    }

    /// The first element of `visible` that holds fade words, 0 without them.
    pub fn fade_base(&self) -> u32 {
        if self.fade {
            crate::BIN_COUNT * self.bin_capacity
        } else {
            0
        }
    }

    fn tile_block_words(tiles: [u32; 2]) -> u64 {
        u64::from(crate::TILE_WORDS) * u64::from(tiles[0]) * u64::from(tiles[1])
    }

    fn new(
        device: &wgpu::Device,
        bin_capacity: u32,
        queue_capacity: u32,
        history_words: u32,
        tiles: [u32; 2],
        context_rows: u32,
    ) -> Self {
        let (state, history_ro) = Self::history_buffers(device, history_words, tiles);
        Self {
            visible: Self::visible_buffer(device, bin_capacity, false),
            fade: false,
            state,
            queues: Self::queue_buffer(device, queue_capacity),
            history_ro,
            bin_capacity,
            queue_capacity,
            history_words,
            tiles,
            contexts: Self::context_buffer(device, context_rows),
            context_rows,
        }
    }

    fn context_buffer(device: &wgpu::Device, rows: u32) -> wgpu::Buffer {
        let row = std::mem::size_of::<helio_vg_format::GpuVgInstanceContext>() as u64;
        Self::entry_buffer(
            device,
            "VgCull Instance Contexts",
            u64::from(rows.max(1)) * row,
        )
    }

    /// These buffers with contexts for `rows` instance rows. A row is written again before it is
    /// read every frame, so nothing is copied.
    fn with_contexts(&self, device: &wgpu::Device, rows: u32) -> Self {
        Self {
            visible: self.visible.clone(),
            state: self.state.clone(),
            queues: self.queues.clone(),
            history_ro: self.history_ro.clone(),
            bin_capacity: self.bin_capacity,
            queue_capacity: self.queue_capacity,
            history_words: self.history_words,
            tiles: self.tiles,
            contexts: Self::context_buffer(device, rows),
            context_rows: rows,
            fade: self.fade,
        }
    }

    fn visible_buffer(device: &wgpu::Device, bin_capacity: u32, fade: bool) -> wgpu::Buffer {
        let entries = u64::from(crate::BIN_COUNT) * u64::from(bin_capacity);
        // Fade words are two to an element, after the entries.
        let bytes = (entries + if fade { entries.div_ceil(2) } else { 0 }) * 8;
        Self::entry_buffer(device, "VgCull Visible", bytes)
    }

    fn queue_buffer(device: &wgpu::Device, queue_capacity: u32) -> wgpu::Buffer {
        let bytes = QUEUES * u64::from(queue_capacity) * 8;
        Self::entry_buffer(device, "VgCull Queues", bytes)
    }

    fn entry_buffer(device: &wgpu::Device, label: &str, bytes: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// These buffers with other bin and queue capacities: only the one that
    /// changed is replaced. Both hold one frame's entries, so nothing is
    /// copied, and the visibility history is kept.
    fn with_capacities(
        &self,
        device: &wgpu::Device,
        bin_capacity: u32,
        queue_capacity: u32,
    ) -> Self {
        Self {
            visible: if bin_capacity == self.bin_capacity {
                self.visible.clone()
            } else {
                Self::visible_buffer(device, bin_capacity, self.fade)
            },
            state: self.state.clone(),
            queues: if queue_capacity == self.queue_capacity {
                self.queues.clone()
            } else {
                Self::queue_buffer(device, queue_capacity)
            },
            history_ro: self.history_ro.clone(),
            bin_capacity,
            queue_capacity,
            history_words: self.history_words,
            tiles: self.tiles,
            contexts: self.contexts.clone(),
            context_rows: self.context_rows,
            fade: self.fade,
        }
    }

    /// These buffers with or without the fade words (only `visible` is replaced).
    fn with_fade(&self, device: &wgpu::Device, fade: bool) -> Self {
        Self {
            visible: Self::visible_buffer(device, self.bin_capacity, fade),
            state: self.state.clone(),
            queues: self.queues.clone(),
            history_ro: self.history_ro.clone(),
            bin_capacity: self.bin_capacity,
            queue_capacity: self.queue_capacity,
            history_words: self.history_words,
            tiles: self.tiles,
            contexts: self.contexts.clone(),
            context_rows: self.context_rows,
            fade,
        }
    }

    /// `state` and `history_ro`, sized for the mark set and the tile grid.
    fn history_buffers(
        device: &wgpu::Device,
        history_words: u32,
        tiles: [u32; 2],
    ) -> (wgpu::Buffer, wgpu::Buffer) {
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let tile_words = Self::tile_block_words(tiles);
        let state_words = u64::from(state::HISTORY) + u64::from(history_words) + tile_words;
        let ro_words = u64::from(history_words) + tile_words;
        let state = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("VgCull State"),
            size: state_words * 4,
            // VERTEX: the hardware raster reads each bin's range word as its draws' base.
            usage: usage | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::VERTEX,
            mapped_at_creation: false,
        });
        let history_ro = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("VgCull History (read-only copy)"),
            size: (ro_words * 4).max(16),
            usage,
            mapped_at_creation: false,
        });
        (state, history_ro)
    }

    /// These buffers with the tile block resized for a new screen grid: only
    /// `state` and its read-only copy are replaced (a window resize must not
    /// reallocate the bins).
    fn with_tiles(&self, device: &wgpu::Device, tiles: [u32; 2]) -> Self {
        let (state, history_ro) = Self::history_buffers(device, self.history_words, tiles);
        Self {
            visible: self.visible.clone(),
            state,
            queues: self.queues.clone(),
            history_ro,
            bin_capacity: self.bin_capacity,
            queue_capacity: self.queue_capacity,
            history_words: self.history_words,
            tiles,
            contexts: self.contexts.clone(),
            context_rows: self.context_rows,
            fade: self.fade,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuParams {
    screen_width: u32,
    screen_height: u32,
    mode: u32,
    tau_px: f32,
    sw_edge_px: f32,
    instance_count: u32,
    bin_capacity: u32,
    queue_capacity: u32,
    history_bits_mask: u32,
    hist_base: u32,
    ro_tile_base: u32,
    flags: u32,
    max_groups: u32,
    tile_limit: f32,
    prefetch_k: f32,
    tiles_x: u32,
    tiles_y: u32,
    tile_base: u32,
    impostor_switch: f32,
    budget_scale: f32,
    min_instance_px: f32,
    crowded_error: f32,
    ask_margin: f32,
    sw_edge_masked_px: f32,
    /// `1 / (1 + level_hysteresis)`.
    tau_hold: f32,
    level_fade: f32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuPhase {
    phase: u32,
    hiz_valid: u32,
    /// The second pyramid is bound and may be tested against.
    aux_valid: u32,
    _pad: u32,
}

struct Readback {
    staging: wgpu::Buffer,
    ready: Arc<Mutex<Option<Vec<u32>>>>,
    copied: bool,
    in_flight: bool,
    revision: u64,
    /// The scope of the frame the copy is of.
    scope: VgCullScope,
}

/// Staging buffers of the tile-valve readback: enough for the frames a host keeps
/// in flight plus the one being mapped, so watching never waits for the GPU.
const TILE_VALVE_SLOTS: usize = 8;

enum ValveSlotState {
    Free,
    /// The copy is recorded in frame `frame`'s commands (maybe not submitted yet).
    Copied {
        frame: u64,
        tiles: [u32; 2],
    },
    /// Submitted and mapping; the callback fills `ready`.
    Mapping {
        frame: u64,
        tiles: [u32; 2],
        ready: Arc<Mutex<Option<bool>>>,
    },
}

struct ValveSlot {
    buffer: wgpu::Buffer,
    state: ValveSlotState,
}

/// The owned, asynchronous readback of the tile block ([`VgCullCore::watch_tile_valve`]).
#[derive(Default)]
struct TileValveReadback {
    slots: Vec<ValveSlot>,
    /// Frames still to copy.
    remaining: u32,
    samples: std::collections::VecDeque<crate::TileValveSample>,
}

impl TileValveReadback {
    /// Starts mapping every copied slot. Only once its frame is submitted: the
    /// core calls this at the next `begin_frame` (or from the blocking read).
    fn map_copied(&mut self) {
        for slot in &mut self.slots {
            if let ValveSlotState::Copied { frame, tiles } = slot.state {
                let ready = Arc::new(Mutex::new(None));
                let done = ready.clone();
                slot.buffer
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |r| {
                        *done.lock().unwrap_or_else(|p| p.into_inner()) = Some(r.is_ok());
                    });
                slot.state = ValveSlotState::Mapping {
                    frame,
                    tiles,
                    ready,
                };
            }
        }
    }

    /// Moves every mapped slot's block into `samples`, oldest frame first.
    fn collect(&mut self) {
        let mut got = Vec::new();
        for slot in &mut self.slots {
            let ValveSlotState::Mapping {
                frame,
                tiles,
                ref ready,
            } = slot.state
            else {
                continue;
            };
            let Some(ok) = *ready.lock().unwrap_or_else(|p| p.into_inner()) else {
                continue;
            };
            if ok {
                let words = (crate::TILE_WORDS * tiles[0] * tiles[1]) as usize;
                if let Ok(view) = slot.buffer.slice(..).get_mapped_range() {
                    let all = bytemuck::cast_slice::<u8, u32>(&view);
                    got.push(crate::TileValveSample::decode(frame, tiles, &all[..words]));
                }
                slot.buffer.unmap();
            }
            slot.state = ValveSlotState::Free;
        }
        got.sort_by_key(|s| s.frame);
        self.samples.extend(got);
    }

    fn busy(&self) -> bool {
        self.slots
            .iter()
            .any(|s| !matches!(s.state, ValveSlotState::Free))
    }
}

struct Pipelines {
    tiles: helio_core::shader::DeferredCompute,
    seed: helio_core::shader::DeferredCompute,
    phase_init: helio_core::shader::DeferredCompute,
    traverse: helio_core::shader::DeferredCompute,
    finalize: helio_core::shader::DeferredCompute,
    /// `cs_seed_live` (its own module and bind group).
    seed_live: helio_core::shader::DeferredCompute,
}

/// What every cull is built from: a function of the device and the crate's
/// shaders alone, since no [`VgCullConfig`] changes a shader or a layout.
struct CullKernels {
    bgl0: wgpu::BindGroupLayout,
    bgl1: wgpu::BindGroupLayout,
    seed_bgl: wgpu::BindGroupLayout,
    module: wgpu::ShaderModule,
    traverse_layout: wgpu::PipelineLayout,
    pipelines: Pipelines,
    /// The traversals that do less than `pipelines.traverse`, by [`Traversal::index`]: each compiled
    /// off the frame when a cull first asks for it.
    narrower: [OnceLock<Compiling<wgpu::ComputePipeline>>; Traversal::COUNT],
}

/// What a traversal pipeline is compiled for. `pipelines.traverse` draws every frame there is; one
/// that leaves out what a frame has not got draws the same picture with less.
#[derive(Clone, Copy)]
struct Traversal {
    /// [`VgCullScope::Plant`] (`VGC_PLANT_ONLY`).
    plant: bool,
    /// Something may be shown in a pose (`VGC_POSES`): a pose table is bound.
    poses: bool,
}

impl Traversal {
    const COUNT: usize = 4;

    /// Whether this is `pipelines.traverse` itself.
    fn is_full(self) -> bool {
        !self.plant && self.poses
    }

    fn index(self) -> usize {
        usize::from(self.plant) * 2 + usize::from(self.poses)
    }

    fn label(self) -> &'static str {
        [
            "VgCull Traverse (no poses)",
            "VgCull Traverse",
            "VgCull Traverse (plant, no poses)",
            "VgCull Traverse (plant)",
        ][self.index()]
    }
}

/// One [`CullKernels`] for the culls of a graph build: the first cull that
/// takes it builds it ([`VgCullCore::new_sharing`]).
#[derive(Clone, Default)]
pub struct VgCullShare(Arc<OnceLock<Arc<CullKernels>>>);

impl CullKernels {
    fn new(device: &wgpu::Device) -> Self {
        let source = crate::shader_source();
        let module = helio_core::shader::module(device, "VgCull", source.as_str());

        let mut entries0 = vec![
            storage_entry(0, true),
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
        ];
        // 2..=3 instances/objects, 4..=10 stream (read-only), 11 stream feedback.
        for b in 2..=10 {
            entries0.push(storage_entry(b, true));
        }
        entries0.push(storage_entry(11, false));
        // 12..=14 gcbvh nodes/header/items.
        for b in 12..=14 {
            entries0.push(storage_entry(b, true));
        }
        entries0.push(wgpu::BindGroupLayoutEntry {
            binding: 16,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        });
        // 18..=20 state, queues, visible; 21 the read-only history copy; 22
        // materials.
        for b in 18..=20 {
            entries0.push(storage_entry(b, false));
        }
        entries0.push(storage_entry(21, true));
        entries0.push(storage_entry(22, true));
        // 23 the composed object rows.
        entries0.push(storage_entry(23, true));
        // 24 the composed part rows.
        entries0.push(storage_entry(24, true));
        // 25 the instance contexts (written by the instance job).
        entries0.push(storage_entry(25, false));
        // 26 the seed block.
        entries0.push(wgpu::BindGroupLayoutEntry {
            binding: 26,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        // 28 the poses of skinned instances.
        entries0.push(storage_entry(28, true));
        // 27 the second pyramid.
        entries0.push(wgpu::BindGroupLayoutEntry {
            binding: 27,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        });
        let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("VgCull BGL0"),
            entries: &entries0,
        });
        let bgl1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("VgCull BGL1 (phase)"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(std::mem::size_of::<GpuPhase>() as u64),
                },
                count: None,
            }],
        });

        let pl2 = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("VgCull PL"),
            bind_group_layouts: &[Some(&bgl0), Some(&bgl1)],
            immediate_size: 0,
        });
        let pipeline = |label: &str, layout: &wgpu::PipelineLayout, entry: &str| {
            helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };
        // The seed-args module: the producer's count, the seed block, the row limit.
        let seed_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("VgCull Seed Args BGL"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let seed_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("VgCull Seed Live PL"),
            bind_group_layouts: &[Some(&seed_bgl)],
            immediate_size: 0,
        });
        let seed_source = crate::seed_live_source();
        let seed_module =
            helio_core::shader::module(device, "VgCull Seed Live", seed_source.as_str());
        let seed_live = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("VgCull Seed Live"),
                layout: Some(&seed_layout),
                module: &seed_module,
                entry_point: Some("cs_seed_live"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let pipelines = Pipelines {
            seed_live,
            tiles: pipeline("VgCull Tiles", &pl2, "cs_tiles"),
            seed: pipeline("VgCull Seed", &pl2, "cs_seed"),
            phase_init: pipeline("VgCull PhaseInit", &pl2, "cs_phase_init"),
            traverse: pipeline("VgCull Traverse", &pl2, "cs_traverse"),
            finalize: pipeline("VgCull Finalize", &pl2, "cs_finalize"),
        };

        Self {
            bgl0,
            bgl1,
            seed_bgl,
            module,
            traverse_layout: pl2,
            pipelines,
            narrower: Default::default(),
        }
    }
}

/// The buffers, the phase's pyramid and the second pyramid a bind group was built for.
type BindCache = Option<(
    Vec<wgpu::Buffer>,
    Option<wgpu::TextureView>,
    Option<wgpu::TextureView>,
    wgpu::BindGroup,
)>;

pub struct VgCullCore {
    pub config: VgCullConfig,
    /// The pipelines and their layouts, one set for the culls of a graph build.
    kernels: Arc<CullKernels>,
    bg1: wgpu::BindGroup,
    params_buf: wgpu::Buffer,
    round_buf: wgpu::Buffer,
    dummy_view: wgpu::TextureView,
    dummy_buf: wgpu::Buffer,
    /// Bound as `vg_published_objects` of a run without composed instances (one
    /// `StaticObjectRow`, never read).
    dummy_objects: wgpu::Buffer,
    /// Bound as `vg_composed_parts` of a run without composed instances.
    dummy_parts: wgpu::Buffer,
    /// Bound as the tree of a run without one (the shader declares the
    /// header's 128 bytes).
    dummy_tree: wgpu::Buffer,
    /// The seed block (`VgSeed`): the live instance rows. Written from the CPU every frame for the
    /// buffer's rows, then by `cs_seed_live` from the producer's count when the run has one.
    seed_buf: wgpu::Buffer,
    /// What `cs_seed_live` clamps the count to (the instance rows of the frame).
    seed_limits_buf: wgpu::Buffer,
    /// The bind group of `cs_seed_live` and the count buffer it was built for.
    seed_bind: Option<(wgpu::Buffer, wgpu::BindGroup)>,
    buffers: Arc<VgCullBuffers>,
    bind_cache: [BindCache; 2],
    frame: u64,
    readback: Readback,
    valve_readback: TileValveReadback,
    last_stats: Option<Vec<u32>>,
    pending_capacity_stats: Option<Vec<u32>>,
    /// How far the error threshold is raised so the cut fits the bins (1 =
    /// it fits as asked), see [`next_budget_scale`].
    budget_scale: f32,
    /// What the budget controller remembers between read-backs (its park).
    budget_memory: BudgetMemory,
    /// The scope this frame runs with (see [`active_scope`]).
    active: VgCullScope,
    /// The narrower scope that would have changed the picture: the full one is used until another is
    /// asked for.
    fallback: Option<VgCullScope>,
    /// The next early phase drops the valve's tile block (the narrower scope's scales).
    reset_valve: bool,
    size: (u32, u32),
    prepared: bool,
    /// An early phase deferred work that no late phase has taken yet.
    late_owed: bool,
    /// The last read-back counted a cut ([`stats_ext::SPIN_CUT`]): the queues may hold jobs nobody
    /// took, which must not be read as another frame's. (The read-back samples about every third
    /// frame, so a single cut in between goes unseen; a cause that lasts does not.)
    empty_queues: bool,
    /// A cut was logged.
    cut_logged: bool,
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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

impl VgCullCore {
    /// A cull with pipelines of its own (tests and tools; a graph build's runs
    /// take one set, [`Self::new_sharing`]).
    pub fn new(device: &wgpu::Device, config: VgCullConfig) -> Self {
        Self::new_sharing(device, config, &VgCullShare::default())
    }

    /// [`Self::new`] with the pipelines of `share`, built by the first cull
    /// that takes them.
    pub fn new_sharing(device: &wgpu::Device, config: VgCullConfig, share: &VgCullShare) -> Self {
        let kernels = share
            .0
            .get_or_init(|| Arc::new(CullKernels::new(device)))
            .clone();
        let bg1_layout = &kernels.bgl1;
        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("VgCull Params"),
            size: std::mem::size_of::<GpuParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let round_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("VgCull Phases"),
            size: 2 * ROUND_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("VgCull BG1"),
            layout: bg1_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &round_buf,
                    offset: 0,
                    size: NonZeroU64::new(std::mem::size_of::<GpuPhase>() as u64),
                }),
            }],
        });
        let dummy_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("VgCull Dummy HiZ"),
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
        });
        let dummy_view = dummy_tex.create_view(&Default::default());
        let dummy_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("VgCull Dummy Buffer"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let dummy_objects = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("VgCull Dummy Composed Objects"),
            size: std::mem::size_of::<helio_mesh_api::StaticObjectRow>() as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let dummy_parts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("VgCull Dummy Composed Parts"),
            size: helio_vg_format::composed::stand_in().len() as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let history_words = (config.history_bits.next_power_of_two().max(1024)) / 32;
        let buffers = Arc::new(VgCullBuffers::new(
            device,
            config.initial_bin_capacity.min(MAX_BIN_CAPACITY).max(16),
            config.initial_queue_capacity.max(256),
            history_words,
            [1, 1],
            1,
        ));
        let seed_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("VgCull Seed"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let seed_limits_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("VgCull Seed Limits"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("VgCull Stats Readback"),
            size: state::WORDS as u64 * 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            config,
            bg1,
            params_buf,
            round_buf,
            dummy_view,
            dummy_buf,
            dummy_objects,
            dummy_parts,
            dummy_tree: {
                let tree = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("VgCull Empty Tree"),
                    size: 128,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: true,
                });
                tree.unmap();
                tree
            },
            seed_buf,
            seed_limits_buf,
            seed_bind: None,
            buffers,
            bind_cache: [None, None],
            frame: 0,
            readback: Readback {
                staging,
                ready: Arc::new(Mutex::new(None)),
                copied: false,
                in_flight: false,
                revision: 0,
                scope: VgCullScope::Full,
            },
            valve_readback: TileValveReadback::default(),
            last_stats: None,
            pending_capacity_stats: None,
            budget_scale: 1.0,
            budget_memory: BudgetMemory::default(),
            size: (1, 1),
            prepared: false,
            late_owed: false,
            empty_queues: false,
            cut_logged: false,
            active: VgCullScope::Full,
            fallback: None,
            reset_valve: false,
            kernels,
        }
    }

    pub fn buffers(&self) -> &Arc<VgCullBuffers> {
        &self.buffers
    }

    /// Whether both culls run one set of pipelines ([`VgCullShare`]).
    pub fn shares_pipelines_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.kernels, &other.kernels)
    }

    /// Whether the cull runs two phases: the setting, and for a run that tests this frame's
    /// depth ([`VgCullConfig::current_hiz`]) only when it also culls against itself
    /// ([`VgCullConfig::two_pass_over_current_hiz`]).
    pub fn two_phase(&self) -> bool {
        self.config.two_phase_occlusion
            && (!self.config.current_hiz || self.config.two_pass_over_current_hiz)
    }

    /// The scope this frame runs with (decided by [`Self::begin_frame`]).
    pub fn active_scope(&self) -> VgCullScope {
        self.active
    }

    /// Whether [`VgCullConfig::scope`] asks for less than the frame tests because the narrower scope
    /// would draw another picture. A pipeline still compiling is not a fallback.
    pub fn fell_back(&self) -> bool {
        self.config.scope != VgCullScope::Full
            && (self.fallback.is_some() || self.budget_scale > 1.0 || !self.config.stats)
    }

    /// Blocks until the traversals this cull's frames ask for are built (tests and offline tools; a
    /// frame draws the same picture with the full one meanwhile).
    pub fn wait_for_pipelines(&mut self, device: &wgpu::Device) {
        let plant = self.config.scope == VgCullScope::Plant;
        for poses in [false, true] {
            let traversal = Traversal { plant, poses };
            if traversal.is_full() {
                continue;
            }
            if let Err(reason) = self.narrower(device, traversal).wait() {
                panic!("{}: {reason}", traversal.label());
            }
        }
    }

    /// The pipeline of `traversal`, once it is built (always, for the full one).
    fn traversal(
        &self,
        device: &wgpu::Device,
        traversal: Traversal,
    ) -> Option<&wgpu::ComputePipeline> {
        if traversal.is_full() {
            return Some(&self.kernels.pipelines.traverse);
        }
        self.narrower(device, traversal).ready()
    }

    /// The pipeline of a narrower `traversal`, its compile started on the first call.
    fn narrower(
        &self,
        device: &wgpu::Device,
        traversal: Traversal,
    ) -> &Compiling<wgpu::ComputePipeline> {
        let kernels = &self.kernels;
        kernels.narrower[traversal.index()].get_or_init(|| {
            let (module, layout) = (kernels.module.clone(), kernels.traverse_layout.clone());
            Compiling::start(device, traversal.label(), move |device| {
                helio_core::shader::create_compute_pipeline(
                    device,
                    wgpu::ComputePipelineDescriptor {
                        label: Some(traversal.label()),
                        layout: Some(&layout),
                        module: &module,
                        entry_point: Some("cs_traverse"),
                        compilation_options: wgpu::PipelineCompilationOptions {
                            constants: &[
                                ("VGC_PLANT_ONLY", f64::from(u8::from(traversal.plant))),
                                ("VGC_POSES", f64::from(u8::from(traversal.poses))),
                            ],
                            ..Default::default()
                        },
                        cache: None,
                    },
                )
            })
        })
    }

    /// The seed block: word 0 is the instance rows seeded this frame (tests and diagnostics
    /// read it back).
    pub fn seed_block_buffer(&self) -> &wgpu::Buffer {
        &self.seed_buf
    }

    /// Frames begun so far (phase-0 hi-z is trusted from the second).
    pub fn frame_index(&self) -> u64 {
        self.frame
    }

    /// The state words (bins, stats, ...) of the most recent completed
    /// read-back, one to a few frames old.
    pub fn last_state_words(&self) -> Option<&[u32]> {
        self.last_stats.as_deref()
    }

    /// Increments when a new asynchronous GPU stats sample becomes available.
    pub fn stats_revision(&self) -> u64 {
        self.readback.revision
    }

    /// Whether `begin_frame` ran this frame (the late pass skips otherwise).
    pub fn prepared(&self) -> bool {
        self.prepared
    }

    /// Reads back the tile block (the overdraw valve's scales and the estimates
    /// they were stepped from) at the end of each of the next `frames` frames,
    /// asynchronously: the frame records one copy into a staging buffer the core
    /// owns and nothing waits. Collect them with [`Self::take_tile_valve_samples`].
    /// A frame that finds every staging buffer still in flight is skipped (its
    /// sample is missing, so frame numbers show the gap). Replaces any earlier
    /// request; 0 stops.
    pub fn watch_tile_valve(&mut self, frames: u32) {
        self.valve_readback.remaining = frames;
    }

    /// The tile-valve samples whose readback has completed, oldest first. Never
    /// waits for the GPU.
    pub fn take_tile_valve_samples(&mut self) -> Vec<crate::TileValveSample> {
        self.valve_readback.collect();
        self.valve_readback.samples.drain(..).collect()
    }

    /// Diagnostics (capture and tests only: it BLOCKS on the GPU). Every watched
    /// frame's sample, waiting for those still in flight. Call it after the
    /// frames' commands are submitted.
    pub fn tile_valve_samples_blocking(
        &mut self,
        device: &wgpu::Device,
    ) -> Vec<crate::TileValveSample> {
        self.valve_readback.map_copied();
        while self.valve_readback.busy() {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            self.valve_readback.collect();
        }
        self.take_tile_valve_samples()
    }

    /// Records the copy of the tile block for a watched frame (after the frame's
    /// last phase: the estimate is complete and the scale is the one it used).
    fn record_tile_valve_copy(&mut self, rec: &mut CommandRecorder<'_>, device: &wgpu::Device) {
        let rb = &mut self.valve_readback;
        if rb.remaining == 0 {
            return;
        }
        rb.remaining -= 1;
        let b = &self.buffers;
        let bytes = VgCullBuffers::tile_block_words(b.tiles) * 4;
        let free = rb
            .slots
            .iter()
            .position(|s| matches!(s.state, ValveSlotState::Free) && s.buffer.size() >= bytes);
        let slot = match free {
            Some(i) => i,
            None => {
                // A slot too small for the grid is replaced; otherwise grow up to
                // the cap, and past it the frame is skipped.
                let small = rb.slots.iter().position(|s| {
                    matches!(s.state, ValveSlotState::Free) && s.buffer.size() < bytes
                });
                if small.is_none() && rb.slots.len() >= TILE_VALVE_SLOTS {
                    return;
                }
                let slot = ValveSlot {
                    buffer: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("VgCull Tile Valve Readback"),
                        size: bytes.max(16),
                        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }),
                    state: ValveSlotState::Free,
                };
                match small {
                    Some(i) => {
                        rb.slots[i] = slot;
                        i
                    }
                    None => {
                        rb.slots.push(slot);
                        rb.slots.len() - 1
                    }
                }
            }
        };
        rec.copy_buffer_to_buffer(
            &b.state,
            u64::from(b.tile_base()) * 4,
            &rb.slots[slot].buffer,
            0,
            bytes,
        );
        rb.slots[slot].state = ValveSlotState::Copied {
            frame: self.frame,
            tiles: b.tiles,
        };
    }

    /// Start of frame: finish any stats read-back (growing capacities), size
    /// the tile block for the screen and upload the frame constants.
    pub fn begin_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &VgCullFrame,
        inputs: &VgCullInputs<'_>,
    ) {
        self.poll_readback();
        let b = &self.buffers;
        let bin_ceiling = self.config.max_bin_capacity.clamp(16, MAX_BIN_CAPACITY);
        // Ahead of this frame, to the most it can emit.
        let mut bin_cap = grown_to(b.bin_capacity, inputs.demand.clusters, bin_ceiling);
        let mut queue_cap = grown_to(b.queue_capacity, inputs.demand.jobs, QUEUE_DEMAND_CEILING);
        // Another scope asked for: it may be tried.
        if self
            .fallback
            .is_some_and(|failed| failed != self.config.scope)
        {
            self.fallback = None;
        }
        // And after an earlier one, by what the GPU saw.
        if let Some(words) = self.pending_capacity_stats.take() {
            let st = |i: u32| words[(state::STATS + i) as usize];
            let cuts = words[(state::STATS_EXT + crate::stats_ext::SPIN_CUT) as usize];
            if cuts > 0 {
                self.empty_queues = true;
                if !std::mem::replace(&mut self.cut_logged, true) {
                    log::warn!(
                        "virtual geometry: the cull's traversal was cut {cuts} time(s) in a frame, geometry may be \
                         missing; the work left {} job(s) lost",
                        st(stats::JOB_OVERFLOW)
                    );
                }
            }
            let max_bin = (0..crate::BIN_COUNT)
                .map(|i| words[i as usize])
                .max()
                .unwrap_or(0);
            // A bin that cannot grow and was asked for more than it holds
            // dropped clusters: coarsen the cut until it fits. A narrower scope
            // that overflows is replaced by the full one instead.
            let sampled = self.readback.scope;
            if sampled != VgCullScope::Full
                && narrowed_scope_broke(&words, b.bin_capacity, bin_ceiling, b.queue_capacity)
            {
                if sampled == self.config.scope && self.fallback != Some(sampled) {
                    log::warn!(
                        "virtual geometry: the {sampled:?} cull would draw another picture here (a bin or the queue is \
                         full, or the overdraw valve acts); culling in full until another mode is chosen"
                    );
                    self.fallback = Some(sampled);
                }
            } else {
                self.budget_scale = next_budget_scale(
                    &mut self.budget_memory,
                    self.budget_scale,
                    max_bin,
                    b.bin_capacity,
                    b.bin_capacity >= bin_ceiling,
                );
            }
            if st(stats::VISIBLE_OVERFLOW) > 0 || max_bin > bin_cap / 4 * 3 {
                let seen = (max_bin.max(b.bin_capacity) * 2).next_power_of_two();
                bin_cap = bin_cap.max(seen.min(bin_ceiling));
            }
            if st(stats::JOB_OVERFLOW) > 0 || st(stats::PEAK_QUEUE) > b.queue_capacity / 4 * 3 {
                queue_cap = queue_cap.max((b.queue_capacity * 2).min(MAX_QUEUE_CAPACITY));
            }
            if std::env::var_os("VG_DEBUG").is_some() {
                eprintln!(
                    "VgCull stats: bins {:?} jobs {} tested {} emitted {} deferred {} culled(frustum {} occl {} cone {} sse {}) page_req {} overflow(job {} vis {}) budget_scale {:.2}",
                    &words[..crate::BIN_COUNT as usize],
                    words[(state::STATS + stats::JOBS) as usize],
                    words[(state::STATS + stats::CLUSTERS_TESTED) as usize],
                    words[(state::STATS + stats::EMITTED) as usize],
                    words[(state::STATS + stats::DEFERRED) as usize],
                    words[(state::STATS + stats::CULLED_FRUSTUM) as usize],
                    words[(state::STATS + stats::CULLED_OCCLUSION) as usize],
                    words[(state::STATS + stats::CULLED_CONE) as usize],
                    words[(state::STATS + stats::CULLED_SSE) as usize],
                    words[(state::STATS + stats::PAGE_REQUESTS) as usize],
                    words[(state::STATS + stats::JOB_OVERFLOW) as usize],
                    words[(state::STATS + stats::VISIBLE_OVERFLOW) as usize],
                    self.budget_scale,
                );
            }
            self.last_stats = Some(words);
        }
        if bin_cap != b.bin_capacity || queue_cap != b.queue_capacity {
            helio_core::cpu_scope!("VgCull: grow bins and queues");
            self.buffers = Arc::new(b.with_capacities(device, bin_cap, queue_cap));
            self.bind_cache = [None, None];
        }
        let fade = self.config.level_fade_band > 0.0;
        if fade != self.buffers.fade {
            self.buffers = Arc::new(self.buffers.with_fade(device, fade));
            self.bind_cache = [None, None];
        }
        let tiles = [
            frame.width.max(1).div_ceil(crate::TILE_SIZE),
            frame.height.max(1).div_ceil(crate::TILE_SIZE),
        ];
        if tiles != self.buffers.tiles {
            self.buffers = Arc::new(self.buffers.with_tiles(device, tiles));
            self.bind_cache = [None, None];
        }
        // A context row for every instance row of the frame (powers of two, never smaller).
        if inputs.instance_count > self.buffers.context_rows {
            helio_core::cpu_scope!("VgCull: grow instance contexts");
            let rows = inputs
                .instance_count
                .checked_next_power_of_two()
                .unwrap_or(inputs.instance_count);
            self.buffers = Arc::new(self.buffers.with_contexts(device, rows));
            self.bind_cache = [None, None];
        }
        // The seed block for every seeded row of the buffer; `cs_seed_live` narrows it to the
        // rows the producer wrote when it counts them (`record_phase`).
        let first_seeded = inputs.first_seeded.min(inputs.instance_count);
        let seeded = inputs.instance_count - first_seeded;
        helio_core::upload::write_buffer(
            queue,
            &self.seed_buf,
            0,
            bytemuck::cast_slice(&[seeded, first_seeded, 0, 0]),
        );
        helio_core::upload::write_buffer(
            queue,
            &self.seed_limits_buf,
            0,
            bytemuck::cast_slice(&[seeded, 0, 0, 0]),
        );
        let plant_ready = self.config.scope == VgCullScope::Plant
            && self
                .traversal(
                    device,
                    Traversal {
                        plant: true,
                        poses: inputs.poses.is_some() || crate::off("nopose"),
                    },
                )
                .is_some();
        let active = active_scope(
            self.config.scope,
            self.fallback,
            self.budget_scale,
            self.config.stats,
            plant_ready,
        );
        self.reset_valve |= self.active != VgCullScope::Full && active == VgCullScope::Full;
        self.active = active;
        let two_phase = self.two_phase();
        let b = &self.buffers;
        self.frame += 1;
        self.size = (frame.width.max(1), frame.height.max(1));
        let mut flags = 0;
        if two_phase {
            flags |= FLAG_TWO_PHASE;
        }
        if self.config.stats {
            flags |= FLAG_STATS;
        }
        if !self.config.root_shortcut {
            flags |= FLAG_NO_ROOT_SHORTCUT;
        }
        if self.config.current_hiz {
            flags |= FLAG_CURRENT_HIZ;
        }
        if !self.config.history {
            flags |= crate::FLAG_NO_HISTORY;
        }
        if self.config.report {
            flags |= crate::FLAG_REPORT;
        }
        if self.active == VgCullScope::Frustum {
            flags |= crate::FLAG_COMPOSED_NO_DEPTH;
        }
        if inputs.materials.is_some() {
            flags |= FLAG_MASKED;
            if self.config.sw_masked {
                flags |= FLAG_SW_MASKED;
            }
            if !self.config.fit_surface_bins {
                flags |= crate::FLAG_ONE_CUT_OUT_BIN;
            }
        }
        let params = GpuParams {
            screen_width: self.size.0,
            screen_height: self.size.1,
            mode: mode_bits(self.config.mode),
            tau_px: self.config.tau_px,
            sw_edge_px: self.config.sw_edge_px,
            instance_count: inputs.instance_count,
            bin_capacity: b.bin_capacity,
            queue_capacity: b.queue_capacity,
            history_bits_mask: b.history_words * 32 - 1,
            hist_base: state::HISTORY,
            ro_tile_base: b.history_words,
            flags,
            max_groups: self.config.max_groups.max(1),
            tile_limit: self.config.tile_density_limit.max(0.0),
            prefetch_k: self.config.prefetch_factor.max(1.0),
            tiles_x: b.tiles[0],
            tiles_y: b.tiles[1],
            tile_base: b.tile_base(),
            impostor_switch: self
                .config
                .impostor_switch
                .size
                .at(self.config.render_scale),
            budget_scale: self.budget_scale,
            min_instance_px: if self.config.min_instance_px.is_finite() {
                self.config.min_instance_px.max(0.0)
            } else {
                0.0
            },
            crowded_error: self.config.crowded_error,
            ask_margin: self.config.ask_in_view.unwrap_or(-1.0),
            sw_edge_masked_px: self.config.sw_edge_masked_px,
            tau_hold: if self.config.level_fade_band > 0.0 {
                1.0
            } else {
                1.0 / (1.0 + self.config.level_hysteresis.max(0.0))
            },
            level_fade: self.config.level_fade_band.max(0.0),
            _pad: [0; 2],
        };
        helio_core::upload::write_buffer(queue, &self.params_buf, 0, bytemuck::bytes_of(&params));
        self.prepared = true;
    }

    fn poll_readback(&mut self) {
        // Last frame's tile-valve copy is submitted by now.
        self.valve_readback.collect();
        self.valve_readback.map_copied();
        let rb = &mut self.readback;
        if rb.copied && !rb.in_flight {
            let ready = rb.ready.clone();
            let buf = rb.staging.clone();
            rb.staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |r| {
                    if r.is_ok() {
                        let words: Vec<u32> = {
                            let Ok(view) = buf.slice(..).get_mapped_range() else {
                                return;
                            };
                            bytemuck::cast_slice::<u8, u32>(&view).to_vec()
                        };
                        *ready.lock().unwrap() = Some(words);
                    }
                });
            rb.in_flight = true;
            rb.copied = false;
        }
        if rb.in_flight {
            if let Some(words) = rb.ready.lock().unwrap().take() {
                rb.staging.unmap();
                rb.in_flight = false;
                rb.revision = rb.revision.wrapping_add(1);
                self.pending_capacity_stats = Some(words.clone());
                self.last_stats = Some(words);
            }
        }
    }

    /// Records one phase (0 = early, 1 = late). `hiz` is that phase's Hi-Z
    /// (previous frame for 0, the phase-0 build for 1); `None` skips occlusion
    /// for the phase.
    pub fn record_phase(
        &mut self,
        rec: &mut CommandRecorder<'_>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &wgpu::Buffer,
        inputs: &VgCullInputs<'_>,
        hiz: Option<&wgpu::TextureView>,
        phase: u32,
    ) {
        self.record_phase_over(rec, device, queue, camera, inputs, hiz, None, phase);
    }

    /// [`Self::record_phase`] with the second pyramid of a run that culls two-pass over this
    /// frame's depth ([`VgCullConfig::two_pass_over_current_hiz`]). For such a run `hiz` is the
    /// depth the drawers before it left (phase 0) and that depth with its own phase 0 over it
    /// (phase 1); `aux` is last frame's pyramid, read in phase 0. `aux` is ignored by any other
    /// run.
    #[allow(clippy::too_many_arguments)] // One more than `record_phase`, which the tests call.
    pub fn record_phase_over(
        &mut self,
        rec: &mut CommandRecorder<'_>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &wgpu::Buffer,
        inputs: &VgCullInputs<'_>,
        hiz: Option<&wgpu::TextureView>,
        aux: Option<&wgpu::TextureView>,
        phase: u32,
    ) {
        let two_phase = self.two_phase();
        let b = self.buffers.clone();
        let marks_bytes = u64::from(state::HISTORY) * 4;
        let hist_bytes = u64::from(b.history_words) * 4;
        if phase == 0 {
            // Last frame's marks become this frame's read-only set, then the
            // counters and the marks start over. Nothing writes the read set
            // during the frame, so both phases read the same snapshot.
            rec.copy_buffer_to_buffer(&b.state, marks_bytes, &b.history_ro, 0, hist_bytes);
            rec.clear_buffer(&b.state, 0, Some(marks_bytes + hist_bytes));
            // The queues are all zero between phases (every reserved slot is
            // taken and zeroed), except after a traversal that was cut, and the
            // deferred queue when the early phase's deferrals were never taken
            // by a late phase.
            if std::mem::take(&mut self.empty_queues) {
                rec.clear_buffer(&b.queues, 0, None);
            } else if self.late_owed {
                let q = u64::from(b.queue_capacity) * 8;
                rec.clear_buffer(&b.queues, q, Some(q));
            }
            self.late_owed = two_phase;
            if std::mem::take(&mut self.reset_valve) {
                rec.clear_buffer(
                    &b.state,
                    u64::from(b.tile_base()) * 4,
                    Some(VgCullBuffers::tile_block_words(b.tiles) * 4),
                );
            }
        } else {
            self.late_owed = false;
        }
        // Phase 0 trusts last frame's Hi-Z only from the second frame on
        // (frame 1 has no previous depth). Stale-but-valid is still safe.
        // This frame's Hi-Z (`current_hiz`) is valid whenever it is there.
        let hiz_valid = hiz.is_some()
            && (self.config.current_hiz || (two_phase && (phase == 1 || self.frame >= 2)));
        // The second pyramid: last frame's in the early phase (none on the first frame).
        let aux = aux.filter(|_| self.config.current_hiz && two_phase && phase == 0);
        let aux_valid = aux.is_some() && self.frame >= 2;

        let block = u64::from(phase) * ROUND_STRIDE;
        queue.write_buffer(
            &self.round_buf,
            block,
            bytemuck::bytes_of(&GpuPhase {
                phase,
                hiz_valid: hiz_valid as u32,
                aux_valid: aux_valid as u32,
                _pad: 0,
            }),
        );

        let bg0 = self.bind_group0(device, camera, inputs, hiz, aux, phase as usize, &b);
        // The rows the producer wrote this frame are all the seeding covers.
        if let (0, Some(counts)) = (phase, inputs.instance_count_words) {
            let group = self.seed_bind_group(device, counts);
            let mut pass = rec.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("VgCull Seed Live"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &group, &[]);
            pass.set_pipeline(&self.kernels.pipelines.seed_live);
            pass.dispatch_workgroups(1, 1, 1);
        }
        if phase == 0 {
            // The valve scales of this frame, then their read-only copy (the
            // tile words the traversal accumulates into are copied too and
            // never read from the copy).
            let mut pass = rec.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("VgCull Tiles"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &bg0, &[]);
            pass.set_bind_group(1, &self.bg1, &[0]);
            pass.set_pipeline(&self.kernels.pipelines.tiles);
            pass.dispatch_workgroups((b.tiles[0] * b.tiles[1]).div_ceil(64), 1, 1);
            drop(pass);
            rec.copy_buffer_to_buffer(
                &b.state,
                u64::from(b.tile_base()) * 4,
                &b.history_ro,
                hist_bytes,
                VgCullBuffers::tile_block_words(b.tiles) * 4,
            );
        }
        let mut pass = rec.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(if phase == 0 {
                "VgCull Early"
            } else {
                "VgCull Late"
            }),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &bg0, &[]);
        pass.set_bind_group(1, &self.bg1, &[block as u32]);
        // The phase's queued work: the instance tree's root and the seeded
        // instances (early), the early phase's deferrals (late).
        pass.set_pipeline(if phase == 0 {
            &self.kernels.pipelines.seed
        } else {
            &self.kernels.pipelines.phase_init
        });
        pass.dispatch_workgroups(1, 1, 1);
        // The whole traversal, one persistent dispatch (see the crate docs).
        let traversal = Traversal {
            plant: self.active == VgCullScope::Plant,
            poses: inputs.poses.is_some() || crate::off("nopose"),
        };
        {
            static USED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let ready = self.traversal(device, traversal).is_some();
            let bit = 1 << (traversal.index() * 2 + usize::from(ready));
            if USED.fetch_or(bit, std::sync::atomic::Ordering::Relaxed) & bit == 0 {
                eprintln!(
                    "VGX: {} {}",
                    traversal.label(),
                    if ready { "in use" } else { "not built yet" }
                );
            }
        }
        pass.set_pipeline(
            self.traversal(device, traversal)
                .unwrap_or(&self.kernels.pipelines.traverse),
        );
        pass.dispatch_workgroups(self.config.max_groups.max(1), 1, 1);
        pass.set_pipeline(&self.kernels.pipelines.finalize);
        pass.dispatch_workgroups(1, 1, 1);
        drop(pass);

        let last = if two_phase { 1 } else { 0 };
        if phase == last && !self.readback.copied && !self.readback.in_flight {
            rec.copy_buffer_to_buffer(
                &b.state,
                0,
                &self.readback.staging,
                0,
                state::WORDS as u64 * 4,
            );
            self.readback.copied = true;
            self.readback.scope = self.active;
        }
        if phase == last {
            self.record_tile_valve_copy(rec, device);
        }
    }

    /// The bind group of `cs_seed_live` for the run's count buffer (rebuilt only when the
    /// producer replaces that buffer).
    fn seed_bind_group(&mut self, device: &wgpu::Device, counts: &wgpu::Buffer) -> wgpu::BindGroup {
        if let Some((held, group)) = &self.seed_bind {
            if held == counts {
                return group.clone();
            }
        }
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("VgCull Seed Live BG"),
            layout: &self.kernels.seed_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: counts.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.seed_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.seed_limits_buf.as_entire_binding(),
                },
            ],
        });
        self.seed_bind = Some((counts.clone(), group.clone()));
        group
    }

    #[allow(clippy::too_many_arguments)] // The phase's inputs, each a distinct binding source.
    fn bind_group0(
        &mut self,
        device: &wgpu::Device,
        camera: &wgpu::Buffer,
        i: &VgCullInputs<'_>,
        hiz: Option<&wgpu::TextureView>,
        aux: Option<&wgpu::TextureView>,
        slot: usize,
        b: &VgCullBuffers,
    ) -> wgpu::BindGroup {
        let materials = i.materials.unwrap_or(&self.dummy_buf);
        let mut bufs: Vec<&wgpu::Buffer> = vec![camera, &self.params_buf, i.instances, i.objects];
        bufs.extend(i.stream.as_array());
        let tree = i.tree.unwrap_or(VgCullTree {
            nodes: &self.dummy_tree,
            header: &self.dummy_tree,
            items: &self.dummy_tree,
        });
        bufs.extend([
            tree.nodes,
            tree.header,
            tree.items,
            &b.state,
            &b.queues,
            &b.visible,
            &b.history_ro,
        ]);
        bufs.push(materials);
        bufs.push(i.published_objects.unwrap_or(&self.dummy_objects));
        bufs.push(i.composed_parts.unwrap_or(&self.dummy_parts));
        bufs.push(&b.contexts);
        bufs.push(&self.seed_buf);
        bufs.push(i.poses.unwrap_or(&self.dummy_buf));
        let key: Vec<wgpu::Buffer> = bufs.iter().map(|b| (*b).clone()).collect();
        if let Some((k, v, a, bg)) = &self.bind_cache[slot] {
            if *k == key && v.as_ref() == hiz && a.as_ref() == aux {
                return bg.clone();
            }
        }
        let view = hiz.unwrap_or(&self.dummy_view);
        let aux_view = aux.unwrap_or(&self.dummy_view);
        let mut entries: Vec<wgpu::BindGroupEntry<'_>> = Vec::new();
        // bufs[0..15] = bindings 0..=14, then the pyramid (16), then
        // bufs[15..24] = 18..=26, the second pyramid (27) and the poses (28).
        for (n, buf) in bufs.iter().enumerate().take(15) {
            entries.push(wgpu::BindGroupEntry {
                binding: n as u32,
                resource: buf.as_entire_binding(),
            });
        }
        entries.push(wgpu::BindGroupEntry {
            binding: 16,
            resource: wgpu::BindingResource::TextureView(view),
        });
        for (n, buf) in bufs.iter().enumerate().skip(15) {
            entries.push(wgpu::BindGroupEntry {
                binding: n as u32 + if n < 24 { 3 } else { 4 },
                resource: buf.as_entire_binding(),
            });
        }
        entries.push(wgpu::BindGroupEntry {
            binding: 27,
            resource: wgpu::BindingResource::TextureView(aux_view),
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("VgCull BG0"),
            layout: &self.kernels.bgl0,
            entries: &entries,
        });
        self.bind_cache[slot] = Some((key, hiz.cloned(), aux.cloned(), bg.clone()));
        bg
    }
}
