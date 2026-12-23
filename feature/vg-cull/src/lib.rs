//! Virtual geometry GPU culling and selection (plan: `.agents/plans/virtual-geometry.md`
//! sections 2.1, 4, 5.3).
//!
//! One instance-agnostic traversal answers "which clusters of which instances
//! get rasterised this frame, and by which tier":
//!
//! 1. A job traversal starts at the global instance BVH
//!    (`"vg_gcbvh_nodes"`/`"vg_gcbvh_header"`), descends to instances, then
//!    into each instance's per-asset 4-wide cluster-group hierarchy
//!    ([`helio_vg_format::GpuHierarchyNode`]). There is no per-instance
//!    dispatch and no per-instance cluster list: a job is `{instance, node}`.
//!    Each phase is **one persistent dispatch** (see "Traversal" below).
//! 2. Every job tests its own bound (`vg_cull_bounds.wgsl`): frustum, screen-space error entry test
//!    (`project(max_parent_error) > tau`), two-phase Hi-Z occlusion. The
//!    instance job tests the whole instance first (see "The instance job").
//! 3. A cluster is drawn iff its parent group is refined and its own is not
//!    (see "The cut" below), after the cone cull (`INST_CONE_CULL`) and its own
//!    frustum/occlusion test. If the pages of the clusters it was simplified
//!    from are not resident it is drawn *instead* (its parent group refined
//!    alone) and those pages are requested.
//! 4. Survivors are written into bins (below), together with indirect
//!    draw/dispatch args for the raster tiers. A workgroup stages the clusters
//!    one wave emits and reserves their bin entries with one global atomic per
//!    bin; their tile-estimate contributions are summed per tile in workgroup
//!    memory and added once per tile per wave.
//!
//! # The cut
//!
//! Per-cluster screen-space error is the only LOD driver: a group is *refined*
//! (its finer clusters replace its own) when `project(error * lod_error_scale *
//! instance_scale) > tau`, tau being the stable `tau_px` setting. There is no
//! screen-wide density multiplier, so density follows geometry. The stored error
//! is used as is, and the builder stores the true deviation (position, normal and
//! uv, monotone, never relaxed for density), so `error <= tau` pixels bounds what
//! a swap can change.
//!
//! * **Hysteresis** ([`TAU_HYST`], [`EDGE_HYST`]). A group refined last frame
//!   stays refined until its error drops under `tau / (1 + TAU_HYST)`, so the
//!   `error <= tau` bound always holds and only the finer side is held; the
//!   SW/HW edge test is held the same way: software class at `edge <= sw_edge_px`,
//!   kept until `edge <= sw_edge_px * (1 + EDGE_HYST)`. The memory is the
//!   visibility hash set, salted per decision, keyed by the group's (identical on
//!   both sides) sphere and error, so the two sides of a decision always agree.
//!   Decisions below the hold threshold skip hashing/history reads entirely.
//!   History marking first tests this frame's accumulating marks (in `state`) to
//!   avoid repeated atomic writes. Last frame's marks are copied to a read-only
//!   buffer (`VgCullBuffers::history_ro`) and the marks cleared before the early
//!   phase, so every per-job lookup is a cached load rather than an L2 atomic.
//! * **Budget.** The visible-cluster bins are bounded
//!   (`max_visible_clusters`), and a cut that asks for more than a bin holds
//!   would lose whichever clusters arrive last: holes anywhere. While a bin that
//!   cannot grow overflows, tau is raised for the next frames until the cut
//!   fits, small instances first (`budget_tau_scale`), and falls back once the
//!   bins have room. The `error <= tau` bound holds only within the budget.
//! * **Prefetch** ([`VgCullDynamic::prefetch_factor`]). Child pages are
//!   requested (and resident ones touched) while `error * k > tau`, so fine pages
//!   are resident before the cut needs them; a page the cut needs now is
//!   *urgent* and is scheduled before every prefetch.
//! * **Overdraw valve** ([`VgCullDynamic::tile_density_limit`]). Every emitted
//!   cluster adds its triangles and covered area to the 16x16 tiles it covers
//!   (`tile estimate`, in `state`); next frame `cs_tiles` turns that into triangles per
//!   covered pixel per tile. Only a tile over the limit coarsens, slowly and with
//!   a dead band ([`TILE_BAND`]), by at most [`TILE_SCALE_MAX`]x, and only the
//!   groups whose footprint covers it feel it. The cut is discrete, so one
//!   group swapping can move a tile across the whole band (a cliff, where no
//!   scale is in the band); a tile that falls under the band right after a
//!   coarsening step has found one and parks: it holds its scale until its
//!   density moves by more than the band ([`TILE_STEP_COARSEN`]). Without it
//!   the forest's still shots cycled in hundreds of tiles. Diagnostics read the tile block back without stalling the frame
//!   ([`VgCullCore::watch_tile_valve`], decoded as [`TileValveSample`]); the
//!   capture's valve check (`vg_stress --capture-check-valve`) is built on it.
//!
//! # What a cluster is tested with
//!
//! The error test needs one sphere for all the clusters a group produced, so
//! that they switch together; it holds the whole group and is several times
//! larger than any of them. Everything after the cut asks about the cluster
//! itself, so it uses the cluster's own box ([`helio_vg_format::GpuClusterBounds`],
//! loaded only for a cluster the cut keeps): the normal cone, the frustum, the
//! depth pyramid (the rectangle that holds the box's eight corners, looked up
//! by pixel at a level where it is two texels wide at most), the overdraw
//! estimate, and the choice of rasterizer, by the length on screen of the
//! cluster's longest triangle edge. All of it is conservative: a box, a
//! rectangle and an edge never end inside what they stand for
//! (`tests/bounds_gpu.rs`).
//!
//! # The instance job
//!
//! Everything decided once an instance is decided by its instance job, before
//! any node or cluster of it is loaded:
//!
//! * **One read.** The job reads the instance's first object row, resolves the
//!   model, scale, error scale, threshold and flags, and writes them as one
//!   [`helio_vg_format::GpuVgInstanceContext`] row (80 bytes) into the run's
//!   contexts ([`VgCullBuffers::contexts`], published under
//!   [`helio_vg_format::VgRun::instance_context`]). Every hierarchy and cluster
//!   job below reads that row, and so does the raster; none reads the object
//!   row's transform again. A row is written before any job below the instance
//!   exists, in the frame its clusters are emitted.
//! * **Whole-instance tests.** The bound is the sphere holding the spheres of
//!   the asset's root node's children (what the walk tests one by one, so a
//!   frustum rejection here leaves the cut unchanged). Against it: the frustum;
//!   the size ([`VgCullConfig::min_instance_px`]: an instance that is not
//!   composed and narrower than that at its nearest point draws nothing); and
//!   the phase's occlusion policy. [`stats_ext`] counts each.
//! * **Identity.** Hysteresis and visibility marks name an instance by its row
//!   in a run with an instance tree, and by where it stands and what it draws
//!   in a run that seeds its instances ([`FLAG_EXPLICIT_INSTANCES`]): those
//!   rows are a query's result, in another order every frame.
//! * **Seeding.** A run that seeds its instances dispatches the seeding
//!   indirectly, sized by the rows its producer wrote this frame
//!   ([`VgCullInputs::instance_count_words`], the run's
//!   [`helio_vg_format::VgRun::instance_count`]), and reads no row past them.
//!   Without a count it seeds every row of the buffer.
//!
//! # Bounded work
//!
//! * A software kernel's thread walks one triangle's pixel box. A cluster whose
//!   longest edge may be over [`SW_MAX_EDGE_PX`] on screen takes the hardware
//!   raster whatever asked for the software one
//!   ([`stats_ext::SW_TOO_LARGE`]).
//! * The traversal's reads of unwritten slots and a workgroup's waves, idle and
//!   working, have a budget for the whole dispatch ([`SLOT_SPIN_MAX`],
//!   [`WAVE_MAX`]; [`reference::traversal_ceiling_us`] turns them into time) and
//!   count what they cut ([`stats_ext::SPIN_CUT`]); an ordinary frame cuts
//!   nothing. A cut leaves jobs in the queues, which the next frame would take
//!   for its own, so the queues are emptied after one.
//! * A composed cluster none of whose parts is drawn this frame is not emitted
//!   ([`stats_ext::CLUSTERS_THINNED`]): every stage would place its vertices at
//!   points. The cook fills clusters in the order of the parts' ranks, so the
//!   cluster's own part row (`helio_vg_format::composed::ComposedPart::cluster`,
//!   the row the cull reads anyway for its bounds) says whether any rank of it
//!   may be drawn, and what is emitted follows the parts drawn. Clusters of one
//!   bundle share a visibility mark, so a bundle seen last frame is tried early
//!   whichever of its clusters come up.
//!
//! # Two phases and the Hi-Z hook
//!
//! [`VgCullEarlyPass`] and [`VgCullLatePass`] are two graph passes sharing one
//! [`VgCullCore`]. The graph order is:
//!
//! ```text
//! VgCullEarlyPass   phase 0: re-draw what was visible last frame (tested against
//!                   last frame's Hi-Z), defer the rest; writes "vg_cull_early"
//! <tier raster, early>   draws phase-0 args (`phase 0` ranges/args below)
//! <Hi-Z build>      MUST publish a Hi-Z of the frame's depth with everything phase 0
//!                   drew, in hardware and in compute, as `KEY_HIZ_LATE`
//! VgCullLatePass    phase 1: retest deferred work against that Hi-Z; writes "vg_cull"
//! <tier raster, late>    draws the phase-1 delta (`phase 1` ranges/args below)
//! ```
//!
//! If `KEY_HIZ_LATE` is absent phase 1 skips occlusion (correct, just not
//! culled). `VgCullConfig::two_phase_occlusion = false` disables occlusion and
//! the history entirely; the late pass then does nothing.
//!
//! A run drawn after other drawers ([`VgCullConfig::current_hiz`]) tests its
//! early phase against this frame's depth as they left it, exactly, and drops
//! what it hides. Alone that is one phase. With
//! [`VgCullConfig::two_pass_over_current_hiz`] the run also hides itself: the
//! early phase keeps only what was visible last frame and last frame's pyramid
//! ([`KEY_HIZ_EARLY`], the frame's) does not hide, and defers the rest; the
//! late phase retests the deferred work against [`KEY_HIZ_LATE`]. Nothing this
//! frame's depth leaves visible is missing, so nothing pops.
//!
//! # Output buffers
//!
//! All published through [`VgCullFrameData`] (registry keys `"vg_cull_early"`
//! and `"vg_cull"`). Words are `u32`.
//!
//! | buffer | layout |
//! |---|---|
//! | `visible_clusters` | `array<vec2<u32>>` = `{instance_id, cluster_slot}`. Seven bins of `bin_capacity` entries: entry `k` of bin `b` is at `b * bin_capacity + k`, and that **unified index** is the "visible cluster index" of the vis-buffer id (`helio_vg_format::vis_pack`). `instance_id` is a row of `vg_instances`, `cluster_slot` is `helio_vg_format::cluster_slot(pool_slot, local)` = `pool_slot << 11 | local` (page word base `pool_slot * 32768`). |
//! | `state` | `array<u32>`, see [`state`]: bin counts, [`stats`], queue cursors, phase-0 counts, **ranges** and **indirect args**. |
//! | page requests | Not a buffer of this pass: wanted pages, in the pool or not, are recorded with the error shown without them in `helio-vg-stream`'s `vg_feedback` (`vg_want_page`, `vg_use_page`), which the store reads back. `stats::PAGE_REQUESTS` is no longer counted. |
//!
//! Bins ([`BIN_HW_32`] ..): `0..=3` hardware raster by triangle-count class
//! (`<=32`, `<=64`, `<=96`, `<=128` -> 96/192/288/384 vertices per cluster),
//! `4` = software micro-raster (no triangle edge of the cluster longer than
//! `sw_edge_px` on screen, with hysteresis).
//! **Alpha-masked clusters** (their section's material has `FLAG_ALPHA_TEST` or
//! `FLAG_DOUBLE_SIDED`: the opaque pipelines cull back faces, the masked ones keep
//! a two-sided material's, and cut a material's empty pixels as the classic fragment does; needs
//! `VgCullInputs::materials`, otherwise the cull is the opaque-only path with no
//! material loads) leave those bins: `5` = hardware masked (always 384 vertices per
//! cluster, one `draw_indirect` at word 20 of the phase's args block), `6` = software
//! masked (only with [`VgCullConfig::sw_masked`], i.e. the 64-bit atomic raster
//! kernel; dispatch args at word 24). Software-class masked clusters go to
//! `6`, or to `5` without `sw_masked`; tier locks and `ForceHwRaster` apply to the
//! unmasked class the same way. Two-sided materials skip the
//! normal-cone test (their back faces are visible). `TierLock` overrides apply per instance; `VgMode::ForceHwRaster` routes
//! everything to the hardware bins; `VgMode::Off` produces nothing.
//!
//! **Ranges** (`state[RANGES ..]`, byte offset [`RANGES_BYTE_OFFSET`]): per
//! phase `p`, per bin `b`: `{first_unified_index, count}` at word
//! `RANGES + p * CULL_RANGES_PER_PHASE + b * 2`. Phase 0 is `[0, count0)` of each bin, phase 1 is
//! the delta `[count0, count1)`; every consumer draws `first .. first+count`.
//!
//! **Indirect args** (`state[ARGS ..]`, byte offset [`ARGS_BYTE_OFFSET`], one
//! block per phase, stride [`ARGS_PHASE_BYTES`]):
//!
//! | block offset | contents |
//! |---|---|
//! | `b * 16`, `b < 4` | `DrawIndirect {vertex_count = 96 * (b + 1), instance_count, first_vertex = 0, first_instance = 0}`. The draw's base is not in its args: T6 binds the bin's range word `first` ([`range_offset`]) as a stride-0 instance-rate vertex attribute and pulls vertices for visible cluster `instance_index + first`. An indirect `first_instance` is not reliable: wgpu on DX12 drops it from `instance_index` unless indirect-call validation is on, and the hosts turn that off in release. |
//! | `64` | SW `DispatchIndirect {x = min(n, SW_GROUP_WIDTH), y = ceil(n / SW_GROUP_WIDTH), z = 1}`; workgroup `(x, y)` is cluster `first + y * SW_GROUP_WIDTH + x` (guard `< first + n`). |
//! | `80` | Masked hardware `DrawIndirect {vertex_count = 384, instance_count, 0, first_instance = 0}` (bin 5; its base from bin 5's range word, as above). |
//! | `96` | Masked software dispatch, same shape as SW (bin 6). |
//!
//! Because `state` is both a storage buffer here and the indirect source in
//! later passes, a consumer must not bind it as storage in the same dispatch
//! that reads it as the indirect buffer.
//!
//! # Traversal
//!
//! Each phase runs `cs_traverse` once, with [`VgCullConfig::max_groups`]
//! persistent workgroups (persistent-thread culling, with work stealing):
//!
//! * A workgroup works depth-first: waves of up to 64 jobs from its own deque in
//!   workgroup memory; children go back on the deque.
//! * Work moves between workgroups through the phase's job queue (an append-only
//!   array; a slot holds the complemented job, 0 = not written yet, and is
//!   zeroed when taken). A workgroup whose deque is empty takes a
//!   guided-self-scheduling share (backlog / workgroups, 1..64 jobs); one with
//!   more than a wave shares half the excess from its deque bottom (the coarsest
//!   jobs, the biggest subtrees) while the queue holds fewer than `SHARE_STOCK`
//!   jobs a workgroup.
//! * The queue's cursors only ever move by fetch-add. A compare-exchange lets
//!   one workgroup through a memory round trip, so it would bound the whole
//!   dispatch to one claim a round trip, however many workgroups starve. A claim
//!   is granted from a counting semaphore ([`state::Q_AVAIL`]) and only then
//!   takes its slots from the head, so it never takes a slot nobody reserved
//!   ([`reference::queue_model`] checks this over random interleavings).
//! * A group's clusters share their parent's sphere and error, so whether the
//!   parent is refined is asked once a group (`parent_refines`), before any of
//!   its clusters becomes a job.
//! * A run that seeds its instances writes no job an instance: the first slots
//!   of its early queue stand for the live instance rows themselves
//!   (`queue_seeds` in the shader) and take no room in it.
//! * `state::OUTSTANDING` counts queued untaken jobs plus workgroups holding
//!   work, raised before work appears and lowered after; every workgroup exits
//!   when it reads 0. A waiting workgroup only waits on running ones (a taken
//!   slot is written by the workgroup that reserved it, without waiting), so the
//!   dispatch may be larger than what fits on the GPU at once.
//! * Nothing is dropped at a capacity: a share that does not fit the queue stays
//!   in the deque, a deferral that does not fit the late queue is processed in
//!   the early phase, and a job is lost (`stats::JOB_OVERFLOW`, the queue grows)
//!   only when its deque *and* the queue are both full.
//!
//! # Required device limits
//!
//! The bind group has [`STORAGE_BUFFERS`] storage buffers (the material table,
//! the composed object and part rows, then the instance contexts, are the last
//! four) and two sampled textures, and every pipeline uses only it and a
//! uniform group; request `max_storage_buffers_per_shader_stage >=
//! STORAGE_BUFFERS` (native adapters report far more, WebGPU defaults do not
//! suffice; VG is off where unavailable).
//!
//! # Contracts with neighbouring crates (reconciled in T10a)
//!
//! * `GpuCluster::group_id` of a non-leaf cluster is the asset-local group-ref
//!   index of the group that *produced* it (the hierarchy leaf holding its finer
//!   children); `vg_group_refs[group_ref_base + group_id]` names the child page
//!   to request. Leaf clusters (`FLAG_LEAF`, `group_id == NODE_INVALID`) are
//!   never refined.
//! * A hierarchy leaf (`NODE_LEAF_BIT | i`) is a group ref whose clusters all
//!   share one `parent_error`/`parent_sphere`; a node's sphere contains the
//!   `parent_sphere` of every cluster below it and `max_parent_error[i]` is
//!   the max `parent_error` below (builder invariants; the monotonicity of the
//!   cut depends on them). Its box holds what those clusters draw, and is what
//!   the frustum and occlusion tests use: a hidden group is one job, not one
//!   for each of its clusters.
//! * Cone: `cutoff = cos(half-angle)` of the normal cone; a cluster is culled
//!   when `dot(c - cam, axis) >= sqrt(1 - cutoff^2) * |c - cam| + r`
//!   ([`helio_vg_format::cone_culled`]). `1.0` disables it.
//! * Streamer invariant (enforced by `helio-vg-stream`'s scheduler from the
//!   `.vgeo` page-dependency table): the resident page set is upward closed, a
//!   page is resident only if the pages holding the parents of its clusters
//!   are. Then every leaf-to-root path draws exactly one cluster.
//! * Instance BVH: `helio-pass-vg-bvh` (`vg_gcbvh_nodes/header/items`, binary
//!   tree, leaf items index `vg_instances` through the items table).

pub mod reference;

mod core;
mod pass;

pub use crate::core::{
    VgCullBuffers, VgCullConfig, VgCullCore, VgCullDemand, VgCullFrame, VgCullInputs, VgCullTree,
    QUEUE_DEMAND_CEILING,
};
pub use crate::pass::{
    VgCullDynamic, VgCullEarlyPass, VgCullFallbackSink, VgCullFrameData, VgCullLatePass, VgCullReportSink,
    VgCullSettingsSource,
};

use helio_vg_format::{GpuCluster, VgMode};

// ── Registry keys ──────────────────────────────────────────────────────────

// The frame's own run's keys ([`helio_vg_format::VgRun::DIRECT`], the one
// owner of every run's keys; a pass of another run reads its run's).

/// `VgCullInputs` published by the integration (T10) before the early pass.
pub const KEY_INPUTS: &str = helio_vg_format::VgRun::DIRECT.inputs;
/// Hi-Z texture view of the previous frame (helio-pass-hiz output).
pub const KEY_HIZ_EARLY: &str = helio_vg_format::VgRun::DIRECT.hiz_early;
/// Hi-Z texture view built from the phase-0 depth (a second Hi-Z build,
/// placed between the passes). Optional.
pub const KEY_HIZ_LATE: &str = helio_vg_format::VgRun::DIRECT.hiz_late;
/// [`VgCullFrameData`] after phase 0.
pub const KEY_CULL_EARLY: &str = helio_vg_format::VgRun::DIRECT.cull_early;
/// [`VgCullFrameData`] after phase 1 (final).
pub const KEY_CULL: &str = helio_vg_format::VgRun::DIRECT.cull;

// ── Bins ───────────────────────────────────────────────────────────────────

pub const BIN_HW_32: u32 = 0;
pub const BIN_HW_64: u32 = 1;
pub const BIN_HW_96: u32 = 2;
pub const BIN_HW_128: u32 = 3;
pub const BIN_SW: u32 = 4;
/// Hardware raster of clusters whose material is alpha tested (one bin: every
/// cluster is drawn with `HW_MASKED_VERTICES` vertices, a fragment shader
/// samples the alpha texture and discards).
pub const BIN_HW_MASKED: u32 = 5;
/// Software micro-raster of alpha-tested clusters (64-bit atomic kernel only; see
/// [`FLAG_SW_MASKED`]).
pub const BIN_SW_MASKED: u32 = 6;
/// Vertices drawn per cluster of the masked hardware bin (the 128-triangle class).
pub const HW_MASKED_VERTICES: u32 = 384;
pub const BIN_COUNT: u32 = helio_vg_format::CULL_BIN_COUNT;
/// Vertices drawn per cluster for hardware bin `b`: `96 * (b + 1)`.
pub const fn hw_bin_vertex_count(bin: u32) -> u32 {
    96 * (bin + 1)
}
/// Hardware bin of a triangle count.
pub const fn hw_bin_for_tris(tris: u32) -> u32 {
    if tris <= 32 {
        0
    } else if tris <= 64 {
        1
    } else if tris <= 96 {
        2
    } else {
        3
    }
}

/// Hard ceiling on a bin's capacity: unified visible indices stay inside the
/// 25-bit visible cluster index of the vis id.
pub const MAX_BIN_CAPACITY: u32 = 1 << 20;
const _: () = assert!(BIN_COUNT * MAX_BIN_CAPACITY < helio_vg_format::MAX_VISIBLE_CLUSTERS);
/// Workgroups per row of the software raster's indirect dispatches.
pub const SW_GROUP_WIDTH: u32 = helio_vg_format::SW_GROUP_WIDTH;
/// Side of the overdraw valve's screen tiles, in pixels.
pub const TILE_SIZE: u32 = 16;
/// Hysteresis of the cut: a group refined last frame stays refined down to
/// `tau / (1 + TAU_HYST)`. 25 % is wider than the frame-to-frame error jitter of
/// a still camera and of one pixel of camera motion, and costs at most that much
/// extra detail (never less than `tau` requires).
pub const TAU_HYST: f32 = 0.25;
/// Hysteresis of the software/hardware edge test: a software-class cluster stays
/// software up to this fraction above `sw_edge_px` (entry stays at `sw_edge_px`).
pub const EDGE_HYST: f32 = 0.15;
/// Overdraw valve: a tile coarsens above `limit * (1 + TILE_BAND)` triangles per
/// covered pixel, relaxes below `limit / (1 + TILE_BAND)`, holds in between.
pub const TILE_BAND: f32 = 0.25;
/// Per-frame multipliers of a tile's coarsening scale (up when over the limit,
/// down when under it) and its ceiling.
pub const TILE_STEP_UP: f32 = 1.2;
pub const TILE_STEP_DOWN: f32 = 0.95;
pub const TILE_SCALE_MAX: f32 = 32.0;
/// Words per tile in the cull's tile block, at [`tile_word`] offsets: estimated
/// triangles and estimated covered area (both times [`TILE_FIXED`]), the valve
/// scale and the valve's own state (park density, last step).
pub const TILE_WORDS: u32 = 5;
/// The valve's last step of a tile ([`tile_word::STEP`]): held (or parked),
/// coarsened, relaxed. A tile that falls under the band right after coarsening
/// crossed it in one step, which a continuous density cannot do
/// ([`TILE_STEP_UP`]): the cut has a cliff there, and the tile parks.
pub const TILE_STEP_HOLD: u32 = 0;
pub const TILE_STEP_COARSEN: u32 = 1;
pub const TILE_STEP_RELAX: u32 = 2;
/// Fixed-point scale of the tile estimate words.
pub const TILE_FIXED: f32 = 16.0;
/// Pixels in one tile, the ceiling of the covered-area divisor of the density.
pub const TILE_PIXELS: f32 = (TILE_SIZE * TILE_SIZE) as f32;

/// Word offsets within one tile of the tile block.
pub mod tile_word {
    /// Triangles the frame's emitted clusters put in the tile, times `TILE_FIXED`.
    pub const TRIANGLES: u32 = 0;
    /// Their projected disc area in the tile (pixels), times `TILE_FIXED`.
    pub const AREA: u32 = 1;
    /// The valve's coarsening scale (f32 bits, 0 reads as 1).
    pub const SCALE: u32 = 2;
    /// The density a parked tile holds at (f32 bits, 0 = not parked).
    pub const PARK: u32 = 3;
    /// The valve's last step (`TILE_STEP_*`).
    pub const STEP: u32 = 4;
}

/// The WGSL constants of the tile block.
fn tile_block_wgsl() -> String {
    format!(
        "const VGC_TILE_WORDS: u32 = {TILE_WORDS}u;\nconst VGC_TILE_FIXED: f32 = {TILE_FIXED:?};\n\
         const VGC_TW_TRIANGLES: u32 = {}u;\nconst VGC_TW_AREA: u32 = {}u;\n\
         const VGC_TW_SCALE: u32 = {}u;\nconst VGC_TW_PARK: u32 = {}u;\nconst VGC_TW_STEP: u32 = {}u;\n\
         const VGC_TILE_STEP_HOLD: u32 = {TILE_STEP_HOLD}u;\n\
         const VGC_TILE_STEP_COARSEN: u32 = {TILE_STEP_COARSEN}u;\n\
         const VGC_TILE_STEP_RELAX: u32 = {TILE_STEP_RELAX}u;\n",
        tile_word::TRIANGLES,
        tile_word::AREA,
        tile_word::SCALE,
        tile_word::PARK,
        tile_word::STEP,
    )
}

/// One tile of the tile block, decoded: what the valve saw and did in one frame.
///
/// Read at the end of a frame, `triangles`/`covered_px` are that frame's estimate
/// (made with `scale`), and `scale` is the scale the frame's cut used; the next
/// frame's `cs_tiles` steps the scale from [`Self::density`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TileValve {
    pub triangles: f32,
    pub covered_px: f32,
    /// The valve's coarsening scale, `1..=TILE_SCALE_MAX`.
    pub scale: f32,
    /// The density the tile is parked at (0 = not parked): it found a cliff in
    /// the cut and holds its scale until its content changes.
    pub park: f32,
    /// The valve's last step (`TILE_STEP_*`).
    pub step: u32,
}

impl TileValve {
    /// Decodes one tile's [`TILE_WORDS`] words.
    pub fn from_words(w: &[u32]) -> Self {
        Self {
            triangles: w[tile_word::TRIANGLES as usize] as f32 / TILE_FIXED,
            covered_px: w[tile_word::AREA as usize] as f32 / TILE_FIXED,
            scale: f32::from_bits(w[tile_word::SCALE as usize]).max(1.0),
            park: f32::from_bits(w[tile_word::PARK as usize]),
            step: w[tile_word::STEP as usize],
        }
    }

    /// Triangles per covered pixel, the quantity the valve holds under its limit
    /// (`cs_tiles`: the covered area is clamped to `1..=TILE_PIXELS`).
    pub fn density(&self) -> f32 {
        self.triangles / self.covered_px.clamp(1.0, TILE_PIXELS)
    }
}

/// The tile block of one frame: every tile's [`TileValve`], row-major over `tiles`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TileValveSample {
    /// The cull frame it was read at ([`crate::VgCullCore::frame_index`]):
    /// consecutive samples have consecutive frames.
    pub frame: u64,
    /// The tile grid `[tiles_x, tiles_y]`.
    pub tiles: [u32; 2],
    pub valve: Vec<TileValve>,
}

impl TileValveSample {
    /// Decodes a tile block (`tiles[0] * tiles[1] * TILE_WORDS` words).
    pub fn decode(frame: u64, tiles: [u32; 2], words: &[u32]) -> Self {
        Self {
            frame,
            tiles,
            valve: words
                .as_chunks::<{ TILE_WORDS as usize }>()
                .0
                .iter()
                .map(|w| TileValve::from_words(w))
                .collect(),
        }
    }
}
/// Error value at or above which a cluster/node is treated as infinitely
/// coarse (root parents).
pub const INF_ERROR: f32 = 1.0e30;
/// Storage buffers of the cull's bind group: what a device must allow a shader stage
/// (`max_storage_buffers_per_shader_stage`) for virtual geometry to run.
pub const STORAGE_BUFFERS: u32 = 22;
/// The default of [`VgCullConfig::min_instance_px`]: an instance that is not composed and whose
/// whole bound is narrower on screen than this, at its nearest point, draws nothing. What it
/// could add to the image is under one pixel.
pub const INSTANCE_MIN_PX: f32 = 1.0;
/// The longest a cluster's longest triangle edge may be on screen, in pixels, and still go to the
/// software raster, whatever asked for it (a tier lock, a large `sw_edge_px`): no triangle of it
/// has a wider pixel box, which bounds the software kernels' pixel loops. The raster's own cap on
/// a triangle's box is above this by more than an instance's shear can add (the edge is scaled by
/// the transform's longest axis, which a shear may exceed by a factor of `sqrt(3)`).
pub const SW_MAX_EDGE_PX: f32 = 128.0;
/// Most reads of unwritten queue slots a thread makes in one traversal; past them it reads a slot
/// once and gives the job up as lost (`queue_take`; counted in [`stats::JOB_OVERFLOW`] and
/// [`stats_ext::SPIN_CUT`]). The slot's producer writes it right after reserving it, so an ordinary
/// take reads it once or twice.
pub const SLOT_SPIN_MAX: u32 = 1 << 14;
/// Most waves a workgroup waits for work in one traversal, and most it works in one (`wave_plan`;
/// counted in [`stats_ext::SPIN_CUT`]). Only a group that holds nothing waits, so leaving then
/// loses parallelism, never work. A group works this long only when its jobs lead back to
/// themselves: a wave takes at least one job, so every group would have to run 32,768 of them.
pub const WAVE_MAX: u32 = 1 << 15;
/// What the union of two spheres' radius is multiplied by (`sphere_union` in the shader and in
/// [`reference`]): rounding slack, so an instance's bound never ends inside a sphere it holds.
pub const SPHERE_UNION_SLACK: f32 = 1.00001;
/// What that union's radius also grows by, over the larger distance of the two centres from the
/// origin: four times the rounding of a sum in `f32` (`2^-24` of it). A centre far from the origin
/// is rounded by more than a small radius' own slack.
pub const SPHERE_UNION_CENTRE_SLACK: f32 = 2.4e-7;
/// Error threshold used by `INST_FORCE_ROOT_ONLY` instances.
pub const ROOT_ONLY_TAU: f32 = 1.0e30;
/// Smallest `lod_error_scale` honoured.
pub const MIN_LOD_ERROR_SCALE: f32 = 1.0e-4;

/// Layout of the `state` buffer, in `u32` words.
pub mod state {
    /// Attempted per-bin counts (clamped by finalize).
    pub const BINS: u32 = 0;
    /// [`stats`](super::stats) counters.
    pub const STATS: u32 = 8;
    /// Job queue tails (next free slot): 0 = the early phase's queue, 1 = the
    /// deferred work the late phase starts from (and its queue).
    pub const Q_TAIL: u32 = 24;
    /// Jobs not yet queued plus workgroups holding work, during a phase's
    /// traversal (0 = the phase is done).
    pub const OUTSTANDING: u32 = 27;
    /// Job queue heads (next slot to take), per queue as [`Q_TAIL`].
    pub const Q_HEAD: u32 = 28;
    /// Jobs queued and not yet claimed, per queue as [`Q_TAIL`]: the counting semaphore a claim
    /// is granted from (an `i32`; below 0 for a moment while claims find it empty).
    pub const Q_AVAIL: u32 = 30;
    /// Clamped per-bin counts after phase 0.
    pub const PHASE0_COUNTS: u32 = 32;
    pub const RANGES: u32 = helio_vg_format::CULL_STATE_RANGES;
    pub const ARGS: u32 = RANGES + 2 * helio_vg_format::CULL_RANGES_PER_PHASE;
    /// Four words a bin.
    pub const ARGS_PHASE_WORDS: u32 = 4 * helio_vg_format::CULL_BIN_COUNT;
    /// The Clade frame report block ([`helio_vg_format::report`]), written only under
    /// [`super::FLAG_REPORT`]; zero otherwise.
    pub const REPORT: u32 = ARGS + 2 * ARGS_PHASE_WORDS;
    /// The second block of counters ([`stats_ext`](super::stats_ext)).
    pub const STATS_EXT: u32 = REPORT + helio_vg_format::report::word::COUNT;
    /// The counters, ranges, args and report above (what the stats read-back copies).
    pub const WORDS: u32 = STATS_EXT + super::stats_ext::COUNT;
    /// First word of the rest of the buffer, the cull's own atomic memory
    /// (cache-line aligned): this frame's visibility/hysteresis marks
    /// (`VgCullBuffers::history_words`), then the per-tile block
    /// ([`super::TILE_WORDS`] words per tile, `VgCullBuffers::tile_base`).
    pub const HISTORY: u32 = 256;
}
const _: () = assert!(state::WORDS <= state::HISTORY);
const _: () = assert!(state::Q_AVAIL + 2 <= state::PHASE0_COUNTS);
// The emission staging packs the bin into 3 bits (`emit_cluster`).
const _: () = assert!(BIN_COUNT <= 8);

pub const RANGES_BYTE_OFFSET: u64 = state::RANGES as u64 * 4;
pub const ARGS_BYTE_OFFSET: u64 = state::ARGS as u64 * 4;
pub const ARGS_PHASE_BYTES: u64 = state::ARGS_PHASE_WORDS as u64 * 4;
pub const RANGES_PHASE_BYTES: u64 = BIN_COUNT as u64 * 8;

/// Byte offset of hardware draw args for `phase` (0/1) and `bin` (0..4).
pub const fn hw_draw_args_offset(phase: u32, bin: u32) -> u64 {
    ARGS_BYTE_OFFSET + phase as u64 * ARGS_PHASE_BYTES + bin as u64 * 16
}
/// Byte offset of the SW dispatch args.
pub const fn sw_dispatch_args_offset(phase: u32) -> u64 {
    ARGS_BYTE_OFFSET + phase as u64 * ARGS_PHASE_BYTES + BIN_SW as u64 * 16
}
/// Byte offset of the masked hardware draw args (one `DrawIndirect`, vertex
/// count [`HW_MASKED_VERTICES`]) for `phase`.
pub const fn hw_masked_draw_args_offset(phase: u32) -> u64 {
    ARGS_BYTE_OFFSET + phase as u64 * ARGS_PHASE_BYTES + BIN_HW_MASKED as u64 * 16
}
/// Byte offset of the masked software dispatch args for `phase`.
pub const fn sw_masked_dispatch_args_offset(phase: u32) -> u64 {
    ARGS_BYTE_OFFSET + phase as u64 * ARGS_PHASE_BYTES + BIN_SW_MASKED as u64 * 16
}
/// Byte offset of `{first, count}` for `phase` and `bin`.
pub const fn range_offset(phase: u32, bin: u32) -> u64 {
    RANGES_BYTE_OFFSET + phase as u64 * RANGES_PHASE_BYTES + bin as u64 * 8
}

/// Indices into `state[STATS ..]` (diagnostics; also drive lazy growth).
pub mod stats {
    pub const JOBS: u32 = 0;
    pub const CLUSTERS_TESTED: u32 = 1;
    pub const EMITTED: u32 = 2;
    /// A job was dropped because the phase queue and the workgroup's deque
    /// were both full (geometry may be missing; the queue grows).
    pub const JOB_OVERFLOW: u32 = 3;
    /// A cluster was dropped because its bin was full.
    pub const VISIBLE_OVERFLOW: u32 = 4;
    pub const PAGE_REQUESTS: u32 = 5;
    pub const REQUEST_OVERFLOW: u32 = 6;
    pub const DEFERRED: u32 = 7;
    pub const CULLED_FRUSTUM: u32 = 8;
    pub const CULLED_OCCLUSION: u32 = 9;
    pub const CULLED_CONE: u32 = 10;
    pub const CULLED_SSE: u32 = 11;
    /// Jobs a workgroup shared through the phase queue (deque bottom when the
    /// queue ran low, or a full deque).
    pub const SPILLED: u32 = 12;
    /// Peak entries seen in a job queue (the deferred one counts deferrals that
    /// found it full, so it grows). Seeded instances are not entries: they take
    /// no slot (`queue_seeds` in the shader).
    pub const PEAK_QUEUE: u32 = 13;
    /// Triangles in successfully emitted clusters, across both phases.
    pub const TRIANGLES: u32 = 14;
    /// Instances whose roots were drawn directly (whole-asset early-out).
    pub const ROOT_SHORTCUT: u32 = 15;
    pub const COUNT: u32 = 16;
}

/// Indices into `state[STATS_EXT ..]`: the instance stage and the bounds on work (diagnostics).
pub mod stats_ext {
    /// Instances whose whole bound is outside the frustum (also in [`super::stats::CULLED_FRUSTUM`]).
    pub const INSTANCES_FRUSTUM: u32 = 0;
    /// Instances whose whole bound the phase's pyramid hides (also in
    /// [`super::stats::CULLED_OCCLUSION`]).
    pub const INSTANCES_OCCLUDED: u32 = 1;
    /// Instances narrower on screen than [`super::VgCullConfig::min_instance_px`].
    pub const INSTANCES_SMALL: u32 = 2;
    /// Instances that passed their tests: a context written, their hierarchy walked.
    pub const INSTANCES_WALKED: u32 = 3;
    /// Composed clusters inside the frustum not emitted because every part of them is thinned out
    /// this frame.
    pub const CLUSTERS_THINNED: u32 = 4;
    /// Clusters sent to the hardware raster because an edge of theirs may be longer than
    /// [`super::SW_MAX_EDGE_PX`] (a tier lock or the edge rule asked for the software one).
    pub const SW_TOO_LARGE: u32 = 5;
    /// Waits and workgroups the traversal cut ([`super::SLOT_SPIN_MAX`], [`super::WAVE_MAX`]): 0
    /// unless an invariant broke. Counted without [`super::FLAG_STATS`] too.
    pub const SPIN_CUT: u32 = 6;
    /// Times the traversal read a tile whose overdraw valve coarsens (a scale above 1). Only used to
    /// keep a narrower [`helio_vg_format::VgCullScope`] from drawing what the full one does not.
    pub const VALVE_ACTED: u32 = 7;
    pub const COUNT: u32 = 8;
}

/// A decoded stats sample (one to a few frames old: the async readback of
/// `state`), for overlays and the demo's title. `tier_clusters` is the
/// attempted cluster count per bin ([`BIN_HW_32`]..[`BIN_SW_MASKED`]) of both
/// phases.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VgCullStats {
    pub jobs: u32,
    pub clusters_tested: u32,
    pub emitted: u32,
    /// Triangles of the emitted clusters (the selected triangle count).
    pub triangles: u32,
    pub deferred: u32,
    pub culled_frustum: u32,
    pub culled_occlusion: u32,
    pub culled_cone: u32,
    pub culled_sse: u32,
    pub job_overflow: u32,
    pub visible_overflow: u32,
    pub root_shortcuts: u32,
    pub peak_queue: u32,
    pub tier_clusters: [u32; BIN_COUNT as usize],
    /// The instance stage ([`stats_ext`]): instances rejected whole by the frustum, by occlusion
    /// and for their size, and those walked.
    pub instances_frustum: u32,
    pub instances_occluded: u32,
    pub instances_small: u32,
    pub instances_walked: u32,
    /// Composed clusters dropped because every part of them is thinned out.
    pub clusters_thinned: u32,
    /// Clusters kept off the software tiers for their size.
    pub sw_too_large: u32,
    /// Waits the traversal gave up (0 in a healthy frame).
    pub spin_cut: u32,
}

impl VgCullStats {
    /// The Clade frame report in a state read-back ([`FLAG_REPORT`] must have been set for it to hold counts).
    pub fn report_from_state_words(words: &[u32]) -> Option<helio_vg_format::report::CladeFrameReport> {
        helio_vg_format::report::CladeFrameReport::from_words(words.get(state::REPORT as usize..)?)
    }

    pub fn from_state_words(words: &[u32]) -> Option<Self> {
        if words.len() < (state::STATS + stats::COUNT) as usize {
            return None;
        }
        let st = |i: u32| words[(state::STATS + i) as usize];
        // A read-back from before the second block existed has none: zero.
        let sx = |i: u32| words.get((state::STATS_EXT + i) as usize).copied().unwrap_or(0);
        let mut tier_clusters = [0; BIN_COUNT as usize];
        for (b, slot) in tier_clusters.iter_mut().enumerate() {
            *slot = words[state::BINS as usize + b];
        }
        Some(Self {
            jobs: st(stats::JOBS),
            clusters_tested: st(stats::CLUSTERS_TESTED),
            emitted: st(stats::EMITTED),
            triangles: st(stats::TRIANGLES),
            deferred: st(stats::DEFERRED),
            culled_frustum: st(stats::CULLED_FRUSTUM),
            culled_occlusion: st(stats::CULLED_OCCLUSION),
            culled_cone: st(stats::CULLED_CONE),
            culled_sse: st(stats::CULLED_SSE),
            job_overflow: st(stats::JOB_OVERFLOW),
            visible_overflow: st(stats::VISIBLE_OVERFLOW),
            peak_queue: st(stats::PEAK_QUEUE),
            root_shortcuts: st(stats::ROOT_SHORTCUT),
            tier_clusters,
            instances_frustum: sx(stats_ext::INSTANCES_FRUSTUM),
            instances_occluded: sx(stats_ext::INSTANCES_OCCLUDED),
            instances_small: sx(stats_ext::INSTANCES_SMALL),
            instances_walked: sx(stats_ext::INSTANCES_WALKED),
            clusters_thinned: sx(stats_ext::CLUSTERS_THINNED),
            sw_too_large: sx(stats_ext::SW_TOO_LARGE),
            spin_cut: sx(stats_ext::SPIN_CUT),
        })
    }

    /// The hardware and the software raster's clusters of the sample.
    pub fn tier_split(&self) -> (u32, u32) {
        let hw: u32 = self.tier_clusters[..BIN_SW as usize].iter().sum::<u32>()
            + self.tier_clusters[BIN_HW_MASKED as usize];
        (
            hw,
            self.tier_clusters[BIN_SW as usize] + self.tier_clusters[BIN_SW_MASKED as usize],
        )
    }

    /// One line for an on-screen overlay or window title.
    pub fn summary(&self) -> String {
        let (hw, sw) = self.tier_split();
        format!(
            "tris {} clusters {}/{} (HW {} SW {}) culled F{} O{} B{} E{} overflow {}",
            self.triangles,
            self.emitted,
            self.clusters_tested,
            hw,
            sw,
            self.culled_frustum,
            self.culled_occlusion,
            self.culled_cone,
            self.culled_sse,
            self.job_overflow + self.visible_overflow,
        )
    }
}

/// `VgMode` as the shader's `params.mode`.
pub const fn mode_bits(mode: VgMode) -> u32 {
    match mode {
        VgMode::Auto => 0,
        VgMode::ForceHwRaster => 1,
        VgMode::Off => 2,
    }
}

/// `params.flags` bits.
pub const FLAG_TWO_PHASE: u32 = 1;
pub const FLAG_STATS: u32 = 4;
/// The material table is bound: clusters are checked for an alpha-tested
/// material and routed to the masked bins (two-sided materials too, and they
/// skip the normal-cone test). Clear = the opaque-only path, no material loads at all.
pub const FLAG_MASKED: u32 = 8;
/// Masked clusters of the software class may use [`BIN_SW_MASKED`] (the raster
/// has the 64-bit atomic kernel); clear = they go to [`BIN_HW_MASKED`].
pub const FLAG_SW_MASKED: u32 = 16;
/// Set = the per-instance root early-out is OFF (A/B and equivalence tests).
pub const FLAG_NO_ROOT_SHORTCUT: u32 = 32;
/// The early Hi-Z is this frame's (the depth the drawers before the run left,
/// [`crate::VgCullConfig::current_hiz`]): one exact occlusion phase against it,
/// with this frame's view-projection; occluded work is dropped, none deferred.
pub const FLAG_CURRENT_HIZ: u32 = 64;
/// The run has an explicit list of instances selected by the host feature.
pub const FLAG_EXPLICIT_INSTANCES: u32 = 128;
/// The Clade frame report is requested ([`crate::VgCullConfig::report`]): the cull also counts a composed
/// instance's clusters and triangles by level, its instances and its lead parts into `state[REPORT ..]`
/// ([`helio_vg_format::report`]). Clear = none of it runs and the block stays zero.
pub const FLAG_REPORT: u32 = 256;

// ── Shader assembly ────────────────────────────────────────────────────────

const VG_CULL_WGSL: &str = include_str!("../shaders/vg_cull.wgsl");
const VG_CULL_BOUNDS_WGSL: &str = include_str!("../shaders/vg_cull_bounds.wgsl");

/// A shader file of this crate as the passes compile it: `rel`'s text on disk while shaders start
/// from disk (`HELIO_SHADER_FROM_DISK`), else `embedded`. The snippets of other crates that a
/// module is assembled with stay the built ones.
fn shader_file(rel: &str, embedded: &'static str) -> std::borrow::Cow<'static, str> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        helio_core::shader::hot::source_text(env!("CARGO_MANIFEST_DIR"), rel, embedded)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = rel;
        std::borrow::Cow::Borrowed(embedded)
    }
}

/// `VGC_*` constants generated from the Rust values so the two cannot drift.
pub fn wgsl_constants() -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let mut u = |name: &str, v: u32| {
        let _ = writeln!(s, "const {name}: u32 = {v}u;");
    };
    u("VGC_BIN_SW", BIN_SW);
    u("VGC_BIN_HW_MASKED", BIN_HW_MASKED);
    u("VGC_BIN_SW_MASKED", BIN_SW_MASKED);
    u("VGC_HW_MASKED_VERTS", HW_MASKED_VERTICES);
    u("VGC_BIN_COUNT", BIN_COUNT);
    u("VGC_ST_BINS", state::BINS);
    u("VGC_ST_STATS", state::STATS);
    u("VGC_ST_Q_TAIL", state::Q_TAIL);
    u("VGC_ST_Q_HEAD", state::Q_HEAD);
    u("VGC_ST_Q_AVAIL", state::Q_AVAIL);
    u("VGC_ST_OUTSTANDING", state::OUTSTANDING);
    u("VGC_ST_PHASE1", state::PHASE0_COUNTS);
    u("VGC_ST_RANGES", state::RANGES);
    u("VGC_ST_ARGS", state::ARGS);
    u("VGC_ARGS_PHASE_WORDS", state::ARGS_PHASE_WORDS);
    u("VGC_SW_GROUP_WIDTH", SW_GROUP_WIDTH);
    u("VGC_TILE", TILE_SIZE);
    u("VGC_MODE_FORCE_HW", mode_bits(VgMode::ForceHwRaster));
    u("VGC_MODE_OFF", mode_bits(VgMode::Off));
    u("VGC_FLAG_TWO_PHASE", FLAG_TWO_PHASE);
    u("VGC_FLAG_STATS", FLAG_STATS);
    u("VGC_FLAG_MASKED", FLAG_MASKED);
    u("VGC_FLAG_SW_MASKED", FLAG_SW_MASKED);
    u("VGC_FLAG_NO_ROOT_SHORTCUT", FLAG_NO_ROOT_SHORTCUT);
    u("VGC_FLAG_CURRENT_HIZ", FLAG_CURRENT_HIZ);
    u("VGC_FLAG_EXPLICIT_INSTANCES", FLAG_EXPLICIT_INSTANCES);
    u("VGC_FLAG_REPORT", FLAG_REPORT);
    u("VGC_ST_REPORT", state::REPORT);
    u("VGC_ST_STATX", state::STATS_EXT);
    u("VGC_SLOT_SPIN_MAX", SLOT_SPIN_MAX);
    u("VGC_WAVE_MAX", WAVE_MAX);
    for (name, v) in [
        ("INSTANCES_FRUSTUM", stats_ext::INSTANCES_FRUSTUM),
        ("INSTANCES_OCCLUDED", stats_ext::INSTANCES_OCCLUDED),
        ("INSTANCES_SMALL", stats_ext::INSTANCES_SMALL),
        ("INSTANCES_WALKED", stats_ext::INSTANCES_WALKED),
        ("CLUSTERS_THINNED", stats_ext::CLUSTERS_THINNED),
        ("SW_TOO_LARGE", stats_ext::SW_TOO_LARGE),
        ("SPIN_CUT", stats_ext::SPIN_CUT),
        ("VALVE_ACTED", stats_ext::VALVE_ACTED),
        ("COUNT", stats_ext::COUNT),
    ] {
        u(&format!("VGC_STATX_{name}"), v);
    }
    {
        use helio_vg_format::report::word as rw;
        for (name, v) in [
            ("LEVEL_CLUSTERS", rw::LEVEL_CLUSTERS),
            ("LEVEL_TRIANGLES", rw::LEVEL_TRIANGLES),
            ("INSTANCES_WALKED", rw::INSTANCES_WALKED),
            ("INSTANCES_NOT_READY", rw::INSTANCES_NOT_READY),
            ("INSTANCES_IMPOSTOR", rw::INSTANCES_IMPOSTOR),
            ("CLUSTERS_KEPT", rw::CLUSTERS_KEPT),
            ("CLUSTERS_THINNED", rw::CLUSTERS_THINNED),
            ("CLUSTERS_ENLARGED", rw::CLUSTERS_ENLARGED),
            ("CLUSTERS_ENLARGED_MORE", rw::CLUSTERS_ENLARGED_MORE),
        ] {
            u(&format!("VGC_RP_{name}"), v);
        }
    }
    u("VGC_CLUSTER_FLAG_LEAF", GpuCluster::FLAG_LEAF);
    for (name, v) in [
        ("JOBS", stats::JOBS),
        ("CLUSTERS_TESTED", stats::CLUSTERS_TESTED),
        ("EMITTED", stats::EMITTED),
        ("JOB_OVERFLOW", stats::JOB_OVERFLOW),
        ("VISIBLE_OVERFLOW", stats::VISIBLE_OVERFLOW),
        ("PAGE_REQUESTS", stats::PAGE_REQUESTS),
        ("REQUEST_OVERFLOW", stats::REQUEST_OVERFLOW),
        ("DEFERRED", stats::DEFERRED),
        ("CULLED_FRUSTUM", stats::CULLED_FRUSTUM),
        ("CULLED_OCCLUSION", stats::CULLED_OCCLUSION),
        ("CULLED_CONE", stats::CULLED_CONE),
        ("CULLED_SSE", stats::CULLED_SSE),
        ("SPILLED", stats::SPILLED),
        ("PEAK_QUEUE", stats::PEAK_QUEUE),
        ("TRIANGLES", stats::TRIANGLES),
        ("ROOT_SHORTCUT", stats::ROOT_SHORTCUT),
        ("COUNT", stats::COUNT),
    ] {
        u(&format!("VGC_STAT_{name}"), v);
    }
    s.push_str(&tile_block_wgsl());
    let _ = writeln!(
        s,
        "const VGC_RP_ENLARGED_MIN: f32 = {:?};
const VGC_RP_ENLARGED_MORE: f32 = {:?};",
        helio_vg_format::report::ENLARGED_MIN,
        helio_vg_format::report::ENLARGED_MORE
    );
    let _ = writeln!(s, "const VGC_SW_MAX_EDGE_PX: f32 = {:?};", SW_MAX_EDGE_PX);
    for (name, v) in [
        ("TAU_HOLD", 1.0 / (1.0 + TAU_HYST)),
        ("EDGE_HYST", EDGE_HYST),
        ("TILE_BAND", TILE_BAND),
        ("TILE_STEP_UP", TILE_STEP_UP),
        ("TILE_STEP_DOWN", TILE_STEP_DOWN),
        ("TILE_SCALE_MAX", TILE_SCALE_MAX),
        ("SPHERE_UNION_SLACK", SPHERE_UNION_SLACK),
        ("SPHERE_UNION_CENTRE_SLACK", SPHERE_UNION_CENTRE_SLACK),
    ] {
        let _ = writeln!(s, "const VGC_{name}: f32 = {v:?};");
    }
    s
}

/// The full WGSL module source (before `helio_core::shader` prelude
/// expansion, which the leading marker in `vg_cull.wgsl` requests).
pub fn shader_source() -> String {
    // The marker line must lead the module source for readability only; the
    // resolver looks for it anywhere.
    format!(
        "//!use helio_prelude
{}
{}
{}
{}
{}
{}
{}
{}
{}
{}
{}
{}
{}
{}",
        wgsl_constants(),
        // The material row's words and flags (the materials' snippet).
        helio_mats::MATERIAL_ROW_SNIPPET.source,
        // The scene join's object row (the meshes' snippet).
        helio_mesh_api::OBJECT_ROW_SNIPPET.source,
        helio_mesh_api::DRAW_ROWS_SNIPPET.source,
        // Which instances impostors take over.
        helio_mesh_api::REPRESENTATION_SNIPPET.source,
        helio_vg_format::WGSL,
        // Object rows of plain and composed instances (`INST_COMPOSED`).
        helio_vg_format::object_row_wgsl("vgc_object", "StaticObjectRow", "objects", "vg_composed_objects"),
        // Composed instances' parts and their thinning.
        helio_vg_format::composed::wgsl(),
        helio_vg_stream::bindings_wgsl(0, 4, true),
        helio_vg_stream::WGSL,
        helio_vg_stream::WGSL_FEEDBACK,
        helio_pass_vg_bvh::NODES_WGSL,
        bounds_wgsl(),
        shader_file("shaders/vg_cull.wgsl", VG_CULL_WGSL),
    )
}

/// [`bounds_wgsl`] for a shader of another pass (`//!use helio_vg_cull_bounds`, after
/// `//!use helio_vg_format`).
pub const BOUNDS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::shader::ShaderSnippet::new("//!use helio_vg_cull_bounds", VG_CULL_BOUNDS_WGSL);

/// The cull's bound tests alone (`vg_cull_bounds.wgsl`): they need the helio prelude and
/// `helio_vg_format::WGSL` before them and no binding.
pub fn bounds_wgsl() -> std::borrow::Cow<'static, str> {
    shader_file("shaders/vg_cull_bounds.wgsl", VG_CULL_BOUNDS_WGSL)
}

const VG_CULL_SEED_LIVE_WGSL: &str = include_str!("../shaders/vg_cull_seed_live.wgsl");

/// The WGSL of the module that counts the rows a run seeds itself with (`cs_seed_live`): its
/// constant, then `vg_cull_seed_live.wgsl`.
pub fn seed_live_source() -> String {
    format!(
        "const VGC_SEED_COUNT_WORD: u32 = {}u;\n{}",
        helio_vg_format::INSTANCE_COUNT_WORD,
        shader_file("shaders/vg_cull_seed_live.wgsl", VG_CULL_SEED_LIVE_WGSL),
    )
}

/// Every shader source of this crate, fully expanded, for validation tests (the cull first).
pub fn validation_sources() -> Vec<(&'static str, String)> {
    vec![
        (
            "vg_cull.wgsl",
            helio_core::shader::resolve(&shader_source()).into_owned(),
        ),
        ("vg_cull_seed_live.wgsl", seed_live_source()),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One valve step changes a tile's density by about `step^-p`, `p` between 1
    /// (curved surfaces: error ~ edge^2) and 2 (error ~ edge). The one-frame-old
    /// estimate cannot make the valve jump across its dead band (width
    /// `(1 + TILE_BAND)^2`) when each step changes density by less than that, in
    /// either direction.
    #[test]
    fn tile_valve_steps_cannot_cross_the_dead_band() {
        let band = (1.0 + TILE_BAND).powi(2);
        assert!(TILE_STEP_UP > 1.0 && TILE_STEP_DOWN < 1.0);
        for p in [1, 2] {
            assert!(
                TILE_STEP_UP.powi(p) < band,
                "coarsening step overshoots the band"
            );
            assert!(
                (1.0 / TILE_STEP_DOWN).powi(p) < band,
                "relaxing step overshoots the band"
            );
        }
        // Relaxing is slower than coarsening, so a cheap tile is not made
        // expensive again at once.
        assert!(1.0 / TILE_STEP_DOWN < TILE_STEP_UP);
        assert!(TILE_SCALE_MAX > 1.0);
    }

    /// The shader's bounds are the Rust constants (`SHADER_LOOP_AUDIT.md`: a bound the CPU side
    /// and a test share), and the shader's loops use them.
    #[test]
    fn the_shader_s_bounds_are_the_rust_constants() {
        let constants = wgsl_constants();
        for line in [
            format!("const VGC_SLOT_SPIN_MAX: u32 = {SLOT_SPIN_MAX}u;"),
            format!("const VGC_WAVE_MAX: u32 = {WAVE_MAX}u;"),
            format!("const VGC_SW_MAX_EDGE_PX: f32 = {SW_MAX_EDGE_PX:?};"),
        ] {
            assert!(constants.contains(&line), "missing: {line}");
        }
        assert!(VG_CULL_WGSL.contains("p_slot_spins >= VGC_SLOT_SPIN_MAX"));
        assert!(VG_CULL_WGSL.contains("*idle >= VGC_WAVE_MAX"));
        assert!(VG_CULL_WGSL.contains("*worked >= VGC_WAVE_MAX"));
        // Budgets of the whole dispatch: nothing starts them over.
        assert!(!VG_CULL_WGSL.contains("*idle = 0u"));
        assert!(!VG_CULL_WGSL.contains("*worked = 0u"));
        assert!(!VG_CULL_WGSL.contains("p_slot_spins = 0u"));
        assert!(VG_CULL_WGSL.contains("edge_px <= VGC_SW_MAX_EDGE_PX"));
        // No literal bound is left beside them.
        assert!(!VG_CULL_WGSL.contains("1048576u"));
        assert!(SLOT_SPIN_MAX > 0 && WAVE_MAX > 0);
    }

    /// The queue's cursors move by fetch-add alone (the crate docs, "Traversal"): the only
    /// compare-exchanges left are on workgroup memory, which no other workgroup contends for.
    #[test]
    fn no_workgroup_waits_for_another_s_compare_exchange() {
        let exchanges: Vec<&str> = VG_CULL_WGSL.lines().filter(|l| l.contains("atomicCompareExchange")).collect();
        assert!(!exchanges.is_empty());
        for line in exchanges {
            assert!(line.contains("(&wg_"), "a compare-exchange on shared memory: {line}");
        }
        assert!(wgsl_constants().contains(&format!("const VGC_ST_Q_AVAIL: u32 = {}u;", state::Q_AVAIL)));
    }

    /// The second counter block sits after the report and inside the words the read-back copies,
    /// below the marks.
    #[test]
    fn the_second_counter_block_is_inside_the_read_back() {
        assert_eq!(state::STATS_EXT, state::REPORT + helio_vg_format::report::word::COUNT);
        assert!(state::STATS_EXT + stats_ext::COUNT <= state::WORDS && state::WORDS <= state::HISTORY);
        assert!(stats_ext::SPIN_CUT < stats_ext::COUNT);
        let mut words = vec![0u32; state::WORDS as usize];
        words[(state::STATS_EXT + stats_ext::INSTANCES_SMALL) as usize] = 7;
        words[(state::STATS_EXT + stats_ext::CLUSTERS_THINNED) as usize] = 9;
        let s = VgCullStats::from_state_words(&words).expect("a full read-back");
        assert_eq!((s.instances_small, s.clusters_thinned, s.spin_cut), (7, 9, 0));
        // A shorter (older) read-back decodes with the block at zero.
        let old = VgCullStats::from_state_words(&words[..state::STATS_EXT as usize]).expect("the first block");
        assert_eq!(old.instances_small, 0);
    }
}
