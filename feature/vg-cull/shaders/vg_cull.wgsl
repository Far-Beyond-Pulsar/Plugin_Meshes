//!use helio_prelude
// Virtual geometry cull: instance BVH -> per-asset cluster-group hierarchy ->
// cluster cut, with two-phase Hi-Z occlusion and tier binning.
//
// Composed in Rust (see `shader_source()`): helio prelude, generated `VGC_*`
// constants, vg_format.wgsl, helio-vg-stream bindings + helpers (binding 4..11),
// helio-pass-vg-bvh `NODES_WGSL`, then this
// vg_cull_bounds.wgsl and this file. Entry points: cs_tiles, cs_seed, cs_phase_init,
// cs_traverse, cs_finalize. (`vg_cull_seed_live.wgsl` is a module of its own:
// it sizes the seeding dispatch from the instances' producer's count.)
//
// Job = vec2<u32>(x, y), tag = y >> 30 (neither word is ever 0xffffffff: a
// queue slot stores the complement, and 0 marks it empty):
//   0  GCBVH node          x = 0,          y = node index
//   1  asset hierarchy item x = instance,   y = TAG | (parent_node << 2 | slot)
//   2  cluster item         x = instance,   y = TAG | cluster_slot (pool_slot << 11 | local)
//   3  instance             x = instance,   y = TAG
// Every job tests only its own bound. An instance job (3) resolves the instance
// once (`ctx_resolve`: one object row read), tests its whole bound (frustum,
// size, occlusion) and writes its `VgInstanceContext` row; the jobs below it (1,
// 2) and the raster read that row and never the object row's transform again.
// The cut is per cluster group: a group is
// refined when its projected error exceeds tau (a stable setting; no screen-wide
// multiplier), with hysteresis (`group_refines`). The only thing that raises
// the threshold is the per-tile overdraw valve (`tile_scale`), which acts on a
// tile that exceeds `tile_limit` triangles per covered pixel and nowhere else.
// The cut stays coverage complete: a coarser parent replaces geometry, never drops it.

struct CullParams {
    screen_width: u32,
    screen_height: u32,
    mode: u32,
    tau_px: f32,
    sw_edge_px: f32,
    instance_count: u32,
    bin_capacity: u32,
    queue_capacity: u32,
    history_bits_mask: u32,
    // Word offset in `state` of this frame's visibility/hysteresis marks (the
    // set being written; last frame's is `hist_ro[0 ..]`).
    hist_base: u32,
    // Word offset in `hist_ro` of the copy of the tile block.
    ro_tile_base: u32,
    flags: u32,
    max_groups: u32,
    // Overdraw valve: triangles per covered pixel one tile may hold before its
    // clusters are coarsened (0 = valve off).
    tile_limit: f32,
    // Prefetch band: child pages are requested/touched while the projected
    // error exceeds tau / prefetch_k (>= 1).
    prefetch_k: f32,
    // Tile grid of the screen (16x16 px tiles) and the word offset of its
    // per-tile block in `state` (3 words per tile: triangles, area, scale).
    tiles_x: u32,
    tiles_y: u32,
    tile_base: u32,
    // `ImpostorSwitch::pixels` of the view; 0 where no impostor drawer
    // follows.
    impostor_switch: f32,
    // How far tau is raised so the cut fits the visible-cluster bins (>= 1).
    budget_scale: f32,
    // An instance that is not composed and whose whole bound is narrower on
    // screen than this many pixels draws nothing (0 = every instance draws).
    min_instance_px: f32,
    // The least the stored errors of a crowded mesh count (`ctx_resolve`):
    // 1 as they are, less draws it coarser.
    crowded_error: f32,
    // A finer page is asked for only by a cluster in the view widened by this
    // share of its size on every side; below 0: by every cluster of the cut.
    ask_margin: f32,
    // `sw_edge_px` of cut-out and two-sided surfaces: their software kernel
    // reads the material for every pixel.
    sw_edge_masked_px: f32,
    // Hysteresis of the cut: a group refined last frame holds down to
    // `tau * tau_hold` (1: none).
    tau_hold: f32,
    // Width of the level cross-fade as a share of tau (0: none, a level change is a step).
    // The visible buffer then holds each entry's fade word after its bins (`emit_store`).
    level_fade: f32,
    pad_b: u32,
    pad_c: u32,
}

struct PhaseParams {
    phase: u32,
    hiz_valid: u32,
    // `hiz_aux_tex` holds a pyramid this phase may test against.
    aux_valid: u32,
    pad1: u32,
}

// `VgCullCore`'s seed block: the instance rows the traversal starts from beside
// the instance tree's root (`cs_seed`), `live` of them from row `first`. The
// rows before `first` are the tree's. `live` is their producer's count clamped
// to the buffer, or the buffer's rows when it counts none.
struct VgSeed {
    live: u32,
    first: u32,
    _p1: u32,
    _p2: u32,
}

// `StaticObjectRow` (prepended, `helio_mesh_api::OBJECT_ROW_SNIPPET`): only
// `transform` is read.

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> params: CullParams;
@group(0) @binding(2) var<storage, read> vg_instances: array<VgInstance>;
@group(0) @binding(3) var<storage, read> objects: array<StaticObjectRow>;
// Bindings 4..=11 (page pool, residency, nodes, group refs, asset headers,
// bases, quant, feedback) are declared by `helio_vg_stream::bindings_wgsl(0, 4, true)`.
@group(0) @binding(12) var<storage, read> vg_gcbvh_nodes: array<VgBvhNode>;
@group(0) @binding(13) var<storage, read> vg_gcbvh_header: VgBvhHeader;
@group(0) @binding(14) var<storage, read> vg_gcbvh_items: array<u32>;
@group(0) @binding(16) var hiz_tex: texture_2d<f32>;
// Counters, args and ranges, then this frame's visibility/hysteresis marks
// (`hist_base`) and the per-tile block (`tile_base`): every word the cull
// writes with atomics.
@group(0) @binding(18) var<storage, read_write> state: array<atomic<u32>>;
// Two job queues of `queue_capacity` slots (2 words each): 0 is the early
// phase's, 1 takes the early phase's deferred work and is the late phase's.
// A slot holds the complemented job; 0 = not written yet (`queue_put`,
// `queue_take`). Every slot a phase reserves is written and taken (and zeroed)
// before the phase ends, so the buffer is all zero between phases.
@group(0) @binding(19) var<storage, read_write> queues: array<atomic<u32>>;
@group(0) @binding(20) var<storage, read_write> visible: array<vec2<u32>>;
// What the traversal only reads, snapshotted from `state` before it starts
// (`VgCullCore::record_phase`): last frame's marks at 0, the tile block (with
// this frame's valve scales) at `ro_tile_base`. Plain loads, so they are served
// from the L1 instead of an L2 atomic per job.
@group(0) @binding(21) var<storage, read> hist_ro: array<u32>;
// GpuMaterial rows (24 words each); read only when VGC_FLAG_MASKED is set.
@group(0) @binding(22) var<storage, read> vgc_materials: array<u32>;
// `vg_published_objects`: the object rows of the instances an owner published
// (`VG_INST_PUBLISHED`), read only through `vgc_object`.
@group(0) @binding(23) var<storage, read> vg_published_objects: array<StaticObjectRow>;
// `vg_composed_parts`: the part rows and this frame's thinning of composed
// instances (`helio_vg_format::composed`), read only for them.
@group(0) @binding(24) var<storage, read> vg_composed_parts: VgComposedTable;
// The run's instance contexts (`helio_vg_format::VgRun::instance_context`): row
// `i` is written by instance `i`'s job, once, before any job below it exists,
// and read by those jobs (`ctx_load`) and by the raster.
@group(0) @binding(25) var<storage, read_write> vg_contexts: array<VgInstanceContext>;
@group(0) @binding(26) var<uniform> vg_seed: VgSeed;
// A second pyramid, for a run that culls two-pass over this frame's depth
// (`VGC_FLAG_CURRENT_HIZ` with `VGC_FLAG_TWO_PHASE`): last frame's, in its early
// phase (`occlusion_policy`). A 1x1 stand-in otherwise (`aux_valid` 0).
@group(0) @binding(27) var hiz_aux_tex: texture_2d<f32>;
// Binding 28 (`vg_poses`, the poses of skinned instances) is declared by the
// text of `helio_vg_format::skin`.

@group(1) @binding(0) var<uniform> rp: PhaseParams;

// `VgCullScope::Plant`, a constant of the traversal pipeline so the full one compiles to what it was:
// a composed piece is tested as its whole plant (`job_instance`) and nothing below it is tested
// against the frustum, its cone or depth. The cut (the error tests) and the thinning stay.
override VGC_PLANT_ONLY: bool = false;

// Whether a frame may have an instance shown in a pose. A constant of the traversal pipeline, because
// what a pose asks of a cluster (its joints' matrices, the box around where they take it) holds
// registers of every invocation, of a scene without a character too.
override VGC_POSES: bool = true;

const WG: u32 = 64u;
const STACK_CAP: u32 = 1024u;
const STACK_MASK: u32 = 1023u;
const NO_JOB: vec2<u32> = vec2<u32>(0xffffffffu, 0xffffffffu);
// Bound on the traversal's waves (`VGC_WAVE_MAX`, generated from the Rust
// constant), so a broken invariant shows up as a counted cut
// (`VGC_STATX_SPIN_CUT`) instead of a device loss (never reached when the
// invariants hold): a taken slot is written by a running workgroup right after
// it reserved it, and an idle group only waits while some running group holds
// work. It is a budget for the whole dispatch, not for one wait: what a driver's
// watchdog sees is their sum. Every wait is a whole wave with its barriers,
// never a loop on a memory read: such a loop can keep the threads it waits for
// from running at all.
const INF_ERR: f32 = 1.0e30;
const HUGE_PX: f32 = 3.0e38;
const ROOT_ONLY_TAU: f32 = 1.0e30;

// The workgroup's local deque of jobs (logical indices, `& STACK_MASK`):
// pushed and popped at `wg_top`, shared from the bottom (`wg_bot`, the oldest
// and coarsest jobs, the biggest subtrees). `wg_bot` only moves between
// barriers, by thread 0.
var<workgroup> wg_stack: array<vec2<u32>, 1024>;
var<workgroup> wg_top: atomic<u32>;
var<workgroup> wg_bot: u32;
// Threads whose taken slot was not written yet at the last wave (`queue_take`).
var<workgroup> wg_unwritten: atomic<u32>;
const NO_SLOT: u32 = 0xffffffffu;

// One wave's plan, decided by thread 0 (`wave_plan`) and read by every thread.
//   mode 0: exit; 1: pop `n` jobs from the deque at `base`; 2: take `n` jobs
//   from the phase queue at slot `base`; 3: nothing to do yet (wait).
//   `share_n` jobs of the deque bottom (from `share_src`) go to queue slots
//   `share_dst ..` in the same wave.
struct Wave {
    mode: u32,
    n: u32,
    base: u32,
    share_n: u32,
    share_src: u32,
    share_dst: u32,
}
var<workgroup> wg_wave: Wave;
var<workgroup> wg_planes: array<vec4<f32>, 5>;
// The same planes with the sides moved out by `params.ask_margin`.
var<workgroup> wg_ask_planes: array<vec4<f32>, 5>;

// Emission staging (`emit_cluster`): the clusters a wave emits are collected
// here and their bin slots reserved with one global atomic per bin per wave
// (`emit_reserve` / `emit_commit` in `cs_traverse`), instead of one per
// cluster. Entry: {instance, cluster slot, bin | rank << 3, triangles} and the
// rectangle on screen (for the tile estimate). An emission past `EMIT_CAP` in one wave
// reserves its slot directly.
const EMIT_CAP: u32 = 128u;
var<workgroup> wg_emit: array<vec4<u32>, 128>;
var<workgroup> wg_emit_rect: array<vec4<f32>, 128>;
var<workgroup> wg_emit_fade: array<u32, 128>;
var<workgroup> wg_emit_n: atomic<u32>;
var<workgroup> wg_bin_n: array<atomic<u32>, VGC_BIN_COUNT>;
var<workgroup> wg_bin_base: array<u32, VGC_BIN_COUNT>;

// Tile-estimate aggregation (`tile_add`): a small open-addressed table of
// tiles touched this wave, summed in workgroup memory and added to `state`
// once per tile per wave (`tile_flush`). Integer sums of the same rounded
// contributions, so the estimate is bit-identical to per-cluster atomics.
const TILE_SLOTS: u32 = 64u;
const TILE_PROBES: u32 = 4u;
const TILE_EMPTY: u32 = 0xffffffffu;
var<workgroup> wg_tile_key: array<atomic<u32>, 64>;
var<workgroup> wg_tile_tris: array<atomic<u32>, 64>;
var<workgroup> wg_tile_area: array<atomic<u32>, 64>;

// ── Small helpers ──────────────────────────────────────────────────────────

// Counters are kept per thread and added to `state` once, when the thread
// leaves the traversal (`stats_flush`): a shared atomic per job put every
// thread of the dispatch on the same few cache lines.
var<private> p_stats: array<u32, VGC_STAT_COUNT>;

fn stat_add(i: u32) {
    if (params.flags & VGC_FLAG_STATS) != 0u {
        p_stats[i] += 1u;
    }
}

// The second block of counters (`stats_ext`), kept the same way.
var<private> p_statx: array<u32, VGC_STATX_COUNT>;

// A wait or a workgroup that was cut. Counted whether or not the statistics
// are on: the CPU empties the queues after one.
fn spin_cut() {
    p_statx[VGC_STATX_SPIN_CUT] += 1u;
}

fn statx_add(i: u32) {
    if (params.flags & VGC_FLAG_STATS) != 0u {
        p_statx[i] += 1u;
    }
}

fn stats_flush() {
    for (var i = 0u; i < VGC_STAT_COUNT; i++) {
        let n = p_stats[i];
        if n != 0u { atomicAdd(&state[VGC_ST_STATS + i], n); }
    }
    for (var i = 0u; i < VGC_STATX_COUNT; i++) {
        let n = p_statx[i];
        if n != 0u { atomicAdd(&state[VGC_ST_STATX + i], n); }
    }
}

fn vg_hash(a: u32, b: u32) -> u32 {
    var h = (a * 0x9e3779b1u) ^ ((b + 0x7f4a7c15u) * 0x85ebca6bu);
    h ^= h >> 15u;
    h *= 0x2c1b3c6du;
    h ^= h >> 12u;
    h *= 0x297a2d39u;
    h ^= h >> 15u;
    return h;
}

// The key of a job in the visibility marks: of an instance tree node
// (`job.x` 0), or of a job of the instance whose identity is `who`
// (`InstCtx::key`).
fn job_key(who: u32, job: vec2<u32>) -> u32 { return vg_hash(who, job.y); }

// The key of cluster `c`'s job `job` in the visibility marks. Which clusters of
// an asset cooked from parts are drawn changes with the thinning's rotation
// every frame: those of one bundle share one mark, by the bundle's sphere, so a
// cluster whose parts come up this frame is tried early because the bundle was
// visible (its own box is what the pyramid is asked about).
fn cluster_key(who: u32, job: vec2<u32>, c: VgCluster) -> u32 {
    if (c.flags & VG_CLUSTER_FLAG_PARTS) == 0u { return job_key(who, job); }
    var h = vg_hash(who, bitcast<u32>(c.sphere.w));
    h = vg_hash(h, bitcast<u32>(c.sphere.x));
    h = vg_hash(h, bitcast<u32>(c.sphere.y));
    return vg_hash(h, bitcast<u32>(c.sphere.z));
}

fn history_mark(key: u32) {
    if (params.flags & VGC_FLAG_TWO_PHASE) == 0u { return; }
    hyst_mark(key);
}

// Hysteresis memory: the same hash set, salted per decision kind and not gated
// by the two-phase flag. A bit says "this decision was taken last frame"; both
// the test and the mark are idempotent, so every job that reaches the same
// decision (the two sides of one group) agrees.
const SALT_REFINE: u32 = 0x1b873593u;
const SALT_SW: u32 = 0x51ed270bu;

// Last frame's marks: the read-only snapshot, never written during the frame.
fn hyst_test(key: u32) -> bool {
    if (params.flags & VGC_FLAG_NO_HISTORY) != 0u { return false; }
    let bit = key & params.history_bits_mask;
    let w = hist_ro[bit >> 5u];
    return ((w >> (bit & 31u)) & 1u) != 0u;
}

fn hyst_mark(key: u32) {
    if (params.flags & VGC_FLAG_NO_HISTORY) != 0u { return; }
    let bit = key & params.history_bits_mask;
    let word = params.hist_base + (bit >> 5u);
    let mask = 1u << (bit & 31u);
    // These marks only accumulate during traversal and are cleared before the
    // next frame. Repeated group decisions need no further atomic writes.
    if (atomicLoad(&state[word]) & mask) == 0u {
        atomicOr(&state[word], mask);
    }
}

fn vp_row(r: u32) -> vec4<f32> {
    let m = cameras[0].view_proj;
    return vec4<f32>(m[0][r], m[1][r], m[2][r], m[3][r]);
}

// Normalised frustum planes, inside when dot(n, p) + d >= 0. No far plane
// (infinite reversed-Z projection); mirrors helio_core::depth::frustum_planes.
// `reach`: how far out the sides are, 1 for the view's own.
fn frustum_plane(i: u32, reach: f32) -> vec4<f32> {
    let r3 = vp_row(3u) * select(1.0, reach, i < 4u);
    var p: vec4<f32>;
    switch i {
        case 0u: { p = r3 + vp_row(0u); }
        case 1u: { p = r3 - vp_row(0u); }
        case 2u: { p = r3 + vp_row(1u); }
        case 3u: { p = r3 - vp_row(1u); }
        default: { p = r3 - vp_row(2u); }
    }
    return p / length(p.xyz);
}

// The view's clip plane (`helio_core::view`: a reflection's water, a portal's
// destination), normalised, and whether the view has one.
fn view_clip() -> vec4<f32> {
    let p = cameras[0].clip_plane;
    return p / max(length(p.xyz), 1e-20);
}
fn view_clips() -> bool {
    return (cameras[0].view_info.y & HELIO_VIEW_CLIPPED) != 0u;
}

fn bound_in_frustum(b: VgBound) -> bool {
    for (var i = 0u; i < 5u; i++) {
        if bound_outside(b, wg_planes[i]) { return false; }
    }
    return !(view_clips() && bound_outside(b, view_clip()));
}

fn view_depth_of(c: vec3<f32>) -> f32 {
    return -(cameras[0].view * vec4<f32>(c, 1.0)).z;
}

// Projected size in pixels of an object-space error `err` (already scaled by
// instance scale) at a bounding sphere. Uses the sphere's nearest view depth,
// clamped to the near plane, so a containing sphere never projects smaller
// than a contained one (monotone => the cut is hole-free). Mirrors
// `reference::project_error`.
fn proj_err(err: f32, c: vec3<f32>, r: f32) -> f32 {
    if err >= INF_ERR { return HUGE_PX; }
    let d = max(view_depth_of(c) - r, cameras[0].position_near.w);
    return err * cameras[0].proj[1][1] * 0.5 * f32(params.screen_height) / d;
}

// An instance as the jobs below it use it: its `VgInstanceContext` row
// unpacked (`ctx_unpack`), with its identity.
struct InstCtx {
    m: mat4x4<f32>,
    scale: f32,
    err_scale: f32,
    tau: f32,
    flags: u32,
    asset: u32,
    // The instance's first object row (its sections' rows follow).
    object_row: u32,
    // Where a composed instance's part rows and ranks start; a skinned one's pose
    // row in the first word (`vg_context_pose_row`). Unused otherwise.
    cref: VgComposedRef,
    // What names the instance in the hysteresis and visibility marks
    // (`inst_identity`).
    key: u32,
}

// Axis lengths of the model matrix may differ by this fraction and still count
// as a uniform (angle-preserving) scale.
const UNIFORM_SCALE_TOLERANCE: f32 = 1.0e-3;
// The cosine of the angle between two axes may differ from zero by this much
// and still count as perpendicular (not sheared).
const PERPENDICULAR_TOLERANCE: f32 = 1.0e-3;

/// Cone (backface) culling in asset space is valid only while the instance
/// transform preserves angles and orientation: finite non-zero uniform scale,
/// no shear and no mirroring. Decided here, from this frame's transform, so an
/// object that moves changes nothing the instance derivation writes.
fn cone_cull_allowed(m: mat4x4<f32>) -> bool {
    let c0 = m[0].xyz;
    let c1 = m[1].xyz;
    let c2 = m[2].xyz;
    let l0 = length(c0);
    let l1 = length(c1);
    let l2 = length(c2);
    let low = min(l0, min(l1, l2));
    let high = max(l0, max(l1, l2));
    if !(low > 0.0) || !(high <= 3.4028234e38) {
        return false;
    }
    if high - low > UNIFORM_SCALE_TOLERANCE * high {
        return false;
    }
    // Unit axes, so the tests below do not depend on the size of the scale.
    let n0 = c0 / l0;
    let n1 = c1 / l1;
    let n2 = c2 / l2;
    let skew = max(abs(dot(n0, n1)), max(abs(dot(n1, n2)), abs(dot(n2, n0))));
    if skew > PERPENDICULAR_TOLERANCE {
        return false;
    }
    return dot(cross(n0, n1), n2) > 0.0;
}

// What names instance `id` from one frame to the next. The instance tree's
// rows keep their places (the row is the name). The seeded ones
// (`vg_seed.first` on) are a query's result, written in
// another order every frame, so there the name is where the instance stands and
// what it draws: its translation, one rotation term and its asset. Two
// instances of one asset at one place share a name and so a decision, which
// they would reach alike anyway.
fn inst_identity(id: u32, m: mat4x4<f32>, asset: u32) -> u32 {
    if id < vg_seed.first { return id; }
    var h = vg_hash(bitcast<u32>(m[3].x), bitcast<u32>(m[3].y));
    h = vg_hash(h, bitcast<u32>(m[3].z));
    h = vg_hash(h, bitcast<u32>(m[0].x));
    return vg_hash(h, asset);
}

// The name of a swaying instance (`VG_INST_SWAYS`) of the seeded ones: its matrix and
// translation change every frame, so from what a horizontal lean leaves alone: the upright bounding
// sphere of its row (the plant), the y component of its matrix (where in the plant it stands), its
// composed words and its asset.
fn sway_identity(ic: InstCtx) -> u32 {
    let b = vgc_object(ctx_instance(ic), 0u).bounds;
    var h = vg_hash(bitcast<u32>(b[0]), bitcast<u32>(b[1]));
    h = vg_hash(h, bitcast<u32>(b[2]));
    h = vg_hash(h, bitcast<u32>(ic.m[0].y));
    h = vg_hash(h, bitcast<u32>(ic.m[1].y));
    h = vg_hash(h, bitcast<u32>(ic.m[2].y));
    h = vg_hash(h, bitcast<u32>(ic.m[3].y));
    h = vg_hash(h, ic.cref.parts);
    h = vg_hash(h, ic.cref.rank);
    return vg_hash(h, ic.asset);
}

fn ctx_unpack(id: u32, c: VgInstanceContext) -> InstCtx {
    var ic: InstCtx;
    ic.m = vg_context_matrix(c);
    ic.scale = c.scale;
    ic.err_scale = c.err_scale;
    ic.tau = c.tau;
    ic.flags = c.flags;
    ic.asset = c.asset_slot;
    ic.object_row = c.object_row;
    ic.cref = VgComposedRef(c.parts_base, c.rank_base);
    ic.key = inst_identity(id, ic.m, c.asset_slot);
    if (c.flags & VG_INST_SWAYS) != 0u && id >= vg_seed.first {
        ic.key = sway_identity(ic);
    }
    return ic;
}

fn inst_skinned(flags: u32) -> bool { return VGC_POSES && (flags & VG_INST_SKINNED) != 0u; }

// The sphere that holds a skinned instance posed: its object row's bounds. Read
// where it is asked for, and the pose too: held in `InstCtx` they would take
// registers of every invocation, of scenes without a character too.
fn posed_sphere(ic: InstCtx) -> vec4<f32> {
    let b = vgc_object(ctx_instance(ic), 0u).bounds;
    return vec4<f32>(b[0], b[1], b[2], b[3]);
}

// Where an error of the instance's asset stored for sphere `s` is projected: `s`
// placed by the instance. A pose takes what is in it elsewhere, so every error of
// a skinned instance is projected at the sphere that holds it posed: one distance
// for all of them, so the cut stays closed (`proj_err` grows with the error alone).
fn error_sphere(ic: InstCtx, s: vec4<f32>) -> vec4<f32> {
    if inst_skinned(ic.flags) { return posed_sphere(ic); }
    return vec4<f32>((ic.m * vec4<f32>(s.xyz, 1.0)).xyz, s.w * ic.scale);
}

// The context of instance `id` as its instance job wrote it this frame. A row
// no job wrote has no `VG_INST_ENABLED` (`vg_context_written`): its jobs do
// nothing.
fn ctx_load(id: u32) -> InstCtx {
    return ctx_unpack(id, vg_contexts[id]);
}

// The instance as the object accessor takes it (its rows by section).
fn ctx_instance(ic: InstCtx) -> VgInstance {
    return VgInstance(ic.asset, ic.flags, ic.err_scale, ic.object_row);
}

// Resolves instance `inst` from its first object row: the one place the cull
// reads an instance's transform. The instance job writes the result to
// `vg_contexts`.
fn ctx_resolve(inst: VgInstance, row: StaticObjectRow) -> VgInstanceContext {
    let t = row.transform;
    let m = mat4x4<f32>(
        vec4<f32>(t[0][0], t[0][1], t[0][2], t[0][3]),
        vec4<f32>(t[1][0], t[1][1], t[1][2], t[1][3]),
        vec4<f32>(t[2][0], t[2][1], t[2][2], t[2][3]),
        vec4<f32>(t[3][0], t[3][1], t[3][2], t[3][3]),
    );
    var c = vg_context_of(inst, m, row.first_index, row.index_count, row.mesh_slot);
    if !cone_cull_allowed(m) {
        c.flags = c.flags & ~VG_INST_CONE_CULL;
    }
    // A mesh that would be drawn with more triangles than it has pixels is drawn
    // with a larger error, down to about one a pixel. One factor for the whole
    // instance, in its context: the refine decisions on both sides of a group,
    // the pages asked for and the nodes skipped all read it, so the cut stays
    // closed. (A composed plant has its own error, below.)
    if (inst.flags & VG_INST_COMPOSED) == 0u {
        c.err_scale *= clamp(1.0 / max(vg_asset_crowding(vg_asset_headers[inst.asset_slot]), 1.0), params.crowded_error, 1.0);
    }
    // A composed plant's levels are chosen under the plant's own pixel error
    // (the `clade` group's `pixel_error`, measured against the full plant),
    // not the mesh threshold: leaves at a mesh's error merge into denser
    // clumps than the plant has.
    var tau = params.tau_px;
    let plant_error = vg_composed_parts.header.tuning.pixel_error;
    if (inst.flags & VG_INST_COMPOSED) != 0u && plant_error > 0.0 {
        tau = plant_error;
    }
    let b = row.bounds;
    c.tau = select(tau * budget_tau_scale(vec3<f32>(b[0], b[1], b[2]), b[3]), ROOT_ONLY_TAU,
        (inst.flags & VG_INST_FORCE_ROOT_ONLY) != 0u);
    return c;
}

// Radius on screen, in pixels, from which an instance is the last to coarsen
// when the cut is over its budget.
const VGC_BUDGET_KEEP_PX: f32 = 128.0;

// This instance's share of `params.budget_scale`: all of it for an instance
// small on screen, less the larger it is, so distant geometry gives way first.
// One value per instance, so both sides of a refine decision agree.
// `center`, `radius`: the instance's bounds (its object row's).
fn budget_tau_scale(center: vec3<f32>, radius: f32) -> f32 {
    if params.budget_scale <= 1.0 { return 1.0; }
    let d = max(distance(center, cameras[0].position_near.xyz), cameras[0].position_near.w);
    let r_px = radius * cameras[0].proj[1][1] * 0.5 * f32(params.screen_height) / d;
    return clamp(params.budget_scale * VGC_BUDGET_KEEP_PX / max(r_px, 1.0), 1.0, params.budget_scale);
}

// ── Occlusion ──────────────────────────────────────────────────────────────

const POLICY_PROCESS: u32 = 0u;
const POLICY_DEFER: u32 = 1u;
const POLICY_DROP: u32 = 2u;

// Two-phase occlusion policy for one job bound; `key` is the job's key in the
// visibility marks (`job_key`).
//   phase 0: only work that was visible last frame is tried, against last
//            frame's Hi-Z (old view-projection); everything else is deferred.
//            Wrong answers here are safe both ways: a false "visible" is just
//            an extra draw, a false "occluded" is retested in phase 1.
//   phase 1: retest deferred work against the Hi-Z of this frame's depth, the
//            drawers before the run and the run's own phase 0.
//   current Hi-Z (VGC_FLAG_CURRENT_HIZ): the run is drawn after other drawers
//            and `hiz_tex` of its early phase is this frame's depth as they
//            left it (exact, this frame's view-projection): work it hides is
//            dropped. Alone, that is the whole policy (one phase). With
//            VGC_FLAG_TWO_PHASE the run also hides itself: the early phase
//            keeps only what was visible last frame and that last frame's
//            pyramid (`hiz_aux_tex`, old view-projection) does not hide, and
//            defers the rest to phase 1. So nothing that this frame's depth
//            leaves visible is missing.
// `inst_flags`: the job's instance's (0 for a job above the instances).
fn occlusion_policy(key: u32, b: VgBound, inst_flags: u32) -> u32 {
    // `VgCullScope::Frustum`: plants are drawn whatever hides them.
    if (params.flags & VGC_FLAG_COMPOSED_NO_DEPTH) != 0u && (inst_flags & VG_INST_COMPOSED) != 0u {
        return POLICY_PROCESS;
    }
    let current = (params.flags & VGC_FLAG_CURRENT_HIZ) != 0u;
    let two_phase = (params.flags & VGC_FLAG_TWO_PHASE) != 0u;
    if rp.phase == 0u {
        if current && rp.hiz_valid != 0u && hiz_hides(hiz_tex, bound_rect(b, cameras[0].view_proj)) {
            return POLICY_DROP;
        }
        if !two_phase { return POLICY_PROCESS; }
        if !hyst_test(key) { return POLICY_DEFER; }
        // Last frame's pyramid, seen as last frame saw it.
        if current {
            if rp.aux_valid != 0u && hiz_hides(hiz_aux_tex, bound_rect(b, cameras[0].prev_view_proj)) { return POLICY_DEFER; }
        } else if rp.hiz_valid != 0u && hiz_hides(hiz_tex, bound_rect(b, cameras[0].prev_view_proj)) {
            return POLICY_DEFER;
        }
        return POLICY_PROCESS;
    }
    if rp.hiz_valid != 0u && hiz_hides(hiz_tex, bound_rect(b, cameras[0].view_proj)) { return POLICY_DROP; }
    return POLICY_PROCESS;
}

// Whether the early phase leaves a job to the late one whatever its bound: it
// was not visible last frame, and the phase has no pyramid of this frame that
// could drop it. Asked before the bound is read, so what stays hidden costs one
// test a frame, in the late phase, and not one in each.
fn unseen_last_frame(key: u32) -> bool {
    return rp.phase == 0u && (params.flags & (VGC_FLAG_TWO_PHASE | VGC_FLAG_CURRENT_HIZ)) == VGC_FLAG_TWO_PHASE
        && !hyst_test(key);
}

// ── Queues ──────────────────────────────────────────────────────────────────
//
// One persistent dispatch per phase traverses the whole tree (`cs_traverse`).
// A workgroup works depth-first from its local deque; the phase queue (an
// unbounded-producer, multi-consumer array: append-only within the phase) is
// how work moves between workgroups. `state[VGC_ST_OUTSTANDING]` counts the
// queued jobs that no workgroup has taken plus the workgroups that hold work;
// it is raised before work becomes visible and lowered after, so it reaches 0
// exactly when the phase is done, and every workgroup then exits.
//
// Every cursor moves by fetch-add, never by compare-exchange: a compare-exchange
// on one word lets one workgroup through a memory round trip however many wait,
// so with hundreds of idle workgroups the queue handed out a few jobs a
// microsecond. Three words a queue:
//   tail    slots reserved (may pass the end: what is past it was not used);
//   avail   jobs queued and not claimed, as a signed count (`queue_claim`);
//   head    slots taken. It only moves by what `avail` granted, so it never
//           passes the tail.
// Mirrored step by step by `reference::queue_model`.

// The first slots of a phase's queue that are not stored: in the early phase,
// slot `i` below this is the job of instance row `vg_seed.first + i`
// (`cs_seed`). They take no room in the queue, so no instance is ever lost to a
// full one.
fn queue_seeds(q: u32) -> u32 {
    if q != 0u { return 0u; }
    let rows = min(params.instance_count, arrayLength(&vg_instances));
    return min(vg_seed.live, rows - min(vg_seed.first, rows));
}

// The slot past the last one queue `q` can hold.
fn queue_end(q: u32) -> u32 {
    return queue_seeds(q) + params.queue_capacity;
}

// `slot` is a stored one (`queue_seeds(q) ..`).
fn queue_word(q: u32, slot: u32) -> u32 {
    return 2u * (q * params.queue_capacity + slot - queue_seeds(q));
}

fn queue_put(q: u32, slot: u32, job: vec2<u32>) {
    let w = queue_word(q, slot);
    atomicStore(&queues[w], ~job.x);
    atomicStore(&queues[w + 1u], ~job.y);
}

// The job in a slot this workgroup has taken, or `NO_JOB` while its producer has
// not written it: the caller asks again in its next wave. Both words are
// checked, so a half-written slot is never read.
fn queue_take(q: u32, slot: u32) -> vec2<u32> {
    if slot < queue_seeds(q) { return vec2<u32>(vg_seed.first + slot, 3u << 30u); }
    let w = queue_word(q, slot);
    let x = atomicLoad(&queues[w]);
    let y = atomicLoad(&queues[w + 1u]);
    if x == 0u || y == 0u { return NO_JOB; }
    atomicStore(&queues[w], 0u);
    atomicStore(&queues[w + 1u], 0u);
    return vec2<u32>(~x, ~y);
}

// Queued jobs not yet claimed (never more than there are: a claim in flight may
// hide some for a moment, see `queue_claim`).
fn queue_backlog(q: u32) -> u32 {
    return u32(max(bitcast<i32>(atomicLoad(&state[VGC_ST_Q_AVAIL + q])), 0));
}

// The most entries queue `q` has held, up to its capacity.
fn queue_peak(q: u32, tail: u32) {
    atomicMax(&state[VGC_ST_STATS + VGC_STAT_PEAK_QUEUE], min(tail, queue_end(q)) - queue_seeds(q));
}

// Reserves up to `n` consecutive slots for a share: (first slot, how many). What
// does not fit the queue stays in the caller's deque: nothing is lost.
// `outstanding` is raised first, so it never undercounts. The tail is read
// before it is moved, so a full queue is left alone instead of pushing the tail
// further every wave. The caller offers the slots (`queue_offer`) once their
// jobs are written.
fn queue_reserve(q: u32, n: u32) -> vec2<u32> {
    let end = queue_end(q);
    if atomicLoad(&state[VGC_ST_Q_TAIL + q]) >= end { return vec2<u32>(0u, 0u); }
    atomicAdd(&state[VGC_ST_OUTSTANDING], n);
    let t = atomicAdd(&state[VGC_ST_Q_TAIL + q], n);
    let got = min(n, end - min(t, end));
    if got < n { atomicSub(&state[VGC_ST_OUTSTANDING], n - got); }
    queue_peak(q, t + n);
    if (params.flags & VGC_FLAG_STATS) != 0u { p_stats[VGC_STAT_SPILLED] += got; }
    return vec2<u32>(t, got);
}

// Lets `n` written jobs be claimed.
fn queue_offer(q: u32, n: u32) {
    atomicAdd(&state[VGC_ST_Q_AVAIL + q], n);
}

// Takes up to a guided-self-scheduling share of the `backlog` the caller read
// (backlog / groups, 1..WG jobs): large chunks while there is much, few jobs
// when work is scarce. Returns (first slot, count); count 0 when others took
// all there was.
//
// `avail` is a counting semaphore: the claim takes its whole share off it and
// puts back what was not there. Of the count it found, only what is above zero
// is granted, and that is never more than the jobs queued and not yet granted,
// because claims in flight only lower it. So the slots taken from the head are
// always ones some workgroup has reserved. They may be another share's than the
// one that was offered, and that one may not be written yet (`queue_take`).
fn queue_claim(q: u32, backlog: u32) -> vec2<u32> {
    let want = clamp(backlog / params.max_groups, 1u, WG);
    let had = bitcast<i32>(atomicSub(&state[VGC_ST_Q_AVAIL + q], want));
    let got = u32(clamp(had, 0, i32(want)));
    if got < want { atomicAdd(&state[VGC_ST_Q_AVAIL + q], want - got); }
    if got == 0u { return vec2<u32>(0u, 0u); }
    return vec2<u32>(atomicAdd(&state[VGC_ST_Q_HEAD + q], got), got);
}

// A job whose deque is full goes to the phase queue. Lost only when that is
// full as well (the live frontier exceeds every queue and deque; counted, and
// the queue grows for the next frame).
fn share_job(job: vec2<u32>) {
    let q = rp.phase;
    atomicAdd(&state[VGC_ST_OUTSTANDING], 1u);
    let t = atomicAdd(&state[VGC_ST_Q_TAIL + q], 1u);
    if t < queue_end(q) {
        queue_put(q, t, job);
        queue_offer(q, 1u);
        stat_add(VGC_STAT_SPILLED);
        queue_peak(q, t + 1u);
    } else {
        atomicSub(&state[VGC_ST_OUTSTANDING], 1u);
        stat_add(VGC_STAT_JOB_OVERFLOW);
    }
}

fn push_job(job: vec2<u32>) {
    let i = atomicAdd(&wg_top, 1u);
    if i - wg_bot < STACK_CAP {
        wg_stack[i & STACK_MASK] = job;
    } else {
        share_job(job);
    }
}

// Early phase: queues work for the late phase. False when the late queue is
// full: the caller then processes the job now (drawn without the occlusion
// retest, never lost). The tail may pass the capacity; `cs_phase_init`
// clamps it and records it as the peak, so the queue grows.
fn defer_job(job: vec2<u32>) -> bool {
    let t = atomicAdd(&state[VGC_ST_Q_TAIL + 1u], 1u);
    if t >= params.queue_capacity { return false; }
    queue_put(1u, t, job);
    stat_add(VGC_STAT_DEFERRED);
    return true;
}

// ── Per-tile density: the overdraw valve ───────────────────────────────────
//
// `state` carries, after the marks, `VGC_TILE_WORDS` words per 16x16 tile
// (`VGC_TW_*` offsets): the triangles and the covered area the clusters emitted
// last frame estimate into the tile (fixed point), the valve's coarsening scale
// `g >= 1` (f32 bits; 0 reads as 1), and the valve's own state (the density a
// parked tile holds at, the last step; see `cs_tiles`). `cs_tiles` turns the estimate into
// the scale and clears it; the traversal reads the scales from the `hist_ro`
// copy taken after `cs_tiles`; `emit_cluster` adds to the estimate.

// The widest footprint the valve reads or feeds, in pixels: a cluster larger
// than that cannot make a tile hot (at most 128 triangles over 4+ tiles).
const TILE_MAX_PX: f32 = 64.0;

struct Footprint {
    ok: bool,
    // The rectangle on the screen, in pixels (low corner, high corner).
    rect: vec4<f32>,
    // The tiles it covers.
    lo: vec2<i32>,
    hi: vec2<i32>,
}

// The 16x16 tiles a rectangle (pixels) covers. `ok` is false for one that is
// empty, off screen or wider than `TILE_MAX_PX`. A smaller one than a pixel
// counts as a pixel.
fn rect_footprint(rect: vec4<f32>) -> Footprint {
    var f: Footprint;
    f.ok = false;
    if params.tiles_x == 0u || params.tiles_y == 0u { return f; }
    let size = rect.zw - rect.xy;
    if !all(size >= vec2<f32>(0.0)) || any(size > vec2<f32>(TILE_MAX_PX)) { return f; }
    let centre = (rect.xy + rect.zw) * 0.5;
    let half = max(size * 0.5, vec2<f32>(0.5));
    let lo = centre - half;
    let hi = centre + half;
    let screen = vec2<f32>(f32(params.screen_width), f32(params.screen_height));
    if any(hi <= vec2<f32>(0.0)) || any(lo >= screen) { return f; }
    let tmax = vec2<i32>(i32(params.tiles_x) - 1, i32(params.tiles_y) - 1);
    f.rect = vec4<f32>(lo, hi);
    f.lo = clamp(vec2<i32>(floor(lo / f32(VGC_TILE))), vec2<i32>(0), tmax);
    f.hi = clamp(vec2<i32>(floor(hi / f32(VGC_TILE))), vec2<i32>(0), tmax);
    f.ok = true;
    return f;
}

// The tiles of a group's sphere (the threshold's side of the valve): of its
// disc at the centre's depth, the same for every cluster that shares it.
fn tile_footprint(cw: vec3<f32>, rw: f32) -> Footprint {
    var f: Footprint;
    f.ok = false;
    let clip = cameras[0].view_proj * vec4<f32>(cw, 1.0);
    if clip.w <= 0.0 { return f; }
    let d = max(view_depth_of(cw), cameras[0].position_near.w);
    let r = vec2<f32>(rw * cameras[0].proj[1][1] * 0.5 * f32(params.screen_height) / d);
    let px = helio_ndc_to_uv(clip.xy / clip.w) * vec2<f32>(f32(params.screen_width), f32(params.screen_height));
    return rect_footprint(vec4<f32>(px - r, px + r));
}

// A bound's rectangle on the screen in pixels; an empty one (`rect_footprint`
// ignores it) when it has none.
fn bound_px(b: VgBound) -> vec4<f32> {
    let r = bound_rect(b, cameras[0].view_proj);
    if !r.ok { return vec4<f32>(1.0, 1.0, 0.0, 0.0); }
    let screen = vec2<f32>(f32(params.screen_width), f32(params.screen_height));
    return vec4<f32>(r.lo * screen, r.hi * screen);
}

fn tile_word(t: u32, w: u32) -> u32 { return params.tile_base + t * VGC_TILE_WORDS + w; }

// This frame's valve scale of tile `t`, from the read-only copy.
fn tile_scale_of(t: u32) -> f32 {
    return bitcast<f32>(hist_ro[params.ro_tile_base + t * VGC_TILE_WORDS + VGC_TW_SCALE]);
}

// The valve's coarsening scale for a sphere: the largest scale of the tiles it
// covers (1 when none is over the limit, or the valve is off).
fn tile_scale(cw: vec3<f32>, rw: f32) -> f32 {
    if params.tile_limit <= 0.0 { return 1.0; }
    let f = tile_footprint(cw, rw);
    if !f.ok { return 1.0; }
    var g = 1.0;
    for (var y = f.lo.y; y <= f.hi.y; y++) {
        for (var x = f.lo.x; x <= f.hi.x; x++) {
            let t = u32(y) * params.tiles_x + u32(x);
            g = max(g, tile_scale_of(t));
        }
    }
    // The valve acts: a narrower scope would coarsen what the full one does not.
    if g > 1.0 { statx_add(VGC_STATX_VALVE_ACTED); }
    return g;
}

// The smallest scale of the tiles a sphere covers. A hierarchy node may stop
// the descent at this scale and stay coverage complete: every cluster below it
// lies inside the node's sphere, so its own scale (the largest over its tiles,
// a subset of the node's) is never smaller. Where the node's tiles are all
// saturated (a distant tree: a few pixels, one tile) the whole subtree is
// skipped; a node straddling an unsaturated tile still descends.
fn tile_scale_min(cw: vec3<f32>, rw: f32) -> f32 {
    if params.tile_limit <= 0.0 { return 1.0; }
    let f = tile_footprint(cw, rw);
    if !f.ok { return 1.0; }
    var g = VGC_TILE_SCALE_MAX;
    for (var y = f.lo.y; y <= f.hi.y; y++) {
        for (var x = f.lo.x; x <= f.hi.x; x++) {
            let t = u32(y) * params.tiles_x + u32(x);
            g = min(g, tile_scale_of(t));
        }
    }
    if g > 1.0 { statx_add(VGC_STATX_VALVE_ACTED); }
    return max(g, 1.0);
}

// Adds an emitted cluster's triangles to the tiles its rectangle covers (each
// by its share of it), and as covered area the ellipse inside the rectangle.
fn tile_accumulate(rect: vec4<f32>, tris: u32) {
    let f = rect_footprint(rect);
    if !f.ok { return; }
    let size = f.rect.zw - f.rect.xy;
    let area = size.x * size.y;
    let covered = area * 0.78539816;
    let tile = f32(VGC_TILE);
    for (var y = f.lo.y; y <= f.hi.y; y++) {
        let ty = f32(y) * tile;
        let oy = max(min(f.rect.w, ty + tile) - max(f.rect.y, ty), 0.0);
        for (var x = f.lo.x; x <= f.hi.x; x++) {
            let tx = f32(x) * tile;
            let ox = max(min(f.rect.z, tx + tile) - max(f.rect.x, tx), 0.0);
            let share = ox * oy / area;
            let t = u32(y) * params.tiles_x + u32(x);
            tile_add(t, u32(f32(tris) * share * VGC_TILE_FIXED + 0.5), u32(covered * share * VGC_TILE_FIXED + 0.5));
        }
    }
}

// Adds to tile `t`'s estimate through the wave's tile table; straight to
// `state` when its probe window is taken by other tiles. A spuriously failed
// compare-exchange only moves on to the next slot: any split of a tile's sum
// between slots and `state` adds up to the same total.
fn tile_add(t: u32, tris_fx: u32, area_fx: u32) {
    if (tris_fx | area_fx) == 0u { return; }
    let h = (t * 0x9e3779b1u) >> 26u;
    for (var p = 0u; p < TILE_PROBES; p++) {
        let s = (h + p) & (TILE_SLOTS - 1u);
        let r = atomicCompareExchangeWeak(&wg_tile_key[s], TILE_EMPTY, t);
        if r.exchanged || r.old_value == t {
            atomicAdd(&wg_tile_tris[s], tris_fx);
            atomicAdd(&wg_tile_area[s], area_fx);
            return;
        }
    }
    atomicAdd(&state[tile_word(t, VGC_TW_TRIANGLES)], tris_fx);
    atomicAdd(&state[tile_word(t, VGC_TW_AREA)], area_fx);
}

// One slot of the tile table to `state`, emptied for the next wave. Called by
// thread `s` after the wave's last `tile_add` (behind a barrier).
fn tile_flush(s: u32) {
    let t = atomicLoad(&wg_tile_key[s]);
    if t == TILE_EMPTY { return; }
    let a = atomicExchange(&wg_tile_tris[s], 0u);
    let b = atomicExchange(&wg_tile_area[s], 0u);
    if a != 0u { atomicAdd(&state[tile_word(t, VGC_TW_TRIANGLES)], a); }
    if b != 0u { atomicAdd(&state[tile_word(t, VGC_TW_AREA)], b); }
    atomicStore(&wg_tile_key[s], TILE_EMPTY);
}

// ── Group refinement (the cut's one decision) ──────────────────────────────

// Whether the group with object-space sphere `sph` and error `err` (projected
// `px`) is refined, i.e. its children replace its clusters. Both sides of the
// decision (the group's own clusters, and the finer clusters it was made from)
// evaluate this with identical inputs, so the cut has neither holes nor
// overlaps. Hysteresis: a group refined last frame stays refined until `px`
// drops below `tau * params.tau_hold`, so `px <= tau` still holds for every drawn
// group and only the finer side is ever held.
// `inst` is the instance's identity (`InstCtx::key`).
fn group_refines(inst: u32, sph: vec4<f32>, err: f32, px: f32, tau: f32) -> bool {
    if err >= INF_ERR { return true; }
    if !(err > 0.0) { return false; }
    // Below the hold threshold both histories choose coarse. No hash lookup
    // or mark is necessary; only decisions inside the band depend on history.
    if !(px > tau * params.tau_hold) { return false; }
    var h = vg_hash(inst, bitcast<u32>(err));
    h = vg_hash(h, bitcast<u32>(sph.x));
    h = vg_hash(h, bitcast<u32>(sph.y));
    h = vg_hash(h, bitcast<u32>(sph.z));
    let key = h ^ SALT_REFINE;
    let refine = px > tau || hyst_test(key);
    if refine { hyst_mark(key); }
    return refine;
}

// ── Level cross-fade ───────────────────────────────────────────────────────
// With `level_fade` > 0 a group turns refined gradually: of the values a pixel's dither takes,
// the share `level_share` of them is drawn from the finer side. A cluster keeps the pixels whose
// value lies in [share of its own error, share of its parent's error). Errors grow toward the
// root and each share is computed from the same numbers by both sides of a level change, so along
// a leaf-to-root path the intervals partition [0, FADE_ONE): every pixel gets exactly one level.
// Mirrors `reference::level_share`.
fn level_share(px: f32, tau: f32) -> u32 {
    return u32(clamp((px / tau - 1.0) / params.level_fade, 0.0, 1.0) * f32(VGC_FADE_ONE));
}
// A cluster gives the last of its pixels to the finer side at `tau * (1 + level_fade)`, which is
// what a test that drops a whole refined group compares with (`group_too_coarse`).

// ── Binning ────────────────────────────────────────────────────────────────

fn tri_class(tris: u32) -> u32 {
    if tris <= 32u { return 0u; }
    if tris <= 64u { return 1u; }
    if tris <= 96u { return 2u; }
    return 3u;
}

// The raster of a cluster in `b` whose longest triangle edge is `edge`, both in
// the world and with what a composed part may grow by; no edge is over `longest`
// however a pose stretches them. Software while no
// triangle is wider on screen than `limit` (`sw_edge_px` of its surface): the software raster's cost is
// the pixels of its triangles' boxes, the hardware one's the triangles.
fn choose_bin(tris: u32, ic: InstCtx, b: VgBound, edge: f32, longest: f32, limit: f32, key: u32) -> u32 {
    let hw_bin = tri_class(tris);
    if params.mode == VGC_MODE_FORCE_HW { return hw_bin; }
    let lock = (ic.flags >> VG_INST_TIER_SHIFT) & VG_INST_TIER_MASK;
    if lock == 1u { return hw_bin; }
    // A cluster crossing the view's clip plane: the hardware raster clips it
    // per pixel.
    if view_clips() && bound_crosses(b, view_clip()) { return hw_bin; }
    let slope_px = 0.5 * max(cameras[0].proj[0][0] * f32(params.screen_width),
        cameras[0].proj[1][1] * f32(params.screen_height));
    let px_per_unit = bound_px_per_unit(b, cameras[0].view_proj, cameras[0].position_near.xyz,
        cameras[0].position_near.w, slope_px);
    let edge_px = edge * px_per_unit;
    // Hysteresis: a cluster becomes software at `limit` (the stateless
    // rule) and one that was software last frame stays so until its edge
    // exceeds the threshold by `VGC_EDGE_HYST`.
    let sw_key = vg_hash(key, SALT_SW);
    if lock != 2u {
        if edge_px > limit * (1.0 + VGC_EDGE_HYST) { return hw_bin; }
        if edge_px > limit && !hyst_test(sw_key) { return hw_bin; }
    }
    // A software kernel's thread walks one triangle's pixel box, so whatever
    // asked for it (a tier lock, a large edge setting) the edge is bounded.
    // Counted, so the cost of the bound is visible.
    if !(longest * px_per_unit <= VGC_SW_MAX_EDGE_PX) {
        statx_add(VGC_STATX_SW_TOO_LARGE);
        return hw_bin;
    }
    if lock != 2u { hyst_mark(sw_key); }
    return VGC_BIN_SW;
}

// `GpuMaterial::flags` of section `section` of the instance (0 when out of
// range), read from the materials' table as words (`//!use material_row`).
fn section_material_flags(ic: InstCtx, section: u32) -> u32 {
    return instance_material_flags(ctx_instance(ic), section);
}

fn instance_material_flags(instance: VgInstance, section: u32) -> u32 {
    if !vgc_object_exists(instance, section) { return 0u; }
    let mslot = vgc_object(instance, section).material_slot;
    let w = mslot * MATERIAL_WORDS + MATERIAL_FLAGS_WORD;
    if w >= arrayLength(&vgc_materials) { return 0u; }
    return vgc_materials[w];
}

// The bin of a cluster of `triangles` that `choose_bin` put in `bin`, by its
// material's flags. A cut-out samples its alpha texture per pixel; a two-sided
// surface without one only keeps its back faces, which the one-sided pipelines
// cull. The software kernel of both reads the material itself.
fn surface_bin(bin: u32, triangles: u32, mflags: u32) -> u32 {
    if (mflags & (MATERIAL_FLAG_ALPHA_TEST | MATERIAL_FLAG_DOUBLE_SIDED)) == 0u { return bin; }
    if bin == VGC_BIN_SW && (params.flags & VGC_FLAG_SW_MASKED) != 0u { return VGC_BIN_SW_MASKED; }
    if (params.flags & VGC_FLAG_ONE_CUT_OUT_BIN) != 0u { return VGC_BIN_HW_CUT_OUT + VGC_HW_CLASSES - 1u; }
    let family = select(VGC_BIN_HW_TWO_SIDED, VGC_BIN_HW_CUT_OUT, (mflags & MATERIAL_FLAG_ALPHA_TEST) != 0u);
    return family + tri_class(triangles);
}

// Stages an emitted cluster for the wave's bin reservation (`emit_reserve`,
// `emit_commit`). The stage slot is taken before the bin rank, so a cluster
// that finds the stage full holds no rank and every reserved slot is written.
fn emit_cluster(inst: u32, slot: u32, bin: u32, triangles: u32, rect: vec4<f32>, fade: u32) {
    let e = atomicAdd(&wg_emit_n, 1u);
    if e < EMIT_CAP {
        let rank = atomicAdd(&wg_bin_n[bin], 1u);
        wg_emit[e] = vec4<u32>(inst, slot, bin | (rank << 4u), triangles);
        wg_emit_rect[e] = rect;
        wg_emit_fade[e] = fade;
        return;
    }
    emit_store(bin, atomicAdd(&state[VGC_ST_BINS + bin], 1u), inst, slot, triangles, rect, fade);
}

// Writes a cluster to entry `k` of its bin (counted as overflow past the
// capacity: the bin counter keeps the attempted count for growth).
fn emit_store(bin: u32, k: u32, inst: u32, slot: u32, triangles: u32, rect: vec4<f32>, fade: u32) {
    if k >= params.bin_capacity {
        stat_add(VGC_STAT_VISIBLE_OVERFLOW);
        return;
    }
    let at = bin * params.bin_capacity + k;
    visible[at] = vec2<u32>(inst, slot);
    // Two entries' fade words to a row, past the bins. Distinct words: no two writers race.
    if params.level_fade > 0.0 {
        visible[VGC_BIN_COUNT * params.bin_capacity + at / 2u][at & 1u] = fade;
    }
    // The selected triangle count is kept even when the other counters are off.
    p_stats[VGC_STAT_TRIANGLES] += triangles;
    tile_accumulate(rect, triangles);
    stat_add(VGC_STAT_EMITTED);
}

// Thread `b` (< VGC_BIN_COUNT): one global reservation for the wave's staged
// clusters of bin `b`.
fn emit_reserve(b: u32) {
    let n = atomicLoad(&wg_bin_n[b]);
    var base = 0u;
    if n != 0u { base = atomicAdd(&state[VGC_ST_BINS + b], n); }
    wg_bin_base[b] = base;
}

// Writes the staged clusters `lid, lid + WG, ..` to their reserved entries.
fn emit_commit(lid: u32) {
    let staged = min(atomicLoad(&wg_emit_n), EMIT_CAP);
    for (var e = lid; e < staged; e += WG) {
        let s = wg_emit[e];
        let bin = s.z & 15u;
        emit_store(bin, wg_bin_base[bin] + (s.z >> 4u), s.x, s.y, s.w, wg_emit_rect[e], wg_emit_fade[e]);
    }
}

// ── Clade frame report and forced level (composed instances only) ──────────

// The report is counted with atomics straight into `state`, only while it is requested
// (`VGC_FLAG_REPORT`): no private counters, no cost otherwise.
fn report_on() -> bool { return (params.flags & VGC_FLAG_REPORT) != 0u; }
fn report_add(i: u32, n: u32) { atomicAdd(&state[VGC_ST_REPORT + i], n); }

// The cooked level of a composed cluster's part row (7 for level 7 and up).
fn composed_level(ic: InstCtx, row: u32) -> u32 {
    return min((vg_composed_part(ic.cref, row).kind >> VG_COMPOSED_KIND_LEVEL_SHIFT) & 0xffu, 7u);
}

// Whether anything of a composed cluster is drawn this frame, from its first part row `first`:
// a cluster's own row answers for its parts together (never false while one of them is drawn).
// Without one, a cluster whose vertices name parts is of a merged level, which no rule thins, and
// any other holds the one part of that row. What is refused, every stage that places vertices would
// collapse to points (`vg_composed_place`).
fn composed_draws(ic: InstCtx, flags: u32, first: VgComposedPart) -> bool {
    let vp = cameras[0].view_proj;
    let h = f32(params.screen_height);
    if (first.kind & VG_COMPOSED_KIND_CLUSTER) != 0u {
        return vg_composed_cluster_survives(ic.cref, first, ic.m, vp, h);
    }
    if (flags & VG_CLUSTER_FLAG_PARTS) != 0u { return true; }
    return vg_composed_survives(ic.cref, first, ic.m, vp, h);
}

// A composed cluster that is emitted: its level, and by how much its lead part (its first part;
// `row` is the cluster's first row, `first` that row) is enlarged.
fn report_composed(ic: InstCtx, row: u32, first: VgComposedPart, triangles: u32) {
    let level = composed_level(ic, row);
    report_add(VGC_RP_LEVEL_CLUSTERS + level, 1u);
    report_add(VGC_RP_LEVEL_TRIANGLES + level, triangles);
    report_add(VGC_RP_CLUSTERS_KEPT, 1u);
    var lead = first;
    if (first.kind & VG_COMPOSED_KIND_CLUSTER) != 0u {
        lead = vg_composed_part(ic.cref, row + 1u);
    }
    let f = vg_composed_factors(lead, ic.m, cameras[0].view_proj, f32(params.screen_height));
    let grow = max(f.x, f.y);
    if grow > VGC_RP_ENLARGED_MORE {
        report_add(VGC_RP_CLUSTERS_ENLARGED_MORE, 1u);
    } else if grow > VGC_RP_ENLARGED_MIN {
        report_add(VGC_RP_CLUSTERS_ENLARGED, 1u);
    }
}

// The level a view forces on every composed plant (`ComposedHeader::forced_level`: 0 none, else
// level + 1); 0 for anything else.
fn forced_level_of(flags: u32) -> u32 {
    if (flags & VG_INST_COMPOSED) == 0u { return 0u; }
    return vg_composed_parts.header.forced_level & VG_COMPOSED_FORCED_LEVEL_MASK;
}

// With a level forced, a cluster draws when it is that level, or when it is the coarsest of a chain
// that ends before it (a piece cooked with fewer levels shows its last one rather than vanishing).
// The cut's error tests do not apply.
fn forced_level_draws(ic: InstCtx, row: u32, parent_error: f32, forced: u32) -> bool {
    let level = composed_level(ic, row);
    return level == forced || (level < forced && parent_error >= INF_ERR);
}

// ── Cluster test (cut rule, cone, frustum, occlusion, binning) ─────────────

// Whether a cluster of error `err` may ask for the finer page that replaces it (`ask_margin`).
// What replaces it is where it is, to within its error; beside the near plane the spheres the
// errors are projected from reach groups that lie wholly outside the view. A composed cluster's
// box is not where its parts are drawn: it always asks. A skinned one asks where
// its instance may.
fn may_ask(cs: u32, ic: InstCtx, err: f32) -> bool {
    if params.ask_margin < 0.0 { return true; }
    if inst_skinned(ic.flags) {
        let posed = posed_sphere(ic);
        return may_ask_within(bound_sphere(posed.xyz, posed.w), ic);
    }
    let extent = vg_load_cluster_bounds(cs >> VG_PAGE_CLUSTER_SHIFT, cs & VG_PAGE_CLUSTER_MASK);
    return may_ask_within(bound_cluster(extent, ic.m, err * ic.scale), ic);
}

// The same for what is inside `b`.
fn may_ask_within(b: VgBound, ic: InstCtx) -> bool {
    if params.ask_margin < 0.0 || (ic.flags & VG_INST_COMPOSED) != 0u { return true; }
    for (var i = 0u; i < 5u; i++) {
        if bound_outside(b, wg_ask_planes[i]) { return false; }
    }
    return !(view_clips() && bound_outside(b, view_clip()));
}

// What cluster `c` (slot `cs`) of a skinned instance occupies in its pose.
struct PosedCluster {
    bound: VgBound,
    // The most its joints stretch a length.
    stretch: f32,
    // Whether one joint moves all of it, by `m`: a rigid cluster under another
    // matrix. (Else `m` is the instance's.)
    rigid: bool,
    m: mat4x4<f32>,
}

// A vertex is placed at a weighted mean of where each of its joints takes it, so the
// cluster is inside the box around where each joint it lists takes its rest box. A joint
// the pose does not have leaves it at rest (`vg_skin_blend`).
fn posed_cluster(cs: u32, c: VgCluster, extent: VgClusterBounds, ic: InstCtx) -> PosedCluster {
    let pose = vg_pose_of(ic.cref.parts);
    if pose.joints == 0u || (c.flags & VG_CLUSTER_FLAG_SKINNED) == 0u {
        return PosedCluster(bound_cluster(extent, ic.m, 0.0), ic.scale, true, ic.m);
    }
    let skin = vgd_skin(cs, c);
    var out = PosedCluster(bound_sphere(vec3<f32>(0.0), 0.0), 0.0, skin.count == 1u, ic.m);
    var lo = vec3<f32>(3.0e38);
    var hi = vec3<f32>(-3.0e38);
    // (A byte names a joint of the list.)
    for (var i = 0u; i < min(skin.count, 256u); i++) {
        let joint = vgd_skin_joint(skin, i);
        var m = ic.m;
        if joint < pose.joints { m = m * vg_rows_matrix(vg_joint_rows(pose.now, joint)); }
        let b = bound_cluster(extent, m, 0.0);
        out.stretch = max(out.stretch, vg_model_stretch(m));
        if out.rigid {
            out.bound = b;
            out.m = m;
            return out;
        }
        let half = abs(b.x) + abs(b.y) + abs(b.z);
        lo = min(lo, b.c - half);
        hi = max(hi, b.c + half);
    }
    out.bound = bound_aabb(lo, hi);
    return out;
}

fn try_cluster(inst: u32, cs: u32, ic: InstCtx) {
    stat_add(VGC_STAT_CLUSTERS_TESTED);
    let c = vg_load_cluster(cs >> VG_PAGE_CLUSTER_SHIFT, cs & VG_PAGE_CLUSTER_MASK);
    // Where its error is projected: its group's sphere, several times larger
    // than the cluster, whose own box answers everything after the cut.
    let sphere = error_sphere(ic, c.sphere);
    let cw = sphere.xyz;
    let rw = sphere.w;
    let s_px = proj_err(c.self_error * (ic.err_scale * ic.scale), cw, rw);

    // The cut: a cluster is drawn when its parent group is refined (the parent
    // is too coarse; `do_group` decided that once for the group, before any of
    // its clusters became a job) and its own group is not (it is fine enough),
    // or when the clusters it was simplified from (the members of its producer
    // group) are not resident, so it stands in for them. `group_id` is
    // asset-local.
    var kids_resident = true;
    var self_refined = false;
    if (c.flags & VGC_CLUSTER_FLAG_LEAF) == 0u && c.group_id != VG_NODE_INVALID {
        let gref = vg_group_refs[vg_group_ref_base(ic.asset) + c.group_id];
        let child_page = vg_global_page(ic.asset, gref);
        kids_resident = vg_page_resident(child_page);
        // The valve scale is >= 1 and only raises the threshold, so below the
        // unscaled hold threshold neither the refine decision nor the prefetch
        // test can depend on it: the footprint is not computed there.
        var scale_s = 1.0;
        if s_px > ic.tau * params.tau_hold || s_px * params.prefetch_k > ic.tau {
            scale_s = tile_scale(cw, rw);
        }
        let tau_s = ic.tau * scale_s;
        self_refined = group_refines(ic.key, c.sphere, c.self_error, s_px, tau_s);
        // Streaming demand: the children's page, worth the error shown without
        // them. Below the threshold but within `prefetch_k` of it that is a
        // prefetch; inside the hysteresis band it is one the cut needs.
        if s_px * params.prefetch_k > tau_s {
            if may_ask(cs, ic, c.self_error) {
                vg_want_page(child_page, select(min(s_px / tau_s, 1.0), max(s_px / tau_s, 1.001), self_refined));
            } else {
                vg_leave_page_out(child_page);
            }
        }
    }
    var draw = !self_refined || !kids_resident;
    let forced = forced_level_of(ic.flags);
    let coarser = self_refined && forced == 0u;
    var fade = VGC_FADE_ALL;
    if params.level_fade > 0.0 && forced == 0u {
        // The finer side's share of this cluster's own group, and of the group that replaces it.
        var lo = 0u;
        if (c.flags & VGC_CLUSTER_FLAG_LEAF) == 0u && kids_resident && c.self_error > 0.0 {
            var tau_o = ic.tau;
            if s_px > ic.tau { tau_o = ic.tau * tile_scale(cw, rw); }
            lo = select(level_share(s_px, tau_o), VGC_FADE_ONE, c.self_error >= INF_ERR);
        }
        var hi = VGC_FADE_ONE;
        if c.parent_error < INF_ERR {
            let pw = (ic.m * vec4<f32>(c.parent_sphere.xyz, 1.0)).xyz;
            let prw = c.parent_sphere.w * ic.scale;
            let p_px = proj_err(c.parent_error * (ic.err_scale * ic.scale), pw, prw);
            var tau_p = ic.tau;
            if p_px > ic.tau { tau_p = ic.tau * tile_scale(pw, prw); }
            hi = select(0u, level_share(p_px, tau_p), c.parent_error > 0.0);
        }
        draw = lo < hi;
        fade = lo | (hi << 16u);
    }
    if forced != 0u {
        draw = forced_level_draws(ic, vg_cluster_part(c), c.parent_error, forced - 1u);
    }
    if !draw { return; }
    let job = vec2<u32>(inst, (2u << 30u) | cs);
    let composed = (ic.flags & VG_INST_COMPOSED) != 0u;
    // (A composed cluster is first asked whether any of its parts is drawn.)
    if !composed && unseen_last_frame(cluster_key(ic.key, job, c)) && defer_job(job) { return; }
    let extent = vg_load_cluster_bounds(cs >> VG_PAGE_CLUSTER_SHIFT, cs & VG_PAGE_CLUSTER_MASK);
    var b: VgBound;
    var edge = extent.max_edge * ic.scale;
    // The longest a triangle edge can be: what a software kernel must be safe with.
    var longest = 0.0;
    // What the normal cone turns with, and whether it does.
    var turned = ic.m;
    var has_cone = (ic.flags & VG_INST_CONE_CULL) != 0u;
    if inst_skinned(ic.flags) {
        let posed = posed_cluster(cs, c, extent, ic);
        b = posed.bound;
        turned = posed.m;
        has_cone = has_cone && posed.rigid && cone_cull_allowed(turned);
        // Joints that part stretch the edges between their vertices, up to across the cluster.
        edge = extent.max_edge * posed.stretch;
        if !posed.rigid { longest = 2.0 * bound_radius(b); }
    } else {
        b = bound_cluster(extent, ic.m, 0.0);
    }
    var first: VgComposedPart;
    if composed {
        // A composed cluster holds parts of a bundle at one level, each thinned
        // and enlarged per vertex by the stages that place them: tested with its
        // box grown by the most an enlarged part reaches, in pixels, at the
        // box's farthest point (where a pixel is the most of the world).
        first = vg_composed_part(ic.cref, vg_cluster_part(c));
        let reach = bound_reach(b, vec3<f32>(cameras[0].view[0].z, cameras[0].view[1].z, cameras[0].view[2].z));
        let growth = vg_composed_growth_px_of(first) / proj_err(1.0, b.c, -reach);
        b = bound_cluster(extent, ic.m, growth);
        edge += 2.0 * growth;
    }
    longest = max(longest, edge);

    // `VGC_PLANT_ONLY`: the plant was tested whole, its pieces are not.
    let tested = !(VGC_PLANT_ONLY && composed);
    if tested && has_cone {
        let cone = unpack4x8snorm(c.cone);
        // cone.w = cos(half-angle of the normal cone); 1.0 disables.
        var two_sided = false;
        if cone.w < 0.9999 && (params.flags & VGC_FLAG_MASKED) != 0u {
            // A two-sided surface is visible from behind: no normal-cone test.
            two_sided = (section_material_flags(ic, c.counts_material >> 16u) & MATERIAL_FLAG_DOUBLE_SIDED) != 0u;
        }
        if cone.w < 0.9999 && !two_sided {
            let axis = normalize((turned * vec4<f32>(cone.xyz, 0.0)).xyz);
            let dv = b.c - cameras[0].position_near.xyz;
            let sin_a = sqrt(max(1.0 - cone.w * cone.w, 0.0));
            if dot(dv, axis) >= sin_a * length(dv) + bound_radius(b) {
                stat_add(VGC_STAT_CULLED_CONE);
                return;
            }
        }
    }
    if tested && !bound_in_frustum(b) {
        stat_add(VGC_STAT_CULLED_FRUSTUM);
        return;
    }
    // A composed cluster none of whose parts is drawn this frame leaves here,
    // before the depth pyramid is sampled for it and before a bin, the raster
    // and the tile estimate see it: at density d about 1 - d of them.
    if composed && !composed_draws(ic, c.flags, first) {
        statx_add(VGC_STATX_CLUSTERS_THINNED);
        if report_on() { report_add(VGC_RP_CLUSTERS_THINNED, 1u); }
        return;
    }
    if tested {
        let key = cluster_key(ic.key, job, c);
        let pol = occlusion_policy(key, b, ic.flags);
        if pol == POLICY_DEFER && defer_job(job) { return; }
        if pol == POLICY_DROP { stat_add(VGC_STAT_CULLED_OCCLUSION); return; }
        history_mark(key);
    }
    let triangles = c.counts_material & 0xffu;
    if report_on() && composed {
        report_composed(ic, vg_cluster_part(c), first, triangles);
    }
    // 0 without the materials: every cluster is one-sided, and `surface_bin` leaves its bin.
    var surface = 0u;
    if (params.flags & VGC_FLAG_MASKED) != 0u {
        surface = section_material_flags(ic, c.counts_material >> 16u);
    }
    let one_sided = (surface & (MATERIAL_FLAG_ALPHA_TEST | MATERIAL_FLAG_DOUBLE_SIDED)) == 0u;
    let limit = select(params.sw_edge_masked_px, params.sw_edge_px, one_sided);
    let bin = surface_bin(choose_bin(triangles, ic, b, edge, longest, limit, job_key(ic.key, job)), triangles, surface);
    if coarser { statx_add(VGC_STATX_COARSER); }
    emit_cluster(inst, cs, bin, triangles, bound_px(b), fade);
}

// Whether the group `c` was simplified into is refined: `c` is too fine to be
// replaced by its parent.
fn parent_refines(c: VgCluster, ic: InstCtx) -> bool {
    let sphere = error_sphere(ic, c.parent_sphere);
    let pw = sphere.xyz;
    let prw = sphere.w;
    let p_px = proj_err(c.parent_error * (ic.err_scale * ic.scale), pw, prw);
    var scale_p = 1.0;
    if p_px > ic.tau * params.tau_hold { scale_p = tile_scale(pw, prw); }
    return group_refines(ic.key, c.parent_sphere, c.parent_error, p_px, ic.tau * scale_p);
}

// The largest valve scale a cluster inside `b` can have (`tile_scale` of its own
// sphere, whose disc is inside b's rectangle). Not looked up where the rectangle
// is wider than two of the widest footprints the valve reads: the most it can be.
fn tile_scale_within(b: VgBound) -> f32 {
    if params.tile_limit <= 0.0 || params.tiles_x == 0u || params.tiles_y == 0u { return 1.0; }
    let rect = bound_px(b);
    let size = rect.zw - rect.xy;
    if !all(size >= vec2<f32>(0.0)) || any(size > vec2<f32>(2.0 * TILE_MAX_PX)) { return VGC_TILE_SCALE_MAX; }
    // A footprint counts as a pixel at least, half of it past the disc's centre.
    let last = vec2<i32>(i32(params.tiles_x) - 1, i32(params.tiles_y) - 1);
    let lo = clamp(vec2<i32>(floor((rect.xy - 0.5) / f32(VGC_TILE))), vec2<i32>(0), last);
    let hi = clamp(vec2<i32>(floor((rect.zw + 0.5) / f32(VGC_TILE))), vec2<i32>(0), last);
    var g = 1.0;
    for (var y = lo.y; y <= hi.y; y++) {
        for (var x = lo.x; x <= hi.x; x++) {
            g = max(g, tile_scale_of(u32(y) * params.tiles_x + u32(x)));
        }
    }
    return g;
}

fn finer_page(g: ptr<function, VgGroupRef>, i: u32) -> u32 {
    return ((*g).finer_pages[i >> 1u] >> (16u * (i & 1u))) & 0xffffu;
}

// Whether every cluster of group `gref` is refined and all of what they were
// simplified from is resident: `try_cluster` would draw none. `c` is one of them:
// they share the parent's sphere, which holds their own, so each has at least
// `min_self_error` as seen from its far side. In a level's cross-fade they still
// draw some pixels, up to the end of the band. Asks for the finer pages as the
// clusters would.
fn group_too_coarse(gref: VgGroupRef, c: VgCluster, ic: InstCtx) -> bool {
    // (Root clusters share no sphere.)
    if !(gref.min_self_error > 0.0) || c.parent_error >= INF_ERR { return false; }
    let err = gref.min_self_error * (ic.err_scale * ic.scale);
    let sphere = error_sphere(ic, c.parent_sphere);
    let b = bound_sphere(sphere.xyz, sphere.w);
    let px = proj_err(err, b.c, -b.r);
    if !(px > ic.tau) { return false; }
    let tau = ic.tau * tile_scale_within(b);
    if !(px > tau * (1.0 + params.level_fade)) { return false; }
    var g = gref;
    let base = vg_page_base(ic.asset);
    for (var i = 0u; i < 2u * VG_FINER_PAGE_WORDS; i++) {
        let page = finer_page(&g, i);
        if page == VG_NO_FINER_PAGE { break; }
        if !vg_page_resident(base + page) { return false; }
    }
    let asks = may_ask_within(b, ic);
    let ratio = proj_err(err, b.c, b.r) / tau;
    for (var i = 0u; i < 2u * VG_FINER_PAGE_WORDS; i++) {
        let page = finer_page(&g, i);
        if page == VG_NO_FINER_PAGE { break; }
        if asks { vg_want_page(base + page, ratio); } else { vg_leave_page_out(base + page); }
    }
    return true;
}

// `gidx` is an asset-local group-ref index.
// `ratio`: the error on screen without the group, over tau; what its page is
// worth. A group reached only through the hysteresis band of the entry test (at
// most 1) is drawn when its page is resident but never requested (that is the
// prefetch band's job).
fn do_group(inst: u32, gidx: u32, ic: InstCtx, ratio: f32) {
    let g = vg_group_refs[vg_group_ref_base(ic.asset) + gidx];
    let page = vg_global_page(ic.asset, g);
    if ratio <= 1.0 && !vg_page_resident(page) { return; }
    let slot = vg_use_page(page, ratio);
    if slot == VG_PAGE_NOT_RESIDENT { return; }
    let first = g.first_cluster_count & 0xffffu;
    let count = g.first_cluster_count >> 16u;
    // The clusters of a group share their parent's sphere and error, so whether
    // the parent is refined is one answer for all of them: where it is not, none
    // is drawn and none becomes a job. (Root clusters have an infinite parent
    // error and spheres of their own: always refined.) A forced level draws
    // whatever the errors say.
    // Where every cluster is itself refined, none is drawn either.
    if forced_level_of(ic.flags) == 0u {
        let c = vg_load_cluster(slot, first);
        if !parent_refines(c, ic) { return; }
        if group_too_coarse(g, c, ic) {
            stat_add(VGC_STAT_CULLED_SSE);
            return;
        }
    }
    // Each cluster becomes its own job on the workgroup stack, so the 64
    // threads of the next wave test 64 clusters instead of this thread looping
    // over the group while the other 63 wait at the wave's barrier. The group
    // is reserved whole and only while it fits (compare-exchange), so the
    // deque never passes `STACK_CAP` on its account and later pushes are not
    // forced out to the phase queue. A group that does not fit is tested here.
    let bot = wg_bot;
    var base = atomicLoad(&wg_top);
    var reserved = false;
    loop {
        if base - bot + count > STACK_CAP { break; }
        let r = atomicCompareExchangeWeak(&wg_top, base, base + count);
        if r.exchanged {
            reserved = true;
            break;
        }
        base = r.old_value;
    }
    for (var i = 0u; i < count; i++) {
        let cs = (slot << VG_PAGE_CLUSTER_SHIFT) | (first + i);
        if reserved {
            wg_stack[(base + i) & STACK_MASK] = vec2<u32>(inst, (2u << 30u) | cs);
        } else {
            try_cluster(inst, cs, ic);
        }
    }
}

// ── Job kinds ──────────────────────────────────────────────────────────────

fn job_gcbvh(job: vec2<u32>) {
    let idx = job.y & 0x3fffffffu;
    if idx >= vg_gcbvh_header.node_count { return; }
    let n = vg_gcbvh_nodes[idx];
    let b = bound_aabb(n.bmin, n.bmax);
    if !bound_in_frustum(b) {
        stat_add(VGC_STAT_CULLED_FRUSTUM);
        return;
    }
    let key = job_key(job.x, job);
    let pol = occlusion_policy(key, b, 0u);
    if pol == POLICY_DEFER && defer_job(job) { return; }
    if pol == POLICY_DROP { stat_add(VGC_STAT_CULLED_OCCLUSION); return; }
    history_mark(key);
    if vg_bvh_is_leaf(n) {
        let count = vg_bvh_leaf_count(n);
        let first = vg_bvh_leaf_first(n);
        for (var i = 0u; i < count; i++) {
            // Leaf items are rows of `vg_instances` through the items table.
            let inst = vg_gcbvh_items[first + i];
            if inst < params.instance_count {
                push_job(vec2<u32>(inst, 3u << 30u));
            }
        }
    } else {
        push_job(vec2<u32>(0u, vg_bvh_child(n, 0u)));
        push_job(vec2<u32>(0u, vg_bvh_child(n, 1u)));
    }
}

// Whole-asset early-out. The GPU view of the asset header holds up to three
// hierarchy leaves (group ref + 1, 0 = unused) that contain every root cluster
// (`helio_vg_format::gpu_header`; none stored = no early-out).
// When their pages are resident and every root cluster already projects under
// tau, the cut is exactly the root clusters (errors and nested spheres are
// monotone up the DAG: the property the per-node `max_parent_error` pruning
// also relies on), so they are tested directly and the hierarchy walk is
// skipped. Returns false to walk normally.
fn root_leaf_ok(inst_ctx: InstCtx, leaf1: u32) -> bool {
    if leaf1 == 0u { return true; }
    let g = vg_group_refs[vg_group_ref_base(inst_ctx.asset) + leaf1 - 1u];
    let slot = vg_page_slot(vg_global_page(inst_ctx.asset, g));
    if slot == VG_PAGE_NOT_RESIDENT { return false; }
    let first = g.first_cluster_count & 0xffffu;
    let count = g.first_cluster_count >> 16u;
    let k = inst_ctx.err_scale * inst_ctx.scale;
    for (var i = 0u; i < count; i++) {
        let c = vg_load_cluster(slot, first + i);
        let sphere = error_sphere(inst_ctx, c.sphere);
        if proj_err(c.self_error * k, sphere.xyz, sphere.w) > inst_ctx.tau * params.tau_hold { return false; }
    }
    return true;
}

fn try_root_shortcut(inst: u32, hdr: VgAssetHeader, ic: InstCtx) -> bool {
    if (params.flags & VGC_FLAG_NO_ROOT_SHORTCUT) != 0u { return false; }
    // Root leaves live in the header words no shader otherwise reads.
    let l0 = hdr.cluster_count;
    let l1 = hdr.root_page_count;
    let l2 = hdr.flags;
    if l0 == 0u { return false; }
    if forced_level_of(ic.flags) != 0u { return false; }
    if !root_leaf_ok(ic, l0) || !root_leaf_ok(ic, l1) || !root_leaf_ok(ic, l2) { return false; }
    stat_add(VGC_STAT_ROOT_SHORTCUT);
    do_group(inst, l0 - 1u, ic, HUGE_PX);
    if l1 != 0u { do_group(inst, l1 - 1u, ic, HUGE_PX); }
    if l2 != 0u { do_group(inst, l2 - 1u, ic, HUGE_PX); }
    return true;
}

// Whether a ready impostor draws the instance with these flags and bounds (its
// object row's) in this view instead (the impostor cull asks the same function
// of the same bounds).
fn impostor_draws(flags: u32, center: vec3<f32>, radius: f32) -> bool {
    if (flags & VG_INST_IMPOSTOR) == 0u {
        return false;
    }
    return mesh_impostor_takes(cameras[0], center, radius,
        f32(params.screen_height), params.impostor_switch);
}

// The smallest sphere holding `a` and `b`; an `a` of negative radius is no
// sphere yet. `VGC_SPHERE_UNION_SLACK` covers the rounding of the radius and
// `VGC_SPHERE_UNION_CENTRE_SLACK` that of the centre, which grows with its
// distance from the origin, so the union never ends inside a sphere it was made
// from. Mirrors `reference::sphere_union`.
fn sphere_union(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    if a.w < 0.0 { return b; }
    let d = distance(a.xyz, b.xyz);
    if d + b.w <= a.w { return a; }
    if d + a.w <= b.w { return b; }
    let r = (d + a.w + b.w) * 0.5;
    let centre_slack = max(length(a.xyz), length(b.xyz)) * VGC_SPHERE_UNION_CENTRE_SLACK;
    return vec4<f32>(a.xyz + (b.xyz - a.xyz) * ((r - a.w) / d), r * VGC_SPHERE_UNION_SLACK + centre_slack);
}

// The sphere of a whole instance, in its asset's space: it holds the spheres of
// its root node's children (`root` a global node index). A negative radius: the
// node has no child.
fn instance_bound(root: u32) -> vec4<f32> {
    var s = vec4<f32>(0.0, 0.0, 0.0, -1.0);
    for (var i = 0u; i < 4u; i++) {
        if vg_nodes[root].children[i] != VG_NODE_INVALID {
            s = sphere_union(s, vg_nodes[root].spheres[i]);
        }
    }
    return s;
}

// The box of child `slot` of node `node`, placed by `m`: it holds what every
// cluster below draws, where the clusters are drawn as `m` places them (not
// the enlarged parts of a composed instance).
fn node_box(node: u32, slot: u32, m: mat4x4<f32>) -> VgBound {
    let b = vg_nodes[node].boxes[slot];
    return bound_cluster(VgClusterBounds(vec3<f32>(b[0], b[1], b[2]), 0.0, vec3<f32>(b[3], b[4], b[5])), m, 0.0);
}

// The box of a whole instance placed by `m`: of its root node's children.
fn instance_box(root: u32, m: mat4x4<f32>) -> VgBound {
    var lo = vec3<f32>(3.0e38);
    var hi = vec3<f32>(-3.0e38);
    for (var i = 0u; i < 4u; i++) {
        if vg_nodes[root].children[i] != VG_NODE_INVALID {
            let b = vg_nodes[root].boxes[i];
            let c = vec3<f32>(b[0], b[1], b[2]);
            let h = vec3<f32>(b[3], b[4], b[5]);
            lo = min(lo, c - h);
            hi = max(hi, c + h);
        }
    }
    return bound_cluster(VgClusterBounds((lo + hi) * 0.5, 0.0, (hi - lo) * 0.5), m, 0.0);
}

// `VGC_PLANT_ONLY`: what a plant's sphere (`stored_sphere`: radius `max(radius, height / 2)`) is grown
// by to hold the cylinder of that radius and half height, and the pixels past it that thinned and
// enlarged parts may reach (the composer allows placements the same).
const PLANT_REACH: f32 = 1.41422;
const PLANT_GROWTH_PX: f32 = 8.0;
// What a lean adds to that, over the sphere's radius: a plant leans at most 0.08 m a metre
// (`STORED_SWAY_MAX_LEAN`) and is at most two radii high.
const PLANT_LEAN_REACH: f32 = 0.16;

// The instance job: everything decided once an instance. It reads the
// instance's first object row (the only job that does), tests the instance's
// whole bound, and writes the context its hierarchy and cluster jobs read.
//
// The whole-instance tests reject before any node or root cluster is loaded:
// * frustum: the bound holds everything the instance draws;
// * size: an instance that is not composed and narrower on screen than
//   `min_instance_px` at its nearest point draws nothing (what it could add to
//   the image is under that many pixels). A composed instance is one piece of
//   a plant whose small parts the part rules thin and enlarge to keep the
//   plant's coverage, so it is never dropped for its own size;
// * occlusion: the phase's policy, as for any job (an instance deferred by the
//   early phase runs this job again in the late one).
fn job_instance(job: vec2<u32>) {
    let id = job.x;
    if id >= params.instance_count || id >= arrayLength(&vg_contexts) { return; }
    let inst = vg_instances[id];
    if (inst.flags & VG_INST_ENABLED) == 0u { return; }
    let row = vgc_object(inst, 0u);
    if id < vg_seed.first &&
        !helio_camera_sees_space(cameras[0], instance_coordinate_space(row.flags)) {
        return;
    }
    if inst.asset_slot >= arrayLength(&vg_asset_headers) { return; }
    // Not VG-active until the root pages are resident: draw nothing (the
    // derivation keeps such instances on the classic path).
    let composed = vg_inst_composed(inst);
    let counted = report_on() && composed;
    if !vg_asset_ready(inst.asset_slot) {
        if counted { report_add(VGC_RP_INSTANCES_NOT_READY, 1u); }
        return;
    }
    let b = row.bounds;
    if impostor_draws(inst.flags, vec3<f32>(b[0], b[1], b[2]), b[3]) {
        if counted { report_add(VGC_RP_INSTANCES_IMPOSTOR, 1u); }
        return;
    }
    let hdr = vg_asset_headers[inst.asset_slot];
    if hdr.node_count == 0u { return; }
    let root = vg_node_base(inst.asset_slot) + hdr.root_node;
    let row_ctx = ctx_resolve(inst, row);
    let ic = ctx_unpack(id, row_ctx);

    let bound = instance_bound(root);
    if bound.w >= 0.0 {
        let sphere = error_sphere(ic, bound);
        var cw = sphere.xyz;
        var rw = sphere.w;
        if VGC_PLANT_ONLY && composed && b[3] > 0.0 {
            // The plant's sphere (its row's bounds): grown to hold the plant's box (radius and half
            // height both at the sphere's radius) and what the thinning may enlarge its parts by.
            cw = vec3<f32>(b[0], b[1], b[2]);
            rw = b[3] * (PLANT_REACH + select(0.0, PLANT_LEAN_REACH, (inst.flags & VG_INST_SWAYS) != 0u));
            rw = rw + PLANT_GROWTH_PX / max(proj_err(1.0, cw, rw), 1.0e-6);
        }
        var whole: VgBound;
        if composed || inst_skinned(ic.flags) {
            whole = bound_sphere(cw, rw);
        } else {
            whole = instance_box(root, ic.m);
        }
        if !bound_in_frustum(whole) {
            stat_add(VGC_STAT_CULLED_FRUSTUM);
            statx_add(VGC_STATX_INSTANCES_FRUSTUM);
            return;
        }
        // `proj_err(1, ..)`: pixels a unit covers at the sphere's nearest depth.
        if !composed && 2.0 * rw * proj_err(1.0, cw, rw) < params.min_instance_px {
            statx_add(VGC_STATX_INSTANCES_SMALL);
            return;
        }
        let key = job_key(ic.key, job);
        let pol = occlusion_policy(key, whole, ic.flags);
        if pol == POLICY_DEFER && defer_job(job) { return; }
        if pol == POLICY_DROP {
            stat_add(VGC_STAT_CULLED_OCCLUSION);
            statx_add(VGC_STATX_INSTANCES_OCCLUDED);
            return;
        }
        history_mark(key);
    }
    // Written before any job below the instance is pushed, so each of them
    // finds it (in this phase or, deferred, in the late one).
    vg_contexts[id] = row_ctx;
    statx_add(VGC_STATX_INSTANCES_WALKED);
    if counted { report_add(VGC_RP_INSTANCES_WALKED, 1u); }
    if try_root_shortcut(id, hdr, ic) { return; }
    let children = vg_nodes[root].children;
    for (var s = 0u; s < 4u; s++) {
        if children[s] != VG_NODE_INVALID {
            push_job(vec2<u32>(id, (1u << 30u) | (root << 2u) | s));
        }
    }
}

fn job_asset_item(job: vec2<u32>) {
    let ic = ctx_load(job.x);
    if (ic.flags & VG_INST_ENABLED) == 0u { return; }
    let payload = job.y & 0x3fffffffu;
    let parent = payload >> 2u;     // global node index
    let slot = payload & 3u;
    let child = vg_nodes[parent].children[slot];
    if child == VG_NODE_INVALID { return; }
    let sph = vg_nodes[parent].spheres[slot];
    let sphere = error_sphere(ic, sph);
    let cw = sphere.xyz;
    let rw = sphere.w;
    // Enter only while something below may still need drawing, against the
    // smallest threshold a group below may be held at (hysteresis).
    let mpe = vg_nodes[parent].max_parent_error[slot];
    let mpe_px = proj_err(mpe * ic.err_scale * ic.scale, cw, rw);
    // `tile_scale_min` is >= 1: at the unscaled threshold the node is pruned
    // whatever the valve says, so the footprint is only read above it.
    let hold_px = ic.tau * params.tau_hold;
    let forced = forced_level_of(ic.flags) != 0u;
    if !forced && (mpe_px <= hold_px || mpe_px <= hold_px * tile_scale_min(cw, rw)) {
        stat_add(VGC_STAT_CULLED_SSE);
        return;
    }
    // (A node's box is that of the rest pose: a skinned instance's job tested the whole of
    // it, and its clusters are tested as its pose has them.)
    if !(VGC_PLANT_ONLY && (ic.flags & VG_INST_COMPOSED) != 0u) && !inst_skinned(ic.flags) {
        // The parts of a composed instance are enlarged by an amount only its
        // clusters know, so there the sphere, much the larger, stands in.
        var bound: VgBound;
        if (ic.flags & VG_INST_COMPOSED) != 0u {
            bound = bound_sphere(cw, rw);
        } else {
            bound = node_box(parent, slot, ic.m);
        }
        if !bound_in_frustum(bound) {
            stat_add(VGC_STAT_CULLED_FRUSTUM);
            return;
        }
        let key = job_key(ic.key, job);
        let pol = occlusion_policy(key, bound, ic.flags);
        if pol == POLICY_DEFER && defer_job(job) { return; }
        if pol == POLICY_DROP { stat_add(VGC_STAT_CULLED_OCCLUSION); return; }
        history_mark(key);
    }
    if (child & VG_NODE_LEAF_BIT) != 0u {
        do_group(job.x, child & ~VG_NODE_LEAF_BIT, ic, select(mpe_px / ic.tau, HUGE_PX, forced));
    } else {
        let gchild = vg_node_base(ic.asset) + child;
        let kids = vg_nodes[gchild].children;
        for (var s = 0u; s < 4u; s++) {
            if kids[s] != VG_NODE_INVALID {
                push_job(vec2<u32>(job.x, (1u << 30u) | (gchild << 2u) | s));
            }
        }
    }
}

fn job_cluster(job: vec2<u32>) {
    let ic = ctx_load(job.x);
    if (ic.flags & VG_INST_ENABLED) == 0u { return; }
    try_cluster(job.x, job.y & 0x3fffffffu, ic);
}

fn process_job(job: vec2<u32>) {
    stat_add(VGC_STAT_JOBS);
    switch job.y >> 30u {
        case 0u: { job_gcbvh(job); }
        case 1u: { job_asset_item(job); }
        case 2u: { job_cluster(job); }
        default: { job_instance(job); }
    }
}

// ── Entry points ───────────────────────────────────────────────────────────

// ── Tile pass ───────────────────────────────────────────────────────────────
// One thread per 16x16 tile, before traversal: turns last frame's emitted-triangle
// estimate into the overdraw valve's scale for this frame and clears the estimate.
//
// The valve is a slow integrator with a dead band: a tile over
// `tile_limit * (1 + VGC_TILE_BAND)` triangles per covered pixel coarsens by
// `VGC_TILE_STEP_UP` per frame (up to `VGC_TILE_SCALE_MAX`), a tile under
// `tile_limit / (1 + VGC_TILE_BAND)` relaxes by `VGC_TILE_STEP_DOWN`, and in
// between it holds.
//
// The cut is discrete: one group swapping can move a tile's density across the
// whole band (a cliff), and then no scale puts the tile inside it, so the law
// alone cycles (coarsen, fall under the band, relax, climb over it). A
// coarsening step cannot cross the band on a continuous density (see
// `TILE_STEP_UP`), so a tile that falls under the band right after one has
// found a cliff: it parks at that scale (`VGC_TW_PARK` = the density it parked
// at) and holds while its density stays within the band's ratio of that. A
// content change (camera, streaming, edits) beyond it releases the park.
@compute @workgroup_size(64)
fn cs_tiles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if t >= params.tiles_x * params.tiles_y { return; }
    let tris = f32(atomicExchange(&state[tile_word(t, VGC_TW_TRIANGLES)], 0u)) / VGC_TILE_FIXED;
    let area = f32(atomicExchange(&state[tile_word(t, VGC_TW_AREA)], 0u)) / VGC_TILE_FIXED;
    var g = max(bitcast<f32>(atomicLoad(&state[tile_word(t, VGC_TW_SCALE)])), 1.0);
    var park = bitcast<f32>(atomicLoad(&state[tile_word(t, VGC_TW_PARK)]));
    let last = atomicLoad(&state[tile_word(t, VGC_TW_STEP)]);
    var step = VGC_TILE_STEP_HOLD;
    if params.tile_limit > 0.0 {
        let d = tris / max(min(area, f32(VGC_TILE * VGC_TILE)), 1.0);
        let hi = params.tile_limit * (1.0 + VGC_TILE_BAND);
        let lo = params.tile_limit / (1.0 + VGC_TILE_BAND);
        if park > 0.0 && (d > hi || d > park * (1.0 + VGC_TILE_BAND) || d < park / (1.0 + VGC_TILE_BAND)) {
            park = 0.0;
        }
        if park > 0.0 {
            // Parked: hold.
        } else if d > hi {
            g = min(g * VGC_TILE_STEP_UP, VGC_TILE_SCALE_MAX);
            step = VGC_TILE_STEP_COARSEN;
        } else if d < lo && last == VGC_TILE_STEP_COARSEN {
            park = max(d, 1.0e-6);
        } else if d < lo {
            g = max(g * VGC_TILE_STEP_DOWN, 1.0);
            step = VGC_TILE_STEP_RELAX;
        }
    } else {
        g = 1.0;
        park = 0.0;
    }
    atomicStore(&state[tile_word(t, VGC_TW_SCALE)], bitcast<u32>(g));
    atomicStore(&state[tile_word(t, VGC_TW_PARK)], bitcast<u32>(park));
    atomicStore(&state[tile_word(t, VGC_TW_STEP)], step);
}

// The levels of the instance tree the traversal starts below: a path a thread
// (`WG` = 1 << 6). The smallest queue holds them all (256 entries, `VgCullCore`).
const START_LEVELS: u32 = 6u;
var<workgroup> wg_started: atomic<u32>;

// Frame start: the traversal starts from the instance tree, if the run has one,
// and from every live seeded instance (a spatial query's result). The seeded
// ones are already in place: the queue starts with that many slots taken, which
// stand for the rows themselves (`queue_seeds`), so nothing is written or
// reserved an instance and its first read is its own job's. A disabled row's job
// ends at its flags.
//
// The rows are the ones live this frame (`vg_seed.live`: what the instances'
// producer wrote, never the buffer's capacity). A row past them is not read: it
// may hold another frame's instance.
//
// Of the tree it queues the nodes `START_LEVELS` below the root, untested, one a
// thread, and the leaves above them. A wave tests 64 jobs as fast as one, so
// starting from the root would spend that many waves of the whole dispatch on
// finding work for the first workgroup alone.
@compute @workgroup_size(64)
fn cs_seed(@builtin(local_invocation_index) lid: u32) {
    if params.mode == VGC_MODE_OFF { return; }
    if lid == 0u { atomicStore(&wg_started, 0u); }
    workgroupBarrier();
    let seeds = queue_seeds(0u);
    if vg_gcbvh_header.node_count != 0u && vg_gcbvh_header.root_node != VG_BVH_INVALID && vg_seed.first != 0u {
        var node = vg_gcbvh_header.root_node;
        // The thread's path, a child a bit. A leaf above the last level is met by several
        // threads: it belongs to the one with no bits left.
        var path = lid;
        for (var level = 0u; level < START_LEVELS; level++) {
            let n = vg_gcbvh_nodes[node];
            if vg_bvh_is_leaf(n) { break; }
            node = vg_bvh_child(n, path & 1u);
            path >>= 1u;
        }
        if path == 0u { queue_put(0u, seeds + atomicAdd(&wg_started, 1u), vec2<u32>(0u, node)); }
    }
    workgroupBarrier();
    if lid == 0u {
        let n = seeds + atomicLoad(&wg_started);
        atomicStore(&state[VGC_ST_Q_TAIL], n);
        atomicStore(&state[VGC_ST_Q_AVAIL], n);
        atomicStore(&state[VGC_ST_OUTSTANDING], n);
    }
}

// One thread, late phase start: the early phase's deferred jobs (queue 1) are
// the late phase's queued work. A tail past the capacity (deferrals that found
// the queue full and were processed early) is clamped and kept as the peak.
@compute @workgroup_size(1)
fn cs_phase_init() {
    let raw = atomicLoad(&state[VGC_ST_Q_TAIL + 1u]);
    let n = min(raw, params.queue_capacity);
    atomicMax(&state[VGC_ST_STATS + VGC_STAT_PEAK_QUEUE], raw);
    atomicStore(&state[VGC_ST_Q_TAIL + 1u], n);
    atomicStore(&state[VGC_ST_Q_HEAD + 1u], 0u);
    atomicStore(&state[VGC_ST_Q_AVAIL + 1u], n);
    atomicStore(&state[VGC_ST_OUTSTANDING], n);
}

// Jobs the phase queue is kept stocked with, a workgroup: loaded workgroups
// share while it holds fewer. Most jobs are single clusters with nothing below
// them, so a claim of one (a stock of one a workgroup) runs a whole wave for
// one test; a claim is backlog / workgroups, so this is also about how many
// jobs an idle workgroup gets when work is scarce.
const SHARE_STOCK: u32 = 32u;

// Thread 0's plan for the next wave (see `Wave`). `holding` says this
// workgroup is counted in `outstanding` (it holds work); `idle` and `worked`
// count the waves it has waited and worked in this dispatch.
fn wave_plan(q: u32, holding: ptr<function, bool>, idle: ptr<function, u32>, worked: ptr<function, u32>) -> Wave {
    var w = Wave(3u, 0u, 0u, 0u, 0u, 0u);
    // No scene comes near this many: jobs that lead back to themselves (a
    // broken hierarchy) would never end. What it holds is lost, and stays in
    // `outstanding` for `cs_finalize` to report.
    if *worked >= VGC_WAVE_MAX {
        w.mode = 0u;
        spin_cut();
        return w;
    }
    let bot = wg_bot;
    let size = min(atomicLoad(&wg_top) - bot, STACK_CAP);
    let unwritten = atomicExchange(&wg_unwritten, 0u);
    if size > 0u {
        *worked += 1u;
        // Work sharing: while the queue is short of its stock (some workgroups
        // may be starving), give away what exceeds one wave, no more than is
        // missing, from the deque bottom: the oldest, coarsest jobs, whose
        // subtrees are the largest. All of it: what this workgroup keeps beyond
        // its next wave runs a wave later at the earliest, and any workgroup
        // without work runs it sooner.
        if size > WG + 1u {
            let stock = params.max_groups * SHARE_STOCK;
            let backlog = queue_backlog(q);
            if backlog < stock {
                let dst = queue_reserve(q, min(size - WG, stock - backlog));
                w.share_n = dst.y;
                w.share_src = bot;
                w.share_dst = dst.x;
            }
        }
        let take = min(size - w.share_n, WG);
        let top = bot + size - take;
        atomicStore(&wg_top, top);
        w.mode = 1u;
        w.n = take;
        w.base = top;
        return w;
    }
    // Claimed jobs still being written: this workgroup holds them, so it asks
    // again before it claims more or leaves.
    if unwritten > 0u {
        *idle += 1u;
        if *idle >= VGC_WAVE_MAX {
            atomicSub(&state[VGC_ST_OUTSTANDING], 1u);
            atomicAdd(&state[VGC_ST_STATS + VGC_STAT_JOB_OVERFLOW], unwritten);
            spin_cut();
            w.mode = 0u;
        }
        return w;
    }
    let backlog = queue_backlog(q);
    if !*holding {
        if backlog == 0u {
            if atomicLoad(&state[VGC_ST_OUTSTANDING]) == 0u {
                w.mode = 0u;
                return w;
            }
            *idle += 1u;
            // Only a group holding nothing ever stops here, so giving up
            // loses parallelism, never work (a guard against a hang).
            if *idle >= VGC_WAVE_MAX {
                w.mode = 0u;
                spin_cut();
            }
            return w;
        }
        // Counted before claiming, so `outstanding` cannot read 0 while the
        // claimed jobs are in flight.
        atomicAdd(&state[VGC_ST_OUTSTANDING], 1u);
        *holding = true;
    }
    var c = vec2<u32>(0u, 0u);
    if backlog > 0u { c = queue_claim(q, backlog); }
    if c.y > 0u {
        atomicSub(&state[VGC_ST_OUTSTANDING], c.y);
        *worked += 1u;
        w.mode = 2u;
        w.n = c.y;
        w.base = c.x;
    } else {
        atomicSub(&state[VGC_ST_OUTSTANDING], 1u);
        *holding = false;
    }
    return w;
}

// The traversal of one phase, in a single persistent dispatch: each workgroup
// pops waves of up to 64 jobs from its local deque, depth-first, takes jobs
// from the phase queue when the deque is empty, shares the bottom of its deque
// when the queue runs low, and exits when `outstanding` reaches 0. Nothing
// depends on the dispatch size: a workgroup that starts late finds the work
// done, and a waiting one only waits on running ones.
//
// The barriers run every iteration and only the work is predicated: FXC (the
// only compiler on Windows on ARM, which has no DXC) rejects a barrier inside
// a branch it cannot prove uniform, and after the data-dependent `break` it
// can prove nothing. The wave's emissions ride on the same barriers: bin slots
// are reserved (one global atomic per bin) after the jobs ran, written in the
// next section, and the tile table flushed and the staging reset in the last,
// before the next wave can emit.
@compute @workgroup_size(64)
fn cs_traverse(@builtin(local_invocation_index) lid: u32) {
    if lid < 5u {
        wg_planes[lid] = frustum_plane(lid, 1.0);
        wg_ask_planes[lid] = frustum_plane(lid, 1.0 + 2.0 * max(params.ask_margin, 0.0));
    }
    if lid == 0u {
        atomicStore(&wg_top, 0u);
        wg_bot = 0u;
        atomicStore(&wg_unwritten, 0u);
        atomicStore(&wg_emit_n, 0u);
    }
    if lid < VGC_BIN_COUNT { atomicStore(&wg_bin_n[lid], 0u); }
    if lid < TILE_SLOTS {
        atomicStore(&wg_tile_key[lid], TILE_EMPTY);
        atomicStore(&wg_tile_tris[lid], 0u);
        atomicStore(&wg_tile_area[lid], 0u);
    }
    let q = rp.phase;
    var holding = false;
    var idle = 0u;
    var worked = 0u;
    // The queue slot this thread has taken and not read yet.
    var slot = NO_SLOT;
    loop {
        if lid == 0u { wg_wave = wave_plan(q, &holding, &idle, &worked); }
        let w = workgroupUniformLoad(&wg_wave);
        if w.mode == 0u { break; }
        // The shared jobs leave the deque bottom before any push this wave
        // (pushes are bounded by the old `wg_bot`, so they cannot reach them).
        for (var i = lid; i < w.share_n; i += WG) {
            queue_put(q, w.share_dst + i, wg_stack[(w.share_src + i) & STACK_MASK]);
        }
        var job = NO_JOB;
        if lid < w.n {
            if w.mode == 1u {
                job = wg_stack[(w.base + lid) & STACK_MASK];
            } else {
                slot = w.base + lid;
            }
        }
        // Pops are read before any push may reuse the slots, and the shared jobs
        // are written before they are offered.
        workgroupBarrier();
        if lid == 0u && w.share_n > 0u { queue_offer(q, w.share_n); }
        if slot != NO_SLOT {
            let taken = queue_take(q, slot);
            if taken.y == NO_JOB.y {
                atomicAdd(&wg_unwritten, 1u);
            } else {
                slot = NO_SLOT;
                // A thread that popped a job this wave leaves the taken one for the next.
                if job.y == NO_JOB.y { job = taken; } else { push_job(taken); }
            }
        }
        if job.y != NO_JOB.y { process_job(job); }
        workgroupBarrier();
        if lid < VGC_BIN_COUNT { emit_reserve(lid); }
        if lid == 0u { wg_bot += w.share_n; }
        workgroupBarrier();
        emit_commit(lid);
        workgroupBarrier();
        if lid == 0u { atomicStore(&wg_emit_n, 0u); }
        if lid < VGC_BIN_COUNT { atomicStore(&wg_bin_n[lid], 0u); }
        if lid < TILE_SLOTS { tile_flush(lid); }
    }
    if lid == 0u && (params.flags & VGC_FLAG_STATS) != 0u && rp.phase == 0u {
        p_statx[VGC_STATX_WAVES_WORKED] = worked;
        p_statx[VGC_STATX_WAVES_IDLE] = idle;
        atomicMax(&state[VGC_ST_STATX + VGC_STATX_WAVES_LONGEST], worked + idle);
    }
    stats_flush();
}

// One thread per phase end: clamp counts, publish ranges and indirect args.
@compute @workgroup_size(1)
fn cs_finalize() {
    let cap = params.bin_capacity;
    let phase = rp.phase;
    // Work still counted at the end was abandoned by the spin guards (an
    // invariant broke): report it as lost.
    let left = atomicLoad(&state[VGC_ST_OUTSTANDING]);
    if left > 0u {
        atomicAdd(&state[VGC_ST_STATS + VGC_STAT_JOB_OVERFLOW], left);
        atomicStore(&state[VGC_ST_OUTSTANDING], 0u);
    }
    let args = VGC_ST_ARGS + phase * VGC_ARGS_PHASE_WORDS;
    let rng = VGC_ST_RANGES + phase * VGC_BIN_COUNT * 2u;
    for (var b = 0u; b < VGC_BIN_COUNT; b++) {
        let raw = min(atomicLoad(&state[VGC_ST_BINS + b]), cap);
        var skip = 0u;
        var c = raw;
        if phase == 0u {
            atomicStore(&state[VGC_ST_PHASE1 + b], raw);
        } else {
            skip = min(atomicLoad(&state[VGC_ST_PHASE1 + b]), raw);
            c = raw - skip;
        }
        let first = b * cap + skip;
        atomicStore(&state[rng + b * 2u], first);
        atomicStore(&state[rng + b * 2u + 1u], c);
        if b < VGC_BIN_SW {
            atomicStore(&state[args + b * 4u], 96u * (b % VGC_HW_CLASSES + 1u));
            atomicStore(&state[args + b * 4u + 1u], c);
            atomicStore(&state[args + b * 4u + 2u], 0u);
            // first_instance 0: the raster reads the base from the range word (`range_offset`).
            atomicStore(&state[args + b * 4u + 3u], 0u);
        } else {
            let o = args + b * 4u;
            atomicStore(&state[o], min(c, VGC_SW_GROUP_WIDTH));
            atomicStore(&state[o + 1u], (c + VGC_SW_GROUP_WIDTH - 1u) / VGC_SW_GROUP_WIDTH);
            atomicStore(&state[o + 2u], 1u);
            atomicStore(&state[o + 3u], 0u);
        }
    }
}
