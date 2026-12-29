//! Hi-Z occlusion culling of the object batch, driven by the GPU.
//!
//! A workgroup handles one draw: it tests every instance the frustum test (`IndirectDispatchPass`)
//! left it against a depth pyramid, packs those that show, and leaves their number in the draw's
//! indirect record.
//!
//! `main` runs before anything is drawn, against last frame's depth. Where the graph has a second
//! test (`CullParams.two_pass`), what it hides is listed, and `recover` tests the list again against
//! the depth of what this frame has drawn by then. Without one, the pass runs `main` only when
//! nothing has moved since that depth was drawn.
//!use helio_prelude
//!use mesh_draw_rows

// ──────────────────────────────────────────────────────────────────────────────
// Bind group 0
// ──────────────────────────────────────────────────────────────────────────────

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;

struct CullParams {
    screen_width:       u32,
    screen_height:      u32,
    // Rows `draw_calls` holds. The indirect dispatch covers the live groups.
    draw_capacity:      u32,
    hiz_mip_count:      u32,
    // Baked PVS grid (helio-bake, published as `baked_pvs`); 0 = none.
    pvs_available:      u32,
    pvs_grid_x:         u32,
    pvs_grid_y:         u32,
    pvs_grid_z:         u32,
    pvs_min_x:          f32,
    pvs_min_y:          f32,
    pvs_min_z:          f32,
    pvs_cell_size:      f32,
    /// u32 words per source cell (the baker's u64 words × 2).
    pvs_words_per_cell: u32,
    // Whether what the pyramid hides is tested again, against this frame's depth (`recover`).
    two_pass:           u32,
    _pad1:              u32,
    _pad2:              u32,
}
@group(0) @binding(1) var<uniform> params: CullParams;

@group(0) @binding(2) var<storage, read> instances: array<GpuInstanceData>;

@group(0) @binding(3) var<storage, read> draw_calls: array<GpuDrawCall>;

@group(0) @binding(4) var hiz_tex:  texture_2d<f32>;
@group(0) @binding(5) var hiz_samp: sampler;

// Baked potentially-visible-set bitfield, the baker's u64 words as u32 pairs:
// bit `to` of source cell `from` is word `from * pvs_words_per_cell + to / 32`,
// bit `to % 32`. Set means "cell `to` may be visible from cell `from`".
@group(0) @binding(7) var<storage, read> pvs_bits: array<u32>;

// Indirect draw buffer as raw u32 array.
// DrawIndexedIndirect stride = 20 bytes = 5 × u32:
//   [i*5 + 0] index_count
//   [i*5 + 1] instance_count  ← we write 0 (occluded) or keep original value
//   [i*5 + 2] first_index
//   [i*5 + 3] base_vertex     (i32 reinterpreted as u32 for array access)
//   [i*5 + 4] first_instance
@group(0) @binding(6) var<storage, read_write> indirect: array<u32>;
// The frame's named stats (`helio_core::stats::FrameStats::buffer`), each
// counter's slot compiled in (`FrameStats::slot_constants`).
@group(0) @binding(9) var<storage, read_write> stats:   array<atomic<u32>>;
override STAT_BATCHES_OCCLUDED: u32;
override STAT_DRAWS: u32;
override STAT_DRAW_CALLS: u32;
override STAT_VERTICES: u32;
override STAT_INSTANCES: u32;

// Per-group compacted original instance slots surviving frustum culling
// (written by IndirectDispatchPass) and, after this pass, surviving BOTH
// frustum AND Hi-Z occlusion. Draw-consuming passes must read
// `compacted_indices_2`, not `compacted_indices` (frustum-only intermediate).
@group(0) @binding(10) var<storage, read>       compacted_indices:   array<u32>;
@group(0) @binding(11) var<storage, read_write> compacted_indices_2: array<u32>;

// Coordinate-space transforms (current frame). Slot 0 = identity. An
// instance's `bounds` center is authored pre-space (same frame as `model`),
// so it must be mapped through this before any occlusion test — mirrors the
// frustum-stage handling in indirect_dispatch.wgsl.
@group(0) @binding(12) var<storage, read> coordinate_spaces: array<mat4x4<f32>>;

// What last frame's pyramid hid, packed per group from its `first_instance` on, with their number as
// the group's instance count in `recovered`. `recover` leaves there the draw of those this frame's
// depth shows: they follow the group's others in `compacted_indices_2`.
@group(0) @binding(13) var<storage, read_write> rejected:  array<u32>;
@group(0) @binding(14) var<storage, read_write> recovered: array<u32>;

// One workgroup handles one draw-call group, cooperatively Hi-Z-testing only
// the instances that already survived frustum culling and re-compacting the
// survivors — mirrors IndirectDispatchPass's per-instance compaction so a
// group's final `instance_count` reflects real per-instance occlusion instead
// of an all-or-nothing "is the whole batch occluded" test.
var<workgroup> wg_counter: atomic<u32>;
var<workgroup> wg_rejected: atomic<u32>;

// Stats layout (shared with IndirectDispatchPass):
// 4: occlusion_culled  (we only write to slot 4)
// 7: shadow_occlusion_culled

// ──────────────────────────────────────────────────────────────────────────────
// Helpers
// ──────────────────────────────────────────────────────────────────────────────

// Interval projection contains every point of the sphere, including near
// and off-axis silhouettes. Dividing by center depth underestimates them.
fn ratio_interval(lo: f32, hi: f32, wlo: f32, whi: f32) -> vec2<f32> {
    return vec2<f32>(min(lo / wlo, lo / whi), max(hi / wlo, hi / whi));
}

/// Whether the pyramid hides `sphere` seen through `m`.
fn instance_hiz_occluded(sphere: vec4<f32>, m: mat4x4<f32>) -> bool {
    let center = sphere.xyz;
    let radius = sphere.w;
    if !(radius > 0.0) { return false; }
    let c = m * vec4<f32>(center, 1.0);
    let extent = radius * vec4<f32>(
        length(vec3<f32>(m[0].x, m[1].x, m[2].x)),
        length(vec3<f32>(m[0].y, m[1].y, m[2].y)),
        length(vec3<f32>(m[0].z, m[1].z, m[2].z)),
        length(vec3<f32>(m[0].w, m[1].w, m[2].w)));
    let wlo = c.w - extent.w;
    let whi = c.w + extent.w;
    if !(wlo > 1e-5) { return false; }
    let x = ratio_interval(c.x - extent.x, c.x + extent.x, wlo, whi);
    let y = ratio_interval(c.y - extent.y, c.y + extent.y, wlo, whi);
    let z = ratio_interval(c.z - extent.z, c.z + extent.z, wlo, whi);
    if x.y < -1.0 || x.x > 1.0 || y.y < -1.0 || y.x > 1.0 { return false; }
    // Reversed Z: maximum projected depth is the nearest surface point.
    let near_z = clamp(z.y, 0.0, 1.0);
    let size = vec2<i32>(textureDimensions(hiz_tex, 0));
    let screen = vec2<f32>(size);
    // The pixels it touches, two wider each way: subpixel jitter, and rounding at the rectangle's edges.
    let uv_lo = clamp(vec2<f32>(x.x * 0.5 + 0.5, 0.5 - y.y * 0.5), vec2<f32>(0.0), vec2<f32>(1.0));
    let uv_hi = clamp(vec2<f32>(x.y * 0.5 + 0.5, 0.5 - y.x * 0.5), vec2<f32>(0.0), vec2<f32>(1.0));
    let first = clamp(vec2<i32>(floor(uv_lo * screen)) - 2, vec2<i32>(0), size - 1);
    let last = clamp(vec2<i32>(floor(uv_hi * screen)) + 2, vec2<i32>(0), size - 1);
    // The finest level where they are two texels a side at most, so that the four taps below are all of
    // them: `span` <= 2^mip, or one level finer when the rectangle happens to line up with it. Addressed
    // by pixel: a level's size is rounded down and its last texel also covers the odd rest, so a texel is
    // not where its share of the screen says (`hiz_build.wgsl`, `reduce`).
    let span = u32(max(last.x - first.x, last.y - first.y));
    var mip = 0u;
    if span > 1u {
        mip = firstLeadingBit(span - 1u) + 1u;
        let finer = vec2<u32>(mip - 1u);
        if all((last >> finer) - (first >> finer) <= vec2<i32>(1)) { mip -= 1u; }
    }
    if mip >= params.hiz_mip_count { return false; }
    let end = max(size >> vec2<u32>(mip), vec2<i32>(1)) - 1;
    let lo = min(first >> vec2<u32>(mip), end);
    let hi = min(last >> vec2<u32>(mip), end);
    let d00 = textureLoad(hiz_tex, lo, i32(mip)).r;
    let d01 = textureLoad(hiz_tex, vec2<i32>(hi.x, lo.y), i32(mip)).r;
    let d10 = textureLoad(hiz_tex, vec2<i32>(lo.x, hi.y), i32(mip)).r;
    let d11 = textureLoad(hiz_tex, hi, i32(mip)).r;
    return helio_hiz_occludes(min(min(d00, d01), min(d10, d11)), near_z);
}

/// Largest cell block an instance's bounds may cover before the PVS test is
/// skipped (the instance is then kept, never culled on a guess).
const PVS_MAX_CELLS: i32 = 64;

/// Cell coordinates of `p` in the PVS grid (may be outside it).
fn pvs_cell_coords(p: vec3<f32>) -> vec3<i32> {
    let origin = vec3<f32>(params.pvs_min_x, params.pvs_min_y, params.pvs_min_z);
    return vec3<i32>(floor((p - origin) / params.pvs_cell_size));
}

fn pvs_grid() -> vec3<i32> {
    return vec3<i32>(i32(params.pvs_grid_x), i32(params.pvs_grid_y), i32(params.pvs_grid_z));
}

fn pvs_inside(c: vec3<i32>) -> bool {
    return all(c >= vec3<i32>(0)) && all(c < pvs_grid());
}

fn pvs_cell_index(c: vec3<i32>) -> u32 {
    let g = pvs_grid();
    return u32(c.x + c.y * g.x + c.z * g.x * g.y);
}

/// Whether cell `dst_cell` may be visible from cell `src_cell`. Out-of-range words
/// count as visible, matching `BakedPvsRef::is_visible`.
fn pvs_visible(src_cell: u32, dst_cell: u32) -> bool {
    let word = src_cell * params.pvs_words_per_cell + dst_cell / 32u;
    if word >= arrayLength(&pvs_bits) {
        return true;
    }
    return ((pvs_bits[word] >> (dst_cell % 32u)) & 1u) != 0u;
}

/// Test a single instance against the baked PVS (Helio#256). `sphere` is the
/// bounding sphere already mapped through the instance's coordinate space.
///
/// Occluded only when no cell the bounding sphere touches is potentially
/// visible from the camera's cell. Anything the grid cannot answer exactly
/// (camera or bounds outside it, bounds spanning too many cells) is visible.
fn instance_pvs_occluded(sphere: vec4<f32>, cam_pos: vec3<f32>) -> bool {
    let cam_cell = pvs_cell_coords(cam_pos);
    if !pvs_inside(cam_cell) {
        return false;
    }
    let src_cell = pvs_cell_index(cam_cell);
    let radius = max(sphere.w, 0.0);
    let lo = pvs_cell_coords(sphere.xyz - vec3<f32>(radius));
    let hi = pvs_cell_coords(sphere.xyz + vec3<f32>(radius));
    if !pvs_inside(lo) || !pvs_inside(hi) {
        return false;
    }
    let span = hi - lo + vec3<i32>(1);
    if span.x * span.y * span.z > PVS_MAX_CELLS {
        return false;
    }
    for (var z = lo.z; z <= hi.z; z++) {
        for (var y = lo.y; y <= hi.y; y++) {
            for (var x = lo.x; x <= hi.x; x++) {
                if pvs_visible(src_cell, pvs_cell_index(vec3<i32>(x, y, z))) {
                    return false;
                }
            }
        }
    }
    return true;
}

/// Whether an instance may be hidden at all: the opt-outs of the frustum stage hold here too, or an
/// object marked always visible still vanishes.
fn instance_may_hide(inst: GpuInstanceData) -> bool {
    return (inst.flags & (INSTANCE_FLAG_ALWAYS_VISIBLE | INSTANCE_FLAG_NO_OCCLUSION)) == 0u;
}

fn instance_sphere(inst: GpuInstanceData) -> vec4<f32> {
    return placed_sphere(coordinate_spaces[instance_coordinate_space(inst.flags)], inst.bounds);
}

/// The first test, against last frame's depth, seen as last frame saw it where what it hides is
/// tested again. What the baked set hides stays hidden.
@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = wg_id.x;
    let active_draw = idx < params.draw_capacity;
    let two_pass = params.two_pass != 0u;
    var visible_count = 0u;

    // Cooperatively Hi-Z-test only the instances that already survived
    // frustum culling (`visible_count` of them, packed in `compacted_indices`
    // starting at `dc.first_instance`), compacting survivors into
    // `compacted_indices_2` via a workgroup-shared atomic counter.
    //
    // Every invocation must reach the barrier below. Although `idx` and the
    // indirect count are uniform for a workgroup, FXC cannot prove uniformity
    // through storage-buffer reads and rejects a barrier reached after the old
    // early returns. Keep all draw-dependent work inside the branch instead.
    if active_draw {
        visible_count = indirect[idx * 5u + 1u];
        let first = draw_calls[idx].first_instance;
        let cam_pos = cameras[0].position_near.xyz;
        var seen_by = cameras[0].view_proj;
        if two_pass { seen_by = cameras[0].prev_view_proj; }
        for (var i = lid.x; i < visible_count; i += 64u) {
            let original_idx = compacted_indices[first + i];
            let inst = instances[original_idx];
            if instance_may_hide(inst) {
                let sphere = instance_sphere(inst);
                if params.pvs_available != 0u && instance_pvs_occluded(sphere, cam_pos) { continue; }
                if instance_hiz_occluded(sphere, seen_by) {
                    if two_pass { rejected[first + atomicAdd(&wg_rejected, 1u)] = original_idx; }
                    continue;
                }
            }
            compacted_indices_2[first + atomicAdd(&wg_counter, 1u)] = original_idx;
        }
    }

    workgroupBarrier();

    if lid.x == 0u && active_draw && visible_count > 0u {
        let final_count = atomicLoad(&wg_counter);
        indirect[idx * 5u + 1u] = final_count;
        if two_pass {
            recovered[idx * 5u] = indirect[idx * 5u];
            recovered[idx * 5u + 1u] = atomicLoad(&wg_rejected);
            recovered[idx * 5u + 2u] = indirect[idx * 5u + 2u];
            recovered[idx * 5u + 3u] = indirect[idx * 5u + 3u];
            recovered[idx * 5u + 4u] = indirect[idx * 5u + 4u] + final_count;
        }
        // Indirect dispatch counted this draw's `visible_count` instances;
        // what the Hi-Z test removed comes off, so the totals are what draws.
        let removed = visible_count - final_count;
        atomicSub(&stats[STAT_INSTANCES], removed);
        atomicSub(&stats[STAT_VERTICES], indirect[idx * 5u] * removed);
        if final_count == 0u {
            atomicAdd(&stats[STAT_BATCHES_OCCLUDED], 1u);
            atomicSub(&stats[STAT_DRAWS], 1u);
            atomicSub(&stats[STAT_DRAW_CALLS], 1u);
        }
    }
}

/// The second test, of what the first hid, against the depth this frame has so far.
@compute @workgroup_size(64, 1, 1)
fn recover(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = wg_id.x;
    let active_draw = idx < params.draw_capacity;
    var hidden = 0u;
    if active_draw {
        hidden = recovered[idx * 5u + 1u];
        let first = draw_calls[idx].first_instance;
        let after = first + indirect[idx * 5u + 1u];
        for (var i = lid.x; i < hidden; i += 64u) {
            let original_idx = rejected[first + i];
            if !instance_hiz_occluded(instance_sphere(instances[original_idx]), cameras[0].view_proj) {
                compacted_indices_2[after + atomicAdd(&wg_counter, 1u)] = original_idx;
            }
        }
    }

    // As in `main`, for FXC.
    workgroupBarrier();

    if lid.x == 0u && active_draw && hidden > 0u {
        let found = atomicLoad(&wg_counter);
        let before = indirect[idx * 5u + 1u];
        recovered[idx * 5u + 1u] = found;
        indirect[idx * 5u + 1u] = before + found;
        if found > 0u {
            atomicAdd(&stats[STAT_INSTANCES], found);
            atomicAdd(&stats[STAT_VERTICES], indirect[idx * 5u] * found);
            atomicAdd(&stats[STAT_DRAW_CALLS], 1u);
            if before == 0u {
                atomicSub(&stats[STAT_BATCHES_OCCLUDED], 1u);
                atomicAdd(&stats[STAT_DRAWS], 1u);
            }
        }
    }
}
