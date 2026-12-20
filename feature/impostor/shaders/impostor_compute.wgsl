//!use helio_prelude
//!use mesh_draw_rows
//!use mesh_representation

// The compute march (`impostors.march_path`). Instances from the impostor draw
// lists are gathered with their screen rectangles (`cs_prepare`, `cs_gather`, a
// pair a source), listed by the 8 x 8 pixel tiles they cover (`cs_layout`,
// `cs_fill`), and each pixel marches its tile's list nearest first, stopping at
// the first instance that can no longer be in front (`cs_march`). Only the
// instance and the distance are written; `impostor_resolve.wgsl` shades each
// covered pixel once. Appended after the march with the array bindings,
// `impostor_ray.wgsl` and `impostor_proxy.wgsl`.

struct ComputeParams {
    // Screen tiles across and down.
    tiles: vec2<u32>,
    // Of this source: atlas slots and depth bands in its draw table.
    slot_count: u32,
    bands: u32,
    max_instances: u32,
    max_refs: u32,
    max_per_tile: u32,
    _pad: u32,
}

// A gathered instance, beside its row.
struct ImpostorItem {
    // Its pixels, `x | y << 16`, inclusive.
    low: u32,
    high: u32,
    // Its index in its source's rows: what its draws are seeded with.
    key: u32,
    slot: u32,
    // No hit of it is nearer than this depth.
    nearest: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

const TILE: u32 = 8u;
// Band `b`'s draw of slot `n` is entry `b * MAX_SLOTS + n` of a source's table.
const MAX_SLOTS: u32 = 1024u;
// `state`: the items gathered, the references listed, those left out, the items
// left out, then the running count before each draw of the source gathered.
const STATE_ITEMS: u32 = 0u;
const STATE_REFS: u32 = 1u;
const STATE_REFS_LEFT: u32 = 2u;
const STATE_ITEMS_LEFT: u32 = 3u;
const STATE_DRAWS: u32 = 4u;

// Whether a view's plane clips (`helio_frame_api::view::CLIP_CONSTANT`).
override HELIO_VIEW_CLIP: bool = false;
override STAT_COMPUTE_ITEMS: u32 = 0u;
override STAT_COMPUTE_REFS: u32 = 0u;
override STAT_COMPUTE_DROPPED: u32 = 0u;

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> globals: Globals;
@group(0) @binding(2) var<storage, read> instances: array<GpuInstanceData>;
@group(0) @binding(4) var<storage, read> coordinate_spaces: array<mat4x4<f32>>;
@group(0) @binding(6) var<uniform> params: ComputeParams;
@group(0) @binding(7) var<storage, read> source_instances: array<GpuInstanceData>;
@group(0) @binding(8) var<storage, read> source_visible: array<u32>;
@group(0) @binding(9) var<storage, read> source_args: array<u32>;
@group(0) @binding(11) var<storage, read_write> rows_out: array<GpuInstanceData>;
@group(0) @binding(12) var<storage, read_write> items_out: array<ImpostorItem>;
@group(0) @binding(13) var<storage, read_write> state: array<atomic<u32>>;
// Per tile: the references' count, then where they start, then the fill's cursor.
@group(0) @binding(14) var<storage, read_write> tile_data: array<atomic<u32>>;
@group(0) @binding(15) var<storage, read_write> refs: array<u32>;
// Per pixel: the item + 1 (0: none) and the hit's distance.
@group(0) @binding(16) var<storage, read_write> visibility_out: array<vec2<u32>>;
@group(0) @binding(17) var scene_depth: texture_depth_2d;
@group(0) @binding(19) var<storage, read_write> dispatch_args: array<u32, 3>;
@group(0) @binding(30) var<storage, read> items: array<ImpostorItem>;
@group(0) @binding(32) var<storage, read_write> stats: array<atomic<u32>>;

fn draw_entry(draw: u32) -> u32 {
    return (draw / params.slot_count) * MAX_SLOTS + draw % params.slot_count;
}

// The running counts of a source's draws, and the gather's dispatch.
@compute @workgroup_size(1)
fn cs_prepare() {
    let draws = params.slot_count * params.bands;
    var total = 0u;
    for (var d = 0u; d < draws; d++) {
        atomicStore(&state[STATE_DRAWS + d], total);
        if atlas_table[d % params.slot_count].x != IMPOSTOR_NO_ATLAS {
            total += source_args[4u * draw_entry(d) + 1u];
        }
    }
    atomicStore(&state[STATE_DRAWS + draws], total);
    dispatch_args[0] = min((total + 63u) / 64u, 65535u);
    dispatch_args[1] = 1u;
    dispatch_args[2] = 1u;
}

// Gathers one listed instance: its row, its pixels and its place in the counts
// of the tiles they are in.
@compute @workgroup_size(64)
fn cs_gather(@builtin(global_invocation_id) id: vec3<u32>) {
    let draws = params.slot_count * params.bands;
    let i = id.x;
    if i >= atomicLoad(&state[STATE_DRAWS + draws]) {
        return;
    }
    // The last draw starting at or before `i`.
    var lo = 0u;
    var hi = draws;
    while lo + 1u < hi {
        let mid = (lo + hi) / 2u;
        if atomicLoad(&state[STATE_DRAWS + mid]) <= i {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let slot = lo % params.slot_count;
    let first = source_args[4u * draw_entry(lo) + 3u];
    let key = source_visible[first + i - atomicLoad(&state[STATE_DRAWS + lo])];
    let inst = source_instances[key];
    impostor_bind(atlas_table[slot].x);

    let camera = cameras[0];
    let pad = vec3<f32>(2.0 * impostor.radius / f32(impostor.square));
    let low = impostor.bounds_min - pad;
    let high = impostor.bounds_max + pad;
    // The box's faces are culled from inside it, as the raster path's.
    if camera.proj[3][3] == 0.0 {
        let eye = impostor_local(inst, camera.position_near.xyz, 1.0);
        if all(eye >= low) && all(eye <= high) {
            return;
        }
    }
    let world = impostor_world(inst);
    var least = vec2<f32>(1e30);
    var most = vec2<f32>(-1e30);
    var nearest = 0.0;
    var behind = 0u;
    for (var k = 0u; k < 8u; k++) {
        let at = vec3<f32>(f32(k & 1u), f32((k >> 1u) & 1u), f32((k >> 2u) & 1u));
        let clip = camera.proj * (camera.view * (world * vec4<f32>(mix(low, high, at), 1.0)));
        if clip.w <= 0.0 {
            behind += 1u;
            continue;
        }
        let ndc = clip.xyz / clip.w;
        let pixel = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * globals.screen;
        least = min(least, pixel);
        most = max(most, pixel);
        nearest = max(nearest, ndc.z);
    }
    if behind == 8u {
        return;
    }
    if behind != 0u {
        least = vec2<f32>(0.0);
        most = globals.screen;
        nearest = 1.0;
    }
    // The pixels whose centre the rectangle holds.
    let size = vec2<i32>(globals.screen);
    let a = max(vec2<i32>(ceil(clamp(least, vec2<f32>(-1.0), globals.screen + 1.0) - 0.5)), vec2<i32>(0));
    let b = min(vec2<i32>(floor(clamp(most, vec2<f32>(-1.0), globals.screen + 1.0) - 0.5)), size - 1);
    if any(a > b) {
        return;
    }
    let at = atomicAdd(&state[STATE_ITEMS], 1u);
    if at >= params.max_instances {
        atomicAdd(&state[STATE_ITEMS_LEFT], 1u);
        return;
    }
    rows_out[at] = inst;
    let from_pixel = vec2<u32>(a);
    let to_pixel = vec2<u32>(b);
    items_out[at] = ImpostorItem(from_pixel.x | (from_pixel.y << 16u), to_pixel.x | (to_pixel.y << 16u), key, slot, min(nearest, 1.0), 0u, 0u, 0u);
    let t0 = from_pixel / TILE;
    let t1 = to_pixel / TILE;
    for (var y = t0.y; y <= t1.y; y++) {
        for (var x = t0.x; x <= t1.x; x++) {
            atomicAdd(&tile_data[y * params.tiles.x + x], 1u);
        }
    }
}

// Where each tile's references start, its count cut to the bounds, and the
// fill's dispatch.
@compute @workgroup_size(1)
fn cs_layout() {
    let tiles = params.tiles.x * params.tiles.y;
    var total = 0u;
    var left = 0u;
    for (var t = 0u; t < tiles; t++) {
        let wanted = atomicLoad(&tile_data[t]);
        let held = min(min(wanted, params.max_per_tile), params.max_refs - total);
        left += wanted - held;
        atomicStore(&tile_data[t], held);
        atomicStore(&tile_data[tiles + t], total);
        total += held;
    }
    let gathered = min(atomicLoad(&state[STATE_ITEMS]), params.max_instances);
    atomicStore(&state[STATE_REFS], total);
    atomicStore(&state[STATE_REFS_LEFT], left);
    dispatch_args[0] = (gathered + 63u) / 64u;
    dispatch_args[1] = 1u;
    dispatch_args[2] = 1u;
    atomicAdd(&stats[STAT_COMPUTE_ITEMS], gathered);
    atomicAdd(&stats[STAT_COMPUTE_REFS], total);
    atomicAdd(&stats[STAT_COMPUTE_DROPPED], left + atomicLoad(&state[STATE_ITEMS_LEFT]));
}

@compute @workgroup_size(64)
fn cs_fill(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= min(atomicLoad(&state[STATE_ITEMS]), params.max_instances) {
        return;
    }
    let item = items_out[i];
    let t0 = vec2<u32>(item.low & 0xffffu, item.low >> 16u) / TILE;
    let t1 = vec2<u32>(item.high & 0xffffu, item.high >> 16u) / TILE;
    let tiles = params.tiles.x * params.tiles.y;
    for (var y = t0.y; y <= t1.y; y++) {
        for (var x = t0.x; x <= t1.x; x++) {
            let t = y * params.tiles.x + x;
            let at = atomicAdd(&tile_data[2u * tiles + t], 1u);
            if at < atomicLoad(&tile_data[t]) {
                refs[atomicLoad(&tile_data[tiles + t]) + at] = i;
            }
        }
    }
}

// Puts a tile's references nearest first (reversed depth: largest first), by a
// shell sort.
fn sort_tile(first: u32, count: u32) {
    var gaps = array<u32, 8>(701u, 301u, 132u, 57u, 23u, 10u, 4u, 1u);
    for (var g = 0u; g < 8u; g++) {
        let gap = gaps[g];
        for (var i = gap; i < count; i++) {
            let held = refs[first + i];
            let depth = items[held].nearest;
            var j = i;
            while j >= gap && items[refs[first + j - gap]].nearest < depth {
                refs[first + j] = refs[first + j - gap];
                j -= gap;
            }
            refs[first + j] = held;
        }
    }
}

@compute @workgroup_size(8, 8)
fn cs_march(
    @builtin(workgroup_id) tile_id: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let tiles = params.tiles.x * params.tiles.y;
    let t = tile_id.y * params.tiles.x + tile_id.x;
    let count = atomicLoad(&tile_data[t]);
    let first = atomicLoad(&tile_data[tiles + t]);
    if lane == 0u {
        sort_tile(first, count);
    }
    storageBarrier();
    let pixel = tile_id.xy * TILE + local.xy;
    let screen = vec2<u32>(globals.screen);
    if any(pixel >= screen) {
        return;
    }
    let camera = cameras[0];
    // The frame's depth so far is the first thing to beat.
    var best = textureLoad(scene_depth, vec2<i32>(pixel), 0);
    var best_item = 0u;
    var best_t = 0.0;
    for (var k = 0u; k < count; k++) {
        let index = refs[first + k];
        let item = items[index];
        if helio_depth_is_nearer(best, item.nearest) {
            break;
        }
        let low = vec2<u32>(item.low & 0xffffu, item.low >> 16u);
        let high = vec2<u32>(item.high & 0xffffu, item.high >> 16u);
        if any(pixel < low) || any(pixel > high) {
            continue;
        }
        let inst = instances[index];
        impostor_bind(atlas_table[item.slot].x);
        if impostor_dissolved_at(inst, pixel) {
            continue;
        }
        let ray = impostor_ray(inst, impostor_pixel_through(inst, pixel), pixel, item.key);
        let hit = impostor_trace_ray(ray);
        if !hit.hit {
            continue;
        }
        let world = impostor_world(inst) * vec4<f32>(ray.origin + ray.direction * hit.t, 1.0);
        if HELIO_VIEW_CLIP && helio_view_clipped(camera.view_info.y, camera.clip_plane, world.xyz) {
            continue;
        }
        let clip = camera.proj * (camera.view * world);
        let depth = clip.z / clip.w;
        if depth >= 0.0 && depth <= 1.0 && !helio_depth_is_nearer(best, depth) {
            best = depth;
            best_item = index + 1u;
            best_t = hit.t;
        }
    }
    visibility_out[pixel.y * screen.x + pixel.x] = vec2<u32>(best_item, bitcast<u32>(best_t));
}
