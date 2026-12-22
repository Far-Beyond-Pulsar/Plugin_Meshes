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

// The most references a tile sorts (`MOST_PER_TILE` of `compute.rs`).
const MOST_SORTED: u32 = 1024u;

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

// Where a tile's references start and its count cut to the bounds: each tile
// takes its own range, in no order.
@compute @workgroup_size(64)
fn cs_layout(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x == 0u {
        // The fill's dispatch.
        let gathered = min(atomicLoad(&state[STATE_ITEMS]), params.max_instances);
        dispatch_args[0] = (gathered + 63u) / 64u;
        dispatch_args[1] = 1u;
        dispatch_args[2] = 1u;
        atomicAdd(&stats[STAT_COMPUTE_ITEMS], gathered);
        atomicAdd(&stats[STAT_COMPUTE_DROPPED], atomicLoad(&state[STATE_ITEMS_LEFT]));
    }
    let tiles = params.tiles.x * params.tiles.y;
    let t = id.x;
    if t >= tiles {
        return;
    }
    let wanted = atomicLoad(&tile_data[t]);
    if wanted == 0u {
        return;
    }
    let asked = min(wanted, min(params.max_per_tile, MOST_SORTED));
    let first = atomicAdd(&state[STATE_REFS], asked);
    let held = min(asked, params.max_refs - min(first, params.max_refs));
    atomicStore(&tile_data[t], held);
    atomicStore(&tile_data[tiles + t], first);
    atomicAdd(&stats[STAT_COMPUTE_REFS], held);
    if held < wanted {
        atomicAdd(&stats[STAT_COMPUTE_DROPPED], wanted - held);
    }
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

// A tile's references and the nearest depth of each, sorted nearest first
// (reversed depth: largest first) by the whole workgroup.
var<workgroup> sorted_depth: array<f32, MOST_SORTED>;
var<workgroup> sorted_index: array<u32, MOST_SORTED>;
var<workgroup> tile_count: u32;

fn sort_pair(x: u32, y: u32) {
    let a = sorted_depth[x];
    let b = sorted_depth[y];
    if a < b {
        sorted_depth[x] = b;
        sorted_depth[y] = a;
        let held = sorted_index[x];
        sorted_index[x] = sorted_index[y];
        sorted_index[y] = held;
    }
}

// The bitonic network over the next power of two, the places past the tile's
// references holding a depth behind every one.
fn sort_tile(first: u32, count: u32, lane: u32) {
    var size = 1u;
    while size < count {
        size = size * 2u;
    }
    for (var i = lane; i < size; i += 64u) {
        if i < count {
            let index = refs[first + i];
            sorted_index[i] = index;
            sorted_depth[i] = items[index].nearest;
        } else {
            sorted_depth[i] = -1.0;
        }
    }
    workgroupBarrier();
    let pairs = size / 2u;
    for (var block = 2u; block <= size; block *= 2u) {
        let half_block = block / 2u;
        for (var p = lane; p < pairs; p += 64u) {
            let base = (p / half_block) * block;
            let at = p % half_block;
            sort_pair(base + at, base + block - 1u - at);
        }
        workgroupBarrier();
        for (var apart = half_block / 2u; apart > 0u; apart /= 2u) {
            for (var p = lane; p < pairs; p += 64u) {
                let x = (p / apart) * (2u * apart) + p % apart;
                sort_pair(x, x + apart);
            }
            workgroupBarrier();
        }
    }
}

// The view-space depth that projects to `depth`; past everything where none does (a cleared pixel of an
// endless projection).
fn view_depth(depth: f32) -> f32 {
    let p = cameras[0].proj;
    let below = p[2][2] - depth * p[2][3];
    if abs(below) < 1e-12 {
        return -IMPOSTOR_NO_REACH;
    }
    return (depth * p[3][3] - p[3][2]) / below;
}

// How far along `ray` the view-space depth `z` lies, a texel's thickness past it for rounding.
fn ray_reach(ray: ImpostorRay, world: mat4x4<f32>, z: f32) -> f32 {
    let view = cameras[0].view;
    let into = vec4<f32>(view[0].z, view[1].z, view[2].z, view[3].z);
    let start = dot(into, world * vec4<f32>(ray.origin, 1.0));
    let step = dot(into, world * vec4<f32>(ray.direction, 0.0));
    if step >= -1e-12 {
        return IMPOSTOR_NO_REACH;
    }
    return (z - start) / step + IMPOSTOR_THICKNESS * impostor.radius;
}

@compute @workgroup_size(8, 8)
fn cs_march(
    @builtin(workgroup_id) tile_id: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let tiles = params.tiles.x * params.tiles.y;
    let t = tile_id.y * params.tiles.x + tile_id.x;
    if lane == 0u {
        tile_count = atomicLoad(&tile_data[t]);
    }
    let count = workgroupUniformLoad(&tile_count);
    if count > 1u {
        sort_tile(atomicLoad(&tile_data[tiles + t]), count, lane);
    } else if count == 1u && lane == 0u {
        let index = refs[atomicLoad(&tile_data[tiles + t])];
        sorted_index[0] = index;
        sorted_depth[0] = items[index].nearest;
    }
    workgroupBarrier();
    let pixel = tile_id.xy * TILE + local.xy;
    let screen = vec2<u32>(globals.screen);
    if any(pixel >= screen) {
        return;
    }
    let camera = cameras[0];
    // The frame's depth so far is the first thing to beat.
    var best = textureLoad(scene_depth, vec2<i32>(pixel), 0);
    var best_z = view_depth(best);
    var best_item = 0u;
    var best_t = 0.0;
    for (var k = 0u; k < count; k++) {
        if helio_depth_is_nearer(best, sorted_depth[k]) {
            break;
        }
        let index = sorted_index[k];
        let item = items[index];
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
        let placed = impostor_world(inst);
        var ray = impostor_ray(inst, impostor_pixel_through(inst, pixel), pixel, item.key);
        ray.reach = ray_reach(ray, placed, best_z);
        let hit = impostor_trace_ray(ray);
        if !hit.hit {
            continue;
        }
        let world = placed * vec4<f32>(ray.origin + ray.direction * hit.t, 1.0);
        if HELIO_VIEW_CLIP && helio_view_clipped(camera.view_info.y, camera.clip_plane, world.xyz) {
            continue;
        }
        let clip = camera.proj * (camera.view * world);
        let depth = clip.z / clip.w;
        if depth >= 0.0 && depth <= 1.0 && !helio_depth_is_nearer(best, depth) {
            best = depth;
            best_z = view_depth(depth);
            // The row, and which of the ray's three views met it.
            best_item = (index + 1u) | (hit.view << 30u);
            best_t = hit.t;
        }
    }
    visibility_out[pixel.y * screen.x + pixel.x] = vec2<u32>(best_item, bitcast<u32>(best_t));
}
