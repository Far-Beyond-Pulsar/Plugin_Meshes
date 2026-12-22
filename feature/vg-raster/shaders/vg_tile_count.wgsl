// Per-tile counters of the 64-bit software kernels, summed in workgroup memory
// and written to `tile_counters` once a tile a workgroup: shared by
// `vg_sw_raster.wgsl` and `vg_sw_raster_masked.wgsl`.
//
// The counters ([2t] triangles overlapping tile t, [2t+1] pixel hits) used to be
// one global `atomicAdd` per triangle and tile and one per row of hits, all of a
// tile's clusters adding to the same two words: with millions of small
// triangles the same few addresses are hit by thousands of threads. A cluster
// is small on screen (the cull's edge rule keeps a software cluster under about
// 20 px), so it touches a few tiles: a 4 x 4 block of tiles anchored at the
// cluster's first tile is counted in workgroup atomics, and a tile outside the
// block (a cluster locked to the software tier, which can be wider) is added to
// the global counter directly. The sums are the same numbers.
//
// Steps, each in uniform control flow (every one guarded by the uniform
// `VG_FLAG_COUNT_TILES`; the barriers are the kernel's own):
//   1. `vg_tc_init`          before the first barrier: zero the block, set the anchor.
//   2. `vg_tc_anchor_vertex` after the vertex is projected, before the barrier
//                            that publishes the vertices.
//   3. `vg_tc_anchor`        a thread reads the anchor after that barrier, then
//                            `vg_tc_add` for its triangle and pixel runs.
//   4. `vg_tc_flush`         after a barrier that follows every thread's adds.
//
// Requires vg_bindings.wgsl (vg_params) and the kernel's `tile_counters`.

const VG_TC_SPAN: i32 = 4;
const VG_TC_NONE: u32 = 0xffffffffu;

// [2 * (ry * 4 + rx)] triangles, [... + 1] hits of the block's tile (rx, ry).
var<workgroup> sh_tc: array<atomic<u32>, 32>;
// The block's first tile: the least tile x and y of the cluster's vertices.
var<workgroup> sh_tc_anchor: array<atomic<u32>, 2>;

fn vg_tc_init(lid: u32) {
    if (lid < 32u) {
        atomicStore(&sh_tc[lid], 0u);
    }
    if (lid == 0u) {
        atomicStore(&sh_tc_anchor[0], 0x7fffffffu);
        atomicStore(&sh_tc_anchor[1], 0x7fffffffu);
    }
}

// Folds a projected vertex into the anchor. A vertex behind the eye (`w <= 0`)
// belongs to a clipped triangle, which counts nothing.
fn vg_tc_anchor_vertex(v: vec4<f32>, has_vertex: bool, size: vec2<f32>) {
    if (has_vertex && v.w > 0.0) {
        let p = clamp(v.xy, vec2<f32>(0.0), size - vec2<f32>(1.0));
        let t = vec2<u32>(p) >> vec2<u32>(4u);
        atomicMin(&sh_tc_anchor[0], t.x);
        atomicMin(&sh_tc_anchor[1], t.y);
    }
}

fn vg_tc_anchor() -> vec2<i32> {
    return vec2<i32>(i32(atomicLoad(&sh_tc_anchor[0])), i32(atomicLoad(&sh_tc_anchor[1])));
}

// Adds `n` to the triangle counter (`which` 0) or the hit counter (`which` 1) of
// tile (tx, ty).
fn vg_tc_add(tx: u32, ty: u32, anchor: vec2<i32>, which: u32, n: u32) {
    let rx = i32(tx) - anchor.x;
    let ry = i32(ty) - anchor.y;
    if (rx >= 0 && ry >= 0 && rx < VG_TC_SPAN && ry < VG_TC_SPAN) {
        atomicAdd(&sh_tc[u32(ry * VG_TC_SPAN + rx) * 2u + which], n);
    } else {
        atomicAdd(&tile_counters[(ty * vg_params.tiles_x + tx) * 2u + which], n);
    }
}

// The first 16 threads write the block's tiles to the global counters.
fn vg_tc_flush(lid: u32) {
    if (lid < 16u) {
        let anchor = vg_tc_anchor();
        let tx = u32(anchor.x) + (lid & 3u);
        let ty = u32(anchor.y) + (lid >> 2u);
        let tris = atomicLoad(&sh_tc[lid * 2u]);
        let hits = atomicLoad(&sh_tc[lid * 2u + 1u]);
        if (tris != 0u) {
            atomicAdd(&tile_counters[(ty * vg_params.tiles_x + tx) * 2u], tris);
        }
        if (hits != 0u) {
            atomicAdd(&tile_counters[(ty * vg_params.tiles_x + tx) * 2u + 1u], hits);
        }
    }
}
