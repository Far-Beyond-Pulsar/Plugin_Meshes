// Tier 2: compute micro-polygon rasterizer with 64-bit atomicMax.
//
// One workgroup (128 threads) per software-bin cluster. Phase 1: thread t < vert_count
// decodes and projects vertex t into shared memory. Phase 2: thread t < tri_count
// rasterizes triangle t: pixel-center coverage over its (small) bbox, depth
// tested against the Tier 1 depth, then `atomicMax` on
// `(depth_bits << 32) | vis_id` into `sw_keys` (reversed-Z: larger = nearer, so
// the max is the nearest fragment, ties broken by the larger id).
//
// Requires SHADER_INT64 | SHADER_INT64_ATOMIC_MIN_MAX. Without them use
// `vg_sw_bin.wgsl` + `vg_tile_raster.wgsl` (same results, no 64-bit atomics).
//
// Bounded work: a thread walks one triangle's pixel box, at most
// VG_SW_MAX_EXTENT pixels a side (`vg_tri_setup` marks a larger one
// VG_TRI_OVERSIZE; it is counted and not drawn).
//
// Per pixel an integer triangle steps its edge values by constants
// (`vg_int_walk_begin`) over the span of each row it can cover
// (`vg_int_walk_span`), in one loop whose turns are the pixels it draws
// (`VgBoxWalk`), and the tile counters are summed in workgroup memory
// (`vg_tile_count.wgsl`): see docs/public/docs/engine-dev/geometry/clade-performance.md, "As built, raster perf".
//
// Requires vg_format.wgsl, vg_bindings.wgsl, vg_decode.wgsl, vg_raster_common.wgsl,
// vg_cluster_place.wgsl, vg_tile_count.wgsl.

@group(1) @binding(0) var<storage, read_write> sw_keys: array<atomic<u64>>;
@group(1) @binding(1) var hw_depth: texture_depth_2d;
// Per tile: [2t] = triangles overlapping the tile, [2t+1] = pixel hits that
// passed the depth test (the debug views' per-tile density).
@group(1) @binding(2) var<storage, read_write> tile_counters: array<atomic<u32>>;
@group(1) @binding(3) var<storage, read_write> stats: array<atomic<u32>>;
// [off] = index of the first SW cluster in `vg_visible`, [off + 1] = SW cluster count
// (`off` = vg_params.sw_meta_word: a standalone `SwMeta` or the cull's `state` ranges).
@group(1) @binding(4) var<storage, read> sw_meta: array<u32>;

var<workgroup> sh_pos: array<vec4<f32>, 128>;

@compute @workgroup_size(128)
fn sw_raster_main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    // 2D dispatch {min(n, 32768), ceil(n / 32768), 1}: cluster = first + y * 32768 + x.
    let idx = wid.y * VG_SW_ROW + wid.x;
    let first = sw_meta[vg_params.sw_meta_word];
    let count = sw_meta[vg_params.sw_meta_word + 1u];
    let live = idx < count;

    let size_f = vec2<f32>(f32(vg_params.width), f32(vg_params.height));
    let size_i = vec2<i32>(i32(vg_params.width), i32(vg_params.height));
    let vis = vg_visible[first + min(idx, max(count, 1u) - 1u)];
    let cs = vis.cluster_slot;
    let cl = vgd_load_cluster(cs);
    let n_tris = select(0u, vgd_tri_count(cl), live);
    let n_verts = select(0u, vgd_vert_count(cl), live);
    let ctx = vg_context(vis.instance);
    let m = vg_cluster_transform(ctx);
    let h = vgd_pos_block(cs, cl, ctx.asset_slot);

    let count_tiles = (vg_params.flags & VG_FLAG_COUNT_TILES) != 0u;
    if (count_tiles) {
        vg_tc_init(lid);
    }

    // A composed cluster's parts are placed once each (`vg_cluster_place.wgsl`).
    let part = vg_place_part(ctx, cs, cl, lid, n_verts);
    vg_place_claim(part, lid);
    workgroupBarrier();
    vg_place_owned(ctx, cl, m, part, lid);
    workgroupBarrier();

    if (lid < n_verts) {
        let v = vg_screen_vertex(vg_place_vertex(ctx, cs, cl, m, part, lid), h, lid, size_f);
        sh_pos[lid] = v;
        if (count_tiles) {
            vg_tc_anchor_vertex(v, true, size_f);
        }
    }
    workgroupBarrier();
    // Zero when not counting; read only by `vg_tc_add`.
    var anchor = vec2<i32>(0);
    if (count_tiles) {
        anchor = vg_tc_anchor();
    }

    if (lid < n_tris) {
        let ix = vgd_tri(cs, cl, lid);
        var s = VgTriSetup();
        // An index past the cluster's vertices names a vertex no thread placed.
        s.kind = VG_TRI_CLIPPED;
        if (all(ix < vec3<u32>(n_verts))) {
            s = vg_tri_setup(
                sh_pos[ix.x], sh_pos[ix.y], sh_pos[ix.z],
                size_i,
                (vg_params.flags & VG_FLAG_CULL_BACK) != 0u,
                vg_is_mirrored(m),
            );
        }
        if (s.kind == VG_TRI_CLIPPED) {
            atomicAdd(&stats[VG_STAT_CLIPPED_TRIS], 1u);
        } else if (s.kind == VG_TRI_OVERSIZE) {
            atomicAdd(&stats[VG_STAT_OVERSIZE_TRIS], 1u);
        } else if (s.kind != VG_TRI_EMPTY) {
            if (s.kind == VG_TRI_FLOAT) {
                atomicAdd(&stats[VG_STAT_FLOAT_TRIS], 1u);
            }
            // The visible-cluster index is the draw's instance index in Tier 1;
            // here it is the position in the visible list.
            let vis_index = first + idx;
            let id = vg_vis_pack(vis_index, lid);

            // Tile overlap counters (bounded to 8x8 tiles for huge triangles),
            // summed in workgroup memory (`vg_tile_count.wgsl`).
            let tx0 = u32(s.px0) >> 4u;
            let ty0 = u32(s.py0) >> 4u;
            let tx1 = min(u32(s.px1) >> 4u, tx0 + 7u);
            let ty1 = min(u32(s.py1) >> 4u, ty0 + 7u);
            if (count_tiles) {
                for (var ty = ty0; ty <= ty1; ty++) {
                    for (var tx = tx0; tx <= tx1; tx++) {
                        vg_tc_add(tx, ty, anchor, 0u, 1u);
                    }
                }
            }

            // The share of pixels the triangle's thinned part keeps.
            let keep = vg_part_keep(ctx, cs, cl, m, ix.x);
            let fade = vg_level_fade(vis_index);
            // An integer triangle's edge values step by constants
            // (`vg_int_walk_begin`); a float one evaluates each pixel.
            let walk = vg_int_walk_begin(s);
            let is_int = s.kind == VG_TRI_INT;
            var run_tile = vec2<u32>(0xffffffffu);
            var run_hits = 0u;
            var p = vg_box_row(s, walk, s.py0);
            loop {
                // To the next pixel it draws: covered, and not left out by its part's share.
                var d = -1.0;
                while (!vg_box_done(s, p)) {
                    if (vg_box_has(p)) {
                        if (is_int) {
                            d = vg_int_walk_cover(s, walk, p.e).w;
                        } else {
                            d = vg_tri_depth_at(s, p.at.x, p.at.y);
                        }
                        if (d >= 0.0 && !vg_dithered_out(keep, p.at)) { break; }
                    }
                    p = vg_box_next(s, walk, p);
                }
                if (vg_box_done(s, p)) { break; }

                if (d < textureLoad(hw_depth, p.at, 0)) { continue; }
                if (vg_level_faded_out(fade, vis.instance, p.at) || vg_dissolved(vis.instance, p.at) || vg_chain_clipped(vis.instance, vg_pixel_world(p.at.x, p.at.y, d), p.at)) { continue; }
                let key = (u64(bitcast<u32>(d)) << 32u) | u64(id);
                atomicMax(&sw_keys[u32(p.at.y) * vg_params.width + u32(p.at.x)], key);
                if (count_tiles) {
                    let tile = vec2<u32>(p.at) >> vec2<u32>(4u);
                    if (any(tile != run_tile)) {
                        if (run_hits != 0u) {
                            vg_tc_add(run_tile.x, run_tile.y, anchor, 1u, run_hits);
                        }
                        run_tile = tile;
                        run_hits = 0u;
                    }
                    run_hits++;
                }

                continuing {
                    p = vg_box_next(s, walk, p);
                }
            }
            if (run_hits != 0u) {
                vg_tc_add(run_tile.x, run_tile.y, anchor, 1u, run_hits);
            }
        }
    }

    // Every thread's tile adds are done: write the block to the global counters.
    workgroupBarrier();
    if (count_tiles) {
        vg_tc_flush(lid);
    }
}
