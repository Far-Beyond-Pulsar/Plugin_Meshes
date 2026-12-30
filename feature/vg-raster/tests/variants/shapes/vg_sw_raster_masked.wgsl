// Tier 2 for alpha-tested clusters: `vg_sw_raster.wgsl` with the alpha test
// evaluated per covered pixel, before the 64-bit `atomicMax` race, so a
// discarded pixel never competes. uv0 is decoded with the vertices (shared
// memory), interpolated perspective-correctly from the screen barycentrics and
// the clip w of each vertex, and the alpha texture is sampled with
// `textureSampleLevel` at the mip matching the triangle's uv-to-pixel density
// (compute shaders have no implicit derivatives; a software triangle covers
// at most a few pixels, so one level per triangle is the footprint).
//
// Back faces are culled per material: two-sided materials keep them.
//
// A composed plant of a table that asks for it (`VG_COMPOSED_HASHED_CUT_OUT`)
// is cut at the hashed threshold (`mesh_hashed_threshold`), at the uv change of
// the triangle's screen-space affine map.
//
// One workgroup (128 threads) per entry of the masked software bin.
//
// Bounded work: as `vg_sw_raster.wgsl` (a pixel box of at most
// VG_SW_MAX_EXTENT a side), and per covered pixel the cheap rejections run
// first (coverage, the Tier 1 depth, the dissolve and chain clip), so the alpha
// texture is sampled only for a pixel the triangle could still win.
//
// A cluster of volume cells comes here whatever its material: its vertices are placed as any
// other's, and each thread walks the box of its cell's rectangle instead of a triangle's.
//
// Requires vg_format.wgsl, vg_bindings.wgsl, vg_decode.wgsl, vg_raster_common.wgsl,
// vg_cluster_place.wgsl, vg_tile_count.wgsl, vg_cells.wgsl, vg_cell_place.wgsl, the vg_alpha
// bindings, vg_alpha.wgsl, vg_alpha_uv.wgsl and the meshes' `HASHED_ALPHA_WGSL`.

@group(1) @binding(0) var<storage, read_write> sw_keys: array<atomic<u64>>;
@group(1) @binding(1) var hw_depth: texture_depth_2d;
@group(1) @binding(2) var<storage, read_write> tile_counters: array<atomic<u32>>;
@group(1) @binding(3) var<storage, read_write> stats: array<atomic<u32>>;
@group(1) @binding(4) var<storage, read> sw_meta: array<u32>;

var<workgroup> sh_pos: array<vec4<f32>, 128>;
var<workgroup> sh_uv: array<vec2<f32>, 128>;

@compute @workgroup_size(128)
fn sw_raster_masked_main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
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
    let alpha_mat = vga_load(vg_material_of(ctx, cl));
    // A two-sided material that cuts nothing out needs no uv and no texture here.
    let cuts = vga_is_masked(alpha_mat);
    let hashed = vg_inst_composed(vg_instances[vis.instance]) && (vg_composed_parts.header.forced_level & VG_COMPOSED_HASHED_CUT_OUT) != 0u;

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
        if (cuts) {
            sh_uv[lid] = vga_uv0(cs, h, lid);
        }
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
        // An index past the cluster's vertices names a vertex no thread placed:
        // the triangle is set up from the cluster's first vertex alone (it has no
        // area) and counted as clipped.
        let ix_read = vgd_tri(cs, cl, lid);
        let ix_valid = all(ix_read < vec3<u32>(n_verts));
        let ix = select(vec3<u32>(0u), ix_read, ix_valid);
        let mirrored = vg_is_mirrored(m);
        let va = sh_pos[ix.x];
        var vb = sh_pos[ix.y];
        var vc = sh_pos[ix.z];
        let uva = sh_uv[ix.x];
        var uvb = sh_uv[ix.y];
        var uvc = sh_uv[ix.z];
        let cull_back = (vg_params.flags & VG_FLAG_CULL_BACK) != 0u && !vga_double_sided(alpha_mat);
        // `vg_tri_setup` swaps b and c itself for a mirrored transform; the uv and
        // clip w of the swapped corners follow.
        var s = vg_tri_setup(va, vb, vc, size_i, cull_back, mirrored);
        let cells = vg_is_cells(cl);
        var cell = VgCellDrawn();
        // The cell's unit in pixels.
        var unit = vec2<f32>(1.0);
        if (cells) {
            // Its three corners are the cell.
            texture_demand_take_turn(idx * 128u + lid, vg_params.frame);
            cell = vg_cell_drawn(cs, cl, h, m, ix.x, vec2<f32>(va.x, size_f.y - va.y) / size_f * 2.0 - 1.0);
            unit = cell.unit / max(va.w, 1.0e-30) * 0.5 * size_f;
            s = vg_cell_setup(va, vg_cell_extent(cell) * unit, size_i);
            if (cuts && vg_tri_draws(s) && vga_rejects(alpha_mat, vga_alpha_level(alpha_mat, uva, 0.0))) {
                s.kind = VG_TRI_EMPTY;
            }
        }
        if (!ix_valid) {
            s.kind = VG_TRI_CLIPPED;
        }
        if (mirrored) {
            let tv = vb;
            vb = vc;
            vc = tv;
            let tu = uvb;
            uvb = uvc;
            uvc = tu;
        }
        if (s.kind == VG_TRI_CLIPPED) {
            atomicAdd(&stats[VG_STAT_CLIPPED_TRIS], 1u);
        } else if (s.kind == VG_TRI_OVERSIZE) {
            atomicAdd(&stats[VG_STAT_OVERSIZE_TRIS], 1u);
        } else if (s.kind != VG_TRI_EMPTY) {
            if (s.kind == VG_TRI_FLOAT && !cells) {
                atomicAdd(&stats[VG_STAT_FLOAT_TRIS], 1u);
            }
            let vis_index = first + idx;
            let id = vg_vis_pack(vis_index, lid);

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

            // Perspective-correct uv inputs and the footprint's mip level: set
            // up at the first pixel the triangle could still win, so a triangle
            // that covers no pixel center or loses every depth test pays nothing.
            var iw = vec3<f32>(0.0);
            var lod = 0.0;
            var uv_change = 0.0;
            var alpha_ready = false;

            // The share of pixels the triangle's thinned part, or the cell, keeps.
            var keep = VG_COMPOSED_KEEP_ALL;
            if (cells) {
                keep = cell.keep;
            } else {
                keep = vg_part_keep(ctx, cs, cl, m, ix.x);
            }
            let fade = vg_level_fade(vis_index);
            // An integer triangle's edge values step by constants
            // (`vg_int_walk_begin`); a float one evaluates each pixel.
            let walk = vg_int_walk_begin(s);
            let is_int = s.kind == VG_TRI_INT;
            var run_tx = 0xffffffffu;
            var run_hits = 0u;
            for (var y = s.py0; y <= s.py1; y++) {
                let row_e = walk.e + walk.dy * (y - s.py0);
                let ty = u32(y) >> 4u;
                var span = vec2<i32>(s.px0, s.px1);
                if (is_int) {
                    span = vg_int_walk_span(s, walk, row_e);
                }
                for (var x = span.x; x <= span.y; x++) {
                    var c: vec4<f32>;
                    if (is_int) {
                        c = vg_int_walk_cover(s, walk, row_e + walk.dx * (x - s.px0));
                    } else if (cells) {
                        let q = vec2<f32>(f32(x) + 0.5 - va.x, va.y - f32(y) - 0.5) / unit;
                        if (!vg_cell_has(cell, q)) { continue; }
                        c = vec4<f32>(1.0, 0.0, 0.0, s.z0);
                    } else {
                        c = vg_tri_cover_at(s, x, y);
                    }
                    let d = c.w;
                    if (d < 0.0) { continue; }
                    if (d < textureLoad(hw_depth, vec2<i32>(x, y), 0)) { continue; }
                    if (vg_level_faded_out(fade, vis.instance, vec2<i32>(x, y)) || vg_dithered_out(keep, vec2<i32>(x, y)) || vg_dissolved(vis.instance, vec2<i32>(x, y)) || vg_chain_clipped(vis.instance, vg_pixel_world(x, y, d), vec2<i32>(x, y))) { continue; }
                    if (cuts && !cells && !alpha_ready) {
                        alpha_ready = true;
                        iw = vec3<f32>(1.0 / va.w, 1.0 / vb.w, 1.0 / vc.w);
                        let e1 = uvb - uva;
                        let e2 = uvc - uva;
                        let uv_area = 0.5 * abs(e1.x * e2.y - e1.y * e2.x);
                        var px_area: f32;
                        if (is_int) {
                            px_area = 0.5 * abs(f32(s.a2)) / (VG_SNAP * VG_SNAP);
                        } else {
                            px_area = 0.5 * abs(bitcast<f32>(s.a2));
                        }
                        lod = vga_lod_for_area(alpha_mat, uv_area, px_area);
                        if (hashed) {
                            let a = vb.xy - va.xy;
                            let b = vc.xy - va.xy;
                            let det = a.x * b.y - a.y * b.x;
                            if (abs(det) > 1.0e-12) {
                                let across = (e1 * b.y - e2 * a.y) / det;
                                let down = (e2 * a.x - e1 * b.x) / det;
                                uv_change = max(length(across), length(down));
                            }
                        }
                    }
                    // Alpha test before the race.
                    if (cuts && !cells) {
                        let wgt = c.xyz * iw;
                        let uv = (uva * wgt.x + uvb * wgt.y + uvc * wgt.z) / max(wgt.x + wgt.y + wgt.z, 1.0e-30);
                        var cut = alpha_mat;
                        if (hashed) {
                            cut.cutoff = mesh_hashed_threshold(uv, uv_change);
                        }
                        texture_demand_take_turn(u32(y) * vg_params.width + u32(x), vg_params.frame);
                        if (vga_rejects(cut, vga_alpha_level(alpha_mat, uv, lod))) { continue; }
                    }
                    let key = (u64(bitcast<u32>(d)) << 32u) | u64(id);
                    atomicMax(&sw_keys[u32(y) * vg_params.width + u32(x)], key);
                    if (count_tiles) {
                        let tx = u32(x) >> 4u;
                        if (tx != run_tx) {
                            if (run_hits != 0u) {
                                vg_tc_add(run_tx, ty, anchor, 1u, run_hits);
                            }
                            run_tx = tx;
                            run_hits = 0u;
                        }
                        run_hits++;
                    }
                }
                if (run_hits != 0u) {
                    vg_tc_add(run_tx, ty, anchor, 1u, run_hits);
                    run_hits = 0u;
                }
                run_tx = 0xffffffffu;
            }
        }
    }

    // Every thread's tile adds are done: write the block to the global counters.
    workgroupBarrier();
    if (count_tiles) {
        vg_tc_flush(lid);
    }
}
