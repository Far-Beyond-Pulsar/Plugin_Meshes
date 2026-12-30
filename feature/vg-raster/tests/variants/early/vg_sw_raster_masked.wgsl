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
// other's, and each thread walks the rows of its cell's rectangle (`sw_draw_cell`), apart from the
// triangles, so that neither carries what the other needs.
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

// Whether something nearer hides depth `d` at the pixel, or a dither or a clip leaves the pixel to
// what is behind.
fn sw_leaves(at: vec2<i32>, d: f32, fade: u32, keep: u32, instance: u32) -> bool {
    if (d < textureLoad(hw_depth, at, 0)) { return true; }
    return vg_level_faded_out(fade, instance, at) || vg_dithered_out(keep, at) || vg_dissolved(instance, at) || vg_chain_clipped(instance, vg_pixel_world(at.x, at.y, d), at);
}

fn sw_write(at: vec2<i32>, d: f32, id: u32) {
    let key = (u64(bitcast<u32>(d)) << 32u) | u64(id);
    atomicMax(&sw_keys[u32(at.y) * vg_params.width + u32(at.x)], key);
}

// Counts a triangle, or a cell, in every tile its box touches.
fn sw_count_box(s: VgTriSetup, anchor: vec2<i32>) {
    let tx0 = u32(s.px0) >> 4u;
    let ty0 = u32(s.py0) >> 4u;
    let tx1 = min(u32(s.px1) >> 4u, tx0 + 7u);
    let ty1 = min(u32(s.py1) >> 4u, ty0 + 7u);
    for (var ty = ty0; ty <= ty1; ty++) {
        for (var tx = tx0; tx <= tx1; tx++) {
            vg_tc_add(tx, ty, anchor, 0u, 1u);
        }
    }
}

// Whether `s` has pixels to draw; counts what the software raster does not handle.
fn sw_draws(s: VgTriSetup) -> bool {
    if (s.kind == VG_TRI_CLIPPED) {
        atomicAdd(&stats[VG_STAT_CLIPPED_TRIS], 1u);
    } else if (s.kind == VG_TRI_OVERSIZE) {
        atomicAdd(&stats[VG_STAT_OVERSIZE_TRIS], 1u);
    }
    return vg_tri_draws(s);
}

// The pixels of a rectangle, row by row. Seen from the cell, the edges along it and those across it
// each leave a stretch of a row, and the rectangle is what both do.
struct VgCellRows {
    // How far the middle of either stretch moves across for a step up, in pixels.
    slope: vec2<f32>,
    // Half of either stretch, in pixels.
    half: vec2<f32>,
}

// The rows of a cell whose unit is `unit` pixels. Edges level with the rows bound none of them: the
// box around the rectangle does (`vg_cell_setup`).
fn vg_cell_rows(cell: VgCellDrawn, unit: vec2<f32>) -> VgCellRows {
    let turn = vec2<f32>(cell.along.x, -cell.along.y);
    let level = abs(turn) < vec2<f32>(1.0e-4);
    let per = unit.x / select(turn, vec2<f32>(1.0), level);
    var rows: VgCellRows;
    rows.slope = select(-cell.along.yx * per / unit.y, vec2<f32>(0.0), level);
    rows.half = select(cell.reach * abs(per), vec2<f32>(VG_GUARD), level);
    return rows;
}

// The first and last pixel (x) of row `y` of the box `s` whose centre is in the rectangle around
// `at`, by the box's own rule.
fn vg_cell_span(s: VgTriSetup, rows: VgCellRows, at: vec2<f32>, y: i32) -> vec2<i32> {
    let middle = rows.slope * (at.y - f32(y) - 0.5);
    let lo = middle - rows.half;
    let hi = middle + rows.half;
    let first = i32(ceil(at.x + max(lo.x, lo.y) - 0.5));
    let last = i32(ceil(at.x + min(hi.x, hi.y) - 0.5)) - 1;
    return vec2<i32>(max(first, s.px0), min(last, s.px1));
}

// Draws the volume cell of vertex `v`, placed at `at` on the screen.
fn sw_draw_cell(cs: u32, cl: VgCluster, h: VgdPos, m: mat4x4<f32>, v: u32, at: vec4<f32>, size: vec2<f32>, visible: u32, instance: u32, id: u32, count_tiles: bool, anchor: vec2<i32>) {
    // A cell so small that no pixel's centre is near it needs no record.
    let camera = vg_cameras[vg_drawn_view].view_proj;
    let widest = 0.8661 * vg_cell_size(cl) * vg_cell_scale(m) * vec2<f32>(length(vec3<f32>(camera[0].x, camera[1].x, camera[2].x)), length(vec3<f32>(camera[0].y, camera[1].y, camera[2].y)));
    if (vg_cell_setup(at, widest / max(at.w, 1.0e-30) * 0.5 * size, vec2<i32>(size)).kind == VG_TRI_EMPTY) { return; }
    let cell = vg_cell_drawn(cs, cl, h, m, v, vec2<f32>(at.x, size.y - at.y) / size * 2.0 - 1.0);
    let unit = cell.unit / max(at.w, 1.0e-30) * 0.5 * size;
    let s = vg_cell_setup(at, vg_cell_extent(cell) * unit, vec2<i32>(size));
    if (!sw_draws(s)) { return; }
    if (count_tiles) {
        sw_count_box(s, anchor);
    }
    let rows = vg_cell_rows(cell, unit);
    let fade = vg_level_fade(visible);
    for (var y = s.py0; y <= s.py1; y++) {
        let span = vg_cell_span(s, rows, at.xy, y);
        for (var x = span.x; x <= span.y; x++) {
            let pixel = vec2<i32>(x, y);
            if (sw_leaves(pixel, s.z0, fade, cell.keep, instance)) { continue; }
            sw_write(pixel, s.z0, id);
            if (count_tiles) {
                vg_tc_add(u32(x) >> 4u, u32(y) >> 4u, anchor, 1u, 1u);
            }
        }
    }
}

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

    if (lid < n_tris && vg_is_cells(cl)) {
        // Its three corners are the cell.
        let v = vgd_tri(cs, cl, lid).x;
        // One whose place is a hole of its surface has nothing.
        if (v >= n_verts) {
            atomicAdd(&stats[VG_STAT_CLIPPED_TRIS], 1u);
        } else if (!(cuts && vga_rejects(alpha_mat, vga_alpha_level(alpha_mat, sh_uv[v], 0.0)))) {
            sw_draw_cell(cs, cl, h, m, v, sh_pos[v], size_f, first + idx, vis.instance, vg_vis_pack(first + idx, lid), count_tiles, anchor);
        }
    } else if (lid < n_tris) {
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
        if (sw_draws(s)) {
            if (s.kind == VG_TRI_FLOAT) {
                atomicAdd(&stats[VG_STAT_FLOAT_TRIS], 1u);
            }
            let vis_index = first + idx;
            let id = vg_vis_pack(vis_index, lid);

            if (count_tiles) {
                sw_count_box(s, anchor);
            }

            // Perspective-correct uv inputs and the footprint's mip level: set
            // up at the first pixel the triangle could still win, so a triangle
            // that covers no pixel center or loses every depth test pays nothing.
            var iw = vec3<f32>(0.0);
            var lod = 0.0;
            var uv_change = 0.0;
            var alpha_ready = false;

            // The share of pixels the triangle's thinned part keeps.
            let keep = vg_part_keep(ctx, cs, cl, m, ix.x);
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
                    } else {
                        c = vg_tri_cover_at(s, x, y);
                    }
                    let d = c.w;
                    if (d < 0.0) { continue; }
                    if (sw_leaves(vec2<i32>(x, y), d, fade, keep, vis.instance)) { continue; }
                    if (cuts && !alpha_ready) {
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
                    if (cuts) {
                        let wgt = c.xyz * iw;
                        let uv = (uva * wgt.x + uvb * wgt.y + uvc * wgt.z) / max(wgt.x + wgt.y + wgt.z, 1.0e-30);
                        var cut = alpha_mat;
                        if (hashed) {
                            cut.cutoff = mesh_hashed_threshold(uv, uv_change);
                        }
                        if (vga_rejects(cut, vga_alpha_level(alpha_mat, uv, lod))) { continue; }
                    }
                    sw_write(vec2<i32>(x, y), d, id);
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
