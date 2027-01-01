// Tier 1 for alpha-tested (masked) clusters: the vertex-pulling raster of
// `vg_hw_raster.wgsl` plus the programmable part. The vertex stage also
// decodes uv0 and the cluster's material row; the fragment stage samples the
// base-color alpha with the interpolated uv and `discard`s below the cutoff,
// otherwise it writes the same vis id. A composed plant of a table that asks for
// it (`VG_COMPOSED_HASHED_CUT_OUT`) is cut at the hashed threshold instead of
// the material's (`mesh_hashed_threshold`), as the classic near drawer's
// hashed leaves are. Back faces are discarded in the
// fragment stage for single-sided materials (the pipeline culls nothing, so
// two-sided foliage keeps both faces).
//
// One `draw_indirect` per triangle-count bin, as in `vg_hw_raster.wgsl`.
// Separate pipeline: the opaque pipeline has no texture bindings and no
// branches.
//
// Requires vg_format.wgsl, vg_bindings.wgsl (+ decode bindings), vg_decode.wgsl,
// the vg_alpha bindings, vg_alpha.wgsl + vg_alpha_uv.wgsl and the meshes'
// `HASHED_ALPHA_WGSL`.

struct MVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) id: u32,
    @location(1) uv: vec2<f32>,
    @location(2) @interpolate(flat) material: u32,
    // Frame-space position, for a clipped view's plane.
    @location(3) world: vec3<f32>,
    // The instance (a run drawn through another space clips per instance).
    @location(4) @interpolate(flat) instance: u32,
    // The share of pixels a thinned part (`vg_part_keep`) or a volume cell (`vg_cell_drawn`) keeps.
    @location(5) @interpolate(flat) keep: u32,
    // Where in a cell's rectangle, from -1 to 1 each way; 0 on a triangle.
    @location(6) square: vec2<f32>,
    // The level fade word (`vg_level_fade`).
    @location(7) @interpolate(flat) fade: u32,
    // 1: cut at the hashed threshold.
    @location(8) @interpolate(flat) hashed: u32,
}

// Whether the pipeline draws a clipped view (`helio_frame_api::view::CLIP_CONSTANT`).
override HELIO_VIEW_CLIP: bool = false;

@vertex
fn vs_masked(
    @builtin(vertex_index) vi: u32,
    @builtin(instance_index) draw_instance: u32,
    @location(0) bin_first: u32,
) -> MVsOut {
    return hw_masked_vertex(vi, draw_instance + bin_first);
}

// Vertex `vi` of visible cluster `ii`.
fn hw_masked_vertex(vi: u32, ii: u32) -> MVsOut {
    var out: MVsOut;
    out.pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    out.id = 0u;
    out.uv = vec2<f32>(0.0);
    out.material = 0u;
    out.world = vec3<f32>(0.0);
    out.instance = 0u;
    out.keep = VG_COMPOSED_KEEP_ALL;
    out.square = vec2<f32>(0.0);
    out.fade = VG_LEVEL_FADE_ALL;
    out.hashed = 0u;

    let vis = vg_visible[ii];
    let cs = vis.cluster_slot;
    let cl = vgd_load_cluster(cs);
    let tri = vi / 3u;
    if (tri >= vgd_tri_count(cl)) {
        return out;
    }
    let ctx = vg_context(vis.instance);
    let m = vg_cluster_transform(ctx);
    if (vg_is_cells(cl)) {
        let h = vgd_pos_block(cs, cl, ctx.asset_slot);
        let v = vgd_tri(cs, cl, tri).x;
        let world = m * vec4<f32>(vgd_pos(h, v), 1.0);
        // The least triangle with two sides along the rectangle's, its front to the view.
        let at = vi % 3u;
        out.square = vec2<f32>(select(-1.0, 3.0, at == 1u), select(-1.0, 3.0, at == 2u));
        out.pos = vg_placed_clip(world);
        let cell = vg_cell_drawn(cs, cl, h, m, v, out.pos.xy / max(out.pos.w, 1.0e-30));
        out.pos += vec4<f32>(vg_cell_corner(cell, out.square) * cell.unit, 0.0, 0.0);
        out.id = vg_vis_pack(ii, tri);
        out.instance = vis.instance;
        out.keep = cell.keep;
        out.fade = vg_level_fade(ii);
        out.world = world.xyz;
        out.uv = vga_uv0(cs, h, v);
        out.material = vg_material_of(ctx, cl);
        return out;
    }
    var corner = vi % 3u;
    if (corner != 0u && vg_is_mirrored(m)) {
        corner = 3u - corner;
    }
    let idx = vgd_tri(cs, cl, tri);
    let mv = vg_vertex_transform(ctx, cl, cs, m, idx[corner]);
    out.id = vg_vis_pack(ii, tri);
    out.instance = vis.instance;
    out.keep = vg_part_keep(ctx, cs, cl, m, idx.x);
    out.fade = vg_level_fade(ii);
    let blk = vgd_pos_block(cs, cl, ctx.asset_slot);
    // A corner of a part thinned out this frame sits at the part's centre: its
    // position is not decoded (`vg_placed_point`).
    let world = vg_placed_point(mv, blk, idx[corner]);
    out.pos = vg_placed_clip(world);
    out.world = world.xyz;
    out.uv = vga_uv0(cs, blk, idx[corner]);
    out.material = vg_material_of(ctx, cl);
    out.hashed = u32(vg_inst_composed(vg_instances[vis.instance]) && (vg_composed_parts.header.forced_level & VG_COMPOSED_HASHED_CUT_OUT) != 0u);
    return out;
}

@fragment
fn fs_masked(in: MVsOut, @builtin(front_facing) front: bool) -> @location(0) u32 {
    // Derivatives first, in uniform control flow.
    let dx = dpdx(in.uv);
    let dy = dpdy(in.uv);
    let a = vga_load(in.material);
    if any(abs(in.square) > vec2<f32>(1.0)) {
        discard;
    }
    if HELIO_VIEW_CLIP && vg_view_clipped(in.world) {
        discard;
    }
    if vg_level_faded_out(in.fade, in.instance, vec2<i32>(in.pos.xy)) || vg_dithered_out(in.keep, vec2<i32>(in.pos.xy)) || vg_dissolved(in.instance, vec2<i32>(in.pos.xy)) || vg_chain_clipped(in.instance, in.world, vec2<i32>(in.pos.xy)) {
        discard;
    }
    if (!front && !vga_double_sided(a)) {
        discard;
    }
    // A surface that cuts nothing out comes here only with the cull's families off
    // (`fit_surface_bins`).
    if (vga_is_masked(a)) {
        var cut = a;
        if (in.hashed != 0u) {
            cut.cutoff = mesh_hashed_threshold(in.uv, max(length(dx), length(dy)));
        }
        if (vga_rejects(cut, vga_alpha_grad(a, in.uv, dx, dy))) {
            discard;
        }
    }
    return in.id;
}
