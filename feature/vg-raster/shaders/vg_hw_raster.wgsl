// Tier 1: hardware visibility-buffer raster by vertex pulling.
//
// Drawn by two pipelines: one culls back faces, the other, for two-sided
// surfaces that cut nothing out, does not.
//
// One `draw_indirect` per triangle-count bin (32/64/96/128): vertex_count =
// 3 * bin cap, instance_count = clusters in the bin, first_instance = 0. The
// bin's first cluster in `vg_visible` arrives as `bin_first` (its range word,
// a stride-0 instance-rate attribute): the visible-cluster index is
// `instance_index + bin_first`, and `vertex_index / 3` the triangle. (An
// indirect first_instance is not used: wgpu on DX12 drops it from
// `instance_index` without indirect-call validation.) Triangles past
// the cluster's real count collapse to a clipped point. No material
// evaluation: the fragment stage writes the id word only.
//
// `vs_solid` and `fs_solid` draw a run that keeps every pixel it covers
// (`VgRasterConfig::keeps_every_pixel`): the same positions and ids, without the
// values the pixel tests read and without a `discard`, so a hidden fragment is
// rejected before its shader and depth is written early.
//
// Requires vg_format.wgsl, vg_bindings.wgsl (+ decode bindings), vg_decode.wgsl.

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) id: u32,
    // Frame-space position, for a clipped view's plane.
    @location(1) world: vec3<f32>,
    // The instance (a run drawn through another space clips per instance).
    @location(2) @interpolate(flat) instance: u32,
    // The share of pixels a thinned part keeps (`vg_part_keep`).
    @location(3) @interpolate(flat) keep: u32,
}

struct SolidVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) id: u32,
}

// Whether the pipeline draws a clipped view (`helio_frame_api::view::CLIP_CONSTANT`).
override HELIO_VIEW_CLIP: bool = false;

@vertex
fn vs_main(
    @builtin(vertex_index) vi: u32,
    @builtin(instance_index) draw_instance: u32,
    @location(0) bin_first: u32,
) -> VsOut {
    return vs_corner(vi, draw_instance + bin_first);
}

@vertex
fn vs_solid(
    @builtin(vertex_index) vi: u32,
    @builtin(instance_index) draw_instance: u32,
    @location(0) bin_first: u32,
) -> SolidVsOut {
    let v = vs_corner(vi, draw_instance + bin_first);
    return SolidVsOut(v.pos, v.id);
}

@fragment
fn fs_solid(in: SolidVsOut) -> @location(0) u32 {
    return in.id;
}

// Vertex `vi` of visible cluster `ii`.
fn vs_corner(vi: u32, ii: u32) -> VsOut {
    var out: VsOut;
    // Outside the clip volume and degenerate: discarded by clipping.
    out.pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    out.id = 0u;
    out.world = vec3<f32>(0.0);
    out.instance = 0u;
    out.keep = VG_COMPOSED_KEEP_ALL;

    let vis = vg_visible[ii];
    let cs = vis.cluster_slot;
    let cl = vgd_load_cluster(cs);
    let tri = vi / 3u;
    if (tri >= vgd_tri_count(cl)) {
        return out;
    }
    let ctx = vg_context(vis.instance);
    let m = vg_cluster_transform(ctx);
    var corner = vi % 3u;
    if (corner != 0u && vg_is_mirrored(m)) {
        corner = 3u - corner;
    }
    let idx = vgd_tri(cs, cl, tri);
    let mv = vg_vertex_transform(ctx, cl, cs, m, idx[corner]);
    // A corner of a part thinned out this frame sits at the part's centre: its
    // position is not decoded (`vg_placed_point`).
    var world = mv[3];
    if (!vg_collapsed(mv)) {
        world = vg_placed_point(mv, vgd_pos_block(cs, cl, ctx.asset_slot), idx[corner]);
    }
    out.pos = vg_placed_clip(world);
    out.world = world.xyz;
    out.id = vg_vis_pack(ii, tri);
    out.instance = vis.instance;
    out.keep = vg_part_keep(ctx, cs, cl, m, idx.x);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) u32 {
    if HELIO_VIEW_CLIP && vg_view_clipped(in.world) {
        discard;
    }
    if vg_dithered_out(in.keep, vec2<i32>(in.pos.xy)) || vg_dissolved(in.instance, vec2<i32>(in.pos.xy)) || vg_chain_clipped(in.instance, in.world, vec2<i32>(in.pos.xy)) {
        discard;
    }
    return in.id;
}
