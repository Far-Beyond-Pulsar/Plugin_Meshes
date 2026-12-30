// How the cut-out rasters draw a volume cell (`vg_cells.wgsl`): a square around the vertex that
// faces the view. Each of its pixels is the cell's or left to what is behind, by its cover,
// through the dither every thinned surface has (`vg_dithered_out`): still without a temporal
// resolve, moving with the frame under one. A surface that cuts out shapes is asked once a cell,
// at the place its leaf was picked, whether that is one of the holes.
//
// A cell has no back, also of a one-sided surface: its leaf was picked from every side of what is
// in its cube, and what the view sees of a closed surface is always a side that faces it.
//
// Requires vg_format.wgsl, vg_bindings.wgsl, vg_decode.wgsl, vg_cells.wgsl.

// Half the square's edge in clip space (over the clip w: in ndc), across and up, in the view the
// last `vg_cluster_transform` is drawn in.
fn vg_cell_reach(cl: VgCluster, m: mat4x4<f32>) -> vec2<f32> {
    // A row of the view's projection is as long as it stretches that way.
    let vp = vg_cameras[vg_drawn_view].view_proj;
    let across = length(vec3<f32>(vp[0].x, vp[1].x, vp[2].x));
    let up = length(vec3<f32>(vp[0].y, vp[1].y, vp[2].y));
    return 0.5 * vg_cell_size(cl) * vg_cell_scale(m) * vec2<f32>(across, up);
}

// The share of its pixels the cell at vertex `v` keeps in the view `vg_cell_reach` is for, as
// `vg_part_keep` gives a part's.
fn vg_cell_keep(cs: u32, h: VgdPos, m: mat4x4<f32>, v: u32) -> u32 {
    let surface = vg_cell_surface(cs, h, v);
    let camera = vg_cameras[vg_drawn_view];
    let toward = vg_toward_eye(camera.view, camera.proj, camera.position_near.xyz, (m * vec4<f32>(vgd_pos(h, v), 1.0)).xyz);
    let cover = vg_cell_seen(surface.w, vg_cell_turned(surface.xyz, m, toward));
    let level = u32(cover * f32(VG_COMPOSED_KEEP_ONE) + 0.5);
    if level >= VG_COMPOSED_KEEP_ONE {
        return VG_COMPOSED_KEEP_ALL;
    }
    return level | (mesh_dissolve_key(vgd_pos(h, v)) << 16u);
}
