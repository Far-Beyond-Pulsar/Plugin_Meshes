// How the cut-out rasters draw a volume cell (`vg_cells.wgsl`): a rectangle around the vertex that
// faces the view, in the shape of what is in the cell. Each of its pixels is the cell's or left to
// what is behind, by its cover, through the dither every thinned surface has (`vg_dithered_out`):
// still without a temporal resolve, moving with the frame under one. A surface that cuts out shapes
// is asked once a cell, at the place its leaf was picked, whether that is one of the holes.
//
// A cell has no back, also of a one-sided surface: its leaf was picked from every side of what is
// in its cube, and what the view sees of a closed surface is always a side that faces it.
//
// Requires vg_format.wgsl, vg_bindings.wgsl, vg_decode.wgsl, vg_cells.wgsl.

struct VgCellDrawn {
    // Half a cell's size in clip space (over the clip w: in ndc), across and up.
    unit: vec2<f32>,
    // The way the rectangle is longest and half its length and width, in those units.
    along: vec2<f32>,
    reach: vec2<f32>,
    // The share of its pixels it keeps, as `vg_part_keep` gives a part's.
    keep: u32,
}

// How the cell at vertex `v`, seen at `ndc`, is drawn in the view the last `vg_cluster_transform`
// is drawn in.
fn vg_cell_drawn(cs: u32, cl: VgCluster, h: VgdPos, m: mat4x4<f32>, v: u32, ndc: vec2<f32>) -> VgCellDrawn {
    let cell = vg_cell_surface(cs, h, v);
    let camera = vg_cameras[vg_drawn_view];
    let place = vgd_pos(h, v);
    let toward = vg_toward_eye(camera.view, camera.proj, camera.position_near.xyz, (m * vec4<f32>(place, 1.0)).xyz);
    let seen = vg_cell_seen(cell.cover, vg_cell_turned(cell.normal, m, toward));

    // A row of the view's projection is as long as it stretches that way.
    let vp = camera.view_proj;
    let stretch = vec2<f32>(length(vec3<f32>(vp[0].x, vp[1].x, vp[2].x)), length(vec3<f32>(vp[0].y, vp[1].y, vp[2].y)));
    let scale = vg_cell_scale(m);
    // A step along the axis moves the place in the picture by this much of what a step across
    // the view does.
    let moved = vp * vec4<f32>((m * vec4<f32>(cell.axis, 0.0)).xyz / max(scale, 1.0e-30), 0.0);
    let shown = vg_cell_footprint((moved.xy - ndc * moved.w) / stretch, cell.shape, seen);

    var out: VgCellDrawn;
    out.unit = 0.5 * vg_cell_size(cl) * scale * stretch;
    out.along = shown.along;
    out.reach = shown.size;
    let level = u32(shown.keep * f32(VG_COMPOSED_KEEP_ONE) + 0.5);
    out.keep = VG_COMPOSED_KEEP_ALL;
    if level < VG_COMPOSED_KEEP_ONE {
        out.keep = level | (mesh_dissolve_key(place) << 16u);
    }
    return out;
}

// Where `at`, a place in the rectangle from -1 to 1 along it and across it, is around the cell, in
// its units.
fn vg_cell_corner(cell: VgCellDrawn, at: vec2<f32>) -> vec2<f32> {
    let q = at * cell.reach;
    return vec2<f32>(cell.along.x * q.x - cell.along.y * q.y, cell.along.y * q.x + cell.along.x * q.y);
}

// How far the rectangle goes across and up, in the cell's units.
fn vg_cell_extent(cell: VgCellDrawn) -> vec2<f32> {
    let along = abs(cell.along);
    return vec2<f32>(dot(along, cell.reach), dot(along.yx, cell.reach));
}

// Whether `q`, from the cell in its units, is in the rectangle. A place on its edge is: whose of two
// squares side by side it is, their boxes of pixels say (`vg_cell_setup`).
fn vg_cell_has(cell: VgCellDrawn, q: vec2<f32>) -> bool {
    let at = vec2<f32>(dot(q, cell.along), dot(q, vec2<f32>(-cell.along.y, cell.along.x)));
    return all(abs(at) <= cell.reach * 1.00001);
}
