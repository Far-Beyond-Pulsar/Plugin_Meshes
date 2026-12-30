// Several depth maps of one atlas in one pass: each cluster lands in the tile of
// its instance's view (`vg_inst_view`) and is cut at the tile's edges, so one
// viewport, the whole atlas, serves the faces a cull holds together.
//
// After `vg_hw_raster.wgsl` or `vg_hw_raster_masked.wgsl`, whose vertex programs
// place the vertex, in a module that enables `clip_distances`.

// Where a view's tile is in the atlas's clip space: its half extents, then its
// centre (`depth::VgDepthTile`).
@group(0) @binding(11) var<uniform> vg_tiles: array<vec4<f32>, VG_INST_VIEWS>;

struct TileVsOut {
    @builtin(position) pos: vec4<f32>,
    // Inside the view's left, right, bottom and top edges.
    @builtin(clip_distances) inside: array<f32, 4>,
    // Of a cut-out surface (`DepthMaskedIn`).
    @location(1) uv: vec2<f32>,
    @location(2) @interpolate(flat) material: u32,
    @location(5) @interpolate(flat) keep: u32,
    @location(6) square: vec2<f32>,
}

// The vertex at `pos`, in the clip space of the view `vg_drawn_view`.
fn vg_in_tile(pos: vec4<f32>) -> TileVsOut {
    let tile = vg_tiles[vg_drawn_view];
    var out: TileVsOut;
    out.pos = vec4<f32>(pos.xy * tile.xy + tile.zw * pos.w, pos.zw);
    out.inside = array<f32, 4>(pos.w + pos.x, pos.w - pos.x, pos.w + pos.y, pos.w - pos.y);
    out.keep = VG_COMPOSED_KEEP_ALL;
    return out;
}
