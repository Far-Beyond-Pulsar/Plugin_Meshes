//!use gi_common
//!use gi_sample
// The light grid: the probes' light through the view's volume, read once a cell
// (`light_grid_fill.wgsl`) for the layers that take it smoothly
// (`surroundings_probes.wgsl`). Cells are even across the screen and grow with
// depth, as the probes' spacing does. Four slabs of the volume follow each
// other in the texture, one an L1 harmonic: rgb its coefficients times the
// share the probes hold, the first slab's a that share.
const LIGHT_GRID: vec3<u32> = vec3<u32>(64u, 36u, 48u);

// The view depths of the grid's two ends, from the probes' own reach: two of
// the finest spacings, half the coarsest level's side.
fn light_grid_ends() -> vec2<f32> {
    return vec2<f32>(
        2.0 * frame_gi.levels[0].origin.w,
        0.5 * f32(GI_SIDE) * frame_gi.levels[GI_LEVELS - 1u].origin.w,
    );
}
