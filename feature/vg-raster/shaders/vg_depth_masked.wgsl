// The cut-out test of a depth map (a shadow face): `vs_masked`
// (`vg_hw_raster_masked.wgsl`) with no colour target. Both faces of a triangle
// are kept, as every shadow caster's are: a leaf shades the ground whichever way
// it faces the light.

@fragment
fn fs_depth_masked(in: MVsOut) {
    // Derivatives first, in uniform control flow.
    let dx = dpdx(in.uv);
    let dy = dpdy(in.uv);
    let a = vga_load(in.material);
    if vga_is_masked(a) && vga_rejects(a, vga_alpha_grad(a, in.uv, dx, dy)) {
        discard;
    }
}
