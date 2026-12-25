// The cut-out test of a depth map (a shadow face): `vs_masked`
// (`vg_hw_raster_masked.wgsl`) with no colour target. Both faces of a triangle
// are kept, as every shadow caster's are: a leaf shades the ground whichever way
// it faces the light. A volume cell keeps the same share of its texels in every frame: a map is
// drawn once and read for many.

@fragment
fn fs_depth_masked(in: MVsOut) {
    // Derivatives first, in uniform control flow.
    let dx = dpdx(in.uv);
    let dy = dpdy(in.uv);
    let a = vga_load(in.material);
    if any(abs(in.square) > vec2<f32>(1.0)) {
        discard;
    }
    if in.keep != VG_COMPOSED_KEEP_ALL && mesh_dissolve_mask(vec2<u32>(in.pos.xy), in.keep >> 16u, 0u) >= (in.keep & 0xffffu) {
        discard;
    }
    if vga_is_masked(a) && vga_rejects(a, vga_alpha_grad(a, in.uv, dx, dy)) {
        discard;
    }
}
