// A vertex's facet (`helio_mesh_api::FACETS_SNIPPET`, `//!use mesh_facets`): the
// top byte of `helio_mesh_api::PackedVertex::normal`, as `mark_facets` stores it.
// The width's exponent plus 21 in the upper five bits, the turn at the facet's
// sides in steps of 0.12 in the lower three; 0: no facet.

// The byte in a packed normal.
fn mesh_facet(normal: u32) -> u32 {
    return normal >> 24u;
}

// A pixel's size on the surface it shows, from how far the point on it moves to
// the next pixel along each screen axis: the side of the square as large as the
// pixel's parallelogram there, so that a strip seen along its length counts
// neither as wide as it is long nor as if it were seen face on.
fn mesh_pixel_size(dx: vec3<f32>, dy: vec3<f32>) -> f32 {
    return sqrt(length(cross(dx, dy)));
}

// The squared turn of the normal that a pixel of `pixel` (the facet's units)
// covers and its triangle does not show (`specular_aa_facet_turn`). None while the
// facet is two pixels wide, where every one of them is sampled and its highlight
// is real; all of the turn at its sides from one pixel on, and past that as much
// more as there are facets across the pixel.
fn mesh_facet_turn(facet: u32, pixel: f32) -> f32 {
    if facet == 0u { return 0.0; }
    let across = pixel * exp2(21.0 - f32(facet >> 3u));
    let turn = f32(facet & 7u) * 0.12 * clamp(across, 1.0, 16.0);
    return turn * turn * clamp(2.0 * across - 1.0, 0.0, 1.0);
}
