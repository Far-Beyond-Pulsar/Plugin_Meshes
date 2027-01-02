// The mesh's vertex colour (`helio_mesh_api::MESH_VERTEX_COLOR_SNIPPET`,
// `//!use mesh_vertex_color`): decodes the word `helio_mesh_api::PackedVertex`
// and a virtual-geometry cluster keep it in (`helio_mesh_api::pack_color`).

// Linear red, green and blue, and alpha. The bytes hold the colour sRGB
// encoded, so it is decoded at the vertices and blended as light between them.
fn mesh_color(packed: u32) -> vec4<f32> {
    let c = unpack4x8unorm(packed);
    let low = c.rgb / 12.92;
    let high = pow((c.rgb + 0.055) / 1.055, vec3<f32>(2.4));
    return vec4<f32>(select(high, low, c.rgb <= vec3<f32>(0.04045)), c.a);
}
