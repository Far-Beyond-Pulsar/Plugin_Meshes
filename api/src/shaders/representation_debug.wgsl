// The representation debug views (helio-mesh-api
// `REPRESENTATION_DEBUG_SNIPPET`, `//!use mesh_representation_debug`): the
// colours each drawer of mesh instances paints into the G-buffer albedo.

const MESH_DEBUG_REPRESENTATION: u32 = 140u;
const MESH_DEBUG_SWITCH_BAND: u32 = 141u;

const MESH_COLOUR_TRIANGLES: vec3<f32> = vec3<f32>(40.0, 90.0, 230.0) / 255.0;
const MESH_COLOUR_VIRTUAL_GEOMETRY: vec3<f32> = vec3<f32>(40.0, 215.0, 90.0) / 255.0;
const MESH_COLOUR_IMPOSTOR: vec3<f32> = vec3<f32>(255.0, 140.0, 15.0) / 255.0;

// The band of `mesh_impostor_switch_ratio` (`helio_mesh_api::SWITCH_BANDS`);
// negative: no ready impostor.
fn mesh_switch_band_colour(ratio: f32) -> vec3<f32> {
    if ratio < 0.0 { return vec3<f32>(70.0, 70.0, 70.0) / 255.0; }
    if ratio > 2.0 { return vec3<f32>(30.0, 50.0, 190.0) / 255.0; }
    if ratio > 1.25 { return vec3<f32>(30.0, 180.0, 210.0) / 255.0; }
    if ratio > 1.0 { return vec3<f32>(255.0, 230.0, 30.0) / 255.0; }
    if ratio > 0.8 { return vec3<f32>(255.0, 120.0, 15.0) / 255.0; }
    if ratio > 0.5 { return vec3<f32>(215.0, 40.0, 30.0) / 255.0; }
    return vec3<f32>(125.0, 40.0, 150.0) / 255.0;
}
