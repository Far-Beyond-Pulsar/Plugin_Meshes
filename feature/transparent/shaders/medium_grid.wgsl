
// The medium in front of a point, from the grid alone (the device has no room
// for more textures, or the frame's media have no picture of their own).
fn medium_before(pixel: vec2<i32>, uv: vec2<f32>, view_depth: f32, distance: f32, far: f32) -> vec4<f32> {
    let w = media_grid_w(view_depth, far, textureDimensions(integrated_medium).z);
    return textureSampleLevel(integrated_medium, medium_sampler, vec3<f32>(uv, w), 0.0);
}
