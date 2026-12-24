
@group(2) @binding(3) var soft_medium: texture_3d<f32>;
@group(2) @binding(4) var media_front: texture_2d_array<f32>;
@group(2) @binding(5) var media_front_reach: texture_2d<f32>;

// The medium in front of a point, the detailed media as sharp as the picture
// around the surface shows them (`helio_frame_api::media::MediaFront`).
fn medium_before(pixel: vec2<i32>, uv: vec2<f32>, view_depth: f32, distance: f32, far: f32) -> vec4<f32> {
    return media_before(integrated_medium, soft_medium, medium_sampler, far,
        media_front, media_front_reach, pixel, uv, view_depth, distance);
}
