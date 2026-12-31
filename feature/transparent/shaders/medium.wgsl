
//!use frame_media
// Pass-owned view effect: each fragment seen through the frame's medium at
// its own depth (the grid's mapping and composite are the frame's
// `frame_media`; `medium_before` is `medium_grid.wgsl`'s or
// `medium_front.wgsl`'s). Camera/material template remains independent of media.
struct TransparentMediumParameters {
    first: vec4<f32>,
    distances: vec4<f32>,
    albedo: vec4<f32>,
    emission: vec4<f32>,
}
@group(2) @binding(0) var integrated_medium: texture_3d<f32>;
@group(2) @binding(1) var medium_sampler: sampler;
@group(2) @binding(2) var<uniform> medium_parameters: TransparentMediumParameters;

// A layer's premultiplied `radiance` at `p`, in pixel `pixel`, seen through
// the medium: dimmed by the medium in front of it, plus the light the medium
// scatters in front of it in `share`, the part of the scene behind the layer
// hides. The scene colour behind already holds that in-scattered light, and the
// composite keeps the rest of it (`transmittance`), so it is counted once.
// Through a portal the frame's medium ends at the opening, as it does for the
// scene there.
fn apply_medium(radiance: vec3<f32>, share: vec3<f32>, p: vec3<f32>, pixel: vec2<i32>) -> vec3<f32> {
    let far = medium_parameters.distances.y;
    if far <= MEDIA_NEAR { return radiance; }
    let clip = cameras[helio_view].view_proj * vec4<f32>(p, 1.0);
    // view_proj is jittered; the froxel grid is not.
    let uv = (clip.xy / clip.w - cameras[helio_view].jitter_frame.xy) * vec2<f32>(0.5, -0.5) + 0.5;
    let from_eye = p - cameras[helio_view].position_near.xyz;
    let layer_depth = dot(from_eye, normalize(cameras[helio_view].forward_far.xyz));
    let depth = portal_media_depth(helio_view, pixel, layer_depth);
    if depth <= MEDIA_NEAR { return radiance; }
    // Along the ray, as the media's own distances are (a parallel view's rays
    // do not start at the eye).
    let distance = select(length(from_eye) * depth / layer_depth, depth, cameras[helio_view].proj[3][3] == 1.0);
    let fog = medium_before(pixel, uv, depth, distance, far);
    return media_seen(radiance, vec4<f32>(0.0, 0.0, 0.0, fog.a)) + max(fog.rgb, vec3<f32>(0.0)) * share;
}
