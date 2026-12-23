//!use helio_prelude
// Fills the light grid (`light_grid.wgsl`, composed ahead of this).
@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> frame_gi: GiFrame;
@group(0) @binding(2) var<storage, read> gi_probes: array<u32>;
@group(0) @binding(3) var light_grid_out: texture_storage_3d<rgba16float, write>;

// The eye-relative point at `uv` of the screen and `depth` in front of the eye.
fn light_grid_point(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let forward = normalize(cameras[0].forward_far.xyz);
    // At infinity (w 0) under perspective, on the far plane (w 1) without.
    let far = cameras[0].view_proj_inv * vec4<f32>(helio_uv_to_ndc(uv), 0.0, 1.0);
    let along = far.xyz - far.w * cameras[0].position_near.xyz;
    if abs(cameras[0].proj[3][3]) > 0.5 { return along + forward * (depth - dot(along, forward)); }
    return along * (depth / dot(along, forward));
}

@compute @workgroup_size(4, 4, 4)
fn light_grid_fill(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = (vec3<f32>(id) + 0.5) / vec3<f32>(LIGHT_GRID);
    let ends = light_grid_ends();
    let here = gi_point_light_filled(light_grid_point(at.xy, ends.x * pow(ends.y / ends.x, at.z)));
    let harmonics = transpose(here.light);
    for (var k = 0u; k < 4u; k++) {
        textureStore(light_grid_out, id + vec3<u32>(0u, 0u, k * LIGHT_GRID.z),
            vec4<f32>(harmonics[k], select(0.0, here.held, k == 0u)));
    }
}
