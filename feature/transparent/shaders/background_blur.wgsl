// One level of the opaque scene's blur levels (`TransparentCompositePass`):
// the level above, averaged over 4x4 of its texels (four bilinear taps), so a
// rough glass reads the scene behind it blurred by its lobe's width.
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var linear_clamp: sampler;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    let positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VertexOutput;
    out.position = vec4<f32>(positions[index], 0.0, 1.0);
    return out;
}

@fragment
fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let texel = 1.0 / vec2<f32>(textureDimensions(source));
    // The target's pixel covers the 2x2 source texels around its centre.
    let uv = position.xy * 2.0 * texel;
    var sum = vec3<f32>(0.0);
    sum += textureSampleLevel(source, linear_clamp, uv + texel * vec2<f32>(-1.0, -1.0), 0.0).rgb;
    sum += textureSampleLevel(source, linear_clamp, uv + texel * vec2<f32>(1.0, -1.0), 0.0).rgb;
    sum += textureSampleLevel(source, linear_clamp, uv + texel * vec2<f32>(-1.0, 1.0), 0.0).rgb;
    sum += textureSampleLevel(source, linear_clamp, uv + texel * vec2<f32>(1.0, 1.0), 0.0).rgb;
    return vec4<f32>(sum * 0.25, 1.0);
}
