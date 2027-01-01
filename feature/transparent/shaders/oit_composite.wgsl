//!use helio_prelude
// Resolves the transparent layers (`transparent.wgsl`) over the opaque scene
// colour: the scene behind, read where the layers' summed refraction sends
// it and blurred by their averaged level, times their coloured transmittance,
// plus their normalised radiance.
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
}

@group(0) @binding(0) var scene_color: texture_2d<f32>;
@group(0) @binding(1) var accumulation: texture_2d<f32>;
@group(0) @binding(2) var transmittance: texture_2d<f32>;
@group(0) @binding(3) var refraction: texture_2d<f32>;
// The opaque scene at half resolution and its smaller levels (a blur level
// `l` of `refraction` is about 2^l pixels wide; level 0 of this is 2 pixels).
@group(0) @binding(4) var background: texture_2d<f32>;
@group(0) @binding(5) var linear_clamp: sampler;
@group(0) @binding(6) var<storage, read> cameras: array<Camera, 2>;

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
    let pixel = vec2<i32>(position.xy);
    let scene = textureLoad(scene_color, pixel, 0);
    let kept = textureLoad(transmittance, pixel, 0);
    // No transparent layer here: the scene as it is.
    if all(kept >= vec4<f32>(1.0)) {
        return scene;
    }
    let accum = textureLoad(accumulation, pixel, 0);
    let refracted = textureLoad(refraction, pixel, 0);
    var behind = scene.rgb;
    if refracted.a > 1.0e-6 {
        let dims = vec2<f32>(textureDimensions(scene_color));
        let uv = clamp(position.xy / dims + refracted.xy, vec2<f32>(0.0), vec2<f32>(1.0));
        let level = refracted.z / refracted.a;
        behind = textureSampleLevel(scene_color, linear_clamp, uv, 0.0).rgb;
        let levels = f32(textureNumLevels(background));
        if level > 0.0 && levels > 0.0 && textureDimensions(background).x > 1u {
            // Level l is 2^l pixels: the background's level l - 1, blended in
            // from the sharp scene over the first level.
            let blurred = textureSampleLevel(background, linear_clamp, uv, clamp(level - 1.0, 0.0, levels - 1.0)).rgb;
            behind = mix(behind, blurred, clamp(level, 0.0, 1.0));
        }
    }
    let coverage = 1.0 - clamp(kept.a, 0.0, 1.0);
    // The layers hold light; the scene behind and its blur, scene colour.
    let radiance = accum.rgb / max(accum.a, 1.0e-5);
    let added = helio_scene_color(radiance * coverage, cameras[0].view_info.z);
    return vec4<f32>(behind * clamp(kept.rgb, vec3<f32>(0.0), vec3<f32>(1.0)) + added, scene.a);
}
