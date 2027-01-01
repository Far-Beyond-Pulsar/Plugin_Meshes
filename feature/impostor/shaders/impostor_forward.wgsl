//!use forward_output

// Mesh impostors lit as they are drawn (`helio_light_api::ForwardLighting`, bind
// group 3, whose markers come before this): what `impostor_draw.wgsl` finds at
// a pixel, sent through the lights' `forward_light` instead of into the
// G-buffer.

// `ForwardOutput` with the depth the march found.
struct ImpostorForwardOutput {
    @location(0) color:       vec4<f32>,
    @location(1) velocity:    vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@fragment
fn fs_main(in: VertexOutput) -> ImpostorForwardOutput {
    if impostor_dissolved(in) {
        discard;
    }
    let pixel = impostor_pixel(in);
    if !pixel.hit.hit {
        discard;
    }
    let shaded = impostor_shaded(in, pixel);
    // A texel stands for many small faces, none of which is known: the light's
    // face is the shading normal's.
    let radiance = forward_light(shaded.surface, shaded.world_position, shaded.surface.normal, in.clip.xy);
    let out = forward_output(radiance, shaded.motion);
    return ImpostorForwardOutput(out.color, out.velocity, shaded.depth);
}
