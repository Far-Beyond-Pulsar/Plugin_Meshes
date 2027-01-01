//!use gbuffer_output

// Mesh impostors in the G-buffer: what `impostor_draw.wgsl` (before this file)
// finds at a pixel, written as the surface the lighting reads.

fn impostor_shade(in: VertexOutput, pixel: ImpostorPixel) -> GBufferDepthOutput {
    let shaded = impostor_shaded(in, pixel);
    return gbuffer_depth_output(shaded.surface, GBUFFER_TAG_PLAIN, shaded.motion, shaded.depth);
}

@fragment
fn fs_main(in: VertexOutput) -> GBufferDepthOutput {
    if impostor_dissolved(in) {
        discard;
    }
    let pixel = impostor_pixel(in);
    if !pixel.hit.hit {
        discard;
    }
    return impostor_shade(in, pixel);
}
