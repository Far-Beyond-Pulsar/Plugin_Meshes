// The marched overlay views (march steps, overdraw, hit or miss), appended
// after the drawer's program (`impostor_gbuffer.wgsl`): the frame's proxies
// marched again as the drawer marched them, with no depth test, summed per
// pixel. `impostor_overlay_resolve.wgsl` shows the sums.

// The frame's finished depth, to tell hits that stayed visible.
@group(0) @binding(6) var scene_depth: texture_depth_2d;

// Per pixel: fragments, hits, atlas samples / 64, hits still visible.
@fragment
fn fs_accumulate(in: VertexOutput) -> @location(0) vec4<f32> {
    let pixel = impostor_pixel(in);
    var shown = 0.0;
    if pixel.hit.hit {
        let world = vec4<f32>(impostor_hit_world(in, pixel), 1.0);
        let clip = cameras[0].proj * (cameras[0].view * world);
        // Reversed depth: the hit is hidden where the frame holds something
        // nearer.
        let held = textureLoad(scene_depth, vec2<i32>(in.clip.xy), 0);
        shown = select(0.0, 1.0, clip.z / clip.w >= held * (1.0 - 1e-4));
    }
    return vec4<f32>(1.0, select(0.0, 1.0, pixel.hit.hit), f32(pixel.hit.steps) / 64.0, shown);
}
