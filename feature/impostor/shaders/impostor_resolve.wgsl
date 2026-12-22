// The compute march's shading: each pixel it covered, shaded once from the
// instance and distance it wrote, as the raster drawer shades a hit
// (`impostor_shade` of `impostor_gbuffer.wgsl`, before this file, whose
// `instances` here are the march's gathered rows).

struct ImpostorItem {
    low: u32,
    high: u32,
    key: u32,
    slot: u32,
    nearest: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(30) var<storage, read> items: array<ImpostorItem>;
@group(0) @binding(31) var<storage, read> visibility_in: array<vec2<u32>>;

@vertex
fn vs_resolve(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let corner = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_resolve(@builtin(position) position: vec4<f32>) -> GBufferDepthOutput {
    let pixel = vec2<u32>(position.xy);
    let held = visibility_in[pixel.y * u32(globals.screen.x) + pixel.x];
    if held.x == 0u {
        discard;
    }
    let index = (held.x & 0x3fffffffu) - 1u;
    let item = items[index];
    let inst = instances[index];
    impostor_bind(atlas_table[item.slot].x);
    let ray = impostor_ray(inst, impostor_pixel_through(inst, pixel), pixel, item.key);
    // The view the march met it in, and its surface where it found it.
    let cell = impostor_view_blend(impostor.mapping, impostor.grid, -ray.direction).cells[held.x >> 30u];
    let frame = impostor_frame(ray.level, cell, ray.origin, ray.direction);
    var hit: ImpostorHit;
    impostor_read_hit(frame, bitcast<f32>(held.y), ray.lod, ray.xi, &hit);
    let base = VertexOutput(vec4<f32>(position.xy, 0.0, 1.0), vec3<f32>(0.0), index);
    return impostor_shade(base, ImpostorPixel(ray.origin, ray.direction, ray.level, hit));
}
