// Debug images of the traced sun shadows over the final image.

struct DebugParams {
    // The debug view's mode.
    mode: u32,
}

@group(0) @binding(0) var<uniform> params: DebugParams;
@group(0) @binding(1) var debug_image: texture_2d<f32>;
@group(0) @binding(2) var history: texture_2d<u32>;

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return VsOut(vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0), vec2<f32>(p.x, 1.0 - p.y));
}

// Black, blue, cyan, green, yellow, red, white over 0..1.
fn heat(v: f32) -> vec3<f32> {
    var stops = array<vec3<f32>, 7>(vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(1.0));
    let x = clamp(v, 0.0, 1.0) * 6.0;
    let i = min(u32(x), 5u);
    return mix(stops[i], stops[i + 1u], x - f32(i));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let size = textureDimensions(history);
    let at = min(vec2<u32>(in.uv * vec2<f32>(size)), size - 1u);
    let term = unpack2x16float(textureLoad(history, at, 0).x).x;
    let data = textureLoad(debug_image, at, 0);
    if params.mode == 72u {
        return vec4<f32>(vec3<f32>(term), 1.0);
    }
    var v = 0.0;
    if params.mode == 73u {
        v = data.x / 48.0;
    } else if params.mode == 74u {
        v = data.y / 12.0;
    } else {
        v = data.z / 240.0;
    }
    var colour = heat(v);
    // The grid's cells, as a checker.
    if params.mode == 73u && data.w > 1.5 {
        colour = mix(colour, vec3<f32>(0.25), 0.3);
    }
    if data.w < 0.5 {
        colour = vec3<f32>(0.05);
    }
    return vec4<f32>(colour, 1.0);
}
