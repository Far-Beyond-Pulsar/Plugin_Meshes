// Shows the marched overlay's per-pixel sums (`impostor_overlay.wgsl`) over
// the final image; `impostor_debug_common.wgsl` before it.

struct ResolveParams {
    // The debug view, `VIEW_*`.
    view: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: ResolveParams;
@group(0) @binding(1) var sums: texture_2d<f32>;

// `helio_pass_impostor::views`.
const VIEW_STEPS: u32 = 142u;
const VIEW_OVERDRAW: u32 = 143u;

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_resolve(@builtin(vertex_index) i: u32) -> VsOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return VsOut(vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0), vec2<f32>(p.x, 1.0 - p.y));
}

@fragment
fn fs_resolve(in: VsOut) -> @location(0) vec4<f32> {
    let size = textureDimensions(sums);
    let at = min(vec2<u32>(in.uv * vec2<f32>(size)), size - 1u);
    let sum = textureLoad(sums, at, 0);
    // No proxy here: the image, dimmed.
    if sum.x < 0.5 {
        return vec4<f32>(0.0, 0.0, 0.0, 0.75);
    }
    var colour: vec3<f32>;
    if params.view == VIEW_STEPS {
        colour = impostor_heat(sum.z * 64.0 / 512.0);
    } else if params.view == VIEW_OVERDRAW {
        colour = impostor_heat((sum.x - 1.0) / 63.0);
    } else if sum.w >= 0.5 {
        colour = vec3<f32>(40.0, 215.0, 90.0) / 255.0;
    } else if sum.y >= 0.5 {
        colour = vec3<f32>(255.0, 230.0, 30.0) / 255.0;
    } else {
        colour = vec3<f32>(215.0, 40.0, 30.0) / 255.0;
    }
    return vec4<f32>(colour, 0.93);
}
