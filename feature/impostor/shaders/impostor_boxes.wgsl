//!use helio_prelude
//!use mesh_draw_rows

// The instance box views (cull result, residency, shadow casters): the cube
// around each listed instance's bounding sphere over the final image, its
// edges bright, its faces tinted. `impostor_debug_common.wgsl` follows.

struct BoxViewParams {
    // The debug view, `VIEW_*`.
    view: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> params: BoxViewParams;
@group(0) @binding(2) var<storage, read> instances: array<GpuInstanceData>;
@group(0) @binding(3) var<storage, read> coordinate_spaces: array<mat4x4<f32>>;
@group(0) @binding(4) var<storage, read> boxes: array<vec2<u32>>;
@group(0) @binding(5) var scene_depth: texture_depth_2d;

// `helio_pass_impostor::views`.
const VIEW_CULL: u32 = 145u;
const VIEW_RESIDENCY: u32 = 146u;
const CLASS_DRAWN: u32 = 1u;
const CLASS_AS_GEOMETRY: u32 = 2u;
const CLASS_PENDING: u32 = 4u;

struct BoxOutput {
    @builtin(position) clip: vec4<f32>,
    // Across the face, -1..1.
    @location(0) face: vec2<f32>,
    @location(1) @interpolate(flat) shown: u32,
    // The clip position's x, y and w, for the pixel's place in the frame's
    // depth (at its render resolution; the image is at the output's).
    @location(2) xyw: vec3<f32>,
}

@vertex
fn vs_box(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> BoxOutput {
    let entry = boxes[instance];
    let inst = instances[entry.x];
    let space = coordinate_spaces[instance_coordinate_space(inst.flags)];
    let center = (space * vec4<f32>(inst.bounds.xyz, 1.0)).xyz;
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let side = vertex / 6u;
    let axis = side / 2u;
    var q = quad[vertex % 6u];
    var out: BoxOutput;
    out.face = q;
    var n = vec3<f32>(0.0);
    var t = vec3<f32>(0.0);
    var b = vec3<f32>(0.0);
    n[axis] = 1.0;
    t[(axis + 1u) % 3u] = 1.0;
    b[(axis + 2u) % 3u] = 1.0;
    if (side & 1u) != 0u {
        n = -n;
        q = q.yx;
    }
    let corner = center + (n + t * q.x + b * q.y) * inst.bounds.w;
    out.clip = cameras[0].proj * (cameras[0].view * vec4<f32>(corner, 1.0));
    out.shown = entry.y;
    out.xyw = out.clip.xyw;
    return out;
}

fn box_colour(shown: u32, behind: bool) -> vec3<f32> {
    let kind = shown & 0xffu;
    if params.view == VIEW_CULL {
        if kind == CLASS_PENDING { return vec3<f32>(230.0, 40.0, 220.0) / 255.0; }
        if kind == CLASS_AS_GEOMETRY { return vec3<f32>(40.0, 90.0, 230.0) / 255.0; }
        if kind != CLASS_DRAWN { return vec3<f32>(120.0) / 255.0; }
        if behind { return vec3<f32>(215.0, 40.0, 30.0) / 255.0; }
        return vec3<f32>(40.0, 215.0, 90.0) / 255.0;
    }
    if params.view == VIEW_RESIDENCY {
        if kind == CLASS_PENDING { return vec3<f32>(215.0, 40.0, 30.0) / 255.0; }
        return impostor_hash_colour(shown >> 8u);
    }
    switch shown {
        case 1u: { return vec3<f32>(120.0) / 255.0; }
        case 2u: { return vec3<f32>(40.0, 90.0, 230.0) / 255.0; }
        case 3u: { return vec3<f32>(40.0, 215.0, 90.0) / 255.0; }
        case 4u: { return vec3<f32>(125.0, 40.0, 150.0) / 255.0; }
        case 5u: { return vec3<f32>(255.0, 230.0, 30.0) / 255.0; }
        case 6u: { return vec3<f32>(255.0, 120.0, 15.0) / 255.0; }
        default: { return vec3<f32>(215.0, 40.0, 30.0) / 255.0; }
    }
}

@fragment
fn fs_box(in: BoxOutput) -> @location(0) vec4<f32> {
    let size = vec2<f32>(textureDimensions(scene_depth));
    let ndc = in.xyw.xy / in.xyw.z;
    let uv = clamp(vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5), vec2<f32>(0.0), vec2<f32>(1.0));
    let held = textureLoad(scene_depth, vec2<i32>(min(uv * size, size - 1.0)), 0);
    // Reversed depth: the frame holds something nearer than this face.
    let behind = in.clip.z < held;
    // An edge is two pixels wide on screen, whatever the box's size.
    let pixel = max(fwidth(in.face), vec2<f32>(1e-6));
    let inside = (vec2<f32>(1.0) - abs(in.face)) / pixel;
    let edge = min(inside.x, inside.y) < 2.0;
    var alpha = select(0.07, 0.95, edge);
    if behind && !edge {
        alpha = 0.03;
    }
    return vec4<f32>(box_colour(in.shown, behind), alpha);
}
