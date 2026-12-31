// The points of an impostor bake as the materials' binning reads them
// (`BAKE_KERNEL`): each point's program is its own.

struct BakeHeader {
    count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct BakePoint {
    position: vec3<f32>,
    material: u32,
    normal: vec3<f32>,
    program: u32,
    tangent: vec4<f32>,
    direction: vec3<f32>,
    ray: u32,
    uv: vec2<f32>,
    duv_dx: vec2<f32>,
    duv_dy: vec2<f32>,
    t: f32,
    triangle: u32,
    color: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> bake_header: BakeHeader;
@group(0) @binding(1) var<storage, read> bake_points: array<BakePoint>;

fn material_point_count() -> u32 {
    return min(bake_header.count, arrayLength(&bake_points));
}

fn material_point_program(i: u32) -> u32 {
    return bake_points[i].program;
}
