//!use shadow_atlas
//!use mesh_draw_rows

// A mesh impostor as a caster of the sun's shadow faces: the box of the baked
// mesh, and in each of its texels one march of the light's ray against the
// atlas (`impostor_march.wgsl`, appended with `impostor_proxy.wgsl`). A hit
// writes the surface's own depth; a miss writes nothing.
//
// The view and the coverage threshold are drawn once per texel of the light's
// plane and instance, never per frame: a cached face holds the same depth
// however often it is redrawn, and its filter averages neighbouring draws to
// the atlas's coverage.

// Whether `fs_main` declares its depth conservative over a front face
// (`impostors.shadow_early_depth`).
override IMPOSTOR_SHADOW_CONSERVATIVE: bool = false;

struct FaceIndex {
    value: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> shadow_matrices: array<LightMatrix>;
@group(0) @binding(1) var<storage, read> instances: array<GpuInstanceData>;
@group(0) @binding(2) var<storage, read> coordinate_spaces: array<mat4x4<f32>>;
@group(0) @binding(3) var<uniform> face: FaceIndex;
@group(0) @binding(4) var<storage, read> visible: array<u32>;

struct VertexOutput {
    @builtin(position) clip: vec4<f32>,
    // The box's point, in mesh space and in frame space.
    @location(0) local: vec3<f32>,
    @location(1) world: vec3<f32>,
    @location(2) @interpolate(flat) instance: u32,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32, @location(15) slot: u32) -> VertexOutput {
    let index = visible[slot];
    let inst = instances[index];
    var out: VertexOutput;
    out.local = impostor_corner(inst, vertex);
    let world = impostor_world(inst) * vec4<f32>(out.local, 1.0);
    out.world = world.xyz;
    out.clip = shadow_matrices[face.value].mat * world;
    out.instance = index;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @builtin(frag_depth) f32 {
    let inst = instances[in.instance];
    let m = shadow_matrices[face.value].mat;
    // An orthographic face: its rows are the light's axes, scaled.
    let right = normalize(vec3<f32>(m[0][0], m[1][0], m[2][0]));
    let up = normalize(vec3<f32>(m[0][1], m[1][1], m[2][1]));
    let away = normalize(vec3<f32>(m[0][2], m[1][2], m[2][2]));
    let texel = shadow_texel_world(face.value, in.world);
    // The light's ray in mesh space; its length there is mesh units a world
    // unit.
    let along = impostor_local(inst, away, 0.0);
    let scale = length(along);
    let direction = along / scale;
    let origin = in.local - direction * (4.0 * impostor.radius);
    // The texel of the light's plane the ray runs through: cascades move by
    // whole texels, so it keeps its draws.
    let cell = vec2<i32>(floor(vec2<f32>(dot(in.world, right), dot(in.world, up)) / texel));
    var xi = impostor_random(vec4<u32>(bitcast<vec2<u32>>(cell), inst.object_row, 0x5ad0u));
    // The texel's mean normal: no per-sample draw in a depth.
    xi.z = 0.0;
    let hit = impostor_trace(impostor_level(texel * scale), origin, direction, xi);
    if !hit.hit {
        discard;
    }
    let world = impostor_world(inst) * vec4<f32>(origin + direction * hit.t, 1.0);
    let depth = (m * world).z;
    if depth < 0.0 || depth > 1.0 {
        discard;
    }
    // Never nearer the light than the front face rasterised here (rounding at
    // a face).
    return select(depth, max(depth, in.clip.z), IMPOSTOR_SHADOW_CONSERVATIVE);
}
