// An impostor's proxy: the box of its baked mesh, placed as an instance, which
// the G-buffer and shadow drawers march from. Appended after the march
// (`impostor_march.wgsl`); the including shader binds `instances` and
// `coordinate_spaces`.

// The mesh's own placement: its coordinate space, then its transform.
fn impostor_world(inst: GpuInstanceData) -> mat4x4<f32> {
    return coordinate_spaces[instance_coordinate_space(inst.flags)] * inst.transform;
}

// Frame space to mesh space, for points (`w` 1) and vectors (`w` 0). The
// spaces are rigid and the normal matrix is the inverse transpose.
fn impostor_local(inst: GpuInstanceData, v: vec3<f32>, w: f32) -> vec3<f32> {
    let space = coordinate_spaces[instance_coordinate_space(inst.flags)];
    let rotation = mat3x3<f32>(space[0].xyz, space[1].xyz, space[2].xyz);
    let content = transpose(rotation) * (v - space[3].xyz * w) - inst.transform[3].xyz * w;
    let normal_mat = mat3x3<f32>(inst.normal_mat_0.xyz, inst.normal_mat_1.xyz, inst.normal_mat_2.xyz);
    return transpose(normal_mat) * content;
}

// Vertex `vertex` of the box's twelve triangles, in mesh space: corner bit 0:
// x, bit 1: y, bit 2: z; faces wound counter-clockwise seen from outside, a
// mirroring transform's wound back.
fn impostor_corner(inst: GpuInstanceData, vertex: u32) -> vec3<f32> {
    var corners = array<u32, 36>(
        0u, 4u, 6u, 0u, 6u, 2u,
        1u, 3u, 7u, 1u, 7u, 5u,
        0u, 1u, 5u, 0u, 5u, 4u,
        2u, 6u, 7u, 2u, 7u, 3u,
        0u, 2u, 3u, 0u, 3u, 1u,
        4u, 5u, 7u, 4u, 7u, 6u,
    );
    var order = vertex;
    if instance_mirrors(inst) {
        let at = vertex % 3u;
        if at != 0u {
            order = vertex - at + (3u - at);
        }
    }
    let corner = corners[order];
    let pad = vec3<f32>(2.0 * impostor.radius / f32(impostor.square));
    let at_corner = vec3<f32>(f32(corner & 1u), f32((corner >> 1u) & 1u), f32((corner >> 2u) & 1u));
    return mix(impostor.bounds_min - pad, impostor.bounds_max + pad, at_corner);
}

// Two draws in 0..1 for a pixel that, over the frames, cover 0..1 evenly instead of by chance: the
// pixel's interleaved-gradient value (neighbouring pixels differ like blue noise, not like white),
// moved on every frame by the golden ratio's steps (the R2 sequence's two generators), so that a
// pixel's draws after a few frames are spread over the range and the temporal resolve's average
// reaches the expectation sooner than random draws do. `key` (the instance) offsets the pattern so two
// boxes over one pixel do not draw alike. Same cost as a hash.
fn impostor_stratified(pixel: vec2<u32>, frame: u32, key: u32) -> vec2<f32> {
    let p = vec2<f32>(pixel);
    let shift = fract(f32(key & 0xffffu) * 0.7548776662);
    let a = fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
    let b = fract(52.9829189 * fract(dot(p.yx + vec2<f32>(37.0, 17.0), vec2<f32>(0.06711056, 0.00583715))));
    let n = f32(frame & 0xffffu);
    return vec2<f32>(fract(a + shift + n * 0.7548776662), fract(b + shift + n * 0.5698402909));
}

// Four uniform draws in 0..1 from a seed.
fn impostor_random(v: vec4<u32>) -> vec4<f32> {
    var x = v * 1664525u + vec4<u32>(1013904223u);
    x.x += x.y * x.w;
    x.y += x.z * x.x;
    x.z += x.x * x.y;
    x.w += x.y * x.z;
    x ^= x >> vec4<u32>(16u);
    x.x += x.y * x.w;
    x.y += x.z * x.x;
    x.z += x.x * x.y;
    x.w += x.y * x.z;
    return vec4<f32>(x >> vec4<u32>(8u)) / 16777216.0;
}
