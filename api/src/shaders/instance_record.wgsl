// A placement in 32 bytes (helio-mesh-api `MESH_INSTANCE_RECORD_SNIPPET`,
// `//!use mesh_instance_record`): mirrors `instance_record.rs`.

// `MeshInstanceRecord`: position, then the axes as nine snorm16, the shared
// exponent (i8) and the random value (u8). 32 bytes.
struct MeshInstanceRecord {
    x: f32,
    y: f32,
    z: f32,
    axes: array<u32, 4>,
    last: u32,
}

fn mesh_record_snorm(word: u32, high: bool) -> f32 {
    return f32(select(bitcast<i32>(word << 16u) >> 16u, bitcast<i32>(word) >> 16u, high)) / 32767.0;
}

// The record's matrix, from mesh space to its owner's.
fn mesh_record_matrix(r: MeshInstanceRecord) -> mat4x4<f32> {
    let scale = exp2(f32(bitcast<i32>(r.last << 8u) >> 24u));
    let x = vec3<f32>(mesh_record_snorm(r.axes[0], false), mesh_record_snorm(r.axes[0], true), mesh_record_snorm(r.axes[1], false));
    let y = vec3<f32>(mesh_record_snorm(r.axes[1], true), mesh_record_snorm(r.axes[2], false), mesh_record_snorm(r.axes[2], true));
    let z = vec3<f32>(mesh_record_snorm(r.axes[3], false), mesh_record_snorm(r.axes[3], true), mesh_record_snorm(r.last, false));
    return mat4x4<f32>(
        vec4<f32>(x * scale, 0.0), vec4<f32>(y * scale, 0.0), vec4<f32>(z * scale, 0.0),
        vec4<f32>(r.x, r.y, r.z, 1.0));
}

// The record's random value, 0 to 255.
fn mesh_record_random(r: MeshInstanceRecord) -> u32 {
    return r.last >> 24u;
}
