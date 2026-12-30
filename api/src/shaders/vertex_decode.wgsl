// Mesh vertex buffer decode (`helio_mesh_api::MESH_VERTEX_DECODE_SNIPPET`,
// `//!use mesh_vertex_decode`): decodes packed mesh vertices from
// `vertices: array<u32>` (`helio_mesh_api::MESH_VERTICES`).

// `helio_mesh_api::PackedVertex` in `u32` words: position (words 0-2), UV0
// (3-4), UV1 (5, float16x2), the snorm8x4 normal (6) and tangent (7), whose
// w is the bitangent's sign, and the colour (8, `mesh_color`).
const MESH_VERTEX_WORDS: u32 = 9u;

fn mesh_vertex_position(v: u32) -> vec3<f32> {
    let at = v * MESH_VERTEX_WORDS;
    return vec3<f32>(bitcast<f32>(vertices[at]), bitcast<f32>(vertices[at + 1u]), bitcast<f32>(vertices[at + 2u]));
}

fn mesh_vertex_uv(v: u32) -> vec2<f32> {
    let at = v * MESH_VERTEX_WORDS + 3u;
    return vec2<f32>(bitcast<f32>(vertices[at]), bitcast<f32>(vertices[at + 1u]));
}

fn mesh_vertex_normal(v: u32) -> vec3<f32> {
    return unpack4x8snorm(vertices[v * MESH_VERTEX_WORDS + 6u]).xyz;
}

fn mesh_vertex_tangent(v: u32) -> vec3<f32> {
    return unpack4x8snorm(vertices[v * MESH_VERTEX_WORDS + 7u]).xyz;
}

fn mesh_vertex_bitangent_sign(v: u32) -> f32 {
    return unpack4x8snorm(vertices[v * MESH_VERTEX_WORDS + 7u]).w;
}

// The colour's word, which `mesh_color` decodes.
fn mesh_vertex_color_word(v: u32) -> u32 {
    return vertices[v * MESH_VERTEX_WORDS + 8u];
}
