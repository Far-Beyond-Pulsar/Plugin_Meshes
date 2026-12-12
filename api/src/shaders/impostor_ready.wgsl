// The resident impostor atlases (`helio_mesh_api::ImpostorReadyRow`), sorted
// ascending by key, for what finds an atlas's slot from the key of the mesh it
// was baked from. The reader binds `array<ImpostorReady>`
// (`helio_mesh_api::IMPOSTOR_READY`) and binary-searches it with
// `content_less`; padding rows carry an all-ones key, sort last and match
// nothing.

// `helio_mesh_api::ImpostorReadyRow` (32 bytes).
struct ImpostorReady {
    // The atlas's content key, low word first.
    key: vec4<u32>,
    slot: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

// Whether content id `a` sorts before `b`, both read as a `u128` whose word 3
// is the most significant.
fn content_less(a: vec4<u32>, b: vec4<u32>) -> bool {
    if a.w != b.w { return a.w < b.w; }
    if a.z != b.z { return a.z < b.z; }
    if a.y != b.y { return a.y < b.y; }
    return a.x < b.x;
}
