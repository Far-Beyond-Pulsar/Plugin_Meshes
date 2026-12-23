// The skinned casters a shadow can reach (helio-mesh-api `//!use
// mesh_skin_reach`, `SKIN_SHADOW_REACH`): the shadow cull lists every movable
// skinned caster while the skin cache asks (`enabled`), marks those whose
// bounds reach a live shadow face, and the skin cache reads it back to skin
// the ones the camera does not want.

// `helio_mesh_api::SkinReachEntry` (32 bytes).
struct SkinReachEntry {
    sphere: vec4<f32>,
    mesh_id: u32,
    hit: atomic<u32>,
    _pad0: u32,
    _pad1: u32,
}

// `helio_mesh_api::SkinReachHeader` (32 bytes), then the entries.
struct SkinReach {
    enabled: u32,
    count: atomic<u32>,
    _pad0: u32,
    _pad1: u32,
    _pad2: vec4<u32>,
    entries: array<SkinReachEntry>,
}
