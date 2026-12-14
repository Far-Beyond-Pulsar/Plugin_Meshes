// Owned meshes drawn as composed virtual-geometry instances (helio-mesh-api
// `owned_composed`, `//!use mesh_owned_composed`). Rust twins:
// `OwnedComposedRow`, `OwnedPlacement`.

struct OwnedComposed {
    placement_first: u32,
    placement_count: u32,
    object_rows: u32,
    _pad: u32,
}

struct OwnedPlacement {
    // Rows of a 3x4 affine matrix: the placement in the mesh's space.
    transform: array<vec4<f32>, 3>,
    asset_slot: u32,
    section_first: u32,
    section_count: u32,
    parts_base: u32,
    rank_base: u32,
    object_offset: u32,
    _pad0: u32,
    _pad1: u32,
}

// The placement as a matrix (columns).
fn owned_placement_matrix(p: OwnedPlacement) -> mat4x4<f32> {
    let r = p.transform;
    return mat4x4<f32>(
        vec4<f32>(r[0].x, r[1].x, r[2].x, 0.0),
        vec4<f32>(r[0].y, r[1].y, r[2].y, 0.0),
        vec4<f32>(r[0].z, r[1].z, r[2].z, 0.0),
        vec4<f32>(r[0].w, r[1].w, r[2].w, 1.0),
    );
}
