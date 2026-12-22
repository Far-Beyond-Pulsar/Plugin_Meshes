// Owned meshes drawn as composed virtual-geometry instances (helio-mesh-api
// `owned_composed`, `//!use mesh_owned_composed`). Rust twins:
// `OwnedComposedRow`, `OwnedPlacement`.

// `OwnedComposedRow` (52 bytes): an owned mesh's placements and its proxy.
struct OwnedComposed {
    placement_first: u32,
    placement_count: u32,
    // The fewest clusters the placements put in the cull's bins, every one in
    // view (their prototypes' root clusters, summed); 0: not known.
    placement_clusters: u32,
    // The proxy's virtual-geometry asset slot, or the not-ready value of the
    // owned geometry rows. Read only where `owned_composed_has_proxy`.
    proxy_asset_slot: u32,
    // The proxy's sections (rows of the owned geometry sections); a count of 0:
    // no proxy.
    proxy_section_first: u32,
    proxy_section_count: u32,
    // The error of the proxy's finest level against the full plant, metres in
    // the mesh's space; 0: not known.
    proxy_error: f32,
    // The plant's width on screen, in pixels, under which it draws as its
    // proxy; 0: never.
    proxy_pixels: f32,
    // The fewest clusters the proxy puts in the cull's bins; 0: not known.
    proxy_clusters: u32,
    // The sky the crown hides from the proxy: the occlusion at a point p of the
    // mesh's space is dot(xyz, p) + w (`//!use mesh_crown_sky`); zeros: open.
    proxy_sky: array<f32, 4>,
}

// `OwnedPlacement` (96 bytes): one placement of a prototype.
struct OwnedPlacement {
    // Rows of a 3x4 affine matrix: the placement in the mesh's space.
    transform: array<vec4<f32>, 3>,
    // The placement's bounding sphere in the mesh's space (xyz centre, w
    // radius); a radius of 0: not known, nothing may be culled by it.
    sphere: vec4<f32>,
    asset_slot: u32,
    section_first: u32,
    section_count: u32,
    parts_base: u32,
    rank_base: u32,
    object_offset: u32,
    // The error of the prototype's coarsest level, metres in the mesh's space;
    // 0: not known.
    max_error: f32,
    // The sky the crown hides from the placement (`crown_sky_plane`,
    // `//!use mesh_crown_sky`); 0: none, or not known.
    sky: u32,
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

// Whether the mesh has a proxy at all (`OwnedComposedRow::has_proxy`); whether
// it is resident is `proxy_asset_slot`'s to say. A zeroed row has none.
fn owned_composed_has_proxy(c: OwnedComposed) -> bool {
    return c.proxy_section_count != 0u;
}
