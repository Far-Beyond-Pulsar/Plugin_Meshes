// Casters whose sun shadow their proxy's owner traces per pixel instead of
// casting into the sun's faces (helio-mesh-api `TRACED_SHADOWS_SNIPPET`,
// `//!use mesh_traced_shadows`; with `mesh_draw_rows` and
// `mesh_representation_rows`). The tracer's grid and the shadow caster cull
// both ask `mesh_traced_caster`, so every such caster is in exactly one.

// `helio_mesh_api::TRACED_SLOTS`: proxy slots the tracer can bind.
const MESH_TRACED_SLOTS: u32 = 128u;
// `helio_mesh_api::TRACED_MAX_RADIUS`: larger casters stay in the faces.
const MESH_TRACED_MAX_RADIUS: f32 = 64.0;

// The first 16 bytes of the buffer `ShadowProxyDrawer::traced_sun` returns:
// xyz toward the sun the casters are traced against, w 1 while they are.
struct MeshTracedSun {
    toward: vec4<f32>,
    // x: the first of the sun's cascades the traced casters are left out of.
    // Nearer cascades keep every caster, so the ground near the eye gets the
    // sun flecks of the leaves' own gaps, and the tracer leaves the receivers
    // that read them alone (`impostors.traced_shadow_first_cascade`).
    cascades: vec4<u32>,
}

// `bits` the instance's representation row, `radius` of its bounding sphere in
// frame space, `texels` its proxy slot's (0: nothing resident).
fn mesh_traced_caster(flags: u32, bits: u32, radius: f32, texels: u32) -> bool {
    return (flags & INSTANCE_FLAG_IMPOSTOR_READY) != 0u
        && (flags & INSTANCE_FLAG_MOVABLE) == 0u
        && instance_coordinate_space(flags) == 0u
        && (bits & REPRESENTATION_IMPOSTOR) != 0u
        && (bits >> REPRESENTATION_SLOT_SHIFT) < MESH_TRACED_SLOTS
        && texels != 0u
        && radius <= MESH_TRACED_MAX_RADIUS;
}
