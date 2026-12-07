// Which casters a shadow face may draw from a proxy (helio-mesh-api
// `SHADOW_PROXY_RULE_SNIPPET`, `//!use mesh_shadow_proxy_rule`, with the
// Helio prelude's `Camera` and `mesh_draw_rows`, `mesh_representation_rows`
// and `mesh_representation`): the one rule the shadow drawer's cull and the
// debug view of the shadow casters share. Only the sun's faces (orthographic)
// take proxies, and only where both hold:
// - no receiver that reads the face can be a triangle of the instance: even
//   as near as a reader of the face can be, the view draws it as its
//   impostor. So a mesh never shadows itself through the atlas's depth, and
//   the choice stays valid while the face is cached;
// - a texel of the face is no finer than a texel of the atlas.

const MESH_NO_PROXY: u32 = 0xffffffffu;

// The proxy slot of an instance with `flags` and representation bits `bits`
// among `slots` slots, or `MESH_NO_PROXY`.
fn mesh_proxy_slot(flags: u32, bits: u32, slots: u32) -> u32 {
    if (flags & INSTANCE_FLAG_IMPOSTOR_READY) == 0u || instance_coordinate_space(flags) != 0u {
        return MESH_NO_PROXY;
    }
    let slot = bits >> REPRESENTATION_SLOT_SHIFT;
    if (bits & REPRESENTATION_IMPOSTOR) == 0u || slot >= slots {
        return MESH_NO_PROXY;
    }
    return slot;
}

// Whether the face drawn by `face` (its view-projection), whose texel is
// `texel_world` wide and whose nearest reader is `nearest_receiver` from the
// eye, takes a proxy resolving `texels` across a bounding sphere of `radius`.
fn mesh_proxy_face_takes(camera: Camera, face: mat4x4<f32>, texel_world: f32, radius: f32,
    nearest_receiver: f32, view_height: f32, switch_pixels: f32, texels: u32) -> bool {
    let row3 = vec3<f32>(face[0][3], face[1][3], face[2][3]);
    if texels == 0u || dot(row3, row3) > 1e-12 {
        return false;
    }
    if !mesh_impostor_takes_at(camera, radius, nearest_receiver - radius, view_height, switch_pixels) {
        return false;
    }
    return 2.0 * radius <= f32(texels) * texel_world;
}
