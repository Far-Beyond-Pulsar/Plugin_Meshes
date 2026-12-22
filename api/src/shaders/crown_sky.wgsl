// The sky a crown hides from the points inside it (helio-mesh-api
// `crown_sky`, `//!use mesh_crown_sky`), and what is left of the sky's light
// there. Rust twins: `CROWN_SKY_FLOOR`, `crown_sky_light`, `crown_sky_plane`.
//
// A placement's word and a row's plane hold the share of the indirect light
// hidden at a point (the part occlusion and the sky the crown hides, as the
// impostor bakes them): 0 is open, so a zero word or row is.

// The share of the sky's light at a point that sees no sky: what the leaves
// around it scatter to it. The near plant and its impostor's bake both read it.
const CROWN_SKY_FLOOR: f32 = 0.3;

// What scales the sky's light at a point with this occlusion.
fn crown_sky_light(occlusion: f32) -> f32 {
    return 1.0 + (CROWN_SKY_FLOOR - 1.0) * clamp(occlusion, 0.0, 1.0);
}

// A placement's word (`pack_crown_sky`) as a function of the prototype's
// space: the occlusion at a point p of it is dot(xyz, p) + w. `sphere` is the
// placement's (mesh space), `place` puts the prototype in the mesh.
fn crown_sky_plane(word: u32, sphere: vec4<f32>, place: mat4x4<f32>) -> vec4<f32> {
    if word == 0u || !(sphere.w > 0.0) {
        return vec4<f32>(0.0);
    }
    let gradient = unpack4x8snorm(word).yzw / sphere.w;
    let centre = unpack4x8unorm(word).x;
    return vec4<f32>(
        dot(gradient, place[0].xyz),
        dot(gradient, place[1].xyz),
        dot(gradient, place[2].xyz),
        centre + dot(gradient, place[3].xyz - sphere.xyz),
    );
}

// The plane as an object row holds it: the fourth words of the first two
// columns of its normal matrix (half floats, xy then zw).
fn crown_sky_words(plane: vec4<f32>) -> vec2<u32> {
    return vec2<u32>(pack2x16float(plane.xy), pack2x16float(plane.zw));
}

// The hidden share at `p`, a point in the space of the row's asset.
fn crown_sky_occlusion(words: vec2<u32>, p: vec3<f32>) -> f32 {
    return dot(vec4<f32>(unpack2x16float(words.x), unpack2x16float(words.y)), vec4<f32>(p, 1.0));
}
