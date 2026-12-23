// Which representation draws a mesh instance in a view (helio-mesh-api
// `REPRESENTATION_SNIPPET`, `//!use mesh_representation`, with the Helio
// prelude's `Camera`).

// `helio_mesh_api::IMPOSTOR_SWITCH_FULL_RADIUS`: a mesh with a bounding radius
// of at least this many metres switches at the full switch width; a smaller one
// at a width in proportion to its radius, so it switches no nearer than such a
// mesh would. A grass clump a few metres away stays geometry (its contact
// shadows and its gaps), while far away it is an impostor.
const MESH_SWITCH_FULL_RADIUS: f32 = 4.0;

// The switch width, in pixels, of a mesh of bounding `radius`.
fn mesh_impostor_switch_width(radius: f32, switch_pixels: f32) -> f32 {
    return switch_pixels * min(1.0, radius / MESH_SWITCH_FULL_RADIUS);
}

// How wide a bounding sphere of `radius` at `distance_` from the eye is in a
// view `view_height` pixels high, as a fraction of its switch width
// (`mesh_impostor_switch_width`; an orthographic view's distance does not
// matter). Negative without a switch; huge from inside the sphere.
fn mesh_impostor_switch_ratio(camera: Camera, radius: f32, distance_: f32, view_height: f32, switch_pixels: f32) -> f32 {
    let width = mesh_impostor_switch_width(radius, switch_pixels);
    if !(width > 0.0) {
        return -1.0;
    }
    var reach = 1.0;
    if camera.proj[3][3] == 0.0 {
        if distance_ <= radius {
            return 1.0e30;
        }
        reach = distance_;
    }
    return radius * abs(camera.proj[1][1]) * view_height / (width * reach);
}

// Whether a ready impostor draws that sphere: it is no wider than
// `switch_pixels` pixels.
fn mesh_impostor_takes_at(camera: Camera, radius: f32, distance_: f32, view_height: f32, switch_pixels: f32) -> bool {
    let ratio = mesh_impostor_switch_ratio(camera, radius, distance_, view_height, switch_pixels);
    return ratio >= 0.0 && ratio <= 1.0;
}

// Whether a ready impostor draws the instance whose bounding sphere is
// `center` (frame space) and `radius` in this view. The geometry cull skips
// exactly the instances this says the impostor cull draws.
fn mesh_impostor_takes(camera: Camera, center: vec3<f32>, radius: f32, view_height: f32, switch_pixels: f32) -> bool {
    return mesh_impostor_takes_at(camera, radius, distance(center, camera.position_near.xyz), view_height, switch_pixels);
}

// ---- Dissolve band -------------------------------------------------------
//
// `ImpostorSwitch::dissolve_band` (a fraction of the switch width, 0 = off)
// widens the hand-over into a screen-door cross-dissolve so it cannot pop. An
// instance whose `mesh_impostor_switch_ratio` is above 1 (so its geometry,
// virtual geometry or classic, draws) and under `1 + band` is also drawn by
// the impostor, and each pixel of it belongs to exactly one of the two:
// geometry keeps the pixels whose dither value is under its level, the
// impostor the rest. The level falls from `MESH_DISSOLVE_ONE` at the band's
// outer edge to 0 at the switch, where the geometry is already culled.
//
// All integers, so every drawer (they are different shaders) agrees exactly
// on which one owns a pixel.

// The geometry's whole share of a pixel; dither values are under it.
const MESH_DISSOLVE_ONE: u32 = 32768u;

// The geometry's level from the instance's ratio: `MESH_DISSOLVE_ONE` where
// nothing dissolves (no band, no impostor, or the geometry's alone).
fn mesh_dissolve_level(ratio: f32, band: f32) -> u32 {
    if band <= 0.0 || ratio < 0.0 {
        return MESH_DISSOLVE_ONE;
    }
    return u32(clamp((ratio - 1.0) / band, 0.0, 1.0) * f32(MESH_DISSOLVE_ONE));
}

// Whether a ready impostor draws a sphere with the band: the switch's, and
// the band outside it.
fn mesh_impostor_draws_at(camera: Camera, radius: f32, distance_: f32, view_height: f32, switch_pixels: f32, band: f32) -> bool {
    let ratio = mesh_impostor_switch_ratio(camera, radius, distance_, view_height, switch_pixels);
    return ratio >= 0.0 && ratio <= 1.0 + max(band, 0.0);
}

// An instance's 16 bit key from its bounding sphere's centre (the object row's
// `bounds`, which every drawer reads identically): it shifts the dither so
// neighbouring instances do not dissolve in step.
fn mesh_dissolve_key(center: vec3<f32>) -> u32 {
    var h = bitcast<u32>(center.x) * 0x9e3779b1u;
    h = ((h ^ (h >> 15u)) * 0x85ebca6bu) ^ bitcast<u32>(center.y);
    h = ((h ^ (h >> 13u)) * 0xc2b2ae35u) ^ bitcast<u32>(center.z);
    h = h * 0x9e3779b1u;
    return (h ^ (h >> 16u)) & 0xffffu;
}

// How far a pixel's dither value moves each frame: the golden ratio of
// `MESH_DISSOLVE_ONE`, so a pixel's values over a few frames are spread evenly
// and the temporal resolve sees the level itself, not a fixed grid of dots. Not
// a step of the camera's jitter (`helio_core::temporal::r1_r2_jitter`): draws
// that move with the jitter never average out in an upscaled view.
const MESH_DISSOLVE_STEP: u32 = 20251u;

// The dither value of a framebuffer pixel for an instance in frame `frame`: a
// 16x16 Bayer order shifted by the key, then the key's remaining bits to break
// ties, moved on by the frame, in [0, MESH_DISSOLVE_ONE). Every drawer of a view
// passes the same frame, or a pixel could belong to neither.
fn mesh_dissolve_mask(pixel: vec2<u32>, key: u32, frame: u32) -> u32 {
    let x = pixel.x + (key & 15u);
    let y = pixel.y + ((key >> 4u) & 15u);
    let a = x ^ y;
    var order = 0u;
    for (var i = 0u; i < 4u; i++) {
        order |= (((a >> i) & 1u) << (7u - 2u * i)) | (((y >> i) & 1u) << (6u - 2u * i));
    }
    return (((order << 7u) | (key >> 9u)) + (frame & 0x7fffu) * MESH_DISSOLVE_STEP) & (MESH_DISSOLVE_ONE - 1u);
}

// The frame the dither moves with in a view: `frame` while the view's
// projection is jittered (a temporal resolve averages the moving pattern into
// the blend), 0 without jitter, where a moving pattern would only shimmer: the
// pattern then stands still.
fn mesh_dissolve_frame(camera: Camera, frame: u32) -> u32 {
    return select(0u, frame, any(camera.jitter_frame.xy != vec2<f32>(0.0)));
}

// Whether the geometry keeps this pixel (the impostor draws it otherwise).
fn mesh_dissolve_keeps_geometry(pixel: vec2<u32>, key: u32, camera: Camera, frame: u32, level: u32) -> bool {
    return level >= MESH_DISSOLVE_ONE || mesh_dissolve_mask(pixel, key, mesh_dissolve_frame(camera, frame)) < level;
}

// Whether the impostor keeps this pixel.
fn mesh_dissolve_keeps_impostor(pixel: vec2<u32>, key: u32, camera: Camera, frame: u32, level: u32) -> bool {
    return level == 0u || mesh_dissolve_mask(pixel, key, mesh_dissolve_frame(camera, frame)) >= level;
}
