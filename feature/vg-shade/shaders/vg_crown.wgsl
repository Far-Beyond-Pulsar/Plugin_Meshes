// Far shading of near plants (`helio_vg_format::crown`, whose bits of
// `vg_composed_parts.header.flags` these read; all zero: unused).

const VGS_CROWN_BROAD: u32 = 2u;
const VGS_CROWN_BLEND_SHIFT: u32 = 16u;
const VGS_CROWN_START_SHIFT: u32 = 24u;
const VGS_CROWN_START_STEP: f32 = 16.0;
// The bits that say either effect is on.
const VGS_CROWN_ANY: u32 = 0xff000000u;

// Pixels the sphere (`centre`, `radius`, in the drawn space) covers across.
fn vgs_plant_pixels(centre: vec3<f32>, radius: f32, vp: mat4x4<f32>, screen_height: f32) -> f32 {
    let depth = (vp * vec4<f32>(centre, 1.0)).w;
    let ly = length(vec3<f32>(vp[0][1], vp[1][1], vp[2][1]));
    return radius * ly * screen_height / max(depth, 0.01);
}

// How far toward "far" a plant `plant_px` pixels wide is: 0 at the start size
// and wider, 1 at a quarter of it and narrower, smooth between.
fn vgs_crown_far(flags: u32, plant_px: f32) -> f32 {
    let start = f32((flags >> VGS_CROWN_START_SHIFT) & 0xffu) * VGS_CROWN_START_STEP;
    if start <= 0.0 {
        return 0.0;
    }
    let t = clamp((start - plant_px) / (0.75 * start), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// The normal `n` of the surface at `p`, turned `w` of the way toward the
// crown's: away from the plant's centre.
fn vgs_crown_normal(n: vec3<f32>, p: vec3<f32>, centre: vec3<f32>, w: f32) -> vec3<f32> {
    let out = p - centre;
    if w <= 0.0 || dot(out, out) < 1.0e-8 {
        return n;
    }
    let mixed = mix(n, normalize(out), w);
    if dot(mixed, mixed) < 1.0e-8 {
        return n;
    }
    return normalize(mixed);
}

// A fixed value in 0..1 a pixel (interleaved gradient noise): the broad
// light-through is on for the pixels under the far weight, so it comes in
// gradually and stands still under a still camera.
fn vgs_crown_noise(px: vec2<u32>) -> f32 {
    return fract(52.9829189 * fract(dot(vec2<f32>(px), vec2<f32>(0.06711056, 0.00583715))));
}

// The crown shading of a composed instance's surface at `p` (drawn space):
// `bounds` its plant's sphere (frame space, the row's), `space` the matrix of
// its coordinate space.
fn vgs_crown_surface(
    surface: SurfaceData,
    flags: u32,
    p: vec3<f32>,
    bounds: vec4<f32>,
    space: mat4x4<f32>,
    vp: mat4x4<f32>,
    px: vec2<u32>,
    screen_height: f32,
) -> SurfaceData {
    var out = surface;
    let centre = (space * vec4<f32>(bounds.xyz, 1.0)).xyz;
    let weight = vgs_crown_far(flags, vgs_plant_pixels(centre, bounds.w, vp, screen_height));
    if weight <= 0.0 {
        return out;
    }
    if (flags & VGS_CROWN_BROAD) != 0u && vgs_crown_noise(px) < weight {
        out = surface_with_crown_spread(surface_as_crown(out), 1.0);
    }
    let blend = f32((flags >> VGS_CROWN_BLEND_SHIFT) & 0xffu) / 255.0;
    out.normal = vgs_crown_normal(out.normal, p, centre, blend * weight);
    return out;
}
