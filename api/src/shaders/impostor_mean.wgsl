// The mean look of each resident impostor atlas (`helio_mesh_api::ImpostorMeanRow`, 64 bytes), for what draws a
// plant too small to march. Rows `0..IMPOSTOR_MAX_SLOTS` are the atlas-wide means by slot (`albedo.w == 0`: no
// mean yet), and each names, in `views`, where its per-view rows start in the same buffer: one row a view of
// the atlas's grid, row-major by the view's cell (`impostor_view_blend` of `//!use mesh_impostor_view_mapping`
// finds the cells for a direction).
struct ImpostorMean {
    // Linear mean albedo of the covered texels; w: the share of texels that are foliage.
    albedo: vec4<f32>,
    // Mean normal in the plant's space (unnormalised: its length is how coherent the leaves are); w: the mean
    // baked occlusion.
    normal: vec4<f32>,
    // Mean normal spread (the surface map's red), roughness, metallic and transmission (a multiple of the colour).
    surface: vec4<f32>,
    // A slot's row: the first view row, the grid (views a side; 0: no view rows), the mapping
    // (`IMPOSTOR_SPHERE` or the upper hemisphere) in the low half and the atlas's radius in the high half, and
    // half the width and height of a view's frame (`unpack2x16float`), mesh units.
    // A view's row: the atlas's light through (`impostor_light_through`), then zeros.
    views: vec4<u32>,
}

// What an atlas's surface map alpha is the transmission over (`helio_impostor_format::TRANSMISSION_SCALE`).
const IMPOSTOR_TRANSMISSION_SCALE: f32 = 8.0;

// What the light an atlas's texels let through has beyond their colour times their transmission
// (`helio_impostor_format::LightThrough`): a tint, and in w the share that follows the light's direction.
// 0 is the plain one, white and even.
fn impostor_light_through(packed: u32) -> vec4<f32> {
    if packed == 0u {
        return vec4<f32>(1.0, 1.0, 1.0, 0.0);
    }
    let tint = vec3<f32>(vec3<u32>(packed >> 7u, packed >> 15u, packed >> 23u) & vec3<u32>(255u)) / 254.0;
    return vec4<f32>(tint * tint * 4.0, f32(packed & 127u) / 127.0);
}

// A view's frame boxed down to `IMPOSTOR_THUMB_TEXELS` a side (`helio_mesh_api::ImpostorThumbTexel`, 8 bytes a texel;
// `IMPOSTOR_THUMBS`): what a plant a few pixels wide is drawn from in place of its atlas.
struct ImpostorThumbTexel {
    // Square root of the linear albedo, and the share of the texel that is foliage (`unpack4x8unorm`).
    look: u32,
    // The normal on the sphere's octahedron (`impostor_oct_decode` of `IMPOSTOR_SPHERE`), the baked occlusion, and
    // the depth toward the viewer, 0..1 for -1 to 1 radii.
    shape: u32,
}

// `helio_mesh_api::IMPOSTOR_THUMB_TEXELS`, and `IMPOSTOR_MAX_SLOTS`: the slot rows in front of the view rows.
const IMPOSTOR_THUMB_TEXELS: u32 = 16u;
const IMPOSTOR_MEAN_SLOTS: u32 = 1024u;

// Where in `IMPOSTOR_THUMBS` the view of row `row` of `IMPOSTOR_MEAN` holds `at`, 0..1 across its frame and up it.
fn impostor_thumb_texel(row: u32, at: vec2<f32>) -> u32 {
    let side = IMPOSTOR_THUMB_TEXELS;
    let texel = min(vec2<u32>(max(at, vec2<f32>(0.0)) * f32(side)), vec2<u32>(side - 1u));
    return ((row - IMPOSTOR_MEAN_SLOTS) * side + texel.y) * side + texel.x;
}

// Each tree's own shade of green from its seed, on its leaves only (the reference's `treeTint`: a hue from the
// seed's low 6 bits, a brightness 0.64 to 1.26 from the next 7). Seed 0 is untinted. Leaves are told from bark by
// the albedo (green over red). Shared by every drawer of a seeded plant: the impostor march and the far points.
fn impostor_tree_tint(seed: u32, albedo: vec3<f32>) -> vec3<f32> {
    if seed == 0u {
        return albedo;
    }
    let h1 = f32(seed & 63u) / 63.0;
    let h2 = f32((seed >> 6u) & 127u) / 127.0;
    let leaf = mix(vec3<f32>(0.76, 1.0, 0.72), vec3<f32>(1.25, 1.03, 0.55), h1) * mix(0.64, 1.26, h2);
    let leafiness = smoothstep(0.85, 1.0, albedo.g / max(albedo.r, 1e-4));
    return albedo * mix(vec3<f32>(1.0), leaf, leafiness);
}
