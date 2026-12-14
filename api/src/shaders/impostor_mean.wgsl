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
    // (`IMPOSTOR_SPHERE` or the upper hemisphere). A view row: zero.
    views: vec4<u32>,
}

// What an atlas's surface map alpha is the transmission over (`helio_impostor_format::TRANSMISSION_SCALE`).
const IMPOSTOR_TRANSMISSION_SCALE: f32 = 8.0;

// `a`, `b` and `c` weighted by `w` (summing to 1): the expected look of a sample that picks one of three views
// by those weights, without the noise of the pick.
fn impostor_mean_blend(a: ImpostorMean, b: ImpostorMean, c: ImpostorMean, w: vec3<f32>) -> ImpostorMean {
    var out: ImpostorMean;
    out.albedo = a.albedo * w.x + b.albedo * w.y + c.albedo * w.z;
    out.normal = a.normal * w.x + b.normal * w.y + c.normal * w.z;
    out.surface = a.surface * w.x + b.surface * w.y + c.surface * w.z;
    out.views = vec4<u32>(0u);
    return out;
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
