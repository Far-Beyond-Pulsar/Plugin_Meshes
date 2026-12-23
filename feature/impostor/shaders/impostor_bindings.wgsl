// The one atlas a drawer binds (bind group 1, `ImpostorAtlas::layout`), and the
// reads the march makes of it (`impostor_march.wgsl`). The array form, for a
// pass that reads every atlas at once, is `impostor_bindings_array.wgsl`.

@group(1) @binding(0) var<uniform> impostor: ImpostorDesc;
@group(1) @binding(1) var impostor_colour: texture_2d_array<f32>;
@group(1) @binding(2) var impostor_depth: texture_2d<f32>;
@group(1) @binding(3) var impostor_normal: texture_2d<f32>;
@group(1) @binding(4) var impostor_surface: texture_2d<f32>;
@group(1) @binding(5) var impostor_sampler: sampler;
// Two a view (`FrameBounds`): where its covered texels are (uv min, uv max)
// and the range of their depths.
@group(1) @binding(6) var<storage, read> impostor_bounds: array<vec4<f32>>;
// The occupancy of each view's frame at each level (`impostor_tile_row`,
// `impostor_tile_depth`); word 0 is 0 until it is built, and nothing is
// skipped until then.
@group(1) @binding(7) var<storage, read> impostor_tiles: array<u32>;

fn impostor_depth_texel(at: vec2<f32>, level: f32) -> vec2<f32> {
    return textureSampleLevel(impostor_depth, impostor_sampler, at, level).rg;
}

fn impostor_colour_texel(at: vec2<f32>, lod: f32) -> vec4<f32> {
    return textureSampleLevel(impostor_colour, impostor_sampler, at, 0, lod);
}

// Only for an atlas that has the layer (`ImpostorDesc.emissive` above 0).
fn impostor_emissive_texel(at: vec2<f32>, lod: f32) -> vec4<f32> {
    return textureSampleLevel(impostor_colour, impostor_sampler, at, 1, lod);
}

fn impostor_normal_texel(at: vec2<f32>, lod: f32) -> vec2<f32> {
    return textureSampleLevel(impostor_normal, impostor_sampler, at, lod).rg;
}

fn impostor_surface_texel(at: vec2<f32>, lod: f32) -> vec4<f32> {
    return textureSampleLevel(impostor_surface, impostor_sampler, at, lod);
}

fn impostor_view_bounds(index: u32) -> vec4<f32> {
    return impostor_bounds[index];
}

fn impostor_tile_word(index: u32) -> u32 {
    return impostor_tiles[index];
}
