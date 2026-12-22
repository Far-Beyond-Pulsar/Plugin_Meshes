// Every resident atlas at once (bind group 1), and the march's reads of the one
// `impostor_slot` names (`impostor_march.wgsl`): the compute march's form of
// `impostor_bindings.wgsl`. The array length is written in by
// `helio_pass_impostor::compute`.

// By renderer slot: `x` the slot's index in the arrays, `IMPOSTOR_NO_ATLAS`
// where it has none. By array index: `y` where the atlas's bounds start in
// `impostor_bounds` and `z` where its occupancy starts in `impostor_tiles`.
@group(0) @binding(10) var<storage, read> atlas_table: array<vec4<u32>>;
@group(0) @binding(20) var<storage, read> atlas_descs: array<ImpostorDesc>;

const IMPOSTOR_NO_ATLAS: u32 = 0xffffffffu;

var<private> impostor: ImpostorDesc;
var<private> impostor_slot: u32;

@group(1) @binding(0) var impostor_colours: binding_array<texture_2d_array<f32>, IMPOSTOR_ARRAY_LENGTH>;
@group(1) @binding(1) var impostor_depths: binding_array<texture_2d<f32>, IMPOSTOR_ARRAY_LENGTH>;
@group(1) @binding(2) var impostor_normals: binding_array<texture_2d<f32>, IMPOSTOR_ARRAY_LENGTH>;
@group(1) @binding(3) var impostor_surfaces: binding_array<texture_2d<f32>, IMPOSTOR_ARRAY_LENGTH>;
@group(1) @binding(4) var impostor_sampler: sampler;
@group(1) @binding(5) var<storage, read> impostor_bounds: array<vec4<f32>>;
@group(1) @binding(6) var<storage, read> impostor_tiles: array<u32>;

// Selects the atlas of array index `index` for the march.
fn impostor_bind(index: u32) {
    impostor_slot = index;
    impostor = atlas_descs[index];
}

fn impostor_depth_texel(at: vec2<f32>, level: f32) -> vec2<f32> {
    return textureSampleLevel(impostor_depths[impostor_slot], impostor_sampler, at, level).rg;
}

fn impostor_colour_texel(at: vec2<f32>, lod: f32) -> vec4<f32> {
    return textureSampleLevel(impostor_colours[impostor_slot], impostor_sampler, at, 0, lod);
}

// Only for an atlas that has the layer (`ImpostorDesc.emissive` above 0).
fn impostor_emissive_texel(at: vec2<f32>, lod: f32) -> vec4<f32> {
    return textureSampleLevel(impostor_colours[impostor_slot], impostor_sampler, at, 1, lod);
}

fn impostor_normal_texel(at: vec2<f32>, lod: f32) -> vec2<f32> {
    return textureSampleLevel(impostor_normals[impostor_slot], impostor_sampler, at, lod).rg;
}

fn impostor_surface_texel(at: vec2<f32>, lod: f32) -> vec4<f32> {
    return textureSampleLevel(impostor_surfaces[impostor_slot], impostor_sampler, at, lod);
}

fn impostor_view_bounds(index: u32) -> vec4<f32> {
    return impostor_bounds[atlas_table[impostor_slot].y + index];
}

fn impostor_tile_word(index: u32) -> u32 {
    return impostor_tiles[atlas_table[impostor_slot].z + index];
}
