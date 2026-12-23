//!use mesh_draw_rows
//!use mesh_skinning
//!use frame_ray_stream
//!use shadow_atlas
//!use material_row
// Coloured shadow transmittance — translucent casters (stained glass).
//
// Each atlas face gets an Rgba16Float layer storing the complement, so that
// zero (a cleared or never-written layer, or a fallback) means "no glass":
//   rgb = 1 - T, T the product of the transmittance of every translucent
//         surface in front of the nearest opaque occluder. Blending
//         src * (1 - dst) + dst composes 1 - T1 * T2 exactly.
//   a   = 1 - depth of the nearest translucent surface (max blend).
// Receivers deeper than that pane take their light filtered by T; receivers in
// front of the glass, or where no glass was drawn, are unfiltered.
//
// Glass hidden behind opaque static geometry is rejected against the static
// depth atlas, so a window deep inside a wall does not tint the courtyard in
// front of it.
//
// With the lights' glass shadow thickness setting the atlas has a second layer,
// drawn by `vs_thickness`/`fs_thickness` with additive blending: the signed
// optical depth of each caster's volume, `sigma * d` (absorption per metre
// times the distance from the light) on the faces wound one way and `-sigma * d`
// on the others, so the sum over a closed mesh is `sigma` times the metres
// crossed, whatever order the faces arrive in and however many volumes overlap
// (the reader takes its magnitude). `d` is measured from the instance's own
// origin, which cancels, so the half floats hold small numbers. A mesh that is
// not closed gets a wrong value.


struct FaceIndex {
    value: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct TransmitParams {
    // Depth-atlas texels per transmittance texel.
    depth_scale: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<storage, read> shadow_matrices:   array<LightMatrix>;
@group(0) @binding(1) var<storage, read> instances:         array<GpuInstanceData>;
@group(0) @binding(2) var<uniform>       face:              FaceIndex;
@group(0) @binding(3) var<storage, read> coordinate_spaces: array<mat4x4<f32>>;

@group(1) @binding(0) var<storage, read> materials:     array<GpuMaterial>;
@group(1) @binding(1) var static_depth:                 texture_depth_2d_array;
@group(1) @binding(2) var<uniform>       params:        TransmitParams;

@group(0) @binding(4) var<storage,read> dirty:array<u32>;
// The skin cache (`helio_mesh_api::SKIN_CACHE`, `mesh_skinning`).
@group(0) @binding(5) var<storage, read> skin_cache: array<SkinnedVertex>;
@group(0) @binding(6) var<storage, read> skin_cache_rows: array<SkinCacheRow>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) material: u32,
}

@vertex
fn vs_main(
    @location(0)             position: vec3<f32>,
    @builtin(vertex_index)    vertex_index: u32,
    // Per-instance vertex data, offset by the indirect draw's `first_instance`
    // on every backend (`helio_mesh_api::draw_slots`).
    @location(15)            slot:     u32,
) -> VsOut {
    let inst  = instances[slot];
    let local_position = mesh_skinned_position(inst, position, vertex_index);
    let space = coordinate_spaces[(inst.flags >> 8u) & 0xFFu];
    let world = space * (inst.transform * vec4<f32>(local_position, 1.0));
    var out: VsOut;
    out.pos = shadow_matrices[face.value].mat * world;
    if face._pad0 != 0u && (dirty[face.value] & face._pad0)==0u {out.pos=vec4f(2,2,2,1);}
    out.material = inst.material_id;
    return out;
}

struct ThicknessOut {
    @builtin(position) pos: vec4<f32>,
    // `light_space` of the point: its length is the distance from the light.
    @location(0) along: vec3<f32>,
    // The same for the instance's origin.
    @location(1) @interpolate(flat) origin_distance: f32,
    // Perspective face: (a, b, 1) of ndc z = a + b / w. Orthographic:
    // (metres per unit of ndc z, 0, 0).
    @location(2) @interpolate(flat) depth_map: vec3<f32>,
    @location(3) @interpolate(flat) material: u32,
    // -1 where the instance's transform flips the winding, else 1.
    @location(4) @interpolate(flat) mirrored: f32,
}

// A world point in the light's units of length: the view-space position on a
// perspective face (local lights: its length is the path from the light), the
// metres along the axis on an orthographic one (the sun's cascades).
fn light_space(m: mat4x4<f32>, world: vec4<f32>) -> vec3<f32> {
    let clip = m * world;
    let row3 = vec3<f32>(m[0][3], m[1][3], m[2][3]);
    if dot(row3, row3) < 1e-12 {
        return vec3<f32>(0.0, 0.0, clip.z / max(length(vec3<f32>(m[0][2], m[1][2], m[2][2])), 1e-12));
    }
    let focal_x = max(length(vec3<f32>(m[0][0], m[1][0], m[2][0])), 1e-6);
    let focal_y = max(length(vec3<f32>(m[0][1], m[1][1], m[2][1])), 1e-6);
    return vec3<f32>(clip.x / focal_x, clip.y / focal_y, clip.w);
}

fn depth_mapping(m: mat4x4<f32>) -> vec3<f32> {
    let row2 = vec3<f32>(m[0][2], m[1][2], m[2][2]);
    let row3 = vec3<f32>(m[0][3], m[1][3], m[2][3]);
    if dot(row3, row3) < 1e-12 {
        return vec3<f32>(1.0 / max(length(row2), 1e-12), 0.0, 0.0);
    }
    let a = dot(row2, row3) / dot(row3, row3);
    return vec3<f32>(a, m[3][2] - a * m[3][3], 1.0);
}

@vertex
fn vs_thickness(
    @location(0)             position: vec3<f32>,
    @builtin(vertex_index)    vertex_index: u32,
    @location(15)            slot:     u32,
) -> ThicknessOut {
    let inst  = instances[slot];
    let local_position = mesh_skinned_position(inst, position, vertex_index);
    let to_world = coordinate_spaces[(inst.flags >> 8u) & 0xFFu] * inst.transform;
    let world = to_world * vec4<f32>(local_position, 1.0);
    let m = shadow_matrices[face.value].mat;
    var out: ThicknessOut;
    out.pos = m * world;
    if face._pad0 != 0u && (dirty[face.value] & face._pad0)==0u {out.pos=vec4f(2,2,2,1);}
    out.along = light_space(m, world);
    out.origin_distance = length(light_space(m, to_world * vec4<f32>(0.0, 0.0, 0.0, 1.0)));
    out.depth_map = depth_mapping(m);
    out.material = inst.material_id;
    out.mirrored = select(1.0, -1.0, determinant(mat3x3<f32>(to_world[0].xyz, to_world[1].xyz, to_world[2].xyz)) < 0.0);
    return out;
}

@fragment
fn fs_thickness(in: ThicknessOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let dims  = vec2<i32>(textureDimensions(static_depth));
    let texel = clamp(vec2<i32>(in.pos.xy * params.depth_scale), vec2<i32>(0), dims - 1);
    let opaque = textureLoad(static_depth, texel, 0, 0);
    // A face behind the opaque surface counts up to it, not past it: the light
    // ends there, and a volume wholly behind it adds nothing.
    var along = in.along;
    if in.pos.z > opaque {
        if in.depth_map.z > 0.5 {
            along *= (in.depth_map.y / (opaque - in.depth_map.x)) / max(along.z, 1e-6);
        } else {
            along = vec3<f32>(0.0, 0.0, opaque * in.depth_map.x);
        }
    }
    let facing = select(1.0, -1.0, front) * in.mirrored;
    let sigma = material_glass(materials[in.material]).absorption;
    return vec4<f32>(sigma * (facing * (length(along) - in.origin_distance)), 0.0);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims  = vec2<i32>(textureDimensions(static_depth));
    let texel = clamp(vec2<i32>(in.pos.xy * params.depth_scale), vec2<i32>(0), dims - 1);
    let opaque = textureLoad(static_depth, texel, 0, 0);
    if in.pos.z > opaque {
        discard;
    }
    // Glass (`material_glass`): what it lets through at normal incidence,
    // tinted and absorbed across its volume, its two faces' reflection taken
    // out. Another translucent caster: the materials' thin-sheet
    // transmittance (Beer-Lambert by its alpha).
    let material = materials[in.material];
    var through = material_sheet_transmittance(material);
    if (material.flags & MATERIAL_FLAG_SPECULAR_TRANSMISSION) != 0u {
        through = material_glass_transmittance(material, material.base_color.rgb);
    }
    return vec4<f32>(1.0 - through, 1.0 - in.pos.z);
}
