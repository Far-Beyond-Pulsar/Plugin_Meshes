//!use helio_prelude
//!use frame_bsdf
//!use light_list
//!use light_zbins
//!use sun_occlusion
//!use frame_sky
//!use light_incidence
//!use light_shapes
//!use light_ltc
//!use sun_transmittance
//!use light_forward_lamp
//!use light_forward
//!use light_visibility
//!use specular_aa
//!use material_row
//!use material_surface
//!use texture_demand
//!use scene_texture_table
//!use texture_feedback
//!use frame_surface
//!use mesh_draw_rows
//!use mesh_facets
//!use mesh_skinning
//!use mesh_vertex_color
//!use frame_ray_stream

// The meshes' forward program: lit in its drawer by the lights' forward
// function. A material class's template (its surface function) is composed
// after it (`RadiantTemplate::compose`); the material row, its texture table
// and `default_pbr_surface` are the materials' snippets.

enable wgpu_binding_array;


struct Globals {
    frame:             u32,
    delta_time:        f32,
    light_count:       u32,
    ambient_intensity: f32,
    ambient_color:     vec4<f32>,
    screen_width:      f32,
    screen_height:     f32,
    time: f32, // RADIANT_GLOBALS_TIME: seconds since start, for graph time nodes
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform>          globals:           Globals;
@group(0) @binding(2) var<storage, read>    instance_data:     array<GpuInstanceData>;
@group(0) @binding(3) var<storage, read>    compacted_indices: array<u32>;
@group(0) @binding(4) var<storage, read>    lights:              array<GpuLight>;
@group(0) @binding(5) var<storage, read>    light_zbin_data:     array<u32>;
@group(0) @binding(6) var                   sun_occlusion_maps:  texture_2d<f32>;
@group(0) @binding(7) var<storage, read>    sun_occlusion_pages: array<u32>;
@group(0) @binding(8) var<uniform>          sun_occlusion_frame: SunOcclusionFrame;
// The skin cache (`helio_mesh_api::SKIN_CACHE`, `mesh_skinning`).
@group(0) @binding(9) var<storage, read> skin_cache: array<SkinnedVertex>;
@group(0) @binding(10) var<storage, read> skin_cache_rows: array<SkinCacheRow>;
// Per mesh instance, its cut-away box (`helio_mesh_api::MESH_CUT_AWAY`). Read by
// the vertex stage: the fragment stage has no storage buffer left at baseline
// WebGPU's limit of 8.
@group(0) @binding(11) var<storage, read> mesh_cut_away: array<MeshCutAway>;
// The air a directional light crosses (zeroed without a sky), and what the
// lights' forward evaluation reads (`helio_light_api::ForwardLamps`).
@group(0) @binding(12) var<uniform> sky_frame: SkyFrame;
@group(0) @binding(13) var ies_textures: texture_2d_array<f32>;
@group(0) @binding(14) var ies_sampler: sampler;
@group(0) @binding(15) var ltc_table: texture_2d<f32>;
@group(0) @binding(16) var sun_transmittance_map: texture_2d<f32>;
@group(0) @binding(17) var<uniform> sun_transmittance_frame: SunTransmittanceFrame;
// The coordinate spaces the instances are placed in
// (`instance_coordinate_space`), 0 the world's.
@group(0) @binding(18) var<storage, read> coordinate_spaces: array<mat4x4<f32>>;

// The draw's instances can be cut away (`helio_mesh_api::RASTER_FLAG_CUT_AWAY`
// of its segment).
override MESH_CUT_AWAY: bool = false;

@group(1) @binding(0) var<storage, read>    materials:         array<GpuMaterial>;
@group(1) @binding(1) var<storage, read>    material_textures: array<MaterialTextureData>;
//!declare scene_texture_table(1, 2)
// The feedback pass's (`ForwardLitPass::feedback`; the shading program drops these
// three, `helio_mats::without_texture_demand`): the mip each texture slot is
// read at this frame (`texture_demand.wgsl`), the frame's depth and which texel
// of each block this frame samples (`texture_feedback.wgsl`).
//!declare texture_demand(1, 2)
//!declare texture_feedback(1, 2)

struct Vertex {
    @location(0) position:       vec3<f32>,
    @location(2) tex_coords:     vec2<f32>,
    @location(3) normal:         u32,
    @location(4) tangent:        u32,
    @location(5) tex_coords1:    vec2<f32>,
    @location(6) color:          u32,  // `mesh_color`
}

struct VertexOutput {
    @invariant @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal:   vec3<f32>,
    @location(2) tex_coords:     vec2<f32>,
    @location(3) world_tangent:  vec3<f32>,
    @location(4) bitangent_sign: f32,
    @location(5) @interpolate(flat) material_id: u32,
    @location(6) tex_coords1:    vec2<f32>,
    // The point in the cut-away box's units: inside it where every component is
    // under 1 in size.
    @location(7) cut_coord:      vec3<f32>,
    // The mesh's vertex colour, linear (`material_vertex_color`).
    @location(8) vertex_color:   vec4<f32>,
    // The triangle's facet (`mesh_facet`) and the point in the mesh's own space.
    @location(9) @interpolate(flat) facet: u32,
    @location(10) mesh_position: vec3<f32>,
}

fn decode_snorm8x4(packed: u32) -> vec3<f32> {
    return unpack4x8snorm(packed).xyz;
}

// `slot` is per-instance vertex data, which every backend offsets by the
// indirect draw's `first_instance` (`helio_mesh_api::draw_slots`).
@vertex
fn vs_main(v: Vertex, @location(15) slot: u32, @location(14) pool_vertex: u32) -> VertexOutput {
    let inst       = instance_data[compacted_indices[slot]];
    // A skinned instance's vertex from the skin cache; a rigid one's as it is.
    let skinned = mesh_skinned_vertex(
        inst, pool_vertex, v.position, decode_snorm8x4(v.normal), decode_snorm8x4(v.tangent));
    let local_position = skinned.position;
    let local_normal = skinned.normal;
    let local_tangent = skinned.tangent;
    // As the G-buffer's meshes: the row, then its coordinate space, whose
    // rotation turns the normals and tangents too.
    let space      = coordinate_spaces[instance_coordinate_space(inst.flags)];
    let space_rot  = mat3x3<f32>(space[0].xyz, space[1].xyz, space[2].xyz);
    let world_pos  = space * (inst.transform * vec4<f32>(local_position, 1.0));

    let normal_mat = space_rot * mat3x3<f32>(
        inst.normal_mat_0.xyz,
        inst.normal_mat_1.xyz,
        inst.normal_mat_2.xyz,
    );

    let model_mat3 = space_rot * mat3x3<f32>(
        inst.transform[0].xyz,
        inst.transform[1].xyz,
        inst.transform[2].xyz,
    );

    var out: VertexOutput;
    out.clip_position  = cameras[0].proj * (cameras[0].view * world_pos);
    out.world_position = world_pos.xyz;
    out.world_normal   = normalize(normal_mat  * local_normal);
    out.world_tangent  = model_mat3 * local_tangent;
    out.bitangent_sign = instance_bitangent_sign(inst, v.tangent);
    out.tex_coords     = v.tex_coords;
    out.tex_coords1    = v.tex_coords1;
    out.material_id    = inst.material_id;
    out.vertex_color   = mesh_color(v.color);
    out.facet          = mesh_facet(v.normal);
    out.mesh_position  = local_position;
    out.cut_coord      = vec3<f32>(2.0);
    if MESH_CUT_AWAY {
        let cut = mesh_cut_away[inst.mesh_id];
        // A box with no size along an axis cuts nothing.
        if all(cut.half_extent > vec3<f32>(0.0)) {
            out.cut_coord = (local_position - cut.center) / cut.half_extent;
        }
    }
    return out;
}

// Whether the view the pipeline draws has a clip plane
// (`helio_frame_api::view::CLIP_CONSTANT`).
override HELIO_VIEW_CLIP: bool = false;

// The fragment's surface, as the material evaluates it and every entry that
// draws it needs it: the material graph's, discarded where it is empty. It
// reaches only the material table, the cameras and the frame counter, which is
// what the feedback pass's bind groups hold.
fn forward_surface(input: VertexOutput) -> SurfaceData {
    scene_texture_footprint = exp2(bitcast<f32>(cameras[0].view_info.x));
    let material = material_at(input.material_id);
    let material_tex = material_texture_data(material,input.material_id);

    material_vertex_color = input.vertex_color;
    specular_aa_facet_turn = mesh_facet_turn(input.facet, mesh_pixel_size(dpdx(input.mesh_position), dpdy(input.mesh_position)));
    let surface = radiant_eval_surface(material, material_tex, MaterialInput(
        input.clip_position, input.world_position, input.world_normal,
        input.world_tangent, input.bitangent_sign, input.tex_coords, input.tex_coords1,
        cameras[0].position_near.xyz, globals.frame,
    ));

    if surface.alpha <= 0.001 { discard; }
    return surface;
}

// The feedback pass's fragment (`ForwardLitPass::feedback`): the same material
// evaluation as `fs_main`, at the pixels of the low-resolution pass where the
// fragment is the frame's visible surface, and no lighting and nothing written:
// its reads note the textures they read (`texture_demand.wgsl`). The guard goes
// first, in uniform control flow (it takes a derivative).
@fragment
fn fs_feedback(input: VertexOutput) {
    texture_feedback_begin(input.clip_position);
    // A clipped lane is evaluated like any other (a discard before the material's
    // derivatives leaves its quad's other lanes with undefined ones) and notes nothing.
    if HELIO_VIEW_CLIP && helio_view_clipped(cameras[0].view_info.y, cameras[0].clip_plane, input.world_position) { texture_demand_live = false; }
    _ = forward_surface(input);
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    if MESH_CUT_AWAY && all(abs(input.cut_coord) < vec3<f32>(1.0)) { discard; }
    if HELIO_VIEW_CLIP && helio_view_clipped(cameras[0].view_info.y, cameras[0].clip_plane, input.world_position) { discard; }
    let surface = forward_surface(input);

    let V = normalize(cameras[0].position_near.xyz - input.world_position);
    let N = surface.normal;
    let NdV = max(dot(N, V), 0.0);
    let albedo = surface.albedo.rgb;
    let alpha = surface.alpha;
    let roughness = surface.roughness;
    let metallic = surface.metallic;
    let F0 = surface.specular_f0;
    let emissive = surface.emissive;
    let ao = surface.ao;

    // The lights of the pixel's tile (the lights' forward function).
    let lit = light_forward(
        input.clip_position.xy, input.world_position,
        N, V, F0, albedo, roughness, metallic,
    );

    let ambient = globals.ambient_color.rgb * globals.ambient_intensity * albedo * ao;
    let color = lit.diffuse + lit.specular + ambient + emissive;

    return vec4<f32>(color, alpha);
}
