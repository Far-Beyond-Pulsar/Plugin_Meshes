//!use specular_aa
//!use material_row
//!use material_surface
//!use texture_demand
//!use scene_texture_table
//!use texture_feedback
//!use mesh_draw_rows
//!use mesh_facets
//!use mesh_skinning
//!use mesh_hashed_alpha
//!use frame_motion
//!use forward_output
//!use mesh_vertex_color

// The meshes' forward program: lit in its drawer by the lights' `forward_light`
// (`helio_light_api::ForwardLighting`, bind group 3, whose markers come before
// this). A material class's template (its surface function) is composed after it
// (`RadiantTemplate::compose`); the material row, its texture table and
// `default_pbr_surface` are the materials' snippets.

enable wgpu_binding_array;


struct Globals {
    frame:         u32,
    delta_time:    f32,
    screen_width:  f32,
    screen_height: f32,
    time: f32, // RADIANT_GLOBALS_TIME: seconds since start, for graph time nodes
}

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform>       globals: Globals;
@group(0) @binding(2) var<storage, read> instance_data: array<GpuInstanceData>;
@group(0) @binding(3) var<storage, read> compacted_indices: array<u32>;
// The skin cache (`helio_mesh_api::SKIN_CACHE`, `mesh_skinning`).
@group(0) @binding(4) var<storage, read> skin_cache: array<SkinnedVertex>;
@group(0) @binding(5) var<storage, read> skin_cache_rows: array<SkinCacheRow>;
// Per mesh instance, its cut-away box (`helio_mesh_api::MESH_CUT_AWAY`). Read by
// the vertex stage: the fragment stage has no storage buffer left at baseline
// WebGPU's limit of 8.
@group(0) @binding(6) var<storage, read> mesh_cut_away: array<MeshCutAway>;
// The coordinate spaces the instances are placed in
// (`instance_coordinate_space`), 0 the world's, and last frame's.
@group(0) @binding(7) var<storage, read> coordinate_spaces: array<mat4x4<f32>>;
@group(0) @binding(8) var<storage, read> coordinate_spaces_prev: array<mat4x4<f32>>;

// The draw's instances can be cut away (`helio_mesh_api::RASTER_FLAG_CUT_AWAY`
// of its segment), or are cut out by a hashed threshold (`RASTER_FLAG_HASHED_ALPHA`).
override MESH_CUT_AWAY: bool = false;
override MESH_HASHED_ALPHA: bool = false;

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
    // Last frame's clip position, and 1 where the instance moves by itself.
    @location(8) prev_clip_position: vec4<f32>,
    @location(9) @interpolate(flat) moving: u32,
    // What the instance adds to its surface's flags (`SURFACE_FLAG_NO_OVERLAYS`).
    @location(10) @interpolate(flat) surface_flags: u32,
    // The mesh's vertex colour, linear (`material_vertex_color`).
    @location(11) vertex_color:  vec4<f32>,
    // The triangle's facet (`mesh_facet`) and the point in the mesh's own space.
    @location(12) @interpolate(flat) facet: u32,
    @location(13) mesh_position: vec3<f32>,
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
    let space_id   = instance_coordinate_space(inst.flags);
    let space      = coordinate_spaces[space_id];
    let space_prev = coordinate_spaces_prev[space_id];
    let space_rot  = mat3x3<f32>(space[0].xyz, space[1].xyz, space[2].xyz);
    var world_pos  = space * (inst.transform * vec4<f32>(local_position, 1.0));
    // A placed plant follows the ground it stands on (0 for any other row).
    let ground_lift = mesh_ground_conform(inst, world_pos.xyz);
    world_pos.y += ground_lift;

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

    // The same point last frame: its pose, its transform and its space's then.
    let prev_model = instance_prev_model(inst);
    let prev_world = space_prev * (prev_model * vec4<f32>(skinned.previous, 1.0) + vec4<f32>(0.0, ground_lift, 0.0, 0.0));

    var out: VertexOutput;
    out.prev_clip_position = cameras[0].prev_view_proj * prev_world;
    let moved = any(prev_model[0] != inst.transform[0]) || any(prev_model[1] != inst.transform[1])
        || any(prev_model[2] != inst.transform[2]) || any(prev_model[3] != inst.transform[3])
        || any(space_prev[0] != space[0]) || any(space_prev[1] != space[1])
        || any(space_prev[2] != space[2]) || any(space_prev[3] != space[3]);
    out.moving = select(0u, 1u, moved || (inst.flags & INSTANCE_FLAG_SKINNED) != 0u);
    out.surface_flags = select(0u, SURFACE_FLAG_NO_OVERLAYS, (inst.flags & INSTANCE_FLAG_NO_DECALS) != 0u);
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

// The least alpha of a cut-out's surface: the material's own, or the hashed one
// (`//!use mesh_hashed_alpha`). Takes derivatives: call it in uniform control flow.
fn forward_alpha_threshold(uv: vec2<f32>, fixed: f32) -> f32 {
    if !MESH_HASHED_ALPHA { return fixed; }
    return mesh_hashed_threshold(uv, max(length(dpdx(uv)), length(dpdy(uv))));
}

// The fragment's surface, as the material evaluates it, on the side it is seen
// from, and the least alpha it is there at. It reaches only the material table,
// the cameras and the frame counter, which is what the feedback pass's bind
// groups hold.
struct ForwardMeshSurface {
    surface:   SurfaceData,
    threshold: f32,
}

fn forward_surface(vertex: VertexOutput, front: bool) -> ForwardMeshSurface {
    scene_texture_footprint = exp2(bitcast<f32>(cameras[0].view_info.x));
    let material = material_at(vertex.material_id);
    let material_tex = material_texture_data(material, vertex.material_id);
    let threshold = forward_alpha_threshold(vertex.tex_coords, material_tex.params.z);

    // A two-sided material turns the normal of its back faces.
    let side = select(1.0, -1.0, !front && (material.flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u);
    material_vertex_color = vertex.vertex_color;
    specular_aa_facet_turn = mesh_facet_turn(vertex.facet, mesh_pixel_size(dpdx(vertex.mesh_position), dpdy(vertex.mesh_position)));
    var surface = radiant_eval_surface(material, material_tex, MaterialInput(
        vertex.clip_position, vertex.world_position, vertex.world_normal * side,
        vertex.world_tangent, vertex.bitangent_sign * side, vertex.tex_coords, vertex.tex_coords1,
        cameras[0].position_near.xyz, globals.frame,
    ));
    surface.flags |= vertex.surface_flags;
    surface.flags |= select(0u, SURFACE_FLAG_MOVES, vertex.moving != 0u);
    return ForwardMeshSurface(surface, threshold);
}

// The feedback pass's fragment (`ForwardLitPass::feedback`): the same material
// evaluation as `fs_main`, at the pixels of the low-resolution pass where the
// fragment is the frame's visible surface, and no lighting and nothing written:
// its reads note the textures they read (`texture_demand.wgsl`). The guard goes
// first, in uniform control flow (it takes a derivative).
@fragment
fn fs_feedback(input: VertexOutput, @builtin(front_facing) front: bool) {
    texture_feedback_begin(input.clip_position);
    // A clipped lane is evaluated like any other (a discard before the material's
    // derivatives leaves its quad's other lanes with undefined ones) and notes nothing.
    if HELIO_VIEW_CLIP && helio_view_clipped(cameras[0].view_info.y, cameras[0].clip_plane, input.world_position) { texture_demand_live = false; }
    // A cut-out fragment notes its reads too: this pass's larger pixel may cut
    // what the frame's own keeps.
    _ = forward_surface(input, front);
}

@fragment
fn fs_main(input: VertexOutput, @builtin(front_facing) front: bool) -> ForwardOutput {
    // Everything that takes a derivative comes before a discard.
    let shaded = forward_surface(input, front);
    let surface = shaded.surface;
    let face = forward_light_face(input.world_position, surface.normal);
    if MESH_CUT_AWAY && all(abs(input.cut_coord) < vec3<f32>(1.0)) { discard; }
    if HELIO_VIEW_CLIP && helio_view_clipped(cameras[0].view_info.y, cameras[0].clip_plane, input.world_position) { discard; }
    if surface.alpha <= 0.001 || surface.alpha < shaded.threshold { discard; }

    return forward_output(
        forward_light(surface, input.world_position, face, input.clip_position.xy),
        gbuffer_motion(
            cameras[0].proj, cameras[0].view, input.clip_position.xy, input.clip_position.z,
            input.world_position, input.prev_clip_position,
            vec2<f32>(globals.screen_width, globals.screen_height), input.moving),
    );
}
