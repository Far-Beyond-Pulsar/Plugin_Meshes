//!use gbuffer_output
//!use frame_motion
enable wgpu_binding_array;
//!use helio_prelude
//!use specular_aa
//!use material_row
//!use material_surface
//!use texture_demand
//!use scene_texture_table
//!use texture_feedback
//!use frame_surface
//!use mesh_draw_rows
//!use mesh_impostor_mean
//!use mesh_representation
//!use mesh_representation_debug
//!use mesh_skinning
//!use frame_ray_stream
//!use lightmap_regions
//!use portal_chain

//! The meshes' G-buffer program (GPU-driven): the meshes' vertex layout and
//! instance rows, shaded by the material's template. A material class's
//! template (`radiant_eval_surface`, `helio_mats::radiant`) and a material
//! graph are composed after it (`RadiantTemplate::compose`); the material
//! row, its texture table and `default_pbr_surface` are the materials'
//! snippets.
//!
//! Two entry pairs, one program: `vs_main`/`fs_main` draw the culled
//! instances where they are; `vs_occurrence`/`fs_occurrence` draw them again
//! through the frame's portal chains (`helio_portal_api`): each occurrence
//! is an instance and a chain, mapped by the chain's composed matrix,
//! projected once by the camera, clipped to what the chain shows (the
//! aperture mask, each deeper opening's ray test, the deeper chains' holes)
//! and tagged with the chain's remap, so the lighting shades it in its own
//! world.
//!
//! Rasterises scene geometry into screen-sized textures:
//!   target 0 – albedo    (Rgba8Unorm)
//!   target 1 – normal    (Rgba16Float)
//!   target 2 – orm       (Rgba8Unorm)
//!   target 3 – emissive  (Rgba16Float)
//!   target 7 – velocity  (Rgba16Float) — screen-space motion in pixels/frame
//!                                          (helio-pass-tsr MOTION_VECTORS)
//!
//! Resolved F0 is packed into unused alpha channels:
//!   normal.a   = F0.r
//!   orm.a      = F0.g
//!   emissive.a = F0.b


struct Globals {
    frame: u32,
    delta_time: f32,
    light_count: u32,
    ambient_intensity: f32,
    ambient_color: vec4<f32>,
    debug_mode: u32,
    screen_width: f32,
    screen_height: f32,
    time: f32, // RADIANT_GLOBALS_TIME: seconds since start, for graph time nodes
    render_scale: f32, // the share of the display's resolution the frame renders at
}

// `VertexOutput::marks`: the instance moves by itself (its transform, skin or coordinate space changed since
// last frame). 1, as `gbuffer_motion` takes it.
const MESH_MARK_MOVING: u32 = 1u;
// It takes no decals (`INSTANCE_FLAG_NO_DECALS`).
const MESH_MARK_NO_DECALS: u32 = 2u;

// Whether the graph requested baked lighting's lightmap UV as the G-buffer's
// surface payload (`helio_frame_api::gbuffer::payload`): the drawer then
// writes each lightmapped object's atlas UV there.
override LIGHTMAP_PAYLOAD: bool = false;
// Whether the view the pipeline draws has a clip plane
// (`helio_frame_api::view::CLIP_CONSTANT`): only then does the fragment
// stage test it, so the primary view keeps early depth.
override HELIO_VIEW_CLIP: bool = false;
// The impostor switch in display pixels (`helio_mesh_api::ImpostorSwitch::size`),
// which the dissolve band and the switch band debug view compare against.
override MESH_SWITCH_SIZE: f32 = 0.0;
// `ImpostorSwitch::dissolve_band`: past the switch, the ratio of the instance
// to its width on screen where the classic geometry and the impostor dissolve
// pixel by pixel (`mesh_dissolve_level`). 0: no instance dissolves, and the
// program is the one without the test.
override MESH_DISSOLVE_BAND: f32 = 0.0;
// Whether instances carry a dissolve level of their own (`mesh_id` of a row with
// `INSTANCE_FLAG_SET`): some mesh instance set fades out over a distance.
override MESH_ROW_DISSOLVE: bool = false;
// 1: a cut-out is tested against a threshold hashed from the surface's texture coordinates, scaled
// to their derivative (`helio_mesh_api::RASTER_FLAG_HASHED_ALPHA` of the draw's segment), instead of
// the material's fixed one: a leaf keeps its coverage when minified, the temporal pass settles the
// noise. 0: the material's threshold.
override MESH_HASHED_ALPHA: f32 = 0.0;
// The draw's instances can be cut away (`helio_mesh_api::RASTER_FLAG_CUT_AWAY`
// of its segment): the fragment stage discards what its instance's box holds.
override MESH_CUT_AWAY: bool = false;

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform>          globals:                Globals;
@group(0) @binding(2) var<storage, read>    instance_data:          array<GpuInstanceData>;
// Baked lighting's per-object regions (`helio_bake_api::LIGHTMAP_REGIONS`),
// by `static_objects` row; a one-region stand-in without a bake.
@group(0) @binding(3) var<storage, read>    lightmap_regions:       array<LightmapRegion>;
// Per-draw-call-group compacted original instance slots, surviving both
// frustum culling (IndirectDispatchPass) and Hi-Z occlusion culling
// (OcclusionCullPass). The draw slot (`@location(15)`) ranges over the
// group's now-possibly-smaller compacted count, so it must be redirected
// through this buffer before indexing `instance_data` — it no longer equals
// the instance's real slot directly.
@group(0) @binding(4) var<storage, read>    compacted_indices:      array<u32>;
// Coordinate-space transforms — see `libhelio::{coordinate_space, set_coordinate_space}`.
// Slot 0 is always identity, so an untagged instance (the common case) is
// unaffected beyond one extra constant-buffer read + mat4x4 multiply.
// Sublevels and portals both work by tagging instances/draws with a non-zero
// slot here and moving the whole space with a single matrix write.
@group(0) @binding(5) var<storage, read>    coordinate_spaces:      array<mat4x4<f32>>;
@group(0) @binding(6) var<storage, read>    coordinate_spaces_prev: array<mat4x4<f32>>;
// The skin cache (`helio_mesh_api::SKIN_CACHE`, `mesh_skinning`): a skinned
// instance's vertices this frame and last, as the meshes' skin pass wrote them.
@group(0) @binding(7) var<storage, read>    skin_cache: array<SkinnedVertex>;
@group(0) @binding(8) var<storage, read>    skin_cache_rows: array<SkinCacheRow>;
// Per mesh instance, its cut-away box (`helio_mesh_api::MESH_CUT_AWAY`).
@group(0) @binding(9) var<storage, read>    mesh_cut_away: array<MeshCutAway>;

@group(1) @binding(0) var<storage, read>    materials:          array<GpuMaterial>;
@group(1) @binding(1) var<storage, read>    material_textures:  array<MaterialTextureData>;
//!declare scene_texture_table(1, 2)
// The feedback pass's (`GBufferPass::feedback`; the shading program drops these
// three, `helio_mats::without_texture_demand`): the mip each texture slot is
// read at this frame (`texture_demand.wgsl`), the frame's depth and which texel
// of each block this frame samples (`texture_feedback.wgsl`).
//!declare texture_demand(1, 2)
//!declare texture_feedback(1, 2)

@group(2) @binding(0) var uv_reference_texture: texture_2d<f32>;
@group(2) @binding(1) var uv_reference_sampler: sampler;

// The occurrence pipelines' (`helio_mesh_api::PortalOccurrenceFrameData`):
// per occurrence its chain (the instance slot is `compacted_indices`), the
// frame's live chains and their stages and holes, and the aperture mask.
@group(3) @binding(0) var<storage, read> occurrence_chains: array<u32>;
@group(3) @binding(1) var<storage, read> portal_chains:     array<GpuPortalChain>;
@group(3) @binding(2) var<storage, read> portal_stages:     array<GpuPortalStage>;
@group(3) @binding(3) var portal_mask: texture_2d<u32>;

struct Vertex {
    @location(0) position:       vec3<f32>,
    @location(2) tex_coords:     vec2<f32>,  // UV0 — material/albedo channel (may tile)
    @location(3) normal:         u32,
    @location(4) tangent:        u32,
    @location(5) lightmap_uv:    vec2<f32>,  // UV1 — dedicated lightmap channel, non-overlapping [0,1]
}

struct VertexOutput {
    @invariant @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position:     vec3<f32>,
    @location(1) world_normal:       vec3<f32>,
    @location(2) tex_coords:         vec2<f32>,
    @location(3) world_tangent:      vec3<f32>,
    @location(4) bitangent_sign:     f32,
    @location(5) @interpolate(flat) material_id:    u32,
    @location(6) lightmap_uv:        vec2<f32>,  // Lightmap atlas UV (or (0,0) if no lightmap)
    @location(7) prev_clip_position: vec4<f32>,  // Previous frame clip-space position (velocity)
    // What the instance's row says of its pixels (`MESH_MARK_*`).
    @location(8) @interpolate(flat) marks: u32,
    // An occurrence's chain (`portal_chains` row), and its point in its own
    // world (before the chain's map) for the clip. `vs_main` draws no chain: in
    // the switch band debug view it holds the instance's switch ratio's bits.
    @location(9) @interpolate(flat) chain: u32,
    @location(10) content_position: vec3<f32>,
    // UV1 as the mesh stores it (a material texture may use the second set).
    @location(11) tex_coords1:       vec2<f32>,
    // The plant's tint seed (`INSTANCE_FLAG_TINT_SEED`: `impostor_tree_tint`), 0: none.
    @location(12) @interpolate(flat) tint: u32,
    // The point in the mesh's own space, and the instance's mesh row
    // (`mesh_cut_away`'s).
    @location(13) mesh_position: vec3<f32>,
    @location(14) @interpolate(flat) mesh_row: u32,
}

fn decode_snorm8x4(packed: u32) -> vec3<f32> {
    return unpack4x8snorm(packed).xyz;
}

// `slot` is per-instance vertex data, which every backend offsets by the
// indirect draw's `first_instance` (`helio_pass_gbuffer::draw_slots`).
@vertex
fn vs_main(v: Vertex, @location(15) slot: u32, @location(14) pool_vertex: u32) -> VertexOutput {
    let identity = mat4x4<f32>(
        vec4<f32>(1.0, 0.0, 0.0, 0.0), vec4<f32>(0.0, 1.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 1.0, 0.0), vec4<f32>(0.0, 0.0, 0.0, 1.0));
    var out = mesh_vertex(v, instance_data[compacted_indices[slot]], pool_vertex, identity, identity);
    if globals.debug_mode == MESH_DEBUG_SWITCH_BAND {
        out.chain = bitcast<u32>(mesh_switch_ratio_of(instance_data[compacted_indices[slot]]));
    } else if MESH_ROW_DISSOLVE {
        let inst = instance_data[compacted_indices[slot]];
        let level = select(MESH_DISSOLVE_ONE, inst.mesh_id, (inst.flags & INSTANCE_FLAG_SET) != 0u);
        out.chain = (level << 16u) | mesh_dissolve_key(inst.bounds.xyz);
    } else if MESH_DISSOLVE_BAND > 0.0 {
        // The geometry's level and the instance key, for the fragment's dither.
        let inst = instance_data[compacted_indices[slot]];
        out.chain = (mesh_dissolve_level(mesh_switch_ratio_of(inst), MESH_DISSOLVE_BAND) << 16u) | mesh_dissolve_key(inst.bounds.xyz);
    }
    return out;
}

// An occurrence through a portal chain: the instance (`compacted_indices`)
// mapped by its chain's composed matrix (this frame's and last frame's, for
// its motion).
@vertex
fn vs_occurrence(v: Vertex, @location(15) slot: u32, @location(14) pool_vertex: u32) -> VertexOutput {
    let chain_index = occurrence_chains[slot];
    let chain = portal_chains[chain_index];
    var out = mesh_vertex(
        v, instance_data[compacted_indices[slot]], pool_vertex,
        chain.content_to_drawn, chain.prev_content_to_drawn);
    out.chain = chain_index;
    out.marks |= select(0u, MESH_MARK_MOVING, portal_chain_moved(chain));
    // The surface's tag: drawn through the chain's remap.
    out.lightmap_uv = gbuffer_remap_tag(chain.remap, GBUFFER_TAG_PLAIN);
    return out;
}

// `mesh_impostor_switch_ratio` of an instance with a ready impostor, or -1.
fn mesh_switch_ratio_of(inst: GpuInstanceData) -> f32 {
    if (inst.flags & INSTANCE_FLAG_IMPOSTOR_READY) == 0u {
        return -1.0;
    }
    let center = (coordinate_spaces[instance_coordinate_space(inst.flags)] * vec4<f32>(inst.bounds.xyz, 1.0)).xyz;
    return mesh_impostor_switch_ratio(cameras[0], inst.bounds.w, distance(center, cameras[0].position_near.xyz),
        globals.screen_height, MESH_SWITCH_SIZE * globals.render_scale);
}

/// The meshes' vertex: `inst` in its coordinate space, then through `map`
/// (identity where it is drawn; a chain's composed matrix through a portal,
/// `prev_map` last frame's).
fn mesh_vertex(
    v: Vertex,
    inst: GpuInstanceData,
    pool_vertex: u32,
    map: mat4x4<f32>,
    prev_map: mat4x4<f32>,
) -> VertexOutput {
    // A skinned instance's vertex from the skin cache (its pose this frame
    // and last); a rigid one's as it is.
    let skinned = mesh_skinned_vertex(
        inst, pool_vertex, v.position, decode_snorm8x4(v.normal), decode_snorm8x4(v.tangent));
    let local_position = skinned.position;
    let local_normal = skinned.normal;
    let local_tangent = skinned.tangent;

    // Coordinate space: world space (slot 0, identity) for the overwhelming
    // common case, or wherever a sublevel/portal has placed this instance.
    // See the `coordinate_spaces` binding above.
    let space_id   = instance_coordinate_space(inst.flags);
    let space      = coordinate_spaces[space_id];
    let space_prev = coordinate_spaces_prev[space_id];
    let map_rot    = mat3x3<f32>(map[0].xyz, map[1].xyz, map[2].xyz);
    let space_rot  = map_rot * mat3x3<f32>(space[0].xyz, space[1].xyz, space[2].xyz);

    var content_pos = space * (inst.transform * vec4<f32>(local_position, 1.0));
    // A placed plant follows the ground it stands on (`INSTANCE_FLAG_GROUND_CONFORM`; 0 for any other row).
    let ground_lift = mesh_ground_conform(inst, content_pos.xyz);
    content_pos.y += ground_lift;
    let world_pos  = map * content_pos;

    // Normals transform by the inverse-transpose (stored in normal_mat), then
    // by the coordinate space's rotation. Coordinate spaces are always rigid
    // (translation + rotation, never scaled), so `space_rot` is its own
    // inverse-transpose and needs no separate normal-matrix treatment.
    let normal_mat = space_rot * mat3x3<f32>(
        inst.normal_mat_0.xyz,
        inst.normal_mat_1.xyz,
        inst.normal_mat_2.xyz,
    );

    // Tangents are NOT normals — they transform by the regular upper-3×3 of
    // the model matrix (no inverse-transpose), then the same rigid rotation.
    let model_mat3 = space_rot * mat3x3<f32>(
        inst.transform[0].xyz,
        inst.transform[1].xyz,
        inst.transform[2].xyz,
    );

    // Previous-frame clip position for velocity buffer. Uses the coordinate
    // space's own previous-frame transform so a moving sublevel/portal still
    // produces correct motion vectors instead of a false one-frame pop.
    let prev_local_position = skinned.previous;
    let prev_model  = instance_prev_model(inst);
    let prev_world  = prev_map * (space_prev * (prev_model * vec4<f32>(prev_local_position, 1.0) + vec4<f32>(0.0, ground_lift, 0.0, 0.0)));
    let prev_clip   = cameras[0].prev_view_proj * prev_world;

    var out: VertexOutput;
    // Keep projection separate: precombining P*V rounds away depth precision
    // needed by world-position reconstruction and ray-query self-hit offsets.
    // The depth prepass and forward/transparent variants must match this order.
    out.clip_position      = cameras[0].proj * (cameras[0].view * world_pos);
    out.world_position     = world_pos.xyz;
    out.world_normal       = normalize(normal_mat  * local_normal);
    // As long as it comes: the material's frame takes its direction, and a mesh
    // without one has none (`material_normal_frame`).
    out.world_tangent      = model_mat3 * local_tangent;
    out.bitangent_sign     = unpack4x8snorm(v.tangent).w;
    out.tex_coords         = v.tex_coords;
    out.tex_coords1        = v.lightmap_uv;
    out.material_id        = inst.material_id;
    out.tint               = select(0u, inst.mesh_id, (inst.flags & INSTANCE_FLAG_TINT_SEED) != 0u);
    out.prev_clip_position = prev_clip;
    out.chain              = 0u;
    out.content_position   = content_pos.xyz;
    out.mesh_position      = local_position;
    out.mesh_row           = inst.mesh_id;
    let moved = any(prev_model[0] != inst.transform[0]) || any(prev_model[1] != inst.transform[1])
        || any(prev_model[2] != inst.transform[2]) || any(prev_model[3] != inst.transform[3])
        || any(space_prev[0] != space[0]) || any(space_prev[1] != space[1])
        || any(space_prev[2] != space[2]) || any(space_prev[3] != space[3]);
    out.marks = select(0u, MESH_MARK_MOVING, moved || (inst.flags & INSTANCE_FLAG_SKINNED) != 0u)
        | select(0u, MESH_MARK_NO_DECALS, (inst.flags & INSTANCE_FLAG_NO_DECALS) != 0u);
    
    // The object's lightmap atlas UV, as the surface payload, when the graph
    // requested it (baked lighting's `LIGHTMAP_UV`); otherwise the plain tag.
    //
    // The lightmap UV is the mesh's UV1 channel: a unique, non-overlapping
    // [0,1] layout (tiled UV0 is not one), which the bake used too. Only a
    // mesh baked with UV1 has a region; every other object reads a zero
    // region and keeps the plain tag. The region's half-texel clamp keeps
    // bilinear filtering inside it.
    out.lightmap_uv = GBUFFER_TAG_PLAIN;
    if LIGHTMAP_PAYLOAD && inst.object_row < arrayLength(&lightmap_regions) {
        let atlas = lightmap_atlas_uv(lightmap_regions[inst.object_row], v.lightmap_uv);
        if atlas.x >= 0.0 {
            out.lightmap_uv = atlas;
        }
    }
    return out;
}

// ── Fragment ─────────────────────────────────────────────────────────────────

// `GBufferOutput`: the frame's targets (`//!use gbuffer_output`).

fn compute_velocity(input: VertexOutput) -> vec4<f32> {
    return gbuffer_motion(
        cameras[0].proj, cameras[0].view, input.clip_position.xy, input.clip_position.z, input.world_position,
        input.prev_clip_position, vec2<f32>(globals.screen_width, globals.screen_height),
        input.marks & MESH_MARK_MOVING);
}

@fragment
fn fs_main(vertex: VertexOutput, @builtin(front_facing) front: bool) -> GBufferOutput {
    if (MESH_DISSOLVE_BAND > 0.0 || MESH_ROW_DISSOLVE) && globals.debug_mode != MESH_DEBUG_SWITCH_BAND
        && !mesh_dissolve_keeps_geometry(vec2<u32>(vertex.clip_position.xy), vertex.chain & 0xffffu, cameras[0], globals.frame, vertex.chain >> 16u) {
        discard;
    }
    if MESH_CUT_AWAY && mesh_cut_away_hides(mesh_cut_away[vertex.mesh_row], vertex.mesh_position) { discard; }
    if HELIO_VIEW_CLIP && helio_view_clipped(cameras[0].view_info.y, cameras[0].clip_plane, vertex.world_position) { discard; }
    let identity = mat3x3<f32>(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
    var shaded = mesh_fragment(vertex, front, identity, cameras[0].position_near.xyz);
    if globals.debug_mode == MESH_DEBUG_REPRESENTATION {
        shaded.albedo = vec4<f32>(MESH_COLOUR_TRIANGLES, 1.0);
    } else if globals.debug_mode == MESH_DEBUG_SWITCH_BAND {
        shaded.albedo = vec4<f32>(mesh_switch_band_colour(bitcast<f32>(vertex.chain)), 1.0);
    }
    return shaded;
}

// What a chain shows: beyond its outermost opening where the aperture mask
// holds it, through each deeper opening, and not behind a deeper chain's
// opening (that chain draws there).
@fragment
fn fs_occurrence(vertex: VertexOutput, @builtin(front_facing) front: bool) -> GBufferOutput {
    occurrence_discard(vertex);
    if MESH_CUT_AWAY && mesh_cut_away_hides(mesh_cut_away[vertex.mesh_row], vertex.mesh_position) { discard; }
    let chain = portal_chains[vertex.chain];
    let rotation = portal_chain_rotation(chain);
    let eye = transpose(rotation) * (cameras[0].position_near.xyz - chain.content_to_drawn[3].xyz);
    return mesh_fragment(vertex, front, rotation, eye);
}

// Whether the chain shows this fragment (see above).
fn occurrence_shows(vertex: VertexOutput) -> bool {
    let chain = portal_chains[vertex.chain];
    let p = vertex.content_position;
    let mask = textureLoad(portal_mask, vec2<i32>(vertex.clip_position.xy), 0).r;
    if !portal_outer_shows(chain, portal_stages[chain.first_stage], p, mask) { return false; }
    for (var s = 1u; s < chain.stage_count; s += 1u) {
        if !portal_stage_shows(portal_stages[chain.first_stage + s], p) { return false; }
    }
    for (var h = 0u; h < chain.hole_count; h += 1u) {
        if portal_hole_covers(portal_stages[chain.first_hole + h], p) { return false; }
    }
    return true;
}

fn occurrence_discard(vertex: VertexOutput) {
    if !occurrence_shows(vertex) { discard; }
}

// The feedback pass's fragments (`GBufferPass::feedback`): the same material
// evaluation as the shading entries above, at the pixels of the low-resolution
// pass where the fragment is the frame's visible surface, and nothing written:
// its reads note the textures they read (`texture_demand.wgsl`). The guard goes
// first, in uniform control flow (it takes a derivative).
@fragment
fn fs_feedback(vertex: VertexOutput, @builtin(front_facing) front: bool) {
    texture_feedback_begin(vertex.clip_position);
    mesh_keeps_cut_out = true;
    // A clipped lane is evaluated like any other (a discard here would leave its
    // quad's other lanes with undefined derivatives) and notes nothing.
    if HELIO_VIEW_CLIP && helio_view_clipped(cameras[0].view_info.y, cameras[0].clip_plane, vertex.world_position) { texture_demand_live = false; }
    let identity = mat3x3<f32>(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
    _ = mesh_feedback(vertex, front, identity, cameras[0].position_near.xyz);
}

@fragment
fn fs_occurrence_feedback(vertex: VertexOutput, @builtin(front_facing) front: bool) {
    texture_feedback_begin(vertex.clip_position);
    mesh_keeps_cut_out = true;
    // As `fs_feedback`: a lane the chain hides is evaluated and notes nothing.
    if !occurrence_shows(vertex) { texture_demand_live = false; }
    let chain = portal_chains[vertex.chain];
    let rotation = portal_chain_rotation(chain);
    let eye = transpose(rotation) * (cameras[0].position_near.xyz - chain.content_to_drawn[3].xyz);
    _ = mesh_feedback(vertex, front, rotation, eye);
}

// The feedback entries keep a cut-out fragment (its coarse, four times larger pixel
// may cut what the frame's own pixel keeps, and a discard would lose every read
// after it): they note everything the material reads for any fragment the guard
// accepts, which can only over-ask (a hole in a card over a visible surface).
var<private> mesh_keeps_cut_out: bool = false;

fn mesh_hash2(v: vec2<f32>) -> f32 {
    return fract(1.0e4 * sin(17.0 * v.x + 0.1 * v.y) * (0.1 + abs(sin(13.0 * v.y + v.x))));
}

// The threshold a cut-out's alpha must reach: the material's `fixed`, or (MESH_HASHED_ALPHA) a hash of
// the texture coordinates at the scale of their derivative, blended between the two nearest scales
// so it does not step (hashed alpha testing, Wyman and McGuire 2017; the web forest's `mesh.wgsl`
// uses the same). Must be called in uniform control flow (it takes derivatives).
fn mesh_alpha_threshold(uv: vec2<f32>, fixed: f32) -> f32 {
    if MESH_HASHED_ALPHA < 0.5 {
        return fixed;
    }
    let max_deriv = max(length(dpdx(uv)), length(dpdy(uv)));
    let pix_scale = 1.0 / max(max_deriv, 1.0e-6);
    let scales = vec2<f32>(exp2(floor(log2(pix_scale))), exp2(ceil(log2(pix_scale))));
    let alpha = vec2<f32>(mesh_hash2(floor(scales.x * uv)), mesh_hash2(floor(scales.y * uv)));
    let lerp_factor = fract(log2(pix_scale));
    let x = (1.0 - lerp_factor) * alpha.x + lerp_factor * alpha.y;
    let a = min(lerp_factor, 1.0 - lerp_factor);
    let cases = vec3<f32>(x * x / (2.0 * a * (1.0 - a)), (x - 0.5 * a) / (1.0 - a), 1.0 - (1.0 - x) * (1.0 - x) / (2.0 * a * (1.0 - a)));
    var threshold = cases.z;
    if x < 1.0 - a {
        threshold = cases.y;
    }
    if x < a {
        threshold = cases.x;
    }
    return clamp(threshold, 1.0e-6, 1.0);
}

// A fragment's cut-out test, which every program makes before any other
// texture read: the empty pixels of a card are not the surface.
fn mesh_cut_out(material: GpuMaterial, material_tex: MaterialTextureData, uv: vec2<f32>) {
    let threshold = mesh_alpha_threshold(uv, material_tex.params.z);
    // Reject empty card pixels before normal/ORM/extension texture reads,
    // including debug views. Graph materials retain their post-evaluation test.
    if (material.flags & MATERIAL_FLAG_ALPHA_TEST) != 0u && (material.flags & MATERIAL_FLAG_HAS_CUSTOM_SHADER) == 0u && material.material_class == MATERIAL_CLASS_DEFAULT {
        let alpha = material.base_color.a * sample_texture(material_tex.base_color, uv, vec4<f32>(1.0)).a;
        if alpha < threshold && !mesh_keeps_cut_out { discard; }
    }
}

// The fragment as its back faces see it: a two-sided material turns its normal.
fn mesh_face(vertex: VertexOutput, front: bool, material: GpuMaterial) -> VertexOutput {
    var input = vertex;
    if !front && (material.flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u {
        input.world_normal = -input.world_normal;
        input.bitangent_sign = -input.bitangent_sign;
    }
    return input;
}

// The fragment's surface, as the material evaluates it and every program
// that draws it needs it: the material graph's, cut out where it is empty,
// its normal in the drawn frame.
// Material graphs evaluate in the content's world. Only the final
// G-buffer normal rotates back into the projected frame's world.
fn mesh_surface(input: VertexOutput, material: GpuMaterial, material_tex: MaterialTextureData, content_to_drawn: mat3x3<f32>, eye: vec3<f32>) -> SurfaceData {
    let drawn_to_content = transpose(content_to_drawn);
    var surface = radiant_eval_surface(material, material_tex, MaterialInput(
        input.clip_position, input.content_position, drawn_to_content * input.world_normal,
        drawn_to_content * input.world_tangent, input.bitangent_sign, input.tex_coords, input.tex_coords1,
        eye, globals.frame,
    ));

    // Alpha test
    if surface.alpha <= 0.001 && !mesh_keeps_cut_out { discard; }
    if surface.alpha < mesh_alpha_threshold(input.tex_coords, material_tex.params.z) && !mesh_keeps_cut_out { discard; }

    surface.normal = content_to_drawn * surface.normal;
    return surface;
}

// What the feedback pass evaluates: the surface of `mesh_fragment`, without
// its debug views or its output.
fn mesh_feedback(vertex: VertexOutput, front: bool, content_to_drawn: mat3x3<f32>, eye: vec3<f32>) -> SurfaceData {
    scene_texture_footprint = exp2(bitcast<f32>(cameras[0].view_info.x));
    let material = material_at(vertex.material_id);
    let material_tex = material_texture_data(material, vertex.material_id);
    mesh_cut_out(material, material_tex, vertex.tex_coords);
    return mesh_surface(mesh_face(vertex, front, material), material, material_tex, content_to_drawn, eye);
}

fn mesh_fragment(vertex: VertexOutput, front: bool, content_to_drawn: mat3x3<f32>, eye: vec3<f32>) -> GBufferOutput {
    scene_texture_footprint = exp2(bitcast<f32>(cameras[0].view_info.x));
    let material = material_at(vertex.material_id);
    let material_tex = material_texture_data(material,vertex.material_id);
    mesh_cut_out(material, material_tex, vertex.tex_coords);
    let input = mesh_face(vertex, front, material);

    // DEBUG MODE 1: Show the shared UV reference texture across UV0.
    if globals.debug_mode == 1u {
        let grid = textureSample(uv_reference_texture, uv_reference_sampler, input.tex_coords);
        return GBufferOutput(
            vec4<f32>(grid.rgb, 1.0),
            vec4<f32>(0.0, 0.0, 1.0, 0.0),
            vec4<f32>(0.0),
            vec4<f32>(0.0),
            vec2<f32>(0.0),
            vec4<f32>(0.0),
            vec4<f32>(0.0),
            compute_velocity(input)
        );
    }

    // DEBUG MODE 2: Show texture sample directly
    if globals.debug_mode == 2u {
        let base_sample = sample_texture(material_tex.base_color, input.tex_coords, vec4<f32>(1.0));
        return GBufferOutput(
            vec4<f32>(base_sample.rgb, 1.0),
            vec4<f32>(0.0, 0.0, 1.0, 0.0),
            vec4<f32>(0.0),
            vec4<f32>(0.0),
            vec2<f32>(0.0),
            vec4<f32>(0.0),
            vec4<f32>(0.0),
            compute_velocity(input)
        );
    }

    // DEBUG MODE 3: Geometry normals only (skip normal mapping)
    if globals.debug_mode == 3u {
        let uv = input.tex_coords;
        let base_sample = sample_texture(material_tex.base_color, uv, vec4<f32>(1.0));
        let albedo = material.base_color * base_sample;
        let N_geom = normalize(input.world_normal);
        let orm_sample = sample_texture(material_tex.roughness_metallic, uv, vec4<f32>(1.0));
        let roughness = clamp(material.roughness_metallic.x * orm_sample.g, 0.045, 1.0);
        let metallic = clamp(material.roughness_metallic.y * orm_sample.b, 0.0, 1.0);
        return GBufferOutput(
            vec4<f32>(albedo.rgb, albedo.a),
            vec4<f32>(N_geom, 0.0),
            vec4<f32>(1.0, roughness, metallic, 0.0),
            vec4<f32>(0.0),
            vec2<f32>(0.0),
            vec4<f32>(0.0),
            vec4<f32>(0.0),
            compute_velocity(input)
        );
    }

    var surface = mesh_tinted(mesh_surface(input, material, material_tex, content_to_drawn, eye), input.tint);
    surface.flags |= select(0u, SURFACE_FLAG_NO_OVERLAYS, (input.marks & MESH_MARK_NO_DECALS) != 0u);
    return gbuffer_output(surface, input.lightmap_uv, compute_velocity(input));
}

// A seeded plant's surface in its own shade (`impostor_tree_tint`, as its impostor and far point shade it): its
// colour, and the light its leaves let through with it.
fn mesh_tinted(s: SurfaceData, seed: u32) -> SurfaceData {
    if seed == 0u {
        return s;
    }
    var out = s;
    let tinted = impostor_tree_tint(seed, s.albedo.rgb);
    out.albedo = vec4<f32>(tinted, s.albedo.a);
    if (s.flags & SURFACE_FLAG_TWO_SIDED) != 0u {
        let by = tinted / max(s.albedo.rgb, vec3<f32>(1e-4));
        out.subsurface_color = surface_transmission_bound(tinted, s.subsurface_color * by);
    }
    return out;
}
