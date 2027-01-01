//!use helio_prelude
//!use frame_sky
//!use sky_table
//!use sky_radiance
//!use surface_ambient
//!use surface_environment
//!use frame_bsdf
//!use light_list
//!use light_zbins
//!use sun_occlusion
//!use light_incidence
//!use light_shapes
//!use light_ltc
//!use sun_transmittance
//!use light_forward_lamp
//!use light_forward
//!use shadow_atlas
//!use shadow_lookup
//!use shadow_filter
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
//!use portal_chain
//!use portal_shows
//!use frame_ray_stream
//!use frame_indirect_occlusion
enable wgpu_binding_array;

// The meshes' transparent program: the vertex layout and instance rows,
// shaded by the material's own surface (the opaque template's
// `radiant_eval_surface`, with its material graph, composed after this by
// `RadiantTemplate::compose`), lit by the lights' forward function and the
// sky, and accumulated as weighted blended order-independent transparency
// with coloured transmittance and refraction (McGuire and Mara 2017,
// "Phenomenological Transparency"):
//
//   accumulation  rgb: sum of w * radiance (premultiplied: what the layer
//                 reflects and emits, and what it lets through that this
//                 shader resolved itself), a: sum of w * coverage
//   transmittance rgb: product of what each layer lets through of the scene
//                 behind, by colour; a: product of (1 - coverage)
//   refraction    xy: sum of coverage * screen offset (the layers' bends add
//                 up), z: sum of k * blur level, a: sum of k, k the layer's
//                 refracting weight (0 for a surface that is no glass)
//
// The composite (`oit_composite.wgsl`) reads the opaque scene behind at the
// summed refraction offset, blurred by the averaged level, multiplies it by
// the transmittance and adds the normalised radiance. One layer is exact;
// overlapping layers average their radiance, add their bends and multiply
// their transmittance exactly.

struct Globals {
    frame:             u32,
    delta_time:        f32,
    light_count:       u32,
    ambient_intensity: f32,
    ambient_color:     vec4<f32>,
    screen_width:      f32,
    screen_height:     f32,
    // 1: refract the scene behind glass (`TransparencySettings::refraction`).
    refraction:        u32,
    time: f32, // RADIANT_GLOBALS_TIME: seconds since start, for graph time nodes
    // Most blur levels the composite has (`TransparencySettings::blur_levels`).
    blur_levels:       f32,
    // Rays toward local lights a fragment traces (`TransparencySettings::shadow_rays`).
    shadow_rays:       u32,
    // Where the indirect light comes from (`TransparencySettings::bounced_light`): 0 the open sky, 1 the
    // probes at the fragment, 2 the light grid for all but glass.
    bounced_light:     u32,
}

// The frame's camera; in a frame with portals, what each live chain shows is
// drawn from the cameras after it (`helio_portal_api::PORTAL_VIEWS`).
@group(0) @binding(0) var<storage, read> cameras: array<Camera>;
@group(0) @binding(1) var<uniform>       globals:       Globals;
@group(0) @binding(2) var<storage, read> instance_data: array<GpuInstanceData>;
// The skin cache (`helio_mesh_api::SKIN_CACHE`, `mesh_skinning`).
@group(0) @binding(3) var<storage, read> skin_cache: array<SkinnedVertex>;
@group(0) @binding(4) var<storage, read> skin_cache_rows: array<SkinCacheRow>;
// The sky over the surfaces (the frame's `sky` contract; zero without one).
@group(0) @binding(5) var<uniform> sky_frame: SkyFrame;
@group(0) @binding(6) var<uniform> sky_table: array<vec4<f32>, SKY_TABLE_VEC4S>;
// The sky's radiance by direction (`sky::SKY_RADIANCE`, its stand-in without
// a sky): what glass reflects, and what it shows where its refraction leaves
// the screen into the sky.
@group(0) @binding(7) var sky_radiance: texture_3d<f32>;
@group(0) @binding(8) var sky_radiance_sampler: sampler;
// The opaque scene's depth (the frame's depth, attached read-only): how far
// the scene behind a glass surface is, and behind a card that fades into it.
@group(0) @binding(9) var scene_depth: texture_depth_2d; // RADIANT_SCENE_DEPTH: for graph depth_behind nodes
// The nearest back face of the transparent surfaces at each pixel (the pass
// draws their back faces first, `TransparentPass`): where light that entered
// a glass body at a front face leaves it again, so a hollow vase is crossed
// by its wall and a solid ball by its chord. Its depth, and (`glass_normals`)
// its interpolated normal. Layer 0 is the nearest back face; layer 1, with
// `TransparencySettings::concave_glass`, the next behind it, where light that
// entered a concave body again leaves it. While the scene has no glass both
// are a 1x1 stand-in of one layer, all sky: no back face.
@group(0) @binding(10) var glass_back: texture_depth_2d_array;
@group(0) @binding(11) var glass_normals: texture_2d_array<u32>;
// Terrain sun-occlusion clipmap frame uniform (`//!use sun_occlusion`; placed
// in group 0 because group 1 holds the bindless texture array, and wgpu
// forbids a uniform buffer in the same bind group as a binding array).
@group(0) @binding(12) var<uniform> sun_occlusion_frame: SunOcclusionFrame;
// The coordinate spaces the instances are placed in
// (`instance_coordinate_space`), 0 the world's. 13 to 20 are the lamps' and the
// probes' (`lamps.wgsl`, `surroundings_probes.wgsl`), 22 to 24 the portals'
// (`portals.wgsl`).
@group(0) @binding(21) var<storage, read> coordinate_spaces: array<mat4x4<f32>>;

@group(1) @binding(0) var<storage, read> lights:              array<GpuLight>;
@group(1) @binding(1) var<storage, read> light_zbin_data:     array<u32>;
@group(1) @binding(2) var                sun_occlusion_maps:  texture_2d<f32>;
@group(1) @binding(3) var<storage, read> sun_occlusion_pages: array<u32>;

// The fragment stage binds 8 storage buffers (WebGPU's default per-stage
// limit); a device with room for more also shadows these surfaces via the
// shadow atlas (bind group 3, `helio_light_api::ForwardShadows`).
@group(1) @binding(5) var<storage, read> materials: array<GpuMaterial>;
@group(1) @binding(6) var<storage, read> material_textures: array<MaterialTextureData>;
//!declare scene_texture_table(1, 7)
// The feedback pass's (`TransparentPass::feedback`; the shading program drops these three,
// `helio_mats::without_texture_demand`): the mip each texture slot is read at this frame
// (`texture_demand.wgsl`), the frame's depth and which texel of each block this frame
// samples (`texture_feedback.wgsl`).
//!declare texture_demand(1, 7)
//!declare texture_feedback(1, 7)

struct Vertex {
    @location(0) position:       vec3<f32>,
    @location(2) tex_coords:     vec2<f32>,
    @location(3) normal:         u32,
    @location(4) tangent:        u32,
    @location(5) tex_coords1:    vec2<f32>,
    @location(6) color:          u32,  // `mesh_color`
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal:   vec3<f32>,
    @location(2) tex_coords:     vec2<f32>,
    @location(3) world_tangent: vec3<f32>,
    @location(4) @interpolate(flat) bitangent_sign: f32,
    @location(5) @interpolate(flat) material_id: u32,
    // The instance's mean scale: a material's thickness is in the mesh's units.
    @location(6) @interpolate(flat) world_scale: f32,
    @location(7) tex_coords1:    vec2<f32>,
    // The mesh's vertex colour, linear (`material_vertex_color`).
    @location(8) vertex_color:   vec4<f32>,
    // The view it is drawn in (`helio_view`): 0 the frame's own, else the
    // portal chain's.
    @location(9) @interpolate(flat) view: u32,
    // The triangle's facet (`mesh_facet`) and the point in the mesh's own space.
    @location(10) @interpolate(flat) facet: u32,
    @location(11) mesh_position: vec3<f32>,
}

fn decode_snorm8x4(packed: u32) -> vec3<f32> {
    return unpack4x8snorm(packed).xyz;
}

// `slot` is per-instance vertex data, which every backend offsets by the
// indirect draw's `first_instance` (`helio_mesh_api::draw_slots`), and so is
// `chain`, the portal chain the instance is drawn through (all bits set: none).
@vertex
fn vs_main(
    vertex: Vertex, @location(15) slot: u32, @location(14) pool_vertex: u32, @location(13) chain: u32,
) -> VertexOutput {
    helio_view = chain + 1u;
    let inst      = instance_data[slot];
    // A skinned instance's vertex from the skin cache; a rigid one's as it is.
    let skinned = mesh_skinned_vertex(
        inst, pool_vertex, vertex.position, decode_snorm8x4(vertex.normal), decode_snorm8x4(vertex.tangent));
    let local_position = skinned.position;
    let local_normal = skinned.normal;
    let local_tangent = skinned.tangent;
    // As the G-buffer's meshes: the row, then its coordinate space, whose
    // rotation turns the normals and tangents too.
    let space = coordinate_spaces[instance_coordinate_space(inst.flags)];
    let space_rot = mat3x3<f32>(space[0].xyz, space[1].xyz, space[2].xyz);
    let world_pos = space * (inst.transform * vec4<f32>(local_position, 1.0));
    let normal_mat = space_rot * mat3x3<f32>(
        inst.normal_mat_0.xyz,
        inst.normal_mat_1.xyz,
        inst.normal_mat_2.xyz,
    );
    var out: VertexOutput;
    out.clip_position  = cameras[helio_view].proj * (cameras[helio_view].view * world_pos);
    out.world_position = world_pos.xyz;
    out.world_normal   = normalize(normal_mat * local_normal);
    out.world_tangent  = space_rot * (inst.transform * vec4<f32>(local_tangent, 0.0)).xyz;
    out.tex_coords     = vertex.tex_coords;
    out.tex_coords1    = vertex.tex_coords1;
    out.bitangent_sign = instance_bitangent_sign(inst, vertex.tangent);
    out.material_id    = inst.material_id;
    out.vertex_color   = mesh_color(vertex.color);
    out.facet          = mesh_facet(vertex.normal);
    out.mesh_position  = local_position;
    out.world_scale    = (length(inst.transform[0].xyz) + length(inst.transform[1].xyz)
        + length(inst.transform[2].xyz)) / 3.0 * length(space[0].xyz);
    out.view           = helio_view;
    return out;
}

// The indirect light round a point, on a surface facing one way
// (`transparent_surroundings`, composed after this program:
// `surroundings_probes.wgsl`, or `surroundings_sky.wgsl`).
struct Surroundings {
    // Irradiance / pi, in `surface_ambient`'s units.
    light:  vec3<f32>,
    // The share of the open sky's light that arrives, by colour: what a
    // reflection of the sky keeps here.
    share:  vec3<f32>,
    // What arrives beyond the open sky's light (a sunlit wall's).
    excess: vec3<f32>,
}

// Nothing between the point and the sky, whose light is `open`.
fn transparent_open_sky(open: vec3<f32>) -> Surroundings {
    return Surroundings(open, vec3<f32>(1.0), vec3<f32>(0.0));
}

// HELIO_TRANSPARENT_REACTIVITY: location 3 carries alpha coverage for TAA.
struct TransparentOutput {
    @location(0) accumulation: vec4<f32>,
    @location(1) transmittance: vec4<f32>,
    @location(2) refraction: vec4<f32>,
    @location(3) reactivity: vec4<f32>,
}

// The weight of a layer at view distance `z` metres in the weighted average:
// nearer layers count more (McGuire and Bavoil 2013's distance weight, on the
// view distance, not on reversed depth), bounded so a half float keeps
// `radiance * weight`.
fn transparent_weight(z: f32) -> f32 {
    let s = z / 12.0;
    return clamp(1.0 / (1.0e-2 + s * s * s), 1.0e-2, 30.0);
}

// Where the scene behind a refracting surface shows, as a screen position, or
// where the scene leaves the screen into the sky.
struct Behind {
    // The opaque scene's screen position the refracted ray meets (0..1).
    uv:      vec2<f32>,
    // Its distance from the surface along the ray (metres), for the blur.
    reach:   f32,
    // Its view distance (metres), for the blur's size on screen.
    depth:   f32,
    // 1: the ray leaves into the sky beyond the screen: shade it with the sky
    // along `dir` here instead.
    sky:     f32,
    dir:     vec3<f32>,
}

fn transparent_depth_at(uv: vec2<f32>) -> f32 {
    let dims = vec2<f32>(textureDimensions(scene_depth));
    let texel = clamp(vec2<i32>(uv * dims), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
    return textureLoad(scene_depth, texel, 0);
}

// The screen position of world point `p` (`w` 0: a direction at infinity),
// and whether it is in front of the eye.
fn transparent_project(p: vec4<f32>) -> vec3<f32> {
    let clip = cameras[helio_view].view_proj * p;
    if clip.w <= 1.0e-6 { return vec3<f32>(0.0, 0.0, 0.0); }
    return vec3<f32>(helio_ndc_to_uv(clip.xy / clip.w), 1.0);
}

// World point `p` on the screen: its position (xy), depth (z) and whether it
// is in front of the eye and on the screen (w).
fn transparent_project_depth(p: vec3<f32>) -> vec4<f32> {
    let clip = cameras[helio_view].view_proj * vec4<f32>(p, 1.0);
    if clip.w <= 1.0e-6 { return vec4<f32>(0.0); }
    let uv = helio_ndc_to_uv(clip.xy / clip.w);
    let on = all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0));
    return vec4<f32>(uv, clip.z / clip.w, select(0.0, 1.0, on));
}

// How far the ray's point `q` (`transparent_project_depth`) has passed behind
// the opaque scene, as depth (x, positive behind) and whether the scene there
// says so (y): not where it is sky, or an occluder in front of the glass
// surface (`surface_depth`).
fn transparent_ray_gap(q: vec4<f32>, surface_depth: f32) -> vec2<f32> {
    let seen = transparent_depth_at(q.xy);
    let valid = !helio_is_sky(seen) && !helio_depth_is_nearer(seen, surface_depth);
    return vec2<f32>(seen - q.z, select(0.0, 1.0, valid));
}

fn transparent_ray_behind(gap: vec2<f32>) -> bool {
    return gap.y > 0.5 && gap.x > 0.0;
}

// Steps a refracted ray takes through the depth buffer, and halvings of the
// step it crosses the scene in.
const TRANSPARENT_RAY_STEPS: i32 = 12;
const TRANSPARENT_RAY_HALVINGS: i32 = 4;

// The ray leaving a refracting surface at `exit` along `dir`, seen in the
// opaque scene: it is marched through the depth buffer out to twice the
// distance to the scene behind the surface's own pixel (its depth sample), in
// even steps, the step where it passes behind the scene is halved down, and
// what is left of it is interpolated between its two ends' depth gaps to
// where the ray meets the scene (the halvings alone leave a stair of 1/192 of
// the march). (Taking that distance alone lands on the wrong surface
// where the ray crosses from one to another, the ground in front of a wall:
// a stair-step.) A ray that meets nothing in its march keeps that distance. A
// ray that leaves the screen or lands on something in front of the surface
// takes the screen's edge, or the sky where the edge is sky.
fn transparent_behind(uv: vec2<f32>, surface_depth: f32, exit: vec3<f32>, dir: vec3<f32>) -> Behind {
    var out: Behind;
    out.dir = dir;
    out.sky = 0.0;
    let eye = cameras[helio_view].position_near.xyz;
    let behind_depth = transparent_depth_at(uv);
    var goal: vec4<f32>;
    if helio_is_sky(behind_depth) {
        // Nothing behind: the ray goes to the sky; its screen position is its
        // direction's.
        goal = vec4<f32>(dir, 0.0);
        out.reach = 1.0e6;
    } else {
        let behind = helio_world_from_depth(cameras[helio_view].view_proj_inv, uv, behind_depth);
        let surface = helio_world_from_depth(cameras[helio_view].view_proj_inv, uv, surface_depth);
        out.reach = max(length(behind - surface), 0.0);
        let far = clamp(out.reach * 2.0, 0.05, 1000.0);
        var near_t = 0.0;
        var cross_t = -1.0;
        var near_gap = vec2<f32>(0.0);
        var cross_gap = vec2<f32>(0.0);
        for (var i = 1; i <= TRANSPARENT_RAY_STEPS; i++) {
            let t = far * f32(i) / f32(TRANSPARENT_RAY_STEPS);
            let q = transparent_project_depth(exit + dir * t);
            if q.w < 0.5 { break; }
            let gap = transparent_ray_gap(q, surface_depth);
            if transparent_ray_behind(gap) { cross_t = t; cross_gap = gap; break; }
            near_t = t;
            near_gap = gap;
        }
        if cross_t > 0.0 {
            for (var h = 0; h < TRANSPARENT_RAY_HALVINGS; h++) {
                let mid = 0.5 * (near_t + cross_t);
                let gap = transparent_ray_gap(transparent_project_depth(exit + dir * mid), surface_depth);
                if transparent_ray_behind(gap) {
                    cross_t = mid;
                    cross_gap = gap;
                } else {
                    near_t = mid;
                    near_gap = gap;
                }
            }
            out.reach = cross_t;
            // Where the gap between the two ends crosses zero, where the near
            // end has one (no extra sample).
            if near_gap.y > 0.5 {
                let share = clamp(-near_gap.x / max(cross_gap.x - near_gap.x, 1.0e-12), 0.0, 1.0);
                out.reach = near_t + (cross_t - near_t) * share;
            }
        }
        goal = vec4<f32>(exit + dir * out.reach, 1.0);
    }
    let projected = transparent_project(goal);
    var hit = projected.xy;
    let on_screen = projected.z > 0.5 && all(hit >= vec2<f32>(0.0)) && all(hit <= vec2<f32>(1.0));
    if !on_screen {
        if projected.z < 0.5 {
            hit = uv;
        }
        hit = clamp(hit, vec2<f32>(0.0), vec2<f32>(1.0));
        out.sky = select(0.0, 1.0, helio_is_sky(transparent_depth_at(hit)));
    } else if helio_depth_is_nearer(transparent_depth_at(hit), surface_depth) {
        // Something in front of the surface is there: show what is straight
        // behind instead of the occluder.
        hit = uv;
    }
    out.uv = hit;
    let seen = transparent_depth_at(hit);
    out.depth = select(helio_view_depth(cameras[helio_view].proj, seen), 1.0e6, helio_is_sky(seen));
    return out;
}

// The ray that crosses thin glass, straight on along the view: what is behind
// is what the surface's own pixel shows, at its depth sample, so there is
// nothing to march for.
fn transparent_straight_behind(uv: vec2<f32>, surface_depth: f32, dir: vec3<f32>) -> Behind {
    let seen = transparent_depth_at(uv);
    if helio_is_sky(seen) { return Behind(uv, 1.0e6, 1.0e6, 0.0, dir); }
    let behind = helio_world_from_depth(cameras[helio_view].view_proj_inv, uv, seen);
    let surface = helio_world_from_depth(cameras[helio_view].view_proj_inv, uv, surface_depth);
    return Behind(uv, length(behind - surface), helio_view_depth(cameras[helio_view].proj, seen), 0.0, dir);
}

// How far light crosses a glass body entering at this front face (x: the
// distance to the nearest back face behind it, metres) and which back-face
// layer that face is in (y: 0 the first, 1 the second). x is -1 where no back
// face is drawn at its pixel; -2 where this face lies behind both back-face
// layers (a hollow body's far wall seen through its near wall: a wall, not a
// body); -3 where it lies behind the first and the second layer is not drawn
// (`concave_glass` off), whose own extent the one layer cannot say.
fn transparent_glass_path(uv: vec2<f32>, front_depth: f32) -> vec2<f32> {
    let dims = vec2<f32>(textureDimensions(glass_back));
    let texel = clamp(vec2<i32>(uv * dims), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
    let back_depth = transparent_back_depth(0, texel);
    if helio_is_sky(back_depth) {
        return vec2<f32>(-1.0, 0.0);
    }
    if !helio_depth_is_nearer(front_depth, back_depth) {
        // Behind the first back face: the second one, where there is one
        // behind this face (a concave body re-entered, a liquid in a glass,
        // a hollow body's far wall).
        if textureNumLayers(glass_back) <= 1u {
            return vec2<f32>(-3.0, 0.0);
        }
        let second = transparent_back_depth(1, texel);
        if helio_is_sky(second) || !helio_depth_is_nearer(front_depth, second) {
            return vec2<f32>(-2.0, 0.0);
        }
        let front = helio_world_from_depth(cameras[helio_view].view_proj_inv, uv, front_depth);
        return vec2<f32>(length(helio_world_from_depth(cameras[helio_view].view_proj_inv, uv, second) - front), 1.0);
    }
    let front = helio_world_from_depth(cameras[helio_view].view_proj_inv, uv, front_depth);
    let back = helio_world_from_depth(cameras[helio_view].view_proj_inv, uv, back_depth);
    return vec2<f32>(length(back - front), 0.0);
}

// The depth of a back-face layer (0 the first, 1 the second) at `texel`.
fn transparent_back_depth(layer: i32, texel: vec2<i32>) -> f32 {
    return textureLoad(glass_back, texel, layer, 0);
}

// The normal of the back face where light that entered at `uv` leaves the body
// (back-face layer `layer`): the mesh's own, interpolated, so the exit is as
// smooth as the entry (a normal of the faceted geometry bends each facet's
// refraction differently: saw teeth and streaks across a round bottle). Kept
// on the side the ray `inside` leaves by; a mesh whose normals point inward
// is turned round.
fn transparent_back_normal(uv: vec2<f32>, layer: i32, inside: vec3<f32>) -> vec3<f32> {
    let dims = vec2<f32>(textureDimensions(glass_back));
    let texel = clamp(vec2<i32>(uv * dims), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
    let stored = textureLoad(glass_normals, texel, layer, 0).r;
    var n = indirect_occlusion_oct_decode(unpack2x16unorm(stored));
    if dot(n, inside) < -0.5 { n = -n; }
    return normalize(n + inside * max(0.0, 1.0e-3 - dot(n, inside)));
}

// A back-face texel: the interpolated normal, octahedral in 16 bits a
// component (under 0.01 degrees of error; 8 bits, about 1 degree, would step a
// round bottle's refraction in bands).
fn transparent_back_texel(input: VertexOutput) -> u32 {
    let e = indirect_occlusion_oct_encode(normalize(input.world_normal));
    return pack2x16unorm(e);
}

// Whether the view the fragment is drawn in shows it (`portal_shows`), which
// is the view its stage reads from here on.
fn transparent_shows(input: VertexOutput) -> bool {
    helio_view = input.view;
    return portal_view_shows(input.view, input.world_position, vec2<i32>(input.clip_position.xy), input.clip_position.z);
}

// The back-face pass's vertex stage draws with `vs_main`. The second
// back-face pass keeps only back faces behind the first (`glass_back`), so its
// nearest is the second.
@fragment
fn fs_glass_back(input: VertexOutput) -> @location(0) u32 {
    if !transparent_shows(input) { discard; }
    return transparent_back_texel(input);
}

@fragment
fn fs_glass_back_second(input: VertexOutput) -> @location(0) u32 {
    if !transparent_shows(input) { discard; }
    let dims = vec2<f32>(textureDimensions(glass_back));
    let texel = clamp(vec2<i32>(input.clip_position.xy), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
    if !helio_depth_is_nearer(transparent_back_depth(0, texel), input.clip_position.z) { discard; }
    return transparent_back_texel(input);
}

@fragment
fn fs_main(input: VertexOutput) -> TransparentOutput {
    if !transparent_shows(input) { discard; }
    scene_texture_footprint = exp2(bitcast<f32>(cameras[helio_view].view_info.x));
    let material = material_at(input.material_id);
    let material_tex = material_texture_data(material, input.material_id);
    let eye = cameras[helio_view].position_near.xyz;
    let V = normalize(eye - input.world_position);
    // The side seen (before the material is evaluated, so a dropped face
    // costs nothing): a surface seen from behind is lit and refracts as its
    // back. A glass body with a volume is its front faces (their thickness
    // stands for the body behind them), so its back faces are not layers.
    let facing = select(-1.0, 1.0, dot(input.world_normal, V) >= 0.0);
    let volume = material_glass(material).thickness > 0.0
        && (material.flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0u;
    if facing < 0.0 && volume { discard; }
    material_vertex_color = input.vertex_color;
    let material_input = MaterialInput(
        input.clip_position, input.world_position, input.world_normal,
        input.world_tangent, input.bitangent_sign, input.tex_coords, input.tex_coords1,
        eye, globals.frame,
    );
    // The material's own surface, its graph run (colour, opacity, normal,
    // roughness, emission per pixel).
    specular_aa_facet_turn = mesh_facet_turn(input.facet, mesh_pixel_size(dpdx(input.mesh_position), dpdy(input.mesh_position)));
    let s = radiant_eval_surface(material, material_tex, material_input);

    var alpha = clamp(s.alpha, 0.0, 1.0);
    // A cut-out (masked) surface is there or not: what the mask keeps is
    // whole, the rest is cut.
    if (material.flags & MATERIAL_FLAG_ALPHA_TEST) != 0u || material_tex.params.z > 0.0 {
        let cutoff = select(MATERIAL_DEFAULT_ALPHA_CUTOFF, material_tex.params.z, material_tex.params.z > 0.0);
        if alpha < cutoff { discard; }
        alpha = 1.0;
    }
    if alpha <= 0.001 { discard; }

    let Ng = normalize(input.world_normal) * facing;
    var N = normalize(s.normal) * facing;
    // A normal map may turn the shading normal away from the eye.
    N = normalize(N + Ng * max(0.0, 1.0e-3 - dot(N, V)));
    let NoV = clamp(dot(N, V), 1.0e-4, 1.0);

    let glass = material_glass(material);
    let metallic = clamp(s.metallic, 0.0, 1.0);
    // What passes by refraction (none through metal).
    let transmits = glass.weight * clamp(material_graph_transmission, 0.0, 1.0) * (1.0 - metallic);
    // Glass reflects by its index; a plain surface by its material's F0.
    let f0_ior = pow((glass.ior - 1.0) / (glass.ior + 1.0), 2.0);
    let f0 = select(s.specular_f0, mix(vec3<f32>(f0_ior), s.albedo.rgb, metallic), transmits > 0.0);
    let roughness = clamp(s.roughness, 0.045, 1.0);

    // ── What the surface reflects and emits ─────────────────────────────────
    let Lo = light_forward(
        input.clip_position.xy, input.world_position,
        N, V, f0, s.albedo.rgb, roughness, metallic,
    );
    let from_camera = input.world_position - eye;
    let surroundings = transparent_surroundings(from_camera, N,
        globals.ambient_color.rgb * globals.ambient_intensity,
        input.clip_position.xy / vec2<f32>(textureDimensions(scene_depth)), transmits > 0.0);
    let ambient = surroundings.light * s.ao;
    // The specular lobe's reflectance (energy kept by multiple scattering)
    // and the environment about the mirror direction: the sky through the
    // lobe, or the ambient hemisphere without a sky, as much of it as reaches
    // this place.
    let lobe = bsdf_specular_reflectance(NoV, roughness * roughness, f0);
    let R = reflect(-V, N);
    var environment = surroundings.excess;
    if any(surroundings.share > vec3<f32>(0.0)) {
        environment += surroundings.share * surface_sky(from_camera, R, specular_lobe_bands(roughness),
            globals.ambient_color.rgb * globals.ambient_intensity, true);
    }
    // The body: diffuse reflection of what does not pass through.
    let body = (1.0 - transmits) * (Lo.diffuse + s.albedo.rgb * (1.0 - metallic) * ambient);
    var radiance = body + Lo.specular + lobe * environment * s.ao + s.emissive;

    // ── What the surface lets through ───────────────────────────────────────
    // The share of the light behind that is not reflected, tinted by the
    // colour (the base colour tints glass, glTF's transmission) and by the
    // volume crossed (Beer-Lambert).
    var through = vec3<f32>(0.0);
    var refraction = vec4<f32>(0.0);
    if transmits > 0.0 {
        let thickness = glass.thickness * input.world_scale;
        let surface_uv = input.clip_position.xy / vec2<f32>(textureDimensions(scene_depth));
        // Into the volume, and out again through the body's back face: its
        // normal from the back-face layer where that face is drawn (a thin
        // wall's two faces then cancel: a parallel slab; a solid body bends
        // as a lens), else where a convex body of this thickness would let it
        // out (a sphere's chord: the exit normal the entry normal mirrored
        // about the ray).
        var dir = -V;
        var straight = true;
        var exit = input.world_position;
        var path = 0.0;
        if thickness > 0.0 {
            let inside = refract(-V, N, 1.0 / glass.ior);
            // The body's own extent behind this face where its back faces
            // say it; a face behind the nearest back face is taken as thin
            // (a hollow body's far wall: its absorption is missed rather than
            // the body's full thickness counted); with no back face at all
            // (a two-sided surface), a convex body of the material's
            // thickness.
            let measured = transparent_glass_path(surface_uv, input.clip_position.z);
            let unmeasured = select(thickness * max(dot(-N, inside), 0.0), 0.0, measured.x < -1.5);
            path = select(unmeasured, measured.x, measured.x >= 0.0);
            exit = input.world_position + inside * path;
            var n_exit = normalize(N - 2.0 * dot(N, inside) * inside);
            if measured.x >= 0.0 {
                n_exit = transparent_back_normal(surface_uv, i32(measured.y), inside);
            }
            let out_dir = refract(inside, -n_exit, glass.ior);
            dir = select(reflect(inside, -n_exit), out_dir, dot(out_dir, out_dir) > 0.5);
            // Behind both back-face layers: a hollow body's far wall, a wall
            // (straight through), not a body.
            straight = measured.x < -1.5 && measured.x > -2.5;
            if straight { dir = -V; }
        }
        // The colour tints the light that crosses the body once. A body with a
        // volume is its front faces: the whole colour there. Thin glass is
        // drawn on every face it has (a closed thin body twice, a pane once
        // from either side): each crossing takes the colour's square root, so
        // two give the colour and a pane its root (as Cycles' glass does).
        let crossing = select(sqrt(max(s.albedo.rgb, vec3<f32>(0.0))), s.albedo.rgb, volume);
        let tint = crossing * exp(-glass.absorption * path);
        through = transmits * (vec3<f32>(1.0) - lobe) * clamp(tint, vec3<f32>(0.0), vec3<f32>(1.0));

        if globals.refraction != 0u {
            var behind: Behind;
            if straight {
                behind = transparent_straight_behind(surface_uv, input.clip_position.z, dir);
            } else {
                behind = transparent_behind(surface_uv, input.clip_position.z, exit, dir);
            }
            // A rough surface blurs what it lets through: its lobe's width
            // (about alpha times the index's bending, twice for a wall's two
            // faces) over the distance to what is behind, in pixels where
            // that is seen.
            let a = roughness * roughness;
            let spread = a * 2.0 * (1.0 - 1.0 / glass.ior);
            let pixel_angle = 2.0 / (cameras[helio_view].proj[1][1] * globals.screen_height);
            let pixels = spread * behind.reach / max(behind.depth * pixel_angle, 1.0e-6);
            let level = clamp(log2(max(pixels, 1.0)), 0.0, globals.blur_levels);
            if behind.sky > 0.5 && sky_frame.planet.w > 0.5 {
                // Through the glass to the sky beyond the screen: resolved here.
                radiance += through * sky_radiance_eval(from_camera * 0.001, behind.dir);
                through = vec3<f32>(0.0);
            } else {
                refraction = vec4<f32>(behind.uv - surface_uv, level, 1.0);
            }
        }
    }

    // What the scene behind keeps: what is not covered, and what the covered
    // part lets through.
    let transmittance = vec3<f32>(1.0 - alpha) + alpha * through;
    // The layer's radiance, premultiplied by its coverage. Seen through a
    // medium it is dimmed by it, and it adds the light the medium scatters in
    // front of it in the share the scene behind (which already holds that
    // light) no longer shows.
    var layer_radiance = radiance * alpha;
    let in_scatter_share = vec3<f32>(1.0) - transmittance;
    // HELIO_VIEW_SURFACE_EFFECT
    // The layer's share in the average: how much of what is behind it hides.
    let coverage = max(1.0 - (transmittance.r + transmittance.g + transmittance.b) / 3.0, 1.0 / 64.0);
    let w = transparent_weight(length(from_camera));
    let k = w * alpha * transmits * refraction.w;
    // The layers' bends add up (light crosses each in turn: a liquid's lens
    // behind a bottle's thin walls is the liquid's), each in the share of the
    // pixel it covers; the blur level is their average.
    let bend = alpha * select(0.0, 1.0, transmits > 0.0) * refraction.w;
    return TransparentOutput(
        vec4<f32>(layer_radiance * w, coverage * w),
        vec4<f32>(vec3<f32>(1.0) - transmittance, coverage),
        vec4<f32>(refraction.xy * bend, refraction.z * k, k),
        vec4<f32>(coverage),
    );
}

// The feedback pass's fragment (`TransparentPass::feedback`): where a
// transparent surface is in front of the frame's opaque depth it evaluates the
// material's reads, which note the textures they read (`texture_demand.wgsl`).
// It lights and writes nothing. The guard goes first, in uniform control flow.
@fragment
fn fs_feedback(input: VertexOutput) {
    texture_feedback_begin(input.clip_position);
    // What its view hides is evaluated and notes nothing (no discard before a
    // derivative). The mask is the frame's, at the texel the pixel stands for.
    helio_view = input.view;
    scene_texture_footprint = exp2(bitcast<f32>(cameras[helio_view].view_info.x));
    if !portal_view_shows(input.view, input.world_position, texture_feedback_texel(input.clip_position), input.clip_position.z) {
        texture_demand_live = false;
    }
    let material = material_at(input.material_id);
    let material_tex = material_texture_data(material, input.material_id);
    material_vertex_color = input.vertex_color;
    let material_input = MaterialInput(
        input.clip_position, input.world_position, input.world_normal,
        input.world_tangent, input.bitangent_sign, input.tex_coords, input.tex_coords1,
        cameras[helio_view].position_near.xyz, globals.frame,
    );
    // The surface's own reads (its graph's), the same the shading entry makes.
    specular_aa_facet_turn = mesh_facet_turn(input.facet, mesh_pixel_size(dpdx(input.mesh_position), dpdy(input.mesh_position)));
    let surface = radiant_eval_surface(material, material_tex, material_input);
    if surface.alpha <= 0.001 { discard; }
}
