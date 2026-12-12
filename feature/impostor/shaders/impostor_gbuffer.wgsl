//!use gbuffer_output
//!use frame_motion
//!use helio_prelude
//!use frame_surface
//!use mesh_draw_rows
//!use mesh_representation
//!use mesh_impostor_mean

// A mesh impostor in the G-buffer: the box of the baked mesh, and in each of
// its fragments one march of the pixel's ray against the atlas
// (`impostor_march.wgsl`, appended with `impostor_proxy.wgsl`). A hit writes the surface, its own depth
// and its motion; a miss writes nothing. The view, the coverage threshold and
// the normal are drawn anew each frame: the temporal resolve integrates them.

struct Globals {
    screen: vec2<f32>,
    frame: u32,
    // `ImpostorSettings::drawn_leaf_normals`.
    drawn_normals: u32,
    // `ImpostorSwitch`: the switch in pixels and the dissolve band past it.
    switch_pixels: f32,
    dissolve_band: f32,
    _pad: vec2<u32>,
}

override HELIO_VIEW_CLIP: bool = false;
// Whether `fs_main` declares its depth conservative (`conservative_draw_source`).
override IMPOSTOR_CONSERVATIVE_DEPTH: bool = false;

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> globals: Globals;
@group(0) @binding(2) var<storage, read> instances: array<GpuInstanceData>;
@group(0) @binding(3) var<storage, read> visible: array<u32>;
@group(0) @binding(4) var<storage, read> coordinate_spaces: array<mat4x4<f32>>;
@group(0) @binding(5) var<storage, read> coordinate_spaces_prev: array<mat4x4<f32>>;

struct VertexOutput {
    @builtin(position) clip: vec4<f32>,
    // The box's point, in mesh space.
    @location(0) local: vec3<f32>,
    @location(1) @interpolate(flat) instance: u32,
}

// Vertex `vertex` of the proxy box of the instance listed at `slot`.
fn impostor_vertex(vertex: u32, slot: u32) -> VertexOutput {
    let index = visible[slot];
    let inst = instances[index];
    var out: VertexOutput;
    out.local = impostor_corner(inst, vertex);
    let world = impostor_world(inst) * vec4<f32>(out.local, 1.0);
    out.clip = cameras[0].proj * (cameras[0].view * world);
    out.instance = index;
    return out;
}


@vertex
fn vs_main(@builtin(vertex_index) vertex: u32, @location(15) slot: u32) -> VertexOutput {
    return impostor_vertex(vertex, slot);
}

// Vertex `vertex` (0..6) of the far proxy of the instance listed at `slot`: a rectangle facing the
// eye, on the box's side nearest the eye, as wide as the box's silhouette seen from there (its
// support along the rectangle's two axes) and a pixel and a half more. Every point of the box is
// behind the rectangle along the eye's ray, so what a fragment of it marches, and the depth it
// declares conservative, are what the box's own fragments would have.
fn impostor_far_vertex(vertex: u32, slot: u32) -> VertexOutput {
    let index = visible[slot];
    let inst = instances[index];
    let camera = cameras[0];
    let center = 0.5 * (impostor.bounds_min + impostor.bounds_max);
    let half_size = 0.5 * (impostor.bounds_max - impostor.bounds_min) + vec3<f32>(2.0 * impostor.radius / f32(impostor.square));
    var toward = impostor_local(inst, camera.position_near.xyz, 1.0) - center;
    var reach = length(toward);
    if camera.proj[3][3] != 0.0 {
        let along = impostor_local(inst, camera.forward_far.xyz, 0.0);
        toward = -along;
        reach = length(along);
    }
    let v = normalize(toward);
    let axis = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(v.y) > 0.99);
    let r = normalize(cross(axis, v));
    let u = cross(v, r);
    let pixel = reach * 2.0 / (abs(camera.proj[1][1]) * globals.screen.y);
    let ext = vec2<f32>(dot(abs(r), half_size), dot(abs(u), half_size)) + vec2<f32>(1.5 * pixel);
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    let corner = corners[min(vertex, 5u)];
    var out: VertexOutput;
    out.local = center + v * dot(abs(v), half_size) + r * (corner.x * ext.x) + u * (corner.y * ext.y);
    let world = impostor_world(inst) * vec4<f32>(out.local, 1.0);
    out.clip = camera.proj * (camera.view * world);
    out.instance = index;
    return out;
}

@vertex
fn vs_far(@builtin(vertex_index) vertex: u32, @location(15) slot: u32) -> VertexOutput {
    return impostor_far_vertex(vertex, slot);
}

// A proxy fragment's march: the pixel's ray in mesh space and what it found.
struct ImpostorPixel {
    origin: vec3<f32>,
    direction: vec3<f32>,
    level: u32,
    hit: ImpostorHit,
}

fn impostor_pixel(in: VertexOutput) -> ImpostorPixel {
    let inst = instances[in.instance];
    let camera = cameras[0];
    let eye = impostor_local(inst, camera.position_near.xyz, 1.0);
    var origin = eye;
    var direction = normalize(in.local - eye);
    // A pixel's size at the mesh, in mesh units.
    var reach = distance(eye, impostor.center);
    if camera.proj[3][3] != 0.0 {
        let along = impostor_local(inst, camera.forward_far.xyz, 0.0);
        direction = normalize(along);
        origin = in.local - direction * (4.0 * impostor.radius);
        reach = length(along);
    }
    let footprint = reach * 2.0 / (abs(camera.proj[1][1]) * globals.screen.y);

    let seed = vec4<u32>(vec2<u32>(in.clip.xy), globals.frame, in.instance);
    var xi = impostor_random(seed);
    // The view and the coverage threshold are what a pixel's colour is most sensitive to: they
    // come from the stratified draws, the normal's spread stays random.
    let strata = impostor_stratified(vec2<u32>(in.clip.xy), globals.frame, in.instance);
    xi.x = strata.x;
    xi.y = strata.y;
    if globals.drawn_normals == 0u {
        // The cap's own axis.
        xi.z = 0.0;
    }
    // Magnified atlas: the threshold settles instead of dithering (`impostor_settled_random`).
    xi.y = impostor_settled_random(xi.y, footprint);
    xi.z = impostor_settled_spread(xi.z, footprint);
    let level = impostor_level(footprint);
    let lod = impostor_shade_lod(footprint, level);
    return ImpostorPixel(origin, direction, level, impostor_trace_lod(level, lod, origin, direction, xi));
}

// Where the pixel's hit is, in the frame's space.
fn impostor_hit_world(in: VertexOutput, pixel: ImpostorPixel) -> vec3<f32> {
    let local = pixel.origin + pixel.direction * pixel.hit.t;
    return (impostor_world(instances[in.instance]) * vec4<f32>(local, 1.0)).xyz;
}

// Each tree's tint is `impostor_tree_tint` of `mesh_impostor_mean`; `inst.mesh_id` holds the seed on an
// impostor row (the expansion writes the stored record's variant there; nothing else reads it on these rows).

// A hit as the G-buffer holds it; discards what the view's plane clips.
fn impostor_shade(in: VertexOutput, pixel: ImpostorPixel) -> GBufferDepthOutput {
    let inst = instances[in.instance];
    let camera = cameras[0];
    let hit = pixel.hit;
    let local = pixel.origin + pixel.direction * hit.t;
    let world = vec4<f32>(impostor_hit_world(in, pixel), 1.0);
    if HELIO_VIEW_CLIP && helio_view_clipped(camera.view_info.y, camera.clip_plane, world.xyz) {
        discard;
    }
    let clip = camera.proj * (camera.view * world);
    // With the depth declared conservative (`conservative_draw_source`),
    // never nearer than the box face rasterised here (rounding at a face).
    let marched = clip.z / clip.w;
    let depth = select(marched, in.clip.z, IMPOSTOR_CONSERVATIVE_DEPTH && helio_depth_is_nearer(marched, in.clip.z));
    let space_id = instance_coordinate_space(inst.flags);
    let space = coordinate_spaces[space_id];
    let rotation = mat3x3<f32>(space[0].xyz, space[1].xyz, space[2].xyz);
    let normal_mat = mat3x3<f32>(inst.normal_mat_0.xyz, inst.normal_mat_1.xyz, inst.normal_mat_2.xyz);
    let normal = normalize(rotation * (normal_mat * hit.normal));

    let albedo = impostor_tree_tint(select(0u, inst.mesh_id, (inst.flags & INSTANCE_FLAG_TINT_SEED) != 0u), hit.albedo);
    var surface = surface_data(albedo, normal, clamp(hit.roughness, 0.045, 1.0), hit.metallic, vec3<f32>(0.0));
    surface.ao = hit.occlusion;
    surface = surface_with_transmission(surface, albedo * (hit.transmission * IMPOSTOR_TRANSMISSION_SCALE));
    // A texel stands for a crown of leaves facing every way: its light through
    // is a broad lobe (the lighting turns that off with `leaf_transmission_lobe`).
    surface = surface_as_crown(surface);
    // Not drawn across the texel's spread, the normal is the mean one: the lighting takes the sun on it
    // shortened to the mean's length (the reference's mean normal; drawn, the spread is in the draws).
    if globals.drawn_normals == 0u {
        surface = surface_with_crown_spread(surface, hit.spread);
    }

    let space_prev = coordinate_spaces_prev[space_id];
    let prev = camera.prev_view_proj * (space_prev * (inst.prev_model * vec4<f32>(local, 1.0)));
    let moved = any(inst.prev_model[0] != inst.transform[0]) || any(inst.prev_model[1] != inst.transform[1])
        || any(inst.prev_model[2] != inst.transform[2]) || any(inst.prev_model[3] != inst.transform[3])
        || any(space_prev[0] != space[0]) || any(space_prev[1] != space[1])
        || any(space_prev[2] != space[2]) || any(space_prev[3] != space[3]);
    let motion = gbuffer_motion(camera.proj, camera.view, in.clip.xy, depth, world.xyz, prev, globals.screen, select(0u, 1u, moved));
    return gbuffer_depth_output(surface, GBUFFER_TAG_PLAIN, motion, depth);
}


// Whether the geometry owns this fragment's pixel in the switch's dissolve
// band (`mesh_dissolve_level`; the geometry, virtual geometry and classic,
// keeps the complementary pixels).
fn impostor_dissolved(in: VertexOutput) -> bool {
    if globals.dissolve_band <= 0.0 {
        return false;
    }
    let inst = instances[in.instance];
    let center = (coordinate_spaces[instance_coordinate_space(inst.flags)] * vec4<f32>(inst.bounds.xyz, 1.0)).xyz;
    let ratio = mesh_impostor_switch_ratio(cameras[0], inst.bounds.w, distance(center, cameras[0].position_near.xyz),
        globals.screen.y, globals.switch_pixels);
    let level = mesh_dissolve_level(ratio, globals.dissolve_band);
    return !mesh_dissolve_keeps_impostor(vec2<u32>(in.clip.xy), mesh_dissolve_key(inst.bounds.xyz), level);
}

@fragment
fn fs_main(in: VertexOutput) -> GBufferDepthOutput {
    if impostor_dissolved(in) {
        discard;
    }
    let pixel = impostor_pixel(in);
    if !pixel.hit.hit {
        discard;
    }
    return impostor_shade(in, pixel);
}
