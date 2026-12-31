//!use frame_motion
//!use helio_prelude
//!use frame_surface
//!use mesh_draw_rows
//!use mesh_representation
//!use mesh_impostor_mean

// A mesh impostor as its drawers share it, whichever phase they draw in: the
// box of the baked mesh (or a tighter proxy), and in each of its fragments one
// march of the pixel's ray against the atlas (`impostor_march.wgsl`, appended
// with `impostor_ray.wgsl` and `impostor_proxy.wgsl`). The drawer's own file
// after this one has the fragment entry: `impostor_gbuffer.wgsl` or
// `impostor_forward.wgsl`. A hit has the surface, its own depth and its motion;
// a miss draws nothing. The view, the coverage threshold and the normal are
// drawn anew each frame: the temporal resolve integrates them.

override HELIO_VIEW_CLIP: bool = false;
// Whether `fs_main` declares its depth conservative (`conservative_draw_source`).
override IMPOSTOR_CONSERVATIVE_DEPTH: bool = false;
// Whether `vs_far` draws the box's silhouette hexagon (four triangles, twelve
// vertices) in place of the rectangle that covers it
// (`impostors.far_proxy`).
override IMPOSTOR_FAR_HEXAGON: bool = false;

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> globals: Globals;
@group(0) @binding(2) var<storage, read> instances: array<GpuInstanceData>;
@group(0) @binding(3) var<storage, read> visible: array<u32>;
@group(0) @binding(4) var<storage, read> coordinate_spaces: array<mat4x4<f32>>;
@group(0) @binding(5) var<storage, read> coordinate_spaces_prev: array<mat4x4<f32>>;

// The proxy only says which pixels march: the ray is the pixel's own
// (`impostor_ray`).
struct VertexOutput {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) instance: u32,
}

// Vertex `vertex` of the proxy box of the instance listed at `slot`.
fn impostor_vertex(vertex: u32, slot: u32) -> VertexOutput {
    let index = visible[slot];
    let inst = instances[index];
    var out: VertexOutput;
    let world = impostor_world(inst) * vec4<f32>(impostor_corner(inst, vertex), 1.0);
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
// behind the rectangle along the eye's ray, so the depth a fragment of it declares conservative
// holds as the box's own would.
fn impostor_far_vertex(vertex: u32, slot: u32) -> VertexOutput {
    if IMPOSTOR_FAR_HEXAGON {
        return impostor_far_hexagon(vertex, slot);
    }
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
    let local = center + v * dot(abs(v), half_size) + r * (corner.x * ext.x) + u * (corner.y * ext.y);
    let world = impostor_world(inst) * vec4<f32>(local, 1.0);
    out.clip = camera.proj * (camera.view * world);
    out.instance = index;
    return out;
}

// Corner `k` (0..6) of the silhouette of a box seen from the side `side` of it
// (-1, 0 or 1 an axis: below, within or past its range), each component -1 or 1
// for the box's low or high face, in order around the outline.
fn impostor_silhouette(side: vec3<i32>, k: u32) -> vec3<f32> {
    let zeros = u32(side.x == 0) + u32(side.y == 0) + u32(side.z == 0);
    var s = vec3<f32>(side);
    if zeros == 0u {
        var turns = array<vec3<f32>, 6>(
            vec3<f32>(-1.0, 1.0, 1.0), vec3<f32>(-1.0, -1.0, 1.0), vec3<f32>(1.0, -1.0, 1.0),
            vec3<f32>(1.0, -1.0, -1.0), vec3<f32>(1.0, 1.0, -1.0), vec3<f32>(-1.0, 1.0, -1.0),
        );
        return s * turns[k];
    }
    // The axis the eye is within (one zero), or the one it is outside of (two).
    var odd = 0u;
    if zeros == 1u {
        odd = select(select(2u, 1u, side.y == 0), 0u, side.x == 0);
    } else {
        odd = select(select(2u, 1u, side.y != 0), 0u, side.x != 0);
    }
    let i = (odd + 1u) % 3u;
    let j = (odd + 2u) % 3u;
    var corner = vec3<f32>(0.0);
    if zeros == 1u {
        // Two faces, on the axes `i` and `j`.
        var across = array<vec3<f32>, 6>(
            vec3<f32>(1.0, -1.0, 1.0), vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(-1.0, 1.0, 1.0),
            vec3<f32>(-1.0, 1.0, -1.0), vec3<f32>(1.0, 1.0, -1.0), vec3<f32>(1.0, -1.0, -1.0),
        );
        corner[i] = s[i] * across[k].x;
        corner[j] = s[j] * across[k].y;
        corner[odd] = across[k].z;
        return corner;
    }
    // One face, on the axis `odd`.
    var face = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    corner[odd] = select(s[odd], 1.0, side[odd] == 0);
    corner[i] = face[k].x;
    corner[j] = face[k].y;
    return corner;
}

// The far proxy as the box's silhouette: it launches the fragments the box
// does, and declares the box's nearest depth.
fn impostor_far_hexagon(vertex: u32, slot: u32) -> VertexOutput {
    let index = visible[slot];
    let inst = instances[index];
    let camera = cameras[0];
    let pad = vec3<f32>(2.0 * impostor.radius / f32(impostor.square));
    let low = impostor.bounds_min - pad;
    let high = impostor.bounds_max + pad;
    var side = vec3<i32>(0);
    if camera.proj[3][3] != 0.0 {
        side = vec3<i32>(sign(-impostor_local(inst, camera.forward_far.xyz, 0.0)));
    } else {
        let eye = impostor_local(inst, camera.position_near.xyz, 1.0);
        side = select(vec3<i32>(0), vec3<i32>(1), eye > high) + select(vec3<i32>(0), vec3<i32>(-1), eye < low);
    }
    var ring = array<u32, 12>(0u, 1u, 2u, 0u, 2u, 3u, 0u, 3u, 4u, 0u, 4u, 5u);
    let corner = impostor_silhouette(side, ring[min(vertex, 11u)]);
    let world = impostor_world(inst);
    var nearest = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let at = vec3<f32>(f32(k & 1u), f32((k >> 1u) & 1u), f32((k >> 2u) & 1u));
        let clip = camera.proj * (camera.view * (world * vec4<f32>(mix(low, high, at), 1.0)));
        let depth = clip.z / clip.w;
        if k == 0u || helio_depth_is_nearer(depth, nearest) {
            nearest = depth;
        }
    }
    var out: VertexOutput;
    let local = mix(low, high, vec3<f32>(corner > vec3<f32>(0.0)));
    let clip = camera.proj * (camera.view * (world * vec4<f32>(local, 1.0)));
    out.clip = vec4<f32>(clip.xy, nearest * clip.w, clip.w);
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
    let ray = impostor_ray(instances[in.instance], vec2<u32>(in.clip.xy), in.instance);
    return ImpostorPixel(ray.origin, ray.direction, ray.level, impostor_trace_ray(ray));
}

// Where the pixel's hit is, in the frame's space.
fn impostor_hit_world(in: VertexOutput, pixel: ImpostorPixel) -> vec3<f32> {
    let local = pixel.origin + pixel.direction * pixel.hit.t;
    return (impostor_world(instances[in.instance]) * vec4<f32>(local, 1.0)).xyz;
}

// Each tree's tint is `impostor_tree_tint` of `mesh_impostor_mean`; `inst.mesh_id` holds the seed on an
// impostor row (the expansion writes the stored record's variant there; nothing else reads it on these rows).

// A hit as a drawer writes it.
struct ImpostorShaded {
    surface: SurfaceData,
    // In frame space.
    world_position: vec3<f32>,
    // `gbuffer_motion`.
    motion: vec4<f32>,
    depth: f32,
}

// What a hit shows; discards what the view's plane clips.
fn impostor_shaded(in: VertexOutput, pixel: ImpostorPixel) -> ImpostorShaded {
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
    var surface = surface_data(albedo, normal, clamp(hit.roughness, 0.045, 1.0), hit.metallic, hit.emissive);
    surface.ao = hit.occlusion;
    let through = impostor_light_through(impostor.light_through);
    surface = surface_with_transmission(surface, albedo * through.rgb * (hit.transmission * IMPOSTOR_TRANSMISSION_SCALE));
    surface = surface_with_directional_transmission(surface, through.w);
    // A texel stands for a crown of leaves facing every way: its light through
    // is a broad lobe (the lighting turns that off with `leaf_transmission_lobe`).
    surface = surface_as_crown(surface);
    // Not drawn across the texel's spread, the normal is the mean one: the lighting takes the sun on it
    // shortened to the mean's length (the reference's mean normal; drawn, the spread is in the draws).
    if globals.drawn_normals == 0u {
        surface = surface_with_crown_spread(surface, hit.spread);
    }
    surface.flags |= select(0u, SURFACE_FLAG_NO_OVERLAYS, (inst.flags & INSTANCE_FLAG_NO_DECALS) != 0u);

    let space_prev = coordinate_spaces_prev[space_id];
    let prev = camera.prev_view_proj * (space_prev * (inst.prev_model * vec4<f32>(local, 1.0)));
    let moved = any(inst.prev_model[0] != inst.transform[0]) || any(inst.prev_model[1] != inst.transform[1])
        || any(inst.prev_model[2] != inst.transform[2]) || any(inst.prev_model[3] != inst.transform[3])
        || any(space_prev[0] != space[0]) || any(space_prev[1] != space[1])
        || any(space_prev[2] != space[2]) || any(space_prev[3] != space[3]);
    surface.flags |= select(0u, SURFACE_FLAG_MOVES, moved);
    let motion = gbuffer_motion(camera.proj, camera.view, in.clip.xy, depth, world.xyz, prev, globals.screen, select(0u, 1u, moved));
    return ImpostorShaded(surface, world.xyz, motion, depth);
}

fn impostor_dissolved(in: VertexOutput) -> bool {
    return impostor_dissolved_at(instances[in.instance], vec2<u32>(in.clip.xy));
}
