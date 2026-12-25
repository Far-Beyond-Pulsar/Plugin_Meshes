// The near proxy as the outline of an atlas's near hull (`impostors.near_hull`),
// appended to the drawer's program after `impostor_proxy.wgsl`. The hull holds
// every point a march of the views the instance's pixels can pick returns, so
// the pixels it leaves out would miss: the G-buffer is the box's. Where no hull
// applies the box is drawn. The outline is a screen polygon facing the eye with
// `HULL_SIDES` sides (36 vertices, the box's count, so the cull's draws stay).

// Winding of the polygon where the view's front face is clockwise.
override IMPOSTOR_HULL_FRONT_CW: bool = false;

@group(2) @binding(3) var<storage, read> impostor_hulls: array<u32>;

// Twelve triangles.
const HULL_SIDES: u32 = 14u;

// The offset in `impostor_hulls` of the polytope that holds what the pixels of
// `inst` can hit, or 0 where the box has to be drawn.
fn impostor_hull_block(inst: GpuInstanceData) -> u32 {
    let camera = cameras[0];
    // Not built yet.
    if impostor_hulls[0] == 0u {
        return 0u;
    }
    let grid = impostor.grid;
    let pad = vec3<f32>(2.0 * impostor.radius / f32(impostor.square));
    let low = impostor.bounds_min - pad;
    let high = impostor.bounds_max + pad;
    // The box (widened a little) wholly in front of the near plane: the box
    // proxy would not draw what is in front of it either.
    let slack = vec3<f32>(0.05 * impostor.radius) + 8.0 * pad;
    let to_clip = camera.proj * camera.view * impostor_world(inst);
    for (var k = 0u; k < 8u; k++) {
        let corner = vec3<f32>(f32(k & 1u), f32((k >> 1u) & 1u), f32((k >> 2u) & 1u));
        let clip = to_clip * vec4<f32>(mix(low - slack, high + slack, corner), 1.0);
        if !(clip.w > 0.0 && clip.z <= clip.w) {
            return 0u;
        }
    }
    // The directions from the mesh towards the viewer that its pixels' rays take.
    var w_lo: vec3<f32>;
    var w_hi: vec3<f32>;
    var reach: f32;
    impostor_scale_bias = bitcast<f32>(camera.view_info.x);
    if camera.proj[3][3] != 0.0 {
        let along = impostor_local(inst, camera.forward_far.xyz, 0.0);
        w_lo = -normalize(along);
        w_hi = w_lo;
        reach = length(along);
    } else {
        let eye = impostor_local(inst, camera.position_near.xyz, 1.0);
        w_lo = eye - high;
        w_hi = eye - low;
        reach = distance(eye, impostor.center);
        let straddle = (w_lo <= vec3<f32>(0.0)) & (w_hi >= vec3<f32>(0.0));
        // The eye inside the box, or directions across a seam or pole of the
        // mapping, where the rectangle of views below is not a bound.
        if all(straddle) {
            return 0u;
        }
        if impostor.mapping == IMPOSTOR_SPHERE {
            if w_lo.y < 0.0 && (straddle.x || straddle.z) {
                return 0u;
            }
        } else if straddle.x && straddle.z && w_lo.y <= 0.0 {
            return 0u;
        }
    }
    let footprint = impostor_footprint(reach);
    // A level on the edge of two could round the other way in the fragment.
    let level = impostor_level(footprint * 0.999);
    if level != impostor_level(footprint * 1.001) || level >= IMPOSTOR_HULL_LEVELS {
        return 0u;
    }
    // A flat plant samples the middle of its view's depths, which the hull does not bound.
    if 1.998 * impostor.radius / max(footprint, 1e-9) < IMPOSTOR_FLAT_SIZE * globals.render_scale {
        return 0u;
    }
    // The views are those whose triangles of the mapping the directions cross. The
    // mapping is linear-fractional within each orthant of the direction, so its
    // range over the box of directions is at the corners of the box cut at zero.
    let last = f32(grid - 1u);
    var lo = vec2<f32>(1e9);
    var hi = vec2<f32>(-1e9);
    let w_zero = clamp(vec3<f32>(0.0), w_lo, w_hi);
    for (var i = 0u; i < 27u; i++) {
        let pick = vec3<u32>(i % 3u, (i / 3u) % 3u, i / 9u);
        let v = select(select(w_zero, w_lo, pick == vec3<u32>(0u)), w_hi, pick == vec3<u32>(2u));
        let at = impostor_oct_encode(impostor.mapping, v) * last;
        lo = min(lo, at);
        hi = max(hi, at);
    }
    let first = vec2<u32>(clamp(floor(lo - 0.001), vec2<f32>(0.0), vec2<f32>(last - 1.0)));
    let past = vec2<u32>(clamp(floor(hi + 0.001), vec2<f32>(0.0), vec2<f32>(last - 1.0))) + 1u;
    let span = past - first + 1u;
    let block = max(span.x, span.y);
    if block >= IMPOSTOR_HULL_MIN_BLOCK + IMPOSTOR_HULL_BLOCKS || block > grid {
        return 0u;
    }
    return impostor_hull_offset(level, block, min(first, vec2<u32>(grid - block)));
}

fn impostor_hull_side(k: u32) -> vec2<f32> {
    let angle = f32(k % HULL_SIDES) * (6.2831853071795865 / f32(HULL_SIDES));
    return vec2<f32>(cos(angle), sin(angle));
}

// Vertex `vertex` (0..36) of the outline of the instance listed at `slot`: a fan
// from corner 0, a corner where the support lines of two sides meet, a pixel
// outwards. Its depth is the nearest of the hull's vertices, so every hit is
// behind it, as the conservative depth declares.
fn impostor_hull_vertex(vertex: u32, slot: u32) -> VertexOutput {
    let index = visible[slot];
    let inst = instances[index];
    let at = impostor_hull_block(inst);
    var count = IMPOSTOR_HULL_UNUSABLE;
    if at != 0u {
        count = impostor_hulls[at];
    }
    var out: VertexOutput;
    out.instance = index;
    if count == IMPOSTOR_HULL_UNUSABLE {
        return impostor_vertex(vertex, slot);
    }
    // Nothing covered in these views: nothing to draw.
    if count == 0u || vertex >= 3u * (HULL_SIDES - 2u) {
        out.clip = vec4<f32>(0.0);
        return out;
    }
    var step = vertex % 3u;
    if IMPOSTOR_HULL_FRONT_CW && step != 0u {
        step = 3u - step;
    }
    var corner = 0u;
    if step != 0u {
        corner = vertex / 3u + step;
    }
    let camera = cameras[0];
    let to_clip = camera.proj * camera.view * impostor_world(inst);
    let half_screen = 0.5 * globals.screen;
    let a = impostor_hull_side(corner);
    let b = impostor_hull_side(corner + 1u);
    var support = vec2<f32>(-1e30);
    var nearest = 0.0;
    for (var k = 0u; k < count; k++) {
        let p = vec3<f32>(
            bitcast<f32>(impostor_hulls[at + 1u + 3u * k]),
            bitcast<f32>(impostor_hulls[at + 2u + 3u * k]),
            bitcast<f32>(impostor_hulls[at + 3u + 3u * k]),
        );
        let clip = to_clip * vec4<f32>(p, 1.0);
        let pixels = clip.xy / clip.w * half_screen;
        support = max(support, vec2<f32>(dot(a, pixels), dot(b, pixels)));
        nearest = max(nearest, clip.z / clip.w);
    }
    support += 1.0;
    let det = a.x * b.y - a.y * b.x;
    let pixels = vec2<f32>(support.x * b.y - support.y * a.y, a.x * support.y - b.x * support.x) / det;
    out.clip = vec4<f32>(pixels / half_screen, min(nearest, 1.0), 1.0);
    return out;
}

@vertex
fn vs_hull(@builtin(vertex_index) vertex: u32, @location(15) slot: u32) -> VertexOutput {
    return impostor_hull_vertex(vertex, slot);
}
