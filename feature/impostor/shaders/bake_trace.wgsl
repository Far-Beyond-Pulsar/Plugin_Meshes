//!use helio_prelude
//!use mesh_crown_sky
// The tracing half of an impostor bake (helio-pass-impostor `bake`): the
// views' rays against the mesh's BVH, in compute. A batch is a run of the
// atlas's texels; its rays are traced a layer at a time, each layer's hits
// evaluated by the materials' compute evaluation (`bake_surface.wgsl`), and a
// ray that met a cut-out hole goes on from it in the next layer. Then the
// occlusion rays of the surfaces found, the same way, and the texels.
//
// One batch, in order:
//   bake_begin, bake_primary        the views' rays into the queue
//   a layer: bake_advance, bake_trace, bake_shade_args, materials,
//            bake_resolve           hits become samples, or queue again
//   bake_finish, bake_occlusion     rays about each sample's normal
//   layers again
//   bake_finish, bake_texels        each texel from its samples
//
// The texel contents follow SmartImposter's `bake.rgen` (MIT License,
// Copyright (c) 2026 SamG-Coder).

struct BakeParams {
    center: vec3<f32>,
    radius: f32,
    // Texels of one view, cropped.
    frame: vec2<u32>,
    // Texels of the uncropped square view.
    square: u32,
    supersample: u32,
    grid: u32,
    occlusion_rays: u32,
    // The batch: texels of the atlas, view by view.
    first_texel: u32,
    texel_count: u32,
    // Reach of the occlusion rays, in radii.
    occlusion_range: f32,
    // What one sub-sample covers of a view, in mesh units.
    spacing: f32,
    // Word offsets: the triangles in `bvh`, the vertices and faces in `mesh`
    // (the views are at its start).
    triangles: u32,
    vertices: u32,
    faces: u32,
    node_count: u32,
    slot_count: u32,
    // Sky-visibility rays a sample traces after its occlusion rays (uniform over
    // the sphere, 2.2 radii): SmartImposter's visibility fit, folded into the
    // occlusion the texel stores.
    visibility_rays: u32,
}

struct QueueEntry {
    // A sample of the batch; times its rays (), plus the ray,
    // for an occlusion or sky-visibility ray.
    ray: u32,
    t_min: f32,
    // The triangle not to meet at `t_min`.
    skip: u32,
}

// `helio_pass_impostor::BakePoint`.
struct BakePoint {
    position: vec3<f32>,
    material: u32,
    normal: vec3<f32>,
    program: u32,
    tangent: vec4<f32>,
    direction: vec3<f32>,
    ray: u32,
    uv: vec2<f32>,
    duv_dx: vec2<f32>,
    duv_dy: vec2<f32>,
    t: f32,
    triangle: u32,
    color: vec4<f32>,
}

// `helio_pass_impostor::BakeResult`.
struct BakeResult {
    albedo: vec3<f32>,
    opaque: u32,
    normal: vec3<f32>,
    roughness: f32,
    metallic: f32,
    transmission: f32,
    // The radiance it gives off: rg, then b, as half floats; beside b, the
    // material's own occlusion.
    emissive: vec2<u32>,
    through_shift: vec3<f32>,
    directional: f32,
}

struct Sample {
    position: vec3<f32>,
    // 0 where nothing was met; else 1 plus the material's own occlusion there,
    // in 65535ths (the near drawers write it to the G-buffer).
    covered: u32,
    // The interpolated normal and the face's, towards where the ray came from.
    hit_normal: vec3<f32>,
    triangle: u32,
    face_normal: vec3<f32>,
    depth: f32,
    albedo: vec3<f32>,
    roughness: f32,
    // The material's, towards the view.
    normal: vec3<f32>,
    metallic: f32,
    transmission: f32,
    emissive: array<f32, 3>,
    through_shift: vec3<f32>,
    directional: f32,
}

// `helio_impostor_bake::Texel`.
struct Texel {
    albedo: vec3<f32>,
    occlusion: f32,
    normal: vec3<f32>,
    depth: f32,
    coverage: f32,
    spread: f32,
    roughness: f32,
    metallic: f32,
    transmission: f32,
    emissive: array<f32, 3>,
    through_shift: vec3<f32>,
    directional: f32,
}

@group(0) @binding(0) var<uniform> params: BakeParams;
// Nodes of 8 words (bounds min, first, bounds max, count), root first, then
// triangles of 12 (corner, source index, edge, -, edge, -).
@group(0) @binding(1) var<storage, read> bvh: array<u32>;
// Views of 12 words (towards the viewer, right, up), vertices of 16
// (position, u, normal, v, tangent, colour), faces of 4 (corners, slot).
@group(0) @binding(2) var<storage, read> mesh: array<u32>;
// A slot: its material row, its program, its flags.
@group(0) @binding(3) var<storage, read> slots: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> state: array<atomic<u32>, 8>;
@group(0) @binding(5) var<storage, read> queue_in: array<QueueEntry>;
@group(0) @binding(6) var<storage, read_write> queue_out: array<QueueEntry>;
@group(0) @binding(7) var<storage, read_write> points: array<BakePoint>;
@group(0) @binding(8) var<storage, read> results: array<BakeResult>;
@group(0) @binding(9) var<storage, read_write> samples: array<Sample>;
@group(0) @binding(10) var<storage, read_write> blocked: array<atomic<u32>>;
@group(0) @binding(11) var<storage, read_write> texels: array<Texel>;
@group(0) @binding(12) var<storage, read_write> trace_args: array<u32, 3>;
@group(0) @binding(13) var<storage, read_write> shade_args: array<u32, 3>;
// The material kernel's header: how many points a layer has.
@group(0) @binding(14) var<storage, read_write> shade_header: array<u32, 4>;

// Whether the rays queued are occlusion rays.
override OCCLUSION: bool = false;

// `state`.
const QUEUED: u32 = 0u;
const NEXT: u32 = 1u;
const HITS: u32 = 2u;
// Rays still going when their layers ran out.
const LEFT: u32 = 3u;
// Layers traced so far of the rays queued, and the most that had a ray.
const LAYER: u32 = 4u;
const DEEPEST: u32 = 5u;

// A slot's flags.
const TWO_SIDED: u32 = 1u;
// No cut-out and no graph: any face a ray meets is a surface.
const SOLID: u32 = 2u;

const NONE: u32 = 0xffffffffu;
const TAU: f32 = 6.28318530717958647692;
// Faces drawn from one side only that a ray passes from behind, at most.
const MAX_BACK_FACES: u32 = 64u;
const STACK: u32 = 96u;

struct Ray {
    origin: vec3<f32>,
    direction: vec3<f32>,
    t_max: f32,
}

struct Hit {
    triangle: u32,
    t: f32,
    u: f32,
    v: f32,
}

fn word3(offset: u32) -> vec3<f32> {
    return bitcast<vec3<f32>>(vec3<u32>(mesh[offset], mesh[offset + 1u], mesh[offset + 2u]));
}

fn bvh3(offset: u32) -> vec3<f32> {
    return bitcast<vec3<f32>>(vec3<u32>(bvh[offset], bvh[offset + 1u], bvh[offset + 2u]));
}

fn view_axis(view: u32, axis: u32) -> vec3<f32> {
    return word3(view * 12u + axis * 4u);
}

fn safe_normalize(v: vec3<f32>, otherwise: vec3<f32>) -> vec3<f32> {
    let square = dot(v, v);
    if square > 1e-30 && square < 1e30 {
        return v * inverseSqrt(square);
    }
    return otherwise;
}

fn facing(normal: vec3<f32>, view: vec3<f32>) -> vec3<f32> {
    return select(normal, -normal, dot(normal, view) < 0.0);
}

fn random(s: ptr<function, u32>) -> f32 {
    *s = helio_pcg(*s);
    return f32(*s >> 8u) / 16777216.0;
}

fn samples_per_texel() -> u32 {
    return params.supersample * params.supersample;
}

fn sample_count() -> u32 {
    return params.texel_count * samples_per_texel();
}

fn primary_ray(sample: u32) -> Ray {
    let per = samples_per_texel();
    let texel = params.first_texel + sample / per;
    let sub = sample % per;
    let frame_texels = params.frame.x * params.frame.y;
    let view = texel / frame_texels;
    let in_view = texel % frame_texels;
    let crop = (vec2<u32>(params.square) - params.frame) / 2u;
    let corner = vec2<f32>(vec2<u32>(in_view % params.frame.x, in_view / params.frame.x) + crop);
    let within = (vec2<f32>(vec2<u32>(sub % params.supersample, sub / params.supersample)) + 0.5)
        / f32(params.supersample);
    let uv = (corner + within) / f32(params.square) - 0.5;
    let f = view_axis(view, 0u);
    let origin = params.center
        + (view_axis(view, 1u) * uv.x + view_axis(view, 2u) * uv.y + f * 0.525) * (2.0 * params.radius);
    return Ray(origin, -f, 2.1 * params.radius);
}

// The rays a sample traces after it is found: its occlusion rays, then its
// sky-visibility rays.
fn sample_rays() -> u32 {
    return params.occlusion_rays + params.visibility_rays;
}

// The direction of sky-visibility ray `k` (of `visibility_rays`) of sample
// `sample`: uniform over the sphere, drawn by the texel and sub-sample alone
// so `bake_texels` can draw it again.
fn visibility_dir(sample: u32, k: u32) -> vec3<f32> {
    let per = samples_per_texel();
    let texel = params.first_texel + sample / per;
    var s = helio_pcg(helio_pcg(texel * 64u + sample % per) ^ 0x9e3779b9u);
    for (var j = 0u; j < k; j++) {
        _ = random(&s);
        _ = random(&s);
    }
    let z = 1.0 - 2.0 * random(&s);
    let a = TAU * random(&s);
    let radial = sqrt(max(1.0 - z * z, 0.0));
    return vec3<f32>(radial * cos(a), z, radial * sin(a));
}

// What a sky-visibility ray in direction `dir` counts for: the visibility
// fit `a + 2/3 b.y` of SmartImposter's bake (the mean of V(L) (1 + 2 L.y) over
// the sphere: the sky seen, cosine-weighted about up).
fn visibility_weight(dir: vec3<f32>) -> f32 {
    return 1.0 + 2.0 * dir.y;
}

// What a blocked ray of a sample adds to its `blocked` word: an occlusion
// ray 1 (bits 0..8), a sky-visibility ray 1 << 8 (bits 8..16) and its weight
// plus one in 16ths << 16 (bits 16..32).
fn blocked_word(ray: u32) -> u32 {
    let k = ray % sample_rays();
    if k < params.occlusion_rays {
        return 1u;
    }
    let dir = visibility_dir(ray / sample_rays(), k - params.occlusion_rays);
    return (1u << 8u) + (visibility_sixteenths(dir) << 16u);
}

// A sky-visibility ray's weight plus one, in 16ths (0 to 64), as summed.
fn visibility_sixteenths(dir: vec3<f32>) -> u32 {
    return u32(round((visibility_weight(dir) + 1.0) * 16.0));
}

// Ray `id % sample_rays()` of sample `id / sample_rays()`: an occlusion ray
// about its normal, or a sky-visibility ray through the whole mesh.
fn occlusion_ray(id: u32) -> Ray {
    let sample = id / sample_rays();
    let k = id % sample_rays();
    if k >= params.occlusion_rays {
        let dir = visibility_dir(sample, k - params.occlusion_rays);
        // Off the face on the side the ray leaves by.
        var face = samples[sample].face_normal;
        face = select(face, -face, dot(face, dir) < 0.0);
        return Ray(samples[sample].position + face * (1e-4 * params.radius), dir, 2.2 * params.radius);
    }
    let per = samples_per_texel();
    let texel = params.first_texel + sample / per;
    let frame_texels = params.frame.x * params.frame.y;
    let view = texel / frame_texels;
    let f = view_axis(view, 0u);
    let n = facing(samples[sample].hit_normal, f);
    let face = facing(samples[sample].face_normal, f);
    var s = helio_pcg(((texel % frame_texels) * 64u + sample % per) ^ helio_pcg(view));
    for (var j = 0u; j < k; j++) {
        _ = random(&s);
        _ = random(&s);
    }
    let z = 1.0 - 2.0 * random(&s);
    let a = TAU * random(&s);
    let radial = sqrt(max(1.0 - z * z, 0.0));
    let sphere = vec3<f32>(radial * cos(a), z, radial * sin(a));
    return Ray(
        samples[sample].position + face * (1e-4 * params.radius),
        safe_normalize(n + sphere, n),
        params.occlusion_range * params.radius,
    );
}

// Where the ray enters node `node` within `t_min..limit`; `limit` or more if
// it does not.
fn entry_of(node: u32, origin: vec3<f32>, inverse: vec3<f32>, t_min: f32, limit: f32) -> f32 {
    let a = (bvh3(node * 8u) - origin) * inverse;
    let b = (bvh3(node * 8u + 4u) - origin) * inverse;
    let low = min(a, b);
    let high = max(a, b);
    let near = max(max(max(low.x, low.y), low.z), t_min);
    let far = min(min(min(high.x, high.y), high.z), limit);
    return select(3.4e38, near, near <= far);
}

// The first hit of the ray in order of distance, then triangle, after
// (`t_min`, `skip`) and before `ray.t_max`: a ray that goes on from a hit
// meets each other triangle at that distance once. `skip` NONE: from `t_min`.
// `triangle` is NONE where there is none.
fn intersect(ray: Ray, t_min: f32, skip: u32) -> Hit {
    var best = Hit(NONE, ray.t_max, 0.0, 0.0);
    if params.node_count == 0u {
        return best;
    }
    let parallel = abs(ray.direction) < vec3<f32>(1e-20);
    let inverse = 1.0 / select(ray.direction, vec3<f32>(1e-20), parallel);
    if entry_of(0u, ray.origin, inverse, t_min, best.t) >= 3.4e38 {
        return best;
    }
    var stack: array<u32, STACK>;
    var depth = 0u;
    var at = 0u;
    loop {
        let first = bvh[at * 8u + 3u];
        let count = bvh[at * 8u + 7u];
        if count > 0u {
            for (var k = first; k < first + count; k++) {
                let base = params.triangles + k * 12u;
                let ab = bvh3(base + 4u);
                let ac = bvh3(base + 8u);
                let p = cross(ray.direction, ac);
                let det = dot(ab, p);
                if det == 0.0 {
                    continue;
                }
                let inv = 1.0 / det;
                let s = ray.origin - bvh3(base);
                let u = dot(s, p) * inv;
                if u < 0.0 || u > 1.0 {
                    continue;
                }
                let q = cross(s, ab);
                let v = dot(ray.direction, q) * inv;
                if v < 0.0 || u + v > 1.0 {
                    continue;
                }
                let t = dot(ac, q) * inv;
                let source = bvh[base + 3u];
                let passed = t < t_min || (t == t_min && skip != NONE && source <= skip);
                let beyond = t >= ray.t_max || t > best.t || (t == best.t && source >= best.triangle);
                if passed || beyond {
                    continue;
                }
                best = Hit(source, t, u, v);
            }
        } else {
            let left = at + 1u;
            let right = at + first;
            let l = entry_of(left, ray.origin, inverse, t_min, best.t);
            let r = entry_of(right, ray.origin, inverse, t_min, best.t);
            if l < 3.4e38 && r < 3.4e38 {
                let nearer = select(right, left, l <= r);
                stack[depth] = left + right - nearer;
                depth = min(depth + 1u, STACK - 1u);
                at = nearer;
                continue;
            }
            if l < 3.4e38 {
                at = left;
                continue;
            }
            if r < 3.4e38 {
                at = right;
                continue;
            }
        }
        if depth == 0u {
            return best;
        }
        depth -= 1u;
        at = stack[depth];
    }
    return best;
}

struct Vertex {
    position: vec3<f32>,
    uv: vec2<f32>,
    normal: vec3<f32>,
    tangent: vec4<f32>,
    color: vec4<f32>,
}

fn vertex_at(index: u32) -> Vertex {
    let base = params.vertices + index * 16u;
    return Vertex(
        word3(base),
        vec2<f32>(bitcast<f32>(mesh[base + 3u]), bitcast<f32>(mesh[base + 7u])),
        word3(base + 4u),
        vec4<f32>(word3(base + 8u), bitcast<f32>(mesh[base + 11u])),
        bitcast<vec4<f32>>(vec4<u32>(mesh[base + 12u], mesh[base + 13u], mesh[base + 14u], mesh[base + 15u])),
    );
}

fn face_at(triangle: u32) -> vec4<u32> {
    let base = params.faces + triangle * 4u;
    return vec4<u32>(mesh[base], mesh[base + 1u], mesh[base + 2u], mesh[base + 3u]);
}

fn slot_of(face: vec4<u32>) -> vec4<u32> {
    return slots[min(face.w, max(params.slot_count, 1u) - 1u)];
}

fn face_normal(face: vec4<u32>) -> vec3<f32> {
    let a = word3(params.vertices + face.x * 16u);
    let b = word3(params.vertices + face.y * 16u);
    let c = word3(params.vertices + face.z * 16u);
    return safe_normalize(cross(b - a, c - a), vec3<f32>(0.0, 1.0, 0.0));
}

// How far a triangle's UVs move for a step of `offset` across a ray along
// `direction` that meets its plane: the step carried along the ray onto the
// plane (bounded where the ray runs along it).
fn uv_step(e1: vec3<f32>, e2: vec3<f32>, uv1: vec2<f32>, uv2: vec2<f32>, face: vec3<f32>, direction: vec3<f32>, offset: vec3<f32>) -> vec2<f32> {
    let along = dot(direction, face);
    let bounded = select(1.0, -1.0, along < 0.0) * max(abs(along), 0.1);
    let step = offset - direction * (dot(offset, face) / bounded);
    let a = dot(e1, e1);
    let b = dot(e1, e2);
    let c = dot(e2, e2);
    let det = a * c - b * b;
    if det <= 1.2e-38 {
        return vec2<f32>(0.0);
    }
    let p = dot(step, e1);
    let q = dot(step, e2);
    return uv1 * ((c * p - b * q) / det) + uv2 * ((a * q - b * p) / det);
}

// The surface at `hit`, as the materials' evaluation takes it.
fn point_of(ray: Ray, hit: Hit, face: vec4<u32>, slot: vec4<u32>, id: u32) -> BakePoint {
    let a = vertex_at(face.x);
    let b = vertex_at(face.y);
    let c = vertex_at(face.z);
    let w = 1.0 - hit.u - hit.v;
    let e1 = b.position - a.position;
    let e2 = c.position - a.position;
    let geometric = safe_normalize(cross(e1, e2), vec3<f32>(0.0, 1.0, 0.0));
    var normal = safe_normalize(a.normal * w + b.normal * hit.u + c.normal * hit.v, geometric);
    var tangent = a.tangent * w + b.tangent * hit.u + c.tangent * hit.v;
    tangent.w = select(1.0, -1.0, tangent.w < 0.0);
    // A face met from behind is seen as the drawers see a two-sided one.
    if dot(geometric, ray.direction) > 0.0 {
        normal = -normal;
        tangent.w = -tangent.w;
    }
    // Right and up across the ray.
    let back = -ray.direction;
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, -1.0), abs(back.y) > 0.999);
    let right = normalize(cross(up, back));
    let above = cross(back, right);
    let uv1 = b.uv - a.uv;
    let uv2 = c.uv - a.uv;
    return BakePoint(
        a.position * w + b.position * hit.u + c.position * hit.v,
        slot.x,
        normal,
        slot.y,
        tangent,
        ray.direction,
        id,
        a.uv * w + b.uv * hit.u + c.uv * hit.v,
        uv_step(e1, e2, uv1, uv2, geometric, ray.direction, right * params.spacing),
        uv_step(e1, e2, uv1, uv2, geometric, ray.direction, above * params.spacing),
        hit.t,
        hit.triangle,
        a.color * w + b.color * hit.u + c.color * hit.v,
    );
}

@compute @workgroup_size(1)
fn bake_begin() {
    atomicStore(&state[QUEUED], 0u);
    atomicStore(&state[NEXT], sample_count());
    atomicStore(&state[HITS], 0u);
    atomicStore(&state[LEFT], 0u);
    atomicStore(&state[LAYER], 0u);
    atomicStore(&state[DEEPEST], 0u);
}

@compute @workgroup_size(64)
fn bake_primary(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= sample_count() {
        return;
    }
    samples[i] = Sample();
    atomicStore(&blocked[i], 0u);
    queue_out[i] = QueueEntry(i, 0.0, NONE);
}

@compute @workgroup_size(1)
fn bake_advance() {
    let queued = atomicLoad(&state[NEXT]);
    atomicStore(&state[QUEUED], queued);
    atomicStore(&state[NEXT], 0u);
    atomicStore(&state[HITS], 0u);
    let layer = atomicAdd(&state[LAYER], 1u) + 1u;
    if queued > 0u {
        atomicMax(&state[DEEPEST], layer);
    }
    trace_args = array<u32, 3>((queued + 63u) / 64u, 1u, 1u);
}

@compute @workgroup_size(64)
fn bake_trace(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= atomicLoad(&state[QUEUED]) {
        return;
    }
    let queued = queue_in[id.x];
    var ray: Ray;
    if OCCLUSION {
        ray = occlusion_ray(queued.ray);
    } else {
        ray = primary_ray(queued.ray);
    }
    var t_min = queued.t_min;
    var skip = queued.skip;
    for (var k = 0u; k < MAX_BACK_FACES; k++) {
        let hit = intersect(ray, t_min, skip);
        if hit.triangle == NONE {
            return;
        }
        let face = face_at(hit.triangle);
        let slot = slot_of(face);
        if (slot.z & TWO_SIDED) == 0u && dot(face_normal(face), ray.direction) > 0.0 {
            // A single-sided material has no surface from behind, as its
            // drawers cull it. A solid one still blocks light.
            if !(OCCLUSION && (slot.z & SOLID) != 0u) {
                t_min = hit.t;
                skip = hit.triangle;
                continue;
            }
        }
        if OCCLUSION && (slot.z & SOLID) != 0u {
            atomicAdd(&blocked[queued.ray / sample_rays()], blocked_word(queued.ray));
            return;
        }
        let at = atomicAdd(&state[HITS], 1u);
        points[at] = point_of(ray, hit, face, slot, queued.ray);
        return;
    }
}

@compute @workgroup_size(1)
fn bake_shade_args() {
    let hits = atomicLoad(&state[HITS]);
    shade_header = array<u32, 4>(hits, 0u, 0u, 0u);
    shade_args = array<u32, 3>((hits + 63u) / 64u, 1u, 1u);
}

@compute @workgroup_size(64)
fn bake_resolve(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= atomicLoad(&state[HITS]) {
        return;
    }
    let point = points[id.x];
    let result = results[id.x];
    if result.opaque == 0u {
        // A hole: the ray goes on from it.
        let at = atomicAdd(&state[NEXT], 1u);
        queue_out[at] = QueueEntry(point.ray, point.t, point.triangle);
        return;
    }
    if OCCLUSION {
        atomicAdd(&blocked[point.ray / sample_rays()], blocked_word(point.ray));
        return;
    }
    let view = -point.direction;
    var face = face_normal(face_at(point.triangle));
    if dot(face, point.direction) > 0.0 {
        face = -face;
    }
    var sample = Sample();
    sample.position = point.position;
    sample.covered = 1u + u32(clamp(unpack2x16float(result.emissive.y).y, 0.0, 1.0) * 65535.0 + 0.5);
    sample.hit_normal = point.normal;
    sample.triangle = point.triangle;
    sample.face_normal = face;
    sample.depth = dot(point.position - params.center, view) / params.radius;
    sample.albedo = result.albedo;
    sample.roughness = result.roughness;
    sample.normal = facing(safe_normalize(result.normal, point.normal), view);
    sample.metallic = result.metallic;
    sample.transmission = result.transmission;
    let glow = unpack2x16float(result.emissive.x);
    sample.emissive = array<f32, 3>(glow.x, glow.y, unpack2x16float(result.emissive.y).x);
    sample.through_shift = result.through_shift;
    sample.directional = result.directional;
    samples[point.ray] = sample;
}

@compute @workgroup_size(1)
fn bake_finish() {
    atomicAdd(&state[LEFT], atomicLoad(&state[NEXT]));
    atomicStore(&state[NEXT], 0u);
    atomicStore(&state[LAYER], 0u);
}

@compute @workgroup_size(64)
fn bake_occlusion(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= sample_count() || samples[i].covered == 0u {
        return;
    }
    let rays = sample_rays();
    let at = atomicAdd(&state[NEXT], rays);
    for (var k = 0u; k < rays; k++) {
        queue_out[at + k] = QueueEntry(i * rays + k, 0.0, samples[i].triangle);
    }
}

// How much of a view's depth one texel's layer spans, in texels
// (`TEXEL_LAYER` of `atlas.rs`).
const TEXEL_LAYER: f32 = 1.5;

// The near end of the layer of the texel whose samples start at `first`: the
// span of depth that holds the most of them, the nearest of equals. Samples of
// one texel lie on leaves metres apart, and their mean is a depth where
// nothing is.
fn texel_layer(first: u32, per: u32, reach: f32) -> f32 {
    var best = -1e9;
    var most = 0u;
    for (var a = 0u; a < per; a++) {
        if samples[first + a].covered == 0u {
            continue;
        }
        let near = samples[first + a].depth;
        var count = 0u;
        for (var b = 0u; b < per; b++) {
            let other = samples[first + b];
            count += u32(other.covered != 0u && other.depth <= near && other.depth > near - reach);
        }
        if count > most || (count == most && near > best) {
            most = count;
            best = near;
        }
    }
    return best;
}

@compute @workgroup_size(64)
fn bake_texels(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.texel_count {
        return;
    }
    let per = samples_per_texel();
    let view = (params.first_texel + id.x) / (params.frame.x * params.frame.y);
    let f = view_axis(view, 0u);
    var sum = Texel();
    var normal = vec3<f32>(0.0);
    var emissive = vec3<f32>(0.0);
    // Samples that hit anything, and those of the texel's layer.
    var covered = 0.0;
    var hits = 0.0;
    var sky = 0.0;
    let reach = TEXEL_LAYER * 2.0 / f32(params.square);
    let layer = texel_layer(id.x * per, per, reach);
    for (var k = 0u; k < per; k++) {
        let i = id.x * per + k;
        let sample = samples[i];
        if sample.covered == 0u {
            continue;
        }
        covered += 1.0;
        if sample.depth > layer || sample.depth <= layer - reach {
            continue;
        }
        hits += 1.0;
        let word = atomicLoad(&blocked[i]);
        var open = 1.0;
        if params.occlusion_rays > 0u {
            open = 1.0 - f32(word & 0xffu) / f32(params.occlusion_rays);
        }
        if params.visibility_rays > 0u {
            // The sky seen: the weights of every ray less those of the blocked
            // (in 16ths of the weight plus one, as `blocked_word` sums them).
            var all = 0u;
            for (var j = 0u; j < params.visibility_rays; j++) {
                all += visibility_sixteenths(visibility_dir(i, j));
            }
            let open_sixteenths = f32(all - (word >> 16u)) / 16.0;
            let open_rays = f32(params.visibility_rays - ((word >> 8u) & 0xffu));
            sky += (open_sixteenths - open_rays) / f32(params.visibility_rays);
        }
        sum.albedo += sample.albedo;
        // The material's occlusion, as the near drawers hold it, then the rays'.
        sum.occlusion += open * (f32(sample.covered - 1u) / 65535.0);
        sum.depth += sample.depth;
        normal += sample.normal;
        sum.roughness += sample.roughness;
        sum.metallic += sample.metallic;
        sum.transmission += sample.transmission;
        sum.through_shift += sample.through_shift;
        sum.directional += sample.directional;
        emissive += vec3<f32>(sample.emissive[0], sample.emissive[1], sample.emissive[2]);
    }
    // A texel nothing covers has no coverage; the atlas gives it its values.
    if hits > 0.0 {
        let mean = normal / hits;
        sum.albedo /= hits;
        sum.occlusion /= hits;
        if params.visibility_rays > 0u {
            // The sky the crown hides scales only the sky's light, as the stored
            // occlusion does: baked into it, by the rule of the near plant.
            sum.occlusion *= crown_sky_light(1.0 - sky / hits);
        }
        sum.depth /= hits;
        sum.coverage = covered / f32(per);
        sum.normal = safe_normalize(mean, f);
        sum.spread = min(length(mean), 1.0);
        sum.roughness /= hits;
        sum.metallic /= hits;
        sum.transmission /= hits;
        sum.through_shift /= hits;
        sum.directional /= hits;
        emissive /= hits;
        sum.emissive = array<f32, 3>(emissive.x, emissive.y, emissive.z);
    }
    texels[id.x] = sum;
}
