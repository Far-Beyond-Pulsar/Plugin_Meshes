//!use frame_ray_stream
//!use frame_hash
//!use frame_light_samples
//!use frame_light_records
//!use frame_light_bottom
//!use mesh_ray_rows
//!use mesh_vertex_decode

// Shared emitter triangle / solid-angle / point-encoding math for
// `emitter_eval_snippet`, `emitter_resolve`, and `emitter_density`.

struct EmitterTree {
    node_base: u32,
    record_base: u32,
    triangles: u32,
    built: u32,
}

const INFO_WORDS: u32 = 64u;

struct Placed {
    found: bool,
    tree: LightBottomTree,
    x: LightBottomTransform,
    shape: RayEmitterShape,
    two_sided: bool,
    movable: bool,
}

fn placed(e: u32) -> Placed {
    var out: Placed;
    out.found = false;
    if e >= arrayLength(&emitters) { return out; }
    let emitter = emitters[e];
    if (emitter.info & RAY_EMITTER_LIVE) == 0u || emitter.shape >= arrayLength(&trees) { return out; }
    let tree = trees[emitter.shape];
    if tree.built == 0u { return out; }
    let root = bottom_infos[emitter.shape * INFO_WORDS + 2u];
    if root == LIGHT_TREE_NONE { return out; }
    out.found = true;
    out.tree = LightBottomTree(tree.node_base, tree.record_base, root, 0u);
    out.x = LightBottomTransform(emitter.transform.rows);
    out.shape = shapes[emitter.shape];
    out.two_sided = (emitter.info & RAY_EMITTER_TWO_SIDED) != 0u;
    out.movable = (emitter.info & RAY_EMITTER_MOVABLE) != 0u;
    return out;
}

struct FrameTriangle {
    corners: array<vec3<f32>, 3>,
    normal: vec3<f32>,
    area: f32,
}

fn frame_triangle(p: Placed, t: u32) -> FrameTriangle {
    let base = p.shape.first_index + 3u * t;
    let v = vec3<u32>(indices[base], indices[base + 1u], indices[base + 2u]) + p.shape.base_vertex;
    var out: FrameTriangle;
    out.corners = array<vec3<f32>, 3>(
        light_bottom_point(p.x, mesh_vertex_position(v.x)),
        light_bottom_point(p.x, mesh_vertex_position(v.y)),
        light_bottom_point(p.x, mesh_vertex_position(v.z)),
    );
    let c = cross(out.corners[1] - out.corners[0], out.corners[2] - out.corners[0]);
    let len = length(c);
    out.area = 0.5 * len;
    out.normal = select(vec3<f32>(0.0, 0.0, 1.0), c / max(len, 1e-30), len > 0.0);
    let outside = light_bottom_normal(p.x, mesh_vertex_normal(v.x) + mesh_vertex_normal(v.y) + mesh_vertex_normal(v.z));
    if dot(outside, outside) > 1e-12 && dot(out.normal, outside) < 0.0 { out.normal = -out.normal; }
    return out;
}

fn emitting_cosine(tri: FrameTriangle, two_sided: bool, toward_p: vec3<f32>) -> f32 {
    let c = dot(tri.normal, toward_p);
    return select(max(c, 0.0), abs(c), two_sided);
}

const ARVO_PI: f32 = 3.14159265358979;
const SPHERICAL_FROM: f32 = 3e-4;
const SPHERICAL_TO: f32 = 6.22;

fn triangle_solid_angle(tri: FrameTriangle, p: vec3<f32>) -> f32 {
    let a = normalize(tri.corners[0] - p);
    let b = normalize(tri.corners[1] - p);
    let c = normalize(tri.corners[2] - p);
    return abs(2.0 * atan2(dot(a, cross(b, c)), 1.0 + dot(a, b) + dot(a, c) + dot(b, c)));
}

fn by_solid_angle(omega: f32) -> bool {
    return omega >= SPHERICAL_FROM && omega <= SPHERICAL_TO;
}

fn angle_between(v1: vec3<f32>, v2: vec3<f32>) -> f32 {
    if dot(v1, v2) < 0.0 { return ARVO_PI - 2.0 * asin(min(length(v1 + v2) * 0.5, 1.0)); }
    return 2.0 * asin(min(length(v2 - v1) * 0.5, 1.0));
}

fn gram_schmidt(v: vec3<f32>, w: vec3<f32>) -> vec3<f32> {
    return v - dot(v, w) * w;
}

struct SphericalDraw {
    b: vec3<f32>,
    found: bool,
}

fn spherical_triangle_draw(tri: FrameTriangle, p: vec3<f32>, u: vec2<f32>) -> SphericalDraw {
    var out = SphericalDraw(vec3<f32>(1.0 / 3.0), false);
    let a = normalize(tri.corners[0] - p);
    let b = normalize(tri.corners[1] - p);
    let c = normalize(tri.corners[2] - p);
    var n_ab = cross(a, b);
    var n_bc = cross(b, c);
    var n_ca = cross(c, a);
    if dot(n_ab, n_ab) == 0.0 || dot(n_bc, n_bc) == 0.0 || dot(n_ca, n_ca) == 0.0 { return out; }
    n_ab = normalize(n_ab);
    n_bc = normalize(n_bc);
    n_ca = normalize(n_ca);
    let alpha = angle_between(n_ab, -n_ca);
    let beta = angle_between(n_bc, -n_ab);
    let gamma = angle_between(n_ca, -n_bc);
    let a_pi = alpha + beta + gamma;
    if !(a_pi - ARVO_PI > 0.0) { return out; }
    let ap_pi = mix(ARVO_PI, a_pi, u.x);
    let cos_alpha = cos(alpha);
    let sin_alpha = sin(alpha);
    let sin_phi = sin(ap_pi) * cos_alpha - cos(ap_pi) * sin_alpha;
    let cos_phi = cos(ap_pi) * cos_alpha + sin(ap_pi) * sin_alpha;
    let k1 = cos_phi + cos_alpha;
    let k2 = sin_phi - sin_alpha * dot(a, b);
    var cos_bp = (k2 + (k2 * cos_phi - k1 * sin_phi) * cos_alpha) / ((k2 * sin_phi + k1 * cos_phi) * sin_alpha);
    cos_bp = clamp(cos_bp, -1.0, 1.0);
    let sin_bp = sqrt(max(1.0 - cos_bp * cos_bp, 0.0));
    let cp = cos_bp * a + sin_bp * normalize(gram_schmidt(c, a));
    let cos_theta = 1.0 - u.y * (1.0 - dot(cp, b));
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    let w = cos_theta * b + sin_theta * normalize(gram_schmidt(cp, b));
    let e1 = tri.corners[1] - tri.corners[0];
    let e2 = tri.corners[2] - tri.corners[0];
    let s1 = cross(w, e2);
    let divisor = dot(s1, e1);
    if divisor == 0.0 { return out; }
    let s = p - tri.corners[0];
    var b1 = clamp(dot(s, s1) / divisor, 0.0, 1.0);
    var b2 = clamp(dot(w, cross(s, e1)) / divisor, 0.0, 1.0);
    if b1 + b2 > 1.0 {
        let sum = b1 + b2;
        b1 /= sum;
        b2 /= sum;
    }
    out.b = vec3<f32>(1.0 - b1 - b2, b1, b2);
    out.found = true;
    return out;
}

fn point_density(tri: FrameTriangle, p: vec3<f32>, d: f32, cos_l: f32) -> f32 {
    let omega = triangle_solid_angle(tri, p);
    if by_solid_angle(omega) { return 1.0 / omega; }
    return d * d / (cos_l * tri.area);
}

fn emitter_index_bits(triangles: u32) -> u32 {
    return select(32u - countLeadingZeros(triangles - 1u), 0u, triangles <= 1u);
}

fn emitter_point_word(t: u32, b: vec3<f32>, triangles: u32) -> u32 {
    let k = emitter_index_bits(triangles);
    let m = (32u - k) / 2u;
    let steps = f32(1u << m);
    let s = b.y + b.z;
    let q = vec2<u32>(min(vec2<f32>(s * s, select(0.5, b.z / s, s > 0.0)) * steps, vec2<f32>(steps - 1.0)));
    return t | (q.x << k) | (q.y << (k + m));
}

struct EmitterPoint {
    t: u32,
    b: vec3<f32>,
}

fn emitter_point_of(word: u32, triangles: u32) -> EmitterPoint {
    let k = emitter_index_bits(triangles);
    let m = (32u - k) / 2u;
    let mask = (1u << m) - 1u;
    let t = select(word & ((1u << k) - 1u), 0u, k == 0u);
    let a = (vec2<f32>(f32((word >> k) & mask), f32((word >> (k + m)) & mask)) + 0.5) / f32(1u << m);
    let s = sqrt(a.x);
    return EmitterPoint(t, vec3<f32>(1.0 - s, s * (1.0 - a.y), s * a.y));
}

fn emitter_mean_emission(record: LightRecord, p: Placed, tri: FrameTriangle) -> vec3<f32> {
    let area = tri.area / light_bottom_area_scale(p.x);
    return vec3<f32>(record.power / max(area, 1e-30));
}
