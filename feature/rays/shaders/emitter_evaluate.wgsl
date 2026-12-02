//!use frame_ray_stream
//!use frame_ray_surface
//!use frame_surface
//!use frame_hash
//!use frame_light_samples
//!use frame_light_records
//!use frame_light_tree
//!use frame_light_bottom
//!use mesh_ray_rows
//!use mesh_ray_surface
// The emissive meshes' answers to the frame's light contract
// (`helio_pass_mesh_rays::emitters`).
//
// - `emitter_draw`: for every row of a light batch whose chosen record is
//   an emitting instance of this sampler, a triangle of its shape by the
//   bottom tree's descent (`light_bottom_choose`), a point on it uniform in
//   the solid angle it subtends or by area (`spherical_triangle_draw`), and the hit of the ray from the query's point to that point as a
//   row of a private stream: the meshes' hit programs then shade it as any
//   hit (`MeshHitSurfaces`), so the light's emission there is the
//   material's, textures included.
// - `emitter_finish`: each drawn row's sample: the emission at the point
//   over the point's solid-angle density and the choice's probability (the
//   tree's times the bottom tree's).
// - An "at" query (`light_query_is_at`) names an emitter and a point on it:
//   `emitter_draw` takes that point instead of drawing one, and
//   `emitter_finish` answers in the emitter's own measure (area: the
//   emission times `cos_l / d^2`), the density as a draw's would be.
//
// A point on an emitter in its own coordinates (`LightSample::point`): its
// triangle within the emitter's shape in the word's low bits (as many as the
// shape's triangle count needs), then two numbers of equal bits for where
// on the triangle, in the square that maps onto the triangle uniformly by
// area (`b = (1 - sqrt(a), sqrt(a) (1 - c), sqrt(a) c)`), so every word
// names a point inside its triangle. A drawn point is encoded and the
// emitter evaluated at the decoded one, so the word is what was evaluated:
// a shape of up to 65,536 triangles keeps 8 bits a number (a step of 1/256
// of its triangle), of 16 million 4.
// - `emitter_density`: a density question about a hit on an emitter (its
//   ray row names it: `RayInstance::emitter`): the tree's probability of the
//   instance's record, the bottom tree's of the triangle, and the point's
//   density as a solid angle.

// `info`: x this sampler's number, y the meshes' tracer's id, z 1 to shade
// a sample by its triangle's mean emission instead of the material's at the
// point (measurement only: the biased shortcut the tests show).
struct Params {
    info: vec4<u32>,
}

struct EmitterTree {
    node_base: u32,
    record_base: u32,
    triangles: u32,
    built: u32,
}

// A drawn sample waiting on its surface: toward the point (`scene_pack_unit`),
// its distance, its solid-angle density, the choice's probability, the
// share of the emitter's area a unit of solid angle holds there
// (`cos_l / d^2`) and the point's word.
struct Drawn {
    dir: u32,
    distance: f32,
    density: f32,
    chosen: f32,
    measure: f32,
    point: u32,
}

const INFO_WORDS: u32 = 64u;
// The tracer id the private streams' hits carry (the hit programs shade the
// rows that name it).
const RESOLVE_TRACER: u32 = 1u;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> emitters: array<RayEmitter>;
@group(0) @binding(2) var<storage, read> shapes: array<RayEmitterShape>;
@group(0) @binding(3) var<storage, read> trees: array<EmitterTree>;
@group(0) @binding(4) var<storage, read> bottom_infos: array<u32>;
@group(0) @binding(5) var<storage, read> light_bottom_nodes: array<LightTreeNode>;
@group(0) @binding(6) var<storage, read> light_bottom_leaves: array<u32>;
@group(0) @binding(7) var<storage, read> vertices: array<u32>;
@group(0) @binding(8) var<storage, read> indices: array<u32>;
// Declared for `mesh_ray_surface`; never read here.
@group(0) @binding(9) var<storage, read> instances: array<RayInstance>;
@group(0) @binding(10) var<storage, read> proxy_vertices: array<f32>;
@group(0) @binding(11) var<storage, read> proxy_indices: array<u32>;
@group(0) @binding(12) var<storage, read> skinned_vertices: array<u32>;
// A light batch.
@group(0) @binding(13) var<storage, read> header: RayStreamHeader;
@group(0) @binding(14) var<storage, read> queries: array<LightQuery>;
@group(0) @binding(15) var<storage, read_write> samples: array<LightSample>;
// The batch's private stream of drawn points, and what waits on it.
@group(0) @binding(16) var<storage, read_write> resolve_rays: array<SceneRay>;
@group(0) @binding(17) var<storage, read_write> resolve_hits: array<SceneHit>;
@group(0) @binding(18) var<storage, read> resolve_surfaces: array<SceneSurface>;
@group(0) @binding(19) var<storage, read_write> drawn: array<Drawn>;
// The frame's tree.
@group(0) @binding(20) var<storage, read> light_tree_nodes: array<LightTreeNode>;
@group(0) @binding(21) var<storage, read> light_tree_leaves: array<u32>;
@group(0) @binding(22) var<storage, read> light_tree_info: LightTreeInfo;
// A density batch, and the stream its rows name, and the meshes' ray rows.
@group(0) @binding(23) var<storage, read> pdf_header: RayStreamHeader;
@group(0) @binding(24) var<storage, read> pdf_queries: array<LightPdfQuery>;
@group(0) @binding(25) var<storage, read_write> densities: array<f32>;
@group(0) @binding(26) var<storage, read> stream_rays: array<SceneRay>;
@group(0) @binding(27) var<storage, read> stream_hits: array<SceneHit>;
@group(0) @binding(28) var<storage, read> ray_rows: array<RayInstance>;
// The triangles' records (the measurement's mean emission).
@group(0) @binding(29) var<storage, read> tri_records: array<LightRecord>;

// An emitter's bottom tree and transform; `found` false: no light there.
struct Placed {
    found: bool,
    tree: LightBottomTree,
    x: LightBottomTransform,
    shape: RayEmitterShape,
    two_sided: bool,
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
    return out;
}

// A triangle in the frame: its corners, its outside's unit normal (the side
// its vertex normals call outside), its area.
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

// The cosine at the light between its outside and the way back to `p` from
// `y`: what it emits toward `p` (a one-sided light's back: 0).
fn emitting_cosine(tri: FrameTriangle, two_sided: bool, toward_p: vec3<f32>) -> f32 {
    let c = dot(tri.normal, toward_p);
    return select(max(c, 0.0), abs(c), two_sided);
}

// A point on a triangle seen from `p`: uniform in the solid angle it
// subtends (Arvo 1995, in pbrt-v4's form) where that is well conditioned in
// f32, uniform by area elsewhere (pbrt-v4's switch: a solid angle under
// 3e-4 sr leaves the spherical construction to rounding, one over 6.22 sr
// is a receiver almost on the triangle's plane). By area the density in
// solid angle is `d^2 / (cos_l area)`, which grows without bound for a
// receiver beside the triangle (a ceiling beside a panel's side); in solid
// angle it is `1 / omega`, bounded by the triangle's extent.
const ARVO_PI: f32 = 3.14159265358979;
const SPHERICAL_FROM: f32 = 3e-4;
const SPHERICAL_TO: f32 = 6.22;

// The solid angle `tri` subtends at `p` (Van Oosterom and Strackee).
fn triangle_solid_angle(tri: FrameTriangle, p: vec3<f32>) -> f32 {
    let a = normalize(tri.corners[0] - p);
    let b = normalize(tri.corners[1] - p);
    let c = normalize(tri.corners[2] - p);
    return abs(2.0 * atan2(dot(a, cross(b, c)), 1.0 + dot(a, b) + dot(a, c) + dot(b, c)));
}

// Whether a point of `tri` is drawn by its solid angle `omega` at `p`.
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

// Barycentrics of a point of `tri` uniform in the solid angle it subtends
// at `p`, by `u` (pbrt-v4 `SampleSphericalTriangle`); `found` false where
// the triangle is degenerate seen from `p`.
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
    // The sub-triangle's area, then the point on the arc that gives it.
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
    // Where the direction meets the triangle's plane, as barycentrics.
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

// The density in solid angle at `p` of the point `y` of `tri`, `d` away,
// emitting `cos_l` toward `p`: as `emitter_draw` draws it.
fn point_density(tri: FrameTriangle, p: vec3<f32>, d: f32, cos_l: f32) -> f32 {
    let omega = triangle_solid_angle(tri, p);
    if by_solid_angle(omega) { return 1.0 / omega; }
    return d * d / (cos_l * tri.area);
}

// The bits a shape of `triangles` triangles needs for a triangle's index.
fn emitter_index_bits(triangles: u32) -> u32 {
    return select(32u - countLeadingZeros(triangles - 1u), 0u, triangles <= 1u);
}

// The word of the point of barycentrics `b` on triangle `t` of a shape of
// `triangles` triangles.
fn emitter_point_word(t: u32, b: vec3<f32>, triangles: u32) -> u32 {
    let k = emitter_index_bits(triangles);
    let m = (32u - k) / 2u;
    let steps = f32(1u << m);
    let s = b.y + b.z;
    let q = vec2<u32>(min(vec2<f32>(s * s, select(0.5, b.z / s, s > 0.0)) * steps, vec2<f32>(steps - 1.0)));
    return t | (q.x << k) | (q.y << (k + m));
}

// The triangle and barycentrics a word names (`t` past the shape's
// triangles: none).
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

@compute @workgroup_size(RAY_STREAM_GROUP)
fn emitter_draw(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= header.count { return; }
    // Not drawn: no surface is wanted for this row.
    resolve_hits[i] = SceneHit(0.0, 0u, 0u, 0u);
    drawn[i] = Drawn(0u, 0.0, 0.0, 0.0, 0.0, 0u);
    let chosen = samples[i];
    if light_id_sampler(chosen.light) != params.info.x { return; }
    let e = light_id_local(chosen.light);
    let q = queries[i];
    let p = placed(e);
    if !p.found { samples[i] = LightSample(vec3<f32>(0.0), 0.0, 0u, 0.0, 0u, 0u); return; }
    let at = light_query_is_at(q);
    var t: u32;
    var bottom: f32;
    if at {
        // The point the query names: the tree's probability of the emitter
        // (the choice pass's) times the bottom tree's of its triangle.
        t = emitter_point_of(light_query_at_point(q), p.shape.triangles).t;
        if t >= p.shape.triangles {
            samples[i] = LightSample(vec3<f32>(0.0), 0.0, 0u, 0.0, 0u, 0u);
            return;
        }
        bottom = light_bottom_probability(q, p.tree, p.x, t);
    } else {
        let c = light_bottom_choose(q, p.tree, p.x);
        if !c.found || c.record >= p.shape.triangles {
            samples[i] = LightSample(vec3<f32>(0.0), 0.0, 0u, 0.0, 0u, 0u);
            return;
        }
        t = c.record;
        bottom = c.probability;
    }
    let tri = frame_triangle(p, t);
    var word = light_query_at_point(q);
    if !at {
        let u = light_query_position_uniforms(q);
        var drawn_b: vec3<f32>;
        if by_solid_angle(triangle_solid_angle(tri, q.position)) {
            // (Degenerate seen from the point only where its solid angle is
            // below the switch's floor: no sample rather than another rule
            // than the density's.)
            let drawn_point = spherical_triangle_draw(tri, q.position, u);
            if !drawn_point.found {
                samples[i] = LightSample(vec3<f32>(0.0), 0.0, 0u, 0.0, 0u, 0u);
                return;
            }
            drawn_b = drawn_point.b;
        } else {
            let s = sqrt(u.x);
            drawn_b = vec3<f32>(1.0 - s, s * (1.0 - u.y), s * u.y);
        }
        word = emitter_point_word(t, drawn_b, p.shape.triangles);
    }
    // The point the word names: what is evaluated.
    let b = emitter_point_of(word, p.shape.triangles).b;
    let y = tri.corners[0] * b.x + tri.corners[1] * b.y + tri.corners[2] * b.z;
    let gap = y - q.position;
    let d = length(gap);
    let cos_l = emitting_cosine(tri, p.two_sided, -gap / max(d, 1e-30));
    if !(d > 0.0) || !(cos_l > 0.0) || !(tri.area > 0.0) || !light_query_faces(q, gap / d) {
        samples[i] = LightSample(vec3<f32>(0.0), 0.0, 0u, 0.0, 0u, 0u);
        return;
    }
    let L = gap / d;
    let density = point_density(tri, q.position, d, cos_l);
    drawn[i] = Drawn(scene_pack_unit(L), d, density, chosen.pdf * bottom, cos_l / (d * d), word);
    // The point as a hit of a ray from the query's point: its material's
    // emission at its finest detail (no width).
    resolve_rays[i] = SceneRay(q.position, d, L, scene_ray_cone(0.0, 0.0, RAY_MASK_ALL));
    resolve_hits[i] = scene_nearest(RESOLVE_TRACER, d, false, e, t, pack2x16unorm(b.yz));
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn emitter_finish(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= header.count { return; }
    let chosen = samples[i];
    if light_id_sampler(chosen.light) != params.info.x { return; }
    let w = drawn[i];
    let q = queries[i];
    let at = light_query_is_at(q);
    // (A drawn row the tree did not choose, or a point not drawn, was
    // cleared by `emitter_draw`; an "at" answer stands whatever the tree's
    // probability there.)
    if !(w.density > 0.0) || (!at && !(w.chosen > 0.0)) { return; }
    var emission = scene_surface_unpack(resolve_surfaces[i]).emissive;
    if params.info.z != 0u {
        // The shortcut: the triangle's mean luminance, grey.
        let hit = resolve_hits[i];
        let p = placed(light_id_local(chosen.light));
        let record = tri_records[p.tree.record_base + hit.b];
        let tri = frame_triangle(p, hit.b);
        let area = tri.area / light_bottom_area_scale(p.x);
        emission = vec3<f32>(record.power / max(area, 1e-30));
    }
    if at {
        samples[i] = light_sample_at(q, w.chosen, emission * w.measure, scene_unpack_unit(w.dir), w.distance, w.density);
        return;
    }
    samples[i] = light_sample_of(chosen.light, w.chosen, emission / w.density, scene_unpack_unit(w.dir), w.distance, w.density, w.point);
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn emitter_density(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= pdf_header.count { return; }
    let question = pdf_queries[i];
    let hit = stream_hits[question.row];
    if hit.t <= 0.0 || scene_hit_tracer(hit) != params.info.y || scene_hit_inside(hit) { return; }
    let row = scene_hit_payload(hit);
    if row >= arrayLength(&ray_rows) { return; }
    let slot = ray_rows[row].emitter;
    if slot == 0u { return; }
    let e = slot - 1u;
    let p = placed(e);
    if !p.found || hit.b >= p.shape.triangles { return; }
    let q = light_pdf_query_point(question);
    let tri = frame_triangle(p, hit.b);
    let bary = unpack2x16unorm(hit.c);
    let b = vec3<f32>(1.0 - bary.x - bary.y, bary);
    let y = tri.corners[0] * b.x + tri.corners[1] * b.y + tri.corners[2] * b.z;
    let gap = y - q.position;
    let d = length(gap);
    let cos_l = emitting_cosine(tri, p.two_sided, -gap / max(d, 1e-30));
    if !(d > 0.0) || !(cos_l > 0.0) || !(tri.area > 0.0) { return; }
    let top = light_tree_probability(q, light_tree_record(params.info.x, e));
    let bottom = light_bottom_probability(q, p.tree, p.x, hit.b);
    densities[i] = top * bottom * point_density(tri, q.position, d, cos_l);
}
