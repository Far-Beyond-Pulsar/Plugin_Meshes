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
//   bottom tree's descent (`light_bottom_choose`), a point on it uniform by
//   area, and the hit of the ray from the query's point to that point as a
//   row of a private stream: the meshes' hit programs then shade it as any
//   hit (`MeshHitSurfaces`), so the light's emission there is the
//   material's, textures included.
// - `emitter_finish`: each drawn row's sample: the emission at the point
//   over the point's solid-angle density and the choice's probability (the
//   tree's times the bottom tree's).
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
// its distance, its solid-angle density, the choice's probability.
struct Drawn {
    dir: u32,
    distance: f32,
    density: f32,
    chosen: f32,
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

@compute @workgroup_size(RAY_STREAM_GROUP)
fn emitter_draw(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= header.count { return; }
    // Not drawn: no surface is wanted for this row.
    resolve_hits[i] = SceneHit(0.0, 0u, 0u, 0u);
    drawn[i] = Drawn(0u, 0.0, 0.0, 0.0);
    let chosen = samples[i];
    if light_id_sampler(chosen.light) != params.info.x { return; }
    let e = light_id_local(chosen.light);
    let q = queries[i];
    let p = placed(e);
    if !p.found { samples[i] = LightSample(vec3<f32>(0.0), 0.0, 0u, 0.0, 0u, 0u); return; }
    let c = light_bottom_choose(q, p.tree, p.x);
    if !c.found || c.record >= p.shape.triangles {
        samples[i] = LightSample(vec3<f32>(0.0), 0.0, 0u, 0.0, 0u, 0u);
        return;
    }
    let tri = frame_triangle(p, c.record);
    let u = light_query_position_uniforms(q);
    let s = sqrt(u.x);
    let b = vec3<f32>(1.0 - s, s * (1.0 - u.y), s * u.y);
    let y = tri.corners[0] * b.x + tri.corners[1] * b.y + tri.corners[2] * b.z;
    let gap = y - q.position;
    let d = length(gap);
    let cos_l = emitting_cosine(tri, p.two_sided, -gap / max(d, 1e-30));
    if !(d > 0.0) || !(cos_l > 0.0) || !(tri.area > 0.0) || !light_query_faces(q, gap / d) {
        samples[i] = LightSample(vec3<f32>(0.0), 0.0, 0u, 0.0, 0u, 0u);
        return;
    }
    let L = gap / d;
    let density = d * d / (cos_l * tri.area);
    drawn[i] = Drawn(scene_pack_unit(L), d, density, chosen.pdf * c.probability);
    // The point as a hit of a ray from the query's point: its material's
    // emission at its finest detail (no width).
    resolve_rays[i] = SceneRay(q.position, d, L, scene_ray_cone(0.0, 0.0, RAY_MASK_ALL));
    resolve_hits[i] = scene_nearest(RESOLVE_TRACER, d, false, e, c.record, pack2x16unorm(b.yz));
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn emitter_finish(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= header.count { return; }
    let chosen = samples[i];
    if light_id_sampler(chosen.light) != params.info.x { return; }
    let w = drawn[i];
    if !(w.chosen > 0.0) || !(w.density > 0.0) { return; }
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
    let q = queries[i];
    samples[i] = light_sample_of(q, chosen.light, w.chosen, emission / w.density, scene_unpack_unit(w.dir), w.distance, w.density);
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
    densities[i] = top * bottom * d * d / (cos_l * tri.area);
}
