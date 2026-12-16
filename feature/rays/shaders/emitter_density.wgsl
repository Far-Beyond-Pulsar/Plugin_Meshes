//!use frame_ray_stream
//!use frame_hash
//!use frame_light_samples
//!use frame_light_records
//!use frame_light_tree
//!use frame_light_bottom
//!use mesh_ray_rows
//!use mesh_vertex_decode
//!use mesh_emitter_math

// Emitter density queries (`helio_pass_mesh_rays::emitters::EmitterDensityPass`):
// solid-angle density of rays hitting an emitting mesh triangle.

struct Params {
    info: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> emitters: array<RayEmitter>;
@group(0) @binding(2) var<storage, read> shapes: array<RayEmitterShape>;
@group(0) @binding(3) var<storage, read> trees: array<EmitterTree>;
@group(0) @binding(4) var<storage, read> bottom_infos: array<u32>;
@group(0) @binding(5) var<storage, read> light_bottom_nodes: array<LightTreeNode>;
@group(0) @binding(6) var<storage, read> light_bottom_leaves: array<u32>;
@group(0) @binding(7) var<storage, read> vertices: array<u32>;
@group(0) @binding(8) var<storage, read> indices: array<u32>;
@group(0) @binding(9) var<storage, read> light_tree_nodes: array<LightTreeNode>;
@group(0) @binding(10) var<storage, read> light_tree_leaves: array<u32>;
@group(0) @binding(11) var<storage, read> light_tree_info: LightTreeInfo;
@group(0) @binding(12) var<storage, read> pdf_header: RayStreamHeader;
@group(0) @binding(13) var<storage, read> pdf_queries: array<LightPdfQuery>;
@group(0) @binding(14) var<storage, read_write> densities: array<f32>;
@group(0) @binding(15) var<storage, read> stream_hits: array<SceneHit>;
@group(0) @binding(16) var<storage, read> ray_rows: array<RayInstance>;

@compute @workgroup_size(RAY_STREAM_GROUP)
fn emitter_density(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = ray_stream_row(id);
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
