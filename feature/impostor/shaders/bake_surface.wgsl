enable wgpu_binding_array;
//!use material_bin_layout
//!use material_dispatch
//!use frame_surface
//!use specular_aa
//!use material_row
//!use material_surface
//!use texture_demand
//!use scene_texture_table
//!use material_gradients

// The surfaces of an impostor bake's hits (helio-pass-impostor `BAKE_KERNEL`):
// each hit's material evaluated as the G-buffer's drawers evaluate it. A
// kernel of the materials' compute evaluation (`helio_mats::compute`), which
// composes a class's template and a graph after it and lowers the whole to
// explicit gradients: the CPU gives each hit how far its UVs move across its
// share of the view, and textures are read at that level. The reads are noted
// in the bake's own demand buffer, so it knows which levels it needed.

struct BakeHeader {
    // How many points this layer holds.
    count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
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
    // 0 where the material has no surface there: the ray goes on.
    opaque: u32,
    normal: vec3<f32>,
    roughness: f32,
    metallic: f32,
    transmission: f32,
    // The radiance it gives off: rg, then b, as half floats; beside b, the
    // material's own occlusion (`SurfaceData::ao`).
    emissive: vec2<u32>,
    // What the light it lets through has over `albedo` times `transmission`: zero
    // unless the material gives that light a colour of its own.
    through_shift: vec3<f32>,
    // `transmission` times the share of that light that follows its direction.
    directional: f32,
}

@group(0) @binding(0) var<storage, read> bake_header: BakeHeader;
@group(0) @binding(1) var<storage, read> bake_points: array<BakePoint>;
@group(0) @binding(2) var<storage, read_write> bake_results: array<BakeResult>;

// Group 1: the material table, as every drawer binds it.
@group(1) @binding(0) var<storage, read> materials: array<GpuMaterial>;
@group(1) @binding(1) var<storage, read> material_textures: array<MaterialTextureData>;
//!declare scene_texture_table(1, 2)
//!declare texture_demand(1, 2)

// Far enough along the view that a material that looks at the eye sees the
// orthographic view it is baked in.
const BAKE_EYE_DISTANCE: f32 = 10000.0;
// The largest finite half float.
const MAX_HALF: f32 = 65504.0;
// What the atlas can hold (`helio_impostor_format::TRANSMISSION_SCALE`).
const MAX_TRANSMISSION: f32 = 8.0;

@compute @workgroup_size(64)
fn impostor_bake_surface(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let dispatched = material_dispatch_point(group, lane);
    let i = dispatched.index;
    if i == MATERIAL_POINT_NONE { return; }
    if !dispatched.binned && (i >= bake_header.count || i >= arrayLength(&bake_points)) { return; }
    let point = bake_points[i];
    material_duv_dx = point.duv_dx;
    material_duv_dy = point.duv_dy;
    // The atlas keeps the spread of its samples' normals; the material's
    // roughness is not widened for them a second time.
    material_dn_dx = vec3<f32>(0.0);
    material_dn_dy = vec3<f32>(0.0);
    var tangent = point.tangent.xyz;
    let along = tangent - dot(tangent, point.normal) * point.normal;
    if dot(along, along) < 1e-10 {
        tangent = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(point.normal.x) > 0.9);
    }
    let material = material_at(point.material);
    let material_tex = material_texture_data(material, point.material);
    material_vertex_color = point.color;
    let surface = radiant_eval_surface(material, material_tex, MaterialInput(
        vec4<f32>(0.0), point.position, point.normal, tangent, point.tangent.w, point.uv, point.uv,
        point.position - point.direction * BAKE_EYE_DISTANCE, 0u,
    ));
    var normal = surface.normal;
    // A mapped normal turned away from the view is the hit's own.
    if dot(normal, point.direction) >= 0.0 {
        normal = point.normal;
    }
    // The raster's cut-out test.
    let opaque = surface.alpha > 0.001 && surface.alpha >= material_tex.params.z;
    let thin = (surface.flags & SURFACE_FLAG_TWO_SIDED) != 0u;
    var transmission = select(0.0, material_transmission(material), thin);
    // A graph's own colour of the light through, point by point (a berry on a leaf's sheet lets
    // little through): its brightness is the texel's transmission, what its hue has over the
    // colour's goes into the atlas's tint (`Texel::through_shift`).
    let of_colour = surface_transmission_bound(surface.albedo.rgb, material_transmitted(material, surface.albedo.rgb));
    var through_shift = vec3<f32>(0.0);
    if thin && any(abs(surface.subsurface_color - of_colour) > vec3<f32>(1e-5)) {
        let luma = vec3<f32>(0.2126, 0.7152, 0.0722);
        transmission = clamp(dot(surface.subsurface_color, luma) / max(dot(surface.albedo.rgb, luma), 1e-4), 0.0, MAX_TRANSMISSION);
        through_shift = surface.subsurface_color - surface.albedo.rgb * transmission;
    }
    let emissive = clamp(surface.emissive, vec3<f32>(0.0), vec3<f32>(MAX_HALF));
    bake_results[i] = BakeResult(
        surface.albedo.rgb, select(0u, 1u, opaque), normal, surface.roughness,
        surface.metallic, transmission,
        vec2<u32>(pack2x16float(emissive.rg), pack2x16float(vec2<f32>(emissive.b, clamp(surface.ao, 0.0, 1.0)))),
        through_shift, transmission * surface_transmission_directional(surface),
    );
}
