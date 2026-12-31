//!use shadow_atlas
//!use mesh_object_row
//!use mesh_instance_record
//!use scene_join_common
//!use mesh_instance_sets
// Draws the casters `sets_shadow.wgsl` listed for a face, straight from their
// records. Composed behind the depth materials
// (`helio_pass_gbuffer::depth_material`), which cut leaves and fences out.

// `sets_shadow.wgsl`'s `Faces`.
struct FaceJob {
    face: u32,
    gate: u32,
    triangles: u32,
    _pad: u32,
}

struct Faces {
    origin_hi: vec4<f32>,
    origin_lo: vec3<f32>,
    cells: u32,
    eye: vec3<f32>,
    faces: u32,
    _lists: array<vec4<u32>, 2>,
    each: array<FaceJob, 8>,
}

@group(0) @binding(0) var<uniform> params: Faces;
@group(0) @binding(1) var<storage, read> shadow_matrices: array<LightMatrix>;
@group(0) @binding(2) var<storage, read> sets: array<MeshSetRow>;
@group(0) @binding(3) var<storage, read> records: array<MeshInstanceRecord>;
@group(0) @binding(4) var<storage, read> entries: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> sections: array<StaticObjectRow>;
// By group: the corners of its box (`MeshSetProxy`).
@group(0) @binding(6) var<storage, read> proxies: array<array<vec4<f32>, 8>>;

struct SetShadowVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) material_id: u32,
}

@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    // Per-instance vertex data, offset by the draw's `first_instance` (`helio_mesh_api::draw_slots`).
    @location(15) slot: u32,
    // A box's draw has indices of its own: the corner.
    @builtin(vertex_index) corner: u32,
) -> SetShadowVertex {
    let entry = entries[slot];
    let s = sets[entry.y >> 11u];
    let m = mesh_set_object(s.object, params.origin_hi, params.origin_lo) * mesh_record_matrix(records[entry.x]);
    // A caster that stands for narrower ones left out is drawn larger, about its middle.
    // A box (`entry.w`) takes its corners, not the mesh's vertices.
    let boxed = entry.w != 0u;
    let own = select(position, proxies[s.group][corner & 7u].xyz, boxed);
    let at = mix((s.mesh_min + s.mesh_max) * 0.5, own, bitcast<f32>(entry.z));
    return SetShadowVertex(shadow_matrices[params.each[(entry.y >> 8u) & 7u].face].mat * (m * vec4<f32>(at, 1.0)),
        select(uv, vec2<f32>(0.0), boxed),
        sections[s.section_first + (entry.y & 255u)].material_slot);
}

@fragment
fn fs_main(input: SetShadowVertex) {
    reject_cutout(input.material_id, input.uv);
}
