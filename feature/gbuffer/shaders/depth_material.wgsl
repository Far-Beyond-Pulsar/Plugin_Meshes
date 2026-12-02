enable wgpu_binding_array;
//!use material_row
//!use specular_aa
//!use material_surface
//!use texture_demand
//!use frame_surface

// The material table for cut-out-aware depth drawers (shadow casters): the
// materials' bindings (group 1, the G-buffer's layout) and the cut-out test
// (`material_cut_out`, the materials' snippet). The drawer appends its own
// geometry program.

@group(1) @binding(0) var<storage, read>    materials:          array<GpuMaterial>;
@group(1) @binding(1) var<storage, read>    material_textures:  array<MaterialTextureData>;
@group(1) @binding(2) var                   scene_sampler:      sampler;
@group(1) @binding(3) var                   scene_textures:     binding_array<texture_2d<f32>, 256>;
// A shadow pass records no texture demand: the camera's own feedback pass
// measures what the camera sees, and a shadow cascade's texel density is not
// the camera's (`texture_demand.wgsl`; the notes here are empty).

fn reject_cutout(material_id: u32, uv: vec2<f32>) {
    if material_cut_out(material_id, uv) { discard; }
}
