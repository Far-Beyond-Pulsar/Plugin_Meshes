//!use shadow_atlas
//!use mesh_draw_rows
//!use mesh_skinning
//!use frame_ray_stream
//!use mesh_shadow_pages
// Shadow caster pass — depth-only, GPU-driven.
//
// Vertex shader projects world-space geometry into each light's clip space using
// the pre-computed shadow matrix for this face.  There is no fragment stage —
// the rasteriser writes depth automatically.
//
// Position-only transform, depth-write only. Both faces of every triangle
// cast: scene geometry is not closed (a wall or a roof is often one sheet,
// facing the sun as often as away from it), so a caster's winding says nothing
// about whether it blocks light. Self-shadowing is the receivers' bias
// (`shadow_receiver_position`, `shadow_receiver_depth`) and this pass's slope
// bias.

// ── Types ─────────────────────────────────────────────────────────────────────


// Which shadow atlas face is being rendered this pass.
// Addressed via dynamic uniform buffer offset — one 16-byte slot per face.
struct FaceIndex {
    value: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

// ── Bindings ──────────────────────────────────────────────────────────────────

// Pre-computed light-space view-projection matrices; one per shadow atlas face.
@group(0) @binding(0) var<storage, read> shadow_matrices: array<LightMatrix>;
// Per-instance world transforms for the entire scene.
@group(0) @binding(1) var<storage, read> instances:       array<GpuInstanceData>;
// Current face selection, updated each pass via dynamic offset into a pre-written buffer.
@group(0) @binding(2) var<uniform>       face:            FaceIndex;
// Coordinate-space transforms (current frame only — shadows have no velocity
// buffer to feed, so the previous-frame copy isn't needed here). Slot 0 is
// identity; a sublevel member casts a real shadow at its placed position by
// going through this, no separate shadow path required.
@group(0) @binding(3) var<storage, read> coordinate_spaces: array<mat4x4<f32>>;

@group(0) @binding(4) var<storage, read> face_dirty: array<u32>;
/// Per-face 8x8 page masks of the dynamic layer (two words per face; see
/// `face_pages` in `helio-pass-shadow-dirty/shaders/shadow_dirty.wgsl`).
@group(0) @binding(7) var<storage, read> face_pages: array<vec2<u32>>;

// The skin cache (`helio_mesh_api::SKIN_CACHE`, `mesh_skinning`).
@group(0) @binding(5) var<storage, read> skin_cache: array<SkinnedVertex>;
@group(0) @binding(6) var<storage, read> skin_cache_rows: array<SkinCacheRow>;

struct ShadowVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) material_id: u32,
}

// ── Vertex stage ──────────────────────────────────────────────────────────────

@vertex
fn vs_main(
    @location(0)             position: vec3<f32>,
    @location(1)             uv: vec2<f32>,
    @location(14)    pool_vertex: u32,
    // Per-instance vertex data, offset by the indirect draw's `first_instance`
    // on every backend (`helio_mesh_api::draw_slots`).
    @location(15)            slot:     u32,
) -> ShadowVertex {
    // `_pad0` is the dirty bit this layer is gated on (1 dynamic, 2 static); 0 draws unconditionally.
    if face._pad0 != 0u && (face_dirty[face.value] & face._pad0) == 0u { return ShadowVertex(vec4f(2,2,2,1), uv, 0u); }
    let inst  = instances[slot];
    let local_position = mesh_skinned_position(inst, position, pool_vertex);
    let space = coordinate_spaces[(inst.flags >> 8u) & 0xFFu];
    if face._pad0 == 1u {
        // Redrawing only the dirty pages of the dynamic layer: a caster whose
        // bounds touch none of them has nothing to add, and the rest of its
        // pixels already hold its depth.
        let center = (space * vec4f(inst.bounds.xyz, 1.0)).xyz;
        let radius = inst.bounds.w * max(length(space[0].xyz), max(length(space[1].xyz), length(space[2].xyz)));
        let touched = sphere_pages(shadow_matrices[face.value].mat, center, radius) & face_pages[face.value];
        if touched.x == 0u && touched.y == 0u { return ShadowVertex(vec4f(2, 2, 2, 1), uv, inst.material_id); }
    }
    let world = space * (inst.transform * vec4<f32>(local_position, 1.0));
    return ShadowVertex(shadow_matrices[face.value].mat * world, uv, inst.material_id);
}

@fragment
fn fs_main(input: ShadowVertex) {
    reject_cutout(input.material_id, input.uv);
}
