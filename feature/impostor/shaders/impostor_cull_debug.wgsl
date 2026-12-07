//!use shadow_atlas
//!use mesh_frustum
//!use mesh_shadow_proxy_rule
//!use mesh_traced_shadows

// The instance box views' listing (cull result, residency, shadow casters),
// appended after the impostor cull (`impostor_cull.wgsl`), whose
// classification it lists: one box an instance that is asked for an impostor.

struct BoxParams {
    // The debug view, `VIEW_*`.
    view: u32,
    // The shadow rule's inputs, as the mesh shadow drawer's cull has them:
    // the view's height, the proxies' switch and slots.
    view_height: f32,
    switch_pixels: f32,
    slots: u32,
    // The nearest distance a receiver reads each sun cascade at.
    receivers: vec4<f32>,
    // 1 while casters are traced against the sun.
    traced: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(1) @binding(0) var<uniform> box_params: BoxParams;
// `DrawIndirectArgs` of the boxes.
@group(1) @binding(1) var<storage, read_write> box_args: array<atomic<u32>>;
// Per box: the instance, and what the view shows of it.
@group(1) @binding(2) var<storage, read_write> boxes: array<vec2<u32>>;
@group(1) @binding(3) var<storage, read> shadow_matrices: array<LightMatrix>;
@group(1) @binding(4) var<storage, read> proxy_texels: array<u32>;

// `helio_pass_impostor::views`.
const VIEW_SHADOW_CASTERS: u32 = 147u;
const SHADOW_OUTSIDE: u32 = 1u;
const SHADOW_GEOMETRY: u32 = 2u;
const SHADOW_PROXY: u32 = 3u;
const SHADOW_TRACED: u32 = 4u;
// Geometry in nearer cascades, a proxy from cascade `n` on: 4 + n.
const SHADOW_MIXED: u32 = 4u;

// How the sun's cascades draw instance `index`.
fn shadow_use(index: u32) -> u32 {
    let inst = instances[index];
    let space = coordinate_spaces[instance_coordinate_space(inst.flags)];
    let center = (space * vec4<f32>(inst.bounds.xyz, 1.0)).xyz;
    let radius = inst.bounds.w * max(length(space[0].xyz), max(length(space[1].xyz), length(space[2].xyz)));
    var bits = 0u;
    if inst.object_row < arrayLength(&representation) {
        bits = representation[inst.object_row];
    }
    var slot = MESH_NO_PROXY;
    // The proxies are taken from the static casters' list.
    if box_params.slots != 0u && (inst.flags & INSTANCE_FLAG_MOVABLE) == 0u {
        slot = mesh_proxy_slot(inst.flags, bits, box_params.slots);
    }
    let atlas_slot = bits >> REPRESENTATION_SLOT_SHIFT;
    if box_params.traced != 0u && atlas_slot < arrayLength(&proxy_texels)
        && mesh_traced_caster(inst.flags, bits, radius, proxy_texels[atlas_slot]) {
        return SHADOW_TRACED;
    }
    var geometry = 0u;
    var proxy = 0u;
    var first_proxy = 3u;
    for (var face = 0u; face < arrayLength(&shadow_matrices); face++) {
        let m = shadow_matrices[face].mat;
        let cascade = face % 6u;
        // The sun's cascades: written orthographic faces.
        if cascade > 3u || abs(m[3][3]) < 0.5 || dot(m[0].xyz, m[0].xyz) < 1e-20
            || dot(vec3<f32>(m[0][3], m[1][3], m[2][3]), vec3<f32>(m[0][3], m[1][3], m[2][3])) > 1e-12 {
            continue;
        }
        if !sphere_vs_frustum(center, radius, extract_frustum_planes(m)) {
            continue;
        }
        if slot != MESH_NO_PROXY && mesh_proxy_face_takes(cameras[0], m, shadow_texel_world(face, vec3<f32>(0.0)),
            radius, box_params.receivers[cascade], box_params.view_height, box_params.switch_pixels,
            proxy_texels[slot]) {
            proxy += 1u;
            first_proxy = min(first_proxy, cascade);
        } else {
            geometry += 1u;
        }
    }
    if proxy == 0u {
        return select(SHADOW_GEOMETRY, SHADOW_OUTSIDE, geometry == 0u);
    }
    if geometry == 0u {
        return SHADOW_PROXY;
    }
    return SHADOW_MIXED + max(first_proxy, 1u);
}

@compute @workgroup_size(64)
fn cs_boxes(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if wg.x >= arrayLength(&draw_calls) {
        return;
    }
    let group = draw_calls[wg.x];
    for (var i = lid.x; i < group.instance_count; i += 64u) {
        let index = group.first_instance + i;
        let class_ = classify(index);
        if class_.kind == CLASS_NONE {
            continue;
        }
        var shown = class_.kind | (class_.slot << 8u);
        if box_params.view == VIEW_SHADOW_CASTERS {
            shown = shadow_use(index);
        }
        let at = atomicAdd(&box_args[1], 1u);
        if at < arrayLength(&boxes) {
            boxes[at] = vec2<u32>(index, shown);
        }
    }
}
