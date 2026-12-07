//!use helio_prelude
//!use mesh_draw_rows
//!use mesh_representation_rows
//!use mesh_representation

// Which instances the impostors draw in this view, as one indirect draw a
// slot: the instances of an impostor-ready mesh that the geometry cull skips
// here (the same `mesh_impostor_takes`) and whose bounds are in the frustum,
// counted, laid out by slot, then listed.

struct CullUniforms {
    frustum_planes: array<vec4<f32>, 6>,
    view_height: f32,
    switch_pixels: f32,
    slot_count: u32,
    // `ImpostorSwitch::dissolve_band`: the impostor also draws this far past
    // the switch, dissolving with the geometry.
    dissolve_band: f32,
}

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> cull: CullUniforms;
@group(0) @binding(2) var<storage, read> instances: array<GpuInstanceData>;
@group(0) @binding(3) var<storage, read> draw_calls: array<GpuDrawCall>;
@group(0) @binding(4) var<storage, read> representation: array<u32>;
@group(0) @binding(5) var<storage, read> coordinate_spaces: array<mat4x4<f32>>;
// Four words a slot: vertex count, instance count, first vertex, first
// instance.
@group(0) @binding(6) var<storage, read_write> args: array<atomic<u32>>;
// Instance indices, a slot's from its draw's first instance.
@group(0) @binding(7) var<storage, read_write> visible: array<u32>;
// The frame statistics (`helio_core::stats`).
@group(0) @binding(8) var<storage, read_write> stats: array<atomic<u32>>;

override STAT_INSTANCES: u32 = 0u;
override STAT_AS_GEOMETRY: u32 = 0u;
override STAT_FRUSTUM_CULLED: u32 = 0u;
override STAT_DISTANCE_CULLED: u32 = 0u;
// Metres past which no impostor draws (`impostors.draw_distance`); 0: no
// limit.
override IMPOSTOR_DRAW_DISTANCE: f32 = 0.0;

const NO_SLOT: u32 = 0xffffffffu;
// A box's twelve triangles.
const PROXY_VERTICES: u32 = 36u;

// What this view does with a mesh instance's row.
const CLASS_NONE: u32 = 0u; // no impostor is asked of it, or not its first row
const CLASS_DRAWN: u32 = 1u; // drawn from its atlas
const CLASS_AS_GEOMETRY: u32 = 2u; // ready, but wider on screen than the switch
const CLASS_FRUSTUM_CULLED: u32 = 3u; // ready, its bounds outside the frustum
const CLASS_PENDING: u32 = 4u; // asks for an impostor whose atlas is not ready
const CLASS_DISTANCE_CULLED: u32 = 5u; // ready, past the draw distance

struct ImpostorClass {
    kind: u32,
    // The atlas slot of a ready instance.
    slot: u32,
}

fn classify(index: u32) -> ImpostorClass {
    let inst = instances[index];
    if inst.object_row >= arrayLength(&representation) {
        return ImpostorClass(CLASS_NONE, NO_SLOT);
    }
    if (inst.flags & INSTANCE_FLAG_IMPOSTOR_READY) == 0u {
        if (inst.flags & INSTANCE_FLAG_IMPOSTOR) != 0u {
            return ImpostorClass(CLASS_PENDING, NO_SLOT);
        }
        return ImpostorClass(CLASS_NONE, NO_SLOT);
    }
    // One draw a mesh instance, from its first section's row.
    let bits = representation[inst.object_row];
    if (bits & REPRESENTATION_IMPOSTOR_FIRST) == 0u {
        return ImpostorClass(CLASS_NONE, NO_SLOT);
    }
    let slot = bits >> REPRESENTATION_SLOT_SHIFT;
    if slot >= cull.slot_count {
        return ImpostorClass(CLASS_NONE, NO_SLOT);
    }
    let space_id = instance_coordinate_space(inst.flags);
    if !helio_camera_sees_space(cameras[0], space_id) {
        return ImpostorClass(CLASS_NONE, NO_SLOT);
    }
    var center = inst.bounds.xyz;
    if space_id != 0u {
        center = (coordinate_spaces[space_id] * vec4<f32>(center, 1.0)).xyz;
    }
    for (var i = 0u; i < 6u; i++) {
        let plane = cull.frustum_planes[i];
        if dot(plane.xyz, center) + plane.w + inst.bounds.w < 0.0 {
            return ImpostorClass(CLASS_FRUSTUM_CULLED, slot);
        }
    }
    let reach = distance(center, cameras[0].position_near.xyz);
    if !mesh_impostor_draws_at(cameras[0], inst.bounds.w, reach,
        cull.view_height, cull.switch_pixels, cull.dissolve_band) {
        return ImpostorClass(CLASS_AS_GEOMETRY, slot);
    }
    if IMPOSTOR_DRAW_DISTANCE > 0.0 && reach - inst.bounds.w > IMPOSTOR_DRAW_DISTANCE {
        return ImpostorClass(CLASS_DISTANCE_CULLED, slot);
    }
    return ImpostorClass(CLASS_DRAWN, slot);
}

// The slot instance `index` draws with in this view, or NO_SLOT.
fn slot_of(index: u32) -> u32 {
    let class_ = classify(index);
    if class_.kind != CLASS_DRAWN {
        return NO_SLOT;
    }
    return class_.slot;
}

@compute @workgroup_size(64)
fn cs_count(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if wg.x >= arrayLength(&draw_calls) {
        return;
    }
    let group = draw_calls[wg.x];
    var as_geometry = 0u;
    var culled = 0u;
    var far = 0u;
    for (var i = lid.x; i < group.instance_count; i += 64u) {
        let class_ = classify(group.first_instance + i);
        if class_.kind == CLASS_DRAWN {
            atomicAdd(&args[class_.slot * 4u + 1u], 1u);
        } else if class_.kind == CLASS_AS_GEOMETRY {
            as_geometry += 1u;
        } else if class_.kind == CLASS_FRUSTUM_CULLED {
            culled += 1u;
        } else if class_.kind == CLASS_DISTANCE_CULLED {
            far += 1u;
        }
    }
    if as_geometry != 0u {
        atomicAdd(&stats[STAT_AS_GEOMETRY], as_geometry);
    }
    if culled != 0u {
        atomicAdd(&stats[STAT_FRUSTUM_CULLED], culled);
    }
    if far != 0u {
        atomicAdd(&stats[STAT_DISTANCE_CULLED], far);
    }
}

// One invocation: lay the slots' lists end to end and reset the counts.
@compute @workgroup_size(1)
fn cs_layout() {
    var first = 0u;
    for (var slot = 0u; slot < cull.slot_count; slot++) {
        let count = atomicLoad(&args[slot * 4u + 1u]);
        atomicStore(&args[slot * 4u], PROXY_VERTICES);
        atomicStore(&args[slot * 4u + 1u], 0u);
        atomicStore(&args[slot * 4u + 2u], 0u);
        atomicStore(&args[slot * 4u + 3u], first);
        first += count;
    }
    atomicAdd(&stats[STAT_INSTANCES], first);
}

@compute @workgroup_size(64)
fn cs_list(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if wg.x >= arrayLength(&draw_calls) {
        return;
    }
    let group = draw_calls[wg.x];
    for (var i = lid.x; i < group.instance_count; i += 64u) {
        let index = group.first_instance + i;
        let slot = slot_of(index);
        if slot != NO_SLOT {
            let at = atomicLoad(&args[slot * 4u + 3u]) + atomicAdd(&args[slot * 4u + 1u], 1u);
            if at < arrayLength(&visible) {
                visible[at] = index;
            }
        }
    }
}
