//!use helio_prelude
//!use mesh_draw_rows

// How wide each atlas is drawn on screen this frame: the demand the host
// streams atlas resolutions by. Reads the drawers' own lists (the object
// batch's and every offered source's), one invocation a band and slot, a
// bounded share of each list a frame so that a long list is covered over
// several frames.

struct DemandUniforms {
    view_height: f32,
    slot_count: u32,
    bands: u32,
    // Which share of the long lists this frame reads.
    phase: u32,
}

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> demand: DemandUniforms;
@group(0) @binding(2) var<storage, read> instances: array<GpuInstanceData>;
@group(0) @binding(3) var<storage, read> visible: array<u32>;
// The drawers' indirect draws, four words each.
@group(0) @binding(4) var<storage, read> args: array<u32>;
@group(0) @binding(5) var<storage, read> coordinate_spaces: array<mat4x4<f32>>;
// By slot: one more than the widest drawn, in pixels; 0: not drawn.
@group(0) @binding(6) var<storage, read_write> widest: array<atomic<u32>>;

// `helio_mesh_api::IMPOSTOR_MAX_SLOTS`: a band's draws follow the one before.
const DEMAND_MAX_SLOTS: u32 = 1024u;
// Entries of a list one frame reads.
const DEMAND_SAMPLES: u32 = 64u;

@compute @workgroup_size(64)
fn cs_demand(@builtin(global_invocation_id) id: vec3<u32>) {
    let entry = id.x;
    if demand.slot_count == 0u || entry >= demand.bands * demand.slot_count {
        return;
    }
    let slot = entry % demand.slot_count;
    let at = (entry / demand.slot_count * DEMAND_MAX_SLOTS + slot) * 4u;
    if at + 3u >= arrayLength(&args) {
        return;
    }
    let count = args[at + 1u];
    if count == 0u {
        return;
    }
    let first = args[at + 3u];
    let camera = cameras[0];
    var start = 0u;
    if count > DEMAND_SAMPLES {
        start = (demand.phase % ((count - 1u) / DEMAND_SAMPLES + 1u)) * DEMAND_SAMPLES;
    }
    var most = 0.0;
    for (var i = 0u; i < min(count, DEMAND_SAMPLES); i++) {
        let listed = first + (start + i) % count;
        if listed >= arrayLength(&visible) {
            continue;
        }
        let index = visible[listed];
        if index >= arrayLength(&instances) {
            continue;
        }
        let inst = instances[index];
        let space_id = instance_coordinate_space(inst.flags);
        var center = inst.bounds.xyz;
        if space_id != 0u {
            center = (coordinate_spaces[space_id] * vec4<f32>(center, 1.0)).xyz;
        }
        let radius = inst.bounds.w;
        // An orthographic view's distance does not matter; the nearest part of
        // the sphere is what is sampled finest.
        var reach = 1.0;
        if camera.proj[3][3] == 0.0 {
            reach = max(distance(center, camera.position_near.xyz) - radius, 0.25 * radius);
        }
        most = max(most, radius * abs(camera.proj[1][1]) * demand.view_height / max(reach, 1e-6));
    }
    if most > 0.0 {
        atomicMax(&widest[slot], u32(min(most, 1000000.0)) + 1u);
    }
}
