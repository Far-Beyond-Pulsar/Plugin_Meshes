//!use mesh_draw_rows

// The meshes' selected draws: of this frame's culled draws (the G-buffer's,
// `CulledBatchFrameData::indirect`), every instance whose object is selected
// (`helio_frame_api::selection::OBJECT_SELECTED`, joined through
// `helio_mesh_api::STATIC_OBJECT_OWNERS`) becomes one draw of its own, for
// the selection mask. One invocation per culled draw: the work follows what
// is visible, and what is drawn after follows what is selected.

struct Params {
    // The most culled draws there can be (`ObjectBatchFrameData::all_draws`).
    draw_capacity: u32,
    // Room in `selected_draws`.
    out_capacity: u32,
    // Non-zero: `draw_count[count_word]` is the GPU's live count of culled draws.
    gpu_count: u32,
    count_word: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> draws: array<DrawIndexedIndirect>;
@group(0) @binding(2) var<storage, read> draw_count: array<u32>;
@group(0) @binding(3) var<storage, read> compacted_indices: array<u32>;
@group(0) @binding(4) var<storage, read> instances: array<GpuInstanceData>;
@group(0) @binding(5) var<storage, read> object_owners: array<u32>;
@group(0) @binding(6) var<storage, read> object_selected: array<u32>;
@group(0) @binding(7) var<storage, read_write> selected_draws: array<DrawIndexedIndirect>;
@group(0) @binding(8) var<storage, read_write> selected_count: array<atomic<u32>>;
// `helio_frame_api::selection::OBJECT_REMOTE_SELECTED`: another participant's color.
@group(0) @binding(9) var<storage, read> object_remote_selected: array<u32>;
// The mask value of each selected slot (1 local, else the remote color), for
// the drawer's vertex stage: written for the slots drawn, read only for them.
@group(0) @binding(10) var<storage, read_write> slot_value: array<u32>;

/// The mask value of the object behind instance slot `slot` (an index into
/// `compacted_indices`): 0 when it is not selected, 1 for the local
/// selection (which wins), else the remote participant's color.
fn slot_selected(slot: u32) -> u32 {
    if slot >= arrayLength(&compacted_indices) {
        return 0u;
    }
    let instance = compacted_indices[slot];
    if instance >= arrayLength(&instances) {
        return 0u;
    }
    let row = instances[instance].object_row;
    if row >= arrayLength(&object_owners) {
        return 0u;
    }
    let owner = object_owners[row];
    if owner == 0u {
        return 0u;
    }
    let index = owner - 1u;
    if index < arrayLength(&object_selected) && object_selected[index] != 0u {
        return 1u;
    }
    if index < arrayLength(&object_remote_selected) {
        return object_remote_selected[index];
    }
    return 0u;
}

@compute @workgroup_size(64)
fn cs_select(@builtin(global_invocation_id) gid: vec3<u32>) {
    var count = params.draw_capacity;
    if params.gpu_count != 0u && params.count_word < arrayLength(&draw_count) {
        count = min(count, draw_count[params.count_word]);
    }
    let d = gid.x;
    if d >= count || d >= arrayLength(&draws) {
        return;
    }
    let draw = draws[d];
    // No more instances than there are slots from the draw's first one: past
    // them `slot_selected` reads 0, and a garbage indirect count ends here.
    let slots = arrayLength(&compacted_indices);
    let drawn = min(draw.instance_count, slots - min(draw.first_instance, slots));
    for (var i = 0u; i < drawn; i = i + 1u) {
        let slot = draw.first_instance + i;
        let value = slot_selected(slot);
        if value == 0u {
            continue;
        }
        if slot < arrayLength(&slot_value) {
            slot_value[slot] = value;
        }
        let k = atomicAdd(&selected_count[0], 1u);
        if k < params.out_capacity {
            selected_draws[k] = DrawIndexedIndirect(
                draw.index_count,
                1u,
                draw.first_index,
                draw.base_vertex,
                slot,
            );
        }
    }
}
