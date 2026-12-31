//!use mesh_draw_rows

// The meshes' selected draws, each selected instance one draw of its own for
// the selection mask (`helio_frame_api::selection::OBJECT_SELECTED`, joined
// through `helio_mesh_api::STATIC_OBJECT_OWNERS`). Two entry points fill one
// list:
//
// - `cs_select`: of this frame's culled draws (the G-buffer's,
//   `CulledBatchFrameData::indirect`), the instances only the classic drawers
//   draw.
// - `cs_select_left_out`: the instances virtual geometry draws and those with a
//   ready impostor, from the batch's groups: the cull leaves them out where the
//   other representation draws them, and the outline must not depend on it.
//
// Both run one workgroup per group, whose lanes share its instances: a crowd
// is one group of thousands.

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
@group(0) @binding(7) var<storage, read_write> draws_out: array<DrawIndexedIndirect>;
@group(0) @binding(8) var<storage, read_write> selected_count: array<atomic<u32>>;
// `helio_frame_api::selection::OBJECT_REMOTE_SELECTED`: another participant's color.
@group(0) @binding(9) var<storage, read> object_remote_selected: array<u32>;
// Per selected draw, its instance and mask value (1 local, else the remote
// color), for the drawer's vertex stage: the draw's `first_instance` is its row.
@group(0) @binding(10) var<storage, read_write> selected: array<vec2<u32>>;
// The batch's draw groups (`ObjectBatchFrameData::draw_calls`).
@group(0) @binding(11) var<storage, read> groups: array<GpuDrawCall>;

/// The mask value of the object behind `instance`: 0 when it is not selected, 1
/// for the local selection (which wins), else the remote participant's color.
fn instance_selected(instance: u32) -> u32 {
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

// Whether the cull may leave the instance out for another representation.
fn may_be_left_out(instance: u32) -> bool {
    return (instances[instance].flags & (INSTANCE_FLAG_IMPOSTOR_READY | INSTANCE_FLAG_CLASSIC_SUPPRESSED)) != 0u;
}

fn add_draw(instance: u32, value: u32, index_count: u32, first_index: u32, base_vertex: i32) {
    let k = atomicAdd(&selected_count[0], 1u);
    if k < params.out_capacity && k < arrayLength(&selected) {
        selected[k] = vec2<u32>(instance, value);
        draws_out[k] = DrawIndexedIndirect(index_count, 1u, first_index, base_vertex, k);
    }
}

@compute @workgroup_size(64)
fn cs_select(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    var count = params.draw_capacity;
    if params.gpu_count != 0u && params.count_word < arrayLength(&draw_count) {
        count = min(count, draw_count[params.count_word]);
    }
    let d = wg.x;
    if d >= count || d >= arrayLength(&draws) {
        return;
    }
    let draw = draws[d];
    // No more instances than there are slots from the draw's first one: a
    // garbage indirect count ends here.
    let slots = arrayLength(&compacted_indices);
    let drawn = min(draw.instance_count, slots - min(draw.first_instance, slots));
    for (var i = lid.x; i < drawn; i += 64u) {
        let instance = compacted_indices[draw.first_instance + i];
        if instance >= arrayLength(&instances) || may_be_left_out(instance) {
            continue;
        }
        let value = instance_selected(instance);
        if value != 0u {
            add_draw(instance, value, draw.index_count, draw.first_index, draw.base_vertex);
        }
    }
}

@compute @workgroup_size(64)
fn cs_select_left_out(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if wg.x >= params.draw_capacity || wg.x >= arrayLength(&groups) {
        return;
    }
    let group = groups[wg.x];
    let slots = arrayLength(&instances);
    let drawn = min(group.instance_count, slots - min(group.first_instance, slots));
    for (var i = lid.x; i < drawn; i += 64u) {
        let instance = group.first_instance + i;
        if !may_be_left_out(instance) {
            continue;
        }
        let value = instance_selected(instance);
        if value != 0u {
            add_draw(instance, value, group.index_count, group.first_index, group.vertex_offset);
        }
    }
}
