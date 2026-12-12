// The object-row templates of the owned geometry (`helio_mesh_api::OWNED_GEOMETRY_SECTIONS`): one
// thread a (holder, section) job. A holder is a mesh instance no owner places, so the object join
// writes no row for it and nothing draws it; this writes the row it would have, with an identity
// placement, from the same inputs the join reads: the section's range of the shared pools, its
// material's row of the materials' table and the key the draw sorts by. An owner copies a template
// per plant and sets the placement, the normal matrix and the bounds.
// `Handle`, `Section`, `MaterialKey` and `StaticObjectRow`: prepended.

// One section of one holder, and the row of `out` it is written to.
struct OwnedJob {
    // The holder's mesh instance row (its entity index in the handle tables).
    holder: u32,
    section: u32,
    slot: u32,
    _pad: u32,
}

struct OwnedUniforms {
    jobs: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> u: OwnedUniforms;
@group(0) @binding(1) var<storage, read> jobs: array<OwnedJob>;
@group(0) @binding(2) var<storage, read> vertex_handles: array<Handle>;
@group(0) @binding(3) var<storage, read> index_handles: array<Handle>;
@group(0) @binding(4) var<storage, read> section_handles: array<Handle>;
@group(0) @binding(5) var<storage, read> sections: array<Section>;
@group(0) @binding(6) var<storage, read> material_row_handles: array<Handle>;
@group(0) @binding(7) var<storage, read> material_rows: array<u32>;
@group(0) @binding(8) var<storage, read> material_keys: array<MaterialKey>;
@group(0) @binding(9) var<storage, read> mesh_flags: array<u32>;
@group(0) @binding(10) var<storage, read> mesh_bounds: array<array<f32, 4>>;
@group(0) @binding(11) var<storage, read_write> out: array<StaticObjectRow>;

@compute @workgroup_size(64)
fn cs_owned_sections(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if j >= u.jobs || j >= arrayLength(&jobs) {
        return;
    }
    let job = jobs[j];
    let row = job.holder;
    if job.slot >= arrayLength(&out) || row >= arrayLength(&section_handles)
        || row >= arrayLength(&vertex_handles) || row >= arrayLength(&index_handles)
        || row >= arrayLength(&material_row_handles) {
        return;
    }
    let draws = section_handles[row];
    let vertices = vertex_handles[row];
    let indices = index_handles[row];
    if job.section >= draws.count || vertices.count == 0u || indices.count == 0u {
        return;
    }
    let pool_slot = draws.offset + job.section;
    if pool_slot >= arrayLength(&sections) {
        return;
    }
    let section = sections[pool_slot];
    let materials = material_row_handles[row];
    if section.material_slot >= materials.count
        || materials.offset + section.material_slot >= arrayLength(&material_rows) {
        return;
    }
    let material_row = material_rows[materials.offset + section.material_slot];
    if material_row >= arrayLength(&material_keys) {
        return;
    }
    let key = material_keys[material_row];
    if key.live == 0u {
        return;
    }
    var flags = 0u;
    if row < arrayLength(&mesh_flags) {
        flags = mesh_flags[row];
    }
    var local = array<f32, 4>(0.0, 0.0, 0.0, 0.5);
    if row < arrayLength(&mesh_bounds) {
        local = mesh_bounds[row];
    }
    let identity = array<array<f32, 4>, 4>(
        array<f32, 4>(1.0, 0.0, 0.0, 0.0),
        array<f32, 4>(0.0, 1.0, 0.0, 0.0),
        array<f32, 4>(0.0, 0.0, 1.0, 0.0),
        array<f32, 4>(0.0, 0.0, 0.0, 1.0),
    );
    // Live: a row's generation is never zero.
    out[job.slot] = StaticObjectRow(
        row,
        1u,
        material_row,
        1u,
        identity,
        identity,
        array<array<f32, 4>, 3>(
            array<f32, 4>(1.0, 0.0, 0.0, 0.0),
            array<f32, 4>(0.0, 1.0, 0.0, 0.0),
            array<f32, 4>(0.0, 0.0, 1.0, 0.0),
        ),
        local,
        section.index_count,
        indices.offset + section.first_index,
        i32(vertices.offset),
        key.material_class,
        key.graph_hash_lo,
        key.graph_hash_hi,
        flags,
        job.section,
    );
}
