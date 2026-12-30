// The rows the meshes' scene join reads of a mesh instance, shared by every kernel that reads them
// (the object join, the owned geometry's templates), and where the row written for it stands.
// Comes after the shared join declarations (`ObjectTransform`, `object_relative`).

/// `meshes_component::MeshSectionDraw` (32 bytes).
struct Section {
    first_index: u32,
    index_count: u32,
    // The mesh's material slot (an index of its material rows).
    material_slot: u32,
    // The slot's name hashed (`meshes_component::material_key`), 0 for none.
    material_key: u32,
    // The section's local bounding sphere; a zero radius means the instance's.
    bounds: array<f32, 4>,
}

/// The local sphere `section` is culled by: its own (a tile's), or its `instance`'s.
fn section_sphere(section: Section, instance: array<f32, 4>) -> array<f32, 4> {
    if section.bounds[3] > 0.0 {
        return section.bounds;
    }
    return instance;
}

/// `helio_mats::instance::MaterialKeyComponent` (16 bytes): how draws with
/// the instance sort and group. `live` is 0 for no instance.
struct MaterialKey {
    material_class: u32,
    graph_hash_lo: u32,
    graph_hash_hi: u32,
    live: u32,
}

/// The position of a row in `space` (`instance_coordinate_space`). A world row is relative to the world
/// origin. A rigid frame's member is already relative to its frame, whose
/// matrix has the origin off, so nothing is taken off the row.
fn row_position(t: ObjectTransform, space: u32, origin_hi: vec4<f32>, origin_lo: vec4<f32>) -> vec3<f32> {
    if space != 0u {
        return object_position(t);
    }
    return object_relative(t, origin_hi, origin_lo);
}
