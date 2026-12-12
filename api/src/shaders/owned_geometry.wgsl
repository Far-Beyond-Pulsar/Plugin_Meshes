// The geometry an owner without an entity draws (`helio_mesh_api::OwnedGeometryRow`),
// sorted ascending by key, and the lookup of a row from the key of what the
// owner draws. The reader binds `owned_geometry: array<OwnedGeometry>`
// (`helio_mesh_api::OWNED_GEOMETRY`) and includes `mesh_impostor_ready`
// (`content_less`, the order of every key-sorted table).

// `helio_mesh_api::OwnedGeometryRow` (32 bytes).
struct OwnedGeometry {
    // The key of the mesh and materials, low word first.
    key: vec4<u32>,
    // The virtual-geometry asset's slot, or OWNED_NOT_READY.
    asset_slot: u32,
    // The first of `section_count` rows in `owned_geometry_sections`.
    section_first: u32,
    section_count: u32,
    lod_error_scale: f32,
}

// `asset_slot` of a row whose virtual-geometry asset is not resident.
const OWNED_NOT_READY: u32 = 0xffffffffu;
// No row.
const OWNED_NONE: u32 = 0xffffffffu;

// Index in `owned_geometry` of the row of `key`, or OWNED_NONE. A zero key
// names nothing.
fn owned_geometry_find(key: vec4<u32>) -> u32 {
    if all(key == vec4<u32>(0u)) {
        return OWNED_NONE;
    }
    let n = arrayLength(&owned_geometry);
    var low = 0u;
    var high = n;
    loop {
        if low >= high { break; }
        let mid = low + (high - low) / 2u;
        if content_less(owned_geometry[mid].key, key) {
            low = mid + 1u;
        } else {
            high = mid;
        }
    }
    if low < n && all(owned_geometry[low].key == key) {
        return low;
    }
    return OWNED_NONE;
}
