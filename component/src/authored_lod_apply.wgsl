struct Selection {
    level_index: u32,
    valid: u32,
    mesh_asset: array<u32, 4>,
    camera_distance: f32,
}

// `sections` rows: the level's own, then one per material of it (the union of
// that material's index range).
struct AssetGeometry {
    mesh_asset: array<u32, 4>,
    vertex_offset: u32,
    index_offset: u32,
    section_offset: u32,
    section_count: u32,
    group_offset: u32,
    // 0 when the level cannot be matched by material.
    group_count: u32,
    _pad0: u32,
    _pad1: u32,
    bounds_local: vec4<f32>,
}

struct LodSection {
    first_index: u32,
    index_count: u32,
    material_key: u32,
}

// `StaticObjectRow` and the base mesh's `Section`: prepended
// (`helio_mesh_api::OBJECT_ROW_SNIPPET`, `helio_mesh_api::MESH_JOIN_ROWS_SNIPPET`).

struct Uniforms {
    object_rows: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> objects: array<StaticObjectRow>;
@group(0) @binding(2) var<storage, read> owners: array<Owner>;
@group(0) @binding(3) var<storage, read> section_handles: array<Handle>;
@group(0) @binding(4) var<storage, read> selections: array<Selection>;
@group(0) @binding(5) var<storage, read> assets: array<AssetGeometry>;
@group(0) @binding(6) var<storage, read> sections: array<LodSection>;
// The base meshes' sections; an object row is at its section's slot.
@group(0) @binding(7) var<storage, read> base_sections: array<Section>;

const NO_SECTION: u32 = 0xffffffffu;

fn less_id(left: array<u32, 4>, right: array<u32, 4>) -> bool {
    var word = 4u;
    loop {
        if word == 0u { break; }
        word -= 1u;
        if left[word] < right[word] { return true; }
        if left[word] > right[word] { return false; }
    }
    return false;
}

fn equal_id(left: array<u32, 4>, right: array<u32, 4>) -> bool {
    return left[0] == right[0] && left[1] == right[1]
        && left[2] == right[2] && left[3] == right[3];
}

fn find_asset(id: array<u32, 4>) -> u32 {
    var low = 0u;
    var high = arrayLength(&assets);
    loop {
        if low >= high { break; }
        let mid = low + (high - low) / 2u;
        if less_id(assets[mid].mesh_asset, id) {
            low = mid + 1u;
        } else {
            high = mid;
        }
    }
    if low < arrayLength(&assets) && equal_id(assets[low].mesh_asset, id) {
        return low;
    }
    return 0xffffffffu;
}

// The first of the base mesh's sections that draws with `key`.
fn first_base_section(range: Handle, key: u32) -> u32 {
    for (var s = 0u; s < range.count; s += 1u) {
        let slot = range.offset + s;
        if slot >= arrayLength(&base_sections) {
            break;
        }
        if base_sections[slot].material_key == key {
            return slot;
        }
    }
    return NO_SECTION;
}

// Whether every material of the level is one the base mesh draws.
fn matches_by_material(asset: AssetGeometry, range: Handle) -> bool {
    if asset.group_count == 0u || asset.group_offset + asset.group_count > arrayLength(&sections) {
        return false;
    }
    for (var g = 0u; g < asset.group_count; g += 1u) {
        if first_base_section(range, sections[asset.group_offset + g].material_key) == NO_SECTION {
            return false;
        }
    }
    return true;
}

@compute @workgroup_size(64)
fn cs_apply_authored_lod(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row_index = gid.x;
    if row_index >= u.object_rows || row_index >= arrayLength(&objects) {
        return;
    }
    var object = objects[row_index];
    if object.mesh_generation == 0u || object.mesh_slot >= arrayLength(&owners) {
        return;
    }
    let owner = owners[object.mesh_slot];
    if owner.enabled == 0u || owner.owner_index >= arrayLength(&selections)
        || object.mesh_slot >= arrayLength(&section_handles) {
        return;
    }
    let selection = selections[owner.owner_index];
    if selection.valid == 0u {
        return;
    }
    let asset_index = find_asset(selection.mesh_asset);
    if asset_index == 0xffffffffu {
        return;
    }
    let asset = assets[asset_index];
    // The same rule as `authored_lod::LevelSections::draw`: by material, else
    // by position when both have as many sections, else the base mesh.
    let range = section_handles[object.mesh_slot];
    var section = LodSection(0u, 0u, 0u);
    if matches_by_material(asset, range) {
        // The level's sections of a material draw once, in the first base
        // section of it; a base section the level has none for draws nothing.
        if row_index >= arrayLength(&base_sections) {
            return;
        }
        let key = base_sections[row_index].material_key;
        if first_base_section(range, key) == row_index {
            for (var g = 0u; g < asset.group_count; g += 1u) {
                let group_row = sections[asset.group_offset + g];
                if group_row.material_key == key {
                    section = group_row;
                }
            }
        }
    } else {
        let section_index = asset.section_offset + object.section_index;
        if asset.section_count != range.count || object.section_index >= asset.section_count
            || section_index >= arrayLength(&sections) {
            return;
        }
        section = sections[section_index];
    }
    object.index_count = section.index_count;
    object.first_index = asset.index_offset + section.first_index;
    object.vertex_offset = i32(asset.vertex_offset);
    let transform = object.transform;
    let axis_x = vec3<f32>(transform[0][0], transform[0][1], transform[0][2]);
    let axis_y = vec3<f32>(transform[1][0], transform[1][1], transform[1][2]);
    let axis_z = vec3<f32>(transform[2][0], transform[2][1], transform[2][2]);
    let translation = vec3<f32>(transform[3][0], transform[3][1], transform[3][2]);
    let center = axis_x * asset.bounds_local.x
        + axis_y * asset.bounds_local.y
        + axis_z * asset.bounds_local.z
        + translation;
    let scale = max(length(axis_x), max(length(axis_y), length(axis_z)));
    object.bounds = array<f32, 4>(center.x, center.y, center.z, max(asset.bounds_local.w * scale, 0.0));
    objects[row_index] = object;
}
