// Writes which level of its mesh each object row draws, in the scene join's
// own rows: the level's index range, vertices and bounds, or the base mesh's
// when no level is selected or the selected one is not resident. The rest of a
// row (its transforms above all) is the join's alone.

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

// `StaticObjectRow`, the base mesh's `Section` and `section_sphere`: prepended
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
@group(0) @binding(8) var<storage, read> vertex_handles: array<Handle>;
@group(0) @binding(9) var<storage, read> index_handles: array<Handle>;
@group(0) @binding(10) var<storage, read> mesh_bounds: array<array<f32, 4>>;

const NO_SECTION: u32 = 0xffffffffu;

/// What an object row draws.
struct Drawn {
    index_count: u32,
    first_index: u32,
    vertex_offset: i32,
    // Its local bounding sphere.
    sphere: array<f32, 4>,
}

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

/// Whether instance `row`'s owner has a resident level selected that can draw
/// in its section `section_index` (the object row `row_index`); `drawn` is then
/// the level's.
fn level_of(row: u32, row_index: u32, section_index: u32, drawn: ptr<function, Drawn>) -> bool {
    if row >= arrayLength(&owners) || row >= arrayLength(&section_handles) {
        return false;
    }
    let owner = owners[row];
    if owner.enabled == 0u || owner.owner_index >= arrayLength(&selections) {
        return false;
    }
    let selection = selections[owner.owner_index];
    if selection.valid == 0u {
        return false;
    }
    let asset_index = find_asset(selection.mesh_asset);
    if asset_index == 0xffffffffu {
        return false;
    }
    let asset = assets[asset_index];
    // The same rule as `authored_lod::LevelSections::draw`: by material, else
    // by position when both have as many sections, else the base mesh.
    let range = section_handles[row];
    var section = LodSection(0u, 0u, 0u);
    if matches_by_material(asset, range) {
        // The level's sections of a material draw once, in the first base
        // section of it; a base section the level has none for draws nothing.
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
        let at = asset.section_offset + section_index;
        if asset.section_count != range.count || section_index >= asset.section_count
            || at >= arrayLength(&sections) {
            return false;
        }
        section = sections[at];
    }
    let sphere = asset.bounds_local;
    *drawn = Drawn(
        section.index_count,
        asset.index_offset + section.first_index,
        i32(asset.vertex_offset),
        array<f32, 4>(sphere.x, sphere.y, sphere.z, sphere.w),
    );
    return true;
}

/// The base mesh's, as the scene join writes it.
fn base_of(row: u32, row_index: u32) -> Drawn {
    let section = base_sections[row_index];
    var sphere = array<f32, 4>(0.0, 0.0, 0.0, 0.5);
    if row < arrayLength(&mesh_bounds) {
        sphere = mesh_bounds[row];
    }
    return Drawn(
        section.index_count,
        index_handles[row].offset + section.first_index,
        i32(vertex_handles[row].offset),
        section_sphere(section, sphere),
    );
}

@compute @workgroup_size(64)
fn cs_apply_authored_lod(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row_index = gid.x;
    if row_index >= u.object_rows || row_index >= arrayLength(&objects)
        || row_index >= arrayLength(&base_sections) || objects[row_index].mesh_generation == 0u {
        return;
    }
    let row = objects[row_index].mesh_slot;
    if row >= arrayLength(&index_handles) || row >= arrayLength(&vertex_handles) {
        return;
    }
    var drawn: Drawn;
    if !level_of(row, row_index, objects[row_index].section_index, &drawn) {
        drawn = base_of(row, row_index);
        // As the join left it, or as this put it back before.
        if objects[row_index].index_count == drawn.index_count
            && objects[row_index].first_index == drawn.first_index
            && objects[row_index].vertex_offset == drawn.vertex_offset {
            return;
        }
    }
    let transform = objects[row_index].transform;
    let axis_x = vec3<f32>(transform[0][0], transform[0][1], transform[0][2]);
    let axis_y = vec3<f32>(transform[1][0], transform[1][1], transform[1][2]);
    let axis_z = vec3<f32>(transform[2][0], transform[2][1], transform[2][2]);
    let translation = vec3<f32>(transform[3][0], transform[3][1], transform[3][2]);
    let center = axis_x * drawn.sphere[0]
        + axis_y * drawn.sphere[1]
        + axis_z * drawn.sphere[2]
        + translation;
    let scale = max(length(axis_x), max(length(axis_y), length(axis_z)));
    objects[row_index].index_count = drawn.index_count;
    objects[row_index].first_index = drawn.first_index;
    objects[row_index].vertex_offset = drawn.vertex_offset;
    objects[row_index].bounds =
        array<f32, 4>(center.x, center.y, center.z, max(drawn.sphere[3] * scale, 0.0));
}
