// Virtual-geometry instance derivation (see `virtual_geometry_instances.rs`).
// Prepended: `helio_vg_format::WGSL` (VgInstance and the VG_INST_* flags),
// the meshes' `StaticObjectRow` and `INSTANCE_FLAG_*` (helio-mesh-api), and
// the scene join's rows (Owner, Handle).
//
// Three kernels, run in order on a change of any input:
//   cs_scatter_overrides  per VG component row: by_owner[owner] = its override row
//   cs_classify           per static-mesh instance row: candidate VgInstance
//                         (flags == 0 when not VG-active, as every instance in a
//                         rigid frame is) + lod_suppressed flag
//   cs_impostors          per static-mesh instance row: representation rows of
//                         the instances with a resident impostor atlas
//   cs_compact            one workgroup: ordered compaction of the active
//                         candidates into vg_instances, count in vg_instance_count

/// `helio_component::VgOverrideGpu`.
struct Override {
    flags: u32,
    lod_error_scale: f32,
}

/// `helio_vg_format::VgAssetReadyRow` (32 bytes).
struct AssetReady {
    // The asset's content id, low word first.
    content: vec4<u32>,
    asset_slot: u32,
    flags: u32,
    _pad0: u32,
    _pad1: u32,
}

struct Uniforms {
    instance_rows: u32,
    override_rows: u32,
    // bit 0: virtual geometry globally enabled.
    flags: u32,
    _pad: u32,
}

const F32_MAX: f32 = 3.4028235e38;
const NO_ASSET: u32 = 0xffffffffu;
const ASSET_READY_BIT: u32 = 1u;
const OVERRIDE_PRESENT: u32 = 0x80000000u;

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> owners: array<Owner>;
@group(0) @binding(2) var<storage, read> generations: array<u32>;
@group(0) @binding(3) var<storage, read> override_handles: array<Handle>;
@group(0) @binding(4) var<storage, read> override_pool: array<Override>;
@group(0) @binding(5) var<storage, read> section_handles: array<Handle>;
// Per static-mesh instance: the content id of its full geometry (its
// virtual-geometry asset), `StaticMeshDraw::vg_asset`.
@group(0) @binding(6) var<storage, read> vg_assets: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read> objects: array<StaticObjectRow>;
@group(0) @binding(8) var<storage, read> asset_ready: array<AssetReady>;
// Per object entity: (override flags | OVERRIDE_PRESENT, bitcast scale), or
// zero when the object has no VirtualGeometryComponent. Copying the row here
// keeps cs_classify within 8 storage buffers.
@group(0) @binding(9) var<storage, read_write> by_owner: array<vec2<u32>>;
@group(0) @binding(10) var<storage, read_write> candidates: array<VgInstance>;
@group(0) @binding(11) var<storage, read_write> suppressed: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read_write> out_instances: array<VgInstance>;
@group(0) @binding(13) var<storage, read_write> out_count: array<u32>;
// Per static_objects row: set for every section row of a VG-active instance.
@group(0) @binding(14) var<storage, read_write> classic_suppressed: array<atomic<u32>>;
// Per static-mesh instance: its impostor key, zero for none
// (`StaticMeshDraw::impostor`).
@group(0) @binding(15) var<storage, read> impostor_keys: array<vec4<u32>>;
// Resident atlases, sorted ascending by key like `asset_ready`.
@group(0) @binding(16) var<storage, read> impostor_ready: array<ImpostorReady>;
// `content_less` (the order of `asset_ready` and `impostor_ready`) is `helio_mesh_api::IMPOSTOR_READY_SNIPPET`.

/// Rows of `asset_ready` are sorted ascending by content id; padding rows
/// carry an all-ones content, sort last and are never ready. A zero content
/// (no geometry) names no asset.
fn find_asset(content: vec4<u32>) -> u32 {
    if all(content == vec4<u32>(0u)) {
        return NO_ASSET;
    }
    let n = arrayLength(&asset_ready);
    var low = 0u;
    var high = n;
    loop {
        if low >= high { break; }
        let mid = low + (high - low) / 2u;
        if content_less(asset_ready[mid].content, content) {
            low = mid + 1u;
        } else {
            high = mid;
        }
    }
    if low < n && all(asset_ready[low].content == content) {
        return low;
    }
    return NO_ASSET;
}

@compute @workgroup_size(64)
fn cs_scatter_overrides(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if row >= u.override_rows || row >= arrayLength(&owners)
        || row >= arrayLength(&override_handles) {
        return;
    }
    let handle = override_handles[row];
    if handle.count == 0u || handle.offset >= arrayLength(&override_pool) {
        return;
    }
    let owner = owners[row];
    if owner.enabled == 0u || owner.owner_index >= arrayLength(&generations)
        || generations[owner.owner_index] != owner.owner_generation
        || owner.owner_index >= arrayLength(&by_owner) {
        return;
    }
    let authored = override_pool[handle.offset];
    by_owner[owner.owner_index] =
        vec2<u32>(authored.flags | OVERRIDE_PRESENT, bitcast<u32>(authored.lod_error_scale));
}

@compute @workgroup_size(64)
fn cs_classify(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if row >= u.instance_rows || row >= arrayLength(&candidates) {
        return;
    }
    candidates[row] = VgInstance(0u, 0u, 0.0, 0u);
    if (u.flags & 1u) == 0u {
        return;
    }
    if row >= arrayLength(&section_handles) || row >= arrayLength(&vg_assets)
        || row >= arrayLength(&owners) {
        return;
    }
    // Placed by the scene join: its first section's object row is live and
    // belongs to this instance.
    let draws = section_handles[row];
    if draws.count == 0u {
        return;
    }
    let first = draws.offset;
    if first >= arrayLength(&objects) {
        return;
    }
    let object = objects[first];
    if object.mesh_slot != row || object.mesh_generation == 0u {
        return;
    }
    // The instance's own choice (its mesh component's `virtual_geometry`).
    if (object.flags & INSTANCE_FLAG_VIRTUAL_GEOMETRY) == 0u {
        return;
    }
    // The clusters are culled and drawn by the row's transform alone: what is
    // in a rigid frame draws classically.
    if instance_coordinate_space(object.flags) != 0u {
        return;
    }
    // Asset readiness (root pages resident), found by the content id of the
    // instance's full geometry: whether it shows that geometry or its
    // fallback, the asset is the same.
    let asset = find_asset(vg_assets[row]);
    if asset == NO_ASSET || (asset_ready[asset].flags & ASSET_READY_BIT) == 0u {
        return;
    }

    // Tuning authored on the owner object; none means the defaults.
    var flags = VG_INST_ENABLED | VG_INST_SHADOW_CASTER;
    var scale = 1.0;
    let owner = owners[row].owner_index;
    if owner < arrayLength(&by_owner) {
        let authored = by_owner[owner];
        if (authored.x & OVERRIDE_PRESENT) != 0u {
            // Only authored bits; derived ones are set below.
            flags = VG_INST_ENABLED | (authored.x
                & ~(OVERRIDE_PRESENT | VG_INST_LOD_SUPPRESS | VG_INST_CONE_CULL
                    | VG_INST_IMPOSTOR | VG_INST_COMPOSED | VG_INST_PUBLISHED | VG_INST_SKINNED
                    | (VG_INST_SECTION_MASK << VG_INST_SECTION_SHIFT)));
            scale = bitcast<f32>(authored.y);
        }
    }
    if !(scale > 0.0) || !(scale <= F32_MAX) {
        scale = 1.0;
    }
    flags = flags | VG_INST_LOD_SUPPRESS
        | (min(draws.count, VG_INST_SECTION_MASK) << VG_INST_SECTION_SHIFT);
    // Asked for on every instance; the cull pass applies it only while the
    // instance's transform preserves angles and orientation
    // (`vg_cull.wgsl`, `cone_cull_allowed`), which it reads every frame. A
    // moved object then changes nothing derived here.
    flags = flags | VG_INST_CONE_CULL;
    // Its clusters are placed by its pose (`SKIN_POSES`, by this row).
    if (object.flags & INSTANCE_FLAG_SKINNED) != 0u {
        flags = flags | VG_INST_SKINNED;
    }
    candidates[row] = VgInstance(asset_ready[asset].asset_slot, flags, scale, draws.offset);
    if owner < arrayLength(&suppressed) {
        atomicStore(&suppressed[owner], 1u);
    }
    for (var section = 0u; section < draws.count; section = section + 1u) {
        let object_row = draws.offset + section;
        if object_row < arrayLength(&classic_suppressed) {
            atomicStore(&classic_suppressed[object_row], REPRESENTATION_SUPPRESSED);
        }
    }
}

fn find_impostor(key: vec4<u32>) -> u32 {
    if all(key == vec4<u32>(0u)) {
        return NO_ASSET;
    }
    let n = arrayLength(&impostor_ready);
    var low = 0u;
    var high = n;
    loop {
        if low >= high { break; }
        let mid = low + (high - low) / 2u;
        if content_less(impostor_ready[mid].key, key) {
            low = mid + 1u;
        } else {
            high = mid;
        }
    }
    if low < n && all(impostor_ready[low].key == key) {
        return low;
    }
    return NO_ASSET;
}

// Marks the section rows of every instance whose impostor atlas is resident,
// the first with the atlas's slot, and the instance itself when virtual
// geometry draws it: which representation draws is then each view's choice.
// Runs after cs_classify, before cs_compact.
@compute @workgroup_size(64)
fn cs_impostors(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if row >= u.instance_rows || row >= arrayLength(&section_handles)
        || row >= arrayLength(&impostor_keys) || row >= arrayLength(&candidates) {
        return;
    }
    let found = find_impostor(impostor_keys[row]);
    if found == NO_ASSET {
        return;
    }
    let virtualized = (candidates[row].flags & VG_INST_ENABLED) != 0u;
    let draws = section_handles[row];
    if draws.count == 0u || draws.offset >= arrayLength(&objects) {
        return;
    }
    let object = objects[draws.offset];
    if object.mesh_slot != row || object.mesh_generation == 0u
        || (object.flags & INSTANCE_FLAG_IMPOSTOR) == 0u {
        return;
    }
    if virtualized {
        candidates[row].flags = candidates[row].flags | VG_INST_IMPOSTOR;
    }
    for (var section = 0u; section < draws.count; section = section + 1u) {
        let object_row = draws.offset + section;
        if object_row >= arrayLength(&classic_suppressed) {
            break;
        }
        var bits = REPRESENTATION_IMPOSTOR | (impostor_ready[found].slot << REPRESENTATION_SLOT_SHIFT);
        if virtualized {
            bits = bits | REPRESENTATION_SUPPRESSED;
        }
        if section == 0u {
            bits = bits | REPRESENTATION_IMPOSTOR_FIRST;
        }
        atomicStore(&classic_suppressed[object_row], bits);
    }
}

// A static-mesh instance whose mesh is drawn as a composed plant (its
// `helio_mesh_api::owned_geometry_key`, and the content it was named for), by
// the instance's row; zeros for every other. Written by the meshes' host.
struct PlantAuthored {
    key: vec4<u32>,
    content: vec4<u32>,
}

// `helio_mesh_api::MeshPlantRow`.
struct MeshPlant {
    object_row: u32,
    section_count: u32,
    _pad0: u32,
    _pad1: u32,
    key: vec4<u32>,
}

@group(0) @binding(17) var<storage, read> plant_table: array<PlantAuthored>;
@group(0) @binding(18) var<storage, read_write> plant_list: array<MeshPlant>;
@group(0) @binding(19) var<storage, read_write> plant_count: array<atomic<u32>>;

// Takes the objects drawn as plants out of every other main-view draw (classic,
// whole-mesh virtual geometry, impostor) and lists them for the plants' run,
// which draws them. Shadows and views through portals, which that run does not
// draw, keep the classic geometry. Runs after cs_classify
// and cs_impostors, before cs_compact.
@compute @workgroup_size(64)
fn cs_plants(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if row >= u.instance_rows || row >= arrayLength(&plant_table)
        || row >= arrayLength(&section_handles) || row >= arrayLength(&vg_assets)
        || row >= arrayLength(&candidates) {
        return;
    }
    let authored = plant_table[row];
    // A row reused for another mesh is not the plant that was named.
    if all(authored.key == vec4<u32>(0u)) || any(vg_assets[row] != authored.content) {
        return;
    }
    let draws = section_handles[row];
    if draws.count == 0u || draws.offset >= arrayLength(&objects) {
        return;
    }
    let object = objects[draws.offset];
    if object.mesh_slot != row || object.mesh_generation == 0u {
        return;
    }
    // Drawn by clusters too (`cs_classify`).
    if instance_coordinate_space(object.flags) != 0u {
        return;
    }
    // The list first: an object there is no room for stays as it was drawn.
    let at = atomicAdd(&plant_count[0], 1u);
    if at >= arrayLength(&plant_list) {
        return;
    }
    plant_list[at] = MeshPlant(draws.offset, draws.count, 0u, 0u, authored.key);
    candidates[row] = VgInstance(0u, 0u, 0.0, 0u);
    if row < arrayLength(&owners) {
        let owner = owners[row].owner_index;
        if owner < arrayLength(&suppressed) {
            atomicStore(&suppressed[owner], 1u);
        }
    }
    for (var section = 0u; section < draws.count; section = section + 1u) {
        let object_row = draws.offset + section;
        if object_row < arrayLength(&classic_suppressed) {
            atomicStore(&classic_suppressed[object_row],
                REPRESENTATION_SUPPRESSED | REPRESENTATION_PORTAL_CLASSIC);
        }
    }
}

var<workgroup> scan: array<u32, 256>;

@compute @workgroup_size(256)
fn cs_compact(@builtin(local_invocation_index) li: u32) {
    let n = min(u.instance_rows, arrayLength(&candidates));
    var running = 0u;
    var start = 0u;
    loop {
        if start >= n { break; }
        let i = start + li;
        var live = 0u;
        var instance = VgInstance(0u, 0u, 0.0, 0u);
        if i < n {
            instance = candidates[i];
            if (instance.flags & VG_INST_ENABLED) != 0u {
                live = 1u;
            }
        }
        scan[li] = live;
        workgroupBarrier();
        for (var offset = 1u; offset < 256u; offset = offset << 1u) {
            var add = 0u;
            if li >= offset {
                add = scan[li - offset];
            }
            workgroupBarrier();
            scan[li] = scan[li] + add;
            workgroupBarrier();
        }
        if live == 1u {
            let dst = running + scan[li] - 1u;
            if dst < arrayLength(&out_instances) {
                out_instances[dst] = instance;
            }
        }
        let total = scan[255u];
        workgroupBarrier();
        running = running + total;
        start = start + 256u;
    }
    if li == 0u {
        out_count[0] = running;
    }
}
