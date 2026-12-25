//!use helio_prelude
//!use helio_vg_format
//!use mesh_object_row
//!use mesh_impostor_ready
//!use mesh_owned_geometry
//!use mesh_owned_composed
//!use mesh_crown_sky
//!use mesh_clade_form
//!use mesh_frustum

// The mesh objects drawn as composed plants (`helio_mesh_api::MESH_PLANT_LIST`)
// as the instances of their run (`helio_mesh_api::VG_PLANTS`): `VgInstance`
// rows and one object row a material section, the section's template (the
// plant's own material and draw) placed where the object stands.
//
// An object is one of two things:
//   small on screen   one instance of its plant's proxy (`clade_draws_proxy`);
//   otherwise         one `VG_INST_COMPOSED` instance a placement in view.
//
//   cs_args          one lane   the objects listed -> the dispatch of cs_list
//   cs_list          a lane an object -> the proxy's rows, or a job
//   cs_compose_args  one lane   the jobs queued -> the dispatch of cs_compose
//   cs_compose       a workgroup a job, its lanes over the plant's placements
//   cs_finish        one lane   the rows written -> the run's count word
//
// The instance rows are cleared each frame, so every row past the count is
// disabled. Rows past the capacities are dropped and counted; the totals asked
// for are read back to grow the buffers. Frustum only: the run tests depth.

struct PlantParams {
    instance_capacity: u32,
    object_capacity: u32,
    job_capacity: u32,
    // The view's height in pixels.
    view_height: u32,
    // x: the projected error, in pixels, under which a proxy may draw; y: how
    // far, in pixels, a placement's parts may reach past its sphere.
    limits: vec4<f32>,
}

// `helio_mesh_api::MeshPlantRow`.
struct MeshPlant {
    object_row: u32,
    section_count: u32,
    _pad0: u32,
    _pad1: u32,
    key: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: PlantParams;
@group(0) @binding(1) var<storage, read> plant_list: array<MeshPlant>;
@group(0) @binding(2) var<storage, read> plant_count: array<u32>;
@group(0) @binding(3) var<storage, read> objects: array<StaticObjectRow>;
@group(0) @binding(4) var<storage, read> owned_geometry: array<OwnedGeometry>;
@group(0) @binding(5) var<storage, read> section_rows: array<StaticObjectRow>;
@group(0) @binding(6) var<storage, read> owned_composed: array<OwnedComposed>;
@group(0) @binding(7) var<storage, read> owned_placements: array<OwnedPlacement>;
@group(0) @binding(8) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(9) var<storage, read_write> work: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read_write> out_instances: array<VgInstance>;
@group(0) @binding(11) var<storage, read_write> out_objects: array<StaticObjectRow>;
// The plants to compose: (the listed object, the owned geometry row).
@group(0) @binding(12) var<storage, read_write> jobs: array<vec2<u32>>;
@group(0) @binding(13) var<storage, read_write> run_count: array<u32>;

const LANES: u32 = 64u;
// Workgroups a dispatch has along x (`maxComputeWorkgroupsPerDimension`'s floor).
const GROUPS_X: u32 = 65535u;
// Placements of one plant `cs_compose` walks at most: the bound of its loop.
const MAX_PLACEMENTS: u32 = 65536u;

// `work`'s words.
const W_LIST_DISPATCH: u32 = 0u;
const W_INSTANCES: u32 = 3u;
const W_OBJECTS: u32 = 4u;
const W_JOBS: u32 = 5u;
const W_OVERFLOW: u32 = 6u;
const W_COMPOSE_DISPATCH: u32 = 7u;

fn plants_listed() -> u32 {
    return min(plant_count[0], arrayLength(&plant_list));
}

fn instance_room() -> u32 {
    return min(params.instance_capacity, arrayLength(&out_instances));
}

fn object_room() -> u32 {
    return min(params.object_capacity, arrayLength(&out_objects));
}

fn jobs_queued() -> u32 {
    return min(atomicLoad(&work[W_JOBS]), min(params.job_capacity, arrayLength(&jobs)));
}

fn store_dispatch(word: u32, groups: u32) {
    atomicStore(&work[word], min(groups, GROUPS_X));
    atomicStore(&work[word + 1u], max((groups + GROUPS_X - 1u) / GROUPS_X, 1u));
    atomicStore(&work[word + 2u], 1u);
}

fn matrix_of(c: array<array<f32, 4>, 4>) -> mat4x4<f32> {
    return mat4x4<f32>(
        vec4<f32>(c[0][0], c[0][1], c[0][2], c[0][3]),
        vec4<f32>(c[1][0], c[1][1], c[1][2], c[1][3]),
        vec4<f32>(c[2][0], c[2][1], c[2][2], c[2][3]),
        vec4<f32>(c[3][0], c[3][1], c[3][2], c[3][3]),
    );
}

fn columns_of(m: mat4x4<f32>) -> array<array<f32, 4>, 4> {
    return array<array<f32, 4>, 4>(
        array<f32, 4>(m[0].x, m[0].y, m[0].z, m[0].w),
        array<f32, 4>(m[1].x, m[1].y, m[1].z, m[1].w),
        array<f32, 4>(m[2].x, m[2].y, m[2].z, m[2].w),
        array<f32, 4>(m[3].x, m[3].y, m[3].z, m[3].w),
    );
}

fn largest_scale(m: mat4x4<f32>) -> f32 {
    return max(length(m[0].xyz), max(length(m[1].xyz), length(m[2].xyz)));
}

// The sphere around the sections of the listed object.
fn object_sphere(plant: MeshPlant) -> vec4<f32> {
    let first = objects[plant.object_row].bounds;
    let centre = vec3<f32>(first[0], first[1], first[2]);
    var radius = first[3];
    let count = min(plant.section_count, VG_INST_SECTION_MASK);
    for (var s = 1u; s < count; s++) {
        if plant.object_row + s >= arrayLength(&objects) {
            break;
        }
        let b = objects[plant.object_row + s].bounds;
        radius = max(radius, distance(centre, vec3<f32>(b[0], b[1], b[2])) + b[3]);
    }
    return vec4<f32>(centre, radius);
}

fn in_view(centre: vec3<f32>, radius: f32) -> bool {
    return sphere_vs_frustum(centre, radius, extract_frustum_planes(cameras[0].view_proj));
}

// Writes one instance's object rows from the section templates, placed by
// `model`, and returns nothing: the caller writes the instance.
fn write_objects(
    first: u32, section_first: u32, sections: u32, source: u32, model: mat4x4<f32>,
    previous: mat4x4<f32>, sky: vec2<u32>, sphere: vec4<f32>, parts: vec2<u32>, composed: bool,
) {
    let src = objects[source];
    // The normal matrix: the inverse transpose of the model's 3x3.
    let c0 = model[0].xyz;
    let c1 = model[1].xyz;
    let c2 = model[2].xyz;
    let r0 = cross(c1, c2);
    let det = dot(c0, r0);
    let inv = select(0.0, 1.0 / det, abs(det) > 1.0e-20);
    let n0 = r0 * inv;
    let n1 = cross(c2, c0) * inv;
    let n2 = cross(c0, c1) * inv;
    for (var s = 0u; s < sections; s++) {
        var object = section_rows[section_first + s];
        // Picking and the editor find the object the pixel came from.
        object.mesh_slot = src.mesh_slot;
        object.mesh_generation = src.mesh_generation;
        object.flags |= src.flags;
        object.transform = columns_of(model);
        object.prev_transform = columns_of(previous);
        object.normal_mat = array<array<f32, 4>, 3>(
            array<f32, 4>(n0.x, n0.y, n0.z, bitcast<f32>(sky.x)),
            array<f32, 4>(n1.x, n1.y, n1.z, bitcast<f32>(sky.y)),
            array<f32, 4>(n2.x, n2.y, n2.z, 0.0),
        );
        object.bounds = array<f32, 4>(sphere.x, sphere.y, sphere.z, sphere.w);
        if composed {
            object.first_index = parts.x;
            object.index_count = parts.y;
        }
        out_objects[first + s] = object;
    }
}

@compute @workgroup_size(1)
fn cs_args() {
    store_dispatch(W_LIST_DISPATCH, (plants_listed() + LANES - 1u) / LANES);
}

@compute @workgroup_size(64)
fn cs_list(@builtin(workgroup_id) workgroup: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let index = (workgroup.y * GROUPS_X + workgroup.x) * LANES + lane;
    if index >= plants_listed() {
        return;
    }
    let plant = plant_list[index];
    if plant.object_row >= arrayLength(&objects) {
        return;
    }
    let found = owned_geometry_find(plant.key);
    if found == OWNED_NONE || found >= arrayLength(&owned_composed) {
        return;
    }
    let composed = owned_composed[found];
    if composed.placement_count == 0u {
        return;
    }
    let sphere = object_sphere(plant);
    if !in_view(sphere.xyz, sphere.w) {
        return;
    }
    let model = matrix_of(objects[plant.object_row].transform);
    let scale = largest_scale(model);
    if !clade_draws_proxy(composed, cameras[0], f32(params.view_height), sphere, scale, params.limits.x) {
        let job = atomicAdd(&work[W_JOBS], 1u);
        if job < min(params.job_capacity, arrayLength(&jobs)) {
            jobs[job] = vec2<u32>(index, found);
            return;
        }
        // No room to compose it: its proxy, until the jobs have grown.
        if !owned_composed_has_proxy(composed) || composed.proxy_asset_slot == OWNED_NOT_READY {
            atomicAdd(&work[W_OVERFLOW], 1u);
            return;
        }
    }
    let sections = min(composed.proxy_section_count, VG_INST_SECTION_MASK);
    if composed.proxy_section_first + sections > arrayLength(&section_rows) {
        atomicAdd(&work[W_OVERFLOW], 1u);
        return;
    }
    let slot = atomicAdd(&work[W_INSTANCES], 1u);
    let first = atomicAdd(&work[W_OBJECTS], sections);
    if slot >= instance_room() || first + sections > object_room() {
        atomicAdd(&work[W_OVERFLOW], 1u);
        return;
    }
    let plane = composed.proxy_sky;
    let sky = crown_sky_words(vec4<f32>(plane[0], plane[1], plane[2], plane[3]));
    write_objects(first, composed.proxy_section_first, sections, plant.object_row, model,
        matrix_of(objects[plant.object_row].prev_transform), sky, sphere, vec2<u32>(0u), false);
    out_instances[slot] = VgInstance(composed.proxy_asset_slot,
        VG_INST_ENABLED | VG_INST_PUBLISHED | (sections << VG_INST_SECTION_SHIFT),
        owned_geometry[found].lod_error_scale, first);
}

@compute @workgroup_size(1)
fn cs_compose_args() {
    store_dispatch(W_COMPOSE_DISPATCH, jobs_queued());
}

@compute @workgroup_size(64)
fn cs_compose(@builtin(workgroup_id) workgroup: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let index = workgroup.y * GROUPS_X + workgroup.x;
    if index >= jobs_queued() {
        return;
    }
    let job = jobs[index];
    let plant = plant_list[job.x];
    let composed = owned_composed[job.y];
    let count = min(composed.placement_count, MAX_PLACEMENTS);
    let model = matrix_of(objects[plant.object_row].transform);
    let previous = matrix_of(objects[plant.object_row].prev_transform);
    let scale = largest_scale(model);
    let sphere = object_sphere(plant);
    let lod_error_scale = owned_geometry[job.y].lod_error_scale;
    for (var p = lane; p < count; p += LANES) {
        if composed.placement_first + p >= arrayLength(&owned_placements) {
            break;
        }
        let placement = owned_placements[composed.placement_first + p];
        let sections = min(placement.section_count, VG_INST_SECTION_MASK);
        if placement.asset_slot == OWNED_NOT_READY || sections == 0u
            || placement.section_first + sections > arrayLength(&section_rows) {
            continue;
        }
        // A sphere that is not known (radius 0) is never hidden. The part rules may enlarge a
        // part past it by `limits.y` pixels.
        if placement.sphere.w > 0.0 {
            let centre = (model * vec4<f32>(placement.sphere.xyz, 1.0)).xyz;
            let radius = placement.sphere.w * scale;
            let away = distance(centre, cameras[0].position_near.xyz) - radius;
            let grown = radius + params.limits.y / clade_pixels_per_metre(cameras[0], f32(params.view_height), away);
            if !in_view(centre, grown) {
                continue;
            }
        }
        let slot = atomicAdd(&work[W_INSTANCES], 1u);
        let first = atomicAdd(&work[W_OBJECTS], sections);
        if slot >= instance_room() || first + sections > object_room() {
            atomicAdd(&work[W_OVERFLOW], 1u);
            continue;
        }
        let place = owned_placement_matrix(placement);
        let placed = model * place;
        let sky = crown_sky_words(crown_sky_plane(placement.sky, placement.sphere, place));
        write_objects(first, placement.section_first, sections, plant.object_row, placed,
            previous * place, sky, sphere, vec2<u32>(placement.parts_base, placement.rank_base), true);
        out_instances[slot] = VgInstance(placement.asset_slot,
            VG_INST_ENABLED | VG_INST_PUBLISHED | VG_INST_COMPOSED | (sections << VG_INST_SECTION_SHIFT),
            lod_error_scale, first);
    }
}

@compute @workgroup_size(1)
fn cs_finish() {
    run_count[VG_INSTANCE_COUNT_WORD] = min(atomicLoad(&work[W_INSTANCES]), instance_room());
}
