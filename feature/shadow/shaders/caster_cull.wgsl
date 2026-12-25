//!use helio_prelude
//!use shadow_atlas
//!use shadow_lookup
//!use mesh_draw_rows
//!use mesh_frustum
//!use mesh_representation_rows
//!use mesh_representation
//!use mesh_shadow_proxy_rule
//!use mesh_traced_shadows
//!use mesh_shadow_pages
// The casters of a layer each serviced shadow face can see, as its own indirect
// list. A face draws only the casters whose bounds reach its frustum: what the
// test rejects the rasteriser would clip whole, so the depth is the same, and
// a near cascade no longer runs the vertices of the whole world.
//
// A caster the face may draw from a proxy (its mesh's baked impostor,
// `casts_proxy`) is left out of that list and listed by proxy slot instead:
// `cull` counts them, `proxy_lay_out` lays the slots' lists end to end and
// `proxy_list`
// fills them.
//
// A caster the proxy owner traces against the sun itself (`mesh_traced_caster`)
// is in no list of that sun's faces.
//
// A caster drawn as clusters (virtual geometry) is in neither list: its bit is
// set in `cluster_casters`, which the clusters' owner draws the face from.

/// Faces culled in one frame (`CULL_REGIONS`).
const REGIONS: u32 = 8u;
/// Triangles of one unit of a region's triangle count.
const TRIANGLE_UNIT: u32 = 64u;

struct Jobs {
    /// Draws a region holds, and regions in use.
    capacity: u32,
    count: u32,
    /// Proxy slots; 0: every caster casts its geometry.
    slots: u32,
    /// Vertices of one proxy instance.
    vertices: u32,
    /// The main view's height in pixels and the impostor switch.
    view_height: f32,
    switch_pixels: f32,
    /// Texels of an orthographic face a caster must span to be listed; 0: all.
    min_texels: f32,
    /// The word of `batch_counts` with how many casters are live.
    live: u32,
    /// Object rows whose instances may cast from their clusters; 0: none do.
    clusters: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    /// A region's face; the face-dirty bit its list is gated on (0: the face
    /// is rebuilt whatever the bits say); the slice of the casters to list; of
    /// how many (0 and 1: all).
    faces: array<vec4u, REGIONS>,
}

@group(0) @binding(0) var<uniform> jobs: Jobs;
@group(0) @binding(1) var<storage, read> shadow_matrices: array<LightMatrix>;
@group(0) @binding(2) var<storage, read> instances: array<GpuInstanceData>;
@group(0) @binding(3) var<storage, read> coordinate_spaces: array<mat4x4<f32>>;
@group(0) @binding(4) var<storage, read> casters: array<DrawIndexedIndirect>;
/// Object Batch's counts; word `jobs.live` is of the layer's casters.
@group(0) @binding(5) var<storage, read> batch_counts: array<u32>;
@group(0) @binding(6) var<storage, read> face_dirty: array<u32>;
@group(0) @binding(7) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(8) var<storage, read> representation: array<u32>;
/// Per proxy slot, the texels across the bounding sphere its proxy resolves.
@group(0) @binding(9) var<storage, read> proxy_texels: array<u32>;
/// `MeshTracedSun`; `toward.w` 0 while nothing is traced.
@group(0) @binding(10) var<storage, read> traced_sun: MeshTracedSun;
/// The pages of a face its dynamic layer redraws.
@group(0) @binding(11) var<storage, read> face_pages: array<vec2u>;
/// `capacity` records a region.
@group(0) @binding(12) var<storage, read_write> culled: array<DrawIndexedIndirect>;
/// A region's kept draws, then (from word `REGIONS`) the triangles (in units of
/// `TRIANGLE_UNIT`) of the casters its frustum reaches, in every slice, drawn
/// from their geometry, then (from word `2 * REGIONS`) the instances its
/// slice lists as proxies.
@group(0) @binding(13) var<storage, read_write> counts: array<atomic<u32>>;
/// Four words (`DrawIndirectArgs`) a slot a region.
@group(0) @binding(14) var<storage, read_write> proxy_args: array<atomic<u32>>;
/// Instance indices, `capacity` a region.
@group(0) @binding(15) var<storage, read_write> proxy_visible: array<u32>;
/// A word an object row: bit `r` is set where the row casts into region `r`'s
/// face from its clusters.
@group(0) @binding(16) var<storage, read_write> cluster_casters: array<atomic<u32>>;

/// The dirty bit of a face's dynamic layer (`DIRTY_DYNAMIC` of the shadow dirty
/// pass), the layer whose dirty pages alone are redrawn.
const GATE_DYNAMIC: u32 = 1u;

/// A caster of a region: its sphere reaches the face.
struct Caster {
    keep: bool,
    radius: f32,
}

fn caster(region: u32, index: u32) -> Caster {
    let job = jobs.faces[region];
    if job.y != 0u && (face_dirty[job.x] & job.y) == 0u { return Caster(false, 0.0); }
    let live = min(batch_counts[jobs.live], min(jobs.capacity, arrayLength(&casters)));
    if index >= live { return Caster(false, 0.0); }
    let inst = instances[casters[index].first_instance];
    let space = coordinate_spaces[instance_coordinate_space(inst.flags)];
    let center = (space * vec4f(inst.bounds.xyz, 1.0)).xyz;
    let radius = inst.bounds.w * max(length(space[0].xyz), max(length(space[1].xyz), length(space[2].xyz)));
    if (inst.flags & INSTANCE_FLAG_ALWAYS_VISIBLE) == 0u
        && !sphere_vs_frustum(center, radius, extract_frustum_planes(shadow_matrices[job.x].mat)) {
        return Caster(false, radius);
    }
    if job.y == GATE_DYNAMIC {
        // Only the dirty pages were cleared: a caster that touches none of
        // them has nothing to add.
        let touched = sphere_pages(shadow_matrices[job.x].mat, center, radius) & face_pages[job.x];
        if (touched.x | touched.y) == 0u { return Caster(false, radius); }
    }
    if traced(job.x, inst, radius) || too_small(job.x, inst, radius) { return Caster(false, radius); }
    return Caster(true, radius);
}

// Whether `inst` spans under `min_texels` texels of face `face`, a sun
// cascade (orthographic).
fn too_small(face: u32, inst: GpuInstanceData, radius: f32) -> bool {
    if jobs.min_texels <= 0.0 || (inst.flags & INSTANCE_FLAG_ALWAYS_VISIBLE) != 0u { return false; }
    let m = shadow_matrices[face].mat;
    let w = vec3f(m[0][3], m[1][3], m[2][3]);
    if dot(w, w) > 1e-12 { return false; }
    return 2.0 * radius < jobs.min_texels * shadow_texel_world(face, vec3f(0.0));
}

// Whether `inst` is left out of face `face`: it is traced against the sun, and
// the face is that sun's (orthographic, looking along its light).
fn traced(face: u32, inst: GpuInstanceData, radius: f32) -> bool {
    if traced_sun.toward.w < 0.5 || inst.object_row >= arrayLength(&representation) { return false; }
    // Faces 0..4 of a directional light are its cascades: nearer than the
    // first traced one, every caster stays in the face.
    if face % 6u < traced_sun.cascades.x { return false; }
    let bits = representation[inst.object_row];
    let slot = bits >> REPRESENTATION_SLOT_SHIFT;
    if slot >= jobs.slots || !mesh_traced_caster(inst.flags, bits, radius, proxy_texels[slot]) { return false; }
    let m = shadow_matrices[face].mat;
    if dot(vec3f(m[0][3], m[1][3], m[2][3]), vec3f(m[0][3], m[1][3], m[2][3])) > 1e-12 { return false; }
    return dot(normalize(vec3f(m[0][2], m[1][2], m[2][2])), traced_sun.toward.xyz) < -0.9999;
}

// The proxy slot `inst` casts into the region's face through
// (`mesh_shadow_proxy_rule`), or `MESH_NO_PROXY` for its geometry.
fn casts_proxy(region: u32, inst: GpuInstanceData, radius: f32) -> u32 {
    if jobs.slots == 0u || inst.object_row >= arrayLength(&representation) {
        return MESH_NO_PROXY;
    }
    let slot = mesh_proxy_slot(inst.flags, representation[inst.object_row], jobs.slots);
    if slot == MESH_NO_PROXY {
        return MESH_NO_PROXY;
    }
    let job = jobs.faces[region];
    // The face's texel in the world: `shadow_texel_world` of an orthographic face.
    if !mesh_proxy_face_takes(cameras[0], shadow_matrices[job.x].mat, shadow_texel_world(job.x, vec3f(0.0)),
        radius, shadow_csm_nearest_receiver(job.x), jobs.view_height, jobs.switch_pixels, proxy_texels[slot]) {
        return MESH_NO_PROXY;
    }
    return slot;
}

/// Whether `inst`, which no proxy casts for, casts from its clusters: the view
/// draws it as virtual geometry too.
fn casts_clusters(inst: GpuInstanceData) -> bool {
    return inst.object_row < jobs.clusters && (inst.flags & INSTANCE_FLAG_CLASSIC_SUPPRESSED) != 0u
        && instance_coordinate_space(inst.flags) == 0u;
}

/// Whether the region's slice holds `inst`. A hash of what places the caster
/// (not its index in a list, which may be rebuilt in another order), so the
/// slices partition the casters.
fn in_slice(region: u32, inst: GpuInstanceData) -> bool {
    let job = jobs.faces[region];
    if job.w < 2u { return true; }
    let at = bitcast<vec3u>(inst.transform[3].xyz);
    var h = inst.object_row ^ (inst.mesh_id * 0x9e3779b9u) ^ (at.x * 0x85ebca6bu) ^ (at.y * 0xc2b2ae35u) ^ (at.z * 0x27d4eb2fu);
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h ^= h >> 15u;
    return h % job.w == job.z;
}

fn proxy_draws(slot: u32, region: u32) -> u32 {
    return (region * jobs.slots + slot) * 4u;
}

/// `x` is a caster, `y` a region.
@compute @workgroup_size(64)
fn cull(@builtin(global_invocation_id) gid: vec3u) {
    let region = gid.y;
    if region >= jobs.count { return; }
    let seen = caster(region, gid.x);
    if !seen.keep { return; }
    let draw = casters[gid.x];
    let inst = instances[draw.first_instance];
    let proxy = casts_proxy(region, inst, seen.radius);
    if proxy == MESH_NO_PROXY && casts_clusters(inst) {
        // Clusters are drawn whole, with the first slice.
        if jobs.faces[region].z == 0u {
            atomicOr(&cluster_casters[inst.object_row], 1u << region);
        }
        return;
    }
    if proxy == MESH_NO_PROXY {
        let triangles = draw.index_count / 3u * draw.instance_count;
        atomicAdd(&counts[REGIONS + region], (triangles + TRIANGLE_UNIT - 1u) / TRIANGLE_UNIT);
    }
    if !in_slice(region, inst) { return; }
    if proxy != MESH_NO_PROXY {
        // One proxy a mesh instance, from its first section's row.
        if (representation[inst.object_row] & REPRESENTATION_IMPOSTOR_FIRST) != 0u {
            atomicAdd(&proxy_args[proxy_draws(proxy, region) + 1u], 1u);
        }
        return;
    }
    let slot = atomicAdd(&counts[region], 1u);
    culled[region * jobs.capacity + slot] = draw;
}

/// `y` is a region: its slots' lists laid end to end, the counts reset.
@compute @workgroup_size(1)
fn proxy_lay_out(@builtin(global_invocation_id) gid: vec3u) {
    let region = gid.y;
    if region >= jobs.count { return; }
    var first = region * jobs.capacity;
    for (var slot = 0u; slot < jobs.slots; slot++) {
        let at = proxy_draws(slot, region);
        let count = atomicLoad(&proxy_args[at + 1u]);
        atomicStore(&proxy_args[at], jobs.vertices);
        atomicStore(&proxy_args[at + 1u], 0u);
        atomicStore(&proxy_args[at + 2u], 0u);
        atomicStore(&proxy_args[at + 3u], first);
        first += count;
    }
    atomicStore(&counts[2u * REGIONS + region], first - region * jobs.capacity);
}

/// As `cull`, listing the proxies.
@compute @workgroup_size(64)
fn proxy_list(@builtin(global_invocation_id) gid: vec3u) {
    let region = gid.y;
    if region >= jobs.count { return; }
    let seen = caster(region, gid.x);
    if !seen.keep { return; }
    let index = casters[gid.x].first_instance;
    let inst = instances[index];
    if !in_slice(region, inst) { return; }
    let proxy = casts_proxy(region, inst, seen.radius);
    if proxy == MESH_NO_PROXY || (representation[inst.object_row] & REPRESENTATION_IMPOSTOR_FIRST) == 0u {
        return;
    }
    let at = proxy_draws(proxy, region);
    let place = atomicLoad(&proxy_args[at + 3u]) + atomicAdd(&proxy_args[at + 1u], 1u);
    if place < arrayLength(&proxy_visible) {
        proxy_visible[place] = index;
    }
}
