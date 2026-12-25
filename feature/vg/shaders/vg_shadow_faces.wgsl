//!use helio_prelude
//!use shadow_atlas
// A face of the lights' shadow atlas as a view of the cluster cull, and the
// instances the shadow drawer's cull chose for it as that cull's seeds.
// Prepended: `helio_vg_format::WGSL` (`VgInstance`, `VG_INST_*`,
// `VG_INSTANCE_COUNT_WORD`).

struct FaceJob {
    // The face's row in `shadow_matrices`.
    face: u32,
    // The face's bit in a word of `casters`.
    bit: u32,
    // Texels across the face, over the pixels the cull thinks its view has.
    texels: f32,
    // Texels across the face.
    tile: u32,
    // The dirty bit the published casters are gated on (0: the layer is rebuilt).
    gate: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> job: FaceJob;
@group(0) @binding(1) var<storage, read> shadow_matrices: array<LightMatrix>;
@group(0) @binding(2) var<storage, read> instances: array<VgInstance>;
// A word an object row (`caster_cull.wgsl`, `cluster_casters`).
@group(0) @binding(3) var<storage, read> casters: array<u32>;
@group(0) @binding(4) var<storage, read_write> face_camera: Camera;
@group(0) @binding(5) var<storage, read_write> seeds: array<VgInstance>;
@group(0) @binding(6) var<storage, read_write> seed_counts: array<atomic<u32>>;
// An owner's casters (`helio_mesh_api::PublishedCasters`), a stand-in while there is none.
@group(0) @binding(7) var<storage, read> published: array<VgInstance>;
@group(0) @binding(8) var<storage, read> face_dirty: array<u32>;

// How far an orthographic face's eye is: every caster is at this depth, give or
// take its size, so its texels are one size wherever it stands. (2^24: a caster
// a kilometre across is off by a ten-thousandth, and the products stay finite.)
const FAR_EYE: f32 = 16777216.0;

fn row(m: mat4x4<f32>, r: u32) -> vec4<f32> {
    return vec4<f32>(m[0][r], m[1][r], m[2][r], m[3][r]);
}

// Where three planes meet (`dot(p.xyz, x) + p.w == 0`).
fn meet(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>) -> vec3<f32> {
    let bc = cross(b.xyz, c.xyz);
    let det = dot(a.xyz, bc);
    if abs(det) < 1e-20 { return vec3<f32>(0.0); }
    return -(a.w * bc + b.w * cross(c.xyz, a.xyz) + c.w * cross(a.xyz, b.xyz)) / det;
}

// The cull reads of a camera: `view_proj` (what is in the view), the depth of
// `view` and the scale of `proj` (how large an error is), and the eye and the
// near plane, where the nearest of a bound is held. The matrix is the face's
// own, bit for bit, so clusters land where every other caster does.
@compute @workgroup_size(1)
fn cs_face() {
    let m = shadow_matrices[job.face].mat;
    let across = row(m, 0u);
    let up = row(m, 1u);
    let deep = row(m, 2u);
    let w = row(m, 3u);
    var camera: Camera;
    camera.view_proj = m;
    camera.prev_view_proj = m;
    var depth = vec4<f32>(0.0, 0.0, 0.0, FAR_EYE);
    var scale = FAR_EYE;
    var near = 1.0;
    var eye = vec3<f32>(0.0);
    let turn = length(w.xyz);
    if turn > 1e-6 {
        // A perspective face: clip w is the depth, and clip z is 0 on its near plane.
        depth = w / turn;
        scale = 1.0 / turn;
        let slope = dot(deep.xyz, w.xyz) / (turn * turn);
        near = max(-(deep.w - slope * w.w) / max(slope * turn, 1e-20), 1e-4);
        eye = meet(across, up, w);
    } else {
        eye = -normalize(deep.xyz) * FAR_EYE;
    }
    camera.view = transpose(mat4x4<f32>(vec4<f32>(0.0), vec4<f32>(0.0), -depth, vec4<f32>(0.0, 0.0, 0.0, 1.0)));
    camera.proj[0][0] = length(across.xyz) * scale * job.texels;
    camera.proj[1][1] = length(up.xyz) * scale * job.texels;
    camera.position_near = vec4<f32>(eye, near);
    // What a composed part's size is measured in, for the cull and the raster.
    camera.view_info.x = job.tile;
    face_camera = camera;
    atomicStore(&seed_counts[VG_INSTANCE_COUNT_WORD], 0u);
}

// An instance casts when any of its sections does (its clusters are its
// sections' together), unless it was told not to. The light sees the backs of its surfaces as well as
// their fronts, and no impostor stands in for it here (the shadow drawer
// already sent those to their proxies).
@compute @workgroup_size(64)
fn cs_seed(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= arrayLength(&instances) { return; }
    var instance = instances[gid.x];
    let casting = VG_INST_ENABLED | VG_INST_SHADOW_CASTER;
    if (instance.flags & casting) != casting { return; }
    let sections = max((instance.flags >> VG_INST_SECTION_SHIFT) & VG_INST_SECTION_MASK, 1u);
    var casts = false;
    for (var s = 0u; s < sections && !casts; s++) {
        let at = instance.object_row + s;
        if at >= arrayLength(&casters) { break; }
        casts = (casters[at] & job.bit) != 0u;
    }
    if !casts { return; }
    instance.flags &= ~(VG_INST_CONE_CULL | VG_INST_IMPOSTOR);
    let at = atomicAdd(&seed_counts[VG_INSTANCE_COUNT_WORD], 1u);
    seeds[at] = instance;
}

// An owner's published casters, appended after the chosen instances: every live one, into a sun's
// face (an orthographic one, whose w row is constant) whose static layer is being drawn.
@compute @workgroup_size(64)
fn cs_published(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= arrayLength(&published) { return; }
    var instance = published[gid.x];
    if (instance.flags & VG_INST_ENABLED) == 0u { return; }
    if job.face >= arrayLength(&shadow_matrices) { return; }
    if length(row(shadow_matrices[job.face].mat, 3u).xyz) > 1e-6 { return; }
    if job.gate != 0u && (job.face >= arrayLength(&face_dirty) || (face_dirty[job.face] & job.gate) == 0u) {
        return;
    }
    instance.flags &= ~(VG_INST_CONE_CULL | VG_INST_IMPOSTOR);
    let at = atomicAdd(&seed_counts[VG_INSTANCE_COUNT_WORD], 1u);
    if at < arrayLength(&seeds) { seeds[at] = instance; }
}
