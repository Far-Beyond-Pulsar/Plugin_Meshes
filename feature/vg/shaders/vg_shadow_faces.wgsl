//!use helio_prelude
//!use shadow_atlas
// Faces of the lights' shadow atlas as the views of one cluster cull, and the
// instances the shadow drawer's cull chose for each as that cull's seeds: one
// seed a face that holds the instance, naming the face (`vg_inst_view`).
// Prepended: `helio_vg_format::WGSL` (`VgInstance`, `VG_INST_*`,
// `VG_INSTANCE_COUNT_WORD`).

struct Face {
    // The face's row in `shadow_matrices`.
    face: u32,
    // The face's bit in a word of `casters`.
    bit: u32,
    // Texels across the face, over the pixels the cull thinks its view has.
    texels: f32,
    // The dirty bit the published casters are gated on (0: the layer is rebuilt).
    gate: u32,
}

struct Run {
    faces: array<Face, VG_INST_VIEWS>,
    // How many of them there are.
    count: u32,
    // All their bits.
    bits: u32,
    // The pixels the cull thinks its view has across.
    view_px: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> run: Run;
@group(0) @binding(1) var<storage, read> shadow_matrices: array<LightMatrix>;
@group(0) @binding(2) var<storage, read> instances: array<VgInstance>;
// A word an object row (`caster_cull.wgsl`, `cluster_casters`).
@group(0) @binding(3) var<storage, read> casters: array<u32>;
@group(0) @binding(4) var<storage, read_write> face_cameras: array<Camera, VG_INST_VIEWS>;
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
// near plane, where the nearest of a bound is held. The raster reads the way to the
// eye, for how far a volume cell's leaf is turned to it. The matrix is the face's
// own, bit for bit, so clusters land where every other caster does.
@compute @workgroup_size(VG_INST_VIEWS)
fn cs_faces(@builtin(local_invocation_index) view: u32) {
    if view >= run.count { return; }
    let job = run.faces[view];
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
    camera.view_info.x = u32(round(job.texels * f32(run.view_px)));
    face_cameras[view] = camera;
    if view == 0u { atomicStore(&seed_counts[VG_INSTANCE_COUNT_WORD], 0u); }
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
    var held = 0u;
    for (var s = 0u; s < sections && held != run.bits; s++) {
        let at = instance.object_row + s;
        if at >= arrayLength(&casters) { break; }
        held |= casters[at] & run.bits;
    }
    if held == 0u { return; }
    instance.flags &= ~(VG_INST_CONE_CULL | VG_INST_IMPOSTOR);
    var at = atomicAdd(&seed_counts[VG_INSTANCE_COUNT_WORD], countOneBits(held));
    for (var view = 0u; view < run.count; view++) {
        if (held & run.faces[view].bit) == 0u { continue; }
        // (Room for every row in every face: `VgShadowCasters::draw`.)
        seeds[at] = VgInstance(instance.asset_slot, instance.flags | (view << VG_INST_VIEW_SHIFT),
            instance.lod_error_scale, instance.object_row);
        at += 1u;
    }
}

// Whether the run's face `view` takes the published casters: a sun's (an orthographic one, whose w
// row is constant) whose static layer is being drawn.
fn takes_published(view: u32) -> bool {
    let job = run.faces[view];
    if job.face >= arrayLength(&shadow_matrices) { return false; }
    if length(row(shadow_matrices[job.face].mat, 3u).xyz) > 1e-6 { return false; }
    return job.gate == 0u
        || (job.face < arrayLength(&face_dirty) && (face_dirty[job.face] & job.gate) != 0u);
}

// An owner's published casters, appended after the chosen instances: every live one, into every face
// that takes them.
@compute @workgroup_size(64)
fn cs_published(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= arrayLength(&published) { return; }
    let instance = published[gid.x];
    if (instance.flags & VG_INST_ENABLED) == 0u { return; }
    let flags = instance.flags & ~(VG_INST_CONE_CULL | VG_INST_IMPOSTOR);
    for (var view = 0u; view < run.count; view++) {
        if !takes_published(view) { continue; }
        // (Room for every row in every face: `VgShadowCasters::draw`.)
        let at = atomicAdd(&seed_counts[VG_INSTANCE_COUNT_WORD], 1u);
        seeds[at] = VgInstance(instance.asset_slot, flags | (view << VG_INST_VIEW_SHIFT),
            instance.lod_error_scale, instance.object_row);
    }
}
