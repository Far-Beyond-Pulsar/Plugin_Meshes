// Part placements of one composed cluster, computed once a part: shared by the
// kernels that hold a whole cluster in one workgroup of VG_CLUSTER_THREADS threads
// (`vg_sw_raster.wgsl`, `vg_sw_raster_masked.wgsl`, `vg_sw_bin.wgsl`).
//
// A composed cluster bundles parts (`VG_CLUSTER_FLAG_PARTS`); each vertex names
// its part by a byte (`vgd_vertex_part`), and a part's placement
// (`vg_part_transform`: the part rule evaluated for survival and for
// enlargement, two matrix products) depends on the part alone. Evaluated per
// vertex it is the same result for every vertex of a part; here the vertices of
// a part elect one of themselves, that thread evaluates the placement into
// workgroup memory, and every vertex reads it. The result is the per-vertex
// form's, bit for bit: the same function of the same inputs.
//
// A cluster has a thread a triangle and up to two vertices a thread: thread
// `lid` handles vertices `lid` and `lid + VG_CLUSTER_THREADS`, so `part` below
// is their two parts.
//
// Three steps, a `workgroupBarrier()` after each (the caller's, at the top
// level of its entry point):
//   1. `vg_place_claim`   every vertex stores its index in its part's owner
//                         slot (an atomic store: any one of them wins).
//   2. `vg_place_owned`   the thread whose vertex won a slot evaluates the
//                         placement into the part's row (one writer a row).
//   3. `vg_place_vertex`  every vertex reads its part's row.
// An owner slot is read only after a vertex of this cluster wrote it, and a
// placement row only after its owner did, so the memory needs no clearing
// between workgroups (the pipelines are built without the zero-initialisation
// of workgroup memory). A part has a triangle in the cluster, so a cluster has
// no more parts than threads; bytes from `VG_PLACE_SLOTS` up have no slot, and
// their vertices evaluate the placement themselves.
//
// A cluster of an instance that is not composed skips all three: its vertices
// are placed by the cluster's transform, each by its own joints where the
// instance is skinned (`vg_posed_transform`).
//
// Requires vg_format.wgsl, vg_bindings.wgsl (+ the composed rules), vg_decode.wgsl, vg_skin.wgsl.

// Threads of the workgroup that holds a cluster: one a triangle.
const VG_CLUSTER_THREADS: u32 = 128u;
// Part slots of a cluster, each with a placement row.
const VG_PLACE_SLOTS: u32 = 128u;

var<workgroup> sh_part_owner: array<atomic<u32>, 128>;
var<workgroup> sh_part_place: array<mat4x4<f32>, 128>;

// The part byte of a vertex, or `VG_PLACE_NONE` for no vertex or a cluster that
// is not composed.
const VG_PLACE_NONE: u32 = 0xffffffffu;

// The two vertices of thread `lid`; either may be past the cluster's last.
fn vg_thread_vertices(lid: u32) -> vec2<u32> {
    return vec2<u32>(lid, lid + VG_CLUSTER_THREADS);
}

fn vg_place_part_of(c: VgInstanceContext, cs: u32, cl: VgCluster, v: u32, n_verts: u32) -> u32 {
    if !vg_ctx_composed(c) || v >= n_verts {
        return VG_PLACE_NONE;
    }
    return vgd_vertex_part(cs, cl, v);
}

// The parts of the thread's vertices `v`.
fn vg_place_part(c: VgInstanceContext, cs: u32, cl: VgCluster, v: vec2<u32>, n_verts: u32) -> vec2<u32> {
    return vec2<u32>(vg_place_part_of(c, cs, cl, v.x, n_verts), vg_place_part_of(c, cs, cl, v.y, n_verts));
}

fn vg_place_claim_one(part: u32, v: u32) {
    if part < VG_PLACE_SLOTS {
        atomicStore(&sh_part_owner[part], v);
    }
}

// Step 1. `part` is the thread's `vg_place_part`.
fn vg_place_claim(part: vec2<u32>, v: vec2<u32>) {
    vg_place_claim_one(part.x, v.x);
    vg_place_claim_one(part.y, v.y);
}

fn vg_place_owned_one(c: VgInstanceContext, cl: VgCluster, m: mat4x4<f32>, part: u32, v: u32) {
    if part < VG_PLACE_SLOTS {
        if atomicLoad(&sh_part_owner[part]) == v {
            sh_part_place[part] = vg_part_transform(c, cl, m, part);
        }
    }
}

// Step 2.
fn vg_place_owned(c: VgInstanceContext, cl: VgCluster, m: mat4x4<f32>, part: vec2<u32>, v: vec2<u32>) {
    vg_place_owned_one(c, cl, m, part.x, v.x);
    vg_place_owned_one(c, cl, m, part.y, v.y);
}

// Step 3: the matrix that places vertex `v` of part `part`
// (`vg_vertex_transform` of it).
fn vg_place_vertex(c: VgInstanceContext, cs: u32, cl: VgCluster, m: mat4x4<f32>, part: u32, v: u32) -> mat4x4<f32> {
    if part == VG_PLACE_NONE {
        return vg_posed_transform(c, cl, cs, m, v);
    }
    if part < VG_PLACE_SLOTS {
        return sh_part_place[part];
    }
    return vg_part_transform(c, cl, m, part);
}
