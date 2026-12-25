// Part placements of one composed cluster, computed once a part: shared by the
// kernels that hold a whole cluster in one workgroup of 128 threads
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
// Three steps, a `workgroupBarrier()` after each (the caller's, at the top
// level of its entry point):
//   1. `vg_place_claim`   every vertex thread stores its index in its part's
//                         owner slot (an atomic store: any one of them wins).
//   2. `vg_place_owned`   the thread that won a slot evaluates the placement
//                         into its own row (a thread writes no other row).
//   3. `vg_place_vertex`  every vertex thread reads its part's owner's row.
// An owner slot is read only after a vertex of this cluster wrote it, and a
// placement row only after its owner did, so the memory needs no clearing
// between workgroups (the pipelines are built without the zero-initialisation
// of workgroup memory). Bytes from `VG_PLACE_SLOTS` up have no slot: their
// vertices evaluate the placement themselves.
//
// A cluster of an instance that is not composed skips all three: its vertices
// are placed by the cluster's transform, each by its own joints where the
// instance is skinned (`vg_posed_transform`).
//
// Requires vg_format.wgsl, vg_bindings.wgsl (+ the composed rules), vg_decode.wgsl, vg_skin.wgsl.

// Part slots of a cluster, and placement rows: one a thread.
const VG_PLACE_SLOTS: u32 = 128u;

var<workgroup> sh_part_owner: array<atomic<u32>, 128>;
var<workgroup> sh_part_place: array<mat4x4<f32>, 128>;

// The part byte of this thread's vertex, or `VG_PLACE_NONE` for a thread with
// no vertex or a cluster that is not composed.
const VG_PLACE_NONE: u32 = 0xffffffffu;

fn vg_place_part(c: VgInstanceContext, cs: u32, cl: VgCluster, lid: u32, n_verts: u32) -> u32 {
    if !vg_ctx_composed(c) || lid >= n_verts {
        return VG_PLACE_NONE;
    }
    return vgd_vertex_part(cs, cl, lid);
}

// Step 1. `part` is the thread's `vg_place_part`.
fn vg_place_claim(part: u32, lid: u32) {
    if part < VG_PLACE_SLOTS {
        atomicStore(&sh_part_owner[part], lid);
    }
}

// Step 2.
fn vg_place_owned(c: VgInstanceContext, cl: VgCluster, m: mat4x4<f32>, part: u32, lid: u32) {
    if part < VG_PLACE_SLOTS {
        if atomicLoad(&sh_part_owner[part]) == lid {
            sh_part_place[lid] = vg_part_transform(c, cl, m, part);
        }
    }
}

// Step 3: the matrix that places this thread's vertex `lid` (`vg_vertex_transform`
// of it).
fn vg_place_vertex(c: VgInstanceContext, cs: u32, cl: VgCluster, m: mat4x4<f32>, part: u32, lid: u32) -> mat4x4<f32> {
    if part == VG_PLACE_NONE {
        return vg_posed_transform(c, cl, cs, m, lid);
    }
    if part < VG_PLACE_SLOTS {
        return sh_part_place[min(atomicLoad(&sh_part_owner[part]), VG_PLACE_SLOTS - 1u)];
    }
    return vg_part_transform(c, cl, m, part);
}
