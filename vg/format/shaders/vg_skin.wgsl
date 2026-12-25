// Skinned instances (`helio_vg_format::skin`: the page's skin block and the pose table,
// with their Rust mirrors). Append after `vg_decode.wgsl`, and declare
// `vg_poses: array<vec4<u32>>` before this text.
//
// A vertex of a skinned instance is placed by the instance's matrix times the weighted
// sum of its joints' (`vg_skin_blend`). Every stage that places vertices calls the same
// function of the same words, and a vertex two clusters share has the same influences in
// the same order in both, so a posed surface has no cracks of its own.

// `skin::PoseRow`, of the instance's `VgInstance::object_row`'s mesh instance.
struct VgPose {
    // The pose's first row of matrices in `vg_poses`, and that of the pose shown before.
    now: u32,
    before: u32,
    // How many joints each has; 0: the instance is shown at rest.
    joints: u32,
}

// The skin block of a cluster with `VG_CLUSTER_FLAG_SKINNED`, as words of `vg_page_pool`.
struct VgdSkin {
    // The first word of its list of joints, and how many it holds.
    list: u32,
    count: u32,
    // The first word of its vertices' influences (two a vertex).
    vertices: u32,
}

fn vg_pose_at_rest() -> VgPose { return VgPose(0u, 0u, 0u); }

// The pose of a skinned instance, from its context's `pose_row`.
fn vg_pose_of(row: u32) -> VgPose {
    if row >= arrayLength(&vg_poses) { return vg_pose_at_rest(); }
    let r = vg_poses[row];
    return VgPose(r.x, r.y, r.z);
}

fn vgd_skin(cluster_slot: u32, cl: VgCluster) -> VgdSkin {
    let page = vgd_page_word(cluster_slot);
    // The position block's fifth word: where the attribute records start.
    let attributes = vg_page_pool[page + (cl.vertex_offset >> 2u) + 4u];
    let word = page + ((attributes + vgd_vert_count(cl) * VGD_ATTR_STRIDE) >> 2u);
    let count = vg_page_pool[word];
    return VgdSkin(word + 1u, count, word + 1u + (count + 1u) / 2u);
}

// The skeleton's row of joint `i` of the cluster's list.
fn vgd_skin_joint(s: VgdSkin, i: u32) -> u32 {
    return (vg_page_pool[s.list + (i >> 1u)] >> ((i & 1u) * 16u)) & 0xffffu;
}

// Joint `joint`'s matrix of the pose whose matrices start at `first`: the three rows of
// an affine matrix, from the asset's rest pose to where the pose has it.
fn vg_joint_rows(first: u32, joint: u32) -> array<vec4<f32>, 3> {
    let at = first + joint * 3u;
    return array<vec4<f32>, 3>(
        bitcast<vec4<f32>>(vg_poses[at]),
        bitcast<vec4<f32>>(vg_poses[at + 1u]),
        bitcast<vec4<f32>>(vg_poses[at + 2u]),
    );
}

fn vg_rows_matrix(r: array<vec4<f32>, 3>) -> mat4x4<f32> {
    return mat4x4<f32>(
        vec4<f32>(r[0].x, r[1].x, r[2].x, 0.0),
        vec4<f32>(r[0].y, r[1].y, r[2].y, 0.0),
        vec4<f32>(r[0].z, r[1].z, r[2].z, 0.0),
        vec4<f32>(r[0].w, r[1].w, r[2].w, 1.0),
    );
}

// What moves local vertex `v` in the pose of `joints` matrices starting at `first`. A
// joint the pose does not have moves nothing (its weight goes to the others).
fn vg_skin_blend(s: VgdSkin, v: u32, first: u32, joints: u32) -> mat4x4<f32> {
    let names = vg_page_pool[s.vertices + v * 2u];
    let weights = vg_page_pool[s.vertices + v * 2u + 1u];
    var sum = array<vec4<f32>, 3>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    var total = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let weight = f32((weights >> (k * 8u)) & 0xffu);
        // The heaviest come first.
        if weight == 0.0 { break; }
        let joint = vgd_skin_joint(s, (names >> (k * 8u)) & 0xffu);
        if joint >= joints { continue; }
        let rows = vg_joint_rows(first, joint);
        sum[0] += rows[0] * weight;
        sum[1] += rows[1] * weight;
        sum[2] += rows[2] * weight;
        total += weight;
    }
    if total == 0.0 {
        return mat4x4<f32>(
            vec4<f32>(1.0, 0.0, 0.0, 0.0), vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 1.0, 0.0), vec4<f32>(0.0, 0.0, 0.0, 1.0));
    }
    let each = 1.0 / total;
    return vg_rows_matrix(array<vec4<f32>, 3>(sum[0] * each, sum[1] * each, sum[2] * each));
}
