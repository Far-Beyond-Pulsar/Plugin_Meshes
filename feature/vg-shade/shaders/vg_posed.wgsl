// A skinned instance's triangles as its pose has them, in its asset's space: what the
// raster placed (`vg_posed_transform`), with the normals and tangents that turn with it.
// Composed after `helio_vg_format::skin`, `vg_common.wgsl` and the shared decode.

/// The pose of `inst` (row `row_word`), whose triangle is of cluster `cluster`; without
/// joints when it is shown at rest, as every instance that is not skinned.
fn vgs_pose(inst: VgInstance, row_word: u32, cluster: VgCluster) -> VgPose {
    if (inst.flags & VG_INST_SKINNED) == 0u || (cluster.flags & VG_CLUSTER_FLAG_SKINNED) == 0u {
        return vg_pose_at_rest();
    }
    // The mesh instance the row is of, its first word (`vg_context_pose_row`).
    return vg_pose_of(vgs_row_read(row_word));
}

/// Point `p` moved by `m`.
fn vgs_moved(m: mat4x4<f32>, p: vec3<f32>) -> vec3<f32> {
    return (m * vec4<f32>(p, 1.0)).xyz;
}

/// Unit direction `d` of a surface turned by `m`. As the skin cache turns the classic
/// drawers': by the matrix itself, which is exact while the joints only turn and move.
fn vgs_turned(m: mat4x4<f32>, d: vec3<f32>) -> vec3<f32> {
    return normalize(mat3x3<f32>(m[0].xyz, m[1].xyz, m[2].xyz) * d);
}
