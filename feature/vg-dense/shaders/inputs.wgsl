// Scene-side inputs of the Tier-3-NonRT kernels (reconciled in T10a).
//
//   cull_state       helio-pass-vg-cull `state` words: the per-phase, per-bin
//                    {first, count} ranges of the unified visible list live at
//                    word CULL_RANGES + phase * 12 + bin * 2.
//   visible          the cull's `visible_clusters` {instance, cluster_slot},
//                    indexed by the UNIFIED index (`bin * bin_capacity + k`),
//                    which is also the `vis_pack` cluster index of the ids.
//   vg_page_pool     helio-vg-stream page pool        (binding 3, decode_bindings_wgsl)
//   vg_asset_quant   helio-vg-stream lattice per asset (binding 4)
//   vg_instances     GpuVgInstance rows (asset_slot, object_row)
//   vg_objects       scene-join `static_objects`, 240-byte rows (transform = words 4..20)
//   vg_composed_objects / vg_composed_parts  (bindings 15, 16) the rows and
//                    part table of `VG_INST_COMPOSED` instances
//                    (`helio_vg_format::composed`); objects are read through
//                    `dense_object` (`helio_vg_format::object_row_wgsl`)
//
// All tiers' clusters are binned, not just the dense bin: a dense tile
// REPLACES whatever Tier 1/2 drew there, so it must see every overlapping
// cluster of both cull phases.
@group(0) @binding(1) var<storage, read> cull_state: array<u32>;
@group(0) @binding(2) var<storage, read> visible: array<VgVisibleCluster>;
@group(0) @binding(5) var<storage, read> vg_instances: array<VgInstance>;

struct DenseObject {
    head:      array<u32, 4>,
    transform: array<array<f32, 4>, 4>,
    rest:      array<u32, 40>,
}
@group(0) @binding(10) var<storage, read> vg_objects: array<DenseObject>;
@group(0) @binding(15) var<storage, read> vg_composed_objects: array<DenseObject>;
@group(0) @binding(16) var<storage, read> vg_composed_parts: VgComposedTable;

// The instance's own transform (its object row's).
fn dense_object_xform(v: VgVisibleCluster) -> mat4x4<f32> {
    let t = dense_object(vg_instances[v.instance], 0u).transform;
    return mat4x4<f32>(
        vec4<f32>(t[0][0], t[0][1], t[0][2], t[0][3]),
        vec4<f32>(t[1][0], t[1][1], t[1][2], t[1][3]),
        vec4<f32>(t[2][0], t[2][1], t[2][2], t[2][3]),
        vec4<f32>(t[3][0], t[3][1], t[3][2], t[3][3]),
    );
}

// The transform of cluster `c`'s instance: what places its vertices, except a
// composed instance's, whose parts are placed per vertex (`dense_vertex_xform`).
fn dense_xform(v: VgVisibleCluster, c: VgCluster) -> mat4x4<f32> {
    return dense_object_xform(v);
}

fn dense_composed_ref(inst: VgInstance) -> VgComposedRef {
    let row = dense_object(inst, 0u);
    return VgComposedRef(row.rest[VG_COMPOSED_ROW_PARTS_WORD - 20u], row.rest[VG_COMPOSED_ROW_RANK_WORD - 20u]);
}

// The matrix placing local vertex `i` of cluster `c`, `m` its `dense_xform`:
// `m`, or for a composed instance `m` times the vertex's part's placement
// (`vg_composed_matrix`, the cull's and raster's rule).
fn dense_vertex_xform(v: VgVisibleCluster, c: VgCluster, m: mat4x4<f32>, i: u32) -> mat4x4<f32> {
    let inst = vg_instances[v.instance];
    if !vg_inst_composed(inst) { return m; }
    let part = vg_cluster_part(c) + vgd_vertex_part(v.cluster_slot, c, i);
    return vg_composed_matrix(dense_composed_ref(inst), part, m, params.view_proj, f32(params.viewport.y));
}

// How far, in pixels, a composed cluster's enlarged parts reach past its
// bounds (`vg_composed_growth_px`); 0 for any other.
fn dense_growth_px(v: VgVisibleCluster, c: VgCluster) -> f32 {
    let inst = vg_instances[v.instance];
    if !vg_inst_composed(inst) { return 0.0; }
    return vg_composed_growth_px(dense_composed_ref(inst), vg_cluster_part(c));
}

fn dense_asset(v: VgVisibleCluster) -> u32 {
    return vg_instances[v.instance].asset_slot;
}

// Cluster-list entries (`slot_lists`) are unified visible indices; bit 31 tags
// an entry that came from a masked (alpha-tested) cull bin, so the opaque and
// the masked peel pipelines each take their own class.
const LIST_MASKED_BIT: u32 = 0x80000000u;
const LIST_INDEX_MASK: u32 = 0x7fffffffu;
