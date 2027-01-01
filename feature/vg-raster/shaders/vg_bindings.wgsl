//!use helio_prelude
//!use mesh_draw_rows
//!use mesh_representation
// Group 0 of every virtual-geometry raster kernel: the scene-side inputs.
// Prepended after `helio_vg_format::WGSL`; `vg_page_pool` / `vg_asset_quant`
// (bindings 1 and 2) are declared by `helio_vg_format::decode_bindings_wgsl`
// and consumed by the shared `helio_vg_format::DECODE_WGSL`. Binding
// visibility is VERTEX for the Tier 1 pipeline and COMPUTE for the others;
// the declarations are identical.
//
// Inputs (all produced by other crates):
//   vg_page_pool   helio-vg-stream page pool (PAGE_BYTES per slot)
//   vg_asset_quant helio-vg-stream `vg_asset_quant` (origin.xyz, step.w) by asset slot
//   vg_visible     helio-pass-vg-cull `visible_clusters`: {instance, cluster_slot}
//   vg_instances   `vg_instances` (GpuVgInstance rows)
//   vg_objects     scene join `static_objects` (240-byte / 60-word rows)
//   vg_published_objects  the rows `VG_INST_PUBLISHED` instances index (same layout)
//   vg_composed_parts    their part rows and this frame's thinning
//                        (`helio_vg_format::composed`)
//   vg_contexts          the cull's `VgInstanceContext` rows (one an instance it
//                        walked), or a zero row
//   vg_poses             the poses of skinned instances (`helio_vg_format::skin`)
// Object rows are read through `vg_object` (`helio_vg_format::object_row_wgsl`),
// contexts through `vg_context` (`helio_vg_format::instance_context_wgsl`).


// Row of the scene join's `static_objects` buffer (`StaticObjectComponent`,
// 60 words = 240 bytes).
struct VgObject {
    head:      array<u32, 4>,
    transform: array<array<f32, 4>, 4>,
    rest:      array<u32, 40>,
}

struct VgRasterParams {
    width:        u32,
    height:       u32,
    tiles_x:      u32,
    tiles_y:      u32,
    // bit 0: cull back faces (software tiers; Tier 1 culls in the pipeline); bit 1: count tiles.
    flags:        u32,
    tile_bin_cap: u32,
    view_index:   u32,
    // Word offset of `{first, count}` of the software bin in `vg_sw_meta`.
    sw_meta_word: u32,
    // `ImpostorSwitch::pixels` and `dissolve_band`; the band is 0 unless the
    // view dissolves its instances into impostors.
    switch_pixels: f32,
    dissolve_band: f32,
    // The frame's number, as the other drawers of the view have it.
    frame:        u32,
    // First element of `vg_visible` holding level fade words, 0: none.
    fade_base:    u32,
}

const VG_FLAG_CULL_BACK: u32 = 1u;
// Bit 1: the software kernels count tile triangles and hits into `tile_counters`.
const VG_FLAG_COUNT_TILES: u32 = 2u;
// Workgroups per row of the indirect software dispatch (cull `SW_GROUP_WIDTH`).
const VG_SW_ROW: u32 = 32768u;

@group(0) @binding(0) var<storage, read> vg_cameras:   array<Camera>;
// binding 1: vg_page_pool, binding 2: vg_asset_quant (decode_bindings_wgsl)
@group(0) @binding(3) var<storage, read> vg_visible:   array<VgVisibleCluster>;
@group(0) @binding(4) var<storage, read> vg_instances: array<VgInstance>;
@group(0) @binding(5) var<storage, read> vg_objects:   array<VgObject>;
@group(0) @binding(6) var<uniform>       vg_params:    VgRasterParams;
@group(0) @binding(7) var<storage, read> vg_published_objects: array<VgObject>;
@group(0) @binding(8) var<storage, read> vg_composed_parts: VgComposedTable;
// The run's instance contexts (`helio_vg_format::VgRun::instance_context`), or
// one zero row while its cull publishes none. Read through `vg_context`
// (`helio_vg_format::instance_context_wgsl`, appended after this text), which
// builds the same row from the object row when the cull wrote none.
@group(0) @binding(9) var<storage, read> vg_contexts: array<VgInstanceContext>;
// binding 10: vg_poses (`helio_vg_format::skin::poses_binding_wgsl`)
// binding 11: the tiles of a depth-only draw (vg_depth_tiles.wgsl)
// The frame's coordinate spaces: a row in a rigid frame is relative to it. The cull's
// contexts are placed already.
@group(0) @binding(12) var<storage, read> coordinate_spaces: array<mat4x4<f32>>;

// Takes what `row` holds to the frame (`flags` is word 58 of the row).
fn vg_object_space(row: VgObject) -> mat4x4<f32> {
    return coordinate_spaces[instance_coordinate_space(row.rest[38])];
}

// The row's own bounding sphere (`bounds`, words 48..51 of the row), relative to its
// space: what the dissolve is keyed by in every representation of an instance.
fn vg_object_bounds(row: VgObject) -> vec4<f32> {
    return bitcast<vec4<f32>>(vec4<u32>(row.rest[28], row.rest[29], row.rest[30], row.rest[31]));
}

fn vg_object_matrix(row: VgObject) -> mat4x4<f32> {
    let t = row.transform;
    return vg_object_space(row) * mat4x4<f32>(
        vec4<f32>(t[0][0], t[0][1], t[0][2], t[0][3]),
        vec4<f32>(t[1][0], t[1][1], t[1][2], t[1][3]),
        vec4<f32>(t[2][0], t[2][1], t[2][2], t[2][3]),
        vec4<f32>(t[3][0], t[3][1], t[3][2], t[3][3]),
    );
}

// Everything a kernel needs of a cluster's instance comes from its context
// (`vg_context(vis.instance)`, 80 bytes, read once a cluster): the model, the
// asset, the flags and a composed instance's two words. Only the section's
// material (`vg_material_of`) and the dissolve (`vg_dissolved`) read an object
// row.

fn vg_ctx_composed(c: VgInstanceContext) -> bool {
    return (c.flags & VG_INST_COMPOSED) != 0u;
}

// The context as the instance the object accessor takes (its rows by section).
fn vg_ctx_instance(c: VgInstanceContext) -> VgInstance {
    return VgInstance(c.asset_slot, c.flags, c.err_scale, c.object_row);
}

// `GpuMaterial` row of cluster `cl`: section `material_slot` of the instance is
// the object row's material.
fn vg_material_of(c: VgInstanceContext, cl: VgCluster) -> u32 {
    return vg_object(vg_ctx_instance(c), vgd_material(cl)).head[2];
}

// Whether the instance of the last `vg_cluster_transform` shows its other faces
// (`VG_INST_REVERSED_FACES`): `vg_is_mirrored` answers for that cluster.
var<private> vg_reversed: bool = false;
// The camera that instance is drawn with: the kernel's view, or the instance's own of
// a cull of several (`vg_inst_view`).
var<private> vg_drawn_view: u32 = 0u;

// The transform of the cluster's object: what places its vertices, except a
// composed instance's, whose parts are placed each by its own rule
// (`vg_part_transform`).
fn vg_cluster_transform(c: VgInstanceContext) -> mat4x4<f32> {
    vg_reversed = (c.flags & VG_INST_REVERSED_FACES) != 0u;
    vg_drawn_view = vg_params.view_index + vg_inst_view(c.flags);
    return vg_context_matrix(c);
}

// The matrix that places the vertices of part `offset` of composed cluster
// `cl` (the vertex's byte, `vgd_vertex_part`), `m` the cluster's
// `vg_cluster_transform`: `m` times the part's placement (`vg_composed_place_at`
// with the dither's wider set: its enlargement, or collapsed when thinned out;
// each pixel is then kept by `vg_part_keep`).
// It depends on the part alone, so a kernel that holds a whole cluster computes
// it once a part (`vg_cluster_place.wgsl`).
fn vg_part_transform(c: VgInstanceContext, cl: VgCluster, m: mat4x4<f32>, offset: u32) -> mat4x4<f32> {
    return vg_composed_matrix_dithered(VgComposedRef(c.parts_base, c.rank_base), vg_cluster_part(cl) + offset, m,
        vg_cameras[vg_drawn_view].view_proj, vg_composed_height());
}

// The pixels a composed part's size is measured in: the view's height, or, for a draw with no
// screen (a shadow face, whose params are zero), the texels its camera carries (`view_info.x`).
fn vg_composed_height() -> f32 {
    if vg_params.height != 0u { return f32(vg_params.height); }
    return f32(vg_cameras[vg_drawn_view].view_info.x);
}

// The matrix that places local vertex `v` of a cluster `cl` (slot `cs`) that is
// not composed: `m`, times what the pose of a skinned instance moves it by.
fn vg_posed_transform(c: VgInstanceContext, cl: VgCluster, cs: u32, m: mat4x4<f32>, v: u32) -> mat4x4<f32> {
    if (c.flags & VG_INST_SKINNED) == 0u || (cl.flags & VG_CLUSTER_FLAG_SKINNED) == 0u {
        return m;
    }
    let pose = vg_pose_of(vg_context_pose_row(c));
    if pose.joints == 0u {
        return m;
    }
    return m * vg_skin_blend(vgd_skin(cs, cl), v, pose.now, pose.joints);
}

// The matrix that places local vertex `v` of cluster `cl` (slot `cs`):
// `vg_posed_transform`, or for a composed instance its part's `vg_part_transform`.
fn vg_vertex_transform(c: VgInstanceContext, cl: VgCluster, cs: u32, m: mat4x4<f32>, v: u32) -> mat4x4<f32> {
    if !vg_ctx_composed(c) {
        return vg_posed_transform(c, cl, cs, m, v);
    }
    return vg_part_transform(c, cl, m, vgd_vertex_part(cs, cl, v));
}

// What this raster keeps of the pixels of the part that owns local vertex `v`
// of composed cluster `cl` (`m` its `vg_cluster_transform`):
// `vg_composed_keep`, every pixel for anything else.
fn vg_part_keep(c: VgInstanceContext, cs: u32, cl: VgCluster, m: mat4x4<f32>, v: u32) -> u32 {
    if !vg_ctx_composed(c) || vg_composed_dither() <= 1.0 {
        return VG_COMPOSED_KEEP_ALL;
    }
    return vg_composed_keep(VgComposedRef(c.parts_base, c.rank_base), vg_cluster_part(cl) + vgd_vertex_part(cs, cl, v), m,
        vg_cameras[vg_drawn_view].view_proj, vg_composed_height());
}

// Whether the dither of thinned parts leaves this pixel to what is behind
// (`keep` of `vg_part_keep`): the hand-over's mask (`mesh_dissolve_keeps_geometry`),
// still without a temporal resolve, moving with the frame under one.
fn vg_dithered_out(keep: u32, pixel: vec2<i32>) -> bool {
    if keep == VG_COMPOSED_KEEP_ALL {
        return false;
    }
    return !mesh_dissolve_keeps_geometry(vec2<u32>(pixel), keep >> 16u, vg_cameras[vg_params.view_index],
        vg_params.frame, keep & 0xffffu);
}

// The level fade word of visible entry `ii`: the pixels of the fade it keeps, `lo | hi << 16`
// (the cull's `level_share`); every pixel without a level cross-fade.
fn vg_level_fade(ii: u32) -> u32 {
    if vg_params.fade_base == 0u {
        return VG_LEVEL_FADE_ALL;
    }
    let e = vg_visible[vg_params.fade_base + ii / 2u];
    return select(e.instance, e.cluster_slot, (ii & 1u) == 1u);
}

// Whether another level of the same surface owns this pixel: one dither value a pixel and
// instance (the hand-over's, so the two compose), kept by the level whose interval holds it.
fn vg_level_faded_out(fade: u32, instance: u32, pixel: vec2<i32>) -> bool {
    if fade == VG_LEVEL_FADE_ALL {
        return false;
    }
    let center = vg_object_bounds(vg_object(vg_instances[instance], 0u)).xyz;
    let camera = vg_cameras[vg_params.view_index];
    let value = mesh_dissolve_mask(vec2<u32>(pixel), mesh_dissolve_key(center), mesh_dissolve_frame(camera, vg_params.frame));
    return value < (fade & 0xffffu) || value >= (fade >> 16u);
}

const VG_LEVEL_FADE_ALL: u32 = 0x80000000u;

// Whether `mv` places every point at one point: a part thinned out this frame
// (`vg_composed_place_at` collapses it to its centre), or an object of no size.
fn vg_collapsed(mv: mat4x4<f32>) -> bool {
    return all(mv[0].xyz == vec3<f32>(0.0)) && all(mv[1].xyz == vec3<f32>(0.0)) && all(mv[2].xyz == vec3<f32>(0.0));
}

// Local vertex `i` placed by `mv` (homogeneous, frame space). A collapsed
// placement puts every vertex at its last column, so the vertex is not decoded:
// the product is that column exactly (the other three are zero).
fn vg_placed_point(mv: mat4x4<f32>, h: VgdPos, i: u32) -> vec4<f32> {
    if vg_collapsed(mv) {
        return mv[3];
    }
    return mv * vec4<f32>(vgd_pos(h, i), 1.0);
}

// A placed point in clip space.
fn vg_placed_clip(world: vec4<f32>) -> vec4<f32> {
    return vg_cameras[vg_drawn_view].view_proj * world;
}

// Winding flips under a negative-determinant (mirrored) transform, and in a
// mirrored view (a planar reflection, `helio_core::view`), and for an instance
// that shows its other faces; two of them flip it back.
fn vg_is_mirrored(m: mat4x4<f32>) -> bool {
    let view_mirrored = (vg_cameras[vg_drawn_view].view_info.y & HELIO_VIEW_MIRRORED) != 0u;
    return (dot(cross(m[0].xyz, m[1].xyz), m[2].xyz) < 0.0) != (view_mirrored != vg_reversed);
}

// Whether the view clips `world_pos` (frame space) at its plane. Only the
// hardware raster tests it per pixel (in pipelines built for a clipped view):
// the cull sends every cluster crossing the plane there and drops the ones
// wholly behind it.
fn vg_view_clipped(world_pos: vec3<f32>) -> bool {
    return helio_view_clipped(vg_cameras[vg_params.view_index].view_info.y, vg_cameras[vg_params.view_index].clip_plane, world_pos);
}

// The frame-space position of pixel (x, y) at reversed-Z depth `depth`.
fn vg_pixel_world(x: i32, y: i32, depth: f32) -> vec3<f32> {
    let ndc = vec2<f32>(
        (f32(x) + 0.5) / f32(vg_params.width) * 2.0 - 1.0,
        1.0 - (f32(y) + 0.5) / f32(vg_params.height) * 2.0,
    );
    let h = vg_cameras[vg_params.view_index].view_proj_inv * vec4<f32>(ndc, depth, 1.0);
    return h.xyz / h.w;
}


// Whether the pipeline tests the dissolve (`dissolve_constants`): only a switch
// with a band does, so the default raster is the one without the test.
override VG_DISSOLVE: bool = false;
// The same for a level each object row carries (`first_index` of a row with
// `INSTANCE_FLAG_SET`): a run of sets that fade out over a distance.
override VG_ROW_DISSOLVE: bool = false;

// Whether the impostor owns this pixel of `instance` in the switch's dissolve
// band (`mesh_dissolve_level`), so the clusters draw nothing there. A ready
// impostor draws the complementary pixels (`impostor_gbuffer.wgsl` asks
// `mesh_dissolve_keeps_impostor` of the same instance key).
fn vg_dissolved(instance: u32, pixel: vec2<i32>) -> bool {
    if VG_ROW_DISSOLVE {
        let row = vg_object(vg_instances[instance], 0u);
        let center = vg_object_bounds(row).xyz;
        // `first_index` (word 53 of the row).
        return !mesh_dissolve_keeps_geometry(vec2<u32>(pixel), mesh_dissolve_key(center),
            vg_cameras[vg_params.view_index], vg_params.frame, row.rest[33]);
    }
    if !VG_DISSOLVE {
        return false;
    }
    let inst = vg_instances[instance];
    if (inst.flags & VG_INST_IMPOSTOR) == 0u {
        return false;
    }
    let row = vg_object(inst, 0u);
    let bounds = vg_object_bounds(row);
    let sphere = placed_sphere(vg_object_space(row), bounds);
    let camera = vg_cameras[vg_params.view_index];
    let ratio = mesh_impostor_switch_ratio(camera, sphere.w,
        distance(sphere.xyz, camera.position_near.xyz), f32(vg_params.height), vg_params.switch_pixels);
    let level = mesh_dissolve_level(ratio, vg_params.dissolve_band);
    return !mesh_dissolve_keeps_geometry(vec2<u32>(pixel), mesh_dissolve_key(bounds.xyz), camera, vg_params.frame, level);
}
