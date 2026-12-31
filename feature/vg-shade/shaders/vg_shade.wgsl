// vg_shade: material evaluation of resolved virtual-geometry pixels, writing
// the classic G-buffer layout. This file is the MIDDLE of the shader module;
// `lib.rs::shade_program` splices, around it, the G-buffer program's
// Camera/Globals (before) and compute_velocity (after), over the materials'
// snippets (the row, the texture table, default_pbr_surface).
//
// A kernel of the materials' compute evaluation (`helio_mats::compute`,
// `VgShade`'s `MaterialKernel`): its points are the screen's pixels in tile
// order (`vgs_point_pixel`), so a workgroup shades a square of them, each
// naming the program `vis_resolve` found for its surface (the row's material
// class and graph). Each program is this kernel with the class's template and
// the material's graph composed after it, as into the classic G-buffer's
// (`RadiantTemplate::compose`), lowered to explicit gradients, so the material
// evaluator IS the classic one, graphs and template overrides included. It runs
// over one program's bin of pixels, or, while every pixel takes the
// table-driven program, over the pixels themselves.

struct Params {
    width: u32,
    height: u32,
    flags: u32,
    _p: u32,
    pixel_count: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

// Same fields as the classic fragment input, minus the rasterizer builtin:
// `clip_position.xy` is the pixel centre in pixels and `.z` the resolved depth.
struct VertexOutput {
    clip_position:     vec4<f32>,
    world_position:    vec3<f32>,
    world_normal:      vec3<f32>,
    tex_coords:        vec2<f32>,
    world_tangent:     vec3<f32>,
    bitangent_sign:    f32,
    material_id:       u32,
    lightmap_uv:       vec2<f32>,
    prev_clip_position: vec4<f32>,
    // `MESH_MARK_*`: moves by itself this frame (`compute_velocity`: the classic
    // stage's rule, its transform or its coordinate space changed), takes no decals.
    marks:             u32,
}

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform>       globals: Globals;
@group(0) @binding(2) var<storage, read> static_objects: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> coordinate_spaces: array<mat4x4<f32>>;
@group(0) @binding(4) var<storage, read> coordinate_spaces_prev: array<mat4x4<f32>>;
@group(0) @binding(5) var<storage, read> visible: array<VgVisibleCluster>;
// Shared decode inputs (helio_vg_format::DECODE_WGSL).
@group(0) @binding(6) var<storage, read> vg_asset_quant: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> vg_instances: array<VgInstance>;
@group(0) @binding(8) var<storage, read> vg_page_pool: array<u32>;
@group(0) @binding(9) var<uniform>       params: Params;
// The resolve's payload (id, a ray-traced hit's barycentrics: `vgs_payload_bary`)
// and depth.
@group(0) @binding(10) var payload_tex: texture_2d<u32>;
@group(0) @binding(11) var resolved_depth: texture_2d<f32>;
@group(0) @binding(13) var<storage, read> instance_remaps: array<u32>;
@group(0) @binding(14) var<uniform> view_remaps: HelioViewRemaps;
// Composed instances' rows (`static_objects`' layout) and part table.
@group(0) @binding(15) var<storage, read> vg_published_words: array<vec4<u32>>;
@group(0) @binding(16) var<storage, read> vg_composed_parts: VgComposedTable;
// The frame's G-buffer targets, written as storage.
@group(0) @binding(17) var out_albedo: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(18) var out_normal: texture_storage_2d<r32uint, write>;
@group(0) @binding(19) var out_orm: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(20) var out_emissive: texture_storage_2d<r32uint, write>;
@group(0) @binding(21) var out_lobes: texture_storage_2d<rg32uint, write>;
@group(0) @binding(22) var out_specular: texture_storage_2d<r32uint, write>;
@group(0) @binding(23) var out_velocity: texture_storage_2d<rgba16float, write>;
// Binding 24 (`vg_poses`) is declared by the text of `helio_vg_format::skin`.

const FLAG_CONTENT_REMAPS: u32 = 32u;

@group(1) @binding(0) var<storage, read>    materials:          array<GpuMaterial>;
@group(1) @binding(1) var<storage, read>    material_textures:  array<MaterialTextureData>;
//!declare scene_texture_table(1, 2)
// The mip each texture slot is read at this frame (`material_surface.wgsl`, `texture_demand_note`).
//!declare texture_demand(1, 2)
// Group 2: the dispatch (`//!use material_dispatch`).

// The pixel's screen-space UV derivatives and the geometric normal's
// (analytic, from the exact barycentrics of the neighbouring pixel centres)
// are the materials' explicit gradients (`//!use material_gradients`:
// `material_duv_dx` / `_dy`, `material_dn_dx` / `_dy`): compute shaders have
// no implicit derivatives, so the composed program is lowered to read every
// texture at them (`helio_mats::shader::explicit_gradients`).

// Whether the triangle's winding is reversed on screen for the same reasons the
// raster reverses it (`vg_is_mirrored`, vg_bindings.wgsl): a negative-determinant
// object transform, xor a mirrored view (a planar reflection).
fn vgs_transform_mirrored(m: mat4x4<f32>, view_flags: u32) -> bool {
    let view_mirrored = (view_flags & HELIO_VIEW_MIRRORED) != 0u;
    return (dot(cross(m[0].xyz, m[1].xyz), m[2].xyz) < 0.0) != view_mirrored;
}

// The rasterizer's `front_facing` for the triangle with clip vertices c0..c2:
// counter-clockwise on screen (the raster's front, `vg_tri_setup`), the
// vertices swapped back for a mirrored winding. The sign of the determinant of
// the homogeneous (x, y, w) rows is the signed area before the perspective
// divide, so it holds for a triangle crossing the near plane too.
fn vgs_front_facing(c0: vec4<f32>, c1: vec4<f32>, c2: vec4<f32>, mirrored: bool) -> bool {
    let det = dot(vec3<f32>(c0.x, c0.y, c0.w), cross(vec3<f32>(c1.x, c1.y, c1.w), vec3<f32>(c2.x, c2.y, c2.w)));
    return (det > 0.0) != mirrored;
}

@compute @workgroup_size(64)
fn vg_shade(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    // A pixel of this program's bin, or, unbinned, any pixel (one with no
    // virtual-geometry surface returns at its payload).
    let point = material_dispatch_point(wg, li);
    if point.index == MATERIAL_POINT_NONE || point.index >= params.pixel_count {
        return;
    }
    let px = vgs_point_pixel(point.index, vec2<u32>(params.width, params.height));
    let ipx = vec2<i32>(px);

    let vis_id = textureLoad(payload_tex, ipx, 0).x;
    if vis_id == VGS_INVALID {
        return;
    }

    let vis = visible[vg_vis_cluster(vis_id)];
    let cs = vis.cluster_slot;
    let cluster = vgd_load_cluster(cs);
    let inst = vg_instances[vis.instance];
    let row_word = vgs_row(inst, cluster.counts_material >> 16u);

    let blk = vgd_pos_block(cs, cluster, inst.asset_slot);
    let tri = vgd_tri(cs, cluster, vg_vis_tri(vis_id));
    var p0 = vgd_pos(blk, tri.x);
    var p1 = vgd_pos(blk, tri.y);
    var p2 = vgd_pos(blk, tri.z);
    var a0 = vgd_attr(cs, blk, tri.x);
    var a1 = vgd_attr(cs, blk, tri.y);
    var a2 = vgd_attr(cs, blk, tri.z);
    // Where the asset had the corners last frame: only a pose moves them in it.
    var before0 = p0;
    var before1 = p1;
    var before2 = p2;
    let pose = vgs_pose(inst, row_word, cluster);
    if pose.joints != 0u {
        let skin = vgd_skin(cs, cluster);
        let m0 = vg_skin_blend(skin, tri.x, pose.now, pose.joints);
        let m1 = vg_skin_blend(skin, tri.y, pose.now, pose.joints);
        let m2 = vg_skin_blend(skin, tri.z, pose.now, pose.joints);
        if pose.before != pose.now {
            before0 = vgs_moved(vg_skin_blend(skin, tri.x, pose.before, pose.joints), p0);
            before1 = vgs_moved(vg_skin_blend(skin, tri.y, pose.before, pose.joints), p1);
            before2 = vgs_moved(vg_skin_blend(skin, tri.z, pose.before, pose.joints), p2);
        }
        p0 = vgs_moved(m0, p0);
        p1 = vgs_moved(m1, p1);
        p2 = vgs_moved(m2, p2);
        if pose.before == pose.now {
            before0 = p0;
            before1 = p1;
            before2 = p2;
        }
        a0.normal = vgs_turned(m0, a0.normal);
        a1.normal = vgs_turned(m1, a1.normal);
        a2.normal = vgs_turned(m2, a2.normal);
        a0.tangent = vgs_turned(m0, a0.tangent);
        a1.tangent = vgs_turned(m1, a1.tangent);
        a2.tangent = vgs_turned(m2, a2.tangent);
    }
    let part_row = vgs_part_row(cs, cluster, tri.x);

    let cam = cameras[0];
    // The row's words outside its matrices: each the third of its four.
    let material_slot = vgs_row_read4(row_word + VGS_OBJ_MATERIAL_SLOT).z;
    let row_vertex_offset = vgs_row_read4(row_word + VGS_OBJ_VERTEX_OFFSET).z;
    let row_flags = vgs_row_read4(row_word + VGS_OBJ_FLAGS).z;
    let space_id = vgs_flags_space(row_flags);
    let space = coordinate_spaces[space_id];
    let space_prev = coordinate_spaces_prev[space_id];
    let space_rot = mat3x3<f32>(space[0].xyz, space[1].xyz, space[2].xyz);
    // A composed part's enlargement applies to both frames (its motion is the
    // row's; the enlargement's own change between frames is not motion).
    let row_transform = vgs_obj_mat4(row_word + VGS_OBJ_TRANSFORM);
    var transform = row_transform;
    var prev_model = vgs_obj_mat4(row_word + VGS_OBJ_PREV_TRANSFORM);
    if vg_inst_composed(inst) {
        let enlarge = vgs_enlargement(row_word, row_transform, part_row, f32(params.height));
        transform = transform * enlarge;
        prev_model = prev_model * enlarge;
    }

    let w0 = (space * (transform * vec4<f32>(p0, 1.0))).xyz;
    let w1 = (space * (transform * vec4<f32>(p1, 1.0))).xyz;
    let w2 = (space * (transform * vec4<f32>(p2, 1.0))).xyz;
    let c0 = cam.proj * (cam.view * vec4<f32>(w0, 1.0));
    let c1 = cam.proj * (cam.view * vec4<f32>(w1, 1.0));
    let c2 = cam.proj * (cam.view * vec4<f32>(w2, 1.0));

    // Analytic UV derivatives from the exact barycentrics of the pixel and its
    // +x / +y neighbours (the pixel ray differentials).
    let size = vec2<f32>(f32(params.width), f32(params.height));
    let centre = vec2<f32>(px) + vec2<f32>(0.5);
    let ndc = vgs_pixel_ndc(centre, size);
    let ndc_step = vec2<f32>(2.0, -2.0) / size;
    let cells = vg_is_cells(cluster);
    var bary = VgsBary(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    // From a cell's middle to the pixel, across its square.
    var across = vec3<f32>(0.0);
    if cells {
        let per_ndc = c0.w / vec2<f32>(cam.proj[0][0], cam.proj[1][1]);
        let to = (ndc - c0.xy / c0.w) * per_ndc;
        across = vec3<f32>(cam.view[0].x, cam.view[1].x, cam.view[2].x) * to.x + vec3<f32>(cam.view[0].y, cam.view[1].y, cam.view[2].y) * to.y;
    } else {
        bary = vgs_bary_steps(c0, c1, c2, ndc, ndc_step);
    }
    let bc = bary.at;
    let b = vgs_covered_bary(bc);
    let bx = bc + bary.dx;
    let by = bc + bary.dy;
    material_duv_dx = a0.uv0 * bary.dx.x + a1.uv0 * bary.dx.y + a2.uv0 * bary.dx.z;
    material_duv_dy = a0.uv0 * bary.dy.x + a1.uv0 * bary.dy.y + a2.uv0 * bary.dy.z;
    if cells {
        // As much of the texture as the surface has that fills the pixel.
        let pixel = abs(ndc_step) * c0.w / vec2<f32>(cam.proj[0][0], cam.proj[1][1]) / max(vg_cell_scale(transform), 1.0e-30);
        material_duv_dx = vec2<f32>(pixel.x * vg_cell_uv_density(cluster), 0.0);
        material_duv_dy = vec2<f32>(0.0, pixel.y * vg_cell_uv_density(cluster));
    }
    // An upscaled view reads finer levels (`UpscaleOptions`).
    let texture_footprint = exp2(bitcast<f32>(cam.view_info.x));
    material_duv_dx *= texture_footprint;
    material_duv_dy *= texture_footprint;

    let normal0 = vgs_row_read4(row_word + VGS_OBJ_NORMAL_MAT);
    let normal1 = vgs_row_read4(row_word + VGS_OBJ_NORMAL_MAT + 4u);
    let nm0 = bitcast<vec3<f32>>(normal0.xyz);
    let nm1 = bitcast<vec3<f32>>(normal1.xyz);
    let nm2 = vgs_obj_vec4(row_word + VGS_OBJ_NORMAL_MAT + 8u).xyz;
    let normal_mat = space_rot * mat3x3<f32>(nm0, nm1, nm2) * vgs_normal_pre(inst, row_word, row_transform, part_row, f32(params.height));
    let model_mat3 = space_rot * mat3x3<f32>(transform[0].xyz, transform[1].xyz, transform[2].xyz);

    var input: VertexOutput;
    input.clip_position = vec4<f32>(centre, textureLoad(resolved_depth, ipx, 0).x, 1.0);
    input.world_position = w0 * b.x + w1 * b.y + w2 * b.z + across;
    input.world_normal = normalize(normal_mat * (a0.normal * b.x + a1.normal * b.y + a2.normal * b.z));
    let n_c = normalize(normal_mat * (a0.normal * bc.x + a1.normal * bc.y + a2.normal * bc.z));
    material_dn_dx = normalize(normal_mat * (a0.normal * bx.x + a1.normal * bx.y + a2.normal * bx.z)) - n_c;
    material_dn_dy = normalize(normal_mat * (a0.normal * by.x + a1.normal * by.y + a2.normal * by.z)) - n_c;
    input.world_tangent = model_mat3 * (a0.tangent * b.x + a1.tangent * b.y + a2.tangent * b.z);
    // As `instance_bitangent_sign`: a mirrored object's is on the other side.
    input.bitangent_sign = select(a0.bitangent_sign, -a0.bitangent_sign, vgs_transform_mirrored(transform, 0u));
    input.tex_coords = a0.uv0 * b.x + a1.uv0 * b.y + a2.uv0 * b.z;
    input.material_id = material_slot;
    input.lightmap_uv = GBUFFER_TAG_PLAIN;
    // The point in the asset, and where last frame had it, as the classic
    // vertex stage derives it (the pose shown then and the coordinate space's
    // own previous transform included).
    let p = p0 * b.x + p1 * b.y + p2 * b.z;
    let before = before0 * b.x + before1 * b.y + before2 * b.z;
    input.prev_clip_position = cam.prev_view_proj * (space_prev * (prev_model * vec4<f32>(before, 1.0)) + vec4<f32>(across, 0.0));
    let moved = any(prev_model[0] != transform[0]) || any(prev_model[1] != transform[1])
        || any(prev_model[2] != transform[2]) || any(prev_model[3] != transform[3])
        || any(space_prev[0] != space[0]) || any(space_prev[1] != space[1])
        || any(space_prev[2] != space[2]) || any(space_prev[3] != space[3])
        || pose.before != pose.now;
    input.marks = select(0u, MESH_MARK_MOVING, moved)
        | select(0u, MESH_MARK_NO_DECALS, (row_flags & VGS_OBJ_NO_DECALS) != 0u);

    let material = material_at(input.material_id);
    let material_tex = material_texture_data(material, input.material_id);
    // The classic fragment's `mesh_face`: a back face of a two-sided material
    // turns its normal (and the tangent frame's handedness) toward the viewer,
    // with the gradients of the normal.
    let reversed = (row_flags & VGS_OBJ_REVERSED) != 0u;
    var front: bool;
    if cells {
        front = (vg_cell_turned(a0.normal, space * transform, vg_toward_eye(cam.view, cam.proj, cam.position_near.xyz, w0)) > 0.0) != reversed;
    } else {
        front = vgs_front_facing(c0, c1, c2, vgs_transform_mirrored(transform, cam.view_info.y) != reversed);
    }
    // A cell has no back (`vg_cell_place.wgsl`).
    if (cells || (material.flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u) && !front {
        input.world_normal = -input.world_normal;
        input.bitangent_sign = -input.bitangent_sign;
        material_dn_dx = -material_dn_dx;
        material_dn_dy = -material_dn_dy;
    }
    // The mesh's own second uv set, as the classic drawer has it. A composed plant's cook writes
    // none, so its graph reads the first set for both.
    var tex_coords1 = a0.uv1 * b.x + a1.uv1 * b.y + a2.uv1 * b.z;
    if vg_inst_composed(inst) {
        tex_coords1 = input.tex_coords;
    }
    var material_input = MaterialInput(
        input.clip_position, input.world_position, input.world_normal,
        input.world_tangent, input.bitangent_sign, input.tex_coords, tex_coords1,
        cam.position_near.xyz, globals.frame,
    );
    var content_to_drawn = mat3x3<f32>(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
    if (params.flags & FLAG_CONTENT_REMAPS) != 0u {
        let remap = instance_remaps[vis.instance];
        if remap < 1024u {
            let unmap = view_remaps[remap];
            let turn = mat3x3<f32>(unmap[0].xyz, unmap[1].xyz, unmap[2].xyz);
            material_input.world_position = (unmap * vec4f(input.world_position, 1.0)).xyz;
            material_input.world_normal = turn * input.world_normal;
            material_input.world_tangent = turn * input.world_tangent;
            material_input.view_position = (unmap * vec4f(cam.position_near.xyz, 1.0)).xyz;
            material_dn_dx = turn * material_dn_dx;
            material_dn_dy = turn * material_dn_dy;
            content_to_drawn = transpose(turn);
        }
    }
    // The instance's key for a graph's per-instance variation (the scene row,
    // plus one: 0 is no instance).
    material_instance_key = inst.object_row + 1u;
    // A set's instance has no scene row: its record's own value.
    if (row_flags & VGS_OBJ_SET) != 0u {
        material_instance_key = row_vertex_offset + 1u;
    }
    let colors = vgd_colors(cs, cluster, blk, tri);
    if any(colors != vec3<u32>(0xffffffffu)) {
        material_vertex_color = mesh_color(colors.x) * b.x + mesh_color(colors.y) * b.y + mesh_color(colors.z) * b.z;
    }
    // The corners of a coarse triangle may come from different facets: the least turn of the three.
    // A cell keeps its cover in that byte.
    if !cells {
        let pixel = mesh_pixel_size(p0 * bary.dx.x + p1 * bary.dx.y + p2 * bary.dx.z, p0 * bary.dy.x + p1 * bary.dy.y + p2 * bary.dy.z);
        specular_aa_facet_turn = min(mesh_facet_turn(a0.facet, pixel), min(mesh_facet_turn(a1.facet, pixel), mesh_facet_turn(a2.facet, pixel)));
    }
    texture_demand_take_turn(point.index, globals.frame);
    var surface = radiant_eval_surface(material, material_tex, material_input);
    // A thin surface lets light through as its row says
    // (`material_transmitted`), as the classic drawer's program does.
    if (surface.flags & SURFACE_FLAG_TWO_SIDED) == 0u && material_transmission(material) > 0.0 {
        surface = surface_with_transmission(surface, material_transmitted(material, surface.albedo.rgb));
        surface = surface_with_directional_transmission(surface, material_transmission_directional(material));
    }
    // A seeded plant's leaves in its own shade, as its impostor and the classic drawer shade them.
    surface = mesh_tinted(surface, select(0u, row_vertex_offset, (row_flags & VGS_ROW_TINT_SEED) != 0u));
    // The indirect light the plant hides from this point, its parts and its crown, as its
    // impostor bakes it.
    let sky = vec2<u32>(normal0.w, normal1.w);
    let header_flags = vg_composed_parts.header.flags;
    surface.ao *= 1.0 - clamp(crown_sky_occlusion(sky, p), 0.0, 1.0) * vg_composed_shade_kept(header_flags);
    // The material shades in its content's space; the G-buffer holds the
    // drawn space's normal.
    surface.normal = content_to_drawn * surface.normal;
    if vg_inst_composed(inst) && (header_flags & VGS_CROWN_ANY) != 0u {
        surface = vgs_crown_surface(surface, header_flags, input.world_position,
            vgs_obj_vec4(row_word + VGS_OBJ_BOUNDS), space, cam.view_proj, px, f32(params.height));
    }
    surface.flags |= select(0u, SURFACE_FLAG_NO_OVERLAYS, (input.marks & MESH_MARK_NO_DECALS) != 0u);

    // Debug views (cluster/triangle ids included) are written by `vg_debug.wgsl`
    // after this pass, only while one is selected. The frame's G-buffer
    // encoding of the surface (`gbuffer_surface_texels`, `//!use frame_surface`).
    let t = gbuffer_surface_texels(surface);
    textureStore(out_albedo, px, t.albedo);
    textureStore(out_normal, px, vec4<u32>(t.normal, 0u, 0u, 0u));
    textureStore(out_orm, px, t.orm);
    textureStore(out_emissive, px, vec4<u32>(t.emissive, 0u, 0u, 0u));
    textureStore(out_lobes, px, vec4<u32>(t.lobes, 0u, 0u));
    textureStore(out_specular, px, vec4<u32>(t.specular, 0u, 0u, 0u));
    textureStore(out_velocity, px, compute_velocity(input));
}
