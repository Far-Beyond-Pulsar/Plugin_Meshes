//! The api's WGSL snippets declare the rows as the Rust does: each struct's
//! size and each constant's value, so a reader including the snippet reads
//! the buffers the meshes write.

use helio_mesh_api::*;

/// The storage `mesh_ray_surface` reads, as a reader declares it.
const RAY_SURFACE_READER: &str = "//!use mesh_ray_surface
//!use mesh_vertex_decode
//!use mesh_ray_rows
//!use frame_ray_stream
@group(0) @binding(0) var<storage, read> instances: array<RayInstance>;
@group(0) @binding(1) var<storage, read> vertices: array<u32>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> proxy_vertices: array<f32>;
@group(0) @binding(4) var<storage, read> proxy_indices: array<u32>;
@group(0) @binding(5) var<storage, read> skinned_vertices: array<u32>;
@group(0) @binding(6) var<storage, read> transforms: array<RayTransform>;
@group(0) @binding(7) var<storage, read> space_groups: array<u32>;
@group(0) @binding(8) var<storage, read> emitters: array<RayEmitter>;
@group(0) @binding(9) var<storage, read> emitter_shapes: array<RayEmitterShape>;
@compute @workgroup_size(1)
fn main() {
    _ = instances[0].emitter;
    _ = emitter_shapes[emitters[0].shape].triangles;
    _ = ray_transform_point(emitters[0].transform, vec3<f32>(f32(emitters[0].info & RAY_EMITTER_LIVE)));
    let t = ray_triangle(instances[0], 0u);
    let n = ray_triangle_outside(t, vec3<f32>(1.0, 0.0, 0.0));
    let tangent = ray_triangle_tangent(t, vec3<f32>(1.0, 0.0, 0.0));
    let normals = mesh_ray_normals(instances[0], n, mesh_ray_outside(t, vec3<f32>(1.0, 0.0, 0.0)), tangent.xyz);
    _ = normals.flipped;
    _ = instances[0].program;
    let x = transforms[instances[0].instance];
    _ = ray_transform_point(x, n) + ray_transform_vector(x, n) + ray_transform_normal(x, n);
    _ = ray_space_cull(3u, ray_instance_space(instances[0]) + 1u, space_groups[0]);
}
";

const DRAW_ROWS_READER: &str = "//!use mesh_draw_rows
@group(0) @binding(0) var<storage, read> instances: array<GpuInstanceData>;
@group(0) @binding(1) var<storage, read> draws: array<GpuDrawCall>;
@group(0) @binding(2) var<storage, read_write> indirect: array<DrawIndexedIndirect>;
@compute @workgroup_size(1)
fn main() {
    _ = instance_coordinate_space(instances[0].flags);
    indirect[0] = DrawIndexedIndirect(draws[0].index_count, 0u, 0u, 0, 0u);
}
";

fn module(reader: &str, snippet: helio_core::shader::ShaderSnippet) -> naga::Module {
    modules(reader, &[snippet])
}

fn modules(reader: &str, snippets: &[helio_core::shader::ShaderSnippet]) -> naga::Module {
    let source = helio_core::shader::resolve_with(reader, snippets);
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("{error:?}"));
    module
}

fn struct_size(module: &naga::Module, name: &str) -> usize {
    module
        .types
        .iter()
        .find_map(|(_, ty)| match ty.inner {
            naga::TypeInner::Struct { span, .. } if ty.name.as_deref() == Some(name) => {
                Some(span as usize)
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("no struct {name}"))
}

fn constant(module: &naga::Module, name: &str) -> u32 {
    let (_, c) = module
        .constants
        .iter()
        .find(|(_, c)| c.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("no constant {name}"));
    match module.global_expressions[c.init] {
        naga::Expression::Literal(naga::Literal::U32(v)) => v,
        ref other => panic!("{name}: {other:?}"),
    }
}

#[test]
fn the_ray_surface_rows_match_the_rust() {
    let m = modules(
        RAY_SURFACE_READER,
        &[
            MESH_VERTEX_DECODE_SNIPPET,
            RAY_SURFACE_SNIPPET,
            RAY_ROWS_SNIPPET,
            helio_frame_api::rays::stream::SNIPPET,
        ],
    );
    assert_eq!(
        struct_size(&m, "RayInstance"),
        std::mem::size_of::<RayInstance>()
    );
    assert_eq!(
        struct_size(&m, "RayTransform"),
        std::mem::size_of::<RayTransform>()
    );
    assert_eq!(
        struct_size(&m, "RayEmitter"),
        std::mem::size_of::<RayEmitter>()
    );
    assert_eq!(
        struct_size(&m, "RayEmitterShape"),
        std::mem::size_of::<RayEmitterShape>()
    );
    assert_eq!(constant(&m, "RAY_EMITTER_LIVE"), RAY_EMITTER_LIVE);
    assert_eq!(constant(&m, "RAY_EMITTER_TWO_SIDED"), RAY_EMITTER_TWO_SIDED);
    assert_eq!(
        constant(&m, "RAY_EMITTER_SPACE_SHIFT"),
        RAY_EMITTER_SPACE_SHIFT
    );
    assert_eq!(
        constant(&m, "RAY_INSTANCE_SPACE_SHIFT"),
        RAY_INSTANCE_SPACE_SHIFT
    );
    assert_eq!(constant(&m, "RAY_SPACE_GROUP"), RAY_SPACE_GROUP);
    assert_eq!(constant(&m, "RAY_SPACE_SHARED"), RAY_SPACE_SHARED);
    assert_eq!(constant(&m, "RAY_SPACE_PRESENT"), RAY_SPACE_PRESENT);
    assert_eq!(constant(&m, "RAY_INSTANCE_PROXY"), RAY_INSTANCE_PROXY);
    assert_eq!(constant(&m, "RAY_INSTANCE_MASKED"), RAY_INSTANCE_MASKED);
    assert_eq!(constant(&m, "RAY_INSTANCE_GROUND"), RAY_INSTANCE_GROUND);
    assert_eq!(constant(&m, "RAY_INSTANCE_CARD"), RAY_INSTANCE_CARD);
    assert_eq!(constant(&m, "RAY_CARD_MASK"), u32::from(RAY_CARD_MASK));
    assert_eq!(constant(&m, "CARD_VIEWS") as usize, CARD_VIEWS);
    assert_eq!(
        constant(&m, "CARD_HEADER_WORDS") as usize,
        CARD_HEADER_WORDS
    );
    assert_eq!(constant(&m, "CARD_TEXEL_WORDS") as usize, CARD_TEXEL_WORDS);
    assert_eq!(
        constant(&m, "RAY_INSTANCE_TWO_SIDED"),
        RAY_INSTANCE_TWO_SIDED
    );
    assert_eq!(
        constant(&m, "MESH_VERTEX_WORDS") as usize * 4,
        std::mem::size_of::<PackedVertex>()
    );
    // `mesh_vertex_color_word` reads the last word.
    assert_eq!(
        std::mem::offset_of!(PackedVertex, color) + 4,
        std::mem::size_of::<PackedVertex>()
    );
    assert_eq!(
        u64::from(constant(&m, "RAY_PROXY_FLOATS")) * 4,
        RAY_PROXY_VERTEX_BYTES
    );
    assert_eq!(constant(&m, "RAY_INSTANCE_SKINNED"), RAY_INSTANCE_SKINNED);
    assert_eq!(
        constant(&m, "SKINNED_VERTEX_WORDS") as usize * 4,
        std::mem::size_of::<SkinnedVertex>()
    );
}

/// The storage `mesh_skinning` reads, as a drawer declares it.
const SKINNING_READER: &str = "//!use mesh_draw_rows
//!use mesh_skinning
//!use frame_ray_stream
@group(0) @binding(0) var<storage, read> instances: array<GpuInstanceData>;
@group(0) @binding(1) var<storage, read> skin_cache: array<SkinnedVertex>;
@group(0) @binding(2) var<storage, read> skin_cache_rows: array<SkinCacheRow>;
@compute @workgroup_size(1)
fn main() {
    let v = mesh_skinned_vertex(instances[0], 0u, vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    _ = v.previous + mesh_skinned_position(instances[0], vec3<f32>(0.0), 0u);
}
";

#[test]
fn the_skin_cache_rows_match_the_rust() {
    let m = modules(
        SKINNING_READER,
        &[
            DRAW_ROWS_SNIPPET,
            SKINNING_SNIPPET,
            helio_frame_api::rays::stream::SNIPPET,
        ],
    );
    assert_eq!(
        struct_size(&m, "SkinnedVertex"),
        std::mem::size_of::<SkinnedVertex>()
    );
    assert_eq!(
        struct_size(&m, "SkinCacheRow"),
        std::mem::size_of::<SkinCacheRow>()
    );
}

const OBJECT_ROW_READER: &str = "//!use mesh_object_row
@group(0) @binding(0) var<storage, read> objects: array<StaticObjectRow>;
@compute @workgroup_size(1)
fn main() {
    _ = objects[0].bounds[3];
}
";

#[test]
fn the_object_row_matches_the_rust() {
    let m = module(OBJECT_ROW_READER, OBJECT_ROW_SNIPPET);
    assert_eq!(
        struct_size(&m, "StaticObjectRow"),
        std::mem::size_of::<StaticObjectRow>()
    );
    // A segment's material class carries its raster flags in the upper 16 bits.
    assert_eq!(
        constant(&m, "SEGMENT_RASTER_REVERSED_WINDING"),
        RASTER_FLAG_REVERSED_WINDING << 16
    );
    assert_eq!(
        constant(&m, "SEGMENT_RASTER_CUT_AWAY"),
        RASTER_FLAG_CUT_AWAY << 16
    );
    assert_eq!(constant(&m, "OBJECT_ROW_CUT_AWAY"), INSTANCE_FLAG_CUT_AWAY);
}

#[test]
fn a_mirrored_segment_draws_with_the_opposite_front_face() {
    use wgpu::FrontFace::{Ccw, Cw};
    assert_eq!(front_face(Ccw, 0), Ccw);
    assert_eq!(front_face(Cw, 0), Cw, "a mirrored view keeps its own");
    assert_eq!(front_face(Ccw, RASTER_FLAG_REVERSED_WINDING), Cw);
    assert_eq!(
        front_face(Cw, RASTER_FLAG_REVERSED_WINDING),
        Ccw,
        "a mirrored instance in a mirrored view winds the usual way"
    );
}

#[test]
fn the_draw_rows_match_the_rust() {
    let m = module(DRAW_ROWS_READER, DRAW_ROWS_SNIPPET);
    assert_eq!(
        struct_size(&m, "GpuInstanceData"),
        std::mem::size_of::<GpuInstanceData>()
    );
    assert_eq!(
        struct_size(&m, "MeshCutAway"),
        std::mem::size_of::<MeshCutAway>()
    );
    assert_eq!(
        struct_size(&m, "GpuDrawCall"),
        std::mem::size_of::<GpuDrawCall>()
    );
    assert_eq!(
        struct_size(&m, "DrawIndexedIndirect"),
        std::mem::size_of::<DrawIndexedIndirectArgs>()
    );
    for (name, value) in [
        ("INSTANCE_FLAG_CASTS_SHADOW", INSTANCE_FLAG_CASTS_SHADOW),
        (
            "INSTANCE_FLAG_RECEIVES_SHADOW",
            INSTANCE_FLAG_RECEIVES_SHADOW,
        ),
        ("INSTANCE_FLAG_ALWAYS_VISIBLE", INSTANCE_FLAG_ALWAYS_VISIBLE),
        ("INSTANCE_FLAG_MOVABLE", INSTANCE_FLAG_MOVABLE),
        ("INSTANCE_FLAG_SKINNED", INSTANCE_FLAG_SKINNED),
        (
            "INSTANCE_FLAG_VIRTUAL_GEOMETRY",
            INSTANCE_FLAG_VIRTUAL_GEOMETRY,
        ),
        ("INSTANCE_FLAG_IMPOSTOR_READY", INSTANCE_FLAG_IMPOSTOR_READY),
        ("INSTANCE_FLAG_IMPOSTOR", INSTANCE_FLAG_IMPOSTOR),
        ("INSTANCE_FLAG_TINT_SEED", INSTANCE_FLAG_TINT_SEED),
        ("INSTANCE_FLAG_GROUND_CONFORM", INSTANCE_FLAG_GROUND_CONFORM),
        ("INSTANCE_FLAG_IMPOSTOR_ALONE", INSTANCE_FLAG_IMPOSTOR_ALONE),
        ("INSTANCE_FLAG_NO_DECALS", INSTANCE_FLAG_NO_DECALS),
        ("INSTANCE_FLAG_PORTAL_CLASSIC", INSTANCE_FLAG_PORTAL_CLASSIC),
        ("INSTANCE_FLAG_CUT_AWAY", INSTANCE_FLAG_CUT_AWAY),
        ("INSTANCE_FLAG_NO_OCCLUSION", INSTANCE_FLAG_NO_OCCLUSION),
        (
            "INSTANCE_FLAG_CLASSIC_SUPPRESSED",
            INSTANCE_FLAG_CLASSIC_SUPPRESSED,
        ),
        (
            "INSTANCE_COORDINATE_SPACE_SHIFT",
            INSTANCE_COORDINATE_SPACE_SHIFT,
        ),
    ] {
        assert_eq!(constant(&m, name), value, "{name}");
    }
}

/// The space groups: the world alone in group 0 (its masks the frame's
/// `MASK_STATIC` / `MASK_MOVABLE`), up to two other spaces a group each,
/// shared past that.
#[test]
fn spaces_take_mask_groups() {
    use helio_frame_api::rays::stream::{MASK_MOVABLE, MASK_STATIC};
    assert_eq!(ray_instance_mask(0, false), MASK_STATIC);
    assert_eq!(ray_instance_mask(0, true), MASK_MOVABLE);
    let groups: u8 = (0..RAY_SPACE_MASK_GROUPS)
        .map(|g| ray_instance_mask(g, false) | ray_instance_mask(g, true))
        .sum();
    assert_eq!(
        (groups, groups & RAY_CARD_MASK),
        (0x3f, 0),
        "the cards' bit is no group's"
    );
    assert_eq!(
        RAY_CARD_MASK,
        helio_frame_api::rays::stream::INSTANCE_PARTIAL
    );
    let table = ray_space_groups([0, 5, 9, 5]);
    assert_eq!(table[0], RAY_SPACE_PRESENT);
    assert_eq!(table[5], 1 | RAY_SPACE_PRESENT);
    assert_eq!(table[9], 2 | RAY_SPACE_PRESENT);
    assert_eq!(table[7], 0, "a space with nothing traced");
    let table = ray_space_groups([1, 2, 3, 4]);
    assert_eq!(table[0], 0, "no world instance traced");
    for (slot, group) in [(1, 1), (2, 2), (3, 1), (4, 2)] {
        assert_eq!(
            table[slot],
            group | RAY_SPACE_PRESENT | RAY_SPACE_SHARED,
            "slot {slot}"
        );
    }
    // The row keeps its space beside its flags.
    let row = RayInstance {
        flags: RAY_INSTANCE_MASKED,
        ..Default::default()
    }
    .in_space(200);
    assert_eq!(row.space(), 200);
    assert_eq!(row.flags & 0xff, RAY_INSTANCE_MASKED);
}

/// What finds an atlas's slot from its key, as a reader declares it.
const IMPOSTOR_READY_READER: &str = "//!use mesh_impostor_ready
@group(0) @binding(0) var<storage, read> ready: array<ImpostorReady>;
@group(0) @binding(1) var<storage, read_write> found: array<u32>;
@compute @workgroup_size(1)
fn main() {
    if content_less(ready[0].key, ready[1].key) {
        found[0] = ready[0].slot;
    }
}
";

#[test]
fn the_impostor_ready_row_matches_the_rust() {
    let m = module(IMPOSTOR_READY_READER, IMPOSTOR_READY_SNIPPET);
    assert_eq!(
        struct_size(&m, "ImpostorReady"),
        std::mem::size_of::<ImpostorReadyRow>()
    );
    assert_eq!(
        std::mem::size_of::<ImpostorReadyRow>() as u64,
        IMPOSTOR_READY_ROW_BYTES
    );
}

/// What reads a slot's mean look and its views, as the far points do.
const IMPOSTOR_MEAN_READER: &str = "//!use mesh_impostor_mean
//!use mesh_impostor_view_mapping
@group(0) @binding(0) var<storage, read> means: array<ImpostorMean>;
@group(0) @binding(1) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> thumbs: array<ImpostorThumbTexel>;
@compute @workgroup_size(1)
fn main() {
    let slot = means[0];
    var blend = impostor_view_blend(slot.views.z & 0xffffu, slot.views.y, vec3<f32>(0.0, 0.0, 1.0));
    let cell = blend.cells[impostor_view_drawn(blend, 0.5)];
    let row = cell.y * slot.views.y + cell.x + slot.views.x;
    let texel = thumbs[impostor_thumb_texel(row, vec2<f32>(0.5))];
    out[0] = vec4<f32>(impostor_tree_tint(7u, unpack4x8unorm(texel.look).rgb), means[row].surface.x);
}
";

#[test]
fn the_impostor_mean_row_matches_the_rust() {
    let m = modules(
        IMPOSTOR_MEAN_READER,
        &[IMPOSTOR_MEAN_SNIPPET, IMPOSTOR_VIEW_MAPPING_SNIPPET],
    );
    assert_eq!(
        struct_size(&m, "ImpostorMean"),
        std::mem::size_of::<ImpostorMeanRow>()
    );
    assert_eq!(
        std::mem::size_of::<ImpostorMeanRow>() as u64,
        IMPOSTOR_MEAN_ROW_BYTES
    );
    assert_eq!(
        struct_size(&m, "ImpostorThumbTexel"),
        std::mem::size_of::<ImpostorThumbTexel>()
    );
    assert_eq!(constant(&m, "IMPOSTOR_THUMB_TEXELS"), IMPOSTOR_THUMB_TEXELS);
    assert_eq!(constant(&m, "IMPOSTOR_MEAN_SLOTS"), IMPOSTOR_MAX_SLOTS);
}

const CROWN_SKY_READER: &str = "//!use mesh_owned_composed
//!use mesh_crown_sky
@group(0) @binding(0) var<storage, read> placements: array<OwnedPlacement>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(1)
fn main() {
    let p = placements[0];
    let words = crown_sky_words(crown_sky_plane(p.sky, p.sphere, owned_placement_matrix(p)));
    out[0] = bitcast<f32>(words.x);
    out[1] = crown_sky_light(crown_sky_occlusion(words, vec3<f32>(out[2], out[3], out[4])));
}
";

/// The light left where no sky is seen is one number, in the shaders and in the Rust. (What the
/// packing gives is compared on a device: `stored_vg_gpu` of the foliage's placement.)
#[test]
fn the_crown_sky_floor_matches_the_rust() {
    let m = modules(
        CROWN_SKY_READER,
        &[OWNED_COMPOSED_SNIPPET, CROWN_SKY_SNIPPET],
    );
    let floor = m
        .constants
        .iter()
        .find(|(_, c)| c.name.as_deref() == Some("CROWN_SKY_FLOOR"))
        .expect("declared")
        .1;
    match m.global_expressions[floor.init] {
        naga::Expression::Literal(naga::Literal::F32(value)) => assert_eq!(value, CROWN_SKY_FLOOR),
        ref other => panic!("not a literal: {other:?}"),
    }
}

const TRACED_READER: &str = "//!use mesh_draw_rows
//!use mesh_representation_rows
//!use mesh_traced_shadows
@group(0) @binding(0) var<storage, read_write> trees: array<TracedTree>;
@group(0) @binding(1) var<storage, read> frame: TracedFrame;
@compute @workgroup_size(1)
fn main() {
    let cells = mesh_traced_cells(frame, vec2<f32>(0.0), vec2<f32>(1.0));
    let home = mesh_traced_home(trees[1]);
    trees[0] = mesh_traced_placed(vec4<f32>(home[2], 1.0), 0u, cells, vec3<f32>(0.0), home);
}
";

#[test]
fn the_traced_grid_rows_match_the_rust() {
    let m = modules(
        TRACED_READER,
        &[
            DRAW_ROWS_SNIPPET,
            REPRESENTATION_ROWS_SNIPPET,
            TRACED_SHADOWS_SNIPPET,
        ],
    );
    assert_eq!(
        struct_size(&m, "TracedTree"),
        std::mem::size_of::<TracedTree>()
    );
    assert_eq!(struct_size(&m, "TracedTree") as u64, TRACED_TREE_BYTES);
    assert_eq!(constant(&m, "MESH_TRACED_PLACED"), TRACED_PLACED);
    assert_eq!(constant(&m, "MESH_TRACED_COUNT_TREES"), TRACED_COUNT_TREES);
    assert_eq!(constant(&m, "MESH_TRACED_GRID_SPAN"), TRACED_GRID_SPAN);
    assert_eq!(
        constant(&m, "MESH_TRACED_DISPATCH_WORDS"),
        TRACED_DISPATCH_WORDS
    );
    assert_eq!(constant(&m, "MESH_TRACED_SLOTS"), TRACED_SLOTS);
    assert_eq!(
        constant(&m, "REPRESENTATION_PORTAL_CLASSIC"),
        REPRESENTATION_PORTAL_CLASSIC
    );
}
