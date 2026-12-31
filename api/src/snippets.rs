//! The meshes' shared WGSL: the snippets a pass names to read their rows.

/// The meshes' traced rows in WGSL (`//!use mesh_ray_rows`): the
/// [`RayInstance`] row and its flags, [`RayTransform`]
/// (`ray_transform_point`, `_vector`, `_normal`) and the space groups'
/// decode (`ray_space_cull`). No bindings: what reads the rows alone (a pass
/// binning hits by program) takes this one.
pub const RAY_ROWS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_ray_rows", "shaders/ray_rows.wgsl");

/// Mesh packed-vertex decode (`//!use mesh_vertex_decode`): `MESH_VERTEX_WORDS`,
/// `mesh_vertex_position`, `mesh_vertex_uv`, `mesh_vertex_normal`,
/// `mesh_vertex_tangent`, `mesh_vertex_bitangent_sign`, `mesh_vertex_color_word` over
/// `vertices: array<u32>` (`MESH_VERTICES`).
pub const MESH_VERTEX_DECODE_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_vertex_decode", "shaders/vertex_decode.wgsl");

/// The vertex colour's decode (`//!use mesh_vertex_color`): `mesh_color`, linear
/// from the word [`crate::PackedVertex::color`] holds.
pub const MESH_VERTEX_COLOR_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_vertex_color", "shaders/vertex_color.wgsl");

/// The meshes' surfaces as rays see them, for a tracer's WGSL
/// (`//!use mesh_ray_surface`, with [`RAY_ROWS_SNIPPET`],
/// [`MESH_VERTEX_DECODE_SNIPPET`] and the frame's ray
/// stream snippet): the proxy pool's vertex decode,
/// `ray_triangle`, which fetches a hit's triangle by instance and primitive,
/// its outside (`ray_triangle_outside`, `mesh_ray_outside`), tangent frame
/// (`ray_triangle_tangent`) and the normals a hit is oriented by
/// (`mesh_ray_normals`). The reader declares
/// the storage it reads under these names: `instances: array<RayInstance>`
/// ([`RAY_INSTANCES`]), `vertices: array<u32>` and `indices: array<u32>`
/// (the mesh pools, [`MESH_VERTICES`] / [`MESH_INDICES`]),
/// `proxy_vertices: array<f32>` and `proxy_indices: array<u32>`
/// ([`RAY_PROXY_VERTICES`] / [`RAY_PROXY_INDICES`]) and
/// `skinned_vertices: array<u32>` (the skin cache, [`RAY_SKINNED_VERTICES`],
/// [`SkinnedVertex`] words).
pub const RAY_SURFACE_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_ray_surface", "shaders/ray_surface.wgsl");

/// The ground of the traced scene for a ray query (`//!use mesh_ray_ground`, with [`RAY_ROWS_SNIPPET`] and the
/// frame's ray stream snippet in front): `mesh_ground_hit`, the nearest row flagged [`RAY_INSTANCE_GROUND`] along a
/// segment, and `mesh_ground_row`. The reader binds `acc_struct` (the TLAS) and `instances: array<RayInstance>`
/// ([`RAY_INSTANCES`]). The one ground test of the meshes' answer to foliage placement and of the stored foliage's
/// near plants.
pub const RAY_GROUND_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_ray_ground", "shaders/ray_ground.wgsl");

/// The meshes' cut-out test for a ray query's candidate
/// (`//!use mesh_ray_cut_out`, with [`RAY_ROWS_SNIPPET`],
/// [`RAY_SURFACE_SNIPPET`] and `helio_mats::vg_alpha` in front):
/// `cut_out_surface` (the material's alpha at the hit, as the raster cuts),
/// `is_cut_out`, `ray_row` and `MAX_CUT_OUTS`, the bound on the candidates a
/// ray tests. The one test every TLAS reader (the meshes' tracer, the sun's
/// rays) cuts leaves, fences and decals with.
pub const RAY_CUT_OUT_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_ray_cut_out", "shaders/ray_cut_out.wgsl");

/// What the meshes let through along a ray (`//!use mesh_ray_occlusion`, with
/// [`RAY_ROWS_SNIPPET`], [`RAY_SURFACE_SNIPPET`], [`RAY_CUT_OUT_SNIPPET`] and
/// the frame's ray stream snippet): `mesh_ray_cull` (a ray's TLAS mask by its
/// coordinate space) and `mesh_ray_through` (opaque meshes and cut-outs stop
/// it, sheets tint it). The one shadow ray against the TLAS: the meshes'
/// tracer answers occlusion streams with it, and a pass lighting points no
/// stream row stands for asks it inline ([`RayOccluders`]).
pub const RAY_OCCLUSION_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_ray_occlusion", "shaders/ray_occlusion.wgsl");

/// What the cover grid ([`RAY_CANOPY_COVER`]) leaves of the sun at a point
/// (`//!use mesh_canopy_cover`): `canopy_cover_sun`.
pub const CANOPY_COVER_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_canopy_cover", "shaders/canopy_cover.wgsl");

/// The hashed cut-out threshold (`//!use mesh_hashed_alpha`): `mesh_hashed_threshold`, the one test
/// of the classic drawer and of the virtual-geometry rasters ([`HASHED_ALPHA_WGSL`], for a module
/// built by concatenation).
pub const HASHED_ALPHA_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_hashed_alpha", "shaders/hashed_alpha.wgsl");
/// [`HASHED_ALPHA_SNIPPET`]'s source.
pub const HASHED_ALPHA_WGSL: &str = include_str!("shaders/hashed_alpha.wgsl");

/// The object batch's rows in WGSL (`//!use mesh_draw_rows`):
/// [`GpuInstanceData`], [`GpuDrawCall`], [`DrawIndexedIndirectArgs`] (as
/// `DrawIndexedIndirect`), the `INSTANCE_FLAG_*` bits and
/// `instance_coordinate_space`, for what reads the batch on the GPU.
pub const DRAW_ROWS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_draw_rows", "shaders/draw_rows.wgsl");

/// The object row in WGSL (`//!use mesh_object_row`): [`StaticObjectRow`]
/// as `struct StaticObjectRow`, for what reads the `static_objects` rows on
/// the GPU.
pub const OBJECT_ROW_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_object_row", "shaders/object_row.wgsl");

/// `Section` and `MaterialKey` in WGSL (`//!use mesh_join_rows`): the rows of a mesh instance the
/// meshes' scene join reads (its sections, its materials' keys), for every kernel that reads them,
/// and `row_position`, where the row written for it stands. A reader comes after the shared join
/// declarations (`helio_scene_join::join_source`).
pub const MESH_JOIN_ROWS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_join_rows", "shaders/mesh_join_rows.wgsl");

/// A vertex's facet in WGSL (`//!use mesh_facets`): `mesh_facet` of a packed
/// normal, and `mesh_facet_turn`, what a pixel of a size (`mesh_pixel_size`)
/// covers of the surface's turn there ([`crate::mark_facets`]). A drawer gives it
/// to the material's specular anti-aliasing (`specular_aa_facet_turn`). No bindings.
pub const FACETS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_facets", "shaders/facets.wgsl");

/// The meshes' skinning in WGSL (`//!use mesh_skinning`): the skin cache's
/// rows ([`SkinnedVertex`], [`SkinCacheRow`]) and what a drawer reads,
/// `mesh_skinned_vertex` / `mesh_skinned_position` (a skinned instance's
/// vertex this frame and last, from the cache; the palette is blended only
/// by the meshes' skin pass, which writes the cache). A drawer
/// binds `skin_cache: array<SkinnedVertex>` ([`SKIN_CACHE`]) and
/// `skin_cache_rows: array<SkinCacheRow>` ([`SKIN_CACHE_ROWS`]) and declares
/// `GpuInstanceData` ([`DRAW_ROWS_SNIPPET`]).
pub const SKINNING_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_skinning", "shaders/skinning.wgsl");

/// The skinned casters a shadow can reach in WGSL (`//!use mesh_skin_reach`):
/// `SkinReach`, the buffer [`SKIN_SHADOW_REACH`] binds. No bindings.
pub const SKIN_REACH_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_skin_reach", "shaders/skin_reach.wgsl");

/// Sphere-against-frustum tests for clip matrices with depth [0, 1]
/// (`extract_frustum_planes`, `sphere_vs_frustum`): what dirties a shadow
/// face and what culls its casters.
pub const FRUSTUM_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_frustum", "shaders/frustum.wgsl");
