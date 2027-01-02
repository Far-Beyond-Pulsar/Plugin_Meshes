//! The meshes' frame statistics (`helio_core::stats`): what the culling
//! passes count on the GPU, by name. They also add the main view's issued
//! draws, vertices and instances to Helio's shared `draw_calls`, `vertices`
//! and `instances`, which other kinds add to as well.

/// Draw-call groups (batches) culled this frame.
pub const BATCHES: &str = "meshes.batches";
/// Batches with no instance in the frustum.
pub const BATCHES_FRUSTUM_CULLED: &str = "meshes.batches_frustum_culled";
/// Batches whose visible instances were all smaller than a pixel.
pub const BATCHES_SUBPIXEL: &str = "meshes.batches_subpixel";
/// Batches the Hi-Z occlusion test emptied.
pub const BATCHES_OCCLUDED: &str = "meshes.batches_occluded";
/// Indirect draws the main view issued with at least one instance.
pub const DRAWS: &str = "meshes.draws";
/// Batches holding a shadow caster.
pub const SHADOW_BATCHES: &str = "meshes.shadow_batches";
/// Issued draws holding a shadow caster.
pub const SHADOW_DRAWS: &str = "meshes.shadow_draws";

// The mesh impostors', `meshes.impostor.*`. The instance counts are the main
// view's, per frame; the pixel counts only while they are asked for
// (`ImpostorRuntime::set_count_pixels` and the impostor debug views).
/// Instances drawn from their impostor.
pub const IMPOSTOR_INSTANCES: &str = "meshes.impostor.instances";
/// Instances with a ready impostor drawn as geometry: wider on screen than
/// the switch.
pub const IMPOSTOR_AS_GEOMETRY: &str = "meshes.impostor.as_geometry";
/// Instances the impostor drawer would take whose bounds are outside the
/// frustum.
pub const IMPOSTOR_FRUSTUM_CULLED: &str = "meshes.impostor.frustum_culled";
/// Instances the impostor drawer would take that are farther than the draw
/// distance (`impostors.draw_distance`), so nothing draws them.
pub const IMPOSTOR_DISTANCE_CULLED: &str = "meshes.impostor.distance_culled";
/// Foliage placement's ground queries the meshes answered this frame
/// (`helio-pass-mesh-rays` `ground`: one ray each; none at rest).
pub const GROUND_QUERIES: &str = "meshes.ground.queries";
/// Traced rows that are ground foliage grows on (`RAY_GROUND_ROWS`).
pub const GROUND_ROWS: &str = "meshes.ground.rows";
/// Instances waiting for their atlas (drawn as geometry meanwhile).
pub const IMPOSTOR_PENDING: &str = "meshes.impostor.pending";
/// Proxy fragments the impostor drawer marched (counted on one in sixteen, times sixteen).
pub const IMPOSTOR_FRAGMENTS: &str = "meshes.impostor.fragments";
/// Marched fragments that hit a surface and shaded a pixel (the same estimate).
pub const IMPOSTOR_PIXELS: &str = "meshes.impostor.pixels";
/// March steps of the marched fragments, summed (the same estimate).
pub const IMPOSTOR_MARCH_STEPS: &str = "meshes.impostor.march_steps";
/// Instances drawn from their atlas into the shadow faces of the last
/// measured caster cull.
pub const IMPOSTOR_SHADOW_CASTERS: &str = "meshes.impostor.shadow_casters";
/// Atlases resident on the GPU, baking or loading, and failed.
pub const IMPOSTOR_ATLASES: &str = "meshes.impostor.atlases";
pub const IMPOSTOR_ATLASES_PENDING: &str = "meshes.impostor.atlases_pending";
pub const IMPOSTOR_ATLASES_FAILED: &str = "meshes.impostor.atlases_failed";
/// Bytes of the resident atlases' textures.
pub const IMPOSTOR_ATLAS_BYTES: &str = "meshes.impostor.atlas_bytes";
/// Bytes they may take (the project's Stand-In Memory); 0 is no limit.
pub const IMPOSTOR_ATLAS_LIMIT_BYTES: &str = "meshes.impostor.atlas_limit_bytes";
/// Milliseconds the longest atlas of the level took from its request until it
/// was ready.
pub const IMPOSTOR_ATLAS_LOAD_MS: &str = "meshes.impostor.atlas_load_ms";

/// Bytes of the skin cache: its vertices (resident skinned instances'
/// posed vertices) and its instance table.
pub const SKIN_CACHE_BYTES: &str = "meshes.skin_cache_bytes";
/// Skinned instances the skin cache holds.
pub const SKIN_CACHE_INSTANCES: &str = "meshes.skin_cache_instances";
/// Skinned instances the skin pass posed this frame (their pose changed).
pub const SKIN_CACHE_UPDATED: &str = "meshes.skin_cache_updated";
/// Vertices the skin pass wrote this frame (posed and settled).
pub const SKIN_CACHE_VERTICES: &str = "meshes.skin_cache_vertices";
/// Instances the meshes' ray-traced scene holds this frame (its TLAS).
pub const RAY_INSTANCES: &str = "meshes.ray_instances";
/// Instances the ray-tracing culling left out this frame (past the culling
/// radius and smaller than the culling angle).
pub const RAY_INSTANCES_CULLED: &str = "meshes.ray_instances_culled";
/// Meshes whose ray structure the scene holds or is about to build, those it
/// dropped because every instance is culled (the project's Stream Ray
/// Structures and Ray Structures Memory), and instances that will be traced once theirs is built.
pub const RAY_STRUCTURES: &str = "meshes.ray_structures";
pub const RAY_STRUCTURES_DROPPED: &str = "meshes.ray_structures_dropped";
pub const RAY_INSTANCES_WAITING: &str = "meshes.ray_instances_waiting";
/// Meshes left out of the traced scene for the project's Ray Structures Memory,
/// what their structures would take, and the limit in force (0: none). They are
/// the device's, the same for each of its views.
pub const RAY_STRUCTURES_LEFT_OUT: &str = "meshes.ray_structures_left_out";
pub const RAY_STRUCTURES_LEFT_OUT_BYTES: &str = "meshes.ray_structures_left_out_bytes";
pub const RAY_STRUCTURES_LIMIT_BYTES: &str = "meshes.ray_structures_limit_bytes";
/// Characters rays see in an earlier pose than the one drawn (their refits are
/// over the project's Skinned Refit Budget), and how far the nearest of them
/// is from the eye in centimetres, 0 for none: near ones shadow themselves.
pub const RAY_POSES_LATE: &str = "meshes.ray_poses_late";
pub const RAY_POSES_LATE_NEAREST_CM: &str = "meshes.ray_poses_late_nearest_cm";
/// Ray structures built with the opacity micromaps of their cut-outs, and
/// those whose micromaps are being made (the project's Cut-out Micromaps).
pub const RAY_MICROMAPS: &str = "meshes.ray_micromaps";
pub const RAY_MICROMAPS_MAKING: &str = "meshes.ray_micromaps_making";
/// Cells of untraced mesh instances the traced scene holds as stand-ins, and those left out for the
/// project's limit (`mesh_instances.ray_standins`).
pub const RAY_STANDINS: &str = "meshes.ray_standins";
pub const RAY_STANDINS_LEFT_OUT: &str = "meshes.ray_standins_left_out";
/// Acceleration structure builds of the traced scene that wait for a later frame, and those that failed (their
/// meshes are not traced).
pub const RAY_BUILDS_QUEUED: &str = "meshes.ray_builds_queued";
pub const RAY_BUILDS_FAILED: &str = "meshes.ray_builds_failed";
/// Meshes the traced scene leaves out, by why, as counted when it last settled.
pub const RAY_SKIPPED_UNLOADED: &str = "meshes.ray_skipped.not_loaded";
pub const RAY_SKIPPED_UNMIRRORED: &str = "meshes.ray_skipped.not_on_gpu_yet";
pub const RAY_SKIPPED_NO_MATERIALS: &str = "meshes.ray_skipped.without_materials";
pub const RAY_SKIPPED_DISABLED: &str = "meshes.ray_skipped.disabled";
pub const RAY_SKIPPED_HIDDEN: &str = "meshes.ray_skipped.hidden";
pub const RAY_SKIPPED_GLASS: &str = "meshes.ray_skipped.only_glass";
/// Meshes whose geometry lies past what a shader can bind of the mesh pools.
pub const RAY_SKIPPED_PAST_BINDING: &str = "meshes.ray_skipped.past_binding_limit";
/// Groups of plants that are no entities (`RayPlants`: stored foliage, a cell each) the traced scene holds as
/// the last TLAS slots, the plants in them and the bytes of their corners and pictures;
/// `meshes.ray_instances` counts the meshes alone.
pub const RAY_PLANT_GROUPS: &str = "meshes.ray_plant_groups";
pub const RAY_PLANTS: &str = "meshes.ray_plants";
pub const RAY_PLANT_BYTES: &str = "meshes.ray_plant_bytes";
/// Bytes of the virtual-geometry ray proxies a standalone projection holds
/// (vertices and indices), and the scene budget they live in.
pub const VG_RAY_PROXY_BYTES: &str = "meshes.vg_ray_proxy_bytes";
pub const VG_RAY_PROXY_BUDGET_BYTES: &str = "meshes.vg_ray_proxy_budget_bytes";
/// Virtual-geometry ray proxies built at their error bound that the scene
/// budget could not admit (their instances are not traced).
pub const VG_RAY_PROXIES_OVER_BUDGET: &str = "meshes.vg_ray_proxies_over_budget";
/// Instances of the mesh instance sets the last frame read back drew.
pub const SET_INSTANCES_DRAWN: &str = "meshes.set_instances_drawn";
/// The virtual-geometry clusters and triangles they were drawn as.
pub const SET_CLUSTERS_DRAWN: &str = "meshes.set_clusters_drawn";
pub const SET_TRIANGLES_DRAWN: &str = "meshes.set_triangles_drawn";
/// How many of those clusters the compute raster drew; the hardware raster drew the rest.
pub const SET_CLUSTERS_IN_COMPUTE: &str = "meshes.set_clusters_in_compute";
/// Casters of the sets the shadow face that leaves most out leaves out to hold
/// its triangle budget (`mesh_instances.shadow_triangles`), and the texels
/// under which it draws only some, enlarged to stand for the rest.
pub const SET_CASTERS_LEFT_OUT: &str = "meshes.set_casters_left_out";
pub const SET_CASTER_TEXELS: &str = "meshes.set_caster_texels";
/// The most casters one shadow face draws as boxes to hold its triangle budget
/// (`mesh_instances.coarse_shadows`).
pub const SET_CASTERS_COARSE: &str = "meshes.set_casters_coarse";
/// The most triangles of the sets in one shadow face, and what one may hold
/// (`mesh_instances.shadow_triangles`).
pub const SET_SHADOW_TRIANGLES: &str = "meshes.set_shadow_triangles";
pub const SET_SHADOW_TRIANGLES_LIMIT: &str = "meshes.set_shadow_triangles_limit";
/// The most instances of the sets a frame draws (`mesh_instances.max_instances`).
pub const SET_INSTANCES_LIMIT: &str = "meshes.set_instances_limit";
/// The triangles of the sets drawn without virtual geometry, and the most a
/// frame draws (`mesh_instances.classic_triangles`).
pub const SET_CLASSIC_TRIANGLES: &str = "meshes.set_classic_triangles";
pub const SET_CLASSIC_TRIANGLES_LIMIT: &str = "meshes.set_classic_triangles_limit";
/// The meshes the sets draw without virtual geometry until their clusters are there.
pub const SET_MESHES_WAITING: &str = "meshes.set_meshes_waiting";
/// The instances of the sets traced light sees, and the most
/// (`mesh_instances.ray_instances`).
pub const SET_RAY_INSTANCES: &str = "meshes.set_ray_instances";
pub const SET_RAY_INSTANCES_LIMIT: &str = "meshes.set_ray_instances_limit";
/// Bytes of the virtual-geometry fallbacks the engine world's meshes hold on
/// the GPU (their classic stand-ins: drawn while virtual geometry is not,
/// and by shadows and rays), and of the full classic geometry they replaced
/// that is still resident.
pub const VG_FALLBACK_BYTES: &str = "meshes.vg_fallback_bytes";
pub const VG_CLASSIC_BYTES: &str = "meshes.vg_classic_bytes";
/// Bytes of the fallbacks at their coarsest (always loaded), what the finer
/// ones take on top, and what they may take together (the project's Simple
/// Copies Memory); how many are coarser than their settings ask for.
pub const VG_COPIES_FLOOR_BYTES: &str = "meshes.vg_copies_floor_bytes";
pub const VG_COPIES_EXTRA_BYTES: &str = "meshes.vg_copies_extra_bytes";
pub const VG_COPIES_LIMIT_BYTES: &str = "meshes.vg_copies_limit_bytes";
pub const VG_COPIES_COARSER: &str = "meshes.vg_copies_coarser";
/// Virtual geometry's loaded detail (Detail Memory): bytes held, the most it may hold now, and what
/// the views need, loaded or not.
pub const VG_DETAIL_BYTES: &str = "meshes.vg_detail_bytes";
pub const VG_DETAIL_LIMIT_BYTES: &str = "meshes.vg_detail_limit_bytes";
pub const VG_DETAIL_WANTED_BYTES: &str = "meshes.vg_detail_wanted_bytes";
/// Pages of detail (128 KiB each) the views ask for, loading ahead included, and those left out
/// because only parts outside the view want them (Load Only What Is in View; 0 while it is off).
pub const VG_DETAIL_PAGES_ASKED: &str = "meshes.vg_detail_pages_asked";
pub const VG_DETAIL_PAGES_LEFT_OUT: &str = "meshes.vg_detail_pages_left_out";
/// The shape error in force, in hundredths of a display pixel: Shape Error, or more under Coarser When
/// Memory Is Full. The wanted bytes are what the views need at this one.
pub const VG_DETAIL_SHAPE_ERROR: &str = "meshes.vg_detail_shape_error_px100";
/// The largest shape error on screen that still waits for its detail, in hundredths of a display
/// pixel (0: none waits).
pub const VG_DETAIL_WAITING_ERROR: &str = "meshes.vg_detail_waiting_error_px100";
/// CPU microseconds of the last frame's impostor sync, virtual-geometry sync
/// and ray-traced scene preparation (the profiler's scopes `impostors.sync`,
/// `virtual_geometry.sync`, `ray_scene.prepare`, as numbers any view of the
/// statistics shows).
pub const CPU_IMPOSTORS_SYNC_US: &str = "meshes.cpu.impostors_sync_us";
pub const CPU_VIRTUAL_GEOMETRY_SYNC_US: &str = "meshes.cpu.virtual_geometry_sync_us";
pub const CPU_RAY_SCENE_PREPARE_US: &str = "meshes.cpu.ray_scene_prepare_us";
/// Programs the ray-traced scene's rows name this frame
/// (`crate::RAY_PROGRAMS`), the table-driven one included.
pub const RAY_PROGRAMS: &str = "meshes.ray_programs";
/// Bins the meshes' hit surfaces ran in this frame, summed over the ray
/// streams (one a stream when every hit takes the table-driven program).
pub const HIT_BINS: &str = "meshes.hit_bins";
/// Hit programs compiling (off the frame) this frame.
pub const HIT_PROGRAMS_PENDING: &str = "meshes.hit_programs_pending";
/// Hit programs whose compile failed (their hits shade by the table).
pub const HIT_PROGRAMS_FAILED: &str = "meshes.hit_programs_failed";
/// Programs the meshes' hit surfaces were handed this frame (the
/// `crate::RAY_PROGRAMS` payload's), summed over the ray streams.
pub const HIT_PROGRAMS_SEEN: &str = "meshes.hit_programs_seen";
/// Hit programs waiting for their material graph's source to be registered
/// (their hits shade by the table meanwhile).
pub const HIT_PROGRAMS_WAITING: &str = "meshes.hit_programs_waiting";
