//! The meshes' public contract, the one place another kind reads a mesh
//! concept from:
//! - what their components author: the packed vertex layout, mesh uploads,
//!   the object, render-group and sublevel rows ([`rows`]), the mesh pools;
//! - what their batch publishes each frame for the passes that draw or cull
//!   mesh content: the instance and draw rows ([`draw`]), the object batch's
//!   and the culled batch's frame data, draw segments, draw slots and the
//!   multi-draw they are issued with; in WGSL, [`DRAW_ROWS_SNIPPET`];
//! - the buffers their ray-tracing projection publishes beside the frame's
//!   TLAS (`helio_frame_api::rays::SceneRays`): the instance rows
//!   ([`RAY_INSTANCES`]), each TLAS instance's transform
//!   ([`RAY_INSTANCE_TRANSFORMS`]), the coordinate spaces' mask groups
//!   ([`RAY_SPACE_GROUPS`]) and the proxy pool ([`RAY_PROXY_VERTICES`],
//!   [`RAY_PROXY_INDICES`]); in WGSL, [`RAY_ROWS_SNIPPET`] and
//!   [`RAY_SURFACE_SNIPPET`]; and, as
//!   payloads, the programs the rows' materials are evaluated by at hits
//!   ([`RAY_PROGRAMS`]) and the emitting sections as the frame's lights
//!   ([`RAY_EMITTERS`]).
//!
//! What bakes give a frame (lightmap regions, the potentially visible set) is
//! here too ([`LIGHTMAP_REGIONS`], [`BAKED_PVS`]): the meshes' passes read it.
//!
//! No passes: a kind that reads meshes depends on this crate, never on the
//! meshes' feature crates. With `host-rows`, the rows as SceneDB components
//! for standalone hosts ([`host_rows`]).

mod asset_types;
#[cfg(feature = "gpu")]
mod binding;
#[cfg(feature = "gpu")]
pub use binding::{bindable, storage_binding_limit};
#[cfg(feature = "gpu")]
mod baked;
#[cfg(feature = "gpu")]
mod canopy_volumes;
#[cfg(feature = "gpu")]
mod classic_sources;
#[cfg(feature = "gpu")]
mod crown_sky;
#[cfg(feature = "gpu")]
mod culled_batch_frame_data;
#[cfg(feature = "gpu")]
pub mod draw;
#[cfg(feature = "gpu")]
mod draw_segments;
#[cfg(feature = "gpu")]
pub mod draw_slots;
#[cfg(feature = "gpu")]
mod emitters;
#[cfg(feature = "host-rows")]
pub mod host_rows;
#[cfg(feature = "gpu")]
mod impostor_mean;
#[cfg(feature = "gpu")]
mod impostor_sources;
#[cfg(feature = "gpu")]
mod impostor_wants;
#[cfg(feature = "gpu")]
mod indirect_draw;
pub mod instance_record;
#[cfg(feature = "gpu")]
pub mod instance_set_rows;
pub mod instance_sets;
#[cfg(feature = "gpu")]
mod mesh_outline;
#[cfg(feature = "gpu")]
mod object_batch_frame_data;
#[cfg(feature = "gpu")]
mod owned_composed;
#[cfg(feature = "gpu")]
mod owned_geometry;
#[cfg(feature = "gpu")]
mod plant_objects;
#[cfg(feature = "gpu")]
mod portal_occurrence_frame_data;
#[cfg(feature = "gpu")]
pub mod quality;
#[cfg(feature = "gpu")]
mod ray_occluders;
#[cfg(feature = "gpu")]
mod ray_plants;
#[cfg(feature = "gpu")]
mod rays;
#[cfg(feature = "gpu")]
mod representation;
#[cfg(feature = "gpu")]
pub mod rows;
#[cfg(feature = "gpu")]
mod shadow_proxies;
#[cfg(feature = "gpu")]
mod snippets;
#[cfg(feature = "gpu")]
pub mod stats;
#[cfg(feature = "gpu")]
mod sun_page_views;
#[cfg(feature = "gpu")]
mod vg_columns;
pub mod vg_cost;
#[cfg(feature = "gpu")]
pub use vg_columns::{
    vg_published_instances, vg_run_instances, VgPublishedInstances, VgRunInstances,
};

pub use asset_types::{MeshUpload, PackedVertex, SectionedMeshUpload, SkinVertex};
#[cfg(feature = "gpu")]
pub use baked::{
    bake_mesh_id, baked_object_row, BakedPvsData, LightmapRegion, BAKED_PVS, LIGHTMAP_REGIONS,
    LIGHTMAP_REGIONS_MARKER, LIGHTMAP_REGIONS_SNIPPET, LIGHTMAP_UV,
};
#[cfg(feature = "gpu")]
pub(crate) use canopy_volumes::box_distance_squared;
#[cfg(feature = "gpu")]
pub use canopy_volumes::{volume_within, CanopyVolume, CanopyVolumeSource, CanopyVolumes};
#[cfg(feature = "gpu")]
pub use classic_sources::{ClassicInstanceSource, ClassicSourceBuffers, ClassicSources};
#[cfg(feature = "gpu")]
pub use crown_sky::{
    crown_sky_light, crown_sky_plane, pack_crown_sky, unpack_crown_sky, CROWN_SKY_FLOOR,
    CROWN_SKY_SNIPPET,
};
#[cfg(feature = "gpu")]
pub use culled_batch_frame_data::{CulledBatchFrameData, CULLED_BATCH};
#[cfg(feature = "gpu")]
pub use draw::*;
#[cfg(feature = "gpu")]
pub use draw_segments::{
    front_face, DrawSegment, DrawSegments, ShadingBucket, RASTER_FLAG_REVERSED_WINDING,
};
#[cfg(feature = "gpu")]
pub use draw_slots::{
    draw_vertices, identity_buffer, DrawSlots, DRAW_CHAIN_LAYOUT, DRAW_CHAIN_LOCATION,
    DRAW_SLOT_LAYOUT, DRAW_SLOT_LOCATION, DRAW_VERTEX_LAYOUT, DRAW_VERTEX_LOCATION,
};
#[cfg(feature = "gpu")]
pub use emitters::{
    EmitterShapeKey, EmitterTable, RayEmitter, RayEmitterShape, RayEmitters, RAY_EMITTERS,
    RAY_EMITTER_LIVE, RAY_EMITTER_SPACE_SHIFT, RAY_EMITTER_TWO_SIDED,
};
#[cfg(feature = "gpu")]
pub use impostor_mean::{
    ImpostorMeanRow, ImpostorThumbTexel, IMPOSTOR_MEAN, IMPOSTOR_MEAN_ROW_BYTES,
    IMPOSTOR_MEAN_SNIPPET, IMPOSTOR_THUMBS, IMPOSTOR_THUMB_TEXELS, IMPOSTOR_THUMB_TEXEL_BYTES,
    IMPOSTOR_VIEW_MAPPING_SNIPPET,
};
#[cfg(feature = "gpu")]
pub use impostor_sources::{
    ImpostorInstanceSource, ImpostorLateSources, ImpostorReadyRow, ImpostorSourceBuffers,
    ImpostorSources, IMPOSTOR_ARGS_BYTES, IMPOSTOR_DRAWER_ORDER, IMPOSTOR_FAR_HEXAGON_VERTICES,
    IMPOSTOR_FAR_VERTICES, IMPOSTOR_LATE_DRAWER_ORDER, IMPOSTOR_MAX_BANDS, IMPOSTOR_MAX_SLOTS,
    IMPOSTOR_READY, IMPOSTOR_READY_ROW_BYTES, IMPOSTOR_READY_SNIPPET,
};
#[cfg(feature = "gpu")]
pub use impostor_wants::{ImpostorWant, ImpostorWants};
#[cfg(feature = "gpu")]
pub use indirect_draw::{multi_draw_indexed_indirect, GpuDrawCount, DRAW_INDEXED_INDIRECT_STRIDE};
#[cfg(feature = "gpu")]
pub use instance_record::MESH_INSTANCE_RECORD_SNIPPET;
pub use instance_record::{random_of, MeshInstanceRecord};
#[cfg(feature = "gpu")]
pub use instance_set_rows::{
    MeshSetCell, MeshSetDraw, MeshSetLimits, MeshSetLink, MeshSetPlace, MeshSetProxy,
    MeshSetReport, MeshSetRow, MeshSetRun, MeshSetTable, MESH_INSTANCE_SETS_SNIPPET, MESH_SETS,
    MESH_SET_CASTS_SHADOW, MESH_SET_CELLS, MESH_SET_DRAWS, MESH_SET_ENABLED, MESH_SET_MAX_SECTIONS,
    MESH_SET_MOVING, MESH_SET_NO_DECALS, MESH_SET_PROXIES, MESH_SET_PROXY_INDICES,
    MESH_SET_RECORDS, MESH_SET_REVERSED_FACES, MESH_SET_VIRTUAL_GEOMETRY,
};
pub use instance_sets::{
    sort_into_cells, write_mesh_instances, MeshInstanceCell, MeshInstanceIndex,
    MESH_INSTANCES_EXTENSION,
};
#[cfg(feature = "gpu")]
pub use mesh_outline::{MeshOutline, OUTLINE_BANDS};
#[cfg(feature = "gpu")]
pub use object_batch_frame_data::{IndirectDispatchArgs, ObjectBatchFrameData, OBJECT_BATCH};
#[cfg(feature = "gpu")]
pub use owned_composed::{
    OwnedComposedRow, OwnedPlacement, OWNED_COMPOSED, OWNED_COMPOSED_PARTS, OWNED_COMPOSED_SNIPPET,
    OWNED_PLACEMENTS,
};
#[cfg(feature = "gpu")]
pub use owned_geometry::{
    owned_geometry_key, GpuVgInstance, OwnedGeometryInfo, OwnedGeometryLink, OwnedGeometryRow,
    OwnedGeometryWant, OwnedGeometryWants, OwnedMesh, OwnedSection, VgPublished, VgRun, VgRunGate,
    VgRunOffers, INST_COMPOSED, INST_CONE_CULL, INST_ENABLED, INST_IMPOSTOR, INST_PUBLISHED,
    INST_SECTION_MASK, INST_SECTION_SHIFT, OWNED_GEOMETRY, OWNED_GEOMETRY_NOT_READY,
    OWNED_GEOMETRY_ROW_BYTES, OWNED_GEOMETRY_SECTIONS, OWNED_GEOMETRY_SNIPPET,
    RASTER_FLAG_HASHED_ALPHA, VG_FORMAT_SNIPPET,
};
#[cfg(feature = "gpu")]
pub use plant_objects::{
    vg_run_composed_parts, MeshPlantRow, MeshPlantRun, CLADE_FORM_SNIPPET, MESH_PLANT_COUNT,
    MESH_PLANT_LIST, VG_PLANTS,
};
#[cfg(feature = "gpu")]
pub use portal_occurrence_frame_data::{PortalOccurrenceFrameData, PORTAL_OCCURRENCES};
#[cfg(feature = "gpu")]
pub use ray_occluders::{
    OccluderAlpha, OccluderScene, RayOccluderPorts, RayOccluders, RAY_OCCLUDER_SNIPPETS,
};
#[cfg(feature = "gpu")]
pub use ray_plants::{
    RayPlant, RayPlantGroup, RayPlantSource, RayPlants, CARD_HEADER_WORDS, CARD_TEXEL_WORDS,
    CARD_TRANSMISSION_SCALE, CARD_VIEWS,
};
#[cfg(feature = "gpu")]
pub use representation::{
    dissolve_level, dissolve_mask, impostor_switch_width, impostor_takes, ImpostorSwitch,
    DISSOLVE_ONE, IMPOSTOR_DEBUG_CATEGORY, IMPOSTOR_SWITCH_FULL_RADIUS, REPRESENTATION_COLOURS,
    REPRESENTATION_DEBUG_SNIPPET, REPRESENTATION_DEBUG_VIEW, REPRESENTATION_IMPOSTOR,
    REPRESENTATION_IMPOSTOR_FIRST, REPRESENTATION_PORTAL_CLASSIC, REPRESENTATION_ROWS_SNIPPET,
    REPRESENTATION_SLOT_SHIFT, REPRESENTATION_SNIPPET, REPRESENTATION_SUPPRESSED, SWITCH_BANDS,
    SWITCH_BAND_DEBUG_VIEW,
};
#[cfg(feature = "gpu")]
pub use rows::{
    RenderGroupRow, SkinCacheRow, SkinnedVertex, StaticObjectRow, CLASSIC_SUPPRESSED, MESH_INDICES,
    MESH_POOL_VERTICES, MESH_VERTICES, OBJECTS_MOVED, OBJECTS_STRUCTURE, RENDER_GROUPS,
    SKELETAL_MORPHS, SKELETAL_SKIN_VERTICES, SKIN_CACHE, SKIN_CACHE_ROWS, SKIN_MORPHS, SKIN_POSES,
    SKIN_VERTICES, STATIC_OBJECTS, STATIC_OBJECT_OWNERS, VG_INSTANCES, VG_INSTANCE_ROWS,
};
#[cfg(feature = "gpu")]
pub use shadow_proxies::{
    ClusterCasterDrawer, ClusterCasterFace, ClusterCasterFrame, ClusterCasterSource,
    PublishedCasters, ShadowCasterSource, ShadowProxies, ShadowProxyBuffers, ShadowProxyDrawer,
    ShadowProxyFace, ShadowProxyState, ShadowSourceFrame, ShadowSourceJob, ShadowSourceLists,
    TracedCasterSource, TracedGather, TracedTree, MAX_SOURCE_FACES, SHADOW_PAGES_SNIPPET,
    SHADOW_PROXY_RULE_SNIPPET, TRACED_COUNT_TREES, TRACED_DISPATCH_WORDS, TRACED_GRID_SPAN,
    TRACED_MAX_RADIUS, TRACED_PLACED, TRACED_SHADOWS_SNIPPET, TRACED_SLOTS, TRACED_TREE_BYTES,
};

#[cfg(feature = "gpu")]
pub use sun_page_views::{SunPageViews, MESH_SUN_PAGE_VIEWS};

#[cfg(feature = "gpu")]
pub use rows::{SkinReachEntry, SkinReachHeader, SKIN_SHADOW_REACH};

#[cfg(feature = "gpu")]
pub use rays::*;
#[cfg(feature = "gpu")]
pub use snippets::*;
