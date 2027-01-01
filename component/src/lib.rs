//! Meshes (`pulsar.meshes`): the component crate of the plugin that owns
//! meshes, their virtual geometry and their asset import.
//!
//! - The SceneDB components ([`components`]): `StaticMeshComponent` and its
//!   derived draw rows (`StaticMeshDraw`), `SkeletalMeshComponent`,
//!   `LODComponent`, `VirtualGeometryComponent`; mesh assets ([`mesh_cache`],
//!   [`mesh_files`]) and their slots' materials ([`mesh_materials`], through
//!   the materials' api only).
//! - What the engine runs for them, each through a generic registration
//!   (the engine names no mesh): the scene join and its source columns
//!   (`ObjectJoinRegistration`), the virtual-geometry host and the authored
//!   LOD selection ([`host_part`], a `RenderHostPartRegistration`), picking,
//!   framing and debug geometry (`ContentGeometryRegistration`), animated surfaces (`AnimatedContentRegistration`),
//!   movability, the skinned meshes an animator drives
//!   (`helio_component::skinning::SkinnedMeshAccess`), the headless report,
//!   the virtual-geometry project settings ([`vg_settings`]) and the
//!   mesh asset reloads.
//! - The plugin's Helio features: the object batch (first in the frame's
//!   prepare slot), its culling around the depth pyramid, the drawers (the
//!   G-buffer, shadow-caster, forward and transparent phases), virtual
//!   geometry and the meshes' tracer of ray streams (`helio-pass-mesh-rays`).
//!
//! This crate registers nothing itself: the plugin's root crate
//! (`meshes_plugin`) submits every registration above, in one place.

/// The geometry of a mesh file a component names.
pub mod asset_geometry;
#[cfg(feature = "gpu")]
mod drawing;
#[cfg(feature = "gpu")]
pub use drawing::*;

/// The virtual-geometry build as a Nebula builder.
#[cfg(feature = "prepare")]
pub mod virtual_geometry_build;

#[cfg(feature = "gpu")]
pub mod authored_lod;
#[cfg(feature = "gpu")]
mod canopy_cover;
#[cfg(feature = "prepare")]
pub mod clade_build;
#[cfg(feature = "prepare")]
pub mod clade_job;
#[cfg(feature = "prepare")]
pub mod clade_prepare;
#[cfg(feature = "gpu")]
pub mod clade_settings;
#[cfg(feature = "prepare")]
mod clade_sky;
#[cfg(feature = "gpu")]
pub mod clade_store;
#[cfg(feature = "gpu")]
pub mod clade_vg;
#[cfg(feature = "prepare")]
pub mod clade_vg_cook;
#[cfg(feature = "gpu")]
pub mod clade_view;
pub mod components;
#[cfg(feature = "gpu")]
pub mod copy_budget;
#[cfg(feature = "gpu")]
mod cut_out_micromaps;
#[cfg(feature = "gpu")]
mod detail_memory;
#[cfg(feature = "gpu")]
mod entity_map;
#[cfg(feature = "gpu")]
mod expected_geometry;
pub mod geometry_memory;
#[cfg(feature = "gpu")]
pub mod host_part;
#[cfg(feature = "gpu")]
pub mod import;
#[cfg(feature = "gpu")]
mod impostor_blocks;
#[cfg(feature = "prepare")]
pub mod impostor_build;
#[cfg(feature = "gpu")]
mod impostor_findings;
#[cfg(feature = "gpu")]
pub mod impostor_host;
#[cfg(feature = "gpu")]
mod impostor_materials;
#[cfg(feature = "gpu")]
pub mod impostor_mean_reduce;
#[cfg(feature = "gpu")]
mod impostor_owned;
#[cfg(feature = "prepare")]
pub mod impostor_prepare;
#[cfg(feature = "prepare")]
mod impostor_progress;
#[cfg(feature = "gpu")]
mod impostor_residency;
/// The bake state of a mesh's impostor, for the details panel.
#[cfg(feature = "prepare")]
pub mod impostor_status;
#[cfg(feature = "gpu")]
pub mod impostor_store;
#[cfg(feature = "gpu")]
pub mod instanced_mesh_host;
#[cfg(feature = "gpu")]
pub mod instanced_mesh_pick;
#[cfg(feature = "gpu")]
mod instanced_mesh_rays;
#[cfg(feature = "gpu")]
pub mod instanced_mesh_settings;
mod load_cost;
#[cfg(feature = "prepare")]
mod loading_status;
#[cfg(feature = "gpu")]
mod lod_findings;
pub mod mesh_cache;
pub mod mesh_files;
#[cfg(feature = "gpu")]
pub mod mesh_materials;
#[cfg(feature = "gpu")]
mod mesh_places;
pub mod mesh_spatial;
#[cfg(feature = "gpu")]
pub mod mesh_tiling;
#[cfg(feature = "prepare")]
mod old_mesh_files;
#[cfg(feature = "gpu")]
pub mod owned_composed_host;
#[cfg(feature = "gpu")]
pub mod owned_geometry_host;
#[cfg(feature = "gpu")]
pub mod plant_cards;
/// Mesh objects drawn as composed plants.
#[cfg(feature = "gpu")]
pub mod plant_objects_host;
#[cfg(feature = "gpu")]
mod plant_scene;
#[cfg(feature = "gpu")]
mod pose_table;
#[cfg(feature = "gpu")]
mod proxy_pool;
#[cfg(feature = "gpu")]
mod ray_budget;
#[cfg(feature = "gpu")]
pub mod ray_scene;
#[cfg(feature = "gpu")]
mod ray_standins;
#[cfg(feature = "gpu")]
mod ray_table;
pub mod records;
#[cfg(feature = "gpu")]
mod set_shadow_proxy;
#[cfg(feature = "gpu")]
mod settings_findings;
#[cfg(feature = "gpu")]
mod shared_blas;
#[cfg(feature = "gpu")]
pub mod skin_cache;
#[cfg(feature = "gpu")]
mod small_vg_findings;
/// A mesh bent along a path.
pub mod spline_mesh;
/// One merged mesh with a small baked texture, standing for a square of a level.
#[cfg(feature = "gpu")]
pub mod square_bake;
mod stored_geometry;
/// How far a mesh matters, for a level that streams.
pub mod streaming;
#[cfg(feature = "gpu")]
pub mod vg_settings;
#[cfg(feature = "gpu")]
pub mod virtual_geometry_host;
#[cfg(feature = "gpu")]
pub mod virtual_geometry_instances;

pub use components::*;

use pulsar_scenedb::{Entity, World};

// ── Picking ─────────────────────────────────────────────────────────────────

/// The box around `object`'s enabled meshes' local bounding spheres; a
/// skinned mesh's is where its pose has it.
pub fn mesh_local_bounds(world: &World, object: Entity) -> Option<(glam::Vec3, glam::Vec3)> {
    use pulsar_scene_model::attachments::enabled_components_of;
    let spheres = enabled_components_of::<StaticMeshComponent>(world, object)
        .into_iter()
        .map(|(_, mesh)| mesh.bounds_local)
        .chain(
            enabled_components_of::<SkeletalMeshComponent>(world, object)
                .into_iter()
                .filter(|(_, mesh)| mesh.loaded_mesh.is_some())
                .map(|(_, mesh)| mesh.bounds_local),
        );
    let mut local: Option<(glam::Vec3, glam::Vec3)> = None;
    for [x, y, z, radius] in spheres {
        // No geometry loaded yet: nothing to frame.
        if !(radius > 0.0) {
            continue;
        }
        let (center, extent) = (glam::Vec3::new(x, y, z), glam::Vec3::splat(radius));
        let (min, max) = (center - extent, center + extent);
        local = Some(match local {
            Some((lo, hi)) => (lo.min(min), hi.max(max)),
            None => (min, max),
        });
    }
    local
}

/// The meshes' pick shape: the box around their bounding spheres, refined by [`mesh_hit`]
/// (the object's triangles), so a ray inside the box but off the triangles misses.
pub fn mesh_pick_shape(
    world: &World,
    object: Entity,
) -> Option<engine_backend::scene::pick::PickShape> {
    mesh_local_bounds(world, object)
        .map(|(min, max)| engine_backend::scene::pick::PickShape::Custom { min, max })
}

/// A local ray against `object`'s enabled meshes' triangles: their full
/// geometry, also while an instance shows its virtual-geometry fallback.
/// Deferred when that geometry is a mapped file, which may have to be read, or
/// when its ray index is still to be made.
pub fn mesh_hit(
    world: &World,
    object: Entity,
    ray: &engine_backend::scene::pick::PickRay,
) -> Option<engine_backend::scene::pick::RayTest> {
    let (origin, direction) = (ray.origin, ray.direction);
    use engine_backend::scene::pick::RayTest;
    let meshes: Vec<_> = pulsar_scene_model::attachments::enabled_components_of::<
        StaticMeshComponent,
    >(world, object)
    .into_iter()
    .filter(|(_, mesh)| {
        let (vertices, indices) = (mesh.source_vertices(), mesh.source_indices());
        vertices.len() >= 3 && (indices.is_empty() || indices.len() >= 3)
    })
    .map(|(_, mesh)| mesh_spatial::RayMesh {
        key: mesh.source_key(),
        vertices: mesh.source_shared_vertices(),
        indices: mesh.source_shared_indices(),
    })
    .collect();
    // Skinned meshes are hit as posed now.
    let skinned = pulsar_scene_model::attachments::enabled_components_of::<SkeletalMeshComponent>(
        world, object,
    );
    if meshes.is_empty() && !skinned.iter().any(|(_, mesh)| mesh.loaded_mesh.is_some()) {
        return None;
    }
    let posed = skinned
        .into_iter()
        .filter_map(|(instance, mesh)| {
            let shared = world
                .get::<components::ShownShared>(instance)
                .and_then(|shown| components::shared_palette(world, mesh, &shown.0));
            mesh.raycast_posed(shared.as_deref(), origin, direction)
        })
        .min_by(f32::total_cmp);
    let in_memory = meshes.iter().all(mesh_spatial::RayMesh::in_memory);
    let test = move || {
        meshes
            .iter()
            .filter_map(|mesh| mesh.raycast(origin, direction))
            .chain(posed)
            .filter(|t| *t >= 0.0 && t.is_finite())
            .min_by(f32::total_cmp)
    };
    Some(if in_memory {
        RayTest::Done(test())
    } else {
        RayTest::Deferred(Box::new(test))
    })
}

/// Every enabled mesh triangle of the objects `wanted` accepts, in its owner's
/// local space (each mesh's full geometry, which may be read from its file).
pub fn mesh_triangles(
    world: &World,
    wanted: &dyn Fn(Entity) -> bool,
    visit: &mut dyn FnMut(Entity, [glam::Vec3; 3]) -> bool,
) {
    for (_, owner, mesh) in
        pulsar_scene_model::attachments::enabled_components::<StaticMeshComponent>(world)
    {
        if !wanted(owner) {
            continue;
        }
        let vertices = mesh.source_vertices();
        for triangle in mesh.source_indices().chunks_exact(3) {
            let corner = |index: u32| {
                vertices
                    .get(index as usize)
                    .map(|vertex| glam::Vec3::from_array(vertex.position))
            };
            let (Some(a), Some(b), Some(c)) = (
                corner(triangle[0]),
                corner(triangle[1]),
                corner(triangle[2]),
            ) else {
                continue;
            };
            if !visit(owner, [a, b, c]) {
                return;
            }
        }
    }
}

/// The triangles of [`mesh_triangles`] that `object` shows, for another thread,
/// or that some of them are still loading.
pub fn mesh_content(world: &World, object: Entity) -> engine_backend::scene::content::Content {
    use engine_backend::scene::content::{Content, Triangles};
    use pulsar_scenedb::AssetState;
    let mut all: Vec<Triangles> = Vec::new();
    for (_, mesh) in
        pulsar_scene_model::attachments::enabled_components_of::<StaticMeshComponent>(world, object)
    {
        if mesh.source_key() == MeshGeometryKey::NONE && mesh.source_vertices().is_empty() {
            let is_failed = matches!(world.asset_state(mesh.mesh), AssetState::Failed(_));
            if mesh.mesh.source().is_some() && !is_failed {
                return Content::Arriving;
            }
            continue;
        }
        let vertices = mesh.source_shared_vertices();
        let indices = mesh.source_shared_indices();
        all.push(std::sync::Arc::new(move |visit| {
            for triangle in indices.chunks_exact(3) {
                let [a, b, c] = [triangle[0], triangle[1], triangle[2]].map(|index| {
                    let vertex = vertices.get(index as usize);
                    vertex.map(|vertex| glam::Vec3::from_array(vertex.position))
                });
                if let (Some(a), Some(b), Some(c)) = (a, b, c) {
                    visit([a, b, c]);
                }
            }
        }));
    }
    Content::There(all)
}

// ── What the root registers for the engine's hooks ──────────────────────────

/// What a headless run reports of the meshes: how many mesh components
/// there are and how many bound their geometry.
pub fn content_report(world: &World) -> serde_json::Value {
    let mut components = 0;
    let mut bound = 0;
    for (_, mesh) in world.query::<&StaticMeshComponent>() {
        components += 1;
        if mesh.geometry_key != MeshGeometryKey::NONE {
            bound += 1;
        }
    }
    serde_json::json!({ "components": components, "bound": bound })
}
