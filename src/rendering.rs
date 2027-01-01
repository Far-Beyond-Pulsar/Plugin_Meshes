//! What the meshes plugin registers for a game that draws (and the editor):
//! the features, the scene join, the hosts and their settings, and the import
//! of models. A dedicated server is built without it.

use engine_backend::scene::ObjectJoinRegistration;
use engine_backend::scene::pick::PickRegistration;
use engine_backend::services::memory_owners::MemoryOwnerRegistration;
use engine_backend::services::vram::{IdleGpuCacheRegistration, VramProviderRegistration};
use engine_backend::subsystems::render::helio_renderer::RenderHostPartRegistration;
use engine_backend::subsystems::render::{AnimatedContentRegistration, RenderFeatureRegistration};
use meshes_component::components::SkinnedLevels;
use meshes_component::mesh_materials::MeshMaterialInstances;
use meshes_component::{MESH_BOUNDS_BUFFER, StaticMeshComponent};
use pulsar_scenedb::gpu::BufferKey;

/// The meshes' renderer config, with the project's `ray_tracing` settings the canopy's sky occlusion
/// builds from (`helio_pass_mesh_rays::canopy_sky`: the crowns' leaf optics).
fn configure_renderer(config: helio::RendererConfig) -> helio::RendererConfig {
    use engine_backend::subsystems::render::helio_renderer::project_settings;
    meshes_component::configure_renderer(config).with_feature(
        helio_pass_mesh_rays::RayTracingSettings::from_settings(&project_settings::resolved(
            &helio_pass_mesh_rays::RAY_TRACING,
        )),
    )
}

pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // The visibility bake, as Nebula runs it.
    for builder in helio_pass_baked_visibility::builders(p.origin()) {
        p.add(builder);
    }

    // The object batch (first in the frame's prepare slot), its culling, the
    // G-buffer, shadow, forward and transparent drawers and virtual geometry.
    p.add(RenderFeatureRegistration {
        origin: p.origin(),
        features: meshes_component::render_features,
        configure: configure_renderer,
    });

    // The scene join: first, since the other joins and the row joins read the
    // object rows it writes.
    p.add(ObjectJoinRegistration {
        origin: p.origin(),
        name: "meshes",
        order: 0,
        owner_bounds: Some(BufferKey::of(MESH_BOUNDS_BUFFER)),
        register_columns: meshes_component::register_columns,
        derivation: meshes_component::scene_join,
    });

    // The virtual-geometry host and the authored LOD selection.
    p.add(RenderHostPartRegistration {
        origin: p.origin(),
        name: "meshes",
        new: || Box::new(meshes_component::host_part::MeshesHostPart::new()),
    });

    // A mesh drawn with a shader graph that reads the frame clock animates; the
    // answer changes when a mesh does or when an instance binds its material.
    p.add(AnimatedContentRegistration {
        origin: p.origin(),
        name: "meshes.mesh_changes",
        watch: |world| world.open_change_cursor::<StaticMeshComponent>(),
        animated: meshes_component::meshes_read_time,
    });

    p.add(AnimatedContentRegistration {
        origin: p.origin(),
        name: "meshes.material_instance_changes",
        watch: |world| {
            world.open_change_cursor::<helio_mats::instance::MaterialInstanceComponent>()
        },
        animated: meshes_component::meshes_read_time,
    });

    // The material instances a mesh's slots hold.
    p.add(pulsar_world_registry::SceneSubsystemRegistration {
        origin: p.origin(),
        name: MeshMaterialInstances::NAME,
        install: |scene| scene.register_subsystem(MeshMaterialInstances::default()),
    });

    // One placement of an instance set is picked, not only its object. Its
    // files are read by the host above, so nothing is there without a renderer.
    p.add(PickRegistration {
        origin: p.origin(),
        name: "meshes.instanced",
        shape: meshes_component::instanced_mesh_pick::pick_shape,
        hit: Some(meshes_component::instanced_mesh_pick::hit),
        triangles: None,
        sub_objects: Some(&meshes_component::instanced_mesh_pick::SUB_OBJECTS),
    });

    // The level of detail each skinned mesh shows.
    p.add(pulsar_world_registry::SceneSubsystemRegistration {
        origin: p.origin(),
        name: SkinnedLevels::NAME,
        install: |scene| scene.register_subsystem(SkinnedLevels),
    });

    // Each virtual-geometry asset's memory, for the Memory Explorer: its
    // classic geometry, its fallback and its resident pages.
    p.add(MemoryOwnerRegistration {
        origin: p.origin(),
        owner: "Virtual geometry",
        columns: meshes_component::virtual_geometry_host::MEMORY_COLUMNS,
        rows: meshes_component::virtual_geometry_host::memory_rows,
    });

    // Each mesh asset's share of the shared vertex and index pools.
    p.add(MemoryOwnerRegistration {
        origin: p.origin(),
        owner: "Mesh geometry",
        columns: meshes_component::geometry_memory::MEMORY_COLUMNS,
        rows: meshes_component::geometry_memory::memory_rows,
    });

    // Each impostor atlas's memory, and its textures' claims on video memory.
    p.add(MemoryOwnerRegistration {
        origin: p.origin(),
        owner: "Mesh impostors",
        columns: meshes_component::impostor_host::MEMORY_COLUMNS,
        rows: meshes_component::impostor_host::memory_rows,
    });
    p.add(VramProviderRegistration {
        origin: p.origin(),
        owner: "Mesh impostors",
        claims: meshes_component::impostor_host::vram_claims,
    });
    // Atlas textures kept for the next renderer, emptied when a viewport is
    // freed for a game library, or that library stops (#2349).
    p.add(IdleGpuCacheRegistration {
        origin: p.origin(),
        name: "Mesh impostor atlases",
        release: || {
            helio_pass_impostor::release_idle_atlases_at(
                std::time::Duration::ZERO,
                std::time::Instant::now(),
            )
        },
    });

    // The project's `virtual_geometry` settings group.
    p.add(
        pulsar_settings::project::rendering::SettingsGroupRegistration {
            origin: p.origin(),
            group: &meshes_component::vg_settings::VIRTUAL_GEOMETRY,
        },
    );

    // The project's `ray_tracing` settings group: which meshes the
    // ray-traced scene holds, and its skinned refit budget.
    p.add(
        pulsar_settings::project::rendering::SettingsGroupRegistration {
            origin: p.origin(),
            group: &helio_pass_mesh_rays::RAY_TRACING,
        },
    );

    // The project's `transparency` settings group: refraction and rough
    // glass blur.
    p.add(
        pulsar_settings::project::rendering::SettingsGroupRegistration {
            origin: p.origin(),
            group: &helio_pass_transparent::TRANSPARENCY,
        },
    );

    // The project's `clade` settings group (near composed plants).
    p.add(
        pulsar_settings::project::rendering::SettingsGroupRegistration {
            origin: p.origin(),
            group: &meshes_component::clade_settings::CLADE,
        },
    );
    p.add(
        pulsar_settings::project::rendering::SettingsGroupRegistration {
            origin: p.origin(),
            group: &meshes_component::mesh_tiling::MESH_TILES,
        },
    );
    p.add(
        pulsar_settings::project::rendering::SettingsGroupRegistration {
            origin: p.origin(),
            group: &meshes_component::instanced_mesh_settings::MESH_INSTANCES,
        },
    );

    // The project's `impostors` settings group.
    p.add(
        pulsar_settings::project::rendering::SettingsGroupRegistration {
            origin: p.origin(),
            group: &helio_pass_impostor::IMPOSTORS,
        },
    );

    // Models (FBX, glTF, OBJ, USD...) import as native mesh assets.
    p.add(asset_import::importer::ImporterRegistration {
        origin: p.origin(),
        importer: &meshes_component::import::ModelImporter,
    });
}
