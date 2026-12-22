//! What the meshes plugin registers for a game (and the editor): every
//! runtime contribution, grouped by the engine seam it plugs into.

use engine_backend::scene::ObjectJoinRegistration;
use engine_backend::scene::game_hooks::{
    AssetChangedRegistration, AssetLinksChangedRegistration, ContentReportRegistration,
};
use engine_backend::services::memory_owners::MemoryOwnerRegistration;
use engine_backend::services::vram::VramProviderRegistration;
use engine_backend::scene::{ClassSpec, ComponentsBuilder};
use engine_backend::subsystems::render::helio_renderer::{
    PickRegistration, RenderHostPartRegistration,
};
use engine_backend::subsystems::render::{AnimatedContentRegistration, RenderFeatureRegistration};
use helio_component::asset_component::{AssetComponentRegistration, AssetReloadRegistration};
use helio_component::components::MovabilityRegistration;
use helio_component::skinning::{SkeletalPoseAccess, SkinnedMeshAccess};
use meshes_component::components::{self, SkeletalMeshComponent};
use meshes_component::mesh_materials::MeshMaterialInstances;
use meshes_component::{
    LODComponent, MESH_BOUNDS_BUFFER, StaticMeshComponent, VirtualGeometryComponent,
};
use plugin_editor_api::AssetKind;
use pulsar_scenedb::gpu::BufferKey;

/// The meshes' renderer config, with the project's `ray_tracing` settings the canopy's sky occlusion
/// builds from (`helio_pass_mesh_rays::canopy_sky`: the crowns' leaf optics).
fn configure_renderer(config: helio::RendererConfig) -> helio::RendererConfig {
    use engine_backend::subsystems::render::helio_renderer::project_settings;
    meshes_component::configure_renderer(config).with_feature(helio_pass_mesh_rays::RayTracingSettings::from_settings(
        &project_settings::resolved(&helio_pass_mesh_rays::RAY_TRACING),
    ))
}

/// Everything the plugin registers for a game (and the editor).
pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // ── Component classes ───────────────────────────────────────────────────

    p.components()
        .class::<StaticMeshComponent>(ClassSpec {
            streams: Some(meshes_component::streaming::static_mesh_reach),
            ..ClassSpec::default()
        })
        .class::<SkeletalMeshComponent>(ClassSpec::default())
        // These two tune the object's mesh and reach no further than it.
        .class::<LODComponent>(ClassSpec {
            streams: Some(|_| Some(0.0)),
            ..ClassSpec::default()
        })
        .class::<VirtualGeometryComponent>(ClassSpec {
            streams: Some(|_| Some(0.0)),
            ..ClassSpec::default()
        });

    // ── Rendering ───────────────────────────────────────────────────────────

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

    // Picking, framing and debug geometry over enabled meshes.
    p.add(PickRegistration {
        origin: p.origin(),
        name: "meshes",
        shape: meshes_component::mesh_pick_shape,
        hit: Some(meshes_component::mesh_hit),
        triangles: Some(meshes_component::mesh_triangles),
        sub_objects: None,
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

    // ── Scene ───────────────────────────────────────────────────────────────

    // The material instances a mesh's slots hold.
    p.add(pulsar_world_registry::SceneSubsystemRegistration {
        origin: p.origin(),
        name: MeshMaterialInstances::NAME,
        install: |scene| scene.register_subsystem(MeshMaterialInstances::default()),
    });

    // What an object's mesh instances author fixes the object.
    p.add(MovabilityRegistration {
        origin: p.origin(),
        name: "meshes",
        of: |world, instance| {
            world
                .get::<StaticMeshComponent>(instance)
                .map(|mesh| mesh.movability)
        },
    });

    // An animator (the animation plugin's) finds the skinned mesh it drives and
    // shows its pose there (`helio_component::skinning`).
    p.add(SkinnedMeshAccess {
        origin: p.origin(),
        name: "meshes.skeletal",
        instance: |world, owner, ordinal| {
            pulsar_world_registry::instances::resolve_instance(
                world,
                owner,
                components::SKELETAL_MESH_COMPONENT,
                ordinal,
            )
        },
        binding: |world, instance| {
            world
                .get::<SkeletalMeshComponent>(instance)
                .map(|mesh| mesh.binding())
        },
        show_pose: |world, instance, bones, pose| {
            world
                .get_mut::<SkeletalMeshComponent>(instance)
                .map(|mut mesh| mesh.show_pose(bones, pose))
                .is_some()
        },
        set_animated: components::set_animated_meshes,
    });

    // A physics rig reads and drives the pose of a skinned mesh no animator
    // drives (a ragdoll on a bare mesh).
    p.add(SkeletalPoseAccess {
        origin: p.origin(),
        name: "meshes.skeletal_pose",
        of_mesh: true,
        component: pulsar_scenedb::component_id::<SkeletalMeshComponent>,
        pose: components::held_pose,
        drive_bones: components::drive_held_bones,
        release_bones: components::release_held_bones,
    });

    // A skinned mesh keeps the id its link resolved to; a changed file index
    // resolves it again.
    p.add(AssetLinksChangedRegistration {
        origin: p.origin(),
        name: "meshes.skeletal_asset_links",
        relink: components::relink_skeletal_meshes,
    });

    // A skinned mesh reads its skeleton's rest pose with its asset.
    p.add(AssetChangedRegistration {
        origin: p.origin(),
        name: "meshes.skeletal_rest_pose",
        on_changed: components::skeleton_file_changed,
    });

    // A headless run reports the mesh components and how many bound geometry.
    p.add(ContentReportRegistration {
        origin: p.origin(),
        key: "meshes",
        report: meshes_component::content_report,
    });

    // Each virtual-geometry asset's memory, for the Memory Explorer: its
    // classic geometry, its fallback and its resident pages.
    p.add(MemoryOwnerRegistration {
        origin: p.origin(),
        owner: "Virtual geometry",
        columns: meshes_component::virtual_geometry_host::MEMORY_COLUMNS,
        rows: meshes_component::virtual_geometry_host::memory_rows,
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

    // The project's `impostors` settings group.
    p.add(
        pulsar_settings::project::rendering::SettingsGroupRegistration {
            origin: p.origin(),
            group: &helio_pass_impostor::IMPOSTORS,
        },
    );

    // ── Assets ──────────────────────────────────────────────────────────────

    // A mesh asset dropped in a level becomes a static mesh component.
    p.add(AssetComponentRegistration {
        origin: p.origin(),
        asset_kind: AssetKind::Mesh,
        class_name: "StaticMeshComponent",
        value_for: |path| Box::new(StaticMeshComponent::for_mesh_asset(path)),
    });

    // A changed mesh file reloads its mesh asset.
    p.add(AssetReloadRegistration {
        origin: p.origin(),
        name: "meshes",
        kind: AssetKind::Mesh,
        sources_for_file: |path| vec![meshes_component::mesh_source_for_file(path)],
    });

    // Models (FBX, glTF, OBJ, USD...) import as native mesh assets.
    p.add(asset_import::importer::ImporterRegistration {
        origin: p.origin(),
        importer: &meshes_component::import::ModelImporter,
    });

    // ── Level records ───────────────────────────────────────────────────────

    p.add(pulsar_class::records::RecordMigrationRegistration {
        origin: p.origin(),
        name: "meshes.fold_material_override",
        description: meshes_component::records::FOLDED,
        entries: Some(meshes_component::records::fold_material_override),
        from_props: None,
        stale_props: &[],
        retired_fields: &[],
    });

    p.add(pulsar_class::records::RecordMigrationRegistration {
        origin: p.origin(),
        name: "meshes.mesh_from_props",
        description: meshes_component::records::FROM_PROPS,
        entries: None,
        from_props: Some(meshes_component::records::mesh_from_props),
        stale_props: &["mesh_asset"],
        retired_fields: &[],
    });
}

#[cfg(test)]
mod tests {
    use engine_backend::subsystems::render::helio_renderer::render_features;

    #[test]
    fn registers_its_features() {
        let ids = render_features::plugin_features().ids();
        for id in [
            "helio.mesh.batch",
            "helio.mesh.cull",
            "helio.mesh.gbuffer",
            "helio.mesh.shadow",
        ] {
            assert!(ids.contains(&id), "{id} is missing: {ids:?}");
        }
    }

    /// Every registration of the plugin names this root, so it resolves to
    /// the plugin's id.
    #[test]
    fn every_registration_resolves_to_the_plugin() {
        let ours: Vec<_> = pulsar_plugins::contributions()
            .into_iter()
            .filter(|summary| summary.origin == pulsar_plugins::origin!())
            .collect();
        assert!(
            ours.iter()
                .any(|summary| summary.category == "component.class")
        );
        for summary in &ours {
            assert_eq!(
                pulsar_plugins::plugin_of(summary.origin).map(|plugin| plugin.id.as_str()),
                Some("pulsar.meshes"),
                "{summary:?}"
            );
        }
    }
}
