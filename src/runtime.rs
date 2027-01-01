//! What the meshes plugin registers for a game (and the editor): every
//! runtime contribution, grouped by the engine seam it plugs into.

use engine_backend::scene::asset_geometry::AssetGeometryRegistration;
#[cfg(feature = "gpu")]
use engine_backend::scene::asset_users::AssetHolderRegistration;
use engine_backend::scene::content::ContentRegistration;
use engine_backend::scene::game_hooks::{
    AssetChangedRegistration, AssetLinksChangedRegistration, AssetReadAheadRegistration,
    ContentReportRegistration,
};
#[cfg(feature = "gpu")]
use engine_backend::scene::level_streaming::squares::bake::SquareCutterRegistration;
use engine_backend::scene::pick::PickRegistration;
use engine_backend::scene::{ClassSpec, ComponentsBuilder};
use helio_component::asset_component::{AssetComponentRegistration, AssetReloadRegistration};
use helio_component::components::MovabilityRegistration;
use helio_component::skinning::{SkeletalPoseAccess, SkinnedMeshAccess};
use meshes_component::components::{self, SkeletalMeshComponent};
use meshes_component::{
    InstancedMeshComponent, LODComponent, SplineMeshComponent, StaticMeshComponent,
    VirtualGeometryComponent,
};
use plugin_editor_api::AssetKind;

/// Everything the plugin registers for a game (and the editor).
pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // ── Component classes ───────────────────────────────────────────────────

    p.components()
        .class::<StaticMeshComponent>(ClassSpec {
            streams: Some(meshes_component::streaming::static_mesh_reach),
            scenery: true,
            reach_assets: Some(meshes_component::streaming::static_mesh_assets),
            as_loaded: Some(meshes_component::streaming::static_mesh_as_loaded),
            ..ClassSpec::default()
        })
        .class::<SkeletalMeshComponent>(ClassSpec {
            streams: Some(meshes_component::streaming::skeletal_mesh_reach),
            reach_assets: Some(meshes_component::streaming::skeletal_mesh_assets),
            ..ClassSpec::default()
        })
        .class::<InstancedMeshComponent>(ClassSpec {
            // Sets far from every source let go of their mesh in a level that streams.
            systems: &[
                #[cfg(feature = "gpu")]
                meshes_component::instanced_mesh_host::distance::LEVEL,
            ],
            ..ClassSpec::default()
        })
        // Editor data: what it bakes is shown by the static mesh placed with it.
        .class::<SplineMeshComponent>(ClassSpec {
            requires: &["StaticMeshComponent"],
            streams: Some(|_| Some(0.0)),
            ..ClassSpec::default()
        })
        // These two tune the object's mesh and reach no further than it.
        .class::<LODComponent>(ClassSpec {
            streams: Some(|_| Some(0.0)),
            scenery: true,
            ..ClassSpec::default()
        })
        .class::<VirtualGeometryComponent>(ClassSpec {
            streams: Some(|_| Some(0.0)),
            scenery: true,
            ..ClassSpec::default()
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
    p.add(ContentRegistration {
        origin: p.origin(),
        name: "meshes",
        of: meshes_component::mesh_content,
    });

    // ── Scene ───────────────────────────────────────────────────────────────

    // The geometry of a mesh file named by a component that shows none of it:
    // a collider's, and the navmesh that walks on it.
    p.add(AssetGeometryRegistration {
        origin: p.origin(),
        extension: "mesh",
        version: meshes_component::asset_geometry::mesh_asset_version,
        read: meshes_component::asset_geometry::mesh_asset_geometry,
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
        bound: |world, instance| {
            world
                .get::<SkeletalMeshComponent>(instance)
                .map(SkeletalMeshComponent::bound)
        },
        span: |world, instance| world.get::<SkeletalMeshComponent>(instance)?.span(),
        show_shared: components::show_shared_poses,
        show_poses: components::show_own_poses,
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

    // A level's loader thread finds the meshes' files before they are attached.
    p.add(AssetReadAheadRegistration {
        origin: p.origin(),
        name: "meshes.asset_read_ahead",
        read: components::read_assets_ahead,
    });

    // A skinned mesh reads its skeleton's rest pose with its asset.
    p.add(AssetChangedRegistration {
        origin: p.origin(),
        name: "meshes.skeletal_rest_pose",
        on_changed: components::skeleton_file_changed,
    });

    // A material that cannot be loaded is listed with the meshes it is on.
    #[cfg(feature = "gpu")]
    p.add(AssetHolderRegistration {
        origin: p.origin(),
        name: "meshes.material_users",
        users_of: meshes_component::mesh_materials::meshes_drawn_with,
    });

    // A headless run reports the mesh components and how many bound geometry.
    p.add(ContentReportRegistration {
        origin: p.origin(),
        key: "meshes",
        report: meshes_component::content_report,
    });

    // ── Assets ──────────────────────────────────────────────────────────────

    // A mesh asset dropped in a level becomes a static mesh component.
    p.add(AssetComponentRegistration {
        origin: p.origin(),
        asset_kind: AssetKind::Mesh,
        class_name: "StaticMeshComponent",
        value_for: |path| Box::new(StaticMeshComponent::for_mesh_asset(path)),
    });

    // What stands for a far place, without what play destroyed there.
    #[cfg(feature = "gpu")]
    p.add(SquareCutterRegistration {
        origin: p.origin(),
        name: "meshes",
        without: |mesh, owners, gone| {
            let left = meshes_component::square_bake::shown_without(mesh, owners, gone)?;
            Ok(left.map(|it| Box::new(it) as _))
        },
    });

    // A changed mesh file reloads its mesh asset.
    p.add(AssetReloadRegistration {
        origin: p.origin(),
        name: "meshes",
        kind: AssetKind::Mesh,
        sources_for_file: |path| vec![meshes_component::mesh_source_for_file(path)],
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

    #[cfg(feature = "gpu")]
    crate::rendering::build(p);
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "gpu")]
    #[test]
    fn registers_its_features() {
        use engine_backend::subsystems::render::helio_renderer::render_features;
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

    /// Nebula finds the meshes' bake, as this plugin's.
    #[cfg(feature = "gpu")]
    #[test]
    fn registers_its_builder() {
        let installed = pulsar_nebula::installed();
        let builder = installed
            .builders
            .iter()
            .find(|b| b.builder.id == "bake.visibility");
        assert_eq!(builder.map(|b| b.plugin.as_str()), Some("pulsar.meshes"));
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
