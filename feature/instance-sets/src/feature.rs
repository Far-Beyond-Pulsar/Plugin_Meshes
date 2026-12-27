//! Registers the sets' passes: the cull before the G-buffer (with the classic
//! drawer's source) and the shadow drawer. The virtual-geometry feature builds
//! their run ([`helio_mesh_api::MeshSetRun`]).

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::{FrameNode, Phase};
use helio_light_api::{ShadowAtlasControl, ShadowDirtyBuffers};
use helio_mesh_api::{ClassicSources, MeshSetLink, MeshSetRun};

/// The mesh instance sets ([`crate`]).
pub struct InstanceSetsFeature;

/// Before the other drawers' nodes that read what this publishes.
const CULL_ORDER: i32 = 30;

/// After the meshes' own casters.
const SHADOW_ORDER: i32 = 10;

impl Feature for InstanceSetsFeature {
    fn id(&self) -> &'static str {
        "helio.mesh.instance_sets"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.consumes(helio_mesh_api::MESH_SET_CELLS);
        registrar.consumes(helio_mesh_api::MESH_SETS);
        registrar.consumes(helio_mesh_api::MESH_SET_RECORDS);
        registrar.consumes(helio_mesh_api::MESH_SET_DRAWS);
        registrar.consumes(helio_mesh_api::MESH_SET_PROXIES);
        registrar.consumes(helio_mesh_api::OWNED_GEOMETRY_SECTIONS);
        registrar.consumes(helio_mesh_api::MESH_VERTICES);
        registrar.consumes(helio_mesh_api::MESH_INDICES);
        registrar.consumes(helio_mats::MATERIALS);

        registrar.node(
            pass_node(
                "mesh_instance_sets",
                "Instance Sets",
                "Passes: Scene Prep",
                "Lists the instances of the scene's mesh instance sets the view sees.",
                |build| {
                    // Another view's draws of the sets would need its own lists: the main view's only.
                    let link = build.env.setting::<MeshSetLink>().cloned();
                    let Some(link) =
                        link.filter(|_| helio_frame_api::view::view_of(build.env).is_primary())
                    else {
                        return Ok(());
                    };
                    let run = build.env.shared(MeshSetRun::default).clone();
                    let (early, late, source) =
                        crate::cull::passes(build.env.device, link, run.clone());
                    run.offer_late(Box::new(late));
                    build
                        .env
                        .shared(ClassicSources::default)
                        .offer("mesh instance sets", source);
                    build.graph.add_pass(Box::new(early));
                    Ok(())
                },
            )
            .with_ports::<crate::cull::MeshSetCullPorts>()
            .before_phase(Phase::GBuffer, CULL_ORDER),
        );

        registrar.node(
            pass_node(
                "mesh_instance_set_shadow",
                "Shadows: Draw Instance Sets",
                "Passes: Scene Prep",
                "Draws the scene's mesh instance sets into the lights' shadow atlas.",
                |build| {
                    let Some(link) = build.env.setting::<MeshSetLink>().cloned() else {
                        return Ok(());
                    };
                    let Some(dirty) = build.env.shared_existing::<ShadowDirtyBuffers>().cloned()
                    else {
                        return Ok(());
                    };
                    let control = build.env.shared(ShadowAtlasControl::default).clone();
                    let pass = crate::shadow::MeshSetShadowPass::new(
                        build.env.device,
                        link,
                        dirty,
                        control,
                    );
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<crate::shadow::MeshSetShadowPorts>()
            .once_per_frame()
            .drawer(Phase::ShadowCasters, SHADOW_ORDER),
        );
    }
}
