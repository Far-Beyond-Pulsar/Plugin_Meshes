//! The meshes' culling as a feature, around the spine's depth pyramid in the
//! frame's visibility slot: the dispatch arguments before it, the frustum
//! and occlusion test against it after.

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::{FrameNode, Phase, Slot};
use helio_pass_hiz::HiZBuildPass;
use helio_pass_indirect_dispatch::{IndirectDispatchPass, IndirectDispatchPorts};

use crate::recover::RecoverNodePorts;
use crate::{
    OcclusionCullPass, OcclusionPorts, OcclusionRecoverPass, PortalOccurrencePass,
    PortalOccurrencePorts, RECOVER_HIZ,
};

/// The meshes' culling nodes ([`crate`]).
pub struct MeshCulling;

impl Feature for MeshCulling {
    fn id(&self) -> &'static str {
        "helio.mesh.cull"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        // What shader hot reload may swap without rebuilding the graph.
        registrar.swappable::<IndirectDispatchPass>();
        registrar.swappable::<PortalOccurrencePass>();
        registrar.swap_group(&[
            helio_core::graph::type_name_of::<HiZBuildPass>(),
            helio_core::graph::type_name_of::<OcclusionCullPass>(),
        ]);
        const CATEGORY: &str = "Passes: Scene Prep";

        registrar.node(
            pass_node(
                "indirect_dispatch",
                "Culling: Prepare Dispatch",
                CATEGORY,
                "Prepares the indirect dispatch arguments the culling passes use.",
                |build| {
                    let impostors = build
                        .env
                        .setting::<helio_mesh_api::ImpostorSwitch>()
                        .copied()
                        .unwrap_or_default();
                    let pass = IndirectDispatchPass::new(build.env.device, build.env.stats)
                        .with_impostor_switch(impostors);
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<IndirectDispatchPorts>()
            .in_slot(Slot::Visibility, -10),
        );

        registrar.node(
            pass_node(
                "occlusion_cull",
                "Culling: Frustum + Occlusion",
                CATEGORY,
                "Frustum and Hi-Z occlusion culling of the object batch.",
                |build| {
                    let (iw, ih) = build.env.internal_size();
                    let recovery = build.env.shared(helio_mesh_api::Recovery::default).clone();
                    let pass = OcclusionCullPass::new(build.env.device, iw, ih, build.env.stats)
                        .with_recovery(recovery);
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<OcclusionPorts>()
            .in_slot(Slot::Visibility, 10),
        );

        registrar.node(
            pass_node(
                "occlusion_recover",
                "Culling: Recover Meshes",
                CATEGORY,
                "Tests the meshes that last frame's depth hid again, against this frame's depth so far, and lists those it does not hide for Geometry: GBuffer Recovered. With both, meshes are culled by what hides them in a moving view too.",
                |build| {
                    let (width, height) = build.env.internal_size();
                    build.graph.add_pass(Box::new(HiZBuildPass::mid_frame(
                        build.env.device,
                        build.env.queue,
                        width,
                        height,
                        "RecoverHiZ",
                        RECOVER_HIZ,
                    )));
                    build.graph.add_pass(Box::new(OcclusionRecoverPass::new(
                        build.env.device,
                        build.env.stats,
                    )));
                    build
                        .env
                        .shared(helio_mesh_api::Recovery::default)
                        .tests_again();
                    Ok(())
                },
            )
            .with_ports::<RecoverNodePorts>()
            .drawer(Phase::GBuffer, helio_mesh_api::RECOVER_ORDER),
        );

        registrar.node(
            pass_node(
                "portal_occurrence_cull",
                "Culling: Through Portals",
                CATEGORY,
                "Which instances each live portal chain shows (helio_portal_api), packed per draw group for the G-buffer's occurrence draw. A member only while the frame has portal chains.",
                |build| {
                    build
                        .graph
                        .add_pass(Box::new(PortalOccurrencePass::new(build.env.device)));
                    Ok(())
                },
            )
            .with_ports::<PortalOccurrencePorts>()
            .in_slot(Slot::Visibility, 20),
        );
    }
}
