//! The meshes' tracer as a feature: registered once, it answers every ray
//! stream a consumer's node traces (`helio_frame_api::rays::stream::trace`).
//! It adds no node of its own; without hardware ray queries it is not
//! offered, and the streams see no meshes.
//!
//! Its one node, `mesh_ground`, answers foliage placement's ground queries
//! against the meshes marked `foliage_ground` ([`crate::ground`]), before
//! the G-buffer, after placement.

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::{FrameNode, Phase};
use helio_frame_api::rays::stream::RegisterRayTracer;

/// The meshes' tracer of ray streams ([`crate`]).
pub struct MeshRays;

impl Feature for MeshRays {
    fn id(&self) -> &'static str {
        "helio.mesh.rays"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.consumes(helio_mesh_api::MESH_VERTICES);
        registrar.consumes(helio_mesh_api::MESH_INDICES);
        registrar.consumes(helio_mats::MATERIALS);
        registrar.ray_tracer(crate::tracer());
        registrar.node(
            pass_node(
                "mesh_ground",
                "Meshes: Foliage Ground",
                "Passes: Geometry",
                "Answers foliage placement's ground queries against the meshes marked                  Foliage Ground (a ray down through each blade's spot), so foliage grows on                  a terrain mesh. Offers the ground only on a device with ray queries;                  placement keeps its own ground while no mesh is marked.",
                |build| {
                    let Some(pass) = crate::MeshGroundPass::new(build.env.device) else {
                        return Ok(());
                    };
                    let pass = pass.with_stats(build.env.stats);
                    build
                        .env
                        .shared(helio_foliage_api::OfferedGrounds::default)
                        .0
                        .push(pass.link());
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .before_phase(Phase::GBuffer, 1),
        );
    }
}
