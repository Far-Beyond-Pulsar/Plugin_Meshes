//! The meshes' tracer as a feature: registered once, it answers every ray
//! stream a consumer's node traces (`helio_frame_api::rays::stream::trace`),
//! and the emissive meshes' light sampler answers every light batch
//! (`crate::emitters`). Without hardware ray queries neither is offered:
//! the streams see no meshes, and emission stays emission at hits.
//!
//! Its nodes: `mesh_ground` answers foliage placement's ground queries
//! against the meshes marked `foliage_ground` ([`crate::ground`]), before
//! the G-buffer, after placement; `canopy_sky_occlusion` writes the canopy
//! cover grid's sky occlusion and the light its crowns return as the frame's
//! far occlusion ([`crate::canopy_sky`]).

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::rays::light_samples::RegisterLightSampler;
use helio_frame_api::rays::stream::RegisterRayTracer;
use helio_frame_api::{FrameNode, Phase, Slot};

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
        registrar.light_sampler(crate::emitters::sampler());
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
                        .offer(pass.link());
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<crate::ground::MeshGroundPorts>()
            .before_phase(Phase::GBuffer, 1),
        );
        registrar.node(
            pass_node(
                "canopy_sky_occlusion",
                "Meshes: Canopy Sky Occlusion",
                "Passes: Lighting",
                "Darkens the sky's light on what lies under a forest by the share of the sky its crowns \
                 hide (a gap model over the canopy cover grid) and adds the sunlight and skylight the \
                 crowns pass on, as the frame's far occlusion. Builds nothing where an indirect diffuse \
                 (GI) traces the canopy itself.",
                crate::canopy_sky::build,
            )
            .with_ports::<crate::canopy_sky::CanopySkyPorts>()
            .in_slot(Slot::LightingInputs, -20),
        );
    }
}
