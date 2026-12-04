//! The meshes' tracer as a feature: registered once, it answers every ray
//! stream a consumer's node traces (`helio_frame_api::rays::stream::trace`),
//! and the emissive meshes' light sampler answers every light batch
//! (`crate::emitters`). It adds no node of its own; without hardware ray
//! queries neither is offered: the streams see no meshes, and emission stays
//! emission at hits.

use helio_feature_api::{Feature, FeatureRegistrar};
use helio_frame_api::rays::light_samples::RegisterLightSampler;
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
        registrar.light_sampler(crate::emitters::sampler());
    }
}
