//! The meshes' transparency drawer: alpha-blended meshes over the scene
//! colour the colour chain has where the transparent phase runs (with the
//! participating medium composited, when a media feature published one),
//! each fragment seen through the medium at its own depth.
//! With [`helio_frame_api::color::ReactiveMask`] it also writes the mask the
//! anti-aliasing reads.

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::{color, media, FrameNode, Phase};

use crate::{TransparentCompositePass, TransparentPass};

/// The materials' specular anti-aliasing in the graph being built.
fn specular_aa(env: &helio_feature_api::BuildEnv<'_>) -> helio_mats::SpecularAa {
    env.setting::<helio_mats::SpecularAa>()
        .copied()
        .unwrap_or_default()
}

/// Transparent meshes ([`crate`]).
pub struct TransparentDrawers;

impl Feature for TransparentDrawers {
    fn id(&self) -> &'static str {
        "helio.mesh.transparent"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.consumes(helio_mesh_api::MESH_INDICES);
        registrar.consumes(helio_mesh_api::MESH_VERTICES);
        registrar.consumes(helio_mats::MATERIALS);
        registrar.consumes(helio_light_api::SCENE_LIGHTS);
        registrar.consumes(helio_mesh_api::SKIN_CACHE_ROWS);
        registrar.consumes(helio_mesh_api::SKIN_CACHE);
        registrar.node(
            pass_node(
                "transparent",
                "Transparency: Accumulate",
                "Passes: Post",
                "Accumulates transparent meshes with weighted blended order-independent transparency.",
                |build| {
                    let media = media::current(build.env);
                    let pass = TransparentPass::new(build.env.device, build.env.scene_format())
                        .with_specular_aa(specular_aa(build.env));
                    let pass = if build.env.setting::<color::ReactiveMask>().is_some() {
                        pass.with_reactive_mask()
                    } else {
                        pass
                    };
                    let pass = pass.with_media(media);
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .drawer(Phase::Transparent, 0),
        );
        registrar.node(
            pass_node(
                "transparent_composite",
                "Transparency: Composite",
                "Passes: Post",
                "Composites order-independent transparent accumulation over scene colour.",
                |build| {
                    let input = color::current(build.env);
                    let alias = color::alias(build.env);
                    let output = "transparent_composited";
                    build.graph.add_pass(Box::new(TransparentCompositePass::new(
                        build.env.device,
                        build.env.scene_format(),
                        input,
                        alias,
                        output,
                    )));
                    color::advance(build.env, output);
                    Ok(())
                },
            )
            .drawer(Phase::Transparent, 1),
        );
    }
}
