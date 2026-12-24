//! The meshes' transparency drawer: alpha-blended meshes over the scene
//! colour the colour chain has where the transparent phase runs (with the
//! participating medium composited, when a media feature published one),
//! each fragment seen through the medium at its own depth.
//! With [`helio_frame_api::color::ReactiveMask`] it also writes the mask the
//! anti-aliasing reads.

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::{color, media, FrameNode, Phase, Slot};
use helio_light_api::ShadowSettings;

use crate::{TransparencySettings, TransparentCompositePass, TransparentPass};

/// The materials' specular anti-aliasing in the graph being built.
fn specular_aa(env: &helio_feature_api::BuildEnv<'_>) -> helio_mats::SpecularAa {
    env.setting::<helio_mats::SpecularAa>()
        .copied()
        .unwrap_or_default()
}

/// The project's transparency settings in the graph being built.
fn transparency(env: &helio_feature_api::BuildEnv<'_>) -> TransparencySettings {
    env.setting::<TransparencySettings>()
        .copied()
        .unwrap_or_default()
}

/// The materials' surface templates in the graph being built (the G-buffer's).
fn with_templates(pass: TransparentPass, env: &helio_feature_api::BuildEnv<'_>) -> TransparentPass {
    match env.setting::<helio_mats::MaterialTemplates>() {
        Some(templates) => pass.with_template_registry(templates.opaque.clone()),
        None => pass,
    }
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
        registrar.consumes(helio_mesh_api::MESH_POOL_VERTICES);
        registrar.node(
            pass_node(
                "transparent",
                "Transparency: Accumulate",
                "Passes: Post",
                "Accumulates transparent meshes with weighted blended order-independent transparency: their radiance, the coloured share of the scene behind they let through, and where glass refracts it.",
                |build| {
                    let medium = media::current(build.env);
                    let front = media::front(build.env);
                    let pass = TransparentPass::new(build.env.device, build.env.scene_format())
                        .with_specular_aa(specular_aa(build.env))
                        .with_settings(transparency(build.env))
                        .with_light_grid(build.env.device);
                    let pass = with_templates(pass, build.env);
                    let pass = if build.env.setting::<color::ReactiveMask>().is_some() {
                        pass.with_reactive_mask()
                    } else {
                        pass
                    };
                    let shadows = build
                        .env
                        .setting::<ShadowSettings>()
                        .copied()
                        .unwrap_or_default();
                    let pass = pass
                        .with_media(build.env.device, medium, front)
                        .with_lamps(helio_light_api::ForwardLamps::of(build.env));
                    let pass = if helio_light_api::shadows_traced(build.env) {
                        pass.with_traced_shadows(build.env.device, build.env.queue)
                    } else {
                        pass.with_shadow_quality(build.env.device, shadows.quality)
                    };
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
                "Composites the transparent layers over the scene colour: the scene behind refracted, blurred behind rough glass (blur levels made only while the scene has glass) and tinted, plus the layers' radiance.",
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
                    )
                    .with_settings(transparency(build.env))));
                    color::advance(build.env, output);
                    Ok(())
                },
            )
            .drawer(Phase::Transparent, 1),
        );
        // The texture feedback of the accumulation (`helio_mats::feedback`): the
        // same transparent draws at a fraction of the resolution, into no target,
        // noting the textures their materials read where they are in front of
        // the opaque depth. The accumulation records nothing: it binds no demand
        // buffer, so its fragment stage stays within WebGPU's default limits.
        registrar.node(
            pass_node(
                "transparent_feedback",
                "Feedback: Transparent Textures",
                "Passes: Feedback",
                "The transparent meshes again at a fraction of the resolution, noting which mip of each material texture they read where they are visible (texture streaming's demand). Draws no pixels.",
                |build| {
                    let layout = build
                        .env
                        .setting::<helio_mats::FeedbackLayout>()
                        .copied()
                        .unwrap_or_default();
                    if !layout.enabled {
                        return Ok(());
                    }
                    let pass = TransparentPass::feedback(build.env.device)
                        .with_feedback_layout(layout)
                        .with_specular_aa(specular_aa(build.env));
                    let pass = with_templates(pass, build.env);
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .in_slot(Slot::Feedback, 20),
        );
    }
}
