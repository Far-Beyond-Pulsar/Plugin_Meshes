//! The meshes' forward drawer: lit opaque meshes straight into the scene
//! colour. It opens the forward phase of graphs without a G-buffer phase,
//! where it draws every opaque mesh; it builds nothing in graphs that have
//! one.

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::{phase_settings, FrameNode, Phase, Slot};
use helio_light_api::ForwardLighting;

use crate::{ForwardLitPass, ForwardLitPorts};

/// The materials' specular anti-aliasing in the graph being built.
fn specular_aa(env: &helio_feature_api::BuildEnv<'_>) -> helio_mats::SpecularAa {
    env.setting::<helio_mats::SpecularAa>()
        .copied()
        .unwrap_or_default()
}

/// The materials' surface templates in the graph being built (the G-buffer's).
fn with_templates(pass: ForwardLitPass, env: &helio_feature_api::BuildEnv<'_>) -> ForwardLitPass {
    match env.setting::<helio_mats::MaterialTemplates>() {
        Some(templates) => pass.with_template_registry(templates.opaque.clone()),
        None => pass,
    }
}

/// Meshes lit in one forward pass ([`crate`]).
pub struct ForwardDrawers;

impl Feature for ForwardDrawers {
    fn id(&self) -> &'static str {
        "helio.mesh.forward"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.consumes(helio_mesh_api::MESH_INDICES);
        registrar.consumes(helio_mesh_api::MESH_VERTICES);
        registrar.consumes(helio_mats::MATERIALS);
        registrar.consumes(helio_light_api::SCENE_LIGHTS);
        registrar.consumes(helio_mesh_api::SKIN_CACHE_ROWS);
        registrar.consumes(helio_mesh_api::SKIN_CACHE);
        registrar.consumes(helio_mesh_api::MESH_POOL_VERTICES);
        registrar.consumes(helio_mesh_api::MESH_CUT_AWAY);
        registrar.node(
            pass_node(
                "forward_lit",
                "Geometry: Forward Lit",
                "Passes: Geometry",
                "Lit opaque meshes in one forward pass, for pipelines without a GBuffer.",
                |build| {
                    if phase_settings(build.env).runs(Phase::GBuffer) {
                        return Ok(());
                    }
                    let light = ForwardLighting::of(
                        build.env,
                        ForwardLitPass::fragment_room(build.env.device),
                    );
                    let pass =
                        ForwardLitPass::new(build.env.device, build.env.scene_format(), light)
                            .with_specular_aa(specular_aa(build.env));
                    let mut pass = with_templates(pass, build.env);
                    pass.view = helio_frame_api::view::view_of(build.env);
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<ForwardLitPorts<false>>()
            .with_marker_after()
            .opens(Phase::Forward, 0),
        );
        // The texture feedback of the pass above (`helio_mats::feedback`): the
        // same draws again after the phase, at a reduced resolution, into no
        // target, noting the textures their materials read where the surface
        // is the frame's visible one. The shading pass records nothing, so it
        // keeps early depth rejection. A member exactly where the forward
        // pass is.
        registrar.node(
            pass_node(
                "forward_lit_feedback",
                "Feedback: Forward Lit Textures",
                "Passes: Feedback",
                "The forward-lit meshes again at a fraction of the resolution, noting which mip of each material texture the visible surfaces read (texture streaming's demand). Draws no pixels. For pipelines without a GBuffer.",
                |build| {
                    if phase_settings(build.env).runs(Phase::GBuffer) {
                        return Ok(());
                    }
                    let layout = build
                        .env
                        .setting::<helio_mats::FeedbackLayout>()
                        .copied()
                        .unwrap_or_default();
                    if !layout.enabled {
                        return Ok(());
                    }
                    let pass = ForwardLitPass::feedback(build.env.device, build.env.scene_format())
                        .with_feedback_layout(layout)
                        .with_specular_aa(specular_aa(build.env));
                    let mut pass = with_templates(pass, build.env);
                    pass.view = helio_frame_api::view::view_of(build.env);
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<ForwardLitPorts<true>>()
            .in_slot(Slot::Feedback, 15),
        );
    }
}
