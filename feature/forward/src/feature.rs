//! The meshes' forward drawer: lit opaque meshes straight into the scene
//! colour, in graphs whose lighting model shades in the forward phase; it
//! builds nothing in others. There it draws every opaque mesh, in place of the
//! G-buffer drawer, except in a frame where something changes surfaces in the
//! G-buffer (`helio_frame_api::surface_route`).

use helio_feature_api::{pass_kind, pass_node, Feature, FeatureRegistrar};
use helio_frame_api::lighting::{lighting_model, model};
use helio_frame_api::{FrameNode, Phase, Slot};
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

/// Whether the graph being built lights surfaces in the forward phase: a graph
/// that says nothing of its lighting has no other light for them.
fn lights_as_it_draws(env: &helio_feature_api::BuildEnv<'_>) -> bool {
    lighting_model(env).is_none_or(|id| id == model::FORWARD)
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
                "Lit opaque meshes in one forward pass.",
                |build| {
                    if !lights_as_it_draws(build.env) {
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
            .stands_in_for(&pass_kind("gbuffer"))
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
                "The forward-lit meshes again at a fraction of the resolution, noting which mip of each material texture the visible surfaces read (texture streaming's demand). Draws no pixels.",
                |build| {
                    if !lights_as_it_draws(build.env) {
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
            .stands_in_for(&pass_kind("gbuffer_feedback"))
            .in_slot(Slot::Feedback, 15),
        );
    }
}
