//! The meshes' G-buffer drawers: the opener (it opens the frame's G-buffer
//! phase, clearing the layout, `helio_frame_api::gbuffer`, and draws the
//! culled opaque batches into it) and the same program drawing the meshes'
//! occurrences through the frame's portal chains (`helio_portal_api`).

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::{FrameNode, Phase, Slot};

use crate::feedback_draws::{
    ClassicFeedbackDrawsPass, ClassicFeedbackDrawsPorts, FeedbackDrawsPass, FeedbackDrawsPorts,
};
use crate::selection::{SelectionMaskPorts, SelectionSelectPorts};
use crate::{GBufferDrawPorts, GBufferPass, BATCH, CLASSIC, OCCURRENCES, RECOVERED};

/// The materials' specular anti-aliasing in the graph being built.
fn specular_aa(env: &helio_feature_api::BuildEnv<'_>) -> helio_mats::SpecularAa {
    env.setting::<helio_mats::SpecularAa>()
        .copied()
        .unwrap_or_default()
}

/// The texture feedback passes' layout in the graph being built: whether they
/// exist and at what resolution (`helio_mats::FeedbackLayout`).
fn feedback_layout(env: &helio_feature_api::BuildEnv<'_>) -> helio_mats::FeedbackLayout {
    env.setting::<helio_mats::FeedbackLayout>()
        .copied()
        .unwrap_or_default()
}

/// The graph's impostor switch (none without an impostor drawer).
fn impostor_switch(env: &helio_feature_api::BuildEnv<'_>) -> helio_mesh_api::ImpostorSwitch {
    env.setting::<helio_mesh_api::ImpostorSwitch>()
        .copied()
        .unwrap_or_default()
}

/// What draws the batch, as the graph being built is set.
fn batch_pass(env: &helio_feature_api::BuildEnv<'_>) -> GBufferPass {
    // Baked lighting asked for each object's lightmap UV as the G-buffer's surface payload.
    let lightmap = helio_frame_api::gbuffer::payload(env) == Some(helio_bake_api::LIGHTMAP_UV);
    let pass = GBufferPass::new(env.device)
        .with_specular_aa(specular_aa(env))
        .with_lightmap_payload(lightmap)
        .with_impostor_switch(impostor_switch(env))
        .with_view(helio_frame_api::view::view_of(env));
    match env.setting::<helio_mats::MaterialTemplates>() {
        Some(templates) => pass.with_template_registry(templates.opaque.clone()),
        None => pass,
    }
}

/// Where the offered instances draw among the G-buffer phase's drawers: after the batch (order
/// 0), before the impostors (`IMPOSTOR_DRAWER_ORDER`).
pub const CLASSIC_SOURCES_ORDER: i32 = 5;

/// Meshes in the G-buffer ([`crate`]).
pub struct GBufferDrawers;

impl Feature for GBufferDrawers {
    fn id(&self) -> &'static str {
        "helio.mesh.gbuffer"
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
                "gbuffer",
                "Geometry: GBuffer",
                "Passes: Geometry",
                "Opaque meshes into the GBuffer and the scene depth; opens the G-buffer phase.",
                |build| {
                    let pass = batch_pass(build.env);
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<GBufferDrawPorts<BATCH, false>>()
            .opens(Phase::GBuffer, 0),
        );
        registrar.node(
            pass_node(
                "gbuffer_recovered",
                "Geometry: GBuffer Recovered",
                "Passes: Geometry",
                "The meshes that Culling: Recover Meshes finds, drawn after what was thought to hide them.",
                |build| {
                    let pass = batch_pass(build.env).recovered();
                    build.graph.add_pass(Box::new(pass));
                    build
                        .env
                        .shared(helio_mesh_api::Recovery::default)
                        .draws();
                    Ok(())
                },
            )
            .with_ports::<GBufferDrawPorts<RECOVERED, false>>()
            .drawer(Phase::GBuffer, helio_mesh_api::RECOVERED_DRAWER_ORDER),
        );
        registrar.node(
            pass_node(
                "gbuffer_portal_occurrences",
                "Geometry: GBuffer Through Portals",
                "Passes: Geometry",
                "The meshes again through the frame's portal chains (helio_portal_api): each occurrence mapped by its chain, clipped to what the chain shows, with the G-buffer program's own occurrence entry points. A member only while the frame has portal chains.",
                |build| {
                    let mut pass = GBufferPass::new(build.env.device)
                        .with_specular_aa(specular_aa(build.env))
                        .with_view(helio_frame_api::view::view_of(build.env))
                        .portal_occurrences(build.env.device);
                    if let Some(templates) = build.env.setting::<helio_mats::MaterialTemplates>() {
                        pass = pass.with_template_registry(templates.opaque.clone());
                    }
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<GBufferDrawPorts<OCCURRENCES, false>>()
            .drawer(Phase::GBuffer, helio_portal_api::OCCURRENCE_ORDER),
        );
        registrar.node(
            pass_node(
                "gbuffer_classic_sources",
                "Geometry: GBuffer Offered Instances",
                "Passes: Geometry",
                "Instances other plugins offer (helio_mesh_api::ClassicSources: stored foliage near plants, no entity each) drawn after the batch with the same program and material pipelines, into the open G-buffer. A member only while an offered source is live.",
                |build| {
                    let sources = build.env.shared(helio_mesh_api::ClassicSources::default).clone();
                    let fades = build.env.setting::<helio_mesh_api::MeshSetLink>().is_some_and(|sets| sets.build_fading());
                    let mut pass = GBufferPass::new(build.env.device)
                        .with_specular_aa(specular_aa(build.env))
                        .with_view(helio_frame_api::view::view_of(build.env))
                        .with_row_dissolve(fades)
                        .classic_sources(sources);
                    if let Some(templates) = build.env.setting::<helio_mats::MaterialTemplates>() {
                        pass = pass.with_template_registry(templates.opaque.clone());
                    }
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<GBufferDrawPorts<CLASSIC, false>>()
            .drawer(Phase::GBuffer, CLASSIC_SOURCES_ORDER),
        );
        // The texture feedback of the two above (`helio_mats::feedback`): the
        // same draws again after the phase, at a reduced resolution, into no
        // target, noting the textures their materials read where the surface
        // is the frame's visible one. The shading passes record nothing, so
        // they keep early depth rejection.
        registrar.node(
            pass_node(
                "gbuffer_feedback",
                "Feedback: GBuffer Textures",
                "Passes: Feedback",
                "The G-buffer's meshes again at a fraction of the resolution, a part of their instances each frame, noting which mip of each material texture the visible surfaces read (texture streaming's demand). Draws no pixels.",
                |build| {
                    let layout = feedback_layout(build.env);
                    if !layout.enabled {
                        return Ok(());
                    }
                    let mut pass = GBufferPass::feedback(build.env.device)
                        .with_feedback_layout(layout)
                        .with_specular_aa(specular_aa(build.env))
                        .with_view(helio_frame_api::view::view_of(build.env));
                    if let Some(templates) = build.env.setting::<helio_mats::MaterialTemplates>() {
                        pass = pass.with_template_registry(templates.opaque.clone());
                    }
                    build.graph.add_pass(Box::new(FeedbackDrawsPass::new(build.env.device)));
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<FeedbackDrawsPorts>()
            .with_ports::<GBufferDrawPorts<BATCH, true>>()
            .in_slot(Slot::Feedback, 0),
        );
        registrar.node(
            pass_node(
                "gbuffer_classic_sources_feedback",
                "Feedback: GBuffer Offered Instances",
                "Passes: Feedback",
                "The offered instances again at a fraction of the resolution, a part of them each frame, noting the textures they read where they are visible. A member only while an offered source is live.",
                |build| {
                    let layout = feedback_layout(build.env);
                    if !layout.enabled {
                        return Ok(());
                    }
                    let sources = build.env.shared(helio_mesh_api::ClassicSources::default).clone();
                    let mut pass = GBufferPass::feedback(build.env.device)
                        .with_feedback_layout(layout)
                        .with_specular_aa(specular_aa(build.env))
                        .with_view(helio_frame_api::view::view_of(build.env))
                        .classic_sources(sources.clone());
                    if let Some(templates) = build.env.setting::<helio_mats::MaterialTemplates>() {
                        pass = pass.with_template_registry(templates.opaque.clone());
                    }
                    build.graph.add_pass(Box::new(ClassicFeedbackDrawsPass::new(
                        build.env.device,
                        sources,
                    )));
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<ClassicFeedbackDrawsPorts>()
            .with_ports::<GBufferDrawPorts<CLASSIC, true>>()
            .in_slot(Slot::Feedback, 5),
        );
        registrar.node(
            pass_node(
                "gbuffer_portal_occurrences_feedback",
                "Feedback: GBuffer Textures Through Portals",
                "Passes: Feedback",
                "The meshes' occurrences through the frame's portal chains, again at a fraction of the resolution, noting the textures they read where they are visible. A member only while the frame has portal chains.",
                |build| {
                    let layout = feedback_layout(build.env);
                    if !layout.enabled {
                        return Ok(());
                    }
                    let mut pass = GBufferPass::feedback(build.env.device)
                        .with_feedback_layout(layout)
                        .with_specular_aa(specular_aa(build.env))
                        .with_view(helio_frame_api::view::view_of(build.env))
                        .portal_occurrences(build.env.device);
                    if let Some(templates) = build.env.setting::<helio_mats::MaterialTemplates>() {
                        pass = pass.with_template_registry(templates.opaque.clone());
                    }
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<GBufferDrawPorts<OCCURRENCES, true>>()
            .in_slot(Slot::Feedback, 10),
        );
    }
}

/// The selected meshes in the editor's selection mask
/// ([`crate::selection`]): which culled draws are selected, then their
/// depth.
pub struct SelectionDrawers;

impl Feature for SelectionDrawers {
    fn id(&self) -> &'static str {
        "helio.mesh.selection"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.consumes(helio_mesh_api::STATIC_OBJECT_OWNERS);
        registrar.consumes(helio_frame_api::selection::OBJECT_SELECTED);
        registrar.consumes(helio_frame_api::selection::OBJECT_REMOTE_SELECTED);
        registrar.consumes(helio_mesh_api::MESH_INDICES);
        registrar.consumes(helio_mesh_api::MESH_VERTICES);
        registrar.consumes(helio_mesh_api::SKIN_CACHE_ROWS);
        registrar.consumes(helio_mesh_api::SKIN_CACHE);
        registrar.consumes(helio_mesh_api::MESH_POOL_VERTICES);
        {
            use helio_core::graph::type_name_of as name;
            registrar.swap_group(&[
                name::<crate::selection::SelectionSelectPass>(),
                name::<crate::selection::SelectionMaskPass>(),
            ]);
        }
        registrar.node(
            pass_node(
                "mesh_selection_select",
                "Selection: Selected Meshes",
                "Passes: Output",
                "Picks this frame's visible draws of selected objects for the selection mask. Editor only.",
                |build| {
                    build.graph.add_pass(Box::new(crate::selection::SelectionSelectPass::new(
                        build.env.device,
                    )));
                    Ok(())
                },
            )
            .with_ports::<SelectionSelectPorts>()
            .before_phase(Phase::SelectionMask, 0),
        );
        registrar.node(
            pass_node(
                "mesh_selection_mask",
                "Selection: Mesh Mask",
                "Passes: Output",
                "Draws the selected meshes' depth into the selection mask, for the outline. Editor only.",
                |build| {
                    build.graph.add_pass(Box::new(crate::selection::SelectionMaskPass::new(
                        build.env.device,
                    )));
                    Ok(())
                },
            )
            .with_ports::<SelectionMaskPorts>()
            .drawer(Phase::SelectionMask, 0),
        );
    }
}
