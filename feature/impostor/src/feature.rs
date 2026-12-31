//! Mesh impostors as a feature: the cull beside the meshes' culling, the
//! drawer of the G-buffer phase, and the material evaluation of atlas bakes. A graph has them when the host set up an
//! [`ImpostorRuntime`] and impostors are on.

use helio_feature_api::{pass_kind, pass_node, Feature, FeatureRegistrar};
use helio_frame_api::lighting::{lighting_model, model};
use helio_frame_api::surface_change::SurfaceChanges;
use helio_frame_api::{FrameNode, Phase, Slot};
use helio_light_api::ForwardLighting;

use crate::forward::{ImpostorForwardPass, ImpostorForwardPorts};

use crate::pass::{
    ImpostorCullPass, ImpostorCullPorts, ImpostorGBufferPass, ImpostorGBufferPorts, SharedDraws,
};
use crate::settings::{
    ImpostorDrawDistance, ImpostorFarHexagon, ImpostorFarQuads, ImpostorNearHull,
    ImpostorTracedCoverageOnce,
};
use crate::shadow::ImpostorShadowCaster;
use crate::traced::{
    CoarseSunPass, CoarseSunPorts, SharedTraced, TraceDebugPass, TraceDebugPorts, TraceGridPass,
    TraceGridPorts, TracePass, TracePorts,
};
use crate::views::{ImpostorDebugPass, ImpostorDebugPorts};
use crate::{ImpostorCompute, ImpostorMarch, ImpostorRuntime, ImpostorSettings};
use helio_frame_api::history;

/// The graph's impostor switch (never without one).
fn switch_of(env: &helio_feature_api::BuildEnv<'_>) -> helio_mesh_api::ImpostorSwitch {
    env.setting::<helio_mesh_api::ImpostorSwitch>()
        .copied()
        .unwrap_or_default()
}

/// The graph's march constants (the built-in march without them).
fn march_of(env: &helio_feature_api::BuildEnv<'_>) -> ImpostorMarch {
    env.setting::<ImpostorMarch>().copied().unwrap_or_default()
}

/// The graph's compute march setting (the raster path without one).
fn compute_of(env: &helio_feature_api::BuildEnv<'_>) -> ImpostorCompute {
    env.setting::<ImpostorCompute>()
        .copied()
        .unwrap_or_default()
}

/// Whether the graph's far proxies are hexagons.
fn far_hexagon_of(env: &helio_feature_api::BuildEnv<'_>) -> bool {
    env.setting::<ImpostorFarHexagon>().is_some_and(|h| h.0)
}

/// Whether the graph's near proxies are the atlases' near hulls.
fn near_hull_of(env: &helio_feature_api::BuildEnv<'_>) -> bool {
    env.setting::<ImpostorNearHull>().is_some_and(|h| h.0)
}

/// Whether the graph's traced rays take a crown's coverage once.
fn coverage_once_of(env: &helio_feature_api::BuildEnv<'_>) -> bool {
    env.setting::<ImpostorTracedCoverageOnce>()
        .is_some_and(|o| o.0)
}

/// The graph's impostor draw distance (none without one).
fn draw_distance_of(env: &helio_feature_api::BuildEnv<'_>) -> f32 {
    env.setting::<ImpostorDrawDistance>().map_or(0.0, |d| d.0)
}

/// Mesh impostors ([`crate`]).
pub struct ImpostorFeature;

/// The draws a graph's two passes share.
#[derive(Default)]
struct Shared(SharedDraws);

impl Feature for ImpostorFeature {
    fn id(&self) -> &'static str {
        "helio.mesh.impostor"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.consumes(helio_mesh_api::CLASSIC_SUPPRESSED);
        // The traced shadows' sun: the lights' primary directional light.
        registrar.consumes(helio_light_api::DIRECTIONAL_LIGHTS_ROW);
        register_traced(registrar);
        registrar.node(
            pass_node(
                "impostor_cull",
                "Culling: Mesh Impostors",
                "Passes: Scene Prep",
                "Which meshes this view draws from their impostor atlas, as one indirect draw an atlas.",
                |build| {
                    let Some(runtime) = build.env.setting::<ImpostorRuntime>().cloned() else {
                        return Ok(());
                    };
                    let switch = switch_of(build.env);
                    let shared = build.env.shared(Shared::default).0.clone();
                    // The same atlases cast: offered to the mesh shadow drawer.
                    let proxies = build
                        .env
                        .shared(helio_mesh_api::ShadowProxies::default)
                        .clone();
                    let traced = build.env.shared(TracedShared::default).0.clone();
                    proxies.offer(ImpostorShadowCaster::new(
                        build.env.device,
                        runtime.clone(),
                        shared.clone(),
                        switch,
                        march_of(build.env),
                        traced,
                        build
                            .env
                            .setting::<crate::settings::ImpostorShadowEarlyDepth>()
                            .is_some_and(|early| early.0),
                    ));
                    // The offers' instances count towards what is sampled too.
                    let offered = build
                        .env
                        .shared(helio_mesh_api::ImpostorSources::default)
                        .clone();
                    let late = build
                        .env
                        .shared(helio_mesh_api::ImpostorLateSources::default)
                        .clone();
                    build.graph.add_pass(Box::new(
                        ImpostorCullPass::new(
                            build.env.device,
                            runtime,
                            shared,
                            switch,
                            draw_distance_of(build.env),
                            build.env.stats,
                        )
                        .with_near_hull(build.env.device, near_hull_of(build.env))
                        .with_sources(offered)
                        .with_sources((*late).clone()),
                    ));
                    Ok(())
                },
            )
            .with_ports::<ImpostorCullPorts>()
            .in_slot(Slot::Visibility, 25),
        );
        registrar.node(
            pass_node(
                "impostor_gbuffer",
                "Geometry: Mesh Impostors",
                "Passes: Geometry",
                "Marches the impostor atlases into the GBuffer and the scene depth.",
                |build| {
                    let Some(runtime) = build.env.setting::<ImpostorRuntime>().cloned() else {
                        return Ok(());
                    };
                    let view = helio_frame_api::view::view_of(build.env);
                    let switch = switch_of(build.env);
                    // Instances other plugins offer (stored foliage), drawn after the batch's.
                    let sources = build
                        .env
                        .shared(helio_mesh_api::ImpostorSources::default)
                        .clone();
                    sources.set_far_quad_distance(
                        build.env.setting::<ImpostorFarQuads>().map_or(0.0, |d| d.0),
                    );
                    sources.set_far_hexagon(far_hexagon_of(build.env));
                    build.graph.add_pass(Box::new(
                        ImpostorGBufferPass::new(
                            build.env.device,
                            runtime,
                            view,
                            switch,
                            march_of(build.env),
                            build.env.stats,
                            near_hull_of(build.env),
                        )
                        .with_compute(build.env.device, compute_of(build.env))
                        .with_sources(sources),
                    ));
                    Ok(())
                },
            )
            .with_ports::<ImpostorGBufferPorts>()
            .drawer(Phase::GBuffer, helio_mesh_api::IMPOSTOR_DRAWER_ORDER),
        );
        registrar.node(
            pass_node(
                "impostor_gbuffer_late",
                "Geometry: Mesh Impostors, Second Batch",
                "Passes: Geometry",
                "Marches the instances listed after the frame's first depth was there to cull them against.",
                |build| {
                    let Some(runtime) = build.env.setting::<ImpostorRuntime>().cloned() else {
                        return Ok(());
                    };
                    let view = helio_frame_api::view::view_of(build.env);
                    let switch = switch_of(build.env);
                    let late = build
                        .env
                        .shared(helio_mesh_api::ImpostorLateSources::default)
                        .clone();
                    late.set_far_quad_distance(build.env.setting::<ImpostorFarQuads>().map_or(0.0, |d| d.0));
                    late.set_far_hexagon(far_hexagon_of(build.env));
                    build.graph.add_pass(Box::new(
                        ImpostorGBufferPass::new(
                            build.env.device,
                            runtime,
                            view,
                            switch,
                            march_of(build.env),
                            build.env.stats,
                            near_hull_of(build.env),
                        )
                        .with_compute(build.env.device, compute_of(build.env))
                        .with_sources((*late).clone())
                        .late(),
                    ));
                    Ok(())
                },
            )
            .with_ports::<ImpostorGBufferPorts>()
            .drawer(Phase::GBuffer, helio_mesh_api::IMPOSTOR_LATE_DRAWER_ORDER),
        );
        // The second batch has no forward version: its lists are culled against
        // the depth of the G-buffer phase, which a forward frame does not have.
        registrar.node(
            pass_node(
                "impostor_forward",
                "Geometry: Lit Mesh Impostors",
                "Passes: Geometry",
                "Marches the impostor atlases and lights what they show, in one forward pass.",
                |build| {
                    let Some(runtime) = build.env.setting::<ImpostorRuntime>().cloned() else {
                        return Ok(());
                    };
                    // A graph that says nothing of its lighting has no other light for them.
                    if lighting_model(build.env).is_some_and(|id| id != model::FORWARD) {
                        return Ok(());
                    }
                    let changed = !SurfaceChanges::of(build.env).is_empty();
                    let room = ImpostorForwardPass::fragment_room(build.env.device, changed);
                    let light = ForwardLighting::of(build.env, room);
                    let sources = build
                        .env
                        .shared(helio_mesh_api::ImpostorSources::default)
                        .clone();
                    let pass = ImpostorForwardPass::new(
                        build.env.device,
                        runtime,
                        helio_frame_api::view::view_of(build.env),
                        switch_of(build.env),
                        march_of(build.env),
                        light,
                        changed,
                        build.env.scene_format(),
                    )
                    .with_sources(sources);
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<ImpostorForwardPorts>()
            .stands_in_for(&pass_kind("impostor_gbuffer"))
            .drawer(Phase::Forward, helio_mesh_api::IMPOSTOR_DRAWER_ORDER),
        );
        registrar.node(
            pass_node(
                "impostor_debug",
                "Debug: Mesh Impostors",
                "Passes: Debug",
                "The impostors' march and box debug views over the final image; recorded only while one is selected.",
                |build| {
                    let Some(runtime) = build.env.setting::<ImpostorRuntime>().cloned() else {
                        return Ok(());
                    };
                    let proxies = build
                        .env
                        .shared(helio_mesh_api::ShadowProxies::default)
                        .clone();
                    let switch = switch_of(build.env);
                    let view = helio_frame_api::view::view_of(build.env);
                    build.graph.add_pass(Box::new(ImpostorDebugPass::new(
                        runtime,
                        switch,
                        proxies,
                        view,
                        build.env.frame.surface_format,
                    )));
                    Ok(())
                },
            )
            .with_ports::<ImpostorDebugPorts>()
            .in_slot(Slot::Display, 21),
        );
    }
}

/// What a graph's traced shadow passes share.
#[derive(Default)]
struct TracedShared(SharedTraced);

/// Whether this graph can trace: the deferred lighting reads the visibility,
/// and the atlases are bound as an array.
fn traces(env: &helio_feature_api::BuildEnv<'_>) -> bool {
    helio_frame_api::lighting::lighting_model(env)
        == Some(helio_frame_api::lighting::model::DEFERRED)
        && env
            .device
            .features()
            .contains(helio_core::TEXTURE_BINDING_ARRAYS)
}

/// The side and reach of the coarse sun map this graph publishes; `None` when
/// it publishes none (`impostors.fog_shadows` off or nothing traced).
fn coarse_sun(env: &helio_feature_api::BuildEnv<'_>) -> Option<(u32, f32)> {
    let runtime = env.setting::<ImpostorRuntime>()?;
    if runtime.traced_shadows() && traces(env) {
        runtime.fog_shadows()
    } else {
        None
    }
}

/// The traced sun shadows' passes ([`crate::traced`]): built with the setting
/// on, in graphs of the deferred lighting, which reads the visibility they
/// write, on devices with binding arrays. With it off a graph has none of them.
fn register_traced(registrar: &mut FeatureRegistrar<'_>) {
    // Before any node builds, so that a reader of the map (ray fog) knows the
    // graph publishes one.
    registrar.prepare(std::sync::Arc::new(|env| {
        if coarse_sun(env).is_some() {
            env.shared(|| helio_light_api::CoarseSunPublished);
        }
    }));
    registrar.node(
        pass_node(
            "impostor_trace_grid",
            "Shadows: Traced Impostor Grid",
            "Passes: Scene Prep",
            "Lists the casters of the traced sun shadows in a grid across the sun.",
            |build| {
                let Some(runtime) = build.env.setting::<ImpostorRuntime>().cloned() else {
                    return Ok(());
                };
                if !runtime.traced_shadows() || !traces(build.env) {
                    return Ok(());
                }
                let traced = build.env.shared(TracedShared::default).0.clone();
                // Casters with no instance row are offered here (`TracedCasterSource`), read every frame.
                let proxies = build
                    .env
                    .shared(helio_mesh_api::ShadowProxies::default)
                    .clone();
                build.graph.add_pass(Box::new(TraceGridPass::new(
                    build.env.device,
                    traced,
                    runtime.traced_first_cascade(),
                    runtime.traced_cell_metres(),
                    proxies,
                )));
                Ok(())
            },
        )
        .with_ports::<TraceGridPorts>()
        .once_per_frame()
        .in_slot(Slot::Prepare, 50),
    );
    registrar.node(
        pass_node(
            "impostor_trace",
            "Shadows: Traced Impostors",
            "Passes: Lighting",
            "Traces a ray from every surface towards the sun against the impostor atlases.",
            |build| {
                let Some(runtime) = build.env.setting::<ImpostorRuntime>().cloned() else {
                    return Ok(());
                };
                let traced = build.env.shared(TracedShared::default).0.clone();
                // A capture's graph leaves the grid's once-a-frame pass out
                // and reads what the frame's published.
                if !helio_frame_api::view::view_of(build.env).is_primary() {
                    if runtime.traced_shadows() && runtime.traced_in_captures() && traces(build.env)
                    {
                        let once = coverage_once_of(build.env);
                        build.graph.add_pass(Box::new(
                            TracePass::for_capture(runtime, traced).coverage_once(once),
                        ));
                    }
                    return Ok(());
                }
                // The grid's own condition.
                if !runtime.traced_shadows() || !traces(build.env) {
                    return Ok(());
                }
                // Here, before the tracer: the history's passes stand where
                // their first reader asked.
                if !history::request(build, history::Need::Pixels)? {
                    return Ok(());
                }
                let once = coverage_once_of(build.env);
                build.graph.add_pass(Box::new(
                    TracePass::new(runtime, traced).coverage_once(once),
                ));
                Ok(())
            },
        )
        .with_ports::<TracePorts>()
        .in_slot(Slot::LightingInputs, -10),
    );
    registrar.node(
        pass_node(
            "impostor_coarse_sun",
            "Shadows: Coarse Sun Map for Fog",
            "Passes: Lighting",
            "The traced trees' sun shadows as a small map fog reads, built while a fog asks for it.",
            |build| {
                let Some((side, reach)) = coarse_sun(build.env) else {
                    return Ok(());
                };
                let Some(runtime) = build.env.setting::<ImpostorRuntime>().cloned() else {
                    return Ok(());
                };
                let traced = build.env.shared(TracedShared::default).0.clone();
                let once = coverage_once_of(build.env);
                build.graph.add_pass(Box::new(
                    CoarseSunPass::new(build.env.device, runtime, traced, side, reach)
                        .coverage_once(once),
                ));
                Ok(())
            },
        )
        .with_ports::<CoarseSunPorts>()
        .once_per_frame()
        .in_slot(Slot::LightingInputs, -11),
    );
    registrar.node(
        pass_node(
            "impostor_trace_debug",
            "Debug: Traced Impostor Shadows",
            "Passes: Debug",
            "The traced sun shadows' debug views over the final image.",
            |build| {
                let Some(runtime) = build.env.setting::<ImpostorRuntime>().cloned() else {
                    return Ok(());
                };
                if !runtime.traced_shadows() || !traces(build.env) {
                    return Ok(());
                }
                build.graph.add_pass(Box::new(TraceDebugPass::new(
                    build.env.frame.surface_format,
                )));
                Ok(())
            },
        )
        .with_ports::<TraceDebugPorts>()
        .in_slot(Slot::Display, 20),
    );
}

/// Gives a renderer's graphs impostors drawn from `runtime`, with `settings`.
pub fn with_impostors(
    mut config: helio::RendererConfig,
    runtime: &ImpostorRuntime,
    settings: ImpostorSettings,
) -> helio::RendererConfig {
    runtime.set_drawn_leaf_normals(settings.drawn_leaf_normals);
    runtime.set_cast_shadows(settings.cast_shadows);
    runtime.set_count_pixels(settings.count_pixels);
    runtime.set_upload_budget(settings.atlas_upload_bytes);
    runtime.set_traced_shadows(settings.traced_shadows);
    runtime.set_traced_rate(settings.traced_shadow_block);
    runtime.set_traced_in_captures(settings.traced_shadows_in_reflections);
    runtime.set_fog_shadows(
        settings
            .fog_shadows
            .then_some((settings.fog_shadow_resolution, settings.fog_shadow_reach)),
    );
    runtime.set_traced_first_cascade(settings.traced_first_cascade);
    runtime.set_traced_cell_metres(settings.traced_cell_metres);
    config.features.insert(settings.switch());
    config.features.insert(settings.march);
    config
        .features
        .insert(ImpostorDrawDistance(settings.draw_distance));
    config
        .features
        .insert(ImpostorFarQuads(settings.far_quad_distance));
    config
        .features
        .insert(ImpostorFarHexagon(settings.far_hexagon));
    config.features.insert(ImpostorNearHull(settings.near_hull));
    config
        .features
        .insert(crate::settings::ImpostorShadowEarlyDepth(
            settings.shadow_early_depth,
        ));
    config
        .features
        .insert(ImpostorTracedCoverageOnce(settings.traced_coverage_once));
    config.features.insert(settings.compute);
    config.features.insert(runtime.clone());
    config
}
