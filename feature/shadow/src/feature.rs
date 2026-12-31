//! The meshes' shadow drawer: before `Phase::ShadowCasters` it finds the faces
//! its casters made stale (`ShadowDirtyPass`: casters that moved, and faces
//! whose light matrices changed, from the lights' [`LightDirtyFlags`]); then
//! it draws into `Phase::ShadowCasters` (`MeshShadowDrawer`) against the shadow
//! atlas owned and opened by `lights` (`ShadowAtlasPass`). Without the lights
//! plugin or when the shadow atlas is not built, both build nothing.
//! Where the sun is read from maps, `SunPageResolvePass` closes what the drawers of casters drew
//! of the sun's pages (`crate::sun_pages`).

use std::sync::Arc;

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::{FrameNode, Phase};
use helio_light_api::{LightDirtyFlags, ShadowAtlasControl, ShadowDirtyBuffers};
use helio_pass_shadow_dirty::{ShadowDirtyPass, ShadowDirtyPorts};

use crate::{MeshShadowDrawer, MeshShadowPorts, SunPageResolvePass, SunPageResolvePorts};

/// After every drawer of casters that goes over the sun's page views, and before the lights
/// close the phase.
const RESOLVE_ORDER: i32 = 50;

/// Whether the meshes fill the sun's pages: only where the sun is read from maps does anything
/// read them, and only the main view has them.
fn fills_sun_pages(env: &helio_feature_api::BuildEnv<'_>) -> bool {
    helio_light_api::sun_reads_shadow_maps(env) && helio_frame_api::view::view_of(env).is_primary()
}

/// Meshes in the shadow atlas ([`crate`]).
pub struct ShadowDrawers;

impl Feature for ShadowDrawers {
    fn id(&self) -> &'static str {
        "helio.mesh.shadow"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.consumes(helio_mesh_api::MESH_INDICES);
        registrar.consumes(helio_mesh_api::MESH_VERTICES);
        registrar.consumes(helio_mats::MATERIALS);
        registrar.consumes(helio_mesh_api::CLASSIC_SUPPRESSED);
        registrar.consumes(helio_mesh_api::SKIN_CACHE_ROWS);
        registrar.consumes(helio_mesh_api::SKIN_CACHE);
        registrar.consumes(helio_mesh_api::MESH_POOL_VERTICES);
        registrar.consumes(helio_mesh_api::VG_INSTANCE_ROWS);
        registrar.consumes(helio_mesh_api::STATIC_OBJECTS);
        registrar.consumes(helio_mesh_api::SKIN_POSES);
        registrar.consumes(helio_light_api::DIRECTIONAL_LIGHTS_ROW);
        registrar.swap_shares::<LightDirtyFlags, ShadowDirtyPass>();
        registrar.swap_shares::<LightDirtyFlags, MeshShadowDrawer>();

        registrar.node(
            pass_node(
                "shadow_dirty",
                "Shadows: Find Stale Faces",
                "Passes: Scene Prep",
                "Marks which shadow faces need re-rendering this frame.",
                |build| {
                    let Some(dirty) = build
                        .env
                        .shared_existing::<LightDirtyFlags>()
                        .map(|flags| Arc::clone(&flags.0))
                    else {
                        return Ok(());
                    };
                    let Some(dirty_buffers) =
                        build.env.shared_existing::<ShadowDirtyBuffers>().cloned()
                    else {
                        return Ok(());
                    };
                    let control = build.env.shared(ShadowAtlasControl::default).clone();
                    let pass =
                        ShadowDirtyPass::new(build.env.device, dirty, dirty_buffers, control);
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<ShadowDirtyPorts>()
            .once_per_frame()
            .before_phase(Phase::ShadowCasters, 0),
        );

        registrar.node(
            pass_node(
                "shadow",
                "Shadows: Draw Mesh Casters",
                "Passes: Scene Prep",
                "Draws mesh shadow casters into the lights plugin's tiled shadow atlas.",
                |build| {
                    if build.env.shared_existing::<LightDirtyFlags>().is_none() {
                        return Ok(());
                    }
                    let Some(dirty_buffers) =
                        build.env.shared_existing::<ShadowDirtyBuffers>().cloned()
                    else {
                        return Ok(());
                    };
                    let control = build.env.shared(ShadowAtlasControl::default).clone();
                    let proxies = build
                        .env
                        .shared(helio_mesh_api::ShadowProxies::default)
                        .clone();
                    let mut drawer =
                        MeshShadowDrawer::new(build.env.device, dirty_buffers, control)
                            .with_proxies(proxies);
                    if fills_sun_pages(build.env) {
                        let slot = build
                            .env
                            .shared(helio_light_api::SunPagesSlot::default)
                            .clone();
                        let sets = build.env.setting::<helio_mesh_api::MeshSetLink>();
                        drawer = drawer.with_sun_pages(build.env.device, slot, sets.cloned());
                    }
                    build.graph.add_pass(Box::new(drawer));
                    Ok(())
                },
            )
            .with_ports::<MeshShadowPorts>()
            .once_per_frame()
            .drawer(Phase::ShadowCasters, 0),
        );

        registrar.node(
            pass_node(
                "mesh_sun_page_resolve",
                "Shadows: Keep Sun Pages",
                "Passes: Scene Prep",
                "Copies the mesh casters drawn this frame into the sun's paged shadow map.",
                |build| {
                    if build.env.shared_existing::<LightDirtyFlags>().is_some()
                        && fills_sun_pages(build.env)
                    {
                        let pass = SunPageResolvePass::new(build.env.device);
                        build.graph.add_pass(Box::new(pass));
                    }
                    Ok(())
                },
            )
            .with_ports::<SunPageResolvePorts>()
            .once_per_frame()
            .drawer(Phase::ShadowCasters, RESOLVE_ORDER),
        );
    }
}
