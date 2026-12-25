//! Virtual geometry as a feature: the node that adds the chain at the end of
//! the classic geometry.

use helio_feature_api::{pass_node, BuildEnv, Feature, FeatureRegistrar};
use helio_frame_api::{FrameNode, Phase};
use helio_vg_stream::VgSettings;

use crate::plant_instances::VgPlantInstancesPorts;
use crate::portal_instances::VgPortalInstancesPorts;
use crate::{
    add_mesh_set_virtual_geometry_passes, add_portal_virtual_geometry_passes,
    add_plant_virtual_geometry_passes, add_virtual_geometry_passes, RunNode,
};
use helio_pass_vg_shade::VgShadeSources;
use helio_vg_format::VgRun;

/// What every run of one graph build shades with ([`VgShadeSources`]), made
/// by whichever run is built first: one set of material kernels, so each
/// program compiles once for all of them.
struct SharedShadeSources(Option<VgShadeSources>);

fn shade_sources(env: &mut BuildEnv<'_>) -> VgShadeSources {
    let templates = env
        .setting::<helio_mats::MaterialTemplates>()
        .map(|templates| templates.opaque.clone());
    let owned = env.setting::<helio_mesh_api::OwnedGeometryLink>().cloned();
    let (device, queue) = (env.device.clone(), env.queue.clone());
    env.shared(|| SharedShadeSources(None))
        .0
        .get_or_insert_with(|| VgShadeSources::new(&device, &queue, templates, owned))
        .clone()
}

/// The runtime whose clusters cast into the frame's shadow atlas: on the frame's own view, which
/// streams them, where the device supports them.
fn cluster_casters(
    env: &BuildEnv<'_>,
    settings: &VgSettings,
) -> Option<helio_vg_stream::runtime::VgRuntime> {
    let runtime = settings
        .runtime
        .and_then(helio_vg_stream::runtime::VgRuntime::from_handle_id)?;
    (helio_frame_api::view::view_of(env).is_primary()
        && crate::virtual_geometry_supported(env.device))
    .then_some(runtime)
}

/// Virtual geometry draws after the terrain (40), so its depth hides meshes and an owner's plants, and
/// before the impostors, which they hide.
const RUN_ORDER: i32 = helio_mesh_api::IMPOSTOR_DRAWER_ORDER - 5;
const _: () = assert!(
    RUN_ORDER > 40 && helio_mesh_api::IMPOSTOR_LATE_DRAWER_ORDER < helio_portal_api::MASK_ORDER
);

/// The instance sets' run follows the direct run, whose streaming it reads: a level's sets are most of
/// its static geometry, so what draws later is culled against them.
const SET_RUN_ORDER: i32 = RUN_ORDER + 1;
const _: () = assert!(SET_RUN_ORDER < helio_mesh_api::IMPOSTOR_DRAWER_ORDER);

/// The plants' run follows the sets'.
const PLANT_RUN_ORDER: i32 = SET_RUN_ORDER + 1;
const _: () = assert!(PLANT_RUN_ORDER < helio_mesh_api::IMPOSTOR_DRAWER_ORDER);

/// Virtual geometry ([`crate`]). Its runtime is the [`VgSettings`] setting.
pub struct VgFeature;

impl Feature for VgFeature {
    fn id(&self) -> &'static str {
        "helio.vg"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.consumes(helio_mats::MATERIALS);
        registrar.consumes(helio_light_api::SCENE_LIGHTS);
        registrar.consumes(helio_mesh_api::VG_INSTANCE_ROWS);
        registrar.consumes(helio_mesh_api::STATIC_OBJECTS);
        registrar.consumes(helio_mesh_api::SKIN_POSES);
        registrar.consumes(helio_mesh_api::OBJECTS_STRUCTURE);
        registrar.consumes(helio_mesh_api::MESH_PLANT_LIST);
        registrar.consumes(helio_mesh_api::MESH_PLANT_COUNT);
        // Virtual-geometry instances are traced only through their proxies
        // (a ray-tracing projection with a VG runtime).
        registrar.untraced_geometry(helio_mesh_api::VG_INSTANCES);
        // Last of the classic geometry: its resolve depth-tests against the
        // combined classic depth (portals and foliage included). Builds nothing
        // unless the host set up virtual geometry and the device supports it.
        registrar.node(
            pass_node(
                "virtual_geometry",
                "Geometry: Virtual Geometry",
                "Passes: Geometry",
                "Streams, culls, rasterises and shades virtual-geometry clusters into the GBuffer: the scene's meshes and the instances an owner without a level object per instance publishes (stored foliage), in one run.",
                |build| {
                    let settings = build
                        .env
                        .setting::<VgSettings>()
                        .cloned()
                        .unwrap_or_default();
                    let shade = shade_sources(build.env);
                    let offers = build.env.shared_existing::<helio_mesh_api::VgRunOffers>().cloned();
                    add_virtual_geometry_passes(
                        build.graph,
                        build.env.device,
                        &settings,
                        helio_frame_api::view::view_of(build.env),
                        build
                            .env
                            .setting::<helio_mesh_api::ImpostorSwitch>()
                            .copied()
                            .unwrap_or_default(),
                        offers.as_ref(),
                        &shade,
                    );
                    // The same clusters cast into the lights' shadow atlas.
                    if let Some(runtime) = cluster_casters(build.env, &settings) {
                        let casters = crate::VgShadowCasters::new(build.env.device, runtime, &shade.cull);
                        build
                            .env
                            .shared(helio_mesh_api::ShadowProxies::default)
                            .offer_clusters(std::sync::Arc::new(casters));
                    }
                    Ok(())
                },
            )
            .with_run_ports(&VgRun::DIRECT)
            .with_marker_after()
            .drawer(Phase::GBuffer, RUN_ORDER),
        );
        // The same geometry through the frame's portal chains: a second run
        // over the instances each chain shows, culled against the depth the
        // mask and the classic occurrences left.
        registrar.node(
            pass_node(
                "virtual_geometry_portals",
                "Geometry: Virtual Geometry Through Portals",
                "Passes: Geometry",
                "Virtual geometry again through the frame's portal chains (helio_portal_api): the instances each chain shows, placed where it draws them, culled against the frame's depth after the classic occurrences and clipped to the chain. Members only while the frame has portal chains and the scene virtual-geometry instances.",
                |build| {
                    let settings = build
                        .env
                        .setting::<VgSettings>()
                        .cloned()
                        .unwrap_or_default();
                    let shade = shade_sources(build.env);
                    add_portal_virtual_geometry_passes(
                        build.graph,
                        build.env.device,
                        &settings,
                        helio_frame_api::view::view_of(build.env),
                        &shade,
                    );
                    Ok(())
                },
            )
            .with_ports::<VgPortalInstancesPorts>()
            .with_run_ports(&VgRun::SECONDARY)
            .drawer(Phase::GBuffer, helio_portal_api::OCCLUDED_OCCURRENCE_ORDER),
        );
        registrar.node(
            pass_node(
                "virtual_geometry_sets",
                "Geometry: Virtual Geometry For Instance Sets",
                "Passes: Geometry",
                "Virtual geometry over the instances of the scene's mesh instance sets, after the direct run. Members only while the scene has a set whose clusters are resident.",
                |build| {
                    let Some(run) = build.env.shared_existing::<helio_mesh_api::MeshSetRun>().cloned() else {
                        return Ok(());
                    };
                    let Some(late) = run.take_late() else {
                        return Ok(());
                    };
                    let settings = build.env.setting::<VgSettings>().cloned().unwrap_or_default();
                    let fades =
                        build.env.setting::<helio_mesh_api::MeshSetLink>().is_some_and(|sets| sets.build_fading());
                    let shade = shade_sources(build.env);
                    let view = helio_frame_api::view::view_of(build.env);
                    let device = build.env.device;
                    add_mesh_set_virtual_geometry_passes(
                        build,
                        device,
                        &settings,
                        view,
                        &run,
                        late,
                        fades,
                        &shade,
                    );
                    Ok(())
                },
            )
            .with_run_ports(&VgRun::SETS)
            .drawer(Phase::GBuffer, SET_RUN_ORDER),
        );
   
        registrar.node(
            pass_node(
                "virtual_geometry_plants",
                "Geometry: Virtual Geometry For Mesh Plants",
                "Passes: Geometry",
                "Mesh objects with a cooked Clade drawn twig by twig and leaf by leaf, when the project asks (Clade for Mesh Objects). Members only while some object is drawn so.",
                |build| {
                    let Some(plants) = build.env.setting::<helio_mesh_api::MeshPlantRun>().cloned() else {
                        return Ok(());
                    };
                    if !plants.wanted() {
                        return Ok(());
                    }
                    let settings = build.env.setting::<VgSettings>().cloned().unwrap_or_default();
                    let shade = shade_sources(build.env);
                    let view = helio_frame_api::view::view_of(build.env);
                    add_plant_virtual_geometry_passes(
                        build.graph,
                        build.env.device,
                        &settings,
                        view,
                        &plants,
                        &shade,
                    );
                    Ok(())
                },
            )
            .with_ports::<VgPlantInstancesPorts>()
            .with_run_ports(&helio_mesh_api::VG_PLANTS)
            .drawer(Phase::GBuffer, PLANT_RUN_ORDER),
        );
    }
}
