//! Virtual geometry as a feature: the node that adds the chain at the end of
//! the classic geometry.

use helio_feature_api::{pass_node, BuildEnv, Feature, FeatureRegistrar};
use helio_frame_api::{FrameNode, Phase};
use helio_vg_stream::{VgRuntime, VgSettings};

use crate::{
    add_foliage_virtual_geometry_passes, add_mesh_set_virtual_geometry_passes, add_portal_virtual_geometry_passes, add_virtual_geometry_passes,
    run_cluster_capacity, RunChainPorts, DIRECT_RUN, FOLIAGE_RUN, SECONDARY_RUN, SETS_RUN,
};
use crate::portal_instances::VgPortalInstancesPorts;
use helio_pass_vg_shade::VgShadeSources;

/// What every run of one graph build shades with ([`VgShadeSources`]), made
/// by whichever run is built first: one set of material kernels, so each
/// program compiles once for the three runs.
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

/// The foliage run draws after the direct run (30, whose streaming it reads) and the terrain (40), so
/// both hide its plants, and before the impostors, which its plants hide.
const FOLIAGE_RUN_ORDER: i32 = helio_mesh_api::IMPOSTOR_DRAWER_ORDER - 5;
const _: () = assert!(FOLIAGE_RUN_ORDER > 40 && helio_mesh_api::IMPOSTOR_LATE_DRAWER_ORDER < helio_portal_api::MASK_ORDER);

/// The instance sets' run follows the direct run, whose streaming it reads: a level's sets are most of
/// its static geometry, so what draws later is culled against them.
const SET_RUN_ORDER: i32 = 32;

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
        registrar.consumes(helio_mesh_api::OBJECTS_STRUCTURE);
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
                "Streams, culls, rasterises and shades virtual-geometry clusters into the GBuffer.",
                |build| {
                    let settings = build
                        .env
                        .setting::<VgSettings>()
                        .cloned()
                        .unwrap_or_default();
                    let shade = shade_sources(build.env);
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
                        &shade,
                    );
                    Ok(())
                },
            )
            .with_ports::<RunChainPorts<DIRECT_RUN>>()
            .with_marker_after()
            .drawer(Phase::GBuffer, 30),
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
            .with_ports::<RunChainPorts<SECONDARY_RUN>>()
            .drawer(Phase::GBuffer, helio_portal_api::OCCLUDED_OCCURRENCE_ORDER),
        );
        // The same geometry for owners that publish instances of their own
        // (stored foliage): a third run over what they list, culled against the
        // depth the direct run, the terrain and the classic foliage left. Built
        // only for an owner's offered gate, so it is free without one.
        registrar.node(
            pass_node(
                "virtual_geometry_foliage",
                "Geometry: Virtual Geometry For Stored Plants",
                "Passes: Geometry",
                "Virtual geometry over the instances an owner without a level object per instance publishes (stored foliage), culled against the frame's depth after the direct run, before the impostors. Members only while the owner publishes instances.",
                |build| {
                    let Some(offers) = build.env.shared_existing::<helio_mesh_api::VgRunOffers>().cloned() else {
                        return Ok(());
                    };
                    let Some(gate) = offers.gates().into_iter().next() else {
                        return Ok(());
                    };
                    let settings = build
                        .env
                        .setting::<VgSettings>()
                        .cloned()
                        .unwrap_or_default();
                    let shade = shade_sources(build.env);
                    let added = add_foliage_virtual_geometry_passes(
                        build.graph,
                        build.env.device,
                        &settings,
                        helio_frame_api::view::view_of(build.env),
                        build
                            .env
                            .setting::<helio_mesh_api::ImpostorSwitch>()
                            .copied()
                            .unwrap_or_default(),
                        gate,
                        &shade,
                    );
                    // The owner keeps its instances under what one bin of the run holds.
                    if let Some(runtime) = settings.runtime.and_then(VgRuntime::from_handle_id).filter(|_| added) {
                        offers.set_cluster_capacity(move || run_cluster_capacity(&runtime.settings()));
                    }
                    Ok(())
                },
            )
            .with_ports::<RunChainPorts<FOLIAGE_RUN>>()
            .drawer(Phase::GBuffer, FOLIAGE_RUN_ORDER),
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
            .with_ports::<RunChainPorts<SETS_RUN>>()
            .drawer(Phase::GBuffer, SET_RUN_ORDER),
        );
    }
}
