//! A baked lightmap reaches the frame through the frame's contracts: a room
//! whose boxes carry lightmap UVs (UV1) is baked, the graph rebuilds with the
//! bake's nodes, the meshes' G-buffer drawer writes each lightmapped pixel's
//! atlas UV as the surface payload, and the bake's irradiance node gives those
//! pixels the frame's indirect diffuse at full weight. Debug views 14 (surface
//! payload) and 27 (indirect-diffuse weight) show both.

mod common;

use common::{frame, gpu, renderer, scene_db, spawn_box, SIZE};
use glam::Vec3;
use helio::Camera;
use helio_light_api::host_rows::LightComponent;

const PAYLOAD_VIEW: u32 = 14;
const WEIGHT_VIEW: u32 = 27;

/// A closed room (floor, ceiling, four walls) with a pillar and a point light.
fn room(world: &mut pulsar_scenedb::World) {
    let light = world.spawn();
    world.insert(
        light,
        LightComponent::from(helio_light_api::LightRow::from(helio_light_api::GpuLight {
            position_range: [0.0, 2.5, 0.0, 12.0],
            color_intensity: [1.0, 0.9, 0.8, 20.0],
            shadow_index: u32::MAX,
            light_type: 1,
            ..Default::default()
        })),
    );
    for (centre, half) in [
        (Vec3::new(0.0, -0.25, 0.0), Vec3::new(5.0, 0.25, 5.0)),
        (Vec3::new(0.0, 4.25, 0.0), Vec3::new(5.0, 0.25, 5.0)),
        (Vec3::new(-5.25, 2.0, 0.0), Vec3::new(0.25, 2.5, 5.0)),
        (Vec3::new(5.25, 2.0, 0.0), Vec3::new(0.25, 2.5, 5.0)),
        (Vec3::new(0.0, 2.0, -5.25), Vec3::new(5.0, 2.5, 0.25)),
        (Vec3::new(0.0, 2.0, 5.25), Vec3::new(5.0, 2.5, 0.25)),
        (Vec3::new(1.5, 1.0, -1.0), Vec3::new(0.4, 1.0, 0.4)),
    ] {
        spawn_box(world, centre, half);
    }
}

fn camera() -> Camera {
    Camera::perspective_look_at(
        Vec3::new(-3.5, 2.0, 4.0),
        Vec3::new(1.0, 1.0, -1.0),
        Vec3::Y,
        1.0,
        1.0,
        0.1,
        100.0,
    )
}

/// Pixels the payload view shows as payload: the atlas UV in red and green,
/// no blue (its stand-in for no payload is a flat grey).
fn payload_pixels(pixels: &[[u8; 4]]) -> usize {
    pixels.iter().filter(|p| p[2] < 8).count()
}

/// Pixels whose indirect-diffuse weight (view 27's red) is full.
fn full_weight_pixels(pixels: &[[u8; 4]]) -> usize {
    pixels.iter().filter(|p| p[0] > 200).count()
}

#[test]
fn a_baked_room_reaches_the_frame_as_payload_and_indirect_diffuse() {
    let Some((device, queue)) = gpu() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut scene = scene_db(&device, &queue);
    room(&mut scene.world);
    let mut renderer = renderer(&device, &queue, &scene);
    let frame = |renderer: &mut helio::Renderer, scene: &mut _, view| {
        frame(&device, &queue, renderer, scene, view, &camera(), 4)
    };
    let total = (SIZE * SIZE) as usize;

    // Without a bake: no payload, no indirect diffuse.
    let before_payload = frame(&mut renderer, &mut scene, PAYLOAD_VIEW);
    let before_weight = frame(&mut renderer, &mut scene, WEIGHT_VIEW);
    assert!(!renderer.graph_members().contains(&"BakedIrradiance"));
    assert_eq!(payload_pixels(&before_payload), 0, "payload without a bake");
    assert_eq!(
        full_weight_pixels(&before_weight),
        0,
        "indirect diffuse without a bake"
    );

    // Bake (nothing kept between runs) and install.
    scene.world.flush_gpu_mirror(&queue);
    let scene_geometry = helio_mesh_host::bake_scene_from_world(&scene.world);
    assert_eq!(scene_geometry.meshes.len(), 7);
    assert!(scene_geometry
        .meshes
        .iter()
        .all(|mesh| mesh.lightmap_uvs.is_some()));
    helio_light_host::bake_lighting(
        &mut renderer,
        &scene_geometry,
        &helio_light_host::LightBakeConfig::fast("lightmap_frame"),
    )
    .expect("bake the room");

    // The room fills the view: nearly every pixel is a lightmapped surface.
    let payload = frame(&mut renderer, &mut scene, PAYLOAD_VIEW);
    let weight = frame(&mut renderer, &mut scene, WEIGHT_VIEW);
    assert!(
        renderer.graph_members().contains(&"BakedIrradiance"),
        "the bake's irradiance node is not in the rebuilt graph"
    );
    let sample = |pixels: &[[u8; 4]]| pixels.iter().step_by(509).copied().collect::<Vec<_>>();
    let (payload_sample, weight_sample) = (sample(&payload), sample(&weight));
    let (payload, weight) = (payload_pixels(&payload), full_weight_pixels(&weight));
    assert!(
        payload > total * 9 / 10,
        "{payload} of {total} pixels carry the payload; samples {payload_sample:?}"
    );
    assert!(
        weight > total * 9 / 10,
        "{weight} of {total} pixels have full indirect weight; samples {weight_sample:?}"
    );

    let error = pollster::block_on(errors.pop());
    assert!(error.is_none(), "{error:?}");
}
