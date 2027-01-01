//! A level baked with visibility shows what it shows without: the meshes'
//! occlusion culling reads the baked set once the camera stands still, and what
//! the set calls hidden is not drawn.

mod common;

use common::{frame, gpu, renderer, scene_db, spawn_box, SIZE};
use glam::Vec3;
use helio::Camera;

/// The lightmap UV of each pixel's surface: another object, another colour.
const PAYLOAD_VIEW: u32 = 14;

/// A long hall with two rows of columns, benches, and an altar at its end.
fn hall(world: &mut pulsar_scenedb::World) {
    let mut solid = |centre: [f32; 3], half: [f32; 3]| {
        spawn_box(world, Vec3::from(centre), Vec3::from(half));
    };
    solid([0.0, -0.25, 0.0], [8.0, 0.25, 20.0]);
    solid([0.0, 10.25, 0.0], [8.0, 0.25, 20.0]);
    solid([-8.25, 5.0, 0.0], [0.25, 5.5, 20.0]);
    solid([8.25, 5.0, 0.0], [0.25, 5.5, 20.0]);
    solid([0.0, 5.0, -20.25], [8.0, 5.5, 0.25]);
    solid([0.0, 5.0, 20.25], [8.0, 5.5, 0.25]);
    for z in [-12.0, -6.0, 0.0, 6.0, 12.0] {
        solid([-5.0, 5.0, z], [0.5, 5.0, 0.5]);
        solid([5.0, 5.0, z], [0.5, 5.0, 0.5]);
        solid([0.0, 0.4, z], [2.5, 0.4, 0.3]);
        solid([0.0, 7.5, z], [0.6, 0.2, 0.6]);
    }
    solid([0.0, 0.6, -17.0], [1.5, 0.6, 0.7]);
    solid([0.0, 3.5, -18.5], [0.15, 1.5, 0.15]);
}

#[test]
fn a_level_baked_with_visibility_shows_every_object() {
    let Some((device, queue)) = gpu() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let camera = Camera::perspective_look_at(
        Vec3::new(0.0, 4.0, 17.0),
        Vec3::new(0.0, 3.0, -18.0),
        Vec3::Y,
        1.2,
        1.0,
        0.1,
        100.0,
    );
    let picture = |visibility: bool| {
        let mut scene = scene_db(&device, &queue);
        hall(&mut scene.world);
        scene.world.flush_gpu_mirror(&queue);
        let mut renderer = renderer(&device, &queue, &scene);
        let geometry = helio_mesh_host::bake_scene_from_world(&scene.world);
        // The payload view shows each surface's lightmap UV.
        let light = helio_light_host::LightBakeConfig::fast("visibility_frame");
        helio_light_host::bake_lighting(&mut renderer, &geometry, &light).expect("bake the hall");
        if visibility {
            let config = helio_mesh_host::PvsConfig::default();
            helio_mesh_host::bake_visibility(&mut renderer, &geometry, &config, "hall", None)
                .expect("bake the hall's visibility");
        }
        // Long enough at rest for the culling to use the last frame's depth.
        let view = PAYLOAD_VIEW;
        frame(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            view,
            &camera,
            12,
        )
    };
    let without = picture(false);
    let with = picture(true);
    let changed = with.iter().zip(&without).filter(|(a, b)| a != b).count();
    assert_eq!(
        changed,
        0,
        "of {} pixels: the baked visibility leaves something out",
        SIZE * SIZE
    );
}
