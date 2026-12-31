//! Bevels narrower than a pixel fade with distance instead of breaking into
//! white dots (Pulsar-Native#2462), and one that is pixels wide keeps its
//! highlight.
//!
//! The same dark metal boxes are drawn with their facets (`mark_facets`) and
//! without, as every mesh was before, through the whole deferred frame with no
//! temporal pass to hide a dot. `BEVEL_SHOTS=<folder>` keeps the pictures.

use meshes_examples::v3_demo_common;

use glam::{EulerRot, Mat4, Quat, Vec3};
use helio::{Camera, RendererBuilder, RendererConfig};
use helio_mesh_api::{mark_facets, MeshUpload, PackedVertex};
use std::sync::Arc;
use v3_demo_common::*;

const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;
/// Half a box, and how wide its bevels are, in metres.
const HALF: f32 = 1.0;
const BEVEL: f32 = 0.04;
const COLUMNS: u32 = 25;
const ROWS: u32 = 13;
const DISTANCE: f32 = 150.0;

/// A box with every edge and corner cut flat, each facet with its own vertices.
fn beveled_box() -> MeshUpload {
    let (out, cut) = (HALF, HALF - BEVEL * std::f32::consts::FRAC_1_SQRT_2);
    let mut mesh = MeshUpload {
        vertices: Vec::new(),
        indices: Vec::new(),
    };
    let mut face = |corners: &[Vec3], normal: Vec3| {
        let normal = normal.normalize();
        let first = mesh.vertices.len() as u32;
        let tangent = normal.any_orthonormal_vector().to_array();
        mesh.vertices.extend(corners.iter().map(|p| {
            PackedVertex::from_components(p.to_array(), normal.to_array(), [0.0; 2], tangent, 1.0)
        }));
        let turns = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
        let outward = turns.dot(normal) > 0.0;
        for k in 1..corners.len() as u32 - 1 {
            let (b, c) = if outward { (k, k + 1) } else { (k + 1, k) };
            mesh.indices.extend([first, first + b, first + c]);
        }
    };
    let axes = [Vec3::X, Vec3::Y, Vec3::Z];
    for a in 0..3 {
        let (u, v, w) = (axes[a], axes[(a + 1) % 3], axes[(a + 2) % 3]);
        for s in [-1.0, 1.0] {
            let at = |x: f32, y: f32| u * s * out + v * x * cut + w * y * cut;
            let square = [at(-1.0, -1.0), at(1.0, -1.0), at(1.0, 1.0), at(-1.0, 1.0)];
            face(&square, u * s);
            // The edges along w, between the faces of u and v.
            for t in [-1.0, 1.0] {
                let at = |on_u: f32, on_v: f32, z: f32| u * s * on_u + v * t * on_v + w * z * cut;
                let strip = [
                    at(out, cut, -1.0),
                    at(cut, out, -1.0),
                    at(cut, out, 1.0),
                    at(out, cut, 1.0),
                ];
                face(&strip, u * s + v * t);
            }
        }
    }
    for corner in 0..8 {
        let sign = |bit: u32| if corner >> bit & 1 == 0 { -1.0 } else { 1.0 };
        let s = Vec3::new(sign(0), sign(1), sign(2));
        let [x, y, z] = axes.map(|a| s * (Vec3::splat(cut) + a * (out - cut)));
        face(&[x, y, z], s);
    }
    mesh
}

/// Pixels at least 40 of 255 and 16 brighter than all eight neighbours: the
/// count the issue's captures were judged by.
fn dots(image: &[u8]) -> usize {
    let level = |x: u32, y: u32| {
        let at = ((y * WIDTH + x) * 4) as usize;
        i32::from(*image[at..at + 3].iter().max().unwrap())
    };
    (1..HEIGHT - 1)
        .flat_map(|y| (1..WIDTH - 1).map(move |x| (x, y)))
        .filter(|&(x, y)| {
            let own = level(x, y);
            own >= 40
                && (0..9)
                    .filter(|&k| k != 4)
                    .all(|k| own >= 16 + level(x + k % 3 - 1, y + k / 3 - 1))
        })
        .count()
}

fn brightest(image: &[u8]) -> u8 {
    image
        .chunks(4)
        .map(|p| p[0].max(p[1]).max(p[2]))
        .max()
        .unwrap()
}

/// The boxes from [`DISTANCE`] through a lens `zoom` times as long, their
/// facets kept or not. The zoom changes how big a pixel is and no angle.
fn shot(device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>, zoom: f32, marked: bool) -> Vec<u8> {
    let mut scene_db = new_scene_db_with_gpu_mirror(device, queue);
    let metal = spawn_material(
        &mut scene_db.world,
        make_material([0.05, 0.05, 0.06, 1.0], 0.25, 1.0, [0.0; 3], 0.0),
    );
    let mut mesh = beveled_box();
    if marked {
        mark_facets(&mut mesh);
    }
    let mesh = spawn_mesh(&mut scene_db.world, mesh);
    // Each turned its own way, so some bevels of some boxes face the light. The
    // one in the middle has a bevel that mirrors the sun into the camera.
    let sun = Vec3::new(-0.35, -0.6, -0.72).normalize();
    let mirror = (Vec3::Z - sun).normalize();
    for at in 0..COLUMNS * ROWS {
        let (x, y) = ((at % COLUMNS) as f32, (at / COLUMNS) as f32);
        let place = Vec3::new(x - (COLUMNS / 2) as f32, y - (ROWS / 2) as f32, 0.0) * 3.6;
        let turn = if place == Vec3::ZERO {
            Quat::from_rotation_arc(Vec3::new(1.0, 1.0, 0.0).normalize(), mirror)
        } else {
            Quat::from_euler(
                EulerRot::XYZ,
                at as f32 * 2.4,
                at as f32 * 1.7,
                at as f32 * 0.9,
            )
        };
        spawn_object(
            &mut scene_db.world,
            mesh,
            metal,
            Mat4::from_rotation_translation(turn, place),
            HALF * 1.8,
        )
        .unwrap();
    }
    spawn_light(
        &mut scene_db.world,
        directional_light(sun.to_array(), [1.0; 3], 12.0),
    );
    flush_scene_db(&scene_db, queue);

    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut renderer = RendererBuilder::new(
        RendererConfig::new(WIDTH, HEIGHT, format).with_render_scale(1.0),
        scene_db_handle(&scene_db),
    )
    .with_external_device()
    .with_pass_build_context(Box::new(helio_mesh_host::presets::deferred))
    .build(device.clone(), queue.clone(), WIDTH, HEIGHT, format);
    renderer.set_clear_color([0.0, 0.0, 0.0, 1.0]);
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = target.create_view(&Default::default());
    let camera = Camera::perspective_look_at(
        Vec3::new(0.0, 0.0, DISTANCE),
        Vec3::ZERO,
        Vec3::Y,
        // 720 lines over 40 degrees, of which this picture is the middle half.
        2.0 * (0.5 * 20f32.to_radians().tan() / zoom).atan(),
        WIDTH as f32 / HEIGHT as f32,
        0.1,
        1000.0,
    );
    settle(device, 12, || {
        renderer.render(&camera, &view).unwrap();
    });
    let row = (WIDTH * 4).next_multiple_of(256);
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row * HEIGHT),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            },
        },
        target.size(),
    );
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = staging.slice(..).get_mapped_range().unwrap().to_vec();
    let image: Vec<u8> = bytes
        .chunks(row as usize)
        .flat_map(|line| &line[..(WIDTH * 4) as usize])
        .copied()
        .collect();
    if let Some(folder) = std::env::var_os("BEVEL_SHOTS") {
        let name = format!(
            "zoom{zoom}-{}.png",
            if marked { "facets" } else { "before" }
        );
        image::save_buffer(
            std::path::Path::new(&folder).join(name),
            &image,
            WIDTH,
            HEIGHT,
            image::ColorType::Rgba8,
        )
        .unwrap();
    }
    image
}

#[test]
fn thin_bevels_fade_with_distance_and_wide_ones_keep_their_highlight() {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: helio::required_wgpu_features(
            adapter.features() - wgpu::Features::EXPERIMENTAL_RAY_QUERY,
        ),
        required_limits: helio::required_wgpu_limits(adapter.limits()),
        experimental_features: helio::required_experimental_features(adapter.features()),
        ..Default::default()
    }))
    .expect("device");
    let (device, queue) = (Arc::new(device), Arc::new(queue));

    // A pixel is 15 cm wide at 150 m: four bevels.
    let far = [false, true].map(|marked| shot(&device, &queue, 1.0, marked));
    let counts = [dots(&far[0]), dots(&far[1])];
    // A pixel is 6 mm wide through the long lens: a sixth of a bevel.
    let near = [false, true].map(|marked| shot(&device, &queue, 24.0, marked));
    let most = near[0]
        .iter()
        .zip(&near[1])
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    println!(
        "150 m: {} dots before, {} with facets, brightest {} and {}; zoomed in: brightest {}, most changed {most}",
        counts[0], counts[1], brightest(&far[0]), brightest(&far[1]), brightest(&near[0]),
    );
    assert!(counts[0] >= 20, "the scene shows no dots: {}", counts[0]);
    assert!(
        counts[1] * 5 <= counts[0],
        "{} of {} dots are left",
        counts[1],
        counts[0]
    );
    assert!(brightest(&near[0]) > 100, "no highlight to keep");
    assert!(most <= 2, "a bevel six pixels wide changed by {most}");
}
