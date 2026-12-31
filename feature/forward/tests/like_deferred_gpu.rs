//! Forward shades ordinary meshes as the Deferred pipeline does: the same scene
//! through both presets gives the same picture, within what the G-buffer's
//! packing rounds. The scene holds what the two paths light by different code:
//! the sun with its shadow, the sky's ambient and its reflection, two lamps with
//! shadows, a two-sided sheet lit from behind and an emitter. What forward does
//! not have (screen-space occlusion, contact shadows and reflections) is off in both.
//!
//! `FORWARD_PICTURES=<dir>` keeps both pictures there, as PPM.

use std::sync::Arc;

use glam::{Mat4, Quat, Vec3};
use helio::{required_wgpu_limits, Camera, RendererBuilder, RendererConfig};
use helio_light_host::LightComponent;
use helio_mats::host_rows::MaterialComponent;
use helio_mats::{BINDLESS_MATERIAL_FEATURES, FLAG_DOUBLE_SIDED};
use helio_mesh_host::{presets, MeshComponent, StaticObjectComponent};
use helio_pass_sky::host_rows::AtmosphereComponent;
use helio_presets::{AoQuality, AoSettings, Preset};

const SIZE: [u32; 2] = [320, 180];
/// Frames before the picture is read: the shadow maps have their final size and
/// the sky's tables are filled.
const FRAMES: u32 = 40;

/// A box of half extent 1, and a sheet of it in the plane `y = 0`.
fn boxes() -> [(Vec<helio_mesh_api::PackedVertex>, Vec<u32>); 2] {
    let mut solid = (Vec::new(), Vec::new());
    let mut sheet = (Vec::new(), Vec::new());
    let face = |out: &mut (Vec<_>, Vec<u32>), n: Vec3, u: Vec3, v: Vec3, offset: f32| {
        let base = out.0.len() as u32;
        for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            out.0.push(helio_mesh_api::PackedVertex::from_components(
                (n * offset + u * a + v * b).to_array(),
                n.to_array(),
                [(a + 1.0) * 0.5, (b + 1.0) * 0.5],
                u.to_array(),
                1.0,
            ));
        }
        out.1
            .extend([0, 1, 2, 0, 2, 3].map(|corner: u32| base + corner));
    };
    for (n, u) in [(Vec3::X, Vec3::Y), (Vec3::Y, Vec3::Z), (Vec3::Z, Vec3::X)] {
        face(&mut solid, n, u, n.cross(u), 1.0);
        face(&mut solid, -n, n.cross(u), u, 1.0);
    }
    face(&mut sheet, Vec3::Y, Vec3::Z, Vec3::X, 0.0);
    [solid, sheet]
}

fn populate(world: &mut pulsar_scenedb::World) {
    let meshes = boxes().map(|(vertices, indices)| {
        let mesh = world.spawn();
        world.insert(mesh, MeshComponent { vertices, indices });
        mesh
    });
    let store = world.gpu_mirror().cloned().unwrap();
    let mut object = |kind: usize, place: Mat4, radius: f32, material: helio_mats::MaterialRow| {
        let mesh = meshes[kind];
        let vertices = MeshComponent::vertices_gpu_handle(store.store(), mesh.index()).unwrap();
        let indices = MeshComponent::indices_gpu_handle(store.store(), mesh.index()).unwrap();
        let class = material.material_class;
        let material_entity = world.spawn();
        world.insert(material_entity, MaterialComponent::from(material));
        let centre = place.w_axis;
        let row = helio_mesh_api::StaticObjectRow::new(
            mesh.index(),
            mesh.generation().wrapping_add(1),
            material_entity.index(),
            material_entity.generation().wrapping_add(1),
            place,
            [centre.x, centre.y, centre.z, radius],
            indices.count,
            indices.offset,
            vertices.offset as i32,
            class,
            0,
            helio_mesh_api::INSTANCE_FLAG_CASTS_SHADOW,
        );
        let entity = world.spawn();
        world.insert(entity, StaticObjectComponent::from(row));
    };
    let at = |half: [f32; 3], turn: f32, centre: [f32; 3]| {
        Mat4::from_scale_rotation_translation(
            half.into(),
            Quat::from_rotation_y(turn),
            centre.into(),
        )
    };
    let paint = |color: [f32; 3], roughness: f32, metallic: f32| {
        let [r, g, b] = color;
        helio_mats::MaterialRow::new([r, g, b, 1.0], roughness, metallic, [0.0; 3], 0.0)
    };
    // The ground, a rough box, a smooth one, a metal one, an emitter.
    object(
        0,
        at([20.0, 0.5, 20.0], 0.0, [0.0, -0.5, 0.0]),
        29.0,
        paint([0.5, 0.5, 0.5], 0.8, 0.0),
    );
    object(
        0,
        at([0.8, 1.2, 0.8], 0.4, [-3.0, 1.2, 0.0]),
        1.8,
        paint([0.8, 0.2, 0.1], 0.9, 0.0),
    );
    object(
        0,
        at([0.8, 0.8, 0.8], 0.9, [-0.8, 0.8, 0.5]),
        1.4,
        paint([0.1, 0.3, 0.8], 0.25, 0.0),
    );
    object(
        0,
        at([0.7, 1.0, 0.7], 0.2, [1.3, 1.0, 0.0]),
        1.5,
        paint([0.9, 0.7, 0.3], 0.35, 1.0),
    );
    let glow = helio_mats::MaterialRow::new([0.1, 0.1, 0.1, 1.0], 0.8, 0.0, [0.2, 1.0, 0.4], 2.0);
    object(0, at([0.3, 0.3, 0.3], 0.0, [0.2, 0.3, 2.0]), 0.6, glow);
    // A two-sided sheet, its back to the camera and to the sun's far side.
    let mut two_sided = paint([0.3, 0.7, 0.2], 0.8, 0.0);
    two_sided.flags |= FLAG_DOUBLE_SIDED;
    let leaning = Mat4::from_translation(Vec3::new(3.6, 1.2, 0.0))
        * Mat4::from_rotation_x(-1.2)
        * Mat4::from_scale(Vec3::new(1.0, 1.0, 1.2));
    object(1, leaning, 1.7, two_sided);

    let sun = Vec3::new(0.5, -0.8, -0.35).normalize();
    let mut light = |row: helio_light_api::GpuLight| {
        let entity = world.spawn();
        world.insert(
            entity,
            LightComponent::from(helio_light_api::LightRow::from(row)),
        );
    };
    light(helio_light_api::GpuLight {
        direction_outer: [sun.x, sun.y, sun.z, 0.0],
        color_intensity: [1.0, 0.95, 0.9, 3.0],
        shadow_index: 0,
        light_type: helio_light_api::LightType::Directional as u32,
        ..Default::default()
    });
    for (position, color) in [
        ([-1.9, 2.5, 2.2], [1.0, 0.3, 0.2]),
        ([2.6, 1.8, 2.0], [0.2, 0.4, 1.0]),
    ] {
        let [x, y, z] = position;
        let [r, g, b] = color;
        light(helio_light_api::GpuLight {
            position_range: [x, y, z, 8.0],
            color_intensity: [r, g, b, 12.0],
            shadow_index: 0,
            light_type: helio_light_api::LightType::Point as u32,
            ..Default::default()
        });
    }
    let sky = world.spawn();
    world.insert(
        sky,
        AtmosphereComponent::from(helio_pass_sky::AtmosphereRow::earth()),
    );
}

fn scene(device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>) -> pulsar_scenedb::SceneDb {
    let mut scene = pulsar_scenedb::SceneDb::new();
    let ctx = pulsar_scenedb::gpu::EngineGpuContext::new(device.clone(), queue.clone());
    let store = pulsar_scenedb::gpu::SceneGpuStore::new(
        &ctx,
        pulsar_scenedb::gpu::SceneGpuConfig {
            classes: Vec::new(),
            tombstone_headroom: 0,
            max_cells_metadata: 0,
        },
    );
    MeshComponent::register_gpu_columns_growable(&store, 64, device);
    MaterialComponent::register_gpu_columns_growable(&store, 64, device);
    StaticObjectComponent::register_gpu_columns_growable(&store, 64, device);
    LightComponent::register_gpu_columns_growable(&store, helio_light_api::MAX_LIGHTS, device);
    AtmosphereComponent::register_gpu_columns_growable(&store, 4, device);
    scene
        .world
        .attach_gpu_mirror(pulsar_scenedb::gpu::GpuMirrorHandle::new(
            Arc::new(store),
            queue.clone(),
        ));
    populate(&mut scene.world);
    scene.world.flush_gpu_mirror(queue);
    scene
}

/// The last of [`FRAMES`] frames of `preset` on a device with `features`: RGBA
/// bytes, row by row, and the passes of the frame.
async fn picture(
    adapter: &wgpu::Adapter,
    features: wgpu::Features,
    preset: Preset,
) -> (Vec<u8>, Vec<&'static str>) {
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            required_features: features,
            required_limits: required_wgpu_limits(adapter.limits()),
            experimental_features: helio::required_experimental_features(features),
            ..Default::default()
        })
        .await
        .expect("device");
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let scene = scene(&device, &queue);
    let [width, height] = SIZE;
    let config = RendererConfig::new(width, height, wgpu::TextureFormat::Rgba8Unorm)
        .with_ssr(false)
        .with_planar_reflections(false)
        .with_feature(AoSettings {
            quality: AoQuality::Off,
            ..AoSettings::default()
        })
        .with_feature(helio_light_api::ShadowSettings {
            contact_distance: 0.0,
            // Deferred reads the same maps with an edge one texel wide.
            forward_sun_edge_texels: 0.5,
            ..Default::default()
        });
    let sky = helio_feature_api::FeatureSet::new().with(helio_pass_sky::SkyFeature);
    let mut renderer = RendererBuilder::new(
        config.clone(),
        scene.world.gpu_mirror().cloned().expect("mirror"),
    )
    .with_pass_build_context(Box::new(move |ctx| presets::with(preset, &sky).build(ctx)))
    .with_external_device()
    .build(
        Arc::clone(&device),
        Arc::clone(&queue),
        width,
        height,
        config.surface_format,
    );
    renderer.set_jitter_enabled(false);
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: config.surface_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = target.create_view(&Default::default());
    let camera = Camera::perspective_look_at(
        Vec3::new(0.0, 3.0, 8.0),
        Vec3::new(0.2, 0.9, 0.0),
        Vec3::Y,
        0.9,
        width as f32 / height as f32,
        0.1,
        200.0,
    );
    for _ in 0..FRAMES {
        renderer.render(&camera, &view).expect("frame");
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }
    if let Some(error) = errors.pop().await {
        panic!("{preset:?}: {error}");
    }

    let row = width * 4;
    let stride = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(stride * height),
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
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        target.size(),
    );
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = staging.slice(..).get_mapped_range().expect("range");
    let rows = mapped.chunks(stride as usize);
    let bytes = rows.flat_map(|line| &line[..row as usize]).copied();
    (bytes.collect(), renderer.graph_members())
}

fn keep(name: &str, picture: &[u8]) {
    let Some(folder) = std::env::var_os("FORWARD_PICTURES") else {
        return;
    };
    let mut ppm = format!("P6 {} {} 255\n", SIZE[0], SIZE[1]).into_bytes();
    ppm.extend(picture.chunks(4).flat_map(|pixel| &pixel[..3]));
    std::fs::write(std::path::Path::new(&folder).join(name), ppm).expect("picture");
}

/// The two pictures differ by rounding.
fn assert_alike(a: &[u8], b: &[u8]) {
    let off: Vec<u8> = a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).collect();
    let mean = off.iter().map(|d| f64::from(*d)).sum::<f64>() / off.len() as f64;
    let far = off.chunks(4).filter(|p| p.iter().any(|d| *d > 8)).count();
    let share = far as f64 / (off.len() / 4) as f64;
    eprintln!("mean difference {mean:.3} of 255, {share:.4} of the pixels off by over 8");
    assert!(
        mean < 0.25 && share < 0.002,
        "mean {mean:.3}, share {share:.4}"
    );
}

#[test]
fn forward_draws_the_deferred_picture() {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let Ok(adapter) = instance.request_adapter(&Default::default()).await else {
            eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: forward like deferred");
            return;
        };
        let needed = wgpu::Features::INDIRECT_FIRST_INSTANCE | BINDLESS_MATERIAL_FEATURES;
        if !adapter.features().contains(needed) {
            eprintln!("GPU_VALIDATION_SKIPPED_NO_BINDLESS_TIER: forward like deferred");
            return;
        }
        let (deferred, _) = picture(&adapter, needed, Preset::DeferredFxaa).await;
        let (forward, _) = picture(&adapter, needed, Preset::Forward).await;
        keep("deferred.ppm", &deferred);
        keep("forward.ppm", &forward);
        assert_alike(&deferred, &forward);

        // Where Deferred traces its lights, forward still draws them from the
        // shadow maps, and traces and denoises nothing for them.
        let traced = helio::required_wgpu_features(helio::usable_adapter_features(&adapter));
        if !traced.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
            eprintln!("GPU_VALIDATION_SKIPPED_NO_RAY_QUERIES: forward beside traced lights");
            return;
        }
        let (beside_rays, passes) = picture(&adapter, traced, Preset::Forward).await;
        eprintln!("forward's passes with ray queries: {passes:?}");
        assert!(
            !passes
                .iter()
                .any(|name| name.contains("Direct") || name.contains("Denoise")),
            "{passes:?}"
        );
        assert_alike(&forward, &beside_rays);
    });
}
