//! Mesh impostors lit as they are drawn look as they do through the G-buffer:
//! the same two trees through Deferred and Forward give the same picture,
//! within what the G-buffer's packing rounds, and the forward frame has no
//! G-buffer for them.
//!
//! The march draws its view and its coverage anew each frame, so both pictures
//! are the same frame of their renderer.
//!
//! `FORWARD_PICTURES=<dir>` keeps the pictures there, as PPM.

mod common;

use std::sync::Arc;

use common::{bake, Paint};
use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use helio::{Camera, RendererBuilder, RendererConfig};
use helio_feature_api::{Feature, FeatureRegistrar, FeatureSet};
use helio_impostor_bake::{BakeOptions, Mesh};
use helio_light_host::LightComponent;
use helio_mats::host_rows::MaterialComponent;
use helio_mats::BINDLESS_MATERIAL_FEATURES;
use helio_mesh_api::{
    GpuInstanceData, ImpostorInstanceSource, ImpostorSourceBuffers, ImpostorSources,
    IMPOSTOR_FAR_VERTICES, IMPOSTOR_MAX_SLOTS, INSTANCE_FLAG_CASTS_SHADOW, INSTANCE_FLAG_IMPOSTOR,
    INSTANCE_FLAG_IMPOSTOR_ALONE, INSTANCE_FLAG_IMPOSTOR_READY,
};
use helio_mesh_host::{presets, MeshComponent, StaticObjectComponent};
use helio_pass_impostor::{
    with_impostors, AtlasSource, AtlasTexels, ImpostorFeature, ImpostorRuntime, ImpostorSettings,
};
use helio_presets::{AoQuality, AoSettings, Preset};
use wgpu::util::DeviceExt;

const SIZE: [u32; 2] = [320, 180];
/// The frame whose picture is read: the atlas is on the device, and the shadow
/// maps have their final size.
const FRAMES: u32 = 60;

/// A round crown of leaf cards, 2 m across, on a trunk.
fn tree(device: &wgpu::Device, queue: &wgpu::Queue) -> AtlasTexels {
    let (mut positions, mut normals, mut indices) = (Vec::new(), Vec::new(), Vec::new());
    let mut card = |centre: Vec3, a: Vec3, b: Vec3| {
        let base = positions.len() as u32;
        positions.extend([
            centre - a - b,
            centre + a - b,
            centre + a + b,
            centre - a + b,
        ]);
        normals.extend([a.cross(b).normalize(); 4]);
        indices.extend([0, 1, 2, 0, 2, 3].map(|corner: u32| base + corner));
    };
    const LEAVES: u32 = 260;
    for leaf in 0..LEAVES {
        // A golden spiral over the sphere, at three depths.
        let up = 1.0 - 2.0 * (leaf as f32 + 0.5) / LEAVES as f32;
        let turn = leaf as f32 * 2.399_963;
        let out = Vec3::new(turn.cos(), 0.0, turn.sin()) * (1.0 - up * up).sqrt() + Vec3::Y * up;
        let across = out.any_orthonormal_vector();
        let lean = (out + across * (0.6 * (turn * 3.0).sin())).normalize();
        let a = lean.any_orthonormal_vector() * 0.11;
        let reach = 1.0 - 0.15 * (leaf % 3) as f32;
        card(Vec3::Y * 2.0 + out * reach, a, lean.cross(a));
    }
    card(Vec3::Y * 0.6, Vec3::X * 0.08, Vec3::Y * 0.6);
    card(Vec3::Y * 0.6, Vec3::Z * 0.08, Vec3::Y * 0.6);
    let mesh = Mesh {
        positions: &positions,
        normals: &normals,
        uvs: &vec![Vec2::ZERO; positions.len()],
        tangents: &vec![Vec4::ZERO; positions.len()],
        colors: &[],
        indices: &indices,
        materials: &vec![0; indices.len() / 3],
    };
    let paint = Paint {
        colour: [0.25, 0.5, 0.15],
        hole: false,
    };
    let options = BakeOptions {
        resolution: 128,
        ..BakeOptions::default()
    };
    AtlasTexels::raw(&bake(device, queue, &mesh, &[paint], &options))
}

/// Offers two trees, as an owner of instances without an entity each does: the
/// near one drawn through the proxy box, the far one through the rectangle.
struct Trees(ImpostorSourceBuffers);

impl Trees {
    fn new(device: &wgpu::Device) -> Arc<Self> {
        let row = |at: Vec3, turn: f32| {
            let model = Mat4::from_rotation_translation(Quat::from_rotation_y(turn), at);
            let axis = |column: Vec4| [column.x, column.y, column.z, 0.0];
            let normal_mat = [axis(model.x_axis), axis(model.y_axis), axis(model.z_axis)];
            GpuInstanceData {
                model: model.to_cols_array(),
                normal_mat: bytemuck::cast(normal_mat),
                bounds: [at.x, at.y + 1.5, at.z, 1.8],
                prev_model: model.to_cols_array(),
                mesh_id: 0,
                material_id: 0,
                flags: INSTANCE_FLAG_IMPOSTOR
                    | INSTANCE_FLAG_IMPOSTOR_READY
                    | INSTANCE_FLAG_IMPOSTOR_ALONE,
                object_row: 0,
            }
        };
        let rows = [
            row(Vec3::new(1.4, 0.0, 0.5), 0.3),
            row(Vec3::new(-3.5, 0.0, -5.0), 1.9),
        ];
        // A band a tree, each with the draw of slot 0.
        let mut args = vec![[0u32; 4]; 2 * IMPOSTOR_MAX_SLOTS as usize];
        args[0] = [36, 1, 0, 0];
        args[IMPOSTOR_MAX_SLOTS as usize] = [IMPOSTOR_FAR_VERTICES, 1, 0, 1];
        let buffer = |contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("trees"),
                contents,
                usage,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        Arc::new(Self(ImpostorSourceBuffers {
            instances: buffer(bytemuck::cast_slice(&rows), storage),
            visible: buffer(bytemuck::cast_slice(&[0u32, 1]), storage),
            args: buffer(
                bytemuck::cast_slice(&args),
                storage | wgpu::BufferUsages::INDIRECT,
            ),
            slots: 1,
            bands: 2,
            near_bands: 1,
        }))
    }
}

impl ImpostorInstanceSource for Trees {
    fn buffers(&self) -> Option<ImpostorSourceBuffers> {
        Some(self.0.clone())
    }
}

/// Offers its trees to every graph.
struct TreeFeature(Arc<Trees>);

impl Feature for TreeFeature {
    fn id(&self) -> &'static str {
        "test.trees"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        let trees = Arc::clone(&self.0);
        registrar.prepare(Arc::new(move |env| {
            env.shared(ImpostorSources::default)
                .offer("test.trees", trees.clone());
        }));
    }
}

/// The meshes' host in small: says of every object that its geometry draws it.
/// The impostors' cull waits for that word.
struct Representation(wgpu::Buffer);

impl helio_core::SceneDerivation for Representation {
    fn name(&self) -> &'static str {
        "TestRepresentation"
    }

    fn derive(
        &mut self,
        _ctx: &helio_core::SceneDerivationContext<'_>,
        _encoder: &mut wgpu::CommandEncoder,
    ) -> helio_core::SceneDerivationOutput {
        let rows = helio_core::BufferHandle {
            buffer: self.0.clone(),
            epoch: 1,
            row_bytes: 4,
            content_generation: 1,
        };
        helio_core::SceneDerivationOutput {
            buffers: vec![(helio_mesh_api::CLASSIC_SUPPRESSED.key(), rows)],
            ..Default::default()
        }
    }
}

/// A box of half extent 1.
fn solid() -> (Vec<helio_mesh_api::PackedVertex>, Vec<u32>) {
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    let mut face = |n: Vec3, u: Vec3, v: Vec3| {
        let base = vertices.len() as u32;
        for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            vertices.push(helio_mesh_api::PackedVertex::from_components(
                (n + u * a + v * b).to_array(),
                n.to_array(),
                [(a + 1.0) * 0.5, (b + 1.0) * 0.5],
                u.to_array(),
                1.0,
            ));
        }
        indices.extend([0, 1, 2, 0, 2, 3].map(|corner: u32| base + corner));
    };
    for (n, u) in [(Vec3::X, Vec3::Y), (Vec3::Y, Vec3::Z), (Vec3::Z, Vec3::X)] {
        face(n, u, n.cross(u));
        face(-n, n.cross(u), u);
    }
    (vertices, indices)
}

fn populate(world: &mut pulsar_scenedb::World) {
    let mesh = world.spawn();
    let (vertices, indices) = solid();
    world.insert(mesh, MeshComponent { vertices, indices });
    let store = world.gpu_mirror().cloned().unwrap();
    let vertices = MeshComponent::vertices_gpu_handle(store.store(), mesh.index()).unwrap();
    let indices = MeshComponent::indices_gpu_handle(store.store(), mesh.index()).unwrap();
    // The ground, and a box that throws a shadow over it.
    for (half, turn, centre, color) in [
        ([20.0, 0.5, 20.0], 0.0, [0.0, -0.5, 0.0], [0.4, 0.4, 0.3]),
        ([0.8, 1.0, 0.8], 0.4, [-1.2, 1.0, 0.0], [0.2, 0.3, 0.8]),
    ] {
        let (half, centre) = (Vec3::from(half), Vec3::from(centre));
        let [r, g, b] = color;
        let material = helio_mats::MaterialRow::new([r, g, b, 1.0], 0.7, 0.0, [0.0; 3], 0.0);
        let class = material.material_class;
        let material_entity = world.spawn();
        world.insert(material_entity, MaterialComponent::from(material));
        let row = helio_mesh_api::StaticObjectRow::new(
            mesh.index(),
            mesh.generation().wrapping_add(1),
            material_entity.index(),
            material_entity.generation().wrapping_add(1),
            Mat4::from_scale_rotation_translation(half, Quat::from_rotation_y(turn), centre),
            [centre.x, centre.y, centre.z, half.length()],
            indices.count,
            indices.offset,
            vertices.offset as i32,
            class,
            0,
            INSTANCE_FLAG_CASTS_SHADOW,
        );
        let entity = world.spawn();
        world.insert(entity, StaticObjectComponent::from(row));
    }

    let sun = Vec3::new(0.5, -0.8, -0.35).normalize();
    for light in [
        helio_light_api::GpuLight {
            direction_outer: [sun.x, sun.y, sun.z, 0.0],
            color_intensity: [1.0, 0.95, 0.9, 3.0],
            shadow_index: 0,
            light_type: helio_light_api::LightType::Directional as u32,
            ..Default::default()
        },
        // Lights the sides that face the camera.
        helio_light_api::GpuLight {
            position_range: [0.0, 2.5, 5.0, 14.0],
            color_intensity: [1.0, 0.9, 0.8, 30.0],
            shadow_index: 0,
            light_type: helio_light_api::LightType::Point as u32,
            ..Default::default()
        },
    ] {
        let entity = world.spawn();
        world.insert(
            entity,
            LightComponent::from(helio_light_api::LightRow::from(light)),
        );
    }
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

/// Frame [`FRAMES`] of `preset`, with the trees where `atlas` has them drawn:
/// RGBA bytes, row by row, and the passes of the frame.
fn picture(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    preset: Preset,
    atlas: Option<&Arc<AtlasTexels>>,
) -> (Vec<u8>, Vec<&'static str>) {
    let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let scene = scene(device, queue);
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
    let runtime = ImpostorRuntime::default();
    let settings = ImpostorSettings {
        // Deferred's own, which Forward has none of.
        traced_shadows: false,
        ..ImpostorSettings::default()
    };
    let config = with_impostors(config, &runtime, settings);
    let mut extra = FeatureSet::new().with(ImpostorFeature);
    if let Some(atlas) = atlas {
        let slot = runtime.insert(1, AtlasSource::new(1, Arc::clone(atlas)));
        assert_eq!(slot, Some(0), "the slot the trees are listed under");
        extra = extra.with(TreeFeature(Trees::new(device)));
    }
    let mut renderer = RendererBuilder::new(
        config.clone(),
        scene.world.gpu_mirror().cloned().expect("mirror"),
    )
    .with_pass_build_context(Box::new(move |ctx| {
        presets::with(preset, &extra).build(ctx)
    }))
    .with_scene_derivation(Box::new(Representation(device.create_buffer(
        &wgpu::BufferDescriptor {
            label: Some("representation"),
            size: 1024,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        },
    ))))
    .with_external_device()
    .build(
        Arc::clone(device),
        Arc::clone(queue),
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
        Vec3::new(0.0, 2.2, 7.0),
        Vec3::new(0.2, 0.9, 0.0),
        Vec3::Y,
        0.9,
        width as f32 / height as f32,
        0.1,
        200.0,
    );
    let begun = std::time::Instant::now();
    for _ in 0..FRAMES {
        // The pipelines compile off the frame: without a wait, how many are
        // ready at a frame is the machine's speed.
        while helio_core::compile::in_flight() > 0 {
            assert!(begun.elapsed().as_secs() < 270, "still compiling");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        renderer.render(&camera, &view).expect("frame");
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }
    if let Some(error) = pollster::block_on(errors.pop()) {
        panic!("{preset:?}: {error}");
    }
    if let helio::PipelineStatus::Invalid {
        reason, details, ..
    } = renderer.pipeline_status()
    {
        panic!("{preset:?}: {reason}: {}", details.join("\n"));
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
    let bytes: Vec<u8> = rows
        .flat_map(|line| &line[..row as usize])
        .copied()
        .collect();
    // A pipeline that did not build draws black, like any other.
    let lit = bytes.chunks(4).filter(|p| p[..3].iter().any(|&c| c > 16));
    assert!(lit.count() * 8 > bytes.len(), "{preset:?} drew nothing");
    (bytes, renderer.graph_members())
}

fn keep(name: &str, picture: &[u8]) {
    let Some(folder) = std::env::var_os("FORWARD_PICTURES") else {
        return;
    };
    let mut ppm = format!("P6 {} {} 255\n", SIZE[0], SIZE[1]).into_bytes();
    ppm.extend(picture.chunks(4).flat_map(|pixel| &pixel[..3]));
    std::fs::write(std::path::Path::new(&folder).join(name), ppm).expect("picture");
}

fn mean_difference(a: &[u8], b: &[u8]) -> f64 {
    let off = a.iter().zip(b).map(|(a, b)| f64::from(a.abs_diff(*b)));
    off.sum::<f64>() / a.len() as f64
}

/// The two pictures differ by rounding.
fn assert_alike(a: &[u8], b: &[u8]) {
    let off: Vec<u8> = a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).collect();
    let mean = mean_difference(a, b);
    let far = off.chunks(4).filter(|p| p.iter().any(|d| *d > 8)).count();
    let share = far as f64 / (off.len() / 4) as f64;
    eprintln!("mean difference {mean:.3} of 255, {share:.4} of the pixels off by over 8");
    assert!(
        mean < 0.25 && share < 0.002,
        "mean {mean:.3}, share {share:.4}"
    );
}

#[test]
fn forward_draws_deferreds_trees_without_a_gbuffer() {
    let Some((device, queue)) = common::device() else {
        return;
    };
    if !device.features().contains(BINDLESS_MATERIAL_FEATURES) {
        common::skipped("no bindless materials");
        return;
    }
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let atlas = Arc::new(tree(&device, &queue));
    let picture = |preset, trees: bool| picture(&device, &queue, preset, trees.then_some(&atlas));

    let (deferred, passes) = picture(Preset::DeferredFxaa, true);
    keep("deferred_impostors.ppm", &deferred);
    assert!(passes.contains(&"ImpostorGBuffer"), "{passes:?}");
    assert!(!passes.contains(&"ImpostorForward"), "{passes:?}");
    let (forward, passes) = picture(Preset::Forward, true);
    keep("forward_impostors.ppm", &forward);
    for own in ["ImpostorCull", "ImpostorForward", "ForwardLit"] {
        assert!(passes.contains(&own), "{own}: {passes:?}");
    }
    for of_the_gbuffer in [
        "GBufferClear",
        "GBuffer",
        "ImpostorGBuffer",
        "ForwardResolve",
    ] {
        assert!(!passes.contains(&of_the_gbuffer), "{passes:?}");
    }
    let (bare, passes) = picture(Preset::Forward, false);
    assert!(!passes.contains(&"ImpostorForward"), "{passes:?}");
    let changed = mean_difference(&forward, &bare);
    assert!(changed > 1.0, "the trees change {changed:.3} of 255");
    assert_alike(&deferred, &forward);
}
