//! Which shadow faces the atlas visits when movable casters come and go, and
//! how: a face that only may be dirty draws its movable casters alone, a lamp's
//! cached static layer is opened only when its static casters are drawn too, and
//! without a GPU draw count a new caster still gets its shadow.
//! They return without checking when there is no GPU, or none with the feature.

use meshes_examples::v3_demo_common;

use glam::{Mat4, Vec3};
use helio::{Camera, Movability, Renderer, RendererBuilder, RendererConfig};
use helio_light_api::{ShadowFaceMode, SHADOW_ATLAS_TARGET, SHADOW_ATLAS_WORK, SHADOW_VIEWS};
use pulsar_scenedb::{Entity, SceneDb};
use std::sync::Arc;
use v3_demo_common::*;

const SIZE: u32 = 64;
/// The static layer's bit of a face's dirty word.
const STATIC_BIT: u32 = 2;

/// A white ground under a shadowed spot light off to the left, seen from above,
/// with a second lamp beside it.
struct Stage {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    scene: SceneDb,
    renderer: Renderer,
    camera: Camera,
    target: wgpu::Texture,
    white: Entity,
    cube: Entity,
    spot: Entity,
}

fn spot(height: f32) -> helio_light_api::GpuLight {
    let mut light = spot_light(
        [-4.0, height, 0.0],
        Vec3::new(4.0, -6.0, 0.0).normalize().to_array(),
        [1.0; 3],
        120.0,
        30.0,
        0.6,
        0.9,
    );
    light.shadow_index = SHADOW_BASES[0];
    light
}

impl Stage {
    /// `None`, with the reason printed, where the test cannot run.
    fn new(gpu_draw_count: bool) -> Option<Self> {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("skipping: no GPU adapter available");
            return None;
        };
        let counted = wgpu::Features::MULTI_DRAW_INDIRECT_COUNT;
        if gpu_draw_count && !adapter.features().contains(counted) {
            eprintln!("skipping: the GPU has no indirect draw count");
            return None;
        }
        let mut features = adapter.features() - wgpu::Features::EXPERIMENTAL_RAY_QUERY;
        if !gpu_draw_count {
            features.remove(counted);
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: helio::required_wgpu_features(features),
            required_limits: helio::required_wgpu_limits(adapter.limits()),
            experimental_features: helio::required_experimental_features(adapter.features()),
            ..Default::default()
        }))
        .expect("device");
        let (device, queue) = (Arc::new(device), Arc::new(queue));

        let mut scene = new_scene_db_with_gpu_mirror(&device, &queue);
        let world = &mut scene.world;
        let white = spawn_material(world, make_material([1.0; 4], 1.0, 0.0, [0.0; 3], 0.0));
        let ground = spawn_mesh(world, plane_mesh([0.0; 3], 8.0));
        spawn_object(world, ground, white, Mat4::IDENTITY, 12.0).unwrap();
        let cube = spawn_mesh(world, cube_mesh([0.0; 3], 0.5));
        let spot = spawn_light(world, spot(6.0));
        // Too weak to brighten the shadow the pictures are judged by.
        let mut lamp = point_light([3.0, 3.0, 3.0], [1.0; 3], 0.01, 10.0);
        lamp.shadow_index = SHADOW_BASES[1];
        spawn_light(world, lamp);

        let format = wgpu::TextureFormat::Rgba8Unorm;
        let mut renderer = RendererBuilder::new(
            RendererConfig::new(SIZE, SIZE, format).with_render_scale(1.0),
            scene_db_handle(&scene),
        )
        .with_external_device()
        .with_pass_build_context(Box::new(helio_mesh_host::presets::deferred))
        .build(device.clone(), queue.clone(), SIZE, SIZE, format);
        renderer.set_clear_color([0.0, 0.0, 0.0, 1.0]);
        renderer.set_feature_live(helio::AmbientLight {
            color: [0.0; 3],
            intensity: 0.0,
        });
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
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
        // Straight down at the ground, +Z up the image.
        let camera = Camera::perspective_look_at(
            Vec3::new(0.0, 10.0, 0.0),
            Vec3::ZERO,
            Vec3::Z,
            std::f32::consts::FRAC_PI_4,
            1.0,
            0.1,
            100.0,
        );
        Some(Self {
            device,
            queue,
            scene,
            renderer,
            camera,
            target,
            white,
            cube,
            spot,
        })
    }

    /// A movable box above the origin, moved along Z by `z`.
    fn spawn_caster(&mut self, z: f32) -> Entity {
        spawn_object_with_movability(
            &mut self.scene.world,
            self.cube,
            self.white,
            Mat4::from_translation(Vec3::new(0.0, 1.5, z)),
            0.9,
            Some(Movability::Movable),
        )
        .unwrap()
    }

    fn frame(&mut self) {
        flush_scene_db(&self.scene, &self.queue);
        let view = self.target.create_view(&Default::default());
        self.renderer.render(&self.camera, &view).unwrap();
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
    }

    fn settle(&mut self) {
        let device = Arc::clone(&self.device);
        settle(&device, 12, || self.frame());
    }

    /// `count` words of `buffer`, from byte `offset` on.
    fn words(&self, buffer: &wgpu::Buffer, offset: u64, count: u64) -> Vec<u32> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: count * 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, offset, &staging, 0, count * 4);
        self.queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let bytes = staging.slice(..).get_mapped_range().unwrap().to_vec();
        let words = bytes.as_chunks::<4>().0;
        words.iter().map(|&word| u32::from_le_bytes(word)).collect()
    }

    /// The brightness of the ground where the box's shadow falls: right of the
    /// box, which is left in the image.
    fn ground(&self) -> u32 {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (SIZE * SIZE * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            self.target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(SIZE * 4),
                    rows_per_image: None,
                },
            },
            self.target.size(),
        );
        self.queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let pixels = staging.slice(..).get_mapped_range().unwrap().to_vec();
        let i = (((SIZE / 2) * SIZE + SIZE * 5 / 16) * 4) as usize;
        pixels[i..i + 3].iter().map(|&c| u32::from(c)).sum()
    }
}

/// The draws follow a caster count read back frames late there. A face drawn
/// with the old count must not count as drawn: the caster rests, so nothing
/// would dirty the face again.
#[test]
fn a_resting_caster_gets_its_shadow_without_a_gpu_draw_count() {
    let Some(mut stage) = Stage::new(false) else {
        return;
    };
    stage.settle();
    let lit = stage.ground();
    assert!(lit > 100, "the ground is not lit to begin with: {lit}");
    // The first round also compiles the pipelines movable casters need.
    for round in 0..3 {
        let caster = stage.spawn_caster(0.0);
        stage.settle();
        let shadowed = stage.ground();
        assert!(
            shadowed * 3 < lit,
            "round {round}: the caster has no shadow: {shadowed} (lit {lit})"
        );
        stage.scene.world.despawn(caster);
        stage.settle();
        let after = stage.ground();
        assert!(
            after * 10 > lit * 9,
            "round {round}: the removed caster's shadow stays: {after} (lit {lit})"
        );
    }
}

/// The frame a movable caster appears in visits every face, but opens no static
/// layer, redraws no glass and spends none of the atlas's budget.
#[test]
fn a_new_movable_caster_costs_no_static_shadow_work() {
    let Some(mut stage) = Stage::new(true) else {
        return;
    };
    stage.settle();
    // Compiles the pipelines movable casters need.
    let first = stage.spawn_caster(0.0);
    stage.settle();
    stage.scene.world.despawn(first);
    stage.settle();

    stage.spawn_caster(0.0);
    stage.frame();
    let atlas = stage
        .renderer
        .offered(SHADOW_ATLAS_TARGET)
        .expect("the shadow atlas");
    assert!(!atlas.selected.is_empty(), "no face was visited");
    assert!(
        atlas
            .selected
            .iter()
            .all(|visit| visit.mode == ShadowFaceMode::Held && !visit.static_dirty),
        "a face opened its static layer: {:?}",
        atlas.selected
    );
    assert!(!atlas.static_work);
    assert_eq!(atlas.static_jobs, 0);
    let work = stage
        .renderer
        .offered(SHADOW_ATLAS_WORK)
        .expect("the atlas's work")
        .last();
    assert_eq!(work, (0, 0), "the visits were charged to the budget");
}

/// The sun over a resting camera: a new movable caster's shadow is drawn over
/// the cascades' cached static layer, and the cascade splits the shaders read
/// are the frame's own once the view rests again.
#[test]
fn a_movable_caster_under_the_sun_leaves_the_resting_cascades_static_layer() {
    let Some(mut stage) = Stage::new(true) else {
        return;
    };
    stage.renderer.set_jitter_enabled(false);
    // Off to the left and up, as the lamp it replaces.
    let mut sun = directional_light(
        Vec3::new(5.0, -6.0, 0.0).normalize().to_array(),
        [1.0; 3],
        3.0,
    );
    sun.shadow_index = SHADOW_BASES[2];
    stage.scene.world.despawn(stage.spot);
    spawn_light(&mut stage.scene.world, sun);
    stage.settle();
    // Compiles the pipelines movable casters need.
    let first = stage.spawn_caster(0.0);
    stage.settle();
    stage.scene.world.despawn(first);
    stage.settle();
    let lit = stage.ground();
    assert!(lit > 100, "the ground is not lit to begin with: {lit}");

    let sun_slot = |stage: &Stage| {
        let views = stage
            .renderer
            .offered(SHADOW_VIEWS)
            .expect("the shadow views");
        let residency = views.residency.clone().expect("the residency");
        let slot = residency
            .residents
            .iter()
            .position(|r| r.owner != 0 && r.light_type == 0 && r.tiles[0].size > 0);
        (views, slot.expect("the sun has cascades"))
    };
    let (_, slot) = sun_slot(&stage);
    stage.spawn_caster(0.0);
    stage.frame();
    let atlas = stage
        .renderer
        .offered(SHADOW_ATLAS_TARGET)
        .expect("the shadow atlas");
    let cascades: Vec<_> = atlas
        .selected
        .iter()
        .filter(|visit| visit.face / 6 == slot)
        .collect();
    assert_eq!(cascades.len(), 4, "every cascade is visited at once");
    assert!(
        cascades
            .iter()
            .all(|visit| visit.mode == ShadowFaceMode::Held),
        "a resting cascade opened its static layer: {cascades:?}"
    );
    stage.settle();
    let shadowed = stage.ground();
    assert!(
        shadowed * 3 < lit,
        "the caster has no shadow under the sun: {shadowed} (lit {lit})"
    );
    let (views, slot) = sun_slot(&stage);
    let desired = views.desired_matrices.as_ref().expect("this frame's views");
    // Face 4 of a sun holds the four splits.
    let row = (slot as u64 * 6 + 4) * 96;
    assert_eq!(
        stage.words(&views.shadow_matrices, row, 4),
        stage.words(desired, row, 4),
        "the shaders read stale cascade splits"
    );
}

/// Mesh sets list their static casters on the CPU, for the lamps' faces
/// known to be stale. A face whose static layer is opened without that loses
/// them, so no such face may be opened, whatever else the frame does.
#[test]
fn a_moving_lamps_static_layer_is_opened_only_when_its_casters_are_listed() {
    let Some(mut stage) = Stage::new(true) else {
        return;
    };
    stage.settle();
    let mut opened = 0;
    for step in 0..24 {
        // The lamp moves, rests and moves again, while objects keep coming.
        if step % 8 < 5 {
            let light = spot(6.0 + step as f32 * 0.02);
            update_light(&mut stage.scene.world, stage.spot, light);
        }
        stage.spawn_caster(step as f32 * 0.1 - 1.2);
        stage.frame();
        let atlas = stage
            .renderer
            .offered(SHADOW_ATLAS_TARGET)
            .expect("the shadow atlas");
        let residency = stage
            .renderer
            .offered(SHADOW_VIEWS)
            .and_then(|views| views.residency.clone())
            .expect("the shadow views");
        for visit in atlas.selected.iter() {
            if visit.mode != ShadowFaceMode::InPlace
                || residency.residents[visit.face / 6].light_type == 0
            {
                continue;
            }
            assert!(
                visit.static_dirty || atlas.pending_bits[visit.face] & STATIC_BIT != 0,
                "step {step}: face {} is redrawn without its listed casters",
                visit.face
            );
            opened += 1;
        }
    }
    assert!(opened > 0, "the moved lamp's faces were never redrawn");
}
