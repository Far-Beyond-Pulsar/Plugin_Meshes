//! The static casters culled to each shadow face (`caster_cull`) draw the same
//! depth as the whole caster list. The same scene and camera path run through
//! the default graph on two devices: one with a GPU draw count, where faces are
//! culled, and one without, where every face draws the whole list (the pass's
//! own path for such devices). The cached static atlas must then be equal bit
//! for bit in every resident tile.
//!
//! A static layer redrawn over several frames (`spread`, for faces whose
//! casters exceed the triangle budget) must likewise leave the depth, and the
//! matrices, of a face redrawn whole.

use std::sync::Arc;

use glam::{Mat4, Quat, Vec3};
use helio::{required_wgpu_limits, Camera, Renderer, RendererBuilder, RendererConfig};
use helio_light_host::LightComponent;
use helio_mats::host_rows::MaterialComponent;
use helio_mats::BINDLESS_MATERIAL_FEATURES;
use helio_mesh_host::{MeshComponent, StaticObjectComponent};

const CASTERS: usize = 1500;
/// Boxes among them that are movable: the dynamic layer's casters.
const MOVABLES: usize = 40;
/// The output. Small, as nothing here reads the picture: the frame is drawn for
/// its shadow atlas, and the sun's cascades follow only the nearest and the
/// farthest distance seen in it.
const SIZE: [u32; 2] = [160, 90];
/// Frames in a row in which neither the shadow views nor the atlas did anything
/// before they count as at rest: longer than anything they wait for (a deferred
/// residency solve runs within 8 frames, and is read back a few later).
const QUIET: u32 = 20;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next()
    }
}

struct Side {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    // Owns the rows the renderer's mirror reads.
    _scene: pulsar_scenedb::SceneDb,
    renderer: Renderer,
    target: wgpu::TextureView,
    /// Reads a tile of an atlas (`tile_depth`).
    depth_reader: wgpu::ComputePipeline,
    /// Reads the published matrices (`published`).
    matrix_reader: wgpu::ComputePipeline,
    /// Faces culled, and culled faces that kept fewer draws than there are
    /// casters, summed over the frames.
    culled: (usize, usize),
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
    StaticObjectComponent::register_gpu_columns_growable(&store, 4096, device);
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

/// A ground slab and boxes of random size, pose and height spread far past
/// every cascade, so most faces see only a part: some straddle their planes,
/// some are behind a face's near plane or beyond its far one.
fn populate(world: &mut pulsar_scenedb::World) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for axis in 0..3 {
        for sign in [-1.0f32, 1.0] {
            let n = Vec3::from_array(std::array::from_fn(|k| if k == axis { sign } else { 0.0 }));
            let u = Vec3::from_array(std::array::from_fn(|k| f32::from(k == (axis + 1) % 3)));
            let v = Vec3::from_array(std::array::from_fn(|k| f32::from(k == (axis + 2) % 3)));
            let (u, v) = if sign > 0.0 { (u, v) } else { (v, u) };
            let base = vertices.len() as u32;
            for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let p = n + u * a + v * b;
                vertices.push(helio_mesh_api::PackedVertex::from_components(
                    p.to_array(),
                    n.to_array(),
                    [(a + 1.0) * 0.5, (b + 1.0) * 0.5],
                    u.to_array(),
                    1.0,
                ));
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
    let mesh = world.spawn();
    world.insert(mesh, MeshComponent { vertices, indices });
    let material = world.spawn();
    let row = MaterialComponent::from(helio_mats::MaterialRow::new(
        [0.7, 0.7, 0.7, 1.0],
        0.8,
        0.0,
        [0.0; 3],
        0.0,
    ));
    world.insert(material, row);
    let store = world.gpu_mirror().cloned().unwrap();
    let vertex_range = MeshComponent::vertices_gpu_handle(store.store(), mesh.index()).unwrap();
    let index_range = MeshComponent::indices_gpu_handle(store.store(), mesh.index()).unwrap();
    let mut spawn = |centre: Vec3, half: Vec3, turn: Quat, flags: u32| {
        let object = StaticObjectComponent::from(helio_mesh_api::StaticObjectRow::new(
            mesh.index(),
            mesh.generation().wrapping_add(1),
            material.index(),
            material.generation().wrapping_add(1),
            Mat4::from_scale_rotation_translation(half, turn, centre),
            // The tight sphere of the box: a cull that rejects a caster the
            // face can see changes depth.
            [centre.x, centre.y, centre.z, half.length()],
            index_range.count,
            index_range.offset,
            vertex_range.offset as i32,
            row.material_class,
            0,
            flags,
        ));
        let entity = world.spawn();
        world.insert(entity, object);
    };
    spawn(
        Vec3::new(0.0, -0.5, 0.0),
        Vec3::new(120.0, 0.5, 120.0),
        Quat::IDENTITY,
        0,
    );
    let mut rng = Rng(0x5eed);
    for _ in 0..CASTERS {
        let centre = Vec3::new(
            rng.range(-150.0, 150.0),
            rng.range(0.0, 25.0),
            rng.range(-150.0, 150.0),
        );
        let half = Vec3::new(
            rng.range(0.1, 2.5),
            rng.range(0.1, 4.0),
            rng.range(0.1, 2.5),
        );
        let turn = Quat::from_euler(
            glam::EulerRot::XYZ,
            rng.range(-1.0, 1.0),
            rng.range(0.0, 6.0),
            rng.range(-1.0, 1.0),
        );
        spawn(centre, half, turn, 0);
    }
    for _ in 0..MOVABLES {
        let centre = Vec3::new(
            rng.range(-60.0, 60.0),
            rng.range(1.0, 10.0),
            rng.range(-60.0, 60.0),
        );
        spawn(
            centre,
            Vec3::splat(rng.range(0.5, 2.0)),
            Quat::IDENTITY,
            helio_mesh_api::INSTANCE_FLAG_MOVABLE | helio_mesh_api::INSTANCE_FLAG_CASTS_SHADOW,
        );
    }
    let sun = Vec3::new(0.4, -0.7, 0.3).normalize();
    let mut light = |row: helio_light_api::GpuLight| {
        let entity = world.spawn();
        world.insert(
            entity,
            LightComponent::from(helio_light_api::LightRow::from(row)),
        );
    };
    light(helio_light_api::GpuLight {
        direction_outer: [sun.x, sun.y, sun.z, 0.0],
        shadow_index: 0,
        light_type: helio_light_api::LightType::Directional as u32,
        ..Default::default()
    });
    // Perspective faces: cube faces of two point lights among the casters.
    for x in [-6.0f32, 14.0] {
        light(helio_light_api::GpuLight {
            position_range: [x, 6.0, 3.0, 40.0],
            color_intensity: [1.0, 1.0, 1.0, 500.0],
            shadow_index: 0,
            light_type: helio_light_api::LightType::Point as u32,
            ..Default::default()
        });
    }
}

const DEPTH_READER: &str = "
@group(0) @binding(0) var atlas: texture_depth_2d_array;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@group(0) @binding(2) var<uniform> tile: vec4u;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3u) {
    if g.x >= tile.z || g.y >= tile.z { return; }
    out[g.y * tile.z + g.x] = bitcast<u32>(textureLoad(atlas, tile.xy + g.xy, 0, 0));
}
";

const MATRIX_READER: &str = "
@group(0) @binding(0) var<storage, read> rows: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
    if g.x < arrayLength(&out) { out[g.x] = rows[g.x]; }
}
";

fn reader(device: &wgpu::Device, source: &str) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    })
}

async fn side(adapter: &wgpu::Adapter, features: wgpu::Features, triangles: u32) -> Side {
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            required_features: features,
            required_limits: required_wgpu_limits(adapter.limits()),
            ..Default::default()
        })
        .await
        .expect("device");
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let scene = scene(&device, &queue);
    let mut config = RendererConfig::new(SIZE[0], SIZE[1], wgpu::TextureFormat::Rgba8Unorm);
    let mut shadows = helio_light_api::ShadowSettings::default();
    shadows.budget.static_triangles_per_frame = triangles;
    // Tiles of half the default side, with a quarter of the atlas and of the
    // texels a frame redraws: as many faces fit, and are redrawn a frame, as by
    // default.
    shadows.budget.max_resolution = 512;
    shadows.budget.memory_bytes /= 4;
    shadows.budget.update_texels_per_frame /= 4;
    config.features.insert(shadows);
    let mut renderer = RendererBuilder::new(
        config.clone(),
        scene.world.gpu_mirror().cloned().expect("mirror"),
    )
    .with_pass_build_context(Box::new(helio_mesh_host::presets::deferred))
    .with_external_device()
    .build(
        Arc::clone(&device),
        Arc::clone(&queue),
        config.width,
        config.height,
        config.surface_format,
    );
    // A still camera is at rest only if no frame moves it by a part of a pixel.
    renderer.set_jitter_enabled(false);
    let target = device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: config.surface_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default());
    let depth_reader = reader(&device, DEPTH_READER);
    let matrix_reader = reader(&device, MATRIX_READER);
    Side {
        device,
        queue,
        _scene: scene,
        renderer,
        target,
        depth_reader,
        matrix_reader,
        culled: (0, 0),
    }
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> Vec<u32> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: buffer.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = staging.slice(..).get_mapped_range().expect("range");
    bytemuck::cast_slice(&mapped).to_vec()
}

/// The depth bits of `tile` (`x`, `y`, `size`) of the static atlas, or of the
/// dynamic one.
fn tile_depth(side: &mut Side, [x, y, size]: [u32; 3], movables: bool) -> Vec<u32> {
    let device = &side.device;
    let atlas = side
        .renderer
        .view_of(match movables {
            true => helio_light_api::SHADOW_ATLAS,
            false => helio_light_api::STATIC_SHADOW_ATLAS,
        })
        .expect("atlas");
    let tile = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    side.queue
        .write_buffer(&tile, 0, bytemuck::cast_slice(&[x, y, size, 0]));
    let pipeline = &side.depth_reader;
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(size * size) * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(atlas),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: out.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: tile.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(size.div_ceil(8), size.div_ceil(8), 1);
    }
    side.queue.submit([encoder.finish()]);
    read(device, &side.queue, &out)
}

fn frame(side: &mut Side, camera: &Camera) {
    side.renderer.render(camera, &side.target).expect("frame");
    side.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let counts = side
        .renderer
        .offered(helio_pass_shadow::CASTER_CULL)
        .and_then(|report| report.last())
        .filter(|(faces, _)| !faces.is_empty())
        .map(|(faces, counts)| (faces.len(), counts));
    if let Some((faces, counts)) = counts {
        let kept = read(&side.device, &side.queue, &counts);
        side.culled.0 += faces;
        side.culled.1 += kept[..faces]
            .iter()
            .filter(|&&kept| kept > 0 && (kept as usize) < CASTERS)
            .count();
    }
}

/// What each shadow caster has of the atlas, and how far its maps are faded in,
/// if the atlas redrew nothing in the last frame: nothing in place and no slice
/// of a redraw spread over frames.
fn idle(side: &Side) -> Option<Vec<(u32, u32, u32, [helio_light_api::ShadowTile; 6])>> {
    let atlas = side
        .renderer
        .offered(helio_light_api::SHADOW_ATLAS_TARGET)?;
    let redrawn = |face: &helio_light_api::ShadowFaceService| {
        face.mode == helio_light_api::ShadowFaceMode::InPlace
    };
    if atlas.spread.is_some() || atlas.selected.iter().any(redrawn) {
        return None;
    }
    let residency = side
        .renderer
        .offered(helio_light_api::SHADOW_VIEWS)?
        .residency
        .clone()?;
    let held = residency.residents.iter();
    Some(
        held.map(|r| (r.owner, r.target, r.strength.to_bits(), r.tiles))
            .collect(),
    )
}

/// Draws both sides from `camera`, frame by frame together, until they have
/// been at rest for [`QUIET`] frames: at least `least` frames and at most `most`.
/// What must hold at rest is the caller's to check: this gives up quietly.
fn settle(a: &mut Side, b: &mut Side, camera: &Camera, least: u32, most: u32) {
    let mut held = None;
    let mut quiet = 0;
    for drawn in 1..=most {
        frame(a, camera);
        frame(b, camera);
        let now = idle(a).zip(idle(b));
        quiet = if now.is_some() && now == held {
            quiet + 1
        } else {
            0
        };
        held = now;
        if quiet >= QUIET && drawn >= least {
            eprintln!("at rest after {drawn} frames");
            return;
        }
    }
    eprintln!("not seen at rest in {most} frames");
}

fn camera(step: u32) -> Camera {
    let t = step as f32;
    let eye = Vec3::new(-30.0 + t * 0.9, 7.0, 25.0 - t * 0.35);
    let ahead = Vec3::new((t * 0.03).sin(), -0.2, -1.0);
    Camera::perspective_look_at(eye, eye + ahead, Vec3::Y, 1.1, 16.0 / 9.0, 0.1, 300.0)
}

fn tiles(side: &mut Side) -> Vec<(usize, [u32; 3])> {
    side.renderer
        .offered(helio_light_api::SHADOW_VIEWS)
        .and_then(|views| views.residency.clone())
        .expect("shadow matrices")
        .residents
        .iter()
        .enumerate()
        .filter(|(_, r)| r.owner != 0)
        .flat_map(|(slot, r)| {
            r.tiles
                .iter()
                .enumerate()
                .filter(|(_, t)| t.size > 0)
                .map(move |(f, t)| (slot * 6 + f, [t.x, t.y, t.size]))
        })
        .collect()
}

/// The published matrix of every face of `faces`, as bits.
fn published(side: &mut Side, faces: &[(usize, [u32; 3])]) -> Vec<Vec<u32>> {
    let buffer = side
        .renderer
        .offered(helio_light_api::SHADOW_VIEWS)
        .expect("shadow matrices")
        .shadow_matrices
        .clone();
    let device = &side.device;
    let pipeline = &side.matrix_reader;
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: buffer.size(),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: out.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups((buffer.size() as u32 / 4).div_ceil(64), 1, 1);
    }
    side.queue.submit([encoder.finish()]);
    let rows = read(device, &side.queue, &out);
    faces
        .iter()
        .map(|&(face, _)| rows[face * 24..face * 24 + 16].to_vec())
        .collect()
}

fn compare(culled: &mut Side, whole: &mut Side, when: &str) {
    let faces = tiles(culled);
    assert_eq!(
        faces,
        tiles(whole),
        "{when}: the two runs placed faces differently"
    );
    // The sun's cascades and, wherever the camera is, at least one cube light.
    assert!(
        faces.len() >= 10,
        "{when}: only {} faces resident",
        faces.len()
    );
    let mut drawn = 0usize;
    let mut wrong = Vec::new();
    for (face, tile) in faces {
        let a = tile_depth(culled, tile, false);
        let b = tile_depth(whole, tile, false);
        drawn += b.iter().filter(|&&d| d != 1.0f32.to_bits()).count();
        let differ = a.iter().zip(&b).filter(|(a, b)| a != b).count();
        if differ > 0 {
            wrong.push((face, tile[2], differ));
        }
    }
    assert!(drawn > 10_000, "{when}: {drawn} texels hold a caster");
    assert!(
        wrong.is_empty(),
        "{when}: culled faces differ from the whole list (face, tile, texels): {wrong:?}"
    );
    eprintln!("{when}: equal, {drawn} caster texels");
}

#[test]
fn a_face_drawn_from_its_culled_list_has_the_depth_of_the_whole_list() {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .expect("GPU required");
        let counted = wgpu::Features::MULTI_DRAW_INDIRECT_COUNT;
        if !adapter.features().contains(counted) {
            eprintln!("GPU_VALIDATION_SKIPPED_NO_INDIRECT_COUNT: caster cull");
            return;
        }
        let features = wgpu::Features::INDIRECT_FIRST_INSTANCE | BINDLESS_MATERIAL_FEATURES;
        let mut culled = side(&adapter, features | counted, 0).await;
        let mut whole = side(&adapter, features, 0).await;
        // Every face built once from a still camera.
        settle(&mut culled, &mut whole, &camera(0), 60, 60);
        compare(&mut culled, &mut whole, "first build");
        let built = culled.culled;
        // The cascades follow the camera: faces the GPU finds moved are redrawn
        // through the dirty-bit gate. Compared at rest after each leg.
        for leg in 0..3u32 {
            for step in leg * 25..(leg + 1) * 25 {
                frame(&mut culled, &camera(step + 1));
                frame(&mut whole, &camera(step + 1));
            }
            settle(&mut culled, &mut whole, &camera((leg + 1) * 25), 0, 60);
            compare(&mut culled, &mut whole, &format!("after leg {leg}"));
        }
        assert!(built.0 >= 16, "faces culled while building: {built:?}");
        assert!(culled.culled.0 > built.0, "no face culled while moving");
        // Lists that dropped casters and still drew some: without them the
        // equality above would say nothing about the cull.
        assert!(
            culled.culled.1 >= 40,
            "hardly a face drew a partial list: {:?}",
            culled.culled
        );
        assert_eq!(whole.culled, (0, 0));
        eprintln!("faces culled, with a partial list: {:?}", culled.culled);
    });
}

/// Static and dynamic depth and the published matrices of every resident face
/// of both runs, bit for bit.
fn compare_all(spread: &mut Side, whole: &mut Side, when: &str) {
    compare(spread, whole, when);
    let faces = tiles(whole);
    let (a, b) = (published(spread, &faces), published(whole, &faces));
    let mut movable = 0usize;
    for (i, &(face, tile)) in faces.iter().enumerate() {
        assert_eq!(a[i], b[i], "{when}: face {face} published another matrix");
        let (a, b) = (
            tile_depth(spread, tile, true),
            tile_depth(whole, tile, true),
        );
        movable += b.iter().filter(|&&d| d != 1.0f32.to_bits()).count();
        assert!(a == b, "{when}: face {face}: the dynamic layers differ");
    }
    assert!(
        movable > 100,
        "{when}: {movable} texels hold a movable caster"
    );
}

#[test]
fn a_redraw_spread_over_frames_has_the_depth_of_a_whole_one() {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .expect("GPU required");
        let counted = wgpu::Features::MULTI_DRAW_INDIRECT_COUNT;
        if !adapter.features().contains(counted) {
            eprintln!("GPU_VALIDATION_SKIPPED_NO_INDIRECT_COUNT: spread shadow redraw");
            return;
        }
        let features =
            wgpu::Features::INDIRECT_FIRST_INSTANCE | BINDLESS_MATERIAL_FEATURES | counted;
        // A budget a face of a few hundred boxes already exceeds.
        let mut spread = side(&adapter, features, 8_000).await;
        let mut whole = side(&adapter, features, 0).await;
        let spreading = |side: &mut Side| {
            side.renderer
                .offered(helio_light_api::SHADOW_ATLAS_TARGET)
                .and_then(|atlas| atlas.spread.map(|job| (job.face, job.next, job.slices)))
        };
        settle(&mut spread, &mut whole, &camera(0), 60, 200);
        compare_all(&mut spread, &mut whole, "first build");
        let mut longest = 0;
        for leg in 0..3u32 {
            // What every face shows before the camera moves on.
            let faces = tiles(&mut spread);
            let matrices = published(&mut spread, &faces);
            let depths: Vec<_> = faces
                .iter()
                .map(|&(_, tile)| tile_depth(&mut spread, tile, false))
                .collect();
            let moving: Vec<_> = faces
                .iter()
                .map(|&(_, tile)| tile_depth(&mut spread, tile, true))
                .collect();
            // A jump: every cascade moves at once. The first redraw's face
            // keeps its old shadow, matrix and depth, until it is swapped.
            let to = camera((leg + 1) * 25);
            let mut watched = None;
            for _ in 0..100 {
                frame(&mut spread, &to);
                frame(&mut whole, &to);
                let Some((face, next, slices)) = spreading(&mut spread) else {
                    if watched.is_some() {
                        break;
                    }
                    continue;
                };
                longest = longest.max(slices);
                if watched.is_some_and(|w| w != face) {
                    break;
                }
                watched = Some(face);
                if next + 1 < slices {
                    let i = faces
                        .iter()
                        .position(|&(f, _)| f == face)
                        .expect("resident");
                    assert_eq!(
                        published(&mut spread, &faces)[i],
                        matrices[i],
                        "face {face} published early"
                    );
                    assert!(
                        tile_depth(&mut spread, faces[i].1, false) == depths[i],
                        "face {face} changed its depth before the swap (slice {next} of {slices})"
                    );
                    // The movables rest, so their layer is what it was only if
                    // it is still drawn against the published matrix.
                    assert!(tile_depth(&mut spread, faces[i].1, true) == moving[i], "face {face}: the dynamic layer left the published matrix (slice {next} of {slices})");
                }
            }
            assert!(watched.is_some(), "leg {leg}: nothing was spread");
            settle(&mut spread, &mut whole, &to, 0, 400);
            assert_eq!(
                spreading(&mut spread),
                None,
                "leg {leg}: still redrawing at rest"
            );
            compare_all(
                &mut spread,
                &mut whole,
                &format!("spread, after jump {leg}"),
            );
            // Moving every frame, then at rest.
            for step in (leg + 1) * 25..(leg + 1) * 25 + 20 {
                frame(&mut spread, &camera(step));
                frame(&mut whole, &camera(step));
            }
            settle(&mut spread, &mut whole, &to, 0, 400);
            compare_all(
                &mut spread,
                &mut whole,
                &format!("spread, after walk {leg}"),
            );
        }
        assert!(longest >= 4, "redraws took at most {longest} slices");
        eprintln!("longest redraw: {longest} slices");
    });
}
