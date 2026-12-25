//! Rays and shared poses: a crowd traces one BLAS for each pose it shows, and
//! nobody leaves the scene while a new one is built. Needs a device with ray
//! queries for its acceleration structures alone (lavapipe works); skips
//! without one.

use glam::{Mat4, Vec3};
use helio_component::skinning::SharedPose;
use helio_mesh_api::{PackedVertex, SkinVertex};
use pulsar_scenedb::gpu::{EngineGpuContext, RegionClassConfig, SceneGpuConfig};

use super::*;
use crate::components::{show_own_pose, show_shared_pose, show_shared_poses};
use crate::mesh_cache::MeshSection;

fn device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    let rays = wgpu::Features::EXPERIMENTAL_RAY_QUERY;
    if !adapter.features().contains(rays) {
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: rays,
        required_limits: helio::required_wgpu_limits(adapter.limits()),
        // Acceleration structures are behind wgpu's experimental switch.
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        ..Default::default()
    }))
    .ok()?;
    Some((Arc::new(device), Arc::new(queue)))
}

/// A world, its skin cache and its ray scene, frame by frame.
struct Stage {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    world: World,
    skins: SkinCache,
    rays: WorldRayScene,
    material: Entity,
    asset: Arc<skeletal_assets::skmesh::SkeletalMeshAsset>,
    stats: helio_core::FrameStats,
}

impl Stage {
    fn new() -> Option<Self> {
        let (device, queue) = device()?;
        let mut store = SceneGpuStore::new(
            &EngineGpuContext::new(device.clone(), queue.clone()),
            SceneGpuConfig {
                classes: vec![RegionClassConfig {
                    capacity: 64,
                    max_resident_cells: 1,
                }],
                tombstone_headroom: 8,
                max_cells_metadata: 16,
            },
        );
        SkeletalMeshComponent::register_gpu_columns_growable(&mut store, 16, &device);
        let mut world = World::new();
        world.attach_gpu_mirror(GpuMirrorHandle::new(Arc::new(store), queue.clone()));
        let mut asset = skeletal_assets::skmesh::SkeletalMeshAsset::new(None);
        asset.joints = vec![skeletal_assets::skmesh::Joint {
            bone: "a".into(),
            inverse_bind: Mat4::IDENTITY.to_cols_array(),
        }];
        let mut stage = Self {
            skins: SkinCache::new(device.clone()),
            rays: WorldRayScene::new(device.clone(), queue.clone())?,
            material: world.spawn(),
            asset: Arc::new(asset),
            stats: helio_core::FrameStats::new(&device),
            device,
            queue,
            world,
        };
        // Its first frame reads the world from scratch.
        stage.frame();
        let opaque = Surface {
            cut_out: None,
            blended: false,
            sheet: None,
            flags: 0,
            program: MaterialProgram::TABLE,
            alpha: None,
        };
        stage.rays.surfaces.insert(stage.material, Some(opaque));
        Some(stage)
    }

    fn character(&mut self) -> Entity {
        let vertex = |x: f32, y: f32| {
            let (z, x_axis) = ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
            PackedVertex::from_components([x, y, 0.0], z, [0.0; 2], x_axis, 1.0)
        };
        let mut mesh = SkeletalMeshComponent::default();
        mesh.vertices = [vertex(0.0, 0.0), vertex(1.0, 0.0), vertex(0.0, 1.0)].into();
        mesh.indices = [0, 1, 2].into();
        let skin = SkinVertex {
            joints: [0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        mesh.skin_vertices = [skin; 3].into();
        mesh.set_palette(vec![Mat4::IDENTITY.to_cols_array_2d()]);
        mesh.mesh_sections = vec![MeshSection {
            first_index: 0,
            index_count: 3,
            material_slot: 0,
        }];
        mesh.bounds_local = [0.0, 0.0, 0.0, 1.5];
        mesh.geometry_key = MeshGeometryKey(7);
        mesh.loaded_mesh = Some(self.asset.clone());
        let owner = self.world.spawn();
        self.world.insert(owner, Transform::default());
        let entity = self.world.spawn();
        self.world.insert(entity, ComponentOwner::new(owner, true));
        self.world
            .insert(entity, MeshMaterials(vec![self.material]));
        self.world.insert(entity, mesh);
        entity
    }

    fn frame(&mut self) {
        self.world.flush_gpu_mirror(&self.queue);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let skinned = self
            .skins
            .update(&self.world, None, &self.queue, &mut encoder);
        self.rays.prepare(
            &self.world,
            DVec3::ZERO,
            DVec3::ZERO,
            RayTracingSettings::default(),
            &self.skins,
            &skinned,
            &mut encoder,
        );
        self.rays.record(&mut encoder, &self.stats);
        self.queue.submit([encoder.finish()]);
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }

    /// `frames` frames, each with `traced` characters in the scene.
    fn frames(&mut self, frames: usize, traced: usize) {
        for frame in 0..frames {
            self.frame();
            assert_eq!(self.rays.instance_count(), traced, "frame {frame}");
        }
    }

    /// BLASes of shared poses, and of characters.
    fn blases(&self) -> (usize, usize) {
        let keys = self.rays.blases.keys();
        let posed = keys
            .filter(|key| matches!(key, BlasKey::Posed { .. }))
            .count();
        (posed, self.rays.blases.len() - posed)
    }
}

fn pose(up: f32) -> Arc<SharedPose> {
    let bone = Mat4::from_translation(Vec3::Y * up).to_cols_array_2d();
    Arc::new(SharedPose::new(["a".to_string()].into(), vec![bone]))
}

#[test]
fn a_crowd_traces_one_blas_for_each_pose() {
    let Some(mut stage) = Stage::new() else {
        eprintln!("skipping: no GPU adapter with ray queries available");
        return;
    };
    let crowd: Vec<Entity> = (0..6).map(|_| stage.character()).collect();
    stage.frame();
    stage.frames(2, 6);
    assert_eq!(stage.blases(), (0, 6), "each its own pose");

    let show = |stage: &mut Stage, who: &[Entity], pose: &Arc<SharedPose>| {
        for entity in who {
            show_shared_pose(&mut stage.world, *entity, pose);
        }
    };
    let (low, high) = (pose(0.0), pose(2.0));
    show(&mut stage, &crowd, &low);
    stage.frames(4, 6);
    assert_eq!(stage.blases(), (1, 0), "one for all");
    let traced = |stage: &Stage| {
        let mut ids: Vec<u64> = stage.rays.instances.iter().map(|i| i.geometry_id).collect();
        ids.sort_unstable();
        ids.dedup();
        ids.len()
    };
    assert_eq!(traced(&stage), 1);

    // Half of them move on: the rest stay with the pose they show.
    show(&mut stage, &crowd[..3], &high);
    stage.frames(4, 6);
    assert_eq!((stage.blases(), traced(&stage)), ((2, 0), 2));

    // One comes closer and has its own again.
    let own = vec![Mat4::from_translation(Vec3::X).to_cols_array_2d()];
    show_own_pose(&mut stage.world, crowd[0], high.bones.clone(), own);
    stage.frames(3, 6);
    assert_eq!((stage.blases(), traced(&stage)), ((2, 1), 3));

    // Nobody shows the second pose any more: it goes when the skin cache
    // lets go of it.
    show(&mut stage, &crowd[1..3], &low);
    stage.frames(400, 6);
    assert_eq!((stage.blases(), traced(&stage)), ((1, 1), 2));

    for entity in crowd {
        stage.world.remove::<SkeletalMeshComponent>(entity);
    }
    stage.frame();
    stage.frames(400, 0);
    assert_eq!(stage.blases(), (0, 0));
}

/// What a crowd costs the thread that prepares a frame, where everyone moves
/// and goes on to another shared pose every frame:
///
/// ```text
/// cargo test --release -p meshes_component --lib crowd_costs -- --ignored --nocapture
/// ```
#[test]
#[ignore = "a measurement"]
fn what_a_crowd_costs_to_prepare() {
    const PEOPLE: usize = 10_000;
    const POSES: usize = 64;
    let Some(mut stage) = Stage::new() else {
        eprintln!("skipping: no GPU adapter with ray queries available");
        return;
    };
    let crowd: Vec<Entity> = (0..PEOPLE).map(|_| stage.character()).collect();
    let poses: Vec<_> = (0..POSES).map(|at| pose(at as f32 * 0.01)).collect();
    let mut took: [Vec<f64>; 3] = Default::default();
    for frame in 0..400 {
        let shown: Vec<_> = (crowd.iter().enumerate())
            .map(|(at, entity)| (*entity, poses[(at * 7 + frame) % POSES].clone()))
            .collect();
        show_shared_poses(&mut stage.world, &shown);
        for (at, entity) in crowd.iter().enumerate() {
            let owner = stage.world.get::<ComponentOwner>(*entity).unwrap().entity();
            let mut place = stage.world.get_mut::<Transform>(owner).unwrap();
            place.get_mut().position = [(at % 100) as f64, 0.0, (at / 100 + frame % 9) as f64];
        }
        stage.world.flush_gpu_mirror(&stage.queue);
        let mut encoder = stage.device.create_command_encoder(&Default::default());
        let mut time = |what: usize, from: Instant| {
            if frame >= 200 {
                took[what].push(from.elapsed().as_secs_f64() * 1e3);
            }
        };
        let from = Instant::now();
        let skinned = stage
            .skins
            .update(&stage.world, None, &stage.queue, &mut encoder);
        time(0, from);
        let from = Instant::now();
        stage.rays.prepare(
            &stage.world,
            DVec3::ZERO,
            DVec3::ZERO,
            RayTracingSettings::default(),
            &stage.skins,
            &skinned,
            &mut encoder,
        );
        time(1, from);
        let from = Instant::now();
        stage.rays.record(&mut encoder, &stage.stats);
        time(2, from);
        stage.queue.submit([encoder.finish()]);
        let _ = stage.device.poll(wgpu::PollType::wait_indefinitely());
    }
    println!("{PEOPLE} people, {} traced", stage.rays.instance_count());
    for (what, took) in ["skin cache", "ray scene, reading", "ray scene, recording"]
        .iter()
        .zip(&mut took)
    {
        took.sort_by(f64::total_cmp);
        println!("{what}: {:.3} ms", took[took.len() / 2]);
    }
}
