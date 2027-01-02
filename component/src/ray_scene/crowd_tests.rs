//! Rays and shared poses: a crowd traces one BLAS for each pose it shows, and
//! nobody leaves the scene while a new one is built. Needs a device with ray
//! queries for its acceleration structures alone (lavapipe works); skips
//! without one.

use glam::{Mat4, Vec3};
use helio_component::skinning::SharedPose;
use helio_mesh_api::{PackedVertex, SkinVertex};
use pulsar_scene_model::Transform;
use pulsar_scenedb::gpu::{EngineGpuContext, RegionClassConfig, SceneGpuConfig};

use super::*;
use crate::components::{show_own_pose, show_shared_pose, show_shared_poses};
use crate::mesh_cache::MeshSection;

fn device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    let rays = wgpu::Features::EXPERIMENTAL_RAY_QUERY;
    if !adapter.features().contains(rays) {
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: rays,
        required_limits: helio::required_wgpu_limits(adapter.limits()),
        // Acceleration structures are behind wgpu's experimental switch.
        // SAFETY: wgpu asks the caller to accept that an experimental feature may have undefined
        // behaviour in it; this test accepts that for ray queries.
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        ..Default::default()
    }))
    .ok()?;
    Some((Arc::new(device), Arc::new(queue)))
}

/// A world, its skin cache and its ray scene, frame by frame.
pub(super) struct Stage {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pub(super) world: World,
    skins: SkinCache,
    pub(super) rays: WorldRayScene,
    pub(super) material: Entity,
    asset: Arc<skeletal_assets::skmesh::SkeletalMeshAsset>,
    stats: helio_core::FrameStats,
    settings: RayTracingSettings,
}

impl Stage {
    pub(super) fn new() -> Option<Self> {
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
        StaticMeshComponent::register_gpu_columns_growable(&mut store, 16, &device);
        let mut world = World::new();
        world.attach_gpu_mirror(GpuMirrorHandle::new(Arc::new(store), queue.clone()));
        let mut asset = skeletal_assets::skmesh::SkeletalMeshAsset::new(None);
        asset.joints = vec![skeletal_assets::skmesh::Joint {
            bone: "a".into(),
            inverse_bind: Mat4::IDENTITY.to_cols_array(),
        }];
        let mut stage = Self {
            skins: SkinCache::new(device.clone()),
            rays: WorldRayScene::new(device.clone(), queue.clone(), PlantCards::default())?,
            material: world.spawn(),
            asset: Arc::new(asset),
            stats: helio_core::FrameStats::new(&device),
            settings: RayTracingSettings::default(),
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

    /// A character `far` metres from the eye.
    fn character_at(&mut self, far: f64) -> Entity {
        let entity = self.character();
        self.walk_to(entity, [far, 0.0, 0.0]);
        entity
    }

    pub(super) fn walk_to(&mut self, character: Entity, position: [f64; 3]) {
        let owner = self.world.get::<ComponentOwner>(character).unwrap();
        let owner = owner.entity();
        let mut place = self.world.get_mut::<Transform>(owner).unwrap();
        place.get_mut().position = position;
    }

    /// Where the instance of `character` stands in the TLAS, if it is traced.
    fn traced_at(&self, character: Entity) -> Option<[f32; 3]> {
        let entry = self.rays.entries.get(&character)?;
        let slot = entry.state.as_ref().ok()?.slot?;
        assert_eq!(self.rays.slots[slot], character);
        let rows = self.rays.instances[slot].transform;
        Some([rows[3], rows[7], rows[11]])
    }

    /// Whether `entity` shows a shared pose and is traced in that one.
    fn traced_as_shown(&self, entity: Entity) -> bool {
        let Some(Ok(traced)) = self.rays.entries.get(&entity).map(|e| &e.state) else {
            return false;
        };
        let BlasKey::Posed { pose, .. } = traced.key else {
            return false;
        };
        let id = self.rays.blases[&traced.key].id;
        self.skins.instance(entity).and_then(|skin| skin.shared) == Some(pose)
            && traced
                .slot
                .is_some_and(|slot| self.rays.instances[slot].geometry_id == id)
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

    pub(super) fn frame(&mut self) {
        self.world.flush_gpu_mirror(&self.queue);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let skinned = self
            .skins
            .update(&self.world, None, &self.queue, &mut encoder);
        self.rays.prepare(
            &self.world,
            DVec3::ZERO,
            DVec3::ZERO,
            self.settings,
            &mut self.skins,
            &skinned,
            &mut encoder,
        );
        self.rays.upload();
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
    Arc::new(SharedPose::new(
        ["a".to_string()].into(),
        vec![bone],
        Default::default(),
    ))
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
    show_own_pose(
        &mut stage.world,
        crowd[0],
        high.bones.clone(),
        own,
        Default::default(),
    );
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

/// A pose is built and traced in the frame it is first shown, however many show it.
#[test]
fn a_shared_pose_is_traced_in_the_frame_that_shows_it() {
    let Some(mut stage) = Stage::new() else {
        eprintln!("skipping: no GPU adapter with ray queries available");
        return;
    };
    let crowd: Vec<Entity> = (0..250).map(|_| stage.character()).collect();
    stage.frame();
    stage.frames(2, 250);
    for step in 0..5 {
        let shown = pose(step as f32);
        for entity in &crowd {
            show_shared_pose(&mut stage.world, *entity, &shown);
        }
        stage.frames(1, 250);
        for entity in &crowd {
            assert!(stage.traced_as_shown(*entity), "step {step}");
        }
        // Their rows read the vertices they are drawn from.
        let vertex = stage.skins.drawn_vertex(crowd[0]).unwrap();
        let rows = stage.rays.table.rows();
        for (slot, instance) in stage.rays.instances.iter().enumerate() {
            let row = rows[instance.custom_data as usize];
            assert_eq!((row.skinned_vertex, row.instance), (vertex, slot as u32));
        }
    }
}

/// Everyone moves in one frame and some of them out of reach: whoever leaves
/// the TLAS, and so whichever slots change hands, each that stays is traced
/// where it went.
#[test]
fn those_who_stay_are_traced_where_they_went_as_others_leave() {
    let Some(mut stage) = Stage::new() else {
        eprintln!("skipping: no GPU adapter with ray queries available");
        return;
    };
    let crowd: Vec<Entity> = (0..12).map(|_| stage.character()).collect();
    stage.frame();
    stage.frames(2, 12);
    let leaves: [fn(usize) -> bool; 4] = [
        |at| at < 6,
        |at| at >= 6,
        |at| at % 2 == 0,
        |at| at % 3 != 0,
    ];
    for (round, leaves) in leaves.into_iter().enumerate() {
        // So far off that a character is too small to be traced.
        let to = |at: usize| {
            let far = if leaves(at) { 10_000.0 } else { 0.0 };
            [far, round as f64, at as f64]
        };
        for (at, entity) in crowd.iter().enumerate() {
            stage.walk_to(*entity, to(at));
        }
        let stay = (0..crowd.len()).filter(|at| !leaves(*at)).count();
        // Those who came back may join a frame later.
        stage.frame();
        for (at, entity) in crowd.iter().enumerate() {
            if let Some(place) = stage.traced_at(*entity) {
                assert!(!leaves(at), "round {round}: {at} is out of reach");
                assert_eq!(place.map(f64::from), to(at), "round {round}: {at}");
            }
        }
        stage.frame();
        stage.frames(1, stay);
    }
}

/// With a budget of one BLAS a frame the nearest goes first, whether its pose
/// is its own or shared, and a pose nobody is traced in takes none of it.
#[test]
fn the_nearest_are_refit_first() {
    let Some(mut stage) = Stage::new() else {
        eprintln!("skipping: no GPU adapter with ray queries available");
        return;
    };
    let far: Vec<Entity> = (0..4)
        .map(|i| stage.character_at(60.0 + f64::from(i)))
        .collect();
    let near = stage.character_at(2.0);
    let old = pose(0.0);
    for entity in far.iter().chain([&near]) {
        show_shared_pose(&mut stage.world, *entity, &old);
    }
    stage.frame();
    stage.frames(3, 5);
    assert!(stage.traced_as_shown(near));

    stage.settings.skinned_refit_triangles = 1;
    let poses: Vec<_> = (1..=5).map(|at| pose(at as f32)).collect();
    // The far ones ask first.
    for (entity, pose) in far.iter().zip(&poses) {
        show_shared_pose(&mut stage.world, *entity, pose);
    }
    show_shared_pose(&mut stage.world, near, &poses[4]);
    stage.frames(1, 5);
    assert!(stage.traced_as_shown(near));
    let built = |stage: &Stage| {
        let shown = far.iter().filter(|who| stage.traced_as_shown(**who));
        shown.count()
    };
    assert_eq!(built(&stage), 0, "one a frame");
    let (late, nearest) = stage.rays.late_poses();
    assert_eq!(late, 4);
    assert!(
        nearest.is_some_and(|metres| (58.0..62.0).contains(&metres)),
        "{nearest:?}"
    );

    // One of the far goes on before its pose was built: that one is left out.
    let last = pose(9.0);
    show_shared_pose(&mut stage.world, far[3], &last);
    stage.frames(4, 5);
    assert_eq!(built(&stage), 4);
    assert_eq!(stage.rays.late_poses(), (0, None));
}

/// A character drawn as clusters is a cut of its finest level: its rows say so, whatever level it is
/// traced as, and say it no more once it is drawn as it is traced.
#[test]
fn a_ray_knows_that_a_character_is_drawn_as_clusters() {
    use skeletal_assets::skmesh::{MeshLod, MeshSection, SkinnedVertex};
    let Some(mut stage) = Stage::new() else {
        eprintln!("skipping: no GPU adapter with ray queries available");
        return;
    };
    let lod = |top: f32, screen_size_threshold: f32| MeshLod {
        screen_size_threshold,
        vertices: [
            [-1.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
            [0.0, top, 0.0],
        ]
        .map(|position| SkinnedVertex {
            position,
            normal: [0.0, 1.0, 0.0],
            weights: [1.0, 0.0, 0.0, 0.0],
            ..Default::default()
        })
        .into(),
        indices: vec![0, 3, 1, 1, 3, 2, 2, 3, 0],
        sections: vec![MeshSection {
            first_index: 0,
            index_count: 9,
            material_slot: 0,
        }],
        morphs: Vec::new(),
    };
    let mut asset = (*stage.asset).clone();
    asset.lods = vec![lod(0.25, 1.0), lod(0.0, 0.5)];
    let who = stage.character();
    let mut mesh = stage.world.get_mut::<SkeletalMeshComponent>(who).unwrap();
    mesh.hold(&asset);
    mesh.set_palette(vec![Mat4::IDENTITY.to_cols_array_2d()]);
    drop(mesh);
    let row = |stage: &Stage| {
        let Some(Ok(traced)) = stage.rays.entries.get(&who).map(|e| &e.state) else {
            panic!("not traced");
        };
        assert_eq!(traced.rows[0].copy_error, 0.0);
        let mesh = stage.world.get::<SkeletalMeshComponent>(who).unwrap();
        (is_cut(&traced.rows), mesh.level())
    };
    stage.frame();
    stage.frames(2, 1);
    assert_eq!(row(&stage), (true, 0), "traced as its finest level");

    let small = |stage: &mut Stage| {
        let mesh = stage.world.get::<SkeletalMeshComponent>(who).unwrap();
        assert!(mesh.drawn_as(0.1, true), "another level is due");
        crate::components::ask_for_levels(&stage.world, vec![who]);
        crate::components::choose_skinned_levels(&mut stage.world);
    };
    small(&mut stage);
    stage.frames(3, 1);
    assert_eq!(row(&stage), (true, 1), "traced as the flat one");

    let clusters = |stage: &mut Stage, on: bool| {
        let mut mesh = stage.world.get_mut::<SkeletalMeshComponent>(who).unwrap();
        mesh.virtual_geometry = on;
    };
    clusters(&mut stage, false);
    stage.frames(2, 1);
    assert_eq!(row(&stage), (false, 1), "drawn as it is traced");
    clusters(&mut stage, true);
    stage.frames(2, 1);
    assert_eq!(row(&stage), (true, 1), "and as clusters again");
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
            let place = [(at % 100) as f64, 0.0, (at / 100 + frame % 9) as f64];
            stage.walk_to(*entity, place);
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
            &mut stage.skins,
            &skinned,
            &mut encoder,
        );
        time(1, from);
        let from = Instant::now();
        stage.rays.upload();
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
