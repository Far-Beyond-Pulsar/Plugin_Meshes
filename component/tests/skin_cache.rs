//! The skin cache (`meshes_component::skin_cache`) over a skinned mesh in an
//! engine world: a pose is blended once into the cache (four influences,
//! normalized), its previous positions are the cache's before the pose, the
//! frame after the last pose settles them, an unchanged palette costs
//! nothing, and the instance table points the drawers at the instance's
//! range. Needs a GPU adapter (lavapipe works); skips without one.

use std::sync::Arc;

use glam::{Mat4, Vec3};
use helio_component::skinning::SharedPose;
use helio_mesh_api::{
    PackedVertex, SkinCacheRow, SkinReachEntry, SkinReachHeader, SkinVertex, SkinnedVertex,
};
use meshes_component::components::{
    MeshGeometryKey, SkeletalMeshComponent, show_own_pose, show_shared_pose,
};
use meshes_component::mesh_cache::MeshSection;
use meshes_component::skin_cache::{SkinCache, SkinView};
use pulsar_scenedb::gpu::{
    EngineGpuContext, GpuMirrorHandle, RegionClassConfig, SceneGpuConfig, SceneGpuStore,
};
use pulsar_scenedb::{Entity, World};
use skeletal_assets::skmesh::SkeletalMeshAsset;

/// A world mirrored to the GPU with the skinned mesh's columns, as the
/// meshes' columns registration makes them.
fn mirrored_world(device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>) -> World {
    let ctx = EngineGpuContext::new(device.clone(), queue.clone());
    let mut store = SceneGpuStore::new(
        &ctx,
        SceneGpuConfig {
            classes: vec![RegionClassConfig {
                capacity: 64,
                max_resident_cells: 1,
            }],
            tombstone_headroom: 8,
            max_cells_metadata: 16,
        },
    );
    SkeletalMeshComponent::register_gpu_columns_growable(&mut store, 16, device);
    let mut world = World::new();
    world.attach_gpu_mirror(GpuMirrorHandle::new(Arc::new(store), queue.clone()));
    world
}

fn device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: helio::required_wgpu_limits(adapter.limits()),
        ..Default::default()
    }))
    .ok()?;
    Some((Arc::new(device), Arc::new(queue)))
}

/// Three vertices: one on joint 0, one on joint 1, one half on each.
// The component has private fields: no struct literal from outside.
#[allow(clippy::field_reassign_with_default)]
fn skinned_mesh(palette: [Mat4; 2]) -> SkeletalMeshComponent {
    let vertex = |x: f32| {
        PackedVertex::from_components(
            [x, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0; 2],
            [1.0, 0.0, 0.0],
            1.0,
        )
    };
    let mut mesh = SkeletalMeshComponent::default();
    mesh.vertices = [vertex(0.0), vertex(1.0), vertex(2.0)].into();
    mesh.indices = [0, 1, 2].into();
    mesh.skin_vertices = [
        SkinVertex {
            joints: [0, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        },
        SkinVertex {
            joints: [1, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        },
        SkinVertex {
            joints: [0, 1, 0, 0],
            weights: [0.5, 0.5, 0.0, 0.0],
        },
    ]
    .into();
    mesh.set_palette(palette.map(|m| m.to_cols_array_2d()).to_vec());
    mesh.mesh_sections = vec![MeshSection {
        first_index: 0,
        index_count: 3,
        material_slot: 0,
    }];
    mesh.bounds_local = [1.0, 0.0, 0.0, 1.5];
    mesh.geometry_key = MeshGeometryKey(7);
    mesh
}

struct Frame {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
}

impl Frame {
    /// Flush the scene and update the cache, as the meshes' host part does.
    fn update(&self, world: &World, cache: &mut SkinCache) {
        self.update_in(world, None, cache);
    }

    /// [`Self::update`] for the frame `view` sees.
    fn update_in(&self, world: &World, view: Option<&SkinView>, cache: &mut SkinCache) {
        world.flush_gpu_mirror(&self.queue);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        cache.update(world, view, &self.queue, &mut encoder);
        self.queue.submit([encoder.finish()]);
    }

    fn read<T: bytemuck::Pod>(&self, buffer: &wgpu::Buffer) -> Vec<T> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buffer.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
        self.queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let out = bytemuck::cast_slice(&staging.slice(..).get_mapped_range().unwrap()).to_vec();
        staging.unmap();
        out
    }

    /// The instance's cached vertices.
    fn vertices(&self, cache: &SkinCache, instance: Entity) -> Vec<SkinnedVertex> {
        let range = cache.instance(instance).expect("resident");
        let all: Vec<SkinnedVertex> = self.read(cache.buffer());
        all[range.cache_vertex as usize..][..range.vertex_count as usize].to_vec()
    }
}

fn close(a: [f32; 3], b: Vec3) -> bool {
    (Vec3::from(a) - b).abs().max_element() < 1e-5
}

#[test]
fn the_skin_cache_poses_settles_and_skips_unchanged_poses() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let frame = Frame {
        device: device.clone(),
        queue: queue.clone(),
    };
    let mut world = mirrored_world(&device, &queue);
    let up = Mat4::from_translation(Vec3::Z);
    let right = Mat4::from_translation(Vec3::X * 2.0);
    let instance = world.spawn();
    world.insert(instance, skinned_mesh([up, right]));
    let mut cache = SkinCache::new(device.clone());

    // Its first pose: blended, no motion.
    frame.update(&world, &mut cache);
    assert_eq!(cache.frame_counts(), (1, 3));
    let first = frame.vertices(&cache, instance);
    let want = [
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(3.0, 0.0, 0.0),
        Vec3::new(3.0, 0.0, 0.5),
    ];
    for (v, w) in first.iter().zip(want) {
        assert!(close(v.position, w), "{v:?} want {w}");
        assert_eq!(v.previous, v.position, "a first pose does not move");
        let normal = Vec3::from(helio_frame_api::rays::stream::unpack_unit(v.normal));
        assert!(
            normal.distance(Vec3::Z) < 1e-4,
            "+z normal, octahedral: {normal}"
        );
    }
    // The instance table points the drawers at its range.
    let rows: Vec<SkinCacheRow> = frame.read(cache.rows());
    let range = cache.instance(instance).unwrap();
    assert_eq!(
        rows[instance.index() as usize],
        SkinCacheRow {
            offset: range.cache_vertex.wrapping_sub(range.mesh_vertex),
            resident: 1,
            pose: range.revision as u32,
            settled: 0,
        }
    );

    // The same palette shown again: nothing posed, the last pose settles.
    world
        .get_mut::<SkeletalMeshComponent>(instance)
        .unwrap()
        .set_palette(vec![up.to_cols_array_2d(), right.to_cols_array_2d()]);
    frame.update(&world, &mut cache);
    assert_eq!(cache.frame_counts(), (0, 0), "a settle is a row, no pass");
    let rows: Vec<SkinCacheRow> = frame.read(cache.rows());
    assert_eq!(rows[instance.index() as usize].settled, 1, "settled");
    let revision = cache.instance(instance).unwrap().revision;

    // A new pose: blended, its previous positions the previous palette's
    // (the pose shown before it).
    let higher = Mat4::from_translation(Vec3::Z * 3.0);
    world
        .get_mut::<SkeletalMeshComponent>(instance)
        .unwrap()
        .set_palette(vec![higher.to_cols_array_2d(), right.to_cols_array_2d()]);
    frame.update(&world, &mut cache);
    assert_eq!(cache.frame_counts(), (1, 3));
    assert_eq!(cache.instance(instance).unwrap().revision, revision + 1);
    let posed = frame.vertices(&cache, instance);
    assert!(close(posed[0].position, Vec3::new(0.0, 0.0, 3.0)));
    assert!(close(posed[2].position, Vec3::new(3.0, 0.0, 1.5)));
    for (v, before) in posed.iter().zip(&first) {
        assert_eq!(v.previous, before.position, "the previous pose's position");
    }

    // No change: its row settles (previous = current), then nothing.
    frame.update(&world, &mut cache);
    assert_eq!(cache.frame_counts(), (0, 0));
    let rows: Vec<SkinCacheRow> = frame.read(cache.rows());
    assert_eq!(rows[instance.index() as usize].settled, 1, "settled");
    frame.update(&world, &mut cache);
    assert_eq!(
        cache.frame_counts(),
        (0, 0),
        "an unchanged pose costs nothing"
    );
    assert_eq!(cache.instance(instance).unwrap().revision, revision + 1);

    // Removed: it leaves the cache and its row.
    world.remove::<SkeletalMeshComponent>(instance);
    frame.update(&world, &mut cache);
    assert!(cache.instance(instance).is_none());
    let rows: Vec<SkinCacheRow> = frame.read(cache.rows());
    assert_eq!(rows[instance.index() as usize], SkinCacheRow::default());
}

/// Instances of one mesh share its rest geometry and nothing else: each keeps
/// its own pose, and giving one another mesh or removing it leaves the other
/// as it was.
#[test]
fn instances_sharing_a_mesh_are_posed_changed_and_removed_apart() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let frame = Frame {
        device: device.clone(),
        queue: queue.clone(),
    };
    let mut world = mirrored_world(&device, &queue);
    let still = Mat4::IDENTITY;
    let up = Mat4::from_translation(Vec3::Z);
    let first = skinned_mesh([still; 2]);
    let mut second = first.clone();
    second.set_palette(vec![up.to_cols_array_2d(); 2]);
    assert!(Arc::ptr_eq(&first.vertices, &second.vertices));
    assert!(Arc::ptr_eq(&first.indices, &second.indices));
    assert!(Arc::ptr_eq(&first.skin_vertices, &second.skin_vertices));
    let (a, b) = (world.spawn(), world.spawn());
    world.insert(a, first);
    world.insert(b, second);
    let mut cache = SkinCache::new(device.clone());
    frame.update(&world, &mut cache);

    let at = |cache: &SkinCache, instance| -> Vec<[f32; 3]> {
        let vertices = frame.vertices(cache, instance);
        vertices.iter().map(|v| v.position).collect()
    };
    let rest = [Vec3::ZERO, Vec3::X, Vec3::X * 2.0];
    let is = |got: Vec<[f32; 3]>, offset: Vec3| {
        assert_eq!(got.len(), rest.len());
        for (got, rest) in got.iter().zip(rest) {
            assert!(close(*got, rest + offset), "{got:?} want {}", rest + offset);
        }
    };
    is(at(&cache, a), Vec3::ZERO);
    is(at(&cache, b), Vec3::Z);

    // One is posed again: the other does not follow.
    let higher = Mat4::from_translation(Vec3::Z * 3.0);
    world
        .get_mut::<SkeletalMeshComponent>(b)
        .unwrap()
        .set_palette(vec![higher.to_cols_array_2d(); 2]);
    frame.update(&world, &mut cache);
    is(at(&cache, a), Vec3::ZERO);
    is(at(&cache, b), Vec3::Z * 3.0);

    // One shows another mesh.
    {
        let mut mesh = world.get_mut::<SkeletalMeshComponent>(b).unwrap();
        mesh.vertices = mesh
            .vertices
            .iter()
            .map(|v| {
                let mut v = *v;
                v.position[1] += 5.0;
                v
            })
            .collect();
        mesh.geometry_key = MeshGeometryKey(8);
    }
    frame.update(&world, &mut cache);
    is(at(&cache, b), Vec3::new(0.0, 5.0, 3.0));
    is(at(&cache, a), Vec3::ZERO);
    let own = world.get::<SkeletalMeshComponent>(a).unwrap();
    assert_eq!(
        own.vertices[0].position, [0.0; 3],
        "the shared copy is as it was"
    );

    // One is unloaded: the other still skins, from the mesh pools too.
    world.remove::<SkeletalMeshComponent>(b);
    world
        .get_mut::<SkeletalMeshComponent>(a)
        .unwrap()
        .set_palette(vec![up.to_cols_array_2d(); 2]);
    frame.update(&world, &mut cache);
    assert!(cache.instance(b).is_none());
    is(at(&cache, a), Vec3::Z);
}

/// The drawers find a posed vertex by its number in the mesh pool, wherever in
/// the pool its mesh is.
#[test]
fn every_skinned_vertex_of_the_pool_has_its_number() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let frame = Frame {
        device: device.clone(),
        queue: queue.clone(),
    };
    let mut world = mirrored_world(&device, &queue);
    let mut cache = SkinCache::new(device.clone());
    let mut large = skinned_mesh([Mat4::IDENTITY; 2]);
    let held = cache.pool_vertices().size() as usize / 4;
    large.vertices = vec![large.vertices[0]; held].into();
    large.skin_vertices = vec![large.skin_vertices[0]; held].into();
    large.geometry_key = MeshGeometryKey(8);
    let first = world.spawn();
    world.insert(first, large);
    frame.update(&world, &mut cache);
    let last = world.spawn();
    world.insert(last, skinned_mesh([Mat4::IDENTITY; 2]));
    frame.update(&world, &mut cache);

    let range = cache.instance(last).expect("resident");
    let end = range.mesh_vertex + range.vertex_count;
    assert!(end as usize > held, "past what the cache numbered at first");
    assert!(cache.pool_vertices().size() >= u64::from(end) * 4);
}

/// With a view, an instance off-screen and past the traced range is not
/// skinned (and its pose is kept for when it is wanted); wanted again it is
/// skinned that frame with no motion; unwanted for long it leaves the
/// cache. A rotated pose's normal is the float blend's to 1e-4 (octahedral
/// 16-bit axes).
#[test]
fn the_skin_cache_skins_what_the_frame_sees() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let frame = Frame {
        device: device.clone(),
        queue: queue.clone(),
    };
    let mut world = mirrored_world(&device, &queue);
    let instance = world.spawn();
    let turn = Mat4::from_rotation_y(0.7);
    let mut mesh = skinned_mesh([turn, turn]);
    // 5 km behind a view looking down -z from the origin.
    mesh.bounds_local = [0.0, 0.0, 5000.0, 2.0];
    world.insert(instance, mesh);
    let view = |eye: glam::DVec3, forward: Vec3| SkinView {
        eye,
        view_proj: helio_core::depth::perspective(1.0, 1.0, 0.1)
            * glam::camera::rh::view::look_to_mat4(Vec3::ZERO, forward, Vec3::Y),
        rays: helio_pass_mesh_rays::RayTracingSettings::default(),
    };
    let away = view(glam::DVec3::ZERO, -Vec3::Z);
    let mut cache = SkinCache::new(device.clone());
    frame.update_in(&world, Some(&away), &mut cache);
    assert_eq!(cache.frame_counts(), (0, 0), "not skinned");
    assert!(cache.instance(instance).is_none(), "and holds no range");

    // Turned to face it: skinned that frame.
    let facing = view(glam::DVec3::ZERO, Vec3::Z);
    frame.update_in(&world, Some(&facing), &mut cache);
    assert_eq!(cache.frame_counts(), (1, 3));
    let posed = frame.vertices(&cache, instance);
    let n = turn.transform_vector3(Vec3::Z).normalize();
    for v in &posed {
        assert_eq!(v.previous, v.position, "no motion on its first frame");
        let got = Vec3::from(helio_frame_api::rays::stream::unpack_unit(v.normal));
        assert!(got.angle_between(n) < 1e-4, "normal {got} want {n}");
    }

    // Posed while looking away: kept stale, skinned when seen again.
    world
        .get_mut::<SkeletalMeshComponent>(instance)
        .unwrap()
        .set_palette(vec![Mat4::IDENTITY.to_cols_array_2d(); 2]);
    frame.update_in(&world, Some(&away), &mut cache);
    assert_eq!(
        cache.frame_counts().0,
        0,
        "a pose nobody sees is not skinned"
    );
    frame.update_in(&world, Some(&facing), &mut cache);
    assert_eq!(cache.frame_counts().0, 1, "skinned once seen");
    for v in frame.vertices(&cache, instance) {
        assert_eq!(v.previous, v.position, "a stale pose does not move");
    }

    // Unwanted for long: its range goes back.
    for _ in 0..302 {
        frame.update_in(&world, Some(&away), &mut cache);
    }
    assert!(cache.instance(instance).is_none(), "evicted");
}

// ── Shadows ─────────────────────────────────────────────────────────────────

/// A view at the origin down -z.
fn down_z() -> SkinView {
    SkinView {
        eye: glam::DVec3::ZERO,
        view_proj: helio_core::depth::perspective(1.0, 1.0, 0.1)
            * glam::camera::rh::view::look_to_mat4(Vec3::ZERO, -Vec3::Z, Vec3::Y),
        rays: helio_pass_mesh_rays::RayTracingSettings::default(),
    }
}

/// A skinned mesh in front of [`down_z`], or 5 km behind it.
fn placed(in_view: bool) -> SkeletalMeshComponent {
    let mut mesh = skinned_mesh([Mat4::from_translation(Vec3::Z); 2]);
    mesh.bounds_local = [0.0, 0.0, if in_view { -10.0 } else { 5000.0 }, 2.0];
    mesh
}

impl Frame {
    /// Enough frames for a readback round trip, the shadow cull answering
    /// after each that the casters `hit` reach a shadow face.
    fn with_shadows(&self, world: &World, cache: &mut SkinCache, hit: &[Entity]) {
        for _ in 0..8 {
            self.update_in(world, Some(&down_z()), cache);
            let entries: Vec<SkinReachEntry> = hit
                .iter()
                .map(|entity| SkinReachEntry {
                    mesh_id: entity.index(),
                    hit: 1,
                    ..Default::default()
                })
                .collect();
            let head = std::mem::size_of::<SkinReachHeader>() as u64;
            // A reach buffer only as large as what was asked for.
            if head + std::mem::size_of_val(entries.as_slice()) as u64
                <= cache.reach_buffer().size()
            {
                self.queue.write_buffer(
                    cache.reach_buffer(),
                    4,
                    bytemuck::bytes_of(&(entries.len() as u32)),
                );
                self.queue
                    .write_buffer(cache.reach_buffer(), head, bytemuck::cast_slice(&entries));
            }
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
        }
    }

    fn row(&self, cache: &SkinCache, instance: Entity) -> SkinCacheRow {
        self.read::<SkinCacheRow>(cache.rows())[instance.index() as usize]
    }
}

/// An instance out of view whose shadow reaches the view is skinned, stays
/// while it does, and bumps its row's `pose` (what redraws cached shadow
/// faces) only when its pose changes. One no shadow reaches is not skinned.
#[test]
fn the_skin_cache_skins_the_casters_a_shadow_reaches() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let frame = Frame { device, queue };
    let mut world = mirrored_world(&frame.device, &frame.queue);
    let caster = world.spawn();
    world.insert(caster, placed(false));
    let other = world.spawn();
    world.insert(other, placed(false));
    let mut cache = SkinCache::new(frame.device.clone());

    frame.with_shadows(&world, &mut cache, &[caster]);
    assert!(cache.instance(caster).is_some(), "its shadow is on screen");
    assert!(cache.instance(other).is_none(), "no shadow of it is");
    let head: Vec<u32> = frame.read(cache.reach_buffer());
    assert_eq!(head[0], 1, "the shadow cull is asked");
    let pose = frame.row(&cache, caster).pose;

    frame.with_shadows(&world, &mut cache, &[caster]);
    assert_eq!(frame.row(&cache, caster).pose, pose, "a still pose");

    world
        .get_mut::<SkeletalMeshComponent>(caster)
        .unwrap()
        .set_palette(vec![Mat4::IDENTITY.to_cols_array_2d(); 2]);
    frame.update_in(&world, Some(&down_z()), &mut cache);
    assert_eq!(cache.frame_counts().0, 1, "a new pose, the frame it is set");
    assert_eq!(frame.row(&cache, caster).pose, pose + 1);

    // Past the eviction time, still casting.
    for _ in 0..40 {
        frame.with_shadows(&world, &mut cache, &[caster]);
    }
    assert!(cache.instance(caster).is_some());
    // Its shadow gone, it leaves.
    for _ in 0..40 {
        frame.with_shadows(&world, &mut cache, &[]);
    }
    assert!(cache.instance(caster).is_none(), "evicted");
}

/// With every instance in view, nothing is asked of the shadow cull.
#[test]
fn the_skin_cache_asks_no_shadow_cull_with_everything_in_view() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let frame = Frame { device, queue };
    let mut world = mirrored_world(&frame.device, &frame.queue);
    let instance = world.spawn();
    world.insert(instance, placed(true));
    let mut cache = SkinCache::new(frame.device.clone());
    frame.update_in(&world, Some(&down_z()), &mut cache);
    let head: Vec<u32> = frame.read(cache.reach_buffer());
    assert_eq!(head[0], 0);
}

/// A full cache: the instance in view takes the range of the shadow-only one,
/// which then draws its rest pose and does not take it back.
#[test]
fn a_full_skin_cache_keeps_what_is_in_view() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let frame = Frame { device, queue };
    let mut world = mirrored_world(&frame.device, &frame.queue);
    let caster = world.spawn();
    world.insert(caster, placed(false));
    let mut cache = SkinCache::new(frame.device.clone());
    cache.set_vertex_limit(3);
    frame.with_shadows(&world, &mut cache, &[caster]);
    assert!(cache.instance(caster).is_some(), "the only one");

    let seen = world.spawn();
    world.insert(seen, placed(true));
    frame.with_shadows(&world, &mut cache, &[caster]);
    assert!(cache.instance(seen).is_some(), "in view wins");
    assert!(cache.instance(caster).is_none());
    assert_eq!(frame.row(&cache, caster).resident, 0, "its rest pose");
}

// ── Shared poses ────────────────────────────────────────────────────────────

/// [`skinned_mesh`] as loaded from an asset, whose joints follow the bones
/// `a` and `b`.
fn loaded_mesh(asset: &Arc<SkeletalMeshAsset>) -> SkeletalMeshComponent {
    let mut mesh = skinned_mesh([Mat4::IDENTITY; 2]);
    mesh.loaded_mesh = Some(asset.clone());
    mesh.bounds_local = [0.0, 0.0, -10.0, 2.0];
    mesh
}

fn two_joints() -> Arc<SkeletalMeshAsset> {
    let mut asset = SkeletalMeshAsset::new(None);
    asset.joints = ["a", "b"]
        .map(|bone| skeletal_assets::skmesh::Joint {
            bone: bone.into(),
            inverse_bind: skeletal_assets::math::Mat4::IDENTITY.0,
        })
        .to_vec();
    Arc::new(asset)
}

/// Both bones moved by `by`.
fn shared_pose(by: Vec3) -> Arc<SharedPose> {
    let bone = Mat4::from_translation(by).to_cols_array_2d();
    let bones = ["a".to_string(), "b".to_string()];
    Arc::new(SharedPose::new(
        bones.into(),
        vec![bone; 2],
        Default::default(),
    ))
}

/// Instances that show one shared pose draw one range, skinned once; one that
/// goes back to its own pose starts there without motion; a pose nobody shows
/// gives its range back after a while.
#[test]
fn a_shared_pose_is_skinned_once_for_all_that_show_it() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let frame = Frame {
        device: device.clone(),
        queue: queue.clone(),
    };
    let mut world = mirrored_world(&device, &queue);
    let asset = two_joints();
    let crowd: Vec<Entity> = (0..5)
        .map(|_| {
            let instance = world.spawn();
            world.insert(instance, loaded_mesh(&asset));
            instance
        })
        .collect();
    let mut cache = SkinCache::new(device.clone());
    // Each its own first.
    frame.update(&world, &mut cache);
    assert_eq!((cache.len(), cache.frame_counts()), (5, (5, 15)));

    let (low, high) = (shared_pose(Vec3::Z), shared_pose(Vec3::Z * 4.0));
    for (i, instance) in crowd.iter().enumerate() {
        let pose = if i < 3 { &low } else { &high };
        show_shared_pose(&mut world, *instance, pose);
    }
    frame.update(&world, &mut cache);
    assert_eq!((cache.len(), cache.frame_counts()), (2, (2, 6)));
    let of = |cache: &SkinCache, i: usize| cache.instance(crowd[i]).expect("resident");
    assert_eq!(of(&cache, 0), of(&cache, 2));
    assert_eq!(of(&cache, 3), of(&cache, 4));
    assert_ne!(of(&cache, 0).shared, of(&cache, 3).shared);
    for (i, up) in [(0, 1.0), (2, 1.0), (4, 4.0)] {
        for (v, x) in frame.vertices(&cache, crowd[i]).iter().zip([0.0, 1.0, 2.0]) {
            assert!(close(v.position, Vec3::new(x, 0.0, up)), "{v:?}");
        }
        let range = of(&cache, i);
        let row = frame.row(&cache, crowd[i]);
        assert_eq!(
            row.offset,
            range.cache_vertex.wrapping_sub(range.mesh_vertex)
        );
        assert_eq!((row.resident, row.settled), (1, 1));
    }
    assert_ne!(
        frame.row(&cache, crowd[0]).pose,
        frame.row(&cache, crowd[4]).pose
    );

    // The same poses again cost nothing.
    frame.update(&world, &mut cache);
    assert_eq!(cache.frame_counts(), (0, 0));

    // Moving on to a pose the cache holds skins nothing either.
    show_shared_pose(&mut world, crowd[0], &high);
    frame.update(&world, &mut cache);
    assert_eq!(cache.frame_counts(), (0, 0));
    assert_eq!(
        frame.row(&cache, crowd[0]),
        frame.row(&cache, crowd[4]),
        "it draws the other pose"
    );

    // Its own pose again: skinned for itself, with no motion.
    let own = Mat4::from_translation(Vec3::X * 5.0).to_cols_array_2d();
    show_own_pose(
        &mut world,
        crowd[4],
        high.bones.clone(),
        vec![own; 2],
        Default::default(),
    );
    frame.update(&world, &mut cache);
    assert_eq!((cache.len(), cache.frame_counts()), (3, (1, 3)));
    assert_eq!(of(&cache, 4).shared, None);
    for (v, x) in frame.vertices(&cache, crowd[4]).iter().zip([5.0, 6.0, 7.0]) {
        assert!(close(v.position, Vec3::new(x, 0.0, 0.0)), "{v:?}");
        assert_eq!(v.previous, v.position);
    }

    // Nobody shows the first pose any more.
    for instance in &crowd[1..3] {
        show_shared_pose(&mut world, *instance, &high);
    }
    for _ in 0..302 {
        frame.update(&world, &mut cache);
    }
    assert_eq!(cache.len(), 2, "one shared pose and one of its own");

    // Gone with their instances.
    for instance in &crowd {
        world.remove::<SkeletalMeshComponent>(*instance);
    }
    for _ in 0..302 {
        frame.update(&world, &mut cache);
    }
    assert!(cache.is_empty());
    for instance in &crowd {
        assert_eq!(frame.row(&cache, *instance), SkinCacheRow::default());
    }
}

/// The skin cache knows how large each mesh is drawn, and the mesh hears it.
#[test]
fn a_mesh_knows_how_large_it_is_drawn() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let frame = Frame {
        device: device.clone(),
        queue: queue.clone(),
    };
    let mut world = mirrored_world(&device, &queue);
    let asset = two_joints();
    let mut at = |z: f32| {
        let instance = world.spawn();
        let mut mesh = loaded_mesh(&asset);
        mesh.bounds_local = [0.0, 0.0, z, 1.0];
        world.insert(instance, mesh);
        instance
    };
    let (near, far, behind) = (at(-10.0), at(-100.0), at(10.0));
    let mut cache = SkinCache::new(device.clone());
    frame.update_in(&world, Some(&down_z()), &mut cache);
    let span = |instance| {
        world
            .get::<SkeletalMeshComponent>(instance)
            .unwrap()
            .span()
            .unwrap()
    };
    // Twice the sphere's radius over the height a view of one radian has
    // there.
    let height = 2.0 * (0.5f32).tan();
    assert!((span(near) - 2.0 / (10.0 * height)).abs() < 1e-3);
    assert!((span(far) - 2.0 / (100.0 * height)).abs() < 1e-3);
    assert!(span(behind) < span(near), "out of view counts for less");
}

// ── Cost ────────────────────────────────────────────────────────────────────

/// A grid mesh of `side`² vertices on two joints (weights across x), for the
/// cost table.
fn grid_mesh(side: u32) -> SkeletalMeshComponent {
    let mut mesh = skinned_mesh([Mat4::IDENTITY; 2]);
    let n = side as f32 - 1.0;
    let (mut vertices, mut skin, mut indices) = (Vec::new(), Vec::new(), Vec::new());
    for y in 0..side {
        for x in 0..side {
            let (u, v) = (x as f32 / n, y as f32 / n);
            vertices.push(PackedVertex::from_components(
                [u, v, 0.0],
                [0.0, 0.0, 1.0],
                [u, v],
                [1.0, 0.0, 0.0],
                1.0,
            ));
            skin.push(SkinVertex {
                joints: [0, 1, 0, 0],
                weights: [1.0 - u, u, 0.0, 0.0],
            });
        }
    }
    for y in 0..side - 1 {
        for x in 0..side - 1 {
            let i = y * side + x;
            indices.extend([i, i + 1, i + side, i + 1, i + side + 1, i + side]);
        }
    }
    mesh.mesh_sections[0].index_count = indices.len() as u32;
    mesh.vertices = vertices.into();
    mesh.skin_vertices = skin.into();
    mesh.indices = indices.into();
    mesh.bounds_local = [0.5, 0.5, 0.0, 0.8];
    mesh
}

/// What a crowd costs the CPU a frame: 10,000 characters on objects of their
/// own, of which each moves on to the next of 60 shared poses every other
/// frame.
#[test]
#[ignore = "a measurement: cargo test --release -- --ignored --nocapture"]
fn crowd_cost() {
    let Some((device, queue)) = device() else {
        return;
    };
    const HEADS: usize = 10_000;
    let mut world = mirrored_world(&device, &queue);
    let mut mesh = grid_mesh(16);
    mesh.loaded_mesh = Some(two_joints());
    mesh.bounds_local = [0.5, 0.5, 0.0, 0.8];
    let crowd: Vec<Entity> = (0..HEADS)
        .map(|i| {
            let owner = world.spawn();
            let at = pulsar_scene_model::TransformValue {
                position: [(i % 100) as f64, 0.0, -10.0 - (i / 100) as f64],
                ..Default::default()
            };
            world.insert(owner, pulsar_scene_model::Transform::new(at));
            let instance = world.spawn();
            let link = pulsar_scene_model::attachments::ComponentOwner::new(owner, true);
            world.insert(instance, link);
            world.insert(instance, mesh.clone());
            instance
        })
        .collect();
    let poses: Vec<_> = (0..60).map(|i| shared_pose(Vec3::X * i as f32)).collect();
    let view = SkinView {
        eye: glam::DVec3::new(50.0, 20.0, 20.0),
        ..down_z()
    };
    let mut cache = SkinCache::new(device.clone());
    let mut took = Vec::new();
    for frame in 0..90 {
        for (i, instance) in crowd.iter().enumerate() {
            show_shared_pose(&mut world, *instance, &poses[(i + frame / 2) % poses.len()]);
        }
        world.flush_gpu_mirror(&queue);
        let mut encoder = device.create_command_encoder(&Default::default());
        let started = std::time::Instant::now();
        cache.update(&world, Some(&view), &queue, &mut encoder);
        took.push(started.elapsed().as_secs_f32() * 1e3);
        queue.submit([encoder.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }
    let took = &mut took[30..];
    took.sort_by(f32::total_cmp);
    println!(
        "{HEADS} characters, {} ranges: {:.2} ms median, {:.2} ms at most",
        cache.len(),
        took[took.len() / 2],
        took[took.len() - 1]
    );
}

/// The skin pass, the deforming BLASes' refits and the TLAS build a frame,
/// in GPU time over pipelined frames (three in flight), for 1, 16 and 256
/// posed instances of a 10,000-vertex mesh, and for an unchanged pose.
/// Run by hand: `skin_cache_cost --ignored --nocapture`.
#[test]
#[ignore = "a cost table, run by hand"]
fn skin_cache_cost() {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        return;
    };
    let needed = wgpu::Features::TIMESTAMP_QUERY
        | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
        | wgpu::Features::EXPERIMENTAL_RAY_QUERY;
    if !adapter.features().contains(needed) {
        eprintln!("no timestamps or ray queries: skipped");
        return;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: needed,
        required_limits: helio::required_wgpu_limits(adapter.limits()),
        // The deforming BLASes need wgpu's experimental ray tracing.
        // SAFETY: wgpu asks the caller to accept that an experimental feature may have undefined
        // behaviour in it; this test accepts that for ray queries.
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        ..Default::default()
    }))
    .unwrap();
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let period = f64::from(queue.get_timestamp_period());
    println!("| instances x vertices | skin pass ms | BLAS refits ms | TLAS ms | CPU ms |");
    println!("|---|---|---|---|---|");
    // Posed but off-screen and past the traced range: a view looking away
    // from instances 5 km behind it.
    let away = SkinView {
        eye: glam::DVec3::ZERO,
        view_proj: helio_core::depth::perspective(1.0, 16.0 / 9.0, 0.1)
            * glam::camera::rh::view::look_to_mat4(Vec3::ZERO, -Vec3::Z, Vec3::Y),
        rays: helio_pass_mesh_rays::RayTracingSettings::default(),
    };
    // (instances, grid side: 100 is 10,000 vertices, 173 about 30,000).
    for (count, side, posed, culled) in [
        (1usize, 100u32, true, false),
        (16, 100, true, false),
        (50, 173, true, false),
        (256, 100, true, false),
        (256, 100, false, false),
        (256, 100, true, true),
    ] {
        let mut world = mirrored_world(&device, &queue);
        let mut instances = Vec::new();
        for _ in 0..count {
            let instance = world.spawn();
            let mut mesh = grid_mesh(side);
            if culled {
                mesh.bounds_local = [0.0, 0.0, 5000.0, 0.8];
            }
            world.insert(instance, mesh);
            instances.push(instance);
        }
        let mut cache = SkinCache::new(device.clone());
        let mut blas = helio_core::BlasManager::new(device.clone());
        let mut tlas = helio_core::TlasManager::new(device.clone(), count as u32);
        let ring: Vec<_> = (0..3)
            .map(|_| {
                (
                    device.create_query_set(&wgpu::QuerySetDescriptor {
                        label: None,
                        ty: wgpu::QueryType::Timestamp,
                        count: 4,
                    }),
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: None,
                        size: 32,
                        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    }),
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: None,
                        size: 32,
                        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }),
                )
            })
            .collect();
        // Per frame: skin pass, refits, TLAS (GPU ms) and CPU ms.
        let mut samples: Vec<[f64; 4]> = Vec::new();
        for frame in 0..90usize {
            if posed || frame < 2 {
                let angle = frame as f32 * 0.01;
                for &instance in &instances {
                    world
                        .get_mut::<SkeletalMeshComponent>(instance)
                        .unwrap()
                        .set_palette(vec![
                            Mat4::IDENTITY.to_cols_array_2d(),
                            Mat4::from_rotation_y(angle).to_cols_array_2d(),
                        ]);
                }
            }
            world.flush_gpu_mirror(&queue);
            let (queries, resolve, readback) = &ring[frame % 3];
            if frame >= 3 {
                // The frame three back, its timestamps.
                let slice = readback.slice(..);
                slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                let t: Vec<u64> = bytemuck::cast_slice(&slice.get_mapped_range().unwrap()).to_vec();
                readback.unmap();
                let back = frame - 3;
                if back >= 10 {
                    let ms = |a: u64, b: u64| b.saturating_sub(a) as f64 * period / 1e6;
                    let s = &mut samples[back - 10];
                    s[0] = ms(t[0], t[1]);
                    s[1] = ms(t[1], t[2]);
                    s[2] = ms(t[2], t[3]);
                }
            }
            let start = std::time::Instant::now();
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.write_timestamp(queries, 0);
            cache.update(&world, culled.then_some(&away), &queue, &mut encoder);
            encoder.write_timestamp(queries, 1);
            let store = world.gpu_mirror().unwrap().store();
            let index_pool = store
                .resolve_buffer_handle(helio_mesh_api::MESH_INDICES.key())
                .unwrap();
            let mut inputs = Vec::new();
            // `SKIN_COST_NO_RAYS=1`: the skin pass alone (no BLAS or TLAS).
            let no_rays = std::env::var_os("SKIN_COST_NO_RAYS").is_some();
            for (k, &instance) in instances.iter().enumerate() {
                if no_rays {
                    break;
                }
                // A culled instance is not skinned, so has no BLAS to refit.
                let Some(skin) = cache.instance(instance) else {
                    continue;
                };
                let indices =
                    SkeletalMeshComponent::indices_gpu_handle(store, instance.index()).unwrap();
                blas.build(
                    k as u64,
                    &mut encoder,
                    vec![helio_core::BlasSegment {
                        geometry: helio_core::BlasGeometry {
                            positions_revision: skin.revision,
                            topology_revision: 0,
                            vertices: cache.buffer(),
                            first_vertex: skin.cache_vertex,
                            vertex_count: skin.vertex_count,
                            vertex_stride: 32,
                            indices: Some(&index_pool.buffer),
                            first_index: indices.offset,
                            index_count: indices.count,
                        },
                        opaque: true,
                    }],
                    helio_core::Movability::Dynamic,
                )
                .unwrap();
                inputs.push(helio_core::TlasInstanceInput {
                    geometry_id: k as u64,
                    custom_data: 0,
                    transform: [
                        1.0, 0.0, 0.0, k as f32, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                    ],
                });
            }
            encoder.write_timestamp(queries, 2);
            if !inputs.is_empty() {
                tlas.build(&mut encoder, &inputs, &blas).unwrap();
            }
            encoder.write_timestamp(queries, 3);
            encoder.resolve_query_set(queries, 0..4, resolve, 0);
            encoder.copy_buffer_to_buffer(resolve, 0, readback, 0, 32);
            let cpu = start.elapsed().as_secs_f64() * 1e3;
            queue.submit([encoder.finish()]);
            if frame >= 10 {
                samples.push([0.0, 0.0, 0.0, cpu]);
            }
        }
        // The last three frames' GPU times were never read.
        samples.truncate(samples.len() - 3);
        let median = |i: usize| {
            let mut v: Vec<f64> = samples.iter().map(|s| s[i]).collect();
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        println!(
            "| {count} x {}k {} | {:.3} | {:.3} | {:.3} | {:.3} |",
            side * side / 1000,
            match (posed, culled) {
                (_, true) => "posed, off-screen and untraced",
                (true, _) => "posed",
                _ => "unchanged",
            },
            median(0),
            median(1),
            median(2),
            median(3)
        );
    }
}

// ── Morph targets ───────────────────────────────────────────────────────────

/// [`loaded_mesh`] with a target `smile`, which moves the second vertex up
/// and turns it from +z to +x, and a target `blink`, which moves the third.
fn morphing_mesh() -> SkeletalMeshComponent {
    let mut asset = SkeletalMeshAsset::clone(&two_joints());
    asset.morph_targets = vec!["smile".into(), "blink".into()];
    let mut mesh = loaded_mesh(&Arc::new(asset));
    let up = 1.0f32.to_bits();
    // Half of (1, 0, -1), in 511ths.
    let turn = 256 | (((-256i32) as u32) & 1023) << 20;
    // Where each vertex's entries begin and the last end, then the entries.
    mesh.morph_words = [4, 4, 9, 14, 0, 0, 0, up, turn, 1, 0, up, 0, 0].into();
    mesh.geometry_key = MeshGeometryKey(8);
    mesh
}

/// Both bones moved by `by`, with the morph targets' curves at `curves`.
fn face(mesh: &mut SkeletalMeshComponent, by: Vec3, curves: &[(&str, f32)]) {
    let bones: Arc<[String]> = ["a".to_string(), "b".to_string()].into();
    let curves = curves.iter().map(|(name, v)| (name.to_string(), *v));
    let bone = Mat4::from_translation(by).to_cols_array_2d();
    mesh.show_pose_with(bones, vec![bone; 2], Arc::new(curves.collect()));
}

/// A morph target moves its vertices before the skin does, with the motion
/// from its weight before, in an own and in a shared pose; one at 0 is the
/// mesh as it was.
#[test]
fn morph_targets_move_the_vertices_before_the_skin_does() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let frame = Frame {
        device: device.clone(),
        queue: queue.clone(),
    };
    let mut world = mirrored_world(&device, &queue);
    let (a, still) = (world.spawn(), world.spawn());
    let mut mesh = morphing_mesh();
    face(&mut mesh, Vec3::ZERO, &[]);
    world.insert(still, mesh.clone());
    face(&mut mesh, Vec3::ZERO, &[("smile", 0.5), ("speed", 9.0)]);
    world.insert(a, mesh);
    let mut cache = SkinCache::new(device.clone());
    frame.update(&world, &mut cache);

    let is = |cache: &SkinCache, instance, now: [Vec3; 3], before: [Vec3; 3]| {
        let got = frame.vertices(cache, instance);
        assert_eq!(got.len(), 3);
        for (i, v) in got.iter().enumerate() {
            assert!(close(v.position, now[i]), "{i}: {v:?}, want {}", now[i]);
            assert!(
                close(v.previous, before[i]),
                "{i}: {v:?}, was {}",
                before[i]
            );
        }
        Vec3::from(helio_frame_api::rays::stream::unpack_unit(got[1].normal))
    };
    let at = |by: Vec3, smile: f32, blink: f32| {
        [
            by,
            by + Vec3::new(1.0, 0.0, smile),
            by + Vec3::new(2.0, blink, 0.0),
        ]
    };
    let rest = at(Vec3::ZERO, 0.0, 0.0);
    assert!(is(&cache, still, rest, rest).distance(Vec3::Z) < 1e-4);
    // Its first pose has no motion, and the normal is half way.
    let half = at(Vec3::ZERO, 0.5, 0.0);
    let normal = is(&cache, a, half, half);
    assert!(normal.distance(Vec3::new(1.0, 0.0, 1.0).normalize()) < 0.01);

    // Only the face moves: the motion is the targets' alone.
    face(
        &mut world.get_mut::<SkeletalMeshComponent>(a).unwrap(),
        Vec3::ZERO,
        &[("smile", 1.0), ("blink", 2.0)],
    );
    frame.update(&world, &mut cache);
    assert_eq!(cache.frame_counts(), (1, 3), "the still one is not posed");
    let full = at(Vec3::ZERO, 1.0, 2.0);
    assert!(is(&cache, a, full, half).distance(Vec3::X) < 0.01);

    // Then the bones too, and one target goes back to 0.
    face(
        &mut world.get_mut::<SkeletalMeshComponent>(a).unwrap(),
        Vec3::X * 5.0,
        &[("blink", 1.0)],
    );
    frame.update(&world, &mut cache);
    is(&cache, a, at(Vec3::X * 5.0, 0.0, 1.0), full);

    // The same again costs nothing; what is set on the mesh wins.
    frame.update(&world, &mut cache);
    assert_eq!(cache.frame_counts(), (0, 0));
    (world.get_mut::<SkeletalMeshComponent>(a).unwrap()).set_morph_target("blink", Some(0.0));
    frame.update(&world, &mut cache);
    is(
        &cache,
        a,
        at(Vec3::X * 5.0, 0.0, 0.0),
        at(Vec3::X * 5.0, 0.0, 1.0),
    );

    // One pose for both: the one with a target of its own is another shape.
    let bones: Arc<[String]> = ["a".to_string(), "b".to_string()].into();
    let curves = [("smile".to_string(), 1.0), ("blink".to_string(), 1.0)];
    let pose = Arc::new(SharedPose::new(
        bones,
        vec![Mat4::from_translation(Vec3::Y).to_cols_array_2d(); 2],
        Arc::new(curves.into()),
    ));
    for instance in [a, still] {
        show_shared_pose(&mut world, instance, &pose);
    }
    frame.update(&world, &mut cache);
    let (open, shut) = (at(Vec3::Y, 1.0, 0.0), at(Vec3::Y, 1.0, 1.0));
    is(&cache, a, open, open);
    is(&cache, still, shut, shut);
}
