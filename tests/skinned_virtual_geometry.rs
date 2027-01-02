//! A character that asks for virtual geometry, from its file to the pose its clusters are drawn
//! in: its cluster data is prepared for the placed component and kept beside its mesh, the host
//! of a renderer loads it from there, and the skin cache publishes the poses the instances show.
//!
//! One test, because the project path links resolve against is a process global. Its last part
//! needs a GPU adapter (lavapipe works). Run with `--features meshes_plugin/prepare`.
#![cfg(feature = "prepare")]
#![expect(clippy::disallowed_methods)]

use std::sync::Arc;
use std::time::{Duration, Instant};

use asset_preparation::Placed;
use glam::{Mat4, Vec3};
use helio_component::skinning::SharedPose;
use helio_vg_format::skin::PoseRow;
use helio_vg_stream::{VgRuntimeSettings, VgeoBytes, VgeoSource as _};
use meshes_component::components::{SkeletalMeshComponent, show_own_pose, show_shared_pose};
use meshes_component::skin_cache::SkinCache;
use meshes_component::vg_settings::VirtualGeometrySettings;
use meshes_component::virtual_geometry_host::VirtualGeometryHost;
// The plugin as the editor links it: its root, with every registration.
use meshes_plugin as _;
use pulsar_reflection::{AssetKind as _, SkeletalMeshAssetKind};
use pulsar_scenedb::gpu::{
    EngineGpuContext, GpuMirrorHandle, RegionClassConfig, SceneGpuConfig, SceneGpuStore,
};
use pulsar_scenedb::{Entity, World};
use skeletal_assets::skmesh::{Joint, MeshLod, MeshSection, SkeletalMeshAsset, SkinnedVertex};

/// A tube along x with a joint at each end's half, and two levels of detail.
fn limb() -> SkeletalMeshAsset {
    let lod = |along: u32, around: u32, screen_size_threshold: f32| {
        let vertices = (0..=along).flat_map(|i| {
            (0..around).map(move |j| {
                let (x, a) = (
                    i as f32 / along as f32,
                    std::f32::consts::TAU * j as f32 / around as f32,
                );
                let far = ((x - 0.4) * 5.0).clamp(0.0, 1.0);
                SkinnedVertex {
                    position: [x * 2.0, 0.2 * a.cos(), 0.2 * a.sin()],
                    normal: [0.0, a.cos(), a.sin()],
                    uv: [x, a],
                    joints: [0, 1, 0, 0],
                    weights: [1.0 - far, far, 0.0, 0.0],
                }
            })
        });
        let at = |i: u32, j: u32| i * around + j % around;
        let indices: Vec<u32> = (0..along)
            .flat_map(|i| (0..around).map(move |j| (i, j)))
            .flat_map(|(i, j)| {
                let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1));
                [a, c, b, b, c, d]
            })
            .collect();
        let index_count = indices.len() as u32;
        let sections = vec![MeshSection {
            first_index: 0,
            index_count,
            material_slot: 0,
        }];
        MeshLod {
            screen_size_threshold,
            vertices: vertices.collect(),
            indices,
            sections,
            morphs: Vec::new(),
        }
    };
    let mut asset = SkeletalMeshAsset::new(None);
    asset.joints = [("upper", 0.0), ("lower", -1.0)]
        .map(|(bone, x)| Joint {
            bone: bone.into(),
            inverse_bind: Mat4::from_translation(Vec3::X * x).to_cols_array(),
        })
        .to_vec();
    asset.lods = vec![lod(96, 64, 1.0), lod(24, 16, 0.3)];
    asset
}

fn mirrored(world: &mut World, device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>) {
    let ctx = EngineGpuContext::new(device.clone(), queue.clone());
    let classes = vec![RegionClassConfig {
        capacity: 64,
        max_resident_cells: 1,
    }];
    let config = SceneGpuConfig {
        classes,
        tombstone_headroom: 8,
        max_cells_metadata: 16,
    };
    let store = SceneGpuStore::new(&ctx, config);
    SkeletalMeshComponent::register_gpu_columns_growable(&store, 16, device);
    world.attach_gpu_mirror(GpuMirrorHandle::new(Arc::new(store), queue.clone()));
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

/// Where `entity`'s pose, and the one before it, have the point at `x` of joint 1, as the
/// table says it.
fn shown(table: &[[u32; 4]], entity: Entity, x: f32) -> Option<[f32; 2]> {
    let row: PoseRow = bytemuck::cast(*table.get(entity.index() as usize)?);
    let at = |first: u32| {
        let m = table[first as usize + 3].map(f32::from_bits);
        m[0] * x + m[3]
    };
    (row.joints == 2).then(|| [at(row.now), at(row.before)])
}

#[test]
fn a_character_is_prepared_beside_its_mesh_loaded_and_posed() {
    let project = tempfile::tempdir().unwrap();
    let root = project.path().canonicalize().unwrap();
    engine_state::EngineContext::new().set_global();
    engine_state::set_project_path(root.display().to_string());
    let index = engine_fs::open_project_file_index(&root)
        .unwrap()
        .expect("local index");
    let asset = limb();
    let mesh = root.join("hero.skmesh");
    std::fs::write(&mesh, asset.encode()).unwrap();
    index.refresh_path(&mesh).unwrap();
    index
        .record_typed_asset_id(
            SkeletalMeshAssetKind::KIND,
            asset.id.to_ref().as_str(),
            &mesh,
        )
        .unwrap();
    let clusters = root.join("hero.skmesh.vgeo");

    let component = |virtual_geometry: bool| {
        let mut component = SkeletalMeshComponent::default();
        component.mesh = Some(asset.id.to_ref());
        component.virtual_geometry = virtual_geometry;
        component.attach_assets();
        component
    };
    let prepare = |virtual_geometry: bool| {
        let placed = Placed {
            class_name: "SkeletalMeshComponent".into(),
            data: serde_json::to_value(component(virtual_geometry)).expect("the component saves"),
        };
        asset_preparation::prepare_placed(&root, placed).wait()
    };
    assert_eq!(prepare(false), Ok(()));
    assert!(!clusters.exists(), "nobody asked");
    assert_eq!(prepare(true), Ok(()));
    let built = std::fs::read(&clusters).expect("the cluster data is beside the mesh");
    let header = VgeoBytes::new(built).unwrap().header();
    let modified = std::fs::metadata(&clusters).unwrap().modified().unwrap();

    // The host of a renderer finds it there.
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut world = World::new();
    mirrored(&mut world, &device, &queue);
    let [plain, own, first, second] = [false, true, true, true].map(|on| {
        let entity = world.spawn();
        world.insert(entity, component(on));
        entity
    });
    assert!(
        world.resolve_assets_blocking(Duration::from_secs(60)),
        "the mesh did not load"
    );
    let mut host = VirtualGeometryHost::new();
    let copies = VirtualGeometrySettings::default().copies();
    let settings = VgRuntimeSettings {
        meshes: true,
        ..Default::default()
    };
    let mirror = world.gpu_mirror().unwrap().clone();
    let started = Instant::now();
    let held = |host: &VirtualGeometryHost| host.runtime().asset_memory();
    while held(&host).is_empty() {
        assert!(
            started.elapsed().as_secs() < 60,
            "the host never offered the character"
        );
        host.sync(&world, &mirror, settings, copies);
        std::thread::sleep(Duration::from_millis(5));
    }
    let offered = held(&host);
    assert_eq!(offered.len(), 1, "one mesh, however many show it");
    assert_eq!(offered[0].content, header.content_id);
    assert_eq!(offered[0].report.name, "hero.skmesh");
    assert_eq!(
        std::fs::metadata(&clusters).unwrap().modified().unwrap(),
        modified,
        "not built again"
    );
    assert!(host.draws(), "no renderer declined");

    // The poses: each instance's own, one shared, none for the one drawn classically.
    let frame = |world: &World, cache: &mut SkinCache| -> Vec<[u32; 4]> {
        world.flush_gpu_mirror(&queue);
        let mut encoder = device.create_command_encoder(&Default::default());
        cache.update(world, None, &queue, &mut encoder);
        queue.submit([encoder.finish()]);
        let poses = cache.poses().expect("something shows a pose");
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: poses.buffer.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&poses.buffer, 0, &staging, 0, staging.size());
        queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();

        bytemuck::cast_slice(&staging.slice(..).get_mapped_range().unwrap()).to_vec()
    };
    let bones: Arc<[String]> = ["upper".to_string(), "lower".to_string()].into();
    // The lower bone `by` further along than at rest.
    let pose = |by: f32| {
        [0.0, 1.0 + by]
            .map(|x| Mat4::from_translation(Vec3::X * x).to_cols_array_2d())
            .to_vec()
    };
    let mut cache = SkinCache::new(device.clone());
    cache.set_clusters(host.draws());
    for entity in [plain, own] {
        show_own_pose(
            &mut world,
            entity,
            bones.clone(),
            pose(1.0),
            Default::default(),
        );
    }
    let together = Arc::new(SharedPose::new(
        bones.clone(),
        pose(5.0),
        Default::default(),
    ));
    for entity in [first, second] {
        show_shared_pose(&mut world, entity, &together);
    }
    let table = frame(&world, &mut cache);
    assert_eq!(shown(&table, plain, 1.5), None);
    assert_eq!(shown(&table, own, 1.5), Some([2.5, 2.5]));
    assert_eq!(shown(&table, first, 1.5), Some([6.5, 6.5]));
    assert_eq!(
        table[first.index() as usize],
        table[second.index() as usize],
        "held once"
    );
    show_own_pose(
        &mut world,
        own,
        bones.clone(),
        pose(2.0),
        Default::default(),
    );
    let table = frame(&world, &mut cache);
    assert_eq!(
        shown(&table, own, 1.5),
        Some([3.5, 2.5]),
        "it moved from the pose before"
    );
    let table = frame(&world, &mut cache);
    assert_eq!(shown(&table, own, 1.5), Some([3.5, 3.5]), "and stopped");

    // Turned on with no new pose: the one it shows.
    world
        .get_mut::<SkeletalMeshComponent>(plain)
        .unwrap()
        .virtual_geometry = true;
    let table = frame(&world, &mut cache);
    assert_eq!(shown(&table, plain, 1.5), Some([2.5, 2.5]));

    // Nobody shows it any more: its pages may go.
    for entity in [plain, own, first, second] {
        world
            .get_mut::<SkeletalMeshComponent>(entity)
            .unwrap()
            .virtual_geometry = false;
    }
    host.sync(&world, &mirror, settings, copies);
    assert!(held(&host).is_empty());
}
