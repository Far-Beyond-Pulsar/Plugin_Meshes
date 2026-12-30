//! GPU run of the virtual-geometry instance derivation against hand-built
//! scene-join-shaped inputs: which static-mesh instances become VG-active,
//! with which flags, and which objects the authored LOD must skip.

// The plugin as a game links it: its root, with every registration.
use meshes_plugin as _;

use bytemuck::Zeroable;
use helio_core::{
    BufferHandle, BufferKey, SceneBufferProjection, SceneDerivation, SceneDerivationContext,
};
use helio_mesh_api::{INSTANCE_FLAG_SKINNED, INSTANCE_FLAG_VIRTUAL_GEOMETRY, StaticObjectRow};
use helio_vg_format::{
    GpuVgInstance, INST_CONE_CULL, INST_ENABLED, INST_FORCE_ROOT_ONLY, INST_LOD_SUPPRESS,
    INST_SHADOW_CASTER, INST_SKINNED, INST_TIER_SHIFT, TierLock,
};
use meshes_component::components::VgOverrideGpu;
use meshes_component::virtual_geometry_instances::{
    LOD_SUPPRESSED_KEY, PlantTable, VG_ASSET_READY_FLAG_READY, VG_ASSET_READY_KEY,
    VG_INSTANCE_COUNT_KEY, VG_INSTANCES_KEY, VgAssetReadyRow, VgInstanceKeys,
    VirtualGeometryInstances,
};
use std::sync::Arc;

fn gpu() -> (Arc<wgpu::Device>, Arc<wgpu::Queue>) {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .expect("the VG derivation test requires a local adapter");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .expect("device");
    (Arc::new(device), Arc::new(queue))
}

fn upload<T: bytemuck::Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    rows: &[T],
    generation: u64,
) -> BufferHandle {
    let bytes = bytemuck::cast_slice(rows);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("VG test input"),
        size: bytes.len().max(4) as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytes);
    BufferHandle {
        buffer,
        epoch: 1,
        row_bytes: std::mem::size_of::<T>() as u64,
        content_generation: generation,
    }
}

fn read<T: bytemuck::Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    handle: &BufferHandle,
    rows: usize,
) -> Vec<T> {
    let bytes = (rows * std::mem::size_of::<T>()) as u64;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("VG test readback"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&handle.buffer, 0, &staging, 0, bytes);
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let mapped = staging.slice(..).get_mapped_range().expect("range");
    let out = mapped
        .chunks_exact(std::mem::size_of::<T>())
        .map(bytemuck::pod_read_unaligned::<T>)
        .collect();
    drop(mapped);
    staging.unmap();
    out
}

/// A `static_objects` row: mesh slot, generation, a model matrix with the
/// given axis scales, and the instance's virtual-geometry choice.
fn object_row(slot: u32, mesh_generation: u32, scale: [f32; 3]) -> StaticObjectRow {
    let mut row = StaticObjectRow::zeroed();
    row.mesh_slot = slot;
    row.mesh_generation = mesh_generation;
    row.transform = [
        [scale[0], 0.0, 0.0, 0.0],
        [0.0, scale[1], 0.0, 0.0],
        [0.0, 0.0, scale[2], 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    row.flags = INSTANCE_FLAG_VIRTUAL_GEOMETRY;
    row
}

/// Asset content ids, as four `u32` words (low first).
const A: [u32; 4] = [100, 0, 0, 1];
const B: [u32; 4] = [200, 0, 0, 1];
const C: [u32; 4] = [5, 0, 0, 2];
const D: [u32; 4] = [999, 0, 0, 1];

fn ready_row(content: [u32; 4], asset_slot: u32, flags: u32) -> VgAssetReadyRow {
    VgAssetReadyRow {
        content,
        asset_slot,
        flags,
        _pad: [0; 2],
    }
}

struct Scene {
    projection: SceneBufferProjection,
}

/// Eight mesh instances (rows 0..8 own objects 10..18); instance 4 does not
/// ask for virtual geometry. VG components at entity rows 20 (object 14,
/// tuning only: it does not make instance 4 active) and 21 (object 11, SW
/// tier, root only, error scale 2).
fn scene(device: &wgpu::Device, queue: &wgpu::Queue, asset_generation: u64) -> Scene {
    let keys = VgInstanceKeys::standard();
    let owner = |object: u32| [object, 7u32, 1u32];
    let mut owners = vec![[0u32; 3]; 24];
    for i in 0..8u32 {
        owners[i as usize] = owner(10 + i);
    }
    owners[20] = owner(14);
    owners[21] = owner(11);

    let section_handles: Vec<[u32; 2]> = (0..8).map(|i| [i, 1]).collect();
    // Instance asset identities (content ids, `StaticMeshDraw::vg_asset`): A
    // and B are ready assets, C is known but not ready, D is unknown. C's
    // high word sorts it after B whatever its low word, so the GPU search
    // compares all four words.
    let vg_assets: Vec<[u32; 4]> = [A, B, C, A, A, D, A, A].to_vec();

    let mut objects: Vec<StaticObjectRow> = (0..8).map(|i| object_row(i, 8, [1.0; 3])).collect();
    objects[3] = object_row(3, 8, [-1.0, 1.0, 1.0]); // mirrored
    objects[4].flags = 0; // virtual geometry off for this instance
    objects[6] = object_row(6, 8, [1.0, 2.0, 1.0]); // non-uniform
    objects[6].flags |= INSTANCE_FLAG_SKINNED;
    objects[7] = object_row(7, 0, [1.0; 3]); // not placed by the join

    let mut override_handles = vec![[0u32; 2]; 24];
    override_handles[20] = [0, 1];
    override_handles[21] = [1, 1];
    let overrides = [
        VgOverrideGpu {
            flags: 0,
            lod_error_scale: 1.0,
        },
        // Component rows never carry `INST_ENABLED`; the derivation adds it. What the object
        // row says (here: not skinned) is not the component's to say.
        VgOverrideGpu {
            flags: INST_FORCE_ROOT_ONLY
                | INST_SKINNED
                | ((TierLock::SwRaster as u32) << INST_TIER_SHIFT),
            lod_error_scale: 2.0,
        },
    ];
    let ready = [
        ready_row(A, 5, VG_ASSET_READY_FLAG_READY),
        ready_row(B, 6, VG_ASSET_READY_FLAG_READY),
        ready_row(C, 7, 0),
        VgAssetReadyRow::PADDING,
    ];

    let projection = SceneBufferProjection::from_handles([
        (keys.owners, upload(device, queue, &owners, 1)),
        (keys.generations, upload(device, queue, &[7u32; 32], 1)),
        (
            keys.override_handles,
            upload(device, queue, &override_handles, 1),
        ),
        (keys.overrides, upload(device, queue, &overrides, 1)),
        (
            keys.section_handles,
            upload(device, queue, &section_handles, 1),
        ),
        (keys.vg_assets, upload(device, queue, &vg_assets, 1)),
        (
            BufferKey::of("static_objects"),
            upload(device, queue, &objects, 1),
        ),
        (
            VG_ASSET_READY_KEY,
            upload(device, queue, &ready, asset_generation),
        ),
    ]);
    Scene { projection }
}

fn derive(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    derivation: &mut VirtualGeometryInstances,
    projection: &SceneBufferProjection,
) -> (Vec<GpuVgInstance>, Vec<u32>, bool) {
    let mut encoder = device.create_command_encoder(&Default::default());
    let output = derivation.derive(
        &SceneDerivationContext {
            device,
            queue,
            inputs: projection,
            world_origin: glam::DVec3::ZERO,
        },
        &mut encoder,
    );
    queue.submit([encoder.finish()]);
    let get = |key: BufferKey| {
        output
            .buffers
            .iter()
            .find(|(k, _)| *k == key)
            .unwrap_or_else(|| panic!("{key:?} not published"))
            .1
            .clone()
    };
    let count = read::<u32>(device, queue, &get(VG_INSTANCE_COUNT_KEY), 1)[0] as usize;
    let rows = read::<GpuVgInstance>(device, queue, &get(VG_INSTANCES_KEY), count.max(1));
    let suppressed_handle = get(LOD_SUPPRESSED_KEY);
    let suppressed_rows = (suppressed_handle.buffer.size() / 4) as usize;
    let suppressed = read::<u32>(device, queue, &suppressed_handle, suppressed_rows);
    (rows[..count].to_vec(), suppressed, output.recorded)
}

#[test]
fn ready_placed_enabled_instances_become_active_with_derived_flags() {
    let (device, queue) = gpu();
    let mut derivation = VirtualGeometryInstances::new(&device, VgInstanceKeys::standard());
    let scene = scene(&device, &queue, 1);
    let (rows, suppressed, recorded) = derive(&device, &queue, &mut derivation, &scene.projection);
    assert!(recorded);

    // Instances 0, 1, 3 and 6 are active, in instance order. 2: asset not
    // ready, 4: virtual geometry off, 5: asset unknown, 7: not placed.
    assert_eq!(rows.len(), 4, "{rows:?}");

    // Every instance has one section (`section_handles`), carried in the flags.
    let one_section = 1 << helio_vg_format::INST_SECTION_SHIFT;
    let defaults =
        INST_ENABLED | INST_SHADOW_CASTER | INST_LOD_SUPPRESS | INST_CONE_CULL | one_section;
    assert_eq!(
        rows[0],
        GpuVgInstance {
            asset_slot: 5,
            flags: defaults,
            lod_error_scale: 1.0,
            object_row: 0
        }
    );

    // Authored overrides replace the defaults; derived bits are still set.
    let authored = INST_ENABLED
        | INST_FORCE_ROOT_ONLY
        | INST_LOD_SUPPRESS
        | INST_CONE_CULL
        | ((TierLock::SwRaster as u32) << INST_TIER_SHIFT)
        | one_section;
    assert_eq!(
        rows[1],
        GpuVgInstance {
            asset_slot: 6,
            flags: authored,
            lod_error_scale: 2.0,
            object_row: 1
        }
    );
    assert_eq!(rows[1].tier_lock(), TierLock::SwRaster);

    // Mirrored and non-uniformly scaled instances are active like any other:
    // cone culling is asked for on every instance, and `vg_cull.wgsl`
    // (`cone_cull_allowed`) applies it only where the transform permits.
    assert_eq!(rows[2].object_row, 3);
    assert_eq!(rows[2].flags, defaults);
    assert_eq!(rows[3].object_row, 6);
    // Its joints place its clusters.
    assert_eq!(rows[3].flags, defaults | INST_SKINNED);

    // The authored LOD must skip exactly the objects of active instances
    // (objects 10, 11, 13, 16); never those of inactive ones.
    for object in 0..suppressed.len() {
        let expected = matches!(object, 10 | 11 | 13 | 16);
        assert_eq!(suppressed[object] != 0, expected, "object {object}");
    }
}

/// What a rigid frame holds is virtual geometry like anything else: the culls and the drawers place
/// its row by the frame. Only a composed plant is not composed there: it is drawn as any other mesh.
#[test]
fn an_instance_in_a_rigid_frame_is_virtual_geometry() {
    let (device, queue) = gpu();
    // Instance 0 is a plant and instance 1 virtual geometry, both in `space`.
    let drawn = |space: u32| {
        let mut derivation = VirtualGeometryInstances::new(&device, VgInstanceKeys::standard());
        let plants = PlantTable::default();
        plants.set(0, Some(([1, 2, 3, 4], A)));
        derivation.set_plants(plants);
        let mut scene = scene(&device, &queue, 1);
        let mut objects: Vec<StaticObjectRow> =
            (0..8).map(|i| object_row(i, 8, [1.0; 3])).collect();
        for object in &mut objects[..2] {
            object.flags = helio_mesh_api::set_coordinate_space(object.flags, space);
        }
        scene.projection.insert(
            BufferKey::of("static_objects"),
            upload(&device, &queue, &objects, 1),
        );
        let (rows, suppressed, _) = derive(&device, &queue, &mut derivation, &scene.projection);
        let rows: Vec<u32> = rows.iter().map(|row| row.object_row).collect();
        (rows, [suppressed[10] != 0, suppressed[11] != 0])
    };
    // 2: asset not ready, 5: asset unknown.
    assert_eq!(drawn(0), (vec![1, 3, 4, 6, 7], [true, true]));
    assert_eq!(drawn(3), (vec![0, 1, 3, 4, 6, 7], [true, true]));
}

#[test]
fn the_derivation_follows_readiness_and_the_global_switch() {
    let (device, queue) = gpu();
    let mut derivation = VirtualGeometryInstances::new(&device, VgInstanceKeys::standard());
    let control = derivation.control();
    let mut scene = scene(&device, &queue, 1);
    let (rows, _, _) = derive(&device, &queue, &mut derivation, &scene.projection);
    assert_eq!(rows.len(), 4);

    // Unchanged inputs do not record work again.
    let (_, _, recorded) = derive(&device, &queue, &mut derivation, &scene.projection);
    assert!(!recorded);

    // The streamer finishing asset C makes instance 2 active.
    let ready = [
        ready_row(A, 5, 1),
        ready_row(B, 6, 1),
        ready_row(C, 7, 1),
        VgAssetReadyRow::PADDING,
    ];
    scene
        .projection
        .insert(VG_ASSET_READY_KEY, upload(&device, &queue, &ready, 2));
    let (rows, suppressed, recorded) = derive(&device, &queue, &mut derivation, &scene.projection);
    assert!(recorded);
    assert_eq!(rows.len(), 5);
    assert_eq!(rows[2].asset_slot, 7);
    assert_ne!(suppressed[12], 0);

    // Turning virtual geometry off empties everything, flags included.
    control.set_enabled(false);
    let (rows, suppressed, recorded) = derive(&device, &queue, &mut derivation, &scene.projection);
    assert!(recorded);
    assert!(rows.is_empty());
    assert!(suppressed.iter().all(|&flag| flag == 0));
}

#[test]
fn missing_inputs_publish_empty_outputs() {
    let (device, queue) = gpu();
    let mut derivation = VirtualGeometryInstances::new(&device, VgInstanceKeys::standard());
    let projection = SceneBufferProjection::from_handles([]);
    let (rows, suppressed, _) = derive(&device, &queue, &mut derivation, &projection);
    assert!(rows.is_empty());
    assert!(suppressed.iter().all(|&flag| flag == 0));
}
