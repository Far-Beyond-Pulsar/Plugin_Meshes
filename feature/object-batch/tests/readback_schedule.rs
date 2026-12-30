//! The material keys the draws need reach the CPU, whatever the frames after a
//! full run do.
//!
//! The batch copies its range tables back to the CPU one frame behind its run.
//! The copy of a fresh batch's first run used to be taken before that run had
//! executed, and a following frame that only moved objects took none, so a
//! batch built while anything moved (a graph rebuilt by a changed renderer
//! setting) published empty tables for good. With no keys the G-buffer drew
//! every group, blended ones included, with the default opaque material:
//! blended dirt decals showed as flat grey patches over the walls.
//!
//! The same frame-by-frame harness shows that a moved world origin is not
//! motion.

use bytemuck::Zeroable;
use helio_core::StandalonePorts;
use helio_core::{BufferHandle, GpuCameraUniforms, PrepareContext, RenderPass};
use helio_mesh_api::GpuInstanceData;
use helio_mesh_host::StaticObjectComponent;
use helio_pass_object_batch::{BatchInputs, BatchRun, ObjectBatchPass};
use wgpu::util::DeviceExt;

/// Distinct material graphs, one object each.
const KEYS: u32 = 3;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_limits: adapter.limits(),
                ..Default::default()
            })
            .await
            .ok()
    })
}

struct Frames {
    device: wgpu::Device,
    queue: wgpu::Queue,
    camera: wgpu::Buffer,
    objects: wgpu::Buffer,
    materials: wgpu::Buffer,
    structure: wgpu::Buffer,
    /// The objects' content generation: moves every frame, as it does while
    /// anything in the scene moves.
    placements: u64,
    world_origin: glam::DVec3,
    /// The scene join's structure marker: moves when an object comes, goes or
    /// changes what it draws. `None`: no join feeds the batch.
    members: Option<u64>,
}

impl Frames {
    fn new(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        let rows: Vec<StaticObjectComponent> = (0..KEYS)
            .map(|i| {
                let mut row = StaticObjectComponent::zeroed();
                row.mesh_generation = 1;
                row.material_generation = 1;
                row.mesh_slot = i;
                row.index_count = 3;
                row.bounds = [i as f32, 0.0, 0.0, 1.0];
                row.graph_hash_lo = i + 1;
                row.transform = glam::Mat4::IDENTITY.to_cols_array_2d();
                row
            })
            .collect();
        let buffer = |contents: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        let objects = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&rows),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        // Zeroed material rows: opaque, deferred.
        let materials = buffer(&[0u8; 4096]);
        let structure = buffer(&[0u8; 16]);
        let camera = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (std::mem::size_of::<GpuCameraUniforms>() * 2) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        Self {
            device,
            queue,
            camera,
            objects,
            materials,
            structure,
            placements: 0,
            world_origin: glam::DVec3::ZERO,
            members: Some(1),
        }
    }

    /// Places every object at `position`, in the world.
    fn place(&self, position: glam::DVec3) {
        let relative = (position - self.world_origin).as_vec3();
        let transform = glam::Mat4::from_translation(relative).to_cols_array_2d();
        for row in 0..u64::from(KEYS) {
            self.queue.write_buffer(
                &self.objects,
                row * std::mem::size_of::<StaticObjectComponent>() as u64
                    + std::mem::offset_of!(StaticObjectComponent, transform) as u64,
                bytemuck::bytes_of(&transform),
            );
        }
    }

    /// Puts every object in coordinate space `space`, its transform as it is.
    fn enter_space(&self, space: u32) {
        let flags = helio_mesh_api::set_coordinate_space(0, space);
        for row in 0..u64::from(KEYS) {
            self.queue.write_buffer(
                &self.objects,
                row * std::mem::size_of::<StaticObjectComponent>() as u64
                    + std::mem::offset_of!(StaticObjectComponent, flags) as u64,
                bytemuck::bytes_of(&flags),
            );
        }
    }

    /// Where the first instance is, and was a frame ago.
    fn first_instance(&self, pass: &ObjectBatchPass) -> (glam::Vec3, glam::Vec3) {
        let bytes = std::mem::size_of::<GpuInstanceData>() as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(pass.instances_buffer(), 0, &staging, 0, bytes);
        self.queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let mapped = staging.slice(..).get_mapped_range().unwrap();
        let instance: GpuInstanceData = bytemuck::pod_read_unaligned(&mapped);
        let at = |model: [f32; 16]| glam::vec3(model[12], model[13], model[14]);
        (at(instance.model), at(instance.prev_model))
    }

    /// One frame as the graph runs it: `prepare`, then the recorded run,
    /// submitted after.
    fn frame(&mut self, pass: &mut ObjectBatchPass) -> BatchRun {
        self.placements += 1;
        let handle = |buffer: &wgpu::Buffer, content_generation| BufferHandle {
            buffer: buffer.clone(),
            epoch: 1,
            row_bytes: 0,
            content_generation,
        };
        let objects = handle(&self.objects, self.placements);
        let materials = handle(&self.materials, 1);
        let structure = self.members.map(|members| handle(&self.structure, members));
        let inputs = BatchInputs {
            static_objects: Some(&objects),
            materials: Some(&materials),
            structure: structure.as_ref(),
            ..BatchInputs::default()
        };
        let ports = StandalonePorts::new(pass.ports());
        let camera_data = GpuCameraUniforms::zeroed();
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let run = pass.frame_for_testing(
            &PrepareContext {
                device: &self.device,
                queue: &self.queue,
                frame_num: self.placements,
                camera: &self.camera,
                camera_data: &camera_data,
                camera_generation: 0,
                scene_signature: 0,
                ports: ports.read(),
                resize: false,
                width: 64,
                height: 64,
                display: [64, 64],
                delta_time: 0.016,
                time: 0.0,
                time_delta: 0.016,
                world_origin: self.world_origin,
                owns_device: true,
                uploads: None,
            },
            &inputs,
            &mut encoder,
        );
        self.queue.submit([encoder.finish()]);
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        run
    }
}

#[test]
fn a_new_batch_whose_objects_keep_moving_still_reads_its_keys_back() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut frames = Frames::new(device, queue);
    let mut pass = ObjectBatchPass::new(&frames.device);
    assert_eq!(frames.frame(&mut pass), BatchRun::Full);
    // Every later frame only moves objects.
    for _ in 0..8 {
        assert_eq!(frames.frame(&mut pass), BatchRun::Placements);
    }
    assert_eq!(
        pass.opaque_ranges().len() as u32,
        KEYS,
        "the first run's material keys were never read back"
    );
    assert_eq!(pass.instance_count(), KEYS);
}

/// Objects that only move are no news to what follows the object set (the shadow
/// atlas visits every face for it).
#[test]
fn only_a_changed_object_set_is_a_structure_change() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut frames = Frames::new(device, queue);
    let mut pass = ObjectBatchPass::new(&frames.device);
    frames.frame(&mut pass);
    assert!(pass.structure_changed(), "the first objects came");
    for members in 2..4 {
        for _ in 0..4 {
            assert_eq!(frames.frame(&mut pass), BatchRun::Placements);
            assert!(!pass.structure_changed(), "objects only moved");
        }
        frames.members = Some(members);
        assert_eq!(frames.frame(&mut pass), BatchRun::Full);
        assert!(pass.structure_changed(), "the object set changed");
    }
    // Without a join nothing tells a move from a change of the set.
    frames.members = None;
    for _ in 0..2 {
        frames.frame(&mut pass);
        assert!(pass.structure_changed());
    }
}

#[test]
fn a_replacement_batch_knows_the_keys_before_it_has_run() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut frames = Frames::new(device, queue);
    let mut old = ObjectBatchPass::new(&frames.device);
    for _ in 0..8 {
        frames.frame(&mut old);
    }
    let mut new = ObjectBatchPass::new(&frames.device);
    assert!(new.inherit_persistent_state(&mut old));
    assert_eq!(new.opaque_ranges().len() as u32, KEYS);
    // Its own first frames never publish anything emptier.
    for _ in 0..8 {
        frames.frame(&mut new);
        assert_eq!(new.opaque_ranges().len() as u32, KEYS);
    }
}

/// The renderer moves its world origin in whole steps while the camera travels.
/// Every row's position changes with it, and none of the objects moved.
#[test]
fn a_moved_world_origin_is_not_motion() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut frames = Frames::new(device, queue);
    let mut pass = ObjectBatchPass::new(&frames.device);
    let world = glam::DVec3::new(1000.0, 2.0, -3.0);
    frames.place(world);
    frames.frame(&mut pass);
    frames.frame(&mut pass);

    frames.world_origin = glam::DVec3::new(1024.0, 0.0, -2048.0);
    frames.place(world);
    assert_eq!(frames.frame(&mut pass), BatchRun::Placements);
    let (now, before) = frames.first_instance(&pass);
    assert_eq!(now, glam::vec3(-24.0, 2.0, 2045.0));
    assert_eq!(before, now, "an object that stands still has no motion");

    // It moves in the frame after: the origin is the same one again.
    frames.place(world + glam::DVec3::X);
    frames.frame(&mut pass);
    let (now, before) = frames.first_instance(&pass);
    assert_eq!(now - before, glam::Vec3::X);

    // In a rigid frame the rows are relative to the frame: they stay as they are when the origin
    // moves, and so does where they were.
    frames.enter_space(1);
    frames.frame(&mut pass);
    frames.world_origin = glam::DVec3::ZERO;
    assert_eq!(frames.frame(&mut pass), BatchRun::Placements);
    let (still, before) = frames.first_instance(&pass);
    assert_eq!(still, now, "the row did not change");
    assert_eq!(
        before, still,
        "a frame's member that stands still has no motion"
    );
}
