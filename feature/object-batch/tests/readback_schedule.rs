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

use bytemuck::Zeroable;
use helio_core::{GpuCameraUniforms, PrepareContext, RenderPass, ResourceRegistry};
use helio_mesh_host::StaticObjectComponent;
use helio_pass_object_batch::scene_join::{BufferHandle, SceneBufferProjection};
use helio_pass_object_batch::{BatchRun, ObjectBatchPass};
use wgpu::util::DeviceExt;

/// Distinct material graphs, one object each.
const KEYS: u32 = 3;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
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
        let objects = buffer(bytemuck::cast_slice(&rows));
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
        }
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
        let mut inputs = SceneBufferProjection::empty();
        inputs.insert(
            helio_mesh_api::STATIC_OBJECTS.key(),
            handle(&self.objects, self.placements),
        );
        inputs.insert(helio_mats::MATERIALS.key(), handle(&self.materials, 1));
        inputs.insert(
            helio_mesh_api::OBJECTS_STRUCTURE.key(),
            handle(&self.structure, 1),
        );
        let registry = ResourceRegistry::empty();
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
                scene_buffers: &inputs,
                registry: &registry,
                resize: false,
                width: 64,
                height: 64,
                delta_time: 0.016,
                time: 0.0,
                time_delta: 0.016,
                world_origin: glam::DVec3::ZERO,
                owns_device: true,
                uploads: None,
            },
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
