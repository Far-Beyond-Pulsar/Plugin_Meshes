//! The demand measurement: the widest each slot's listed instances are drawn
//! on screen, over every band, from the drawers' own lists.
//!
//! Needs a GPU; skipped without one.

use common::device;
use helio_core::GpuCameraUniforms;
use helio_mesh_api::{GpuInstanceData, IMPOSTOR_MAX_SLOTS};
use helio_pass_impostor::pass::{demand_source, snippets};
use wgpu::util::DeviceExt;

mod common;

fn instance(z: f32, radius: f32) -> GpuInstanceData {
    let mut inst: GpuInstanceData = bytemuck::Zeroable::zeroed();
    inst.bounds = [0.0, 0.0, z, radius];
    inst
}

#[test]
fn the_widest_of_each_slot_s_instances_over_its_bands_is_read() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let mut camera: GpuCameraUniforms = bytemuck::Zeroable::zeroed();
    // A perspective view with a focal length of one.
    camera.proj[5] = 1.0;
    let cameras = [camera, camera];
    // Slot 0 has a far instance in band 0 and a near one in band 1; slot 1
    // none; slot 2 one past the first share of a long list.
    let mut instances = vec![instance(101.0, 1.0), instance(11.0, 1.0)];
    let mut visible = vec![0u32, 1];
    let first_of_slot_2 = visible.len() as u32;
    visible.extend(std::iter::repeat_n(0u32, 100));
    instances.push(instance(5.0, 1.0));
    *visible.last_mut().unwrap() = 2;
    let slots = 3u32;
    let bands = 2u32;
    let mut args = vec![0u32; (IMPOSTOR_MAX_SLOTS * bands * 4) as usize];
    let mut draw = |band: u32, slot: u32, count: u32, first: u32| {
        let at = ((band * IMPOSTOR_MAX_SLOTS + slot) * 4) as usize;
        args[at..at + 4].copy_from_slice(&[36, count, 0, first]);
    };
    draw(0, 0, 1, 0);
    draw(1, 0, 1, 1);
    draw(0, 2, 100, first_of_slot_2);
    let storage = |bytes: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytes,
            usage: wgpu::BufferUsages::STORAGE,
        })
    };
    let cameras = storage(bytemuck::cast_slice(&cameras));
    let instances = storage(bytemuck::cast_slice(&instances));
    let visible = storage(bytemuck::cast_slice(&visible));
    let args = storage(bytemuck::cast_slice(&args));
    let spaces = storage(bytemuck::cast_slice(&glam::Mat4::IDENTITY.to_cols_array()));
    let module = helio_core::shader::module_with(&device, "demand", demand_source(), snippets());
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("cs_demand"),
        compilation_options: Default::default(),
        cache: None,
    });
    let size = u64::from(IMPOSTOR_MAX_SLOTS) * 4;
    let widest = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let dispatch = |phase: u32| {
        // view_height, slot_count, bands, phase
        let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&[1000f32.to_bits(), slots, bands, phase]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let buffers = [
            &cameras, &uniforms, &instances, &visible, &args, &spaces, &widest,
        ];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&widest, 0, &readback, 0, size);
        queue.submit([encoder.finish()]);
    };
    let read = || {
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let data = readback.slice(..).get_mapped_range().expect("mapped");
        let values = bytemuck::cast_slice::<u8, u32>(&data)[..3].to_vec();
        drop(data);
        readback.unmap();
        values
    };
    // Pixels: radius * height / (distance - radius), plus one.
    dispatch(0);
    let first = read();
    assert_eq!(first[0], 101, "the near instance, of the second band");
    assert_eq!(first[1], 0, "nothing listed");
    assert_eq!(first[2], 11, "only the first share so far");
    // The next frame reads the rest of the long list.
    dispatch(1);
    assert_eq!(read()[2], 251);
}
