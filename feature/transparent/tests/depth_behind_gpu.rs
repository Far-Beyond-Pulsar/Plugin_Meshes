//! What a material graph's `depth_behind` node reads, on a device (skipped
//! without one): the distance along the view's axis from the surface to the
//! depth behind it, and "nothing" over the sky. Runs on a software adapter
//! only: it never takes the machine's GPU.

use glam::Mat4;
use wgpu::util::DeviceExt;

const KERNEL: &str = r#"
//!use helio_prelude
@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var scene_depth: texture_depth_2d;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> surface_depth: vec4<f32>;

@compute @workgroup_size(1)
fn main() {
    out[0] = material_depth_behind(vec4<f32>(1.5, 2.5, surface_depth.x, 1.0));
}
"#;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                force_fallback_adapter: true,
                ..Default::default()
            })
            .await
            .ok()?;
        adapter.request_device(&Default::default()).await.ok()
    })
}

#[test]
fn the_distance_behind_is_in_metres_and_the_sky_is_nothing() {
    let Some((device, queue)) = device() else {
        eprintln!("no software adapter: skipped");
        return;
    };
    let source = format!("{KERNEL}\n{}", helio_mats::depth_behind::wgsl(true));
    let source = helio_core::shader::resolve_with(&source, &[]).into_owned();
    #[allow(clippy::disallowed_methods)] // a test's one-off module, not a pass's
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    // Reversed depth with the far plane at infinity: depth is near / distance.
    let near = 0.1_f32;
    let mut camera: helio_core::GpuCameraUniforms = bytemuck::Zeroable::zeroed();
    camera.proj = Mat4::perspective_infinite_reverse_rh(1.0, 1.0, near).to_cols_array();
    let cameras = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&[camera, camera]),
        usage: wgpu::BufferUsages::STORAGE,
    });

    // (distance to the surface, distance to the scene or none, expected).
    for (surface, scene, want) in [
        (4.0, Some(6.0), 2.0),
        (4.0, Some(4.0), 0.0),
        (50.0, Some(1050.0), 1000.0),
        // The scene in front of the surface (another view's depth): never negative.
        (6.0, Some(4.0), 0.0),
        (4.0, None, helio_mats::depth_behind::NOTHING_BEHIND),
    ] {
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = depth.create_view(&Default::default());
        let own = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&[near / surface, 0.0, 0.0, 0.0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cameras.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: own.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(scene.map_or(0.0, |distance| near / distance)),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        }));
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out, 0, &read, 0, 4);
        queue.submit([encoder.finish()]);
        read.slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let mapped = read.slice(..).get_mapped_range().expect("mapped");
        let got = bytemuck::cast_slice::<u8, f32>(&mapped)[0];
        assert!(
            (got - want).abs() <= want.max(1.0) * 1.0e-3,
            "surface {surface} m, scene {scene:?}: {got}, expected {want}"
        );
    }
}
