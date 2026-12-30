//! Thin glass does not bend the ray that crosses it, so what is behind it is
//! read at the surface's own pixel (`transparent_straight_behind`). On a
//! device (skipped without one): it is what the march through the depth buffer
//! (`transparent_behind`) finds along the view. Runs on a software adapter
//! only: it never takes the machine's GPU.

use glam::Vec3;
use wgpu::util::DeviceExt;

const NEAR: f32 = 0.1;
const SIZE: u32 = 64;

const KERNEL: &str = r#"
//!use helio_prelude
@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var scene_depth: texture_depth_2d;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> surface_depth: vec4<f32>;

@compute @workgroup_size(1)
fn main() {
    for (var k = 0u; k < 64u; k++) {
        let uv = (vec2<f32>(f32(k % 8u), f32(k / 8u)) * 7.0 + 4.5) / 64.0;
        let at = helio_world_from_depth(cameras[0].view_proj_inv, uv, surface_depth.x);
        let dir = normalize(at - cameras[0].position_near.xyz);
        let marched = transparent_behind(uv, surface_depth.x, at, dir);
        let straight = transparent_straight_behind(uv, surface_depth.x, dir);
        out[4u * k] = vec4<f32>(marched.uv, marched.reach, marched.depth);
        out[4u * k + 1u] = vec4<f32>(straight.uv, straight.reach, straight.depth);
        out[4u * k + 2u] = vec4<f32>(marched.dir, marched.sky);
        out[4u * k + 3u] = vec4<f32>(straight.dir, straight.sky);
    }
}
"#;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    pollster::block_on(async {
        let adapter = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env())
            .request_adapter(&wgpu::RequestAdapterOptions {
                force_fallback_adapter: true,
                ..Default::default()
            })
            .await
            .ok()?;
        adapter.request_device(&Default::default()).await.ok()
    })
}

/// The program's text from `from` to the end of the item that starts there.
fn item(from: &str) -> String {
    let program = helio_pass_transparent::TRANSPARENT_PROGRAM.replace("\r\n", "\n");
    let start = program.find(from).expect("the program has it");
    let end = program[start..].find("\n}\n").expect("it ends") + start + 3;
    program[start..end].to_string()
}

fn line(from: &str) -> String {
    let program = helio_pass_transparent::TRANSPARENT_PROGRAM.replace("\r\n", "\n");
    let start = program.find(from).expect("the program has it");
    program[start..].lines().next().expect("a line").to_string()
}

#[test]
fn straight_through_glass_shows_what_the_march_finds_there() {
    let Some((device, queue)) = device() else {
        eprintln!("no software adapter: skipped");
        return;
    };
    let source = [
        KERNEL.to_string(),
        item("struct Behind {"),
        line("const TRANSPARENT_RAY_STEPS"),
        line("const TRANSPARENT_RAY_HALVINGS"),
        item("fn transparent_depth_at("),
        item("fn transparent_project("),
        item("fn transparent_project_depth("),
        item("fn transparent_ray_gap("),
        item("fn transparent_ray_behind("),
        item("fn transparent_behind("),
        item("fn transparent_straight_behind("),
    ]
    .join("\n");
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
    let eye = Vec3::new(1.0, 2.0, 3.0);
    let view =
        glam::camera::rh::view::look_to_mat4(eye, Vec3::new(0.3, -0.2, -1.0).normalize(), Vec3::Y);
    let proj = glam::camera::rh::proj::directx::perspective_infinite_reverse(1.0, 1.0, NEAR);
    let mut camera: helio_core::GpuCameraUniforms = bytemuck::Zeroable::zeroed();
    camera.view = view.to_cols_array();
    camera.proj = proj.to_cols_array();
    camera.view_proj = (proj * view).to_cols_array();
    camera.inv_view_proj = (proj * view).inverse().to_cols_array();
    camera.position_near = [eye.x, eye.y, eye.z, NEAR];
    let cameras = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&[camera, camera]),
        usage: wgpu::BufferUsages::STORAGE,
    });

    // The view distances of the glass and of the scene behind it (none: sky).
    for (surface, scene) in [
        (4.0, Some(6.0)),
        (0.5, Some(12.0)),
        (3.0, Some(3.05)),
        (4.0, None),
    ] {
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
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
            contents: bytemuck::cast_slice(&[NEAR / surface, 0.0, 0.0, 0.0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 64 * 4 * 16,
                usage,
                mapped_at_creation: false,
            })
        };
        let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                entry(0, cameras.as_entire_binding()),
                entry(1, wgpu::BindingResource::TextureView(&view)),
                entry(2, out.as_entire_binding()),
                entry(3, own.as_entire_binding()),
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(scene.map_or(0.0, |distance| NEAR / distance)),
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
        encoder.copy_buffer_to_buffer(&out, 0, &read, 0, read.size());
        queue.submit([encoder.finish()]);
        read.slice(..)
            .map_async(wgpu::MapMode::Read, |mapped| mapped.expect("mapped"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the readback ends");
        let rows: Vec<[f32; 4]> =
            bytemuck::cast_slice(&read.slice(..).get_mapped_range().expect("mapped")).to_vec();
        for pixel in rows.chunks(4) {
            let [marched, straight, marched_way, straight_way] = pixel else {
                unreachable!()
            };
            // The march ends within its last halving of the scene; a pixel is
            // 1/64 of the screen.
            for k in 0..2 {
                assert!(
                    (marched[k] - straight[k]).abs() < 1.0e-3,
                    "{surface} {scene:?}: {marched:?} {straight:?}"
                );
            }
            for k in 2..4 {
                assert!(
                    (marched[k] / straight[k] - 1.0).abs() < 1.0e-2,
                    "{surface} {scene:?}: {marched:?} {straight:?}"
                );
            }
            assert_eq!(marched_way, straight_way);
        }
    }
}
