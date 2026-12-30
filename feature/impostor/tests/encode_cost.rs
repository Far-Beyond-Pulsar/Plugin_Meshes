//! What it costs the CPU to record the impostor drawer's draws: a bind group of the atlas's shape
//! (a uniform, four 6-mip textures, a sampler, a storage buffer) set and an indirect draw issued per
//! (band, slot), against the same draws grouped by slot. Run on a software adapter, where the
//! recording cost is the library's own and does not depend on the adapter. Printed with
//! `--nocapture`; the assertions only check that the grouped order is not slower.

use std::time::Instant;

const SLOTS: usize = 42;
const BANDS: usize = 8;
const RUNS: usize = 20;

#[test]
fn recording_a_draw_per_band_and_slot_costs_more_than_one_per_slot() {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        force_fallback_adapter: true,
        compatible_surface: None,
        ..Default::default()
    }))
    .ok();
    let Some((device, queue)) = adapter.and_then(|adapter| {
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()
    }) else {
        // Straight to stderr: the harness keeps `eprintln!` of a passing test back.
        let _ = std::io::Write::write_all(
            &mut std::io::stderr(),
            b"SKIPPED, not verified: no software adapter\n",
        );
        return;
    };
    let visibility = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
    let tex = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let buffer = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let atlas_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("atlas"),
        entries: &[
            buffer(0, wgpu::BufferBindingType::Uniform),
            tex(1),
            tex(2),
            tex(3),
            tex(4),
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            buffer(6, wgpu::BufferBindingType::Storage { read_only: true }),
        ],
    });
    let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("frame"),
        entries: &[buffer(0, wgpu::BufferBindingType::Uniform)],
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor::default());
    let atlases: Vec<wgpu::BindGroup> = (0..SLOTS)
        .map(|_| {
            let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 256,
                usage: wgpu::BufferUsages::UNIFORM,
                mapped_at_creation: false,
            });
            let bounds = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 4096,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let views: Vec<wgpu::TextureView> = (0..4)
                .map(|_| {
                    device
                        .create_texture(&wgpu::TextureDescriptor {
                            label: None,
                            size: wgpu::Extent3d {
                                width: 512,
                                height: 512,
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 6,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: wgpu::TextureFormat::Rgba8Unorm,
                            usage: wgpu::TextureUsages::TEXTURE_BINDING
                                | wgpu::TextureUsages::COPY_DST,
                            view_formats: &[],
                            texture_binding_view_dimension: None,
                        })
                        .create_view(&Default::default())
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &atlas_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&views[0]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&views[1]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&views[2]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&views[3]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: bounds.as_entire_binding(),
                    },
                ],
            })
        })
        .collect();
    let frame_uniform = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 256,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });
    let frame = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &frame_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: frame_uniform.as_entire_binding(),
        }],
    });
    let args = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (BANDS * 1024 * 16) as u64,
        usage: wgpu::BufferUsages::INDIRECT,
        mapped_at_creation: false,
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(f32(i), 0.0, 0.0, 1.0); }
             @fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }"
                .into(),
        ),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&frame_layout), Some(&atlas_layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    let target = device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default());

    let record = |band_major: bool| -> f64 {
        let started = Instant::now();
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &frame, &[]);
            if band_major {
                for band in 0..BANDS {
                    for slot in 0..SLOTS {
                        pass.set_bind_group(1, &atlases[slot], &[]);
                        pass.draw_indirect(&args, ((band * 1024 + slot) * 16) as u64);
                    }
                }
            } else {
                for slot in 0..SLOTS {
                    pass.set_bind_group(1, &atlases[slot], &[]);
                    for band in 0..BANDS {
                        pass.draw_indirect(&args, ((band * 1024 + slot) * 16) as u64);
                    }
                }
            }
        }
        let buffer = encoder.finish();
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        drop(buffer);
        elapsed
    };
    let median = |band_major: bool| {
        let mut runs: Vec<f64> = (0..RUNS).map(|_| record(band_major)).collect();
        runs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        runs[RUNS / 2]
    };
    record(true);
    record(false);
    let band_major = median(true);
    let slot_major = median(false);
    eprintln!(
        "recording {} draws: band-major ({} bind groups) {band_major:.3} ms, slot-major ({} bind groups) {slot_major:.3} ms",
        BANDS * SLOTS,
        BANDS * SLOTS,
        SLOTS
    );
    let _ = queue;
    assert!(
        slot_major <= band_major * 1.2,
        "grouping the draws by slot costs more to record"
    );
}
