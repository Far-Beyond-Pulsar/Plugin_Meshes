//! What the vg-shade GPU tests share: the device, textures, read-backs and
//! the synthetic scene's rows. Each test binary uses a part of it.
#![allow(
    dead_code,
    reason = "each test binary uses a part of the shared helpers"
)]

use glam::Mat4;
use helio_pass_vg_shade::shader_source;

pub const N: u32 = 64;

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

pub fn gpu() -> Option<Gpu> {
    // The editor's flags (no validation layer, which would add indirect-call
    // validation the editor runs without); `WGPU_BACKEND` picks the backend.
    let instance = wgpu::Instance::new(
        wgpu::InstanceDescriptor {
            flags: wgpu::InstanceFlags::empty(),
            ..helio_core::wgpu_instance_descriptor()
        }
        .with_env(),
    );
    let mut adapter = None;
    // `HELIO_TEST_FALLBACK_ADAPTER` set: the software adapter only.
    let order = if std::env::var_os("HELIO_TEST_FALLBACK_ADAPTER").is_some() {
        [true, true]
    } else {
        [false, true]
    };
    for force_fallback_adapter in order {
        if let Ok(a) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter,
            apply_limit_buckets: false,
        })) {
            adapter = Some(a);
            break;
        }
    }
    let Some(adapter) = adapter else {
        eprintln!("SKIP: no adapter");
        return None;
    };
    let limits = adapter.limits();
    if limits.max_storage_buffers_per_shader_stage < 20
        || limits.max_storage_textures_per_shader_stage < 8
    {
        eprintln!("SKIP: adapter limits too low for the shade pass");
        return None;
    }
    let features = adapter.features() & helio_mats::BINDLESS_MATERIAL_FEATURES;
    let (device, queue) =
        match pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("vg-shade test"),
            required_features: features,
            required_limits: limits,
            ..Default::default()
        })) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("SKIP: device creation failed: {e}");
                return None;
            }
        };
    device.on_uncaptured_error(std::sync::Arc::new(|e| {
        panic!("GPU validation error: {e:?}")
    }));
    Some(Gpu { device, queue })
}

pub fn texture(
    device: &wgpu::Device,
    label: &str,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: N,
            height: N,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

pub fn upload(gpu: &Gpu, tex: &wgpu::Texture, bytes: &[u8], bytes_per_pixel: u32) {
    gpu.queue.write_texture(
        tex.as_image_copy(),
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(N * bytes_per_pixel),
            rows_per_image: Some(N),
        },
        wgpu::Extent3d {
            width: N,
            height: N,
            depth_or_array_layers: 1,
        },
    );
}

/// A Depth32Float texture holding `data`, produced through a render pass
/// (depth32 is not a texture-copy destination).
pub fn depth_texture(gpu: &Gpu, label: &str, data: &[f32]) -> wgpu::Texture {
    let device = &gpu.device;
    let source = texture(
        device,
        "depth source",
        wgpu::TextureFormat::R32Float,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );
    upload(gpu, &source, bytemuck::cast_slice(data), 4);
    let depth = texture(
        device,
        label,
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("depth fill"),
        // Resolved as the pass resolves it (the prelude's surface tags).
        source: wgpu::ShaderSource::Wgsl(
            helio_core::shader::resolve(&shader_source::depth())
                .into_owned()
                .into(),
        ),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_depth_only"),
            compilation_options: Default::default(),
            targets: &[],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let view = source.create_view(&Default::default());
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&view),
        }],
    });
    let depth_view = depth.create_view(&Default::default());
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
    gpu.queue.submit([encoder.finish()]);
    depth
}

pub fn read_texture(
    gpu: &Gpu,
    tex: &wgpu::Texture,
    bytes_per_pixel: u32,
    aspect: wgpu::TextureAspect,
) -> Vec<u8> {
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(N * N * bytes_per_pixel),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(N * bytes_per_pixel),
                rows_per_image: Some(N),
            },
        },
        wgpu::Extent3d {
            width: N,
            height: N,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit([encoder.finish()]);
    map(gpu, &staging)
}

pub fn read_buffer(gpu: &Gpu, src: &wgpu::Buffer, size: u64) -> Vec<u8> {
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(src, 0, &staging, 0, size);
    gpu.queue.submit([encoder.finish()]);
    map(gpu, &staging)
}

pub fn map(gpu: &Gpu, staging: &wgpu::Buffer) -> Vec<u8> {
    let (tx, rx) = std::sync::mpsc::channel();
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().unwrap().unwrap();
    let data = staging
        .slice(..)
        .get_mapped_range()
        .expect("mapped")
        .to_vec();
    staging.unmap();
    data
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as f32;
    match exp {
        0 => sign * mant * 2f32.powi(-24),
        31 => sign * f32::INFINITY,
        _ => sign * (1.0 + mant / 1024.0) * 2f32.powi(exp - 15),
    }
}

pub fn f16s(bytes: &[u8], pixel: usize) -> [f32; 4] {
    let mut out = [0.0; 4];
    for (i, o) in out.iter_mut().enumerate() {
        let at = pixel * 8 + i * 2;
        *o = f16_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]]));
    }
    out
}

/// Attribute rows (16 B per vertex): normal (0,0,1) snorm8x4, tangent (1,0,0)
/// with bitangent sign +, uv0 f16x2, uv1 zero.
pub fn attr_rows(uv: [[u16; 2]; 3]) -> Vec<[u8; 16]> {
    let mut rows = Vec::new();
    for i in 0..3 {
        let mut r = [0u8; 16];
        r[0..4].copy_from_slice(&(127u32 << 16).to_le_bytes());
        r[4..8].copy_from_slice(&(127u32 | (127 << 24)).to_le_bytes());
        r[8..12]
            .copy_from_slice(&(u32::from(uv[i][0]) | (u32::from(uv[i][1]) << 16)).to_le_bytes());
        rows.push(r);
    }
    rows
}

pub fn object_row(material_slot: u32) -> Vec<u32> {
    object_row_with(material_slot, Mat4::IDENTITY)
}

/// An object row whose transform (previous frame's the same) is `transform`
/// and whose normal matrix is its inverse transpose.
pub fn object_row_with(material_slot: u32, transform: Mat4) -> Vec<u32> {
    let mut row = vec![0u32; 60];
    row[2] = material_slot;
    let columns = transform.to_cols_array();
    for i in 0..16 {
        row[4 + i] = columns[i].to_bits();
        row[20 + i] = columns[i].to_bits();
    }
    // normal_mat columns (vec4 each)
    let normal = glam::Mat3::from_mat4(transform).inverse().transpose();
    for (c, base) in [36usize, 40, 44].into_iter().enumerate() {
        for (r, v) in normal.col(c).to_array().into_iter().enumerate() {
            row[base + r] = v.to_bits();
        }
    }
    row
}

pub fn material(base_color: [f32; 4], class: u32) -> [u32; 24] {
    let mut m = [0u32; 24];
    for (i, v) in base_color.iter().enumerate() {
        m[i] = v.to_bits();
    }
    m[8] = 0.5f32.to_bits(); // roughness
    m[9] = 0.1f32.to_bits(); // metallic
    m[10] = 1.5f32.to_bits();
    m[11] = 0.5f32.to_bits();
    for slot in &mut m[12..17] {
        *slot = u32::MAX; // NO_TEXTURE
    }
    m[19] = class;
    m
}
