//! Draws egui's output with wgpu, for the one example with an egui panel
//! (`cloud_engine`). `egui-wgpu` does the same but names its own wgpu version,
//! which would hold the whole workspace back to it.

use std::collections::HashMap;

use egui::epaint::{textures::TexturesDelta, ClippedPrimitive, ImageData, Primitive, Vertex};

const SHADER: &str = r#"
override target_is_srgb: bool;

struct Screen { points: vec2<f32>, _pad: vec2<f32> }
@group(0) @binding(0) var<uniform> screen: Screen;
@group(0) @binding(1) var samp: sampler;
@group(1) @binding(0) var tex: texture_2d<f32>;

struct Varying {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
}

@vertex
fn vs(@location(0) pos: vec2<f32>, @location(1) uv: vec2<f32>, @location(2) color: vec4<f32>) -> Varying {
    let ndc = pos / screen.points * vec2(2.0, -2.0) + vec2(-1.0, 1.0);
    return Varying(vec4(ndc, 0.0, 1.0), uv, color);
}

@fragment
fn fs(in: Varying) -> @location(0) vec4<f32> {
    // egui's colours are sRGB, premultiplied.
    let color = in.color * textureSample(tex, samp, in.uv);
    if (!target_is_srgb) { return color; }
    let low = color.rgb / 12.92;
    let high = pow((color.rgb + 0.055) / 1.055, vec3(2.4));
    return vec4(select(high, low, color.rgb <= vec3(0.04045)), color.a);
}
"#;

pub struct EguiPainter {
    pipeline: wgpu::RenderPipeline,
    screen: wgpu::Buffer,
    screen_group: wgpu::BindGroup,
    texture_layout: wgpu::BindGroupLayout,
    textures: HashMap<egui::TextureId, (wgpu::Texture, wgpu::BindGroup)>,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
}

fn geometry_buffer(device: &wgpu::Device, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("egui geometry"),
        size,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl EguiPainter {
    pub fn new(device: &wgpu::Device, target: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("egui"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let screen_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("egui screen"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("egui texture"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("egui"),
            bind_group_layouts: &[Some(&screen_layout), Some(&texture_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("egui"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x2, 1 => Float32x2, 2 => Unorm8x4
                    ],
                })],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[(
                        "target_is_srgb",
                        f64::from(u8::from(target.has_srgb_suffix())),
                    )],
                    ..Default::default()
                },
                targets: &[Some(wgpu::ColorTargetState {
                    format: target,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let screen = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("egui screen"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("egui"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let screen_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("egui screen"),
            layout: &screen_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: screen.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        Self {
            pipeline,
            screen,
            screen_group,
            texture_layout,
            textures: HashMap::new(),
            vertices: geometry_buffer(device, 1 << 16, wgpu::BufferUsages::VERTEX),
            indices: geometry_buffer(device, 1 << 16, wgpu::BufferUsages::INDEX),
        }
    }

    /// Uploads what egui changed in its textures.
    pub fn update_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        deltas: &TexturesDelta,
    ) {
        for (id, deltas) in &deltas.set {
            for delta in deltas {
                let ImageData::Color(image) = &delta.image;
                let size = wgpu::Extent3d {
                    width: image.resolution()[0] as u32,
                    height: image.resolution()[1] as u32,
                    depth_or_array_layers: 1,
                };
                if delta.pos.is_none() {
                    let texture = device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("egui"),
                        size,
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                        view_formats: &[],
                        texture_binding_view_dimension: None,
                    });
                    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("egui texture"),
                        layout: &self.texture_layout,
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(
                                &texture.create_view(&Default::default()),
                            ),
                        }],
                    });
                    self.textures.insert(*id, (texture, group));
                }
                let Some((texture, _)) = self.textures.get(id) else {
                    continue;
                };
                let [x, y] = delta.pos.unwrap_or([0, 0]);
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: x as u32,
                            y: y as u32,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytemuck::cast_slice(image.pixels()),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(4 * size.width),
                        rows_per_image: None,
                    },
                    size,
                );
            }
        }
        for id in &deltas.free {
            self.textures.remove(id);
        }
    }

    /// Draws `jobs` into `pass`, whose target is `size` pixels. The geometry
    /// is written through `queue`, so it is there when the pass is submitted.
    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        jobs: &[ClippedPrimitive],
        size: [u32; 2],
        pixels_per_point: f32,
    ) {
        let points = [
            size[0] as f32 / pixels_per_point,
            size[1] as f32 / pixels_per_point,
            0.0,
            0.0,
        ];
        queue.write_buffer(&self.screen, 0, bytemuck::cast_slice(&points));

        let mut vertices: Vec<Vertex> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        let mut draws = Vec::new();
        for job in jobs {
            let Primitive::Mesh(mesh) = &job.primitive else {
                continue;
            };
            let pixel = |points: f32, limit: u32| {
                ((points * pixels_per_point).round().max(0.0) as u32).min(limit)
            };
            let (left, right) = (
                pixel(job.clip_rect.min.x, size[0]),
                pixel(job.clip_rect.max.x, size[0]),
            );
            let (top, bottom) = (
                pixel(job.clip_rect.min.y, size[1]),
                pixel(job.clip_rect.max.y, size[1]),
            );
            if right > left && bottom > top {
                let first = indices.len() as u32;
                let base = vertices.len() as i32;
                vertices.extend_from_slice(&mesh.vertices);
                indices.extend_from_slice(&mesh.indices);
                draws.push((
                    mesh.texture_id,
                    [left, top, right - left, bottom - top],
                    first..indices.len() as u32,
                    base,
                ));
            }
        }
        let upload = |buffer: &mut wgpu::Buffer, bytes: &[u8], usage| {
            if bytes.len() as u64 > buffer.size() {
                *buffer = geometry_buffer(device, (bytes.len() as u64).next_power_of_two(), usage);
            }
            queue.write_buffer(buffer, 0, bytes);
        };
        upload(
            &mut self.vertices,
            bytemuck::cast_slice(&vertices),
            wgpu::BufferUsages::VERTEX,
        );
        upload(
            &mut self.indices,
            bytemuck::cast_slice(&indices),
            wgpu::BufferUsages::INDEX,
        );

        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.screen_group, &[]);
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        for (texture, [x, y, width, height], range, base) in draws {
            if let Some((_, group)) = self.textures.get(&texture) {
                pass.set_bind_group(1, group, &[]);
                pass.set_scissor_rect(x, y, width, height);
                pass.draw_indexed(range, base, 0..1);
            }
        }
    }
}
