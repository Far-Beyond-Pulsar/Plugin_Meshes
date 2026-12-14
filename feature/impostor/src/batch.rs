//! The march outside any frame: a batch of rays against one atlas, to check
//! it against the CPU reference and to time it.

use crate::{ImpostorAtlas, MARCH_WGSL};

/// A ray in mesh space.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BatchRay {
    pub origin: [f32; 3],
    pub level: u32,
    /// Unit length.
    pub direction: [f32; 3],
    pub pad: u32,
    /// The sample's random values (view, coverage, normal).
    pub xi: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BatchHit {
    pub albedo: [f32; 3],
    pub t: f32,
    pub normal: [f32; 3],
    pub hit: u32,
    /// Occlusion, roughness, metallic, transmission.
    pub surface: [f32; 4],
}

const WORKGROUP: usize = 64;
const ROW: usize = 1024;
/// Rays one [`BatchTracer::trace`] takes: its buffers stay within WebGPU's
/// default storage binding size.
pub const MAX_RAYS: usize = 1 << 21;

pub struct BatchTracer {
    pipeline: wgpu::ComputePipeline,
    io: wgpu::BindGroupLayout,
    atlas: wgpu::BindGroupLayout,
}

impl BatchTracer {
    pub fn shader_source() -> String {
        format!(
            "{MARCH_WGSL}\n{}",
            include_str!("../shaders/impostor_batch.wgsl")
        )
    }

    pub fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Impostor Batch"),
            source: wgpu::ShaderSource::Wgsl(Self::shader_source().into()),
        });
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let io = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Impostor Batch"),
            entries: &[storage(0, true), storage(1, false)],
        });
        let atlas = ImpostorAtlas::layout(device, wgpu::ShaderStages::COMPUTE);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Impostor Batch"),
            bind_group_layouts: &[Some(&io), Some(&atlas)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Impostor Batch"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("cs_trace"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            pipeline,
            io,
            atlas,
        }
    }

    /// The layout atlases traced here are made with.
    pub fn atlas_layout(&self) -> &wgpu::BindGroupLayout {
        &self.atlas
    }

    /// Traces `rays` and waits for the hits. Also the GPU time of the
    /// dispatch in milliseconds, on devices with timestamp queries. Blocks:
    /// for tests and tools, never a frame.
    pub fn trace(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        atlas: &ImpostorAtlas,
        rays: &[BatchRay],
    ) -> (Vec<BatchHit>, Option<f64>) {
        assert!(!rays.is_empty() && rays.len() <= MAX_RAYS);
        let buffer = |label, size: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let input = buffer(
            "Impostor Rays",
            std::mem::size_of_val(rays),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        queue.write_buffer(&input, 0, bytemuck::cast_slice(rays));
        let size = rays.len() * std::mem::size_of::<BatchHit>();
        let output = buffer(
            "Impostor Hits",
            size,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let readback = buffer(
            "Impostor Hits Readback",
            size,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        let timed = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let queries = timed.then(|| {
            device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("Impostor Batch"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            })
        });
        let resolved = buffer(
            "Impostor Times",
            16,
            wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        );
        let times = buffer(
            "Impostor Times Readback",
            16,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Impostor Batch"),
            layout: &self.io,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Impostor Batch"),
                timestamp_writes: queries.as_ref().map(|q| wgpu::ComputePassTimestampWrites {
                    query_set: q,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                }),
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.set_bind_group(1, atlas.bind_group(), &[]);
            let groups = rays.len().div_ceil(WORKGROUP);
            pass.dispatch_workgroups(ROW.min(groups) as u32, groups.div_ceil(ROW) as u32, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size as u64);
        if let Some(q) = &queries {
            encoder.resolve_query_set(q, 0..2, &resolved, 0);
            encoder.copy_buffer_to_buffer(&resolved, 0, &times, 0, 16);
        }
        queue.submit([encoder.finish()]);
        let read = |buffer: &wgpu::Buffer| {
            buffer.slice(..).map_async(wgpu::MapMode::Read, |r| {
                r.expect("mapping a readback buffer")
            });
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("the device stays alive");
            let bytes = buffer
                .slice(..)
                .get_mapped_range()
                .expect("a mapped buffer")
                .to_vec();
            buffer.unmap();
            bytes
        };
        let hits = bytemuck::pod_collect_to_vec(&read(&readback));
        let ms = timed.then(|| {
            let t: Vec<u64> = bytemuck::pod_collect_to_vec(&read(&times));
            t[1].saturating_sub(t[0]) as f64 * f64::from(queue.get_timestamp_period()) / 1e6
        });
        (hits, ms)
    }
}
