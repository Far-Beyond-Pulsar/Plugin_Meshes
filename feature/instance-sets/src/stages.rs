//! What the crate's passes share: compute stages over one layout, buffers that
//! grow, counters read back.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use helio_core::gpu_cache::{PooledBuffer, ReadbackPool};
use helio_core::CommandRecorder;

/// How a shader's binding is bound, in binding order from 0.
#[derive(Clone, Copy)]
pub(crate) enum Slot {
    /// A uniform block, `true` with a dynamic offset.
    Uniform(bool),
    Read,
    Write,
    Pyramid,
}

pub(crate) fn layout(
    device: &wgpu::Device,
    label: &str,
    stages: wgpu::ShaderStages,
    slots: &[Slot],
) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = slots
        .iter()
        .enumerate()
        .map(|(binding, slot)| wgpu::BindGroupLayoutEntry {
            binding: binding as u32,
            visibility: stages,
            ty: match slot {
                Slot::Uniform(dynamic) => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: *dynamic,
                    min_binding_size: None,
                },
                Slot::Read | Slot::Write => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: matches!(slot, Slot::Read) },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                Slot::Pyramid => wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            },
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &entries })
}

/// `resources` bound at 0, 1, 2, ...
pub(crate) fn numbered(resources: Vec<wgpu::BindingResource<'_>>) -> Vec<wgpu::BindGroupEntry<'_>> {
    resources
        .into_iter()
        .enumerate()
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding: binding as u32, resource })
        .collect()
}

pub(crate) fn pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    entry: &'static str,
    constants: &[(&str, f64)],
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(layout),
        module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions { constants, ..Default::default() },
        cache: None,
    })
}

pub(crate) enum Groups<'a> {
    Direct(u32, u32),
    Indirect(&'a wgpu::Buffer, u64),
}

pub(crate) fn dispatch(
    cmds: &mut CommandRecorder<'_>,
    label: &'static str,
    pipeline: &wgpu::ComputePipeline,
    groups: &[(&wgpu::BindGroup, &[u32])],
    count: Groups<'_>,
) {
    let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: None });
    pass.set_pipeline(pipeline);
    for (index, (group, offsets)) in groups.iter().enumerate() {
        pass.set_bind_group(index as u32, *group, *offsets);
    }
    match count {
        Groups::Direct(x, y) => pass.dispatch_workgroups(x, y, 1),
        Groups::Indirect(buffer, offset) => pass.dispatch_workgroups_indirect(buffer, offset),
    }
}

/// Rows a buffer that holds `held` is made for when `asked` were wanted: more by
/// half than asked, in powers of two, and never past `limit`.
pub(crate) fn grown(held: u32, asked: u32, limit: u32) -> u32 {
    if asked <= held {
        return held;
    }
    let wanted = asked.saturating_add(asked / 4);
    wanted.checked_next_power_of_two().unwrap_or(u32::MAX).min(limit).max(held)
}

/// The most rows of `bytes` each one binding holds.
pub(crate) fn rows_bound(device: &wgpu::Device, bytes: u64) -> u32 {
    let limits = device.limits();
    let most = limits.max_buffer_size.min(limits.max_storage_buffer_binding_size);
    u32::try_from(most / bytes).unwrap_or(u32::MAX)
}

/// A factor on the smallest size drawn that keeps triangles under a budget:
/// `asked` of `budget` were wanted under the factor `held`.
pub(crate) fn pressure(held: f32, asked: u32, budget: u32) -> f32 {
    if asked >= budget {
        (held * 1.5).min(64.0)
    } else if asked < budget / 2 {
        (held * 0.95).max(1.0)
    } else {
        held
    }
}

/// A copy of counters on its way to the CPU.
struct Copy {
    buffer: PooledBuffer,
    ready: Arc<AtomicBool>,
    mapping: bool,
    /// Whether what it counted still stands ([`Counters::forget`]).
    counts: bool,
    /// What the caller counted, in the counters' order.
    of: Vec<usize>,
}

/// Counters copied out of a buffer each frame fewer than `most` copies are under way.
pub(crate) struct Counters {
    pool: ReadbackPool,
    most: usize,
    flying: VecDeque<Copy>,
}

impl Counters {
    pub(crate) fn new(label: &'static str, most: usize) -> Self {
        Self { pool: ReadbackPool::new(label), most, flying: VecDeque::new() }
    }

    /// The counters of the earliest frame not yet taken, once.
    pub(crate) fn take(&mut self) -> Option<(Vec<u32>, Vec<usize>)> {
        for copy in self.flying.iter_mut().filter(|copy| !copy.mapping) {
            copy.buffer.map_read(Arc::clone(&copy.ready));
            copy.mapping = true;
        }
        while self.flying.front()?.ready.load(Ordering::Acquire) {
            let copy = self.flying.pop_front()?;
            let words = copy.buffer.slice(..).get_mapped_range().map(|bytes| bytemuck::pod_collect_to_vec(&bytes)).ok();
            copy.buffer.unmap();
            if copy.counts {
                return words.map(|words| (words, copy.of));
            }
        }
        None
    }

    /// The copies under way count what is drawn anew: [`Self::take`] skips them.
    pub(crate) fn forget(&mut self) {
        self.flying.iter_mut().for_each(|copy| copy.counts = false);
    }

    /// Copies the first `bytes` of `counters`, which count `of`. Returns whether there was room for a copy.
    pub(crate) fn copy(
        &mut self,
        device: &wgpu::Device,
        cmds: &mut CommandRecorder<'_>,
        counters: &wgpu::Buffer,
        bytes: u64,
        of: Vec<usize>,
    ) -> bool {
        let room = self.flying.len() < self.most;
        if room {
            let buffer = self.pool.get(device, bytes);
            cmds.copy_buffer_to_buffer(counters, 0, &buffer, 0, bytes);
            self.flying.push_back(Copy { buffer, ready: Arc::default(), mapping: false, counts: true, of });
        }
        room
    }
}

pub(crate) fn storage(device: &wgpu::Device, label: &str, bytes: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.max(16),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::INDIRECT
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffers_grow_past_what_was_asked_and_stop_at_the_limit() {
        assert_eq!(grown(1024, 1024, 1 << 20), 1024);
        assert_eq!(grown(1024, 1025, 1 << 20), 2048);
        assert_eq!(grown(1024, 1_000_000, 100_000), 100_000);
        assert_eq!(grown(1 << 20, u32::MAX, 1 << 20), 1 << 20);
        assert_eq!(grown(0, u32::MAX, u32::MAX), u32::MAX);
    }

    #[test]
    fn a_budget_passed_raises_the_smallest_size_until_it_holds() {
        let mut held = 1.0;
        for _ in 0..20 {
            held = pressure(held, 100, 100);
        }
        assert_eq!(held, 64.0, "bounded");
        assert_eq!(pressure(held, 60, 100), held, "it stays where it fits, without swinging");
        for _ in 0..200 {
            held = pressure(held, 10, 100);
        }
        assert_eq!(held, 1.0);
    }
}
