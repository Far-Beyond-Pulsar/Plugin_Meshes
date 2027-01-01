//! What the views sample of each atlas, measured on the GPU from the drawers'
//! own lists and read back without waiting. Only while the runtime asks
//! ([`ImpostorRuntime::demand_wanted`]).

use std::sync::{Arc, Mutex};

use helio_core::shader::deferred::DeferredCompute;
use helio_core::{CommandRecorder, ComputeCmds, PassContext};

use crate::{ImpostorRuntime, MAX_SLOTS};

/// The bytes of the per slot readings.
const BYTES: u64 = MAX_SLOTS as u64 * 4;
/// Staging buffers: one mapping while the next is copied, a third for a slow
/// map.
const RING: usize = 3;

/// The frames after activity in which a view's last readings reach the
/// runtime: the ring, the mapping and one to take them.
pub(crate) const SETTLING_FRAMES: u32 = RING as u32 * 2 + 2;
/// Invocations of one workgroup.
const WORKGROUP: u32 = 64;

/// One drawer's lists: the object batch's, or a source's.
pub(crate) struct DemandList {
    pub instances: wgpu::Buffer,
    pub visible: wgpu::Buffer,
    pub args: wgpu::Buffer,
    pub slots: u32,
    pub bands: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    view_height: f32,
    slot_count: u32,
    bands: u32,
    phase: u32,
}

enum State {
    Free,
    /// Copied in the frame of this number.
    Copied(u64),
    Mapping(Arc<Mutex<Option<Result<(), wgpu::BufferAsyncError>>>>),
}

struct Staging {
    buffer: wgpu::Buffer,
    state: State,
}

/// A frame's dispatches.
pub(crate) struct Measure {
    groups: Vec<(wgpu::BindGroup, u32)>,
    staging: Option<usize>,
}

pub(crate) struct DemandProbe {
    layout: wgpu::BindGroupLayout,
    pipeline: DeferredCompute,
    widest: wgpu::Buffer,
    /// One a list: the lists differ in slots and bands.
    uniforms: Vec<wgpu::Buffer>,
    ring: Vec<Staging>,
}

/// The demand shader as given to the shader loader.
pub(crate) fn source() -> &'static str {
    include_str!("../shaders/impostor_demand.wgsl")
}

impl DemandProbe {
    pub fn new(device: &wgpu::Device) -> Self {
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let entry =
            |binding, ty| crate::pass::buffer_entry(binding, wgpu::ShaderStages::COMPUTE, ty);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Impostor Demand"),
            entries: &[
                entry(0, read),
                entry(1, wgpu::BufferBindingType::Uniform),
                entry(2, read),
                entry(3, read),
                entry(4, read),
                entry(5, read),
                entry(6, write),
            ],
        });
        let module = helio_core::shader::module_with(
            device,
            "Impostor Demand",
            source(),
            crate::pass::snippets(),
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Impostor Demand"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Impostor Demand"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("cs_demand"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let buffer = |label, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: BYTES,
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            layout,
            pipeline,
            widest: buffer(
                "Impostor Demand",
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            ),
            uniforms: Vec::new(),
            ring: (0..RING)
                .map(|_| Staging {
                    buffer: buffer(
                        "Impostor Demand Readback",
                        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    ),
                    state: State::Free,
                })
                .collect(),
        }
    }

    /// Whether a frame's readings have somewhere to go.
    pub fn free(&self) -> bool {
        self.ring.iter().any(|s| matches!(s.state, State::Free))
    }

    /// Hands the runtime the readings that came back, and asks for those of
    /// earlier frames. `frame` tells which frames have been submitted.
    pub fn collect(&mut self, runtime: &ImpostorRuntime, frame: u64) {
        for staging in &mut self.ring {
            match &staging.state {
                State::Copied(at) if frame > *at => {
                    let done = Arc::new(Mutex::new(None));
                    let callback = Arc::clone(&done);
                    staging
                        .buffer
                        .slice(..)
                        .map_async(wgpu::MapMode::Read, move |result| {
                            *callback.lock().unwrap_or_else(|p| p.into_inner()) = Some(result);
                        });
                    staging.state = State::Mapping(done);
                }
                State::Mapping(done) => {
                    let Some(result) = done.lock().unwrap_or_else(|p| p.into_inner()).take() else {
                        continue;
                    };
                    if result.is_ok() {
                        if let Ok(view) = staging.buffer.slice(..).get_mapped_range() {
                            runtime.record_demand(bytemuck::cast_slice::<u8, u32>(&view));
                        }
                        staging.buffer.unmap();
                    }
                    staging.state = State::Free;
                }
                _ => {}
            }
        }
    }

    /// The bindings of this frame's dispatches over `lists` (none: nothing is
    /// measured).
    pub fn prepare(
        &mut self,
        ctx: &PassContext<'_>,
        lists: &[DemandList],
        coordinate_spaces: &wgpu::Buffer,
    ) -> Measure {
        let staging = self
            .ring
            .iter()
            .position(|s| matches!(s.state, State::Free))
            .filter(|_| !lists.is_empty());
        let mut groups = Vec::new();
        if staging.is_none() {
            return Measure { groups, staging };
        }
        ctx.write_buffer(&self.widest, 0, &[0u8; BYTES as usize]);
        while self.uniforms.len() < lists.len() {
            self.uniforms
                .push(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Impostor Demand Uniforms"),
                    size: std::mem::size_of::<Uniforms>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
        }
        for (list, uniforms) in lists.iter().zip(&self.uniforms) {
            let values = Uniforms {
                view_height: ctx.height as f32,
                slot_count: list.slots,
                bands: list.bands,
                phase: ctx.frame_num as u32,
            };
            ctx.write_buffer(uniforms, 0, bytemuck::bytes_of(&values));
            let buffers = [
                ctx.camera,
                uniforms,
                &list.instances,
                &list.visible,
                &list.args,
                coordinate_spaces,
                &self.widest,
            ];
            let entries: Vec<_> = buffers
                .iter()
                .enumerate()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Impostor Demand"),
                layout: &self.layout,
                entries: &entries,
            });
            groups.push((group, (list.slots * list.bands).div_ceil(WORKGROUP)));
        }
        Measure { groups, staging }
    }

    pub fn record(&self, pass: &mut ComputeCmds<'_>, measure: &Measure) {
        for (group, groups) in &measure.groups {
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(*groups, 1, 1);
        }
    }

    /// Copies the readings out, after the compute pass that wrote them.
    pub fn copy(&mut self, cmds: &mut CommandRecorder<'_>, measure: &Measure, frame: u64) {
        let Some(at) = measure.staging else {
            return;
        };
        let staging = &mut self.ring[at];
        cmds.copy_buffer_to_buffer(&self.widest, 0, &staging.buffer, 0, BYTES);
        staging.state = State::Copied(frame);
    }
}
