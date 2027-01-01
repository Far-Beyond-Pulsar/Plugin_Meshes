//! The meshes in the editor's selection mask
//! (`helio_frame_api::Phase::SelectionMask`), for the selection outline.
//!
//! Two passes, the first publishing the second's draws ([`SelectionDraws`]):
//!
//! - [`SelectionSelectPass`], compute before the phase: of this frame's
//!   culled draws (the G-buffer's), each instance whose object is selected
//!   becomes a draw of its own; instances that virtual geometry draws and those
//!   with a ready impostor, which the cull leaves out, are taken from the batch's
//!   groups instead, so an object has its outline whatever draws it (from the
//!   triangles the batch holds: the simple copy of a mesh drawn as clusters). An
//!   instance finds its object through
//!   [`helio_mesh_api::STATIC_OBJECT_OWNERS`] (structure, written by the
//!   scene join) and reads the host's selection rows
//!   ([`helio_frame_api::selection::OBJECT_SELECTED`]), so a selection change
//!   writes one row per object and no join or batch work follows it.
//! - [`SelectionMaskPass`], the phase's drawer: those draws, depth only and
//!   unjittered, placed as the G-buffer places them.
//!
//! The selection costs one invocation per visible instance and per batch
//! instance (one workgroup a group each), and drawing it costs what is selected. Outside the editor neither pass records anything.

use helio_core::frame_values::COORDINATE_SPACES;
use helio_core::graph::ports::{Buffer, Contract, Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::graph::DescriptorContext;
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_frame_api::selection::{MASK_DEPTH, MASK_OWNER, OBJECT_REMOTE_SELECTED, OBJECT_SELECTED};
use helio_mesh_api::{
    multi_draw_indexed_indirect, CulledBatchFrameData, DrawSlots, GpuDrawCount,
    ObjectBatchFrameData, CULLED_BATCH, DRAW_SLOT_LAYOUT, DRAW_VERTEX_LAYOUT, OBJECT_BATCH,
    STATIC_OBJECT_OWNERS,
};

/// Bytes of one indirect draw (`DrawIndexedIndirectArgs`).
const DRAW_BYTES: u64 = std::mem::size_of::<helio_mesh_api::DrawIndexedIndirectArgs>() as u64;
/// The bindings of `selection_select.wgsl` each entry point uses (the
/// pipelines' layouts are derived from the shader).
const CULLED_BINDINGS: [u32; 11] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
const LEFT_OUT_BINDINGS: [u32; 9] = [0, 4, 5, 6, 7, 8, 9, 10, 11];

/// The selected draws, published by [`SelectionSelectPass`] and drawn by
/// [`SelectionMaskPass`].
#[derive(Clone)]
pub struct SelectionDraws {
    /// One `DrawIndexedIndirectArgs` per selected visible instance.
    draws: wgpu::Buffer,
    /// `[count, ..]`: how many of `draws` were written (may exceed `capacity`).
    count: wgpu::Buffer,
    /// Rows `draws` and `selected` hold.
    capacity: u32,
    /// Each selected draw's instance and mask value (`selection_select.wgsl`).
    selected: wgpu::Buffer,
    /// Whether this frame's selection ran (the editor, with selection rows and
    /// mesh owners present).
    active: bool,
}

/// This frame's [`SelectionDraws`].
pub const MESH_SELECTION_DRAWS: Contract<Value<SelectionDraws>> =
    Contract::value("mesh_selection_draws", "helio.meshes.selection_draws");

/// The select pass's ports.
#[derive(Clone, Copy)]
pub struct SelectionSelectPorts {
    batch: Port<Value<ObjectBatchFrameData>>,
    culled: Port<Value<CulledBatchFrameData>>,
    owners: Port<Buffer>,
    selected: Port<Buffer>,
    /// Without remote rows (a host that publishes none) nothing is selected
    /// remotely.
    remote: Port<Buffer>,
    out: Port<Value<SelectionDraws>>,
}

impl Ports for SelectionSelectPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            batch: io.read("object_batch", OBJECT_BATCH),
            culled: io.read("culled_batch", CULLED_BATCH),
            owners: io.scene(STATIC_OBJECT_OWNERS),
            selected: io.scene(OBJECT_SELECTED),
            remote: io.scene(OBJECT_REMOTE_SELECTED),
            out: io.publish("mesh_selection_draws", MESH_SELECTION_DRAWS),
        }
    }
}

/// The mask drawer's ports.
#[derive(Clone, Copy)]
pub struct SelectionMaskPorts {
    batch: Port<Value<ObjectBatchFrameData>>,
    draws: Opt<Value<SelectionDraws>>,
    vertices: Port<Buffer>,
    indices: Port<Buffer>,
    pool_vertices: Port<Buffer>,
    skin: Port<Buffer>,
    skin_rows: Port<Buffer>,
    spaces: Port<Buffer>,
    depth: Port<Texture>,
    owner: Port<Texture>,
}

impl Ports for SelectionMaskPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            batch: io.read("object_batch", OBJECT_BATCH),
            draws: io.maybe("mesh_selection_draws", MESH_SELECTION_DRAWS),
            vertices: io.scene(helio_mesh_api::MESH_VERTICES),
            indices: io.scene(helio_mesh_api::MESH_INDICES),
            pool_vertices: io.scene(helio_mesh_api::MESH_POOL_VERTICES),
            skin: io.scene(helio_mesh_api::SKIN_CACHE),
            skin_rows: io.scene(helio_mesh_api::SKIN_CACHE_ROWS),
            spaces: io.host(COORDINATE_SPACES.name, COORDINATE_SPACES),
            depth: io.draw("selection_depth", MASK_DEPTH),
            owner: io.draw("selection_owner", MASK_OWNER),
        }
    }
}

impl SelectionDraws {
    fn new(device: &wgpu::Device, capacity: u32) -> Self {
        let capacity = capacity.max(1).next_power_of_two();
        let indirect = wgpu::BufferUsages::INDIRECT
            | wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST;
        Self {
            draws: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Mesh Selection Draws"),
                size: DRAW_BYTES * u64::from(capacity),
                usage: indirect,
                mapped_at_creation: false,
            }),
            count: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Mesh Selection Draw Count"),
                size: 16,
                usage: indirect,
                mapped_at_creation: false,
            }),
            selected: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Mesh Selection Instances"),
                size: 8 * u64::from(capacity),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            capacity,
            active: false,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SelectParams {
    draw_capacity: u32,
    out_capacity: u32,
    gpu_count: u32,
    count_word: u32,
}

/// Turns this frame's culled draws of selected objects into
/// [`SelectionDraws`]. Compute before the selection mask phase.
pub struct SelectionSelectPass {
    decls: Vec<PortDecl>,
    ports: SelectionSelectPorts,
    editor: bool,
    /// Made by the first `prepare`, grown with the batch.
    output: Option<SelectionDraws>,
    pipeline: helio_core::shader::DeferredCompute,
    left_out: helio_core::shader::DeferredCompute,
    params: wgpu::Buffer,
    /// Bound as the draw count where the batch has no GPU count (the shader
    /// then ignores it). It cannot be the output count: a buffer bound
    /// read-only and read-write in one dispatch is a usage conflict.
    no_count: wgpu::Buffer,
    bind: Option<(Vec<wgpu::Buffer>, [wgpu::BindGroup; 2])>,
}

impl SelectionSelectPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = helio_core::shader::module_with(
            device,
            "Mesh Selection Select",
            helio_core::include_wgsl!("../shaders/selection_select.wgsl"),
            &[helio_mesh_api::DRAW_ROWS_SNIPPET],
        );
        let entry = |name: &'static str| {
            helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some("Mesh Selection Select"),
                    layout: None,
                    module: &shader,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };
        let pipeline = entry("cs_select");
        let left_out = entry("cs_select_left_out");
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Mesh Selection Params"),
            size: std::mem::size_of::<SelectParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let no_count = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Mesh Selection No Draw Count"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let (decls, ports) = SelectionSelectPorts::declared(Vec::new());
        Self {
            decls,
            ports,
            editor: false,
            output: None,
            pipeline,
            left_out,
            params,
            no_count,
            bind: None,
        }
    }
}

impl RenderPass for SelectionSelectPass {
    fn name(&self) -> &'static str {
        "MeshSelectionSelect"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        if let Some(output) = &self.output {
            ports.publish(self.ports.out, output.clone());
        }
    }

    fn set_editor_mode(&mut self, enabled: bool) {
        self.editor = enabled;
    }

    /// A member only in the editor: outside it the selection mask phase
    /// (the clear, every kind's mask drawer and the outline) records nothing,
    /// and all of them leave together, so the mask has no reader left.
    fn is_member(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.editor
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let capacity = ctx.ports.value(self.ports.batch).group_capacity;
        if self
            .output
            .as_ref()
            .is_none_or(|output| capacity > output.capacity)
        {
            self.output = Some(SelectionDraws::new(ctx.device, capacity));
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(output) = self.output.as_mut() else {
            return Ok(());
        };
        output.active = false;
        if !self.editor {
            return Ok(());
        }
        let batch = ctx.value(self.ports.batch);
        let culled = ctx.value(self.ports.culled);
        let (Some(owners), Some(selected)) =
            (ctx.rows(self.ports.owners), ctx.rows(self.ports.selected))
        else {
            return Ok(());
        };
        let remote = ctx.buffer(self.ports.remote);
        let (draws, count) = (output.draws.clone(), output.count.clone());
        let instances = output.selected.clone();
        let capacity = output.capacity;
        let (max_draws, gpu_count) = batch.all_draws();
        let gpu_count = gpu_count.filter(|count| count.offset % 4 == 0);
        ctx.write_buffer(
            &self.params,
            0,
            bytemuck::bytes_of(&SelectParams {
                draw_capacity: max_draws,
                out_capacity: capacity,
                gpu_count: u32::from(gpu_count.is_some()),
                count_word: gpu_count.map_or(0, |count| (count.offset / 4) as u32),
            }),
        );
        let bound = vec![
            self.params.clone(),
            culled.indirect.clone(),
            gpu_count.map_or_else(|| self.no_count.clone(), |count| count.buffer.clone()),
            culled.compacted_indices.clone(),
            batch.instances.clone(),
            owners.buffer.clone(),
            selected.buffer.clone(),
            draws.clone(),
            count.clone(),
            remote,
            instances,
            batch.draw_calls.clone(),
        ];
        if self
            .bind
            .as_ref()
            .is_none_or(|(cached, _)| *cached != bound)
        {
            let group = |pipeline: &helio_core::shader::DeferredCompute, bindings: &[u32]| {
                let entries: Vec<wgpu::BindGroupEntry<'_>> = bindings
                    .iter()
                    .map(|&binding| wgpu::BindGroupEntry {
                        binding,
                        resource: bound[binding as usize].as_entire_binding(),
                    })
                    .collect();
                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Mesh Selection Select"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                })
            };
            let groups = [
                group(&self.pipeline, &CULLED_BINDINGS),
                group(&self.left_out, &LEFT_OUT_BINDINGS),
            ];
            self.bind = Some((bound, groups));
        }
        let mut cmds = ctx.graphics_cmds();
        // Unused rows must read as empty draws where the device draws a fixed
        // number of them (no GPU count).
        cmds.clear_buffer(&draws, 0, None);
        cmds.clear_buffer(&count, 0, None);
        if max_draws > 0 {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Mesh Selection Select"),
                timestamp_writes: None,
            });
            let groups = &self.bind.as_ref().expect("bound above").1;
            for (pipeline, bind) in [&self.pipeline, &self.left_out].into_iter().zip(groups) {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, bind, &[]);
                // There are no more culled draws than groups.
                pass.dispatch_workgroups_indirect(
                    &batch.group_dispatch.buffer,
                    batch.group_dispatch.offset,
                );
            }
        }
        output.active = true;
        Ok(())
    }
}

/// Draws [`SelectionDraws`] into the selection mask, depth only and
/// unjittered: the meshes' drawer of `Phase::SelectionMask`.
pub struct SelectionMaskPass {
    decls: Vec<PortDecl>,
    ports: SelectionMaskPorts,
    editor: bool,
    pipeline: helio_core::shader::DeferredRender,
    draw_slots: DrawSlots,
    bind: Option<(Vec<wgpu::Buffer>, wgpu::BindGroup)>,
}

impl SelectionMaskPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = helio_core::shader::module_with(
            device,
            "Mesh Selection Mask",
            helio_core::include_wgsl!("../shaders/selection_mask.wgsl"),
            &[
                helio_mesh_api::DRAW_ROWS_SNIPPET,
                helio_mesh_api::SKINNING_SNIPPET,
                helio_frame_api::rays::stream::SNIPPET,
            ],
        );
        let pipeline = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Mesh Selection Mask"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[
                        Some(wgpu::VertexBufferLayout {
                            array_stride: helio_mesh_api::PackedVertex::STRIDE,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &[helio_mesh_api::PackedVertex::POSITION],
                        }),
                        Some(DRAW_SLOT_LAYOUT),
                        Some(DRAW_VERTEX_LAYOUT),
                    ],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R32Uint,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    // The silhouette, whatever the winding (a mirrored or
                    // double-sided mesh outlines the same).
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(helio_core::depth::NEARER_EQUAL),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        let (decls, ports) = SelectionMaskPorts::declared(Vec::new());
        Self {
            decls,
            ports,
            editor: false,
            pipeline,
            draw_slots: DrawSlots::default(),
            bind: None,
        }
    }
}

impl RenderPass for SelectionMaskPass {
    fn name(&self) -> &'static str {
        "MeshSelectionMask"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn set_editor_mode(&mut self, enabled: bool) {
        self.editor = enabled;
    }

    /// A member only in the editor: outside it the selection mask phase
    /// (the clear, every kind's mask drawer and the outline) records nothing,
    /// and all of them leave together, so the mask has no reader left.
    fn is_member(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.editor
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        ctx: &DescriptorContext<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        if !self.editor {
            return None;
        }
        let color_attachments: &'a [Option<wgpu::RenderPassColorAttachment<'a>>] = storage
            .retain_boxed_slice(Box::new([Some(wgpu::RenderPassColorAttachment {
                view: ctx.ports.view(self.ports.owner),
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: ctx.load_op(self.ports.owner, wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })]));
        Some(wgpu::RenderPassDescriptor {
            label: Some("Mesh Selection Mask"),
            color_attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: ctx.ports.view(self.ports.depth),
                depth_ops: Some(wgpu::Operations {
                    load: ctx.load_op(self.ports.depth, helio_core::depth::CLEAR),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if !self.editor {
            return Ok(());
        }
        let Some(SelectionDraws {
            draws,
            count,
            capacity,
            selected,
            active: true,
        }) = ctx
            .try_value(self.ports.draws)
            .map(|draws| (*draws).clone())
        else {
            return Ok(());
        };
        let batch = ctx.value(self.ports.batch);
        let (Some(vertices), Some(indices)) =
            (ctx.rows(self.ports.vertices), ctx.rows(self.ports.indices))
        else {
            return Ok(());
        };
        let spaces = ctx.buffer(self.ports.spaces);
        let skin = ctx.buffer(self.ports.skin);
        let palette = ctx.buffer(self.ports.skin_rows);
        let bound = vec![
            ctx.camera.clone(),
            batch.instances.clone(),
            selected,
            spaces,
            skin,
            palette,
        ];
        if self
            .bind
            .as_ref()
            .is_none_or(|(cached, _)| *cached != bound)
        {
            let layout = self.pipeline.get_bind_group_layout(0);
            let entries: Vec<wgpu::BindGroupEntry<'_>> = bound
                .iter()
                .enumerate()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Mesh Selection Mask"),
                layout: &layout,
                entries: &entries,
            });
            self.bind = Some((bound, group));
        }
        // The slot indexes the selected rows.
        let slots = self.draw_slots.buffer(ctx.device, capacity).clone();
        let pool_vertices = ctx
            .rows(self.ports.pool_vertices)
            .map(|handle| handle.buffer);
        let numbers = helio_mesh_api::draw_vertices(pool_vertices.as_ref(), &slots).clone();
        let gpu_count = ctx
            .device
            .features()
            .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
            .then_some(GpuDrawCount {
                buffer: &count,
                offset: 0,
            });
        let Some(mut pass) = ctx.render_cmds() else {
            return Ok(());
        };
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind.as_ref().expect("bound above").1, &[]);
        pass.set_vertex_buffer(0, vertices.buffer.slice(..));
        pass.set_vertex_buffer(1, slots.slice(..));
        pass.set_vertex_buffer(2, numbers.slice(..));
        pass.set_index_buffer(indices.buffer.slice(..), wgpu::IndexFormat::Uint32);
        multi_draw_indexed_indirect(&mut pass, &draws, 0, capacity, gpu_count);
        Ok(())
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::RenderSize) {}
}
