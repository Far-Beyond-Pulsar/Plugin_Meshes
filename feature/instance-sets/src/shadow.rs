//! The sets as casters: `shaders/sets_shadow.wgsl` lists a face's instances,
//! `shaders/sets_shadow_draw.wgsl` draws them into the lights' atlas.
//!
//! The atlas is the lights' and open to any kind's drawer in
//! `Phase::ShadowCasters`: this one draws into the faces' cached static layer,
//! after the mesh drawer, so a set costs shadows only when the sun, the
//! cascades' window or a set changes. One face is listed and drawn at a time over
//! the same buffers: the memory is the busiest face's.

use helio_core::graph::ResourceBuilder;
use helio_core::gpu_cache::GpuCache;
use helio_core::{BufferKey, PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_light_api::{
    shadow_atlas_target, shadow_matrices, ShadowAtlasControl, ShadowAtlasFrameData, ShadowDirtyBuffers, ShadowFaceMode,
    ShadowMatricesFrameData, SHADOW_ATLAS_TARGET, SHADOW_MATRICES,
};
use helio_mesh_api::{
    DrawSlots, MeshSetLink, MeshSetTable, DRAW_INDEXED_INDIRECT_STRIDE, MESH_INDICES, MESH_SETS, MESH_SET_CELLS,
    MESH_SET_DRAWS, MESH_SET_RECORDS, MESH_VERTICES, OWNED_GEOMETRY_SECTIONS,
};
use helio_pass_gbuffer::depth_material::DepthMaterialBindings;
use std::collections::HashMap;
use std::sync::Arc;

use crate::stages::{self, dispatch, grown, layout, numbered, storage, Counters, Groups, Slot};

pub const SOURCE: &str = include_str!("../shaders/sets_shadow.wgsl");
pub const DRAW_SOURCE: &str = include_str!("../shaders/sets_shadow_draw.wgsl");

/// The snippets both shaders are compiled with.
pub const SNIPPETS: [helio_core::shader::ShaderSnippet; 5] = [
    helio_light_api::SHADOW_ATLAS_SNIPPET,
    helio_mesh_api::OBJECT_ROW_SNIPPET,
    helio_mesh_api::DRAW_ROWS_SNIPPET,
    helio_mesh_api::MESH_INSTANCE_RECORD_SNIPPET,
    helio_mesh_api::MESH_INSTANCE_SETS_SNIPPET,
];

/// `Face` of the shaders. 64 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Face {
    origin: [f32; 3],
    cells: u32,
    eye: [f32; 3],
    face: u32,
    gate: u32,
    groups: u32,
    instances: u32,
    entries: u32,
    min_texels: f32,
    min_texels_local: f32,
    triangles: u32,
    /// Whether the face is over its budget ([`MeshSetShadowPass::coarser`]).
    thinned: u32,
}

const _: () = assert!(std::mem::size_of::<Face>() == 64);

/// Words of the work buffer (`W_*` of the shader).
mod word {
    pub const CELLS: u64 = 0;
    pub const ENTRIES: u64 = 4;
    pub const KEPT: usize = 9;
    pub const TRIANGLES: usize = 10;
    pub const ENTRIES_ASKED: usize = 11;
    pub const LOST: usize = 12;
    pub const OVER_BUDGET: usize = 13;
    pub const LEFT_OUT: usize = 14;
    pub const COUNT: usize = 16;
}

/// Bytes between two faces' parameters (the dynamic offset alignment's ceiling).
const STRIDE: u64 = 256;
/// Faces drawn in a frame; the lights hand out fewer. One past it stays due.
const MAX_FACES: usize = 32;
/// The bit of `face_dirty` that marks the static layer.
const STATIC_BIT: u32 = 2;
/// The kinds a caster leaves out ([`helio_light_api::ShadowResident::flags`]): static ones.
const SKIPS_STATIC: u32 = 16;
/// The most triangles the faces of one frame draw together, by the most of one face
/// ([`MeshSetLink::shadow_triangles`]). They are one submission: past some length of
/// it the device is lost.
const FACES_AT_MOST: u32 = 4;
/// Texels of a local light's face a caster has to span. A sun face over its
/// budget starts from the same width: its own setting may be 0.
const LOCAL_MIN_TEXELS: f32 = 0.5;
/// How much a face over its budget raises its smallest caster at a time, and at most.
const COARSER_STEP: f32 = 1.5;
const MOST_COARSER: f32 = 64.0;
/// The most casters and draws of them a face lists (8 bytes each).
const MAX_ENTRIES: u32 = 1 << 22;

struct Buffers {
    instances: u32,
    entries: u32,
    cells: u32,
    groups: u32,
    draws: u32,
    work: wgpu::Buffer,
    dispatch: wgpu::Buffer,
    kept_cells: wgpu::Buffer,
    kept: wgpu::Buffer,
    lists: wgpu::Buffer,
    out_draws: wgpu::Buffer,
    out_entries: wgpu::Buffer,
}

impl Buffers {
    fn new(device: &wgpu::Device, instances: u32, entries: u32, table: &MeshSetTable) -> Self {
        let [cells, groups, draws] = [table.cells, table.groups, table.draws].map(|n| n.max(1).next_power_of_two());
        let made = |label, rows: u32, bytes: u64| storage(device, label, u64::from(rows) * bytes);
        Self {
            instances,
            entries,
            cells,
            groups,
            draws,
            work: made("Mesh Set Casters Work", word::COUNT as u32, 4),
            dispatch: made("Mesh Set Casters Dispatch", 8, 4),
            kept_cells: made("Mesh Set Casters Cells", cells, 4),
            kept: made("Mesh Set Casters Kept", instances, 8),
            lists: made("Mesh Set Casters Ranges", groups, 16),
            out_draws: made("Mesh Set Casters Draws", draws, DRAW_INDEXED_INDIRECT_STRIDE),
            out_entries: made("Mesh Set Casters Entries", entries, 8),
        }
    }

    fn holds(&self, instances: u32, entries: u32, table: &MeshSetTable) -> bool {
        self.instances == instances
            && self.entries == entries
            && table.cells <= self.cells
            && table.groups <= self.groups
            && table.draws <= self.draws
    }
}

/// One face to draw.
struct Job {
    face: usize,
    gate: u32,
    /// The spread layer's matrices and target, not the frame's.
    spread: bool,
    /// x, y and size in the atlas.
    tile: [u32; 3],
}

/// Draws the sets' casters.
pub struct MeshSetShadowPass {
    link: MeshSetLink,
    dirty: ShadowDirtyBuffers,
    control: ShadowAtlasControl,
    cells: wgpu::ComputePipeline,
    args: wgpu::ComputePipeline,
    instances: wgpu::ComputePipeline,
    ranges: wgpu::ComputePipeline,
    entries: wgpu::ComputePipeline,
    draw: helio_core::shader::DeferredRender,
    list_bgl: wgpu::BindGroupLayout,
    draw_bgl: wgpu::BindGroupLayout,
    groups: GpuCache,
    materials: DepthMaterialBindings,
    uniforms: wgpu::Buffer,
    /// Each face's counters of the frame.
    totals: wgpu::Buffer,
    counters: Counters,
    buffers: Buffers,
    slots: DrawSlots,
    table: Arc<MeshSetTable>,
    revision: Option<u64>,
    /// The most triangles one face draws, in units of 64.
    triangles: u32,
    /// By face: what raises its smallest caster to hold its budget. A face not here holds
    /// without. Each has its own: a far cascade over dense ground costs the near ones nothing.
    coarser: HashMap<usize, f32>,
}

impl MeshSetShadowPass {
    pub fn new(device: &wgpu::Device, link: MeshSetLink, dirty: ShadowDirtyBuffers, control: ShadowAtlasControl) -> Self {
        use Slot::*;
        let compute = wgpu::ShaderStages::COMPUTE;
        let list_bgl = layout(
            device,
            "Mesh Set Casters BGL",
            compute,
            &[Uniform(true), Read, Read, Read, Read, Read, Read, Write, Write, Write, Write, Write, Write],
        );
        let draw_bgl = layout(
            device,
            "Mesh Set Shadow BGL",
            wgpu::ShaderStages::VERTEX,
            &[Uniform(true), Read, Read, Read, Read, Read],
        );
        let pipeline_layout = |label, groups: &[Option<&wgpu::BindGroupLayout>]| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: groups,
                immediate_size: 0,
            })
        };
        let module = helio_core::shader::module_with(device, "Mesh Set Casters Shader", SOURCE, &SNIPPETS);
        let over = pipeline_layout("Mesh Set Casters Layout", &[Some(&list_bgl)]);
        let stage = |entry| stages::pipeline(device, &module, &over, entry, &[]);

        let materials = DepthMaterialBindings::new(device);
        let source = materials.shader_source(&helio_core::shader::resolve_with(DRAW_SOURCE, &SNIPPETS));
        let shader = helio_core::shader::module(device, "Mesh Set Shadow Shader", &source);
        let draw_layout = pipeline_layout("Mesh Set Shadow Layout", &[Some(&draw_bgl), Some(&materials.layout)]);
        let draw = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Mesh Set Shadow Pipeline"),
                layout: Some(&draw_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[
                        Some(wgpu::VertexBufferLayout {
                            array_stride: helio_mesh_api::PackedVertex::STRIDE,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &[
                                helio_mesh_api::PackedVertex::POSITION,
                                wgpu::VertexAttribute { shader_location: 1, ..helio_mesh_api::PackedVertex::UV0 },
                            ],
                        }),
                        Some(helio_mesh_api::DRAW_SLOT_LAYOUT),
                    ],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                // Both sides cast, as the mesh drawer's: a mirrored instance needs nothing of its own.
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        Self {
            link,
            dirty,
            control,
            cells: stage("cs_cells"),
            args: stage("cs_args"),
            instances: stage("cs_instances"),
            ranges: stage("cs_layout"),
            entries: stage("cs_entries"),
            draw,
            list_bgl,
            draw_bgl,
            groups: GpuCache::new(),
            materials,
            uniforms: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Mesh Set Casters Faces"),
                size: STRIDE * MAX_FACES as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            totals: storage(device, "Mesh Set Casters Totals", (MAX_FACES * word::COUNT * 4) as u64),
            counters: Counters::new("Mesh Set Casters Counters", 8),
            buffers: Buffers::new(device, 1 << 14, 1 << 15, &MeshSetTable::default()),
            slots: DrawSlots::default(),
            table: Arc::default(),
            revision: None,
            triangles: 0,
            coarser: HashMap::new(),
        }
    }

    /// Texels of `face` a caster has to span: of a sun's (its `setting`), of a local light's.
    fn texels(&self, face: usize, setting: f32) -> [f32; 2] {
        match self.coarser.get(&face) {
            Some(coarser) => [setting.max(LOCAL_MIN_TEXELS) * coarser, LOCAL_MIN_TEXELS * coarser],
            None => [setting, LOCAL_MIN_TEXELS],
        }
    }

    /// Every face is drawn anew: what the frames before counted is over.
    fn redraw(&mut self) {
        self.control.invalidate_static();
        self.counters.forget();
        let texels = self.coarser.values().fold(0.0f32, |most, coarser| most.max(LOCAL_MIN_TEXELS * coarser)).ceil() as u32;
        self.link.edit_report(|report| (report.shadow_lost, report.shadow_left_out, report.shadow_texels) = (0, 0, texels));
    }

    /// Follows the counters of an earlier frame. A face that came out short is
    /// drawn again, with room or without the smallest casters.
    fn follow(&mut self, device: &wgpu::Device) {
        let (mut instances, mut entries) = (self.buffers.instances, self.buffers.entries);
        if let Some((words, faces)) = self.counters.take() {
            let most = |at: usize| words.chunks_exact(word::COUNT).map(|face| face[at]).max().unwrap_or(0);
            let limit = stages::rows_bound(device, 8).min(MAX_ENTRIES);
            let (kept, asked) = (most(word::KEPT), most(word::ENTRIES_ASKED));
            let short = kept > instances || asked > entries;
            instances = grown(instances, kept, limit);
            entries = grown(entries, asked, limit);
            let grew = instances != self.buffers.instances || entries != self.buffers.entries;
            let (lost, over) = (most(word::LOST), most(word::OVER_BUDGET));
            let mut raised = false;
            for (&face, words) in faces.iter().zip(words.chunks_exact(word::COUNT)) {
                let short = words[word::KEPT] > self.buffers.instances || words[word::ENTRIES_ASKED] > self.buffers.entries;
                let held = self.coarser.get(&face).copied().unwrap_or(1.0);
                if (words[word::OVER_BUDGET] > 0 || short && !grew) && held < MOST_COARSER {
                    self.coarser.insert(face, held * COARSER_STEP);
                    raised = true;
                } else if words[word::KEPT] > 0 && words[word::TRIANGLES] < self.triangles / 8 && held > 1.0 {
                    // The face looks elsewhere now. Taken up when it is next drawn, so nothing goes back and forth.
                    let less = held / COARSER_STEP;
                    if less > 1.01 { self.coarser.insert(face, less) } else { self.coarser.remove(&face) };
                }
            }
            if raised || grew {
                self.redraw();
            } else {
                // The faces are drawn once and then kept: a later frame's 0 is of other faces.
                let left_out = most(word::LEFT_OUT);
                self.link.edit_report(|report| {
                    report.shadow_lost = report.shadow_lost.max(lost).max(over);
                    report.shadow_left_out = report.shadow_left_out.max(left_out);
                });
                for (face, words) in faces.iter().zip(words.chunks_exact(word::COUNT)).filter(|(_, words)| words[word::LEFT_OUT] > 0) {
                    log::debug!(
                        "mesh instance casters thinned: face {face}, under {:.2} texels, {} drawn, {} left out, {} triangles",
                        LOCAL_MIN_TEXELS * self.coarser.get(face).copied().unwrap_or(1.0),
                        words[word::KEPT],
                        words[word::LEFT_OUT],
                        u64::from(words[word::TRIANGLES]) * 64,
                    );
                }
            }
        }
        if !self.buffers.holds(instances, entries, &self.table) {
            self.buffers = Buffers::new(device, instances, entries, &self.table);
        }
    }
}

const SCENE: [&str; 7] = [
    MESH_SET_CELLS.name(),
    MESH_SETS.name(),
    MESH_SET_RECORDS.name(),
    MESH_SET_DRAWS.name(),
    OWNED_GEOMETRY_SECTIONS.name(),
    MESH_VERTICES.name(),
    MESH_INDICES.name(),
];

impl RenderPass for MeshSetShadowPass {
    fn name(&self) -> &'static str {
        "MeshSetShadow"
    }

    fn is_member(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.table = self.link.table();
        // The last set left, or a change: the cached faces still hold what was.
        let revision = self.table.casts.then_some(self.table.shadow_revision);
        let triangles = self.link.shadow_triangles();
        if (self.revision, self.triangles) != (revision, triangles) {
            (self.revision, self.triangles) = (revision, triangles);
            self.coarser.clear();
            self.redraw();
        }
        self.table.casts && self.table.cells > 0
    }

    fn on_leave(&mut self, device: &wgpu::Device) {
        self.groups = GpuCache::new();
        self.buffers = Buffers::new(device, 1 << 14, 1 << 15, &MeshSetTable::default());
    }

    fn scene_buffers(&self) -> &'static [&'static str] {
        &SCENE
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        builder.read(SHADOW_MATRICES);
        builder.read(SHADOW_ATLAS_TARGET);
        builder.read_optional("shadow_dirty");
        builder.read(helio_mats::MATERIAL_TEXTURES);
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        _target: &'a wgpu::TextureView,
        _depth: &'a wgpu::TextureView,
        _resources: &'a helio_core::ResourceRegistry<'a>,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        None
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.groups.end_frame();
        self.follow(ctx.device);
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if self.materials.update(ctx) {
            self.control.notify_textures_changed();
        }
        let Some(materials) = self.materials.group.as_ref() else { return Ok(()) };
        let Some(atlas) = ctx.registry.get::<ShadowAtlasFrameData<'_>>(shadow_atlas_target()) else { return Ok(()) };
        let Some(views) = ctx.registry.get::<ShadowMatricesFrameData<'_>>(shadow_matrices()) else { return Ok(()) };
        let Some(residency) = views.residency else { return Ok(()) };
        let mut jobs: Vec<Job> = Vec::new();
        if let Some(spread) = atlas.spread.filter(|spread| spread.next == 0) {
            jobs.push(Job { face: spread.face, gate: 0, spread: true, tile: [spread.tile.x, spread.tile.y, spread.tile.size] });
        }
        if atlas.static_work {
            for service in atlas.selected {
                let light = &residency.residents[service.face / 6];
                // A sun face is asked for whenever the static layer is open: the GPU marks a moved
                // cascade this frame, `pending_bits` shows it only later. The gate skips a clean one.
                let due = service.static_dirty || light.light_type == 0 || atlas.pending_bits[service.face] & STATIC_BIT != 0;
                if due && service.mode == ShadowFaceMode::InPlace && light.flags & SKIPS_STATIC == 0 {
                    let tile = light.tiles[service.face % 6];
                    let gate = if service.static_dirty { 0 } else { STATIC_BIT };
                    jobs.push(Job { face: service.face, gate, spread: false, tile: [tile.x, tile.y, tile.size] });
                }
            }
        }
        if jobs.len() > MAX_FACES {
            // Drawn without the sets this time: all of them once more.
            jobs.truncate(MAX_FACES);
            self.control.invalidate_static();
        }
        if jobs.is_empty() {
            return Ok(());
        }
        let held = SCENE.map(|name| ctx.scene_buffers.get(BufferKey::of(name)).map(|handle| handle.buffer.clone()));
        let [Some(cells), Some(sets), Some(records), Some(draws), Some(sections), Some(vertices), Some(indices)] = held
        else {
            return Ok(());
        };
        let table = &self.table;
        let b = &self.buffers;
        let desired = views.desired_matrices.unwrap_or(views.shadow_matrices);
        let origin = ctx.world_origin.as_vec3().to_array();
        let [x, y, z, _] = ctx.camera_data.position_near;
        let triangles = (self.triangles / (jobs.len() as u32).div_ceil(FACES_AT_MOST)).max(1);
        let mut faces = vec![0u8; jobs.len() * STRIDE as usize];
        for (job, bytes) in jobs.iter().zip(faces.chunks_exact_mut(STRIDE as usize)) {
            let [min_texels, min_texels_local] = self.texels(job.face, views.budget.min_caster_texels);
            let face = Face {
                origin,
                cells: table.cells,
                eye: [x, y, z],
                face: job.face as u32,
                gate: job.gate,
                groups: table.groups,
                instances: b.instances,
                entries: b.entries,
                min_texels,
                min_texels_local,
                triangles,
                thinned: u32::from(self.coarser.contains_key(&job.face)),
            };
            bytes[..64].copy_from_slice(bytemuck::bytes_of(&face));
        }
        ctx.write_buffer(&self.uniforms, 0, &faces);

        let params = || {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &self.uniforms,
                offset: 0,
                size: std::num::NonZeroU64::new(64),
            })
        };
        let bind = |layout, buffers: &[&wgpu::Buffer]| {
            let mut resources = vec![params()];
            resources.extend(buffers.iter().map(|buffer| buffer.as_entire_binding()));
            self.groups.bind_group(
                ctx.device,
                &wgpu::BindGroupDescriptor { label: Some("Mesh Set Casters BG"), layout, entries: &numbered(resources) },
            )
        };
        let groups_over = |matrices: &wgpu::Buffer| {
            let list = bind(
                &self.list_bgl,
                &[
                    matrices, &self.dirty.face_dirty, &cells, &sets, &records, &draws, &b.work, &b.kept_cells, &b.kept,
                    &b.lists, &b.out_draws, &b.out_entries,
                ],
            );
            let draw = bind(&self.draw_bgl, &[matrices, &sets, &records, &b.out_entries, &sections]);
            (list, draw)
        };
        let frame = groups_over(desired);
        let spread = atlas.spread_matrices.map(groups_over);
        let slots = self.slots.buffer(ctx.device, b.entries).clone();

        let mut cmds = ctx.graphics_cmds();
        cmds.clear_buffer(&self.totals, 0, None);
        for (at, job) in jobs.iter().enumerate() {
            let offset = [at as u32 * STRIDE as u32];
            let (groups, view) = if job.spread {
                let (Some(groups), Some(view)) = (spread.as_ref(), atlas.spread_back_view) else { continue };
                (groups, view)
            } else {
                (&frame, atlas.static_face_view)
            };
            cmds.clear_buffer(&b.work, 0, None);
            cmds.clear_buffer(&b.lists, 0, None);
            cmds.clear_buffer(&b.out_draws, 0, None);
            let bound: [(&wgpu::BindGroup, &[u32]); 1] = [(&groups.0, &offset)];
            let args = |cmds: &mut helio_core::CommandRecorder<'_>| {
                dispatch(cmds, "Mesh Set Casters Args", &self.args, &bound, Groups::Direct(1));
                cmds.copy_buffer_to_buffer(&b.work, 0, &b.dispatch, 0, 32);
            };
            let direct = table.cells.div_ceil(64).min(65_535);
            dispatch(&mut cmds, "Mesh Set Casters Cells", &self.cells, &bound, Groups::Direct(direct));
            args(&mut cmds);
            dispatch(&mut cmds, "Mesh Set Casters", &self.instances, &bound, Groups::Indirect(&b.dispatch, word::CELLS * 4));
            args(&mut cmds);
            dispatch(&mut cmds, "Mesh Set Casters Ranges", &self.ranges, &bound, Groups::Direct(1));
            dispatch(&mut cmds, "Mesh Set Casters Entries", &self.entries, &bound, Groups::Indirect(&b.dispatch, word::ENTRIES * 4));
            let bytes = (word::COUNT * 4) as u64;
            cmds.copy_buffer_to_buffer(&b.work, 0, &self.totals, at as u64 * bytes, bytes);

            let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Mesh Set Shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view,
                    // The atlas pass cleared the tile, the mesh drawer drew into it.
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let [x, y, size] = job.tile.map(|v| v as f32);
            pass.set_viewport(x, y, size, size, 0.0, 1.0);
            pass.set_pipeline(&self.draw);
            pass.set_bind_group(0, &groups.1, &offset);
            pass.set_bind_group(1, materials, &[]);
            pass.set_vertex_buffer(0, vertices.slice(..));
            pass.set_vertex_buffer(1, slots.slice(..));
            pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
            helio_mesh_api::multi_draw_indexed_indirect(&mut pass, &b.out_draws, 0, table.draws, None);
        }
        let bytes = (MAX_FACES * word::COUNT * 4) as u64;
        if !self.counters.copy(ctx.device, &mut cmds, &self.totals, bytes, jobs.iter().map(|job| job.face).collect()) {
            // What these faces left out would go unseen.
            self.control.invalidate_static();
        }
        Ok(())
    }
}
