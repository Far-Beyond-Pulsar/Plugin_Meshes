//! The sets as casters: `shaders/sets_shadow.wgsl` lists a face's instances,
//! `shaders/sets_shadow_draw.wgsl` draws them into the lights' atlas.
//!
//! The atlas is the lights' and open to any kind's drawer in
//! `Phase::ShadowCasters`: this one draws into the faces' cached static layer,
//! after the mesh drawer, so a set costs shadows only when the sun, the
//! cascades' window or a set changes. Only the GPU knows in time whether a cascade
//! moved, so those are asked for whenever the camera moves; up to eight faces go
//! through the stages as one ([`FACES`]), which is what a frame without any due costs.
//!
//! The views of the sun's pages ([`MESH_SUN_PAGE_VIEWS`]) are faces like those, drawn over the
//! mesh drawer's casters in the frames that draw pages. A page is kept as a cached face is, so
//! what draws the faces anew has the pages drawn anew too ([`MeshSetLink::redraw_casters`]), and
//! what a view leaves out is reported with what the faces do.

use helio_core::gpu_cache::GpuCache;
use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Ports, Value};
use helio_core::graph::DescriptorContext;
use helio_core::{PassContext, PortReads, PrepareContext, RenderPass, Result as HelioResult};
use helio_light_api::sun_pages::TRACE_PAGES;
use helio_light_api::{
    ShadowAtlasControl, ShadowAtlasFrameData, ShadowDirtyBuffers, ShadowFaceMode,
    ShadowMatricesFrameData, MAX_SHADOW_FACES, SHADOW_ATLAS_TARGET, SHADOW_DIRTY, SHADOW_VIEWS,
};
use helio_mesh_api::{
    DrawSlots, MeshSetLimits, MeshSetLink, MeshSetTable, SunPageViews,
    DRAW_INDEXED_INDIRECT_STRIDE, MESH_INDICES, MESH_SETS, MESH_SET_CELLS, MESH_SET_DRAWS,
    MESH_SET_PROXIES, MESH_SET_PROXY_INDICES, MESH_SET_RECORDS, MESH_SUN_PAGE_VIEWS, MESH_VERTICES,
    OWNED_GEOMETRY_SECTIONS,
};
use helio_pass_gbuffer::depth_material::{DepthMaterialBindings, DepthMaterialPorts};
use std::sync::Arc;

use crate::stages::{self, dispatch, grown, layout, numbered, storage, Counters, Groups, Slot};

pub const SOURCE: &str = include_str!("../shaders/sets_shadow.wgsl");
pub const DRAW_SOURCE: &str = include_str!("../shaders/sets_shadow_draw.wgsl");

/// The snippets both shaders are compiled with.
pub const SNIPPETS: [helio_core::shader::ShaderSnippet; 7] = [
    helio_frame_api::sampling::HASH_SNIPPET,
    helio_light_api::SHADOW_ATLAS_SNIPPET,
    helio_mesh_api::OBJECT_ROW_SNIPPET,
    helio_mesh_api::DRAW_ROWS_SNIPPET,
    helio_mesh_api::MESH_INSTANCE_RECORD_SNIPPET,
    helio_scene_join::SCENE_JOIN_COMMON_SNIPPET,
    helio_mesh_api::MESH_INSTANCE_SETS_SNIPPET,
];

/// Faces listed and drawn at once (`FACES` of the shaders).
const FACES: usize = 8;

/// `FaceJob` of the shaders.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FaceJob {
    pub face: u32,
    pub gate: u32,
    pub triangles: u32,
    pub cut: u32,
}

/// `Faces` of the shaders.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Faces {
    /// The frame's world origin (`helio_scene_join::origin_pair`).
    pub origin_hi: [f32; 4],
    pub origin_lo: [f32; 3],
    pub cells: u32,
    pub eye: [f32; 3],
    pub faces: u32,
    pub groups: u32,
    pub draws: u32,
    pub instances: u32,
    pub entries: u32,
    pub min_texels: f32,
    pub min_texels_local: f32,
    pub share: u32,
    pub coarse: u32,
    pub each: [FaceJob; FACES],
}

const _: () = assert!(std::mem::size_of::<Faces>() == 208);

/// Words of the work buffer (`W_*` of the shader).
mod word {
    pub const CELLS: u64 = 0;
    pub const ENTRIES: u64 = 4;
    pub const KEPT: usize = 9;
    pub const ENTRIES_ASKED: usize = 10;
    /// What all faces count together, before each one's own.
    pub const SHARED: usize = 16;
    /// The counters: they are read back.
    pub const COUNT: usize = SHARED + super::FACES * FACE;
    /// Classes of widths of each face after the counters (`CLASSES` of the shader).
    pub const CLASSES: usize = 128;

    /// Words of one face's counters (`F_*` of the shader).
    pub const FACE: usize = 16;
    pub const FACE_KEPT: usize = 0;
    pub const TRIANGLES: usize = 1;
    pub const LOST: usize = 2;
    pub const OVER_BUDGET: usize = 3;
    pub const LEFT_OUT: usize = 4;
    pub const CUT: usize = 5;
    pub const COARSE_KEPT: usize = 7;
}

/// Bytes between two batches' parameters (the dynamic offset alignment's ceiling).
const STRIDE: u64 = 256;
/// Faces drawn in a frame; the lights hand out fewer. One past it stays due.
const MAX_FACES: usize = 32;
/// Their batches: the spread layer's one face is its own, and the sun's pages come in views of
/// at least a page each.
const MAX_BATCHES: usize = 1 + MAX_FACES / FACES + TRACE_PAGES.div_ceil(FACES);
/// The first row of the cuts of page views, a row a place in the batch. A view is of another
/// window each time: it starts from no cut, where a face goes on from its last.
const PAGE_CUTS: usize = MAX_SHADOW_FACES;
/// The bit of `face_dirty` that marks the static layer.
const STATIC_BIT: u32 = 2;
/// The kinds a caster leaves out ([`helio_light_api::ShadowResident::flags`]): static ones.
const SKIPS_STATIC: u32 = 16;
/// Texels a side from which on a face of the atlas may draw all the triangles one may
/// ([`MeshSetLimits::shadow_triangles`]). A smaller one draws less by its area, and no
/// less than a quarter: so the lights' budget of texels a frame bounds the
/// triangles of a submission too. Past some length of it the device is lost.
/// A view of the sun's pages is not held to this: the pages planned a frame
/// bound how many there are ([`TRACE_PAGES`]).
const FULL_TILE: f32 = 1024.0;
/// Texels of a local light's face a caster has to span.
const LOCAL_MIN_TEXELS: f32 = 0.5;
/// The most casters and draws of them a batch lists (16 bytes each).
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
        let [cells, groups, draws] =
            [table.cells, table.groups, table.draws].map(|n| n.max(1).next_power_of_two());
        let made = |label, rows: u32, bytes: u64| storage(device, label, u64::from(rows) * bytes);
        Self {
            instances,
            entries,
            cells,
            groups,
            draws,
            work: made(
                "Mesh Set Casters Work",
                // Each face's sums, as drawn and with boxes.
                (word::COUNT + 2 * FACES * word::CLASSES) as u32,
                4,
            ),
            dispatch: made("Mesh Set Casters Dispatch", 8, 4),
            kept_cells: made("Mesh Set Casters Cells", cells, 4 * FACES as u64),
            kept: made("Mesh Set Casters Kept", instances, 16),
            // A group's as its mesh and as boxes.
            lists: made("Mesh Set Casters Ranges", groups, 2 * 16 * FACES as u64),
            out_draws: made(
                "Mesh Set Casters Draws",
                draws + groups,
                DRAW_INDEXED_INDIRECT_STRIDE * FACES as u64,
            ),
            out_entries: made("Mesh Set Casters Entries", entries, 16),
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
    /// Its row in the batch's matrices.
    face: usize,
    /// Its row in the cuts, and what its counters are reported as: the face, or from
    /// [`PAGE_CUTS`] on a view of the sun's pages.
    cut: usize,
    gate: u32,
    /// x, y and size in the atlas.
    tile: [u32; 3],
}

/// Faces that go through the stages together: they share their matrices and their target.
struct Batch<'a> {
    jobs: &'a [Job],
    matrices: &'a wgpu::Buffer,
    view: &'a wgpu::TextureView,
    /// Texels of an orthographic face a caster has to span.
    min_texels: f32,
}

/// The views of the sun's pages as faces to draw.
fn page_jobs(views: &SunPageViews) -> Vec<Job> {
    let jobs = views.tiles.iter().enumerate().map(|(face, &tile)| Job {
        face,
        cut: PAGE_CUTS + face % FACES,
        gate: 0,
        tile,
    });
    jobs.collect()
}

/// The ports of [`MeshSetShadowPass`].
#[derive(Clone, Copy)]
pub struct MeshSetShadowPorts {
    cells: Port<Buffer>,
    sets: Port<Buffer>,
    records: Port<Buffer>,
    draws: Port<Buffer>,
    sections: Port<Buffer>,
    proxies: Port<Buffer>,
    vertices: Port<Buffer>,
    indices: Port<Buffer>,
    views: Port<Value<ShadowMatricesFrameData>>,
    target: Port<Value<ShadowAtlasFrameData>>,
    sun_pages: Opt<Value<SunPageViews>>,
    materials: DepthMaterialPorts,
}

impl Ports for MeshSetShadowPorts {
    fn declare(io: &mut Io) -> Self {
        // Orders the drawer after the stale-face marking; its buffers are the
        // shared dirty buffers.
        io.optional("shadow_dirty", SHADOW_DIRTY);
        Self {
            cells: io.scene(MESH_SET_CELLS),
            sets: io.scene(MESH_SETS),
            records: io.scene(MESH_SET_RECORDS),
            draws: io.scene(MESH_SET_DRAWS),
            sections: io.scene(OWNED_GEOMETRY_SECTIONS),
            proxies: io.scene(MESH_SET_PROXIES),
            vertices: io.scene(MESH_VERTICES),
            indices: io.scene(MESH_INDICES),
            views: io.read("shadow_views", SHADOW_VIEWS),
            target: io.read("shadow_atlas_target", SHADOW_ATLAS_TARGET),
            sun_pages: io.maybe("mesh_sun_page_views", MESH_SUN_PAGE_VIEWS),
            materials: DepthMaterialPorts::declare(io),
        }
    }
}

/// Draws the sets' casters.
pub struct MeshSetShadowPass {
    decls: Vec<PortDecl>,
    io: MeshSetShadowPorts,
    link: MeshSetLink,
    dirty: ShadowDirtyBuffers,
    control: ShadowAtlasControl,
    cells: wgpu::ComputePipeline,
    args: wgpu::ComputePipeline,
    measure: wgpu::ComputePipeline,
    cut: wgpu::ComputePipeline,
    instances: wgpu::ComputePipeline,
    ranges: wgpu::ComputePipeline,
    entries: wgpu::ComputePipeline,
    draw: helio_core::shader::DeferredRender,
    list_bgl: wgpu::BindGroupLayout,
    draw_bgl: wgpu::BindGroupLayout,
    groups: GpuCache,
    materials: DepthMaterialBindings,
    uniforms: wgpu::Buffer,
    /// The index buffer of the boxes' draws ([`MESH_SET_PROXY_INDICES`]).
    box_indices: wgpu::Buffer,
    /// Each batch's counters of the frame.
    totals: wgpu::Buffer,
    /// By [`Job::cut`]: the class of widths it was last cut at.
    cuts: wgpu::Buffer,
    /// The next batch starts from none: other sets, or another budget.
    forget_cuts: bool,
    counters: Counters,
    buffers: Buffers,
    slots: DrawSlots,
    table: Arc<MeshSetTable>,
    revision: Option<u64>,
    limits: MeshSetLimits,
}

impl MeshSetShadowPass {
    pub fn new(
        device: &wgpu::Device,
        link: MeshSetLink,
        dirty: ShadowDirtyBuffers,
        control: ShadowAtlasControl,
    ) -> Self {
        use Slot::*;
        let compute = wgpu::ShaderStages::COMPUTE;
        let list_bgl = layout(
            device,
            "Mesh Set Casters BGL",
            compute,
            &[
                Uniform(true),
                Read,
                Read,
                Read,
                Read,
                Read,
                Read,
                Write,
                Write,
                Write,
                Write,
                Write,
                Write,
                Write,
            ],
        );
        let draw_bgl = layout(
            device,
            "Mesh Set Shadow BGL",
            wgpu::ShaderStages::VERTEX,
            &[Uniform(true), Read, Read, Read, Read, Read, Read],
        );
        let pipeline_layout = |label, groups: &[Option<&wgpu::BindGroupLayout>]| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: groups,
                immediate_size: 0,
            })
        };
        let module =
            helio_core::shader::module_with(device, "Mesh Set Casters Shader", SOURCE, &SNIPPETS);
        let over = pipeline_layout("Mesh Set Casters Layout", &[Some(&list_bgl)]);
        let stage = |entry| stages::pipeline(device, &module, &over, entry, &[]);

        let materials = DepthMaterialBindings::new(device);
        let source =
            materials.shader_source(&helio_core::shader::resolve_with(DRAW_SOURCE, &SNIPPETS));
        let shader = helio_core::shader::module(device, "Mesh Set Shadow Shader", &source);
        let draw_layout = pipeline_layout(
            "Mesh Set Shadow Layout",
            &[Some(&draw_bgl), Some(&materials.layout)],
        );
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
                                wgpu::VertexAttribute {
                                    shader_location: 1,
                                    ..helio_mesh_api::PackedVertex::UV0
                                },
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
        let (decls, io) = MeshSetShadowPorts::declared(Vec::new());
        Self {
            decls,
            io,
            link,
            dirty,
            control,
            cells: stage("cs_cells"),
            args: stage("cs_args"),
            measure: stage("cs_measure"),
            cut: stage("cs_cut"),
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
                size: STRIDE * MAX_BATCHES as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            box_indices: wgpu::util::DeviceExt::create_buffer_init(
                device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some("Mesh Set Box Indices"),
                    contents: bytemuck::cast_slice(&MESH_SET_PROXY_INDICES),
                    usage: wgpu::BufferUsages::INDEX,
                },
            ),
            totals: storage(
                device,
                "Mesh Set Casters Totals",
                (MAX_BATCHES * word::COUNT * 4) as u64,
            ),
            cuts: storage(
                device,
                "Mesh Set Casters Cuts",
                ((PAGE_CUTS + FACES) * 4) as u64,
            ),
            forget_cuts: true,
            counters: Counters::new("Mesh Set Casters Counters", 8),
            buffers: Buffers::new(device, 1 << 14, 1 << 15, &MeshSetTable::default()),
            slots: DrawSlots::default(),
            table: Arc::default(),
            revision: None,
            limits: MeshSetLimits::default(),
        }
    }

    /// What the faces left out. They are drawn once and then kept, so a later frame's 0 is of
    /// other faces: the most stands until all are drawn anew.
    fn report(&self, words: &[u32], faces: &[usize]) {
        let own = words
            .chunks_exact(word::COUNT)
            .flat_map(|batch| batch[word::SHARED..].chunks_exact(word::FACE));
        for (face, words) in faces
            .iter()
            .zip(own)
            .filter(|(face, _)| **face != usize::MAX)
        {
            let (left_out, texels) = (words[word::LEFT_OUT], cut_texels(words[word::CUT]));
            self.link.edit_report(|report| {
                report.shadow_triangles = report.shadow_triangles.max(words[word::TRIANGLES]);
                report.shadow_lost = report
                    .shadow_lost
                    .max(words[word::LOST])
                    .max(words[word::OVER_BUDGET]);
                report.shadow_coarse = report.shadow_coarse.max(words[word::COARSE_KEPT]);
                if left_out > report.shadow_left_out {
                    (report.shadow_left_out, report.shadow_texels) =
                        (left_out, texels.ceil() as u32);
                }
            });
            if left_out > 0 {
                let what = if *face < PAGE_CUTS {
                    "face"
                } else {
                    "sun page view"
                };
                log::debug!(
                    "mesh instance casters left out: {what} {}, under {texels:.2} texels, {} drawn, {left_out} left out, {} triangles",
                    face % PAGE_CUTS,
                    words[word::FACE_KEPT],
                    u64::from(words[word::TRIANGLES]) * 64,
                );
            }
        }
    }

    /// Has everything that keeps the sets' casters drawn again: the static faces and the pages.
    fn invalidate(&self) {
        self.control.invalidate_static();
        self.link.redraw_casters();
    }

    /// Every face is drawn anew: what the frames before counted is over.
    fn redraw(&mut self) {
        self.invalidate();
        self.counters.forget();
        self.forget_cuts = true;
        self.link.edit_report(|report| {
            (
                report.shadow_lost,
                report.shadow_left_out,
                report.shadow_texels,
                report.shadow_triangles,
                report.shadow_coarse,
            ) = (0, 0, 0, 0, 0);
        });
    }

    /// Follows the counters of an earlier frame. Faces that came out short of room are drawn again.
    fn follow(&mut self, device: &wgpu::Device) {
        let (mut instances, mut entries) = (self.buffers.instances, self.buffers.entries);
        if let Some((words, faces)) = self.counters.take() {
            let most = |at: usize| {
                words
                    .chunks_exact(word::COUNT)
                    .map(|batch| batch[at])
                    .max()
                    .unwrap_or(0)
            };
            let limit = stages::rows_bound(device, 16).min(MAX_ENTRIES);
            instances = grown(instances, most(word::KEPT), limit);
            entries = grown(entries, most(word::ENTRIES_ASKED), limit);
            if instances != self.buffers.instances || entries != self.buffers.entries {
                self.redraw();
            } else {
                self.report(&words, &faces);
            }
        }
        if !self.buffers.holds(instances, entries, &self.table) {
            self.buffers = Buffers::new(device, instances, entries, &self.table);
        }
    }
}

/// The texels the first class of widths that is drawn starts at.
fn cut_texels(class_at: u32) -> f32 {
    (class_at as f32 / 8.0 - 4.0).exp2()
}

impl RenderPass for MeshSetShadowPass {
    fn name(&self) -> &'static str {
        "MeshSetShadow"
    }

    fn is_member(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.table = self.link.table();
        // The last set left, or a change: the cached faces still hold what was.
        let revision = self.table.casts.then_some(self.table.shadow_revision);
        let limits = self.link.limits();
        let shown = |limits: MeshSetLimits| {
            (
                limits.shadow_triangles,
                limits.share_shadows,
                limits.coarse_shadows,
            )
        };
        let changed = (self.revision, shown(self.limits)) != (revision, shown(limits));
        (self.revision, self.limits) = (revision, limits);
        if changed {
            self.redraw();
        }
        self.table.casts && self.table.cells > 0
    }

    fn on_leave(&mut self, device: &wgpu::Device) {
        self.groups = GpuCache::new();
        self.buffers = Buffers::new(device, 1 << 14, 1 << 15, &MeshSetTable::default());
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        _ctx: &DescriptorContext<'a>,
        _storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        None
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.groups.end_frame();
        self.follow(ctx.device);
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if self.materials.update(ctx, &self.io.materials) {
            self.control.notify_textures_changed();
        }
        let Some(materials) = self.materials.group.as_ref() else {
            return Ok(());
        };
        let atlas = ctx.value(self.io.target);
        let views = ctx.value(self.io.views);
        let Some(residency) = views.residency.as_deref() else {
            return Ok(());
        };
        let spread = atlas
            .spread
            .as_ref()
            .filter(|spread| spread.next == 0)
            .map(|spread| Job {
                face: spread.face,
                cut: spread.face,
                gate: 0,
                tile: [spread.tile.x, spread.tile.y, spread.tile.size],
            });
        let mut jobs: Vec<Job> = Vec::new();
        if atlas.static_work {
            for service in atlas.selected.iter() {
                let light = &residency.residents[service.face / 6];
                // A sun face is asked for whenever the static layer is open: the GPU marks a moved
                // cascade this frame, `pending_bits` shows it only later. The gate skips a clean one.
                let due = service.static_dirty
                    || light.light_type == 0
                    || atlas.pending_bits[service.face] & STATIC_BIT != 0;
                if due && service.mode == ShadowFaceMode::InPlace && light.flags & SKIPS_STATIC == 0
                {
                    let tile = light.tiles[service.face % 6];
                    let gate = if service.static_dirty { 0 } else { STATIC_BIT };
                    jobs.push(Job {
                        face: service.face,
                        cut: service.face,
                        gate,
                        tile: [tile.x, tile.y, tile.size],
                    });
                }
            }
        }
        if jobs.len() > MAX_FACES {
            // Drawn without the sets this time: all of them once more.
            jobs.truncate(MAX_FACES);
            self.control.invalidate_static();
        }
        // The spread layer has its own matrices and target.
        let min_texels = views.budget.min_caster_texels;
        let mut batches: Vec<Batch<'_>> = Vec::new();
        if let (Some(job), Some(matrices), Some(view)) = (
            &spread,
            atlas.spread_matrices.as_ref(),
            atlas.spread_back_view.as_ref(),
        ) {
            batches.push(Batch {
                jobs: std::slice::from_ref(job),
                matrices,
                view,
                min_texels,
            });
        }
        let desired = views
            .desired_matrices
            .as_ref()
            .unwrap_or(&views.shadow_matrices);
        batches.extend(jobs.chunks(FACES).map(|jobs| Batch {
            jobs,
            matrices: desired,
            view: &atlas.static_face_view,
            min_texels,
        }));
        let pages = ctx.try_value(self.io.sun_pages);
        let page_jobs = pages.as_deref().map(page_jobs).unwrap_or_default();
        if let Some(pages) = pages.as_deref() {
            batches.extend(page_jobs.chunks(FACES).map(|jobs| Batch {
                jobs,
                matrices: &pages.matrices,
                view: &pages.depth,
                // The setting is the cascades': like a mesh, a set casts every caster into a page.
                min_texels: 0.0,
            }));
        }
        if batches.is_empty() {
            return Ok(());
        }
        let p = self.io;
        let held = [
            p.cells, p.sets, p.records, p.draws, p.sections, p.proxies, p.vertices, p.indices,
        ]
        .map(|port| ctx.rows(port).map(|handle| handle.buffer));
        let [Some(cells), Some(sets), Some(records), Some(draws), Some(sections), Some(proxies), Some(vertices), Some(indices)] =
            held
        else {
            return Ok(());
        };
        let table = &self.table;
        let b = &self.buffers;
        let [x, y, z, _] = ctx.camera_data.position_near;
        let (origin_hi, [low_x, low_y, low_z, _]) = helio_scene_join::origin_pair(ctx.world_origin);
        let mut params = vec![0u8; batches.len() * STRIDE as usize];
        for (batch, bytes) in batches.iter().zip(params.chunks_exact_mut(STRIDE as usize)) {
            let mut faces = Faces {
                origin_hi,
                origin_lo: [low_x, low_y, low_z],
                cells: table.cells,
                eye: [x, y, z],
                faces: batch.jobs.len() as u32,
                groups: table.groups,
                draws: table.draws,
                instances: b.instances,
                entries: b.entries,
                min_texels: batch.min_texels,
                min_texels_local: LOCAL_MIN_TEXELS,
                share: u32::from(self.limits.share_shadows),
                coarse: u32::from(self.limits.coarse_shadows),
                ..Default::default()
            };
            for (job, face) in batch.jobs.iter().zip(&mut faces.each) {
                // A view of the sun's pages is a shadow map of the sun and gets a whole budget:
                // its tile is small, but a coarse level's window holds as many casters as a
                // cascade, and what one leaves out has no shadow in the pages kept from it.
                let share = if job.cut >= PAGE_CUTS {
                    1.0
                } else {
                    (job.tile[2] as f32 / FULL_TILE).powi(2).clamp(0.25, 1.0)
                };
                let triangles = (self.limits.shadow_triangles as f32 * share) as u32;
                *face = FaceJob {
                    face: job.face as u32,
                    gate: job.gate,
                    triangles,
                    cut: job.cut as u32,
                };
            }
            bytes[..std::mem::size_of::<Faces>()].copy_from_slice(bytemuck::bytes_of(&faces));
        }
        ctx.write_buffer(&self.uniforms, 0, &params);

        let params = || {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &self.uniforms,
                offset: 0,
                size: std::num::NonZeroU64::new(std::mem::size_of::<Faces>() as u64),
            })
        };
        let bind = |layout, buffers: &[&wgpu::Buffer]| {
            let mut resources = vec![params()];
            resources.extend(buffers.iter().map(|buffer| buffer.as_entire_binding()));
            self.groups.bind_group(
                ctx.device,
                &wgpu::BindGroupDescriptor {
                    label: Some("Mesh Set Casters BG"),
                    layout,
                    entries: &numbered(resources),
                },
            )
        };
        let groups_over = |matrices: &wgpu::Buffer| {
            let list = bind(
                &self.list_bgl,
                &[
                    matrices,
                    &self.dirty.face_dirty,
                    &cells,
                    &sets,
                    &records,
                    &draws,
                    &b.work,
                    &b.kept_cells,
                    &b.kept,
                    &b.lists,
                    &b.out_draws,
                    &b.out_entries,
                    &self.cuts,
                ],
            );
            let draw = bind(
                &self.draw_bgl,
                &[
                    matrices,
                    &sets,
                    &records,
                    &b.out_entries,
                    &sections,
                    &proxies,
                ],
            );
            (list, draw)
        };
        let slots = self.slots.buffer(ctx.device, b.entries).clone();
        let mut of = vec![usize::MAX; batches.len() * FACES];
        for (batch, of) in batches.iter().zip(of.chunks_exact_mut(FACES)) {
            batch
                .jobs
                .iter()
                .zip(of)
                .for_each(|(job, of)| *of = job.cut);
        }

        let counted = (batches.len() * word::COUNT * 4) as u64;
        let mut cmds = ctx.graphics_cmds();
        if std::mem::take(&mut self.forget_cuts) {
            cmds.clear_buffer(&self.cuts, 0, None);
        }
        for (at, batch) in batches.iter().enumerate() {
            let offset = [at as u32 * STRIDE as u32];
            let (list, draw) = groups_over(batch.matrices);
            if batch.jobs.iter().any(|job| job.cut >= PAGE_CUTS) {
                cmds.clear_buffer(&self.cuts, PAGE_CUTS as u64 * 4, None);
            }
            cmds.clear_buffer(&b.work, 0, None);
            cmds.clear_buffer(&b.lists, 0, None);
            cmds.clear_buffer(&b.out_draws, 0, None);
            let bound: [(&wgpu::BindGroup, &[u32]); 1] = [(&list, &offset)];
            let args = |cmds: &mut helio_core::CommandRecorder<'_>| {
                dispatch(
                    cmds,
                    "Mesh Set Casters Args",
                    &self.args,
                    &bound,
                    Groups::Direct(1, 1),
                );
                cmds.copy_buffer_to_buffer(&b.work, 0, &b.dispatch, 0, 32);
            };
            let faces = batch.jobs.len() as u32;
            let over_cells = || Groups::Indirect(&b.dispatch, word::CELLS * 4);
            dispatch(
                &mut cmds,
                "Mesh Set Casters Cells",
                &self.cells,
                &bound,
                Groups::Direct(table.cells.div_ceil(64).min(65_535), faces),
            );
            args(&mut cmds);
            dispatch(
                &mut cmds,
                "Mesh Set Casters Measure",
                &self.measure,
                &bound,
                over_cells(),
            );
            dispatch(
                &mut cmds,
                "Mesh Set Casters Cut",
                &self.cut,
                &bound,
                Groups::Direct(faces, 1),
            );
            dispatch(
                &mut cmds,
                "Mesh Set Casters",
                &self.instances,
                &bound,
                over_cells(),
            );
            args(&mut cmds);
            dispatch(
                &mut cmds,
                "Mesh Set Casters Ranges",
                &self.ranges,
                &bound,
                Groups::Direct(1, 1),
            );
            dispatch(
                &mut cmds,
                "Mesh Set Casters Entries",
                &self.entries,
                &bound,
                Groups::Indirect(&b.dispatch, word::ENTRIES * 4),
            );
            let bytes = (word::COUNT * 4) as u64;
            cmds.copy_buffer_to_buffer(&b.work, 0, &self.totals, at as u64 * bytes, bytes);

            let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Mesh Set Shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: batch.view,
                    // Their owner cleared the tiles, the mesh drawer drew into them.
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.draw);
            pass.set_bind_group(0, &draw, &offset);
            pass.set_bind_group(1, materials, &[]);
            pass.set_vertex_buffer(0, vertices.slice(..));
            pass.set_vertex_buffer(1, slots.slice(..));
            for (at, job) in batch.jobs.iter().enumerate() {
                let [x, y, size] = job.tile.map(|v| v as f32);
                pass.set_viewport(x, y, size, size, 0.0, 1.0);
                // The face's draws of the meshes, then those of their boxes.
                let first = (table.draws + table.groups) * at as u32;
                for (indices, first, count) in [
                    (&indices, first, table.draws),
                    (&self.box_indices, first + table.draws, table.groups),
                ] {
                    pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
                    helio_mesh_api::multi_draw_indexed_indirect(
                        &mut pass,
                        &b.out_draws,
                        first,
                        count,
                        None,
                    );
                }
            }
        }
        if !self
            .counters
            .copy(ctx.device, &mut cmds, &self.totals, counted, of)
        {
            // What these faces left out would go unseen.
            self.invalidate();
        }
        Ok(())
    }
}
