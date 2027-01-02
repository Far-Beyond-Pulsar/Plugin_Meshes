//! The emissive meshes as lights: the meshes' answer to the frame's light
//! contract (`helio_frame_api::rays::light_samples`), the sampler
//! [`SAMPLER`].
//!
//! - **Records** ([`EmitterRecordsPass`]): one record an emitting section
//!   instance (`helio_mesh_api::RAY_EMITTERS`, published by the meshes'
//!   projections at stable slots, culled sections too), at its slot:
//!   `RECORD_INSTANCE`, the root of its shape's bottom-level tree taken to
//!   the frame by its transform. A re-layout of the TLAS moves nothing here;
//!   a section the projection culls from the rays keeps its light.
//! - **Bottom-level trees**: a shape (a section's triangles under one
//!   material) is baked once: `BAKE_POINTS` stratified points a triangle,
//!   shaded by the meshes' hit programs (`MeshHitSurfaces`, the material's
//!   emission at each, textures at each stratum's footprint), give each
//!   triangle a record of its area times its mean emitted luminance; the
//!   frame's tree builds the tree over them (`BottomBuild`: one builder for
//!   every tree of the frame). Baked again only when the shape changes
//!   (another material, new positions), a budget of triangles a frame.
//! - **Evaluation** (`EmitterBinder` via `//!use frame_light_evaluate`, plus
//!   [`EmitterResolvePass`]): for a query whose chosen
//!   record is an instance, the bottom tree's descent picks a triangle
//!   (`light_bottom_choose`), a point on it uniform by area, and the point's
//!   **exact** emission is resolved by the meshes' hit programs as a hit of
//!   the ray from the query to it: a textured emitter lights by its texels,
//!   never by its triangle's mean (the mean is the tree's importance only).
//!   A shape of constant emission (`RAY_INSTANCE_CONSTANT_EMISSION`: the
//!   table program with no emissive texture) reads its material row instead,
//!   and while every shape is one, no point is traced or evaluated.
//! - **Densities** ([`EmitterDensityPass`]): a ray whose nearest hit is an
//!   emitter (its row names its slot, `RayInstance::emitter`) gets the
//!   density the light technique gives its direction at the point it left:
//!   the tree's probability of the instance, the bottom tree's of the
//!   triangle, and the point's area density as a solid angle.
//!
//! **Tier**: the meshes' tracer answers occlusion rays only with hardware
//! ray queries; without them an emitter has no occluders to be shadowed by,
//! so the sampler answers no batch there and emission stays emission at
//! hits.
//!
//! What scales with what: records, one dispatch over the slots on a frame
//! the emitters changed (the projection's cadence) or a shape finished
//! baking; a bake, its shape's triangles times `BAKE_POINTS` hit-program
//! evaluations once; a choice, the top tree's descent plus the bottom
//! tree's (O(log triangles)); a sample's emission, one hit-program
//! evaluation; memory, a record, two nodes and a leaf word a triangle of each
//! shape (not of each instance).

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use helio_core::graph::ports::{Buffer, Contract, Io, Layout, Opt, Port, PortDecl, Value};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_feature_api::NodeBuild;
use helio_frame_api::rays::exact;
use helio_frame_api::rays::light_samples::{
    self, BottomBuffers, BottomBuild, LightBatch, LightBatchPorts, LightPdfBatch,
    LightPdfBatchPorts, LightRecord, LightRecords, LightSampler, LightTreeNode, RecordsFrame,
    SamplerId, BOTTOM_INFO_STRIDE, BOTTOM_NODE_ALIGN, BOTTOM_RECORD_ALIGN, CHANGES_HEADER_WORDS,
    LIGHT_TREE_INFO, LIGHT_TREE_LEAVES, LIGHT_TREE_NODES,
};
use helio_frame_api::rays::stream::{
    self, RayClass, SceneHit, SceneRay, SceneSurface, StreamHeader, SurfaceDetail, TracerId,
};
use helio_mesh_api::{RayEmitterShape, RayEmitters, RayInstance, RayTransform, RAY_EMITTERS};

use crate::surfaces::{HitPrograms, MeshHitScene, MeshHitSurfaces, SharedHitPrograms};
use crate::{mesh_rays_supported, storage, StreamBindings};

/// The sampler's name (`light_samples::id_of`).
pub const SAMPLER: &str = "emissive meshes";
/// Stratified points a triangle the bake shades (a 4 x 4 grid of the
/// triangle's area). Matches `BAKE_POINTS` in `emitter_records.wgsl`.
pub const BAKE_POINTS: u32 = 16;
/// Triangles a frame's bake shades at most (a shape larger than this bakes
/// over several frames).
pub const BAKE_TRIANGLES: u32 = 16384;
/// The tracer id the private streams' hits carry (the hit programs shade
/// the rows that name it; `RESOLVE_TRACER` in the shaders).
const RESOLVE: TracerId = TracerId(1);
/// `BOTTOM_INFO_STRIDE` in words (`INFO_WORDS` in the shaders).
#[cfg(test)]
const INFO_WORDS: u64 = BOTTOM_INFO_STRIDE / 4;

/// The sampler's private graph resources (its records pass publishes them,
/// its evaluation and density passes read them).
const fn column(name: &'static str) -> Contract<Buffer> {
    Contract::buffer(
        name,
        Layout {
            id: name,
            stride: 4,
        },
    )
}

const TREES: Contract<Buffer> = column("mesh_emitter_trees");
const BOTTOM_NODES: Contract<Buffer> = column("mesh_emitter_bottom_nodes");
const BOTTOM_LEAVES: Contract<Buffer> = column("mesh_emitter_bottom_leaves");
const BOTTOM_INFOS: Contract<Buffer> = column("mesh_emitter_bottom_infos");
const TRI_RECORDS: Contract<Buffer> = column("mesh_emitter_triangles");
const RESOLVE_ROWS: Contract<Buffer> = column("mesh_emitter_resolve_rows");
const RESOLVE_TRANSFORMS: Contract<Buffer> = column("mesh_emitter_resolve_transforms");

const EMITTER_MATH_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_emitter_math", "../shaders/emitter_math.wgsl");

/// The snippets the sampler's records shader is built with.
const SNIPPETS: [helio_core::shader::ShaderSnippet; 10] = [
    stream::SNIPPET,
    stream::SURFACE_SNIPPET,
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
    helio_frame_api::sampling::HASH_SNIPPET,
    light_samples::SNIPPET,
    light_samples::RECORDS_SNIPPET,
    light_samples::BOTTOM_SNIPPET,
    helio_mesh_api::RAY_ROWS_SNIPPET,
    helio_mesh_api::MESH_VERTEX_DECODE_SNIPPET,
    helio_mesh_api::RAY_SURFACE_SNIPPET,
];
const EVAL_SNIPPETS: [helio_core::shader::ShaderSnippet; 3] = [
    helio_mesh_api::RAY_ROWS_SNIPPET,
    helio_mesh_api::MESH_VERTEX_DECODE_SNIPPET,
    EMITTER_MATH_SNIPPET,
];
const RESOLVE_SNIPPETS: [helio_core::shader::ShaderSnippet; 11] = [
    stream::SNIPPET,
    stream::SURFACE_SNIPPET,
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
    helio_frame_api::sampling::HASH_SNIPPET,
    light_samples::SNIPPET,
    light_samples::RECORDS_SNIPPET,
    light_samples::BOTTOM_SNIPPET,
    helio_mesh_api::RAY_ROWS_SNIPPET,
    helio_mesh_api::MESH_VERTEX_DECODE_SNIPPET,
    EMITTER_MATH_SNIPPET,
    helio_mats::MATERIAL_ROW_SNIPPET,
];
const DENSITY_SNIPPETS: [helio_core::shader::ShaderSnippet; 9] = [
    stream::SNIPPET,
    helio_frame_api::sampling::HASH_SNIPPET,
    light_samples::SNIPPET,
    light_samples::RECORDS_SNIPPET,
    light_samples::TREE_SNIPPET,
    light_samples::BOTTOM_SNIPPET,
    helio_mesh_api::RAY_ROWS_SNIPPET,
    helio_mesh_api::MESH_VERTEX_DECODE_SNIPPET,
    EMITTER_MATH_SNIPPET,
];
const RECORDS_SHADER: &str = include_str!("../shaders/emitter_records.wgsl");
const EVAL_SNIPPET_SOURCE: &str = include_str!("../shaders/emitter_eval_snippet.wgsl");
const RESOLVE_SHADER: &str = include_str!("../shaders/emitter_resolve.wgsl");
const DENSITY_SHADER: &str = include_str!("../shaders/emitter_density.wgsl");

const EVAL_BINDINGS: [light_samples::SamplerBinding; 9] = {
    const fn ro_storage(name: &'static str, wgsl: &'static str) -> light_samples::SamplerBinding {
        light_samples::SamplerBinding {
            name,
            wgsl,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        }
    }
    [
        ro_storage("emitters", "var<storage, read> emitters: array<RayEmitter>"),
        ro_storage(
            "shapes",
            "var<storage, read> shapes: array<RayEmitterShape>",
        ),
        ro_storage("trees", "var<storage, read> trees: array<EmitterTree>"),
        ro_storage(
            "bottom_infos",
            "var<storage, read> bottom_infos: array<u32>",
        ),
        ro_storage(
            "light_bottom_nodes",
            "var<storage, read> light_bottom_nodes: array<LightTreeNode>",
        ),
        ro_storage(
            "light_bottom_leaves",
            "var<storage, read> light_bottom_leaves: array<u32>",
        ),
        ro_storage("vertices", "var<storage, read> vertices: array<u32>"),
        ro_storage("indices", "var<storage, read> indices: array<u32>"),
        ro_storage(
            "tri_records",
            "var<storage, read> tri_records: array<LightRecord>",
        ),
    ]
};

/// What every evaluation and density reads: the emitters' rows, the bottom
/// trees the records pass publishes, and the mesh pools.
#[derive(Clone, Copy)]
struct CommonPorts {
    payload: Opt<Value<RayEmitters>>,
    trees: Opt<Buffer>,
    infos: Opt<Buffer>,
    nodes: Opt<Buffer>,
    leaves: Opt<Buffer>,
    tri_records: Opt<Buffer>,
    vertices: Port<Buffer>,
    indices: Port<Buffer>,
}

impl CommonPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            payload: io.payload(RAY_EMITTERS),
            trees: io.maybe(TREES.name, TREES),
            infos: io.maybe(BOTTOM_INFOS.name, BOTTOM_INFOS),
            nodes: io.maybe(BOTTOM_NODES.name, BOTTOM_NODES),
            leaves: io.maybe(BOTTOM_LEAVES.name, BOTTOM_LEAVES),
            tri_records: io.maybe(TRI_RECORDS.name, TRI_RECORDS),
            vertices: io.scene(helio_mesh_api::MESH_VERTICES),
            indices: io.scene(helio_mesh_api::MESH_INDICES),
        }
    }

    /// The resources themselves (`None`: not this frame).
    fn get(&self, ctx: &PassContext) -> Option<Common> {
        Some(Common {
            payload: ctx.try_value(self.payload)?,
            trees: ctx.try_buffer(self.trees)?,
            infos: ctx.try_buffer(self.infos)?,
            nodes: ctx.try_buffer(self.nodes)?,
            leaves: ctx.try_buffer(self.leaves)?,
            tri_records: ctx.try_buffer(self.tri_records)?,
            vertices: ctx.rows(self.vertices)?.buffer,
            indices: ctx.rows(self.indices)?.buffer,
        })
    }
}

struct EmitterBinder {
    ports: Option<CommonPorts>,
    /// This frame's buffers, in binding order.
    held: Vec<wgpu::Buffer>,
    stand_in: wgpu::Buffer,
}

impl light_samples::SamplerBinder for EmitterBinder {
    fn declare(&mut self, io: &mut Io) {
        self.ports = Some(CommonPorts::declare(io));
    }

    fn bind<'a>(
        &'a mut self,
        ctx: &'a PassContext<'_>,
        first_binding: u32,
    ) -> Vec<wgpu::BindGroupEntry<'a>> {
        self.held = match self.ports.and_then(|ports| ports.get(ctx)) {
            Some(common) => vec![
                common.payload.instances.clone(),
                common.payload.shapes_buffer.clone(),
                common.trees,
                common.infos,
                common.nodes,
                common.leaves,
                common.vertices,
                common.indices,
                common.tri_records,
            ],
            None => Vec::new(),
        };
        (0..EVAL_BINDINGS.len())
            .map(|offset| wgpu::BindGroupEntry {
                binding: first_binding + offset as u32,
                resource: helio_mesh_api::bindable(
                    ctx.device,
                    self.held.get(offset).unwrap_or(&self.stand_in),
                ),
            })
            .collect()
    }
}

/// Measurement only, a renderer feature setting: samples shaded by their
/// triangle's mean emitted luminance (grey) instead of the material's
/// emission at the point: the biased shortcut the tests show against the
/// exact one.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MeanEmission;

/// The emissive meshes' [`LightSampler`] (what [`crate::MeshRays`]
/// registers).
pub fn sampler() -> LightSampler {
    LightSampler {
        name: SAMPLER,
        supported: Arc::new(|env| mesh_rays_supported(env.device)),
        records: Arc::new(
            |build: &mut NodeBuild<'_, '_>, records: &LightRecords, id: SamplerId| {
                let programs = hit_programs(build);
                let (device, queue) = (build.env.device.clone(), build.env.queue.clone());
                build.graph.add_pass(Box::new(EmitterRecordsPass::new(
                    &device,
                    &queue,
                    records.clone(),
                    id,
                    programs,
                )));
                Ok(())
            },
        ),
        evaluation: light_samples::SamplerEvaluation {
            prefix: "emitters",
            parts: true,
            source: EVAL_SNIPPET_SOURCE,
            snippets: &EVAL_SNIPPETS,
            bindings: &EVAL_BINDINGS,
            make_binder: Arc::new(|env, _| {
                Box::new(EmitterBinder {
                    ports: None,
                    held: Vec::new(),
                    stand_in: buffer(
                        env.device,
                        "Mesh emitter evaluation stand-in",
                        256,
                        wgpu::BufferUsages::STORAGE,
                    ),
                })
            }),
        },
        resolve: Some(Arc::new(
            |build: &mut NodeBuild<'_, '_>, batch: &LightBatch, id: SamplerId| {
                if build.env.setting::<MeanEmission>().is_some() {
                    return Ok(());
                }
                let programs = hit_programs(build);
                let pipelines = resolve_pipelines(build);
                let device = build.env.device.clone();
                let mut pass = EmitterResolvePass::new(&device, pipelines, programs, *batch, id);
                // Bins every ready program, so no light sample takes a
                // stand-in (`rays::exact`; a program not ready holds the
                // consumer through its streams, which share these programs).
                if exact::required(build.env, batch.header) {
                    pass.surfaces = pass.surfaces.exact();
                }
                build.graph.add_pass(Box::new(pass));
                Ok(())
            },
        )),
        pdf: Some(Arc::new(
            |build: &mut NodeBuild<'_, '_>, batch: &LightPdfBatch, id: SamplerId| {
                if batch.stream.class != RayClass::Nearest {
                    return Ok(false);
                }
                let Some(tracer) = stream::id_of(build.env, crate::TRACER) else {
                    return Ok(false);
                };
                let pipelines = density_pipelines(build);
                let device = build.env.device.clone();
                build.graph.add_pass(Box::new(EmitterDensityPass::new(
                    &device, pipelines, *batch, id, tracer,
                )));
                Ok(true)
            },
        )),
        met_by_surface_rays: true,
        content: Arc::new(has_emitters),
    }
}

/// The graph's hit programs (one set, shared with the tracer's surfaces).
fn hit_programs(build: &mut NodeBuild<'_, '_>) -> Arc<HitPrograms> {
    let templates = build
        .env
        .setting::<helio_mats::MaterialTemplates>()
        .map(|templates| templates.opaque.clone());
    let (device, queue) = (build.env.device.clone(), build.env.queue.clone());
    build
        .env
        .shared(|| SharedHitPrograms(None))
        .0
        .get_or_insert_with(|| Arc::new(HitPrograms::new(&device, &queue, templates)))
        .clone()
}

/// Whether the frame has an emitter (the sampler's passes' membership).
fn has_emitters(scene: &mut helio_core::graph::SceneContent<'_>) -> bool {
    scene
        .scene_buffers()
        .and_then(|buffers| buffers.payload(&RAY_EMITTERS))
        .is_some_and(|emitters| emitters.live > 0)
}

// ── Layouts ─────────────────────────────────────────────────────────────────

fn uniform(binding: u32, size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(size),
        },
        count: None,
    }
}

/// A kernel's bindings: its entry point, 0 its uniform, `reads` and
/// `writes` its storage bindings. Its layout is made from these, and its
/// shader test checks them against what the entry point uses.
struct Bindings {
    entry: &'static str,
    reads: &'static [u32],
    writes: &'static [u32],
}

/// The pools of shapes' triangles the bake reads (`bake_rows`, `bake_power`).
const ROWS: Bindings = Bindings {
    entry: "emitter_rows",
    reads: &[1, 2],
    writes: &[9, 10],
};
const BAKE_ROWS: Bindings = Bindings {
    entry: "bake_rows",
    reads: &[17, 11, 12, 13, 14, 15, 16],
    writes: &[18, 19],
};
const BAKE_POWER: Bindings = Bindings {
    entry: "bake_power",
    reads: &[3, 17, 20, 11, 12, 13, 14, 15, 16],
    writes: &[21],
};
const RECORDS: Bindings = Bindings {
    entry: "emitter_records",
    reads: &[1, 3, 4, 5],
    writes: &[7, 8],
};
const RESOLVE_PREP: Bindings = Bindings {
    entry: "emitter_resolve_prep",
    reads: &[1, 2, 3, 4, 7, 8, 9, 10],
    writes: &[11, 12, 13],
};
const RESOLVE_APPLY: Bindings = Bindings {
    entry: "emitter_resolve_apply",
    reads: &[1, 2, 3, 4, 7, 8, 9, 10, 14, 15, 16],
    writes: &[11, 13],
};
const DENSITY: Bindings = Bindings {
    entry: "emitter_density",
    reads: &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16],
    writes: &[14],
};

/// A kernel's layout and pipeline ([`Bindings`]; its uniform of `params`
/// bytes).
struct Kernel {
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    bindings: Vec<u32>,
}

impl Kernel {
    fn new(
        device: &wgpu::Device,
        module: &wgpu::ShaderModule,
        kernel: &Bindings,
        params: u64,
    ) -> Self {
        let Bindings {
            entry,
            reads,
            writes,
        } = *kernel;
        let mut entries = vec![uniform(0, params)];
        entries.extend(reads.iter().map(|b| storage(*b, true)));
        entries.extend(writes.iter().map(|b| storage(*b, false)));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(entry),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(entry),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let mut bindings = vec![0];
        bindings.extend_from_slice(reads);
        bindings.extend_from_slice(writes);
        Self {
            layout,
            pipeline,
            bindings,
        }
    }

    /// The kernel's bind group: `params` at 0, `buffer(b)` at each of its
    /// storage bindings.
    fn group<'a>(
        &self,
        cache: &helio_core::gpu_cache::GpuCache,
        device: &wgpu::Device,
        params: &wgpu::Buffer,
        buffer: impl Fn(u32) -> &'a wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let entries: Vec<wgpu::BindGroupEntry<'_>> = self
            .bindings
            .iter()
            .map(|b| wgpu::BindGroupEntry {
                binding: *b,
                resource: if *b == 0 {
                    params.as_entire_binding()
                } else {
                    helio_mesh_api::bindable(device, buffer(*b))
                },
            })
            .collect();
        cache.bind_group(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("Mesh emitters"),
                layout: &self.layout,
                entries: &entries,
            },
        )
    }
}

/// A storage buffer of `size` bytes, and of a row at least of whatever a shader
/// reads from it (a tree node's 64 is the largest): an empty table is bound too.
fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(64),
        usage,
        mapped_at_creation: false,
    })
}

const STORAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_DST)
    .union(wgpu::BufferUsages::COPY_SRC);

// ── Records ─────────────────────────────────────────────────────────────────

/// `Params` (`emitter_records.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RecordsParams {
    slots: u32,
    sampler: u32,
    moved: u32,
    batch: u32,
    rows: u32,
    _pad: [u32; 3],
    delta: [f32; 4],
}

/// `EmitterTree` (both shaders): a shape's bottom tree in the sampler's
/// buffers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct EmitterTree {
    node_base: u32,
    record_base: u32,
    triangles: u32,
    built: u32,
}

/// First-fit ranges of a pool of slots, merged when freed.
#[derive(Default)]
struct Ranges {
    capacity: u32,
    free: Vec<(u32, u32)>,
}

impl Ranges {
    /// `len` slots starting on a multiple of `align`, if they fit.
    fn take(&mut self, len: u32, align: u32) -> Option<u32> {
        for i in 0..self.free.len() {
            let (start, size) = self.free[i];
            let at = start.div_ceil(align) * align;
            if at + len <= start + size {
                self.free.remove(i);
                if at > start {
                    self.free.push((start, at - start));
                }
                if at + len < start + size {
                    self.free.push((at + len, start + size - at - len));
                }
                self.free.sort_unstable();
                return Some(at);
            }
        }
        None
    }

    fn give(&mut self, start: u32, len: u32) {
        self.free.push((start, len));
        self.free.sort_unstable();
        let mut merged: Vec<(u32, u32)> = Vec::with_capacity(self.free.len());
        for (s, l) in self.free.drain(..) {
            match merged.last_mut() {
                Some((ms, ml)) if *ms + *ml == s => *ml += l,
                _ => merged.push((s, l)),
            }
        }
        self.free = merged;
    }

    /// The pool grown to `capacity` (the new slots free).
    fn grow(&mut self, capacity: u32) {
        if capacity > self.capacity {
            let old = self.capacity;
            self.capacity = capacity;
            self.give(old, capacity - old);
        }
    }
}

/// A shape as the sampler holds it: its serial, its ranges, how far its
/// bake got, whether its tree was asked for and is built.
#[derive(Clone, Copy, Default)]
struct Shape {
    serial: u32,
    triangles: u32,
    record_base: u32,
    node_base: u32,
    baked: u32,
    asked: bool,
    built: bool,
}

/// The records pass's persistent state (swapped whole across graph
/// rebuilds).
struct RecordsState {
    /// Slots the records buffers hold, and their generation.
    capacity: u32,
    generation: u64,
    records: wgpu::Buffer,
    changes: wgpu::Buffer,
    resolve_rows: wgpu::Buffer,
    resolve_transforms: wgpu::Buffer,
    /// The bottom trees: their records, nodes, leaves, infos and the
    /// trees' rows, by shape slot.
    bottom: BottomBuffers,
    trees: wgpu::Buffer,
    record_pool: Ranges,
    node_pool: Ranges,
    shapes: Vec<Shape>,
    tree_rows: Vec<EmitterTree>,
    /// The projection's shape list last synced, the shapes waiting for their
    /// bake, and those whose tree was asked for (built by next frame).
    seen: Option<Arc<Vec<RayEmitterShape>>>,
    to_bake: std::collections::VecDeque<(u32, u32)>,
    asked: Vec<(u32, u32)>,
    /// The bake's instance rows, one a shape slot, and the identity
    /// transform they name.
    bake_rows: wgpu::Buffer,
    identity: wgpu::Buffer,
    /// What the records were last written from, and the frame's origin.
    written: Option<u64>,
    origin: Option<glam::DVec3>,
}

impl RecordsState {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let identity = buffer(device, "Mesh emitter identity", 48, STORAGE);
        let rows = [
            [1.0f32, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        helio_core::upload::write_buffer(queue, &identity, 0, bytemuck::cast_slice(&rows));
        Self {
            capacity: 0,
            generation: 0,
            records: buffer(device, "Mesh emitter records", 0, STORAGE),
            changes: buffer(
                device,
                "Mesh emitter record changes",
                u64::from(CHANGES_HEADER_WORDS + 1) * 4,
                STORAGE,
            ),
            resolve_rows: buffer(device, "Mesh emitter rows", 0, STORAGE),
            resolve_transforms: buffer(device, "Mesh emitter transforms", 0, STORAGE),
            bottom: BottomBuffers {
                records: buffer(device, "Mesh emitter triangles", 0, STORAGE),
                nodes: buffer(device, "Mesh emitter bottom nodes", 0, STORAGE),
                leaves: buffer(device, "Mesh emitter bottom leaves", 0, STORAGE),
                infos: buffer(device, "Mesh emitter bottom infos", 0, STORAGE),
            },
            trees: buffer(device, "Mesh emitter trees", 0, STORAGE),
            record_pool: Ranges::default(),
            node_pool: Ranges::default(),
            shapes: Vec::new(),
            tree_rows: Vec::new(),
            seen: None,
            to_bake: std::collections::VecDeque::new(),
            asked: Vec::new(),
            bake_rows: buffer(device, "Mesh emitter bake rows", 0, STORAGE),
            identity,
            written: None,
            origin: None,
        }
    }
}

/// A bake's private stream and its batch table, for `rows` rows.
struct Bake {
    rows: u32,
    header: wgpu::Buffer,
    rays: wgpu::Buffer,
    hits: wgpu::Buffer,
    surfaces: wgpu::Buffer,
    batch: wgpu::Buffer,
}

impl Bake {
    fn new(device: &wgpu::Device, rows: u32) -> Self {
        let r = u64::from(rows.max(1));
        Self {
            rows,
            header: buffer(
                device,
                "Mesh emitter bake header",
                StreamHeader::BYTES,
                STORAGE | wgpu::BufferUsages::INDIRECT,
            ),
            rays: buffer(
                device,
                "Mesh emitter bake rays",
                r * SceneRay::BYTES,
                STORAGE,
            ),
            hits: buffer(
                device,
                "Mesh emitter bake hits",
                r * SceneHit::BYTES,
                STORAGE,
            ),
            surfaces: buffer(
                device,
                "Mesh emitter bake surfaces",
                r * SceneSurface::BYTES,
                STORAGE,
            ),
            batch: buffer(device, "Mesh emitter bake batch", 16 * 256, STORAGE),
        }
    }
}

/// What a frame of the records pass does (`prepare`'s decision).
#[derive(Default)]
struct RecordsPlan {
    /// The instances' rows and records are written.
    write: bool,
    /// Bake entries (shape slot, first triangle, triangles, first row) and
    /// their rows.
    bake: Vec<[u32; 4]>,
    rows: u32,
}

/// The emitters' records and bake (module docs), once a graph, before the
/// frame's light tree.
pub struct EmitterRecordsPass {
    published: LightRecords,
    sampler: SamplerId,
    rows: Kernel,
    bake_rows: Kernel,
    bake_power: Kernel,
    records: Kernel,
    params: wgpu::Buffer,
    /// Bindings for what the bake does not read (no proxies, no skin).
    unused: wgpu::Buffer,
    state: RecordsState,
    bake: Option<Bake>,
    surfaces: MeshHitSurfaces,
    plan: RecordsPlan,
    payload: Option<Arc<RayEmitters>>,
    cache: helio_core::gpu_cache::GpuCache,
    decls: Vec<PortDecl>,
    ports: RecordsPorts,
}

impl EmitterRecordsPass {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        published: LightRecords,
        sampler: SamplerId,
        programs: Arc<HitPrograms>,
    ) -> Self {
        let module = helio_core::shader::module_with(
            device,
            "Mesh emitter records",
            RECORDS_SHADER,
            &SNIPPETS,
        );
        let p = std::mem::size_of::<RecordsParams>() as u64;
        let mut io = Io::default();
        let ports = RecordsPorts::declare(&mut io, &published);
        Self {
            decls: io.into_ports(),
            ports,
            rows: Kernel::new(device, &module, &ROWS, p),
            bake_rows: Kernel::new(device, &module, &BAKE_ROWS, p),
            bake_power: Kernel::new(device, &module, &BAKE_POWER, p),
            records: Kernel::new(device, &module, &RECORDS, p),
            params: buffer(
                device,
                "Mesh emitter records params",
                p,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            unused: buffer(
                device,
                "Mesh emitter unused",
                64,
                wgpu::BufferUsages::STORAGE,
            ),
            state: RecordsState::new(device, queue),
            bake: None,
            surfaces: MeshHitSurfaces::new(device, programs, SurfaceDetail::Diffuse, RESOLVE),
            plan: RecordsPlan::default(),
            payload: None,
            cache: helio_core::gpu_cache::GpuCache::new(),
            published,
            sampler,
        }
    }

    /// Grows a buffer to `size` bytes, keeping what it holds.
    fn grow(
        device: &wgpu::Device,
        cmds: &mut Vec<(wgpu::Buffer, wgpu::Buffer, u64)>,
        held: &mut wgpu::Buffer,
        label: &str,
        size: u64,
    ) {
        if held.size() >= size {
            return;
        }
        let fresh = buffer(device, label, size.next_power_of_two(), STORAGE);
        cmds.push((held.clone(), fresh.clone(), held.size()));
        *held = fresh;
    }
}

impl RenderPass for EmitterRecordsPass {
    fn name(&self) -> &'static str {
        "MeshEmitterRecords"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn is_member(&mut self, scene: &mut helio_core::graph::SceneContent<'_>) -> bool {
        has_emitters(scene)
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        // No emitter: the tree takes none of its records.
        let mut frame = self.published.frame.lock().unwrap();
        frame.capacity = 0;
        frame.written = false;
    }

    fn inherit_persistent_state(&mut self, previous: &mut dyn RenderPass) -> bool {
        let Some(previous) = previous.as_any_mut().downcast_mut::<Self>() else {
            return false;
        };
        std::mem::swap(&mut self.state, &mut previous.state);
        self.bake = previous.bake.take();
        true
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.plan = RecordsPlan::default();
        self.payload = ctx.ports.try_value(self.ports.payload);
        let Some(payload) = self.payload.clone() else {
            *self.published.frame.lock().unwrap() = RecordsFrame {
                capacity: 0,
                written: false,
                generation: self.state.generation,
            };
            return Ok(());
        };
        let state = &mut self.state;
        let slots = payload.instance_slots;
        let mut regrown = false;
        if slots > state.capacity {
            let capacity = slots.next_power_of_two();
            let c = u64::from(capacity);
            state.records = buffer(
                ctx.device,
                "Mesh emitter records",
                c * LightRecord::BYTES,
                STORAGE,
            );
            state.changes = buffer(
                ctx.device,
                "Mesh emitter record changes",
                (c + u64::from(CHANGES_HEADER_WORDS)) * 4,
                STORAGE,
            );
            state.resolve_rows = buffer(
                ctx.device,
                "Mesh emitter rows",
                c * std::mem::size_of::<RayInstance>() as u64,
                STORAGE,
            );
            state.resolve_transforms = buffer(
                ctx.device,
                "Mesh emitter transforms",
                c * std::mem::size_of::<RayTransform>() as u64,
                STORAGE,
            );
            state.capacity = capacity;
            state.generation += 1;
            state.written = None;
            regrown = true;
        }
        // The shapes, when the projection's list changed: a slot holding
        // another shape (a new serial) is baked again. A tree asked for last
        // frame is built now. Nothing here runs over every shape on a frame
        // the list held still.
        let mut trees_dirty = false;
        let mut built_now = false;
        let shapes = &payload.shapes;
        for (slot, serial) in std::mem::take(&mut state.asked) {
            let shape = &mut state.shapes[slot as usize];
            if shape.serial == serial && shape.asked && !shape.built {
                shape.built = true;
                state.tree_rows[slot as usize].built = 1;
                trees_dirty = true;
                built_now = true;
            }
        }
        let fresh = !state
            .seen
            .as_ref()
            .is_some_and(|seen| Arc::ptr_eq(seen, shapes));
        if fresh {
            state.seen = Some(shapes.clone());
            if state.shapes.len() < shapes.len() {
                state.shapes.resize(shapes.len(), Shape::default());
                state.tree_rows.resize(shapes.len(), EmitterTree::default());
                trees_dirty = true;
            }
            for (slot, row) in shapes.iter().enumerate() {
                let held = state.shapes[slot];
                if held.serial == row.serial {
                    continue;
                }
                if held.serial != 0 && held.triangles > 0 {
                    state.record_pool.give(
                        held.record_base,
                        held.triangles.div_ceil(BOTTOM_RECORD_ALIGN) * BOTTOM_RECORD_ALIGN,
                    );
                    state.node_pool.give(
                        held.node_base,
                        (2 * held.triangles).div_ceil(BOTTOM_NODE_ALIGN) * BOTTOM_NODE_ALIGN,
                    );
                }
                state.shapes[slot] = Shape {
                    serial: row.serial,
                    triangles: row.triangles,
                    ..Default::default()
                };
                state.tree_rows[slot] = EmitterTree::default();
                trees_dirty = true;
                built_now |= held.built;
                if row.serial == 0 || row.triangles == 0 {
                    continue;
                }
                let records_len = row.triangles.div_ceil(BOTTOM_RECORD_ALIGN) * BOTTOM_RECORD_ALIGN;
                let nodes_len = (2 * row.triangles).div_ceil(BOTTOM_NODE_ALIGN) * BOTTOM_NODE_ALIGN;
                let record_base = loop {
                    if let Some(at) = state.record_pool.take(records_len, BOTTOM_RECORD_ALIGN) {
                        break at;
                    }
                    let grown = (state.record_pool.capacity + records_len).next_power_of_two();
                    state.record_pool.grow(grown);
                };
                let node_base = loop {
                    if let Some(at) = state.node_pool.take(nodes_len, BOTTOM_NODE_ALIGN) {
                        break at;
                    }
                    let grown = (state.node_pool.capacity + nodes_len).next_power_of_two();
                    state.node_pool.grow(grown);
                };
                state.shapes[slot].record_base = record_base;
                state.shapes[slot].node_base = node_base;
                state.tree_rows[slot] = EmitterTree {
                    node_base,
                    record_base,
                    triangles: row.triangles,
                    built: 0,
                };
                state.to_bake.push_back((slot as u32, row.serial));
            }
        }
        // The pools' buffers, grown keeping their contents.
        let mut copies = Vec::new();
        let device = ctx.device;
        let records = u64::from(state.record_pool.capacity);
        let nodes = u64::from(state.node_pool.capacity);
        let infos = shapes.len().max(1) as u64;
        Self::grow(
            device,
            &mut copies,
            &mut state.bottom.records,
            "Mesh emitter triangles",
            records * LightRecord::BYTES,
        );
        Self::grow(
            device,
            &mut copies,
            &mut state.bottom.leaves,
            "Mesh emitter bottom leaves",
            records * 4,
        );
        Self::grow(
            device,
            &mut copies,
            &mut state.bottom.nodes,
            "Mesh emitter bottom nodes",
            nodes * LightTreeNode::BYTES,
        );
        Self::grow(
            device,
            &mut copies,
            &mut state.bottom.infos,
            "Mesh emitter bottom infos",
            infos * BOTTOM_INFO_STRIDE,
        );
        Self::grow(
            device,
            &mut copies,
            &mut state.trees,
            "Mesh emitter trees",
            infos * std::mem::size_of::<EmitterTree>() as u64,
        );
        Self::grow(
            device,
            &mut copies,
            &mut state.bake_rows,
            "Mesh emitter bake rows",
            infos * std::mem::size_of::<RayInstance>() as u64,
        );
        if !copies.is_empty() {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Mesh emitter pools grown"),
            });
            for (from, to, size) in &copies {
                encoder.copy_buffer_to_buffer(from, 0, to, 0, *size);
            }
            ctx.queue.submit([encoder.finish()]);
            trees_dirty = true;
        }
        if trees_dirty {
            helio_core::upload::write_buffer(
                ctx.queue,
                &state.trees,
                0,
                bytemuck::cast_slice(&state.tree_rows),
            );
            // The bake's rows: each shape as a hit names it (object space:
            // the identity transform).
            let rows: Vec<RayInstance> = shapes
                .iter()
                .map(|s| RayInstance {
                    first_index: s.first_index,
                    base_vertex: s.base_vertex,
                    flags: s.flags,
                    material: s.material,
                    program: s.program,
                    ..Default::default()
                })
                .collect();
            if !rows.is_empty() {
                helio_core::upload::write_buffer(
                    ctx.queue,
                    &state.bake_rows,
                    0,
                    bytemuck::cast_slice(&rows),
                );
            }
        }
        // This frame's bake: the shapes waiting, first come first, a budget
        // of triangles (a shape larger than it bakes over frames).
        let mut budget = BAKE_TRIANGLES;
        let mut builds = Vec::new();
        while let Some(&(slot, serial)) = state.to_bake.front() {
            if budget == 0 || self.plan.bake.len() >= 256 {
                break;
            }
            let shape = &mut state.shapes[slot as usize];
            if shape.serial != serial || shape.baked >= shape.triangles {
                state.to_bake.pop_front();
                continue;
            }
            let count = (shape.triangles - shape.baked).min(budget);
            self.plan
                .bake
                .push([slot, shape.baked, count, self.plan.rows]);
            self.plan.rows += count * BAKE_POINTS;
            shape.baked += count;
            budget -= count;
            if shape.baked == shape.triangles {
                shape.asked = true;
                state.asked.push((slot, serial));
                state.to_bake.pop_front();
                builds.push(BottomBuild {
                    record_base: shape.record_base,
                    count: shape.triangles,
                    node_base: shape.node_base,
                    info: slot,
                });
            }
        }
        {
            let mut bottoms = self.published.bottoms.lock().unwrap();
            bottoms.buffers = Some(state.bottom.clone());
            bottoms.builds = builds;
        }
        if self.plan.rows > 0 {
            if self.bake.as_ref().is_none_or(|b| b.rows < self.plan.rows) {
                self.bake = Some(Bake::new(device, self.plan.rows.next_power_of_two()));
            }
            let bake = self.bake.as_ref().expect("made above");
            helio_core::upload::write_buffer(
                ctx.queue,
                &bake.header,
                0,
                bytemuck::bytes_of(&StreamHeader::of(self.plan.rows)),
            );
            helio_core::upload::write_buffer(
                ctx.queue,
                &bake.batch,
                0,
                bytemuck::cast_slice(&self.plan.bake),
            );
            self.surfaces.write_frame(ctx.frame_num, |buffer, bytes| {
                ctx.write_buffer(buffer, 0, bytes)
            });
            let programs = ctx.ports.try_value(self.ports.programs);
            self.surfaces.dispatch().set_programs(
                device,
                programs.as_deref(),
                |buffer, offset, bytes| ctx.write_buffer(buffer, offset, bytes),
            );
        }
        // The instances' records: on a change of the emitters, a tree built,
        // an origin move.
        let origin = ctx.world_origin;
        let moved = state.origin.is_some_and(|o| o != origin);
        let delta = state.origin.map_or(glam::DVec3::ZERO, |o| o - origin);
        state.origin = Some(origin);
        self.plan.write = regrown
            || built_now
            || moved
            || state.written != Some(payload.generation)
            || trees_dirty;
        if self.plan.write {
            state.written = Some(payload.generation);
        }
        let params = RecordsParams {
            slots,
            sampler: self.sampler.0,
            moved: u32::from(moved),
            batch: self.plan.bake.len() as u32,
            rows: self.plan.rows,
            _pad: [0; 3],
            delta: [delta.x as f32, delta.y as f32, delta.z as f32, 0.0],
        };
        helio_core::upload::write_buffer(ctx.queue, &self.params, 0, bytemuck::bytes_of(&params));
        *self.published.frame.lock().unwrap() = RecordsFrame {
            capacity: slots,
            written: self.plan.write,
            generation: state.generation,
        };
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.cache.end_frame();
        let Some(payload) = self.payload.clone() else {
            return Ok(());
        };
        let (Some(vertices), Some(indices)) =
            (ctx.rows(self.ports.vertices), ctx.rows(self.ports.indices))
        else {
            return Ok(());
        };
        let (vertices, indices) = (vertices.buffer, indices.buffer);
        let device = ctx.device.clone();
        let state = &self.state;
        let unused = &self.unused;
        let bake = self.bake.as_ref();
        let by = |b: u32| -> &wgpu::Buffer {
            match b {
                1 => &payload.instances,
                2 => &payload.shapes_buffer,
                3 => &state.trees,
                4 => &state.bottom.infos,
                5 => &state.bottom.nodes,
                6 => &state.bottom.leaves,
                7 => &state.records,
                8 => &state.changes,
                9 => &state.resolve_rows,
                10 => &state.resolve_transforms,
                11 => &state.bake_rows,
                12 => &vertices,
                13 => &indices,
                17 => bake.map_or(unused, |b| &b.batch),
                18 => bake.map_or(unused, |b| &b.rays),
                19 => bake.map_or(unused, |b| &b.hits),
                20 => bake.map_or(unused, |b| &b.surfaces),
                21 => &state.bottom.records,
                _ => unused,
            }
        };
        let slots = payload.instance_slots;
        let groups = |n: u32| n.div_ceil(64);
        let materials_rows = ctx.rows(self.ports.materials).map(|h| h.buffer);
        let table = ctx.try_value(self.ports.material_table);
        let views = table.as_ref().map(|table| table.view_refs());
        let textures = table
            .as_ref()
            .zip(views.as_ref())
            .map(|(table, views)| table.bindings(views));
        let mut cmds = ctx.graphics_cmds();
        if self.plan.write {
            let rows = self.rows.group(&self.cache, &device, &self.params, by);
            let records = self.records.group(&self.cache, &device, &self.params, by);
            cmds.clear_buffer(&state.changes, 0, Some(u64::from(CHANGES_HEADER_WORDS) * 4));
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Mesh emitter records"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, Some(&rows), &[]);
            pass.set_pipeline(&self.rows.pipeline);
            pass.dispatch_workgroups(groups(slots), 1, 1);
            pass.set_bind_group(0, Some(&records), &[]);
            pass.set_pipeline(&self.records.pipeline);
            pass.dispatch_workgroups(groups(slots), 1, 1);
        }
        if let (true, Some(bake)) = (self.plan.rows > 0, bake) {
            let rows = self.bake_rows.group(&self.cache, &device, &self.params, by);
            {
                let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Mesh emitter bake"),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, Some(&rows), &[]);
                pass.set_pipeline(&self.bake_rows.pipeline);
                pass.dispatch_workgroups(groups(self.plan.rows), 1, 1);
            }
            self.surfaces.record(
                &device,
                &mut cmds,
                StreamBindings {
                    header: &bake.header,
                    rays: &bake.rays,
                    hits: &bake.hits,
                    surfaces: Some(&bake.surfaces),
                    origins: None,
                },
                Some(MeshHitScene {
                    instances: &state.bake_rows,
                    transforms: &state.identity,
                    vertices: &vertices,
                    indices: &indices,
                    proxies: None,
                    skinned: None,
                }),
                materials_rows.as_ref().zip(textures),
            );
            let power = self
                .bake_power
                .group(&self.cache, &device, &self.params, by);
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Mesh emitter bake power"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, Some(&power), &[]);
            pass.set_pipeline(&self.bake_power.pipeline);
            pass.dispatch_workgroups(groups(self.plan.rows / BAKE_POINTS), 1, 1);
        }
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        let s = &self.state;
        let p = &self.ports;
        for (port, buffer) in [
            (p.records, &s.records),
            (p.changes, &s.changes),
            (p.trees, &s.trees),
            (p.nodes, &s.bottom.nodes),
            (p.leaves, &s.bottom.leaves),
            (p.infos, &s.bottom.infos),
            (p.tri_records, &s.bottom.records),
            (p.resolve_rows, &s.resolve_rows),
            (p.resolve_transforms, &s.resolve_transforms),
        ] {
            ports.publish_buffer(port, buffer);
        }
    }
}

/// The ports of [`EmitterRecordsPass`].
#[derive(Clone, Copy)]
struct RecordsPorts {
    payload: Opt<Value<RayEmitters>>,
    programs: Opt<Value<helio_mats::MaterialPrograms>>,
    vertices: Port<Buffer>,
    indices: Port<Buffer>,
    materials: Port<Buffer>,
    material_table: Opt<Value<helio_mats::MaterialTable>>,
    records: Port<Buffer>,
    changes: Port<Buffer>,
    trees: Port<Buffer>,
    nodes: Port<Buffer>,
    leaves: Port<Buffer>,
    infos: Port<Buffer>,
    tri_records: Port<Buffer>,
    resolve_rows: Port<Buffer>,
    resolve_transforms: Port<Buffer>,
}

impl RecordsPorts {
    fn declare(io: &mut Io, published: &LightRecords) -> Self {
        let records = published.records_contract();
        let changes = published.changes_contract();
        Self {
            payload: io.payload(RAY_EMITTERS),
            programs: io.payload(helio_mesh_api::RAY_PROGRAMS),
            vertices: io.scene(helio_mesh_api::MESH_VERTICES),
            indices: io.scene(helio_mesh_api::MESH_INDICES),
            materials: io.scene(helio_mats::MATERIALS),
            material_table: io.maybe("material_table", helio_mats::MATERIAL_TABLE),
            records: io.publish(records.name, records),
            changes: io.publish(changes.name, changes),
            trees: io.publish(TREES.name, TREES),
            nodes: io.publish(BOTTOM_NODES.name, BOTTOM_NODES),
            leaves: io.publish(BOTTOM_LEAVES.name, BOTTOM_LEAVES),
            infos: io.publish(BOTTOM_INFOS.name, BOTTOM_INFOS),
            tri_records: io.publish(TRI_RECORDS.name, TRI_RECORDS),
            resolve_rows: io.publish(RESOLVE_ROWS.name, RESOLVE_ROWS),
            resolve_transforms: io.publish(RESOLVE_TRANSFORMS.name, RESOLVE_TRANSFORMS),
        }
    }
}

// ── Resolve and densities ───────────────────────────────────────────────────

/// `Params` (`emitter_resolve.wgsl`, `emitter_density.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EvaluateParams {
    info: [u32; 4],
}

/// Exact textured emission resolve kernels (one set a graph).
pub struct ResolvePipelines {
    prep: Kernel,
    apply: Kernel,
    unused: wgpu::Buffer,
}

struct SharedResolve(Option<Arc<ResolvePipelines>>);

fn resolve_pipelines(build: &mut NodeBuild<'_, '_>) -> Arc<ResolvePipelines> {
    let device = build.env.device.clone();
    build
        .env
        .shared(|| SharedResolve(None))
        .0
        .get_or_insert_with(|| {
            let module = helio_core::shader::module_with(
                &device,
                "Mesh emitter resolve",
                RESOLVE_SHADER,
                &RESOLVE_SNIPPETS,
            );
            let p = std::mem::size_of::<EvaluateParams>() as u64;
            Arc::new(ResolvePipelines {
                prep: Kernel::new(&device, &module, &RESOLVE_PREP, p),
                apply: Kernel::new(&device, &module, &RESOLVE_APPLY, p),
                unused: buffer(
                    &device,
                    "Mesh emitter unused",
                    64,
                    wgpu::BufferUsages::STORAGE,
                ),
            })
        })
        .clone()
}

/// Density kernel (one set a graph).
pub struct DensityPipelines {
    density: Kernel,
    unused: wgpu::Buffer,
}

struct SharedDensity(Option<Arc<DensityPipelines>>);

fn density_pipelines(build: &mut NodeBuild<'_, '_>) -> Arc<DensityPipelines> {
    let device = build.env.device.clone();
    build
        .env
        .shared(|| SharedDensity(None))
        .0
        .get_or_insert_with(|| {
            let module = helio_core::shader::module_with(
                &device,
                "Mesh emitter density",
                DENSITY_SHADER,
                &DENSITY_SNIPPETS,
            );
            let p = std::mem::size_of::<EvaluateParams>() as u64;
            Arc::new(DensityPipelines {
                density: Kernel::new(&device, &module, &DENSITY, p),
                unused: buffer(
                    &device,
                    "Mesh emitter unused",
                    64,
                    wgpu::BufferUsages::STORAGE,
                ),
            })
        })
        .clone()
}

/// The resources every evaluation and density reads (`None`: not this
/// frame).
struct Common {
    payload: Arc<RayEmitters>,
    trees: wgpu::Buffer,
    infos: wgpu::Buffer,
    nodes: wgpu::Buffer,
    leaves: wgpu::Buffer,
    tri_records: wgpu::Buffer,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
}

impl Common {
    fn by(&self, b: u32) -> Option<&wgpu::Buffer> {
        Some(match b {
            1 => &self.payload.instances,
            2 => &self.payload.shapes_buffer,
            3 => &self.trees,
            4 => &self.infos,
            5 => &self.nodes,
            6 => &self.leaves,
            7 => &self.vertices,
            8 => &self.indices,
            _ => return None,
        })
    }
}

/// Resolves exact textured emission on rows of a [`LightBatch`] that sample
/// emitting meshes (`LightSampler::resolve`): replaces mean triangle
/// luminance from `emitters_draw` / `emitters_at` with the material emission
/// shaded by `MeshHitSurfaces`.
pub struct EmitterResolvePass {
    batch: LightBatch,
    pipelines: Arc<ResolvePipelines>,
    params: wgpu::Buffer,
    sampler: SamplerId,
    surfaces: MeshHitSurfaces,
    cache: helio_core::gpu_cache::GpuCache,
    decls: Vec<PortDecl>,
    ports: ResolvePorts,
}

/// The ports of [`EmitterResolvePass`].
#[derive(Clone, Copy)]
struct ResolvePorts {
    common: CommonPorts,
    batch: LightBatchPorts,
    rows: Opt<Buffer>,
    transforms: Opt<Buffer>,
    programs: Opt<Value<helio_mats::MaterialPrograms>>,
    materials: Port<Buffer>,
    material_table: Opt<Value<helio_mats::MaterialTable>>,
}

/// The points an [`EmitterResolvePass`] has evaluated, a row a query: tens of
/// MiB of each, taken from the frame's pool for as long as the pass records.
/// Every batch's pass takes the same ones, and a scene without an emitter none.
struct ResolveScratch {
    rays: wgpu::Buffer,
    hits: wgpu::Buffer,
    resolved: wgpu::Buffer,
}

impl ResolveScratch {
    const KEYS: [&'static str; 3] = [
        "mesh_emitter_points",
        "mesh_emitter_point_hits",
        "mesh_emitter_point_surfaces",
    ];

    fn acquire(ctx: &PassContext<'_>, capacity: u32) -> Self {
        let rows = u64::from(capacity.max(1));
        let of = |key: &'static str, label, bytes: u64| {
            let size = (rows * bytes).max(16);
            let usage = helio_core::graph::LEASE_USAGE;
            let desc = helio_core::graph::TransientBufferDesc { label, size, usage };
            ctx.transient_buffers.acquire(ctx.device, key, desc)
        };
        let [rays, hits, resolved] = Self::KEYS;
        Self {
            rays: of(rays, "Mesh emitter points", SceneRay::BYTES),
            hits: of(hits, "Mesh emitter point hits", SceneHit::BYTES),
            resolved: of(resolved, "Mesh emitter point surfaces", SceneSurface::BYTES),
        }
    }

    /// The pass has recorded: they are the next pass's.
    fn release(ctx: &PassContext<'_>) {
        for key in Self::KEYS {
            ctx.transient_buffers.release(key);
        }
    }
}

impl EmitterResolvePass {
    fn new(
        device: &wgpu::Device,
        pipelines: Arc<ResolvePipelines>,
        programs: Arc<HitPrograms>,
        batch: LightBatch,
        sampler: SamplerId,
    ) -> Self {
        let mut io = Io::default();
        let ports = ResolvePorts {
            common: CommonPorts::declare(&mut io),
            batch: batch.declare_answerer(&mut io),
            rows: io.maybe(RESOLVE_ROWS.name, RESOLVE_ROWS),
            transforms: io.maybe(RESOLVE_TRANSFORMS.name, RESOLVE_TRANSFORMS),
            programs: io.payload(helio_mesh_api::RAY_PROGRAMS),
            materials: io.scene(helio_mats::MATERIALS),
            material_table: io.maybe("material_table", helio_mats::MATERIAL_TABLE),
        };
        Self {
            params: buffer(
                device,
                "Mesh emitter resolve params",
                std::mem::size_of::<EvaluateParams>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            surfaces: MeshHitSurfaces::new(device, programs, SurfaceDetail::Diffuse, RESOLVE),
            cache: helio_core::gpu_cache::GpuCache::new(),
            decls: io.into_ports(),
            ports,
            batch,
            pipelines,
            sampler,
        }
    }
}

impl RenderPass for EmitterResolvePass {
    fn name(&self) -> &'static str {
        "MeshEmitterResolve"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn is_member(&mut self, scene: &mut helio_core::graph::SceneContent<'_>) -> bool {
        has_emitters(scene)
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let params = EvaluateParams {
            info: [self.sampler.0, 0, 0, 0],
        };
        helio_core::upload::write_buffer(ctx.queue, &self.params, 0, bytemuck::bytes_of(&params));
        self.surfaces.write_frame(ctx.frame_num, |buffer, bytes| {
            ctx.write_buffer(buffer, 0, bytes)
        });
        let programs = ctx.ports.try_value(self.ports.programs);
        self.surfaces.dispatch().set_programs(
            ctx.device,
            programs.as_deref(),
            |buffer, offset, bytes| ctx.write_buffer(buffer, offset, bytes),
        );
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.cache.end_frame();
        let Some(common) = self.ports.common.get(ctx) else {
            return Ok(());
        };
        let batch = self.ports.batch;
        let (Some(rows), Some(transforms)) = (
            ctx.try_buffer(self.ports.rows),
            ctx.try_buffer(self.ports.transforms),
        ) else {
            return Ok(());
        };
        if !(ctx.written(batch.header) && ctx.written(batch.queries)) {
            return Ok(());
        }
        let header = ctx.buffer(batch.header);
        let queries = ctx.buffer(batch.queries);
        let samples = ctx.buffer(batch.samples);
        let device = ctx.device.clone();
        let scratch = ResolveScratch::acquire(ctx, self.batch.capacity);
        let unused = &self.pipelines.unused;
        let materials_rows = ctx.rows(self.ports.materials).map(|h| h.buffer);
        // Every live shape of constant emission: the apply kernel alone
        // answers, with no point traced or evaluated.
        let constant = materials_rows.is_some()
            && common.payload.shapes.iter().all(|s| {
                s.serial == 0 || s.flags & helio_mesh_api::RAY_INSTANCE_CONSTANT_EMISSION != 0
            });
        let by = |b: u32| -> &wgpu::Buffer {
            common.by(b).unwrap_or(match b {
                9 => &header,
                10 => &queries,
                11 => &samples,
                12 => &scratch.rays,
                13 => &scratch.hits,
                14 => &scratch.resolved,
                15 => &common.tri_records,
                16 => materials_rows.as_ref().unwrap_or(unused),
                _ => unused,
            })
        };
        let prep = self
            .pipelines
            .prep
            .group(&self.cache, &device, &self.params, by);
        let apply = self
            .pipelines
            .apply
            .group(&self.cache, &device, &self.params, by);
        let table = ctx.try_value(self.ports.material_table);
        let views = table.as_ref().map(|table| table.view_refs());
        let textures = table
            .as_ref()
            .zip(views.as_ref())
            .map(|(table, views)| table.bindings(views));
        let mut cmds = ctx.graphics_cmds();
        if !constant {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Mesh emitter resolve prep"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, Some(&prep), &[]);
            pass.set_pipeline(&self.pipelines.prep.pipeline);
            pass.dispatch_workgroups_indirect(&header, 0);
        }
        if !constant {
            self.surfaces.record(
                &device,
                &mut cmds,
                StreamBindings {
                    header: &header,
                    rays: &scratch.rays,
                    hits: &scratch.hits,
                    surfaces: Some(&scratch.resolved),
                    origins: None,
                },
                Some(MeshHitScene {
                    instances: &rows,
                    transforms: &transforms,
                    vertices: &common.vertices,
                    indices: &common.indices,
                    proxies: None,
                    skinned: None,
                }),
                materials_rows.as_ref().zip(textures),
            );
        }
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Mesh emitter resolve apply"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&apply), &[]);
        pass.set_pipeline(&self.pipelines.apply.pipeline);
        pass.dispatch_workgroups_indirect(&header, 0);
        drop(pass);
        drop(cmds);
        ResolveScratch::release(ctx);
        Ok(())
    }
}

/// One density batch's answers for the hits on emitters (module docs).
pub struct EmitterDensityPass {
    pipelines: Arc<DensityPipelines>,
    params: wgpu::Buffer,
    sampler: SamplerId,
    tracer: TracerId,
    cache: helio_core::gpu_cache::GpuCache,
    decls: Vec<PortDecl>,
    ports: DensityPorts,
}

/// The ports of [`EmitterDensityPass`].
#[derive(Clone, Copy)]
struct DensityPorts {
    common: CommonPorts,
    batch: LightPdfBatchPorts,
    hits: Port<Buffer>,
    tree_nodes: Opt<Buffer>,
    tree_leaves: Opt<Buffer>,
    tree_info: Opt<Buffer>,
    instances: Opt<Buffer>,
}

impl EmitterDensityPass {
    fn new(
        device: &wgpu::Device,
        pipelines: Arc<DensityPipelines>,
        batch: LightPdfBatch,
        sampler: SamplerId,
        tracer: TracerId,
    ) -> Self {
        let mut io = Io::default();
        let hits = batch.stream.hits_contract();
        let ports = DensityPorts {
            common: CommonPorts::declare(&mut io),
            batch: batch.declare_answerer(&mut io),
            hits: io.read(hits.name, hits),
            tree_nodes: io.maybe(LIGHT_TREE_NODES.name, LIGHT_TREE_NODES),
            tree_leaves: io.maybe(LIGHT_TREE_LEAVES.name, LIGHT_TREE_LEAVES),
            tree_info: io.maybe(LIGHT_TREE_INFO.name, LIGHT_TREE_INFO),
            instances: io.host_maybe("ray_instances", helio_mesh_api::RAY_INSTANCES),
        };
        Self {
            params: buffer(
                device,
                "Mesh emitter density params",
                std::mem::size_of::<EvaluateParams>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            decls: io.into_ports(),
            ports,
            pipelines,
            sampler,
            tracer,
            cache: helio_core::gpu_cache::GpuCache::new(),
        }
    }
}

impl RenderPass for EmitterDensityPass {
    fn name(&self) -> &'static str {
        "MeshEmitterDensity"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn is_member(&mut self, scene: &mut helio_core::graph::SceneContent<'_>) -> bool {
        has_emitters(scene)
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let params = EvaluateParams {
            info: [self.sampler.0, self.tracer.0, 0, 0],
        };
        helio_core::upload::write_buffer(ctx.queue, &self.params, 0, bytemuck::bytes_of(&params));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.cache.end_frame();
        let ports = self.ports;
        let Some(common) = ports.common.get(ctx) else {
            return Ok(());
        };
        if !(ctx.written(ports.batch.header)
            && ctx.written(ports.batch.queries)
            && ctx.written(ports.hits))
        {
            return Ok(());
        }
        let (Some(nodes), Some(leaves), Some(info), Some(rows)) = (
            ctx.try_buffer(ports.tree_nodes),
            ctx.try_buffer(ports.tree_leaves),
            ctx.try_buffer(ports.tree_info),
            ctx.try_buffer(ports.instances),
        ) else {
            return Ok(());
        };
        let header = ctx.buffer(ports.batch.header);
        let queries = ctx.buffer(ports.batch.queries);
        let densities = ctx.buffer(ports.batch.densities);
        let hits = ctx.buffer(ports.hits);
        let device = ctx.device.clone();
        let unused = &self.pipelines.unused;
        let by = |b: u32| -> &wgpu::Buffer {
            common.by(b).unwrap_or(match b {
                9 => &nodes,
                10 => &leaves,
                11 => &info,
                12 => &header,
                13 => &queries,
                14 => &densities,
                15 => &hits,
                16 => &rows,
                _ => unused,
            })
        };
        let group = self
            .pipelines
            .density
            .group(&self.cache, &device, &self.params, by);
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Mesh emitter densities"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        pass.set_pipeline(&self.pipelines.density.pipeline);
        pass.dispatch_workgroups_indirect(&header, 0);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_frame_api::rays::light_samples::LightTreeInfo;

    /// The sampler's shaders validate as their passes compose them, their
    /// rows are the Rust's, the constants agree, and every kernel's layout
    /// holds exactly what its entry point uses (the uniform at 0, its reads
    /// read-only, its writes read-write).
    #[test]
    fn the_shaders_validate() {
        for (source, snippets, kernels) in [
            (
                RECORDS_SHADER,
                &SNIPPETS[..],
                &[ROWS, BAKE_ROWS, BAKE_POWER, RECORDS][..],
            ),
            (
                RESOLVE_SHADER,
                &RESOLVE_SNIPPETS[..],
                &[RESOLVE_PREP, RESOLVE_APPLY][..],
            ),
            (DENSITY_SHADER, &DENSITY_SNIPPETS[..], &[DENSITY][..]),
        ] {
            let text = helio_core::shader::resolve_with(source, snippets);
            for kernel in kernels {
                use helio_core::shader::reflection::{reflect_entry, ReflectedLayout};
                let mut layout = vec![(0, ReflectedLayout::UniformBuffer)];
                layout.extend(
                    kernel
                        .reads
                        .iter()
                        .map(|&b| (b, ReflectedLayout::StorageBuffer { read_only: true })),
                );
                layout.extend(
                    kernel
                        .writes
                        .iter()
                        .map(|&b| (b, ReflectedLayout::StorageBuffer { read_only: false })),
                );
                layout.sort_by_key(|(b, _)| *b);
                let used: Vec<_> = reflect_entry(&text, kernel.entry)
                    .unwrap_or_else(|e| panic!("{}: {e}", kernel.entry))
                    .into_iter()
                    .map(|b| (b.binding, b.layout))
                    .collect();
                assert_eq!(used, layout, "`{}`'s layout against its uses", kernel.entry);
            }
            let module = wgpu::naga::front::wgsl::parse_str(&text)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
            let size = |name: &str| {
                module
                    .types
                    .iter()
                    .find_map(|(_, ty)| match ty.inner {
                        wgpu::naga::TypeInner::Struct { span, .. }
                            if ty.name.as_deref() == Some(name) =>
                        {
                            Some(span as usize)
                        }
                        _ => None,
                    })
                    .unwrap_or_else(|| panic!("no {name}"))
            };
            assert_eq!(size("EmitterTree"), std::mem::size_of::<EmitterTree>());
            assert_eq!(size("Params"), {
                if source == RECORDS_SHADER {
                    std::mem::size_of::<RecordsParams>()
                } else {
                    std::mem::size_of::<EvaluateParams>()
                }
            });
            assert!(text.contains(&format!("const INFO_WORDS: u32 = {INFO_WORDS}u;")));
        }

        // Also validate emitter_eval_snippet composed via frame_light_evaluate.
        let s = sampler();
        let consumer = "\
            //!use frame_light_evaluate\n\
            @group(0) @binding(0) var<storage, read_write> out_buf: array<LightSample>;\n\
            @compute @workgroup_size(1)\n\
            fn main() {\n\
                let q = LightQuery(vec3<f32>(0.0), 0.0, 0u, 0u, 0u, 0u);\n\
                let d = light_evaluate_draw(q, 1u);\n\
                let a = light_evaluate_at(q, 1u, 0u);\n\
                let pdf = light_evaluate_density(q, 1u, 0u);\n\
                out_buf[0] = LightSample(d.radiance + a.radiance, pdf, 0u, 0.0, d.point, 0u);\n\
            }\n";
        let resolved = light_samples::resolve_evaluation_for_test(
            1,
            &[(SamplerId(1), s.name, &s.evaluation)],
            consumer,
            &[],
        );
        helio_core::shader::reflection::reflect_entry(&resolved, "main")
            .unwrap_or_else(|e| panic!("{e}"));

        assert!(RECORDS_SHADER.contains(&format!("const BAKE_POINTS: u32 = {BAKE_POINTS}u;")));
        assert!(RESOLVE_SHADER.contains(&format!("const RESOLVE_TRACER: u32 = {}u;", RESOLVE.0)));
        const { assert!(LightTreeInfo::BYTES <= BOTTOM_INFO_STRIDE) };
    }

    /// Ranges are taken first-fit on their alignment and merged when given
    /// back.
    #[test]
    fn ranges_take_and_give() {
        let mut r = Ranges::default();
        r.grow(256);
        assert_eq!(r.take(64, 64), Some(0));
        assert_eq!(r.take(10, 64), Some(64));
        assert_eq!(r.take(200, 64), None);
        r.give(0, 64);
        r.give(64, 10);
        assert_eq!(r.free, vec![(0, 256)]);
        assert_eq!(r.take(256, 64), Some(0));
    }
}
