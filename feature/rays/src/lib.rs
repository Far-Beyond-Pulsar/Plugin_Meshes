//! The meshes' tracer of ray streams (`helio_frame_api::rays::stream`): the
//! kind's answer to any consumer's rays, by hardware ray queries against the
//! frame's TLAS (`RenderEnvironment::tlas`, which the meshes' projections
//! publish as `helio_frame_api::rays::SCENE_RAYS`).
//!
//! - **Nearest-hit streams** (`mesh_rays_nearest`): each ray queries up to the
//!   nearest hit its row holds, with its caster mask and its coordinate
//!   space's mask group (`helio_mesh_api::RAY_SPACE_GROUPS`). Opaque
//!   triangles commit; cut-outs (`RAY_INSTANCE_MASKED`) are tested as the
//!   raster's alpha test, at the mip matching the ray's footprint, stochastic
//!   past the finest mip; transmitting sheets (glass) are passed, and the
//!   rows whose ray passed one listed. A nearer hit is written in the hit
//!   payload of [`payload`].
//! - **Surfaces** (the tracer's `surface` passes, [`surfaces`]): once every
//!   tracer traced, the [`SceneSurface`](helio_frame_api::rays::stream::SceneSurface)
//!   of each hit that stayed the meshes': its material evaluated at the hit
//!   as the G-buffer's drawers evaluate it, by the program its row names,
//!   over the hits binned by program.
//! - **The way** (the tracer's `way` pass, `mesh_rays_way`): once every hit
//!   is known, what the glass before it let through of the light coming back,
//!   by a second query over the listed rows alone: a frame without glass
//!   dispatches nothing there.
//! - **Occlusion streams** (`mesh_rays_occlusion`): what gets through the
//!   meshes along the whole ray, multiplied into the row: nothing past an
//!   opaque triangle or a cut-out's surface, each sheet tinting.
//!
//! Each is one indirect dispatch over the stream's header. On a frame
//! without a TLAS or without the meshes' instance rows and transforms the
//! pass records nothing, and the rows stay as they were.
//!
//! **Coordinate spaces.** A ray answers only with rows of its space
//! (`SceneRay::space`). An instance's TLAS mask is one bit, its caster class
//! in its space's group (`helio_mesh_api::ray_instance_mask`): the world's
//! group alone, up to two other spaces a group each, so a restricted ray
//! is culled by the hardware with no per-candidate work. Past two other
//! traced spaces they share groups, and a ray of a shared group's space has
//! every candidate forced to the any-hit loop and passed when its row is of
//! another space: correct at any count, the cost confined to those rays.
//!
//! **Why the surface is a pass of its own.** A hit's payload names its row,
//! triangle and barycentrics, and the row its TLAS instance, whose transform
//! the projections publish by instance: the surface passes need no ray
//! query. A surface is then written only for the hits that stayed the
//! meshes' (none for a mesh hit another kind beats), by kernels each over
//! the hits of one material program ([`surfaces`]).
//!
//! How others do it: DXR and Vulkan ray-tracing pipelines run a closest-hit
//! shader per hit group (another engine's ray-tracing materials, RTXPT), which sees
//! the instance's transform and writes a payload; wavefront tracers split
//! intersection from shading through a hit buffer and keep the instance
//! table on the GPU (Laine et al. 2013), as this tracer does.
//!
//! Cost scales with the rays a consumer writes, never with the scene: per
//! stream one dispatch over its count (two for a nearest-hit stream), bind
//! groups made when their inputs change, one 16-byte uniform written a
//! frame.

pub mod canopy_sky;
pub mod emitters;
pub mod feature;
pub mod ground;
mod settings;
pub mod surfaces;
pub use feature::MeshRays;
pub use ground::{GroundBindings, MeshGround, MeshGroundPass};
pub use settings::{CanopyReturn, RayTracingSettings, RAY_TRACING};
pub use surfaces::{HitPrograms, MeshHitSurfacePass, MeshHitSurfaces, Unevaluated};

use std::sync::{Arc, Mutex, PoisonError};

use bytemuck::{Pod, Zeroable};
use helio_core::gpu_cache::BindGroupSlot;
use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Value};
use helio_core::render_environment::ENVIRONMENT;
use helio_core::{
    PassContext, PortReads, PrepareContext, RenderEnvironment, RenderPass, Result as HelioResult,
};
use helio_frame_api::rays::stream::{RayClass, SceneRay, Stream, StreamPorts, Tracer, TracerId};
use helio_mats::{MaterialBindingConfig, MaterialStandIn, MaterialTextureBindings};

/// The hit a nearest-hit stream's row holds for a mesh (`SceneHit`'s own
/// bits; the frame's `tracer` and `inside` fields aside).
///
/// - `a` payload (27 bits): the instance row, `instance_custom_data +
///   geometry_index` (the `ray_instances` row of the hit's section).
/// - `b`: the triangle (`primitive_index` in the section's BLAS geometry).
/// - `c`: the barycentrics of the hit's second and third corners,
///   `pack2x16unorm` (16 bits each, the second's in the low half).
///
/// `inside`: the ray met the back of a single-sided surface.
pub mod payload {
    /// The hit's `ray_instances` row.
    pub fn row(hit: &helio_frame_api::rays::stream::SceneHit) -> u32 {
        hit.payload()
    }

    /// The hit's triangle.
    pub fn primitive(hit: &helio_frame_api::rays::stream::SceneHit) -> u32 {
        hit.b
    }

    /// The hit's barycentrics (of the second and third corners).
    pub fn barycentrics(hit: &helio_frame_api::rays::stream::SceneHit) -> [f32; 2] {
        [hit.c & 0xffff, hit.c >> 16].map(|v| v as f32 / 65535.0)
    }
}

/// `MeshRayFrame` (`mesh_rays.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuFrame {
    /// x: the frame's seed, y: the tracer's id, z: the drawn cuts' error in pixels (`f32` bits).
    info: [u32; 4],
}

const FRAME_BYTES: u64 = std::mem::size_of::<GpuFrame>() as u64;

/// Whether `device` can trace rays against meshes (hardware ray queries and
/// a TLAS).
pub fn mesh_rays_supported(device: &wgpu::Device) -> bool {
    helio_mesh_api::ray_queries_supported(device)
}

/// The meshes' tracer's name (`stream::id_of`).
pub const TRACER: &str = "meshes";

/// The meshes' tracer, as [`MeshRays`] registers it. A host without
/// features offers it to the graph being built
/// (`helio_frame_api::rays::stream::offer(env, tracer())`).
pub fn tracer() -> Tracer {
    Tracer {
        name: TRACER,
        supported: Arc::new(helio_feature_api::ray_queries_supported),
        trace: Arc::new(|build, stream, id| {
            // Every mesh that casts draws a shadow map.
            if stream.shadow_maps {
                return Ok(());
            }
            // One set of pipelines for every stream of the graph.
            let (device, queue) = (build.env.device.clone(), build.env.queue.clone());
            let stats = build.env.stats.clone();
            let pipelines = build
                .env
                .shared(|| SharedPipelines(None))
                .0
                .get_or_insert_with(|| Arc::new(Pipelines::new(&device, &queue)))
                .clone();
            let tracer =
                MeshRayTracer::with_pipelines(build.env.device, pipelines, stream.class, id)
                    .counting(stats.buffer(), stats.slot(CUT_STAT).index());
            let tracer = Arc::new(Mutex::new(tracer));
            if stream.class == RayClass::Nearest {
                let tracers = build.env.shared(StreamTracers::default);
                tracers.0.push((stream.name, tracer.clone()));
            }
            let pass = MeshRayPass::new(*stream, tracer, Step::Trace);
            build.graph.add_pass(Box::new(pass));
            Ok(())
        }),
        // The surfaces of the hits that stayed the meshes' ([`surfaces`]).
        surface: Arc::new(|build, stream, id| {
            if stream.class != RayClass::Nearest {
                return Ok(());
            }
            let templates = build
                .env
                .setting::<helio_mats::MaterialTemplates>()
                .map(|templates| templates.opaque.clone());
            let (device, queue) = (build.env.device.clone(), build.env.queue.clone());
            let programs = build
                .env
                .shared(|| surfaces::SharedHitPrograms(None))
                .0
                .get_or_insert_with(|| Arc::new(HitPrograms::new(&device, &queue, templates)))
                .clone();
            let surfaces = MeshHitSurfaces::new(build.env.device, programs, stream.detail, id);
            let mut pass = MeshHitSurfacePass::new(*stream, surfaces);
            // A consumer that compares against what it finds takes no
            // stand-in for a material (`rays::exact`).
            if helio_frame_api::rays::exact::required(build.env, stream.header) {
                pass = pass.exact(helio_frame_api::rays::stream::answers(build.env, stream));
            }
            build.graph.add_pass(Box::new(pass));
            Ok(())
        }),
        way: Arc::new(|build, stream, _| {
            let tracers = &build.env.shared(StreamTracers::default).0;
            let tracer = tracers.iter().find(|(name, _)| *name == stream.name);
            if let Some((_, tracer)) = tracer {
                let pass = MeshRayPass::new(*stream, tracer.clone(), Step::Way);
                build.graph.add_pass(Box::new(pass));
            }
            Ok(())
        }),
    }
}

/// The rays a frame that met more candidates than one looks at
/// (`MESH_RAY_CANDIDATES`), of every stream.
pub const CUT_STAT: &str = "mesh_rays.cut";

/// The graph's [`Pipelines`], made by the first stream's pass.
struct SharedPipelines(Option<Arc<Pipelines>>);

/// The nearest-hit streams' tracers by the stream's name: a stream's way
/// pass answers the rows its trace pass listed.
#[derive(Default)]
struct StreamTracers(Vec<(&'static str, Arc<Mutex<MeshRayTracer>>)>);

/// What a tracer's dispatch reads and writes of its stream.
#[derive(Clone, Copy)]
pub struct StreamBindings<'a> {
    pub header: &'a wgpu::Buffer,
    pub rays: &'a wgpu::Buffer,
    pub hits: &'a wgpu::Buffer,
    /// A nearest-hit stream's (what the surface passes write); none for an
    /// occlusion stream.
    pub surfaces: Option<&'a wgpu::Buffer>,
    /// A nearest-hit stream's per-ray origin words (`Stream::with_origins`),
    /// if it has them (an occlusion row holds its own).
    pub origins: Option<&'a wgpu::Buffer>,
}

/// The meshes as rays see them this frame: the TLAS, its instance rows
/// (`helio_mesh_api::RAY_INSTANCES`), the coordinate spaces' mask groups
/// (`helio_mesh_api::RAY_SPACE_GROUPS`; none: the world's alone), the
/// scene's mesh pools, the proxy pool and the skin cache
/// (`helio_mesh_api::RAY_SKINNED_VERTICES`), if any.
#[derive(Clone, Copy)]
pub struct MeshRayScene<'a> {
    pub tlas: &'a wgpu::Tlas,
    pub instances: &'a wgpu::Buffer,
    pub space_groups: Option<&'a wgpu::Buffer>,
    pub vertices: &'a wgpu::Buffer,
    pub indices: &'a wgpu::Buffer,
    pub proxies: Option<(&'a wgpu::Buffer, &'a wgpu::Buffer)>,
    pub skinned: Option<&'a wgpu::Buffer>,
}

/// The pipelines and stand-ins every stream's trace shares (one set a
/// graph).
pub struct Pipelines {
    /// Group 0 of a stream (nearest-hit and occlusion streams bind the same).
    layout: wgpu::BindGroupLayout,
    /// Group 1: the cut-outs' alpha (`vg_alpha`: the material rows and the
    /// texture table).
    materials_layout: wgpu::BindGroupLayout,
    binding: MaterialBindingConfig,
    nearest: wgpu::ComputePipeline,
    occlusion: wgpu::ComputePipeline,
    /// `mesh_rays_way_groups` and its group 2, the dispatch it writes.
    way_groups: (wgpu::ComputePipeline, wgpu::BindGroupLayout),
    /// `mesh_rays_way` and its group 2, the stream's surfaces.
    way: (wgpu::ComputePipeline, wgpu::BindGroupLayout),
    /// Without the materials plugin: the materials' stand-in (one grey
    /// opaque row, a white texture table), as every drawer binds.
    no_materials: wgpu::BindGroup,
    /// No proxy pool: a binding for each of its buffers.
    zeroes: wgpu::Buffer,
    /// No space groups published: the world's (slot 0, group 0) alone.
    world_only: wgpu::Buffer,
}

/// `mesh_rays.wgsl` with the cut-outs' alpha evaluator
/// (`helio_mats::vg_alpha`, group 1 from binding 1) in front.
pub fn shader_source(binding: MaterialBindingConfig) -> String {
    use helio_mats::vg_alpha;
    format!(
        "{}{}\n{}\n{}",
        vg_alpha::module_header(binding),
        vg_alpha::bindings_wgsl(binding, 1, 1),
        vg_alpha::WGSL,
        include_str!("../shaders/mesh_rays.wgsl")
    )
}

/// What the shader resolves (`//!use` markers).
pub const SNIPPETS: [helio_core::shader::ShaderSnippet; 9] = [
    helio_frame_api::rays::stream::SNIPPET,
    helio_frame_api::rays::stream::SURFACE_SNIPPET,
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
    helio_frame_api::sampling::HASH_SNIPPET,
    helio_mesh_api::RAY_ROWS_SNIPPET,
    helio_mesh_api::MESH_VERTEX_DECODE_SNIPPET,
    helio_mesh_api::RAY_SURFACE_SNIPPET,
    helio_mesh_api::RAY_CUT_OUT_SNIPPET,
    helio_mesh_api::RAY_OCCLUSION_SNIPPET,
];

pub(crate) fn storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl Pipelines {
    /// # Panics
    ///
    /// On a device without ray queries ([`mesh_rays_supported`]).
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        assert!(
            mesh_rays_supported(device),
            "the meshes' tracer needs hardware ray queries"
        );
        let entries = [
            storage(0, true),
            storage(1, true),
            storage(2, false),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(FRAME_BYTES),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::AccelerationStructure {
                    vertex_return: false,
                },
                count: None,
            },
            storage(5, true),
            storage(6, true),
            storage(7, true),
            storage(8, true),
            storage(9, true),
            storage(10, false),
            storage(11, true),
            storage(12, true),
            storage(13, false),
            storage(14, true),
        ];
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Mesh rays"),
            entries: &entries,
        });
        let binding = MaterialBindingConfig::for_device(device);
        let mut material_entries = Vec::new();
        material_entries.extend(helio_mats::vg_alpha::layout_entries(
            binding,
            1,
            wgpu::ShaderStages::COMPUTE,
        ));
        let materials_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Mesh rays materials"),
            entries: &material_entries,
        });
        let module = helio_core::shader::module_with(
            device,
            "Mesh rays",
            &shader_source(binding),
            &SNIPPETS,
        );
        let pipeline = |entry: &str, groups: &[Option<&wgpu::BindGroupLayout>]| {
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: groups,
                immediate_size: 0,
            });
            helio_core::shader::create_compute_pipeline(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };
        let traced = [Some(&layout), Some(&materials_layout)];
        let nearest = pipeline("mesh_rays_nearest", &traced);
        let occlusion = pipeline("mesh_rays_occlusion", &traced);
        let way = |entry: &str, binding: u32| {
            let own = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(entry),
                entries: &[storage(binding, false)],
            });
            let groups = [Some(&layout), None, Some(&own)];
            (pipeline(entry, &groups), own)
        };
        let way_groups = way("mesh_rays_way_groups", 1);
        let way = way("mesh_rays_way", 0);
        let stand_in = MaterialStandIn::new(device, queue);
        let no_materials = materials_group(
            device,
            &materials_layout,
            binding,
            stand_in.rows(),
            stand_in.textures(),
        );
        let zeroes = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Mesh rays zeroes"),
            size: 48,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let world_only = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Mesh rays world space only"),
            size: (helio_mesh_api::RAY_SPACE_SLOTS * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        helio_core::upload::write_buffer(
            queue,
            &world_only,
            0,
            bytemuck::cast_slice(&helio_mesh_api::ray_space_groups([0])),
        );
        Self {
            layout,
            materials_layout,
            binding,
            nearest,
            occlusion,
            way_groups,
            way,
            no_materials,
            zeroes,
            world_only,
        }
    }
}

fn materials_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    binding: MaterialBindingConfig,
    rows: &wgpu::Buffer,
    textures: MaterialTextureBindings<'_>,
) -> wgpu::BindGroup {
    let entries = helio_mats::vg_alpha::bind_entries(binding, 1, rows, textures);
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Mesh rays materials"),
        layout,
        entries: &entries,
    })
}

/// What a nearest-hit stream's way pass answers.
struct Way {
    /// How many of the stream's rays passed a sheet, then their rows
    /// (`sheet_rows`): a word more than the rays it has room for.
    rows: wgpu::Buffer,
    /// The dispatch over them.
    groups: wgpu::Buffer,
    groups_group: wgpu::BindGroup,
    /// The stream's surfaces.
    surfaces: BindGroupSlot,
}

impl Way {
    /// For a stream of `rays` rows (an occlusion stream lists none: 0).
    fn new(device: &wgpu::Device, pipelines: &Pipelines, rays: u64) -> Self {
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let rows = buffer(
            "Mesh rays past sheets",
            4 * (rays + 1),
            wgpu::BufferUsages::COPY_DST,
        );
        let groups = buffer(
            "Mesh rays past sheets dispatch",
            12,
            wgpu::BufferUsages::INDIRECT,
        );
        let groups_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Mesh rays way groups"),
            layout: &pipelines.way_groups.1,
            entries: &[wgpu::BindGroupEntry {
                binding: 1,
                resource: groups.as_entire_binding(),
            }],
        });
        Self {
            rows,
            groups,
            groups_group,
            surfaces: Default::default(),
        }
    }

    /// Whether it has room for a stream of `rays` rows.
    fn holds(&self, rays: u64) -> bool {
        self.rows.size() >= 4 * (rays + 1)
    }
}

/// The meshes' trace of one stream: its class's pipeline, its uniform (seed
/// and tracer id) and its bind groups, made when their inputs change.
pub struct MeshRayTracer {
    pipelines: Arc<Pipelines>,
    class: RayClass,
    tracer: TracerId,
    /// [`helio_mesh_api::RAY_DRAWN_ERROR`].
    drawn_error: f32,
    /// The frame's statistics and [`CUT_STAT`]'s slot (a stand-in's first).
    stats: (wgpu::Buffer, u32),
    frame: wgpu::Buffer,
    inputs: BindGroupSlot,
    way: Option<Way>,
    /// Whether [`Self::record`] traced this frame (with `inputs`).
    traced: bool,
    /// The scene's material table, by what it was made of.
    materials: Option<((wgpu::Buffer, wgpu::Buffer, u64), wgpu::BindGroup)>,
}

impl MeshRayTracer {
    /// The tracer of a stream of `class` whose hits name it `tracer`, with
    /// pipelines of its own (a test, a host without a graph); `None`
    /// without hardware ray queries.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        class: RayClass,
        tracer: TracerId,
    ) -> Option<Self> {
        mesh_rays_supported(device).then(|| {
            Self::with_pipelines(
                device,
                Arc::new(Pipelines::new(device, queue)),
                class,
                tracer,
            )
        })
    }

    pub fn with_pipelines(
        device: &wgpu::Device,
        pipelines: Arc<Pipelines>,
        class: RayClass,
        tracer: TracerId,
    ) -> Self {
        Self {
            pipelines,
            class,
            tracer,
            drawn_error: 0.0,
            stats: (
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Mesh rays no statistics"),
                    size: 16,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                0,
            ),
            frame: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Mesh rays frame"),
                size: FRAME_BYTES,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            inputs: Default::default(),
            way: None,
            traced: false,
            materials: None,
        }
    }

    /// Counts the rays the candidates' bound ended in word `slot` of `stats`.
    pub fn counting(mut self, stats: &wgpu::Buffer, slot: u32) -> Self {
        self.stats = (stats.clone(), slot);
        self
    }

    /// How many pixels a drawn cut may be off its mesh this frame ([`helio_mesh_api::RAY_DRAWN_ERROR`]).
    pub fn set_drawn_error(&mut self, pixels: f32) {
        self.drawn_error = if pixels.is_finite() {
            pixels.max(0.0)
        } else {
            0.0
        };
    }

    /// Writes frame `frame`'s uniform through `write` (buffer, bytes): its
    /// seed (cut-outs' stochastic test), the tracer's id and the drawn error.
    pub fn write_frame(&self, frame: u64, write: impl FnOnce(&wgpu::Buffer, &[u8])) {
        let seed = (frame as u32).wrapping_mul(0x9e37_79b9) ^ ((frame >> 32) as u32);
        let uniform = GpuFrame {
            info: [
                seed,
                self.tracer.0,
                self.drawn_error.to_bits(),
                self.stats.1,
            ],
        };
        write(&self.frame, bytemuck::bytes_of(&uniform));
    }

    /// Records the meshes' answer to `stream`'s rays: nothing without a
    /// `scene` (no TLAS, instance rows or transforms this frame).
    /// `materials`: the scene's material rows and texture table, if
    /// published (the stand-in's otherwise), for cut-outs' alpha.
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        cmds: &mut helio_core::CommandRecorder<'_>,
        stream: StreamBindings<'_>,
        scene: Option<MeshRayScene<'_>>,
        materials: Option<(&wgpu::Buffer, MaterialTextureBindings<'_>)>,
    ) {
        self.traced = false;
        let Some(scene) = scene else {
            return;
        };
        // A nearest-hit stream without its surfaces is no stream.
        if self.class == RayClass::Nearest && stream.surfaces.is_none() {
            return;
        }
        let (proxy_vertices, proxy_indices) = scene
            .proxies
            .unwrap_or((&self.pipelines.zeroes, &self.pipelines.zeroes));
        let skinned = scene.skinned.unwrap_or(&self.pipelines.zeroes);
        let space_groups = scene.space_groups.unwrap_or(&self.pipelines.world_only);
        let buffers = [
            stream.header,
            stream.rays,
            stream.hits,
            scene.instances,
            scene.vertices,
            scene.indices,
            proxy_vertices,
            proxy_indices,
            skinned,
            space_groups,
            &self.stats.0,
            stream.origins.unwrap_or(&self.pipelines.zeroes),
        ];
        // The stream's buffers are the frame's (leased), larger than it at times.
        let listed = match self.class {
            RayClass::Nearest => stream.rays.size() / SceneRay::BYTES,
            RayClass::Occlusion => 0,
        };
        if self.way.as_ref().is_none_or(|way| !way.holds(listed)) {
            self.way = None;
        }
        let way = self
            .way
            .get_or_insert_with(|| Way::new(device, &self.pipelines, listed));
        let mut entries: Vec<wgpu::BindGroupEntry<'_>> = [0, 1, 2, 5, 6, 7, 8, 9, 11, 12, 10, 14]
            .into_iter()
            .zip(buffers)
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: helio_mesh_api::bindable(device, buffer),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: 3,
            resource: self.frame.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 4,
            resource: wgpu::BindingResource::AccelerationStructure(scene.tlas),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 13,
            resource: way.rows.as_entire_binding(),
        });
        let group = {
            helio_core::cpu_scope!("mesh rays: inputs");
            self.inputs.get(
                device,
                &wgpu::BindGroupDescriptor {
                    label: Some("Mesh rays"),
                    layout: &self.pipelines.layout,
                    entries: &entries,
                },
            )
        };
        match materials {
            Some((rows, textures)) => {
                let same = self.materials.as_ref().is_some_and(|((r, t, v), _)| {
                    r == rows && t == textures.material_textures && *v == textures.version
                });
                if !same {
                    helio_core::cpu_scope!("mesh rays: materials made");
                    let group = materials_group(
                        device,
                        &self.pipelines.materials_layout,
                        self.pipelines.binding,
                        rows,
                        textures,
                    );
                    let key = (
                        rows.clone(),
                        textures.material_textures.clone(),
                        textures.version,
                    );
                    self.materials = Some((key, group));
                }
            }
            None => self.materials = None,
        }
        let materials = self
            .materials
            .as_ref()
            .map_or(&self.pipelines.no_materials, |(_, group)| group);
        if self.class == RayClass::Nearest {
            cmds.clear_buffer(&way.rows, 0, Some(4));
        }
        let pipeline = match self.class {
            RayClass::Nearest => &self.pipelines.nearest,
            RayClass::Occlusion => &self.pipelines.occlusion,
        };
        helio_core::cpu_scope!("mesh rays: pass");
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Mesh rays"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, Some(&group), &[]);
        pass.set_bind_group(1, Some(materials), &[]);
        pass.dispatch_workgroups_indirect(stream.header, 0);
        drop(pass);
        self.traced = true;
    }

    /// Records what the sheets on the way of this frame's nearest-hit rays
    /// ([`Self::record`]) let through, into the stream's rows
    /// (`helio_frame_api::rays::stream::Tracer::way`): after every tracer's
    /// hits and their surfaces.
    pub fn record_way(
        &mut self,
        device: &wgpu::Device,
        cmds: &mut helio_core::CommandRecorder<'_>,
        surfaces: &wgpu::Buffer,
    ) {
        if self.class != RayClass::Nearest || !self.traced {
            return;
        }
        let (Some(group), Some(way)) = (self.inputs.held(), &self.way) else {
            return;
        };
        let (pipeline, layout) = &self.pipelines.way;
        let surfaces = way.surfaces.get(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("Mesh rays way"),
                layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: surfaces.as_entire_binding(),
                }],
            },
        );
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Mesh rays way"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        pass.set_pipeline(&self.pipelines.way_groups.0);
        pass.set_bind_group(2, Some(&way.groups_group), &[]);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(2, Some(&surfaces), &[]);
        pass.dispatch_workgroups_indirect(&way.groups, 0);
    }
}

/// What both of the meshes' passes over a stream read: the traced meshes as
/// `SceneRays` publishes them, the mesh pools and the materials.
#[derive(Clone, Copy)]
pub(crate) struct MeshPorts {
    pub stream: StreamPorts,
    pub instances: Opt<Buffer>,
    pub proxy_vertices: Opt<Buffer>,
    pub proxy_indices: Opt<Buffer>,
    pub skinned_vertices: Opt<Buffer>,
    pub vertices: Port<Buffer>,
    pub indices: Port<Buffer>,
    pub materials: Port<Buffer>,
    pub material_table: Opt<Value<helio_mats::MaterialTable>>,
}

impl MeshPorts {
    pub(crate) fn declare(io: &mut Io, stream: &Stream) -> Self {
        Self {
            stream: stream.declare_tracer(io),
            instances: io.host_maybe("ray_instances", helio_mesh_api::RAY_INSTANCES),
            proxy_vertices: io.host_maybe("ray_proxy_vertices", helio_mesh_api::RAY_PROXY_VERTICES),
            proxy_indices: io.host_maybe("ray_proxy_indices", helio_mesh_api::RAY_PROXY_INDICES),
            skinned_vertices: io
                .host_maybe("ray_skinned_vertices", helio_mesh_api::RAY_SKINNED_VERTICES),
            vertices: io.scene(helio_mesh_api::MESH_VERTICES),
            indices: io.scene(helio_mesh_api::MESH_INDICES),
            materials: io.scene(helio_mats::MATERIALS),
            material_table: io.maybe("material_table", helio_mats::MATERIAL_TABLE),
        }
    }

    /// The stream's buffers; `None` until its owner published them.
    pub(crate) fn stream_buffers(&self, ctx: &PassContext) -> Option<OwnedStream> {
        let ports = &self.stream;
        if !(ctx.written(ports.header) && ctx.written(ports.rays) && ctx.written(ports.hits)) {
            return None;
        }
        Some(OwnedStream {
            header: ctx.buffer(ports.header),
            rays: ctx.buffer(ports.rays),
            hits: ctx.buffer(ports.hits),
            surfaces: ports.surfaces.map(|port| ctx.buffer(port)),
            origins: ports.origins.map(|port| ctx.buffer(port)),
        })
    }
}

/// [`StreamBindings`] held by value.
pub(crate) struct OwnedStream {
    header: wgpu::Buffer,
    rays: wgpu::Buffer,
    hits: wgpu::Buffer,
    surfaces: Option<wgpu::Buffer>,
    origins: Option<wgpu::Buffer>,
}

impl OwnedStream {
    pub(crate) fn bindings(&self) -> StreamBindings<'_> {
        StreamBindings {
            header: &self.header,
            rays: &self.rays,
            hits: &self.hits,
            surfaces: self.surfaces.as_ref(),
            origins: self.origins.as_ref(),
        }
    }
}

/// The ports of [`MeshRayPass`].
#[derive(Clone, Copy)]
struct MeshRayPorts {
    mesh: MeshPorts,
    environment: Opt<Value<RenderEnvironment>>,
    drawn_error: Opt<Value<f32>>,
    space_groups: Opt<Buffer>,
}

/// What a [`MeshRayPass`] does of its stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Traces its rays ([`MeshRayTracer::record`]).
    Trace,
    /// Says what the glass on their way let through
    /// ([`MeshRayTracer::record_way`]).
    Way,
}

/// A step of the meshes' trace of one stream in the graph (where the
/// consumer's node called `stream::trace`), over the stream's one tracer.
pub struct MeshRayPass {
    decls: Vec<PortDecl>,
    ports: MeshRayPorts,
    stream: Stream,
    tracer: Arc<Mutex<MeshRayTracer>>,
    step: Step,
    name: &'static str,
}

impl MeshRayPass {
    pub fn new(stream: Stream, tracer: Arc<Mutex<MeshRayTracer>>, step: Step) -> Self {
        let mut io = Io::default();
        let ports = MeshRayPorts {
            mesh: MeshPorts::declare(&mut io, &stream),
            environment: io.host_maybe("environment", ENVIRONMENT),
            drawn_error: io.payload(helio_mesh_api::RAY_DRAWN_ERROR),
            space_groups: io.host_maybe("ray_space_groups", helio_mesh_api::RAY_SPACE_GROUPS),
        };
        let name = match step {
            Step::Trace => "MeshRays",
            Step::Way => "MeshRaysWay",
        };
        Self {
            decls: io.into_ports(),
            ports,
            name: helio_frame_api::static_name(&format!("{name} {}", stream.name)),
            stream,
            tracer,
            step,
        }
    }

    fn tracer(&self) -> std::sync::MutexGuard<'_, MeshRayTracer> {
        self.tracer.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The stream this pass answers.
    pub fn stream(&self) -> &Stream {
        &self.stream
    }
}

impl RenderPass for MeshRayPass {
    fn name(&self) -> &'static str {
        self.name
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        if self.step == Step::Trace {
            let drawn = ctx.ports.try_value(self.ports.drawn_error);
            let mut tracer = self.tracer();
            tracer.set_drawn_error(drawn.map_or(0.0, |pixels| *pixels));
            tracer.write_frame(ctx.frame_num, |buffer, bytes| {
                ctx.write_buffer(buffer, 0, bytes)
            });
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let mesh = &self.ports.mesh;
        let Some(stream) = mesh.stream_buffers(ctx) else {
            return Ok(());
        };
        if self.step == Step::Way {
            if let Some(surfaces) = &stream.surfaces {
                let mut cmds = ctx.graphics_cmds();
                self.tracer().record_way(ctx.device, &mut cmds, surfaces);
            }
            return Ok(());
        }
        let environment = ctx.try_value(self.ports.environment);
        let tlas = environment.as_ref().and_then(|e| e.tlas.as_ref());
        let instances = ctx.try_buffer(mesh.instances);
        let vertices = ctx.rows(mesh.vertices);
        let indices = ctx.rows(mesh.indices);
        let space_groups = ctx.try_buffer(self.ports.space_groups);
        let proxies = ctx
            .try_buffer(mesh.proxy_vertices)
            .zip(ctx.try_buffer(mesh.proxy_indices));
        let skinned = ctx.try_buffer(mesh.skinned_vertices);
        let scene = match (
            tlas,
            instances.as_ref(),
            vertices.as_ref(),
            indices.as_ref(),
        ) {
            (Some(tlas), Some(instances), Some(vertices), Some(indices)) => Some(MeshRayScene {
                tlas,
                instances,
                space_groups: space_groups.as_ref(),
                vertices: &vertices.buffer,
                indices: &indices.buffer,
                proxies: proxies.as_ref().map(|(v, i)| (v, i)),
                skinned: skinned.as_ref(),
            }),
            _ => None,
        };
        let material_rows = ctx.rows(mesh.materials);
        let table = ctx.try_value(mesh.material_table);
        let views = table.as_ref().map(|table| table.view_refs());
        let textures = table
            .as_ref()
            .zip(views.as_ref())
            .map(|(table, views)| table.bindings(views));
        let materials = material_rows.as_ref().map(|m| &m.buffer).zip(textures);
        let mut cmds = ctx.graphics_cmds();
        self.tracer()
            .record(ctx.device, &mut cmds, stream.bindings(), scene, materials);
        Ok(())
    }
}

#[cfg(test)]
mod shader_tests {
    use super::*;

    #[test]
    fn the_shader_validates_in_both_binding_modes() {
        use helio_mats::MaterialBindingMode;
        for binding in [
            MaterialBindingConfig {
                mode: MaterialBindingMode::BindingArray,
                max_textures: 256,
            },
            MaterialBindingConfig {
                mode: MaterialBindingMode::Expanded,
                max_textures: 16,
            },
        ] {
            let source = shader_source(binding);
            let text = helio_core::shader::resolve_with(&source, &SNIPPETS);
            let module = wgpu::naga::front::wgsl::parse_str(&text)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
            // Every ray runs it: no table indexed through a value (which
            // copies the whole table per invocation).
            let copies = helio_core::shader::value_array_copies(&text).unwrap();
            assert!(copies.is_empty(), "{copies:#?}");
            for entry in [
                "mesh_rays_nearest",
                "mesh_rays_occlusion",
                "mesh_rays_way_groups",
                "mesh_rays_way",
            ] {
                assert!(
                    module.entry_points.iter().any(|e| e.name == entry),
                    "no {entry}"
                );
            }
        }
    }
}
