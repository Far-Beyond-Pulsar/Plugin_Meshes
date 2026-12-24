//! The surfaces of a stream's meshes hits: each hit's material evaluated at
//! the hit, as the G-buffer's drawers evaluate it.
//!
//! The evaluation is the materials' ([`helio_mats::compute`]: programs, their
//! compiles, the sort by program, the table-driven fallback). This module is
//! the meshes' half of it: the hit program, which takes a hit's
//! triangle and ray-cone footprint to the point a material evaluates, and
//! the hits as points ([`HIT_KERNEL`]). A traced section's row names its
//! program ([`helio_mesh_api::RayInstance::program`], an index of the frame's
//! [`helio_mats::MaterialPrograms`], which the projection publishes with the
//! TLAS).
//!
//! **Detail.** One module a program, two pipelines
//! (`MATERIAL_SURFACE_DIFFUSE`): a [`SurfaceDetail::Diffuse`] stream reads
//! base colour, roughness, metalness and emission at the footprint with the
//! vertex normal; a [`SurfaceDetail::Full`] stream the whole material (normal
//! maps, occlusion, specular anti-aliasing at the footprint). A program still runs at `Diffuse` (a graph's base colour
//! is the graph's), its unread inputs compiled away.
//!
//! **Stand-ins.** While a program compiles, or where it never will, its hits
//! take the table-driven evaluation (the row's factors and textures). A
//! stream that is exact (`helio_frame_api::rays::exact`, the reference path
//! tracer's) is answered short on such a frame instead
//! ([`Unevaluated`]), and the pass reports why.

use std::sync::Arc;

use helio_core::{PassContext, PrepareContext, RenderPass, ResourceKey, Result as HelioResult};
use helio_frame_api::rays::stream::{Answers, Stream, SurfaceDetail, TracerId};
use helio_mats::compute::{
    MaterialDispatch, MaterialKernel, MaterialKernels, MaterialPoints, MaterialPrograms,
};
use helio_mats::{MaterialTextureBindings, SharedTemplateRegistry};

use crate::{storage, StreamBindings};

/// The meshes' hit program (`shaders/mesh_hit_surface.wgsl`): a template's
/// surface function and a graph are composed after it.
const HIT_PROGRAM: &str = include_str!("../shaders/mesh_hit_surface.wgsl");

/// The meshes' hits as a material evaluation's kernel and points.
pub const HIT_KERNEL: MaterialKernel = MaterialKernel {
    label: "Mesh hit surfaces",
    program: HIT_PROGRAM,
    entry: "mesh_hit_surface",
    snippets: &[
        helio_frame_api::rays::stream::SNIPPET,
        helio_frame_api::rays::stream::SURFACE_SNIPPET,
        helio_mesh_api::RAY_ROWS_SNIPPET,
        helio_mesh_api::MESH_VERTEX_DECODE_SNIPPET,
        helio_mesh_api::RAY_SURFACE_SNIPPET,
    ],
    points: include_str!("../shaders/mesh_hit_points.wgsl"),
    point_snippets: &[
        helio_frame_api::rays::stream::SNIPPET,
        helio_mesh_api::RAY_ROWS_SNIPPET,
    ],
    variants: &[
        &[("MATERIAL_SURFACE_DIFFUSE", 1.0)],
        &[("MATERIAL_SURFACE_DIFFUSE", 0.0)],
    ],
};

/// The pipeline variant of `detail` ([`HIT_KERNEL`]'s order).
fn variant(detail: SurfaceDetail) -> usize {
    match detail {
        SurfaceDetail::Diffuse => 0,
        SurfaceDetail::Full => 1,
    }
}

/// The graph's [`HitPrograms`], made by the first stream's surface pass.
pub(crate) struct SharedHitPrograms(pub Option<Arc<HitPrograms>>);

/// The hit programs of a graph (one set, shared by the streams' surface
/// passes): the hits' bindings and the materials' kernels over them.
pub struct HitPrograms {
    surface_layout: wgpu::BindGroupLayout,
    points_layout: wgpu::BindGroupLayout,
    kernels: Arc<MaterialKernels>,
    /// A binding for each absent pool.
    no_pool: wgpu::Buffer,
}

impl HitPrograms {
    /// The layouts and the materials' kernels (the binning and the
    /// table-driven program built now); `templates`, the materials' opaque
    /// registry (the built-ins without).
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        templates: Option<SharedTemplateRegistry>,
    ) -> Self {
        let uniform = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(16),
            },
            count: None,
        };
        let mut entries: Vec<_> = (0..11).map(|b| storage(b, b != 3)).collect();
        entries.push(uniform(11));
        let surface_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Mesh hit surfaces"),
            entries: &entries,
        });
        let points_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Mesh hit points"),
            entries: &[
                storage(0, true),
                storage(1, true),
                storage(2, true),
                uniform(3),
            ],
        });
        let kernels = Arc::new(MaterialKernels::new(
            device,
            queue,
            templates,
            HIT_KERNEL,
            &surface_layout,
            &points_layout,
        ));
        Self {
            surface_layout,
            points_layout,
            kernels,
            no_pool: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Mesh hit surfaces no pool"),
                size: 48,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
        }
    }

    /// Programs compiling and programs whose compile failed.
    pub fn compile_states(&self) -> (usize, usize) {
        self.kernels.compile_states()
    }

    /// Blocks until every program asked for so far has compiled: for tests
    /// and offline tools, never a frame.
    pub fn wait(&self) {
        self.kernels.wait();
    }
}

/// The meshes as a hit's surface reads them this frame: the instance rows
/// and transforms, the scene's mesh pools, the proxy pool and the skin
/// cache, if any.
#[derive(Clone, Copy)]
pub struct MeshHitScene<'a> {
    pub instances: &'a wgpu::Buffer,
    pub transforms: &'a wgpu::Buffer,
    pub vertices: &'a wgpu::Buffer,
    pub indices: &'a wgpu::Buffer,
    pub proxies: Option<(&'a wgpu::Buffer, &'a wgpu::Buffer)>,
    pub skinned: Option<&'a wgpu::Buffer>,
}

/// Why hits of an exact evaluation would not take their own material this
/// frame ([`MeshHitSurfaces::set_programs`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unevaluated {
    /// Programs not ready yet: `programs` of them, `waiting` of those for a
    /// material graph whose source is not registered.
    Pending { programs: usize, waiting: usize },
    /// A program that will never be ready, and why.
    Never(String),
}

impl Unevaluated {
    /// The pass's line for a host ([`RenderPass::diagnostics`]): a warning
    /// where waiting may not end it.
    fn report(&self) -> String {
        match self {
            Self::Never(why) => format!(
                "WARNING: The reference path tracer adds nothing to its image: a mesh material \
                 cannot be evaluated at its ray hits ({why})."
            ),
            Self::Pending { waiting, .. } if *waiting > 0 => format!(
                "WARNING: The reference path tracer adds nothing to its image while {waiting} \
                 material graph(s) of the traced meshes are not registered."
            ),
            Self::Pending { programs, .. } => format!(
                "The reference path tracer waits for {programs} material program(s) to compile."
            ),
        }
    }
}

/// One stream's surface passes: its material evaluation and its bind groups,
/// made when their inputs change.
pub struct MeshHitSurfaces {
    programs: Arc<HitPrograms>,
    dispatch: MaterialDispatch,
    tracer: TracerId,
    /// x: the tracer's id, y: the frame.
    frame: wgpu::Buffer,
    inputs: Option<(Vec<wgpu::Buffer>, wgpu::BindGroup, wgpu::BindGroup)>,
    /// [`Self::exact`].
    exact: bool,
}

impl MeshHitSurfaces {
    /// The surface passes of a stream needing `detail`, whose hits name the
    /// meshes `tracer`.
    pub fn new(
        device: &wgpu::Device,
        programs: Arc<HitPrograms>,
        detail: SurfaceDetail,
        tracer: TracerId,
    ) -> Self {
        let dispatch = MaterialDispatch::new(device, programs.kernels.clone(), variant(detail));
        Self {
            programs,
            dispatch,
            tracer,
            frame: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Mesh hit surfaces frame"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            inputs: None,
            exact: false,
        }
    }

    /// Exact surfaces (`helio_frame_api::rays::exact`): every ready program
    /// takes a bin whatever hits it had last frame (the points differ from
    /// frame to frame, so last frame's counts say nothing), and
    /// [`Self::set_programs`] says what is not ready.
    pub fn exact(mut self) -> Self {
        self.exact = true;
        self.dispatch.bin_every_program();
        self
    }

    /// Takes this frame's programs
    /// ([`MaterialDispatch::set_programs`]). Of an [`Self::exact`]
    /// evaluation, returns what keeps a hit of one of them from its own
    /// material this frame.
    pub fn set_programs(
        &mut self,
        device: &wgpu::Device,
        programs: Option<&MaterialPrograms>,
        write: impl FnOnce(&wgpu::Buffer, u64, &[u8]),
    ) -> Option<Unevaluated> {
        // Asked before the bins are made: a program counted ready here has
        // its bin below.
        let outstanding = programs
            .filter(|_| self.exact)
            .map(|programs| self.programs.kernels.outstanding(device, programs));
        self.dispatch.set_programs(device, programs, write);
        match outstanding? {
            Ok(0) => None,
            Ok(programs) => Some(Unevaluated::Pending {
                programs,
                waiting: self.dispatch.programs_waiting(),
            }),
            Err(why) => Some(Unevaluated::Never(why)),
        }
    }

    /// Writes frame `frame`'s uniform through `write` (buffer, bytes).
    pub fn write_frame(&self, frame: u64, write: impl FnOnce(&wgpu::Buffer, &[u8])) {
        let words = [self.tracer.0, frame as u32, 0, 0];
        write(&self.frame, bytemuck::cast_slice(&words));
    }

    /// The stream's material evaluation: its programs, bins and timestamps.
    pub fn dispatch(&mut self) -> &mut MaterialDispatch {
        &mut self.dispatch
    }

    /// Records the surfaces of `stream`'s hits that are this tracer's:
    /// nothing without a `scene` or the stream's surfaces. `materials`: the
    /// scene's material rows and texture table, if published (the
    /// stand-in's otherwise).
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        cmds: &mut helio_core::CommandRecorder<'_>,
        stream: StreamBindings<'_>,
        scene: Option<MeshHitScene<'_>>,
        materials: Option<(&wgpu::Buffer, MaterialTextureBindings<'_>)>,
    ) {
        let (Some(scene), Some(surfaces)) = (scene, stream.surfaces) else {
            return;
        };
        let programs = &self.programs;
        let (proxy_vertices, proxy_indices) = scene
            .proxies
            .unwrap_or((&programs.no_pool, &programs.no_pool));
        let skinned = scene.skinned.unwrap_or(&programs.no_pool);
        let buffers = [
            stream.header,
            stream.rays,
            stream.hits,
            surfaces,
            scene.instances,
            scene.transforms,
            scene.vertices,
            scene.indices,
            proxy_vertices,
            proxy_indices,
            skinned,
        ];
        if !self.inputs.as_ref().is_some_and(|(key, _, _)| {
            key.len() == buffers.len() && key.iter().zip(&buffers).all(|(a, b)| a == *b)
        }) {
            fn entry(binding: usize, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
                wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: buffer.as_entire_binding(),
                }
            }
            let mut entries: Vec<_> = buffers
                .iter()
                .enumerate()
                .map(|(binding, buffer)| entry(binding, buffer))
                .collect();
            entries.push(entry(buffers.len(), &self.frame));
            let surface_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Mesh hit surfaces"),
                layout: &programs.surface_layout,
                entries: &entries,
            });
            let points_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Mesh hit points"),
                layout: &programs.points_layout,
                entries: &[
                    entry(0, stream.header),
                    entry(1, stream.hits),
                    entry(2, scene.instances),
                    entry(3, &self.frame),
                ],
            });
            self.inputs = Some((
                buffers.iter().map(|b| (*b).clone()).collect(),
                surface_group,
                points_group,
            ));
        }
        let Some((_, surface_group, points_group)) = &self.inputs else {
            return;
        };
        self.dispatch.record(
            device,
            cmds,
            MaterialPoints {
                capacity: stream.rays.size() / 32,
                kernel: surface_group,
                binning: points_group,
                dispatch: stream.header,
            },
            materials,
        );
    }
}

/// The meshes' surface passes of one nearest-hit stream in the graph
/// (after every tracer traced it, `stream::trace`).
pub struct MeshHitSurfacePass {
    stream: Stream,
    surfaces: MeshHitSurfaces,
    name: &'static str,
    reads: &'static [&'static str],
    writes: &'static [&'static str],
    /// The stream's answers, where it is exact ([`Self::exact`]).
    answers: Option<Arc<Answers>>,
    /// This frame's [`Unevaluated`].
    unevaluated: Option<Unevaluated>,
}

impl MeshHitSurfacePass {
    pub fn new(stream: Stream, surfaces: MeshHitSurfaces) -> Self {
        let reads = helio_frame_api::static_names(&[
            stream.header,
            stream.rays,
            stream.hits,
            helio_mesh_api::RAY_INSTANCES,
            helio_mesh_api::RAY_INSTANCE_TRANSFORMS,
            helio_mesh_api::RAY_PROXY_VERTICES,
            helio_mesh_api::RAY_PROXY_INDICES,
            helio_mesh_api::RAY_SKINNED_VERTICES,
            helio_mats::MATERIAL_TEXTURES,
        ]);
        Self {
            name: helio_frame_api::static_name(&format!("MeshHitSurfaces {}", stream.name)),
            reads,
            writes: helio_frame_api::static_names(&stream.surfaces.into_iter().collect::<Vec<_>>()),
            stream,
            surfaces,
            answers: None,
            unevaluated: None,
        }
    }

    /// Of an exact stream (`helio_frame_api::rays::exact`): a frame on which
    /// a program is not ready is marked short in `answers`
    /// (`stream::answers`), and the pass reports why.
    pub fn exact(mut self, answers: Arc<Answers>) -> Self {
        self.surfaces = self.surfaces.exact();
        self.answers = Some(answers);
        self
    }
}

impl RenderPass for MeshHitSurfacePass {
    fn name(&self) -> &'static str {
        self.name
    }

    fn reads(&self) -> &'static [&'static str] {
        self.reads
    }

    fn writes(&self) -> &'static [&'static str] {
        self.writes
    }

    fn scene_buffers(&self) -> &'static [&'static str] {
        const LIST: &[&str] = &[
            helio_mesh_api::MESH_VERTICES.name(),
            helio_mesh_api::MESH_INDICES.name(),
            helio_mats::MATERIALS.name(),
        ];
        LIST
    }

    fn diagnostics(&self) -> Option<String> {
        self.unevaluated.as_ref().map(Unevaluated::report)
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        self.unevaluated = None;
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.surfaces.write_frame(ctx.frame_num, |buffer, bytes| {
            ctx.write_buffer(buffer, 0, bytes)
        });
        let programs = ctx.scene_buffers.payload(&helio_mesh_api::RAY_PROGRAMS);
        let unevaluated =
            self.surfaces
                .set_programs(ctx.device, programs.as_deref(), |buffer, offset, bytes| {
                    ctx.write_buffer(buffer, offset, bytes)
                });
        if let Some(Unevaluated::Never(why)) = &unevaluated {
            if self.unevaluated != unevaluated {
                log::warn!("{}: {why}: the reference adds nothing", self.name);
            }
        }
        self.unevaluated = unevaluated;
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let binding = |name: &str| ctx.registry.buffer_binding(name);
        let (Some(header), Some(rays), Some(hits)) = (
            binding(self.stream.header),
            binding(self.stream.rays),
            binding(self.stream.hits),
        ) else {
            return Ok(());
        };
        let surfaces = self.stream.surfaces.and_then(binding);
        let buffer = |name: &'static str| ctx.registry.get::<&wgpu::Buffer>(ResourceKey::new(name));
        let pool = |key: helio_core::BufferKey| ctx.scene_buffers.get(key).map(|h| &h.buffer);
        let scene = match (
            buffer(helio_mesh_api::RAY_INSTANCES),
            buffer(helio_mesh_api::RAY_INSTANCE_TRANSFORMS),
            pool(helio_mesh_api::MESH_VERTICES.key()),
            pool(helio_mesh_api::MESH_INDICES.key()),
        ) {
            (Some(instances), Some(transforms), Some(vertices), Some(indices)) => {
                Some(MeshHitScene {
                    instances,
                    transforms,
                    vertices,
                    indices,
                    proxies: buffer(helio_mesh_api::RAY_PROXY_VERTICES)
                        .zip(buffer(helio_mesh_api::RAY_PROXY_INDICES)),
                    skinned: buffer(helio_mesh_api::RAY_SKINNED_VERTICES),
                })
            }
            _ => None,
        };
        if scene.is_some() && self.unevaluated.is_some() {
            if let Some(answers) = &self.answers {
                answers.short();
            }
        }
        let materials = pool(helio_mats::MATERIALS.key()).zip(
            ctx.registry
                .get::<MaterialTextureBindings<'_>>(helio_mats::material_textures()),
        );
        if let Some(stats) = ctx.stats() {
            let (pending, failed) = self.surfaces.programs.compile_states();
            stats.add_named(
                helio_mesh_api::stats::HIT_BINS,
                self.surfaces.dispatch.bin_count() as u64,
            );
            stats.add_named(helio_mesh_api::stats::HIT_PROGRAMS_PENDING, pending as u64);
            stats.add_named(helio_mesh_api::stats::HIT_PROGRAMS_FAILED, failed as u64);
            stats.add_named(
                helio_mesh_api::stats::HIT_PROGRAMS_SEEN,
                self.surfaces.dispatch.programs_seen() as u64,
            );
            stats.add_named(
                helio_mesh_api::stats::HIT_PROGRAMS_WAITING,
                self.surfaces.dispatch.programs_waiting() as u64,
            );
        }
        let mut cmds = ctx.graphics_cmds();
        self.surfaces.record(
            ctx.device,
            &mut cmds,
            StreamBindings {
                header,
                rays,
                hits,
                surfaces,
                origins: None,
            },
            scene,
            materials,
        );
        Ok(())
    }
}

#[cfg(test)]
mod shader_tests {
    use super::*;
    use helio_mats::{MaterialBindingConfig, MaterialBindingMode};

    fn validate(name: &str, text: &str) -> wgpu::naga::Module {
        let module = wgpu::naga::front::wgsl::parse_str(text)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(text)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(text)));
        module
    }

    /// Every built-in material class (and the opaque custom templates)
    /// composes into the hit program, in both binding modes, with no
    /// implicit derivative left (a compute stage has none).
    #[test]
    fn every_material_class_composes_into_the_hit_program() {
        let mut registry = helio_mats::RadiantTemplateRegistry::new();
        for (name, source) in [
            ("opal", helio_mats::templates::OPAL),
            ("glass", helio_mats::templates::GLASS),
            ("water", helio_mats::templates::WATER),
        ] {
            registry.register_str(name, source.to_string());
        }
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
            for class in registry.keys() {
                let template = registry.get(class).unwrap();
                let text = helio_mats::compute::kernel_source(&HIT_KERNEL, template, "", binding);
                for implicit in ["textureSample(", "dpdx(", "dpdy(", "fwidth("] {
                    assert!(
                        !text.contains(implicit),
                        "{}: {implicit} left in the hit program",
                        template.name
                    );
                }
                let module = validate(&template.name, &text);
                assert!(module
                    .entry_points
                    .iter()
                    .any(|e| e.name == "mesh_hit_surface"));
                assert!(module
                    .overrides
                    .iter()
                    .any(|(_, o)| o.name.as_deref() == Some("MATERIAL_SURFACE_DIFFUSE")));
            }
        }
    }

    #[test]
    fn the_binning_shader_validates() {
        let text = helio_mats::compute::binning_source(&HIT_KERNEL);
        let module = validate("bins", &text);
        for entry in [
            "material_bin_count",
            "material_bin_offsets",
            "material_bin_scatter",
        ] {
            assert!(
                module.entry_points.iter().any(|e| e.name == entry),
                "no {entry}"
            );
        }
    }
}
