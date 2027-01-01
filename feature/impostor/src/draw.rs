//! What the impostors' raster drawers share, whichever phase they draw in
//! ([`ImpostorDraw`]): the instance bindings, a pipeline a proxy, and the draws
//! of the batch's lists and of every offer's. A drawer adds its fragment
//! program and its targets ([`Program`]).

use std::sync::Arc;

use helio_core::graph::ports::{Buffer, Io, Opt, Value};
use helio_core::shader::deferred::DeferredRender;
use helio_core::{PassContext, PortReads, PrepareContext};
use helio_mesh_api::{ImpostorSourceBuffers, ObjectBatchFrameData, OBJECT_BATCH};

use crate::pass::{atlas_layout, bind, buffer_entry, lock, Draws, Globals, SharedDraws};
use crate::pass::{ARGS_BYTES, DRAWS};
use crate::views::DrawDebugKit;
use crate::{hull_layout, ImpostorRuntime};

/// The ports of the instances a drawer draws.
#[derive(Clone, Copy)]
pub(crate) struct InstancePorts {
    pub draws: Opt<Value<SharedDraws>>,
    batch: Opt<Value<ObjectBatchFrameData>>,
    coords: Opt<Buffer>,
    coords_prev: Opt<Buffer>,
}

impl InstancePorts {
    pub fn declare(io: &mut Io) -> Self {
        use helio_core::frame_values::{COORDINATE_SPACES, COORDINATE_SPACES_PREV};
        Self {
            draws: io.maybe("impostor_draws", DRAWS),
            batch: io.maybe("object_batch", OBJECT_BATCH),
            coords: io.host_maybe("coordinate_spaces", COORDINATE_SPACES),
            coords_prev: io.host_maybe("coordinate_spaces_prev", COORDINATE_SPACES_PREV),
        }
    }

    /// What they hold this frame; `None` where there is nothing to draw from.
    pub fn read(&self, ctx: &PassContext) -> Option<Instances> {
        Some(Instances {
            shared: ctx.try_value(self.draws)?,
            batch: ctx.try_value(self.batch)?,
            coords: ctx.try_buffer(self.coords)?,
            coords_prev: ctx.try_buffer(self.coords_prev)?,
        })
    }
}

/// [`InstancePorts::read`].
pub(crate) struct Instances {
    pub shared: Arc<SharedDraws>,
    pub batch: Arc<ObjectBatchFrameData>,
    pub coords: wgpu::Buffer,
    pub coords_prev: wgpu::Buffer,
}

/// What a drawer draws the instances with.
pub(crate) struct Program<'a> {
    pub label: &'static str,
    /// With the proxies' vertex entries and `fs_main`.
    pub source: &'a str,
    pub snippets: &'a [helio_core::shader::ShaderSnippet],
    pub targets: &'a [Option<wgpu::ColorTargetState>],
    /// The bind groups after the instances' and the atlas's.
    pub groups: &'a [&'a wgpu::BindGroupLayout],
    /// The near proxies are the atlases' near hulls (`impostors.near_hull`),
    /// bound as group 2: only without `groups`.
    pub near_hull: bool,
}

/// A pipeline of the drawer's own, which a first use waits for, or of its
/// debug program.
#[derive(Clone, Copy)]
enum Pipeline<'a> {
    Own(&'a DeferredRender),
    Debug(&'a wgpu::RenderPipeline),
}

impl<'a> Pipeline<'a> {
    fn get(self) -> &'a wgpu::RenderPipeline {
        match self {
            Self::Own(pipeline) => pipeline,
            Self::Debug(pipeline) => pipeline,
        }
    }
}

/// The raster draw of the impostors' lists.
pub(crate) struct ImpostorDraw {
    label: &'static str,
    layout: wgpu::BindGroupLayout,
    /// The proxy box.
    near: DeferredRender,
    /// The same draw with the far rectangle's vertex entry (`vs_far`), without
    /// culling: the bands past an offer's `near_bands`.
    far: DeferredRender,
    /// The far proxy as the box's silhouette hexagon, for sources that write
    /// its vertex count.
    hexagon: DeferredRender,
    /// The near proxy as the outline of the atlas's near hull: its pipeline
    /// and the layout of group 2.
    hull: Option<(DeferredRender, wgpu::BindGroupLayout)>,
    pub globals: wgpu::Buffer,
    draw_slots: helio_mesh_api::DrawSlots,
    pub switch: helio_mesh_api::ImpostorSwitch,
    /// Instances other plugins offer, drawn after the batch's.
    pub sources: helio_mesh_api::ImpostorSources,
    /// The drawer of the second batch (`ImpostorLateSources`): offers only.
    pub late: bool,
}

/// `source` with `fs_main`'s depth declared conservative
/// ([`crate::pass::conservative_draw_source`]).
pub(crate) fn conservative(source: &str) -> String {
    debug_assert_eq!(
        helio_core::depth::NEARER_EQUAL,
        wgpu::CompareFunction::GreaterEqual
    );
    // A checkout may have CRLF line endings, which the pattern below would miss.
    // The declaration takes a line of its own: a line of the file that Rust
    // rewrites has no place for an edit made next to it while it runs.
    source.replace("\r\n", "\n").replacen(
        "@fragment\nfn fs_main(",
        "@fragment\n@early_depth_test(less_equal)\nfn fs_main(",
        1,
    )
}

impl ImpostorDraw {
    /// Storage buffers the fragment stage binds: the instances' and the atlas's.
    pub const FRAGMENT_STORAGE_BUFFERS: u32 = 6;
    /// Sampled textures it binds: the atlas's.
    pub const FRAGMENT_TEXTURES: u32 = crate::MAPS as u32;

    pub fn new(
        device: &wgpu::Device,
        program: Program<'_>,
        view: helio_core::view::ViewDescription,
        switch: helio_mesh_api::ImpostorSwitch,
        march: crate::ImpostorMarch,
    ) -> Self {
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(program.label),
            entries: &[
                buffer_entry(0, vf, read),
                buffer_entry(1, vf, wgpu::BufferBindingType::Uniform),
                buffer_entry(2, vf, read),
                buffer_entry(3, wgpu::ShaderStages::VERTEX, read),
                buffer_entry(4, vf, read),
                buffer_entry(5, wgpu::ShaderStages::FRAGMENT, read),
            ],
        });
        let atlas = atlas_layout(device);
        let early_depth = device
            .features()
            .contains(wgpu::Features::SHADER_EARLY_DEPTH_TEST);
        let early_source = early_depth.then(|| conservative(program.source));
        let module = helio_core::shader::module_with(
            device,
            program.label,
            early_source.as_deref().unwrap_or(program.source),
            program.snippets,
        );
        let mut groups = vec![Some(&layout), Some(&atlas)];
        groups.extend(program.groups.iter().map(|&group| Some(group)));
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(program.label),
            bind_group_layouts: &groups,
            immediate_size: 0,
        });
        let mut constants = vec![(
            helio_frame_api::view::CLIP_CONSTANT,
            f64::from(u8::from(view.clipped)),
        )];
        constants.extend(march.constants());
        constants.push((
            "IMPOSTOR_CONSERVATIVE_DEPTH",
            f64::from(u8::from(early_depth)),
        ));
        let make = |layout: &wgpu::PipelineLayout,
                    entry: &str,
                    cull_mode: Option<wgpu::Face>,
                    vertex: &[(&str, f64)]| {
            helio_core::shader::create_render_pipeline_deferred(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some(program.label),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some(entry),
                        compilation_options: wgpu::PipelineCompilationOptions {
                            constants: vertex,
                            ..Default::default()
                        },
                        buffers: &[Some(helio_mesh_api::DRAW_SLOT_LAYOUT)],
                    },
                    primitive: wgpu::PrimitiveState {
                        front_face: view.front_face(),
                        cull_mode,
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
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs_main"),
                        compilation_options: wgpu::PipelineCompilationOptions {
                            constants: &constants,
                            ..Default::default()
                        },
                        targets: program.targets,
                    }),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        let near = make(&pipeline_layout, "vs_main", Some(wgpu::Face::Back), &[]);
        let far = make(&pipeline_layout, "vs_far", None, &[]);
        let hexagon = make(
            &pipeline_layout,
            "vs_far",
            None,
            &[("IMPOSTOR_FAR_HEXAGON", 1.0)],
        );
        let hull = (program.near_hull && program.groups.is_empty()).then(|| {
            let hulls = hull_layout(device);
            let with_hulls = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(program.label),
                bind_group_layouts: &[Some(&layout), Some(&atlas), Some(&hulls)],
                immediate_size: 0,
            });
            // The vertex stage picks the level and the views with the march's constants.
            let mut vertex = constants.clone();
            vertex.push((
                "IMPOSTOR_HULL_FRONT_CW",
                f64::from(u8::from(view.front_face() == wgpu::FrontFace::Cw)),
            ));
            (
                make(&with_hulls, "vs_hull", Some(wgpu::Face::Back), &vertex),
                hulls,
            )
        });
        Self {
            label: program.label,
            layout,
            near,
            far,
            hexagon,
            hull,
            globals: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Impostor Globals"),
                size: std::mem::size_of::<Globals>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            draw_slots: Default::default(),
            switch,
            sources: Default::default(),
            late: false,
        }
    }

    /// Whether the near proxies are the atlases' near hulls.
    pub fn near_hull(&self) -> bool {
        self.hull.is_some()
    }

    /// Without an atlas of a mesh, nor an instance another plugin offers.
    pub fn draws_nothing(&self, runtime: &ImpostorRuntime) -> bool {
        let own = !self.late && self.switch.size.0 > 0.0 && runtime.any();
        !own && self.offered().is_empty()
    }

    /// What other plugins offer this frame: their instances and lists in place
    /// of the batch's, the same bindings otherwise.
    pub fn offered(&self) -> Vec<ImpostorSourceBuffers> {
        let sources = self.sources.sources();
        let offers = sources.iter().filter_map(|source| source.buffers());
        offers.filter(|offer| offer.slots > 0).collect()
    }

    /// Call from the drawer's `prepare`.
    pub fn prepare(&self, ctx: &PrepareContext, runtime: &ImpostorRuntime) {
        let globals = Globals::new(ctx, runtime, self.switch);
        ctx.queue
            .write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
    }

    /// Draws the batch's instances and `offered` into the open pass, with the
    /// program's own groups `bound`, or with `debug`'s program (and the frame
    /// statistics it counts into).
    pub fn record(
        &mut self,
        ctx: &mut PassContext,
        instances: &Instances,
        offered: &[ImpostorSourceBuffers],
        bound: &[wgpu::BindGroup],
        debug: Option<(&DrawDebugKit, &wgpu::Buffer)>,
    ) {
        let draws: &Draws = &lock(&instances.shared);
        let (Some(args), Some(visible)) = (draws.args.as_ref(), draws.visible.as_ref()) else {
            return;
        };
        if draws.slots == 0 || (self.late && offered.is_empty()) {
            return;
        }
        let mut buffers = vec![
            ctx.camera,
            &self.globals,
            &instances.batch.instances,
            visible,
            &instances.coords,
            &instances.coords_prev,
        ];
        let (layout, near, far, hexagon, hull) = match debug {
            Some((kit, stats)) => {
                buffers.extend([&kit.params, stats]);
                (
                    &kit.layout,
                    Pipeline::Debug(&kit.pipeline),
                    Pipeline::Debug(&kit.far_pipeline),
                    Pipeline::Debug(&kit.hexagon_pipeline),
                    kit.hull_pipeline.as_ref().map(Pipeline::Debug),
                )
            }
            None => (
                &self.layout,
                Pipeline::Own(&self.near),
                Pipeline::Own(&self.far),
                Pipeline::Own(&self.hexagon),
                self.hull.as_ref().map(|(hull, _)| Pipeline::Own(hull)),
            ),
        };
        // The near draws with hulls: their pipeline and layout of group 2. The debug
        // program counts and paints what they launch.
        let hull = hull.zip(self.hull.as_ref().map(|(_, layout)| layout));
        let group = bind(ctx.device, self.label, layout, &buffers);
        let offered_groups: Vec<wgpu::BindGroup> = offered
            .iter()
            .map(|offer| {
                let mut buffers = buffers.clone();
                buffers[2] = &offer.instances;
                buffers[3] = &offer.visible;
                bind(ctx.device, self.label, layout, &buffers)
            })
            .collect();
        let rows = offered
            .iter()
            .map(|offer| (offer.visible.size() / 4) as u32)
            .fold((visible.size() / 4) as u32, u32::max);
        let slots = self.draw_slots.buffer(ctx.device, rows);
        // Each slot's hulls, once built; the box draws until then.
        let hull_groups: Vec<Option<&wgpu::BindGroup>> = (0..draws.slots)
            .map(|slot| {
                let (_, layout) = hull?;
                draws.atlas(slot)?.hull_group(ctx.device, layout)
            })
            .collect();
        let near_of = |slot: u32| match (hull, hull_groups[slot as usize]) {
            (Some((hull, _)), Some(group)) => (hull.get(), Some(group)),
            _ => (near.get(), None),
        };
        let Some(mut pass) = ctx.render_cmds() else {
            return;
        };
        for (index, group) in (2..).zip(bound) {
            pass.set_bind_group(index, group, &[]);
        }
        pass.set_bind_group(0, &group, &[]);
        pass.set_vertex_buffer(0, slots.slice(..));
        for slot in 0..draws.slots {
            if self.late {
                break;
            }
            if let Some(atlas) = draws.atlas(slot) {
                let (pipeline, hulls) = near_of(slot);
                pass.set_pipeline(pipeline);
                if let Some(hulls) = hulls {
                    pass.set_bind_group(2, hulls, &[]);
                }
                pass.set_bind_group(1, atlas.bind_group(), &[]);
                pass.draw_indirect(args, u64::from(slot) * ARGS_BYTES);
            }
        }
        let far = if self.sources.far_hexagon() {
            hexagon
        } else {
            far
        };
        for (offer, group) in offered.iter().zip(&offered_groups) {
            pass.set_bind_group(0, group, &[]);
            // Nearest band first: what it covers rejects the proxies behind it before their
            // atlas is marched. A slot's atlas is bound again for each band.
            for band in 0..offer.bands.clamp(1, helio_mesh_api::IMPOSTOR_MAX_BANDS) {
                let is_far = band >= offer.near_bands;
                if is_far {
                    pass.set_pipeline(far.get());
                }
                for slot in 0..offer.slots.min(draws.slots) {
                    if let Some(atlas) = draws.atlas(slot) {
                        if !is_far {
                            let (pipeline, hulls) = near_of(slot);
                            pass.set_pipeline(pipeline);
                            if let Some(hulls) = hulls {
                                pass.set_bind_group(2, hulls, &[]);
                            }
                        }
                        pass.set_bind_group(1, atlas.bind_group(), &[]);
                        let draw = u64::from(band) * u64::from(helio_mesh_api::IMPOSTOR_MAX_SLOTS)
                            + u64::from(slot);
                        pass.draw_indirect(&offer.args, draw * ARGS_BYTES);
                    }
                }
            }
        }
    }
}
