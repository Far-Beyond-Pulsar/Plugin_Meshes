//! Pure mesh shadow caster drawer for `Phase::ShadowCasters`.
//!
//! Draws static, dynamic, proxy, source, cluster, spread-slice, and transmissive
//! mesh casters into the shadow atlas targets published by `lights`'s
//! `ShadowAtlasPass` (`helio_light_api::SHADOW_ATLAS_TARGET`) with
//! `LoadOp::Load`. Owns no atlas textures, samplers, page clears, or retire
//! dispatches.

mod caster_cull;
pub mod feature;
mod sun_pages;
mod transmittance;
pub use feature::ShadowDrawers;
pub use transmittance::TRANSMITTANCE_FORMAT;

use std::sync::{Arc, Mutex};

use helio_core::frame_values::COORDINATE_SPACES;
use helio_core::graph::ports::{Buffer, Contract, Io, Port, PortDecl, Ports, Value};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_light_api::{
    ShadowAtlasControl, ShadowAtlasFrameData, ShadowDirtyBuffers, ShadowFaceMode,
    ShadowMatricesFrameData, MAX_SHADOW_FACES, MOVABLE_COUNTS_REGION, SHADOW_ATLAS_TARGET,
    SHADOW_DIRTY, SHADOW_VIEWS, STATIC_COUNTS_REGION, TRANSMISSIVE_COUNTS_REGION,
};
use helio_mesh_api::ObjectBatchFrameData;
use helio_pass_gbuffer::depth_material::DepthMaterialPorts;

const FACE_BUF_STRIDE: u64 = 256;
/// Bytes of a face's row of the shadow views.
const MATRIX_ROW_BYTES: u64 = std::mem::size_of::<helio_light_api::GpuShadowMatrix>() as u64;
/// Words of the object batch's draw counts: live static and movable casters.
const LIVE_STATIC: u32 = 1;
const LIVE_MOVABLE: u32 = 2;
const FACE_REGIONS: usize = 3;
const FACE_REGION_GATES: [u32; FACE_REGIONS] = [0, 1, 2];

fn face_idx_offset(face: usize, static_dirty: bool, static_layer: bool) -> u32 {
    let region = if static_dirty {
        0
    } else if static_layer {
        2
    } else {
        1
    };
    ((region * MAX_SHADOW_FACES + face) as u64 * FACE_BUF_STRIDE) as u32
}

fn face_count_offset(region: usize, face: usize) -> u64 {
    (region * MAX_SHADOW_FACES + face) as u64 * 4
}

/// The sources' job for a visited face: only the sun's faces take their casters
/// ([`helio_mesh_api::ShadowCasterSource`]), and a lamp's would use up the
/// places. A sun face is asked for whenever its static layer is open: the GPU
/// marks a moved cascade this frame, which the CPU's `pending_bits` only shows
/// frames later, when it was cleared without these casters. The gate skips a
/// clean face.
fn source_job(
    svc: &helio_light_api::ShadowFaceService,
    resident: &helio_light_api::ShadowResident,
) -> Option<helio_mesh_api::ShadowSourceJob> {
    let listed =
        svc.mode == ShadowFaceMode::InPlace && resident.light_type == 0 && resident.flags & 16 == 0;
    listed.then(|| helio_mesh_api::ShadowSourceJob {
        face: svc.face as u32,
        gate: if svc.static_dirty {
            0
        } else {
            FACE_REGION_GATES[2]
        },
    })
}

#[derive(Default)]
struct Scratch {
    cull: Vec<(usize, u32, u64)>,
    proxies: Vec<(helio_mesh_api::ShadowProxyFace, [u32; 3])>,
    source_jobs: Vec<helio_mesh_api::ShadowSourceJob>,
}

/// The caster program's geometry (`shadow.wgsl`) with the lights' shadow
/// views (`//!use shadow_atlas`: `LightMatrix`) resolved, ahead of the depth
/// materials (`DepthMaterialBindings::shader_source`).
pub fn caster_geometry() -> String {
    helio_core::shader::resolve_with(
        include_str!("../shaders/shadow.wgsl"),
        &[
            helio_light_api::SHADOW_ATLAS_SNIPPET,
            helio_mesh_api::DRAW_ROWS_SNIPPET,
            helio_mesh_api::SKINNING_SNIPPET,
            helio_frame_api::rays::stream::SNIPPET,
            helio_mesh_api::SHADOW_PAGES_SNIPPET,
        ],
    )
    .into_owned()
}

/// The faces the drawer's static caster cull gave a region last frame, in
/// region order, and the buffer of how many draws each region kept (one `u32`
/// a face).
#[derive(Clone, Default)]
pub struct CasterCullReport(Arc<Mutex<Option<(Vec<usize>, wgpu::Buffer)>>>);

impl CasterCullReport {
    /// `None` on a device without indirect draw counts, and before the first cull.
    pub fn last(&self) -> Option<(Vec<usize>, wgpu::Buffer)> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn set(&self, faces: &[usize], counts: &wgpu::Buffer) {
        let mut last = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match last.as_mut() {
            Some((held, buffer)) => {
                held.clear();
                held.extend_from_slice(faces);
                if buffer != counts {
                    *buffer = counts.clone();
                }
            }
            None => *last = Some((faces.to_vec(), counts.clone())),
        }
    }
}

/// The report the mesh shadow drawer offers (`graph.offered(CASTER_CULL)`).
pub const CASTER_CULL: Contract<Value<CasterCullReport>> =
    Contract::<Value<CasterCullReport>>::value("mesh_caster_cull", "helio.meshes.caster_cull");

/// The drawer's ports.
#[derive(Clone, Copy)]
pub struct MeshShadowPorts {
    batch: Port<Value<ObjectBatchFrameData>>,
    views: Port<Value<ShadowMatricesFrameData>>,
    target: Port<Value<ShadowAtlasFrameData>>,
    materials: DepthMaterialPorts,
    /// The material rows the translucent casters are tinted with (the same
    /// rows [`DepthMaterialPorts`] reads).
    material_rows: Port<Buffer>,
    spaces: Port<Buffer>,
    vertices: Port<Buffer>,
    indices: Port<Buffer>,
    pool_vertices: Port<Buffer>,
    skin: Port<Buffer>,
    skin_rows: Port<Buffer>,
    /// The representation rows: absent, no caster has a proxy.
    representation: Port<Buffer>,
    /// The virtualised instances, their object rows and their poses, for the
    /// casters drawn from clusters.
    vg_instances: Port<Buffer>,
    objects: Port<Buffer>,
    poses: Port<Buffer>,
    caster_cull: Port<Value<CasterCullReport>>,
    /// The lights' directional lights, for the sun's pages.
    directional: Port<Buffer>,
}

impl Ports for MeshShadowPorts {
    fn declare(io: &mut Io) -> Self {
        // Orders the drawer after the stale-face marking; its buffers are the
        // shared dirty buffers.
        io.optional("shadow_dirty", SHADOW_DIRTY);
        Self {
            batch: io.read("object_batch", helio_mesh_api::OBJECT_BATCH),
            views: io.read("shadow_views", SHADOW_VIEWS),
            target: io.read("shadow_atlas_target", SHADOW_ATLAS_TARGET),
            materials: DepthMaterialPorts::declare(io),
            material_rows: io.scene(helio_mats::MATERIALS),
            spaces: io.host(COORDINATE_SPACES.name, COORDINATE_SPACES),
            vertices: io.scene(helio_mesh_api::MESH_VERTICES),
            indices: io.scene(helio_mesh_api::MESH_INDICES),
            pool_vertices: io.scene(helio_mesh_api::MESH_POOL_VERTICES),
            skin: io.scene(helio_mesh_api::SKIN_CACHE),
            skin_rows: io.scene(helio_mesh_api::SKIN_CACHE_ROWS),
            representation: io.scene(helio_mesh_api::CLASSIC_SUPPRESSED),
            vg_instances: io.scene(helio_mesh_api::VG_INSTANCE_ROWS),
            objects: io.scene(helio_mesh_api::STATIC_OBJECTS),
            poses: io.scene(helio_mesh_api::SKIN_POSES),
            caster_cull: io.offer("caster_cull_report", CASTER_CULL),
            directional: io.scene(helio_light_api::DIRECTIONAL_LIGHTS_ROW),
        }
    }
}

/// Draws mesh shadow casters into the lights plugin's shadow atlas targets.
pub struct MeshShadowDrawer {
    decls: Vec<PortDecl>,
    ports: MeshShadowPorts,
    report: CasterCullReport,
    depth_materials: helio_pass_gbuffer::depth_material::DepthMaterialBindings,
    pipeline: helio_core::shader::DeferredRender,
    transmittance: transmittance::TransmittanceDrawer,
    bgl_0: wgpu::BindGroupLayout,
    face_idx_buf: wgpu::Buffer,

    bg_0: Option<wgpu::BindGroup>,
    bg_0_key: Option<[wgpu::Buffer; 7]>,
    /// The matrices each serviced face's moving layer is drawn with this frame,
    /// copied from the views its mode names ([`ShadowFaceMode`]).
    drawn_matrices: wgpu::Buffer,
    bg_drawn: Option<wgpu::BindGroup>,
    bg_spread: Option<wgpu::BindGroup>,

    dirty_buffers: ShadowDirtyBuffers,
    control: ShadowAtlasControl,
    supports_multi_draw_count: bool,
    draw_slots: helio_mesh_api::DrawSlots,
    /// Bound as the instance rows, object rows and caster marks of a cluster draw that holds only
    /// published casters (zero: no live row, no mark).
    no_cluster_rows: wgpu::Buffer,

    caster_cull: Option<caster_cull::CasterCull>,
    movable_cull: Option<caster_cull::CasterCull>,
    spread_cull: Option<caster_cull::CasterCull>,
    triangles: Vec<u64>,
    proxies: helio_mesh_api::ShadowProxies,
    proxy_key: Option<(helio_mesh_api::ShadowProxyState, [u32; 3], u64)>,
    sources_cast: bool,
    scratch: Scratch,
    /// The sun's pages, where the graph reads the sun from shadow maps.
    sun_pages: Option<(sun_pages::SunPageFiller, Option<caster_cull::CasterCull>)>,
}

impl MeshShadowDrawer {
    pub fn with_proxies(mut self, proxies: helio_mesh_api::ShadowProxies) -> Self {
        self.proxies = proxies;
        self
    }

    /// Draws the static casters into the sun's pages of `slot` too, while none of
    /// `sets` casts: their drawer reaches the cascades alone.
    pub fn with_sun_pages(
        mut self,
        device: &wgpu::Device,
        slot: helio_light_api::SunPagesSlot,
        sets: Option<helio_mesh_api::MeshSetLink>,
    ) -> Self {
        let culls = self.caster_cull.is_some();
        let cull =
            culls.then(|| caster_cull::CasterCull::new(device, caster_cull::CULL_REGIONS, false));
        let filler = sun_pages::SunPageFiller::new(device, slot, sets);
        self.sun_pages = Some((filler, cull));
        self
    }

    pub fn new(
        device: &wgpu::Device,
        dirty_buffers: ShadowDirtyBuffers,
        control: ShadowAtlasControl,
    ) -> Self {
        let depth_materials =
            helio_pass_gbuffer::depth_material::DepthMaterialBindings::new(device);
        let source = depth_materials.shader_source(&caster_geometry());
        let shader = helio_core::shader::module(device, "MeshShadow cutout", &source);

        let ro_storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl_0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("MeshShadow BGL 0"),
            entries: &[
                ro_storage(0),
                ro_storage(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: None,
                    },
                    count: None,
                },
                ro_storage(3),
                ro_storage(4),
                ro_storage(5),
                ro_storage(6),
                ro_storage(7),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("MeshShadow PL"),
            bind_group_layouts: &[Some(&bgl_0), Some(&depth_materials.layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("MeshShadow Pipeline"),
                layout: Some(&pipeline_layout),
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
                        Some(helio_mesh_api::DRAW_VERTEX_LAYOUT),
                    ],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );

        let mut face_idx_data =
            vec![0u8; FACE_REGIONS * MAX_SHADOW_FACES * FACE_BUF_STRIDE as usize];
        for (region, &gate) in FACE_REGION_GATES.iter().enumerate() {
            for face in 0..MAX_SHADOW_FACES {
                let offset = (region * MAX_SHADOW_FACES + face) * FACE_BUF_STRIDE as usize;
                face_idx_data[offset..offset + 4].copy_from_slice(&(face as u32).to_le_bytes());
                face_idx_data[offset + 4..offset + 8].copy_from_slice(&gate.to_le_bytes());
            }
        }
        let face_idx_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("MeshShadow/FaceIndices"),
                contents: &face_idx_data,
                usage: wgpu::BufferUsages::UNIFORM,
            },
        );

        let transmittance = transmittance::TransmittanceDrawer::new(device, &bgl_0);
        let supports_multi_draw_count = device
            .features()
            .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT);
        let culls = supports_multi_draw_count
            && device.limits().max_storage_buffers_per_shader_stage >= caster_cull::STORAGE_BUFFERS;
        let cull =
            |faces, measures| culls.then(|| caster_cull::CasterCull::new(device, faces, measures));
        let caster_cull = cull(MAX_SHADOW_FACES, true);
        // The budget schedules static layers: what moves is drawn every frame.
        let movable_cull = cull(MAX_SHADOW_FACES, false);
        let spread_cull = cull(1, true);
        let drawn_matrices = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("MeshShadow/DrawnMatrices"),
            size: MAX_SHADOW_FACES as u64 * MATRIX_ROW_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (decls, ports) = MeshShadowPorts::declared(Vec::new());
        Self {
            decls,
            ports,
            report: CasterCullReport::default(),
            depth_materials,
            pipeline,
            transmittance,
            bgl_0,
            face_idx_buf,
            bg_0: None,
            bg_0_key: None,
            drawn_matrices,
            bg_drawn: None,
            bg_spread: None,
            dirty_buffers,
            control,
            supports_multi_draw_count,
            draw_slots: helio_mesh_api::DrawSlots::default(),
            no_cluster_rows: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("MeshShadow/NoClusterRows"),
                size: 256,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            caster_cull,
            movable_cull,
            spread_cull,
            triangles: vec![0; MAX_SHADOW_FACES],
            proxies: helio_mesh_api::ShadowProxies::default(),
            proxy_key: None,
            sources_cast: false,
            scratch: Scratch::default(),
            sun_pages: None,
        }
    }
}

/// The buffers every caster draw reads.
struct MeshBuffers<'a> {
    vertices: &'a wgpu::Buffer,
    indices: &'a wgpu::Buffer,
    slots: &'a wgpu::Buffer,
    numbers: &'a wgpu::Buffer,
}

impl MeshShadowDrawer {
    /// The caster program's bind group for faces whose matrices are `matrices`.
    fn face_group(
        &self,
        device: &wgpu::Device,
        matrices: &wgpu::Buffer,
        instances: &wgpu::Buffer,
        spaces: &wgpu::Buffer,
        skin: &wgpu::Buffer,
        skin_rows: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let face = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.face_idx_buf,
            offset: 0,
            size: std::num::NonZeroU64::new(16),
        });
        let entries = [
            matrices.as_entire_binding(),
            instances.as_entire_binding(),
            face,
            spaces.as_entire_binding(),
            self.dirty_buffers.face_dirty.as_entire_binding(),
            skin.as_entire_binding(),
            skin_rows.as_entire_binding(),
            self.dirty_buffers.face_pages.as_entire_binding(),
        ];
        let entries: Vec<_> = entries
            .into_iter()
            .enumerate()
            .map(|(binding, resource)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource,
            })
            .collect();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("MeshShadow tiles"),
            layout: &self.bgl_0,
            entries: &entries,
        })
    }

    /// The static casters into the pages of the sun planned this frame
    /// ([`sun_pages`]).
    fn draw_sun_pages(
        &mut self,
        ctx: &mut PassContext,
        batch: &ObjectBatchFrameData,
        spaces: &wgpu::Buffer,
        mesh: &MeshBuffers<'_>,
    ) {
        let Some((mut filler, mut cull)) = self.sun_pages.take() else {
            return;
        };
        if let Some(directional) = ctx.rows(self.ports.directional) {
            helio_core::cpu_scope!("MeshShadow: sun pages");
            let mut cmds = ctx.graphics_cmds();
            let views = filler.plan(
                ctx,
                &mut cmds,
                sun_pages::SunPageFrame {
                    batch,
                    directional: &directional.buffer,
                    sources: !self.proxies.sources().is_empty(),
                },
            );
            if let Some(layer) = filler.layer().filter(|_| !views.is_empty()) {
                ctx.begin_gpu_scope(&mut cmds, "MeshShadow: sun pages");
                self.draw_views(
                    ctx, &mut cmds, batch, spaces, mesh, &filler, &mut cull, &views, &layer,
                );
                ctx.end_gpu_scope(&mut cmds, "MeshShadow: sun pages");
            }
            filler.finish(ctx, &mut cmds);
        }
        self.sun_pages = Some((filler, cull));
    }

    #[expect(clippy::too_many_arguments)] // one frame's inputs of one private step
    fn draw_views(
        &self,
        ctx: &mut PassContext,
        cmds: &mut helio_core::CommandRecorder,
        batch: &ObjectBatchFrameData,
        spaces: &wgpu::Buffer,
        mesh: &MeshBuffers<'_>,
        filler: &sun_pages::SunPageFiller,
        cull: &mut Option<caster_cull::CasterCull>,
        views: &[helio_light_api::SunPageDraw],
        layer: &wgpu::TextureView,
    ) {
        if let Some(cull) = cull.as_mut() {
            cull.proxies(None);
            cull.prepare(
                ctx,
                caster_cull::CullInputs {
                    shadow_matrices: filler.matrices(),
                    instances: &batch.instances,
                    coordinate_spaces: spaces,
                    casters: &batch.shadow_static_indirect,
                    batch_counts: &batch.draw_counts_gpu,
                    face_dirty: &self.dirty_buffers.face_dirty,
                    face_pages: &self.dirty_buffers.face_pages,
                    camera: ctx.camera,
                    representation: None,
                    display_height: ctx.display[1],
                    min_texels: 0.0,
                    live: LIVE_STATIC,
                    cluster_rows: 0,
                },
                (0..views.len()).map(|face| caster_cull::CullFace {
                    face,
                    gate: 0,
                    slice: (0, 1),
                }),
            );
            cull.record(ctx.device, cmds);
        }
        let group = self.face_group(
            ctx.device,
            filler.matrices(),
            &batch.instances,
            spaces,
            &ctx.buffer(self.ports.skin),
            &ctx.buffer(self.ports.skin_rows),
        );
        let (max_draws, count) = batch.shadow_static_draws();
        for (face, view) in views.iter().enumerate() {
            {
                let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("MeshShadow: sun page view"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: filler.drawn(),
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &group, &[face_idx_offset(face, true, true)]);
                pass.set_bind_group(1, self.depth_materials.group.as_ref().unwrap(), &[]);
                pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                pass.set_vertex_buffer(1, mesh.slots.slice(..));
                pass.set_vertex_buffer(2, mesh.numbers.slice(..));
                pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                match cull.as_ref().and_then(|cull| cull.list(face)) {
                    Some(list) => helio_mesh_api::multi_draw_indexed_indirect(
                        &mut pass,
                        list.indirect,
                        list.first,
                        list.capacity,
                        Some(list.count),
                    ),
                    None => helio_mesh_api::multi_draw_indexed_indirect(
                        &mut pass,
                        &batch.shadow_static_indirect,
                        0,
                        max_draws,
                        count,
                    ),
                }
            }
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("MeshShadow: sun page resolve"),
                timestamp_writes: None,
            });
            filler
                .resolve()
                .record(ctx.device, &mut pass, view, filler.drawn(), layer);
        }
    }
}

impl RenderPass for MeshShadowDrawer {
    fn name(&self) -> &'static str {
        "MeshShadow"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn offer(&self, ports: &mut PassIo<'_>) {
        ports.publish(self.ports.caster_cull, self.report.clone());
    }

    fn prepare(&mut self, _ctx: &PrepareContext) -> HelioResult<()> {
        helio_core::cpu_scope!("MeshShadow: prepare");
        let prev = self.triangles.clone();
        if let Some(cull) = self.caster_cull.as_mut() {
            cull.measured(&mut self.triangles);
        }
        if let Some(cull) = self.spread_cull.as_mut() {
            cull.measured(&mut self.triangles);
        }
        for (face, (&old, &new)) in prev.iter().zip(&self.triangles).enumerate() {
            if old != new {
                self.control.set_face_triangles(face, new);
            }
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        helio_core::cpu_scope!("MeshShadow: execute");
        if let Some(stats) = ctx.stats() {
            let casters = self
                .caster_cull
                .as_ref()
                .map_or(0, |cull| cull.proxy_casters)
                + self
                    .spread_cull
                    .as_ref()
                    .map_or(0, |cull| cull.proxy_casters);
            stats.add_named(helio_mesh_api::stats::IMPOSTOR_SHADOW_CASTERS, casters);
        }
        if self.depth_materials.update(ctx, &self.ports.materials) {
            self.control.notify_textures_changed();
        }
        if self.depth_materials.group.is_none() {
            return Ok(());
        }
        let atlas = ctx.value(self.ports.target);
        let batch = ctx.value(self.ports.batch);
        let data = ctx.value(self.ports.views);
        let Some(residency) = data.residency.as_deref() else {
            return Ok(());
        };
        let spaces = ctx.buffer(self.ports.spaces);
        let (Some(vertices), Some(indices)) =
            (ctx.rows(self.ports.vertices), ctx.rows(self.ports.indices))
        else {
            return Ok(());
        };

        let desired = data
            .desired_matrices
            .as_ref()
            .unwrap_or(&data.shadow_matrices);
        let spread_mat_buf = atlas.spread_matrices.as_ref().unwrap_or(desired);
        let key = [
            desired.clone(),
            batch.instances.clone(),
            spaces.clone(),
            ctx.buffer(self.ports.skin),
            ctx.buffer(self.ports.skin_rows),
            self.drawn_matrices.clone(),
            spread_mat_buf.clone(),
        ];
        if self.bg_0_key.as_ref() != Some(&key) {
            let tiles = |matrices: &wgpu::Buffer| {
                self.face_group(
                    ctx.device,
                    matrices,
                    &batch.instances,
                    &spaces,
                    &key[3],
                    &key[4],
                )
            };
            let desired_group = tiles(desired);
            let drawn_group = tiles(&self.drawn_matrices);
            let spread_group = atlas.spread_matrices.as_ref().map(tiles);
            self.bg_0 = Some(desired_group);
            self.bg_drawn = Some(drawn_group);
            self.bg_spread = spread_group;
            self.bg_0_key = Some(key);
        }

        let proxy_drawer = self.proxies.drawer();
        // An owner's cluster casters are asked for only while they can be drawn.
        let clusters_ready = self
            .proxies
            .clusters()
            .is_some_and(|clusters| clusters.ready());
        let cluster_source = self
            .proxies
            .cluster_source()
            .filter(|_| clusters_ready && self.caster_cull.is_some());
        let representation = ctx.rows(self.ports.representation);
        // Casters drawn from their clusters: with the rows of the virtualised
        // instances, their owner, and a cull to choose them.
        let clusters = self
            .proxies
            .clusters()
            .filter(|_| self.caster_cull.is_some());
        let cluster_rows = ctx
            .rows(self.ports.vg_instances)
            .zip(ctx.rows(self.ports.objects))
            .filter(|_| clusters_ready);
        let cluster_object_rows = representation
            .as_ref()
            .filter(|_| cluster_rows.is_some())
            .map_or(0, |rows| (rows.buffer.size() / 4) as u32);
        if let Some(clusters) = &clusters {
            clusters.stale_faces(&mut |face| self.control.redraw_static(face));
        }
        if let Some(cull) = self.caster_cull.as_mut() {
            let state = cull.proxies(proxy_drawer.as_deref().filter(|_| representation.is_some()));
            self.sources_cast = state.switch_size.0 > 0.0;
            let camera = &ctx.camera_data.proj;
            let view = if state.switch_size.0 > 0.0 {
                [camera[5].to_bits(), camera[15].to_bits(), ctx.display[1]]
            } else {
                [0; 3]
            };
            let casters_revision = self
                .proxies
                .sources()
                .iter()
                .fold(0u64, |all, source| all.rotate_left(7) ^ source.revision())
                .rotate_left(7)
                ^ clusters.as_ref().map_or(0, |clusters| clusters.revision())
                ^ cluster_source
                    .as_ref()
                    .map_or(0, |source| source.revision().rotate_left(23));
            if self
                .proxy_key
                .replace((state, view, casters_revision))
                .is_some_and(|held| held != (state, view, casters_revision))
            {
                self.control.invalidate_static();
            }
        }
        if let Some(cull) = self.spread_cull.as_mut() {
            cull.proxies(proxy_drawer.as_deref().filter(|_| representation.is_some()));
        }

        let slots = self
            .draw_slots
            .buffer(
                ctx.device,
                helio_mesh_api::DrawSlots::len_of(
                    batch.instances.size(),
                    helio_mesh_api::draw_slots::INSTANCE_BYTES,
                ),
            )
            .clone();
        let numbers = helio_mesh_api::draw_vertices(
            ctx.rows(self.ports.pool_vertices)
                .map(|handle| handle.buffer)
                .as_ref(),
            &slots,
        )
        .clone();
        let mesh = MeshBuffers {
            vertices: &vertices.buffer,
            indices: &indices.buffer,
            slots: &slots,
            numbers: &numbers,
        };
        self.draw_sun_pages(ctx, &batch, &spaces, &mesh);

        let selected: &[_] = &atlas.selected;
        let serviced = selected.len() as u32;
        if serviced == 0 && atlas.spread.is_none() {
            return Ok(());
        }
        let bg = self.bg_0.as_ref().unwrap();
        let bg_drawn = self.bg_drawn.as_ref().unwrap();
        let static_bit = FACE_REGION_GATES[2];

        let mut cmds = ctx.graphics_cmds();
        for svc in selected {
            let matrices = match svc.mode {
                ShadowFaceMode::InPlace => desired,
                // Its cached static layer was drawn with this one.
                ShadowFaceMode::Held => &data.shadow_matrices,
                ShadowFaceMode::Swapped => spread_mat_buf,
            };
            let row = svc.face as u64 * MATRIX_ROW_BYTES;
            cmds.copy_buffer_to_buffer(matrices, row, &self.drawn_matrices, row, MATRIX_ROW_BYTES);
        }

        // The sun's static faces an owner's cluster casters go into, and their gates.
        let static_gate = FACE_REGION_GATES[2];
        let mut sun_faces: Vec<(usize, u32, bool)> = Vec::new();
        if cluster_source.is_some() {
            if let Some(spread) = atlas.spread.filter(|s| s.next == 0) {
                if residency.residents[spread.face / 6].light_type == 0 {
                    sun_faces.push((spread.face, 0, true));
                }
            }
            for svc in selected {
                let r = &residency.residents[svc.face / 6];
                if atlas.static_work
                    && svc.mode == ShadowFaceMode::InPlace
                    && r.flags & 16 == 0
                    && r.light_type == 0
                {
                    let gate = if svc.static_dirty { 0 } else { static_gate };
                    sun_faces.push((svc.face, gate, false));
                }
            }
        }
        let published = match cluster_source.as_ref().filter(|_| !sun_faces.is_empty()) {
            Some(source) => {
                let write = |buffer: &wgpu::Buffer, offset: u64, bytes: &[u8]| {
                    ctx.write_buffer(buffer, offset, bytes)
                };
                source.casters(
                    &helio_mesh_api::ShadowSourceFrame {
                        device: ctx.device,
                        shadow_matrices: desired,
                        face_dirty: &self.dirty_buffers.face_dirty,
                        origin: [
                            ctx.world_origin.x as f32,
                            ctx.world_origin.y as f32,
                            ctx.world_origin.z as f32,
                            0.0,
                        ],
                        write: &write,
                        cluster_casters: true,
                    },
                    &mut cmds,
                )
            }
            None => None,
        };

        // Source casters (e.g. stored foliage impostors)
        let sources = if self.sources_cast && proxy_drawer.is_some() {
            self.proxies.sources()
        } else {
            Vec::new()
        };
        let mut source_jobs = std::mem::take(&mut self.scratch.source_jobs);
        source_jobs.clear();
        if !sources.is_empty() {
            let room = |jobs: &Vec<helio_mesh_api::ShadowSourceJob>| {
                jobs.len() < helio_mesh_api::MAX_SOURCE_FACES
            };
            for svc in selected {
                if let Some(job) = source_job(svc, &residency.residents[svc.face / 6])
                    .filter(|_| room(&source_jobs))
                {
                    source_jobs.push(job);
                }
            }
            if let Some(spread) = atlas
                .spread
                .filter(|s| s.next == 0 && residency.residents[s.face / 6].light_type == 0)
            {
                if room(&source_jobs) {
                    source_jobs.push(helio_mesh_api::ShadowSourceJob {
                        face: spread.face as u32,
                        gate: 0,
                    });
                }
            }
            if !source_jobs.is_empty() {
                let write = |buffer: &wgpu::Buffer, offset: u64, bytes: &[u8]| {
                    ctx.write_buffer(buffer, offset, bytes)
                };
                let frame = helio_mesh_api::ShadowSourceFrame {
                    device: ctx.device,
                    shadow_matrices: desired,
                    face_dirty: &self.dirty_buffers.face_dirty,
                    origin: [
                        ctx.world_origin.x as f32,
                        ctx.world_origin.y as f32,
                        ctx.world_origin.z as f32,
                        0.0,
                    ],
                    write: &write,
                    cluster_casters: published.is_some(),
                };
                for source in &sources {
                    source.prepare_faces(&frame, &source_jobs);
                }
            }
        }

        // Static caster culling per serviced face
        if let Some(cull) = self.caster_cull.as_mut() {
            let mut order = std::mem::take(&mut self.scratch.cull);
            order.clear();
            if atlas.static_work && batch.shadow_static_draws().0 > 0 {
                for svc in selected {
                    let r = &residency.residents[svc.face / 6];
                    if r.flags & 16 != 0 || svc.mode != ShadowFaceMode::InPlace {
                        continue;
                    }
                    let pending = atlas.pending_bits[svc.face] & static_bit != 0;
                    let rank = (u64::from(svc.static_dirty) << 41)
                        | (u64::from(pending) << 40)
                        | u64::from(r.tiles[svc.face % 6].size);
                    let gate = if svc.static_dirty { 0 } else { static_bit };
                    order.push((svc.face, gate, rank));
                }
                order.sort_unstable_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));
            }
            cull.prepare(
                ctx,
                caster_cull::CullInputs {
                    shadow_matrices: desired,
                    instances: &batch.instances,
                    coordinate_spaces: &spaces,
                    casters: &batch.shadow_static_indirect,
                    batch_counts: &batch.draw_counts_gpu,
                    face_dirty: &self.dirty_buffers.face_dirty,
                    face_pages: &self.dirty_buffers.face_pages,
                    camera: ctx.camera,
                    representation: representation.as_ref().map(|rows| &rows.buffer),
                    display_height: ctx.display[1],
                    min_texels: data.budget.min_caster_texels,
                    live: LIVE_STATIC,
                    cluster_rows: cluster_object_rows,
                },
                order.iter().map(|&(face, gate, _)| caster_cull::CullFace {
                    face,
                    gate,
                    slice: (0, 1),
                }),
            );
            if !order.is_empty() {
                ctx.begin_gpu_scope(&mut cmds, "MeshShadow: caster cull");
                cull.record(ctx.device, &mut cmds);
                ctx.end_gpu_scope(&mut cmds, "MeshShadow: caster cull");
            }
            self.scratch.cull = order;
            let (faces, counts) = cull.regions();
            self.report.set(faces, counts);
        }

        // Moving casters per serviced face
        if let Some(cull) = self.movable_cull.as_mut() {
            let dynamic_bit = FACE_REGION_GATES[1];
            let mut order = std::mem::take(&mut self.scratch.cull);
            order.clear();
            if batch.shadow_movable_draws().0 > 0 {
                for svc in selected {
                    let r = &residency.residents[svc.face / 6];
                    if r.flags & 32 != 0 {
                        continue;
                    }
                    let pending = atlas.pending_bits[svc.face] & dynamic_bit != 0;
                    let rank = (u64::from(svc.static_dirty) << 41)
                        | (u64::from(pending) << 40)
                        | u64::from(r.tiles[svc.face % 6].size);
                    let gate = if svc.static_dirty { 0 } else { dynamic_bit };
                    order.push((svc.face, gate, rank));
                }
                order.sort_unstable_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));
            }
            cull.prepare(
                ctx,
                caster_cull::CullInputs {
                    shadow_matrices: &self.drawn_matrices,
                    instances: &batch.instances,
                    coordinate_spaces: &spaces,
                    casters: &batch.shadow_movable_indirect,
                    batch_counts: &batch.draw_counts_gpu,
                    face_dirty: &self.dirty_buffers.face_dirty,
                    face_pages: &self.dirty_buffers.face_pages,
                    camera: ctx.camera,
                    // What moves casts its geometry, however small.
                    representation: None,
                    display_height: ctx.display[1],
                    min_texels: 0.0,
                    live: LIVE_MOVABLE,
                    cluster_rows: cluster_object_rows,
                },
                order.iter().map(|&(face, gate, _)| caster_cull::CullFace {
                    face,
                    gate,
                    slice: (0, 1),
                }),
            );
            if !order.is_empty() {
                ctx.begin_gpu_scope(&mut cmds, "MeshShadow: moving caster cull");
                cull.record(ctx.device, &mut cmds);
                ctx.end_gpu_scope(&mut cmds, "MeshShadow: moving caster cull");
            }
            self.scratch.cull = order;
        }

        // Multi-frame spread slice draw into `atlas.spread_back_view`
        if let (
            Some(spread_job),
            Some(back_view),
            Some(spread_matrices),
            Some(spread_cull),
            Some(bg_spread),
        ) = (
            atlas.spread,
            atlas.spread_back_view.as_ref(),
            atlas.spread_matrices.as_ref(),
            self.spread_cull.as_mut(),
            self.bg_spread.as_ref(),
        ) {
            ctx.begin_gpu_scope(&mut cmds, "MeshShadow: static spread");
            let face = spread_job.face;
            let tile = spread_job.tile;
            spread_cull.prepare(
                ctx,
                caster_cull::CullInputs {
                    shadow_matrices: spread_matrices,
                    instances: &batch.instances,
                    coordinate_spaces: &spaces,
                    casters: &batch.shadow_static_indirect,
                    batch_counts: &batch.draw_counts_gpu,
                    face_dirty: &self.dirty_buffers.face_dirty,
                    face_pages: &self.dirty_buffers.face_pages,
                    camera: ctx.camera,
                    representation: representation.as_ref().map(|rows| &rows.buffer),
                    display_height: ctx.display[1],
                    min_texels: data.budget.min_caster_texels,
                    live: LIVE_STATIC,
                    cluster_rows: cluster_object_rows,
                },
                std::iter::once(caster_cull::CullFace {
                    face,
                    gate: 0,
                    slice: (spread_job.next, spread_job.slices),
                }),
            );
            spread_cull.record(ctx.device, &mut cmds);
            let source_lists: Vec<helio_mesh_api::ShadowSourceLists> = match source_jobs
                .iter()
                .position(|job| job.face as usize == face)
                .filter(|_| spread_job.next == 0)
            {
                Some(job) => sources
                    .iter()
                    .filter_map(|source| source.list_face(ctx.device, &mut cmds, job))
                    .collect(),
                None => Vec::new(),
            };
            {
                let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("MeshShadow: static spread"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: back_view,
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
                pass.set_viewport(
                    tile.x as f32,
                    tile.y as f32,
                    tile.size as f32,
                    tile.size as f32,
                    0.0,
                    1.0,
                );
                let offset = face_idx_offset(face, true, true);
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, bg_spread, &[offset]);
                pass.set_bind_group(1, self.depth_materials.group.as_ref().unwrap(), &[]);
                pass.set_vertex_buffer(0, vertices.buffer.slice(..));
                pass.set_vertex_buffer(1, slots.slice(..));
                pass.set_vertex_buffer(2, numbers.slice(..));
                pass.set_index_buffer(indices.buffer.slice(..), wgpu::IndexFormat::Uint32);
                match spread_cull.list(face) {
                    Some(list) => helio_mesh_api::multi_draw_indexed_indirect(
                        &mut pass,
                        list.indirect,
                        list.first,
                        list.capacity,
                        Some(list.count),
                    ),
                    None if spread_job.next == 0 => helio_mesh_api::multi_draw_indexed_indirect(
                        &mut pass,
                        &batch.shadow_static_indirect,
                        0,
                        batch.shadow_static_draws().0,
                        batch.shadow_static_draws().1,
                    ),
                    None => {}
                }
                if let (Some(drawer), Some(lists), Some(proxy)) = (
                    &proxy_drawer,
                    spread_cull.proxy_lists(),
                    spread_cull.proxy_face(face, offset),
                ) {
                    drawer.draw(
                        ctx.device,
                        &mut pass,
                        &helio_mesh_api::ShadowProxyBuffers {
                            shadow_matrices: spread_matrices,
                            instances: &batch.instances,
                            coordinate_spaces: &spaces,
                            face: &self.face_idx_buf,
                            visible: lists.visible,
                            args: lists.args,
                        },
                        &[(proxy, [tile.x, tile.y, tile.size])],
                        lists.slots,
                    );
                }
                if let Some(drawer) = &proxy_drawer {
                    for lists in &source_lists {
                        drawer.draw(
                            ctx.device,
                            &mut pass,
                            &helio_mesh_api::ShadowProxyBuffers {
                                shadow_matrices: desired,
                                instances: &lists.instances,
                                coordinate_spaces: &spaces,
                                face: &self.face_idx_buf,
                                visible: &lists.visible,
                                args: &lists.args,
                            },
                            &[(
                                helio_mesh_api::ShadowProxyFace {
                                    face_offset: offset,
                                    args_offset: 0,
                                },
                                [tile.x, tile.y, tile.size],
                            )],
                            lists.slots,
                        );
                    }
                }
            }
            ctx.end_gpu_scope(&mut cmds, "MeshShadow: static spread");
        }

        // Draw static and dynamic layers with LoadOp::Load (ShadowAtlasPass already cleared pages).
        for is_static in [true, false].into_iter().filter(|&is_static| {
            serviced > 0 && (!is_static || (atlas.static_work && atlas.static_jobs > 0))
        }) {
            let (max_draws, count) = if is_static {
                batch.shadow_static_draws()
            } else {
                batch.shadow_movable_draws()
            };
            if max_draws == 0 && !(is_static && !source_jobs.is_empty()) {
                continue;
            }
            let scope = if is_static {
                "MeshShadow: static layer"
            } else {
                "MeshShadow: dynamic layer"
            };
            helio_core::cpu_scope!(scope);
            ctx.begin_gpu_scope(&mut cmds, scope);
            if max_draws > 0 {
                let view = if is_static {
                    &atlas.static_face_view
                } else {
                    &atlas.dynamic_face_view
                };
                let indirect = if is_static {
                    &batch.shadow_static_indirect
                } else {
                    &batch.shadow_movable_indirect
                };
                let counts_region = if is_static {
                    STATIC_COUNTS_REGION
                } else {
                    MOVABLE_COUNTS_REGION
                };
                let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(scope),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view,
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
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(1, self.depth_materials.group.as_ref().unwrap(), &[]);
                pass.set_vertex_buffer(0, vertices.buffer.slice(..));
                pass.set_vertex_buffer(1, slots.slice(..));
                pass.set_vertex_buffer(2, numbers.slice(..));
                pass.set_index_buffer(indices.buffer.slice(..), wgpu::IndexFormat::Uint32);
                for svc in selected {
                    let r = &residency.residents[svc.face / 6];
                    if r.flags & if is_static { 16 } else { 32 } != 0
                        || (is_static && svc.mode != ShadowFaceMode::InPlace)
                    {
                        continue;
                    }
                    let face_bg = if is_static { bg } else { bg_drawn };
                    let tile = r.tiles[svc.face % 6];
                    pass.set_viewport(
                        tile.x as f32,
                        tile.y as f32,
                        tile.size as f32,
                        tile.size as f32,
                        0.0,
                        1.0,
                    );
                    pass.set_bind_group(
                        0,
                        face_bg,
                        &[face_idx_offset(svc.face, svc.static_dirty, is_static)],
                    );
                    let face_count = if self.supports_multi_draw_count && !svc.static_dirty {
                        Some(helio_mesh_api::GpuDrawCount {
                            buffer: &self.dirty_buffers.face_geom_count,
                            offset: face_count_offset(counts_region, svc.face),
                        })
                    } else {
                        count
                    };
                    let cull = if is_static {
                        &self.caster_cull
                    } else {
                        &self.movable_cull
                    };
                    let culled = cull.as_ref().and_then(|cull| cull.list(svc.face));
                    match culled {
                        Some(list) => helio_mesh_api::multi_draw_indexed_indirect(
                            &mut pass,
                            list.indirect,
                            list.first,
                            list.capacity,
                            Some(list.count),
                        ),
                        None => helio_mesh_api::multi_draw_indexed_indirect(
                            &mut pass, indirect, 0, max_draws, face_count,
                        ),
                    }
                }
                let lists = self
                    .caster_cull
                    .as_ref()
                    .filter(|_| is_static)
                    .and_then(|cull| Some((cull, cull.proxy_lists()?)));
                if let (Some(drawer), Some((cull, lists))) = (&proxy_drawer, lists) {
                    let faces = &mut self.scratch.proxies;
                    faces.clear();
                    faces.extend(selected.iter().filter_map(|svc| {
                        let r = &residency.residents[svc.face / 6];
                        if r.flags & 16 != 0 || svc.mode != ShadowFaceMode::InPlace {
                            return None;
                        }
                        let tile = r.tiles[svc.face % 6];
                        let offset = face_idx_offset(svc.face, svc.static_dirty, true);
                        Some((
                            cull.proxy_face(svc.face, offset)?,
                            [tile.x, tile.y, tile.size],
                        ))
                    }));
                    drawer.draw(
                        ctx.device,
                        &mut pass,
                        &helio_mesh_api::ShadowProxyBuffers {
                            shadow_matrices: desired,
                            instances: &batch.instances,
                            coordinate_spaces: &spaces,
                            face: &self.face_idx_buf,
                            visible: lists.visible,
                            args: lists.args,
                        },
                        faces,
                        lists.slots,
                    );
                }
            }
            if let (true, Some(drawer)) = (is_static, &proxy_drawer) {
                for (job, face, rebuilding) in
                    source_jobs.iter().enumerate().filter_map(|(job, planned)| {
                        let svc = selected.iter().find(|s| s.face == planned.face as usize)?;
                        (svc.mode == ShadowFaceMode::InPlace).then_some((
                            job,
                            svc.face,
                            svc.static_dirty,
                        ))
                    })
                {
                    let tile = residency.residents[face / 6].tiles[face % 6];
                    for source in &sources {
                        let Some(lists) = source.list_face(ctx.device, &mut cmds, job) else {
                            continue;
                        };
                        let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("MeshShadow: source casters"),
                            color_attachments: &[],
                            depth_stencil_attachment: Some(
                                wgpu::RenderPassDepthStencilAttachment {
                                    view: &atlas.static_face_view,
                                    depth_ops: Some(wgpu::Operations {
                                        load: wgpu::LoadOp::Load,
                                        store: wgpu::StoreOp::Store,
                                    }),
                                    stencil_ops: None,
                                },
                            ),
                            timestamp_writes: None,
                            occlusion_query_set: None,
                            multiview_mask: None,
                        });
                        drawer.draw(
                            ctx.device,
                            &mut pass,
                            &helio_mesh_api::ShadowProxyBuffers {
                                shadow_matrices: desired,
                                instances: &lists.instances,
                                coordinate_spaces: &spaces,
                                face: &self.face_idx_buf,
                                visible: &lists.visible,
                                args: &lists.args,
                            },
                            &[(
                                helio_mesh_api::ShadowProxyFace {
                                    face_offset: face_idx_offset(face, rebuilding, true),
                                    args_offset: 0,
                                },
                                [tile.x, tile.y, tile.size],
                            )],
                            lists.slots,
                        );
                    }
                }
            }
            ctx.end_gpu_scope(&mut cmds, scope);
        }

        // Casters drawn from their clusters, into every layer drawn above.
        let cluster_rows = cluster_rows
            .as_ref()
            .map(|(instances, objects)| (&instances.buffer, &objects.buffer))
            // No scene instance is drawn from clusters: the published ones alone.
            .or_else(|| {
                published
                    .as_ref()
                    .map(|_| (&self.no_cluster_rows, &self.no_cluster_rows))
            });
        if let (Some(clusters), Some((instances, objects))) = (&clusters, cluster_rows) {
            let face = |cull: &'_ Option<caster_cull::CasterCull>, face: usize, rebuilt: bool| {
                let (casters, bit) = cull.as_ref()?.cluster_casters(face)?;
                Some((casters.clone(), bit, face, rebuilt))
            };
            let tile_of = |face: usize| {
                let tile = residency.residents[face / 6].tiles[face % 6];
                [tile.x, tile.y, tile.size]
            };
            let mut layers = Vec::new();
            // The dirty bit a face's published casters are gated on; the marked casters are
            // gated already.
            let gate_of = |face: usize| {
                sun_faces
                    .iter()
                    .find(|sun| sun.0 == face)
                    .map_or(0, |sun| sun.1)
            };
            if let (Some(job), Some(view)) = (
                atlas.spread.filter(|job| job.next == 0),
                atlas.spread_back_view.as_ref(),
            ) {
                let tile = [job.tile.x, job.tile.y, job.tile.size];
                layers.extend(
                    face(&self.spread_cull, job.face, true)
                        .map(|f| (f, spread_mat_buf, view, tile, false)),
                );
            }
            for svc in selected {
                let tile = tile_of(svc.face);
                layers.extend(
                    face(&self.caster_cull, svc.face, svc.static_dirty)
                        .map(|f| (f, desired, &atlas.static_face_view, tile, false)),
                );
                layers.extend(
                    face(&self.movable_cull, svc.face, svc.static_dirty).map(|f| {
                        (
                            f,
                            &self.drawn_matrices,
                            &atlas.dynamic_face_view,
                            tile,
                            true,
                        )
                    }),
                );
            }
            // A sun face with no marked caster still takes the published ones.
            if published.is_some() {
                for &(sun_face, _, spread) in &sun_faces {
                    let (view, matrices) = if spread {
                        match atlas.spread_back_view.as_ref() {
                            Some(view) => (view, spread_mat_buf),
                            None => continue,
                        }
                    } else {
                        (&atlas.static_face_view, desired)
                    };
                    if layers
                        .iter()
                        .any(|(f, _, _, _, moving)| f.2 == sun_face && !*moving)
                    {
                        continue;
                    }
                    let tile = if spread {
                        atlas
                            .spread
                            .map(|job| [job.tile.x, job.tile.y, job.tile.size])
                    } else {
                        Some(tile_of(sun_face))
                    };
                    let Some(tile) = tile else { continue };
                    let rebuilt = selected
                        .iter()
                        .find(|s| s.face == sun_face)
                        .is_none_or(|s| s.static_dirty);
                    layers.push((
                        (self.no_cluster_rows.clone(), 0, sun_face, rebuilt || spread),
                        matrices,
                        view,
                        tile,
                        false,
                    ));
                }
            }
            let faces: Vec<_> = layers
                .iter()
                .map(
                    |((casters, bit, face, rebuilt), matrices, view, tile, moving)| {
                        helio_mesh_api::ClusterCasterFace {
                            face: *face as u32,
                            matrices,
                            casters,
                            bit: *bit,
                            gate: if *moving { 0 } else { gate_of(*face) },
                            view,
                            tile: *tile,
                            moving: *moving,
                            rebuilt: *rebuilt,
                        }
                    },
                )
                .collect();
            if !faces.is_empty() {
                helio_core::cpu_scope!("MeshShadow: clusters");
                ctx.begin_gpu_scope(&mut cmds, "MeshShadow: clusters");
                let poses = ctx.rows(self.ports.poses);
                self.depth_materials.with_materials(
                    ctx,
                    &self.ports.materials,
                    |materials, textures| {
                        let frame = helio_mesh_api::ClusterCasterFrame {
                            device: ctx.device,
                            queue: ctx.queue,
                            instances,
                            objects,
                            face_dirty: &self.dirty_buffers.face_dirty,
                            published: published.as_ref(),
                            poses: poses.as_ref().map(|rows| &rows.buffer),
                            spaces: &spaces,
                            materials,
                            textures,
                        };
                        clusters.draw(&frame, &mut cmds, &faces);
                    },
                );
                ctx.end_gpu_scope(&mut cmds, "MeshShadow: clusters");
            }
        }

        // Translucent mesh casters into the lights plugin's transmittance atlas
        if atlas.has_transmissive && serviced > 0 {
            helio_core::cpu_scope!("MeshShadow: transmittance");
            ctx.begin_gpu_scope(&mut cmds, "MeshShadow: transmittance");
            let materials = ctx.rows(self.ports.material_rows);
            for svc in selected {
                if svc.mode == ShadowFaceMode::Held {
                    continue;
                }
                let r = &residency.residents[svc.face / 6];
                let tile = r.tiles[svc.face % 6];
                let face_count = helio_mesh_api::GpuDrawCount {
                    buffer: &self.dirty_buffers.face_geom_count,
                    offset: face_count_offset(TRANSMISSIVE_COUNTS_REGION, svc.face),
                };
                self.transmittance.render_face(
                    ctx.device,
                    ctx.queue,
                    &mut cmds,
                    atlas.atlas_size,
                    &atlas.transmittance_face_view,
                    atlas.transmittance_thickness_view.as_ref(),
                    materials.as_ref().map(|m| &m.buffer),
                    bg_drawn,
                    face_idx_offset(svc.face, svc.static_dirty, true),
                    &atlas.static_array_view,
                    &batch.shadow_transmissive_indirect,
                    if r.flags & 16 == 0 {
                        batch.shadow_transmissive_draws().0
                    } else {
                        0
                    },
                    if self.supports_multi_draw_count && !svc.static_dirty {
                        Some(face_count)
                    } else {
                        batch.shadow_transmissive_draws().1
                    },
                    &vertices.buffer,
                    &slots,
                    &numbers,
                    &indices.buffer,
                    [tile.x, tile.y, tile.size],
                );
            }
            ctx.end_gpu_scope(&mut cmds, "MeshShadow: transmittance");
        }

        self.scratch.source_jobs = source_jobs;
        Ok(())
    }
}

fn _assert_arc_used(_: Arc<wgpu::Buffer>) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_suns_faces_take_a_place_among_the_sources() {
        let visit = |static_dirty, mode| helio_light_api::ShadowFaceService {
            face: 7,
            static_dirty,
            mode,
        };
        let light = |light_type, flags| helio_light_api::ShadowResident {
            owner: 1,
            light_type,
            flags,
            ..Default::default()
        };
        let gate = |svc, resident| source_job(&svc, &resident).map(|job| (job.face, job.gate));
        let in_place = ShadowFaceMode::InPlace;
        assert_eq!(gate(visit(true, in_place), light(0, 0)), Some((7, 0)));
        assert_eq!(
            gate(visit(false, in_place), light(0, 0)),
            Some((7, FACE_REGION_GATES[2]))
        );
        // Point and spot lights.
        for lamp in [1, 2] {
            assert_eq!(gate(visit(true, in_place), light(lamp, 0)), None);
        }
        // A light without static casters, and a face whose static layer rests.
        assert_eq!(gate(visit(true, in_place), light(0, 16)), None);
        assert_eq!(gate(visit(false, ShadowFaceMode::Held), light(0, 0)), None);
    }
}
