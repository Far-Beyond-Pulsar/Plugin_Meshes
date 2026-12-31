//! Mesh casters in the sun's paged shadow map (`helio_light_api`'s
//! `SunPagesSlot`, [`helio_light_api::SunLayer::Meshes`]): the static casters
//! of the pages planned each frame are culled and drawn into one view a
//! window ([`SunPageDraw`]) with the caster program the cascades use, then
//! copied into the meshes' layer. What moves stays in the cascades' dynamic
//! layer, which the pages' readers keep reading.
//!
//! A page is drawn when it is planned and kept from then on; all are drawn
//! again when the static casters change. Casters a source draws itself
//! (`ShadowProxySource`) and those of mesh instance sets have no way into a
//! page yet, so a scene with either is left to the cascades.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use glam::DVec3;
use helio_core::gpu_cache::{PooledBuffer, ReadbackPool};
use helio_core::{CommandRecorder, PassContext};
use helio_light_api::sun_pages::{EpochGrid, PlanJob, TURN};
use helio_light_api::{
    DepthRange, GpuShadowMatrix, SunLayer, SunPageDraw, SunPageResolve, SunPages, SunPagesSlot,
    MAX_SHADOW_FACES, SUN_DRAW_SIDE,
};
use helio_mesh_api::{MeshSetLink, ObjectBatchFrameData};

/// Metres of casters a page holds toward the sun and away from it, from the
/// eye's depth, and the step that depth moves in: pages keep their near
/// plane until the eye has gone that far.
const REACH: f64 = 4000.0;
const STEP: f64 = 1000.0;

fn reach(
    eye: DVec3,
) -> impl FnMut(&EpochGrid, [f64; 2], [f64; 2]) -> Option<DepthRange> + Send + 'static {
    move |epoch, _, _| {
        let at = (epoch.depth(eye) / STEP).round() * STEP;
        Some(DepthRange {
            near: at + REACH,
            far: at - REACH,
        })
    }
}

/// The direction to the sun as the lights publish it, read back without
/// waiting: a frame or two late.
struct Sun {
    pool: ReadbackPool,
    pending: Option<(PooledBuffer, Arc<AtomicBool>, bool)>,
    toward: Option<DVec3>,
}

impl Sun {
    fn read(&mut self, device: &wgpu::Device, cmds: &mut CommandRecorder, lights: &wgpu::Buffer) {
        match &mut self.pending {
            Some((buffer, ready, mapping)) => {
                if !*mapping {
                    buffer.map_read(Arc::clone(ready));
                    *mapping = true;
                    return;
                }
                if !ready.load(Ordering::Acquire) {
                    return;
                }
                if let Ok(bytes) = buffer.slice(..16).get_mapped_range() {
                    let v: [f32; 4] = bytemuck::pod_read_unaligned(&bytes[..16]);
                    self.toward = (v[3] > 0.5)
                        .then(|| DVec3::new(v[0].into(), v[1].into(), v[2].into()))
                        .and_then(DVec3::try_normalize);
                }
                buffer.unmap();
                self.pending = None;
            }
            None => {
                let buffer = self.pool.get(device, 16);
                cmds.copy_buffer_to_buffer(lights, 0, &buffer, 0, 16);
                self.pending = Some((buffer, Default::default(), false));
            }
        }
    }
}

/// What a frame needs of the drawer.
pub(crate) struct SunPageFrame<'a> {
    pub batch: &'a ObjectBatchFrameData,
    /// The lights' directional lights ([`helio_light_api::DirectionalLights`]).
    pub directional: &'a wgpu::Buffer,
    /// Casters a source draws itself exist.
    pub sources: bool,
}

/// The meshes' hold on the sun's pages and what it draws them with.
pub(crate) struct SunPageFiller {
    slot: SunPagesSlot,
    /// The scene's instance sets, whose casters are not in the pages.
    sets: Option<MeshSetLink>,
    pages: Option<SunPages>,
    resolve: SunPageResolve,
    uploads: Option<helio_core::upload::FrameUploads>,
    drawn: wgpu::TextureView,
    matrices: wgpu::Buffer,
    sun: Sun,
    static_generation: u64,
}

impl SunPageFiller {
    pub fn new(device: &wgpu::Device, slot: SunPagesSlot, sets: Option<MeshSetLink>) -> Self {
        let drawn = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("MeshShadow/SunPageView"),
            size: wgpu::Extent3d {
                width: SUN_DRAW_SIDE,
                height: SUN_DRAW_SIDE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        Self {
            slot,
            sets,
            pages: None,
            resolve: SunPageResolve::new(device),
            uploads: None,
            drawn: drawn.create_view(&Default::default()),
            matrices: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("MeshShadow/SunPageMatrices"),
                size: MAX_SHADOW_FACES as u64 * std::mem::size_of::<GpuShadowMatrix>() as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            sun: Sun {
                pool: ReadbackPool::new("Sun page direction"),
                pending: None,
                toward: None,
            },
            static_generation: 0,
        }
    }

    /// The rows the views of [`Self::plan`] are written to, one a view.
    pub fn matrices(&self) -> &wgpu::Buffer {
        &self.matrices
    }

    pub fn drawn(&self) -> &wgpu::TextureView {
        &self.drawn
    }

    pub fn resolve(&self) -> &SunPageResolve {
        &self.resolve
    }

    /// Runs the frame's page steps and returns the views to draw, their
    /// matrices written. [`Self::finish`] follows once they are drawn.
    pub fn plan(
        &mut self,
        ctx: &mut PassContext,
        cmds: &mut CommandRecorder,
        frame: SunPageFrame<'_>,
    ) -> Vec<SunPageDraw> {
        if let Some(uploads) = &self.uploads {
            uploads.end_frame();
        }
        let sets = self.sets.as_ref().map(MeshSetLink::table);
        if frame.sources || sets.is_some_and(|sets| sets.casts && sets.cells > 0) {
            self.pages = None;
            return Vec::new();
        }
        self.sun.read(ctx.device, cmds, frame.directional);
        let Some(toward) = self.sun.toward else {
            return Vec::new();
        };
        let joined = self.pages.is_none();
        let pages = self
            .pages
            .get_or_insert_with(|| self.slot.for_meshes(ctx.device));
        pages.submitted();
        let changed = std::mem::replace(
            &mut self.static_generation,
            frame.batch.shadow_static_generation,
        ) != frame.batch.shadow_static_generation;
        if changed && !joined {
            pages.lock().reports().add_filler(SunLayer::Meshes);
        }
        let near = ctx.camera_data.position_near;
        let eye = ctx.world_origin + DVec3::new(near[0].into(), near[1].into(), near[2].into());
        pages.set_reach(Box::new(reach(eye)));
        let job = PlanJob {
            frame: ctx.frame_num + 1,
            eye,
            sun: toward,
            turn: TURN,
            volumes: Vec::new(),
            primary: 0,
            settled: true,
            asked: Vec::new(),
            changes: Vec::new(),
            refined: Vec::new(),
        };
        let planned = pages
            .begin_frame(ctx.frame_num, cmds, job, |_| None, reach(eye))
            .unwrap_or_default();
        let Some(epoch) = &planned.epoch else {
            return Vec::new();
        };
        let views: Vec<SunPageDraw> = {
            let manager = pages.lock();
            let made = planned
                .draws
                .iter()
                .filter_map(|draw| {
                    let texel = manager.texel(usize::from(draw.window.level));
                    SunPageDraw::new(epoch, texel, draw, ctx.world_origin)
                })
                .take(MAX_SHADOW_FACES)
                .collect();
            made
        };
        let side = SUN_DRAW_SIDE as f32;
        let rows: Vec<GpuShadowMatrix> = views
            .iter()
            .map(|view| GpuShadowMatrix {
                light_view_proj: view.view_proj,
                atlas: [0.0, 0.0, side, 1.0],
                policy: [0, 0, SUN_DRAW_SIDE, 2],
            })
            .collect();
        if !rows.is_empty() {
            ctx.write_buffer(&self.matrices, 0, bytemuck::cast_slice(&rows));
        }
        views
    }

    /// The meshes' layer to resolve the views into.
    pub fn layer(&self) -> Option<wgpu::TextureView> {
        let pages = self.pages.as_ref()?;
        pages.mesh_atlas().map(|(_, view)| view.clone())
    }

    /// Uploads the table and near planes of what [`Self::plan`] planned.
    pub fn finish(&mut self, ctx: &mut PassContext, cmds: &mut CommandRecorder) {
        let Some(pages) = &self.pages else {
            return;
        };
        let uploads = self.uploads.get_or_insert_with(|| {
            helio_core::upload::FrameUploads::new(ctx.device, ctx.queue, "mesh sun pages")
        });
        let near = ctx.camera_data.position_near;
        let eye = ctx.world_origin + DVec3::new(near[0].into(), near[1].into(), near[2].into());
        pages.end_frame(cmds, uploads, eye, ctx.frame_num);
        uploads.flush();
    }
}
