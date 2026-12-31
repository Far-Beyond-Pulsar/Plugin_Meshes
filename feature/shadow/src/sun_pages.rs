//! Mesh casters in the sun's paged shadow map (`helio_light_api`'s
//! `SunPagesSlot`, [`helio_light_api::SunLayer::Meshes`]): the static casters
//! of the pages planned each frame are culled and drawn into one view a
//! window ([`SunPageDraw`]) with the caster program the cascades use. The
//! views are tiles of one depth map, published to the drawers after this one
//! ([`MESH_SUN_PAGE_VIEWS`]: mesh instance sets draw theirs), and
//! [`SunPageResolvePass`] copies the pages out of them into the meshes' layer
//! once all have drawn. What moves stays in the cascades' dynamic layer, which
//! the pages' readers keep reading.
//!
//! A page is drawn when it is planned and kept from then on; all are drawn
//! again when what they hold changed ([`Kept`]). Casters a source draws itself
//! ([`helio_mesh_api::ShadowCasterSource`]) are listed a cascade at a time and
//! have no way into a page, so a scene with one is left to the cascades.
//!
//! [`MESH_SUN_PAGE_VIEWS`]: helio_mesh_api::MESH_SUN_PAGE_VIEWS

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use glam::DVec3;
use helio_core::gpu_cache::{PooledBuffer, ReadbackPool};
use helio_core::graph::ports::{Contract, Io, Opt, PortDecl, Ports, Value};
use helio_core::{CommandRecorder, PassContext, PortReads, RenderPass, Result as HelioResult};
use helio_light_api::sun_pages::{EpochGrid, PlanJob, TRACE_PAGES, TURN, VIEW_PAGES};
use helio_light_api::{
    DepthRange, GpuShadowMatrix, SunLayer, SunPageDraw, SunPageResolve, SunPages, SunPagesSlot,
    SUN_DRAW_SIDE,
};
use helio_mesh_api::{MeshSetLink, ObjectBatchFrameData, SunPageViews};

/// Metres of casters a page holds toward the sun and away from it, from the
/// eye's depth, and the step that depth moves in: pages keep their near
/// plane until the eye has gone that far.
const REACH: f64 = 4000.0;
const STEP: f64 = 1000.0;

/// The most views of a frame: each fills a page at least, and no more are planned.
const MAX_VIEWS: usize = TRACE_PAGES;
/// Views side by side in their depth map; it has as many rows as a frame needed.
const COLUMNS: u32 = 4;

/// The part of the sets' least draw distance the eye goes before the pages are
/// drawn again: a set's shadow ends that much off it at most.
const DISTANCE_STEP: f64 = 0.125;

/// Frames the material table is quiet before the pages take the cut-outs of its
/// textures, and the longest they go without while it never is. As the cascades'
/// faces do: streaming textures would have them drawn again all the time.
const SETTLE_FRAMES: u64 = 30;
const MAX_AGE_FRAMES: u64 = 600;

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

/// The state of the casters the pages were drawn from.
#[derive(Default)]
struct Kept {
    /// [`ObjectBatchFrameData::shadow_static_generation`].
    statics: u64,
    /// [`MeshSetLink::casters_revision`].
    sets: u64,
    /// Where the eye was, which the sets' draw distances count from.
    eye: DVec3,
    /// The first and the last change of the materials' textures since.
    textures: Option<(u64, u64)>,
}

/// The casters as a frame finds them.
struct Casters {
    statics: u64,
    sets: u64,
    eye: DVec3,
    /// [`helio_mesh_api::MeshSetTable::cast_distance`].
    distance: f64,
    textures_changed: bool,
    frame: u64,
}

impl Kept {
    /// Whether the pages no longer hold what `now` casts. They do from here on.
    fn outdated(&mut self, now: &Casters) -> bool {
        if now.textures_changed {
            let first = self.textures.map_or(now.frame, |(first, _)| first);
            self.textures = Some((first, now.frame));
        }
        let textures = self.textures.is_some_and(|(first, last)| {
            now.frame >= last + SETTLE_FRAMES || now.frame >= first + MAX_AGE_FRAMES
        });
        let left = now.distance > 0.0 && self.eye.distance(now.eye) > now.distance * DISTANCE_STEP;
        let outdated = textures || left || (self.statics, self.sets) != (now.statics, now.sets);
        if outdated {
            *self = Self {
                statics: now.statics,
                sets: now.sets,
                eye: now.eye,
                textures: self.textures.filter(|_| !textures),
            };
        }
        outdated
    }
}

/// Has `draw`'s pages count from the corner of the depth map its view is the tile `x`, `y` of.
fn into_tile(draw: &mut SunPageDraw, [x, y, side]: [u32; 3]) {
    let corner = [x, y].map(|at| at / side * VIEW_PAGES as u32);
    for page in &mut draw.pages {
        page.at = [page.at[0] + corner[0], page.at[1] + corner[1]];
    }
}

/// What a frame needs of the drawer.
pub(crate) struct SunPageFrame<'a> {
    pub batch: &'a ObjectBatchFrameData,
    /// The lights' directional lights ([`helio_light_api::DirectionalLights`]).
    pub directional: &'a wgpu::Buffer,
    /// Casters a source draws itself exist.
    pub sources: bool,
    /// The textures cut-outs are tested with changed.
    pub textures_changed: bool,
}

/// The pages a frame draws, until they are resolved.
#[derive(Clone)]
pub struct DrawnSunPages {
    pub(crate) views: SunPageViews,
    /// A view a tile; their pages count from the depth map's corner.
    pub(crate) draws: Arc<[SunPageDraw]>,
    /// The meshes' layer.
    layer: wgpu::TextureView,
}

/// From the drawer that plans the pages to [`SunPageResolvePass`], in the frames that draw any.
pub(crate) const DRAWN_SUN_PAGES: Contract<Value<DrawnSunPages>> =
    Contract::<Value<DrawnSunPages>>::value("mesh_drawn_sun_pages", "helio.meshes.drawn_sun_pages");

/// View `at`'s tile of the depth map.
fn tile(at: usize) -> [u32; 3] {
    let at = at as u32;
    [at % COLUMNS, at / COLUMNS, 1].map(|n| n * SUN_DRAW_SIDE)
}

/// The meshes' hold on the sun's pages and what it draws them with.
pub(crate) struct SunPageFiller {
    slot: SunPagesSlot,
    /// The scene's instance sets, whose casters their own drawer adds.
    sets: Option<MeshSetLink>,
    pages: Option<SunPages>,
    uploads: Option<helio_core::upload::FrameUploads>,
    /// The views' depth map, once there was one to draw.
    depth: Option<wgpu::TextureView>,
    matrices: wgpu::Buffer,
    sun: Sun,
    kept: Kept,
    /// The pages hold what is no longer cast, which they have not been told yet.
    outdated: bool,
}

impl SunPageFiller {
    pub fn new(device: &wgpu::Device, slot: SunPagesSlot, sets: Option<MeshSetLink>) -> Self {
        Self {
            slot,
            sets,
            pages: None,
            uploads: None,
            depth: None,
            matrices: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("MeshShadow/SunPageMatrices"),
                size: MAX_VIEWS as u64 * std::mem::size_of::<GpuShadowMatrix>() as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            sun: Sun {
                pool: ReadbackPool::new("Sun page direction"),
                pending: None,
                toward: None,
            },
            kept: Kept::default(),
            outdated: false,
        }
    }

    /// The depth map, with rows for `views`.
    fn depth(&mut self, device: &wgpu::Device, views: usize) -> wgpu::TextureView {
        let height = (views as u32).div_ceil(COLUMNS) * SUN_DRAW_SIDE;
        if let Some(held) = self.depth.as_ref() {
            if held.texture().height() >= height {
                return held.clone();
            }
        }
        let made = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("MeshShadow/SunPageViews"),
            size: wgpu::Extent3d {
                width: COLUMNS * SUN_DRAW_SIDE,
                height,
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
        let made = made.create_view(&Default::default());
        self.depth.insert(made).clone()
    }

    /// Runs the frame's page steps and returns the pages to draw, if any, the
    /// matrices of their views written. [`Self::finish`] follows.
    pub fn plan(
        &mut self,
        ctx: &mut PassContext,
        cmds: &mut CommandRecorder,
        frame: SunPageFrame<'_>,
    ) -> Option<DrawnSunPages> {
        if let Some(uploads) = &self.uploads {
            uploads.end_frame();
        }
        if frame.sources {
            self.pages = None;
            self.depth = None;
            return None;
        }
        self.sun.read(ctx.device, cmds, frame.directional);
        let near = ctx.camera_data.position_near;
        let eye = ctx.world_origin + DVec3::new(near[0].into(), near[1].into(), near[2].into());
        let sets = self.sets.as_ref();
        self.outdated |= self.kept.outdated(&Casters {
            statics: frame.batch.shadow_static_generation,
            sets: sets.map_or(0, MeshSetLink::casters_revision),
            eye,
            distance: sets.map_or(0.0, |sets| sets.table().cast_distance.into()),
            textures_changed: frame.textures_changed,
            frame: ctx.frame_num,
        });
        let toward = self.sun.toward?;
        let joined = self.pages.is_none();
        let pages = self
            .pages
            .get_or_insert_with(|| self.slot.for_meshes(ctx.device));
        pages.submitted();
        if std::mem::take(&mut self.outdated) && !joined {
            pages.lock().reports().add_filler(SunLayer::Meshes);
        }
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
        let planned = pages.begin_frame(ctx.frame_num, cmds, job, |_| None, reach(eye))?;
        let epoch = planned.epoch.as_ref()?;
        let mut draws: Vec<SunPageDraw> = {
            let manager = pages.lock();
            let made = planned
                .draws
                .iter()
                .filter_map(|draw| {
                    let texel = manager.texel(usize::from(draw.window.level));
                    SunPageDraw::new(epoch, texel, draw, ctx.world_origin)
                })
                .take(MAX_VIEWS)
                .collect();
            made
        };
        let layer = pages.mesh_atlas().map(|(_, view)| view.clone())?;
        if draws.is_empty() {
            return None;
        }
        let tiles: Arc<[[u32; 3]]> = (0..draws.len()).map(tile).collect();
        let rows: Vec<GpuShadowMatrix> = draws
            .iter_mut()
            .zip(tiles.iter())
            .map(|(draw, &[x, y, side])| {
                into_tile(draw, [x, y, side]);
                GpuShadowMatrix {
                    light_view_proj: draw.view_proj,
                    atlas: [x as f32, y as f32, side as f32, 1.0],
                    policy: [0, 0, side, 2],
                }
            })
            .collect();
        ctx.write_buffer(&self.matrices, 0, bytemuck::cast_slice(&rows));
        Some(DrawnSunPages {
            views: SunPageViews {
                matrices: self.matrices.clone(),
                depth: self.depth(ctx.device, draws.len()),
                tiles,
            },
            draws: draws.into(),
            layer,
        })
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

/// The ports of [`SunPageResolvePass`].
#[derive(Clone, Copy)]
pub struct SunPageResolvePorts {
    drawn: Opt<Value<DrawnSunPages>>,
}

impl Ports for SunPageResolvePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            drawn: io.maybe("mesh_drawn_sun_pages", DRAWN_SUN_PAGES),
        }
    }
}

/// Copies the frame's pages out of the views they were drawn in, after every
/// drawer of casters.
pub struct SunPageResolvePass {
    decls: Vec<PortDecl>,
    ports: SunPageResolvePorts,
    resolve: SunPageResolve,
}

impl SunPageResolvePass {
    pub fn new(device: &wgpu::Device) -> Self {
        let (decls, ports) = SunPageResolvePorts::declared(Vec::new());
        Self {
            decls,
            ports,
            resolve: SunPageResolve::new(device),
        }
    }
}

impl RenderPass for SunPageResolvePass {
    fn name(&self) -> &'static str {
        "MeshSunPageResolve"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        _ctx: &helio_core::DescriptorContext<'a>,
        _storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        None
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(pages) = ctx.try_value(self.ports.drawn) else {
            return Ok(());
        };
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("MeshSunPageResolve"),
            timestamp_writes: None,
        });
        for draw in pages.draws.iter() {
            self.resolve.record(
                ctx.device,
                &mut pass,
                draw,
                &pages.views.depth,
                &pages.layer,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn casters() -> Casters {
        Casters {
            statics: 3,
            sets: 5,
            eye: DVec3::new(6.4e6, 0.0, 0.0),
            distance: 0.0,
            textures_changed: false,
            frame: 1,
        }
    }

    fn kept() -> Kept {
        let mut kept = Kept::default();
        assert!(kept.outdated(&casters()));
        assert!(!kept.outdated(&casters()), "once");
        kept
    }

    #[test]
    fn pages_are_drawn_again_once_when_objects_or_sets_change() {
        for changed in [
            Casters {
                statics: 4,
                ..casters()
            },
            Casters {
                sets: 6,
                ..casters()
            },
        ] {
            let mut kept = kept();
            assert!(kept.outdated(&changed));
            assert!(!kept.outdated(&changed));
        }
    }

    #[test]
    fn the_eye_outdates_pages_only_where_sets_have_a_draw_distance() {
        let gone = |metres: f64, distance: f64| Casters {
            eye: casters().eye + DVec3::Z * metres,
            distance,
            ..casters()
        };
        let mut kept = kept();
        assert!(!kept.outdated(&gone(1e5, 0.0)), "none has one");
        assert!(!kept.outdated(&gone(12.0, 100.0)));
        assert!(kept.outdated(&gone(13.0, 100.0)));
        assert!(!kept.outdated(&gone(25.0, 100.0)), "from where it was then");
    }

    #[test]
    fn new_textures_are_drawn_once_they_settle_or_never_do() {
        let at = |frame: u64, textures_changed: bool| Casters {
            frame,
            textures_changed,
            ..casters()
        };
        let mut settles = kept();
        assert!(!settles.outdated(&at(10, true)));
        assert!(!settles.outdated(&at(9 + SETTLE_FRAMES, false)));
        assert!(settles.outdated(&at(10 + SETTLE_FRAMES, false)));
        assert!(!settles.outdated(&at(11 + 2 * SETTLE_FRAMES, false)));
        let mut streams = kept();
        for frame in 10..10 + MAX_AGE_FRAMES {
            assert!(!streams.outdated(&at(frame, true)), "frame {frame}");
        }
        assert!(streams.outdated(&at(10 + MAX_AGE_FRAMES, true)));
    }

    #[test]
    fn the_views_of_a_frame_do_not_overlap_and_fit_any_texture() {
        let tiles: std::collections::HashSet<_> = (0..MAX_VIEWS).map(tile).collect();
        assert_eq!(tiles.len(), MAX_VIEWS);
        let most = wgpu::Limits::default().max_texture_dimension_2d;
        assert!(tiles.iter().all(|[x, y, side]| x.max(y) + side <= most));
    }

    #[test]
    fn a_page_is_resolved_from_its_place_in_its_views_tile() {
        let page = helio_light_api::SunDrawPage {
            at: [3, 5],
            physical: 70,
            pad: 0,
        };
        let mut draw = SunPageDraw {
            view_proj: [0.0; 16],
            depth_span: 1.0,
            pages: vec![page],
        };
        let [x, y, side] = tile(COLUMNS as usize + 2);
        assert_eq!([x, y], [2 * side, side]);
        into_tile(&mut draw, [x, y, side]);
        let at = draw.pages[0]
            .at
            .map(|p| p * helio_light_api::SUN_OCCLUSION_PAGE);
        assert_eq!(at, [x + 3 * 64, y + 5 * 64]);
    }
}
