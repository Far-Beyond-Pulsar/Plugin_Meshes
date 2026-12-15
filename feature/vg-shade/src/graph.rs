//! Render-graph wrapper of the shading: [`VgShadePass`] runs `vis_resolve`,
//! `vg_shade` binned by material program (which writes the G-buffer by
//! storage texture) and the final depth pass. It lists the frame's programs
//! from the material keys the owners of the rows already hold on the CPU: the
//! object batch's draw segments (`culled_batch`) for the scene's mesh rows and
//! the owned geometry's sections ([`helio_mesh_api::OwnedGeometryLink`]) for
//! the rows of owners without a level object per instance (stored foliage,
//! composed plants), whose rows are copies of those sections.
//!
//! It is the last pass of the virtual-geometry chain and reads what the
//! earlier ones published: `vg_cull_inputs`, `vg_cull`, `vg_raster` and
//! (optionally) `vg_dense`. A frame without published cull inputs (virtual
//! geometry idle) records nothing.

use helio_core::graph::ResourceBuilder;
use helio_core::{
    PassContext, PrepareContext, RenderPass, ResourceKey, Result as HelioResult, ViewGroup,
};
use helio_pass_vg_cull::{VgCullFrameData, VgCullInputs};
use helio_pass_vg_dense::VgDenseFrameData;
use helio_pass_vg_raster::VgRasterFrameData;
use helio_vg_format::VgRun;

use std::sync::Arc;

use helio_core::{DebugViewDescriptor, DebugViewLegend, DebugViewLegendStop};
use helio_vg_format::debug_view::{self, VgDebugView};

use crate::{VgShade, VgShadeDebug, VgShadeGlobals, VgShadeInputs, VgShadeKernels, VgShadeTargets};

/// What every run of a renderer shades with: its kernels (one set, so each
/// program compiles once) and the owned geometry's sections, whose material
/// keys the stored plants' rows carry.
#[derive(Clone)]
pub struct VgShadeSources {
    pub queue: wgpu::Queue,
    pub kernels: VgShadeKernels,
    pub owned: Option<helio_mesh_api::OwnedGeometryLink>,
}

impl VgShadeSources {
    /// Kernels over `templates` (the built-in classes without), built on
    /// first use.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        templates: Option<helio_mats::SharedTemplateRegistry>,
        owned: Option<helio_mesh_api::OwnedGeometryLink>,
    ) -> Self {
        Self {
            queue: queue.clone(),
            kernels: VgShadeKernels::new(device, queue, templates),
            owned,
        }
    }
}

/// Source of the LOD error threshold (pixels), re-read every frame; only the
/// debug views use it.
pub type VgTauSource = Arc<dyn Fn() -> f32 + Send + Sync>;

const VIEW_COUNT: usize = debug_view::ALL.len();

const fn view_descriptors() -> [DebugViewDescriptor; VIEW_COUNT] {
    let mut out = [DebugViewDescriptor {
        name: "",
        debug_mode: 0,
        description: "",
    }; VIEW_COUNT];
    let mut i = 0;
    while i < VIEW_COUNT {
        let view = debug_view::ALL[i];
        out[i] = DebugViewDescriptor {
            name: view.name(),
            debug_mode: view.id(),
            description: view.description(),
        };
        i += 1;
    }
    out
}

static VIEWS: [DebugViewDescriptor; VIEW_COUNT] = view_descriptors();

const fn stop(label: &'static str, color: [u8; 3]) -> DebugViewLegendStop {
    DebugViewLegendStop { label, color }
}

const HEAT: [[u8; 3]; 5] = [
    [0, 0, 255],
    [0, 255, 255],
    [0, 255, 0],
    [255, 255, 0],
    [255, 0, 0],
];

macro_rules! heat_stops {
    ($($label:expr),*) => {{
        const LABELS: [&str; 5] = [$($label),*];
        const STOPS: [DebugViewLegendStop; 5] = [
            stop(LABELS[0], HEAT[0]),
            stop(LABELS[1], HEAT[1]),
            stop(LABELS[2], HEAT[2]),
            stop(LABELS[3], HEAT[3]),
            stop(LABELS[4], HEAT[4]),
        ];
        &STOPS as &'static [DebugViewLegendStop]
    }};
}

/// The color scale of the views that have one.
fn legend(view: VgDebugView) -> Option<DebugViewLegend> {
    static TIER: [DebugViewLegendStop; 5] = [
        stop("HW 32", [77, 140, 255]),
        stop("HW 96-128", [13, 31, 153]),
        stop("Micro SW", [26, 230, 51]),
        stop("Dense", [255, 140, 13]),
        stop("Ray traced", [255, 26, 230]),
    ];
    static RESIDENCY: [DebugViewLegendStop; 4] = [
        stop("Leaf", [26, 179, 179]),
        stop("Refined", [51, 217, 51]),
        stop("Fallback", [115, 10, 10]),
        stop("Urgent", [255, 10, 10]),
    ];
    static CULL: [DebugViewLegendStop; 5] = [
        stop("Phase 0", [26, 179, 51]),
        stop("Phase 1", [242, 204, 26]),
        stop("Frustum edge", [0, 255, 255]),
        stop("Backface edge", [255, 0, 255]),
        stop("Near tau", [255, 26, 26]),
    ];
    static PLANT_TIER: [DebugViewLegendStop; 2] = [
        stop("Composed plant", [38, 217, 77]),
        stop("Other virtual geometry", [38, 89, 242]),
    ];
    static MASK: [DebugViewLegendStop; 3] = [
        stop("Empty", [10, 10, 10]),
        stop("SW tris", [64, 64, 64]),
        stop("Dense", [255, 128, 13]),
    ];
    let (title, unit, stops): (&'static str, &'static str, &'static [DebugViewLegendStop]) =
        match view {
            VgDebugView::LodLevel => (
                "Cluster coarseness",
                "error / size",
                heat_stops!("Finest", "", "Mid", "", "Coarsest"),
            ),
            VgDebugView::DetailRatio => (
                "Detail vs asset root",
                "log error ratio",
                heat_stops!("Full detail", "", "", "", "Root"),
            ),
            VgDebugView::TriangleSize => (
                "Projected triangle area",
                "px²",
                heat_stops!("64+", "16", "4", "1", "0.1"),
            ),
            VgDebugView::SwOverdraw => (
                "SW overdraw per tile",
                "hits / pixel",
                heat_stops!("0", "2", "4", "6", "8+"),
            ),
            VgDebugView::DenseOverlap => (
                "SW triangles per tile",
                "triangles",
                heat_stops!("0", "16", "32", "48", "64+"),
            ),
            VgDebugView::ErrorVsTau => (
                "Projected error / tau",
                "ratio",
                heat_stops!("0", "0.25", "0.5", "0.75", "1"),
            ),
            VgDebugView::RasterTier => ("Raster tier", "", &TIER),
            VgDebugView::PageResidency => ("Page residency", "", &RESIDENCY),
            VgDebugView::CullSurvival => ("Cull survival", "", &CULL),
            VgDebugView::DenseMask => ("Dense tile mask", "", &MASK),
            VgDebugView::PlantLevel => (
                "Plant piece level",
                "cooked level",
                heat_stops!("0 (full)", "2", "3-4", "5", "7+"),
            ),
            VgDebugView::PlantRank => (
                "Plant thinning rank",
                "rank",
                heat_stops!("Kept first", "", "", "", "Dropped first"),
            ),
            VgDebugView::PlantGrow => (
                "Plant enlargement",
                "times",
                heat_stops!("1", "1.4", "2", "2.8", "4+"),
            ),
            VgDebugView::PlantTier => ("Composed plants", "", &PLANT_TIER),
            _ => return None,
        };
    Some(DebugViewLegend { title, unit, stops })
}

/// Tier-3-aware shading as a graph pass.
pub struct VgShadePass {
    shade: VgShade,
    has_dense: bool,
    debug_mode: u32,
    tau: Option<VgTauSource>,
    /// The impostor switch the switch band view compares against.
    impostor_switch: helio_mesh_api::ImpostorSwitch,
    globals: VgShadeGlobals,
    run: &'static VgRun,
    gate: Option<helio_vg_format::VgRunGate>,
    /// The run's owner draws classic while the shade pipelines compile, so the
    /// compile starts when the gate first opens ([`Self::with_classic_while_compiling`]).
    classic_while_compiling: bool,
    owned: Option<helio_mesh_api::OwnedGeometryLink>,
    /// The programs listed last frame, by key, and the list made of them.
    keys: std::collections::BTreeSet<helio_mats::MaterialProgram>,
    programs: helio_mats::MaterialPrograms,
}

/// The mesh representation views (`helio_mesh_api`): every drawer paints its
/// own pixels in them.
fn is_representation_view(mode: u32) -> bool {
    mode == helio_mesh_api::REPRESENTATION_DEBUG_VIEW
        || mode == helio_mesh_api::SWITCH_BAND_DEBUG_VIEW
}

/// `debug_mode`, if the debug pass paints virtual geometry's pixels in it: a
/// virtual-geometry view, a mesh representation view, or the renderer-wide "Ray
/// Trace vs Raster" mode (registered by the lighting pass, but only the pixels
/// of virtual geometry know their source).
fn painted_mode(debug_mode: u32) -> Option<u32> {
    VgDebugView::from_active_id(debug_mode)
        .map(VgDebugView::id)
        .or_else(|| is_representation_view(debug_mode).then_some(debug_mode))
}

impl VgShadePass {
    /// `has_dense`: a `VgDensePass` precedes this one (declares the ordering).
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, has_dense: bool) -> Self {
        Self::for_run(
            device,
            has_dense,
            &VgRun::DIRECT,
            &VgShadeSources::new(device, queue, None, None),
        )
    }

    /// The shading of `run` (a run drawn through another space tags its
    /// pixels with their instances' remaps, [`VgShade::with_remaps`]).
    pub fn for_run(
        device: &wgpu::Device,
        has_dense: bool,
        run: &'static VgRun,
        sources: &VgShadeSources,
    ) -> Self {
        let mut shade = VgShade::new(device, &sources.queue);
        shade.set_kernels(sources.kernels.clone());
        Self {
            shade: if run.chained() {
                shade.with_remaps(device)
            } else {
                shade
            },
            has_dense,
            debug_mode: 0,
            tau: None,
            impostor_switch: Default::default(),
            globals: VgShadeGlobals::default(),
            run,
            gate: None,
            classic_while_compiling: false,
            owned: sources.owned.clone(),
            keys: Default::default(),
            programs: Default::default(),
        }
    }

    /// Lists the frame's material programs from the keys of the scene's mesh
    /// rows (the object batch's segments) and of the owned sections; the list
    /// is remade only when the keys change.
    fn list_programs(&mut self, segments: Option<&[helio_mesh_api::DrawSegment]>) {
        let mut keys = std::collections::BTreeSet::new();
        let program = |class: u32, graph_hash: u64| helio_mats::MaterialProgram {
            template: class & 0xffff,
            graph_hash,
        };
        for segment in segments.unwrap_or_default() {
            keys.insert(program(segment.material_class, segment.graph_hash));
        }
        if let Some(owned) = &self.owned {
            for section in owned.sections().iter() {
                keys.insert(program(section.material_class, section.graph_hash));
            }
        }
        keys.remove(&helio_mats::MaterialProgram::TABLE);
        if keys != self.keys {
            let mut programs = helio_mats::MaterialPrograms::default();
            for key in &keys {
                programs.index(*key);
            }
            self.keys = keys;
            self.programs = programs;
        }
        self.shade.set_programs(&self.programs);
    }

    /// Schedule this pass only while `gate` is open (a run whose content
    /// another pass decides, [`helio_vg_format::VgRunGate`]).
    pub fn with_gate(mut self, gate: helio_vg_format::VgRunGate) -> Self {
        self.gate = Some(gate);
        self
    }

    /// The LOD error threshold the debug views compare against (default 1 px).
    pub fn with_tau_source(mut self, tau: VgTauSource) -> Self {
        self.tau = Some(tau);
        self
    }

    /// The graph's impostor switch, for the switch band view.
    pub fn with_impostor_switch(mut self, switch: helio_mesh_api::ImpostorSwitch) -> Self {
        self.impostor_switch = switch;
        self
    }

    /// The run's owner draws classic while the shade pipelines compile
    /// ([`VgShade::set_classic_while_compiling`]).
    pub fn with_classic_while_compiling(mut self) -> Self {
        self.shade.set_classic_while_compiling(true);
        self.classic_while_compiling = true;
        self
    }

    /// Whether the run's shade pipelines landed ([`VgShade::pipelines_probe`]).
    pub fn pipelines_probe(&self) -> impl Fn() -> bool + Send + Sync + 'static {
        self.shade.pipelines_probe()
    }

    /// The wrapped pass, e.g. to share a template registry.
    pub fn shade_mut(&mut self) -> &mut VgShade {
        &mut self.shade
    }
}

impl RenderPass for VgShadePass {
    /// A gated run's pass is a member only while its gate is open. The first
    /// time it opens, a run whose owner draws classic meanwhile starts its
    /// shade compile, so it is ready before the owner hands plants over.
    fn is_member(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        let member = self.gate.as_ref().is_none_or(|gate| gate.is_open());
        if member && self.classic_while_compiling {
            self.shade.start_pipelines();
        }
        member
    }

    fn scene_buffers(&self) -> &'static [&'static str] {
        const LIST: &[&str] = &[
            helio_mats::MATERIALS.name(),
            helio_light_api::SCENE_LIGHTS.name(),
        ];
        LIST
    }

    fn name(&self) -> &'static str {
        self.run.names.shade
    }

    fn reads(&self) -> &'static [&'static str] {
        &[
            helio_frame_api::gbuffer::GROUP,
            helio_frame_api::gbuffer::SURFACE,
            helio_frame_api::gbuffer::SSS,
            helio_frame_api::gbuffer::EXTRA,
            helio_frame_api::gbuffer::VELOCITY,
            helio_frame_api::gbuffer::DEPTH,
            helio_mats::MATERIAL_TEXTURES,
            helio_core::resource_keys::RENDER_ENVIRONMENT,
        ]
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        builder.read(self.run.inputs);
        builder.read(self.run.cull);
        builder.read(self.run.raster);
        if self.has_dense {
            builder.read(self.run.dense);
        }
        if self.run.chained() {
            builder.read_optional(helio_frame_api::lighting::VIEW_REMAPS);
        }
        // The scene's mesh rows' material keys (the programs the pixels name).
        builder.read_optional("culled_batch");
    }

    fn set_debug_mode(&mut self, mode: u32) {
        self.debug_mode = mode;
    }

    /// The debug resolve writes its colours into the G-buffer albedo.
    fn debug_view_unlit(&self, debug_mode: u32) -> bool {
        VgDebugView::from_id(debug_mode).is_some() || is_representation_view(debug_mode)
    }

    /// The views are the pipeline's, registered once by the frame's own run;
    /// a later run (`VgRun::registry`) draws them too through
    /// [`Self::set_debug_mode`].
    fn debug_views(&self) -> &'static [DebugViewDescriptor] {
        if self.run.registry() {
            return &[];
        }
        &VIEWS
    }

    fn debug_view_category(&self, debug_mode: u32) -> &'static str {
        if VgDebugView::from_id(debug_mode).is_some() {
            debug_view::CATEGORY
        } else {
            ""
        }
    }

    fn debug_view_legend(&self, debug_mode: u32) -> Option<DebugViewLegend> {
        legend(VgDebugView::from_id(debug_mode)?)
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        // The classic G-buffer pass's per-frame constants, so a material
        // evaluates identically in both paths.
        let environment = ctx
            .registry
            .get::<helio_core::RenderEnvironment>(helio_core::resource_keys::render_environment());
        let (ambient_color, ambient_intensity) = match environment {
            Some(e) => (
                [
                    e.ambient_color[0],
                    e.ambient_color[1],
                    e.ambient_color[2],
                    1.0,
                ],
                e.ambient_intensity,
            ),
            None => ([0.1, 0.1, 0.15, 1.0], 0.1),
        };
        self.globals = VgShadeGlobals {
            frame: ctx.frame_num as u32,
            delta_time: ctx.delta_time,
            light_count: ctx
                .scene_buffers
                .get(helio_light_api::SCENE_LIGHTS.key())
                .map_or(0, |lights| lights.row_capacity()),
            ambient_intensity,
            ambient_color,
            debug_mode: self.debug_mode,
            screen_width: ctx.width as f32,
            screen_height: ctx.height as f32,
            time: ctx.time,
        };
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(cull_inputs) = ctx
            .registry
            .get::<VgCullInputs<'_>>(ResourceKey::new(self.run.inputs))
        else {
            return Ok(());
        };
        let Some(cull) = ctx
            .registry
            .get::<VgCullFrameData<'_>>(ResourceKey::new(self.run.cull))
        else {
            return Ok(());
        };
        let Some(raster) = ctx
            .registry
            .get::<VgRasterFrameData<'_>>(ResourceKey::new(self.run.raster))
        else {
            return Ok(());
        };
        let dense = ctx
            .registry
            .get::<VgDenseFrameData<'_>>(ResourceKey::new(self.run.dense));
        let Some(material_textures) = ctx
            .registry
            .get::<helio_mats::MaterialTextureBindings<'_>>(helio_mats::material_textures())
        else {
            return Ok(());
        };
        let Some(materials) = ctx.scene_buffers.get(helio_mats::MATERIALS.key()) else {
            return Ok(());
        };
        let coordinate_spaces = ctx
            .registry
            .get::<helio_core::CoordinateSpacesFrameData<'_>>(
                helio_core::resource_keys::coordinate_spaces(),
            );
        let (spaces, spaces_prev) = coordinate_spaces
            .map(|c| (c.coordinate_spaces, c.coordinate_spaces_prev))
            .unwrap_or((ctx.camera, ctx.camera));
        let Some(gbuffer) = ctx
            .registry
            .get::<ViewGroup<'_, 4>>(ResourceKey::new(helio_frame_api::gbuffer::GROUP))
        else {
            return Ok(());
        };
        let reg = ctx.registry;
        let (Some(surface_tag), Some(sss), Some(extra), Some(velocity)) = (
            reg.texture_view(ResourceKey::new(helio_frame_api::gbuffer::SURFACE)),
            reg.texture_view(ResourceKey::new(helio_frame_api::gbuffer::SSS)),
            reg.texture_view(ResourceKey::new(helio_frame_api::gbuffer::EXTRA)),
            reg.texture_view(ResourceKey::new(helio_frame_api::gbuffer::VELOCITY)),
        ) else {
            return Ok(());
        };

        let inputs = VgShadeInputs {
            camera: ctx.camera,
            static_objects: cull_inputs.objects,
            composed: cull_inputs.composed_objects.zip(cull_inputs.composed_parts),
            coordinate_spaces: spaces,
            coordinate_spaces_prev: spaces_prev,
            materials: &materials.buffer,
            material_textures,
            visible: cull.visible_clusters,
            asset_quant: cull_inputs.stream.asset_quant,
            instances: cull_inputs.instances,
            pages: cull_inputs.stream.page_pool,
            hw_vis: raster.vis,
            hw_depth: raster.depth,
            scene_depth: ctx.depth,
            sw_keys: Some(raster.sw_keys),
            dense_keys: dense.map(|d| d.dense_key),
            rt: None,
            rt_visible: dense.and_then(|d| d.rt_visible),
            remaps: cull_inputs.remaps,
            view_remaps: reg.buffer_binding(helio_frame_api::lighting::VIEW_REMAPS),
            dense_mask: dense.map(|d| d.tile_mask),
            dense_merge: dense.is_some_and(|d| d.merge),
            debug: painted_mode(self.debug_mode).map(|mode| VgShadeDebug {
                mode,
                switch_pixels: self.impostor_switch.pixels,
                stream: cull_inputs.stream,
                cull_state: cull.state,
                bin_capacity: cull.bin_capacity,
                tile_counters: raster.tile_counters,
                dense_mask: raster.dense_mask,
                resolved_mask: dense.map(|d| d.tile_mask),
                tiles: raster.tiles,
                tau_px: self.tau.as_ref().map_or(1.0, |tau| tau()),
            }),
        };
        let targets = VgShadeTargets {
            albedo: gbuffer.views[0],
            normal: gbuffer.views[1],
            orm: gbuffer.views[2],
            emissive: gbuffer.views[3],
            surface_tag,
            sss,
            extra,
            velocity,
            depth: ctx.depth,
        };
        let segments = ctx
            .registry
            .get::<helio_mesh_api::CulledBatchFrameData<'_>>(ResourceKey::new("culled_batch"))
            .map(|culled| culled.segments.segments);
        self.list_programs(segments);
        let mut rec = ctx.graphics_cmds();
        self.shade.encode_rec(
            ctx.device,
            ctx.queue,
            &mut rec,
            raster.width,
            raster.height,
            &inputs,
            &targets,
            &self.globals,
        );
        Ok(())
    }
}
