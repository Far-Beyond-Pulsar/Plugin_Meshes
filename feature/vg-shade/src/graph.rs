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
//! earlier ones published on the run's cull inputs, cull and raster columns
//! ([`helio_pass_vg_cull::run_columns`],
//! [`helio_pass_vg_raster::raster_columns`]). A frame without published cull
//! inputs (virtual geometry idle) records nothing.

use helio_core::graph::ports::{Access, Buffer, Io, Opt, Port, PortDecl, Texture, Value};
use helio_core::{
    PassContext, PortReads, PrepareContext, RenderEnvironment, RenderPass, Result as HelioResult,
};
use helio_frame_api::gbuffer;
use helio_pass_vg_cull::{run_columns, VgCullFrameData, VgCullInputsData};
use helio_pass_vg_raster::{raster_columns, VgMaskedShare, VgRasterFrameData};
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
    /// The cut-out raster pipelines, one set as well.
    pub masked: VgMaskedShare,
    /// The cull pipelines, one set as well.
    pub cull: helio_pass_vg_cull::VgCullShare,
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
            masked: VgMaskedShare::default(),
            cull: Default::default(),
            owned,
        }
    }
}

/// Source of the LOD error threshold, re-read every frame; only the debug
/// views use it.
pub type VgTauSource = Arc<dyn Fn() -> helio_core::DisplayPixels + Send + Sync>;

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
    static TIER: [DebugViewLegendStop; 3] = [
        stop("HW 32", [77, 140, 255]),
        stop("HW 96-128", [13, 31, 153]),
        stop("Micro SW", [26, 230, 51]),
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
            VgDebugView::SwTileTriangles => (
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

/// The ports of [`VgShadePass`].
#[derive(Clone, Copy)]
pub struct VgShadePorts {
    inputs: Opt<Value<VgCullInputsData>>,
    cull: Opt<Value<VgCullFrameData>>,
    raster: Opt<Value<VgRasterFrameData>>,
    materials: Port<Buffer>,
    material_table: Opt<Value<helio_mats::MaterialTable>>,
    lights: Port<Buffer>,
    environment: Opt<Value<RenderEnvironment>>,
    spaces: Opt<Buffer>,
    spaces_prev: Opt<Buffer>,
    view_remaps: Option<Opt<Buffer>>,
    culled: Opt<Value<helio_mesh_api::CulledBatchFrameData>>,
    albedo: Port<Texture>,
    normal: Port<Texture>,
    orm: Port<Texture>,
    emissive: Port<Texture>,
    surface: Port<Texture>,
    lobes: Port<Texture>,
    specular: Port<Texture>,
    velocity: Port<Texture>,
    depth: Port<Texture>,
}

impl VgShadePorts {
    pub fn declare(io: &mut Io, run: &VgRun) -> Self {
        let columns = run_columns(run);
        let mut storage = |c: helio_core::graph::ports::Contract<Texture>| {
            io.modify(c.name, c, Access::StorageWrite)
        };
        let [albedo, normal, orm, emissive, lobes, specular, velocity] = [
            gbuffer::ALBEDO,
            gbuffer::NORMAL,
            gbuffer::ORM,
            gbuffer::EMISSIVE,
            gbuffer::LOBES,
            gbuffer::SPECULAR,
            gbuffer::VELOCITY,
        ]
        .map(&mut storage);
        Self {
            inputs: io.maybe("cull_inputs", columns.inputs),
            cull: io.maybe("cull_late_data", columns.cull),
            raster: io.maybe("raster_data", raster_columns(run).raster),
            materials: io.scene(helio_mats::MATERIALS),
            material_table: io.maybe("material_table", helio_mats::MATERIAL_TABLE),
            lights: io.scene(helio_light_api::SCENE_LIGHTS),
            environment: io.host_maybe("environment", helio_core::render_environment::ENVIRONMENT),
            spaces: io.host_maybe(
                "coordinate_spaces",
                helio_core::frame_values::COORDINATE_SPACES,
            ),
            spaces_prev: io.host_maybe(
                "coordinate_spaces_prev",
                helio_core::frame_values::COORDINATE_SPACES_PREV,
            ),
            view_remaps: run
                .chained()
                .then(|| io.maybe("view_remaps", helio_frame_api::lighting::VIEW_REMAPS)),
            culled: io.maybe("culled_batch", helio_mesh_api::CULLED_BATCH),
            albedo,
            normal,
            orm,
            emissive,
            // The final depth pass writes the tag as an attachment.
            surface: io.modify(
                gbuffer::SURFACE.name,
                gbuffer::SURFACE,
                Access::ColorAttachment,
            ),
            lobes,
            specular,
            velocity,
            depth: io.host_target("depth_target", gbuffer::DEPTH),
        }
    }
}

/// The shading as a graph pass.
pub struct VgShadePass {
    decls: Vec<PortDecl>,
    ports: VgShadePorts,
    shade: VgShade,
    debug_mode: u32,
    tau: Option<VgTauSource>,
    /// The impostor switch the switch band view compares against.
    impostor_switch: helio_mesh_api::ImpostorSwitch,
    globals: VgShadeGlobals,
    run: &'static VgRun,
    idle: Option<helio_vg_format::VgIdle>,
    gate: Option<helio_vg_format::VgRunGate>,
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
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self::for_run(
            device,
            &VgRun::DIRECT,
            &VgShadeSources::new(device, queue, None, None),
        )
    }

    /// The shading of `run` (a run drawn through another space tags its
    /// pixels with their instances' remaps, [`VgShade::with_remaps`]).
    pub fn for_run(device: &wgpu::Device, run: &'static VgRun, sources: &VgShadeSources) -> Self {
        let mut io = Io::default();
        let ports = VgShadePorts::declare(&mut io, run);
        let mut shade = VgShade::new(device, &sources.queue);
        shade.set_kernels(sources.kernels.clone());
        Self {
            decls: io.into_ports(),
            ports,
            shade: if run.chained() {
                shade.with_remaps(device)
            } else {
                shade
            },
            debug_mode: 0,
            tau: None,
            impostor_switch: Default::default(),
            globals: VgShadeGlobals::default(),
            run,
            idle: None,
            gate: None,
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

    /// Asks `idle` whether the run draws nothing ([`RenderPass::draws_nothing`]).
    pub fn with_idle(mut self, idle: helio_vg_format::VgIdle) -> Self {
        self.idle = Some(idle);
        self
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
    /// A gated run's pass is a member only while its gate is open.
    fn is_member(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.gate.as_ref().is_none_or(|gate| gate.is_open())
    }

    /// The shade's kernels and programs build off the frame.
    fn needs_frame(&self) -> bool {
        self.shade.kernels().compiling()
    }

    fn draws_nothing(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.idle.as_ref().is_some_and(|idle| idle())
    }

    fn name(&self) -> &'static str {
        self.run.names.shade
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn set_debug_mode(&mut self, mode: u32) {
        self.debug_mode = mode;
    }

    /// The debug resolve writes its colours into the G-buffer albedo.
    fn debug_view_unlit(&self, debug_mode: u32) -> bool {
        VgDebugView::from_id(debug_mode).is_some() || is_representation_view(debug_mode)
    }

    /// The views are the pipeline's, registered once by the frame's own run;
    /// the runs over a registry (`VgRun::registry`: portal chains, instance
    /// sets) draw them too through [`Self::set_debug_mode`].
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
        let environment = ctx.ports.try_value(self.ports.environment);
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
                .ports
                .rows(self.ports.lights)
                .map_or(0, |lights| lights.row_capacity()),
            ambient_intensity,
            ambient_color,
            debug_mode: self.debug_mode,
            screen_width: ctx.width as f32,
            screen_height: ctx.height as f32,
            time: ctx.time,
            render_scale: ctx.render_scale(),
            _pad: [0; 3],
        };
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(data) = ctx.try_value(self.ports.inputs) else {
            return Ok(());
        };
        let cull_inputs = data.as_inputs();
        let (Some(cull), Some(raster)) = (
            ctx.try_value(self.ports.cull),
            ctx.try_value(self.ports.raster),
        ) else {
            return Ok(());
        };
        let (Some(table), Some(materials)) = (
            ctx.try_value(self.ports.material_table),
            ctx.rows(self.ports.materials),
        ) else {
            return Ok(());
        };
        let views = table.view_refs();
        let material_textures = table.bindings(&views);
        let spaces = ctx.try_buffer(self.ports.spaces);
        let spaces_prev = ctx.try_buffer(self.ports.spaces_prev);
        let view_remaps = self.ports.view_remaps.and_then(|port| ctx.try_buffer(port));
        let [albedo, normal, orm, emissive, surface_tag, lobes, specular, velocity, depth] = [
            self.ports.albedo,
            self.ports.normal,
            self.ports.orm,
            self.ports.emissive,
            self.ports.surface,
            self.ports.lobes,
            self.ports.specular,
            self.ports.velocity,
            self.ports.depth,
        ]
        .map(|port| ctx.view(port));

        let inputs = VgShadeInputs {
            camera: ctx.camera,
            static_objects: cull_inputs.objects,
            published: cull_inputs
                .published_objects
                .zip(cull_inputs.composed_parts),
            poses: cull_inputs.poses,
            coordinate_spaces: spaces.as_ref().unwrap_or(ctx.camera),
            coordinate_spaces_prev: spaces_prev.as_ref().unwrap_or(ctx.camera),
            materials: &materials.buffer,
            material_textures,
            visible: &cull.visible_clusters,
            asset_quant: cull_inputs.stream.asset_quant,
            instances: cull_inputs.instances,
            pages: cull_inputs.stream.page_pool,
            hw_vis: &raster.vis,
            hw_depth: &raster.depth,
            scene_depth: &depth,
            sw_keys: Some(&raster.sw_keys),
            remaps: cull_inputs.remaps,
            view_remaps: view_remaps.as_ref(),
            debug: painted_mode(self.debug_mode).map(|mode| VgShadeDebug {
                mode,
                switch_pixels: self.impostor_switch.size.at(ctx.render_scale()),
                stream: cull_inputs.stream,
                cull_state: &cull.state,
                bin_capacity: cull.bin_capacity,
                tile_counters: &raster.tile_counters,
                tiles: raster.tiles,
                tau_px: self
                    .tau
                    .as_ref()
                    .map_or(1.0, |tau| tau().at(ctx.render_scale())),
            }),
        };
        let targets = VgShadeTargets {
            albedo: &albedo,
            normal: &normal,
            orm: &orm,
            emissive: &emissive,
            surface_tag: &surface_tag,
            lobes: &lobes,
            specular: &specular,
            velocity: &velocity,
            depth: &depth,
        };
        let culled = ctx.try_value(self.ports.culled);
        self.list_programs(culled.as_ref().map(|c| &*c.segments.segments));
        self.shade
            .set_classic_while_compiling(cull_inputs.classic_while_compiling);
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
