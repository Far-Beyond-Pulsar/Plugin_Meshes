//! The impostor cull (a compute pass in the frame's visibility slot) and the
//! G-buffer drawer that marches the atlases, one indirect draw a slot.

use std::sync::{Arc, Mutex};

use helio_core::frame_values::{COORDINATE_SPACES, COORDINATE_SPACES_PREV};
use helio_core::graph::ports::{Buffer, Contract, Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::shader::deferred::{DeferredCompute, DeferredRender};
use helio_core::{
    DescriptorContext, PassContext, PassIo, PortReads, PrepareContext, RenderPass,
    Result as HelioResult,
};
use helio_frame_api::gbuffer::{self, GBufferTargets};
use helio_mesh_api::{ObjectBatchFrameData, OBJECT_BATCH};

use crate::demand::{DemandList, DemandProbe};
use crate::lazy::Lazy;
use crate::stand_ins::{StandInCull, StandIns};
use crate::views::{legend, painted_by_drawer, DrawDebug, DrawDebugKit, DRAWER_VIEWS};
use crate::{
    frame_upload_budget, hull_layout, AtlasGpu, AtlasKey, HullBuilder, ImpostorAtlas,
    ImpostorRuntime, SlotView, TileBuilder, HULL_PROXY_WGSL, MARCH_WGSL, MAX_SLOTS, PROXY_WGSL,
    RAY_WGSL,
};

/// The atlases and lists the cull lays out, for the passes that draw them.
pub(crate) const DRAWS: Contract<Value<SharedDraws>> =
    Contract::value("impostor_draws", "helio.meshes.impostor_draws");
/// Bytes of a slot's indirect draw (`wgpu::util::DrawIndirectArgs`).
pub(crate) const ARGS_BYTES: u64 = helio_mesh_api::IMPOSTOR_ARGS_BYTES;
/// A proxy box's twelve triangles (`PROXY_VERTICES` of `impostor_cull.wgsl`).
pub(crate) const PROXY_VERTICES: u32 = 36;
const MIN_VISIBLE: u32 = 256;
/// Atlases whose occupancy is built in one frame: a level's atlases arriving
/// together are spread over frames.
const TILE_BUILDS_A_FRAME: usize = 4;
/// Atlases whose near hulls are built in one frame: a few hundred million
/// operations each.
const HULL_BUILDS_A_FRAME: usize = 1;

/// What the two passes of a graph share.
#[derive(Default)]
pub struct Draws {
    /// By slot: the atlas this renderer binds, drawn once every texel of it
    /// is on the device.
    atlases: Vec<Option<Held>>,
    /// Atlases of `atlases` whose texels are still going up.
    uploading: u32,
    /// When the frame before this one prepared: the wall time a frame took
    /// does not depend on the host setting the graph's delta time.
    last_prepare: Option<std::time::Instant>,
    revision: Option<u64>,
    pub(crate) visible: Option<wgpu::Buffer>,
    pub(crate) args: Option<wgpu::Buffer>,
    /// Slots the cull laid out this frame; 0: nothing to draw.
    pub(crate) slots: u32,
}

pub type SharedDraws = Arc<Mutex<Draws>>;

/// A slot's atlas as this renderer binds it.
struct Held {
    content: u128,
    version: u64,
    atlas: ImpostorAtlas,
    /// Every texel is on the device.
    resident: bool,
    /// Another resolution of the atlas coming up, drawn in this one's place
    /// once it is whole.
    incoming: Option<(u64, ImpostorAtlas)>,
}

impl Held {
    /// The atlas, once it may be drawn.
    fn drawn(&self) -> Option<&ImpostorAtlas> {
        self.resident.then_some(&self.atlas)
    }
}

impl Draws {
    /// Per slot, the texels its atlas resolves across the bounding sphere;
    /// 0: no atlas uploaded.
    pub(crate) fn atlas_texels(&self) -> impl Iterator<Item = u32> + '_ {
        self.atlases.iter().take(MAX_SLOTS as usize).map(|held| {
            held.as_ref()
                .and_then(Held::drawn)
                .map_or(0, |atlas| atlas.gpu().desc().square)
        })
    }

    /// The slot's atlas, once every texel of it is uploaded.
    pub(crate) fn atlas(&self, slot: u32) -> Option<&ImpostorAtlas> {
        self.atlases.get(slot as usize)?.as_ref()?.drawn()
    }

    /// Records the occupancy of atlases that have none yet (each once a
    /// device), a few a frame.
    fn build_tiles(
        &self,
        device: &wgpu::Device,
        pass: &mut helio_core::ComputeCmds<'_>,
        tiles: &TileBuilder,
    ) {
        let mut built = 0;
        for atlas in self.atlases.iter().flatten().filter_map(Held::drawn) {
            if built == TILE_BUILDS_A_FRAME {
                break;
            }
            built += usize::from(tiles.record(device, pass, atlas.gpu()));
        }
    }

    /// Records the near hulls of atlases that have none yet, one a frame.
    fn build_hulls(
        &self,
        device: &wgpu::Device,
        pass: &mut helio_core::ComputeCmds<'_>,
        hulls: &HullBuilder,
    ) {
        let mut built = 0;
        for atlas in self.atlases.iter().flatten().filter_map(Held::drawn) {
            if built == HULL_BUILDS_A_FRAME {
                break;
            }
            built += usize::from(hulls.record(device, pass, atlas.gpu()));
        }
    }

    /// The slot's atlas's shape, once it is uploaded.
    pub(crate) fn desc(&self, slot: u32) -> Option<&helio_impostor_format::ImpostorDesc> {
        self.atlas(slot).map(|atlas| atlas.gpu().desc())
    }

    /// Takes the runtime's slots: binds the atlases that came, finding or
    /// making their textures (shared with every renderer on the device), and
    /// lets go of what left.
    fn sync_slots(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        runtime: &ImpostorRuntime,
    ) {
        let slots = runtime.slots();
        let names = runtime.names();
        self.atlases.resize_with(slots.len(), || None);
        for (slot, (held, wanted)) in self.atlases.iter_mut().zip(slots).enumerate() {
            let Some(wanted) = wanted else {
                *held = None;
                continue;
            };
            let version = wanted.source.version;
            let name = names.get(slot).and_then(|n| n.as_deref()).unwrap_or("");
            if let Some(held) = held.as_mut().filter(|h| h.content == wanted.content) {
                if held.version == version {
                    held.incoming = None;
                    continue;
                }
                if held.incoming.as_ref().is_some_and(|(v, _)| *v == version) {
                    continue;
                }
                if held.resident {
                    // What is drawn stays until the new one is whole.
                    held.incoming = bind_atlas(device, queue, layout, runtime, &wanted, name)
                        .map(|atlas| (version, atlas));
                    continue;
                }
            }
            // A renderer built while a replacement was coming up draws the
            // atlas it replaces meanwhile.
            let replaced = wanted
                .gpu
                .clone()
                .filter(|gpu| wanted.gpu_version != version && gpu.is_complete());
            let new = bind_atlas(device, queue, layout, runtime, &wanted, name);
            *held = match replaced {
                Some(old) => Some(Held {
                    content: wanted.content,
                    version: wanted.gpu_version,
                    atlas: ImpostorAtlas::bind(device, layout, old),
                    resident: true,
                    incoming: new.map(|atlas| (version, atlas)),
                }),
                None => new.map(|atlas| Held {
                    content: wanted.content,
                    version,
                    atlas,
                    resident: false,
                    incoming: None,
                }),
            };
        }
        self.uploading = self
            .atlases
            .iter()
            .flatten()
            .filter(|h| !h.resident || h.incoming.is_some())
            .count() as u32;
    }

    /// Sends the next slices of the atlases coming up, as much as the
    /// runtime's budget allows for a frame that took `delta_time` (or the wall time since the last prepare, if longer)
    /// ([`frame_upload_budget`]), and tells the runtime of each that is
    /// complete.
    fn upload(&mut self, queue: &wgpu::Queue, runtime: &ImpostorRuntime, delta_time: f32) {
        let now = std::time::Instant::now();
        let waited = self
            .last_prepare
            .replace(now)
            .map_or(0.0, |before| now.duration_since(before).as_secs_f32());
        crate::release_idle_atlases();
        if self.uploading == 0 {
            return;
        }
        let budget = frame_upload_budget(runtime.upload_budget(), delta_time.max(waited));
        let mut room = if budget == 0 { u64::MAX } else { budget };
        for held in self.atlases.iter_mut().flatten() {
            if !held.resident {
                let gpu = held.atlas.gpu();
                room = room.saturating_sub(gpu.advance(queue, room));
                if gpu.is_complete() {
                    held.resident = true;
                    self.uploading -= 1;
                    runtime.mark_resident(held.content, held.version);
                }
            } else if let Some((version, atlas)) = held.incoming.take() {
                room = room.saturating_sub(atlas.gpu().advance(queue, room));
                if atlas.gpu().is_complete() {
                    let old = std::mem::replace(&mut held.atlas, atlas);
                    held.version = version;
                    self.uploading -= 1;
                    runtime.swapped(held.content, version, held.atlas.gpu().clone());
                    crate::unretain(old.gpu());
                } else {
                    held.incoming = Some((version, atlas));
                }
            }
            if room == 0 {
                break;
            }
        }
    }

    /// The runtime revision the atlases were uploaded from.
    pub(crate) fn revision(&self) -> Option<u64> {
        self.revision
    }
}

/// The atlas of `wanted` bound for this renderer: the textures a renderer on
/// the device already made, or new ones for its texels.
fn bind_atlas(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    runtime: &ImpostorRuntime,
    wanted: &SlotView,
    name: &str,
) -> Option<ImpostorAtlas> {
    let key = AtlasKey {
        content: wanted.content,
        version: wanted.source.version,
    };
    let gpu = wanted
        .gpu
        .clone()
        .filter(|_| wanted.gpu_version == key.version)
        .or_else(|| AtlasGpu::shared(device, key))
        .or_else(|| {
            let texels = wanted.source.data.clone()?;
            if !AtlasGpu::can_take(device, &texels) {
                // Block-compressed for another device: drawn as geometry here.
                log::error!(
                    "impostor: {name} is block compressed and this device cannot sample BC"
                );
                return None;
            }
            Some(AtlasGpu::new(device, queue, texels, name, Some(key)))
        });
    let Some(gpu) = gpu else {
        // Neither textures nor texels: the host loads it again.
        runtime.starve(key.content, key.version);
        return None;
    };
    runtime.attach(key.content, key.version, gpu.clone());
    Some(ImpostorAtlas::bind(device, layout, gpu))
}

pub(crate) fn lock(shared: &SharedDraws) -> std::sync::MutexGuard<'_, Draws> {
    shared
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct CullUniforms {
    frustum_planes: [[f32; 4]; 6],
    view_height: f32,
    switch_pixels: f32,
    slot_count: u32,
    dissolve_band: f32,
}

/// The cull's uniforms for the frame's view over `slots` atlas slots.
pub(crate) fn cull_uniforms(
    ctx: &PrepareContext,
    switch: helio_mesh_api::ImpostorSwitch,
    slots: u32,
) -> CullUniforms {
    CullUniforms {
        frustum_planes: helio_core::depth::frustum_planes(ctx.camera_data.view_proj),
        view_height: ctx.height as f32,
        switch_pixels: switch.size.at(ctx.render_scale()),
        slot_count: slots,
        dissolve_band: switch.dissolve_band,
    }
}

/// The cull's bindings (`impostor_cull.wgsl`, group 0).
pub(crate) fn cull_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let cs = wgpu::ShaderStages::COMPUTE;
    let read = wgpu::BufferBindingType::Storage { read_only: true };
    let write = wgpu::BufferBindingType::Storage { read_only: false };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Impostor Cull"),
        entries: &[
            buffer_entry(0, cs, read),
            buffer_entry(1, cs, wgpu::BufferBindingType::Uniform),
            buffer_entry(2, cs, read),
            buffer_entry(3, cs, read),
            buffer_entry(4, cs, read),
            buffer_entry(5, cs, read),
            buffer_entry(6, cs, write),
            buffer_entry(7, cs, write),
            buffer_entry(8, cs, write),
        ],
    })
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Globals {
    screen: [f32; 2],
    frame: u32,
    drawn_normals: u32,
    /// `ImpostorSwitch`: its size in the frame's pixels and `dissolve_band`, what the drawer dissolves with.
    switch_pixels: f32,
    dissolve_band: f32,
    render_scale: f32,
    _pad: u32,
}

impl Globals {
    /// The drawer's globals this frame.
    pub(crate) fn new(
        ctx: &PrepareContext,
        runtime: &ImpostorRuntime,
        switch: helio_mesh_api::ImpostorSwitch,
    ) -> Self {
        Self {
            screen: [ctx.width as f32, ctx.height as f32],
            frame: ctx.frame_num as u32,
            drawn_normals: u32::from(runtime.drawn_leaf_normals()),
            switch_pixels: switch.size.at(ctx.render_scale()),
            dissolve_band: switch.dissolve_band,
            render_scale: ctx.render_scale(),
            _pad: 0,
        }
    }
}

pub(crate) fn buffer_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BufferBindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bind(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .enumerate()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

const SNIPPETS: [helio_core::shader::ShaderSnippet; 7] = [
    helio_mesh_api::IMPOSTOR_MEAN_SNIPPET,
    helio_mesh_api::DRAW_ROWS_SNIPPET,
    helio_mesh_api::REPRESENTATION_ROWS_SNIPPET,
    helio_mesh_api::REPRESENTATION_SNIPPET,
    helio_frame_api::gbuffer::OUTPUT_SNIPPET,
    helio_frame_api::gbuffer::MOTION_SNIPPET,
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
];

/// The demand shader as given to the shader loader.
pub fn demand_source() -> &'static str {
    crate::demand::source()
}

/// The cull shader as given to the shader loader.
pub fn cull_source() -> &'static str {
    include_str!("../shaders/impostor_cull.wgsl")
}

/// [`draw_source`] with the fragment entry's depth declared conservative: a
/// hit lies inside the proxy box, never nearer than the box face the fragment
/// rasterised (`fs_main` clamps it so under `IMPOSTOR_CONSERVATIVE_DEPTH`),
/// so with reversed depth the written
/// depth is less than or equal to the rasterised one and the depth test may
/// run before the march. Occluded proxy fragments are then never marched.
/// Needs `SHADER_EARLY_DEPTH_TEST` on the device.
pub fn conservative_draw_source() -> String {
    debug_assert_eq!(
        helio_core::depth::NEARER_EQUAL,
        wgpu::CompareFunction::GreaterEqual
    );
    // A checkout may have CRLF line endings, which the pattern below would miss.
    draw_source().replace("\r\n", "\n").replacen(
        "@fragment\nfn fs_main(",
        "@fragment @early_depth_test(less_equal)\nfn fs_main(",
        1,
    )
}

/// The drawer's shader as given to the shader loader.
pub fn draw_source() -> String {
    format!(
        "{}\n{MARCH_WGSL}\n{RAY_WGSL}\n{PROXY_WGSL}\n{HULL_PROXY_WGSL}",
        include_str!("../shaders/impostor_gbuffer.wgsl")
    )
}

/// The snippets both shaders opt into.
pub fn snippets() -> &'static [helio_core::shader::ShaderSnippet] {
    &SNIPPETS
}

/// The ports of [`ImpostorCullPass`].
#[derive(Clone, Copy)]
pub struct ImpostorCullPorts {
    batch: Opt<Value<ObjectBatchFrameData>>,
    representation: Port<Buffer>,
    coords: Opt<Buffer>,
    draws: Port<Value<SharedDraws>>,
}

impl Ports for ImpostorCullPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            batch: io.maybe("object_batch", OBJECT_BATCH),
            representation: io.scene(helio_mesh_api::CLASSIC_SUPPRESSED),
            coords: io.host_maybe("coordinate_spaces", COORDINATE_SPACES),
            draws: io.publish("impostor_draws", DRAWS),
        }
    }
}

/// The ports of [`ImpostorGBufferPass`].
#[derive(Clone, Copy)]
pub struct ImpostorGBufferPorts {
    draws: Opt<Value<SharedDraws>>,
    batch: Opt<Value<ObjectBatchFrameData>>,
    coords: Opt<Buffer>,
    coords_prev: Opt<Buffer>,
    targets: GBufferTargets,
    depth: Port<Texture>,
}

impl Ports for ImpostorGBufferPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            draws: io.maybe("impostor_draws", DRAWS),
            batch: io.maybe("object_batch", OBJECT_BATCH),
            coords: io.host_maybe("coordinate_spaces", COORDINATE_SPACES),
            coords_prev: io.host_maybe("coordinate_spaces_prev", COORDINATE_SPACES_PREV),
            targets: GBufferTargets::declare(io),
            depth: io.draw("depth", gbuffer::DEPTH),
        }
    }
}

/// The layout of the atlases the drawer binds.
pub(crate) fn atlas_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    ImpostorAtlas::layout(device, wgpu::ShaderStages::VERTEX_FRAGMENT)
}

/// Counts, lays out and lists each slot's instances for the view.
pub struct ImpostorCullPass {
    runtime: ImpostorRuntime,
    shared: SharedDraws,
    switch: helio_mesh_api::ImpostorSwitch,
    layout: wgpu::BindGroupLayout,
    pipelines: [DeferredCompute; 3],
    atlas_layout: wgpu::BindGroupLayout,
    tiles: TileBuilder,
    /// Builds the near hulls, with `impostors.near_hull` on.
    hulls: Option<HullBuilder>,
    uniforms: wgpu::Buffer,
    stats: helio_core::stats::FrameStats,
    /// Instances other plugins offer, measured with the batch's.
    sources: Vec<helio_mesh_api::ImpostorSources>,
    /// The meshes with no object in the world, culled as the batch's.
    stand_ins: Option<StandInCull>,
    demand: DemandProbe,
    decls: Vec<PortDecl>,
    ports: ImpostorCullPorts,
}

impl ImpostorCullPass {
    pub fn new(
        device: &wgpu::Device,
        runtime: ImpostorRuntime,
        shared: SharedDraws,
        switch: helio_mesh_api::ImpostorSwitch,
        draw_distance: f32,
        stats: &helio_core::stats::FrameStats,
    ) -> Self {
        let layout = cull_layout(device);
        let mut constants = stats.slot_constants(&[
            ("STAT_INSTANCES", helio_mesh_api::stats::IMPOSTOR_INSTANCES),
            (
                "STAT_AS_GEOMETRY",
                helio_mesh_api::stats::IMPOSTOR_AS_GEOMETRY,
            ),
            (
                "STAT_FRUSTUM_CULLED",
                helio_mesh_api::stats::IMPOSTOR_FRUSTUM_CULLED,
            ),
            (
                "STAT_DISTANCE_CULLED",
                helio_mesh_api::stats::IMPOSTOR_DISTANCE_CULLED,
            ),
        ]);
        constants.push(("IMPOSTOR_DRAW_DISTANCE", f64::from(draw_distance.max(0.0))));
        let module =
            helio_core::shader::module_with(device, "Impostor Cull", cull_source(), snippets());
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Impostor Cull"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipelines = ["cs_count", "cs_layout", "cs_list"].map(|entry| {
            helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    cache: None,
                },
            )
        });
        let (decls, ports) = ImpostorCullPorts::declared(Vec::new());
        Self {
            decls,
            ports,
            runtime,
            shared,
            switch,
            layout,
            pipelines,
            atlas_layout: atlas_layout(device),
            tiles: TileBuilder::new(device),
            hulls: None,
            stats: stats.clone(),
            sources: Vec::new(),
            stand_ins: None,
            demand: DemandProbe::new(device),
            uniforms: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Impostor Cull Uniforms"),
                size: std::mem::size_of::<CullUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        }
    }

    /// Also builds the atlases' near hulls (`impostors.near_hull`).
    pub fn with_near_hull(mut self, device: &wgpu::Device, on: bool) -> Self {
        self.hulls = on.then(|| HullBuilder::new(device));
        self
    }

    /// The offers whose instances the frames' demand also measures.
    pub fn with_sources(mut self, sources: helio_mesh_api::ImpostorSources) -> Self {
        self.sources.push(sources);
        self
    }

    /// Also lists `stand_ins`, for the drawer of `sources`.
    pub fn with_stand_ins(
        mut self,
        device: &wgpu::Device,
        stand_ins: StandIns,
        sources: &helio_mesh_api::ImpostorSources,
    ) -> Self {
        self.stand_ins = Some(StandInCull::new(device, stand_ins, sources));
        self
    }
}

impl RenderPass for ImpostorCullPass {
    fn name(&self) -> &'static str {
        "ImpostorCull"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish(self.ports.draws, self.shared.clone());
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let mut draws = lock(&self.shared);
        let draws = &mut *draws;
        let revision = self.runtime.revision();
        if draws.revision != Some(revision) {
            draws.revision = Some(revision);
            draws.sync_slots(ctx.device, ctx.queue, &self.atlas_layout, &self.runtime);
        }
        self.demand.collect(&self.runtime, ctx.frame_num);
        // A few slices a frame, not a whole atlas in one write.
        draws.upload(ctx.queue, &self.runtime, ctx.delta_time);
        let batch = ctx.ports.try_value(self.ports.batch);
        let used = self.switch.size.0 > 0.0 && draws.atlases.iter().any(Option::is_some);
        draws.slots = 0;
        if batch.is_some() && used {
            draws.slots = (draws.atlases.len() as u32).min(MAX_SLOTS);
        }
        if let Some(stand_ins) = &self.stand_ins {
            stand_ins.prepare(ctx, draws.slots);
        }
        let Some(batch) = batch.filter(|_| used) else {
            return Ok(());
        };
        let rows = helio_mesh_api::DrawSlots::len_of(
            batch.instances.size(),
            std::mem::size_of::<helio_mesh_api::GpuInstanceData>() as u64,
        )
        .max(MIN_VISIBLE);
        if draws
            .visible
            .as_ref()
            .is_none_or(|b| b.size() < u64::from(rows) * 4)
        {
            draws.visible = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Impostor Visible"),
                size: u64::from(rows.next_power_of_two()) * 4,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
        }
        if draws.args.is_none() {
            draws.args = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Impostor Draws"),
                size: u64::from(MAX_SLOTS) * ARGS_BYTES,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let uniforms = cull_uniforms(ctx, self.switch, draws.slots);
        ctx.queue
            .write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&uniforms));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let mut draws = lock(&self.shared);
        if draws.slots == 0 {
            return Ok(());
        }
        let batch = ctx.try_value(self.ports.batch);
        let coords = ctx.try_buffer(self.ports.coords);
        let representation = ctx.rows(self.ports.representation);
        let (Some(batch), Some(coords), Some(representation), Some(args), Some(visible)) = (
            batch,
            coords,
            representation,
            draws.args.clone(),
            draws.visible.clone(),
        ) else {
            draws.slots = 0;
            return Ok(());
        };
        // Rebuilt a frame: the batch and scene buffers may have reallocated.
        let group = bind(
            ctx.device,
            "Impostor Cull",
            &self.layout,
            &[
                ctx.camera,
                &self.uniforms,
                &batch.instances,
                &batch.draw_calls,
                &representation.buffer,
                &coords,
                &args,
                &visible,
                self.stats.buffer(),
            ],
        );
        let slot_bytes = u64::from(draws.slots) * ARGS_BYTES;
        // Before the demand below, which measures every offer's lists.
        let stand_ins = self.stand_ins.as_mut().and_then(|stand_ins| {
            stand_ins.list(
                ctx.device,
                draws.slots,
                |[uniforms, instances, groups, representation, args, visible]| {
                    bind(
                        ctx.device,
                        "Impostor Stand-In Cull",
                        &self.layout,
                        &[
                            ctx.camera,
                            uniforms,
                            instances,
                            groups,
                            representation,
                            &coords,
                            args,
                            visible,
                            self.stats.buffer(),
                        ],
                    )
                },
            )
        });
        // What the views sample of each atlas, while the host asks: the
        // batch's lists and every offer's.
        let mut lists = Vec::new();
        if self.runtime.demand_wanted() && self.demand.free() {
            lists.push(DemandList {
                instances: batch.instances.clone(),
                visible: visible.clone(),
                args: args.clone(),
                slots: draws.slots,
                bands: 1,
            });
            lists.extend(
                self.sources
                    .iter()
                    .flat_map(|sources| sources.sources())
                    .filter_map(|source| source.buffers())
                    .filter(|offer| offer.slots > 0)
                    .map(|offer| DemandList {
                        slots: offer.slots.min(draws.slots),
                        bands: offer.bands.clamp(1, helio_mesh_api::IMPOSTOR_MAX_BANDS),
                        instances: offer.instances,
                        visible: offer.visible,
                        args: offer.args,
                    }),
            );
        }
        let measured = self.demand.prepare(ctx, &lists, &coords);
        let mut cmds = ctx.graphics_cmds();
        cmds.clear_buffer(&args, 0, Some(slot_bytes));
        if let Some(work) = &stand_ins {
            cmds.clear_buffer(&work.args, 0, Some(slot_bytes));
        }
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ImpostorCull"),
            timestamp_writes: None,
        });
        draws.build_tiles(ctx.device, &mut pass, &self.tiles);
        if let Some(hulls) = &self.hulls {
            draws.build_hulls(ctx.device, &mut pass, hulls);
        }
        pass.set_bind_group(0, &group, &[]);
        pass.set_pipeline(&self.pipelines[0]);
        pass.dispatch_workgroups_indirect(
            &batch.group_dispatch.buffer,
            batch.group_dispatch.offset,
        );
        pass.set_pipeline(&self.pipelines[1]);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&self.pipelines[2]);
        pass.dispatch_workgroups_indirect(
            &batch.group_dispatch.buffer,
            batch.group_dispatch.offset,
        );
        if let Some(work) = &stand_ins {
            pass.set_bind_group(0, &work.group, &[]);
            for (pipeline, workgroups) in
                self.pipelines
                    .iter()
                    .zip([work.workgroups, 1, work.workgroups])
            {
                pass.set_pipeline(pipeline);
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
        }
        self.demand.record(&mut pass, &measured);
        drop(pass);
        self.demand.copy(&mut cmds, &measured, ctx.frame_num);
        Ok(())
    }
}

/// The G-buffer drawer.
pub struct ImpostorGBufferPass {
    runtime: ImpostorRuntime,
    decls: Vec<PortDecl>,
    ports: ImpostorGBufferPorts,
    layout: wgpu::BindGroupLayout,
    pipeline: DeferredRender,
    /// The same draw with the far rectangle's vertex entry (`vs_far`), without culling: the bands past
    /// an offer's `near_bands`.
    far_pipeline: DeferredRender,
    globals: wgpu::Buffer,
    draw_slots: helio_mesh_api::DrawSlots,
    view: helio_core::view::ViewDescription,
    switch: helio_mesh_api::ImpostorSwitch,
    /// The march's pipeline constants (Quality settings).
    march: crate::ImpostorMarch,
    stats: helio_core::stats::FrameStats,
    mode: u32,
    /// The program that counts and paints the drawer's views, made when first
    /// asked for.
    debug: Lazy<DrawDebugKit>,
    /// Instances other plugins offer, drawn after the batch's.
    sources: helio_mesh_api::ImpostorSources,
    /// The far proxy as the box's silhouette hexagon, for sources that write
    /// its vertex count.
    hexagon_pipeline: DeferredRender,
    /// The near proxy as the outline of the atlas's near hull, where
    /// `impostors.near_hull` is on: its pipeline and the layout of group 2.
    near_hull: Option<(DeferredRender, wgpu::BindGroupLayout)>,
    /// The other way to draw the same lists (`impostors.march_path`).
    compute: Option<crate::compute::ComputeMarch>,
    /// This frame draws by `compute`.
    compute_frame: bool,
    /// The drawer of the second batch (`ImpostorLateSources`): offers only.
    late: bool,
}

impl ImpostorGBufferPass {
    // What a graph sets this drawer up with, each from its own setting.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        runtime: ImpostorRuntime,
        view: helio_core::view::ViewDescription,
        switch: helio_mesh_api::ImpostorSwitch,
        march: crate::ImpostorMarch,
        stats: &helio_core::stats::FrameStats,
        near_hull: bool,
    ) -> Self {
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Impostor GBuffer"),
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
        let conservative = device
            .features()
            .contains(wgpu::Features::SHADER_EARLY_DEPTH_TEST);
        let source = if conservative {
            conservative_draw_source()
        } else {
            draw_source()
        };
        let module = helio_core::shader::module_with(
            device,
            "Impostor GBuffer",
            source.as_str(),
            snippets(),
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Impostor GBuffer"),
            bind_group_layouts: &[Some(&layout), Some(&atlas)],
            immediate_size: 0,
        });
        let mut constants = vec![(
            helio_frame_api::view::CLIP_CONSTANT,
            f64::from(u8::from(view.clipped)),
        )];
        constants.extend(march.constants());
        constants.push((
            "IMPOSTOR_CONSERVATIVE_DEPTH",
            f64::from(u8::from(conservative)),
        ));
        let targets = helio_frame_api::gbuffer::color_targets();
        let hexagon = [("IMPOSTOR_FAR_HEXAGON", 1.0)];
        let make = |layout: &wgpu::PipelineLayout,
                    entry: &str,
                    cull_mode: Option<wgpu::Face>,
                    vertex: &[(&str, f64)]| {
            helio_core::shader::create_render_pipeline_deferred(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some("Impostor GBuffer"),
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
                        targets: &targets,
                    }),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        let pipeline = make(&pipeline_layout, "vs_main", Some(wgpu::Face::Back), &[]);
        let far_pipeline = make(&pipeline_layout, "vs_far", None, &[]);
        let hexagon_pipeline = make(&pipeline_layout, "vs_far", None, &hexagon);
        let near_hull = near_hull.then(|| {
            let hulls = hull_layout(device);
            let with_hulls = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Impostor GBuffer Hull"),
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
        let (decls, ports) = ImpostorGBufferPorts::declared(Vec::new());
        Self {
            decls,
            ports,
            runtime,
            layout,
            pipeline,
            far_pipeline,
            globals: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Impostor Globals"),
                size: std::mem::size_of::<Globals>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            draw_slots: Default::default(),
            view,
            switch,
            march,
            stats: stats.clone(),
            mode: 0,
            debug: Lazy::new(),
            sources: Default::default(),
            hexagon_pipeline,
            near_hull,
            compute: None,
            compute_frame: false,
            late: false,
        }
    }

    /// Draws the instances offered through `sources` after the object batch's.
    pub fn with_sources(mut self, sources: helio_mesh_api::ImpostorSources) -> Self {
        self.sources = sources;
        self
    }

    /// Draws by the compute march where `settings` ask for it and the device
    /// can run it.
    pub fn with_compute(mut self, device: &wgpu::Device, settings: crate::ImpostorCompute) -> Self {
        if settings.enabled {
            self.compute = crate::compute::ComputeMarch::new(device, settings);
        }
        self
    }

    /// The drawer of a second batch: its sources ([`helio_mesh_api::ImpostorLateSources`])
    /// only, none of the object batch's instances.
    pub fn late(mut self) -> Self {
        self.late = true;
        self
    }

    /// Whether the frame draws with the debug program: a view it paints is
    /// selected, or the pixel counts are asked for.
    fn wants_debug(&self) -> bool {
        painted_by_drawer(self.mode) || self.runtime.count_pixels()
    }
}

impl RenderPass for ImpostorGBufferPass {
    fn name(&self) -> &'static str {
        if self.late {
            "ImpostorGBufferLate"
        } else {
            "ImpostorGBuffer"
        }
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        ctx: &DescriptorContext<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        // The compute march records its own passes; the late drawer has
        // nothing to open one for without offers.
        if self.compute_frame || (self.late && self.sources.sources().is_empty()) {
            return None;
        }
        let targets = self.ports.targets.ports();
        let attachments: [Option<wgpu::RenderPassColorAttachment<'a>>; 8] =
            std::array::from_fn(|i| {
                Some(wgpu::RenderPassColorAttachment {
                    view: ctx.ports.view(targets[i]),
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: ctx.load_op(targets[i], gbuffer::TARGET_CLEARS[i]),
                        store: wgpu::StoreOp::Store,
                    },
                })
            });
        Some(wgpu::RenderPassDescriptor {
            label: Some("ImpostorGBuffer"),
            color_attachments: storage.retain_boxed_slice(Box::new(attachments)),
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: ctx.ports.view(self.ports.depth),
                depth_ops: Some(wgpu::Operations {
                    load: ctx.load_op(self.ports.depth, helio_core::depth::CLEAR),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn set_debug_mode(&mut self, mode: u32) {
        self.mode = mode;
    }

    fn debug_view_unlit(&self, debug_mode: u32) -> bool {
        painted_by_drawer(debug_mode)
    }

    fn debug_views(&self) -> &'static [helio_core::DebugViewDescriptor] {
        // One drawer lists them.
        if self.late {
            &[]
        } else {
            &DRAWER_VIEWS
        }
    }

    fn debug_view_legend(&self, debug_mode: u32) -> Option<helio_core::DebugViewLegend> {
        legend(debug_mode)
    }

    fn debug_view_category(&self, _debug_mode: u32) -> &'static str {
        helio_mesh_api::IMPOSTOR_DEBUG_CATEGORY
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let globals = Globals::new(ctx, &self.runtime, self.switch);
        ctx.queue
            .write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
        if self.wants_debug() {
            let (view, stats, march) = (self.view, self.stats.clone(), self.march);
            let near_hull = self.near_hull.is_some();
            let params = DrawDebug {
                view: self.mode,
                switch_pixels: self.switch.size.at(ctx.render_scale()),
                instances: self
                    .stats
                    .latest()
                    .get(helio_mesh_api::stats::IMPOSTOR_INSTANCES)
                    .unwrap_or(0) as u32,
                _pad: 0,
            };
            // The plain program draws until this one is made.
            if let Some(kit) = self.debug.poll(
                ctx.device,
                "Compile impostor debug program",
                "the impostor drawer's views and pixel counts are unavailable",
                move |device| DrawDebugKit::new(device, view, march, &stats, near_hull),
            ) {
                ctx.queue
                    .write_buffer(&kit.params, 0, bytemuck::bytes_of(&params));
            }
        }
        // The debug views and counts are the raster program's.
        self.compute_frame = false;
        if !self.wants_debug() {
            let resident = ctx.ports.try_value(self.ports.draws).map_or(0, |shared| {
                let draws = lock(&shared);
                (0..draws.slots)
                    .filter(|&slot| draws.atlas(slot).is_some())
                    .count()
            });
            let (view, march, stats) = (self.view, self.march, self.stats.clone());
            if let Some(compute) = self.compute.as_mut() {
                self.compute_frame = compute.ready(ctx.device, resident, view, march, &stats);
            }
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(shared) = ctx.try_value(self.ports.draws) else {
            return Ok(());
        };
        let draws = lock(&shared);
        if draws.slots == 0 {
            return Ok(());
        }
        let batch = ctx.try_value(self.ports.batch);
        let coords = ctx.try_buffer(self.ports.coords);
        let coords_prev = ctx.try_buffer(self.ports.coords_prev);
        let (Some(batch), Some(coords), Some(coords_prev), Some(args), Some(visible)) = (
            batch,
            coords,
            coords_prev,
            draws.args.as_ref(),
            draws.visible.as_ref(),
        ) else {
            return Ok(());
        };
        // What other plugins offer: their instances and lists in place of the
        // batch's, the same bindings otherwise.
        let offered: Vec<helio_mesh_api::ImpostorSourceBuffers> = self
            .sources
            .sources()
            .iter()
            .filter_map(|source| source.buffers())
            .filter(|offer| offer.slots > 0)
            .collect();
        if self.late && offered.is_empty() {
            return Ok(());
        }
        if self.compute_frame {
            let mut lists = Vec::with_capacity(offered.len() + 1);
            if !self.late {
                lists.push(crate::compute::Source {
                    instances: &batch.instances,
                    visible,
                    args,
                    slots: draws.slots,
                    bands: 1,
                });
            }
            lists.extend(offered.iter().map(|offer| crate::compute::Source {
                instances: &offer.instances,
                visible: &offer.visible,
                args: &offer.args,
                slots: offer.slots.min(draws.slots),
                bands: offer.bands,
            }));
            let views = self.ports.targets.ports().map(|port| ctx.view(port));
            let depth = ctx.view(self.ports.depth);
            if let Some(compute) = self.compute.as_mut() {
                compute.record(
                    ctx,
                    &draws,
                    &self.globals,
                    [&coords, &coords_prev],
                    &lists,
                    std::array::from_fn(|i| &views[i]),
                    &depth,
                );
            }
            return Ok(());
        }
        let kit = self.debug.get().filter(|_| self.wants_debug());
        let mut buffers = vec![
            ctx.camera,
            &self.globals,
            &batch.instances,
            visible,
            &coords,
            &coords_prev,
        ];
        let (layout, pipeline) = match kit {
            Some(kit) => {
                buffers.extend([&kit.params, self.stats.buffer()]);
                (&kit.layout, &kit.pipeline)
            }
            None => (&self.layout, &*self.pipeline),
        };
        let group = bind(ctx.device, "Impostor GBuffer", layout, &buffers);
        let offered_groups: Vec<wgpu::BindGroup> = offered
            .iter()
            .map(|offer| {
                let mut buffers = buffers.clone();
                buffers[2] = &offer.instances;
                buffers[3] = &offer.visible;
                bind(ctx.device, "Impostor GBuffer Source", layout, &buffers)
            })
            .collect();
        let rows = offered
            .iter()
            .map(|offer| (offer.visible.size() / 4) as u32)
            .fold((visible.size() / 4) as u32, u32::max);
        let slots = self.draw_slots.buffer(ctx.device, rows);
        // The near draws with hulls: their pipeline and layout of group 2. The debug
        // program counts and paints what they launch.
        let hull = match kit {
            Some(kit) => kit
                .hull_pipeline
                .as_ref()
                .zip(self.near_hull.as_ref().map(|h| &h.1)),
            None => self
                .near_hull
                .as_ref()
                .map(|(hull, layout)| (&**hull, layout)),
        };
        // Each slot's hulls, once built; the box draws until then.
        let hull_groups: Vec<Option<&wgpu::BindGroup>> = (0..draws.slots)
            .map(|slot| {
                let (_, layout) = hull?;
                draws.atlas(slot)?.hull_group(ctx.device, layout)
            })
            .collect();
        let Some(mut pass) = ctx.render_cmds() else {
            return Ok(());
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.set_vertex_buffer(0, slots.slice(..));
        for slot in 0..draws.slots {
            if self.late {
                break;
            }
            if let Some(atlas) = draws.atlas(slot) {
                match (hull, hull_groups[slot as usize]) {
                    (Some((hull, _)), Some(group)) => {
                        pass.set_pipeline(hull);
                        pass.set_bind_group(2, group, &[]);
                    }
                    _ => pass.set_pipeline(pipeline),
                }
                pass.set_bind_group(1, atlas.bind_group(), &[]);
                pass.draw_indirect(args, u64::from(slot) * ARGS_BYTES);
            }
        }
        let hexagon = self.sources.far_hexagon();
        for (offer, group) in offered.iter().zip(&offered_groups) {
            pass.set_bind_group(0, group, &[]);
            // Nearest band first: what it covers rejects the proxies behind it before their
            // atlas is marched. A slot's atlas is bound again for each band.
            for band in 0..offer.bands.clamp(1, helio_mesh_api::IMPOSTOR_MAX_BANDS) {
                // The far bands draw their proxies, in the debug program too.
                let far = band >= offer.near_bands;
                pass.set_pipeline(match (far, kit) {
                    (true, Some(kit)) if hexagon => &kit.hexagon_pipeline,
                    (true, Some(kit)) => &kit.far_pipeline,
                    (true, None) if hexagon => &*self.hexagon_pipeline,
                    (true, None) => &*self.far_pipeline,
                    (false, _) => pipeline,
                });
                for slot in 0..offer.slots.min(draws.slots) {
                    if let Some(atlas) = draws.atlas(slot) {
                        if !far {
                            match (hull, hull_groups[slot as usize]) {
                                (Some((hull, _)), Some(group)) => {
                                    pass.set_pipeline(hull);
                                    pass.set_bind_group(2, group, &[]);
                                }
                                _ => pass.set_pipeline(pipeline),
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
        Ok(())
    }
}
