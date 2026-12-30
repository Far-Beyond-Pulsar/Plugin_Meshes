//! The sun's shadows of impostor casters traced per pixel instead of cast
//! into the sun's faces (setting `impostors.traced_shadows`, on by default).
//!
//! [`TraceGridPass`] lists, on the GPU, the static instances
//! `mesh_traced_caster` names in a grid across the sun, rebuilt only when the
//! sun, the window round the eye or the casters change. The shadow caster
//! cull leaves the same instances out of the sun's faces
//! ([`helio_mesh_api::ShadowProxyDrawer::traced_sun`]). [`TracePass`] sends a
//! ray from every surface of the G-buffer towards the sun and writes the
//! occluders' [`DIRECTIONAL_VISIBILITY`] (one layer, the sun's, named in
//! [`DIRECTIONAL_VISIBILITY_LIGHTS`]), which the lighting multiplies into the shadow maps' term (terrain, grass
//! and everything else still cast into them). [`TraceDebugPass`] draws the
//! debug views.
//!
//! With the setting off the graph has none of these passes, and no shader,
//! layout or pipeline of the tracer exists; changing the setting rebuilds the
//! graph. With it on, they are made on a task ([`Lazy`]) inside the device's
//! error scopes: what the device rejects is logged once, nothing is traced and
//! every caster stays in the shadow maps; the graph is never taken down.
//!
//! Not traced: movable instances (they cast their geometry into the dynamic
//! layer), instances without a resident atlas, in another coordinate space or
//! over [`helio_mesh_api::TRACED_MAX_RADIUS`], and slots past
//! [`helio_mesh_api::TRACED_SLOTS`]: all of those keep their shadow maps.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use helio_core::frame_values::COORDINATE_SPACES;
use helio_core::graph::ports::{
    Buffer, Contract, Io, Layout, Opt, Port, PortDecl, Ports, Texture, Value,
};
use helio_core::{
    DebugViewDescriptor, DebugViewLegend, DebugViewLegendStop, PassContext, PassIo, PortReads,
    RenderPass, Result as HelioResult,
};
use helio_frame_api::gbuffer;
use helio_frame_api::history;
use helio_frame_api::lighting::{
    DIRECTIONAL_VISIBILITY, DIRECTIONAL_VISIBILITY_LIGHTS, DIRECTIONAL_VISIBILITY_LIGHTS_BYTES,
};
use helio_mesh_api::{ObjectBatchFrameData, OBJECT_BATCH, TRACED_SLOTS};

use crate::pass::{lock, SharedDraws, DRAWS};
use crate::{GpuImpostorDesc, ImpostorRuntime, PROXY_WGSL, VIEWS_WGSL};

mod map;
pub use map::*;

/// Debug view: the traced term alone.
pub const DEBUG_TERM: u32 = 72;
/// Debug view: casters listed in each pixel's grid cell.
pub const DEBUG_CELLS: u32 = 73;
/// Debug view: casters marched from each pixel.
pub const DEBUG_ENTERED: u32 = 74;
/// Debug view: march steps of each pixel.
pub const DEBUG_STEPS: u32 = 75;

/// Frame statistics (`helio_core::stats`), from the grid's last build.
pub const STAT_TREES: &str = "impostors.traced_casters";
pub const STAT_REFS: &str = "impostors.traced_grid_references";
pub const STAT_DROPPED: &str = "impostors.traced_grid_references_dropped";
/// Caster sections that ask for an impostor whose atlas is not ready (they
/// cast their geometry).
pub const STAT_NOT_READY: &str = "impostors.traced_sections_without_atlas";
/// Caster instances with an atlas that stay in the shadow maps (movable, too
/// large, another space or a slot past the tracer's).
pub const STAT_NOT_TRACED: &str = "impostors.traced_casters_left_to_maps";
pub const STAT_CELLS: &str = "impostors.traced_grid_cells_used";
pub const STAT_LONGEST: &str = "impostors.traced_grid_longest_cell";
pub const STAT_BUILDS: &str = "impostors.traced_grid_builds";
pub const STAT_GRID_BYTES: &str = "impostors.traced_grid_bytes";
pub const STAT_IMAGE_BYTES: &str = "impostors.traced_image_bytes";
/// Casters with no instance row the sources may add to a build (`helio_mesh_api::TracedCasterSource`).
pub const STAT_PLACED_CAPACITY: &str = "impostors.traced_placed_capacity";
/// Frames the grid pass traced anything (atlas slots and a reason to: a cull, a debug view or a source).
pub const STAT_TRACING: &str = "impostors.traced_frames";
/// Passes of the tracer whose shaders the device rejected.
pub const STAT_FAILED: &str = "impostors.traced_unavailable";
/// Pixels whose lookup stopped at its work bound with casters left in the cell
/// (`traced_core.wgsl`, `TRACED_MAX_REFS` and `TRACED_PIXEL_STEPS`): their shadow
/// misses those casters. 0 while every cell is walked whole.
pub const STAT_LOOKUPS_CUT: &str = "impostors.traced_lookups_cut";
/// The most march steps one pixel took in the frame (bound: `TRACED_PIXEL_STEPS`
/// plus one march).
pub const STAT_PIXEL_STEPS_MOST: &str = "impostors.traced_pixel_steps_most";
const GPU_STATS: [&str; 8] = [
    STAT_TREES,
    STAT_REFS,
    STAT_DROPPED,
    STAT_NOT_READY,
    STAT_NOT_TRACED,
    STAT_CELLS,
    STAT_LONGEST,
    STAT_BUILDS,
];

/// Steps one march takes at most (`TRACED_MAX_STEPS` of `traced_core.wgsl`, plus its last).
pub const TRACED_MARCH_STEPS: u32 = 41;
/// References one lookup walks at most (`TRACED_MAX_REFS` of `traced_core.wgsl`).
pub const TRACED_MAX_REFS: u32 = 512;
/// March steps after which a lookup starts no other march (`TRACED_PIXEL_STEPS`): eight whole marches. A
/// lookup takes at most this plus one march.
pub const TRACED_PIXEL_STEPS: u32 = 8 * TRACED_MARCH_STEPS;

/// `GRID_SIDE` of `traced_grid.wgsl`.
pub const GRID_SIDE: u32 = 512;
const GRID_CELLS: u64 = (GRID_SIDE as u64) * (GRID_SIDE as u64);
const FRAME_BYTES: u64 = 96;
const TREE_BYTES: u64 = helio_mesh_api::TRACED_TREE_BYTES;
const COUNT_BYTES: u64 = 64;
const DISPATCH_BYTES: u64 = helio_mesh_api::TRACED_DISPATCH_WORDS as u64 * 4;
const MIN_REFS: u64 = 1 << 20;
const MAX_REFS: u64 = 1 << 23;
const VISIBILITY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const HISTORY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
const DEBUG_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Frames the running average reaches back over.
const HISTORY_FRAMES: f32 = 16.0;
/// History under which the resolve borrows from a pixel's neighbours.
const SETTLED_FRAMES: f32 = 6.0;

fn core_source() -> String {
    format!(
        "{VIEWS_WGSL}\n{PROXY_WGSL}\n{}",
        include_str!("../shaders/traced_core.wgsl")
    )
}

/// The grid builder's shader as given to the shader loader.
pub fn grid_source() -> String {
    format!(
        "{}\n{VIEWS_WGSL}\n{PROXY_WGSL}",
        include_str!("../shaders/traced_grid.wgsl")
    )
}

/// The per-pixel tracer's shader as given to the shader loader.
pub fn screen_source() -> String {
    format!(
        "enable wgpu_binding_array;\n{}\n{}",
        include_str!("../shaders/traced_screen.wgsl"),
        core_source()
    )
}

/// The traversal alone, for a test to put its own entry points before: the
/// grid's lookup and the march.
pub fn traversal_source(entry_points: &str) -> String {
    format!(
        "enable wgpu_binding_array;\n{entry_points}\n{}",
        core_source()
    )
}

pub fn resolve_source() -> &'static str {
    include_str!("../shaders/traced_resolve.wgsl")
}

/// The snippets the traced shaders opt into.
pub fn traced_snippets() -> [helio_core::shader::ShaderSnippet; 11] {
    [
        helio_frame_api::sampling::HASH_SNIPPET,
        helio_frame_api::rays::stream::SNIPPET,
        helio_frame_api::rays::light_samples::SNIPPET,
        helio_mesh_api::DRAW_ROWS_SNIPPET,
        helio_mesh_api::REPRESENTATION_ROWS_SNIPPET,
        helio_mesh_api::TRACED_SHADOWS_SNIPPET,
        history::SNIPPET,
        helio_light_api::LIGHT_LIST_SNIPPET,
        helio_light_api::SHADOW_ATLAS_SNIPPET,
        helio_light_api::SHADOW_LOOKUP_SNIPPET,
        helio_light_api::COARSE_SUN_FRAME_SNIPPET,
    ]
}

pub use crate::lazy::try_make;
use crate::lazy::Lazy;

/// What a failed traced program leaves missing.
const WITHOUT: &str = "traced impostor shadows are unavailable, casters stay in the shadow maps";

/// Makes every shader and pipeline of the tracer on `device`, as the passes do
/// when first asked for; `target` is the frame the debug views draw into.
pub fn make_all(
    device: &wgpu::Device,
    target: wgpu::TextureFormat,
) -> std::result::Result<(), String> {
    try_make(device, GridBuilder::new)?;
    for once in [false, true] {
        try_make(device, |device| TraceKit::new(device, once))?;
        try_make(device, |device| {
            CoarseSunBuilder::with_coverage_once(device, once)
        })?;
    }
    try_make(device, |device| DebugKit::new(device, target))?;
    Ok(())
}

/// What a graph's traced passes and its shadow caster share.
#[derive(Default)]
pub struct Traced {
    /// The graph traces (a G-buffer lighting model that reads the
    /// visibility, and the frame's history).
    available: AtomicBool,
    /// A shadow caster cull asked for the proxies: casters can be left out of
    /// the faces.
    culls: AtomicBool,
    /// The grid's frame, which starts with `MeshTracedSun`.
    frame: Mutex<Option<wgpu::Buffer>>,
}

pub type SharedTraced = Arc<Traced>;

impl Traced {
    fn set_available(&self, available: bool) {
        self.available.store(available, Ordering::Relaxed);
    }

    /// Called by the shadow drawer's cull: whether the casters are traced.
    pub(crate) fn casters_traced(&self, runtime: &ImpostorRuntime) -> bool {
        self.culls.store(true, Ordering::Relaxed);
        runtime.traced_shadows() && self.available.load(Ordering::Relaxed)
    }

    /// Whether the frame's shadow culls leave the traced casters out of the
    /// sun's faces, as [`Self::casters_traced`] answers, without asking.
    fn casters_left_out(&self) -> bool {
        self.culls.load(Ordering::Relaxed) && self.available.load(Ordering::Relaxed)
    }

    pub(crate) fn sun(&self) -> Option<wgpu::Buffer> {
        self.frame.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }
}

fn debug_mode_ours(mode: u32) -> bool {
    (DEBUG_TERM..=DEBUG_STEPS).contains(&mode)
}

fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

#[derive(Clone, Copy)]
enum Bind {
    Uniform,
    Read,
    Write,
    Depth,
    Float,
    FloatArray,
    Uint,
    Storage(wgpu::TextureFormat),
    StorageArray(wgpu::TextureFormat),
    Depths,
    Sampler,
}

fn layout(device: &wgpu::Device, label: &str, binds: &[Bind]) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = binds
        .iter()
        .enumerate()
        .map(|(binding, bind)| {
            let buffer = |ty| wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            };
            let texture = |sample_type| wgpu::BindingType::Texture {
                sample_type,
                view_dimension: match bind {
                    Bind::FloatArray => wgpu::TextureViewDimension::D2Array,
                    _ => wgpu::TextureViewDimension::D2,
                },
                multisampled: false,
            };
            let float = wgpu::TextureSampleType::Float { filterable: true };
            wgpu::BindGroupLayoutEntry {
                binding: binding as u32,
                visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
                ty: match *bind {
                    Bind::Uniform => buffer(wgpu::BufferBindingType::Uniform),
                    Bind::Read => buffer(wgpu::BufferBindingType::Storage { read_only: true }),
                    Bind::Write => buffer(wgpu::BufferBindingType::Storage { read_only: false }),
                    Bind::Depth => texture(wgpu::TextureSampleType::Depth),
                    Bind::Float | Bind::FloatArray | Bind::Depths => texture(float),
                    Bind::Uint => texture(wgpu::TextureSampleType::Uint),
                    Bind::Storage(format) => wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    Bind::StorageArray(format) => wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                    },
                    Bind::Sampler => {
                        wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)
                    }
                },
                count: matches!(bind, Bind::Depths)
                    .then(|| std::num::NonZeroU32::new(TRACED_SLOTS))
                    .flatten(),
            }
        })
        .collect();
    // Writable bindings are not visible to fragment stages.
    let entries: Vec<_> = entries
        .into_iter()
        .map(|mut entry| {
            if matches!(
                entry.ty,
                wgpu::BindingType::StorageTexture { .. }
                    | wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        ..
                    }
            ) {
                entry.visibility = wgpu::ShaderStages::COMPUTE;
            }
            entry
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

fn compute(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    layouts: &[&wgpu::BindGroupLayout],
    entry: &'static str,
    constants: &[(&str, f64)],
) -> wgpu::ComputePipeline {
    let layouts: Vec<_> = layouts.iter().map(|l| Some(*l)).collect();
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry),
        bind_group_layouts: &layouts,
        immediate_size: 0,
    });
    helio_core::shader::create_compute_pipeline(
        device,
        wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipeline_layout),
            module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants,
                ..Default::default()
            },
            cache: None,
        },
    )
}

/// The pipeline constants of a module with `traced_core.wgsl`
/// (`impostors.traced_coverage_once`).
fn march_constants(coverage_once: bool) -> [(&'static str, f64); 1] {
    [("TRACED_ONCE", f64::from(u8::from(coverage_once)))]
}

/// Group 0 of `traced_core.wgsl`: the grid, the instances it names and the
/// atlases' depths.
fn core_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    use Bind::{Depths, Read, Sampler};
    layout(
        device,
        "Impostor Trace Core",
        &[Read, Read, Read, Read, Read, Read, Read, Depths, Sampler],
    )
}

/// [`core_layout`]'s group. `key` is the grid's frame, cells, references and
/// casters, the instances, the coordinate spaces and the atlas descriptions;
/// `depths` the depth view of each slot (`None`: nothing resident).
fn core_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    key: &[wgpu::Buffer; 7],
    no_atlas: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    depths: &dyn Fn(u32) -> Option<wgpu::TextureView>,
) -> wgpu::BindGroup {
    let views: Vec<wgpu::TextureView> = (0..TRACED_SLOTS)
        .map(|slot| depths(slot).unwrap_or_else(|| no_atlas.clone()))
        .collect();
    let views: Vec<&wgpu::TextureView> = views.iter().collect();
    let mut resources: Vec<_> = key.iter().map(|b| b.as_entire_binding()).collect();
    resources.push(wgpu::BindingResource::TextureViewArray(&views));
    resources.push(wgpu::BindingResource::Sampler(sampler));
    group(device, layout, resources)
}

fn atlas_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("Impostor Trace"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    })
}

/// A 1x1 texture no atlas slot holds.
fn atlas_stand_in(device: &wgpu::Device) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("Impostor Trace No Atlas"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default())
}

fn group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    resources: Vec<wgpu::BindingResource<'_>>,
) -> wgpu::BindGroup {
    let entries: Vec<_> = resources
        .into_iter()
        .enumerate()
        .map(|(binding, resource)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource,
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Impostor Trace"),
        layout,
        entries: &entries,
    })
}

/// The grid's buffers, shared by the builder and the tracer of a graph.
#[derive(Clone)]
pub struct GridBuffers {
    pub frame: wgpu::Buffer,
    pub cells: wgpu::Buffer,
    pub refs: wgpu::Buffer,
    pub trees: wgpu::Buffer,
    pub descs: wgpu::Buffer,
}

const fn grid_column(name: &'static str) -> Contract<Buffer> {
    Contract::buffer(
        name,
        Layout {
            id: name,
            stride: 4,
        },
    )
}

/// The frame's grid, published for its tracer and for the tracers of its
/// captures (the builder runs once a frame, so a view graph reads the
/// requester's).
const GRID: [Contract<Buffer>; 5] = [
    grid_column("impostor_trace_frame"),
    grid_column("impostor_trace_cells"),
    grid_column("impostor_trace_refs"),
    grid_column("impostor_trace_trees"),
    grid_column("impostor_trace_descs"),
];

/// The tracer's debug image and history, for [`TraceDebugPass`].
const IMAGES: Contract<Value<(wgpu::TextureView, wgpu::TextureView)>> = Contract::value(
    "impostor_trace_images",
    "helio.meshes.impostor_trace_images",
);

/// The ports of [`TraceGridPass`].
#[derive(Clone, Copy)]
pub struct TraceGridPorts {
    draws: Opt<Value<SharedDraws>>,
    batch: Opt<Value<ObjectBatchFrameData>>,
    coords: Opt<Buffer>,
    representation: Port<Buffer>,
    sun: Port<Buffer>,
    lights: Port<Buffer>,
    caster_counts: Opt<Buffer>,
    grid: [Port<Buffer>; 5],
}

impl Ports for TraceGridPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            draws: io.maybe("impostor_draws", DRAWS),
            batch: io.maybe("object_batch", OBJECT_BATCH),
            coords: io.host_maybe("coordinate_spaces", COORDINATE_SPACES),
            representation: io.scene(helio_mesh_api::CLASSIC_SUPPRESSED),
            sun: io.scene(helio_light_api::DIRECTIONAL_LIGHTS_ROW),
            lights: io.scene(helio_light_api::SCENE_LIGHTS),
            caster_counts: io.maybe(
                "shadow_caster_counts",
                helio_light_api::SHADOW_CASTER_COUNTS,
            ),
            grid: GRID.map(|column| io.publish(column.name, column)),
        }
    }
}

/// The ports of [`TracePass`] (the frame's tracer and a capture's).
#[derive(Clone, Copy)]
pub struct TracePorts {
    draws: Opt<Value<SharedDraws>>,
    grid: [Opt<Buffer>; 5],
    batch: Opt<Value<ObjectBatchFrameData>>,
    coords: Opt<Buffer>,
    depth: Port<Texture>,
    normal: Port<Texture>,
    pixels: Opt<Texture>,
    lights: Port<Buffer>,
    matrices: Opt<Buffer>,
    earlier_visibility: Opt<Texture>,
    earlier_list: Opt<Buffer>,
    visibility: Port<Texture>,
    list: Port<Buffer>,
    images: Port<Value<(wgpu::TextureView, wgpu::TextureView)>>,
}

impl Ports for TracePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            draws: io.maybe("impostor_draws", DRAWS),
            grid: GRID.map(|column| io.maybe(column.name, column)),
            batch: io.maybe("object_batch", OBJECT_BATCH),
            coords: io.host_maybe("coordinate_spaces", COORDINATE_SPACES),
            depth: io.read("depth", gbuffer::DEPTH),
            normal: io.read("gbuffer_normal", gbuffer::NORMAL),
            pixels: io.maybe("history_pixels", history::PIXELS),
            lights: io.scene(helio_light_api::SCENE_LIGHTS),
            matrices: io.maybe("shadow_matrices", helio_light_api::SHADOW_MATRICES),
            // An earlier occluder's term, which this one multiplies (a chain:
            // with none, not this pass's own of last frame).
            earlier_visibility: io.maybe("earlier_visibility", DIRECTIONAL_VISIBILITY),
            earlier_list: io.maybe("earlier_visibility_lights", DIRECTIONAL_VISIBILITY_LIGHTS),
            visibility: io.publish("directional_visibility", DIRECTIONAL_VISIBILITY),
            list: io.publish(
                "directional_visibility_lights",
                DIRECTIONAL_VISIBILITY_LIGHTS,
            ),
            images: io.publish("impostor_trace_images", IMAGES),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GridParams {
    revision: [u32; 4],
    stats: [[u32; 4]; 2],
    /// x: the first cascade the traced casters leave; y: a cell's side (m), f32 bits.
    cascades: [u32; 4],
}

/// Receivers farther than this read no traced shadow: the grid's window less the half snap the eye may be off
/// its centre (`GRID_SNAP` cells of `cell` metres), whether or not a cull left the instances' casters out of the
/// faces. (It was the cascades' end while one did: receivers from 1400 m to the window then read neither the
/// placed casters nor, short of `shadows.sun_far_cover_from`, the cover stand-in: a light band round the eye.)
pub fn traced_reach(cell: f32) -> f32 {
    0.5 * GRID_SIDE as f32 * cell - 0.5 * GRID_SNAP_CELLS * cell
}

/// A grid cell's side before the settings apply (`impostors.traced_cell_metres`' default, m).
pub const GRID_CELL_DEFAULT: f32 = 8.0;
/// `GRID_SNAP` of `traced_grid.wgsl`: the window moves by this many cells at a time.
pub const GRID_SNAP_CELLS: f32 = 64.0;

/// What the grid builder reads of the frame.
pub struct GridInputs<'a> {
    pub camera: &'a wgpu::Buffer,
    /// The lights' directional lights (`helio_light_api::DIRECTIONAL_LIGHTS`): the primary sun first.
    pub sun: &'a wgpu::Buffer,
    /// The light list the sun is a row of (`helio_light_api::LIGHT_LIST`).
    pub lights: &'a wgpu::Buffer,
    pub casters: &'a wgpu::Buffer,
    /// The object batch's `helio_light_api::SHADOW_CASTER_COUNTS`, of this frame.
    pub caster_counts: &'a wgpu::Buffer,
    pub instances: &'a wgpu::Buffer,
    pub coordinate_spaces: &'a wgpu::Buffer,
    pub representation: &'a wgpu::Buffer,
    pub stats: &'a wgpu::Buffer,
    /// Casters with no instance row (`helio_mesh_api::TracedCasterSource`), listed after the instances'.
    pub sources: &'a [Arc<dyn helio_mesh_api::TracedCasterSource>],
    /// The frame's world origin, for the sources.
    pub origin: [f32; 4],
    /// The static list's casters are traced (a shadow caster cull leaves them out of the sun's faces); without
    /// it only the sources' are.
    pub instances_traced: bool,
}

/// The GPU grid build, apart from the graph (the pass and its test).
pub struct GridBuilder {
    layout: wgpu::BindGroupLayout,
    pipelines: [wgpu::ComputePipeline; 5],
    params: wgpu::Buffer,
    counts: wgpu::Buffer,
    dispatches: wgpu::Buffer,
    indirect: wgpu::Buffer,
    buffers: Option<GridBuffers>,
    held: Option<([wgpu::Buffer; 9], wgpu::BindGroup)>,
}

impl GridBuilder {
    pub fn new(device: &wgpu::Device) -> Self {
        use Bind::{Read, Uniform, Write};
        let layout = layout(
            device,
            "Impostor Trace Grid",
            &[
                Uniform, Read, Read, Read, Read, Read, Read, Read, Read, Write, Write, Write,
                Write, Write, Write, Write, Read,
            ],
        );
        let source = grid_source();
        let module = helio_core::shader::module_with(
            device,
            "Impostor Trace Grid",
            source.as_str(),
            &traced_snippets(),
        );
        let pipelines = ["decide", "clear", "gather", "allot", "fill"]
            .map(|entry| compute(device, &module, &[&layout], entry, &[]));
        let storage = wgpu::BufferUsages::STORAGE;
        Self {
            layout,
            pipelines,
            params: buffer(
                device,
                "Impostor Trace Grid Params",
                std::mem::size_of::<GridParams>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            counts: buffer(
                device,
                "Impostor Trace Grid Counts",
                COUNT_BYTES,
                storage | wgpu::BufferUsages::COPY_SRC,
            ),
            dispatches: buffer(
                device,
                "Impostor Trace Grid Dispatches",
                DISPATCH_BYTES,
                storage | wgpu::BufferUsages::COPY_SRC,
            ),
            indirect: buffer(
                device,
                "Impostor Trace Grid Indirect",
                DISPATCH_BYTES,
                wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            ),
            buffers: None,
            held: None,
        }
    }

    /// The grid's buffers, sized for `casters` casters (the static list's rows and the sources' capacity).
    pub fn buffers(&mut self, device: &wgpu::Device, casters: u32) -> GridBuffers {
        let trees = u64::from(casters.max(1)).next_power_of_two() * TREE_BYTES;
        if self.buffers.as_ref().is_none_or(|b| b.trees.size() < trees) {
            let storage = wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC;
            let refs = (u64::from(casters) * 64).clamp(MIN_REFS, MAX_REFS);
            self.buffers = Some(GridBuffers {
                frame: buffer(device, "Impostor Trace Frame", FRAME_BYTES, storage),
                cells: buffer(device, "Impostor Trace Cells", GRID_CELLS * 8, storage),
                refs: buffer(device, "Impostor Trace References", refs * 4, storage),
                trees: buffer(device, "Impostor Trace Casters", trees, storage),
                descs: buffer(
                    device,
                    "Impostor Trace Atlases",
                    u64::from(TRACED_SLOTS) * std::mem::size_of::<GpuImpostorDesc>() as u64,
                    storage,
                ),
            });
            self.held = None;
        }
        // Just made when it was missing.
        self.buffers.clone().unwrap_or_else(|| unreachable!())
    }

    /// The grid's build state counters (`COUNT_*`).
    pub fn counts(&self) -> &wgpu::Buffer {
        &self.counts
    }

    pub fn bytes(&self) -> u64 {
        self.buffers.as_ref().map_or(0, |b| {
            b.cells.size() + b.refs.size() + b.trees.size() + b.descs.size() + b.frame.size()
        })
    }

    /// Records this frame's decision and, when something changed, the build.
    /// `revision`: x moves with the atlases, sources and origin, y the atlas slots
    /// (0: nothing is traced), w forces a build. [`Self::buffers`] first.
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        cmds: &mut helio_core::CommandRecorder<'_>,
        write: &dyn Fn(&wgpu::Buffer, u64, &[u8]),
        inputs: GridInputs<'_>,
        mut revision: [u32; 4],
        stat_slots: [u32; 8],
        first_cascade: u32,
        cell_metres: f32,
    ) {
        let Some(buffers) = self.buffers.clone() else {
            return;
        };
        revision[2] = if inputs.instances_traced {
            (inputs.casters.size() / helio_mesh_api::DRAW_INDEXED_INDIRECT_STRIDE) as u32
        } else {
            0
        };
        let params = GridParams {
            revision,
            stats: [
                [stat_slots[0], stat_slots[1], stat_slots[2], stat_slots[3]],
                [stat_slots[4], stat_slots[5], stat_slots[6], stat_slots[7]],
            ],
            cascades: [first_cascade, cell_metres.to_bits(), 0, 0],
        };
        write(&self.params, 0, bytemuck::bytes_of(&params));
        let key = [
            inputs.camera,
            inputs.sun,
            inputs.casters,
            inputs.caster_counts,
            inputs.instances,
            inputs.coordinate_spaces,
            inputs.representation,
            inputs.stats,
            inputs.lights,
        ]
        .map(wgpu::Buffer::clone);
        if self.held.as_ref().is_none_or(|(held, _)| *held != key) {
            let all = [
                &self.params,
                &key[0],
                &key[1],
                &key[2],
                &key[3],
                &key[4],
                &key[5],
                &key[6],
                &buffers.descs,
                &buffers.frame,
                &self.counts,
                &buffers.cells,
                &buffers.trees,
                &buffers.refs,
                &self.dispatches,
                &key[7],
                &key[8],
            ];
            let bound = group(
                device,
                &self.layout,
                all.iter().map(|b| b.as_entire_binding()).collect(),
            );
            self.held = Some((key, bound));
        }
        let Some((_, bound)) = self.held.as_ref() else {
            return;
        };
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Impostor Trace Grid: decide"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, bound, &[]);
            pass.set_pipeline(&self.pipelines[0]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        cmds.copy_buffer_to_buffer(&self.dispatches, 0, &self.indirect, 0, DISPATCH_BYTES);
        // Clear, the instances' casters, then the sources' (on their own encoders' passes), then the layout.
        let build = |cmds: &mut helio_core::CommandRecorder<'_>, steps: &[(usize, u64)]| {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Impostor Trace Grid: build"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, bound, &[]);
            for &(index, offset) in steps {
                pass.set_pipeline(&self.pipelines[index]);
                pass.dispatch_workgroups_indirect(&self.indirect, offset);
            }
        };
        build(cmds, &[(1, 0), (2, 12)]);
        if !inputs.sources.is_empty() {
            let gather = helio_mesh_api::TracedGather {
                device,
                frame: &buffers.frame,
                counts: &self.counts,
                cells: &buffers.cells,
                trees: &buffers.trees,
                dispatches: &self.dispatches,
                origin: inputs.origin,
                write,
            };
            for source in inputs.sources {
                source.gather(cmds, &gather);
            }
        }
        build(cmds, &[(3, 24), (4, 36)]);
    }
}

/// Builds the grid before the shadow faces are culled.
pub struct TraceGridPass {
    decls: Vec<PortDecl>,
    ports: TraceGridPorts,
    /// The sources of casters with no instance row (`helio_mesh_api::TracedCasterSource`), read each frame.
    proxies: helio_mesh_api::ShadowProxies,
    traced: SharedTraced,
    builder: Lazy<GridBuilder>,
    mode: u32,
    /// The atlas revision the descriptions were written from, and their
    /// buffer.
    written: Option<(u64, wgpu::Buffer)>,
    no_stats: wgpu::Buffer,
    /// The first sun cascade the traced casters leave.
    first_cascade: u32,
    /// A grid cell's side (m).
    cell_metres: f32,
    /// This frame's grid, where there are casters it could list: what the
    /// captures' tracers read. `None` leaves them nothing to do.
    listed: Option<GridBuffers>,
}

impl TraceGridPass {
    pub fn new(
        device: &wgpu::Device,
        traced: SharedTraced,
        first_cascade: u32,
        cell_metres: f32,
        proxies: helio_mesh_api::ShadowProxies,
    ) -> Self {
        let (decls, ports) = TraceGridPorts::declared(Vec::new());
        Self {
            decls,
            ports,
            first_cascade,
            cell_metres,
            proxies,
            traced,
            builder: Lazy::new(),
            mode: 0,
            written: None,
            listed: None,
            no_stats: buffer(
                device,
                "Impostor Trace No Stats",
                u64::from(helio_core::stats::CAPACITY) * 4,
                wgpu::BufferUsages::STORAGE,
            ),
        }
    }
}

impl RenderPass for TraceGridPass {
    fn name(&self) -> &'static str {
        "ImpostorTraceGrid"
    }

    fn set_debug_mode(&mut self, mode: u32) {
        self.mode = mode;
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        if let Some(grid) = &self.listed {
            let buffers = [
                &grid.frame,
                &grid.cells,
                &grid.refs,
                &grid.trees,
                &grid.descs,
            ];
            for (port, buffer) in self.ports.grid.into_iter().zip(buffers) {
                ports.publish_buffer(port, buffer);
            }
        }
    }

    /// Its programs are made off the frame.
    fn needs_frame(&self) -> bool {
        self.builder.compiling()
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.listed = None;
        let ports = self.ports;
        let batch = ctx.try_value(ports.batch);
        let coords = ctx.try_buffer(ports.coords);
        let representation = ctx.rows(ports.representation);
        let sun = ctx.rows(ports.sun);
        let lights = ctx.rows(ports.lights);
        let caster_counts = ctx.try_buffer(ports.caster_counts);
        let draws_port = ctx.try_value(ports.draws);
        let (
            Some(batch),
            Some(coords),
            Some(representation),
            Some(sun),
            Some(lights),
            Some(caster_counts),
            Some(shared),
        ) = (
            batch,
            coords,
            representation,
            sun,
            lights,
            caster_counts,
            draws_port,
        )
        else {
            return Ok(());
        };
        let casters = (batch.shadow_static_indirect.size()
            / helio_mesh_api::DRAW_INDEXED_INDIRECT_STRIDE) as u32;
        let sources = self.proxies.traced_sources();
        let placed = sources
            .iter()
            .fold(0u32, |sum, source| sum.saturating_add(source.capacity()));
        if casters == 0 && placed == 0 {
            return Ok(());
        }
        let device = ctx.device;
        let Some(builder) = self.builder.poll(
            device,
            "Compile traced shadow grid",
            WITHOUT,
            GridBuilder::new,
        ) else {
            if self.builder.failed() {
                if let Some(stats) = ctx.stats() {
                    stats.add_named(STAT_FAILED, 1);
                }
            }
            return Ok(());
        };
        let buffers = builder.buffers(device, casters.saturating_add(placed));
        *self.traced.frame.lock().unwrap_or_else(|p| p.into_inner()) = Some(buffers.frame.clone());
        let (slots, atlases) = {
            let draws = lock(&shared);
            let atlases = draws.revision().unwrap_or(0);
            let texels: Vec<u32> = draws.atlas_texels().take(TRACED_SLOTS as usize).collect();
            let stale = self
                .written
                .as_ref()
                .is_none_or(|(held, to)| *held != atlases || *to != buffers.descs);
            if stale {
                let mut descs = vec![GpuImpostorDesc::zeroed(); TRACED_SLOTS as usize];
                for (slot, desc) in descs.iter_mut().enumerate().take(texels.len()) {
                    if let Some(from) = draws.desc(slot as u32) {
                        *desc = GpuImpostorDesc::from(from);
                    }
                }
                ctx.write_buffer(&buffers.descs, 0, bytemuck::cast_slice(&descs));
                self.written = Some((atlases, buffers.descs.clone()));
            }
            (texels.len() as u32, atlases)
        };
        // Without a cull that leaves them out, the casters are still in the
        // faces: only a debug view traces them then.
        // A source's casters cast through the tracer alone, so they are traced whenever it runs.
        let culled = self.traced.culls.load(Ordering::Relaxed);
        let traces = culled || debug_mode_ours(self.mode) || placed != 0;
        let sourced = sources
            .iter()
            .fold(0u64, |key, source| key.rotate_left(13) ^ source.revision());
        // The grid holds casters in the frame's space: a moved world origin moves every caster, so it builds
        // again (the window alone can come out the same, the eye being near the origin before and after).
        let o = ctx.world_origin;
        let origin = o.x.to_bits() ^ o.y.to_bits().rotate_left(21) ^ o.z.to_bits().rotate_left(42);
        // The static casters themselves (which, and in which instance rows) are
        // keyed on the GPU, from this frame's counts (`traced_grid.wgsl`): the
        // batch's CPU generation is a readback frames late.
        let revision = [
            (atlases as u32).wrapping_mul(0x9e37_79b9)
                ^ (sourced as u32).wrapping_mul(0x85eb_ca6b)
                ^ ((sourced >> 32) as u32).rotate_left(7)
                ^ (origin as u32).wrapping_mul(0xc2b2_ae35)
                ^ ((origin >> 32) as u32).rotate_left(11),
            if traces { slots } else { 0 },
            0,
            0,
        ];
        let stats = ctx.stats().map(|stats| {
            stats.add_named(STAT_GRID_BYTES, builder.bytes());
            stats.add_named(STAT_PLACED_CAPACITY, u64::from(placed));
            stats.add_named(STAT_TRACING, u64::from(traces && slots != 0));
            (
                stats.buffer().clone(),
                GPU_STATS.map(|name| stats.slot(name).index()),
            )
        });
        let (stats, slots) = stats.unwrap_or_else(|| {
            let last = helio_core::stats::CAPACITY - 1;
            (self.no_stats.clone(), [last; 8])
        });
        let inputs = GridInputs {
            camera: ctx.camera,
            sun: &sun.buffer,
            lights: &lights.buffer,
            casters: &batch.shadow_static_indirect,
            caster_counts: &caster_counts,
            instances: &batch.instances,
            coordinate_spaces: &coords,
            representation: &representation.buffer,
            stats: &stats,
            sources: &sources,
            origin: [
                ctx.world_origin.x as f32,
                ctx.world_origin.y as f32,
                ctx.world_origin.z as f32,
                0.0,
            ],
            instances_traced: culled || debug_mode_ours(self.mode),
        };
        let mut cmds = ctx.graphics_cmds();
        builder.record(
            device,
            &mut cmds,
            &|buffer, offset, data| ctx.write_buffer(buffer, offset, data),
            inputs,
            revision,
            slots,
            self.first_cascade,
            self.cell_metres,
        );
        self.listed = Some(buffers);
        Ok(())
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScreenParams {
    size: [u32; 2],
    frame: u32,
    rate: u32,
    pixel: f32,
    reach: f32,
    history: f32,
    debug: u32,
    kept_cascades: u32,
    cut_stat: u32,
    steps_stat: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ResolveParams {
    size: [u32; 2],
    settled: f32,
    _pad: u32,
}

/// The per-pixel images.
struct Images {
    size: [u32; 2],
    history: [wgpu::TextureView; 2],
    /// [`DIRECTIONAL_VISIBILITY`]'s contract: a `D2Array` view, one layer.
    visibility: wgpu::TextureView,
    debug: wgpu::TextureView,
    debugging: bool,
    /// Frames written since made: the first reads nothing.
    frames: u64,
    bytes: u64,
}

fn image(
    device: &wgpu::Device,
    label: &str,
    size: [u32; 2],
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    image_as(device, label, size, format, wgpu::TextureViewDimension::D2)
}

fn image_as(
    device: &wgpu::Device,
    label: &str,
    size: [u32; 2],
    format: wgpu::TextureFormat,
    dimension: wgpu::TextureViewDimension,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(dimension),
            ..Default::default()
        })
}

impl Images {
    fn new(device: &wgpu::Device, size: [u32; 2], debugging: bool) -> Self {
        let debug_size = if debugging { size } else { [1, 1] };
        let pixels = u64::from(size[0]) * u64::from(size[1]);
        Self {
            size,
            history: [0, 1].map(|_| image(device, "Impostor Trace History", size, HISTORY_FORMAT)),
            visibility: image_as(
                device,
                "Impostor Trace Visibility",
                size,
                VISIBILITY_FORMAT,
                wgpu::TextureViewDimension::D2Array,
            ),
            debug: image(device, "Impostor Trace Debug", debug_size, DEBUG_FORMAT),
            debugging,
            frames: 0,
            bytes: pixels * 16 + if debugging { pixels * 8 } else { 8 },
        }
    }
}

/// The debug images [`TraceDebugPass`] draws.

/// The tracer's layouts, pipelines and fixed resources.
struct TraceKit {
    core_layout: wgpu::BindGroupLayout,
    screen_layout: wgpu::BindGroupLayout,
    resolve_layout: wgpu::BindGroupLayout,
    trace: wgpu::ComputePipeline,
    resolve: wgpu::ComputePipeline,
    sampler: wgpu::Sampler,
    no_atlas: wgpu::TextureView,
    no_prior: wgpu::TextureView,
    /// The light list of no earlier occluder: none listed.
    no_prior_list: wgpu::Buffer,
    /// Stands in for the shadow matrices where there are none.
    no_matrices: wgpu::Buffer,
    screen_params: wgpu::Buffer,
    resolve_params: wgpu::Buffer,
    /// The counters the tracer adds to with no frame statistics to add to.
    no_stats: wgpu::Buffer,
}

impl TraceKit {
    fn new(device: &wgpu::Device, coverage_once: bool) -> Self {
        use Bind::{Depth, Float, FloatArray, Read, Storage, StorageArray, Uint, Uniform, Write};
        let core_layout = core_layout(device);
        let screen_layout = layout(
            device,
            "Impostor Trace Screen",
            &[
                Uniform,
                Read,
                Depth,
                Uint,
                Float,
                Uint,
                Storage(HISTORY_FORMAT),
                Storage(DEBUG_FORMAT),
                Write,
                Read,
                Read,
            ],
        );
        let resolve_layout = layout(
            device,
            "Impostor Trace Resolve",
            &[
                Uniform,
                Read,
                Read,
                Depth,
                Uint,
                Uint,
                FloatArray,
                StorageArray(VISIBILITY_FORMAT),
                Write,
                Read,
            ],
        );
        let snippets = traced_snippets();
        let source = screen_source();
        let module =
            helio_core::shader::module_with(device, "Impostor Trace", source.as_str(), &snippets);
        let trace = compute(
            device,
            &module,
            &[&core_layout, &screen_layout],
            "trace",
            &march_constants(coverage_once),
        );
        let module = helio_core::shader::module_with(
            device,
            "Impostor Trace Resolve",
            resolve_source(),
            &snippets,
        );
        let resolve = compute(device, &module, &[&resolve_layout], "resolve", &[]);
        let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        Self {
            core_layout,
            screen_layout,
            resolve_layout,
            trace,
            resolve,
            sampler: atlas_sampler(device),
            no_atlas: atlas_stand_in(device),
            no_matrices: buffer(
                device,
                "Impostor Trace No Shadow Matrices",
                std::mem::size_of::<helio_light_api::GpuShadowMatrix>() as u64,
                wgpu::BufferUsages::STORAGE,
            ),
            no_prior: image_as(
                device,
                "Impostor Trace No Prior",
                [1, 1],
                VISIBILITY_FORMAT,
                wgpu::TextureViewDimension::D2Array,
            ),
            no_prior_list: buffer(
                device,
                "Impostor Trace No Prior List",
                DIRECTIONAL_VISIBILITY_LIGHTS_BYTES,
                wgpu::BufferUsages::STORAGE,
            ),
            screen_params: buffer(
                device,
                "Impostor Trace Params",
                std::mem::size_of::<ScreenParams>() as u64,
                uniform,
            ),
            resolve_params: buffer(
                device,
                "Impostor Trace Resolve Params",
                std::mem::size_of::<ResolveParams>() as u64,
                uniform,
            ),
            no_stats: buffer(
                device,
                "Impostor Trace No Stats",
                u64::from(helio_core::stats::CAPACITY) * 4,
                wgpu::BufferUsages::STORAGE,
            ),
        }
    }
}

/// The ray per surface towards the sun, and the occluders' visibility.
pub struct TracePass {
    decls: Vec<PortDecl>,
    ports: TracePorts,
    runtime: ImpostorRuntime,
    traced: SharedTraced,
    kit: Lazy<TraceKit>,
    core: Option<(u64, [wgpu::Buffer; 7], wgpu::BindGroup)>,
    images: Option<Images>,
    /// [`DIRECTIONAL_VISIBILITY_LIGHTS`] naming the sun, for this pass's
    /// layer.
    sun_list: Option<wgpu::Buffer>,
    mode: u32,
    /// This frame's debug image and history.
    shown: Option<(wgpu::TextureView, wgpu::TextureView)>,
    published: bool,
    /// The tracer of a capture's graph ([`Self::for_capture`]).
    capture: bool,
    /// One coverage decision a crown (`impostors.traced_coverage_once`).
    coverage_once: bool,
}

impl TracePass {
    /// The tracer of a capture (a reflection): it reads the grid the frame's
    /// graph published and keeps no history (one frame's thresholds are its
    /// coverage).
    pub fn for_capture(runtime: ImpostorRuntime, traced: SharedTraced) -> Self {
        Self {
            capture: true,
            ..Self::new(runtime, traced)
        }
    }

    pub fn new(runtime: ImpostorRuntime, traced: SharedTraced) -> Self {
        let (decls, ports) = TracePorts::declared(Vec::new());
        Self {
            decls,
            ports,
            capture: false,
            coverage_once: false,
            runtime,
            traced,
            kit: Lazy::new(),
            core: None,
            images: None,
            sun_list: None,
            mode: 0,
            shown: None,
            published: false,
        }
    }

    /// Whether a ray takes a crown's coverage once
    /// (`impostors.traced_coverage_once`).
    pub fn coverage_once(mut self, once: bool) -> Self {
        self.coverage_once = once;
        self
    }
}

impl RenderPass for TracePass {
    fn name(&self) -> &'static str {
        "ImpostorTrace"
    }

    fn set_debug_mode(&mut self, mode: u32) {
        self.mode = mode;
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        let Some(images) = self.images.as_ref() else {
            return;
        };
        if let Some((debug, current)) = &self.shown {
            ports.publish(self.ports.images, (debug.clone(), current.clone()));
        }
        // Only while it is the term of casters left out of the faces: a debug
        // view alone changes no lighting.
        if self.published {
            ports.publish_view(self.ports.visibility, &images.visibility);
            if let Some(list) = self.sun_list.as_ref() {
                ports.publish_buffer(self.ports.list, list);
            }
        }
    }

    /// Its programs are made off the frame.
    fn needs_frame(&self) -> bool {
        self.kit.compiling()
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.published = false;
        self.shown = None;
        // The casters leave the faces only after a frame that traced them.
        let traced = self.traced.clone();
        traced.set_available(false);
        let device = ctx.device;
        let once = self.coverage_once;
        let Some(kit) = self.kit.poll(
            device,
            "Compile traced shadow tracer",
            WITHOUT,
            move |device| TraceKit::new(device, once),
        ) else {
            if self.kit.failed() {
                if let Some(stats) = ctx.stats() {
                    stats.add_named(STAT_FAILED, 1);
                }
            }
            return Ok(());
        };
        let ports = self.ports;
        let Some(shared) = ctx.try_value(ports.draws) else {
            return Ok(());
        };
        // No casters this frame: nothing was published.
        let [Some(frame), Some(cells), Some(refs), Some(trees), Some(descs)] =
            ports.grid.map(|port| ctx.try_buffer(port))
        else {
            return Ok(());
        };
        let grid = GridBuffers {
            frame,
            cells,
            refs,
            trees,
            descs,
        };
        if self.capture {
            // No atlas to march: nothing to trace.
            let draws = lock(&shared);
            if !(0..TRACED_SLOTS).any(|slot| draws.atlas(slot).is_some()) {
                return Ok(());
            }
        }
        let batch = ctx.try_value(ports.batch);
        let coords = ctx.try_buffer(ports.coords);
        // A capture has no history: the zeroed stand-in reads as no pixel
        // having a previous one.
        let pixels = if self.capture {
            Some(kit.no_atlas.clone())
        } else {
            ctx.try_view(ports.pixels)
        };
        let lights = ctx.rows(ports.lights);
        let matrices = ctx
            .try_buffer(ports.matrices)
            .unwrap_or_else(|| kit.no_matrices.clone());
        let (Some(batch), Some(coords), Some(pixels), Some(lights)) =
            (batch, coords, pixels, lights)
        else {
            return Ok(());
        };
        let depth = ctx.view(ports.depth);
        let normal = ctx.view(ports.normal);
        let extent = depth.texture().size();
        let size = [extent.width, extent.height];
        let debugging = debug_mode_ours(self.mode);
        if self
            .images
            .as_ref()
            .is_none_or(|i| i.size != size || i.debugging != debugging)
        {
            self.images = Some(Images::new(ctx.device, size, debugging));
        }
        let Some(images) = self.images.as_mut() else {
            return Ok(());
        };
        let now = (images.frames % 2) as usize;
        images.frames += 1;
        let current = &images.history[now];
        // The other image is the last frame's.
        let previous = &images.history[1 - now];

        let draws = lock(&shared);
        let revision = draws.revision().unwrap_or(0);
        let key = [
            &grid.frame,
            &grid.cells,
            &grid.refs,
            &grid.trees,
            &batch.instances,
            &coords,
            &grid.descs,
        ]
        .map(wgpu::Buffer::clone);
        if self
            .core
            .as_ref()
            .is_none_or(|(held, buffers, _)| *held != revision || *buffers != key)
        {
            let bound = core_group(
                ctx.device,
                &kit.core_layout,
                &key,
                &kit.no_atlas,
                &kit.sampler,
                &|slot| {
                    draws
                        .atlas(slot)
                        .map(|atlas| atlas.textures()[1].create_view(&Default::default()))
                },
            );
            self.core = Some((revision, key, bound));
        }
        drop(draws);

        let culled = self.traced.culls.load(Ordering::Relaxed);
        let proj = ctx.camera_data.proj;
        let (stats, [cut_stat, steps_stat]) = ctx
            .stats()
            .map(|stats| {
                (
                    stats.buffer().clone(),
                    [STAT_LOOKUPS_CUT, STAT_PIXEL_STEPS_MOST].map(|name| stats.slot(name).index()),
                )
            })
            .unwrap_or_else(|| {
                let last = helio_core::stats::CAPACITY - 1;
                (kit.no_stats.clone(), [last; 2])
            });
        let params = ScreenParams {
            size,
            frame: ctx.frame_num as u32,
            rate: self.runtime.traced_rate(),
            pixel: 2.0 / (proj[5].abs().max(1e-3) * size[1] as f32),
            reach: traced_reach(self.runtime.traced_cell_metres()),
            history: HISTORY_FRAMES,
            debug: u32::from(debugging),
            // Receivers nearer read the cascades that keep the instances' casters, and trace the sources'
            // alone (they cast into no face); with no cull leaving casters out of the faces, nothing is kept.
            kept_cascades: if culled {
                self.runtime.traced_first_cascade()
            } else {
                0
            },
            cut_stat,
            steps_stat,
            _pad: 0,
        };
        ctx.write_buffer(&kit.screen_params, 0, bytemuck::bytes_of(&params));
        let prior = ctx.try_view(ports.earlier_visibility);
        let prior_list = ctx.try_buffer(ports.earlier_list);
        let params = ResolveParams {
            size,
            settled: SETTLED_FRAMES,
            _pad: 0,
        };
        ctx.write_buffer(&kit.resolve_params, 0, bytemuck::bytes_of(&params));
        let sun_list = self.sun_list.get_or_insert_with(|| {
            buffer(
                ctx.device,
                "Impostor Trace Sun List",
                DIRECTIONAL_VISIBILITY_LIGHTS_BYTES,
                // The deferred composite binds the list as a uniform.
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::UNIFORM,
            )
        });
        use wgpu::BindingResource::TextureView;
        let screen = group(
            ctx.device,
            &kit.screen_layout,
            vec![
                kit.screen_params.as_entire_binding(),
                ctx.camera.as_entire_binding(),
                TextureView(&depth),
                TextureView(&normal),
                TextureView(&pixels),
                TextureView(previous),
                TextureView(current),
                TextureView(&images.debug),
                stats.as_entire_binding(),
                matrices.as_entire_binding(),
                lights.buffer.as_entire_binding(),
            ],
        );
        let resolve = group(
            ctx.device,
            &kit.resolve_layout,
            vec![
                kit.resolve_params.as_entire_binding(),
                grid.frame.as_entire_binding(),
                ctx.camera.as_entire_binding(),
                TextureView(&depth),
                TextureView(&normal),
                TextureView(current),
                TextureView(prior.as_ref().unwrap_or(&kit.no_prior)),
                TextureView(&images.visibility),
                sun_list.as_entire_binding(),
                prior_list
                    .as_ref()
                    .unwrap_or(&kit.no_prior_list)
                    .as_entire_binding(),
            ],
        );
        let Some((_, _, core)) = self.core.as_ref() else {
            return Ok(());
        };
        self.shown = Some((images.debug.clone(), current.clone()));
        self.published = self.runtime.traced_shadows();
        traced.set_available(true);
        if let Some(stats) = ctx.stats() {
            stats.add_named(STAT_IMAGE_BYTES, images.bytes);
        }
        let groups = [size[0].div_ceil(8), size[1].div_ceil(8)];
        let mut cmds = ctx.graphics_cmds();
        for (label, resolving) in [
            ("Impostor Trace: rays", false),
            ("Impostor Trace: resolve", true),
        ] {
            ctx.begin_gpu_scope(&mut cmds, label);
            {
                let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(label),
                    timestamp_writes: None,
                });
                if resolving {
                    pass.set_pipeline(&kit.resolve);
                    pass.set_bind_group(0, &resolve, &[]);
                } else {
                    pass.set_pipeline(&kit.trace);
                    pass.set_bind_group(0, core, &[]);
                    pass.set_bind_group(1, &screen, &[]);
                }
                pass.dispatch_workgroups(groups[0], groups[1], 1);
            }
            ctx.end_gpu_scope(&mut cmds, label);
        }
        Ok(())
    }
}

/// The debug views' layout and pipeline.
struct DebugKit {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    params: wgpu::Buffer,
}

impl DebugKit {
    fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let layout = layout(
            device,
            "Impostor Trace Debug",
            &[Bind::Uniform, Bind::Float, Bind::Uint],
        );
        let module = helio_core::shader::module_with(
            device,
            "Impostor Trace Debug",
            include_str!("../shaders/traced_debug.wgsl"),
            &[],
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Impostor Trace Debug"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_render_pipeline(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Impostor Trace Debug"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(target_format.into())],
                }),
                multiview_mask: None,
                cache: None,
            },
        );
        Self {
            layout,
            pipeline,
            params: buffer(
                device,
                "Impostor Trace Debug Params",
                16,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
        }
    }
}

/// The ports of [`TraceDebugPass`].
#[derive(Clone, Copy)]
pub struct TraceDebugPorts {
    images: Opt<Value<(wgpu::TextureView, wgpu::TextureView)>>,
}

impl Ports for TraceDebugPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            images: io.maybe("impostor_trace_images", IMAGES),
        }
    }
}

/// The debug views over the final image.
pub struct TraceDebugPass {
    decls: Vec<PortDecl>,
    ports: TraceDebugPorts,
    target_format: wgpu::TextureFormat,
    kit: Lazy<DebugKit>,
    mode: u32,
}

impl TraceDebugPass {
    pub fn new(target_format: wgpu::TextureFormat) -> Self {
        let (decls, ports) = TraceDebugPorts::declared(Vec::new());
        Self {
            decls,
            ports,
            target_format,
            kit: Lazy::new(),
            mode: 0,
        }
    }
}

const fn stop(label: &'static str, color: [u8; 3]) -> DebugViewLegendStop {
    DebugViewLegendStop { label, color }
}

macro_rules! heat_legend {
    ($title:literal, $unit:literal, $($label:literal),+) => {{
        const COLOURS: [[u8; 3]; 7] = [[0, 0, 0], [0, 0, 255], [0, 255, 255], [0, 255, 0], [255, 255, 0], [255, 0, 0], [255, 255, 255]];
        const LABELS: [&str; 7] = [$($label),+];
        const STOPS: [DebugViewLegendStop; 7] = [
            stop(LABELS[0], COLOURS[0]), stop(LABELS[1], COLOURS[1]), stop(LABELS[2], COLOURS[2]),
            stop(LABELS[3], COLOURS[3]), stop(LABELS[4], COLOURS[4]), stop(LABELS[5], COLOURS[5]),
            stop(LABELS[6], COLOURS[6]),
        ];
        Some(DebugViewLegend { title: $title, unit: $unit, stops: &STOPS })
    }};
}

impl RenderPass for TraceDebugPass {
    fn name(&self) -> &'static str {
        "ImpostorTraceDebug"
    }

    fn is_member(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        debug_mode_ours(self.mode)
    }

    fn set_debug_mode(&mut self, mode: u32) {
        self.mode = mode;
    }

    fn debug_views(&self) -> &'static [DebugViewDescriptor] {
        &[
            DebugViewDescriptor {
                name: "Traced Sun Shadow Term",
                debug_mode: DEBUG_TERM,
                description: "The impostors' traced sun visibility alone",
            },
            DebugViewDescriptor {
                name: "Traced Shadow Grid Occupancy",
                debug_mode: DEBUG_CELLS,
                description: "Casters listed in each pixel's cell of the grid across the sun, cells checkered",
            },
            DebugViewDescriptor {
                name: "Traced Shadow Casters Marched",
                debug_mode: DEBUG_ENTERED,
                description: "Impostors a pixel's ray marched",
            },
            DebugViewDescriptor {
                name: "Traced Shadow March Steps",
                debug_mode: DEBUG_STEPS,
                description: "Atlas march steps of a pixel's ray",
            },
        ]
    }

    fn debug_view_legend(&self, debug_mode: u32) -> Option<DebugViewLegend> {
        match debug_mode {
            DEBUG_CELLS => heat_legend!(
                "Casters in the cell",
                "casters",
                "0",
                "8",
                "16",
                "24",
                "32",
                "40",
                "48+"
            ),
            DEBUG_ENTERED => heat_legend!(
                "Casters marched",
                "casters",
                "0",
                "2",
                "4",
                "6",
                "8",
                "10",
                "12+"
            ),
            DEBUG_STEPS => heat_legend!(
                "March steps",
                "steps",
                "0",
                "40",
                "80",
                "120",
                "160",
                "200",
                "240+"
            ),
            _ => None,
        }
    }

    fn debug_view_category(&self, _debug_mode: u32) -> &'static str {
        helio_mesh_api::IMPOSTOR_DEBUG_CATEGORY
    }

    /// Its programs are made off the frame.
    fn needs_frame(&self) -> bool {
        self.kit.compiling()
    }

    fn prepare(&mut self, ctx: &helio_core::PrepareContext) -> HelioResult<()> {
        if debug_mode_ours(self.mode) {
            let format = self.target_format;
            self.kit.poll(
                ctx.device,
                "Compile traced shadow debug views",
                WITHOUT,
                move |device| DebugKit::new(device, format),
            );
        }
        Ok(())
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        ctx: &helio_core::DescriptorContext<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        if !debug_mode_ours(self.mode) || self.kit.get().is_none() {
            return None;
        }
        let color_attachments =
            storage.retain_boxed_slice(Box::new([Some(wgpu::RenderPassColorAttachment {
                view: ctx.target,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })]));
        Some(wgpu::RenderPassDescriptor {
            label: Some("Impostor Trace Debug"),
            color_attachments,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(images) = ctx.try_value(self.ports.images) else {
            return Ok(());
        };
        let (debug, history) = (&images.0, &images.1);
        let Some(kit) = self.kit.get().filter(|_| debug_mode_ours(self.mode)) else {
            return Ok(());
        };
        ctx.write_buffer(&kit.params, 0, bytemuck::cast_slice(&[self.mode, 0, 0, 0]));
        let bound = group(
            ctx.device,
            &kit.layout,
            vec![
                kit.params.as_entire_binding(),
                wgpu::BindingResource::TextureView(debug),
                wgpu::BindingResource::TextureView(history),
            ],
        );
        let Some(mut pass) = ctx.render_cmds() else {
            return Ok(());
        };
        pass.set_pipeline(&kit.pipeline);
        pass.set_bind_group(0, &bound, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }
}

#[cfg(test)]
mod reach_tests {
    use super::{grid_source, traced_reach, GRID_CELL_DEFAULT, GRID_SIDE, GRID_SNAP_CELLS};

    #[test]
    fn the_lookup_s_bounds_are_the_core_shader_s() {
        let source = super::core_source();
        let max_steps = super::TRACED_MARCH_STEPS - 1;
        assert!(source.contains(&format!("const TRACED_MAX_STEPS: u32 = {max_steps}u;")));
        let refs = super::TRACED_MAX_REFS;
        assert!(source.contains(&format!("const TRACED_MAX_REFS: u32 = {refs}u;")));
        let steps = super::TRACED_PIXEL_STEPS;
        assert!(source.contains(&format!("const TRACED_PIXEL_STEPS: u32 = {steps}u;")));
    }

    #[test]
    fn the_window_s_constants_are_the_grid_shader_s() {
        let source = grid_source();
        assert!(source.contains(&format!("const GRID_SIDE: u32 = {GRID_SIDE}u;")));
        assert!(source.contains(&format!("const GRID_SNAP: f32 = {GRID_SNAP_CELLS:.1};")));
        assert!(source.contains("let cell = bitcast<f32>(params.cascades.y);"));
    }

    #[test]
    fn the_coarse_map_s_snap_is_its_shader_s() {
        let snap = super::MAP_SNAP_TEXELS;
        assert!(super::map_source().contains(&format!("const MAP_SNAP: f32 = {snap:.1};")));
    }

    #[test]
    fn sources_alone_are_traced_inside_the_window_wherever_the_eye_is_in_its_snap() {
        for cell in [4.0, GRID_CELL_DEFAULT, 16.0, 32.0] {
            let half = 0.5 * GRID_SIDE as f32 * cell;
            assert!(traced_reach(cell) + 0.5 * GRID_SNAP_CELLS * cell <= half);
        }
        // Past the last cascade (the instances' casters cast into nothing there), at any cell.
        let max_split = helio_light_api::default_pssm_splits()[3];
        assert!(traced_reach(4.0) > max_split / 2.0);
        assert!(traced_reach(GRID_CELL_DEFAULT) > max_split);
        assert!(
            traced_reach(16.0) > 3500.0,
            "16 m cells reach {}",
            traced_reach(16.0)
        );
    }
}
