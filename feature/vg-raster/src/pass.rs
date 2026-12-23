//! Pipelines, targets and the per-frame encode of the virtual-geometry raster.

use crate::abi::{self, ClassifyParams, VgRasterParams, TILE_SIZE};
use crate::shaders;
use helio_core::CommandRecorder;
use helio_pass_vg_cull::VgTileEstimate;
use wgpu::util::DeviceExt;

/// Format of the visibility target: `vis_pack(visible_cluster, tri)` per pixel.
pub const VIS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
/// Format of the Tier 1 depth target (reversed-Z, see `helio_core::depth`).
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Device features Tier 2 uses when available. Request them as OPTIONAL
/// (intersect with the adapter's features). Both are needed: wgpu requires
/// `SHADER_INT64` for 64-bit atomics and naga validates 64-bit atomics against
/// both capabilities.
pub fn optional_features() -> wgpu::Features {
    wgpu::Features::SHADER_INT64 | wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX
}

/// True when `features` allow the 64-bit atomic software kernel.
pub fn supports_int64_atomics(features: wgpu::Features) -> bool {
    features.contains(optional_features())
}

#[derive(Clone, Debug)]
pub struct VgRasterConfig {
    /// Cull back faces in Tier 1 and Tier 2. Double-sided materials would need
    /// a per-material flag instead (open issue in the crate docs).
    pub cull_back: bool,
    /// Capacity of each 16x16 tile's triangle list in the no-int64 fallback.
    pub tile_bin_cap: u32,
    /// A tile with at least this many overlapping triangles is dense.
    pub dense_tri_threshold: u32,
    /// A tile with at least this many depth-test-passing pixel hits is dense
    /// (256 pixels per tile, so `256 * K` = average depth complexity K).
    pub dense_hit_threshold: u32,
    /// Divides both thresholds: higher lowers the overlap a tile needs to be
    /// classified dense. Set per frame from `VirtualGeometrySettings`.
    pub dense_sensitivity: f32,
    /// A previously dense tile stays dense above this fraction of the thresholds.
    pub dense_hysteresis: f32,
    /// Frames a tile stays dense after its counters last qualified (latch with
    /// decay; 1 = no latch).
    pub dense_latch_frames: u32,
    /// Most dense tiles per frame; the excess stays on Tier 2.
    pub dense_max_tiles: u32,
    /// Use the tiled fallback even when 64-bit atomics are available.
    pub force_tile_fallback: bool,
    /// The view the raster draws has a clip plane (`helio_core::view`): the
    /// hardware raster tests it per pixel (the cull sends every cluster
    /// crossing it there).
    pub clip: bool,
    /// The run draws through another space (its instances carry remaps,
    /// `helio_vg_format::VgRun::chained`): every tier clips each fragment to
    /// what its instance's chain shows (`shaders/vg_chain_clip.wgsl`, group 3,
    /// [`VgChainClip`]).
    pub chain_clip: bool,
    /// The software kernels count each tile's triangles and pixel hits, which only
    /// the dense-tile classification reads. Turn it off while nothing consumes that
    /// classification (Tier 3 off, no debug view): the counters are contended
    /// atomics on a few thousand words and the pixels do not depend on them.
    pub count_tiles: bool,
    /// The impostor switch the run dissolves its instances at
    /// (`vg_dissolved`); a zero `dissolve_band` dissolves nothing.
    pub impostor_switch: helio_mesh_api::ImpostorSwitch,
    /// The run's object rows carry a dissolve level of their own
    /// (`helio_mesh_api::INSTANCE_FLAG_SET`).
    pub row_dissolve: bool,
}

/// Calibration override (measurement runs only): a `u32` from the environment.
fn env_u32(name: &str) -> Option<u32> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

impl Default for VgRasterConfig {
    fn default() -> Self {
        Self {
            cull_back: true,
            row_dissolve: false,
            tile_bin_cap: 1024,
            dense_tri_threshold: env_u32("HELIO_VG_DENSE_TRI").unwrap_or(64).max(1),
            dense_hit_threshold: env_u32("HELIO_VG_DENSE_HIT").unwrap_or(64).max(1),
            dense_sensitivity: 1.0,
            dense_hysteresis: 0.5,
            dense_latch_frames: env_u32("HELIO_VG_DENSE_LATCH").unwrap_or(8),
            dense_max_tiles: env_u32("HELIO_VG_DENSE_MAX_TILES").unwrap_or(512),
            force_tile_fallback: false,
            clip: false,
            chain_clip: false,
            count_tiles: true,
            impostor_switch: helio_mesh_api::ImpostorSwitch::default(),
        }
    }
}

/// The hardware raster's one vertex buffer: its bin's `first` (a `u32` range word), the same
/// for every instance of a draw (stride 0, instance rate; `@location(0)` in the shaders).
const BIN_FIRST_ATTRIBUTES: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Uint32];
const BIN_FIRST_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
    array_stride: 0,
    step_mode: wgpu::VertexStepMode::Instance,
    attributes: &BIN_FIRST_ATTRIBUTES,
};

/// Scene-side inputs of one raster encode. These are the (documented)
/// placeholder bindings for T5's outputs and the scene join; see the crate docs.
pub struct VgRasterInputs<'a> {
    /// The frame's number (`VgRasterParams::frame`).
    pub frame: u32,
    /// Camera storage buffer (`GpuCameraUniforms` layout; `view_index` selects).
    pub camera: &'a wgpu::Buffer,
    pub view_index: u32,
    /// `helio-vg-stream` page pool (`array<u32>`, `PAGE_BYTES` per slot).
    pub pages: &'a wgpu::Buffer,
    /// `vg_asset_quant` (`array<vec4<f32>>`: lattice origin xyz, step w) by asset slot.
    pub asset_quant: &'a wgpu::Buffer,
    /// The cull's `visible_clusters` (`GpuVisibleCluster {instance, cluster_slot}`);
    /// the HW bins and the SW range index into it by unified index.
    pub visible: &'a wgpu::Buffer,
    /// `GpuVgInstance` rows.
    pub vg_instances: &'a wgpu::Buffer,
    /// The scene join's `static_objects` rows (`abi::OBJECT_STRIDE` = 240 B stride).
    pub objects: &'a wgpu::Buffer,
    /// `vg_composed_objects` and `vg_composed_parts` (`helio_vg_format::composed`):
    /// what `INST_COMPOSED` instances read; `None` binds stand-ins (never read).
    pub composed: Option<(&'a wgpu::Buffer, &'a wgpu::Buffer)>,
    /// The run's instance contexts (`helio_vg_format::VgRun::instance_context`,
    /// `GpuVgInstanceContext` rows indexed like `vg_instances`), when its cull
    /// publishes them: every kernel then reads an instance's model, asset and
    /// composed words from its row. `None` binds a zero row, and the kernels
    /// build the same context from the object rows
    /// (`helio_vg_format::instance_context_wgsl`).
    pub contexts: Option<&'a wgpu::Buffer>,
    /// 4 x `DrawIndirectArgs` (one per `abi::HW_BIN_CAPS`), at this byte offset,
    /// each with `first_instance` 0.
    pub hw_indirect: &'a wgpu::Buffer,
    pub hw_indirect_offset: u64,
    /// The hardware bins' `{first, count}` (bin `b`'s at `hw_ranges_offset + b * 8`; the
    /// cull's `state` at `helio_pass_vg_cull::range_offset(phase, 0)`): each draw reads its
    /// bin's `first` as a stride-0 instance-rate vertex attribute and draws visible
    /// cluster `instance_index + first`. Needs `VERTEX` usage. The base is not the args'
    /// `first_instance`: wgpu on DX12 drops that from `instance_index` unless indirect-call
    /// validation is on, and the hosts turn it off in release.
    pub hw_ranges: &'a wgpu::Buffer,
    pub hw_ranges_offset: u64,
    /// `{first, count}` of the software bin at word `sw_meta_offset_words`: a
    /// standalone [`abi::SwMeta`] (offset 0) or the cull's `state` buffer
    /// (offset `helio_pass_vg_cull::state::RANGES + phase * 12 + 4 * 2`).
    pub sw_meta: &'a wgpu::Buffer,
    pub sw_meta_offset_words: u32,
    /// `DispatchIndirect` args for the software clusters `{min(n, 32768), ceil(n / 32768), 1}` (`abi::sw_dispatch_args`).
    pub sw_dispatch: &'a wgpu::Buffer,
    pub sw_dispatch_offset: u64,
    /// Alpha-masked clusters (bins 6 and 7 of the cull). `None` records nothing
    /// for them; the opaque tiers are identical either way.
    pub masked: Option<VgMaskedInputs<'a>>,
    /// The chains a run drawn through another space clips to
    /// ([`VgRasterConfig::chain_clip`]); such a run records nothing without it.
    pub clip: Option<VgChainClip<'a>>,
}

/// What [`VgRasterConfig::chain_clip`] clips with (group 3 of every tier): each
/// instance's chain, the portals' chain rows and aperture mask
/// (`helio_portal_api`), and the frame's remaps (drawn space to the content's
/// world, `helio_frame_api::lighting::VIEW_REMAPS`).
#[derive(Clone, Copy)]
pub struct VgChainClip<'a> {
    pub remaps: &'a wgpu::Buffer,
    pub chains: &'a wgpu::Buffer,
    pub stages: &'a wgpu::Buffer,
    pub mask: &'a wgpu::TextureView,
    pub view_remaps: &'a wgpu::Buffer,
}

/// Inputs of the alpha-masked tiers (see `helio_mats::vg_alpha`).
#[derive(Clone, Copy)]
pub struct VgMaskedInputs<'a> {
    /// The scene's `materials` table (`GpuMaterial` rows).
    pub materials: &'a wgpu::Buffer,
    /// Material texture metadata and the texture table.
    pub material_textures: helio_mats::MaterialTextureBindings<'a>,
    /// Byte offset in `hw_indirect` of the masked hardware `DrawIndirectArgs`
    /// (vertex count `3 * 128`, `first_instance` 0).
    pub hw_indirect_offset: u64,
    /// Byte offset in [`VgRasterInputs::hw_ranges`] of the masked hardware bin's
    /// `{first, count}` (its draw's base, as for the opaque bins).
    pub hw_ranges_offset: u64,
    /// Word offset in `sw_meta` of the masked software bin's `{first, count}`.
    pub sw_meta_offset_words: u32,
    /// Byte offset in `sw_dispatch` of the masked software `DispatchIndirect`.
    pub sw_dispatch_offset: u64,
}

/// Targets and per-frame buffers owned by the raster. Recreate on resize.
pub struct VgTargets {
    pub width: u32,
    pub height: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    /// `R32Uint`, cleared to [`abi::VIS_EMPTY`]; Tier 1 `vis_pack` ids.
    pub vis: wgpu::Texture,
    pub vis_view: wgpu::TextureView,
    /// `Depth32Float`, cleared to 0 (reversed-Z); Tier 1 depth.
    pub depth: wgpu::Texture,
    pub depth_view: wgpu::TextureView,
    /// Tier 2 result: `width * height` 64-bit keys `depth_bits << 32 | id`
    /// (row-major, 0 = empty). Read it as `array<vec2<u32>>` (x = id, y =
    /// depth bits) in either kernel mode.
    pub sw_keys: wgpu::Buffer,
    /// `[tile*2]` triangles, `[tile*2+1]` hits, per 16x16 tile (`u32`).
    pub tile_counters: wgpu::Buffer,
    /// `abi::stat` counters (`u32`).
    pub stats: wgpu::Buffer,
    /// Dense masks (one `u32` per tile), double-buffered.
    pub dense_masks: [wgpu::Buffer; 2],
    /// Compact list of dense tile indices (`u32`, `tile_count` capacity).
    pub dense_list: wgpu::Buffer,
    /// `[x, y, z, count]`: DispatchIndirect args for one workgroup per dense tile + count.
    pub dense_args: wgpu::Buffer,
    /// Persistent per-tile latch age of the dense classification.
    pub dense_age: wgpu::Buffer,
    /// Bound as the estimate when no cull estimate is given (a buffer the
    /// classifier layout needs, distinct from `dense_age`, which it also writes).
    pub(crate) no_estimate: wgpu::Buffer,
    pub(crate) tile_bin_counts: wgpu::Buffer,
    pub(crate) tile_bin_entries: wgpu::Buffer,
    pub(crate) params: [wgpu::Buffer; 2],
    pub(crate) params_masked: [wgpu::Buffer; 2],
    pub(crate) classify_params: wgpu::Buffer,
    parity: usize,
}

impl VgTargets {
    pub fn new(device: &wgpu::Device, width: u32, height: u32, raster: &VgRaster) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let tiles_x = width.div_ceil(TILE_SIZE);
        let tiles_y = height.div_ceil(TILE_SIZE);
        let tiles = (tiles_x * tiles_y) as u64;
        let tex = |label, format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let vis = tex(
            "VG Vis",
            VIS_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );
        let depth = tex(
            "VG Depth",
            DEPTH_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );
        let buf = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };
        let st = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let fallback = raster.uses_tile_fallback();
        let cap = raster.tile_bin_cap() as u64;
        let make_params = || {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("VG Raster Params"),
                size: std::mem::size_of::<VgRasterParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let params = [make_params(), make_params()];
        let params_masked = [make_params(), make_params()];
        let classify_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("VG Classify Params"),
            contents: bytemuck::bytes_of(&ClassifyParams {
                tile_count: tiles as u32,
                tri_thresh: raster.config.dense_tri_threshold,
                hit_thresh: raster.config.dense_hit_threshold,
                hysteresis: raster.config.dense_hysteresis,
                max_dense: raster.config.dense_max_tiles,
                latch: raster.config.dense_latch_frames,
                est_base: ClassifyParams::NO_ESTIMATE,
                sensitivity: raster.config.dense_sensitivity,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        Self {
            width,
            height,
            tiles_x,
            tiles_y,
            vis_view: vis.create_view(&Default::default()),
            vis,
            depth_view: depth.create_view(&Default::default()),
            depth,
            sw_keys: buf("VG SW Keys", width as u64 * height as u64 * 8, st),
            tile_counters: buf("VG Tile Counters", tiles * 8, st),
            stats: buf("VG Raster Stats", abi::stat::COUNT as u64 * 4, st),
            dense_masks: [
                buf("VG Dense Mask A", tiles * 4, st),
                buf("VG Dense Mask B", tiles * 4, st),
            ],
            dense_list: buf("VG Dense List", tiles * 4, st),
            dense_args: buf("VG Dense Args", 16, st | wgpu::BufferUsages::INDIRECT),
            dense_age: buf("VG Dense Age", tiles * 4, st),
            no_estimate: buf("VG No Estimate", 16, st),
            tile_bin_counts: buf(
                "VG Tile Bin Counts",
                if fallback { tiles * 4 } else { 16 },
                st,
            ),
            tile_bin_entries: buf(
                "VG Tile Bin Entries",
                if fallback { tiles * cap * 4 } else { 16 },
                st,
            ),
            params,
            params_masked,
            classify_params,
            parity: 0,
        }
    }

    /// The dense mask classified in the previous `encode`: use it to route
    /// *this* frame's clusters (one-frame-late detection, plan 5.3). All zero
    /// before the first encode.
    pub fn dense_mask_last_frame(&self) -> &wgpu::Buffer {
        &self.dense_masks[self.parity ^ 1]
    }
}

fn storage_entry(
    binding: u32,
    vis: wgpu::ShaderStages,
    read_only: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
fn uniform_entry(binding: u32, vis: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
fn depth_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}
fn bgl(
    device: &wgpu::Device,
    label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    })
}
fn pipeline_layout(
    device: &wgpu::Device,
    label: &str,
    layouts: &[&wgpu::BindGroupLayout],
) -> wgpu::PipelineLayout {
    pipeline_layout_with_clip(device, label, layouts, None)
}
/// `layouts` in groups 0.., then `clip` in group 3 (a run drawn through
/// another space, [`VgChainClip`]).
fn pipeline_layout_with_clip(
    device: &wgpu::Device,
    label: &str,
    layouts: &[&wgpu::BindGroupLayout],
    clip: Option<&wgpu::BindGroupLayout>,
) -> wgpu::PipelineLayout {
    let mut layouts: Vec<Option<&wgpu::BindGroupLayout>> =
        layouts.iter().map(|l| Some(*l)).collect();
    if let Some(clip) = clip {
        layouts.resize(CLIP_GROUP as usize, None);
        layouts.push(Some(clip));
    }
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &layouts,
        immediate_size: 0,
    })
}
/// The bind group of [`VgChainClip`] in every tier's pipelines.
const CLIP_GROUP: u32 = 3;
fn clip_layout(
    device: &wgpu::Device,
    label: &str,
    vis: wgpu::ShaderStages,
) -> wgpu::BindGroupLayout {
    let fragment_or_compute = vis;
    bgl(
        device,
        label,
        &[
            storage_entry(0, fragment_or_compute, true),
            storage_entry(1, fragment_or_compute, true),
            storage_entry(2, fragment_or_compute, true),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: fragment_or_compute,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            uniform_entry(4, fragment_or_compute),
        ],
    )
}
fn module(device: &wgpu::Device, label: &str, src: String) -> wgpu::ShaderModule {
    // Expands the prelude `vg_bindings.wgsl` opts into (the frame's camera),
    // and the portals' chain tests a chain-clipped run's kernels use.
    helio_core::shader::module_with(
        device,
        label,
        src.as_str(),
        &[
            helio_portal_api::PORTAL_CHAIN_SNIPPET,
            helio_mesh_api::REPRESENTATION_SNIPPET,
        ],
    )
}
/// `VG_DISSOLVE` (`vg_bindings.wgsl`) for a pipeline whose kernel tests
/// `vg_dissolved`: on only when the switch has a dissolve band, so a run
/// without one compiles the test away.
fn dissolve_constants(config: &VgRasterConfig) -> [(&'static str, f64); 2] {
    let on = config.impostor_switch.pixels > 0.0 && config.impostor_switch.dissolve_band > 0.0;
    [
        ("VG_DISSOLVE", if on { 1.0 } else { 0.0 }),
        ("VG_ROW_DISSOLVE", if config.row_dissolve { 1.0 } else { 0.0 }),
    ]
}

fn compute(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
    constants: &[(&str, f64)],
) -> helio_core::shader::DeferredCompute {
    compute_with(device, label, layout, module, entry, constants, true)
}

/// A software raster kernel: built without the zero-initialisation of workgroup
/// memory. That clear is one thread writing every shared word before any other
/// starts, once a workgroup (a cluster, or a tile), and these kernels hold
/// kilobytes there (vertices, part placements, triangle setups). Each reads a
/// shared word only after a thread of the same workgroup wrote it: vertex rows
/// below the cluster's vertex count (a triangle naming one past it is skipped),
/// an owner slot and a placement row after their writers
/// (`vg_cluster_place.wgsl`), every setup row of a batch, and the counters the
/// tile kernel stores itself.
fn raster_kernel(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
    constants: &[(&str, f64)],
) -> helio_core::shader::DeferredCompute {
    compute_with(device, label, layout, module, entry, constants, false)
}

fn compute_with(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
    constants: &[(&str, f64)],
    zero_initialize_workgroup_memory: bool,
) -> helio_core::shader::DeferredCompute {
    helio_core::shader::create_compute_pipeline_deferred(device, wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants,
            zero_initialize_workgroup_memory,
        },
        cache: None,
    })
}

struct Sw64 {
    pipeline: helio_core::shader::DeferredCompute,
    bgl1: wgpu::BindGroupLayout,
}
struct TileFallback {
    bin: helio_core::shader::DeferredCompute,
    bin_bgl1: wgpu::BindGroupLayout,
    raster: helio_core::shader::DeferredCompute,
    raster_bgl1: wgpu::BindGroupLayout,
}

/// The raster pass: Tier 1 pipeline, Tier 2 kernels (64-bit atomic or tiled
/// fallback, chosen at construction), and tile classification.
pub struct VgRaster {
    pub config: VgRasterConfig,
    hw: helio_core::shader::DeferredRender,
    bgl0_vertex: wgpu::BindGroupLayout,
    bgl0_compute: wgpu::BindGroupLayout,
    sw64: Option<Sw64>,
    tile: Option<TileFallback>,
    /// Tiles dense last frame first, then the others (they share the slots).
    classify_kept: helio_core::shader::DeferredCompute,
    classify_new: helio_core::shader::DeferredCompute,
    classify_args: helio_core::shader::DeferredCompute,
    classify_bgl: wgpu::BindGroupLayout,
    binding: helio_mats::MaterialBindingConfig,
    /// Built by a task started with the raster ([`Self::start_masked_compile`]);
    /// empty until it lands.
    /// `None` inside: the compile failed (reported), nothing masked draws.
    masked: std::sync::Arc<std::sync::OnceLock<Option<MaskedPipelines>>>,
    /// The run's owner draws classic until `masked` landed; without one the
    /// first masked draw waits for it.
    pub classic_while_compiling: bool,
    /// Whether the masked compile was started ([`Self::start_masked_compile`]).
    masked_started: std::sync::atomic::AtomicBool,
    /// What the masked pipelines' worker compile builds them on.
    device: wgpu::Device,
    /// The masked tiers' material groups (hardware, software): they hold the
    /// texture table.
    hw_alpha: helio_core::gpu_cache::BindGroupSlot,
    sw_alpha: helio_core::gpu_cache::BindGroupSlot,
    /// Group 3 of a chain-clipped run (render and compute visibility).
    clip_bgl: Option<(wgpu::BindGroupLayout, wgpu::BindGroupLayout)>,
    /// Bound as the composed rows and parts while none are published.
    composed_stand_in: (wgpu::Buffer, wgpu::Buffer),
    /// Bound as the instance contexts while the run's cull publishes none
    /// (`helio_vg_format::instance_context_stand_in`: one row, not written).
    context_stand_in: wgpu::Buffer,
}

struct MaskedPipelines {
    hw: helio_core::shader::DeferredRender,
    hw_bgl1: wgpu::BindGroupLayout,
    /// Software masked kernel (64-bit atomics only) and its alpha group (2).
    sw: Option<(helio_core::shader::DeferredCompute, wgpu::BindGroupLayout)>,
}


/// What the masked pipelines are built from, owned by the task that builds them.
struct MaskedSpec {
    binding: helio_mats::MaterialBindingConfig,
    config: VgRasterConfig,
    bgl0_vertex: wgpu::BindGroupLayout,
    bgl0_compute: wgpu::BindGroupLayout,
    /// Group 1 of the software kernel (64-bit atomics only).
    sw_bgl1: Option<wgpu::BindGroupLayout>,
    clip_bgl: Option<(wgpu::BindGroupLayout, wgpu::BindGroupLayout)>,
}

fn build_masked(device: &wgpu::Device, spec: &MaskedSpec) -> MaskedPipelines {
    let f = wgpu::ShaderStages::FRAGMENT;
    let c = wgpu::ShaderStages::COMPUTE;
    let hw_bgl1 = bgl(
        device,
        "VG HW Masked G1 (alpha)",
        &helio_mats::vg_alpha::layout_entries(spec.binding, 0, f),
    );
    let hw_mod = module(
        device,
        "VG HW Raster Masked",
        shaders::hw_masked_source(spec.binding, spec.config.chain_clip),
    );
    let hw_layout = pipeline_layout_with_clip(
        device,
        "VG HW Raster Masked PL",
        &[&spec.bgl0_vertex, &hw_bgl1],
        spec.clip_bgl.as_ref().map(|(render, _)| render),
    );
    let hw = helio_core::shader::create_render_pipeline_deferred(device, wgpu::RenderPipelineDescriptor {
        label: Some("VG HW Raster Masked"),
        layout: Some(&hw_layout),
        vertex: wgpu::VertexState {
            module: &hw_mod,
            entry_point: Some("vs_masked"),
            compilation_options: Default::default(),
            buffers: &[Some(BIN_FIRST_LAYOUT)],
        },
        fragment: Some(wgpu::FragmentState {
            module: &hw_mod,
            entry_point: Some("fs_masked"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[
                    (
                        helio_frame_api::view::CLIP_CONSTANT,
                        if spec.config.clip { 1.0 } else { 0.0 },
                    ),
                    dissolve_constants(&spec.config)[0],
                    dissolve_constants(&spec.config)[1],
                ],
                ..Default::default()
            },
            targets: &[Some(wgpu::ColorTargetState {
                format: VIS_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::RED,
            })],
        }),
        // Two-sided foliage must keep its back faces: the fragment stage
        // discards them for single-sided materials instead.
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(helio_core::depth::NEARER),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let sw = spec.sw_bgl1.as_ref().map(|sw_bgl1| {
        let alpha_bgl = bgl(
            device,
            "VG SW Masked G2 (alpha)",
            &helio_mats::vg_alpha::layout_entries(spec.binding, 0, c),
        );
        let m = module(
            device,
            "VG SW Raster Masked",
            shaders::sw_masked_source(spec.binding, spec.config.chain_clip),
        );
        let pl = pipeline_layout_with_clip(
            device,
            "VG SW Raster Masked PL",
            &[&spec.bgl0_compute, sw_bgl1, &alpha_bgl],
            spec.clip_bgl.as_ref().map(|(_, compute)| compute),
        );
        (
            raster_kernel(
                device,
                "VG SW Raster Masked",
                &pl,
                &m,
                "sw_raster_masked_main",
                &dissolve_constants(&spec.config),
            ),
            alpha_bgl,
        )
    });
    MaskedPipelines { hw, hw_bgl1, sw }
}

impl VgRaster {
    /// Build every pipeline. 64-bit atomics are used iff the device was created
    /// with [`optional_features`] and `config.force_tile_fallback` is false.
    pub fn new(device: &wgpu::Device, config: VgRasterConfig) -> Self {
        let int64 = supports_int64_atomics(device.features()) && !config.force_tile_fallback;
        // Tier 1's fragment stage reads the camera too (a clipped view's
        // plane, `vg_view_clipped`).
        let v = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let c = wgpu::ShaderStages::COMPUTE;
        let group0 = |vis| {
            let mut e: Vec<_> = (0..6).map(|b| storage_entry(b, vis, true)).collect();
            e.push(uniform_entry(6, vis));
            // 7, 8: the composed instances' object rows and part table.
            e.push(storage_entry(7, vis, true));
            e.push(storage_entry(8, vis, true));
            // 9: the run's instance contexts.
            e.push(storage_entry(9, vis, true));
            e
        };
        let bgl0_vertex = bgl(device, "VG Raster G0 (vertex)", &group0(v));
        let bgl0_compute = bgl(device, "VG Raster G0 (compute)", &group0(c));
        let clip = config.chain_clip;
        let dissolve = dissolve_constants(&config);
        let clip_bgl = clip.then(|| {
            (
                clip_layout(
                    device,
                    "VG Raster Clip G3 (fragment)",
                    wgpu::ShaderStages::FRAGMENT,
                ),
                clip_layout(device, "VG Raster Clip G3 (compute)", c),
            )
        });
        let clip_render = clip_bgl.as_ref().map(|(render, _)| render);
        let clip_compute = clip_bgl.as_ref().map(|(_, compute)| compute);

        // Tier 1.
        let hw_mod = module(device, "VG HW Raster", shaders::hw_raster_source(clip));
        let hw_layout =
            pipeline_layout_with_clip(device, "VG HW Raster PL", &[&bgl0_vertex], clip_render);
        let hw = helio_core::shader::create_render_pipeline_deferred(device, wgpu::RenderPipelineDescriptor {
            label: Some("VG HW Raster"),
            layout: Some(&hw_layout),
            vertex: wgpu::VertexState {
                module: &hw_mod,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(BIN_FIRST_LAYOUT)],
            },
            fragment: Some(wgpu::FragmentState {
                module: &hw_mod,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[
                        (
                            helio_frame_api::view::CLIP_CONSTANT,
                            if config.clip { 1.0 } else { 0.0 },
                        ),
                        dissolve_constants(&config)[0],
                        dissolve_constants(&config)[1],
                    ],
                    ..Default::default()
                },
                targets: &[Some(wgpu::ColorTargetState {
                    format: VIS_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::RED,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: config.cull_back.then_some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(helio_core::depth::NEARER),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // Tier 2.
        let (sw64, tile) = if int64 {
            let m = module(device, "VG SW Raster", shaders::sw_raster_source(clip));
            let bgl1 = bgl(
                device,
                "VG SW Raster G1",
                &[
                    storage_entry(0, c, false),
                    depth_entry(1),
                    storage_entry(2, c, false),
                    storage_entry(3, c, false),
                    storage_entry(4, c, true),
                ],
            );
            let pl = pipeline_layout_with_clip(
                device,
                "VG SW Raster PL",
                &[&bgl0_compute, &bgl1],
                clip_compute,
            );
            (
                Some(Sw64 {
                    pipeline: raster_kernel(device, "VG SW Raster", &pl, &m, "sw_raster_main", &dissolve),
                    bgl1,
                }),
                None,
            )
        } else {
            let bm = module(device, "VG SW Bin", shaders::sw_bin_source());
            let bin_bgl1 = bgl(
                device,
                "VG SW Bin G1",
                &[
                    storage_entry(0, c, false),
                    storage_entry(1, c, false),
                    storage_entry(2, c, false),
                    storage_entry(3, c, true),
                ],
            );
            let bpl = pipeline_layout(device, "VG SW Bin PL", &[&bgl0_compute, &bin_bgl1]);
            let tm = module(device, "VG Tile Raster", shaders::tile_raster_source(clip));
            let raster_bgl1 = bgl(
                device,
                "VG Tile Raster G1",
                &[
                    storage_entry(0, c, true),
                    storage_entry(1, c, true),
                    storage_entry(2, c, false),
                    depth_entry(3),
                    storage_entry(4, c, false),
                ],
            );
            let tpl = pipeline_layout_with_clip(
                device,
                "VG Tile Raster PL",
                &[&bgl0_compute, &raster_bgl1],
                clip_compute,
            );
            (
                None,
                Some(TileFallback {
                    bin: raster_kernel(device, "VG SW Bin", &bpl, &bm, "sw_bin_main", &[]),
                    bin_bgl1,
                    raster: raster_kernel(device, "VG Tile Raster", &tpl, &tm, "tile_raster_main", &dissolve),
                    raster_bgl1,
                }),
            )
        };

        // Classification.
        let cm = module(device, "VG Tile Classify", shaders::tile_classify_source());
        let classify_bgl = bgl(
            device,
            "VG Classify G0",
            &[
                uniform_entry(0, c),
                storage_entry(1, c, true),
                storage_entry(2, c, true),
                storage_entry(3, c, false),
                storage_entry(4, c, false),
                storage_entry(5, c, false),
                storage_entry(6, c, true),
                storage_entry(7, c, false),
            ],
        );
        let cpl = pipeline_layout(device, "VG Classify PL", &[&classify_bgl]);
        let classify_kept = compute(
            device,
            "VG Tile Classify Kept",
            &cpl,
            &cm,
            "classify_kept_main",
            &[],
        );
        let classify_new = compute(
            device,
            "VG Tile Classify New",
            &cpl,
            &cm,
            "classify_new_main",
            &[],
        );
        let classify_args = compute(device, "VG Dense Args", &cpl, &cm, "dense_args_main", &[]);
        Self {
            config,
            hw,
            bgl0_vertex,
            bgl0_compute,
            sw64,
            tile,
            classify_kept,
            classify_new,
            classify_args,
            classify_bgl,
            binding: helio_mats::MaterialBindingConfig::for_device(device),
            masked: Default::default(),
            classic_while_compiling: false,
            masked_started: Default::default(),
            device: device.clone(),
            hw_alpha: Default::default(),
            sw_alpha: Default::default(),
            clip_bgl,
            composed_stand_in: (
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("VG Raster Composed Objects Stand-in"),
                    size: abi::OBJECT_STRIDE,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }),
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("VG Raster Composed Parts Stand-in"),
                    size: helio_vg_format::composed::stand_in().len() as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }),
            ),
            // A new buffer is zero: one row no cull wrote.
            context_stand_in: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("VG Raster Instance Context Stand-in"),
                size: helio_vg_format::instance_context_stand_in().len() as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
        }
    }

    /// The capacity of a tile's triangle list in the tiled fallback: the
    /// configured one, at most what the kernel walks ([`abi::TILE_BIN_CAP_MAX`]).
    pub fn tile_bin_cap(&self) -> u32 {
        self.config.tile_bin_cap.min(abi::TILE_BIN_CAP_MAX)
    }

    /// True when Tier 2 runs the tiled shared-memory fallback.
    pub fn uses_tile_fallback(&self) -> bool {
        self.tile.is_some()
    }

    /// True when the software masked kernel exists (64-bit atomics): the cull may
    /// then route masked software-class clusters to its software masked bin.
    pub fn supports_sw_masked(&self) -> bool {
        self.sw64.is_some()
    }

    /// The masked pipelines, once the worker that builds them landed them.
    fn masked_pipelines(&self) -> Option<&MaskedPipelines> {
        if self.classic_while_compiling {
            self.start_masked_compile();
        } else {
            self.wait_for_pipelines();
        }
        self.masked.get().and_then(Option::as_ref)
    }

    /// Whether the masked pipelines landed: what a run's gate watches
    /// (`helio_vg_format::VgRunGate::watch`), so its owner draws classic until
    /// then.
    pub fn masked_probe(&self) -> impl Fn() -> bool + Send + Sync + 'static {
        let masked = std::sync::Arc::clone(&self.masked);
        move || masked.get().is_some()
    }

    /// Starts the masked compile if it was not, and blocks until it landed.
    fn wait_for_pipelines(&self) {
        self.start_masked_compile();
        while self.masked.get().is_none() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Builds the masked pipelines on one registered task
    /// ([`helio_tasks::submit`]), once: the masked kernels are long, and built
    /// one after another on the frame at their first use they held it for most
    /// of a second. A run whose owner draws classic meanwhile starts it early
    /// (its gate opening) and draws no masked bin until it landed; any other
    /// waits at its first masked draw.
    pub fn start_masked_compile(&self) {
        if self
            .masked_started
            .swap(true, std::sync::atomic::Ordering::AcqRel)
        {
            return;
        }
        let device = &self.device;
        let spec = MaskedSpec {
            binding: self.binding,
            config: self.config.clone(),
            bgl0_vertex: self.bgl0_vertex.clone(),
            bgl0_compute: self.bgl0_compute.clone(),
            sw_bgl1: self.sw64.as_ref().map(|sw| sw.bgl1.clone()),
            clip_bgl: self.clip_bgl.clone(),
        };
        let slot = std::sync::Arc::downgrade(&self.masked);
        let device = device.clone();
        helio_tasks::submit(
            helio_tasks::JobSpec::new("Compile VG masked raster pipelines").owner("meshes"),
            move |_| {
                // A raster dropped before the task ran needs nothing built.
                if slot.strong_count() == 0 {
                    return;
                }
                let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    helio_core::shader::batched(|| build_masked(&device, &spec))
                }))
                .ok();
                if let Some(slot) = slot.upgrade() {
                    let _ = slot.set(built);
                }
            },
        );
    }

    /// Record the whole raster for a single-phase frame: clears, Tier 1 draws,
    /// Tier 2, tile classify. Equivalent to [`Self::encode_phase`] for phase 0
    /// followed by [`Self::encode_classify`].
    ///
    /// `queue.write_buffer` is used for the small uniform block, so call this
    /// once per submission per `VgTargets`.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        t: &mut VgTargets,
        i: &VgRasterInputs<'_>,
    ) {
        let mut rec = CommandRecorder::from_encoder(encoder);
        self.encode_phase(device, queue, &mut rec, t, i, 0);
        self.encode_classify(device, queue, &mut rec, t, None);
    }

    /// Record one phase of a two-phase frame: Tier 1 draws then Tier 2.
    ///
    /// Phase 0 clears the targets and counters; phase 1 loads them and adds to
    /// them (the late delta of the cull). `i` carries that phase's indirect
    /// arguments and software `{first, count}` range. Call
    /// [`Self::encode_classify`] once after the last phase.
    pub fn encode_phase(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rec: &mut CommandRecorder<'_>,
        t: &mut VgTargets,
        i: &VgRasterInputs<'_>,
        phase: u32,
    ) {
        // A chain-clipped run draws nothing it cannot clip.
        let clip_groups = match (&self.clip_bgl, &i.clip) {
            (None, _) => None,
            (Some(_), None) => return,
            (Some((render, compute)), Some(clip)) => {
                let group = |layout: &wgpu::BindGroupLayout| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("VG Raster Clip G3"),
                        layout,
                        entries: &[
                            bind(0, clip.remaps),
                            bind(1, clip.chains),
                            bind(2, clip.stages),
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(clip.mask),
                            },
                            bind(4, clip.view_remaps),
                        ],
                    })
                };
                Some((group(render), group(compute)))
            }
        };
        let slot = (phase & 1) as usize;
        let params = VgRasterParams {
            width: t.width,
            height: t.height,
            tiles_x: t.tiles_x,
            tiles_y: t.tiles_y,
            flags: if self.config.cull_back {
                VgRasterParams::FLAG_CULL_BACK
            } else {
                0
            } | if self.config.count_tiles {
                VgRasterParams::FLAG_COUNT_TILES
            } else {
                0
            },
            tile_bin_cap: self.tile_bin_cap(),
            view_index: i.view_index,
            sw_meta_word: i.sw_meta_offset_words,
            switch_pixels: self.config.impostor_switch.pixels,
            dissolve_band: self.config.impostor_switch.dissolve_band,
            frame: i.frame,
            _pad: 0,
        };
        queue.write_buffer(&t.params[slot], 0, bytemuck::bytes_of(&params));
        if let Some(mi) = &i.masked {
            let masked_params = VgRasterParams {
                sw_meta_word: mi.sw_meta_offset_words,
                ..params
            };
            queue.write_buffer(
                &t.params_masked[slot],
                0,
                bytemuck::bytes_of(&masked_params),
            );
        }

        if phase == 0 {
            for b in [&t.sw_keys, &t.tile_counters, &t.stats, &t.dense_args] {
                rec.clear_buffer(b, 0, None);
            }
        }
        // The fallback's per-tile lists are rebuilt by every phase.
        rec.clear_buffer(&t.tile_bin_counts, 0, None);

        let composed = i
            .composed
            .unwrap_or((&self.composed_stand_in.0, &self.composed_stand_in.1));
        let contexts = i.contexts.unwrap_or(&self.context_stand_in);
        let g0 = |layout: &wgpu::BindGroupLayout, params_buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("VG Raster G0"),
                layout,
                entries: &[
                    bind(0, i.camera),
                    bind(1, i.pages),
                    bind(2, i.asset_quant),
                    bind(3, i.visible),
                    bind(4, i.vg_instances),
                    bind(5, i.objects),
                    bind(6, params_buf),
                    bind(7, composed.0),
                    bind(8, composed.1),
                    bind(9, contexts),
                ],
            })
        };

        // Tier 1.
        {
            let g0v = g0(&self.bgl0_vertex, &t.params[slot]);
            let masked_hw = i.masked.as_ref().map(|mi| {
                let m = self.masked_pipelines()?;
                let alpha = self.hw_alpha.get(
                    device,
                    &wgpu::BindGroupDescriptor {
                        label: Some("VG HW Masked alpha"),
                        layout: &m.hw_bgl1,
                        entries: &helio_mats::vg_alpha::bind_entries(
                            self.binding,
                            0,
                            mi.materials,
                            mi.material_textures,
                        ),
                    },
                );
                Some((m, alpha, mi.hw_indirect_offset, mi.hw_ranges_offset))
            }).flatten();
            let (color_load, depth_load) = if phase == 0 {
                (
                    wgpu::LoadOp::Clear(wgpu::Color {
                        r: abi::VIS_EMPTY as f64,
                        g: 0.0,
                        b: 0.0,
                        a: 0.0,
                    }),
                    wgpu::LoadOp::Clear(helio_core::depth::CLEAR),
                )
            } else {
                (wgpu::LoadOp::Load, wgpu::LoadOp::Load)
            };
            let mut pass = rec.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("VG HW Raster"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.vis_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: color_load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: depth_load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.hw);
            pass.set_bind_group(0, &g0v, &[]);
            if let Some((render, _)) = &clip_groups {
                pass.set_bind_group(CLIP_GROUP, render, &[]);
            }
            // Each draw's base: its bin's range word (`VgRasterInputs::hw_ranges`).
            for b in 0..abi::HW_BIN_CAPS.len() as u64 {
                pass.set_vertex_buffer(0, i.hw_ranges.slice(i.hw_ranges_offset + b * 8..));
                pass.draw_indirect(i.hw_indirect, i.hw_indirect_offset + b * 16);
            }
            if let Some((m, alpha, offset, ranges)) = &masked_hw {
                pass.set_pipeline(&m.hw);
                pass.set_bind_group(0, &g0v, &[]);
                pass.set_bind_group(1, alpha, &[]);
                pass.set_vertex_buffer(0, i.hw_ranges.slice(*ranges..));
                pass.draw_indirect(i.hw_indirect, *offset);
            }
        }

        // Tier 2.
        let g0c = g0(&self.bgl0_compute, &t.params[slot]);
        let depth_view = &t.depth_view;
        let mut cpass = rec.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("VG SW Raster"),
            timestamp_writes: None,
        });
        if let Some((_, compute)) = &clip_groups {
            cpass.set_bind_group(CLIP_GROUP, compute, &[]);
        }
        if let Some(sw) = &self.sw64 {
            let g1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("VG SW Raster G1"),
                layout: &sw.bgl1,
                entries: &[
                    bind(0, &t.sw_keys),
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                    bind(2, &t.tile_counters),
                    bind(3, &t.stats),
                    bind(4, i.sw_meta),
                ],
            });
            cpass.set_pipeline(&sw.pipeline);
            cpass.set_bind_group(0, &g0c, &[]);
            cpass.set_bind_group(1, &g1, &[]);
            cpass.dispatch_workgroups_indirect(i.sw_dispatch, i.sw_dispatch_offset);
            if let Some(mi) = &i.masked {
                if let Some((pipeline, alpha_bgl)) = self.masked_pipelines().and_then(|m| m.sw.as_ref()) {
                    let g0m = g0(&self.bgl0_compute, &t.params_masked[slot]);
                    let g1m = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("VG SW Masked G1"),
                        layout: &sw.bgl1,
                        entries: &[
                            bind(0, &t.sw_keys),
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(depth_view),
                            },
                            bind(2, &t.tile_counters),
                            bind(3, &t.stats),
                            bind(4, i.sw_meta),
                        ],
                    });
                    let alpha = self.sw_alpha.get(
                        device,
                        &wgpu::BindGroupDescriptor {
                            label: Some("VG SW Masked alpha"),
                            layout: alpha_bgl,
                            entries: &helio_mats::vg_alpha::bind_entries(
                                self.binding,
                                0,
                                mi.materials,
                                mi.material_textures,
                            ),
                        },
                    );
                    cpass.set_pipeline(pipeline);
                    cpass.set_bind_group(0, &g0m, &[]);
                    cpass.set_bind_group(1, &g1m, &[]);
                    cpass.set_bind_group(2, &alpha, &[]);
                    cpass.dispatch_workgroups_indirect(i.sw_dispatch, mi.sw_dispatch_offset);
                }
            }
        }
        if let Some(tf) = &self.tile {
            let g1b = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("VG SW Bin G1"),
                layout: &tf.bin_bgl1,
                entries: &[
                    bind(0, &t.tile_bin_counts),
                    bind(1, &t.tile_bin_entries),
                    bind(2, &t.stats),
                    bind(3, i.sw_meta),
                ],
            });
            cpass.set_pipeline(&tf.bin);
            cpass.set_bind_group(0, &g0c, &[]);
            cpass.set_bind_group(1, &g1b, &[]);
            cpass.dispatch_workgroups_indirect(i.sw_dispatch, i.sw_dispatch_offset);

            let g1r = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("VG Tile Raster G1"),
                layout: &tf.raster_bgl1,
                entries: &[
                    bind(0, &t.tile_bin_counts),
                    bind(1, &t.tile_bin_entries),
                    bind(2, &t.sw_keys),
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                    bind(4, &t.tile_counters),
                ],
            });
            cpass.set_pipeline(&tf.raster);
            cpass.set_bind_group(0, &g0c, &[]);
            cpass.set_bind_group(1, &g1r, &[]);
            cpass.dispatch_workgroups(t.tiles_x, t.tiles_y, 1);
        }
    }

    /// Record tile classification over the counters of every phase recorded so
    /// far, and flip the double-buffered dense mask. Afterwards
    /// [`VgTargets::dense_mask_last_frame`] is the mask just classified.
    ///
    /// `estimate` is the cull's per-tile triangle estimate (hardware-class
    /// clusters included); `None` classifies from the software counters alone.
    pub fn encode_classify(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rec: &mut CommandRecorder<'_>,
        t: &mut VgTargets,
        estimate: Option<VgTileEstimate<'_>>,
    ) {
        // The cull's tile grid is the raster's when both were sized for the same
        // screen; a mismatch (one resize behind) falls back to the counters.
        let estimate = estimate.filter(|e| e.tiles == [t.tiles_x, t.tiles_y]);
        let params = ClassifyParams {
            tile_count: t.tiles_x * t.tiles_y,
            tri_thresh: self.config.dense_tri_threshold,
            hit_thresh: self.config.dense_hit_threshold,
            hysteresis: self.config.dense_hysteresis,
            max_dense: self.config.dense_max_tiles,
            latch: self.config.dense_latch_frames,
            est_base: estimate.map_or(ClassifyParams::NO_ESTIMATE, |e| e.base_words),
            sensitivity: self.config.dense_sensitivity.max(1.0e-3),
        };
        queue.write_buffer(&t.classify_params, 0, bytemuck::bytes_of(&params));
        // Bound even without an estimate (the layout needs a buffer there).
        let est_buffer = estimate.map_or(&t.no_estimate, |e| e.buffer);
        let write = t.parity;
        let read = t.parity ^ 1;
        let gc = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("VG Classify G0"),
            layout: &self.classify_bgl,
            entries: &[
                bind(0, &t.classify_params),
                bind(1, &t.tile_counters),
                bind(2, &t.dense_masks[read]),
                bind(3, &t.dense_masks[write]),
                bind(4, &t.dense_list),
                bind(5, &t.dense_args),
                bind(6, est_buffer),
                bind(7, &t.dense_age),
            ],
        });
        let mut cpass = rec.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("VG Tile Classify"),
            timestamp_writes: None,
        });
        cpass.set_bind_group(0, &gc, &[]);
        for pipeline in [&self.classify_kept, &self.classify_new] {
            cpass.set_pipeline(pipeline);
            cpass.dispatch_workgroups((t.tiles_x * t.tiles_y).div_ceil(64), 1, 1);
        }
        cpass.set_pipeline(&self.classify_args);
        cpass.dispatch_workgroups(1, 1, 1);
        drop(cpass);
        t.parity ^= 1;
    }
}

fn bind(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}
