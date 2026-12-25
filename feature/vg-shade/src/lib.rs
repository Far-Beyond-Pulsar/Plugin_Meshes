//! Virtual geometry deferred shading (plan §5.0, §5.5).
//!
//! Turns the visibility results of the raster tiers into the classic G-buffer:
//!
//! 1. `vis_resolve` (compute): merges the hardware R32Uint vis target + depth
//!    with the software raster's 64-bit keys (nearest wins, reversed-Z),
//!    depth-tests the winner against the classic scene depth, and writes the
//!    winning vis id (`R32Uint`), the resolved depth (`R32Float`) and each
//!    pixel's material program: the row's material class and graph, looked up
//!    in the frame's program table ([`VgShade::set_programs`]). It decodes no
//!    vertex: only step 2 places the triangle.
//! 2. `vg_shade` (compute): a kernel of the materials' compute evaluation
//!    ([`helio_mats::compute`], [`shader_source::kernel`]) over the screen's
//!    pixels, binned there by program, one dispatch a program. The pixels are
//!    listed tile by tile ([`cpu_ref::point_of`]), so a workgroup shades
//!    neighbours, which share clusters, rows, pages and texels. It solves the
//!    **exact perspective-correct barycentrics** from the decoded triangle and
//!    the pixel, interpolates the attribute stream with analytic UV
//!    derivatives and evaluates the material through **the classic G-buffer's own
//!    evaluator** (its WGSL is spliced out of
//!    `helio-pass-gbuffer/shaders/gbuffer.wgsl` at build time; the material's
//!    template and graph are composed after it as into the G-buffer's), writing
//!    all eight G-buffer targets by storage texture, velocity included. A
//!    pixel whose program is not compiled yet takes the table-driven one for
//!    those frames. A compute shader has no `front_facing`, so
//!    it derives the facing the rasterizer would report from the triangle's
//!    clip positions and turns a two-sided material's back-face normal as the
//!    classic fragment does (`tests/back_face.rs`).
//! 3. Final depth (render pass): a fullscreen triangle writes `Depth32Float`
//!    with `frag_depth`, depth-tested `>=` against the classic depth.
//!
//! The pass is driven through [`VgShade::encode`] with explicit resources
//! rather than the graph registry: graph wiring is `helio-presets`'
//! job (T10). See [`VgShadeInputs`] for the contract with the cull/raster
//! crates and `helio_vg_format::DECODE_WGSL` for the vertex decode.

pub mod cpu_ref;
mod debug;
pub mod graph;
pub use debug::{debug_source, VgShadeDebug, DEBUG_WGSL};
pub use graph::{VgShadePass, VgShadePorts, VgShadeSources};
pub use helio_vg_format::debug_view as debug_views;

use bytemuck::{Pod, Zeroable};
use helio_mats::compute::{MaterialDispatch, MaterialKernel, MaterialKernels, MaterialPoints};
use helio_mats::MaterialPrograms;
use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Words per `static_objects` row (240 bytes).
pub const OBJECT_ROW_WORDS: u32 = 60;
/// Marks "no VG pixel" in the vis payload and the per-pixel programs
/// (`MATERIAL_POINT_NONE` of the materials' binning).
pub const INVALID: u32 = u32::MAX;
/// Workgroups of the shade's dispatches wrap at this many along x
/// (`MATERIAL_ROW_GROUPS`).
const ROW_GROUPS: u32 = 32768;
/// The fewest rows of the program table (`vg_resolve.wgsl`'s `program_table`).
const MIN_PROGRAM_ROWS: usize = 16;

pub const RESOLVE_WGSL: &str = include_str!("../shaders/vg_resolve.wgsl");
pub const SHADE_WGSL: &str = include_str!("../shaders/vg_shade.wgsl");
/// The shade's points as the materials' binning reads them.
pub const POINTS_WGSL: &str = include_str!("../shaders/vg_shade_points.wgsl");
pub const DEPTH_WGSL: &str = include_str!("../shaders/vg_depth.wgsl");
pub const COMMON_WGSL: &str = include_str!("../shaders/vg_common.wgsl");
/// A skinned instance's triangles as posed (`vgs_pose`).
pub const POSED_WGSL: &str = include_str!("../shaders/vg_posed.wgsl");
/// The crown shading of far composed plants, part of the shade module.
const CROWN_WGSL: &str = include_str!("../shaders/vg_crown.wgsl");

/// This crate's shader files as its modules are made from them: the texts built
/// in (the constants above), or, while shaders start from disk
/// (`HELIO_SHADER_FROM_DISK`), the files'. Read together, once a process: the
/// modules agree on the payload, the order of the points and the shared
/// helpers, so files edited meanwhile are never mixed with older ones.
pub(crate) struct ShaderTexts {
    pub resolve: Cow<'static, str>,
    pub shade: Cow<'static, str>,
    pub points: Cow<'static, str>,
    pub depth: Cow<'static, str>,
    pub common: Cow<'static, str>,
    pub posed: Cow<'static, str>,
    pub debug: Cow<'static, str>,
}

pub(crate) fn shader_texts() -> &'static ShaderTexts {
    static TEXTS: OnceLock<ShaderTexts> = OnceLock::new();
    TEXTS.get_or_init(|| ShaderTexts {
        resolve: shader_text("shaders/vg_resolve.wgsl", RESOLVE_WGSL),
        shade: shader_text("shaders/vg_shade.wgsl", SHADE_WGSL),
        points: shader_text("shaders/vg_shade_points.wgsl", POINTS_WGSL),
        depth: shader_text("shaders/vg_depth.wgsl", DEPTH_WGSL),
        common: shader_text("shaders/vg_common.wgsl", COMMON_WGSL),
        posed: shader_text("shaders/vg_posed.wgsl", POSED_WGSL),
        debug: shader_text("shaders/vg_debug.wgsl", DEBUG_WGSL),
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn shader_text(rel: &str, embedded: &'static str) -> Cow<'static, str> {
    helio_core::shader::hot::source_text(env!("CARGO_MANIFEST_DIR"), rel, embedded)
}

/// No files to read.
#[cfg(target_arch = "wasm32")]
fn shader_text(_rel: &str, embedded: &'static str) -> Cow<'static, str> {
    Cow::Borrowed(embedded)
}

/// [`COMMON_WGSL`] with what it needs composed before it: the row accessor
/// `vgs_row` / `vgs_row_read4` / `vgs_row_read` (`static_objects` or `vg_published_words`,
/// `helio_vg_format::object_words_wgsl`) and the composed parts' rules
/// (`helio_vg_format::composed`).
pub fn common_wgsl() -> String {
    format!(
        "{}\n{}\n{}",
        helio_vg_format::object_words_wgsl(
            "vgs_row",
            OBJECT_ROW_WORDS,
            "static_objects",
            "vg_published_words"
        ),
        helio_vg_format::composed::wgsl(),
        shader_texts().common
    )
}
/// Skinned instances' poses, bound at group 0 `binding`, and their triangles
/// ([`POSED_WGSL`]): after [`common_wgsl`] and the decode.
pub fn posed_wgsl(binding: u32) -> String {
    format!(
        "{}\n{}\n{}",
        helio_vg_format::skin::poses_binding_wgsl(0, binding),
        helio_vg_format::skin::WGSL,
        shader_texts().posed
    )
}
/// The shared vertex decode (positions, indices, attributes): `helio_vg_format::DECODE_WGSL`
/// followed by `DECODE_ATTR_WGSL`. The shade shaders declare `vg_page_pool` and
/// `vg_asset_quant` themselves.
pub fn shared_decode() -> String {
    format!(
        "{}
{}
{}",
        helio_vg_format::DECODE_WGSL,
        helio_vg_format::DECODE_ATTR_WGSL,
        helio_vg_format::CELLS_WGSL
    )
}

/// The meshes' G-buffer program, whose `Globals` and motion vectors
/// (`compute_velocity`) the shade pass shares (the camera is the prelude's).
const GBUFFER_WGSL: &str = helio_pass_gbuffer::GBUFFER_PROGRAM;

/// One visible cluster, produced by the cull pass: `{instance, cluster_slot}`.
/// A vis id's cluster index (`helio_vg_format::vis_cluster`) indexes the array
/// of these (the cull's unified `bin * bin_capacity + k` index).
pub type VgVisibleCluster = helio_vg_format::GpuVisibleCluster;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct VgShadeParams {
    width: u32,
    height: u32,
    flags: u32,
    _p: u32,
    pixel_count: u32,
    _pad: [u32; 3],
}

const FLAG_SW: u32 = 1;
const FLAG_CONTENT_REMAPS: u32 = 32;

/// The per-frame `Globals` uniform the classic G-buffer shader (and so every
/// material template) reads. Same layout as `helio_pass_gbuffer::GBufferGlobals`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct VgShadeGlobals {
    pub frame: u32,
    pub delta_time: f32,
    pub light_count: u32,
    pub ambient_intensity: f32,
    pub ambient_color: [f32; 4],
    pub debug_mode: u32,
    pub screen_width: f32,
    pub screen_height: f32,
    pub time: f32,
    pub render_scale: f32,
    pub _pad: [u32; 3],
}

// ── Shader sources ──────────────────────────────────────────────────────────

/// Shader assembly. `decode` is the vertex-decode include (the stub, or T6's
/// `vg_decode.wgsl` once it exists).
pub mod shader_source {
    use super::*;

    fn between<'a>(text: &'a str, from: &str, to: &str) -> &'a str {
        let start = text
            .find(from)
            .unwrap_or_else(|| panic!("gbuffer.wgsl no longer contains `{from}`"));
        let end = start
            + text[start..]
                .find(to)
                .unwrap_or_else(|| panic!("gbuffer.wgsl no longer contains `{to}` after `{from}`"));
        &text[start..end]
    }

    /// `vis_resolve` module.
    pub fn resolve(decode: &str) -> String {
        format!(
            "{}\n{}\n{decode}\n{}",
            helio_vg_format::WGSL,
            common_wgsl(),
            shader_texts().resolve
        )
    }

    /// Final depth module (`vs_main`, `fs_main`).
    pub fn depth() -> String {
        format!("{}\n{}", helio_vg_format::WGSL, shader_texts().depth)
    }

    /// The shade module as a material kernel's program: the G-buffer
    /// program's view declarations, `vg_shade.wgsl` and the G-buffer's
    /// `compute_velocity`, over the materials' snippets (the row,
    /// `material_surface`, specular anti-aliasing) and the compute
    /// evaluation's dispatch. A material template's surface function and graph
    /// are composed after it (`RadiantTemplate::compose`), as into the
    /// G-buffer's; `textureSample` is still the materials' implicit call,
    /// lowered by [`helio_mats::compute::kernel_source`]
    /// (`helio_mats::shader::explicit_gradients`).
    pub fn shade_program(decode: &str) -> String {
        let gbuffer = GBUFFER_WGSL.replace("\r\n", "\n");
        // Globals (the camera is the prelude's).
        let declarations = between(
            &gbuffer,
            "struct Globals {",
            "// Whether the graph requested baked lighting",
        );
        let velocity = between(&gbuffer, "fn compute_velocity", "@fragment");
        // The last of the file.
        let tint = &gbuffer[gbuffer
            .find("fn mesh_tinted")
            .expect("gbuffer.wgsl has `mesh_tinted`")..];
        format!(
            "enable wgpu_binding_array;
//!use helio_prelude
{}
//!use material_row
//!use material_surface
//!use texture_demand
//!use scene_texture_table
//!use material_gradients
//!use frame_surface
//!use frame_motion
//!use material_bin_layout
//!use material_dispatch
//!use mesh_impostor_mean
//!use mesh_crown_sky
{}
{}
{decode}
{}
{declarations}
{}
{velocity}
{tint}
{CROWN_WGSL}",
            helio_mats::SPECULAR_AA_MARKER,
            helio_vg_format::WGSL,
            common_wgsl(),
            posed_wgsl(24),
            shader_texts().shade
        )
    }

    /// The shade as a kernel of the materials' compute evaluation, for the
    /// vertex decode `decode`. A kernel's program is `'static`: each distinct
    /// decode's program is made once a process and kept (there is one, the
    /// shared decode, outside tests).
    pub fn kernel(decode: &str) -> MaterialKernel {
        static PROGRAMS: Mutex<Vec<(String, &'static str)>> = Mutex::new(Vec::new());
        let mut programs = PROGRAMS.lock().unwrap_or_else(|e| e.into_inner());
        let program = match programs.iter().find(|(d, _)| d == decode) {
            Some((_, program)) => *program,
            None => {
                let program: &'static str = Box::leak(shade_program(decode).into_boxed_str());
                programs.push((decode.to_string(), program));
                program
            }
        };
        MaterialKernel {
            label: "VgShade vg_shade",
            program,
            entry: "vg_shade",
            snippets: &[
                helio_frame_api::gbuffer::MOTION_SNIPPET,
                helio_mesh_api::IMPOSTOR_MEAN_SNIPPET,
                helio_mesh_api::CROWN_SKY_SNIPPET,
            ],
            points: &shader_texts().points,
            point_snippets: &[],
            variants: &[&[]],
        }
    }

    /// The final shade module for one material template and graph (empty:
    /// none): what a program compiles.
    pub fn shade(
        template: &helio_mats::RadiantTemplate,
        graph: &str,
        binding: helio_mats::MaterialBindingConfig,
        decode: &str,
    ) -> String {
        helio_mats::compute::kernel_source(&kernel(decode), template, graph, binding)
    }

    /// The binning module of the shade's points.
    pub fn binning(decode: &str) -> String {
        helio_mats::compute::binning_source(&kernel(decode))
    }
}

/// The table [`VgShade::set_programs`] uploads: `(class, graph hash low,
/// high, program)` rows, open-addressed at [`program_slot`] with linear
/// probing, a power-of-two count of rows at most half full and at least
/// `min_rows` (a power of two); an empty row's
/// program is [`INVALID`]. `vg_resolve.wgsl`'s `vgs_program_of` reads it.
pub fn program_table_rows(programs: &MaterialPrograms, min_rows: usize) -> Vec<[u32; 4]> {
    let keyed = programs.programs().len();
    let rows = (keyed * 2)
        .next_power_of_two()
        .max(min_rows)
        .max(MIN_PROGRAM_ROWS);
    let mut table = vec![[0, 0, 0, INVALID]; rows];
    for (index, program) in programs.programs().iter().enumerate() {
        let class = program.template & 0xffff;
        let (lo, hi) = (program.graph_hash as u32, (program.graph_hash >> 32) as u32);
        // The default class without a graph is program 0 without a lookup.
        if class == 0 && program.graph_hash == 0 {
            continue;
        }
        let mut slot = program_slot(class, lo, hi) as usize & (rows - 1);
        while table[slot][3] != INVALID {
            if table[slot][..3] == [class, lo, hi] {
                break;
            }
            slot = (slot + 1) & (rows - 1);
        }
        if table[slot][3] == INVALID {
            table[slot] = [class, lo, hi, index as u32];
        }
    }
    table
}

/// The program table's hash of a key (`vgs_program_hash`, its twin).
pub fn program_slot(class: u32, lo: u32, hi: u32) -> u32 {
    let mut h = lo ^ hi.wrapping_mul(0x9E37_79B1) ^ class.wrapping_mul(0x85EB_CA77);
    h ^= h >> 16;
    h = h.wrapping_mul(0x045D_9F3B);
    h ^= h >> 13;
    h
}

/// The shade's material kernels: the layouts its bind groups are made for,
/// and, once a worker has built them (the table-driven program compiles
/// there: it is long, every material class's surface), the programs. Clones
/// share them: every run of a renderer shades with one set, so a program
/// compiles once ([`VgShadeSources::kernels`]).
#[derive(Clone)]
pub struct VgShadeKernels(Arc<KernelSlot>);

struct KernelSlot {
    device: wgpu::Device,
    queue: wgpu::Queue,
    templates: Option<helio_mats::SharedTemplateRegistry>,
    kernel: MaterialKernel,
    /// The kernel's group 0.
    shade_layout: wgpu::BindGroupLayout,
    /// The binning's group 0 (`vg_shade_points.wgsl`).
    points_layout: wgpu::BindGroupLayout,
    started: AtomicBool,
    /// 1 while the worker builds them ([`VgShade::pipelines_probe`]).
    pending: Arc<AtomicU32>,
    built: Arc<Mutex<Option<Arc<MaterialKernels>>>>,
}

impl VgShadeKernels {
    /// Kernels of the shared decode over `templates` (the built-in classes
    /// without), not built until [`Self::start`].
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        templates: Option<helio_mats::SharedTemplateRegistry>,
    ) -> Self {
        Self::with_decode(device, queue, templates, &shared_decode())
    }

    fn with_decode(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        templates: Option<helio_mats::SharedTemplateRegistry>,
        decode: &str,
    ) -> Self {
        use helio_frame_api::gbuffer as G;
        let mut s0 = vec![storage_entry(0, true), uniform_entry(1)];
        s0.extend((2..=8).map(|b| storage_entry(b, true)));
        s0.push(uniform_entry(9));
        s0.push(texture_entry(10, CS, UINT));
        s0.push(texture_entry(11, CS, UNFILTERABLE));
        s0.push(storage_entry(13, true));
        s0.push(uniform_entry(14));
        // 15, 16: composed rows and part table.
        s0.push(storage_entry(15, true));
        s0.push(storage_entry(16, true));
        // The frame's G-buffer targets, written as storage.
        for (binding, format) in [
            (17, G::ALBEDO_FORMAT),
            (18, G::NORMAL_FORMAT),
            (19, G::ORM_FORMAT),
            (20, G::EMISSIVE_FORMAT),
            (21, G::SSS_FORMAT),
            (22, G::EXTRA_FORMAT),
            (23, G::VELOCITY_FORMAT),
        ] {
            s0.push(storage_texture_entry(binding, format));
        }
        // The poses of skinned instances.
        s0.push(storage_entry(24, true));
        let shade_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("VgShade shade 0"),
            entries: &s0,
        });
        let points_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("VgShade points"),
            entries: &[uniform_entry(0), storage_entry(1, true)],
        });
        Self(Arc::new(KernelSlot {
            device: device.clone(),
            queue: queue.clone(),
            templates,
            kernel: shader_source::kernel(decode),
            shade_layout,
            points_layout,
            started: AtomicBool::new(false),
            pending: Arc::new(AtomicU32::new(0)),
            built: Arc::new(Mutex::new(None)),
        }))
    }

    /// Starts building the kernels on a registered task
    /// ([`helio_tasks::submit`]), once; later calls do nothing.
    pub fn start(&self) {
        if self.0.started.swap(true, Ordering::AcqRel) {
            return;
        }
        let slot = &self.0;
        let (device, queue, templates, kernel) = (
            slot.device.clone(),
            slot.queue.clone(),
            slot.templates.clone(),
            slot.kernel,
        );
        let (shade_layout, points_layout) = (slot.shade_layout.clone(), slot.points_layout.clone());
        let (pending, built) = (Arc::clone(&slot.pending), Arc::clone(&slot.built));
        pending.fetch_add(1, Ordering::AcqRel);
        helio_tasks::submit(
            helio_tasks::JobSpec::new("Compile VG shade pipelines").owner("meshes"),
            move |_| {
                let kernels = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    MaterialKernels::new(
                        &device,
                        &queue,
                        templates,
                        kernel,
                        &shade_layout,
                        &points_layout,
                    )
                }));
                // A rejected program leaves the pixels unshaded (the panic was
                // reported) rather than a frame waiting forever.
                *built.lock().unwrap_or_else(|e| e.into_inner()) = kernels.ok().map(Arc::new);
                pending.fetch_sub(1, Ordering::AcqRel);
            },
        );
    }

    /// The kernels, once built.
    pub fn ready(&self) -> Option<Arc<MaterialKernels>> {
        self.0
            .built
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Whether no build is running (started and landed, or not started).
    pub fn probe(&self) -> impl Fn() -> bool + Send + Sync + 'static {
        let pending = Arc::clone(&self.0.pending);
        move || pending.load(Ordering::Acquire) == 0
    }

    /// Starts the build if it is not and waits for it: for a run nothing
    /// else draws meanwhile, tests and tools.
    pub fn wait(&self) {
        self.start();
        while self.0.pending.load(Ordering::Acquire) != 0 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Blocks until every program asked for so far has compiled: tests and
    /// tools, never a frame.
    pub fn wait_programs(&self) {
        if let Some(kernels) = self.ready() {
            kernels.wait();
        }
    }
}

// ── Pass ────────────────────────────────────────────────────────────────────

/// Frame inputs of the shade pass.
///
/// Contracts with the neighbouring passes (all reversed-Z, full resolution):
///
/// - `hw_vis`: `R32Uint`, `vis_pack(visible_cluster, tri)` per pixel,
///   [`INVALID`] where the HW raster drew nothing. `hw_depth`: the depth it
///   was tested against (`Depth32Float`). May be the same texture as
///   `scene_depth` (a shared depth buffer): equal depth keeps VG.
/// - `sw_keys`: one 64-bit key per pixel,
///   `raster_key(depth, id)` = `depth_bits << 32 | id`, i.e. little-endian
///   words `[id, depth_bits]`; a zero depth word is "empty".
/// - `visible`: [`VgVisibleCluster`] rows (the cull's `visible_clusters`); `asset_quant`: `vg_asset_quant`;
///   `instances`: `GpuVgInstance` rows; `pages`: the page pool as `u32`s.
/// - `static_objects`: the scene join's 240-byte rows. A cluster's material
///   section index (`GpuCluster::material_slot`) selects row
///   `GpuVgInstance::object_row + section`: the join emits an instance's
///   sections as consecutive rows sharing one transform.
pub struct VgShadeInputs<'a> {
    pub camera: &'a wgpu::Buffer,
    pub static_objects: &'a wgpu::Buffer,
    pub coordinate_spaces: &'a wgpu::Buffer,
    /// `vg_published_objects` and `vg_composed_parts` (`helio_vg_format::composed`): what
    /// the instances an owner published read (`INST_PUBLISHED`, `INST_COMPOSED`); `None` binds
    /// stand-ins (never read).
    pub published: Option<(&'a wgpu::Buffer, &'a wgpu::Buffer)>,
    /// The pose table of skinned instances (`helio_vg_format::skin`); `None` binds a zero row,
    /// and they are shaded at rest.
    pub poses: Option<&'a wgpu::Buffer>,
    pub coordinate_spaces_prev: &'a wgpu::Buffer,
    pub materials: &'a wgpu::Buffer,
    pub material_textures: helio_mats::MaterialTextureBindings<'a>,
    pub visible: &'a wgpu::Buffer,
    /// `vg_asset_quant` (`array<vec4<f32>>`) by asset slot.
    pub asset_quant: &'a wgpu::Buffer,
    pub instances: &'a wgpu::Buffer,
    pub pages: &'a wgpu::Buffer,
    pub hw_vis: &'a wgpu::TextureView,
    pub hw_depth: &'a wgpu::TextureView,
    pub scene_depth: &'a wgpu::TextureView,
    pub sw_keys: Option<&'a wgpu::Buffer>,
    /// Per instance row, the remap its pixels carry (a run drawn through
    /// another space, [`VgShade::with_remaps`]); `None` tags them plain.
    pub remaps: Option<&'a wgpu::Buffer>,
    /// The frame's drawn-to-content transform table for `remaps`.
    pub view_remaps: Option<&'a wgpu::Buffer>,
    /// A virtual-geometry debug view to overlay on the G-buffer albedo after
    /// shading (see [`debug_views`]); `None` records nothing extra.
    pub debug: Option<VgShadeDebug<'a>>,
}

/// The G-buffer targets written, plus the depth buffer. All eight colour
/// targets need `STORAGE_BINDING` (see the crate report for what the classic
/// pass declares today).
pub struct VgShadeTargets<'a> {
    pub albedo: &'a wgpu::TextureView,      // Rgba8Unorm
    pub normal: &'a wgpu::TextureView,      // Rgba16Float
    pub orm: &'a wgpu::TextureView,         // Rgba8Unorm
    pub emissive: &'a wgpu::TextureView,    // Rgba16Float
    pub surface_tag: &'a wgpu::TextureView, // Rg16Float, RENDER_ATTACHMENT only (written by the depth pass)
    pub sss: &'a wgpu::TextureView,         // Rgba16Float
    pub extra: &'a wgpu::TextureView,       // Rgba16Float
    pub velocity: &'a wgpu::TextureView,    // Rgba16Float
    /// Depth32Float attachment the final depth pass writes (the classic depth).
    pub depth: &'a wgpu::TextureView,
}

struct Size {
    width: u32,
    height: u32,
}

/// The pass. Create once per device; call [`Self::resize`] when the target
/// size changes (the first `encode` does it too).
pub struct VgShade {
    queue: wgpu::Queue,

    resolve_bgl0: wgpu::BindGroupLayout,
    resolve_bgl1: wgpu::BindGroupLayout,
    resolve_pipeline: helio_core::shader::DeferredCompute,
    /// The material kernels, shared with the renderer's other runs.
    kernels: VgShadeKernels,
    /// The evaluation over this pass's pixels, once the kernels are built.
    dispatch: Option<MaterialDispatch>,
    /// The frame's programs ([`Self::set_programs`]) and their table.
    programs: MaterialPrograms,
    program_table: wgpu::Buffer,
    programs_uploaded: bool,
    /// The shade's dispatch over every pixel (64 a workgroup).
    point_args: wgpu::Buffer,
    /// This frame's pixels are all an owner's that draws classic until the
    /// kernels are built ([`Self::set_classic_while_compiling`]); otherwise the
    /// first shade waits for them, as nothing else would draw those pixels.
    classic_while_compiling: bool,
    depth_bgl: wgpu::BindGroupLayout,
    depth_pipeline: helio_core::shader::DeferredRender,
    /// The final depth of a run drawn through another space ([`Self::with_remaps`]):
    /// its pixels tagged with their instance's remap.
    depth_remapped: Option<(wgpu::BindGroupLayout, helio_core::shader::DeferredRender)>,
    /// Created on the first frame a debug view is selected.
    debug: Option<debug::DebugPipeline>,

    params: wgpu::Buffer,
    globals: wgpu::Buffer,
    dummy_keys: wgpu::Buffer,
    dummy_view_remaps: wgpu::Buffer,
    /// Bound as the composed rows and part table while none are published; the first, all
    /// zero, also as the poses while there are none.
    dummy_composed: (wgpu::Buffer, wgpu::Buffer),

    size: Option<Size>,
    pixel_program: Option<wgpu::Buffer>,
    payload_view: Option<wgpu::TextureView>,
    depth_view: Option<wgpu::TextureView>,
    payload_tex: Option<wgpu::Texture>,
    depth_tex: Option<wgpu::Texture>,
    /// What produced each pixel (`R32Uint`, `VGS_SRC_*`): written by `vis_resolve`
    /// from the candidate that won, read by the debug views.
    source_view: Option<wgpu::TextureView>,
    source_tex: Option<wgpu::Texture>,
}

fn buf(b: &wgpu::Buffer) -> wgpu::BindingResource<'_> {
    b.as_entire_binding()
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn texture_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    sample_type: wgpu::TextureSampleType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_texture_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

const UINT: wgpu::TextureSampleType = wgpu::TextureSampleType::Uint;
const UNFILTERABLE: wgpu::TextureSampleType = wgpu::TextureSampleType::Float { filterable: false };
const DEPTH: wgpu::TextureSampleType = wgpu::TextureSampleType::Depth;
const CS: wgpu::ShaderStages = wgpu::ShaderStages::COMPUTE;

impl VgShade {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self::with_decode(device, queue, &shared_decode())
    }

    /// The shading of a run drawn through another space
    /// (`helio_vg_format::VgRun::chained`): its final depth tags each pixel
    /// with its instance's remap ([`VgShadeInputs::remaps`]).
    pub fn with_remaps(mut self, device: &wgpu::Device) -> Self {
        let f = wgpu::ShaderStages::FRAGMENT;
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: f,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("VgShade depth (remapped)"),
            entries: &[
                texture_entry(0, f, UNFILTERABLE),
                texture_entry(1, f, wgpu::TextureSampleType::Uint),
                storage(2),
                storage(3),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("VgShade depth (remapped)"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = helio_core::shader::module(
            device,
            "VgShade depth (remapped)",
            shader_source::depth().as_str(),
        );
        let pipeline = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("VgShade depth (remapped)"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_remapped"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: helio_frame_api::gbuffer::SURFACE_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(helio_core::depth::NEARER_EQUAL),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        self.depth_remapped = Some((layout, pipeline));
        self
    }

    /// As [`Self::new`] with an explicit vertex-decode include (default:
    /// [`shared_decode`]).
    pub fn with_decode(device: &wgpu::Device, queue: &wgpu::Queue, decode: &str) -> Self {
        let module = |label: &str, source: String| {
            helio_core::shader::module(device, label, source.as_str())
        };

        // ── resolve ──
        // What `vis_resolve` reads. The shared code it is composed with also declares the camera,
        // the coordinate spaces, the assets' lattices and the part table (0, 3, 5, 14), which only
        // placing a vertex reads.
        let mut e0 = vec![uniform_entry(1), storage_entry(10, false)];
        e0.extend([2, 4, 6, 7, 8, 13, 15].map(|b| storage_entry(b, true)));
        let resolve_bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("VgShade resolve 0"),
            entries: &e0,
        });
        let resolve_bgl1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("VgShade resolve 1"),
            entries: &[
                texture_entry(0, CS, UINT),
                texture_entry(1, CS, DEPTH),
                texture_entry(2, CS, DEPTH),
                storage_texture_entry(3, wgpu::TextureFormat::R32Uint),
                storage_texture_entry(4, wgpu::TextureFormat::R32Float),
                storage_texture_entry(5, wgpu::TextureFormat::R32Uint),
            ],
        });
        let resolve_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("VgShade resolve"),
            bind_group_layouts: &[Some(&resolve_bgl0), Some(&resolve_bgl1)],
            immediate_size: 0,
        });
        let resolve_module = module("VgShade resolve", shader_source::resolve(decode));
        let compute = |label: &str,
                       layout: &wgpu::PipelineLayout,
                       module: &wgpu::ShaderModule,
                       entry: &str| {
            helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };
        let resolve_pipeline = compute(
            "VgShade vis_resolve",
            &resolve_layout,
            &resolve_module,
            "vis_resolve",
        );

        // ── final depth ──
        let depth_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("VgShade depth"),
            entries: &[texture_entry(0, wgpu::ShaderStages::FRAGMENT, UNFILTERABLE)],
        });
        let depth_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("VgShade depth"),
            bind_group_layouts: &[Some(&depth_bgl)],
            immediate_size: 0,
        });
        let depth_module = module("VgShade depth", shader_source::depth());
        let depth_pipeline = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("VgShade depth"),
                layout: Some(&depth_layout),
                vertex: wgpu::VertexState {
                    module: &depth_module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &depth_module,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: helio_frame_api::gbuffer::SURFACE_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(helio_core::depth::NEARER_EQUAL),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );

        // ── small fixed buffers / dummies ──
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let params = buffer(
            "VgShade params",
            std::mem::size_of::<VgShadeParams>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let globals = buffer(
            "VgShade globals",
            std::mem::size_of::<VgShadeGlobals>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let program_table = buffer(
            "VgShade program table",
            (MIN_PROGRAM_ROWS * 16) as u64,
            storage,
        );
        queue.write_buffer(
            &program_table,
            0,
            bytemuck::cast_slice(&program_table_rows(
                &MaterialPrograms::default(),
                MIN_PROGRAM_ROWS,
            )),
        );
        let point_args = buffer(
            "VgShade point dispatch",
            12,
            wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
        );
        let dummy_keys = buffer("VgShade empty keys", 8, storage);
        let dummy_view_remaps = buffer(
            "VgShade no view remaps",
            helio_frame_api::lighting::VIEW_REMAPS_BYTES,
            wgpu::BufferUsages::UNIFORM,
        );
        Self {
            queue: queue.clone(),
            resolve_bgl0,
            resolve_bgl1,
            resolve_pipeline,
            kernels: VgShadeKernels::with_decode(device, queue, None, decode),
            dispatch: None,
            programs: MaterialPrograms::default(),
            program_table,
            programs_uploaded: true,
            point_args,
            classic_while_compiling: false,
            depth_bgl,
            depth_pipeline,
            depth_remapped: None,
            params,
            globals,
            dummy_keys,
            dummy_view_remaps,
            dummy_composed: (
                buffer(
                    "VgShade no composed rows",
                    u64::from(OBJECT_ROW_WORDS) * 4,
                    storage,
                ),
                buffer(
                    "VgShade no composed parts",
                    helio_vg_format::composed::stand_in().len() as u64,
                    storage,
                ),
            ),
            debug: None,
            size: None,
            pixel_program: None,
            payload_view: None,
            depth_view: None,
            source_view: None,
            source_tex: None,
            payload_tex: None,
            depth_tex: None,
        }
    }

    /// Whether the shade's kernels are built: what a run's gate watches
    /// (`helio_vg_format::VgRunGate::watch`), so its owner draws classic
    /// until then.
    pub fn pipelines_probe(&self) -> impl Fn() -> bool + Send + Sync + 'static {
        self.kernels.probe()
    }

    /// The kernels this pass shades with.
    pub fn kernels(&self) -> &VgShadeKernels {
        &self.kernels
    }

    /// Shade with `kernels` (the renderer's, shared by its runs) from the next
    /// frame.
    pub fn set_kernels(&mut self, kernels: VgShadeKernels) {
        self.kernels = kernels;
        self.dispatch = None;
    }

    /// The material programs the frame's virtual geometry may name (the
    /// owners' material keys: [`VgShadePass`] lists them), so they compile
    /// before they are needed and each pixel finds its own. A pixel whose
    /// program is not listed, or not compiled yet, is shaded by the
    /// table-driven program.
    pub fn set_programs(&mut self, programs: &MaterialPrograms) {
        if *programs != self.programs {
            self.programs = programs.clone();
            self.programs_uploaded = false;
        }
    }

    /// Whether every instance of this frame's run is an owner's that draws it
    /// classic while the shade pipelines compile (it watches
    /// [`Self::pipelines_probe`]): the frame then never waits for them.
    pub fn set_classic_while_compiling(&mut self, on: bool) {
        self.classic_while_compiling = on;
    }

    fn published_words<'a>(&'a self, inputs: &VgShadeInputs<'a>) -> &'a wgpu::Buffer {
        inputs.published.map_or(&self.dummy_composed.0, |c| c.0)
    }

    fn composed_parts<'a>(&'a self, inputs: &VgShadeInputs<'a>) -> &'a wgpu::Buffer {
        inputs.published.map_or(&self.dummy_composed.1, |c| c.1)
    }

    fn poses<'a>(&'a self, inputs: &VgShadeInputs<'a>) -> &'a wgpu::Buffer {
        inputs.poses.unwrap_or(&self.dummy_composed.0)
    }

    /// The winning vis id of each pixel of the last encode (`R32Uint`,
    /// [`INVALID`] where virtual geometry has none).
    pub fn payload_view(&self) -> Option<&wgpu::TextureView> {
        self.payload_view.as_ref()
    }
    /// What produced each pixel of the last encode (`R32Uint`, `VGS_SRC_*`; see
    /// `helio_vg_format::debug_view::pixel_source`).
    pub fn source_texture(&self) -> Option<&wgpu::Texture> {
        self.source_tex.as_ref()
    }

    /// The winning vis id of each pixel of the last encode (`R32Uint`,
    /// [`INVALID`] where virtual geometry has none).
    pub fn payload_texture(&self) -> Option<&wgpu::Texture> {
        self.payload_tex.as_ref()
    }
    /// The resolved depth (`R32Float`, reversed-Z, 0 = no VG pixel).
    pub fn resolved_depth_view(&self) -> Option<&wgpu::TextureView> {
        self.depth_view.as_ref()
    }
    pub fn resolved_depth_texture(&self) -> Option<&wgpu::Texture> {
        self.depth_tex.as_ref()
    }
    /// Each pixel's material program of the last encode (an index of
    /// [`Self::set_programs`]' list, [`INVALID`] for none), at the pixel's
    /// [`cpu_ref::point_of`], for tools and tests.
    pub fn pixel_program_buffer(&self) -> Option<&wgpu::Buffer> {
        self.pixel_program.as_ref()
    }
    /// The bins of the last frame's evaluation (1: every pixel took the
    /// table-driven program).
    pub fn bin_count(&self) -> usize {
        self.dispatch
            .as_ref()
            .map_or(0, MaterialDispatch::bin_count)
    }

    /// (Re)create the size-dependent resources.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if self
            .size
            .as_ref()
            .is_some_and(|s| s.width == width && s.height == height)
        {
            return;
        }
        let pixels = u64::from(width.max(1)) * u64::from(height.max(1));
        let buf = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: pixels * 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let tex = |label: &str, format: wgpu::TextureFormat| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: width.max(1),
                    height: height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        self.pixel_program = Some(buf("VgShade pixel program"));
        // The shade's dispatch over every pixel, 64 a workgroup.
        let groups = (pixels.div_ceil(64)) as u32;
        let args = [
            groups.min(ROW_GROUPS),
            groups.div_ceil(ROW_GROUPS).max(1),
            1,
        ];
        self.queue
            .write_buffer(&self.point_args, 0, bytemuck::cast_slice(&args));
        let payload = tex("VgShade payload", wgpu::TextureFormat::R32Uint);
        let depth = tex("VgShade resolved depth", wgpu::TextureFormat::R32Float);
        let source = tex("VgShade pixel source", wgpu::TextureFormat::R32Uint);
        self.payload_view = Some(payload.create_view(&Default::default()));
        self.depth_view = Some(depth.create_view(&Default::default()));
        self.source_view = Some(source.create_view(&Default::default()));
        self.payload_tex = Some(payload);
        self.depth_tex = Some(depth);
        self.source_tex = Some(source);
        self.size = Some(Size { width, height });
    }

    /// Takes the kernels' evaluation once they are built, starting their
    /// build if it has not been.
    ///
    /// A run whose owner draws classic meanwhile
    /// ([`Self::set_classic_while_compiling`]) shades nothing until then; any
    /// other run waits here for what is left of the build, as nothing else
    /// would draw its pixels.
    fn ensure_dispatch(&mut self, device: &wgpu::Device) {
        if self.dispatch.is_some() {
            return;
        }
        if self.classic_while_compiling {
            self.kernels.start();
        } else {
            self.kernels.wait();
        }
        if let Some(kernels) = self.kernels.ready() {
            let mut dispatch = MaterialDispatch::new(device, kernels, 0);
            // A frame's pixels say nothing of the next one's: every ready
            // program takes a bin (an empty bin dispatches nothing), so a
            // material coming into view is never shaded by the table first.
            dispatch.bin_every_program();
            self.dispatch = Some(dispatch);
        }
    }

    /// Builds the kernels and compiles every program of
    /// [`Self::set_programs`]' list, waiting for both: tests and tools, never
    /// a frame.
    pub fn compile_programs(&mut self, device: &wgpu::Device) {
        self.kernels.wait();
        self.ensure_dispatch(device);
        if let Some(kernels) = self.kernels.ready() {
            // Asking starts each program's compile.
            let _ = kernels.outstanding(device, &self.programs);
            kernels.wait();
        }
    }

    /// Record resolve, shading (binned by material program) and the final
    /// depth pass.
    ///
    /// Order in the frame: the classic G-buffer pass first (it clears its
    /// targets), then this. Shading overwrites G-buffer pixels only where VG
    /// wins the depth test, so the pass composes with classic geometry.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        width: u32,
        height: u32,
        inputs: &VgShadeInputs<'_>,
        targets: &VgShadeTargets<'_>,
        globals: &VgShadeGlobals,
    ) {
        let mut rec = helio_core::CommandRecorder::from_encoder(encoder);
        self.encode_rec(
            device, queue, &mut rec, width, height, inputs, targets, globals,
        );
    }

    /// As [`Self::encode`], into a render-graph command stream.
    pub fn encode_rec(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut helio_core::CommandRecorder<'_>,
        width: u32,
        height: u32,
        inputs: &VgShadeInputs<'_>,
        targets: &VgShadeTargets<'_>,
        globals: &VgShadeGlobals,
    ) {
        self.resize(device, width, height);
        self.ensure_dispatch(device);
        if inputs.debug.is_some() {
            self.ensure_debug(device);
        }
        let pixels = width * height;

        let mut flags = 0;
        if inputs.remaps.is_some() && inputs.view_remaps.is_some() {
            flags |= FLAG_CONTENT_REMAPS;
        }
        if inputs.sw_keys.is_some() {
            flags |= FLAG_SW;
        }
        queue.write_buffer(
            &self.params,
            0,
            bytemuck::bytes_of(&VgShadeParams {
                width,
                height,
                flags,
                _p: 0,
                pixel_count: pixels,
                _pad: [0; 3],
            }),
        );
        queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(globals));
        if !self.programs_uploaded {
            // The table fills the whole buffer (the shader probes its
            // length), so a smaller list keeps the buffer's row count.
            let held = (self.program_table.size() / 16) as usize;
            let rows = program_table_rows(&self.programs, held);
            let bytes = (rows.len() * 16) as u64;
            if self.program_table.size() != bytes {
                self.program_table = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("VgShade program table"),
                    size: bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            queue.write_buffer(&self.program_table, 0, bytemuck::cast_slice(&rows));
            self.programs_uploaded = true;
        }

        let pixel_program = self.pixel_program.as_ref().unwrap();
        let payload_view = self.payload_view.as_ref().unwrap();
        let depth_view = self.depth_view.as_ref().unwrap();
        let source_view = self.source_view.as_ref().unwrap();
        let res = wgpu::BindingResource::TextureView;

        // 1. vis_resolve
        let resolve0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("VgShade resolve 0"),
            layout: &self.resolve_bgl0,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buf(&self.params),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buf(inputs.static_objects),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: buf(inputs.visible),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: buf(inputs.instances),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: buf(inputs.pages),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: buf(inputs.sw_keys.unwrap_or(&self.dummy_keys)),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: buf(pixel_program),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: buf(self.published_words(&inputs)),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: buf(&self.program_table),
                },
            ],
        });
        let resolve1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("VgShade resolve 1"),
            layout: &self.resolve_bgl1,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: res(inputs.hw_vis),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: res(inputs.hw_depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: res(inputs.scene_depth),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: res(payload_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: res(depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: res(source_view),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("VgShade vis_resolve"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.resolve_pipeline);
            pass.set_bind_group(0, &resolve0, &[]);
            pass.set_bind_group(1, &resolve1, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }

        // 2. shade: the pixels binned by program, each bin's program over its own
        if let Some(dispatch) = self.dispatch.as_mut() {
            dispatch.set_programs(device, Some(&self.programs), |buffer, offset, bytes| {
                queue.write_buffer(buffer, offset, bytes)
            });
            let shade0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("VgShade shade 0"),
                layout: &self.kernels.0.shade_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buf(inputs.camera),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: buf(&self.globals),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: buf(inputs.static_objects),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: buf(inputs.coordinate_spaces),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: buf(inputs.coordinate_spaces_prev),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: buf(inputs.visible),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: buf(inputs.asset_quant),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: buf(inputs.instances),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: buf(inputs.pages),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: buf(&self.params),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: res(payload_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: res(depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: buf(inputs.remaps.unwrap_or(&self.dummy_keys)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: buf(inputs.view_remaps.unwrap_or(&self.dummy_view_remaps)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: buf(inputs.published.map_or(&self.dummy_composed.0, |c| c.0)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 16,
                        resource: buf(inputs.published.map_or(&self.dummy_composed.1, |c| c.1)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 17,
                        resource: res(targets.albedo),
                    },
                    wgpu::BindGroupEntry {
                        binding: 18,
                        resource: res(targets.normal),
                    },
                    wgpu::BindGroupEntry {
                        binding: 19,
                        resource: res(targets.orm),
                    },
                    wgpu::BindGroupEntry {
                        binding: 20,
                        resource: res(targets.emissive),
                    },
                    wgpu::BindGroupEntry {
                        binding: 21,
                        resource: res(targets.sss),
                    },
                    wgpu::BindGroupEntry {
                        binding: 22,
                        resource: res(targets.extra),
                    },
                    wgpu::BindGroupEntry {
                        binding: 23,
                        resource: res(targets.velocity),
                    },
                    wgpu::BindGroupEntry {
                        binding: 24,
                        resource: buf(inputs.poses.unwrap_or(&self.dummy_composed.0)),
                    },
                ],
            });
            let points = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("VgShade points"),
                layout: &self.kernels.0.points_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buf(&self.params),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: buf(pixel_program),
                    },
                ],
            });
            dispatch.record(
                device,
                encoder,
                MaterialPoints {
                    capacity: u64::from(pixels),
                    kernel: &shade0,
                    binning: &points,
                    dispatch: &self.point_args,
                },
                Some((inputs.materials, inputs.material_textures)),
            );
        }

        // 3b. the selected debug view, over the albedo just written
        if let Some(debug) = &inputs.debug {
            self.encode_debug(
                device, queue, encoder, width, height, inputs, targets, debug,
            );
        }

        // 4. final depth
        let remapped = match (&self.depth_remapped, inputs.remaps) {
            (Some((layout, pipeline)), Some(remaps)) => Some((layout, pipeline, remaps)),
            _ => None,
        };
        let depth_group = match remapped {
            Some((layout, _, remaps)) => device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("VgShade depth (remapped)"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: res(depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: res(payload_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: inputs.visible.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: remaps.as_entire_binding(),
                    },
                ],
            }),
            None => device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("VgShade depth"),
                layout: &self.depth_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: res(depth_view),
                }],
            }),
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("VgShade depth"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: targets.surface_tag,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: targets.depth,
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
        pass.set_pipeline(remapped.map_or(&self.depth_pipeline, |(_, pipeline, _)| pipeline));
        pass.set_bind_group(0, &depth_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Mat4, Vec2, Vec3, Vec4};
    use helio_mats::MaterialProgram;

    fn validate(name: &str, source: &str) -> naga::Module {
        // What the device compiles: the prelude expanded.
        let source = &*helio_core::shader::resolve(source);
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        module
    }

    fn struct_size(module: &naga::Module, name: &str) -> usize {
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let (handle, _) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("missing {name}"));
        layouter[handle].size as usize
    }

    #[test]
    fn resolve_binning_depth_validate() {
        let m = validate("vg_resolve", &shader_source::resolve(&shared_decode()));
        assert_eq!(
            struct_size(&m, "VgVisibleCluster"),
            std::mem::size_of::<VgVisibleCluster>()
        );
        assert_eq!(
            struct_size(&m, "Params"),
            std::mem::size_of::<VgShadeParams>()
        );
        validate(
            "vg_shade binning",
            &shader_source::binning(&shared_decode()),
        );
        validate("vg_depth", &shader_source::depth());
    }

    #[test]
    fn debug_views_validate_and_every_view_has_a_shader_constant() {
        let source = debug_source();
        let m = validate("vg_debug", &source);
        assert_eq!(
            struct_size(&m, "DebugParams"),
            std::mem::size_of::<debug::DebugParams>()
        );
        // Every registered id is a `VGDBG_*` constant the shader switches on.
        for view in helio_vg_format::debug_view::ALL {
            let constant = format!(
                "const VGDBG_{}: u32 = {}u;",
                view.key().to_ascii_uppercase(),
                view.id()
            );
            assert!(source.contains(&constant), "{constant}");
            let case = format!("case VGDBG_{}:", view.key().to_ascii_uppercase());
            let tile = matches!(
                view,
                helio_vg_format::debug_view::VgDebugView::SwOverdraw
                    | helio_vg_format::debug_view::VgDebugView::SwTileTriangles
                    | helio_vg_format::debug_view::VgDebugView::VgMask
            );
            assert!(tile || source.contains(&case), "{case}");
        }
    }

    #[test]
    fn shade_validates_for_every_builtin_template_and_binding_mode() {
        let registry = helio_mats::RadiantTemplateRegistry::new();
        let mut checked = 0;
        for class in registry.keys() {
            let template = registry.get(class).unwrap();
            for (bindless, max_textures) in [(true, 256), (false, 8)] {
                let mode = if bindless {
                    helio_mats::MaterialBindingMode::BindingArray
                } else {
                    helio_mats::MaterialBindingMode::Expanded
                };
                let binding = material_binding(mode, max_textures);
                let src = shader_source::shade(template, "", binding, &shared_decode());
                assert!(
                    src.contains("textureSampleGrad"),
                    "class {class}: no gradient sampling"
                );
                // An explicit-level read is legal in a compute shader (a graph's
                // level node, `material_graph_sample_level`); an implicit-derivative
                // one is not.
                assert!(
                    !src.contains("textureSample("),
                    "class {class}: implicit-derivative sampling left in a compute shader"
                );
                let m = validate(&format!("vg_shade class {class} bindless={bindless}"), &src);
                if class == 0 && bindless {
                    assert_eq!(
                        struct_size(&m, "Globals"),
                        std::mem::size_of::<VgShadeGlobals>()
                    );
                    assert_eq!(
                        struct_size(&m, "Params"),
                        std::mem::size_of::<VgShadeParams>()
                    );
                }
                checked += 1;
            }
        }
        assert!(checked >= 10);
        // A graph composed in, as a material graph's program is.
        let template = registry.get(0).unwrap();
        let binding = material_binding(helio_mats::MaterialBindingMode::BindingArray, 256);
        let src = shader_source::shade(
            template,
            "    albedo = vec4<f32>(1.0, 0.0, 0.0, 1.0);\n",
            binding,
            &shared_decode(),
        );
        validate("vg_shade with a graph", &src);
    }

    #[test]
    fn every_listed_program_is_found_in_the_table() {
        let mut programs = MaterialPrograms::default();
        let keys: Vec<MaterialProgram> = (0..40u64)
            .map(|i| MaterialProgram {
                template: (i % 5) as u32,
                graph_hash: if i % 3 == 0 {
                    0
                } else {
                    i.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                },
            })
            .filter(|p| *p != MaterialProgram::TABLE)
            .collect();
        for key in &keys {
            programs.index(*key);
        }
        for min_rows in [MIN_PROGRAM_ROWS, 256] {
            let table = program_table_rows(&programs, min_rows);
            assert!(table.len().is_power_of_two() && table.len() >= min_rows);
            let find = |p: &MaterialProgram| {
                let (lo, hi) = (p.graph_hash as u32, (p.graph_hash >> 32) as u32);
                let mut slot = program_slot(p.template, lo, hi) as usize & (table.len() - 1);
                loop {
                    let row = table[slot];
                    if row[3] == INVALID {
                        return 0;
                    }
                    if row[..3] == [p.template, lo, hi] {
                        return row[3];
                    }
                    slot = (slot + 1) & (table.len() - 1);
                }
            };
            for key in &keys {
                assert_eq!(
                    programs.programs()[find(key) as usize],
                    *key,
                    "{key:?} at {min_rows} rows"
                );
            }
            let absent = MaterialProgram {
                template: 1,
                graph_hash: 77,
            };
            assert_eq!(
                find(&absent),
                0,
                "an unlisted key is the table-driven program"
            );
        }
    }

    fn material_binding(
        mode: helio_mats::MaterialBindingMode,
        max_textures: usize,
    ) -> helio_mats::MaterialBindingConfig {
        // `MaterialBindingConfig` has no public constructor besides device
        // capabilities; synthesize the capability set that yields `mode`.
        let features = match mode {
            helio_mats::MaterialBindingMode::BindingArray => helio_mats::BINDLESS_MATERIAL_FEATURES,
            helio_mats::MaterialBindingMode::Expanded => wgpu::Features::empty(),
        };
        let limits = wgpu::Limits {
            max_sampled_textures_per_shader_stage: if mode
                == helio_mats::MaterialBindingMode::Expanded
            {
                (max_textures + helio_core::TEXTURE_TABLE_RESERVE) as u32
            } else {
                256
            },
            max_samplers_per_shader_stage: 256,
            max_bindings_per_bind_group: 1000,
            // A binding-array table of `max_textures` textures (read
            // through one sampler, which no binding-array limit counts).
            max_binding_array_elements_per_shader_stage: max_textures as u32,
            ..wgpu::Limits::default()
        };
        let config = helio_mats::MaterialBindingConfig::from_capabilities(features, limits);
        assert_eq!(config.mode, mode);
        config
    }

    #[test]
    fn the_shade_program_takes_a_template_and_the_material_table() {
        let program = shader_source::shade_program(&shared_decode());
        assert!(!program.contains("fn radiant_eval_surface"));
        assert!(program.contains("//!declare scene_texture_table(1, 2)"));
        let registry = helio_mats::RadiantTemplateRegistry::new();
        let binding = material_binding(helio_mats::MaterialBindingMode::BindingArray, 256);
        let composed = registry.get(0).unwrap().compose(
            &program,
            "",
            binding,
            &[
                helio_frame_api::gbuffer::MOTION_SNIPPET,
                helio_mesh_api::IMPOSTOR_MEAN_SNIPPET,
                helio_mesh_api::CROWN_SKY_SNIPPET,
            ],
        );
        assert!(composed.contains("binding_array<texture_2d<f32>, 256>"));
        assert!(composed.contains("fn radiant_eval_surface"));
        assert!(composed.contains("fn default_pbr_surface"));
    }

    #[test]
    fn rust_layouts() {
        assert_eq!(std::mem::size_of::<VgVisibleCluster>(), 8);
        assert_eq!(std::mem::size_of::<VgShadeParams>(), 32);
        assert_eq!(std::mem::size_of::<VgShadeGlobals>(), 64);
        assert_eq!(OBJECT_ROW_WORDS * 4, 240);
    }

    // ── CPU reference of the barycentric reconstruction ──────────────────

    fn camera(width: f32, height: f32) -> (Mat4, Mat4) {
        let view = glam::camera::rh::view::look_at_mat4(
            Vec3::new(0.3, 0.2, 2.0),
            Vec3::new(0.1, 0.0, -3.0),
            Vec3::Y,
        );
        (
            view,
            helio_core::depth::perspective(60f32.to_radians(), width / height, 0.1),
        )
    }

    /// Exact barycentrics from the clip-space solve match the ray / plane
    /// intersection over a grid of pixels, for oblique and extreme triangles.
    #[test]
    fn barycentrics_match_ray_plane_intersection() {
        let (w, h) = (640.0, 360.0);
        let (view, proj) = camera(w, h);
        let inv = (proj * view).inverse();
        let cam_pos = view.inverse().transform_point3(Vec3::ZERO);
        let triangles = [
            [
                Vec3::new(-1.0, -1.0, -3.0),
                Vec3::new(1.2, -0.8, -3.5),
                Vec3::new(0.1, 1.3, -2.5),
            ],
            // strongly foreshortened: a long ground-plane sliver receding away
            [
                Vec3::new(-2.0, -1.0, 0.0),
                Vec3::new(2.0, -1.0, 0.0),
                Vec3::new(0.0, -1.0, -60.0),
            ],
            // large depth range across a small screen area
            [
                Vec3::new(0.0, 0.0, -0.5),
                Vec3::new(0.2, 0.1, -40.0),
                Vec3::new(-0.2, 0.15, -39.0),
            ],
        ];
        let mut tested = 0;
        for tri in triangles {
            let c = tri.map(|p| cpu_ref::clip(view, proj, p.into()));
            for y in (0..360).step_by(7) {
                for x in (0..640).step_by(7) {
                    let ndc = cpu_ref::pixel_ndc(
                        Vec2::new(x as f32 + 0.5, y as f32 + 0.5),
                        Vec2::new(w, h),
                    );
                    let b = cpu_ref::bary_from_clip(c, ndc);
                    let far = inv * Vec4::new(ndc.x, ndc.y, 1e-6, 1.0);
                    let dir = (far.truncate() / far.w - cam_pos).normalize();
                    let Some(r) = cpu_ref::bary_from_ray(tri, cam_pos, dir) else {
                        continue;
                    };
                    let inside = r.iter().all(|v| *v >= 0.0);
                    if !inside {
                        continue;
                    }
                    for i in 0..3 {
                        assert!(
                            (b[i] - r[i]).abs() < 2e-3,
                            "tri {tri:?} pixel ({x},{y}) bary {b:?} vs ray {r:?}"
                        );
                    }
                    // Depth interpolated with those weights is the clip depth
                    // of the intersection point.
                    let p = tri[0] * r[0] + tri[1] * r[1] + tri[2] * r[2];
                    let pc = cpu_ref::clip(view, proj, p);
                    let d = cpu_ref::depth_at(c, b);
                    assert!((d - pc.z / pc.w).abs() <= 2e-3 * (pc.z / pc.w).abs().max(1e-4));
                    tested += 1;
                }
            }
        }
        assert!(tested > 300, "too few covered samples: {tested}");
    }

    /// A triangle straddling the near plane (one vertex behind the camera)
    /// still resolves: the homogeneous solve needs no clipping.
    #[test]
    fn barycentrics_survive_near_plane_straddle() {
        let (w, h) = (320.0, 240.0);
        let view = Mat4::IDENTITY;
        let proj = helio_core::depth::perspective(70f32.to_radians(), w / h, 0.05);
        let tri = [
            Vec3::new(-1.0, -1.0, -2.0),
            Vec3::new(1.0, -1.0, -2.0),
            Vec3::new(0.0, 0.5, 1.0),
        ];
        let c = tri.map(|p| cpu_ref::clip(view, proj, p));
        assert!(
            c[2].w < 0.0 && c[0].w > 0.0,
            "vertex 2 must be behind the eye"
        );
        // A pixel low in the frame sees only the visible part: weights must be
        // a valid combination reproducing the NDC point.
        let ndc = cpu_ref::pixel_ndc(Vec2::new(160.0, 200.0), Vec2::new(w, h));
        let b = cpu_ref::bary_from_clip(c, ndc);
        assert!((b[0] + b[1] + b[2] - 1.0).abs() < 1e-5);
        let p = c[0] * b[0] + c[1] * b[1] + c[2] * b[2];
        // Compare without the divide: P.w may be tiny near the eye plane.
        let scale = c.iter().map(|v| v.abs().max_element()).fold(0.0, f32::max);
        assert!(
            (p.x - ndc.x * p.w).abs() < 1e-5 * scale && (p.y - ndc.y * p.w).abs() < 1e-5 * scale
        );
    }

    /// The weights' steps to the next pixels are the differences of the exact
    /// solves there (in f64), at triangles from a hundredth of a pixel to the
    /// screen, seen face on to nearly edge on: the divide is not linearised, so
    /// a neighbour far outside a small triangle is still where it is.
    #[test]
    fn a_barycentric_step_is_the_difference_of_two_solves() {
        let size = Vec2::new(2560.0, 1440.0);
        let (view, proj) = camera(size.x, size.y);
        let to_world = view.inverse();
        let exact = |c: [Vec4; 3], pixel: glam::DVec2| {
            let size = size.as_dvec2();
            let ndc = glam::DVec2::new(pixel.x / size.x * 2.0 - 1.0, 1.0 - pixel.y / size.y * 2.0);
            let e = c
                .map(|c| c.as_dvec4())
                .map(|c| c.truncate().truncate() - ndc * c.w);
            let n = [
                e[1].perp_dot(e[2]),
                e[2].perp_dot(e[0]),
                e[0].perp_dot(e[1]),
            ];
            let s: f64 = n.iter().sum();
            n.map(|v| v / s)
        };
        let mut tested = 0;
        for depth in [0.5f32, 4.0, 40.0, 400.0] {
            let pixel_width = 2.0 * depth * (30f32.to_radians()).tan() / size.y;
            for pixels in [0.01f32, 0.1, 1.0, 10.0, 500.0] {
                // The largest errors relative to the step: the step's, and two solves' subtracted.
                let (mut worst, mut worst_solved) = (0.0f64, 0.0f64);
                for tilt in [0.0f32, 1.0, 1.4, 1.55] {
                    for (x, y) in [(0.03f32, -0.02f32), (0.7, 0.4), (-0.8, -0.45)] {
                        let r = pixels * pixel_width;
                        let (sin, cos) = tilt.sin_cos();
                        let centre = Vec3::new(x * depth, y * depth, -depth);
                        let corner = |a: f32, b: f32| {
                            to_world.transform_point3(
                                centre + Vec3::new(a * r, b * r * cos, -b * r * sin),
                            )
                        };
                        let tri = [corner(-0.5, -0.4), corner(0.6, -0.3), corner(0.1, 0.7)];
                        let c = tri.map(|p| cpu_ref::clip(view, proj, p));
                        if c.iter().any(|c| c.w <= 0.05) {
                            continue;
                        }
                        let middle = (c[0] + c[1] + c[2]) / 3.0;
                        let ndc = middle.truncate().truncate() / middle.w;
                        let pixel =
                            Vec2::new((ndc.x * 0.5 + 0.5) * size.x, (0.5 - ndc.y * 0.5) * size.y)
                                .floor()
                                + 0.5;
                        let [at, dx, dy] = cpu_ref::bary_steps(
                            c,
                            cpu_ref::pixel_ndc(pixel, size),
                            Vec2::new(2.0, -2.0) / size,
                        );
                        let pixel = pixel.as_dvec2();
                        let here = exact(c, pixel);
                        let old =
                            cpu_ref::bary_from_clip(c, cpu_ref::pixel_ndc(pixel.as_vec2(), size));
                        assert_eq!(at, old, "the weights are `vgs_bary`'s");
                        for (step, towards) in [(dx, glam::DVec2::X), (dy, glam::DVec2::Y)] {
                            let there = exact(c, pixel + towards);
                            let solved = cpu_ref::bary_from_clip(
                                c,
                                cpu_ref::pixel_ndc((pixel + towards).as_vec2(), size),
                            );
                            let error = |got: [f64; 3]| {
                                (0..3)
                                    .map(|i| (got[i] - (there[i] - here[i])).abs())
                                    .fold(0.0, f64::max)
                            };
                            let largest = (0..3)
                                .map(|i| (there[i] - here[i]).abs())
                                .fold(1e-12, f64::max);
                            worst = worst.max(error(step.map(f64::from)) / largest);
                            worst_solved = worst_solved.max(
                                error(std::array::from_fn(|i| {
                                    f64::from(solved[i]) - f64::from(old[i])
                                })) / largest,
                            );
                            tested += 1;
                        }
                    }
                }
                // Both round the same clip-space corners; which of the two comes out nearer in a
                // triangle under a pixel is up to the processor's `sin` and `cos`.
                assert!(
                    worst <= 2.0 * worst_solved.max(1e-4),
                    "depth {depth} size {pixels}: off by {worst}, two solves by {worst_solved}"
                );
            }
        }
        assert!(tested > 300, "{tested} steps tested");
    }

    /// The shade's order of the screen's pixels lists each once, at any size, and
    /// each run of 64 (a workgroup) is one tile while the screen is whole tiles.
    /// The WGSL is held to the twin by `tests/shared_helpers.rs`.
    #[test]
    fn the_points_list_every_pixel_once_in_tiles() {
        for size in [
            [1, 1],
            [7, 3],
            [8, 8],
            [9, 17],
            [64, 40],
            [61, 53],
            [250, 31],
            [1515, 575],
        ] {
            let count = size[0] * size[1];
            let mut seen = vec![false; count as usize];
            for point in 0..count {
                let px = cpu_ref::point_pixel(point, size);
                assert!(
                    px[0] < size[0] && px[1] < size[1],
                    "{size:?}: point {point} is {px:?}"
                );
                assert_eq!(cpu_ref::point_of(px, size), point, "{size:?}: {px:?}");
                let at = (px[1] * size[0] + px[0]) as usize;
                assert!(
                    !std::mem::replace(&mut seen[at], true),
                    "{size:?}: {px:?} twice"
                );
            }
        }
        let size = [64, 40];
        for group in 0..size[0] * size[1] / 64 {
            let tile = |point| cpu_ref::point_pixel(point, size).map(|v| v / cpu_ref::POINT_TILE);
            assert!(
                (1..64).all(|lane| tile(group * 64 + lane) == tile(group * 64)),
                "group {group}"
            );
        }
    }

    /// The shader's constants are the twins'.
    #[test]
    fn shared_constants_match_the_twins() {
        let constant = format!("const VGS_POINT_TILE: u32 = {}u;", cpu_ref::POINT_TILE);
        assert!(COMMON_WGSL.contains(&constant), "{constant}");
    }
}
