//! The mesh impostors' debug views (category "Mesh Impostors"), and the
//! programs only they need.
//!
//! - Painted into the G-buffer by the drawers: which representation drew a
//!   pixel and the switch band (every drawer of mesh instances,
//!   `helio_mesh_api`), and by the impostor drawer's debug program
//!   ([`DrawDebugKit`]) its draw order, the picked view, the mip and the
//!   atlas's channels.
//! - [`ImpostorDebugPass`], over the final image: the frame's proxies marched
//!   again and summed per pixel (march steps, overdraw, hit or miss), or a box
//!   an instance (cull result, residency, shadow casters).
//!
//! Nothing here is compiled or recorded until a view is selected (or the
//! pixel counts are asked for).

use bytemuck::{Pod, Zeroable};
use helio_core::frame_values::{COORDINATE_SPACES, COORDINATE_SPACES_PREV};
use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::{
    DebugViewDescriptor, DebugViewLegend, DebugViewLegendStop, PassContext, PortReads,
    PrepareContext, RenderPass, Result as HelioResult,
};
use helio_frame_api::gbuffer;
use helio_mesh_api::{ObjectBatchFrameData, OBJECT_BATCH, REPRESENTATION_COLOURS, SWITCH_BANDS};

use crate::lazy::Lazy;
use crate::pass::{
    atlas_layout, buffer_entry, cull_layout, cull_source, cull_uniforms, draw_source, lock,
    CullUniforms, Globals, SharedDraws, ARGS_BYTES, DRAWS,
};
use crate::{ImpostorRuntime, MAX_SLOTS};

pub use helio_mesh_api::{REPRESENTATION_DEBUG_VIEW, SWITCH_BAND_DEBUG_VIEW};

/// What the debug program counts besides `helio_mesh_api::stats`' fragments,
/// pixels and march samples, each with the shader's override for it: how the
/// marched fragments' rays ended, their plants' width on screen, and of their
/// samples those of the refinement, the surfaces the coverage threshold
/// refused and the march samples the range clamp left out. All estimates from
/// one fragment in sixteen, times sixteen. Without conservative early depth
/// under a storage write, hidden fragments are counted too.
pub const COUNTS: [(&str, &str); 10] = [
    ("STAT_OUT_BOX", "meshes.impostor.out_box"),
    ("STAT_OUT_CONTENT", "meshes.impostor.out_content"),
    ("STAT_OUT_TILES", "meshes.impostor.out_tiles"),
    ("STAT_OUT_MARCH", "meshes.impostor.out_march"),
    ("STAT_OUT_HIT", "meshes.impostor.out_hit"),
    ("STAT_WIDTH_SMALL", "meshes.impostor.width_under_8"),
    ("STAT_WIDTH_MEDIUM", "meshes.impostor.width_8_to_16"),
    ("STAT_WIDTH_LARGE", "meshes.impostor.width_16_up"),
    ("STAT_OTHER_VIEWS", "meshes.impostor.other_view_steps"),
    ("STAT_REFUSED", "meshes.impostor.refused_crossings"),
];

/// Atlas depth samples the march took at each pixel, over all its fragments.
pub const MARCH_STEPS_VIEW: u32 = 142;
/// Proxy fragments marched at each pixel.
pub const OVERDRAW_VIEW: u32 = 143;
/// Whether a pixel's marches hit, and whether a hit stayed visible.
pub const HIT_MISS_VIEW: u32 = 144;
/// What the view's cull did with each instance.
pub const CULL_VIEW: u32 = 145;
/// Which atlas each instance draws from, and which wait for one.
pub const RESIDENCY_VIEW: u32 = 146;
/// How the sun's cascades draw each instance.
pub const SHADOW_CASTERS_VIEW: u32 = 147;
/// The order the impostors are drawn in.
pub const DRAW_ORDER_VIEW: u32 = 148;
/// The view of the atlas each pixel's sample picked.
pub const ATLAS_VIEW_VIEW: u32 = 149;
/// The atlas mip each pixel read.
pub const MIP_VIEW: u32 = 150;
/// The atlas's channels as each pixel read them.
pub const ALBEDO_VIEW: u32 = 151;
pub const NORMAL_VIEW: u32 = 152;
pub const DEPTH_VIEW: u32 = 153;
pub const COVERAGE_VIEW: u32 = 154;
pub const OCCLUSION_VIEW: u32 = 155;
pub const SURFACE_VIEW: u32 = 156;
pub const TRANSMISSION_VIEW: u32 = 157;

/// Whether the impostor drawer paints `mode`'s colours into the G-buffer
/// albedo.
pub(crate) fn painted_by_drawer(mode: u32) -> bool {
    mode == REPRESENTATION_DEBUG_VIEW
        || mode == SWITCH_BAND_DEBUG_VIEW
        || (DRAW_ORDER_VIEW..=TRANSMISSION_VIEW).contains(&mode)
}

fn marched(mode: u32) -> bool {
    (MARCH_STEPS_VIEW..=HIT_MISS_VIEW).contains(&mode)
}

fn boxed(mode: u32) -> bool {
    (CULL_VIEW..=SHADOW_CASTERS_VIEW).contains(&mode)
}

const fn view(
    name: &'static str,
    debug_mode: u32,
    description: &'static str,
) -> DebugViewDescriptor {
    DebugViewDescriptor {
        name,
        debug_mode,
        description,
    }
}

/// The views the impostor drawer registers.
pub(crate) static DRAWER_VIEWS: [DebugViewDescriptor; 12] = [
    view(
        "Mesh Representation",
        REPRESENTATION_DEBUG_VIEW,
        "Which representation drew each pixel: classic geometry, virtual geometry or an impostor",
    ),
    view(
        "Impostor Switch Band",
        SWITCH_BAND_DEBUG_VIEW,
        "Each instance's width on screen against the impostor switch size",
    ),
    view(
        "Impostor Draw Order",
        DRAW_ORDER_VIEW,
        "The order the impostors are drawn in: blue first, red last",
    ),
    view(
        "Impostor Atlas View",
        ATLAS_VIEW_VIEW,
        "The atlas view each sample picked (red: column, green: row, blue: checker); noise is the blend between views",
    ),
    view(
        "Impostor Mip",
        MIP_VIEW,
        "The atlas mip each pixel read: blue the finest",
    ),
    view("Impostor Atlas: Albedo", ALBEDO_VIEW, "The albedo the atlas holds"),
    view(
        "Impostor Atlas: Normal",
        NORMAL_VIEW,
        "The mesh-space normal drawn from the atlas texel's spread",
    ),
    view(
        "Impostor Atlas: Depth",
        DEPTH_VIEW,
        "The atlas's baked depth, from the far side (black) to the near side of the bounding sphere (white)",
    ),
    view(
        "Impostor Atlas: Coverage",
        COVERAGE_VIEW,
        "The coverage of the atlas texel hit",
    ),
    view(
        "Impostor Atlas: Occlusion",
        OCCLUSION_VIEW,
        "The occlusion baked into the atlas",
    ),
    view(
        "Impostor Atlas: Surface",
        SURFACE_VIEW,
        "Normal spread (red), roughness (green) and metallic (blue) of the atlas texel",
    ),
    view(
        "Impostor Atlas: Transmission",
        TRANSMISSION_VIEW,
        "The light the atlas texel lets through",
    ),
];

static OVERLAY_VIEWS: [DebugViewDescriptor; 6] = [
    view(
        "Impostor March Steps",
        MARCH_STEPS_VIEW,
        "Atlas depth samples the impostor march took at each pixel, over all proxies there",
    ),
    view(
        "Impostor Overdraw",
        OVERDRAW_VIEW,
        "Proxy fragments at each pixel, all marched (the overlay has no depth test)",
    ),
    view(
        "Impostor Hit or Miss",
        HIT_MISS_VIEW,
        "Whether the marches at a pixel hit, and whether a hit stayed visible",
    ),
    view(
        "Impostor Cull Result",
        CULL_VIEW,
        "A box an instance: what the view's cull did with it, and what the frame hides",
    ),
    view(
        "Impostor Residency",
        RESIDENCY_VIEW,
        "A box an instance: the atlas it draws from, red while it waits for one",
    ),
    view(
        "Impostor Shadow Casters",
        SHADOW_CASTERS_VIEW,
        "A box an instance: how the sun's cascades draw it",
    ),
];

const fn stop(label: &'static str, color: [u8; 3]) -> DebugViewLegendStop {
    DebugViewLegendStop { label, color }
}

macro_rules! legend {
    ($title:expr, $unit:expr, [$(($label:expr, $colour:expr)),+ $(,)?]) => {{
        const STOPS: &[DebugViewLegendStop] = &[$(stop($label, $colour)),+];
        Some(DebugViewLegend { title: $title, unit: $unit, stops: STOPS })
    }};
}

macro_rules! heat {
    ($title:expr, $unit:expr, $a:expr, $b:expr, $c:expr, $d:expr, $e:expr) => {
        legend!(
            $title,
            $unit,
            [
                ($a, [0, 0, 255]),
                ($b, [0, 255, 255]),
                ($c, [0, 255, 0]),
                ($d, [255, 255, 0]),
                ($e, [255, 0, 0]),
            ]
        )
    };
}

/// The legend of an impostor view.
pub(crate) fn legend(mode: u32) -> Option<DebugViewLegend> {
    match mode {
        REPRESENTATION_DEBUG_VIEW => legend!(
            "Representation",
            "",
            [
                (REPRESENTATION_COLOURS[0].0, REPRESENTATION_COLOURS[0].1),
                (REPRESENTATION_COLOURS[1].0, REPRESENTATION_COLOURS[1].1),
                (REPRESENTATION_COLOURS[2].0, REPRESENTATION_COLOURS[2].1),
            ]
        ),
        SWITCH_BAND_DEBUG_VIEW => legend!(
            "Width on screen / switch size",
            "",
            [
                (SWITCH_BANDS[0].0, SWITCH_BANDS[0].2),
                (SWITCH_BANDS[1].0, SWITCH_BANDS[1].2),
                (SWITCH_BANDS[2].0, SWITCH_BANDS[2].2),
                (SWITCH_BANDS[3].0, SWITCH_BANDS[3].2),
                (SWITCH_BANDS[4].0, SWITCH_BANDS[4].2),
                (SWITCH_BANDS[5].0, SWITCH_BANDS[5].2),
                (SWITCH_BANDS[6].0, SWITCH_BANDS[6].2),
            ]
        ),
        MARCH_STEPS_VIEW => heat!("March samples", "samples", "0", "128", "256", "384", "512+"),
        OVERDRAW_VIEW => heat!("Proxy fragments", "fragments", "1", "17", "33", "49", "64+"),
        HIT_MISS_VIEW => legend!(
            "Marches at the pixel",
            "",
            [
                ("A hit is visible", [40, 215, 90]),
                ("Hits, all hidden", [255, 230, 30]),
                ("Every march missed", [215, 40, 30]),
            ]
        ),
        CULL_VIEW => legend!(
            "Cull result",
            "",
            [
                ("Drawn as impostor", [40, 215, 90]),
                ("Drawn, but hidden here (no occlusion cull)", [215, 40, 30]),
                ("Drawn as geometry (over the switch)", [40, 90, 230]),
                ("Waiting for its atlas", [230, 40, 220]),
                ("Outside the frustum", [120, 120, 120]),
            ]
        ),
        RESIDENCY_VIEW => legend!(
            "Atlas residency",
            "",
            [
                ("Resident (a colour an atlas)", [150, 150, 150]),
                ("Waiting for its atlas", [215, 40, 30]),
            ]
        ),
        SHADOW_CASTERS_VIEW => legend!(
            "Sun cascades",
            "",
            [
                ("In no cascade", [120, 120, 120]),
                ("Geometry in every cascade holding it", [40, 90, 230]),
                ("Impostor in every cascade holding it", [40, 215, 90]),
                ("Traced against the sun", [125, 40, 150]),
                ("Impostor from cascade 2 on", [255, 230, 30]),
                ("Impostor from cascade 3 on", [255, 120, 15]),
                ("Impostor in cascade 4 only", [215, 40, 30]),
            ]
        ),
        MIP_VIEW => heat!("Atlas mip", "level", "0", "1.5", "3", "4.5", "6+"),
        DRAW_ORDER_VIEW => heat!("Draw order", "", "first", "", "middle", "", "last"),
        _ => None,
    }
}

/// The debug program's source: the drawer's, then the debug entries.
pub fn debug_draw_source() -> String {
    format!(
        "{}\n{COMMON_WGSL}\n{}",
        draw_source(),
        include_str!("../shaders/impostor_gbuffer_debug.wgsl")
    )
}

/// The debug program's source with the fragment entry's depth declared conservative, as
/// the drawer's own is (`conservative_draw_source`): the debug program draws the same image.
pub fn conservative_debug_source() -> String {
    // A CRLF checkout of the shader would hide the declaration from the match.
    debug_draw_source().replace("\r\n", "\n").replacen(
        "@fragment
fn fs_debug(",
        "@fragment @early_depth_test(less_equal)
fn fs_debug(",
        1,
    )
}

/// The marched overlay's accumulation: the drawer's program, then its entry.
pub fn march_source() -> String {
    format!(
        "{}\n{}",
        draw_source(),
        include_str!("../shaders/impostor_overlay.wgsl")
    )
}

pub fn resolve_source() -> String {
    format!(
        "{}\n{COMMON_WGSL}",
        include_str!("../shaders/impostor_overlay_resolve.wgsl")
    )
}

/// The box listing: the cull's program, then its entry.
pub fn list_source() -> String {
    format!(
        "{}\n{}",
        cull_source(),
        include_str!("../shaders/impostor_cull_debug.wgsl")
    )
}

pub fn boxes_source() -> String {
    format!(
        "{}\n{COMMON_WGSL}",
        include_str!("../shaders/impostor_boxes.wgsl")
    )
}

const COMMON_WGSL: &str = include_str!("../shaders/impostor_debug_common.wgsl");

/// The snippets the view programs opt into.
pub fn view_snippets() -> [helio_core::shader::ShaderSnippet; 13] {
    [
        helio_mesh_api::IMPOSTOR_MEAN_SNIPPET,
        helio_mesh_api::DRAW_ROWS_SNIPPET,
        helio_mesh_api::REPRESENTATION_ROWS_SNIPPET,
        helio_mesh_api::REPRESENTATION_SNIPPET,
        helio_mesh_api::REPRESENTATION_DEBUG_SNIPPET,
        helio_mesh_api::FRUSTUM_SNIPPET,
        helio_mesh_api::SHADOW_PROXY_RULE_SNIPPET,
        helio_mesh_api::TRACED_SHADOWS_SNIPPET,
        helio_light_api::SHADOW_ATLAS_SNIPPET,
        helio_light_api::SHADOW_LOOKUP_SNIPPET,
        helio_frame_api::gbuffer::OUTPUT_SNIPPET,
        helio_frame_api::gbuffer::MOTION_SNIPPET,
        helio_frame_api::gbuffer::SURFACE_SNIPPET,
    ]
}

fn module(device: &wgpu::Device, label: &'static str, source: &str) -> wgpu::ShaderModule {
    helio_core::shader::module_with(device, label, source, &view_snippets())
}

fn layout(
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
    let layouts: Vec<_> = layouts.iter().map(|l| Some(*l)).collect();
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &layouts,
        immediate_size: 0,
    })
}

fn texture_entry(binding: u32, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn group(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    resources: &[wgpu::BindingResource<'_>],
) -> wgpu::BindGroup {
    let entries: Vec<_> = resources
        .iter()
        .enumerate()
        .map(|(binding, resource)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: resource.clone(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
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

fn uniform(device: &wgpu::Device, label: &str, size: usize) -> wgpu::Buffer {
    buffer(
        device,
        label,
        size as u64,
        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    )
}

/// `DrawDebug` of the drawer's debug program.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct DrawDebug {
    pub view: u32,
    pub switch_pixels: f32,
    pub instances: u32,
    pub _pad: u32,
}

/// The impostor drawer's debug program: it counts fragments, hits and march
/// samples into the frame statistics and paints the drawer's views.
pub struct DrawDebugKit {
    pub(crate) layout: wgpu::BindGroupLayout,
    pub(crate) pipeline: wgpu::RenderPipeline,
    /// The same program with the far rectangle's vertex entry, for the far bands.
    pub(crate) far_pipeline: wgpu::RenderPipeline,
    /// The far bands of sources that write the hexagon's vertex count.
    pub(crate) hexagon_pipeline: wgpu::RenderPipeline,
    /// The near bands' outline of the atlases' near hulls, with that setting on.
    pub(crate) hull_pipeline: Option<wgpu::RenderPipeline>,
    pub(crate) params: wgpu::Buffer,
}

impl DrawDebugKit {
    pub fn new(
        device: &wgpu::Device,
        view: helio_core::view::ViewDescription,
        march: crate::ImpostorMarch,
        stats: &helio_core::stats::FrameStats,
        near_hull: bool,
    ) -> Self {
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = layout(
            device,
            "Impostor GBuffer Debug",
            &[
                buffer_entry(0, vf, read),
                buffer_entry(1, vf, wgpu::BufferBindingType::Uniform),
                buffer_entry(2, vf, read),
                buffer_entry(3, wgpu::ShaderStages::VERTEX, read),
                buffer_entry(4, vf, read),
                buffer_entry(5, fragment, read),
                buffer_entry(6, fragment, wgpu::BufferBindingType::Uniform),
                buffer_entry(
                    7,
                    fragment,
                    wgpu::BufferBindingType::Storage { read_only: false },
                ),
            ],
        );
        let conservative = device
            .features()
            .contains(wgpu::Features::SHADER_EARLY_DEPTH_TEST);
        let module = module(
            device,
            "Impostor GBuffer Debug",
            &if conservative {
                conservative_debug_source()
            } else {
                debug_draw_source()
            },
        );
        let layouts = pipeline_layout(
            device,
            "Impostor GBuffer Debug",
            &[&layout, &atlas_layout(device)],
        );
        let mut constants = stats.slot_constants(&[
            ("STAT_FRAGMENTS", helio_mesh_api::stats::IMPOSTOR_FRAGMENTS),
            ("STAT_PIXELS", helio_mesh_api::stats::IMPOSTOR_PIXELS),
            (
                "STAT_MARCH_STEPS",
                helio_mesh_api::stats::IMPOSTOR_MARCH_STEPS,
            ),
        ]);
        constants.extend(stats.slot_constants(&COUNTS));
        constants.push((
            helio_frame_api::view::CLIP_CONSTANT,
            f64::from(u8::from(view.clipped)),
        ));
        constants.extend(march.constants());
        constants.push((
            "IMPOSTOR_CONSERVATIVE_DEPTH",
            f64::from(u8::from(conservative)),
        ));
        let targets = helio_frame_api::gbuffer::color_targets();
        let hexagon = [("IMPOSTOR_FAR_HEXAGON", 1.0)];
        let make = |layouts: &wgpu::PipelineLayout,
                    entry: &str,
                    cull_mode: Option<wgpu::Face>,
                    vertex: &[(&str, f64)]| {
            helio_core::shader::create_render_pipeline(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some("Impostor GBuffer Debug"),
                    layout: Some(layouts),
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
                        entry_point: Some("fs_debug"),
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
        let pipeline = make(&layouts, "vs_debug", Some(wgpu::Face::Back), &[]);
        let far_pipeline = make(&layouts, "vs_debug_far", None, &[]);
        let hexagon_pipeline = make(&layouts, "vs_debug_far", None, &hexagon);
        let hull_pipeline = near_hull.then(|| {
            let hulls = crate::hull_layout(device);
            let with_hulls = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Impostor GBuffer Debug Hull"),
                bind_group_layouts: &[Some(&layout), Some(&atlas_layout(device)), Some(&hulls)],
                immediate_size: 0,
            });
            let mut vertex = constants.clone();
            vertex.push((
                "IMPOSTOR_HULL_FRONT_CW",
                f64::from(u8::from(view.front_face() == wgpu::FrontFace::Cw)),
            ));
            make(
                &with_hulls,
                "vs_debug_hull",
                Some(wgpu::Face::Back),
                &vertex,
            )
        });
        Self {
            layout,
            pipeline,
            far_pipeline,
            hexagon_pipeline,
            hull_pipeline,
            params: uniform(
                device,
                "Impostor GBuffer Debug Params",
                std::mem::size_of::<DrawDebug>(),
            ),
        }
    }
}

const SUMS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The marched overlay's programs.
pub struct MarchKit {
    draw_layout: wgpu::BindGroupLayout,
    accumulate: wgpu::RenderPipeline,
    resolve_layout: wgpu::BindGroupLayout,
    resolve: wgpu::RenderPipeline,
    globals: wgpu::Buffer,
    params: wgpu::Buffer,
}

impl MarchKit {
    pub fn new(
        device: &wgpu::Device,
        view: helio_core::view::ViewDescription,
        target: wgpu::TextureFormat,
    ) -> Self {
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let draw_layout = layout(
            device,
            "Impostor Overlay March",
            &[
                buffer_entry(0, vf, read),
                buffer_entry(1, vf, wgpu::BufferBindingType::Uniform),
                buffer_entry(2, vf, read),
                buffer_entry(3, wgpu::ShaderStages::VERTEX, read),
                buffer_entry(4, vf, read),
                buffer_entry(5, fragment, read),
                texture_entry(6, wgpu::TextureSampleType::Depth),
            ],
        );
        let march = module(device, "Impostor Overlay March", &march_source());
        let layouts = pipeline_layout(
            device,
            "Impostor Overlay March",
            &[&draw_layout, &atlas_layout(device)],
        );
        let add = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let accumulate = helio_core::shader::create_render_pipeline(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Impostor Overlay March"),
                layout: Some(&layouts),
                vertex: wgpu::VertexState {
                    module: &march,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[Some(helio_mesh_api::DRAW_SLOT_LAYOUT)],
                },
                primitive: wgpu::PrimitiveState {
                    front_face: view.front_face(),
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &march,
                    entry_point: Some("fs_accumulate"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: SUMS_FORMAT,
                        blend: Some(wgpu::BlendState {
                            color: add,
                            alpha: add,
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            },
        );
        let resolve_layout = layout(
            device,
            "Impostor Overlay Resolve",
            &[
                buffer_entry(0, fragment, wgpu::BufferBindingType::Uniform),
                texture_entry(1, wgpu::TextureSampleType::Float { filterable: true }),
            ],
        );
        let shader = module(device, "Impostor Overlay Resolve", &resolve_source());
        let resolve = over_image(
            device,
            "Impostor Overlay Resolve",
            &pipeline_layout(device, "Impostor Overlay Resolve", &[&resolve_layout]),
            &shader,
            ("vs_resolve", "fs_resolve"),
            None,
            target,
        );
        Self {
            draw_layout,
            accumulate,
            resolve_layout,
            resolve,
            globals: uniform(
                device,
                "Impostor Overlay Globals",
                std::mem::size_of::<Globals>(),
            ),
            params: uniform(device, "Impostor Overlay Params", 16),
        }
    }
}

/// A pipeline drawing over the final image with its alpha.
fn over_image(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    (vertex, fragment): (&str, &str),
    cull_mode: Option<wgpu::Face>,
    target: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    helio_core::shader::create_render_pipeline(
        device,
        wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some(vertex),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                cull_mode,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some(fragment),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        },
    )
}

/// `BoxParams` of the listing.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BoxParams {
    view: u32,
    view_height: f32,
    switch_pixels: f32,
    slots: u32,
    traced: u32,
    _pad: [u32; 3],
}

/// Vertices of a box.
const BOX_VERTICES: u32 = 36;
/// Bytes of one shadow view row (`LightMatrix`): what stands in without any.
const NO_MATRIX_BYTES: u64 = 96;

/// The instance box views' programs.
pub struct BoxKit {
    cull_layout: wgpu::BindGroupLayout,
    list_layout: wgpu::BindGroupLayout,
    list: wgpu::ComputePipeline,
    draw_layout: wgpu::BindGroupLayout,
    draw: wgpu::RenderPipeline,
    cull_uniforms: wgpu::Buffer,
    params: wgpu::Buffer,
    draw_params: wgpu::Buffer,
    args: wgpu::Buffer,
    /// Stand-ins for the cull's draws, list and statistics, which the listing
    /// leaves alone.
    unused: [wgpu::Buffer; 3],
    no_matrices: wgpu::Buffer,
}

impl BoxKit {
    pub fn new(device: &wgpu::Device, target: wgpu::TextureFormat) -> Self {
        let compute = wgpu::ShaderStages::COMPUTE;
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let cull_layout = cull_layout(device);
        let list_layout = layout(
            device,
            "Impostor Box List",
            &[
                buffer_entry(0, compute, wgpu::BufferBindingType::Uniform),
                buffer_entry(1, compute, write),
                buffer_entry(2, compute, write),
                buffer_entry(3, compute, read),
                buffer_entry(4, compute, read),
            ],
        );
        let shader = module(device, "Impostor Box List", &list_source());
        let list = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Impostor Box List"),
                layout: Some(&pipeline_layout(
                    device,
                    "Impostor Box List",
                    &[&cull_layout, &list_layout],
                )),
                module: &shader,
                entry_point: Some("cs_boxes"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let draw_layout = layout(
            device,
            "Impostor Boxes",
            &[
                buffer_entry(0, vf, read),
                buffer_entry(1, vf, wgpu::BufferBindingType::Uniform),
                buffer_entry(2, wgpu::ShaderStages::VERTEX, read),
                buffer_entry(3, wgpu::ShaderStages::VERTEX, read),
                buffer_entry(4, wgpu::ShaderStages::VERTEX, read),
                texture_entry(5, wgpu::TextureSampleType::Depth),
            ],
        );
        let shader = module(device, "Impostor Boxes", &boxes_source());
        let draw = over_image(
            device,
            "Impostor Boxes",
            &pipeline_layout(device, "Impostor Boxes", &[&draw_layout]),
            &shader,
            ("vs_box", "fs_box"),
            Some(wgpu::Face::Back),
            target,
        );
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        Self {
            cull_layout,
            list_layout,
            list,
            draw_layout,
            draw,
            cull_uniforms: uniform(
                device,
                "Impostor Box Cull Uniforms",
                std::mem::size_of::<CullUniforms>(),
            ),
            params: uniform(
                device,
                "Impostor Box List Params",
                std::mem::size_of::<BoxParams>(),
            ),
            draw_params: uniform(device, "Impostor Box Params", 16),
            args: buffer(
                device,
                "Impostor Box Draws",
                ARGS_BYTES,
                storage | wgpu::BufferUsages::INDIRECT,
            ),
            unused: [
                buffer(device, "Impostor Box Unused Draws", ARGS_BYTES, storage),
                buffer(device, "Impostor Box Unused List", 4, storage),
                buffer(device, "Impostor Box Unused Stats", 4, storage),
            ],
            no_matrices: buffer(device, "Impostor Box No Matrices", NO_MATRIX_BYTES, storage),
        }
    }
}

/// Makes every program of the views on `device`, as the passes do when first
/// asked for; `target` is the frame the overlay draws into.
pub fn make_all(
    device: &wgpu::Device,
    stats: &helio_core::stats::FrameStats,
    target: wgpu::TextureFormat,
) -> std::result::Result<(), String> {
    let view = helio_core::view::ViewDescription::default();
    crate::lazy::try_make(device, |device| {
        DrawDebugKit::new(device, view, crate::ImpostorMarch::default(), stats, true)
    })?;
    crate::lazy::try_make(device, |device| MarchKit::new(device, view, target))?;
    crate::lazy::try_make(device, |device| BoxKit::new(device, target))?;
    Ok(())
}

/// The overlay views over the final image. A member only while one of them is
/// selected.
/// The ports of [`ImpostorDebugPass`].
#[derive(Clone, Copy)]
pub struct ImpostorDebugPorts {
    draws: Opt<Value<SharedDraws>>,
    batch: Opt<Value<ObjectBatchFrameData>>,
    coords: Opt<Buffer>,
    coords_prev: Opt<Buffer>,
    depth: Port<Texture>,
    representation: Port<Buffer>,
    matrices: Opt<Buffer>,
}

impl Ports for ImpostorDebugPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            draws: io.maybe("impostor_draws", DRAWS),
            batch: io.maybe("object_batch", OBJECT_BATCH),
            coords: io.host_maybe("coordinate_spaces", COORDINATE_SPACES),
            coords_prev: io.host_maybe("coordinate_spaces_prev", COORDINATE_SPACES_PREV),
            depth: io.read("depth", gbuffer::DEPTH),
            representation: io.scene(helio_mesh_api::CLASSIC_SUPPRESSED),
            matrices: io.maybe("shadow_matrices", helio_light_api::SHADOW_MATRICES),
        }
    }
}

pub struct ImpostorDebugPass {
    decls: Vec<PortDecl>,
    ports: ImpostorDebugPorts,
    runtime: ImpostorRuntime,
    switch: helio_mesh_api::ImpostorSwitch,
    proxies: helio_mesh_api::ShadowProxies,
    view: helio_core::view::ViewDescription,
    target: wgpu::TextureFormat,
    mode: u32,
    march: Lazy<MarchKit>,
    boxes: Lazy<BoxKit>,
    draw_slots: helio_mesh_api::DrawSlots,
    sums: Option<(wgpu::TextureView, [u32; 2])>,
    list: Option<wgpu::Buffer>,
    texels: Vec<u32>,
    texel_buffer: Option<wgpu::Buffer>,
}

const WITHOUT: &str = "the impostor debug view shows nothing";

impl ImpostorDebugPass {
    pub fn new(
        runtime: ImpostorRuntime,
        switch: helio_mesh_api::ImpostorSwitch,
        proxies: helio_mesh_api::ShadowProxies,
        view: helio_core::view::ViewDescription,
        target: wgpu::TextureFormat,
    ) -> Self {
        let (decls, ports) = ImpostorDebugPorts::declared(Vec::new());
        Self {
            decls,
            ports,
            runtime,
            switch,
            proxies,
            view,
            target,
            mode: 0,
            march: Lazy::new(),
            boxes: Lazy::new(),
            draw_slots: Default::default(),
            sums: None,
            list: None,
            texels: Vec::new(),
            texel_buffer: None,
        }
    }

    fn execute_march(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let ports = self.ports;
        let Some(shared) = ctx.try_value(ports.draws) else {
            return Ok(());
        };
        let draws = lock(&shared);
        let batch = ctx.try_value(ports.batch);
        let coords = ctx.try_buffer(ports.coords);
        let coords_prev = ctx.try_buffer(ports.coords_prev);
        let (Some(kit), Some(batch), Some(coords), Some(coords_prev)) =
            (self.march.get(), batch, coords, coords_prev)
        else {
            return Ok(());
        };
        let depth = ctx.view(ports.depth);
        let size = [ctx.width.max(1), ctx.height.max(1)];
        if self.sums.as_ref().is_none_or(|(_, held)| *held != size) {
            let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Impostor Overlay Sums"),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: SUMS_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            self.sums = Some((texture.create_view(&Default::default()), size));
        }
        let Some((sums, _)) = &self.sums else {
            return Ok(());
        };
        // Without proxies this frame the sums stay empty and the image dimmed.
        let drawn = draws
            .args
            .as_ref()
            .zip(draws.visible.as_ref())
            .filter(|_| draws.slots > 0);
        let drawn = drawn.map(|(args, visible)| {
            let bound = group(
                ctx.device,
                "Impostor Overlay March",
                &kit.draw_layout,
                &[
                    ctx.camera.as_entire_binding(),
                    kit.globals.as_entire_binding(),
                    batch.instances.as_entire_binding(),
                    visible.as_entire_binding(),
                    coords.as_entire_binding(),
                    coords_prev.as_entire_binding(),
                    wgpu::BindingResource::TextureView(&depth),
                ],
            );
            let slots = self
                .draw_slots
                .buffer(ctx.device, (visible.size() / 4) as u32)
                .clone();
            (bound, slots, args)
        });
        ctx.write_buffer(&kit.params, 0, bytemuck::cast_slice(&[self.mode, 0, 0, 0]));
        let resolve = group(
            ctx.device,
            "Impostor Overlay Resolve",
            &kit.resolve_layout,
            &[
                kit.params.as_entire_binding(),
                wgpu::BindingResource::TextureView(sums),
            ],
        );
        let mut cmds = ctx.graphics_cmds();
        {
            let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Impostor Overlay March"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: sums,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let Some((bound, slots, args)) = &drawn {
                pass.set_pipeline(&kit.accumulate);
                pass.set_bind_group(0, bound, &[]);
                pass.set_vertex_buffer(0, slots.slice(..));
                for slot in 0..draws.slots {
                    if let Some(atlas) = draws.atlas(slot) {
                        pass.set_bind_group(1, atlas.bind_group(), &[]);
                        pass.draw_indirect(args, u64::from(slot) * ARGS_BYTES);
                    }
                }
            }
        }
        let shown = onto(ctx.target);
        let mut pass = cmds.begin_render_pass(&pass_over("Impostor Overlay Resolve", &shown));
        pass.set_pipeline(&kit.resolve);
        pass.set_bind_group(0, &resolve, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }

    fn execute_boxes(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let ports = self.ports;
        let batch = ctx.try_value(ports.batch);
        let coords = ctx.try_buffer(ports.coords);
        let representation = ctx.rows(ports.representation);
        let matrices = ctx.try_buffer(ports.matrices);
        let (Some(kit), Some(batch), Some(coords), Some(representation), Some(list), Some(texels)) = (
            self.boxes.get(),
            batch,
            coords,
            representation,
            self.list.as_ref(),
            self.texel_buffer.as_ref(),
        ) else {
            return Ok(());
        };
        let depth = ctx.view(ports.depth);
        let cull = group(
            ctx.device,
            "Impostor Box Cull",
            &kit.cull_layout,
            &[
                ctx.camera.as_entire_binding(),
                kit.cull_uniforms.as_entire_binding(),
                batch.instances.as_entire_binding(),
                batch.draw_calls.as_entire_binding(),
                representation.buffer.as_entire_binding(),
                coords.as_entire_binding(),
                kit.unused[0].as_entire_binding(),
                kit.unused[1].as_entire_binding(),
                kit.unused[2].as_entire_binding(),
            ],
        );
        let listing = group(
            ctx.device,
            "Impostor Box List",
            &kit.list_layout,
            &[
                kit.params.as_entire_binding(),
                kit.args.as_entire_binding(),
                list.as_entire_binding(),
                matrices
                    .as_ref()
                    .unwrap_or(&kit.no_matrices)
                    .as_entire_binding(),
                texels.as_entire_binding(),
            ],
        );
        let boxes = group(
            ctx.device,
            "Impostor Boxes",
            &kit.draw_layout,
            &[
                ctx.camera.as_entire_binding(),
                kit.draw_params.as_entire_binding(),
                batch.instances.as_entire_binding(),
                coords.as_entire_binding(),
                list.as_entire_binding(),
                wgpu::BindingResource::TextureView(&depth),
            ],
        );
        let mut cmds = ctx.graphics_cmds();
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Impostor Box List"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&kit.list);
            pass.set_bind_group(0, &cull, &[]);
            pass.set_bind_group(1, &listing, &[]);
            pass.dispatch_workgroups_indirect(
                &batch.group_dispatch.buffer,
                batch.group_dispatch.offset,
            );
        }
        let shown = onto(ctx.target);
        let mut pass = cmds.begin_render_pass(&pass_over("Impostor Boxes", &shown));
        pass.set_pipeline(&kit.draw);
        pass.set_bind_group(0, &boxes, &[]);
        pass.draw_indirect(&kit.args, 0);
        Ok(())
    }
}

/// The final image, loaded and drawn over.
fn onto(target: &wgpu::TextureView) -> [Option<wgpu::RenderPassColorAttachment<'_>>; 1] {
    [Some(wgpu::RenderPassColorAttachment {
        view: target,
        resolve_target: None,
        depth_slice: None,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Load,
            store: wgpu::StoreOp::Store,
        },
    })]
}

fn pass_over<'a>(
    label: &'static str,
    attachments: &'a [Option<wgpu::RenderPassColorAttachment<'a>>],
) -> wgpu::RenderPassDescriptor<'a> {
    wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: attachments,
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    }
}

impl RenderPass for ImpostorDebugPass {
    fn name(&self) -> &'static str {
        "ImpostorDebugViews"
    }

    fn is_member(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        marched(self.mode) || boxed(self.mode)
    }

    fn set_debug_mode(&mut self, mode: u32) {
        self.mode = mode;
    }

    fn debug_views(&self) -> &'static [DebugViewDescriptor] {
        &OVERLAY_VIEWS
    }

    fn debug_view_legend(&self, debug_mode: u32) -> Option<DebugViewLegend> {
        legend(debug_mode)
    }

    fn debug_view_category(&self, _debug_mode: u32) -> &'static str {
        helio_mesh_api::IMPOSTOR_DEBUG_CATEGORY
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let target = self.target;
        if marched(self.mode) {
            let view = self.view;
            let Some(kit) = self.march.poll(
                ctx.device,
                "Compile impostor march views",
                WITHOUT,
                move |device| MarchKit::new(device, view, target),
            ) else {
                return Ok(());
            };
            let globals = Globals::new(ctx, &self.runtime, self.switch);
            ctx.queue
                .write_buffer(&kit.globals, 0, bytemuck::bytes_of(&globals));
        }
        if boxed(self.mode) {
            let Some(kit) = self.boxes.poll(
                ctx.device,
                "Compile impostor box views",
                WITHOUT,
                move |device| BoxKit::new(device, target),
            ) else {
                return Ok(());
            };
            let slots = (self.runtime.slot_count() as u32).min(MAX_SLOTS);
            let uniforms = cull_uniforms(ctx, self.switch, slots);
            ctx.queue
                .write_buffer(&kit.cull_uniforms, 0, bytemuck::bytes_of(&uniforms));
            // The shadow rule's inputs, as the mesh shadow drawer takes them.
            self.texels.clear();
            let state = self
                .proxies
                .drawer()
                .map_or_else(Default::default, |drawer| drawer.slots(&mut self.texels));
            let params = BoxParams {
                view: self.mode,
                view_height: ctx.display[1] as f32,
                switch_pixels: state.switch_size.0,
                slots: if state.switch_size.0 > 0.0 {
                    self.texels.len() as u32
                } else {
                    0
                },
                traced: u32::from(state.traced),
                _pad: [0; 3],
            };
            ctx.queue
                .write_buffer(&kit.params, 0, bytemuck::bytes_of(&params));
            ctx.queue.write_buffer(
                &kit.draw_params,
                0,
                bytemuck::cast_slice(&[self.mode, 0, 0, 0]),
            );
            ctx.queue
                .write_buffer(&kit.args, 0, bytemuck::cast_slice(&[BOX_VERTICES, 0, 0, 0]));
            if self.texels.is_empty() {
                self.texels.push(0);
            }
            let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
            let bytes = (self.texels.len() * 4) as u64;
            if self.texel_buffer.as_ref().is_none_or(|b| b.size() < bytes) {
                self.texel_buffer = Some(buffer(
                    ctx.device,
                    "Impostor Box Proxy Texels",
                    bytes.next_power_of_two(),
                    storage,
                ));
            }
            if let Some(held) = &self.texel_buffer {
                ctx.queue
                    .write_buffer(held, 0, bytemuck::cast_slice(&self.texels));
            }
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if marched(self.mode) {
            return self.execute_march(ctx);
        }
        if boxed(self.mode) {
            // A box a batch instance.
            if let Some(batch) = ctx.try_value(self.ports.batch) {
                let rows = helio_mesh_api::DrawSlots::len_of(
                    batch.instances.size(),
                    std::mem::size_of::<helio_mesh_api::GpuInstanceData>() as u64,
                );
                let bytes = u64::from(rows.max(1).next_power_of_two()) * 8;
                if self.list.as_ref().is_none_or(|b| b.size() < bytes) {
                    self.list = Some(buffer(
                        ctx.device,
                        "Impostor Boxes",
                        bytes,
                        wgpu::BufferUsages::STORAGE,
                    ));
                }
            }
            return self.execute_boxes(ctx);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_view_has_one_registrar() {
        let all: Vec<u32> = DRAWER_VIEWS
            .iter()
            .chain(&OVERLAY_VIEWS)
            .map(|view| view.debug_mode)
            .collect();
        let mut unique = all.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique, (140..=157).collect::<Vec<_>>());
        assert_eq!(all.len(), unique.len());
        for mode in all {
            assert_eq!(
                painted_by_drawer(mode),
                !marched(mode) && !boxed(mode),
                "{mode}"
            );
        }
    }

    /// The WGSL names the views by their ids.
    #[test]
    fn the_shaders_ids_are_the_rust_ones() {
        let wgsl = format!(
            "{}{}{}{}",
            debug_draw_source(),
            resolve_source(),
            list_source(),
            boxes_source()
        );
        for (name, id) in [
            ("VIEW_STEPS", MARCH_STEPS_VIEW),
            ("VIEW_OVERDRAW", OVERDRAW_VIEW),
            ("VIEW_CULL", CULL_VIEW),
            ("VIEW_RESIDENCY", RESIDENCY_VIEW),
            ("VIEW_SHADOW_CASTERS", SHADOW_CASTERS_VIEW),
            ("VIEW_ORDER", DRAW_ORDER_VIEW),
            ("VIEW_CELL", ATLAS_VIEW_VIEW),
            ("VIEW_MIP", MIP_VIEW),
            ("VIEW_ALBEDO", ALBEDO_VIEW),
            ("VIEW_NORMAL", NORMAL_VIEW),
            ("VIEW_DEPTH", DEPTH_VIEW),
            ("VIEW_COVERAGE", COVERAGE_VIEW),
            ("VIEW_OCCLUSION", OCCLUSION_VIEW),
            ("VIEW_SURFACE", SURFACE_VIEW),
            ("VIEW_TRANSMISSION", TRANSMISSION_VIEW),
        ] {
            assert!(
                wgsl.contains(&format!("const {name}: u32 = {id}u;")),
                "{name}"
            );
        }
    }
}
