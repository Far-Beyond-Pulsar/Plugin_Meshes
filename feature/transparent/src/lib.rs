//! Transparent geometry pass: weighted blended order-independent transparency
//! with coloured transmittance and refraction, read-only depth, and the
//! materials' own surfaces.
//!
//! The pass's program ([`TRANSPARENT_PROGRAM`]: the meshes' vertex layout and
//! instance rows, lit by the lights' forward function and the sky, each
//! fragment through the frame's media) shades a material with the same
//! template and graph the G-buffer does (`radiant_eval_surface`, composed by
//! `RadiantTemplate::compose` from the materials' opaque registry), so a
//! graph's per-pixel colour, opacity, normal and roughness hold on a blended
//! surface too. Glass (`helio_mats::MaterialGlass`) lets the scene behind
//! through tinted, absorbed, refracted and blurred by its roughness; the
//! composite ([`TransparentCompositePass`]) reads the opaque scene there.
//!
//! What portals show is drawn in the same passes: each occurrence through a
//! chain (`helio_mesh_api::PortalOccurrenceFrameData`) with the pipeline its
//! instance has, seen from the chain's camera (`helio_portal_api::PORTAL_VIEWS`).

pub mod feature;
mod ports;
pub mod settings;
pub use feature::TransparentDrawers;
pub use ports::{
    CompositePorts, TransparentDrawPorts, OIT_ACCUMULATION, OIT_REFRACTION, OIT_TRANSMITTANCE,
};
pub use settings::{TransparencySettings, TRANSPARENCY};

use std::sync::OnceLock;

mod light_grid;
use light_grid::LightGrid;
pub use light_grid::LIGHT_GRID_PROGRAM;

use bytemuck::{Pod, Zeroable};
use helio_core::graph::ports::{PortDecl, Ports};
use helio_core::graph::DescriptorContext;
use helio_core::{
    Demands, PassContext, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_light_api::{BoundLamps, ForwardLampModel, ForwardLamps};
use helio_mats::radiant::RadiantShaderKey;

/// The meshes' transparent program (`shaders/transparent.wgsl`): a
/// material's surface template (its `radiant_eval_surface`, with its graph)
/// is composed after it.
pub const TRANSPARENT_PROGRAM: &str = include_str!("../shaders/transparent.wgsl");

/// The glass back faces' interpolated normals (their depths are in a
/// `Depth32Float` beside them).
const GLASS_NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;

/// The glass back faces ([`TransparentPass`] owns them): a depth and a normal
/// image of one layer, two with concave glass. Made only while the scene has
/// glass bodies ([`row_is_glass_body`]), 8 bytes a pixel a layer.
struct GlassBack {
    size: [u32; 2],
    /// Every layer, as the transparent surfaces read them.
    depth: wgpu::TextureView,
    normals: wgpu::TextureView,
    /// Layer 0 alone, as the second back faces' pass reads it while it writes
    /// layer 1.
    first_depth: wgpu::TextureView,
    /// Each layer's attachments: depth, normal.
    layers: Vec<(wgpu::TextureView, wgpu::TextureView)>,
}

impl GlassBack {
    fn new(device: &wgpu::Device, size: [u32; 2], layers: u32) -> Self {
        let texture = |label, format| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: layers,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let depth = texture(
            "Transparent glass back depth",
            wgpu::TextureFormat::Depth32Float,
        );
        let normals = texture("Transparent glass back normals", GLASS_NORMAL_FORMAT);
        let layer = |texture: &wgpu::Texture, layer| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..Default::default()
            })
        };
        Self {
            size,
            depth: array_view(&depth, 0, layers),
            normals: array_view(&normals, 0, layers),
            first_depth: array_view(&depth, 0, 1),
            layers: (0..layers)
                .map(|index| (layer(&depth, index), layer(&normals, index)))
                .collect(),
        }
    }
}

/// An array view of `count` layers from `first`.
fn array_view(texture: &wgpu::Texture, first: u32, count: u32) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        base_array_layer: first,
        array_layer_count: Some(count),
        ..Default::default()
    })
}
const ACCUMULATION_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const TRANSMITTANCE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const REFRACTION_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// [`TRANSPARENT_PROGRAM`] as the pass compiles it: each layer seen through
/// the frame's medium at its own depth (`shaders/medium.wgsl`), which
/// [`MediumDetail`]'s program finds.
fn shading_program() -> &'static str {
    static PROGRAM: OnceLock<String> = OnceLock::new();
    PROGRAM
        .get_or_init(|| {
            TRANSPARENT_PROGRAM.replace(
                "// HELIO_VIEW_SURFACE_EFFECT",
                "layer_radiance = apply_medium(layer_radiance, in_scatter_share, input.world_position, vec2<i32>(input.clip_position.xy));",
            ) + include_str!("../shaders/medium.wgsl")
        })
        .as_str()
}

/// How the lights' visibility at a layer's fragment is found
/// (`light_visibility`, bind group 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceShadows {
    /// It is not: every light is unoccluded, and there is no group 3.
    None,
    /// From the shadow maps ([`helio_light_api::ForwardShadows`]).
    Maps,
    /// With a ray a light against the frame's meshes
    /// ([`helio_mesh_api::RayOccluders`]).
    Rays,
}

/// Where the layers' indirect light is found (`transparent_surroundings`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurroundingLight {
    /// The open sky's, everywhere.
    Sky,
    /// GI's probes', where they reach; the open sky's beyond them and in a
    /// frame without them.
    Probes,
}

impl SurroundingLight {
    fn wgsl(self) -> &'static str {
        match self {
            Self::Sky => include_str!("../shaders/surroundings_sky.wgsl"),
            Self::Probes => concat!(
                include_str!("../shaders/light_grid.wgsl"),
                "\n",
                include_str!("../shaders/surroundings_probes.wgsl")
            ),
        }
    }
}

/// How a layer finds the medium between the eye and itself (`medium_before`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediumDetail {
    /// From the frame's grid alone, every medium in froxels.
    Grid,
    /// The detailed media (smoke, clouds) from their pictures in front of the
    /// pixel ([`helio_frame_api::media::MediaFront`]).
    Front,
}

impl MediumDetail {
    /// Sampled textures [`Self::Front`] binds beside the grid.
    const FRONT_TEXTURES: u32 = 3;

    fn wgsl(self) -> &'static str {
        match self {
            Self::Grid => include_str!("../shaders/medium_grid.wgsl"),
            Self::Front => include_str!("../shaders/medium_front.wgsl"),
        }
    }
}

/// [`shading_program`] for layers shadowed as `shadows` says, lit as `lamps`
/// says, by the indirect light `surroundings` says and seen through the medium
/// as `medium` says, on a device whose texture table is bound as `binding`: the
/// full lamp model, the probes and the medium's pictures declare what they
/// read, traced shadows the scene they are traced against. `portals`: with
/// what draws through portals.
pub fn shadowed_program(
    shadows: SurfaceShadows,
    lamps: ForwardLampModel,
    surroundings: SurroundingLight,
    medium: MediumDetail,
    portals: bool,
    binding: helio_mats::MaterialBindingConfig,
) -> String {
    let mut program = [
        shading_program(),
        "\n",
        surroundings.wgsl(),
        "\n",
        medium.wgsl(),
    ]
    .concat();
    if lamps == ForwardLampModel::Full {
        program.push_str(include_str!("../shaders/lamps.wgsl"));
    }
    if portals {
        program.push_str(include_str!("../shaders/portals.wgsl"));
    }
    match shadows {
        SurfaceShadows::None | SurfaceShadows::Maps => program,
        SurfaceShadows::Rays => format!(
            "enable wgpu_ray_query;\n//!use light_rays\n{}\n{}",
            program,
            helio_mesh_api::RayOccluders::bindings_wgsl(
                binding,
                helio_mesh_api::OccluderAlpha::ReadersTable,
                helio_light_api::FORWARD_SHADOWS_GROUP,
            ),
        ),
    }
}

/// `light_visibility` traced (`//!use light_visibility`).
const TRACED_VISIBILITY_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use light_visibility",
    "../shaders/traced_visibility.wgsl"
);

/// The snippets [`shadowed_program`] composes with: the meshes' rows, the
/// lights' forward function with its lamps as `lamps` and its visibility as
/// `shadows` says, the frame's BSDF, media and sky, and the fragments a portal
/// shows (all of them without `portals`).
pub fn program_snippets(
    shadows: SurfaceShadows,
    lamps: ForwardLampModel,
    portals: bool,
) -> Vec<helio_core::shader::ShaderSnippet> {
    let mut snippets = vec![
        helio_mesh_api::DRAW_ROWS_SNIPPET,
        helio_mesh_api::SKINNING_SNIPPET,
        helio_portal_api::PORTAL_CHAIN_SNIPPET,
        if portals {
            helio_portal_api::PORTAL_SHOWS_SNIPPET
        } else {
            helio_portal_api::PORTAL_SHOWS_ALL_SNIPPET
        },
        helio_frame_api::rays::stream::SNIPPET,
        helio_light_api::LIGHT_LIST_SNIPPET,
        helio_light_api::LIGHT_ZBINS_SNIPPET,
        helio_light_api::SUN_OCCLUSION_SNIPPET,
        helio_light_api::LIGHT_FORWARD_SNIPPET,
        helio_frame_api::gbuffer::BSDF_SNIPPET,
        helio_frame_api::media::SNIPPET,
        helio_frame_api::lighting::sky::SKY_SNIPPET,
        helio_frame_api::lighting::sky::SKY_TABLE_SNIPPET,
        helio_frame_api::lighting::sky::SURFACE_AMBIENT_SNIPPET,
        helio_frame_api::lighting::sky::SKY_RADIANCE_SNIPPET,
        helio_frame_api::lighting::sky::SURFACE_ENVIRONMENT_SNIPPET,
        // The probes ([`SurroundingLight::Probes`]).
        helio_gi_api::GI_COMMON_SNIPPET,
        helio_gi_api::GI_SAMPLE_SNIPPET,
        // The octahedral normal map the back faces' normals are stored in.
        helio_frame_api::lighting::indirect_occlusion::SNIPPET,
    ];
    snippets.extend(lamps.snippets());
    match shadows {
        SurfaceShadows::None => snippets.push(helio_light_api::LIGHT_UNSHADOWED_SNIPPET),
        SurfaceShadows::Maps => snippets.extend([
            helio_light_api::SHADOW_ATLAS_SNIPPET,
            helio_light_api::SHADOW_LOOKUP_SNIPPET,
            helio_light_api::SHADOW_FILTER_SNIPPET,
            helio_light_api::FORWARD_SHADOWS_SNIPPET,
        ]),
        SurfaceShadows::Rays => {
            snippets.extend(helio_mesh_api::RAY_OCCLUDER_SNIPPETS);
            snippets.extend([
                helio_light_api::LIGHT_RAY_SNIPPET,
                TRACED_VISIBILITY_SNIPPET,
            ]);
        }
    }
    snippets
}

/// How a pass holding `lamps` lights its layers.
fn lamp_model(lamps: &Option<ForwardLamps>) -> ForwardLampModel {
    match lamps {
        Some(_) => ForwardLampModel::Full,
        None => ForwardLampModel::Point,
    }
}

/// The glass a material row (`helio_mats::MaterialRow`'s bytes) describes.
fn row_glass(row: &[u8]) -> Option<helio_mats::MaterialGlass> {
    let row = row.get(..std::mem::size_of::<helio_mats::MaterialRow>())?;
    bytemuck::pod_read_unaligned::<helio_mats::MaterialRow>(row).glass()
}

/// Whether a material row is glass.
fn row_is_glass(row: &[u8]) -> bool {
    row_glass(row).is_some()
}

/// Whether a material row is glass with a volume: only its light crosses a
/// body and leaves it by a back face (`transparent_glass_path`). Thin glass
/// has none to find.
fn row_is_glass_body(row: &[u8]) -> bool {
    row_glass(row).is_some_and(|glass| glass.thickness > 0.0)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TransparentGlobals {
    frame: u32,
    delta_time: f32,
    light_count: u32,
    ambient_intensity: f32,
    ambient_color: [f32; 4],
    screen_width: f32,
    screen_height: f32,
    /// 1: refract the scene behind glass ([`TransparencySettings::refraction`]).
    refraction: u32,
    /// The host-driven frame clock (`PrepareContext::time`): the
    /// shader-graph `time` node.
    time: f32,
    /// The most blur levels the composite has.
    blur_levels: f32,
    /// Rays toward local lights a fragment traces ([`TransparencySettings::shadow_rays`]).
    shadow_rays: u32,
    /// Where the indirect light comes from ([`TransparencySettings::bounced_light`]):
    /// 0 the open sky, 1 the probes at the fragment, 2 the light grid but for glass.
    bounced_light: u32,
    _pad: u32,
}

/// The bind group of the layers' shadows, by [`SurfaceShadows`].
enum ShadowSource {
    Maps(helio_light_api::ForwardShadows),
    Rays(Box<helio_mesh_api::RayOccluders>),
}

impl ShadowSource {
    fn layout(&self) -> &wgpu::BindGroupLayout {
        match self {
            Self::Maps(maps) => maps.layout(),
            Self::Rays(rays) => rays.layout(),
        }
    }

    fn bind_group(&mut self, ctx: &PassContext, ports: &ports::LitIo) -> Option<wgpu::BindGroup> {
        match self {
            Self::Maps(maps) => ports
                .shadow_maps
                .as_ref()
                .map(|ports| maps.bind_group(ctx, ports).clone()),
            Self::Rays(rays) => ports
                .shadow_rays
                .as_ref()
                .map(|ports| rays.bind_group(ctx, ports)),
        }
    }
}

/// A texture binding of `sample_type` and `dimension`, fragment stage.
fn texture_entry(
    binding: u32,
    sample_type: wgpu::TextureSampleType,
    view_dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled: false,
        },
        count: None,
    }
}

/// Where [`ForwardLamps`]' bindings begin in group 0 (`shaders/lamps.wgsl`).
const LAMPS_FIRST_BINDING: u32 = 13;

/// Where the probes' bindings are in group 0 (`shaders/surroundings_probes.wgsl`):
/// their frame, their records, then the light grid.
const PROBES_FIRST_BINDING: u32 = 18;

/// Where the portals' bindings are in group 0 (`shaders/portals.wgsl`): the
/// chains, their stages, the aperture mask.
const PORTALS_FIRST_BINDING: u32 = 22;

/// Where the coordinate spaces are in group 0 (`shaders/transparent.wgsl`).
const SPACES_BINDING: u32 = 21;

/// A uniform of the frame's (its sky, its probes), `size` bytes, at `binding` of group 0.
fn sky_entry(binding: u32, size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(size),
        },
        count: None,
    }
}

type TransparentBindGroup0Key = (
    [wgpu::Buffer; 8],
    [wgpu::TextureView; 4],
    Option<BoundLamps>,
    Option<([wgpu::Buffer; 2], wgpu::TextureView)>,
    Option<([wgpu::Buffer; 2], wgpu::TextureView)>,
);

type TransparentBindGroup1Key = (
    usize,
    Option<wgpu::Buffer>,
    wgpu::TextureView,
    wgpu::Buffer,
    usize,
    u64,
);

pub struct TransparentPass {
    /// Whether the last frame drew a transparent layer.
    drew_layers: bool,
    /// How its materials' specular anti-aliasing widens roughness.
    specular_aa: helio_mats::SpecularAa,
    /// The feedback pass's resolution (`helio_mats::FeedbackLayout`, the table's).
    feedback_layout: helio_mats::FeedbackLayout,
    /// What it declares, by its role and how its layers are lit.
    decls: Vec<PortDecl>,
    io: ports::TransparentIo,
    /// Whether the device has room for the detailed media in front of each
    /// pixel ([`MediumDetail::Front`]).
    front_fits: bool,
    medium_layout: wgpu::BindGroupLayout,
    medium_group: Option<wgpu::BindGroup>,
    medium_key: Option<([wgpu::TextureView; 4], wgpu::Buffer)>,
    medium_fallback: wgpu::TextureView,
    /// No media in front of any pixel: 1x1 of zeros, as [`MediaFront`]'s light
    /// and as its reach.
    ///
    /// [`MediaFront`]: helio_frame_api::media::MediaFront
    no_front: [wgpu::TextureView; 2],
    medium_fallback_parameters: wgpu::Buffer,
    medium_sampler: wgpu::Sampler,
    sky_radiance_sampler: wgpu::Sampler,
    /// Refraction and blur levels ([`TransparencySettings`]).
    settings: TransparencySettings,
    /// The shadows of the surfaces it lights, on a device whose limits have
    /// room for them beside the pass's own bindings; without, they are lit
    /// unshadowed.
    shadows: Option<ShadowSource>,
    /// What its lamps' full evaluation reads, on a device with room for it
    /// beside the shadows; without, each lamp lights as a point.
    lamps: Option<ForwardLamps>,
    /// What the probes' bindings hold while the layers' indirect light is the
    /// open sky's: the group's layout has them whatever the settings say.
    /// `None` where the device has no room for the probes beside the shadows.
    no_probes: Option<[wgpu::Buffer; 2]>,
    /// The aperture mask of a frame without portals; `None` where the device
    /// has no room to draw through them.
    no_portal_mask: Option<wgpu::TextureView>,
    /// The probes' light through the view, for the layers that are no glass
    /// ([`Self::with_light_grid`]).
    light_grid: Option<LightGrid>,
    /// The back faces' depth pipelines (by reversed winding), compiled off
    /// the frame, and their layout (the scene group only).
    /// By (reversed winding, second layer).
    back_pipelines: helio_core::compile::Variants<(bool, bool), helio_core::shader::DeferredRender>,
    back_layout: wgpu::PipelineLayout,
    /// The glass back faces, while the scene has glass bodies.
    glass_back: Option<GlassBack>,
    /// Whether the materials hold a glass body's row.
    glass_bodies: helio_core::SceneBufferLiveness,
    /// Bound as the glass back faces and their normals where there are none:
    /// 1x1, one layer, depth 0 (sky), which reads as "no back face".
    no_glass_back: wgpu::TextureView,
    no_glass_normals: wgpu::TextureView,
    /// [`shadowed_program`] as its layers are shadowed.
    program: String,
    /// The material variants' pipelines, compiled off the frame.
    pipelines: helio_core::compile::Variants<RadiantShaderKey, helio_core::shader::DeferredRender>,
    /// [`TRANSPARENT_PROGRAM`] with the media composite.
    /// The built-in surface templates (classes 0 to 5), as the G-buffer has
    /// them, while no shared registry is given.
    local_templates: helio_mats::RadiantTemplateRegistry,
    /// The materials' opaque registry (`helio_mats::MaterialTemplates::opaque`):
    /// the templates the G-buffer shades with, custom ones included, shared
    /// with the renderer and other passes, never deep-cloned.
    shared_registry: Option<helio_mats::radiant::SharedTemplateRegistry>,
    pipeline_layout: wgpu::PipelineLayout,
    bind_group_layout_0: wgpu::BindGroupLayout,
    /// Rebuilt per-frame in `execute()` — its `instances` source
    /// (`object_batch.instances`) is a `GrowableBuffer` that can reallocate
    /// across frames, so this can't be built once at construction time (see
    /// `bind_group_key`).
    bind_group: Option<wgpu::BindGroup>,
    /// Group 0 for the back faces' pass: the glass back faces it writes are
    /// not bound (the stand-in is).
    back_bind_group: Option<wgpu::BindGroup>,
    /// Group 0 for the second back faces' pass: it reads the first layer and
    /// writes the second (the stand-in bound there).
    back_second_bind_group: Option<wgpu::BindGroup>,
    bind_group_key: Option<TransparentBindGroup0Key>,
    bind_group_layout_1: wgpu::BindGroupLayout,
    bind_group_1: Option<wgpu::BindGroup>,
    /// What the feedback role's group 1 was built from: the material rows' epoch, the
    /// table's version and the frame depth it samples.
    feedback_groups:
        helio_mats::feedback::DepthGroups<(usize, u64), wgpu::TextureView, wgpu::BindGroup>,
    bind_group_1_key: Option<TransparentBindGroup1Key>,
    no_zbins: wgpu::Buffer,
    globals_buf: wgpu::Buffer,
    material_binding: helio_mats::MaterialBindingConfig,
    /// What the pass is for: accumulating the transparent surfaces, or the
    /// texture feedback pass that re-draws them at a reduced resolution to
    /// measure which mip each texture is read at ([`Self::feedback`],
    /// `helio_mats::feedback`). The accumulation records nothing, so it binds
    /// no demand buffer and its fragment stage stays within WebGPU's default of
    /// 8 storage buffers.
    role: helio_mats::ProgramRole,
    stand_in: Option<helio_mats::MaterialStandIn>,
    reactive_mask: bool,
    timing_query: Option<wgpu::QuerySet>,
    draw_slots: helio_mesh_api::DrawSlots,
}

impl TransparentPass {
    /// Build the material pipelines with the host's specular anti-aliasing.
    pub fn with_specular_aa(mut self, specular_aa: helio_mats::SpecularAa) -> Self {
        self.specular_aa = specular_aa;
        self
    }

    /// Shade with the materials' opaque templates as the G-buffer does
    /// (`helio_mats::MaterialTemplates::opaque`), custom ones included.
    pub fn with_template_registry(
        mut self,
        templates: helio_mats::radiant::SharedTemplateRegistry,
    ) -> Self {
        self.shared_registry = Some(templates);
        self
    }

    /// Refract, blur through glass and take the indirect light as `settings` say.
    pub fn with_settings(mut self, settings: TransparencySettings) -> Self {
        self.settings = settings;
        self.compose_program();
        self.redeclare();
        self
    }

    /// The feedback pass's layout (`helio_mats::FeedbackLayout`).
    pub fn with_feedback_layout(mut self, layout: helio_mats::FeedbackLayout) -> Self {
        self.feedback_layout = layout;
        self
    }

    pub fn new(device: &wgpu::Device, _surface_format: wgpu::TextureFormat) -> Self {
        Self::build(device, helio_mats::ProgramRole::Shading)
    }

    /// The texture feedback pass of the transparent surfaces
    /// (`helio_mats::feedback`): the same culled transparent draws and material
    /// programs, drawn at a reduced resolution into no target, noting the
    /// textures their materials read where they are in front of the frame's
    /// opaque depth.
    pub fn feedback(device: &wgpu::Device) -> Self {
        Self::build(device, helio_mats::ProgramRole::Feedback)
    }

    fn build(device: &wgpu::Device, role: helio_mats::ProgramRole) -> Self {
        let material_binding = helio_mats::MaterialBindingConfig::for_device(device);
        let globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Transparent Globals"),
            size: std::mem::size_of::<TransparentGlobals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let lamps = (role == helio_mats::ProgramRole::Shading && Self::lamps_fit(device))
            .then(ForwardLamps::default);
        let lamp_model = lamp_model(&lamps);
        let mut scene_entries = vec![
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            sky_entry(5, helio_frame_api::lighting::sky::SKY_FRAME_BYTES),
            sky_entry(6, helio_frame_api::lighting::sky::SKY_TABLE_BYTES),
            texture_entry(
                7,
                wgpu::TextureSampleType::Float { filterable: true },
                wgpu::TextureViewDimension::D3,
            ),
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            texture_entry(
                9,
                wgpu::TextureSampleType::Depth,
                wgpu::TextureViewDimension::D2,
            ),
            texture_entry(
                10,
                wgpu::TextureSampleType::Depth,
                wgpu::TextureViewDimension::D2Array,
            ),
            texture_entry(
                11,
                wgpu::TextureSampleType::Uint,
                wgpu::TextureViewDimension::D2Array,
            ),
            // Terrain sun-occlusion clipmap frame uniform (`//!use sun_occlusion`).
            sky_entry(12, helio_light_api::SUN_OCCLUSION_FRAME_BYTES),
            wgpu::BindGroupLayoutEntry {
                binding: SPACES_BINDING,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ];
        if lamps.is_some() {
            scene_entries.extend(ForwardLamps::layout_entries(LAMPS_FIRST_BINDING));
        }
        let no_probes = (role == helio_mats::ProgramRole::Shading && Self::probes_fit(device))
            .then(|| {
                [
                    (helio_gi_api::FRAME_BYTES, wgpu::BufferUsages::UNIFORM),
                    (4, wgpu::BufferUsages::STORAGE),
                ]
                .map(|(size, usage)| {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("Transparent: no probes"),
                        size,
                        usage,
                        mapped_at_creation: false,
                    })
                })
            });
        if no_probes.is_some() {
            scene_entries.extend([
                sky_entry(PROBES_FIRST_BINDING, helio_gi_api::FRAME_BYTES),
                wgpu::BindGroupLayoutEntry {
                    binding: PROBES_FIRST_BINDING + 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: PROBES_FIRST_BINDING + 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
            ]);
        }
        let no_portal_mask =
            Self::portals_fit(device).then(|| helio_portal_api::empty_aperture_mask(device));
        if no_portal_mask.is_some() {
            let rows = |binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };
            scene_entries.extend([
                rows(PORTALS_FIRST_BINDING),
                rows(PORTALS_FIRST_BINDING + 1),
                texture_entry(
                    PORTALS_FIRST_BINDING + 2,
                    wgpu::TextureSampleType::Uint,
                    wgpu::TextureViewDimension::D2,
                ),
            ]);
        }
        let bgl_0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Transparent BGL 0"),
            entries: &scene_entries,
        });
        let back_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Transparent back faces PL"),
            bind_group_layouts: &[Some(&bgl_0)],
            immediate_size: 0,
        });
        let [no_glass_back, no_glass_normals] =
            [wgpu::TextureFormat::Depth32Float, GLASS_NORMAL_FORMAT].map(|format| {
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("Transparent: no glass back faces"),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                });
                array_view(&texture, 0, 1)
            });
        let sky_radiance_sampler = helio_frame_api::lighting::sky::sky_radiance_sampler(device);
        let mut material_entries = vec![
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // Terrain sun-occlusion clipmap (`//!use sun_occlusion`).
            texture_entry(
                2,
                wgpu::TextureSampleType::Float { filterable: false },
                wgpu::TextureViewDimension::D2,
            ),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // Binding 4 is unused (`sun_occlusion_frame` uniform lives in group 0
            // because group 1 holds the bindless texture array).
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // Material texture metadata table (`material_textures` in WGSL).
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ];
        let feedback = role == helio_mats::ProgramRole::Feedback;
        if feedback {
            // The feedback pass lights nothing: it keeps the material rows and
            // texture metadata (bindings 5 and 6) and drops the lights, cluster
            // lists and transforms, so its fragment stage binds a few storage
            // buffers (binding numbers need not be contiguous).
            material_entries.retain(|entry| entry.binding >= 5);
        }
        material_binding.append_layout_entries(
            &mut material_entries,
            7,
            wgpu::ShaderStages::FRAGMENT,
        );
        if feedback {
            // The demand buffer and the guard's inputs: only the feedback pass
            // records.
            material_binding.append_feedback_layout_entries(
                &mut material_entries,
                7,
                wgpu::ShaderStages::FRAGMENT,
            );
        }
        let bgl_1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Transparent BGL 1"),
            entries: &material_entries,
        });

        let medium_layout = Self::medium_layout(device, MediumDetail::Grid);
        let medium_fallback = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Transparent neutral medium"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
        let no_front = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Transparent no media in front"),
            size: wgpu::Extent3d::default(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let no_front = [
            wgpu::TextureViewDimension::D2Array,
            wgpu::TextureViewDimension::D2,
        ]
        .map(|dimension| {
            no_front.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(dimension),
                ..Default::default()
            })
        });
        let medium_fallback_parameters = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Transparent neutral medium parameters"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let medium_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Transparent medium sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let shadows = (!feedback && Self::shadows_fit(device)).then(|| {
            ShadowSource::Maps(helio_light_api::ForwardShadows::new(
                device,
                helio_light_api::ShadowSettings::default().quality,
            ))
        });
        let pipeline_layout = Self::pipeline_layout(
            device,
            &bgl_0,
            &bgl_1,
            (!feedback).then_some(&medium_layout),
            shadows.as_ref(),
        );

        let no_zbins = helio_light_api::zbin_stand_in(device);
        let front_fits = role == helio_mats::ProgramRole::Shading && Self::front_fits(device);
        let (decls, io) = ports::declare(
            role,
            ports::Shape {
                lamps: false,
                probes: false,
                front: false,
                maps: false,
                rays: false,
                reactive: false,
                portals: false,
            },
        );

        let mut pass = Self {
            drew_layers: false,
            decls,
            io,
            front_fits,
            sky_radiance_sampler,
            settings: TransparencySettings::default(),
            back_pipelines: Default::default(),
            back_layout,
            glass_back: None,
            glass_bodies: helio_core::SceneBufferLiveness::with_row_predicate(row_is_glass_body),
            no_glass_back,
            no_glass_normals,
            shadows,
            lamps,
            no_probes,
            light_grid: None,
            medium_layout,
            medium_group: None,
            medium_key: None,
            medium_fallback,
            no_front,
            medium_fallback_parameters,
            medium_sampler,
            specular_aa: Default::default(),
            feedback_layout: Default::default(),
            pipelines: Default::default(),
            // Traced shadows recompose it (`Self::set_shadows`).
            program: shadowed_program(
                SurfaceShadows::Maps,
                lamp_model,
                // The default settings'; `with_settings` composes it again.
                SurroundingLight::Sky,
                MediumDetail::Grid,
                no_portal_mask.is_some(),
                material_binding,
            ),
            no_portal_mask,
            local_templates: helio_mats::RadiantTemplateRegistry::new(),
            shared_registry: None,
            pipeline_layout,
            bind_group_layout_0: bgl_0,
            bind_group: None,
            back_bind_group: None,
            back_second_bind_group: None,
            bind_group_key: None,
            bind_group_layout_1: bgl_1,
            bind_group_1: None,
            bind_group_1_key: None,
            no_zbins,
            feedback_groups: Default::default(),
            globals_buf,
            material_binding,
            role,
            stand_in: None,
            reactive_mask: false,
            timing_query: None,
            draw_slots: Default::default(),
        };
        if role == helio_mats::ProgramRole::Shading {
            pass.medium_layout = Self::medium_layout(device, pass.medium_detail());
            pass.compose(device);
        }
        pass.redeclare();
        pass
    }

    /// Declares the ports of what the pass is now built to read and draw.
    fn redeclare(&mut self) {
        let (maps, rays) = ports::Shape::shadows(self.surface_shadows());
        let (decls, io) = ports::declare(
            self.role,
            ports::Shape {
                lamps: self.lamps.is_some(),
                probes: self.surrounding_light() == SurroundingLight::Probes,
                front: self.front_fits,
                maps,
                rays,
                reactive: self.reactive_mask,
                portals: self.no_portal_mask.is_some(),
            },
        );
        self.decls = decls;
        self.io = io;
    }

    /// Storage buffers its shading fragment stage binds without shadows: the
    /// cameras, the lights and their two tile lists, and the materials' rows,
    /// texture metadata, texture entries and graph texture lists.
    const FRAGMENT_STORAGE_BUFFERS: u32 = 8;

    /// Sampled textures its shading fragment stage binds beside its shadows
    /// and lamps on `device`: the material table's, where it is no binding
    /// array (there it fills them up to the reserve it leaves its readers),
    /// and the medium's volume, the sky's radiance, the frame's depth, the
    /// glass back faces (depth and normals) and the terrain sun occlusion map.
    fn sampled_textures(device: &wgpu::Device) -> u32 {
        let materials = helio_mats::MaterialBindingConfig::for_device(device);
        let table = if materials.uses_binding_arrays() {
            0
        } else {
            materials.max_textures as u32
        };
        table + 6
    }

    /// Whether `device` has room for the surfaces' shadows beside the pass's
    /// own bindings.
    fn shadows_fit(device: &wgpu::Device) -> bool {
        helio_light_api::ForwardShadows::fits(
            &device.limits(),
            Self::FRAGMENT_STORAGE_BUFFERS,
            Self::sampled_textures(device),
        )
    }

    /// Whether `device` has room for the lamps' full evaluation beside the
    /// pass's own bindings and its shadows, which come first.
    fn lamps_fit(device: &wgpu::Device) -> bool {
        device.limits().max_sampled_textures_per_shader_stage
            >= Self::sampled_textures(device)
                + helio_light_api::ForwardShadows::SAMPLED_TEXTURES
                + ForwardLamps::SAMPLED_TEXTURES
    }

    /// Whether `device` has room for the probes' records and the light grid
    /// beside the pass's own bindings, its shadows' (a ray's, where it can
    /// trace them) and its lamps', which come first.
    fn probes_fit(device: &wgpu::Device) -> bool {
        let shadows = if helio_mesh_api::ray_queries_supported(device) {
            helio_mesh_api::RayOccluders::STORAGE_BUFFERS
        } else {
            helio_light_api::ForwardShadows::STORAGE_BUFFERS
        };
        device.limits().max_storage_buffers_per_shader_stage
            >= Self::FRAGMENT_STORAGE_BUFFERS + shadows + 1
            && device.limits().max_sampled_textures_per_shader_stage
                >= Self::sampled_textures(device)
                    + helio_light_api::ForwardShadows::SAMPLED_TEXTURES
                    + ForwardLamps::SAMPLED_TEXTURES
                    + 1
    }

    /// Whether `device` has room for the media in front of each pixel beside
    /// all of that.
    fn front_fits(device: &wgpu::Device) -> bool {
        device.limits().max_sampled_textures_per_shader_stage
            >= Self::sampled_textures(device)
                + helio_light_api::ForwardShadows::SAMPLED_TEXTURES
                + ForwardLamps::SAMPLED_TEXTURES
                // The light grid, where the probes are bound too.
                + 1
                + MediumDetail::FRONT_TEXTURES
    }

    /// Whether `device` has room for what draws the layers through portals
    /// beside all of that; without, they are drawn in the frame's own view
    /// alone.
    fn portals_fit(device: &wgpu::Device) -> bool {
        let limits = device.limits();
        let shadows = if helio_mesh_api::ray_queries_supported(device) {
            helio_mesh_api::RayOccluders::STORAGE_BUFFERS
        } else {
            helio_light_api::ForwardShadows::STORAGE_BUFFERS
        };
        limits.max_storage_buffers_per_shader_stage
            >= Self::FRAGMENT_STORAGE_BUFFERS
                + shadows
                // The probes' records.
                + 1
                + helio_portal_api::SHOWS_STORAGE_BUFFERS
            && limits.max_sampled_textures_per_shader_stage
                >= Self::sampled_textures(device)
                    + helio_light_api::ForwardShadows::SAMPLED_TEXTURES
                    + ForwardLamps::SAMPLED_TEXTURES
                    + 1
                    + MediumDetail::FRONT_TEXTURES
                    + helio_portal_api::SHOWS_SAMPLED_TEXTURES
    }

    fn medium_layout(device: &wgpu::Device, medium: MediumDetail) -> wgpu::BindGroupLayout {
        use wgpu::TextureViewDimension::{D2Array, D2, D3};
        let filtered = wgpu::TextureSampleType::Float { filterable: true };
        let texel = wgpu::TextureSampleType::Float { filterable: false };
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let mut entries = vec![
            texture_entry(0, filtered, D3),
            entry(
                1,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            ),
            entry(
                2,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ),
        ];
        if medium == MediumDetail::Front {
            entries.extend([
                texture_entry(3, filtered, D3),
                texture_entry(4, texel, D2Array),
                texture_entry(5, texel, D2),
            ]);
        }
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Transparent medium BGL"),
            entries: &entries,
        })
    }

    fn pipeline_layout(
        device: &wgpu::Device,
        scene: &wgpu::BindGroupLayout,
        materials: &wgpu::BindGroupLayout,
        medium: Option<&wgpu::BindGroupLayout>,
        shadows: Option<&ShadowSource>,
    ) -> wgpu::PipelineLayout {
        let mut groups = vec![Some(scene), Some(materials), medium];
        groups.extend(shadows.map(|shadows| Some(shadows.layout())));
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Transparent PL"),
            bind_group_layouts: &groups,
            immediate_size: 0,
        })
    }

    /// Filter the surfaces' shadows as `quality` asks, where the device has
    /// room for them.
    pub fn with_shadow_quality(
        mut self,
        device: &wgpu::Device,
        quality: helio_light_api::ShadowQuality,
    ) -> Self {
        if self.shadows.is_some() {
            let maps = helio_light_api::ForwardShadows::new(device, quality);
            self.set_shadows(device, ShadowSource::Maps(maps));
        }
        self
    }

    /// Trace the surfaces' shadows, a ray a light, instead of reading shadow
    /// maps: for a graph that draws none (`helio_light_api::shadows_traced`).
    /// The device has ray queries.
    pub fn with_traced_shadows(mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let rays = helio_mesh_api::RayOccluders::new(
            device,
            queue,
            wgpu::ShaderStages::FRAGMENT,
            helio_mesh_api::OccluderAlpha::ReadersTable,
        );
        self.set_shadows(device, ShadowSource::Rays(Box::new(rays)));
        self
    }

    fn set_shadows(&mut self, device: &wgpu::Device, shadows: ShadowSource) {
        self.shadows = Some(shadows);
        self.compose(device);
        self.redeclare();
    }

    /// The program and its layout, by how its layers are lit, shadowed and
    /// seen through the medium.
    fn compose(&mut self, device: &wgpu::Device) {
        self.pipeline_layout = Self::pipeline_layout(
            device,
            &self.bind_group_layout_0,
            &self.bind_group_layout_1,
            Some(&self.medium_layout),
            self.shadows.as_ref(),
        );
        self.compose_program();
    }

    fn compose_program(&mut self) {
        self.program = shadowed_program(
            self.surface_shadows(),
            self.lamp_model(),
            self.surrounding_light(),
            self.medium_detail(),
            self.no_portal_mask.is_some(),
            self.material_binding,
        );
    }

    /// Light its layers with the graph's profiles and media, where the device
    /// has room for them.
    pub fn with_lamps(mut self, lamps: ForwardLamps) -> Self {
        if let Some(own) = &mut self.lamps {
            *own = lamps;
        }
        self
    }

    /// How its layers are lit.
    pub fn lamp_model(&self) -> ForwardLampModel {
        lamp_model(&self.lamps)
    }

    /// Where its layers' indirect light comes from.
    pub fn surrounding_light(&self) -> SurroundingLight {
        if self.settings.bounced_light && self.no_probes.is_some() {
            SurroundingLight::Probes
        } else {
            SurroundingLight::Sky
        }
    }

    /// Reads the probes for all layers but glass once a cell of a grid of the
    /// view, not at every fragment, where its layers take the probes' light at
    /// all ([`Self::with_settings`], which comes first).
    pub fn with_light_grid(mut self, device: &wgpu::Device) -> Self {
        self.light_grid =
            (self.surrounding_light() == SurroundingLight::Probes).then(|| LightGrid::new(device));
        self
    }

    /// How its layers are shadowed.
    pub fn surface_shadows(&self) -> SurfaceShadows {
        match &self.shadows {
            None => SurfaceShadows::None,
            Some(ShadowSource::Maps(_)) => SurfaceShadows::Maps,
            Some(ShadowSource::Rays(_)) => SurfaceShadows::Rays,
        }
    }

    /// How its layers find the medium in front of them.
    pub fn medium_detail(&self) -> MediumDetail {
        if self.front_fits {
            MediumDetail::Front
        } else {
            MediumDetail::Grid
        }
    }

    /// Publish R8 transparency coverage for temporal AA. Custom templates can
    /// opt in with HELIO_TRANSPARENT_REACTIVITY and a vec4 alpha at location 2.
    pub fn with_reactive_mask(mut self) -> Self {
        self.reactive_mask = true;
        self.redeclare();
        self
    }

    /// Optional GPU timestamps around the transparent render pass.
    pub fn enable_timing(&mut self, device: &wgpu::Device) -> bool {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return false;
        }
        self.timing_query = Some(device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("Transparent pass timings"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        }));
        true
    }

    pub fn timing_query(&self) -> Option<&wgpu::QuerySet> {
        self.timing_query.as_ref()
    }
}

/// The opaque scene's blur levels rough glass reads (`background_blur.wgsl`):
/// half the frame's resolution, then halvings, each a 4x4 average of the
/// level above.
struct BlurLevels {
    /// Kept alive for its views.
    _texture: wgpu::Texture,
    /// One view a level, the target that level is drawn into.
    levels: Vec<wgpu::TextureView>,
    /// Every level, as the composite samples them.
    all: wgpu::TextureView,
    /// The bind group drawing level `i + 1` from level `i`.
    from_level: Vec<wgpu::BindGroup>,
    size: [u32; 2],
}

/// Resolves the transparent layers into the colour chain
/// (`oit_composite.wgsl`): the opaque scene behind, refracted and blurred
/// where glass is, times the layers' coloured transmittance, plus their
/// radiance. While the scene has glass and the blur levels are on it first
/// draws the opaque scene's blur levels (pass-owned, freed when the glass
/// goes). The layer targets are graph-owned and therefore resize and alias
/// with the frame like every other transient render resource.
pub struct TransparentCompositePass {
    decls: Vec<PortDecl>,
    io: CompositePorts,
    pipeline: helio_core::shader::DeferredRender,
    layout: wgpu::BindGroupLayout,
    bindings: Option<([wgpu::TextureView; 5], wgpu::Buffer, wgpu::BindGroup)>,
    sampler: wgpu::Sampler,
    blur_pipeline: helio_core::shader::DeferredRender,
    blur_layout: wgpu::BindGroupLayout,
    /// Most levels ([`TransparencySettings::blur_levels`]); 0: none.
    blur_levels: u32,
    levels: Option<BlurLevels>,
    /// The bind group drawing the first level from the scene colour, with the
    /// view it reads.
    first_level: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    /// Bound while there are no blur levels: one texel, which the composite
    /// does not read.
    no_background: wgpu::TextureView,
    /// Whether the scene's materials hold glass (a row with
    /// `FLAG_SPECULAR_TRANSMISSION`), read back only when they change.
    glass: helio_core::SceneBufferLiveness,
}

impl TransparentCompositePass {
    /// Composites into a colour of `format`.
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let float = |filterable| wgpu::TextureSampleType::Float { filterable };
        let d2 = wgpu::TextureViewDimension::D2;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Transparent OIT Composite BGL"),
            entries: &[
                texture_entry(0, float(true), d2),
                texture_entry(1, float(false), d2),
                texture_entry(2, float(false), d2),
                texture_entry(3, float(false), d2),
                texture_entry(4, float(true), d2),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let blur_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Transparent background blur BGL"),
            entries: &[
                texture_entry(0, float(true), d2),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let fullscreen = |label: &'static str,
                          source: &'static str,
                          layout: &wgpu::BindGroupLayout,
                          format: wgpu::TextureFormat| {
            let module = helio_core::shader::module(device, label, source);
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            helio_core::shader::create_render_pipeline_deferred(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs_main"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        let pipeline = fullscreen(
            "Transparent OIT Composite",
            include_str!("../shaders/oit_composite.wgsl"),
            &layout,
            format,
        );
        let blur_pipeline = fullscreen(
            "Transparent background blur",
            include_str!("../shaders/background_blur.wgsl"),
            &blur_layout,
            BLUR_FORMAT,
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Transparent composite linear clamp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let no_background = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Transparent: no blur levels"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: BLUR_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
        let (decls, io) = CompositePorts::declared(Vec::new());
        Self {
            decls,
            io,
            pipeline,
            layout,
            bindings: None,
            sampler,
            blur_pipeline,
            blur_layout,
            blur_levels: TransparencySettings::default().blur_levels,
            levels: None,
            first_level: None,
            no_background,
            glass: helio_core::SceneBufferLiveness::with_row_predicate(row_is_glass),
        }
    }

    /// Blur rough glass with `settings`' levels (0: none, no copy made).
    pub fn with_settings(mut self, settings: TransparencySettings) -> Self {
        self.blur_levels = settings.blur_levels;
        self
    }

    /// The blur levels for a frame of `width` x `height`, made or remade.
    fn levels_for(&mut self, device: &wgpu::Device, width: u32, height: u32) -> &BlurLevels {
        let size = [(width / 2).max(1), (height / 2).max(1)];
        let count = self
            .blur_levels
            .min(32 - size[0].min(size[1]).leading_zeros())
            .max(1);
        let stale = self
            .levels
            .as_ref()
            .is_none_or(|levels| levels.size != size || levels.levels.len() as u32 != count);
        if stale {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Transparent background blur levels"),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: count,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: BLUR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let levels: Vec<_> = (0..count)
                .map(|level| {
                    texture.create_view(&wgpu::TextureViewDescriptor {
                        label: Some("Transparent background blur level"),
                        base_mip_level: level,
                        mip_level_count: Some(1),
                        ..Default::default()
                    })
                })
                .collect();
            let from_level = levels[..levels.len() - 1]
                .iter()
                .map(|source| self.blur_group(device, source))
                .collect();
            self.levels = Some(BlurLevels {
                all: texture.create_view(&Default::default()),
                _texture: texture,
                levels,
                from_level,
                size,
            });
            self.bindings = None;
        }
        self.levels.as_ref().expect("made above")
    }

    fn blur_group(&self, device: &wgpu::Device, source: &wgpu::TextureView) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Transparent background blur BG"),
            layout: &self.blur_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }
}

/// The blur levels' format: scene-linear colour, filterable and renderable
/// everywhere.
const BLUR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// A colour attachment of `view` cleared to transparent.
fn cleared(view: &wgpu::TextureView) -> [Option<wgpu::RenderPassColorAttachment<'_>>; 1] {
    [Some(wgpu::RenderPassColorAttachment {
        view,
        resolve_target: None,
        depth_slice: None,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
            store: wgpu::StoreOp::Store,
        },
    })]
}

impl RenderPass for TransparentCompositePass {
    fn name(&self) -> &'static str {
        "TransparentCompositePass"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.glass
            .update(ctx.device, ctx.queue, ctx.ports.rows(self.io.materials));
        Ok(())
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        _ctx: &DescriptorContext<'a>,
        _storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        // It opens its own passes: the blur levels, then the composite.
        None
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        // Without the layers (the accumulation is off) the colour passes on.
        if !ctx.written(self.io.accumulation) {
            ctx.forward(self.io.out, self.io.color);
            return Ok(());
        }
        let scene = ctx.view(self.io.color);
        let accumulation = ctx.view(self.io.accumulation);
        let transmittance = ctx.view(self.io.transmittance);
        let refraction = ctx.view(self.io.refraction);
        let output = ctx.view(self.io.out);

        // The blur levels, while the scene has glass to blur behind.
        let glass = ctx
            .rows(self.io.materials)
            .is_some_and(|materials| self.glass.maybe_live(&materials));
        if self.blur_levels == 0 || !glass {
            if self.levels.take().is_some() {
                self.bindings = None;
                self.first_level = None;
            }
        } else {
            let device = ctx.device.clone();
            self.levels_for(&device, ctx.width, ctx.height);
            if self.first_level.as_ref().map(|(view, _)| view) != Some(&scene) {
                let group = self.blur_group(&device, &scene);
                self.first_level = Some((scene.clone(), group));
            }
            let levels = self.levels.as_ref().expect("made above");
            for (index, target) in levels.levels.iter().enumerate() {
                let group = if index == 0 {
                    &self.first_level.as_ref().expect("made above").1
                } else {
                    &levels.from_level[index - 1]
                };
                let attachments = cleared(target);
                let descriptor = wgpu::RenderPassDescriptor {
                    label: Some("Transparent background blur level"),
                    color_attachments: &attachments,
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                };
                let mut pass = ctx.begin_render_pass(&descriptor);
                pass.set_pipeline(&self.blur_pipeline);
                pass.set_bind_group(0, group, &[]);
                pass.draw(0..3, 0..1);
            }
        }

        let background = self
            .levels
            .as_ref()
            .map_or_else(|| self.no_background.clone(), |levels| levels.all.clone());
        let views = [scene, accumulation, transmittance, refraction, background];
        if self
            .bindings
            .as_ref()
            .is_none_or(|(old, camera, _)| *old != views || camera != ctx.camera)
        {
            let mut entries: Vec<_> = views
                .iter()
                .enumerate()
                .map(|(binding, view)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: wgpu::BindingResource::TextureView(view),
                })
                .collect();
            entries.push(wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::Sampler(&self.sampler),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 6,
                resource: ctx.camera.as_entire_binding(),
            });
            self.bindings = Some((
                views.clone(),
                ctx.camera.clone(),
                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Transparent OIT Composite BG"),
                    layout: &self.layout,
                    entries: &entries,
                }),
            ));
        }
        let attachments = cleared(&output);
        let descriptor = wgpu::RenderPassDescriptor {
            label: Some("Transparent OIT Composite"),
            color_attachments: &attachments,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        };
        let group = self.bindings.as_ref().expect("made above").2.clone();
        let mut pass = ctx.begin_render_pass(&descriptor);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }
}

impl RenderPass for TransparentPass {
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn declare_frame_demands(&mut self, _ctx: &PrepareContext, demands: &mut Demands<'_>) {
        // Transparent surfaces are shadowed by the maps, unless traced.
        let maps = self.io.lit.and_then(|lit| lit.shadow_maps);
        if let (true, Some(maps)) = (self.drew_layers, maps) {
            maps.demand(demands);
        }
    }

    /// The material variants on the screen, before the graph is.
    fn prewarm(&mut self, device: &wgpu::Device, drawing: &dyn RenderPass) {
        let Some(drawing) = drawing.as_any().downcast_ref::<Self>() else {
            return;
        };
        for key in drawing.pipelines.in_use() {
            self.request_pipeline(device, key);
        }
        if !drawing.back_pipelines.in_use().is_empty() {
            self.request_back_face_pipelines(device);
        }
    }

    fn prewarmed(&self, wait: bool) -> Result<bool, String> {
        Ok(self.pipelines.settled(wait)? && self.back_pipelines.settled(wait)?)
    }

    /// A material variant or a back-face pipeline compiles off the frame.
    fn needs_frame(&self) -> bool {
        self.pipelines
            .compiles()
            .any(|compile| compile.is_pending())
            || self
                .back_pipelines
                .compiles()
                .any(|compile| compile.is_pending())
    }

    fn name(&self) -> &'static str {
        match self.role {
            helio_mats::ProgramRole::Shading => "TransparentPass",
            helio_mats::ProgramRole::Feedback => "TransparentFeedbackPass",
        }
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        if self.role == helio_mats::ProgramRole::Shading {
            // Read back only when the material rows change.
            self.glass_bodies.update(
                ctx.device,
                ctx.queue,
                ctx.ports.rows(self.io.scene.materials),
            );
        }
        // The environment's ambient, as the opaque lighting takes it. The
        // feedback pass lights nothing and only reads the frame's values.
        let environment = self.io.lit.map(|lit| ctx.ports.value(lit.environment));
        let (ambient_color, ambient_intensity) = environment
            .map_or(([0.0; 3], 0.0), |environment| {
                (environment.ambient_color, environment.ambient_intensity)
            });
        let light_count = self
            .io
            .lit
            .and_then(|lit| ctx.ports.rows(lit.lights))
            .map_or(0, |lights| lights.row_capacity());
        ctx.write_buffer(
            &self.globals_buf,
            0,
            bytemuck::bytes_of(&TransparentGlobals {
                frame: ctx.frame_num as u32,
                delta_time: 0.0,
                light_count,
                ambient_intensity,
                ambient_color: [ambient_color[0], ambient_color[1], ambient_color[2], 1.0],
                screen_width: ctx.width as f32,
                screen_height: ctx.height as f32,
                refraction: u32::from(self.settings.refraction),
                time: ctx.time,
                blur_levels: self.settings.blur_levels as f32,
                shadow_rays: self.settings.shadow_rays,
                bounced_light: match (self.surrounding_light(), &self.light_grid) {
                    (SurroundingLight::Sky, _) => 0,
                    (SurroundingLight::Probes, None) => 1,
                    (SurroundingLight::Probes, Some(_)) => 2,
                },
                _pad: 0,
            }),
        );
        Ok(())
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        ctx: &DescriptorContext<'a>,
        _storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        if self.role == helio_mats::ProgramRole::Feedback {
            // A render the pass does not run in opens no render pass at all.
            if helio_mats::feedback::skips(
                ctx.ports.texture(self.io.depth),
                ctx.ports.try_value(self.io.scene.material_table).as_deref(),
            ) {
                return None;
            }
            // No target: the frame's depth, read-only (the pass samples it as its
            // guard), is the one attachment a pass needs.
            return Some(wgpu::RenderPassDescriptor {
                label: Some("Transparent Feedback"),
                color_attachments: &[],
                depth_stencil_attachment: Some(helio_mats::feedback::depth_attachment(
                    ctx.ports.view(self.io.depth),
                )),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        // The shading pass opens its own passes (the back faces, then the
        // layers: `execute`).
        None
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if !self.scene_has_glass_bodies(ctx) {
            self.release_glass_back();
        }
        let drew = self.record(ctx)?;
        self.drew_layers = drew;
        if !drew && self.role == helio_mats::ProgramRole::Shading {
            // Nothing transparent this frame: the composite still reads the
            // layers, cleared.
            let targets = self.layer_targets(ctx);
            let loads = targets.iter().map(|targets| targets.attachments());
            let Some(attachments) = loads.into_iter().next() else {
                return Ok(());
            };
            let depth = ctx.view(self.io.depth);
            let descriptor =
                Self::layers_descriptor(&attachments, &depth, self.timing_query.as_ref());
            drop(ctx.begin_render_pass(&descriptor));
        }
        Ok(())
    }
}

/// This frame's views of the layer targets (`OIT_*`, the reactive mask).
struct LayerTargets {
    accumulation: wgpu::TextureView,
    transmittance: wgpu::TextureView,
    refraction: wgpu::TextureView,
    /// The mask and whether this pass clears it (its first writer).
    reactive: Option<(wgpu::TextureView, wgpu::LoadOp<wgpu::Color>)>,
}

impl LayerTargets {
    /// The layers' attachments, cleared: no radiance, the scene behind kept
    /// whole, no refraction, no coverage.
    fn attachments(&self) -> Vec<Option<wgpu::RenderPassColorAttachment<'_>>> {
        let attachment = |view, load| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                },
            })
        };
        let clear = wgpu::LoadOp::Clear;
        let mut attachments = vec![
            attachment(&self.accumulation, clear(wgpu::Color::TRANSPARENT)),
            attachment(&self.transmittance, clear(wgpu::Color::WHITE)),
            attachment(&self.refraction, clear(wgpu::Color::TRANSPARENT)),
        ];
        if let Some((reactive, load)) = &self.reactive {
            attachments.push(attachment(reactive, *load));
        }
        attachments
    }
}

impl TransparentPass {
    /// The layer targets; `None` in the feedback pass, which draws none.
    fn layer_targets(&self, ctx: &PassContext) -> Option<LayerTargets> {
        let targets = self.io.lit?.targets;
        Some(LayerTargets {
            accumulation: ctx.view(targets.accumulation),
            transmittance: ctx.view(targets.transmittance),
            refraction: ctx.view(targets.refraction),
            reactive: targets
                .reactive
                .map(|mask| (ctx.view(mask), ctx.load_op(mask, wgpu::Color::TRANSPARENT))),
        })
    }

    /// The layers' pass over `attachments`: the frame's depth attached
    /// read-only (the layers test against it, glass samples it).
    fn layers_descriptor<'a>(
        attachments: &'a [Option<wgpu::RenderPassColorAttachment<'a>>],
        depth: &'a wgpu::TextureView,
        timing: Option<&'a wgpu::QuerySet>,
    ) -> wgpu::RenderPassDescriptor<'a> {
        wgpu::RenderPassDescriptor {
            label: Some("Transparent"),
            color_attachments: attachments,
            depth_stencil_attachment: Some(helio_mats::feedback::depth_attachment(depth)),
            timestamp_writes: timing.map(|query| wgpu::RenderPassTimestampWrites {
                query_set: query,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            }),
            occlusion_query_set: None,
            multiview_mask: None,
        }
    }

    /// Whether the scene's materials hold glass bodies: scene content, not what is
    /// on screen. The last read-back answer while a changed table's is on its
    /// way, and no before the first, so a scene without them never allocates;
    /// one that appears is drawn unmeasured (no back face) for those frames.
    fn scene_has_glass_bodies(&self, ctx: &PassContext) -> bool {
        ctx.rows(self.io.scene.materials)
            .and_then(|materials| {
                self.glass_bodies
                    .answer(&materials)
                    .or_else(|| self.glass_bodies.last_answer())
            })
            .unwrap_or(false)
    }

    /// The glass back faces at `size`, made or remade.
    fn glass_back_for(&mut self, device: &wgpu::Device, size: [u32; 2]) {
        let layers = if self.settings.concave_glass { 2 } else { 1 };
        if self
            .glass_back
            .as_ref()
            .is_none_or(|back| back.size != size || back.layers.len() != layers)
        {
            self.release_glass_back();
            self.glass_back = Some(GlassBack::new(device, size, layers as u32));
        }
    }

    /// Frees the glass back faces, with the bind groups that hold their views.
    fn release_glass_back(&mut self) {
        if self.glass_back.take().is_some() {
            self.bind_group = None;
            self.back_bind_group = None;
            self.back_second_bind_group = None;
            self.bind_group_key = None;
        }
    }

    /// Starts compiling the back-face pipelines (one a winding: `reversed`
    /// for mirrored instances): the program's vertex stage, the back face's
    /// depth and normal, front faces culled, the nearest back face kept.
    fn request_back_face_pipelines(&mut self, device: &wgpu::Device) {
        let layers: &[bool] = if self.settings.concave_glass {
            &[false, true]
        } else {
            &[false]
        };
        for (reversed, second) in [false, true]
            .into_iter()
            .flat_map(|r| layers.iter().map(move |s| (r, *s)))
        {
            if self.back_pipelines.contains(&(reversed, second)) {
                continue;
            }
            let layout = self.back_layout.clone();
            let portals = self.no_portal_mask.is_some();
            let material_binding = helio_mats::MaterialBindingConfig::for_device(device);
            let template = self
                .local_templates
                .get(0)
                .expect("the default surface template (class 0)")
                .clone();
            self.back_pipelines.get(
                device,
                &(reversed, second),
                || format!("Transparent back faces (reversed {reversed}, second {second})"),
                move |device| {
                    // No layer is shaded: nothing is lit.
                    let (shadows, lamps) = (SurfaceShadows::None, ForwardLampModel::Point);
                    let source = helio_mats::radiant::compose_program(
                        &template,
                        &shadowed_program(
                            shadows,
                            lamps,
                            SurroundingLight::Sky,
                            MediumDetail::Grid,
                            portals,
                            material_binding,
                        ),
                        "",
                        &program_snippets(shadows, lamps, portals),
                        material_binding,
                        helio_mats::ProgramRole::Shading,
                    );
                    let module =
                        helio_core::shader::module(device, "Transparent back faces", &source);
                    helio_core::shader::create_render_pipeline_deferred(
                        device,
                        wgpu::RenderPipelineDescriptor {
                            label: Some("Transparent back faces"),
                            layout: Some(&layout),
                            vertex: wgpu::VertexState {
                                module: &module,
                                entry_point: Some("vs_main"),
                                compilation_options: Default::default(),
                                buffers: &[
                                    Some(wgpu::VertexBufferLayout {
                                        array_stride: helio_mesh_api::PackedVertex::STRIDE,
                                        step_mode: wgpu::VertexStepMode::Vertex,
                                        attributes: &helio_mesh_api::PackedVertex::ATTRIBUTES,
                                    }),
                                    Some(helio_mesh_api::DRAW_SLOT_LAYOUT),
                                    Some(helio_mesh_api::DRAW_VERTEX_LAYOUT),
                                    Some(helio_mesh_api::DRAW_CHAIN_LAYOUT),
                                ],
                            },
                            // The second layer keeps only back faces behind the first.
                            fragment: Some(wgpu::FragmentState {
                                module: &module,
                                entry_point: Some(if second {
                                    "fs_glass_back_second"
                                } else {
                                    "fs_glass_back"
                                }),
                                compilation_options: Default::default(),
                                targets: &[Some(wgpu::ColorTargetState {
                                    format: GLASS_NORMAL_FORMAT,
                                    blend: None,
                                    write_mask: wgpu::ColorWrites::ALL,
                                })],
                            }),
                            primitive: wgpu::PrimitiveState {
                                topology: wgpu::PrimitiveTopology::TriangleList,
                                front_face: if reversed {
                                    wgpu::FrontFace::Cw
                                } else {
                                    wgpu::FrontFace::Ccw
                                },
                                cull_mode: Some(wgpu::Face::Front),
                                ..Default::default()
                            },
                            depth_stencil: Some(wgpu::DepthStencilState {
                                format: wgpu::TextureFormat::Depth32Float,
                                depth_write_enabled: Some(true),
                                depth_compare: Some(helio_core::depth::NEARER),
                                stencil: wgpu::StencilState::default(),
                                bias: wgpu::DepthBiasState::default(),
                            }),
                            multisample: wgpu::MultisampleState::default(),
                            multiview_mask: None,
                            cache: None,
                        },
                    )
                },
            );
        }
    }

    /// Draws the transparent layers (`TransparentPass::execute`); whether it
    /// drew (opened its passes) or found nothing to draw.
    fn record(&mut self, ctx: &mut PassContext) -> HelioResult<bool> {
        let batch = ctx.value(self.io.batch);
        let culled = ctx.value(self.io.culled);
        let segments = &culled.segments;
        if segments
            .in_bucket(helio_mesh_api::ShadingBucket::Transparent)
            .next()
            .is_none()
        {
            return Ok(false);
        }

        let (Some(vertices_handle), Some(indices_handle)) = (
            ctx.rows(self.io.scene.vertices),
            ctx.rows(self.io.scene.indices),
        ) else {
            return Ok(false);
        };
        let vertices = &vertices_handle.buffer;
        let indices = &indices_handle.buffer;
        let depth = ctx.view(self.io.depth);
        let lit = self.io.lit;

        // Rebuild bind group 1 (lights + z-bin data + sun occlusion + materials)
        // when buffer handles change.
        let stand_in = self
            .stand_in
            .get_or_insert_with(|| helio_mats::MaterialStandIn::new(ctx.device, ctx.queue));
        let table = ctx.try_value(self.io.scene.material_table);
        if self.role == helio_mats::ProgramRole::Feedback
            && helio_mats::feedback::skips(ctx.texture(self.io.depth).as_ref(), table.as_deref())
        {
            // Not a render the feedback pass runs in (its cadence, off, or a
            // multiview frame).
            return Ok(false);
        }
        let views = table.as_deref().map(|table| table.view_refs());
        let material_textures = match (table.as_deref(), views.as_deref()) {
            (Some(table), Some(views)) => table.bindings(views),
            _ => stand_in.textures(),
        };
        let materials_handle = ctx.rows(self.io.scene.materials);
        let materials_buf = materials_handle
            .as_ref()
            .map_or(stand_in.rows(), |handle| &handle.buffer);
        let materials_epoch = materials_handle
            .as_ref()
            .map_or(0, |handle| handle.epoch as usize);
        let feedback = self.role == helio_mats::ProgramRole::Feedback;
        if feedback {
            // The material rows, their texture metadata and the table, with the
            // demand buffer and the guard's inputs; no lights.
            let key = (materials_epoch, material_textures.version, depth.clone());
            let epoch = (key.0, key.1);
            if let Some(group) = self.feedback_groups.get(epoch, &key.2) {
                self.bind_group_1 = Some(group);
            } else {
                let mut entries = vec![
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: materials_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: material_textures.material_textures.as_entire_binding(),
                    },
                ];
                self.material_binding.append_bind_group_entries(
                    &mut entries,
                    7,
                    material_textures.texture_views,
                    material_textures.sampler,
                    material_textures.entries,
                    material_textures.graph_textures,
                );
                self.material_binding.append_feedback_bind_group_entries(
                    &mut entries,
                    7,
                    &material_textures,
                    &depth,
                );
                let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Transparent Feedback BG 1"),
                    layout: &self.bind_group_layout_1,
                    entries: &entries,
                });
                self.feedback_groups.insert(epoch, key.2, group.clone());
                self.bind_group_1 = Some(group);
            }
        } else if let Some(lit) = &lit {
            let lights_buf = ctx.buffer(lit.lights);
            // Without the lights' binning (no lights installed) every tile is
            // empty: an empty z-bin header.
            let zbin_data = ctx
                .try_buffer(lit.zbins)
                .unwrap_or_else(|| self.no_zbins.clone());
            let sun_maps = ctx.view(lit.sun_maps);
            let sun_pages = ctx.buffer(lit.sun_pages);
            // SceneDB epoch, not this frame's handle address: a reallocated
            // lights buffer can land at the same address.
            let lights_epoch = ctx
                .rows(lit.lights)
                .map_or(usize::MAX, |handle| handle.epoch as usize);
            let bg1_key = (
                lights_epoch,
                Some(zbin_data.clone()),
                sun_maps.clone(),
                sun_pages.clone(),
                materials_epoch,
                material_textures.version,
            );
            if self.bind_group_1_key.as_ref() == Some(&bg1_key) {
                // Current: the lights, their binning and the table are the same.
            } else {
                let mut entries = vec![
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: lights_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: zbin_data.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&sun_maps),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: sun_pages.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: materials_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: material_textures.material_textures.as_entire_binding(),
                    },
                ];
                self.material_binding.append_bind_group_entries(
                    &mut entries,
                    7,
                    material_textures.texture_views,
                    material_textures.sampler,
                    material_textures.entries,
                    material_textures.graph_textures,
                );
                self.bind_group_1 =
                    Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("Transparent BG 1"),
                        layout: &self.bind_group_layout_1,
                        entries: &entries,
                    }));
                self.bind_group_1_key = Some(bg1_key);
            }
        }

        // Rebuild bind group 0 (camera + globals + instances) when buffer
        // handles change -- `batch.instances` is a `GrowableBuffer` that can
        // reallocate across frames as the scene grows, so this can't be
        // built once at construction time (mirrors `bind_group_1`'s pattern).
        // The feedback role's group 0 is the same without the lighting, which
        // its layout binds as blanks.
        let skin_buf = ctx.buffer(self.io.skin);
        let palette_buf = ctx.buffer(self.io.skin_rows);
        // Read before the pass changes itself: the bindings may borrow its stand-in.
        let feedback_origin = material_textures.feedback_origin;
        let sky_radiance = ctx.view(self.io.frame.sky_radiance);
        // The meshes through the frame's portals, and the cameras both are
        // drawn from.
        let portals = self.io.portals;
        let views = portals.and_then(|portals| ctx.try_buffer(portals.views));
        let occurrences = portals
            .filter(|_| views.is_some())
            .and_then(|portals| ctx.try_value(portals.occurrences));
        let portals = portals
            .zip(self.no_portal_mask.as_ref())
            .map(|(portals, none)| {
                (
                    [ctx.buffer(portals.chains), ctx.buffer(portals.stages)],
                    ctx.try_view(portals.mask).unwrap_or_else(|| none.clone()),
                )
            });
        let bg0_key = [
            views.unwrap_or_else(|| ctx.camera.clone()),
            batch.instances.clone(),
            skin_buf,
            palette_buf,
            ctx.buffer(self.io.frame.sky_frame),
            ctx.buffer(self.io.frame.sky_table),
            ctx.buffer(self.io.frame.sun_frame),
            ctx.buffer(self.io.spaces),
        ];
        // The glass back faces this pass draws, while the scene has glass bodies (the
        // feedback role draws none).
        let glass = !feedback && self.scene_has_glass_bodies(ctx);
        if glass {
            self.glass_back_for(ctx.device, [ctx.width, ctx.height]);
        }
        let back = self.glass_back.as_ref();
        let glass_back = back.map_or_else(|| self.no_glass_back.clone(), |back| back.depth.clone());
        let glass_normals = back.map_or_else(
            || self.no_glass_normals.clone(),
            |back| back.normals.clone(),
        );
        let first_depth = back.map_or_else(
            || self.no_glass_back.clone(),
            |back| back.first_depth.clone(),
        );
        // The probes' buffers (zeros without GI), and whether GI made them,
        // while the layers are lit by them.
        let probes = lit.and_then(|lit| lit.probes).map(|[frame, records]| {
            (
                [ctx.buffer(frame), ctx.buffer(records)],
                ctx.written(frame) && ctx.written(records),
            )
        });
        let lamps_ports = lit.and_then(|lit| lit.lamps);
        let lamps = self
            .lamps
            .as_mut()
            .zip(lamps_ports)
            .map(|(lamps, ports)| lamps.bound(ctx, &ports));
        let bg0_key = (
            bg0_key,
            [
                sky_radiance.clone(),
                depth.clone(),
                glass_back,
                glass_normals,
            ],
            lamps,
            self.no_probes.as_ref().map(|none| {
                (
                    probes.as_ref().map_or(none, |(buffers, _)| buffers).clone(),
                    self.light_grid.as_ref().map_or_else(
                        // Any 3D texture: nothing reads it without a grid.
                        || sky_radiance.clone(),
                        |grid| grid.view().clone(),
                    ),
                )
            }),
            portals,
        );
        if self.bind_group_key.as_ref() != Some(&bg0_key) {
            let group =
                |glass_back: &wgpu::TextureView, normals: &wgpu::TextureView| {
                    let mut entries = vec![
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: bg0_key.0[0].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.globals_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: batch.instances.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: bg0_key.0[2].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: bg0_key.0[3].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: bg0_key.0[4].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: bg0_key.0[5].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: wgpu::BindingResource::TextureView(&bg0_key.1[0]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: wgpu::BindingResource::Sampler(&self.sky_radiance_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: wgpu::BindingResource::TextureView(&bg0_key.1[1]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: wgpu::BindingResource::TextureView(glass_back),
                        },
                        wgpu::BindGroupEntry {
                            binding: 11,
                            resource: wgpu::BindingResource::TextureView(normals),
                        },
                        wgpu::BindGroupEntry {
                            binding: 12,
                            resource: bg0_key.0[6].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: SPACES_BINDING,
                            resource: bg0_key.0[7].as_entire_binding(),
                        },
                    ];
                    if let Some(lamps) = &bg0_key.2 {
                        entries.extend(lamps.entries(LAMPS_FIRST_BINDING));
                    }
                    if let Some((probes, grid)) = &bg0_key.3 {
                        entries.extend((PROBES_FIRST_BINDING..).zip(probes).map(
                            |(binding, buffer)| wgpu::BindGroupEntry {
                                binding,
                                resource: buffer.as_entire_binding(),
                            },
                        ));
                        entries.push(wgpu::BindGroupEntry {
                            binding: PROBES_FIRST_BINDING + 2,
                            resource: wgpu::BindingResource::TextureView(grid),
                        });
                    }
                    if let Some((rows, mask)) = &bg0_key.4 {
                        entries.extend((PORTALS_FIRST_BINDING..).zip(rows).map(
                            |(binding, buffer)| wgpu::BindGroupEntry {
                                binding,
                                resource: buffer.as_entire_binding(),
                            },
                        ));
                        entries.push(wgpu::BindGroupEntry {
                            binding: PORTALS_FIRST_BINDING + 2,
                            resource: wgpu::BindingResource::TextureView(mask),
                        });
                    }
                    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("Transparent BG 0"),
                        layout: &self.bind_group_layout_0,
                        entries: &entries,
                    })
                };
            self.bind_group = Some(group(&bg0_key.1[2], &bg0_key.1[3]));
            // The back faces' passes write the glass back faces: their groups
            // bind the stand-in where they write.
            self.back_bind_group = Some(group(&self.no_glass_back, &self.no_glass_normals));
            self.back_second_bind_group = Some(group(&first_depth, &self.no_glass_normals));
            self.bind_group_key = Some(bg0_key);
        }

        // The medium belongs to its producer; retain only borrowed GPU handles
        // in this derived binding cache. Without one, a zero-range bypass.
        let medium = lit.and_then(|lit| ctx.try_value(lit.medium));
        let front = lit
            .and_then(|lit| lit.front)
            .and_then(|front| ctx.try_value(front));
        let front = front.as_deref();
        let view = |view: Option<&wgpu::TextureView>, stand_in: &wgpu::TextureView| {
            view.unwrap_or(stand_in).clone()
        };
        let medium_views = [
            view(
                medium.as_deref().map(|media| &media.grid),
                &self.medium_fallback,
            ),
            view(
                front.and_then(|front| front.soft.as_ref()),
                &self.medium_fallback,
            ),
            view(front.map(|front| &front.light), &self.no_front[0]),
            view(front.map(|front| &front.reach), &self.no_front[1]),
        ];
        let medium_parameters = medium
            .as_deref()
            .map_or(&self.medium_fallback_parameters, |media| &media.parameters);
        let medium_key = (medium_views, medium_parameters.clone());
        if self.medium_key.as_ref() != Some(&medium_key) {
            let bind = |binding, resource| wgpu::BindGroupEntry { binding, resource };
            let [grid, in_front @ ..] = &medium_key.0;
            let mut entries = vec![
                bind(0, wgpu::BindingResource::TextureView(grid)),
                bind(1, wgpu::BindingResource::Sampler(&self.medium_sampler)),
                bind(2, medium_parameters.as_entire_binding()),
            ];
            if self.front_fits {
                entries.extend(
                    (3..)
                        .zip(in_front)
                        .map(|(b, view)| bind(b, wgpu::BindingResource::TextureView(view))),
                );
            }
            self.medium_group = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Transparent medium"),
                layout: &self.medium_layout,
                entries: &entries,
            }));
            self.medium_key = Some(medium_key);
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
        let no_chains = self.draw_slots.no_chains(ctx.device).clone();
        // What is drawn: the instances where they are, then what portals show
        // of them, by the instance and the chain of each.
        let mut drawn = vec![(segments, &slots, &no_chains)];
        if let Some(through) = occurrences.as_deref() {
            drawn.push((&through.segments, &through.instances, &through.chains));
        }
        let pool_vertices = ctx.rows(self.io.pool_vertices).map(|handle| handle.buffer);
        let numbers = helio_mesh_api::draw_vertices(pool_vertices.as_ref(), &slots).clone();
        let shadow_group = self
            .shadows
            .as_mut()
            .zip(lit)
            .and_then(|(shadows, lit)| shadows.bind_group(ctx, &lit));
        // Before the layers' own passes, in the same encoder.
        if let (Some(grid), Some((probes, true))) = (&mut self.light_grid, &probes) {
            grid.fill(ctx, probes);
        }
        // What the draws read of the frame while a pass holds it.
        let device = ctx.device.clone();
        let (width, height) = (ctx.width, ctx.height);
        if glass {
            // The back faces first: where light that entered a glass body
            // leaves it (`transparent_glass_path`); with concave glass, then
            // the second ones, behind the first.
            self.request_back_face_pipelines(&device);
            let back = self.glass_back.as_ref().expect("made above");
            for (layer, (depth, normals)) in back.layers.iter().enumerate() {
                let second = layer > 0;
                let pipelines =
                    [false, true].map(|reversed| self.back_pipelines.ready(&(reversed, second)));
                let attachments = cleared(normals);
                let descriptor = wgpu::RenderPassDescriptor {
                    label: Some("Transparent back faces"),
                    color_attachments: &attachments,
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: depth,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(helio_core::depth::CLEAR),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                };
                let group = if second {
                    &self.back_second_bind_group
                } else {
                    &self.back_bind_group
                };
                let mut rp = ctx.begin_render_pass(&descriptor);
                rp.set_bind_group(0, group.as_ref().unwrap(), &[]);
                rp.set_vertex_buffer(0, vertices.slice(..));
                rp.set_vertex_buffer(2, numbers.slice(..));
                rp.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
                for (segments, slots, chains) in &drawn {
                    rp.set_vertex_buffer(1, slots.slice(..));
                    rp.set_vertex_buffer(3, chains.slice(..));
                    for (index, segment) in
                        segments.in_bucket(helio_mesh_api::ShadingBucket::Transparent)
                    {
                        let reversed = helio_mesh_api::front_face(
                            wgpu::FrontFace::Ccw,
                            segment.raster_flags(),
                        ) != wgpu::FrontFace::Ccw;
                        if let Some(pipeline) = &pipelines[usize::from(reversed)] {
                            rp.set_pipeline(pipeline);
                            segments.draw(&mut rp, index);
                        }
                    }
                }
            }
        }
        let layers = self.layer_targets(ctx);
        let attachments = layers.as_ref().map(LayerTargets::attachments);
        let timing = self.timing_query.clone();
        let descriptor = attachments
            .as_ref()
            .map(|attachments| Self::layers_descriptor(attachments, &depth, timing.as_ref()));
        let mut rp = match &descriptor {
            Some(descriptor) => ctx.begin_render_pass(descriptor),
            None => ctx.render_cmds().unwrap(),
        };
        rp.set_bind_group(0, self.bind_group.as_ref().unwrap(), &[]);
        rp.set_bind_group(1, self.bind_group_1.as_ref().unwrap(), &[]);
        if feedback {
            // A fraction of the frame's resolution, each pixel standing for one
            // texel of its block this frame (`helio_mats::feedback`).
            let [x, y, width, height] = helio_mats::feedback::viewport_for(
                self.feedback_layout,
                width,
                height,
                feedback_origin,
            );
            rp.set_viewport(x, y, width, height, 0.0, 1.0);
        } else {
            rp.set_bind_group(2, self.medium_group.as_ref().unwrap(), &[]);
            if let Some(group) = shadow_group.as_ref() {
                rp.set_bind_group(helio_light_api::FORWARD_SHADOWS_GROUP, group, &[]);
            }
        }
        rp.set_vertex_buffer(0, vertices.slice(..));
        rp.set_vertex_buffer(2, numbers.slice(..));
        rp.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);

        // One draw per transparent material segment (see `DrawSegments`).
        for (segments, slots, chains) in &drawn {
            rp.set_vertex_buffer(1, slots.slice(..));
            rp.set_vertex_buffer(3, chains.slice(..));
            for (index, segment) in segments.in_bucket(helio_mesh_api::ShadingBucket::Transparent) {
                let key = RadiantShaderKey {
                    template_id: segment.template_class(),
                    graph_hash: segment.graph_hash,
                    feature_flags: segment.raster_flags(),
                };
                if let Some(pipeline) = self.drawable_pipeline(&device, key) {
                    rp.set_pipeline(pipeline);
                    segments.draw(&mut rp, index);
                    if feedback {
                        helio_mats::feedback::note_drawn_at(
                            table.as_deref(),
                            self.feedback_layout.divisor,
                        );
                    }
                }
            }
        }
        Ok(true)
    }

    /// The pipeline to draw `key`'s segment with: its own once compiled, else
    /// the default transparent material's of the same raster state, else none
    /// (the segment is skipped until one is ready; the frame never waits for a
    /// compile).
    fn drawable_pipeline(
        &mut self,
        device: &wgpu::Device,
        key: RadiantShaderKey,
    ) -> Option<&helio_core::shader::DeferredRender> {
        self.request_pipeline(device, key);
        let stand_in = RadiantShaderKey {
            template_id: 0,
            graph_hash: 0,
            feature_flags: key.feature_flags,
        };
        let drawn = if self.pipelines.ready(&key).is_some() {
            key
        } else {
            self.request_pipeline(device, stand_in);
            stand_in
        };
        self.pipelines.ready(&drawn)
    }

    /// Starts compiling the pipeline of `key` (its program composed from the
    /// material's template and graph) when nobody asked for it yet.
    fn request_pipeline(&mut self, device: &wgpu::Device, key: RadiantShaderKey) {
        if self.pipelines.contains(&key) {
            return;
        }
        // The material's surface template as the G-buffer has it: the
        // materials' shared registry (built-ins and custom classes), else the
        // built-ins; an unknown class (a graph's custom one) shades with
        // class 0, its graph composed into it.
        let shared = self.shared_registry.clone();
        let guard = shared.as_ref().map(|shared| shared.read().unwrap());
        let template = guard
            .as_ref()
            .and_then(|guard| guard.get(key.template_id).or_else(|| guard.get(0)))
            .or_else(|| self.local_templates.get(key.template_id))
            .unwrap_or_else(|| {
                self.local_templates
                    .get(0)
                    .expect("the default surface template (class 0)")
            })
            .clone();
        drop(guard);
        let graph_wgsl = if key.graph_hash != 0 {
            helio_mats::graph_source(key.graph_hash).unwrap_or_default()
        } else {
            String::new()
        };
        let program = self.program.clone();
        let supports_reactivity = program.contains("HELIO_TRANSPARENT_REACTIVITY");
        let reactive_mask = self.reactive_mask;
        let layout = self.pipeline_layout.clone();
        let material_binding = helio_mats::MaterialBindingConfig::for_device(device);
        let role = self.role;
        let feedback = role == helio_mats::ProgramRole::Feedback;
        let (shadows, lamps) = (self.surface_shadows(), self.lamp_model());
        let portals = self.no_portal_mask.is_some();
        let specular_aa = self.specular_aa.constants();
        let feedback_layout = self.feedback_layout;
        let label = format!(
            "Transparent template {} graph {:x} flags {:x}",
            key.template_id, key.graph_hash, key.feature_flags,
        );
        self.pipelines.get(
            device,
            &key,
            || label,
            move |device| {
                let mut fragment_constants = specular_aa.to_vec();
                if feedback {
                    // The pass's pixels are larger than the frame's.
                    fragment_constants.extend(helio_mats::feedback::fragment_constants_for(
                        feedback_layout,
                    ));
                }
                let snippets = program_snippets(shadows, lamps, portals);
                let source = helio_mats::radiant::compose_program(
                    &template,
                    &program,
                    &graph_wgsl,
                    &snippets,
                    material_binding,
                    role,
                );
                let module = helio_core::shader::module(device, "Transparent Shader", &source);
                let additive = wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::One,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::One,
                        operation: wgpu::BlendOperation::Add,
                    },
                };
                let reveal = wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::Zero,
                        dst_factor: wgpu::BlendFactor::OneMinusSrc,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::Zero,
                        dst_factor: wgpu::BlendFactor::OneMinusSrc,
                        operation: wgpu::BlendOperation::Add,
                    },
                };
                let mut targets = vec![
                    Some(wgpu::ColorTargetState {
                        format: ACCUMULATION_FORMAT,
                        blend: Some(additive),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    // Multiplied by what each layer lets through.
                    Some(wgpu::ColorTargetState {
                        format: TRANSMITTANCE_FORMAT,
                        blend: Some(reveal),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: REFRACTION_FORMAT,
                        blend: Some(additive),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ];
                if feedback {
                    // The feedback pass draws into no target.
                    targets.clear();
                }
                if reactive_mask && !feedback {
                    targets.push(Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R8Unorm,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent::OVER,
                        }),
                        write_mask: if supports_reactivity {
                            wgpu::ColorWrites::RED
                        } else {
                            wgpu::ColorWrites::empty()
                        },
                    }));
                }
                helio_core::shader::create_render_pipeline_deferred(
                    device,
                    wgpu::RenderPipelineDescriptor {
                        label: Some("Transparent Pipeline"),
                        layout: Some(&layout),
                        vertex: wgpu::VertexState {
                            module: &module,
                            entry_point: Some("vs_main"),
                            compilation_options: Default::default(),
                            buffers: &[
                                Some(wgpu::VertexBufferLayout {
                                    array_stride: helio_mesh_api::PackedVertex::STRIDE,
                                    step_mode: wgpu::VertexStepMode::Vertex,
                                    attributes: &helio_mesh_api::PackedVertex::ATTRIBUTES,
                                }),
                                Some(helio_mesh_api::DRAW_SLOT_LAYOUT),
                                Some(helio_mesh_api::DRAW_VERTEX_LAYOUT),
                                Some(helio_mesh_api::DRAW_CHAIN_LAYOUT),
                            ],
                        },
                        fragment: Some(wgpu::FragmentState {
                            module: &module,
                            entry_point: Some(if feedback { "fs_feedback" } else { "fs_main" }),
                            compilation_options: wgpu::PipelineCompilationOptions {
                                constants: &fragment_constants,
                                ..Default::default()
                            },
                            targets: &targets,
                        }),
                        // Both sides (a blended surface is seen from behind);
                        // a glass body with a volume drops its back faces in
                        // the fragment stage (`transparent.wgsl`).
                        primitive: wgpu::PrimitiveState {
                            topology: wgpu::PrimitiveTopology::TriangleList,
                            cull_mode: None,
                            ..Default::default()
                        },
                        depth_stencil: Some(if feedback {
                            helio_mats::feedback::depth_stencil_state()
                        } else {
                            wgpu::DepthStencilState {
                                format: wgpu::TextureFormat::Depth32Float,
                                depth_write_enabled: Some(false),
                                depth_compare: Some(helio_core::depth::NEARER),
                                stencil: wgpu::StencilState::default(),
                                bias: wgpu::DepthBiasState::default(),
                            }
                        }),
                        multisample: wgpu::MultisampleState::default(),
                        multiview_mask: None,
                        cache: None,
                    },
                )
            },
        );
    }
}

#[cfg(test)]
mod reactivity_tests;
