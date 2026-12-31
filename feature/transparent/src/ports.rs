//! What each pass of the transparency declares ([`TransparentDrawPorts`],
//! [`CompositePorts`]).

use helio_core::frame_values::COORDINATE_SPACES;
use helio_core::graph::ports::{
    Access, Buffer, Contract, Io, Opt, Port, PortDecl, Ports, Texture, TextureType, Value,
};
use helio_core::render_environment::{RenderEnvironment, ENVIRONMENT};
use helio_frame_api::color::{REACTIVE_MASK, SCENE_COLOR};
use helio_frame_api::gbuffer::DEPTH;
use helio_frame_api::lighting::sky::{SKY_FRAME, SKY_RADIANCE, SKY_TABLE};
use helio_frame_api::media;
use helio_light_api::{ForwardLampPorts, ForwardLamps, ForwardShadowPorts, ForwardShadows};
use helio_mats::ProgramRole;
use helio_mesh_api::{
    CulledBatchFrameData, ObjectBatchFrameData, OccluderScene, PortalOccurrenceFrameData,
    RayOccluderPorts,
};

use crate::SurfaceShadows;

/// The layers' weighted radiance and coverage.
pub const OIT_ACCUMULATION: Contract<Texture> = Contract::texture(
    "mesh_transparency_accumulation",
    TextureType::internal(crate::ACCUMULATION_FORMAT),
);
/// The coloured share of the scene behind the layers let through.
pub const OIT_TRANSMITTANCE: Contract<Texture> = Contract::texture(
    "mesh_transparency_transmittance",
    TextureType::internal(crate::TRANSMITTANCE_FORMAT),
);
/// The weighted refraction offset and blur level.
pub const OIT_REFRACTION: Contract<Texture> = Contract::texture(
    "mesh_transparency_refraction",
    TextureType::internal(crate::REFRACTION_FORMAT),
);

/// Which of the optional parts of the shading pass are declared.
#[derive(Clone, Copy)]
pub(crate) struct Shape {
    pub(crate) lamps: bool,
    pub(crate) probes: bool,
    pub(crate) front: bool,
    pub(crate) maps: bool,
    pub(crate) rays: bool,
    pub(crate) reactive: bool,
    pub(crate) portals: bool,
}

impl Shape {
    /// Everything a node's pass may declare.
    const ALL: Self = Self {
        lamps: true,
        probes: true,
        front: true,
        maps: true,
        rays: true,
        reactive: true,
        portals: true,
    };

    pub(crate) fn shadows(shadows: SurfaceShadows) -> (bool, bool) {
        (
            shadows == SurfaceShadows::Maps,
            shadows == SurfaceShadows::Rays,
        )
    }
}

/// The layer targets the shading pass draws.
#[derive(Clone, Copy)]
pub(crate) struct LayerPorts {
    pub(crate) accumulation: Port<Texture>,
    pub(crate) transmittance: Port<Texture>,
    pub(crate) refraction: Port<Texture>,
    pub(crate) reactive: Option<Port<Texture>>,
}

/// What the shading pass lights with and draws into.
#[derive(Clone, Copy)]
pub(crate) struct LitIo {
    pub(crate) lights: Port<Buffer>,
    pub(crate) zbins: Opt<Buffer>,
    pub(crate) sun_maps: Port<Texture>,
    pub(crate) sun_pages: Port<Buffer>,
    pub(crate) environment: Port<Value<RenderEnvironment>>,
    pub(crate) lamps: Option<ForwardLampPorts>,
    /// GI's frame and probe records.
    pub(crate) probes: Option<[Port<Buffer>; 2]>,
    pub(crate) shadow_maps: Option<ForwardShadowPorts>,
    pub(crate) shadow_rays: Option<RayOccluderPorts>,
    pub(crate) medium: Opt<Value<media::MediaGrid>>,
    pub(crate) front: Option<Opt<Value<media::MediaFront>>>,
    pub(crate) targets: LayerPorts,
}

/// The frame's inputs the scene group binds in both roles (its layout is one).
#[derive(Clone, Copy)]
pub(crate) struct FrameLight {
    pub(crate) sun_frame: Port<Buffer>,
    pub(crate) sky_frame: Port<Buffer>,
    pub(crate) sky_table: Port<Buffer>,
    pub(crate) sky_radiance: Port<Texture>,
}

/// What draws the meshes through the frame's portals, and hides what stands
/// behind one.
#[derive(Clone, Copy)]
pub(crate) struct PortalIo {
    pub(crate) occurrences: Opt<Value<PortalOccurrenceFrameData>>,
    /// The cameras the chains are drawn from, the frame's own first.
    pub(crate) views: Opt<Buffer>,
    pub(crate) chains: Port<Buffer>,
    pub(crate) stages: Port<Buffer>,
    pub(crate) mask: Opt<Texture>,
}

#[derive(Clone, Copy)]
pub(crate) struct TransparentIo {
    /// The frame's depth, attached read-only and sampled.
    pub(crate) depth: Port<Texture>,
    pub(crate) batch: Port<Value<ObjectBatchFrameData>>,
    pub(crate) culled: Port<Value<CulledBatchFrameData>>,
    pub(crate) scene: OccluderScene,
    pub(crate) pool_vertices: Port<Buffer>,
    pub(crate) skin: Port<Buffer>,
    pub(crate) skin_rows: Port<Buffer>,
    pub(crate) spaces: Port<Buffer>,
    pub(crate) frame: FrameLight,
    pub(crate) portals: Option<PortalIo>,
    pub(crate) lit: Option<LitIo>,
}

impl TransparentIo {
    fn declare_role(io: &mut Io, role: ProgramRole, shape: Shape) -> Self {
        let depth = io.read("depth", DEPTH);
        let batch = io.read("object_batch", helio_mesh_api::OBJECT_BATCH);
        let culled = io.read("culled_batch", helio_mesh_api::CULLED_BATCH);
        let scene = OccluderScene::declare(io);
        let pool_vertices = io.scene(helio_mesh_api::MESH_POOL_VERTICES);
        let skin = io.scene(helio_mesh_api::SKIN_CACHE);
        let skin_rows = io.scene(helio_mesh_api::SKIN_CACHE_ROWS);
        let spaces = io.host(COORDINATE_SPACES.name, COORDINATE_SPACES);
        let frame = FrameLight {
            sun_frame: io.optional("sun_occlusion_frame", helio_light_api::SUN_OCCLUSION_FRAME),
            sky_frame: io.optional("sky_frame", SKY_FRAME),
            sky_table: io.optional("sky_table", SKY_TABLE),
            sky_radiance: io.optional("sky_radiance", SKY_RADIANCE),
        };
        let portals = shape.portals.then(|| PortalIo {
            occurrences: io.maybe(
                "mesh_portal_occurrences",
                helio_mesh_api::PORTAL_OCCURRENCES,
            ),
            views: io.maybe("portal_views", helio_portal_api::PORTAL_VIEWS),
            chains: io.optional("portal_chains", helio_portal_api::PORTAL_CHAINS),
            stages: io.optional("portal_stages", helio_portal_api::PORTAL_STAGES),
            mask: io.maybe("portal_mask", helio_portal_api::PORTAL_MASK),
        });
        let lit = (role == ProgramRole::Shading).then(|| LitIo {
            lights: io.scene(helio_light_api::SCENE_LIGHTS),
            zbins: io.maybe("light_zbin_data", helio_light_api::LIGHT_ZBIN_DATA),
            sun_maps: io.optional("sun_occlusion_maps", helio_light_api::SUN_OCCLUSION_MAPS),
            sun_pages: io.optional("sun_occlusion_pages", helio_light_api::SUN_OCCLUSION_PAGES),
            environment: io.host(ENVIRONMENT.name, ENVIRONMENT),
            lamps: shape.lamps.then(|| ForwardLamps::declare(io)),
            probes: shape.probes.then(|| {
                [
                    io.optional("gi_frame", helio_gi_api::GI_FRAME),
                    io.optional("gi_probes", helio_gi_api::GI_PROBES),
                ]
            }),
            shadow_maps: shape.maps.then(|| ForwardShadows::declare(io)),
            shadow_rays: shape.rays.then(|| RayOccluderPorts::declare(io, scene)),
            medium: io.maybe("media_grid", media::GRID),
            front: shape.front.then(|| io.maybe("media_front", media::FRONT)),
            targets: LayerPorts {
                accumulation: io.write("accumulation", OIT_ACCUMULATION, Access::ColorAttachment),
                transmittance: io.write(
                    "transmittance",
                    OIT_TRANSMITTANCE,
                    Access::ColorAttachment,
                ),
                refraction: io.write("refraction", OIT_REFRACTION, Access::ColorAttachment),
                reactive: shape
                    .reactive
                    .then(|| io.contribute("reactivity", REACTIVE_MASK, Access::ColorAttachment)),
            },
        });
        Self {
            depth,
            batch,
            culled,
            scene,
            pool_vertices,
            skin,
            skin_rows,
            spaces,
            frame,
            portals,
            lit,
        }
    }
}

/// The ports of the transparent drawer, shading or recording texture
/// feedback. What a node declares with `NodeDescriptor::with_ports`.
pub struct TransparentDrawPorts<const FEEDBACK: bool>(());

impl<const FEEDBACK: bool> Ports for TransparentDrawPorts<FEEDBACK> {
    fn declare(io: &mut Io) -> Self {
        let role = if FEEDBACK {
            ProgramRole::Feedback
        } else {
            ProgramRole::Shading
        };
        TransparentIo::declare_role(io, role, Shape::ALL);
        Self(())
    }
}

/// The declarations and handles of a pass of `role` shaped as `shape`.
pub(crate) fn declare(role: ProgramRole, shape: Shape) -> (Vec<PortDecl>, TransparentIo) {
    let mut io = Io::with_params(Vec::new());
    let handles = TransparentIo::declare_role(&mut io, role, shape);
    (io.into_ports(), handles)
}

/// The composite's ports.
#[derive(Clone, Copy)]
pub struct CompositePorts {
    pub(crate) color: Port<Texture>,
    /// The composited colour; `color`'s own view in a frame without layers.
    pub(crate) out: Port<Texture>,
    pub(crate) materials: Port<Buffer>,
    pub(crate) accumulation: Port<Texture>,
    pub(crate) transmittance: Port<Texture>,
    pub(crate) refraction: Port<Texture>,
}

impl Ports for CompositePorts {
    fn declare(io: &mut Io) -> Self {
        let color = io.read("color", SCENE_COLOR);
        Self {
            color,
            out: io.forward("color_out", SCENE_COLOR, color, Access::ColorAttachment),
            materials: io.scene(helio_mats::MATERIALS),
            accumulation: io.read("accumulation", OIT_ACCUMULATION),
            transmittance: io.read("transmittance", OIT_TRANSMITTANCE),
            refraction: io.read("refraction", OIT_REFRACTION),
        }
    }
}
