//! What each role of the forward program declares ([`ForwardLitPorts`]).

use helio_core::frame_values::COORDINATE_SPACES;
use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::render_environment::{RenderEnvironment, ENVIRONMENT};
use helio_frame_api::color::SCENE_COLOR;
use helio_frame_api::gbuffer::DEPTH;
use helio_frame_api::lighting::sky::SKY_FRAME;
use helio_light_api::{ForwardLampPorts, ForwardLamps};
use helio_mats::ProgramRole;
use helio_mesh_api::{CulledBatchFrameData, ObjectBatchFrameData};

/// What the shading pass lights with.
pub(crate) struct LitIo {
    pub(crate) lights: Port<Buffer>,
    pub(crate) zbins: Opt<Buffer>,
    pub(crate) sun_maps: Port<Texture>,
    pub(crate) sun_pages: Port<Buffer>,
    pub(crate) sun_frame: Port<Buffer>,
    pub(crate) sky: Port<Buffer>,
    pub(crate) environment: Port<Value<RenderEnvironment>>,
    pub(crate) lamps: ForwardLampPorts,
}

pub(crate) struct ForwardIo {
    /// The frame's depth: drawn by the shading pass, read by the feedback pass.
    pub(crate) depth: Port<Texture>,
    /// The scene colour; the feedback pass draws no target.
    pub(crate) color: Option<Port<Texture>>,
    pub(crate) batch: Port<Value<ObjectBatchFrameData>>,
    pub(crate) culled: Port<Value<CulledBatchFrameData>>,
    pub(crate) vertices: Port<Buffer>,
    pub(crate) indices: Port<Buffer>,
    pub(crate) pool_vertices: Port<Buffer>,
    pub(crate) skin: Port<Buffer>,
    pub(crate) skin_rows: Port<Buffer>,
    pub(crate) cut_away: Port<Buffer>,
    pub(crate) spaces: Port<Buffer>,
    pub(crate) materials: Port<Buffer>,
    pub(crate) table: Opt<Value<helio_mats::table::MaterialTable>>,
    pub(crate) lit: Option<LitIo>,
}

impl ForwardIo {
    fn declare_role(io: &mut Io, role: ProgramRole) -> Self {
        let shading = role == ProgramRole::Shading;
        let depth = if shading {
            io.draw("depth", DEPTH)
        } else {
            io.read("depth", DEPTH)
        };
        Self {
            depth,
            color: shading.then(|| io.draw("color", SCENE_COLOR)),
            batch: io.read("object_batch", helio_mesh_api::OBJECT_BATCH),
            culled: io.read("culled_batch", helio_mesh_api::CULLED_BATCH),
            vertices: io.scene(helio_mesh_api::MESH_VERTICES),
            indices: io.scene(helio_mesh_api::MESH_INDICES),
            pool_vertices: io.scene(helio_mesh_api::MESH_POOL_VERTICES),
            skin: io.scene(helio_mesh_api::SKIN_CACHE),
            skin_rows: io.scene(helio_mesh_api::SKIN_CACHE_ROWS),
            cut_away: io.scene(helio_mesh_api::MESH_CUT_AWAY),
            spaces: io.host(COORDINATE_SPACES.name, COORDINATE_SPACES),
            materials: io.scene(helio_mats::MATERIALS),
            table: io.maybe("material_textures", helio_mats::MATERIAL_TABLE),
            lit: shading.then(|| LitIo {
                lights: io.scene(helio_light_api::SCENE_LIGHTS),
                zbins: io.maybe("light_zbin_data", helio_light_api::LIGHT_ZBIN_DATA),
                sun_maps: io.optional("sun_occlusion_maps", helio_light_api::SUN_OCCLUSION_MAPS),
                sun_pages: io.optional("sun_occlusion_pages", helio_light_api::SUN_OCCLUSION_PAGES),
                sun_frame: io.optional("sun_occlusion_frame", helio_light_api::SUN_OCCLUSION_FRAME),
                sky: io.optional("sky_frame", SKY_FRAME),
                environment: io.host(ENVIRONMENT.name, ENVIRONMENT),
                lamps: ForwardLamps::declare(io),
            }),
        }
    }
}

/// The ports of the forward drawer, shading or recording texture feedback.
/// What a node declares with `NodeDescriptor::with_ports`.
pub struct ForwardLitPorts<const FEEDBACK: bool>(());

impl<const FEEDBACK: bool> Ports for ForwardLitPorts<FEEDBACK> {
    fn declare(io: &mut Io) -> Self {
        let role = if FEEDBACK {
            ProgramRole::Feedback
        } else {
            ProgramRole::Shading
        };
        ForwardIo::declare_role(io, role);
        Self(())
    }
}

/// The declarations and handles of a pass of `role`.
pub(crate) fn declare(role: ProgramRole) -> (Vec<PortDecl>, ForwardIo) {
    let mut io = Io::with_params(Vec::new());
    let handles = ForwardIo::declare_role(&mut io, role);
    (io.into_ports(), handles)
}
