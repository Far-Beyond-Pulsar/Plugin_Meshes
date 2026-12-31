//! What each role of the forward program declares ([`ForwardLitPorts`]).

use helio_core::frame_values::{COORDINATE_SPACES, COORDINATE_SPACES_PREV};
use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_frame_api::forward::ForwardTargets;
use helio_frame_api::gbuffer::DEPTH;
use helio_light_api::{ForwardLightPorts, ForwardLighting};
use helio_mats::ProgramRole;
use helio_mesh_api::{CulledBatchFrameData, ObjectBatchFrameData};

pub(crate) struct ForwardIo {
    /// The frame's depth: drawn by the shading pass, read by the feedback pass.
    pub(crate) depth: Port<Texture>,
    /// What the shading pass draws into and lights with; the feedback pass
    /// draws no target.
    pub(crate) lit: Option<(ForwardTargets, ForwardLightPorts)>,
    pub(crate) batch: Port<Value<ObjectBatchFrameData>>,
    pub(crate) culled: Port<Value<CulledBatchFrameData>>,
    pub(crate) vertices: Port<Buffer>,
    pub(crate) indices: Port<Buffer>,
    pub(crate) pool_vertices: Port<Buffer>,
    pub(crate) skin: Port<Buffer>,
    pub(crate) skin_rows: Port<Buffer>,
    pub(crate) cut_away: Port<Buffer>,
    pub(crate) spaces: Port<Buffer>,
    pub(crate) spaces_prev: Port<Buffer>,
    pub(crate) materials: Port<Buffer>,
    pub(crate) table: Opt<Value<helio_mats::table::MaterialTable>>,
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
            lit: shading.then(|| (ForwardTargets::declare(io), ForwardLighting::declare(io))),
            batch: io.read("object_batch", helio_mesh_api::OBJECT_BATCH),
            culled: io.read("culled_batch", helio_mesh_api::CULLED_BATCH),
            vertices: io.scene(helio_mesh_api::MESH_VERTICES),
            indices: io.scene(helio_mesh_api::MESH_INDICES),
            pool_vertices: io.scene(helio_mesh_api::MESH_POOL_VERTICES),
            skin: io.scene(helio_mesh_api::SKIN_CACHE),
            skin_rows: io.scene(helio_mesh_api::SKIN_CACHE_ROWS),
            cut_away: io.scene(helio_mesh_api::MESH_CUT_AWAY),
            spaces: io.host(COORDINATE_SPACES.name, COORDINATE_SPACES),
            spaces_prev: io.host(COORDINATE_SPACES_PREV.name, COORDINATE_SPACES_PREV),
            materials: io.scene(helio_mats::MATERIALS),
            table: io.maybe("material_textures", helio_mats::MATERIAL_TABLE),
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
