//! What each mode of the G-buffer program declares ([`GBufferDrawPorts`]).

use helio_core::frame_values::{COORDINATE_SPACES, COORDINATE_SPACES_PREV};
use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::render_environment::{RenderEnvironment, ENVIRONMENT};
use helio_frame_api::gbuffer::{GBufferTargets, DEPTH};
use helio_mats::ProgramRole;
use helio_mesh_api::{
    CulledBatchFrameData, DrawSegments, ObjectBatchFrameData, PortalOccurrenceFrameData,
};

/// The culled batch's instances.
pub const BATCH: u8 = 0;
/// The instances other plugins offer (`helio_mesh_api::ClassicSources`).
pub const CLASSIC: u8 = 1;
/// The batch's occurrences through the frame's portal chains.
pub const OCCURRENCES: u8 = 2;

/// The instances of the batch that last frame's depth hid and this frame's shows.
pub const RECOVERED: u8 = 3;

/// What the occurrence mode reads beside the batch.
#[derive(Clone, Copy)]
pub(crate) struct OccurrenceIo {
    pub(crate) found: Opt<Value<PortalOccurrenceFrameData>>,
    pub(crate) chains: Port<Buffer>,
    pub(crate) stages: Port<Buffer>,
    pub(crate) mask: Opt<Texture>,
}

#[derive(Clone, Copy)]
pub(crate) struct GBufferIo {
    /// The frame's depth: drawn by a shading pass, read by the feedback pass.
    pub(crate) depth: Port<Texture>,
    /// The G-buffer a shading pass draws; the feedback pass draws no target.
    pub(crate) targets: Option<GBufferTargets>,
    pub(crate) batch: Option<Port<Value<ObjectBatchFrameData>>>,
    pub(crate) culled: Option<Port<Value<CulledBatchFrameData>>>,
    /// The batch's feedback: the part of the culled draws this run measures.
    pub(crate) feedback_draws: Option<Opt<Value<DrawSegments>>>,
    /// The offered instances' feedback: the same part of each source's draws.
    pub(crate) classic_feedback: Option<Opt<Value<crate::feedback_draws::ClassicFeedbackDraws>>>,
    pub(crate) occurrences: Option<OccurrenceIo>,
    pub(crate) vertices: Port<Buffer>,
    pub(crate) indices: Port<Buffer>,
    pub(crate) pool_vertices: Port<Buffer>,
    pub(crate) skin: Port<Buffer>,
    pub(crate) skin_rows: Port<Buffer>,
    pub(crate) cut_away: Port<Buffer>,
    pub(crate) materials: Port<Buffer>,
    pub(crate) lights: Port<Buffer>,
    pub(crate) table: Opt<Value<helio_mats::table::MaterialTable>>,
    pub(crate) environment: Port<Value<RenderEnvironment>>,
    pub(crate) spaces: Port<Buffer>,
    pub(crate) spaces_prev: Port<Buffer>,
    /// Baked lighting's lightmap regions; one row with no lightmap without one.
    pub(crate) lightmap: Port<Buffer>,
}

impl GBufferIo {
    fn declare_mode(io: &mut Io, role: ProgramRole, source: u8) -> Self {
        let (targets, depth) = if role == ProgramRole::Shading {
            (Some(GBufferTargets::declare(io)), io.draw("depth", DEPTH))
        } else {
            (None, io.read("depth", DEPTH))
        };
        let batch =
            (source != CLASSIC).then(|| io.read("object_batch", helio_mesh_api::OBJECT_BATCH));
        let culled = match source {
            BATCH => Some(io.read("culled_batch", helio_mesh_api::CULLED_BATCH)),
            RECOVERED => Some(io.read("recovered_batch", helio_mesh_api::RECOVERED_BATCH)),
            _ => None,
        };
        let feedback_draws = (source == BATCH && role == ProgramRole::Feedback)
            .then(|| io.maybe("mesh_feedback_draws", crate::feedback_draws::FEEDBACK_DRAWS));
        let classic_feedback = (source == CLASSIC && role == ProgramRole::Feedback).then(|| {
            io.maybe(
                "mesh_classic_feedback_draws",
                crate::feedback_draws::CLASSIC_FEEDBACK_DRAWS,
            )
        });
        let occurrences = (source == OCCURRENCES).then(|| OccurrenceIo {
            found: io.maybe(
                "mesh_portal_occurrences",
                helio_mesh_api::PORTAL_OCCURRENCES,
            ),
            chains: io.optional("portal_chains", helio_portal_api::PORTAL_CHAINS),
            stages: io.optional("portal_stages", helio_portal_api::PORTAL_STAGES),
            mask: io.maybe("portal_mask", helio_portal_api::PORTAL_MASK),
        });
        Self {
            depth,
            targets,
            batch,
            culled,
            feedback_draws,
            classic_feedback,
            occurrences,
            vertices: io.scene(helio_mesh_api::MESH_VERTICES),
            indices: io.scene(helio_mesh_api::MESH_INDICES),
            pool_vertices: io.scene(helio_mesh_api::MESH_POOL_VERTICES),
            skin: io.scene(helio_mesh_api::SKIN_CACHE),
            skin_rows: io.scene(helio_mesh_api::SKIN_CACHE_ROWS),
            cut_away: io.scene(helio_mesh_api::MESH_CUT_AWAY),
            materials: io.scene(helio_mats::MATERIALS),
            lights: io.scene(helio_light_api::SCENE_LIGHTS),
            table: io.maybe("material_textures", helio_mats::MATERIAL_TABLE),
            environment: io.host(ENVIRONMENT.name, ENVIRONMENT),
            spaces: io.host(COORDINATE_SPACES.name, COORDINATE_SPACES),
            spaces_prev: io.host(COORDINATE_SPACES_PREV.name, COORDINATE_SPACES_PREV),
            lightmap: io.optional("lightmap_regions", helio_bake_api::LIGHTMAP_REGIONS),
        }
    }
}

/// The ports of the G-buffer program drawing `SOURCE` ([`BATCH`], [`CLASSIC`]
/// or [`OCCURRENCES`]), shading or recording texture feedback. What a node
/// declares with `NodeDescriptor::with_ports`.
pub struct GBufferDrawPorts<const SOURCE: u8, const FEEDBACK: bool>(());

impl<const SOURCE: u8, const FEEDBACK: bool> Ports for GBufferDrawPorts<SOURCE, FEEDBACK> {
    fn declare(io: &mut Io) -> Self {
        let role = if FEEDBACK {
            ProgramRole::Feedback
        } else {
            ProgramRole::Shading
        };
        GBufferIo::declare_mode(io, role, SOURCE);
        Self(())
    }
}

/// The declarations and handles of a pass of `role` drawing `source`.
pub(crate) fn declare(role: ProgramRole, source: u8) -> (Vec<PortDecl>, GBufferIo) {
    let mut io = Io::with_params(Vec::new());
    let handles = GBufferIo::declare_mode(&mut io, role, source);
    (io.into_ports(), handles)
}
