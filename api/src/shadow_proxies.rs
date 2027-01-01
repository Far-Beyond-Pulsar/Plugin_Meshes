//! Casters a mesh shadow drawer may draw into a face from a proxy instead of
//! their geometry: a mesh's baked impostor. The impostor feature offers a
//! [`ShadowProxyDrawer`]; the shadow drawer decides, per face on the GPU,
//! which instances cast through it, and calls it inside its static layer. A
//! graph without an offer draws every caster's geometry.

use std::sync::{Arc, Mutex};

use helio_core::DisplayPixels;

/// What the proxies are this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShadowProxyState {
    /// The renderer's [`crate::ImpostorSwitch::size`]: a proxy casts only for
    /// instances no view could draw as geometry where the face is read. On the
    /// display, so what the faces hold is the same at every render scale.
    pub switch_size: DisplayPixels,
    /// Moves when a proxy's content changes, so cached faces are redrawn.
    pub revision: u64,
    /// Vertices of one proxy instance.
    pub vertices: u32,
    /// The owner traces the casters `mesh_traced_caster` names against the
    /// sun itself: they are left out of that sun's faces
    /// ([`ShadowProxyDrawer::traced_sun`]).
    pub traced: bool,
}

/// Proxy slots whose atlases a trace reads (`MESH_TRACED_SLOTS`).
pub const TRACED_SLOTS: u32 = 128;
/// World radius past which a caster is never traced (`MESH_TRACED_MAX_RADIUS`).
pub const TRACED_MAX_RADIUS: f32 = 64.0;
/// Which casters a sun trace takes: the one rule the trace and the casters
/// that leave them out of the sun's faces share.
pub const TRACED_SHADOWS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_traced_shadows", "shaders/traced_shadows.wgsl");

/// Which casters a shadow face may draw from a proxy: the one rule the shadow
/// drawer's cull and the debug view of the casters share.
pub const SHADOW_PROXY_RULE_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use mesh_shadow_proxy_rule",
    "shaders/shadow_proxy_rule.wgsl"
);

/// The pages of a shadow face a sphere can touch: what a moved caster dirties and which casters a
/// redraw of the dirty pages needs.
pub const SHADOW_PAGES_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_shadow_pages", "shaders/shadow_pages.wgsl");

/// What a face's proxies are drawn from.
pub struct ShadowProxyBuffers<'a> {
    /// The shadow views (`LightMatrix`), as the casters read them.
    pub shadow_matrices: &'a wgpu::Buffer,
    pub instances: &'a wgpu::Buffer,
    pub coordinate_spaces: &'a wgpu::Buffer,
    /// A uniform whose first word is the face, selected by a dynamic offset.
    pub face: &'a wgpu::Buffer,
    /// Instance indices; a draw's `first_instance` indexes it.
    pub visible: &'a wgpu::Buffer,
    /// One `DrawIndirectArgs` a slot a region.
    pub args: &'a wgpu::Buffer,
}

/// One face's proxy draws.
#[derive(Clone, Copy, Debug)]
pub struct ShadowProxyFace {
    /// Dynamic offset of the face in [`ShadowProxyBuffers::face`].
    pub face_offset: u32,
    /// Byte offset of the face's first slot in [`ShadowProxyBuffers::args`].
    pub args_offset: u64,
}

/// The owner of the proxies.
pub trait ShadowProxyDrawer: Send + Sync {
    /// Fills `texels` with, per proxy slot, the texels its proxy resolves
    /// across the instance's bounding sphere (0: no proxy in the slot).
    fn slots(&self, texels: &mut Vec<u32>) -> ShadowProxyState;

    /// The buffer starting with `MeshTracedSun`, while
    /// [`ShadowProxyState::traced`] holds.
    fn traced_sun(&self) -> Option<wgpu::Buffer> {
        None
    }

    /// Records the draws of `faces` into the open depth pass, each in its
    /// viewport (`faces` yields them after setting it). `slots` is the length
    /// [`Self::slots`] filled.
    fn draw(
        &self,
        device: &wgpu::Device,
        pass: &mut helio_core::RenderCmds<'_>,
        buffers: &ShadowProxyBuffers<'_>,
        faces: &[(ShadowProxyFace, [u32; 3])],
        slots: u32,
    );
}

/// Most faces a source lists in one frame.
pub const MAX_SOURCE_FACES: usize = 16;

/// One serviced face a [`ShadowCasterSource`] lists the casters of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShadowSourceJob {
    /// The face's row in the shadow matrices.
    pub face: u32,
    /// The dirty bit the face's layer is gated on in the face-dirty words (0: the layer is
    /// rebuilt, list whatever the bits say): the shadow drawer's own rule for its casters.
    pub gate: u32,
}

/// What a source needs of a frame's faces, before it lists any of them.
pub struct ShadowSourceFrame<'a> {
    pub device: &'a wgpu::Device,
    /// The shadow views (`LightMatrix`) the jobs' faces are rows of.
    pub shadow_matrices: &'a wgpu::Buffer,
    /// One `u32` of dirty bits a face.
    pub face_dirty: &'a wgpu::Buffer,
    /// The frame's world origin: faces are relative to it.
    pub origin: [f32; 4],
    /// Writes bytes into a buffer before the frame's work (`PassContext::write_buffer`).
    pub write: &'a dyn Fn(&wgpu::Buffer, u64, &[u8]),
    /// The shadow drawer draws the [`ClusterCasterSource`]'s casters into this frame's sun faces,
    /// so a source must leave them out of its own lists: one caster a plant.
    pub cluster_casters: bool,
}

/// Instances an owner publishes to cast into the sun's static faces from their clusters
/// (`helio_vg_format::VgPublished`: stored foliage's Clade plants). Held by value: handles.
#[derive(Clone)]
pub struct PublishedCasters {
    /// `GpuVgInstance` rows marked `INST_PUBLISHED`; every row past those written is zero.
    pub instances: wgpu::Buffer,
    /// `StaticObjectRow` rows the instances' `object_row` indexes.
    pub objects: wgpu::Buffer,
    /// The composed instances' part rows (`helio_vg_format::composed`).
    pub composed_parts: wgpu::Buffer,
}

/// An owner of casters that have no entry in the object batch and are drawn from clusters. The shadow
/// drawer asks only while its [`ClusterCasterDrawer`] is ready, and only on frames with a sun face to
/// draw.
pub trait ClusterCasterSource: Send + Sync {
    /// Moves when what the source would publish changes (a face that cached it is redrawn).
    fn revision(&self) -> u64;

    /// Records on `cmds`, ahead of the faces, the work that lists the casters, where it changed.
    /// `None`: it has none to add (its setting is off, or nothing is there).
    fn casters(
        &self,
        frame: &ShadowSourceFrame<'_>,
        cmds: &mut helio_core::CommandRecorder<'_>,
    ) -> Option<PublishedCasters>;
}

/// The casters one face draws, as the proxy drawer reads them (a [`ShadowProxyBuffers`] without the
/// shadow matrices, spaces and face index, which the shadow drawer owns).
#[derive(Clone)]
pub struct ShadowSourceLists {
    /// `GpuInstanceData` rows.
    pub instances: wgpu::Buffer,
    /// Row indices; a draw's `first_instance` indexes it.
    pub visible: wgpu::Buffer,
    /// One `DrawIndirectArgs` a proxy slot, from byte 0.
    pub args: wgpu::Buffer,
    /// Proxy slots `args` holds.
    pub slots: u32,
}

/// Casters that have no entry in the object batch (stored foliage): the shadow drawer asks the
/// source for each static face it services, one face at a time (the source's lists are reused by
/// the next face), and draws them with the proxy drawer inside the face's own depth pass.
/// They cast only through [`ShadowProxyDrawer`] (an impostor has to be the way they are seen),
/// only into the sun's faces, and only into a static layer: a source's casters do not move.
pub trait ShadowCasterSource: Send + Sync {
    /// Moves when what the source would list changes (a face that cached a list is redrawn).
    fn revision(&self) -> u64;

    /// Takes the frame's jobs, before any face is listed: what a job needs from the CPU is written
    /// here (`ShadowSourceFrame::write`), once, at `jobs`' positions.
    fn prepare_faces(&self, frame: &ShadowSourceFrame<'_>, jobs: &[ShadowSourceJob]);

    /// Records on `cmds`, ahead of the face's depth pass, the work that lists what job `job` of
    /// [`Self::prepare_faces`] casts. `None`: nothing to draw.
    fn list_face(
        &self,
        device: &wgpu::Device,
        cmds: &mut helio_core::CommandRecorder<'_>,
        job: usize,
    ) -> Option<ShadowSourceLists>;
}

/// What the cluster drawer reads of the scene this frame.
pub struct ClusterCasterFrame<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    /// `GpuVgInstance` rows ([`crate::VG_INSTANCE_ROWS`]).
    pub instances: &'a wgpu::Buffer,
    /// [`crate::STATIC_OBJECTS`].
    pub objects: &'a wgpu::Buffer,
    /// [`crate::SKIN_POSES`]; `None`: nothing is skinned.
    pub poses: Option<&'a wgpu::Buffer>,
    /// The frame's coordinate spaces (`helio_core::frame_values::COORDINATE_SPACES`).
    pub spaces: &'a wgpu::Buffer,
    /// The `materials` rows and the texture table the cut-outs are tested with.
    pub materials: &'a wgpu::Buffer,
    pub textures: helio_mats::MaterialTextureBindings<'a>,
    /// One `u32` of dirty bits a face.
    pub face_dirty: &'a wgpu::Buffer,
    /// An owner's casters, which go into every static sun face besides those `casters` marks.
    pub published: Option<&'a PublishedCasters>,
}

/// One layer of one face, and which instances cast into it from their clusters.
pub struct ClusterCasterFace<'a> {
    /// The face's row in `matrices` (`LightMatrix`), the shadow views the layer is drawn with.
    pub face: u32,
    pub matrices: &'a wgpu::Buffer,
    /// A word an object row: `bit` is set in the word of a section the face is to hold. An
    /// instance casts when a section of it is.
    pub casters: &'a wgpu::Buffer,
    pub bit: u32,
    /// The dirty bit the published casters are gated on (0: the layer is rebuilt), as
    /// [`ShadowSourceJob::gate`]. The marked casters are gated by the cull that marked them.
    pub gate: u32,
    /// The depth the face is drawn into (loaded), and its tile there: x, y, size.
    pub view: &'a wgpu::TextureView,
    pub tile: [u32; 3],
    /// The face's layer of moving casters, not its static one.
    pub moving: bool,
    /// The layer is drawn whatever the face's dirty bits say.
    pub rebuilt: bool,
}

/// Draws instances into shadow faces from their clusters (virtual geometry). The shadow drawer
/// decides which instances (one rule for every representation, `caster_cull.wgsl`); the owner cuts
/// their clusters for the face's texels and rasterises them.
pub trait ClusterCasterDrawer: Send + Sync {
    /// Whether this frame's faces may be drawn from clusters; if not, the instances cast their
    /// classic geometry.
    fn ready(&self) -> bool;

    /// Moves when what the instances cast changes (cached faces are drawn again).
    fn revision(&self) -> u64;

    /// Faces that have more to draw than when they were drawn (geometry has streamed since): both
    /// their layers are drawn again. Asked once a frame.
    fn stale_faces(&self, stale: &mut dyn FnMut(usize));

    /// Records `faces`, those of one layer together. Called once a frame at most, with the faces of
    /// every layer.
    fn draw(
        &self,
        frame: &ClusterCasterFrame<'_>,
        cmds: &mut helio_core::CommandRecorder<'_>,
        faces: &[ClusterCasterFace<'_>],
    );
}

/// Most cells along a side one traced caster may cover (`MESH_TRACED_GRID_SPAN`).
pub const TRACED_GRID_SPAN: u32 = 32;
/// The build counters' word the traced casters are counted in (`MESH_TRACED_COUNT_TREES`).
pub const TRACED_COUNT_TREES: u32 = 2;
/// Words of [`TracedGather::dispatches`] (`MESH_TRACED_DISPATCH_WORDS`).
pub const TRACED_DISPATCH_WORDS: u32 = 12;
/// [`TracedTree::instance`] of a caster with no instance row, placed by its own fields (`MESH_TRACED_PLACED`).
pub const TRACED_PLACED: u32 = u32::MAX;

/// A caster in the sun tracer's grid (`TracedTree` of `mesh_traced_shadows`): its box's sphere in frame space,
/// its proxy slot, the cells it covers, and, for a [`TRACED_PLACED`] caster, its placement: an
/// offset from `origin` in frame space goes to mesh space by the 3x3 matrix `size` and `home` pack
/// (`mesh_traced_placed`), which may turn, stretch and mirror.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TracedTree {
    pub center: [f32; 3],
    pub radius: f32,
    pub instance: u32,
    pub slot: u32,
    pub lo: u32,
    pub hi: u32,
    pub origin: [f32; 3],
    pub size: u32,
    pub home: [u32; 4],
}

/// Bytes of a [`TracedTree`].
pub const TRACED_TREE_BYTES: u64 = 64;

const _: () = assert!(std::mem::size_of::<TracedTree>() as u64 == TRACED_TREE_BYTES);

/// The grid a [`TracedCasterSource`] adds its casters to, on a frame that builds it: after the builder has
/// cleared the cells and listed its own casters, before it lays the cells out.
pub struct TracedGather<'a> {
    pub device: &'a wgpu::Device,
    /// `TracedFrame`: the sun, the window across it.
    pub frame: &'a wgpu::Buffer,
    /// The build counters (`array<atomic<u32>, 16>`): a caster is counted in [`TRACED_COUNT_TREES`], which gives
    /// its index in `trees`.
    pub counts: &'a wgpu::Buffer,
    /// The cells (`offset`, `atomic count`): a caster adds one to the count of each cell it covers.
    pub cells: &'a wgpu::Buffer,
    pub trees: &'a wgpu::Buffer,
    /// The builder's dispatch words ([`TRACED_DISPATCH_WORDS`]): word 0 is not 0 on a frame that builds.
    pub dispatches: &'a wgpu::Buffer,
    /// The frame's world origin: the grid is relative to it.
    pub origin: [f32; 4],
    /// Writes bytes into a buffer before the frame's work (`PassContext::write_buffer`).
    pub write: &'a dyn Fn(&wgpu::Buffer, u64, &[u8]),
}

/// Casters of the sun tracer that have no instance row (stored foliage): offered to the impostor feature,
/// which asks each on every frame it may build its grid to list the casters in the window into it, placed
/// ([`TRACED_PLACED`]). They cast only through the tracer: an owner that offers one leaves the same casters
/// out of the sun's faces.
pub trait TracedCasterSource: Send + Sync {
    /// Moves when what the source would list changes (the grid is built again).
    fn revision(&self) -> u64;

    /// The most casters it may add to one build (the builder sizes `trees` and the references for them).
    fn capacity(&self) -> u32;

    /// Records the work that adds the casters in `grid`'s window, doing nothing unless the grid builds this
    /// frame (`dispatches` word 0).
    fn gather(&self, cmds: &mut helio_core::CommandRecorder<'_>, grid: &TracedGather<'_>);
}

#[derive(Default)]
struct Offers {
    drawer: Option<Arc<dyn ShadowProxyDrawer>>,
    sources: Vec<(&'static str, Arc<dyn ShadowCasterSource>)>,
    traced: Vec<(&'static str, Arc<dyn TracedCasterSource>)>,
    clusters: Option<Arc<dyn ClusterCasterDrawer>>,
    cluster_source: Option<Arc<dyn ClusterCasterSource>>,
}

/// The graph's offer of proxies: the offering feature sets it, the shadow
/// drawer reads it. Clones share it.
#[derive(Clone, Default)]
pub struct ShadowProxies(Arc<Mutex<Offers>>);

impl ShadowProxies {
    fn offers(&self) -> std::sync::MutexGuard<'_, Offers> {
        self.0.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn offer(&self, drawer: Arc<dyn ShadowProxyDrawer>) {
        self.offers().drawer = Some(drawer);
    }

    pub fn drawer(&self) -> Option<Arc<dyn ShadowProxyDrawer>> {
        self.offers().drawer.clone()
    }

    pub fn offer_clusters(&self, drawer: Arc<dyn ClusterCasterDrawer>) {
        self.offers().clusters = Some(drawer);
    }

    pub fn clusters(&self) -> Option<Arc<dyn ClusterCasterDrawer>> {
        self.offers().clusters.clone()
    }

    /// Offers an owner's published casters. One owner: its rows are one set of object and part rows.
    pub fn offer_cluster_source(&self, source: Arc<dyn ClusterCasterSource>) {
        self.offers().cluster_source = Some(source);
    }

    pub fn cluster_source(&self) -> Option<Arc<dyn ClusterCasterSource>> {
        self.offers().cluster_source.clone()
    }

    /// Offers `source` under `name`, replacing the offer of that name (a graph rebuilt offers
    /// again).
    pub fn offer_source(&self, name: &'static str, source: Arc<dyn ShadowCasterSource>) {
        let mut offers = self.offers();
        match offers
            .sources
            .iter_mut()
            .find(|(offered, _)| *offered == name)
        {
            Some(held) => held.1 = source,
            None => offers.sources.push((name, source)),
        }
    }

    /// The offered sources, in the order they were first offered.
    pub fn sources(&self) -> Vec<Arc<dyn ShadowCasterSource>> {
        self.offers()
            .sources
            .iter()
            .map(|(_, source)| Arc::clone(source))
            .collect()
    }

    /// Offers the sun tracer `source` under `name`, replacing the offer of that name.
    pub fn offer_traced(&self, name: &'static str, source: Arc<dyn TracedCasterSource>) {
        let mut offers = self.offers();
        match offers
            .traced
            .iter_mut()
            .find(|(offered, _)| *offered == name)
        {
            Some(held) => held.1 = source,
            None => offers.traced.push((name, source)),
        }
    }

    /// The sun tracer's offered sources, in the order they were first offered.
    pub fn traced_sources(&self) -> Vec<Arc<dyn TracedCasterSource>> {
        self.offers()
            .traced
            .iter()
            .map(|(_, source)| Arc::clone(source))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Idle(u64);

    impl ShadowCasterSource for Idle {
        fn revision(&self) -> u64 {
            self.0
        }
        fn prepare_faces(&self, _: &ShadowSourceFrame<'_>, _: &[ShadowSourceJob]) {}
        fn list_face(
            &self,
            _: &wgpu::Device,
            _: &mut helio_core::CommandRecorder<'_>,
            _: usize,
        ) -> Option<ShadowSourceLists> {
            None
        }
    }

    #[test]
    fn a_source_is_offered_by_name_and_a_second_offer_replaces_it() {
        let proxies = ShadowProxies::default();
        assert!(proxies.sources().is_empty());
        proxies.offer_source("a", Arc::new(Idle(1)));
        proxies.offer_source("b", Arc::new(Idle(2)));
        let revisions =
            |p: &ShadowProxies| p.sources().iter().map(|s| s.revision()).collect::<Vec<_>>();
        assert_eq!(revisions(&proxies), [1, 2]);
        proxies.offer_source("a", Arc::new(Idle(3)));
        assert_eq!(revisions(&proxies), [3, 2], "replaced in place, order kept");
    }

    #[test]
    fn clones_share_the_sources_and_the_drawer_slot() {
        let proxies = ShadowProxies::default();
        let clone = proxies.clone();
        clone.offer_source("a", Arc::new(Idle(7)));
        assert_eq!(proxies.sources().len(), 1);
        assert!(proxies.drawer().is_none());
    }
}
