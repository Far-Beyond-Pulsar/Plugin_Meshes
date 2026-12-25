use helio_core::graph::ports::{Contract, Value};

/// The frame's frustum-culled batch ([`IndirectDispatchFrameData`]).
pub const INDIRECT_DISPATCH: Contract<Value<IndirectDispatchFrameData>> =
    Contract::value("indirect_dispatch", "helio.meshes.indirect_dispatch");

/// Frustum-culled indirect draw args + compacted instance indices --
/// this pass's own output, read ONLY by `helio-pass-occlusion-cull` (the
/// next culling stage). Not for drawing passes -- see `helio_mesh_api::
/// CulledBatchFrameData` for the buffers a pass actually issuing draw
/// calls should read.
#[derive(Clone)]
pub struct IndirectDispatchFrameData {
    /// Per-group indirect draw args, `instance_count` replaced with each
    /// group's frustum-surviving count.
    pub indirect: wgpu::Buffer,
    /// Frustum-culling survivors, packed per draw-call group starting at
    /// that group's `first_instance` offset -- index `instances` (from
    /// `helio_mesh_api::ObjectBatchFrameData`) through this, not
    /// directly.
    pub compacted_indices: wgpu::Buffer,
}
