//! The final, fully-culled (frustum + Hi-Z occlusion), per-range-compacted
//! indirect draw args and compacted instance indices -- what every pass that actually issues
//! `multi_draw_indexed_indirect` calls (`helio-pass-gbuffer`, `helio-pass-
//! shadow` and its `-cull`/`-dirty` siblings, `helio-pass-transparent`,
//! `helio-pass-forward-lit`, `helio-pass-portal-cull`/`-instances`) should
//! read. Produced by `helio-pass-
//! occlusion-cull`'s `OcclusionCullPass` from `helio-pass-indirect-
//! dispatch`'s `IndirectDispatchFrameData`.
//!
//! The meshes' contract, as [`crate::ObjectBatchFrameData`].
use helio_core::graph::ports::{Contract, Value};

/// The frame's culled batch ([`CulledBatchFrameData`]).
pub const CULLED_BATCH: Contract<Value<CulledBatchFrameData>> =
    Contract::value("culled_batch", "helio.meshes.culled_batch");

#[derive(Clone)]
pub struct CulledBatchFrameData {
    /// Per-range packed indirect args for groups with at least one surviving
    /// instance. Unused tail slots have zero `instance_count` for non-count
    /// multi-draw fallbacks.
    pub indirect: wgpu::Buffer,
    /// Final surviving instance slots, packed per draw-call group -- index
    /// `instances` (from [`crate::ObjectBatchFrameData`]) through this.
    pub compacted_indices: wgpu::Buffer,
    /// The same surviving draws, packed per material key at fixed offsets:
    /// what passes drawing one pipeline per material use.
    pub segments: crate::DrawSegments,
}

/// The instances last frame's depth hid and this frame's shows, as [`CULLED_BATCH`]: drawn after
/// what hides them. Once found they are part of the frame's culled batch too, for the passes after.
pub const RECOVERED_BATCH: Contract<Value<CulledBatchFrameData>> =
    Contract::value("recovered_batch", "helio.meshes.recovered_batch");

/// Whether the graph has both nodes that make up for a test against last frame's depth: the one
/// that tests again and the one that draws what it finds. Without them the cull may only hide
/// what cannot have changed. Shared between the nodes as they build.
#[derive(Clone, Default)]
pub struct Recovery(std::sync::Arc<[std::sync::atomic::AtomicBool; 2]>);

impl Recovery {
    pub fn tests_again(&self) {
        self.0[0].store(true, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn draws(&self) {
        self.0[1].store(true, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn complete(&self) -> bool {
        self.0
            .iter()
            .all(|part| part.load(std::sync::atomic::Ordering::Relaxed))
    }
}

/// Where the hidden meshes are tested again among the G-buffer phase's drawers: after the terrain
/// (40), so that what a hill hides stays hidden, and before virtual geometry, which they hide.
pub const RECOVER_ORDER: i32 = 42;
/// Where those found are drawn.
pub const RECOVERED_DRAWER_ORDER: i32 = RECOVER_ORDER + 1;
