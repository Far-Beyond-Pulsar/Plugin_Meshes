//! A second source of draws for the meshes' classic G-buffer drawer. The drawer draws the
//! object batch's culled instances, one indirect draw group per mesh section, grouped by
//! material key; an owner of instances of its own (stored foliage: plants in a packed file, with
//! no entity each) offers a [`ClassicInstanceSource`] and the drawer issues the source's draws
//! after the batch's, in the same G-buffer, with the same program and the same material
//! pipelines.
//!
//! What a source lists is the culled batch's own shape ([`crate::CulledBatchFrameData`]):
//!
//! * `instances`: [`crate::GpuInstanceData`] rows (model, normal matrix, bounds, the mesh and
//!   material indices, flags, the object row);
//! * `visible`: `u32` indices into `instances`; a draw's first instance indexes it;
//! * `indirect`: [`crate::DRAW_INDEXED_INDIRECT_STRIDE`]-byte draws, one per mesh section the
//!   source draws (`first_index`, `index_count` and `vertex_offset` of the section in the
//!   shared mesh pools, `instance_count` counted on the GPU, `first_instance` the draw's first
//!   entry of `visible`);
//! * `segments`: the CPU's list of material keys with the contiguous range of draws each key
//!   owns (a [`crate::DrawSegment`]'s `first` and `capacity` count draws). The drawer picks the
//!   key's pipeline from it and issues the range; draws with no instances cost nothing, so the
//!   source need not count its live draws.
//!
//! Sun shadows of the offered instances are not part of this seam: the shadow drawer reads
//! [`crate::ShadowCasterSource`] for them.

use std::sync::{Arc, Mutex};

use crate::DrawSegment;

/// What a source lists this frame.
#[derive(Clone)]
pub struct ClassicSourceBuffers {
    /// [`crate::GpuInstanceData`] rows.
    pub instances: wgpu::Buffer,
    /// `u32` indices into `instances`.
    pub visible: wgpu::Buffer,
    /// The draws ([`crate::DRAW_INDEXED_INDIRECT_STRIDE`] bytes each).
    pub indirect: wgpu::Buffer,
    /// The material keys and the draws each owns, sorted so a key's draws are contiguous.
    pub segments: Arc<[DrawSegment]>,
}

/// An owner of instances the classic G-buffer drawer may draw.
pub trait ClassicInstanceSource: Send + Sync {
    /// Whether the source has anything to draw this frame. The drawer is a member of the graph
    /// (a render pass over the G-buffer) only while a source is live, so an idle source costs
    /// nothing: keep this cheap and make it false whenever nothing will be listed.
    fn live(&self) -> bool;

    /// The lists this frame's passes before the drawer wrote, or `None` when they are not built
    /// yet. Called while the drawer records.
    fn buffers(&self) -> Option<ClassicSourceBuffers>;
}

/// The offers, in the order they were made, each under its name.
type ClassicOffers = Vec<(&'static str, Arc<dyn ClassicInstanceSource>)>;

/// The graph's offers of classic instance sources: owners offer, the drawer reads. Clones share
/// them.
#[derive(Clone, Default)]
pub struct ClassicSources(Arc<Mutex<ClassicOffers>>);

impl ClassicSources {
    /// Offers `source` under `name`, replacing the offer of that name (a graph rebuilt offers
    /// again).
    pub fn offer(&self, name: &'static str, source: Arc<dyn ClassicInstanceSource>) {
        let mut offers = self.0.lock().unwrap_or_else(|p| p.into_inner());
        match offers.iter_mut().find(|(offered, _)| *offered == name) {
            Some(held) => held.1 = source,
            None => offers.push((name, source)),
        }
    }

    /// The offered sources, in the order they were first offered.
    pub fn sources(&self) -> Vec<Arc<dyn ClassicInstanceSource>> {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .map(|(_, source)| Arc::clone(source))
            .collect()
    }

    /// Whether any offered source is live.
    pub fn any_live(&self) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .any(|(_, source)| source.live())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct Source(AtomicBool);
    impl ClassicInstanceSource for Source {
        fn live(&self) -> bool {
            self.0.load(Ordering::Relaxed)
        }
        fn buffers(&self) -> Option<ClassicSourceBuffers> {
            None
        }
    }

    #[test]
    fn an_offer_of_the_same_name_replaces_and_liveness_follows_the_source() {
        let sources = ClassicSources::default();
        assert!(!sources.any_live());
        let idle = Arc::new(Source(AtomicBool::new(false)));
        sources.offer("a", idle.clone());
        assert!(
            !sources.any_live(),
            "an idle source keeps the drawer out of the graph"
        );
        idle.0.store(true, Ordering::Relaxed);
        assert!(sources.any_live());
        sources.offer("a", Arc::new(Source(AtomicBool::new(false))));
        assert_eq!(sources.sources().len(), 1);
        assert!(!sources.any_live(), "the new offer replaced the old one");
    }
}
