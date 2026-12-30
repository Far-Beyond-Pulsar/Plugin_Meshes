//! The Clade frame report: the counters the near-plant cull writes while a report is requested
//! (`docs/public/docs/engine-dev/geometry/clade-editor-plan.md`, 3.3), read back two frames late through the cull's existing
//! asynchronous state read-back. The words sit in the cull's `state` buffer from
//! `helio_pass_vg_cull::state::REPORT`; the cull writes them only under `VGC_FLAG_REPORT`, so with
//! no report requested they are zero and the cull's output is unchanged.
//!
//! What is counted, and at which test, is honest to where the cull can see it:
//! * levels: the clusters (and their triangles) the cull emitted for a composed instance, by the
//!   cooked level of the cluster's part row (`composed::KIND_LEVEL_SHIFT`, 7 for level 7 and up);
//! * instances: a composed instance reaching the cull, split into those not yet resident, those an
//!   impostor draws instead, and those walked. Frustum and occlusion rejections of whole placements
//!   are not separable (the cull rejects the hierarchy nodes of a placement): the cull's own node and
//!   cluster counters (`VgCullStats`) carry them;
//! * parts: a cluster of the cut inside the frustum is thinned when none of its parts can be drawn
//!   this frame (`composed::cluster_survives`; it is not emitted), else kept once it passes
//!   occlusion, and then its lead part (its first) is enlarged by under 2x or by more. A count of
//!   clusters, not of individual parts: a kept cluster may hold thinned ones.
//!
//! A level or kept count is taken where a cluster passes the tests, before it takes a bin entry: in a
//! frame whose bins overflow (`stats::VISIBLE_OVERFLOW`, until they grow) the report counts the
//! clusters that found no room as well as the drawn ones.

/// Levels the report keeps apart.
pub const LEVELS: usize = 8;

/// Word indices into the report block.
pub mod word {
    pub const LEVEL_CLUSTERS: u32 = 0;
    pub const LEVEL_TRIANGLES: u32 = 8;
    pub const INSTANCES_WALKED: u32 = 16;
    pub const INSTANCES_NOT_READY: u32 = 17;
    pub const INSTANCES_IMPOSTOR: u32 = 18;
    pub const CLUSTERS_KEPT: u32 = 19;
    pub const CLUSTERS_THINNED: u32 = 20;
    pub const CLUSTERS_ENLARGED: u32 = 21;
    pub const CLUSTERS_ENLARGED_MORE: u32 = 22;
    /// Words in the block (one spare).
    pub const COUNT: u32 = 24;
}

/// An enlargement factor at or under this is no enlargement; over [`ENLARGED_MORE`] is "more".
pub const ENLARGED_MIN: f32 = 1.05;
pub const ENLARGED_MORE: f32 = 2.0;

/// One decoded sample of the report block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CladeFrameReport {
    pub level_clusters: [u32; LEVELS],
    pub level_triangles: [u32; LEVELS],
    pub instances_walked: u32,
    pub instances_not_ready: u32,
    pub instances_impostor: u32,
    pub clusters_kept: u32,
    pub clusters_thinned: u32,
    pub clusters_enlarged: u32,
    pub clusters_enlarged_more: u32,
}

impl CladeFrameReport {
    /// Decodes the block (`words` starts at its first word).
    pub fn from_words(words: &[u32]) -> Option<Self> {
        if words.len() < word::COUNT as usize {
            return None;
        }
        let w = |i: u32| words[i as usize];
        Some(Self {
            level_clusters: std::array::from_fn(|l| w(word::LEVEL_CLUSTERS + l as u32)),
            level_triangles: std::array::from_fn(|l| w(word::LEVEL_TRIANGLES + l as u32)),
            instances_walked: w(word::INSTANCES_WALKED),
            instances_not_ready: w(word::INSTANCES_NOT_READY),
            instances_impostor: w(word::INSTANCES_IMPOSTOR),
            clusters_kept: w(word::CLUSTERS_KEPT),
            clusters_thinned: w(word::CLUSTERS_THINNED),
            clusters_enlarged: w(word::CLUSTERS_ENLARGED),
            clusters_enlarged_more: w(word::CLUSTERS_ENLARGED_MORE),
        })
    }

    /// Clusters and triangles over every level.
    pub fn totals(&self) -> (u32, u32) {
        (
            self.level_clusters.iter().sum(),
            self.level_triangles.iter().sum(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_block_decodes_each_word_to_its_field() {
        let words: Vec<u32> = (0..word::COUNT).map(|i| 100 + i).collect();
        let r = CladeFrameReport::from_words(&words).unwrap();
        assert_eq!(r.level_clusters[0], 100);
        assert_eq!(r.level_clusters[7], 107);
        assert_eq!(r.level_triangles[0], 108);
        assert_eq!(r.level_triangles[7], 115);
        assert_eq!(r.instances_walked, 116);
        assert_eq!(r.instances_not_ready, 117);
        assert_eq!(r.instances_impostor, 118);
        assert_eq!(r.clusters_kept, 119);
        assert_eq!(r.clusters_thinned, 120);
        assert_eq!(r.clusters_enlarged, 121);
        assert_eq!(r.clusters_enlarged_more, 122);
        assert!(CladeFrameReport::from_words(&words[..23]).is_none());
        assert_eq!(
            CladeFrameReport::from_words(&[0; 24]).unwrap(),
            CladeFrameReport::default()
        );
    }
}
