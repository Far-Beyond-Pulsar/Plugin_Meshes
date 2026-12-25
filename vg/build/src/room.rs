//! What a page has room for: a simplification group is stored in one page, so
//! whatever forms groups adds up its clusters' [`Load`]s.

use std::iter::Sum;
use std::ops::Add;

use helio_vg_format::skin::{CLUSTER_MAX_JOINTS, SKIN_STRIDE};
use helio_vg_format::{
    GpuCluster, GpuClusterBounds, PageHeader, GROUP_MAX_CLUSTERS_LARGE, PAGE_BYTES,
    POS_BLOCK_HEADER_WORDS,
};

/// Bytes of a page for its clusters.
pub const ROOM: usize = PAGE_BYTES as usize - std::mem::size_of::<PageHeader>();

/// What a mesh's clusters take of a page, at most: before positions are packed.
#[derive(Clone, Copy)]
pub struct Footprint {
    cluster: usize,
    vertex: usize,
}

impl Footprint {
    /// Of a mesh with `attribute_stride` bytes of attributes a vertex, which joints move
    /// (`skinned`), or whose vertices name their parts (`parts`).
    pub fn new(attribute_stride: usize, skinned: bool, parts: bool) -> Self {
        // The indices, part bytes and attributes are each padded to a word.
        let padding = 3 * 3;
        let (joints, influences) = if skinned {
            (4 + 2 * CLUSTER_MAX_JOINTS, SKIN_STRIDE)
        } else {
            (0, 0)
        };
        Self {
            cluster: std::mem::size_of::<GpuCluster>()
                + std::mem::size_of::<GpuClusterBounds>()
                + 4 * POS_BLOCK_HEADER_WORDS
                + padding
                + joints,
            vertex: 12 + attribute_stride + influences + usize::from(parts),
        }
    }

    /// What a cluster of `tris` triangles and `verts` vertices takes.
    pub fn load(&self, tris: usize, verts: usize) -> Load {
        Load {
            clusters: 1,
            bytes: self.cluster + verts * self.vertex + tris * 3,
        }
    }

    /// What the cluster of `tris` takes.
    pub fn load_of(&self, tris: &[[u32; 3]]) -> Load {
        let mut verts: Vec<u32> = tris.iter().flatten().copied().collect();
        verts.sort_unstable();
        verts.dedup();
        self.load(tris.len(), verts.len())
    }
}

/// Clusters and the bytes they take of a page, at most.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Load {
    pub clusters: usize,
    pub bytes: usize,
}

impl Load {
    /// Whether one group holds these.
    pub fn fits(&self) -> bool {
        self.clusters <= GROUP_MAX_CLUSTERS_LARGE as usize && self.bytes <= ROOM
    }

    /// How many groups these take at least.
    pub fn groups(&self) -> usize {
        self.clusters
            .div_ceil(GROUP_MAX_CLUSTERS_LARGE as usize)
            .max(self.bytes.div_ceil(ROOM))
    }
}

impl Add for Load {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            clusters: self.clusters + other.clusters,
            bytes: self.bytes + other.bytes,
        }
    }
}

impl Sum for Load {
    fn sum<I: Iterator<Item = Self>>(loads: I) -> Self {
        loads.fold(Self::default(), Add::add)
    }
}
