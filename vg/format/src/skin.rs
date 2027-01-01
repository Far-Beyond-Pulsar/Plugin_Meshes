//! The joints that move a skinned asset's vertices, as a page stores them.
//!
//! A cluster of a skinned asset ([`GpuCluster::FLAG_SKINNED`]) has a block after its
//! attribute records (at its attribute offset plus [`crate::ATTR_STRIDE`] bytes a vertex):
//!
//! | words | what |
//! |---|---|
//! | 1 | the number of joints `n` that move any of its vertices |
//! | `ceil(n / 2)` | those joints, ascending, two 16-bit rows of the skeleton a word |
//! | 2 a vertex | four bytes naming joints of that list, then their four weights in 255ths |
//!
//! The list is what culling needs of a posed cluster: a vertex's place is a weighted
//! mean of where each of its joints takes it, so the cluster lies inside the boxes its
//! rest box has under each joint of the list. One joint moves a cluster as a whole, so
//! its backface cone turns with it; of several the builder stores none.

//!
//! # The pose table
//!
//! `vg_poses`, an `array<vec4<u32>>`: a [`PoseRow`] for each mesh instance (by its entity
//! row, the first word of its object rows), then the poses the rows point into, each joint
//! the three rows of an affine matrix ([`JOINT_ROWS`]). Rows may share a pose: a crowd
//! that moves together holds one. [`WGSL`] reads it, and [`blend`] is its twin here.

use crate::GpuCluster;
use bytemuck::{Pod, Zeroable};

/// Places a skinned instance's vertices; append after [`crate::DECODE_WGSL`] with
/// [`poses_binding_wgsl`] before it.
pub const WGSL: &str = include_str!("../shaders/vg_skin.wgsl");

/// Declares the pose table [`WGSL`] reads.
pub fn poses_binding_wgsl(group: u32, binding: u32) -> String {
    format!("@group({group}) @binding({binding}) var<storage, read> vg_poses: array<vec4<u32>>;\n")
}

/// Rows of the pose table a joint's matrix takes.
pub const JOINT_ROWS: u32 = 3;

/// A mesh instance's row of the pose table (WGSL `VgPose`). All zero, as a row never
/// written: shown at rest.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct PoseRow {
    /// The table's row the pose's matrices start at.
    pub now: u32,
    /// The same of the pose shown the frame before, for motion vectors.
    pub before: u32,
    /// How many joints each has; 0: the rest pose.
    pub joints: u32,
    pub _pad: u32,
}

/// A joint's matrix of a pose: the rows of an affine matrix from the rest pose to it.
pub type JointRows = [[f32; 4]; JOINT_ROWS as usize];

/// The matrix that moves a vertex of these influences in `pose` (WGSL `vg_skin_blend`).
pub fn blend(vertex: &Influences, pose: &[JointRows]) -> JointRows {
    let mut sum: JointRows = [[0.0; 4]; 3];
    let mut total = 0.0;
    for (&joint, &weight) in vertex.joints.iter().zip(&vertex.weights) {
        let Some(rows) = pose.get(usize::from(joint)).filter(|_| weight > 0) else {
            continue;
        };
        let weight = f32::from(weight);
        for (to, row) in sum.iter_mut().flatten().zip(rows.iter().flatten()) {
            *to += row * weight;
        }
        total += weight;
    }
    if total == 0.0 {
        return [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
    }
    sum.map(|row| row.map(|x| x * (1.0 / total)))
}

/// The most joints that move one vertex.
pub const INFLUENCES: usize = 4;
/// What a vertex's weights sum to.
pub const WEIGHT_ONE: u32 = 255;
/// The most joints one cluster may list (a byte names one).
pub const CLUSTER_MAX_JOINTS: usize = 256;
/// Bytes a vertex takes in a cluster's skin block.
pub const SKIN_STRIDE: usize = 8;

/// The joints that move a vertex: rows of the skeleton, the heaviest first, and their
/// weights in 255ths, which sum to [`WEIGHT_ONE`]. A joint without weight is row 0.
///
/// Equal influences are equal bytes, so a vertex two clusters share is posed by the same
/// operations in the same order in both, to the same bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Influences {
    pub joints: [u16; INFLUENCES],
    pub weights: [u8; INFLUENCES],
}

impl Influences {
    /// Moved by one joint alone.
    pub const fn rigid(joint: u16) -> Self {
        Self {
            joints: [joint, 0, 0, 0],
            weights: [WEIGHT_ONE as u8, 0, 0, 0],
        }
    }

    /// The heaviest [`INFLUENCES`] of `of`, each joint once, with their weights made to
    /// sum to one; `None` when no weight is positive.
    pub fn of(of: impl IntoIterator<Item = (u16, f32)>) -> Option<Self> {
        let mut all: Vec<(u16, f32)> = Vec::new();
        for (joint, weight) in of {
            if weight.is_nan() || weight <= 0.0 {
                continue;
            }
            match all.iter_mut().find(|(j, _)| *j == joint) {
                Some((_, w)) => *w += weight,
                None => all.push((joint, weight)),
            }
        }
        let heaviest = |a: &(u16, f32), b: &(u16, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        all.sort_unstable_by(heaviest);
        all.truncate(INFLUENCES);
        let sum: f32 = all.iter().map(|x| x.1).sum();
        if !sum.is_finite() || sum <= 0.0 {
            return None;
        }
        // Rounded down, what is left over going to those that lost most.
        let mut parts: Vec<(u16, u32, f32)> = all
            .iter()
            .map(|&(joint, w)| {
                let exact = w / sum * WEIGHT_ONE as f32;
                (joint, exact as u32, exact.fract())
            })
            .collect();
        let short = WEIGHT_ONE.saturating_sub(parts.iter().map(|p| p.1).sum());
        let mut order: Vec<usize> = (0..parts.len()).collect();
        order.sort_by(|&a, &b| parts[b].2.total_cmp(&parts[a].2).then(a.cmp(&b)));
        for k in 0..short as usize {
            parts[order[k % order.len()]].1 += 1;
        }
        parts.retain(|p| p.1 > 0);
        parts.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut out = Self {
            joints: [0; INFLUENCES],
            weights: [0; INFLUENCES],
        };
        for (k, (joint, weight, _)) in parts.into_iter().enumerate() {
            out.joints[k] = joint;
            out.weights[k] = weight as u8;
        }
        Some(out)
    }

    /// The joints with a weight, and it as a fraction of one.
    pub fn iter(&self) -> impl Iterator<Item = (u16, f32)> + '_ {
        self.joints
            .iter()
            .zip(&self.weights)
            .filter(|(_, w)| **w > 0)
            .map(|(&j, &w)| (j, f32::from(w) / WEIGHT_ONE as f32))
    }
}

/// The skin block of a cluster whose vertices have these influences; `None` when more
/// than [`CLUSTER_MAX_JOINTS`] joints move them.
pub fn encode(vertices: &[Influences]) -> Option<Vec<u8>> {
    let mut joints: Vec<u16> = vertices
        .iter()
        .flat_map(|v| v.iter().map(|x| x.0))
        .collect();
    joints.sort_unstable();
    joints.dedup();
    if joints.len() > CLUSTER_MAX_JOINTS {
        return None;
    }
    let mut out = (joints.len() as u32).to_le_bytes().to_vec();
    out.extend(joints.iter().flat_map(|j| j.to_le_bytes()));
    out.resize(out.len().next_multiple_of(4), 0);
    for v in vertices {
        // A joint without weight is named as the first, which exists.
        out.extend(v.joints.iter().zip(&v.weights).map(|(j, &w)| {
            if w == 0 {
                0
            } else {
                joints.partition_point(|x| x < j) as u8
            }
        }));
        out.extend(v.weights);
    }
    Some(out)
}

/// The joints a cluster's skin block lists and its vertices' influences; `None` when
/// `block` is too short or names a joint it does not list.
pub fn decode(block: &[u8], vertices: usize) -> Option<(Vec<u16>, Vec<Influences>)> {
    let count = u32::from_le_bytes(block.get(..4)?.try_into().ok()?) as usize;
    if count > CLUSTER_MAX_JOINTS {
        return None;
    }
    let joints: Vec<u16> = block
        .get(4..4 + count * 2)?
        .chunks_exact(2)
        .map(|j| u16::from_le_bytes([j[0], j[1]]))
        .collect();
    let at = (4 + count * 2).next_multiple_of(4);
    let influences = block
        .get(at..at + vertices * SKIN_STRIDE)?
        .chunks_exact(SKIN_STRIDE)
        .map(|v| {
            let mut out = Influences {
                joints: [0; INFLUENCES],
                weights: [v[4], v[5], v[6], v[7]],
            };
            for k in 0..INFLUENCES {
                if out.weights[k] > 0 {
                    out.joints[k] = *joints.get(v[k] as usize)?;
                }
            }
            Some(out)
        })
        .collect::<Option<_>>()?;
    Some((joints, influences))
}

/// Bytes of the skin block at the start of `block`, for a cluster of `vertices`.
pub fn block_bytes(block: &[u8], vertices: usize) -> Option<usize> {
    let count = u32::from_le_bytes(block.get(..4)?.try_into().ok()?) as usize;
    (count <= CLUSTER_MAX_JOINTS)
        .then(|| (4 + count * 2).next_multiple_of(4) + vertices * SKIN_STRIDE)
}

/// Where a cluster's skin block starts, from its attribute offset; `stride` is the asset's
/// attribute stride, [`crate::ATTR_STRIDE`] in one the GPU draws.
pub fn block_offset(attribute_offset: u32, stride: u32, cluster: &GpuCluster) -> u32 {
    // Both come from a file: a damaged one gives an offset past any page.
    attribute_offset
        .saturating_add(cluster.vert_count().saturating_mul(stride))
        .checked_next_multiple_of(4)
        .unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_blend_keeps_what_its_joints_agree_on() {
        let shift = |x: f32| {
            [
                [1.0, 0.0, 0.0, x],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ]
        };
        let pose = [shift(1.0), shift(3.0)];
        let half = Influences {
            joints: [0, 1, 0, 0],
            weights: [128, 127, 0, 0],
        };
        let b = blend(&half, &pose);
        assert!((b[0][0] - 1.0).abs() < 1e-6 && (b[0][3] - (128.0 + 381.0) / 255.0).abs() < 1e-6);
        // A joint the pose lacks moves nothing; none of them is the rest pose.
        assert_eq!(
            blend(
                &Influences {
                    joints: [1, 7, 0, 0],
                    ..half
                },
                &pose
            ),
            shift(3.0)
        );
        assert_eq!(blend(&Influences::rigid(9), &pose), shift(0.0));
    }

    #[test]
    fn the_wgsl_validates() {
        let src = format!(
            "{}\n{}{}{}\n{WGSL}\n@group(0) @binding(3) var<storage, read_write> out: array<vec4<f32>>;\n\
             @compute @workgroup_size(1) fn main() {{\n    let c = vgd_load_cluster(1u);\n    let s = vgd_skin(1u, c);\n    let p = vg_pose_of(2u);\n    out[0] = vg_skin_blend(s, 3u, p.now, p.joints) * vec4<f32>(1.0);\n}}\n",
            crate::WGSL,
            crate::decode_bindings_wgsl(0, 0, 1),
            poses_binding_wgsl(0, 2),
            crate::DECODE_WGSL,
        );
        let module = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    }

    #[test]
    fn influences_keep_the_four_heaviest_and_sum_to_one() {
        let of = |x: &[(u16, f32)]| Influences::of(x.iter().copied()).unwrap();
        assert_eq!(of(&[(7, 1.0)]), Influences::rigid(7));
        // A joint named twice counts once, with both weights.
        assert_eq!(
            of(&[(3, 0.25), (9, 0.5), (3, 0.25)]),
            of(&[(9, 0.5), (3, 0.5)])
        );
        let five = of(&[(1, 0.1), (2, 0.3), (3, 0.2), (4, 0.25), (5, 0.15)]);
        assert_eq!(five.joints, [2, 4, 3, 5]);
        assert_eq!(
            five.weights.iter().map(|w| u32::from(*w)).sum::<u32>(),
            WEIGHT_ONE
        );
        // Thirds do not divide 255ths evenly in f32; the sum holds all the same.
        for n in 1..=4u16 {
            let v = of(&(0..n).map(|j| (j, 1.0 / f32::from(n))).collect::<Vec<_>>());
            assert_eq!(
                v.weights.iter().map(|w| u32::from(*w)).sum::<u32>(),
                WEIGHT_ONE
            );
        }
        assert_eq!(Influences::of([(1, 0.0), (2, f32::NAN)]), None);
    }

    #[test]
    fn a_skin_block_reads_back() {
        let v: Vec<Influences> = (0..100u16)
            .map(|i| Influences::of([(i * 5, 0.6), (i / 3, 0.3), (400, 0.1)]).unwrap())
            .collect();
        let block = encode(&v).unwrap();
        assert_eq!(block.len() % 4, 0);
        assert_eq!(block_bytes(&block, v.len()), Some(block.len()));
        let (joints, back) = decode(&block, v.len()).unwrap();
        assert_eq!(back, v);
        assert!(joints.windows(2).all(|w| w[0] < w[1]));
        assert!(decode(&block[..block.len() - 1], v.len()).is_none());
        let many: Vec<Influences> = (0..257).map(Influences::rigid).collect();
        assert!(encode(&many).is_none(), "a byte cannot name 257 joints");
    }
}
