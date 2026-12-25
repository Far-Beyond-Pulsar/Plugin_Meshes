//! Partition one DAG level's clusters into simplification groups.
//!
//! A group's locked border (the vertices it shares with other groups) is
//! what limits how far it can simplify, so partitions should be compact
//! and have short borders. `meshopt_partitionClusters` does this on the
//! shared-vertex graph (by position, so attribute seams do not cut it),
//! weighted by spatial proximity so disconnected pieces still group with their
//! neighbours.
//!
//! Group size: small groups switch level of detail in small steps, so the cut
//! follows the error more closely, but every border between two groups is
//! locked. How much a border costs depends on the mesh. The locked share of a
//! group's vertices is the share its clusters have in common with others,
//! over the square root of its size (its border against its area), and
//! [`group_size`] holds that at what [`LARGEST_GROUP`] clusters of a closed
//! surface have at its first level. Leaves share next to nothing, lock next to nothing, and go in
//! the smallest groups. While the whole level fits one group it becomes one
//! group, with no interior border at all.

use std::collections::HashMap;

use crate::dag::ClusterNode;
use crate::mesh::VertexStore;
use crate::room::{Load, ROOM};

/// Clusters per group on a closed surface.
const LARGEST_GROUP: usize = 16;
/// Clusters per group where they share no vertices: half of four is two full
/// clusters, the fewest that can be cut anew.
pub(crate) const SMALLEST_GROUP: usize = 4;
/// The share of a full, compact cluster's vertices that others have too, on a
/// closed surface (measured on scanned statues: 0.45 at the first level, 0.6 to
/// 0.76 at coarser ones, whose borders are ragged).
const CLOSED_SHARE: f32 = 0.45;

/// Clusters per group the partitioner aims for, where clusters share `shared`
/// of their vertices.
fn group_size(shared: f32) -> usize {
    let size = LARGEST_GROUP as f32 * (shared / CLOSED_SHARE).powi(2);
    (size.round() as usize).clamp(SMALLEST_GROUP, LARGEST_GROUP)
}

/// The share of the clusters' vertices that more than one of them uses.
/// `indices` holds `counts[i]` vertices of `positions` for each cluster.
fn shared_share(indices: &[u32], counts: &[u32], positions: usize) -> f32 {
    let mut users = vec![0u32; positions];
    let mut last = vec![u32::MAX; positions];
    let mut corner = 0;
    for (cluster, &n) in counts.iter().enumerate() {
        for &v in &indices[corner..corner + n as usize] {
            if std::mem::replace(&mut last[v as usize], cluster as u32) != cluster as u32 {
                users[v as usize] += 1;
            }
        }
        corner += n as usize;
    }
    let shared: u32 = users.iter().filter(|&&n| n > 1).sum();
    shared as f32 / users.iter().sum::<u32>().max(1) as f32
}

/// Returns groups of ids taken from `cur` (each id indexes `clusters`), none
/// larger than a page holds. `loads` is what each of `cur` takes of one.
pub fn partition(
    vs: &VertexStore,
    cur: &[u32],
    clusters: &[ClusterNode],
    loads: &[Load],
) -> Vec<Vec<u32>> {
    let level: Load = loads.iter().copied().sum();
    if level.fits() {
        return vec![cur.to_vec()];
    }
    let load: HashMap<u32, Load> = cur.iter().copied().zip(loads.iter().copied()).collect();
    // Position ids of the level, compacted.
    let mut pids: Vec<u32> = cur
        .iter()
        .flat_map(|&c| clusters[c as usize].tris.iter().flatten())
        .map(|&v| vs.pid[v as usize])
        .collect();
    pids.sort_unstable();
    pids.dedup();
    let mut positions = vec![[0.0f32; 3]; pids.len()];
    let mut indices = Vec::new();
    let mut counts = Vec::with_capacity(cur.len());
    for &c in cur {
        let tris = &clusters[c as usize].tris;
        for &v in tris.iter().flatten() {
            let l = pids.binary_search(&vs.pid[v as usize]).unwrap();
            positions[l] = vs.pos[v as usize];
            indices.push(l as u32);
        }
        counts.push(tris.len() as u32 * 3);
    }
    let vertices = meshopt::VertexDataAdapter::new(bytemuck::cast_slice(&positions), 12, 0)
        .expect("packed float3 positions");
    // The partitioner may exceed its target by a third.
    let in_a_page = ROOM * cur.len() / level.bytes;
    let target = group_size(shared_share(&indices, &counts, positions.len()))
        .min(in_a_page * 3 / 4)
        .max(1);
    let mut part = vec![0u32; cur.len()];
    let n =
        meshopt::partition_clusters_with_positions(&mut part, &indices, &counts, &vertices, target);
    let mut groups: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (&c, &p) in cur.iter().zip(&part) {
        groups[p as usize].push(c);
    }
    groups.retain(|g| !g.is_empty());
    // The page bound is hard: halve any group that still exceeds it
    // (spatially, so the halves stay compact).
    let mut out = Vec::with_capacity(groups.len());
    while let Some(mut g) = groups.pop() {
        if g.iter().map(|c| load[c]).sum::<Load>().fits() {
            out.push(g);
            continue;
        }
        let centre = |c: u32| {
            let s = clusters[c as usize].sphere;
            [s[0], s[1], s[2]]
        };
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for &c in &g {
            let p = centre(c);
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let axis = (0..3)
            .max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])))
            .unwrap();
        g.sort_by(|&a, &b| centre(a)[axis].total_cmp(&centre(b)[axis]).then(a.cmp(&b)));
        let right = g.split_off(g.len() / 2);
        groups.push(g);
        groups.push(right);
    }
    out.sort_by_key(|g| g[0]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A shared vertex counts once for each cluster that has it, however many
    /// of the cluster's corners it is.
    #[test]
    fn shared_vertices_count_once_per_cluster() {
        // Two triangles of one cluster, then one triangle on their edge 1-2.
        let share = shared_share(&[0, 1, 2, 0, 2, 3, 1, 2, 4], &[6, 3], 5);
        assert_eq!(share, 4.0 / 7.0);
        assert_eq!(shared_share(&[0, 1, 2, 3, 4, 5], &[3, 3], 6), 0.0);
    }

    /// The locked share of a group stays the same between the two limits.
    #[test]
    fn group_size_follows_what_clusters_share() {
        assert_eq!(group_size(0.0), SMALLEST_GROUP);
        assert_eq!(group_size(CLOSED_SHARE), LARGEST_GROUP);
        assert_eq!(group_size(0.75), LARGEST_GROUP);
        let locked = |s: f32| s / (group_size(s) as f32).sqrt();
        assert!((locked(0.3) - locked(CLOSED_SHARE)).abs() < 0.01);
    }
}
