//! Assets cooked from parts with their own level chains (`helio_vg_format::INST_COMPOSED`,
//! `helio_vg_format::composed`).
//!
//! The input is a set of parts (pieces of geometry placed together: a twig's leaves and its stem),
//! each with a chain of levels already cooked elsewhere (finest first, each with its error in the
//! asset's units). The output is an ordinary `.vgeo` whose DAG is one chain a *bundle* of parts:
//!
//! - parts of the same class ([`PartChain::class`]) and chain length are bundled, in space-filling
//!   order, up to [`BUNDLE_TRIANGLES`] triangles at their finest level and
//!   `GpuCluster::MAX_CLUSTER_PARTS` parts; a part with more triangles is a bundle of its own;
//! - each (bundle, level) becomes clusters of up to 128 triangles holding its members' triangles
//!   at that level, so a leaf of a few triangles shares its cluster with its neighbours instead of
//!   filling one alone. Each cluster carries `GpuCluster::FLAG_PARTS`, the bundle's first part row
//!   at that level in its flags (bits `PART_SHIFT..`), and one byte a vertex naming the vertex's
//!   member: the vertex's part row is the first row plus that byte. A pass thins and enlarges each
//!   part per vertex from its row; the cut works per bundle;
//! - the part rows are renumbered so a (bundle, level)'s members' rows are consecutive:
//!   [`PartChainsAsset::rows`] names, for each new row, the row [`part_row`] numbers in the input's
//!   order (the caller writes its part table in the new order);
//! - a (bundle, level) is the group that the next level of the same bundle replaces: the cut picks
//!   a level a bundle by its errors exactly as it picks levels of a simplified mesh (a level's error
//!   the largest of its members' at that level, parent error = the next level's error, the last
//!   level a root). Bundling never coarsens a member: each draws at a level at least as fine as on
//!   its own;
//! - every cluster and group of a bundle uses the bundle's bounding sphere, so the cut's tests
//!   agree across its levels;
//! - every bundle's coarsest level is a root at the asset's top level (all parts resident from the
//!   start), finer levels below it.
//! - a bundle whose level holds more clusters than one page carries is split into lanes: its
//!   triangles of every level go to slabs along its longest axis (cut at quantiles of its finest
//!   level), and each lane is a chain of its own with the bundle's rows, sphere and errors, so
//!   every lane picks the same level as its siblings and the bundle never cracks. A lane empty at a
//!   level draws nothing there.
//!
//! Nothing is simplified here: the levels are the caller's. Parts never share a vertex (a vertex
//! names one part).

use std::collections::BTreeMap;

use helio_vg_format::{GpuCluster, GROUP_MAX_CLUSTERS_LARGE, PAGE_BYTES};

use crate::cluster::cluster_tris;
use crate::dag::{ClusterNode, Dag, Group, NONE};
use crate::math::{bounding_sphere, sphere_union};
use crate::mesh::{BuildError, VertexStore};
use crate::pack::{write_vgeo, BuildOptions};

/// Root clusters a hierarchy leaf holds (as `dag`'s roots).
const ROOT_CHUNK: usize = 8;

/// Most lanes a bundle is split into before the build gives up ([`BuildError::GroupTooLarge`]).
const MAX_LANES: usize = 256;

/// Most triangles a bundle holds at its finest level (four full clusters): bundles of small parts
/// fill their clusters, and the cut still chooses levels for a small neighbourhood at a time.
pub const BUNDLE_TRIANGLES: usize = 512;

/// Clusters one group may hold so its streams surely fit one page (worst case: 128 vertices a
/// cluster, its indices and part bytes included), as `dag`'s levels.
fn group_cap(attribute_stride: usize) -> usize {
    let per_cluster = 64 + 128 * 12 + 128 * attribute_stride + 128 * 6;
    ((PAGE_BYTES as usize - 1024) * 9 / 10 / per_cluster).clamp(8, GROUP_MAX_CLUSTERS_LARGE as usize)
}

/// One level of a part: triangles indexing [`PartChainsInput::positions`], with their material
/// sections, and the level's error (asset units, as a simplified level's).
pub struct PartLevel<'a> {
    pub indices: &'a [u32],
    /// Material section per triangle; empty means section 0.
    pub tri_material: &'a [u32],
    pub error: f32,
}

/// A part: its levels, finest first.
pub struct PartChain<'a> {
    pub levels: Vec<PartLevel<'a>>,
    /// Parts bundle only with parts of the same class (and chain length): the caller's grouping of
    /// parts that thin and enlarge alike (leaves with leaves, tubes with tubes).
    pub class: u32,
}

/// The vertices every part's levels index, and the parts.
pub struct PartChainsInput<'a> {
    pub positions: &'a [[f32; 3]],
    /// `positions.len() * attribute_stride` bytes, copied verbatim (`helio_vg_format::VertexAttr`).
    pub attributes: &'a [u8],
    pub attribute_stride: usize,
    pub parts: &'a [PartChain<'a>],
}

/// What [`build_part_chains`] cooks: the `.vgeo`, and the order of its part rows.
pub struct PartChainsAsset {
    pub vgeo: Vec<u8>,
    /// For each part row the clusters name, the [`part_row`] of the same (part, level) in the
    /// input's order.
    pub rows: Vec<u32>,
}

/// The row of level `level` of part `part` in the input's order: parts in order, each part's
/// levels in order. [`PartChainsAsset::rows`] maps the asset's rows to these.
pub fn part_row(parts: &[PartChain<'_>], part: usize, level: usize) -> u32 {
    (parts[..part].iter().map(|p| p.levels.len()).sum::<usize>() + level) as u32
}

/// A part's levels made ready: its triangles by material, its errors (strictly increasing), its
/// sphere and its finest level's triangle count.
struct Prepared {
    level_tris: Vec<BTreeMap<u32, Vec<[u32; 3]>>>,
    errors: Vec<f32>,
    sphere: [f32; 4],
    finest: usize,
}

/// Errors made strictly increasing along a chain (the cut needs a parent's error above its
/// children's).
fn increasing(errors: impl IntoIterator<Item = f32>) -> Vec<f32> {
    let mut out: Vec<f32> = Vec::new();
    for e in errors {
        let e = e.max(0.0);
        let e = match out.last() {
            Some(&prev) if e <= prev => f32::from_bits(prev.to_bits() + 1),
            _ => e,
        };
        out.push(e);
    }
    out
}

/// Spreads the low 10 bits of `v` to every third bit (a Morton code's axis).
fn spread(v: u32) -> u64 {
    let mut x = u64::from(v & 0x3ff);
    x = (x | (x << 16)) & 0x0300_00ff;
    x = (x | (x << 8)) & 0x0300_f00f;
    x = (x | (x << 4)) & 0x030c_30c3;
    (x | (x << 2)) & 0x0924_9249
}

/// The parts as bundles (module doc): by class and chain length, in Morton order of their
/// spheres' centres, each up to [`BUNDLE_TRIANGLES`] finest triangles and
/// `GpuCluster::MAX_CLUSTER_PARTS` parts.
fn bundles(parts: &[PartChain<'_>], prepared: &[Option<Prepared>]) -> Vec<Vec<usize>> {
    let mut by_kind: BTreeMap<(u32, usize), Vec<usize>> = BTreeMap::new();
    for (pi, p) in prepared.iter().enumerate() {
        if p.is_some() {
            by_kind.entry((parts[pi].class, parts[pi].levels.len())).or_default().push(pi);
        }
    }
    let ready = |pi: usize| prepared[pi].as_ref().expect("prepared parts only");
    let mut out = Vec::new();
    for (_, mut members) in by_kind {
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for &pi in &members {
            let s = ready(pi).sphere;
            for k in 0..3 {
                lo[k] = lo[k].min(s[k]);
                hi[k] = hi[k].max(s[k]);
            }
        }
        let morton = |pi: usize| {
            let s = ready(pi).sphere;
            let q = |k: usize| (((s[k] - lo[k]) / (hi[k] - lo[k]).max(1e-20)) * 1023.0).clamp(0.0, 1023.0) as u32;
            spread(q(0)) | (spread(q(1)) << 1) | (spread(q(2)) << 2)
        };
        members.sort_by_key(|&pi| (morton(pi), pi));
        let mut bundle: Vec<usize> = Vec::new();
        let mut triangles = 0usize;
        for pi in members {
            let t = ready(pi).finest;
            if !bundle.is_empty() && (bundle.len() >= GpuCluster::MAX_CLUSTER_PARTS as usize || triangles + t > BUNDLE_TRIANGLES) {
                out.push(std::mem::take(&mut bundle));
                triangles = 0;
            }
            bundle.push(pi);
            triangles += t;
        }
        if !bundle.is_empty() {
            out.push(bundle);
        }
    }
    out
}

/// The DAG of `input` (see the module doc) and its part rows' order ([`PartChainsAsset::rows`]).
pub fn part_chain_dag(input: &PartChainsInput<'_>) -> Result<(Dag, Vec<u32>), BuildError> {
    let n = input.positions.len();
    if input.attributes.len() != n * input.attribute_stride {
        return Err(BuildError::BadAttributeArray);
    }
    if input.parts.iter().all(|p| p.levels.is_empty()) {
        return Err(BuildError::EmptyMesh);
    }
    let row_count: usize = input.parts.iter().map(|p| p.levels.len()).sum();
    if row_count as u64 > u64::from(GpuCluster::MAX_PARTS) {
        return Err(BuildError::TooManyParts);
    }
    let mut vs = VertexStore::new(n as u32, input.attribute_stride);
    for (i, p) in input.positions.iter().enumerate() {
        if !p.iter().all(|c| c.is_finite()) {
            return Err(BuildError::NonFinitePosition);
        }
        vs.push(*p, i as u32);
    }
    vs.release_lookup();
    let top = input.parts.iter().map(|p| p.levels.len()).max().unwrap_or(1) as u32 - 1;
    let mut dag = Dag {
        vs,
        clusters: Vec::new(),
        groups: Vec::new(),
        source_tris: 0,
        vertex_part: vec![0; n],
    };
    // The part each vertex belongs to (a vertex names one part).
    let mut owner = vec![u32::MAX; n];
    let mut prepared: Vec<Option<Prepared>> = Vec::with_capacity(input.parts.len());
    for (pi, part) in input.parts.iter().enumerate() {
        let levels = &part.levels;
        if levels.is_empty() {
            prepared.push(None);
            continue;
        }
        // Triangles of every level, by material, without degenerate ones.
        let mut level_tris: Vec<BTreeMap<u32, Vec<[u32; 3]>>> = Vec::with_capacity(levels.len());
        for level in levels {
            if level.indices.len() % 3 != 0 {
                return Err(BuildError::BadIndexCount);
            }
            let count = level.indices.len() / 3;
            if !level.tri_material.is_empty() && level.tri_material.len() != count {
                return Err(BuildError::BadMaterialArray);
            }
            let mut by_mat: BTreeMap<u32, Vec<[u32; 3]>> = BTreeMap::new();
            for (t, c) in level.indices.chunks_exact(3).enumerate() {
                if c.iter().any(|&v| v as usize >= n) {
                    return Err(BuildError::IndexOutOfRange);
                }
                for &v in c {
                    match owner[v as usize] {
                        u32::MAX => owner[v as usize] = pi as u32,
                        o if o == pi as u32 => {}
                        _ => return Err(BuildError::SharedPartVertex),
                    }
                }
                let p = [dag.vs.pid[c[0] as usize], dag.vs.pid[c[1] as usize], dag.vs.pid[c[2] as usize]];
                if p[0] == p[1] || p[1] == p[2] || p[0] == p[2] {
                    continue;
                }
                let mat = level.tri_material.get(t).copied().unwrap_or(0);
                by_mat.entry(mat).or_default().push([c[0], c[1], c[2]]);
            }
            level_tris.push(by_mat);
        }
        let finest = level_tris[0].values().map(Vec::len).sum::<usize>();
        dag.source_tris += finest;
        let sphere = bounding_sphere(
            level_tris
                .iter()
                .flat_map(|m| m.values())
                .flatten()
                .flat_map(|t| t.iter().map(|&v| dag.vs.pos[v as usize]))
                .collect::<Vec<_>>()
                .into_iter(),
        );
        let errors = increasing(levels.iter().map(|l| l.error));
        prepared.push(Some(Prepared { level_tris, errors, sphere, finest }));
    }

    let cap = group_cap(input.attribute_stride);
    let mut rows: Vec<u32> = Vec::with_capacity(row_count);
    let mut roots: Vec<u32> = Vec::new();
    for bundle in bundles(input.parts, &prepared) {
        let len = input.parts[bundle[0]].levels.len();
        let member = |pi: usize| prepared[pi].as_ref().expect("bundles hold prepared parts");
        // Each vertex's member, and the bundle's first row at each level (members consecutive).
        for (m, &pi) in bundle.iter().enumerate() {
            for t in member(pi).level_tris.iter().flat_map(|l| l.values()).flatten() {
                for &v in t {
                    dag.vertex_part[v as usize] = m as u8;
                }
            }
        }
        let level_rows: Vec<u32> = (0..len)
            .map(|li| {
                let first = rows.len() as u32;
                rows.extend(bundle.iter().map(|&pi| part_row(input.parts, pi, li)));
                first
            })
            .collect();
        let sphere = bundle.iter().skip(1).fold(member(bundle[0]).sphere, |s, &pi| sphere_union(s, member(pi).sphere));
        let errors = increasing((0..len).map(|li| bundle.iter().map(|&pi| member(pi).errors[li]).fold(0.0, f32::max)));
        let level_tris: Vec<BTreeMap<u32, Vec<[u32; 3]>>> = (0..len)
            .map(|li| {
                let mut by_mat: BTreeMap<u32, Vec<[u32; 3]>> = BTreeMap::new();
                for &pi in &bundle {
                    for (&mat, ts) in &member(pi).level_tris[li] {
                        by_mat.entry(mat).or_default().extend_from_slice(ts);
                    }
                }
                by_mat
            })
            .collect();
        let first_level = top + 1 - len as u32;
        for lane in split_lanes(&dag.vs, level_tris, cap)? {
            let mut producer = NONE;
            for (li, clustered) in lane.into_iter().enumerate() {
                let last = li + 1 == len;
                if clustered.is_empty() {
                    continue;
                }
                let mut members = Vec::new();
                for (mat, ts, clusters) in clustered {
                    for cl in clusters {
                        members.push(dag.clusters.len() as u32);
                        dag.clusters.push(ClusterNode {
                            tris: cl.iter().map(|&i| ts[i as usize]).collect(),
                            mat,
                            sphere,
                            parent_sphere: sphere,
                            self_error: errors[li],
                            parent_error: if last { f32::INFINITY } else { errors[li + 1] },
                            level: first_level + li as u32,
                            producer,
                            consumer: NONE,
                            part: level_rows[li],
                            // The lane's finest level (a lane may start above level 0).
                            leaf: producer == NONE,
                            refs: Vec::new(),
                            claimed: Vec::new(),
                        });
                    }
                }
                if last {
                    roots.extend(members);
                    break;
                }
                // This level is the group the lane's next level replaces; its `produced` are filled
                // below.
                let gid = dag.groups.len() as u32;
                for &c in &members {
                    dag.clusters[c as usize].consumer = gid;
                }
                if producer != NONE {
                    let produced: Vec<u32> = members.clone();
                    dag.groups[producer as usize].produced = produced;
                }
                dag.groups.push(Group {
                    clusters: members,
                    level: first_level + li as u32,
                    sphere,
                    error: errors[li + 1],
                    is_root: false,
                    produced: Vec::new(),
                });
                producer = gid;
            }
            if producer != NONE {
                // The coarsest level's clusters are the last group's products (none when the lane
                // is empty there).
                let first_root = roots.len() - roots.iter().rev().take_while(|&&c| dag.clusters[c as usize].producer == producer).count();
                dag.groups[producer as usize].produced = roots[first_root..].to_vec();
            }
        }
    }
    if dag.clusters.is_empty() {
        return Err(BuildError::EmptyMesh);
    }
    for chunk in roots.chunks(ROOT_CHUNK) {
        let gid = dag.groups.len() as u32;
        let mut sphere = dag.clusters[chunk[0] as usize].sphere;
        for &c in chunk {
            sphere = sphere_union(sphere, dag.clusters[c as usize].sphere);
        }
        for &c in chunk {
            let cn = &mut dag.clusters[c as usize];
            cn.parent_error = f32::INFINITY;
            cn.parent_sphere = cn.sphere;
            cn.consumer = gid;
        }
        dag.groups.push(Group {
            clusters: chunk.to_vec(),
            level: top,
            sphere,
            error: f32::INFINITY,
            is_root: true,
            produced: Vec::new(),
        });
    }
    Ok((dag, rows))
}

/// The `.vgeo` of `input` and its part rows' order (see the module doc).
pub fn build_part_chains(input: &PartChainsInput<'_>, opts: &BuildOptions) -> Result<PartChainsAsset, BuildError> {
    let (dag, rows) = part_chain_dag(input)?;
    let vgeo = write_vgeo(&dag, input.attributes, input.attribute_stride, opts)?;
    Ok(PartChainsAsset { vgeo, rows })
}

/// One level of a lane: per material, its triangles and their clusters (indices into them).
type Clustered = Vec<(u32, Vec<[u32; 3]>, Vec<Vec<u32>>)>;

/// The bundle's levels as lanes (module doc): one lane when every level's clusters fit a group,
/// else slabs along the longest axis of its finest level, doubled until every lane's levels fit.
fn split_lanes(vs: &VertexStore, levels: Vec<BTreeMap<u32, Vec<[u32; 3]>>>, cap: usize) -> Result<Vec<Vec<Clustered>>, BuildError> {
    let cluster = |by_mat: BTreeMap<u32, Vec<[u32; 3]>>| -> Clustered {
        by_mat
            .into_iter()
            .filter(|(_, ts)| !ts.is_empty())
            .map(|(mat, ts)| {
                let clusters = cluster_tris(vs, &ts);
                (mat, ts, clusters)
            })
            .collect()
    };
    let fits = |lane: &[Clustered]| lane.iter().all(|l| l.iter().map(|(_, _, c)| c.len()).sum::<usize>() <= cap);
    let whole: Vec<Clustered> = levels.iter().cloned().map(cluster).collect();
    if fits(&whole) {
        return Ok(vec![whole]);
    }
    let centroid = |t: &[u32; 3]| {
        let p = t.map(|v| vs.pos[v as usize]);
        [0, 1, 2].map(|k| (p[0][k] + p[1][k] + p[2][k]) / 3.0)
    };
    // The longest axis of the finest level's centroids, and their sorted coordinates along it.
    let finest: Vec<[f32; 3]> = levels[0].values().flatten().map(centroid).collect();
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for c in &finest {
        for k in 0..3 {
            lo[k] = lo[k].min(c[k]);
            hi[k] = hi[k].max(c[k]);
        }
    }
    let axis = (0..3).max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b]))).unwrap_or(0);
    let mut along: Vec<f32> = finest.iter().map(|c| c[axis]).collect();
    along.sort_by(f32::total_cmp);
    let biggest = whole.iter().map(|l| l.iter().map(|(_, _, c)| c.len()).sum::<usize>()).max().unwrap_or(0);
    let mut count = biggest.div_ceil(cap).max(2);
    while count <= MAX_LANES {
        let cuts: Vec<f32> = (1..count).map(|i| along[(i * along.len() / count).min(along.len() - 1)]).collect();
        let lane_of = |t: &[u32; 3]| cuts.partition_point(|&cut| cut <= centroid(t)[axis]);
        let mut lanes: Vec<Vec<Clustered>> = vec![Vec::with_capacity(levels.len()); count];
        for level in &levels {
            let mut split: Vec<BTreeMap<u32, Vec<[u32; 3]>>> = vec![BTreeMap::new(); count];
            for (&mat, ts) in level {
                for t in ts {
                    split[lane_of(t)].entry(mat).or_default().push(*t);
                }
            }
            for (lane, by_mat) in lanes.iter_mut().zip(split) {
                lane.push(cluster(by_mat));
            }
        }
        if lanes.iter().all(|lane| fits(lane)) {
            return Ok(lanes.into_iter().filter(|lane| lane.iter().any(|l| !l.is_empty())).collect());
        }
        count *= 2;
    }
    Err(BuildError::GroupTooLarge)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn attrs(n: usize) -> Vec<u8> {
        let a = helio_vg_format::VertexAttr {
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0],
            bitangent_sign: 1.0,
            uv0: [0.0; 2],
            uv1: [0.0; 2],
        }
        .encode();
        a.iter().copied().cycle().take(n * a.len()).collect()
    }

    /// Two parts with 3 and 1 levels (different chain lengths, so separate bundles): every
    /// cluster's rows name its part's level, the chains are consumed level by level, roots are at
    /// the top level, and the file reads back.
    #[test]
    fn chains_carry_their_rows_and_end_in_roots() {
        // A quad (2 triangles) per level, offset so the parts do not touch.
        let mut positions = Vec::new();
        for k in 0..4 {
            let x = k as f32 * 3.0;
            positions.extend([[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x + 1.0, 1.0, 0.0], [x, 1.0, 0.0]]);
        }
        let quad = |k: u32| vec![4 * k, 4 * k + 1, 4 * k + 2, 4 * k, 4 * k + 2, 4 * k + 3];
        let (q0, q1, q2, q3) = (quad(0), quad(1), quad(2), quad(3));
        let parts = [
            PartChain {
                levels: vec![
                    PartLevel { indices: &q0, tri_material: &[], error: 0.0 },
                    PartLevel { indices: &q1, tri_material: &[], error: 0.1 },
                    PartLevel { indices: &q2[..3], tri_material: &[], error: 0.1 },
                ],
                class: 0,
            },
            PartChain { levels: vec![PartLevel { indices: &q3, tri_material: &[], error: 0.0 }], class: 0 },
        ];
        let a = attrs(positions.len());
        let input = PartChainsInput {
            positions: &positions,
            attributes: &a,
            attribute_stride: helio_vg_format::ATTR_STRIDE as usize,
            parts: &parts,
        };
        let (dag, rows) = part_chain_dag(&input).expect("dag");
        assert_eq!(part_row(&parts, 1, 0), 3);
        let mut sorted = rows.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![0, 1, 2, 3], "every input row once");
        // A cluster's row (as the input numbers it) is its part's level: part 0's levels, part 1's.
        let input_row = |c: &ClusterNode| rows[c.part as usize];
        let by_level: Vec<(u32, u32)> = dag.clusters.iter().map(|c| (input_row(c), c.level)).collect();
        for (row, level) in by_level {
            match row {
                0..=2 => assert_eq!(level, row),
                3 => assert_eq!(level, 2, "part 1's only level is a root at the top"),
                _ => unreachable!(),
            }
        }
        let of_row = |r: u32| dag.clusters.iter().position(|c| input_row(c) == r).unwrap();
        let (c0, c1, c2, c3) = (of_row(0), of_row(1), of_row(2), of_row(3));
        assert!(dag.clusters[c0].leaf && dag.clusters[c3].leaf && !dag.clusters[c1].leaf);
        // Errors strictly increase along the chain, the roots' parent error is infinite.
        assert!(dag.clusters[c1].self_error < dag.clusters[c2].self_error);
        assert_eq!(dag.clusters[c0].parent_error, dag.clusters[c1].self_error);
        assert!(dag.clusters[c2].parent_error.is_infinite() && dag.clusters[c3].parent_error.is_infinite());
        // Group (part 0, level 0) is consumed by and produces the next level.
        let g0 = dag.clusters[c0].consumer as usize;
        assert_eq!(dag.groups[g0].produced, vec![c1 as u32]);
        let g1 = dag.clusters[c1].consumer as usize;
        assert_eq!(dag.groups[g1].produced, vec![c2 as u32]);
        assert!(dag.groups[dag.clusters[c3].consumer as usize].is_root);

        let asset = build_part_chains(&input, &BuildOptions::default()).expect("vgeo");
        assert_eq!(asset.rows, rows);
        let reader = crate::VgeoReader::parse(&asset.vgeo).expect("reads");
        let mut parts_seen = Vec::new();
        for page in 0..reader.page_dir.len() as u32 {
            for c in reader.page(page).expect("page").clusters().expect("clusters") {
                assert_ne!(c.flags & GpuCluster::FLAG_PARTS, 0, "a cluster cooked from parts says so");
                parts_seen.push(rows[c.part_index() as usize]);
            }
        }
        parts_seen.sort_unstable();
        assert_eq!(parts_seen, vec![0, 1, 2, 3]);
    }

    /// A strip of `n` quads along x, from vertex `base` (two triangles a quad).
    fn strip(positions: &mut Vec<[f32; 3]>, n: usize, y: f32) -> Vec<u32> {
        let base = positions.len() as u32;
        for i in 0..=n {
            positions.extend([[i as f32 * 0.1, y, 0.0], [i as f32 * 0.1, y + 0.1, 0.0]]);
        }
        (0..n as u32).flat_map(|i| {
            let a = base + 2 * i;
            [a, a + 2, a + 3, a, a + 3, a + 1]
        }).collect()
    }

    /// A part whose finest level holds far more clusters than a page: it is a bundle of its own,
    /// split into lanes that each fit a group, every lane keeps the part's rows and errors, a lane
    /// with nothing at the coarse level ends there, and the file builds and reads back.
    #[test]
    fn a_part_too_large_for_a_page_is_split_into_lanes_that_keep_its_row() {
        let mut positions = Vec::new();
        let fine: Vec<u32> = (0..40).flat_map(|row| strip(&mut positions, 500, row as f32 * 0.1)).collect();
        let mid = strip(&mut positions, 400, 10.0);
        let coarse = strip(&mut positions, 2, 20.0);
        let parts = [PartChain {
            levels: vec![
                PartLevel { indices: &fine, tri_material: &[], error: 0.0 },
                PartLevel { indices: &mid, tri_material: &[], error: 0.5 },
                PartLevel { indices: &coarse, tri_material: &[], error: 2.0 },
            ],
            class: 0,
        }];
        let a = attrs(positions.len());
        let input = PartChainsInput {
            positions: &positions,
            attributes: &a,
            attribute_stride: helio_vg_format::ATTR_STRIDE as usize,
            parts: &parts,
        };
        let (dag, rows) = part_chain_dag(&input).expect("dag");
        assert_eq!(rows, vec![0, 1, 2]);
        let cap = group_cap(input.attribute_stride);
        assert!(dag.groups.iter().all(|g| g.clusters.len() <= cap), "every group fits a page");
        let level0 = dag.clusters.iter().filter(|c| c.level == 0).count();
        assert!(level0 > cap, "the finest level needed lanes: {level0} clusters, cap {cap}");
        for c in &dag.clusters {
            let li = c.level as usize;
            assert_eq!(c.part, li as u32);
            assert_eq!(c.self_error, dag.clusters.iter().find(|d| d.level == c.level).unwrap().self_error);
        }
        // The coarse level's few triangles sit in one or two lanes: the others end below it.
        let ended = dag.groups.iter().filter(|g| !g.is_root && g.level == 1 && g.produced.is_empty()).count();
        assert!(ended > 0, "some lane has nothing at the coarse level");
        let asset = build_part_chains(&input, &BuildOptions::default()).expect("vgeo");
        crate::VgeoReader::parse(&asset.vgeo).expect("reads");
    }

    /// `count` small parts of two triangles a level, `levels` levels each, laid on a grid (a
    /// leafy twig): the positions, and per part its index lists finest first.
    fn leaves(count: usize, levels: usize) -> (Vec<[f32; 3]>, Vec<Vec<Vec<u32>>>) {
        let mut positions = Vec::new();
        let mut parts = Vec::new();
        for p in 0..count {
            let (x, y) = ((p % 40) as f32 * 0.2, (p / 40) as f32 * 0.2);
            let mut chain = Vec::new();
            for l in 0..levels {
                let base = positions.len() as u32;
                let s = 0.1 / (l + 1) as f32;
                positions.extend([[x, y, 0.0], [x + s, y, 0.0], [x + s, y + s, 0.0], [x, y + s, 0.0]]);
                // The finest level has two quads, coarser ones one.
                let mut ix = vec![base, base + 1, base + 2, base, base + 2, base + 3];
                if l == 0 {
                    let b2 = positions.len() as u32;
                    positions.extend([[x, y, 0.05], [x + s, y, 0.05], [x + s, y + s, 0.05], [x, y + s, 0.05]]);
                    ix.extend([b2, b2 + 1, b2 + 2, b2, b2 + 2, b2 + 3]);
                }
                chain.push(ix);
            }
            parts.push(chain);
        }
        (positions, parts)
    }

    /// Every cluster vertex's part row (first row plus its byte), read back from the file.
    fn decoded(asset: &PartChainsAsset) -> Vec<(GpuCluster, Vec<[f32; 3]>, Vec<[u8; 3]>, Vec<u8>)> {
        let reader = crate::VgeoReader::parse(&asset.vgeo).expect("reads");
        let mut out = Vec::new();
        for page in 0..reader.page_dir.len() as u32 {
            let view = reader.page(page).expect("page");
            for i in 0..view.header.cluster_count {
                let c = view.cluster(i).expect("cluster");
                let d = view.decode_cluster(i).expect("decodes");
                out.push((c, d.positions.clone(), d.tris.clone(), view.vertex_parts(i).expect("part bytes")));
            }
        }
        out
    }

    /// Bundling keeps every triangle of every (part, level) exactly once, every vertex names the
    /// part its triangle came from (so per-vertex thinning is per-part thinning), and many small
    /// parts fill far fewer clusters than one a part.
    #[test]
    fn bundles_keep_every_triangle_once_and_each_vertex_names_its_part() {
        let (positions, chains) = leaves(600, 3);
        let parts: Vec<PartChain<'_>> = chains
            .iter()
            .enumerate()
            .map(|(i, c)| PartChain {
                levels: c.iter().enumerate().map(|(l, ix)| PartLevel { indices: ix, tri_material: &[], error: 0.01 * (l as f32 + 1.0) * (1.0 + (i % 7) as f32 * 0.1) }).collect(),
                class: 0,
            })
            .collect();
        let a = attrs(positions.len());
        let input = PartChainsInput { positions: &positions, attributes: &a, attribute_stride: helio_vg_format::ATTR_STRIDE as usize, parts: &parts };
        let asset = build_part_chains(&input, &BuildOptions::default()).expect("vgeo");
        // The triangles each input row holds, as position triples (the file quantizes: compare to
        // the lattice step's tolerance by rounding).
        let key = |p: [f32; 3]| p.map(|x| (x * 1000.0).round() as i64);
        let mut wanted: BTreeMap<u32, Vec<[[i64; 3]; 3]>> = BTreeMap::new();
        for (pi, chain) in chains.iter().enumerate() {
            for (li, ix) in chain.iter().enumerate() {
                let row = part_row(&parts, pi, li);
                for t in ix.chunks_exact(3) {
                    wanted.entry(row).or_default().push([t[0], t[1], t[2]].map(|v| key(positions[v as usize])));
                }
            }
        }
        let mut found: BTreeMap<u32, Vec<[[i64; 3]; 3]>> = BTreeMap::new();
        let clusters = decoded(&asset);
        for (c, pos, tris, part_bytes) in &clusters {
            assert_ne!(c.flags & GpuCluster::FLAG_PARTS, 0);
            for t in tris {
                let rows: BTreeSet<u32> = t.iter().map(|&v| asset.rows[(c.part_index() + u32::from(part_bytes[v as usize])) as usize]).collect();
                assert_eq!(rows.len(), 1, "a triangle's three vertices name one part");
                let row = *rows.iter().next().unwrap();
                found.entry(row).or_default().push(t.map(|v| key(pos[v as usize])));
            }
        }
        for list in wanted.values_mut().chain(found.values_mut()) {
            list.sort_unstable();
        }
        assert_eq!(found, wanted, "every (part, level) triangle exactly once, under its own row");
        let rows = parts.iter().map(|p| p.levels.len()).sum::<usize>();
        assert!(clusters.len() * 8 < rows, "{} clusters for {rows} part rows: bundles fill their clusters", clusters.len());
    }

    /// Bundles: only parts of one class and chain length share one; a bundle's level error is at
    /// least each member's (no member draws coarser than alone) and strictly increases; a bundle
    /// holds at most `BUNDLE_TRIANGLES` finest triangles unless one part alone exceeds it.
    #[test]
    fn bundles_respect_class_chain_length_and_their_members_errors() {
        let (positions, mut chains) = leaves(300, 3);
        // Every third part has two levels only (its last level dropped).
        for (i, c) in chains.iter_mut().enumerate() {
            if i % 3 == 0 {
                c.pop();
            }
        }
        let errors = |i: usize, l: usize| 0.01 * (l as f32 + 1.0) * (1.0 + (i % 5) as f32);
        let parts: Vec<PartChain<'_>> = chains
            .iter()
            .enumerate()
            .map(|(i, c)| PartChain {
                levels: c.iter().enumerate().map(|(l, ix)| PartLevel { indices: ix, tri_material: &[], error: errors(i, l) }).collect(),
                class: (i % 2) as u32,
            })
            .collect();
        let a = attrs(positions.len());
        let input = PartChainsInput { positions: &positions, attributes: &a, attribute_stride: helio_vg_format::ATTR_STRIDE as usize, parts: &parts };
        let (dag, rows) = part_chain_dag(&input).expect("dag");
        // The input (part, level) of every row.
        let mut of_row = BTreeMap::new();
        for (pi, p) in parts.iter().enumerate() {
            for li in 0..p.levels.len() {
                of_row.insert(part_row(&parts, pi, li), (pi, li));
            }
        }
        for c in &dag.clusters {
            let members: BTreeSet<usize> = c
                .tris
                .iter()
                .flatten()
                .map(|&v| of_row[&rows[(c.part + u32::from(dag.vertex_part[v as usize])) as usize]].0)
                .collect();
            let classes: BTreeSet<u32> = members.iter().map(|&pi| parts[pi].class).collect();
            let lengths: BTreeSet<usize> = members.iter().map(|&pi| parts[pi].levels.len()).collect();
            assert_eq!(classes.len(), 1, "one class a cluster");
            assert_eq!(lengths.len(), 1, "one chain length a cluster");
            let li = of_row[&rows[c.part as usize]].1;
            for &pi in &members {
                assert!(c.self_error >= errors(pi, li), "a member never draws coarser than alone");
                assert_eq!(of_row[&rows[(c.part) as usize]].1, li);
            }
            if c.parent_error.is_finite() {
                assert!(c.parent_error > c.self_error);
            }
        }
        for b in bundles(&parts, &parts.iter().map(|p| {
            let level_tris = vec![BTreeMap::from([(0u32, vec![[0u32; 3]; p.levels[0].indices.len() / 3])])];
            Some(Prepared { level_tris, errors: vec![0.0], sphere: [0.0; 4], finest: p.levels[0].indices.len() / 3 })
        }).collect::<Vec<_>>()) {
            let t: usize = b.iter().map(|&pi| parts[pi].levels[0].indices.len() / 3).sum();
            assert!(t <= BUNDLE_TRIANGLES || b.len() == 1);
            assert!(b.len() <= GpuCluster::MAX_CLUSTER_PARTS as usize);
        }
    }

    /// Two parts sharing a vertex cannot be told apart per vertex: the build refuses them.
    #[test]
    fn parts_sharing_a_vertex_are_refused() {
        let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let (t0, t1) = ([0u32, 1, 2], [0u32, 2, 3]);
        let parts = [
            PartChain { levels: vec![PartLevel { indices: &t0, tri_material: &[], error: 0.0 }], class: 0 },
            PartChain { levels: vec![PartLevel { indices: &t1, tri_material: &[], error: 0.0 }], class: 0 },
        ];
        let a = attrs(positions.len());
        let input = PartChainsInput { positions: &positions, attributes: &a, attribute_stride: helio_vg_format::ATTR_STRIDE as usize, parts: &parts };
        assert!(matches!(part_chain_dag(&input), Err(BuildError::SharedPartVertex)));
    }
}
