//! Cluster DAG construction (plan section 2.1).
//!
//! Level 0 = clusters of the full-resolution mesh (per material section).
//! Each round partitions the current level into groups (`partition`),
//! simplifies each group toward half its triangles with its boundary locked
//! and an error limit (`simplify`), measures the result against the original
//! surface (`deviation`) and splits it into new clusters; this repeats until a
//! single cluster remains or nothing simplifies any more.
//!
//! Error limit. Halving a group's triangles lengthens its edges by `sqrt(2)`;
//! on a smooth surface the deviation of a chord grows with the square of its
//! length (sagitta `e^2 / 8R`), so a level is expected to double the error:
//! [`GROWTH`] `= 1 / RATIO`. A group may therefore move its surface by at most
//! `GROWTH` times its reference error: the largest error of its children, and
//! never less than half the mean input edge (features narrower than the
//! sampling interval of the input are not represented by it anyway; this is
//! the only reference level-0 groups have). A group that cannot reach
//! [`ACCEPT`] of its triangles within its limit keeps them: its clusters pass
//! to the next level unchanged and are regrouped there with neighbours whose
//! errors (and so the limit) have grown, under a new partition with different
//! locked borders. Where that is no help either, because the neighbours wait as
//! well, a level has elapsed for them all the same: from the second time on, a
//! cluster that waits doubles the limit of its next group. Loose leaves a little
//! too far apart for their first limit would otherwise wait for good, among a
//! few groups that got through. When no group of a level makes progress, the level's limits
//! double (as if a level had elapsed) until a group does, or until every
//! limit exceeds its group's diameter, past which no error limit constrains
//! anything and the remaining clusters become roots.
//!
//! Roots stay in video memory, so there is a limit to them
//! ([`crate::MAX_ROOT_PAGES`]). A scan with thousands of uv charts or a plant cut
//! from outlines ends above it: no vertex is left that is not where charts
//! meet or on the open border, which are kept. Only then the build goes back to
//! the first level a group did not get through and goes on from there with
//! those free to move (`simplify_group`'s `free`), so the finer levels keep
//! every seam, and every mesh that never gets there is as without it.
//! A triangle that then reaches across charts gets the coordinates of the one it
//! lies on (`charts`), stretched over its corners, so the shading error of these
//! levels may be as large as their triangles (`deviation::measure`): they are
//! drawn where those are about a pixel.
//! What is thin would fade out in them, so its cover is kept (`widen`), from the
//! first level on that lost some.
//!
//! Terminology used across the crate:
//! * *producer group*: the group whose simplification created a cluster.
//! * *consumer group* ("hgroup"): the group that consumed a cluster as input.
//!   All clusters sharing a consumer share `parent_error`/`parent_sphere`;
//!   they are exactly the clusters the hierarchy leaves enumerate.

use std::collections::{BTreeMap, HashMap};

use rayon::prelude::*;

use helio_vg_format::{skin::Influences, VertexAttr, PAGE_BYTES};

use crate::cells::{self, Cells};
use crate::cluster::cluster_tris;
use crate::deviation::{measure, Measured, Region, Surface};
use crate::math::*;
use crate::mesh::{mark_pieces, weld, BuildError, MeshInput, Tri, VertexStore};
use crate::pack::{write_vgeo, BuildOptions};
use crate::partition::partition;
use crate::simplify::{simplify_group, GlobalEdges, NewAttr, NewPid, SimplifyResult};
use crate::skin::{self, Poses, Skin};

/// A stage of a build, as [`crate::build_vgeo_observed`] reports its end.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    /// Vertices welded, small pieces marked.
    Weld,
    /// The full mesh split into clusters.
    Cluster,
    /// A level's clusters put into groups.
    Group,
    /// A level's groups simplified.
    Simplify,
    /// The simplified groups split into clusters.
    Split,
    /// The simplified groups measured against the original surface.
    Measure,
    /// The file written.
    Pack,
}

pub const NONE: u32 = u32::MAX;
/// A triangle with its material section.
type MatTri = ([u32; 3], u32);
/// One produced cluster's triangles with its material section.
type Piece = (Vec<[u32; 3]>, u32);
/// Triangles a group is simplified toward, as a fraction of its input.
const RATIO: (usize, usize) = (1, 2);
/// Expected error growth of one level (see the module docs): `1 / RATIO`.
const GROWTH: f32 = 2.0;
/// A group's result counts as progress when it keeps at most this fraction of
/// its triangles: half of the intended reduction. Accepting less would at
/// least double the levels (and the per-level selection and streaming cost)
/// needed to reach the root.
pub(crate) const ACCEPT: (usize, usize) = (3, 4);
/// A group whose measured error is more than this many times the limit it was
/// simplified to keeps its triangles for now.
const BEYOND: f32 = 2.0;
/// Fraction of the mean input edge below which a level-0 group's reference
/// error never falls (half the sampling interval, see the module docs).
const SAMPLING_FRACTION: f32 = 0.5;
/// A level that keeps less than this share of its area has lost cover (see
/// `widen`), not only roughness.
const KEEPS_COVER: f64 = 0.98;
/// Roots are chunked into hierarchy leaves of at most this many clusters.
const ROOT_CHUNK: usize = 8;
/// Upper bound on clusters per simplification group (also bounded by the page).
const MAX_GROUP_CLUSTERS: usize = helio_vg_format::GROUP_MAX_CLUSTERS_LARGE as usize;

pub struct ClusterNode {
    /// Triangles as global unified vertex ids.
    pub tris: Vec<[u32; 3]>,
    pub mat: u32,
    /// Culling + self-error sphere. For non-leaf clusters this is the sphere
    /// of the producing group, shared by all siblings, so the per-cluster
    /// screen-error test agrees across the whole group.
    pub sphere: [f32; 4],
    pub parent_sphere: [f32; 4],
    pub self_error: f32,
    pub parent_error: f32,
    pub level: u32,
    /// Group that produced this cluster (`NONE` for leaves).
    pub producer: u32,
    /// Group that consumed this cluster (root groups for the final level).
    pub consumer: u32,
    /// The first part row of the parts the cluster holds, in an asset cooked from parts with their
    /// own level chains (`crate::build_part_chains`; `GpuCluster::PART_SHIFT`; each vertex's offset
    /// from it in `Dag::vertex_part`); 0 otherwise.
    pub part: u32,
    /// Whether nothing finer replaces the cluster (no group produced it from finer clusters).
    pub leaf: bool,
    /// When its triangles are volume cells (each one vertex three times), what they are.
    pub cells: Option<Cells>,
    /// Build-time only: the original (level-0) triangles this cluster stands
    /// for, as indices into the build's original triangle list. Every
    /// original triangle belongs to exactly one cluster of the current level;
    /// emptied once the consuming group has measured them.
    pub(crate) refs: Vec<u32>,
    /// Build-time only: further original triangles near this cluster's
    /// surface (see `deviation::Region::claimed`).
    pub(crate) claimed: Vec<u32>,
    /// Build-time only: original triangles of pieces left out below it (`thin`). It is not
    /// measured against them; cells that replace it are made of them too.
    pub(crate) left_out: Vec<u32>,
}

/// A set of clusters sharing one parent: either the inputs of one
/// simplification group, or a chunk of root clusters.
pub struct Group {
    pub clusters: Vec<u32>,
    pub level: u32,
    /// Sphere (== `parent_sphere` of its clusters).
    pub sphere: [f32; 4],
    /// Error (== `parent_error` of its clusters); infinite for roots.
    pub error: f32,
    pub is_root: bool,
    /// Clusters this group's simplification produced.
    pub produced: Vec<u32>,
}

pub struct Dag {
    pub vs: VertexStore,
    pub clusters: Vec<ClusterNode>,
    pub groups: Vec<Group>,
    /// Triangles that survived welding/degenerate removal.
    pub source_tris: usize,
    /// In an asset cooked from parts (`crate::build_part_chains`), the part of each vertex id as
    /// an offset from its cluster's first part row (`GpuCluster::FLAG_PARTS`); empty otherwise.
    pub vertex_part: Vec<u8>,
}

/// The build as it was before a level.
struct Before {
    level: u32,
    cur: Vec<u32>,
    /// `refs` and `claimed` of the clusters in `cur`.
    stands_for: Vec<(Vec<u32>, Vec<u32>)>,
    clusters: usize,
    groups: usize,
    vertices: [usize; 3],
}

/// What of a mesh goes on as volume cells, beside what goes on as triangles.
struct InCells {
    /// The clusters of its coarsest level.
    cur: Vec<u32>,
    /// The size of the cells the next level is made of.
    size: f32,
}

impl Before {
    fn of(dag: &Dag, cur: &[u32], level: u32) -> Self {
        let stands_for = |&c: &u32| {
            let c = &dag.clusters[c as usize];
            (c.refs.clone(), c.claimed.clone())
        };
        Self {
            level,
            cur: cur.to_vec(),
            stands_for: cur.iter().map(stands_for).collect(),
            clusters: dag.clusters.len(),
            groups: dag.groups.len(),
            vertices: dag.vs.mark(),
        }
    }

    /// Takes `dag` back; the clusters and level to go on from.
    fn restore(self, dag: &mut Dag) -> (Vec<u32>, u32) {
        dag.clusters.truncate(self.clusters);
        dag.groups.truncate(self.groups);
        dag.vs.rewind(self.vertices);
        for (&c, (refs, claimed)) in self.cur.iter().zip(self.stands_for) {
            let c = &mut dag.clusters[c as usize];
            c.refs = refs;
            c.claimed = claimed;
        }
        (self.cur, self.level)
    }
}

fn split_into_clusters(vs: &VertexStore, tris: &[MatTri]) -> Vec<Piece> {
    let mut by_mat: BTreeMap<u32, Vec<[u32; 3]>> = BTreeMap::new();
    for (t, m) in tris {
        by_mat.entry(*m).or_default().push(*t);
    }
    let mut out = Vec::new();
    for (mat, ts) in by_mat {
        for cl in cluster_tris(vs, &ts) {
            out.push((cl.iter().map(|&i| ts[i as usize]).collect(), mat));
        }
    }
    out
}

/// Gives what a group left out, pieces `left_out` of its `members`' triangles and what those had
/// been given, to the nearest of what it `produced`.
fn pass_on(
    dag: &mut Dag,
    members: &[u32],
    produced: &[u32],
    original: &[[u32; 3]],
    left_out: &[u32],
) {
    let middle = |tris: &mut dyn Iterator<Item = [u32; 3]>| -> V3 {
        let (sum, n) = tris.flatten().fold(([0.0; 3], 0usize), |(s, n), v| {
            (add(s, dag.vs.pos[v as usize]), n + 1)
        });
        scale(sum, 1.0 / n.max(1) as f32)
    };
    let at: Vec<V3> = produced
        .iter()
        .map(|&c| middle(&mut dag.clusters[c as usize].tris.iter().copied()))
        .collect();
    let mut given: Vec<Vec<u32>> = vec![Vec::new(); produced.len()];
    for c in members.iter().map(|&c| &dag.clusters[c as usize]) {
        let own = c.refs.iter().filter(|&&t| {
            left_out
                .binary_search(&dag.vs.piece[original[t as usize][0] as usize])
                .is_ok()
        });
        for &t in own.chain(&c.left_out) {
            let p = middle(&mut std::iter::once(original[t as usize]));
            if let Some(i) =
                (0..at.len()).min_by(|&a, &b| dist(at[a], p).total_cmp(&dist(at[b], p)))
            {
                given[i].push(t);
            }
        }
    }
    for (&c, given) in produced.iter().zip(given) {
        dag.clusters[c as usize].left_out = given;
    }
}

/// Undoes every group whose error is above `error`, and returns the clusters `cur` becomes: those
/// that such groups were made from are in it again. Errors only grow up the DAG, so what was
/// made from what such a group produced is undone too.
///
/// A cell stands for the original surface, so its error is its size whatever it replaces; but
/// what replaces a cluster has at least the cluster's error. A few groups far beyond their
/// level's error would keep all the levels of cells above them as far off, on paper.
fn take_back(dag: &mut Dag, cur: Vec<u32>, error: f32) -> Vec<u32> {
    let undone = |g: u32| g != NONE && dag.groups[g as usize].error > error;
    let gone: Vec<bool> = dag.clusters.iter().map(|c| undone(c.producer)).collect();
    let new_ids = |gone: &mut dyn Iterator<Item = bool>| -> Vec<u32> {
        let mut next = 0;
        gone.map(|gone| {
            if gone {
                NONE
            } else {
                next += 1;
                next - 1
            }
        })
        .collect()
    };
    let cluster = new_ids(&mut gone.iter().copied());
    let group = new_ids(&mut (0..dag.groups.len() as u32).map(undone));
    let mut at = 0;
    dag.clusters.retain(|_| {
        at += 1;
        !gone[at - 1]
    });
    dag.groups.retain(|g| g.error <= error);
    for g in &mut dag.groups {
        g.clusters
            .iter_mut()
            .chain(&mut g.produced)
            .for_each(|c| *c = cluster[*c as usize]);
    }
    let mut now: Vec<u32> = cur
        .iter()
        .map(|&c| cluster[c as usize])
        .filter(|&c| c != NONE)
        .collect();
    for (i, c) in dag.clusters.iter_mut().enumerate() {
        if c.producer != NONE {
            c.producer = group[c.producer as usize];
        }
        if c.consumer != NONE {
            c.consumer = group[c.consumer as usize];
            if c.consumer == NONE {
                (c.parent_error, c.parent_sphere) = (f32::INFINITY, c.sphere);
                now.push(i as u32);
            }
        }
    }
    now.sort_unstable();
    now
}

/// The clusters of the level above `cur`, of cells `size` large. A group's cells are taken from
/// the original triangles its clusters stand for, not from what those had become.
#[expect(clippy::too_many_arguments)]
fn level_of_cells(
    dag: &mut Dag,
    cur: Vec<u32>,
    level: u32,
    original: &[[u32; 3]],
    material: &[u16],
    attributes: &[u8],
    size: f32,
    group_cap: usize,
) -> Vec<u32> {
    let groups = partition(&dag.vs, &cur, &dag.clusters, group_cap);
    let refs: Vec<Vec<u32>> = groups
        .par_iter()
        .map(|g| {
            let mut refs: Vec<u32> = g
                .iter()
                .map(|&c| &dag.clusters[c as usize])
                .flat_map(|c| c.refs.iter().chain(&c.left_out).copied())
                .collect();
            refs.sort_unstable();
            refs
        })
        .collect();
    let laid: Vec<Vec<cells::Laid>> = {
        let attr = |v: u32| dag.vs.attributes(v, attributes);
        let source = cells::Source {
            vs: &dag.vs,
            tris: original,
            material,
            attr: &attr,
        };
        let of: Vec<Vec<cells::Cell>> = refs
            .par_iter()
            .map(|refs| cells::cells_of(&source, refs, size))
            .collect();
        let all: Vec<&cells::Cell> = of.iter().flatten().collect();
        let covers = cells::covers(&source, &refs.concat(), &all, size);
        let mut left = covers.as_slice();
        let own: Vec<&[f32]> = of
            .iter()
            .map(|of| {
                let (own, rest) = left.split_at(of.len());
                left = rest;
                own
            })
            .collect();
        refs.par_iter()
            .zip(&of)
            .zip(own)
            .map(|((refs, of), covers)| cells::lay_out(&source, refs, of, covers, size))
            .collect()
    };
    let mut next = Vec::new();
    for (members, laid) in groups.into_iter().zip(laid) {
        let pieces = cells::place(&mut dag.vs, laid, size);
        let first = dag.clusters[members[0] as usize].sphere;
        let mut sphere = members.iter().fold(first, |s, &c| {
            sphere_union(s, dag.clusters[c as usize].sphere)
        });
        for t in pieces.iter().flat_map(|p| &p.tris) {
            let p = dag.vs.pos[t[0] as usize];
            sphere = sphere_union(sphere, [p[0], p[1], p[2], 0.0]);
        }
        let below = members
            .iter()
            .map(|&c| dag.clusters[c as usize].self_error)
            .fold(0.0f32, f32::max);
        let error = size.max(below.next_up());
        let gid = dag.groups.len() as u32;
        for &c in &members {
            let c = &mut dag.clusters[c as usize];
            (c.parent_error, c.parent_sphere, c.consumer) = (error, sphere, gid);
            (c.refs, c.claimed, c.left_out) = (Vec::new(), Vec::new(), Vec::new());
        }
        let mut produced = Vec::new();
        for piece in pieces {
            produced.push(dag.clusters.len() as u32);
            dag.clusters.push(ClusterNode {
                tris: piece.tris,
                mat: piece.material,
                sphere,
                parent_sphere: sphere,
                self_error: error,
                parent_error: f32::INFINITY,
                level: level + 1,
                producer: gid,
                consumer: NONE,
                part: 0,
                leaf: false,
                cells: Some(piece.cells),
                refs: piece.refs,
                claimed: Vec::new(),
                left_out: Vec::new(),
            });
        }
        next.extend_from_slice(&produced);
        dag.groups.push(Group {
            clusters: members,
            level,
            sphere,
            error,
            is_root: false,
            produced,
        });
    }
    next
}

/// The DAG [`crate::build_vgeo`] writes.
pub fn build_dag(mesh: &MeshInput) -> Result<Dag, BuildError> {
    build_dag_observed(mesh, None, false, &mut |_| {}, &mut |dag| {
        let file = write_vgeo(
            dag,
            mesh.attributes,
            mesh.attribute_stride,
            &BuildOptions::default(),
        );
        !matches!(file, Err(BuildError::RootTooLarge { .. }))
    })
}

/// [`build_dag`], telling `done` each stage as it ends. `fits` is asked whether
/// the DAG's roots are few enough; when not, simplification goes on with more
/// freedom (see the module docs), and it is asked once more. `keep_cover` keeps
/// thin things from fading out also in a mesh that needs none (`widen`). With a `skin`
/// the errors count what its poses add (`skin`).
pub(crate) fn build_dag_observed(
    mesh: &MeshInput,
    skin: Option<&Skin>,
    keep_cover: bool,
    done: &mut dyn FnMut(Stage),
    fits: &mut dyn FnMut(&Dag) -> bool,
) -> Result<Dag, BuildError> {
    mesh.validate()?;
    if let Some(skin) = skin {
        skin.validate(mesh.positions.len())?;
        // A page has room for one block after its records.
        if mesh.attribute_stride == helio_vg_format::COLORED_STRIDE as usize {
            return Err(BuildError::BadAttributeArray);
        }
    }
    let poses = skin.map(Poses::new);
    let (mut vs, tris) = weld(mesh, skin);
    vs.release_lookup();
    mark_pieces(&mut vs, &tris, crate::simplify::SMALL_MAX_TRIS);
    if tris.is_empty() {
        return Err(BuildError::EmptyMesh);
    }
    done(Stage::Weld);
    let mut dag = Dag {
        vs,
        clusters: Vec::new(),
        groups: Vec::new(),
        source_tris: tris.len(),
        vertex_part: Vec::new(),
    };

    // Vertex attribute records in the format's layout can be measured and
    // simplified with (normal, uv); any other stride is opaque and only
    // positions are.
    let stride = mesh.attribute_stride;
    let painted = stride == helio_vg_format::COLORED_STRIDE as usize;
    let format_layout = painted || stride == helio_vg_format::ATTR_STRIDE as usize;
    let attr_of =
        |vs: &VertexStore, v: u32| -> Option<VertexAttr> { vs.attributes(v, mesh.attributes) };

    // ── level 0 ────────────────────────────────────────────────────────────
    let mut by_mat: BTreeMap<u32, Vec<[u32; 3]>> = BTreeMap::new();
    for t in &tris {
        by_mat.entry(t.mat).or_default().push(t.v);
    }
    drop(tris);
    let per_mat: Vec<(u32, Vec<[u32; 3]>, Vec<Vec<u32>>)> = by_mat
        .into_par_iter()
        .map(|(mat, ts)| {
            let parts = cluster_tris(&dag.vs, &ts);
            (mat, ts, parts)
        })
        .collect();
    // The original surface every level is measured against.
    let mut original: Vec<[u32; 3]> = Vec::new();
    let mut material: Vec<u16> = Vec::new();
    let mut cur: Vec<u32> = Vec::new();
    for (mat, ts, parts) in per_mat {
        for cl in parts {
            let tris: Vec<[u32; 3]> = cl.iter().map(|&i| ts[i as usize]).collect();
            let sphere = bounding_sphere(
                tris.iter()
                    .flat_map(|t| t.iter().map(|&v| dag.vs.pos[v as usize])),
            );
            let first = original.len() as u32;
            original.extend_from_slice(&tris);
            material.resize(original.len(), mat as u16);
            cur.push(dag.clusters.len() as u32);
            dag.clusters.push(ClusterNode {
                refs: (first..original.len() as u32).collect(),
                claimed: Vec::new(),
                left_out: Vec::new(),
                tris,
                mat,
                sphere,
                parent_sphere: sphere,
                self_error: 0.0,
                parent_error: f32::INFINITY,
                level: 0,
                producer: NONE,
                consumer: NONE,
                part: 0,
                leaf: true,
                cells: None,
            });
        }
    }

    done(Stage::Cluster);

    // ── levels ─────────────────────────────────────────────────────────────
    // Largest group whose streams are guaranteed to fit one page (worst case:
    // 128 verts/cluster, 12 B position, 3x u16 indices per triangle).
    let group_cap = {
        use helio_vg_format::skin::{CLUSTER_MAX_JOINTS, SKIN_STRIDE};
        let skin = skin.map_or(0, |_| 4 + 2 * CLUSTER_MAX_JOINTS + 128 * SKIN_STRIDE);
        let per_cluster = 64 + 128 * 12 + 128 * mesh.attribute_stride + skin + 128 * 6;
        ((PAGE_BYTES as usize - 1024) * 9 / 10 / per_cluster).clamp(8, MAX_GROUP_CLUSTERS)
    };
    // Whether the mesh may go on in cells (`cells`).
    let loose = skin.is_none() && format_layout && cells::loose(&dag.vs, &original);
    let mut level = 0u32;
    // The first level a group did not get through.
    let mut stalled: Option<u32> = None;
    // The build before that level, or before an earlier one that lost area.
    let mut before: Option<Before> = None;
    // The uv chart of each original triangle, once a level needs it.
    let mut chart: Option<Vec<u32>> = None;
    // In the second attempt, the level from which on more is free to move.
    let mut again: Option<u32> = None;
    // The clusters that waited, and what the reference error of their next group is at least.
    let mut waited: HashMap<u32, f32> = HashMap::new();
    // What is in cells, once they are fewer than triangles.
    let mut in_cells: Option<InCells> = None;
    loop {
        // Whether what is left as triangles is as coarse as it gets.
        let mut settled = false;
        loop {
            if loose {
                let attr = |v: u32| attr_of(&dag.vs, v);
                let source = cells::Source {
                    vs: &dag.vs,
                    tris: &original,
                    material: &material,
                    attr: &attr,
                };
                let begun = in_cells.is_none() && level > 0 && cur.len() > 1;
                let size = begun.then(|| cells::start(&source, &dag.clusters, &cur, GROWTH));
                if let Some(size) = size.flatten() {
                    cur = take_back(&mut dag, cur, size);
                    // Its clusters have other ids now.
                    waited.clear();
                    if again.is_none() {
                        before = Some(Before::of(&dag, &cur, level));
                    }
                    in_cells = Some(InCells {
                        cur: Vec::new(),
                        size,
                    });
                }
            }
            let across = 2.0 * bounding_sphere(dag.vs.bounds.iter().copied())[3];
            let growing = in_cells
                .as_mut()
                .filter(|cells| !cells::coarsest(cells.size, across));
            // What triangles may err by while cells grow: what is off by more than the next level's
            // cells cannot join them ([`cells::fewer`]), and triangles would outrun them.
            let mut most = f32::INFINITY;
            if let Some(cells) = growing {
                let attr = |v: u32| attr_of(&dag.vs, v);
                let source = cells::Source {
                    vs: &dag.vs,
                    tris: &original,
                    material: &material,
                    attr: &attr,
                };
                // What cells are fewer for by now joins them.
                let goes = cells::fewer(&source, &dag.clusters, &cur, cells.size);
                let mut goes = goes.iter();
                cur.retain(|&c| {
                    let goes = goes.next() == Some(&true);
                    if goes {
                        cells.cur.push(c);
                    }
                    !goes
                });
                if cells.cur.len() > 1 {
                    cells.cur = level_of_cells(
                        &mut dag,
                        std::mem::take(&mut cells.cur),
                        level,
                        &original,
                        &material,
                        mesh.attributes,
                        cells.size,
                        group_cap,
                    );
                }
                cells.size *= cells::GROWTH;
                most = cells.size;
                done(Stage::Split);
            }
            settled |= cur.len() <= 1;
            if settled {
                if most.is_infinite() {
                    break;
                }
                level += 1;
                continue;
            }
            let groups = partition(&dag.vs, &cur, &dag.clusters, group_cap);
            // A group that covers everything left has no interior boundary to
            // protect.
            let whole = groups.len() == 1;
            let global = (!whole).then(|| {
                GlobalEdges::build(
                    &dag.vs,
                    cur.iter()
                        .flat_map(|&c| dag.clusters[c as usize].tris.iter()),
                )
            });
            let inputs: Vec<Vec<Tri>> = groups
                .iter()
                .map(|g| {
                    g.iter()
                        .flat_map(|&c| {
                            let cn = &dag.clusters[c as usize];
                            cn.tris.iter().map(move |t| Tri { v: *t, mat: cn.mat })
                        })
                        .collect()
                })
                .collect();
            done(Stage::Group);
            // Reference error and diameter of each group (see the module docs).
            let reference: Vec<(f32, f32)> = groups
                .par_iter()
                .zip(inputs.par_iter())
                .map(|(g, tris)| {
                    let child = g
                        .iter()
                        .map(|c| {
                            let waited = waited.get(c).copied().unwrap_or(0.0);
                            dag.clusters[*c as usize].self_error.max(waited)
                        })
                        .fold(0.0f32, f32::max);
                    let mut sum = 0.0f64;
                    for t in tris {
                        let p = t.v.map(|v| dag.vs.pos[v as usize]);
                        sum += f64::from(dist(p[0], p[1]) + dist(p[1], p[2]) + dist(p[2], p[0]));
                    }
                    let mean_edge = (sum / (3 * tris.len().max(1)) as f64) as f32;
                    let sphere = g.iter().fold(dag.clusters[g[0] as usize].sphere, |s, &c| {
                        sphere_union(s, dag.clusters[c as usize].sphere)
                    });
                    (child.max(SAMPLING_FRACTION * mean_edge), 2.0 * sphere[3])
                })
                .collect();
            let free = again.is_some_and(|from| level >= from);
            let mut relax = 1.0f32;
            let limit_of = |r: f32, relax: f32| (GROWTH * r * relax).min(most);
            let (results, accepted) = loop {
                let attr = |v: u32| attr_of(&dag.vs, v);
                let attr_dyn: Option<&(dyn Fn(u32) -> Option<VertexAttr> + Sync)> =
                    format_layout.then_some(&attr as _);
                let results: Vec<SimplifyResult> = inputs
                    .par_iter()
                    .zip(reference.par_iter())
                    .map(|(tris, &(r, _))| {
                        simplify_group(
                            &dag.vs,
                            tris,
                            tris.len() * RATIO.0 / RATIO.1,
                            limit_of(r, relax),
                            whole,
                            free,
                            keep_cover || again.is_some(),
                            global.as_ref(),
                            attr_dyn,
                            skin,
                        )
                    })
                    .collect();
                let accepted: Vec<bool> = results
                    .iter()
                    .zip(&inputs)
                    .map(|(r, i)| r.tris.len() * ACCEPT.1 <= i.len() * ACCEPT.0)
                    .collect();
                let exhausted = reference
                    .iter()
                    .all(|&(r, diameter)| limit_of(r, relax) >= diameter.min(most));
                if accepted.iter().any(|&a| a) || exhausted {
                    break (results, accepted);
                }
                relax *= 2.0;
            };
            // How much of the area of the groups that got through is left.
            let kept = {
                let mut areas = [0.0f64; 2];
                let base = dag.vs.len() as u32;
                for ((result, input), _) in
                    results.iter().zip(&inputs).zip(&accepted).filter(|x| *x.1)
                {
                    let area = |p: [V3; 3]| {
                        0.5 * f64::from(length(cross(sub(p[1], p[0]), sub(p[2], p[0]))))
                    };
                    let at = |v: u32| match v.checked_sub(base) {
                        Some(new) => result.new_verts[new as usize].pos,
                        None => dag.vs.pos[v as usize],
                    };
                    areas[0] += input.iter().map(|t| area(t.v.map(at))).sum::<f64>();
                    areas[1] += result.tris.iter().map(|t| area(t.0.map(at))).sum::<f64>();
                }
                areas[1] / areas[0].max(1e-30)
            };
            if std::env::var("VG_DBG").is_ok() {
                let (l, v, fl) = results.iter().fold((0usize, 0usize, 0usize), |a, r| {
                    (a.0 + r.locked, a.1 + r.verts, a.2 + r.small)
                });
                let old: usize = inputs.iter().map(Vec::len).sum();
                let new: usize = results
                    .iter()
                    .zip(&accepted)
                    .zip(&inputs)
                    .map(|((r, &a), i)| if a { r.tris.len() } else { i.len() })
                    .sum();
                eprintln!("DBG area kept {:.4}", kept);
                eprintln!(
                "DBG level {level} clusters {} groups {} accepted {} relax {relax} old {old} new {new} locked {:.1}% small pieces {:.1}%",
                cur.len(),
                groups.len(),
                accepted.iter().filter(|&&a| a).count(),
                100.0 * l as f64 / v.max(1) as f64,
                100.0 * fl as f64 / old.max(1) as f64
            );
            }
            if again.is_none() {
                if accepted.contains(&false) {
                    stalled.get_or_insert(level);
                }
                if before.is_none() && (stalled.is_some() || kept < KEEPS_COVER) {
                    before = Some(Before::of(&dag, &cur, level));
                }
            }
            if !accepted.iter().any(|&a| a) {
                // Nothing simplifies at any error, or not before the cells are larger: the
                // current clusters are the roots, but for those that join the cells.
                settled = most.is_infinite();
                level += 1;
                continue;
            }

            done(Stage::Simplify);

            // What moves the vertices the simplifier placed: what moves the original surface
            // the group stands for, where they are.
            let moved: Vec<Vec<Influences>> = if skin.is_some() {
                let of = |(i, result): (usize, &SimplifyResult)| {
                    if !accepted[i] || result.new_verts.is_empty() {
                        return Vec::new();
                    }
                    let clusters = groups[i].iter().map(|&c| &dag.clusters[c as usize]);
                    let mut region: Vec<u32> = clusters
                        .flat_map(|c| c.refs.iter().chain(&c.claimed).copied())
                        .collect();
                    region.sort_unstable();
                    region.dedup();
                    let region = region.iter().map(|&t| original[t as usize]).collect();
                    skin::of_placed(
                        &dag.vs,
                        &inputs[i],
                        result,
                        region,
                        limit_of(reference[i].0, relax),
                    )
                };
                results.par_iter().enumerate().map(of).collect()
            } else {
                vec![Vec::new(); results.len()]
            };

            // Serial: allocate the placed vertices (ids must not depend on thread
            // scheduling) and translate output corners to global ids.
            let base0 = dag.vs.len() as u32;
            let mut staged: Vec<Option<Vec<MatTri>>> = Vec::with_capacity(results.len());
            // Of each group, the error of leaving pieces out and which.
            let mut thinned: Vec<(f32, Vec<u32>)> = Vec::with_capacity(results.len());
            for ((res, &ok), moved) in results.iter().zip(&accepted).zip(&moved) {
                thinned.push((res.thinned, res.left_out.clone()));
                if !ok {
                    staged.push(None);
                    continue;
                }
                let wedge_pids: Vec<u32> = (0..res.wedges).map(|_| dag.vs.new_pid()).collect();
                let mut per_pid: BTreeMap<u32, u32> = BTreeMap::new();
                let pids: Vec<u32> = res
                    .new_verts
                    .iter()
                    .map(|nv| match nv.pid {
                        NewPid::Existing(p) => p,
                        NewPid::Wedge(w) => wedge_pids[w as usize],
                    })
                    .collect();
                for (nv, &p) in res.new_verts.iter().zip(&pids) {
                    // A position shared with an existing vertex is a seam either way.
                    *per_pid.entry(p).or_default() += if matches!(nv.pid, NewPid::Existing(_)) {
                        2
                    } else {
                        1
                    };
                }
                let ids: Vec<u32> = res
                    .new_verts
                    .iter()
                    .zip(&pids)
                    .enumerate()
                    .map(|(i, (nv, &pid))| {
                        let record = match nv.attr {
                            NewAttr::Record(r) => r,
                            NewAttr::Bytes(b) => dag.vs.add_record(&b),
                        };
                        dag.vs.push_placed(
                            nv.pos,
                            record,
                            pid,
                            per_pid[&pid] > 1,
                            nv.piece,
                            moved.get(i).copied(),
                        )
                    })
                    .collect();
                staged.push(Some(
                    res.tris
                        .iter()
                        .map(|&(c, m)| {
                            let f = |x: u32| {
                                if x >= base0 {
                                    ids[(x - base0) as usize]
                                } else {
                                    x
                                }
                            };
                            ([f(c[0]), f(c[1]), f(c[2])], m)
                        })
                        .collect(),
                ));
            }
            drop(results);
            // Triangles that now reach across charts get corners on one of them.
            if free && format_layout {
                let attr = |v: u32| attr_of(&dag.vs, v);
                if chart.is_none() {
                    chart =
                        Some(crate::charts::charts(&dag.vs, &original, &attr).unwrap_or_default());
                }
                let chart = chart
                    .as_deref()
                    .filter(|c| !c.is_empty())
                    .unwrap_or_default();
                let torn: Vec<_> = groups
                    .par_iter()
                    .zip(&staged)
                    .map(|(members, tris)| {
                        let clusters = members.iter().map(|&c| &dag.clusters[c as usize]);
                        let mut region: Vec<u32> = clusters
                            .flat_map(|c| c.refs.iter().chain(&c.claimed).copied())
                            .collect();
                        region.sort_unstable();
                        region.dedup();
                        match tris {
                            Some(tris) if !chart.is_empty() => {
                                crate::charts::torn(&dag.vs, &original, chart, &region, tris, &attr)
                            }
                            _ => Vec::new(),
                        }
                    })
                    .collect();
                for (tris, torn) in staged.iter_mut().zip(torn) {
                    for (t, records) in torn {
                        let corners = &mut tris.as_mut().expect("a torn triangle")[t as usize].0;
                        for (v, record) in corners.iter_mut().zip(records) {
                            let i = *v as usize;
                            let vs = &mut dag.vs;
                            vs.seam[i] = true;
                            let (pos, pid, piece) = (vs.pos[i], vs.pid[i], vs.piece[i]);
                            let moved = vs.skin.get(i).copied();
                            let record = vs.add_record(&record);
                            *v = vs.push_placed(pos, record, pid, true, piece, moved);
                        }
                    }
                }
            }
            let parts: Vec<Option<Vec<Piece>>> = staged
                .par_iter()
                .map(|s| s.as_ref().map(|t| split_into_clusters(&dag.vs, t)))
                .collect();

            done(Stage::Split);

            // Each accepted group's sphere contains every child sphere (so
            // containment is monotone up the DAG) and every vertex the simplifier
            // produced; with it the largest error of its children.
            let spheres: Vec<Option<([f32; 4], f32)>> = groups
                .par_iter()
                .zip(&staged)
                .map(|(members, tris)| {
                    let mut sphere = dag.clusters[members[0] as usize].sphere;
                    let mut child_err = 0.0f32;
                    for &c in members {
                        sphere = sphere_union(sphere, dag.clusters[c as usize].sphere);
                        child_err = child_err.max(dag.clusters[c as usize].self_error);
                    }
                    for &v in tris.as_ref()?.iter().flat_map(|(t, _)| t) {
                        let p = dag.vs.pos[v as usize];
                        sphere = sphere_union(sphere, [p[0], p[1], p[2], 0.0]);
                    }
                    Some((sphere, child_err))
                })
                .collect();
            drop(staged);
            let floor_of = |sphere: [f32; 4]| 1e-5 * sphere[3].max(1e-6);

            // Measure the deviation of every simplified group from the original
            // surface it stands for (both directions, see `deviation`).
            let attr = |v: u32| attr_of(&dag.vs, v);
            let surface = Surface {
                pos: &dag.vs.pos,
                attr: &attr,
                seam: &dag.vs.seam,
            };
            // Level triangles by position id, to find each group's neighbours.
            let by_pid: Vec<(u32, u32, u32)> = {
                let mut v: Vec<(u32, u32, u32)> =
                    cur.iter()
                        .flat_map(|&c| {
                            let vs = &dag.vs;
                            dag.clusters[c as usize].tris.iter().enumerate().flat_map(
                                move |(ti, t)| t.map(|x| (vs.pid[x as usize], c, ti as u32)),
                            )
                        })
                        .collect();
                v.par_sort_unstable();
                v.dedup();
                v
            };
            let mut measured: Vec<Option<Measured>> = groups
                .par_iter()
                .zip(parts.par_iter())
                .zip(inputs.par_iter())
                .enumerate()
                .map(|(group, ((members, pieces), input))| {
                    let pieces = pieces.as_ref()?;
                    let mut owned: Vec<u32> = members
                        .iter()
                        .flat_map(|&c| dag.clusters[c as usize].refs.iter().copied())
                        .collect();
                    // A piece left out is no longer what the group is measured against: its
                    // error says what that changed.
                    let (error, left_out) = &thinned[group];
                    if !left_out.is_empty() {
                        owned.retain(|&i| {
                            let v = original[i as usize][0];
                            left_out.binary_search(&dag.vs.piece[v as usize]).is_err()
                        });
                    }
                    owned.sort_unstable();
                    let mut claimed: Vec<u32> = members
                        .iter()
                        .flat_map(|&c| dag.clusters[c as usize].claimed.iter().copied())
                        .collect();
                    claimed.sort_unstable();
                    claimed.dedup();
                    claimed.retain(|i| owned.binary_search(i).is_err());
                    // Triangles of other clusters sharing a position with the group.
                    let mut sorted_members = members.clone();
                    sorted_members.sort_unstable();
                    let mut pids: Vec<u32> = input
                        .iter()
                        .flat_map(|t| t.v.map(|v| dag.vs.pid[v as usize]))
                        .collect();
                    pids.sort_unstable();
                    pids.dedup();
                    let mut near: Vec<(u32, u32)> = Vec::new();
                    for p in pids {
                        let lo = by_pid.partition_point(|e| e.0 < p);
                        for &(q, c, t) in &by_pid[lo..] {
                            if q != p {
                                break;
                            }
                            if sorted_members.binary_search(&c).is_err() {
                                near.push((c, t));
                            }
                        }
                    }
                    near.sort_unstable();
                    near.dedup();
                    // Originals across the border belong to the bordering clusters: the
                    // result near the border is measured against them too.
                    let mut bordering: Vec<u32> = near.iter().map(|&(c, _)| c).collect();
                    bordering.dedup();
                    for c in bordering {
                        claimed.extend_from_slice(&dag.clusters[c as usize].refs);
                    }
                    claimed.sort_unstable();
                    claimed.dedup();
                    claimed.retain(|i| owned.binary_search(i).is_err());
                    let neighbours: Vec<[V3; 3]> = near
                        .iter()
                        .map(|&(c, t)| {
                            dag.clusters[c as usize].tris[t as usize]
                                .map(|v| dag.vs.pos[v as usize])
                        })
                        .collect();
                    let piece_tris: Vec<&[[u32; 3]]> =
                        pieces.iter().map(|p| p.0.as_slice()).collect();
                    // What the group's error is at least.
                    let enough = spheres[group]
                        .map_or(0.0, |(sphere, child)| child.max(floor_of(sphere)))
                        .max(*error);
                    let mut measured = measure(
                        &original,
                        Region {
                            owned: &owned,
                            claimed: &claimed,
                        },
                        &piece_tris,
                        &neighbours,
                        &surface,
                        &|v| {
                            let kind = dag.vs.kind(v);
                            kind.small.then(|| (dag.vs.piece[v as usize], kind.size))
                        },
                        free,
                        enough,
                    );
                    if let Some(poses) = &poses {
                        // Joints that turn can take the surfaces farther apart than they are at rest.
                        let owned: Vec<[u32; 3]> =
                            owned.iter().map(|&t| original[t as usize]).collect();
                        let around = near
                            .iter()
                            .map(|&(c, t)| dag.clusters[c as usize].tris[t as usize]);
                        let result: Vec<[u32; 3]> = pieces
                            .iter()
                            .flat_map(|p| p.0.iter().copied())
                            .chain(around)
                            .collect();
                        let v = skin::Vertices {
                            pos: &dag.vs.pos,
                            moved: &dag.vs.skin,
                        };
                        measured.position = measured.position.max(poses.apart(v, &owned, &result));
                    }
                    Some(measured)
                })
                .collect();

            // The parents of a group have at least its error, so one far beyond what it
            // was simplified to spoils all above it. It waits for the next level, among
            // other neighbours; but not when no group is better. Only of leaves and stems:
            // a solid has no part that can go missing, and waiting costs it triangles.
            let beyond: Vec<bool> = measured
                .iter()
                .zip(&reference)
                .zip(&inputs)
                .map(|((m, &(r, _)), input)| {
                    input.iter().any(|t| dag.vs.kind(t.v[0]).outlined)
                        && m.as_ref().is_some_and(|m| {
                            m.position.max(m.shading) > BEYOND * limit_of(r, relax)
                        })
                })
                .collect();
            if measured
                .iter()
                .zip(&beyond)
                .any(|(m, &beyond)| m.is_some() && !beyond)
            {
                for (m, _) in measured.iter_mut().zip(&beyond).filter(|x| *x.1) {
                    *m = None;
                }
            }
            for m in &mut measured {
                *m = m
                    .take()
                    .filter(|m| m.position.max(m.shading) <= BEYOND * most);
            }
            done(Stage::Measure);
            let mut next: Vec<u32> = Vec::with_capacity(cur.len());
            let limits = reference.iter().map(|&(r, _)| limit_of(r, relax));
            for (((((members, pieces), meas), (thinned, left_out)), sphere), limit) in groups
                .into_iter()
                .zip(parts)
                .zip(measured)
                .zip(thinned)
                .zip(spheres)
                .zip(limits)
            {
                let simplified = pieces.is_some();
                let (Some(pieces), Some(meas)) = (pieces, meas) else {
                    // Kept its triangles: the clusters wait for the next level.
                    if !simplified {
                        for &c in &members {
                            waited
                                .entry(c)
                                .and_modify(|least| *least = limit)
                                .or_insert(0.0);
                        }
                    }
                    next.extend_from_slice(&members);
                    continue;
                };
                let (sphere, child_err) = sphere.expect("a group with pieces has a sphere");
                let floor = floor_of(sphere);
                // The measured two-sided deviation from the original surface
                // (position, and normal/uv in the same unit) is the stored
                // error: a bound on what swapping this group in changes, with
                // nothing relaxed for density (the runtime controls overdraw
                // per tile instead). It already contains everything earlier
                // levels changed, so it is combined with the children's error
                // by max, only to keep the DAG monotone. Pieces that were left out
                // are not measured but count with their size (`thin`).
                let mut error = child_err
                    .max(meas.position)
                    .max(meas.shading)
                    .max(thinned)
                    .max(floor);
                if error <= child_err {
                    error = f32::from_bits(child_err.to_bits() + 1);
                }

                let gid = dag.groups.len() as u32;
                for &c in &members {
                    let cn = &mut dag.clusters[c as usize];
                    cn.parent_error = error;
                    cn.parent_sphere = sphere;
                    cn.consumer = gid;
                    // Cells may take the group's place later (`take_back`).
                    if !loose {
                        cn.refs = Vec::new();
                    }
                    cn.claimed = Vec::new();
                }
                let mut produced = Vec::new();
                for (((tris, mat), refs), claimed) in pieces
                    .into_iter()
                    .zip(meas.piece_refs)
                    .zip(meas.piece_claimed)
                {
                    produced.push(dag.clusters.len() as u32);
                    next.push(dag.clusters.len() as u32);
                    dag.clusters.push(ClusterNode {
                        tris,
                        mat,
                        sphere,
                        parent_sphere: sphere,
                        self_error: error,
                        parent_error: f32::INFINITY,
                        level: level + 1,
                        producer: gid,
                        consumer: NONE,
                        part: 0,
                        leaf: false,
                        cells: None,
                        refs,
                        claimed,
                        left_out: Vec::new(),
                    });
                }
                if loose {
                    pass_on(&mut dag, &members, &produced, &original, &left_out);
                }
                dag.groups.push(Group {
                    clusters: members,
                    level,
                    sphere,
                    error,
                    is_root: false,
                    produced,
                });
            }
            next.sort_unstable();
            cur = next;
            level += 1;
        }

        cur.extend(in_cells.take().into_iter().flat_map(|cells| cells.cur));
        // ── roots ──────────────────────────────────────────────────────────────
        for chunk in cur.chunks(ROOT_CHUNK) {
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
                level,
                sphere,
                error: f32::INFINITY,
                is_root: true,
                produced: Vec::new(),
            });
        }
        if fits(&dag) || again.is_some() {
            break;
        }
        let Some(before) = before.take() else {
            break;
        };
        (cur, level) = before.restore(&mut dag);
        waited.clear();
        again = Some(stalled.unwrap_or(level));
    }
    for c in &mut dag.clusters {
        c.refs = Vec::new();
        c.claimed = Vec::new();
        c.left_out = Vec::new();
    }
    Ok(dag)
}
