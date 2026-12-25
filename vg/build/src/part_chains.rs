//! Assets cooked from parts with their own level chains (`helio_vg_format::INST_COMPOSED`,
//! `helio_vg_format::composed`).
//!
//! The input is a set of parts (pieces of geometry placed together: a twig's leaves and its stem),
//! each with a chain of levels already cooked elsewhere (finest first, each with its error in the
//! asset's units). The output is an ordinary `.vgeo` whose DAG is one chain a *bundle* of parts:
//!
//! - parts of the same class ([`PartChain::class`]) and chain length are bundled, in space-filling
//!   order, up to [`BUNDLE_TRIANGLES`] triangles at their finest level and [`BUNDLE_PARTS`] parts; a
//!   part with more triangles is a bundle of its own;
//! - each (bundle, level) becomes clusters of up to 128 triangles holding its members' triangles
//!   at that level, so a leaf of a few triangles shares its cluster with others instead of filling
//!   one alone. The clusters are filled in the order of the parts' thinning ranks
//!   ([`PartChain::rank`], [`fill`]), not of their places: a pass that thins draws the parts of a
//!   run of ranks, so it draws a few of a bundle's clusters whole and none of the rest, where
//!   clusters of neighbours would each keep a few parts. Nothing is lost by it: every cluster of a
//!   bundle has the bundle's sphere either way;
//! - each cluster has part rows of its own: first one for the cluster ([`PartRow::Cluster`]: the
//!   caller writes there what its parts are together), then one a part it holds, in rank order. The
//!   cluster carries `GpuCluster::FLAG_PARTS`, its first row in its flags (bits `PART_SHIFT..`), and
//!   one byte a vertex: the vertex's part row is the first row plus that byte (never 0, the
//!   cluster's own). A pass thins and enlarges each part per vertex from its row, and drops a
//!   cluster by the cluster's; the cut works per bundle;
//! - [`PartChainsAsset::rows`] says what each row describes, a part's by the row [`part_row`] numbers
//!   in the input's order (the caller writes its part table in the new order);
//! - a (bundle, level) is the group that the next level of the same bundle replaces: the cut picks
//!   a level a bundle by its errors exactly as it picks levels of a simplified mesh (a level's error
//!   the largest of its members' at that level, parent error = the next level's error, the last
//!   level a root). Bundling never coarsens a member: each draws at a level at least as fine as on
//!   its own;
//! - every cluster of a bundle at a level uses the bundle's bounding sphere at that level, so the
//!   cut's tests agree across it;
//! - bundles join as they coarsen ([`bundle_tree`]): at each level neighbouring bundles of one class
//!   and chain length become one, while the clusters they replace fit one group and the joined
//!   bundle fits one at this and every coarser level. Two reasons: a bundle is sized by its finest
//!   level, so kept to itself each coarser level would leave its clusters emptier, and a cluster
//!   costs the cull and the raster the same however few triangles it holds; and of `n` clusters a
//!   bundle draws about `1 + n d` at density `d`, so the coarser levels, where thinning acts, want
//!   as many clusters a bundle as a group holds. The joined level's group is every joined bundle's
//!   clusters, so they change level together, under the union of their spheres and the largest of
//!   their errors. A bundle that needs lanes (below) joins no other;
//! - the bundles' coarsest levels are packed ([`pack_coarsest`]): neighbours of one class, whatever
//!   their chains' lengths, put the same triangles into shared clusters one level above, up to one
//!   group's, on copies of the vertices that name their parts in the pack's rows. Nothing is
//!   merged or moved, so there is nothing to accept: the parts still thin and enlarge one by one.
//!   A pack takes over where every member is at its coarsest level. It is made of two bundles or
//!   more and never holds more clusters than they did: their ranks sorted together, it draws about
//!   one cluster fewer for each bundle joined, at any density;
//! - the coarsest level's clusters are the roots, at the asset's top level (all parts resident from
//!   the start), finer levels below.
//! - with levels above the bundles ([`PartChainsInput::merged`], finest first: each the whole asset
//!   merged across its parts and simplified by the caller, over vertices no part uses), the bundles'
//!   coarsest levels are not roots. They are consumed, in spatial chunks of at most one group's
//!   clusters, by the first merged level; each merged level by the next; the last one's clusters are
//!   the roots. Every cluster and group of a merged level carries the asset's sphere and the level's
//!   error, so all its chunks change level together, as a bundle's lanes do. A merged level's
//!   triangles are shared out among the chunks in the same space-filling order, so each chunk's
//!   group produces the merged clusters nearest its members (a cluster names the one group whose
//!   members it stands for while their page is not resident). A merged cluster carries one part row
//!   of its own ([`merged_row`]) and no row for the cluster: the caller writes there a part that is
//!   never thinned or enlarged, and every merged vertex names it (offset 0);
//! - a bundle whose level holds more clusters than one page carries is split into lanes: its
//!   triangles of every level go to slabs along its longest axis (cut at quantiles of its finest
//!   level), and each lane is a chain of its own with the bundle's parts, sphere and errors, so
//!   every lane picks the same level as its siblings and the bundle never cracks. A lane empty at a
//!   level draws nothing there.
//!
//! Nothing is simplified here: the levels are the caller's. Parts never share a vertex (a vertex
//! names one part).

use std::collections::BTreeMap;

use helio_vg_format::{GpuCluster, CLUSTER_MAX_TRIS, CLUSTER_MAX_VERTS};

use crate::cluster::cluster_tris;
use crate::dag::{ClusterNode, Dag, Group, NONE};
use crate::math::{bounding_sphere, morton3, morton_frame, sphere_union};
use crate::mesh::{BuildError, VertexStore};
use crate::pack::{write_vgeo, BuildOptions};
use crate::room::{Footprint, Load};

/// Root clusters a hierarchy leaf holds (as `dag`'s roots).
const ROOT_CHUNK: usize = 8;

/// Most lanes a bundle is split into before the build gives up ([`BuildError::GroupTooLarge`]).
const MAX_LANES: usize = 256;

/// Most triangles a bundle holds at its finest level (four full clusters): bundles of small parts
/// fill their clusters, and the cut still chooses levels for a small neighbourhood at a time.
pub const BUNDLE_TRIANGLES: usize = 512;

/// Most parts a bundle holds at its finest level (bundles that join hold more).
const BUNDLE_PARTS: usize = 256;

/// Most parts one cluster holds: a vertex names its part by a byte, whose 0 is the cluster's own row.
const CLUSTER_PARTS: usize = GpuCluster::MAX_CLUSTER_PARTS as usize - 1;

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
    /// The part's place in the order parts are thinned in (`helio_vg_format::parts::rank_of` of its
    /// index): parts close in it share clusters.
    pub rank: u32,
}

/// What a row of the asset's part table describes ([`PartChainsAsset::rows`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartRow {
    /// A cluster: the `parts` rows after this one, together
    /// (`helio_vg_format::composed::ComposedPart::cluster`).
    Cluster { parts: u32 },
    /// The row of this number in the input's order ([`part_row`], [`merged_row`]).
    Part(u32),
}

/// The vertices every part's levels index, and the parts.
pub struct PartChainsInput<'a> {
    pub positions: &'a [[f32; 3]],
    /// `positions.len() * attribute_stride` bytes, copied verbatim (`helio_vg_format::VertexAttr`).
    pub attributes: &'a [u8],
    pub attribute_stride: usize,
    pub parts: &'a [PartChain<'a>],
    /// Levels above the bundles, finest first (module doc): each the whole asset as one mesh, its
    /// triangles indexing vertices of [`Self::positions`] that no part's level uses, its error
    /// against the full asset (made strictly larger than the level below it). Empty: every
    /// bundle's coarsest level is a root.
    pub merged: &'a [PartLevel<'a>],
}

/// What [`build_part_chains`] cooks: the `.vgeo`, and the order of its part rows.
pub struct PartChainsAsset {
    pub vgeo: Vec<u8>,
    /// What each row of the asset's part table describes: a cluster's own row, then its parts',
    /// cluster after cluster; then one row a merged level ([`merged_row`]).
    pub rows: Vec<PartRow>,
    /// Clusters of the asset's coarsest level (the cut of an instance small on screen), and their
    /// largest error.
    pub root_clusters: u32,
    pub root_error: f32,
}

/// The row of level `level` of part `part` in the input's order: parts in order, each part's
/// levels in order. [`PartChainsAsset::rows`] maps the asset's rows to these.
pub fn part_row(parts: &[PartChain<'_>], part: usize, level: usize) -> u32 {
    (parts[..part].iter().map(|p| p.levels.len()).sum::<usize>() + level) as u32
}

/// The row of merged level `level` ([`PartChainsInput::merged`]) in the input's order: after every
/// part's rows. In the asset the merged levels' rows are the last ones, after every cluster's.
pub fn merged_row(parts: &[PartChain<'_>], level: usize) -> u32 {
    (parts.iter().map(|p| p.levels.len()).sum::<usize>() + level) as u32
}

/// The owner of a vertex a merged level uses (no part's index).
const MERGED: u32 = u32::MAX - 1;

/// A level's triangles by material, without degenerate ones. Each vertex it uses is claimed for
/// `who` (a part's index, or [`MERGED`]) in `owner`; a vertex another owner holds is refused.
fn level_triangles(
    level: &PartLevel<'_>,
    vs: &VertexStore,
    owner: &mut [u32],
    who: u32,
) -> Result<BTreeMap<u32, Vec<[u32; 3]>>, BuildError> {
    let n = owner.len();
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
                u32::MAX => owner[v as usize] = who,
                o if o == who => {}
                _ => return Err(BuildError::SharedPartVertex),
            }
        }
        let p = [
            vs.pid[c[0] as usize],
            vs.pid[c[1] as usize],
            vs.pid[c[2] as usize],
        ];
        if p[0] == p[1] || p[1] == p[2] || p[0] == p[2] {
            continue;
        }
        let mat = level.tri_material.get(t).copied().unwrap_or(0);
        by_mat.entry(mat).or_default().push([c[0], c[1], c[2]]);
    }
    Ok(by_mat)
}

/// Triangles of one part, level and material that go into one cluster together.
struct Chunk {
    tris: Vec<[u32; 3]>,
    /// Distinct vertices they use.
    verts: usize,
}

/// A part's (or a lane's) triangles of one level, by material.
type Chunks = BTreeMap<u32, Vec<Chunk>>;

impl Chunk {
    fn new(tris: Vec<[u32; 3]>) -> Self {
        let mut used: Vec<u32> = tris.iter().flatten().copied().collect();
        used.sort_unstable();
        used.dedup();
        Self {
            tris,
            verts: used.len(),
        }
    }

    fn fits(&self, tris: usize, verts: usize) -> bool {
        tris + self.tris.len() <= CLUSTER_MAX_TRIS as usize
            && verts + self.verts <= CLUSTER_MAX_VERTS as usize
    }
}

/// One part's triangles of a level and material as chunks: one, or its own clusters where it does
/// not fit one, the smallest last (other parts may join that one).
fn chunks_of(vs: &VertexStore, tris: Vec<[u32; 3]>) -> Vec<Chunk> {
    let whole = Chunk::new(tris);
    if whole.fits(0, 0) {
        return vec![whole];
    }
    let mut out: Vec<Chunk> = cluster_tris(vs, &whole.tris)
        .into_iter()
        .map(|c| Chunk::new(c.iter().map(|&i| whole.tris[i as usize]).collect()))
        .collect();
    out.sort_by_key(|c| std::cmp::Reverse(c.tris.len()));
    out
}

/// A part's levels made ready: its triangles as chunks, its errors (strictly increasing), its
/// sphere, its finest level's triangle count, its rank and the input's row of its finest level.
struct Prepared {
    levels: Vec<Chunks>,
    errors: Vec<f32>,
    sphere: [f32; 4],
    finest: usize,
    rank: u32,
    first_row: u32,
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
/// spheres' centres, each up to [`BUNDLE_TRIANGLES`] finest triangles and [`BUNDLE_PARTS`] parts.
fn bundles(parts: &[PartChain<'_>], prepared: &[Option<Prepared>]) -> Vec<Vec<usize>> {
    let mut by_kind: BTreeMap<(u32, usize), Vec<usize>> = BTreeMap::new();
    for (pi, p) in prepared.iter().enumerate() {
        if p.is_some() {
            by_kind
                .entry((parts[pi].class, parts[pi].levels.len()))
                .or_default()
                .push(pi);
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
            let q = |k: usize| {
                (((s[k] - lo[k]) / (hi[k] - lo[k]).max(1e-20)) * 1023.0).clamp(0.0, 1023.0) as u32
            };
            spread(q(0)) | (spread(q(1)) << 1) | (spread(q(2)) << 2)
        };
        members.sort_by_key(|&pi| (morton(pi), pi));
        let mut bundle: Vec<usize> = Vec::new();
        let mut triangles = 0usize;
        for pi in members {
            let t = ready(pi).finest;
            if !bundle.is_empty()
                && (bundle.len() >= BUNDLE_PARTS || triangles + t > BUNDLE_TRIANGLES)
            {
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

/// One part at one level, to be put into clusters.
struct Piece<'a> {
    part: usize,
    level: usize,
    rank: u32,
    chunks: &'a Chunks,
}

/// A cluster as [`fill`] makes it.
struct Filled<'a> {
    mat: u32,
    /// The (part, level)s it holds, in rank order.
    members: Vec<(usize, usize)>,
    /// Its triangles, each chunk with the byte its vertices name their part by: the member's place
    /// plus one (row 0 is the cluster's).
    chunks: Vec<(u32, &'a Chunk)>,
    tris: usize,
    verts: usize,
}

/// What `filled` takes of a page.
fn load(footprint: Footprint, filled: &[Filled<'_>]) -> Load {
    filled.iter().map(|f| footprint.load(f.tris, f.verts)).sum()
}

/// The clusters of `pieces`: by material, filled in the order of the pieces' ranks, a chunk whole in
/// one cluster and a new cluster where the next does not fit. So each cluster holds a run of the rank
/// order, and no two of one material overlap in it but at a part cut into chunks.
fn fill(mut pieces: Vec<Piece<'_>>) -> Vec<Filled<'_>> {
    pieces.sort_unstable_by_key(|p| (p.rank, p.part, p.level));
    let mut by_mat: BTreeMap<u32, Vec<Filled<'_>>> = BTreeMap::new();
    for piece in pieces {
        let member = (piece.part, piece.level);
        for (&mat, chunks) in piece.chunks {
            let clusters = by_mat.entry(mat).or_default();
            for chunk in chunks {
                let joins = clusters.last().is_some_and(|c| {
                    chunk.fits(c.tris, c.verts)
                        && (c.members.len() < CLUSTER_PARTS || c.members.last() == Some(&member))
                });
                if !joins {
                    clusters.push(Filled {
                        mat,
                        members: Vec::new(),
                        chunks: Vec::new(),
                        tris: 0,
                        verts: 0,
                    });
                }
                let cluster = clusters.last_mut().expect("a cluster was just made");
                if cluster.members.last() != Some(&member) {
                    cluster.members.push(member);
                }
                let byte = cluster.members.len() as u32;
                cluster.chunks.push((byte, chunk));
                cluster.tris += chunk.tris.len();
                cluster.verts += chunk.verts;
            }
        }
    }
    by_mat.into_values().flatten().collect()
}

fn ready(prepared: &[Option<Prepared>], part: usize) -> &Prepared {
    prepared[part]
        .as_ref()
        .expect("bundles hold prepared parts")
}

/// The clusters of `members` ((part, level)s).
fn fill_members(
    prepared: &[Option<Prepared>],
    members: impl Iterator<Item = (usize, usize)>,
) -> Vec<Filled<'_>> {
    fill(
        members
            .map(|(part, level)| {
                let p = ready(prepared, part);
                Piece {
                    part,
                    level,
                    rank: p.rank,
                    chunks: &p.levels[level],
                }
            })
            .collect(),
    )
}

/// The clusters of level `li` of the parts of `bundle`.
fn fill_level<'a>(
    prepared: &'a [Option<Prepared>],
    bundle: &[usize],
    li: usize,
) -> Vec<Filled<'a>> {
    fill_members(prepared, bundle.iter().map(|&pi| (pi, li)))
}

/// Where a level's clusters stand in the DAG.
#[derive(Clone, Copy)]
struct Standing {
    sphere: [f32; 4],
    error: f32,
    level: u32,
    producer: u32,
}

/// The DAG as it is built.
struct Build {
    dag: Dag,
    /// Whether a vertex names its part yet.
    named: Vec<bool>,
    rows: Vec<PartRow>,
}

impl Build {
    /// Vertex `v` naming its part by `byte`: itself, or a copy where another cluster already has it
    /// name its part differently.
    fn naming(&mut self, copies: &mut BTreeMap<u32, u32>, v: u32, byte: u8) -> u32 {
        let at = v as usize;
        if !self.named[at] {
            self.named[at] = true;
            self.dag.vertex_part[at] = byte;
        }
        if self.dag.vertex_part[at] == byte {
            return v;
        }
        *copies.entry(v).or_insert_with(|| {
            self.named.push(true);
            self.dag.vertex_part.push(byte);
            let vs = &mut self.dag.vs;
            vs.push_placed(
                vs.pos[at],
                vs.attr[at],
                vs.pid[at],
                vs.seam[at],
                vs.piece[at],
                None,
            )
        })
    }

    /// Adds `filled` as clusters, each with its rows, and returns them. They are roots until
    /// something consumes them.
    fn emit(
        &mut self,
        prepared: &[Option<Prepared>],
        filled: Vec<Filled<'_>>,
        at: Standing,
    ) -> Vec<u32> {
        let first = self.dag.clusters.len() as u32;
        for f in filled {
            let part = self.rows.len() as u32;
            self.rows.push(PartRow::Cluster {
                parts: f.members.len() as u32,
            });
            self.rows.extend(
                f.members
                    .iter()
                    .map(|&(pi, li)| PartRow::Part(ready(prepared, pi).first_row + li as u32)),
            );
            // A vertex belongs to one part, and a cluster names a part by one byte.
            let mut copies: BTreeMap<u32, u32> = BTreeMap::new();
            let mut tris = Vec::with_capacity(f.tris);
            for (byte, chunk) in f.chunks {
                for t in &chunk.tris {
                    tris.push(t.map(|v| self.naming(&mut copies, v, byte as u8)));
                }
            }
            self.dag.clusters.push(ClusterNode {
                tris,
                mat: f.mat,
                sphere: at.sphere,
                parent_sphere: at.sphere,
                self_error: at.error,
                parent_error: f32::INFINITY,
                level: at.level,
                producer: at.producer,
                consumer: NONE,
                part,
                // Nothing finer replaces it (a lane may start above level 0).
                leaf: at.producer == NONE,
                cells: None,
                refs: Vec::new(),
                claimed: Vec::new(),
                left_out: Vec::new(),
            });
        }
        (first..self.dag.clusters.len() as u32).collect()
    }

    /// Makes `clusters` (of DAG level `level`) one group that something coarser, under `sphere` and
    /// `error`, replaces. Its products are the caller's to name.
    fn consume(&mut self, clusters: Vec<u32>, level: u32, sphere: [f32; 4], error: f32) -> u32 {
        let gid = self.dag.groups.len() as u32;
        for &c in &clusters {
            let cluster = &mut self.dag.clusters[c as usize];
            cluster.parent_error = error;
            cluster.parent_sphere = sphere;
            cluster.consumer = gid;
        }
        self.dag.groups.push(Group {
            clusters,
            level,
            sphere,
            error,
            is_root: false,
            produced: Vec::new(),
        });
        gid
    }
}

/// A bundle, or bundles joined, at the level reached so far: at the end, what [`pack_coarsest`]
/// packs.
struct Joined {
    members: Vec<usize>,
    /// The level its clusters are of.
    level: usize,
    /// Its clusters, of every lane.
    clusters: Vec<u32>,
    /// What they take of a page.
    load: Load,
    sphere: [f32; 4],
    error: f32,
}

/// The levels of `bundles` (one class, one chain length `len`, in space-filling order, each fitting
/// one group at every level), joining neighbours as they coarsen (module doc). `first_level` is the
/// DAG level of the parts' finest level. Returns what the bundles came to at their coarsest.
fn bundle_tree(
    build: &mut Build,
    prepared: &[Option<Prepared>],
    bundles: Vec<Vec<usize>>,
    len: usize,
    first_level: u32,
    footprint: Footprint,
) -> Vec<Joined> {
    let mut current: Vec<Joined> = Vec::with_capacity(bundles.len());
    for members in bundles {
        let sphere = members
            .iter()
            .skip(1)
            .fold(ready(prepared, members[0]).sphere, |s, &pi| {
                sphere_union(s, ready(prepared, pi).sphere)
            });
        let error = members
            .iter()
            .map(|&pi| ready(prepared, pi).errors[0])
            .fold(0.0, f32::max);
        let filled = fill_level(prepared, &members, 0);
        let load = load(footprint, &filled);
        let clusters = build.emit(
            prepared,
            filled,
            Standing {
                sphere,
                error,
                level: first_level,
                producer: NONE,
            },
        );
        current.push(Joined {
            members,
            level: 0,
            clusters,
            load,
            sphere,
            error,
        });
    }
    for li in 1..len {
        // Neighbours joined while what they replace is one group and what they become fits one, at
        // this level and at every one above (a joined bundle is never taken apart again).
        let mut runs: Vec<Vec<Joined>> = Vec::new();
        let (mut members, mut replaced): (Vec<usize>, Load) = (Vec::new(), Load::default());
        for unit in current {
            members.extend_from_slice(&unit.members);
            let joins = !runs.is_empty()
                && (replaced + unit.load).fits()
                && (li..len).all(|l| load(footprint, &fill_level(prepared, &members, l)).fits());
            if !joins {
                runs.push(Vec::new());
                members.clone_from(&unit.members);
                replaced = Load::default();
            }
            replaced = replaced + unit.load;
            runs.last_mut().expect("a run was just made").push(unit);
        }
        current = Vec::with_capacity(runs.len());
        for run in runs {
            let members: Vec<usize> = run.iter().flat_map(|u| u.members.iter().copied()).collect();
            let filled = fill_level(prepared, &members, li);
            // Nothing is left of these parts at this level: they stay as they are.
            if filled.is_empty() {
                current.extend(run);
                continue;
            }
            let sphere = run
                .iter()
                .skip(1)
                .fold(run[0].sphere, |s, u| sphere_union(s, u.sphere));
            let below = run.iter().map(|u| u.error).fold(0.0f32, f32::max);
            let error = increasing([
                below,
                members
                    .iter()
                    .map(|&pi| ready(prepared, pi).errors[li])
                    .fold(0.0, f32::max),
            ])[1];
            let consumed: Vec<u32> = run
                .iter()
                .flat_map(|u| u.clusters.iter().copied())
                .collect();
            let level = first_level + li as u32;
            let producer = if consumed.is_empty() {
                NONE
            } else {
                build.consume(consumed, level - 1, sphere, error)
            };
            let load = load(footprint, &filled);
            let clusters = build.emit(
                prepared,
                filled,
                Standing {
                    sphere,
                    error,
                    level,
                    producer,
                },
            );
            if producer != NONE {
                build.dag.groups[producer as usize]
                    .produced
                    .clone_from(&clusters);
            }
            current.push(Joined {
                members,
                level: li,
                clusters,
                load,
                sphere,
                error,
            });
        }
    }
    current
}

/// The levels of a bundle split into `lanes` (module doc), each a chain under the bundle's sphere
/// and errors. Returns the bundle at its coarsest level.
fn lane_chains(
    build: &mut Build,
    prepared: &[Option<Prepared>],
    bundle: Vec<usize>,
    lanes: Vec<Lane>,
    len: usize,
    first_level: u32,
    footprint: Footprint,
) -> Joined {
    let sphere = bundle
        .iter()
        .skip(1)
        .fold(ready(prepared, bundle[0]).sphere, |s, &pi| {
            sphere_union(s, ready(prepared, pi).sphere)
        });
    let errors = increasing((0..len).map(|li| {
        bundle
            .iter()
            .map(|&pi| ready(prepared, pi).errors[li])
            .fold(0.0, f32::max)
    }));
    let (mut coarsest, mut coarsest_load) = (Vec::new(), Load::default());
    for lane in &lanes {
        let mut producer = NONE;
        for li in 0..len {
            let filled = fill_lane(prepared, lane, li);
            if filled.is_empty() {
                continue;
            }
            let level = first_level + li as u32;
            let load = load(footprint, &filled);
            let clusters = build.emit(
                prepared,
                filled,
                Standing {
                    sphere,
                    error: errors[li],
                    level,
                    producer,
                },
            );
            // What the lane's level below is replaced by (nothing, when the lane ends below).
            if producer != NONE {
                build.dag.groups[producer as usize]
                    .produced
                    .clone_from(&clusters);
            }
            if li + 1 == len {
                coarsest.extend(clusters);
                coarsest_load = coarsest_load + load;
            } else {
                producer = build.consume(clusters, level, sphere, errors[li + 1]);
            }
        }
    }
    Joined {
        members: bundle,
        level: len - 1,
        clusters: coarsest,
        load: coarsest_load,
        sphere,
        error: errors[len - 1],
    }
}

/// Packs the bundles' coarsest levels (each with its class) into shared clusters one level above
/// `top` (module doc), and returns the asset's roots. The roots are the level `top + 1` when
/// anything was packed, else the bundles' own clusters unchanged.
fn pack_coarsest(
    build: &mut Build,
    prepared: &[Option<Prepared>],
    coarsest: Vec<(u32, Joined)>,
    top: &mut u32,
) -> Vec<u32> {
    let mut by_class: BTreeMap<u32, Vec<Joined>> = BTreeMap::new();
    for (class, c) in coarsest {
        by_class.entry(class).or_default().push(c);
    }
    let mut packs: Vec<Vec<Joined>> = Vec::new();
    for (_, members) in by_class {
        let frame = morton_frame(
            members
                .iter()
                .map(|c| [c.sphere[0], c.sphere[1], c.sphere[2]]),
        );
        let mut order: Vec<(u64, usize, Joined)> = members
            .into_iter()
            .enumerate()
            .map(|(i, c)| {
                (
                    morton3([c.sphere[0], c.sphere[1], c.sphere[2]], frame),
                    i,
                    c,
                )
            })
            .collect();
        order.sort_by_key(|&(code, i, _)| (code, i));
        let mut pack: Vec<Joined> = Vec::new();
        let mut load = Load::default();
        for (_, _, c) in order {
            if !pack.is_empty() && !(load + c.load).fits() {
                packs.push(std::mem::take(&mut pack));
                load = Load::default();
            }
            load = load + c.load;
            pack.push(c);
        }
        packs.push(pack);
    }

    let mut roots: Vec<u32> = Vec::new();
    let mut packed_any = false;
    for pack in packs {
        let consumed: Vec<u32> = pack
            .iter()
            .flat_map(|c| c.clusters.iter().copied())
            .collect();
        // One bundle has nothing to share, and a level too large for one group (a bundle of many
        // lanes) keeps its own clusters.
        if pack.len() < 2 || !pack.iter().map(|c| c.load).sum::<Load>().fits() {
            roots.extend(consumed);
            continue;
        }
        let filled = fill_members(
            prepared,
            pack.iter()
                .flat_map(|c| c.members.iter().map(move |&pi| (pi, c.level))),
        );
        if filled.len() > consumed.len() {
            roots.extend(consumed);
            continue;
        }
        packed_any = true;
        let sphere = pack
            .iter()
            .skip(1)
            .fold(pack[0].sphere, |s, c| sphere_union(s, c.sphere));
        let worst = pack.iter().map(|c| c.error).fold(0.0f32, f32::max);
        let error = increasing([worst, worst])[1];
        let producer = build.consume(consumed, *top, sphere, error);
        let produced = build.emit(
            prepared,
            filled,
            Standing {
                sphere,
                error,
                level: *top + 1,
                producer,
            },
        );
        roots.extend_from_slice(&produced);
        build.dag.groups[producer as usize].produced = produced;
    }
    if packed_any {
        *top += 1;
    }
    for &id in &roots {
        build.dag.clusters[id as usize].level = *top;
    }
    roots
}

/// The DAG of `input` (see the module doc) and its part rows' order ([`PartChainsAsset::rows`]).
pub fn part_chain_dag(input: &PartChainsInput<'_>) -> Result<(Dag, Vec<PartRow>), BuildError> {
    let n = input.positions.len();
    if input.attributes.len() != n * input.attribute_stride {
        return Err(BuildError::BadAttributeArray);
    }
    if input.parts.iter().all(|p| p.levels.is_empty()) {
        return Err(BuildError::EmptyMesh);
    }
    let mut vs = VertexStore::new(n as u32, input.attribute_stride);
    for (i, p) in input.positions.iter().enumerate() {
        if !p.iter().all(|c| c.is_finite()) {
            return Err(BuildError::NonFinitePosition);
        }
        vs.push(*p, i as u32);
    }
    vs.release_lookup();
    let top = input
        .parts
        .iter()
        .map(|p| p.levels.len())
        .max()
        .unwrap_or(1) as u32
        - 1;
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
    let mut next_row = 0u32;
    for (pi, part) in input.parts.iter().enumerate() {
        let levels = &part.levels;
        let first_row = next_row;
        next_row += levels.len() as u32;
        if levels.is_empty() {
            prepared.push(None);
            continue;
        }
        // Triangles of every level, by material, without degenerate ones.
        let mut level_tris: Vec<BTreeMap<u32, Vec<[u32; 3]>>> = Vec::with_capacity(levels.len());
        for level in levels {
            level_tris.push(level_triangles(level, &dag.vs, &mut owner, pi as u32)?);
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
        let levels = level_tris
            .into_iter()
            .map(|by_mat| {
                by_mat
                    .into_iter()
                    .map(|(mat, tris)| (mat, chunks_of(&dag.vs, tris)))
                    .collect()
            })
            .collect();
        prepared.push(Some(Prepared {
            levels,
            errors,
            sphere,
            finest,
            rank: part.rank,
            first_row,
        }));
    }

    let footprint = Footprint::new(input.attribute_stride, false, true);
    let mut coarsest: Vec<(u32, Joined)> = Vec::new();
    // Bundles that fit a group at every level, by class and chain length: these join.
    let mut joining: BTreeMap<(u32, usize), Vec<Vec<usize>>> = BTreeMap::new();
    let mut build = Build {
        dag,
        named: vec![false; n],
        rows: Vec::new(),
    };
    for bundle in bundles(input.parts, &prepared) {
        let (class, len) = (
            input.parts[bundle[0]].class,
            input.parts[bundle[0]].levels.len(),
        );
        match split_lanes(&build.dag.vs, &prepared, &bundle, len, footprint)? {
            None => joining.entry((class, len)).or_default().push(bundle),
            Some(lanes) => coarsest.push((
                class,
                lane_chains(
                    &mut build,
                    &prepared,
                    bundle,
                    lanes,
                    len,
                    top + 1 - len as u32,
                    footprint,
                ),
            )),
        }
    }
    for ((class, len), run) in joining {
        coarsest.extend(
            bundle_tree(
                &mut build,
                &prepared,
                run,
                len,
                top + 1 - len as u32,
                footprint,
            )
            .into_iter()
            .map(|unit| (class, unit)),
        );
    }
    coarsest.retain(|(_, unit)| !unit.clusters.is_empty());
    if build.dag.clusters.is_empty() {
        return Err(BuildError::EmptyMesh);
    }
    let mut top = top;
    let mut roots = pack_coarsest(&mut build, &prepared, coarsest, &mut top);
    let Build {
        mut dag, mut rows, ..
    } = build;
    // ── levels above the bundles (module doc) ──────────────────────────────
    if !input.merged.is_empty() && !roots.is_empty() {
        let merged: Vec<BTreeMap<u32, Vec<[u32; 3]>>> = input
            .merged
            .iter()
            .map(|level| level_triangles(level, &dag.vs, &mut owner, MERGED))
            .collect::<Result<_, _>>()?;
        // One sphere for every merged level: the bundles' and every merged vertex.
        let mut sphere = roots
            .iter()
            .skip(1)
            .fold(dag.clusters[roots[0] as usize].sphere, |s, &c| {
                sphere_union(s, dag.clusters[c as usize].sphere)
            });
        for t in merged.iter().flat_map(|m| m.values()).flatten() {
            for &v in t {
                let p = dag.vs.pos[v as usize];
                sphere = sphere_union(sphere, [p[0], p[1], p[2], 0.0]);
            }
        }
        let mut error = roots
            .iter()
            .map(|&c| dag.clusters[c as usize].self_error)
            .fold(0.0f32, f32::max);
        for (k, (level, by_mat)) in input.merged.iter().zip(merged).enumerate() {
            // The merged rows are the asset's last.
            let row = rows.len() as u32;
            rows.push(PartRow::Part(merged_row(input.parts, k)));
            if by_mat.values().all(Vec::is_empty) {
                continue;
            }
            error = increasing([error, level.error])[1];
            let positions = &dag.vs.pos;
            let centroid = |t: &[u32; 3]| -> [f32; 3] {
                let p = t.map(|v| positions[v as usize]);
                [0, 1, 2].map(|a| (p[0][a] + p[1][a] + p[2][a]) / 3.0)
            };
            // The level below in space-filling order of its clusters, in chunks of one group.
            let centres: Vec<[f32; 3]> = roots
                .iter()
                .map(|&c| {
                    let tris = &dag.clusters[c as usize].tris;
                    let sum = tris
                        .iter()
                        .map(&centroid)
                        .fold([0.0f32; 3], |s, p| [s[0] + p[0], s[1] + p[1], s[2] + p[2]]);
                    sum.map(|x| x / tris.len().max(1) as f32)
                })
                .collect();
            let frame = morton_frame(centres.iter().copied());
            let mut order: Vec<(u64, u32)> = roots
                .iter()
                .zip(&centres)
                .map(|(&c, &p)| (morton3(p, frame), c))
                .collect();
            order.sort_unstable();
            let mut chunks: Vec<Vec<u32>> = Vec::new();
            let mut held = Load::default();
            for &(_, c) in &order {
                let more = footprint.load_of(&dag.clusters[c as usize].tris);
                if chunks.is_empty() || !(held + more).fits() {
                    chunks.push(Vec::new());
                    held = Load::default();
                }
                chunks.last_mut().expect("a chunk was just made").push(c);
                held = held + more;
            }
            // The merged triangles in the same order, an equal share a chunk.
            let mut tris: Vec<(u64, u32, [u32; 3])> = Vec::new();
            for (&mat, ts) in &by_mat {
                tris.extend(ts.iter().map(|t| (morton3(centroid(t), frame), mat, *t)));
            }
            tris.sort_unstable();
            let count = chunks.len();
            let mut next: Vec<u32> = Vec::new();
            for (j, chunk) in chunks.into_iter().enumerate() {
                let mut share: BTreeMap<u32, Vec<[u32; 3]>> = BTreeMap::new();
                for &(_, mat, t) in &tris[j * tris.len() / count..(j + 1) * tris.len() / count] {
                    share.entry(mat).or_default().push(t);
                }
                let produced_clusters = cluster_by_material(&dag.vs, share);
                let gid = dag.groups.len() as u32;
                for &c in &chunk {
                    let cn = &mut dag.clusters[c as usize];
                    cn.parent_error = error;
                    cn.parent_sphere = sphere;
                    cn.consumer = gid;
                }
                let mut produced = Vec::new();
                for (mat, ts, clusters) in produced_clusters {
                    for cl in clusters {
                        produced.push(dag.clusters.len() as u32);
                        dag.clusters.push(ClusterNode {
                            tris: cl.iter().map(|&i| ts[i as usize]).collect(),
                            mat,
                            sphere,
                            parent_sphere: sphere,
                            self_error: error,
                            parent_error: f32::INFINITY,
                            level: top + 1,
                            producer: gid,
                            consumer: NONE,
                            part: row,
                            leaf: false,
                            cells: None,
                            refs: Vec::new(),
                            claimed: Vec::new(),
                            left_out: Vec::new(),
                        });
                    }
                }
                next.extend_from_slice(&produced);
                dag.groups.push(Group {
                    clusters: chunk,
                    level: top,
                    sphere,
                    error,
                    is_root: false,
                    produced,
                });
            }
            roots = next;
            top += 1;
        }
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
    // Checked before the rows are written into the clusters' flags (`write_vgeo`).
    if rows.len() as u64 > u64::from(GpuCluster::MAX_PARTS) {
        return Err(BuildError::TooManyParts);
    }
    Ok((dag, rows))
}

/// The `.vgeo` of `input` and its part rows' order (see the module doc).
pub fn build_part_chains(
    input: &PartChainsInput<'_>,
    opts: &BuildOptions,
) -> Result<PartChainsAsset, BuildError> {
    let (dag, rows) = part_chain_dag(input)?;
    let vgeo = write_vgeo(&dag, input.attributes, input.attribute_stride, opts)?;
    let roots = || dag.clusters.iter().filter(|c| c.parent_error.is_infinite());
    Ok(PartChainsAsset {
        vgeo,
        rows,
        root_clusters: roots().count() as u32,
        root_error: roots().map(|c| c.self_error).fold(0.0, f32::max),
    })
}

/// Triangles by material as clusters (a material with none is left out).
fn cluster_by_material(vs: &VertexStore, by_mat: BTreeMap<u32, Vec<[u32; 3]>>) -> Clustered {
    by_mat
        .into_iter()
        .filter(|(_, ts)| !ts.is_empty())
        .map(|(mat, ts)| {
            let clusters = cluster_tris(vs, &ts);
            (mat, ts, clusters)
        })
        .collect()
}

/// Per material, its triangles and their clusters (indices into them).
type Clustered = Vec<(u32, Vec<[u32; 3]>, Vec<Vec<u32>>)>;

/// A lane of a bundle: a level's triangles by part.
type Lane = Vec<BTreeMap<usize, Chunks>>;

/// The clusters of level `li` of a lane.
fn fill_lane<'a>(
    prepared: &[Option<Prepared>],
    lane: &'a [BTreeMap<usize, Chunks>],
    li: usize,
) -> Vec<Filled<'a>> {
    fill(
        lane[li]
            .iter()
            .map(|(&part, chunks)| Piece {
                part,
                level: li,
                rank: ready(prepared, part).rank,
                chunks,
            })
            .collect(),
    )
}

/// The bundle's levels as lanes (module doc): `None` when every level's clusters fit a group, else
/// slabs along the longest axis of its finest level, doubled until every lane's levels fit.
fn split_lanes(
    vs: &VertexStore,
    prepared: &[Option<Prepared>],
    bundle: &[usize],
    len: usize,
    footprint: Footprint,
) -> Result<Option<Vec<Lane>>, BuildError> {
    let needed = (0..len)
        .map(|li| load(footprint, &fill_level(prepared, bundle, li)).groups())
        .max()
        .unwrap_or(0);
    if needed <= 1 {
        return Ok(None);
    }
    let centroid = |t: &[u32; 3]| {
        let p = t.map(|v| vs.pos[v as usize]);
        [0, 1, 2].map(|k| (p[0][k] + p[1][k] + p[2][k]) / 3.0)
    };
    // The longest axis of the finest level's centroids, and their sorted coordinates along it.
    let finest: Vec<[f32; 3]> = bundle
        .iter()
        .flat_map(|&pi| ready(prepared, pi).levels[0].values().flatten())
        .flat_map(|c| &c.tris)
        .map(centroid)
        .collect();
    if finest.is_empty() {
        return Err(BuildError::GroupTooLarge);
    }
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for c in &finest {
        for k in 0..3 {
            lo[k] = lo[k].min(c[k]);
            hi[k] = hi[k].max(c[k]);
        }
    }
    let axis = (0..3)
        .max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])))
        .unwrap_or(0);
    let mut along: Vec<f32> = finest.iter().map(|c| c[axis]).collect();
    along.sort_by(f32::total_cmp);
    let mut count = needed;
    while count <= MAX_LANES {
        let cuts: Vec<f32> = (1..count)
            .map(|i| along[(i * along.len() / count).min(along.len() - 1)])
            .collect();
        let lane_of = |t: &[u32; 3]| cuts.partition_point(|&cut| cut <= centroid(t)[axis]);
        let mut lanes: Vec<Lane> = (0..count).map(|_| Vec::with_capacity(len)).collect();
        for li in 0..len {
            let mut split: Vec<BTreeMap<(usize, u32), Vec<[u32; 3]>>> =
                vec![BTreeMap::new(); count];
            for &pi in bundle {
                for (&mat, chunks) in &ready(prepared, pi).levels[li] {
                    for t in chunks.iter().flat_map(|c| &c.tris) {
                        split[lane_of(t)].entry((pi, mat)).or_default().push(*t);
                    }
                }
            }
            for (lane, triangles) in lanes.iter_mut().zip(split) {
                let mut level: BTreeMap<usize, Chunks> = BTreeMap::new();
                for ((pi, mat), tris) in triangles {
                    level
                        .entry(pi)
                        .or_default()
                        .insert(mat, chunks_of(vs, tris));
                }
                lane.push(level);
            }
        }
        if lanes
            .iter()
            .all(|lane| (0..len).all(|li| load(footprint, &fill_lane(prepared, lane, li)).fits()))
        {
            return Ok(Some(
                lanes
                    .into_iter()
                    .filter(|lane| lane.iter().any(|level| !level.is_empty()))
                    .collect(),
            ));
        }
        count *= 2;
    }
    Err(BuildError::GroupTooLarge)
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_vg_format::composed::{placement_offset, span_survives_at, ComposedPart};
    use helio_vg_format::parts::rank_of;
    use std::collections::BTreeSet;

    /// The input's row that vertex `v` of cluster `c` names.
    fn named_row(dag: &Dag, rows: &[PartRow], c: &ClusterNode, v: u32) -> u32 {
        match rows[(c.part + u32::from(dag.vertex_part[v as usize])) as usize] {
            PartRow::Part(row) => row,
            PartRow::Cluster { .. } => panic!("a vertex names a cluster's own row"),
        }
    }

    /// The input's rows that a cluster's own rows describe: its first is the cluster's, with as many
    /// parts after it as it says.
    fn cluster_rows(rows: &[PartRow], first: u32) -> Vec<u32> {
        let PartRow::Cluster { parts } = rows[first as usize] else {
            panic!("a cluster's first row is its own")
        };
        rows[first as usize + 1..][..parts as usize]
            .iter()
            .map(|r| match *r {
                PartRow::Part(row) => row,
                PartRow::Cluster { .. } => panic!("fewer parts than the cluster's row says"),
            })
            .collect()
    }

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
            positions.extend([
                [x, 0.0, 0.0],
                [x + 1.0, 0.0, 0.0],
                [x + 1.0, 1.0, 0.0],
                [x, 1.0, 0.0],
            ]);
        }
        let quad = |k: u32| vec![4 * k, 4 * k + 1, 4 * k + 2, 4 * k, 4 * k + 2, 4 * k + 3];
        let (q0, q1, q2, q3) = (quad(0), quad(1), quad(2), quad(3));
        let parts = [
            PartChain {
                levels: vec![
                    PartLevel {
                        indices: &q0,
                        tri_material: &[],
                        error: 0.0,
                    },
                    PartLevel {
                        indices: &q1,
                        tri_material: &[],
                        error: 0.1,
                    },
                    PartLevel {
                        indices: &q2[..3],
                        tri_material: &[],
                        error: 0.1,
                    },
                ],
                class: 0,
                rank: rank_of(0),
            },
            // Of another class: nothing to pack its coarsest level with.
            PartChain {
                levels: vec![PartLevel {
                    indices: &q3,
                    tri_material: &[],
                    error: 0.0,
                }],
                class: 1,
                rank: rank_of(1),
            },
        ];
        let a = attrs(positions.len());
        let input = PartChainsInput {
            positions: &positions,
            attributes: &a,
            attribute_stride: helio_vg_format::ATTR_STRIDE as usize,
            parts: &parts,
            merged: &[],
        };
        let (dag, rows) = part_chain_dag(&input).expect("dag");
        assert_eq!(part_row(&parts, 1, 0), 3);
        let mut sorted: Vec<u32> = dag
            .clusters
            .iter()
            .flat_map(|c| cluster_rows(&rows, c.part))
            .collect();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![0, 1, 2, 3], "every input row once");
        assert_eq!(rows.len(), 8, "a row a cluster and a row a part");
        // A cluster's row (as the input numbers it) is its part's level: part 0's levels, part 1's.
        let input_row = |c: &ClusterNode| named_row(&dag, &rows, c, c.tris[0][0]);
        let by_level: Vec<(u32, u32)> = dag
            .clusters
            .iter()
            .map(|c| (input_row(c), c.level))
            .collect();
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
        assert!(
            dag.clusters[c2].parent_error.is_infinite()
                && dag.clusters[c3].parent_error.is_infinite()
        );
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
            for c in reader
                .page(page)
                .expect("page")
                .clusters()
                .expect("clusters")
            {
                assert_ne!(
                    c.flags & GpuCluster::FLAG_PARTS,
                    0,
                    "a cluster cooked from parts says so"
                );
                parts_seen.extend(cluster_rows(&rows, c.part_index()));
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
        (0..n as u32)
            .flat_map(|i| {
                let a = base + 2 * i;
                [a, a + 2, a + 3, a, a + 3, a + 1]
            })
            .collect()
    }

    /// A part whose finest level holds far more clusters than a page: it is a bundle of its own,
    /// split into lanes that each fit a group, every lane keeps the part's rows and errors, a lane
    /// with nothing at the coarse level ends there, and the file builds and reads back.
    #[test]
    fn a_part_too_large_for_a_page_is_split_into_lanes_that_keep_its_row() {
        let mut positions = Vec::new();
        let fine: Vec<u32> = (0..40)
            .flat_map(|row| strip(&mut positions, 500, row as f32 * 0.1))
            .collect();
        let mid = strip(&mut positions, 400, 10.0);
        let coarse = strip(&mut positions, 2, 20.0);
        let parts = [PartChain {
            levels: vec![
                PartLevel {
                    indices: &fine,
                    tri_material: &[],
                    error: 0.0,
                },
                PartLevel {
                    indices: &mid,
                    tri_material: &[],
                    error: 0.5,
                },
                PartLevel {
                    indices: &coarse,
                    tri_material: &[],
                    error: 2.0,
                },
            ],
            class: 0,
            rank: rank_of(0),
        }];
        let a = attrs(positions.len());
        let input = PartChainsInput {
            positions: &positions,
            attributes: &a,
            attribute_stride: helio_vg_format::ATTR_STRIDE as usize,
            parts: &parts,
            merged: &[],
        };
        let (dag, rows) = part_chain_dag(&input).expect("dag");
        let footprint = Footprint::new(input.attribute_stride, false, true);
        let load_of = |clusters: &[u32]| {
            clusters
                .iter()
                .map(|&c| footprint.load_of(&dag.clusters[c as usize].tris))
                .sum::<Load>()
        };
        assert!(
            dag.groups.iter().all(|g| load_of(&g.clusters).fits()),
            "every group fits a page"
        );
        let level0: Vec<u32> = (0..dag.clusters.len() as u32)
            .filter(|&c| dag.clusters[c as usize].level == 0)
            .collect();
        assert!(
            !load_of(&level0).fits(),
            "the finest level needed lanes: {} clusters",
            level0.len()
        );
        for c in &dag.clusters {
            let li = c.level as usize;
            assert_eq!(cluster_rows(&rows, c.part), vec![li as u32]);
            assert_eq!(
                c.self_error,
                dag.clusters
                    .iter()
                    .find(|d| d.level == c.level)
                    .unwrap()
                    .self_error
            );
        }
        // The coarse level's few triangles sit in one or two lanes: the others end below it.
        let ended = dag
            .groups
            .iter()
            .filter(|g| !g.is_root && g.level == 1 && g.produced.is_empty())
            .count();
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
                positions.extend([
                    [x, y, 0.0],
                    [x + s, y, 0.0],
                    [x + s, y + s, 0.0],
                    [x, y + s, 0.0],
                ]);
                // The finest level has two quads, coarser ones one.
                let mut ix = vec![base, base + 1, base + 2, base, base + 2, base + 3];
                if l == 0 {
                    let b2 = positions.len() as u32;
                    positions.extend([
                        [x, y, 0.05],
                        [x + s, y, 0.05],
                        [x + s, y + s, 0.05],
                        [x, y + s, 0.05],
                    ]);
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
                out.push((
                    c,
                    d.positions.clone(),
                    d.tris.clone(),
                    view.vertex_parts(i).expect("part bytes"),
                ));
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
                levels: c
                    .iter()
                    .enumerate()
                    .map(|(l, ix)| PartLevel {
                        indices: ix,
                        tri_material: &[],
                        error: 0.01 * (l as f32 + 1.0) * (1.0 + (i % 7) as f32 * 0.1),
                    })
                    .collect(),
                class: 0,
                rank: rank_of(i as u32),
            })
            .collect();
        let a = attrs(positions.len());
        let input = PartChainsInput {
            positions: &positions,
            attributes: &a,
            attribute_stride: helio_vg_format::ATTR_STRIDE as usize,
            parts: &parts,
            merged: &[],
        };
        let asset = build_part_chains(&input, &BuildOptions::default()).expect("vgeo");
        // The triangles each input row holds, as position triples (the file quantizes: compare to
        // the lattice step's tolerance by rounding).
        let key = |p: [f32; 3]| p.map(|x| (x * 1000.0).round() as i64);
        let mut wanted: BTreeMap<u32, Vec<[[i64; 3]; 3]>> = BTreeMap::new();
        for (pi, chain) in chains.iter().enumerate() {
            for (li, ix) in chain.iter().enumerate() {
                let row = part_row(&parts, pi, li);
                for t in ix.chunks_exact(3) {
                    wanted
                        .entry(row)
                        .or_default()
                        .push([t[0], t[1], t[2]].map(|v| key(positions[v as usize])));
                }
            }
        }
        let mut found: BTreeMap<u32, Vec<[[i64; 3]; 3]>> = BTreeMap::new();
        let clusters = decoded(&asset);
        for (c, pos, tris, part_bytes) in &clusters {
            assert_ne!(c.flags & GpuCluster::FLAG_PARTS, 0);
            let own = cluster_rows(&asset.rows, c.part_index());
            let used: BTreeSet<u8> = part_bytes.iter().copied().collect();
            assert_eq!(
                used,
                (1..=own.len() as u8).collect::<BTreeSet<u8>>(),
                "each part of the cluster's rows is used, and no other row"
            );
            for t in tris {
                let rows: BTreeSet<u32> = t
                    .iter()
                    .map(|&v| own[usize::from(part_bytes[v as usize]) - 1])
                    .collect();
                assert_eq!(rows.len(), 1, "a triangle's three vertices name one part");
                let row = *rows.iter().next().unwrap();
                found
                    .entry(row)
                    .or_default()
                    .push(t.map(|v| key(pos[v as usize])));
            }
        }
        for list in wanted.values_mut().chain(found.values_mut()) {
            // The builder may turn a triangle (same winding, another first corner).
            for t in list.iter_mut() {
                let first = (0..3).min_by_key(|&k| t[k]).unwrap();
                t.rotate_left(first);
            }
            list.sort_unstable();
        }
        assert_eq!(
            found, wanted,
            "every (part, level) triangle exactly once, under its own row"
        );
        let rows = parts.iter().map(|p| p.levels.len()).sum::<usize>();
        assert!(
            clusters.len() * 8 < rows,
            "{} clusters for {rows} part rows: bundles fill their clusters",
            clusters.len()
        );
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
                levels: c
                    .iter()
                    .enumerate()
                    .map(|(l, ix)| PartLevel {
                        indices: ix,
                        tri_material: &[],
                        error: errors(i, l),
                    })
                    .collect(),
                class: (i % 2) as u32,
                rank: rank_of(i as u32),
            })
            .collect();
        let a = attrs(positions.len());
        let input = PartChainsInput {
            positions: &positions,
            attributes: &a,
            attribute_stride: helio_vg_format::ATTR_STRIDE as usize,
            parts: &parts,
            merged: &[],
        };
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
                .map(|&v| of_row[&named_row(&dag, &rows, c, v)].0)
                .collect();
            // Its rows are its parts', in rank order.
            let own: Vec<usize> = cluster_rows(&rows, c.part)
                .iter()
                .map(|r| of_row[r].0)
                .collect();
            assert_eq!(own.iter().copied().collect::<BTreeSet<_>>(), members);
            assert!(own.windows(2).all(|w| parts[w[0]].rank < parts[w[1]].rank));
            let classes: BTreeSet<u32> = members.iter().map(|&pi| parts[pi].class).collect();
            let lengths: BTreeSet<usize> =
                members.iter().map(|&pi| parts[pi].levels.len()).collect();
            assert_eq!(classes.len(), 1, "one class a cluster");
            if c.level == 3 {
                // A pack: every member at its own coarsest level, whatever its chain's length.
                for &v in c.tris.iter().flatten() {
                    let (pi, li) = of_row[&named_row(&dag, &rows, c, v)];
                    assert_eq!(li, parts[pi].levels.len() - 1);
                    assert!(c.self_error > errors(pi, li));
                }
                continue;
            }
            assert_eq!(lengths.len(), 1, "one chain length a cluster");
            let levels: BTreeSet<usize> = cluster_rows(&rows, c.part)
                .iter()
                .map(|r| of_row[r].1)
                .collect();
            assert_eq!(levels.len(), 1, "one level a cluster");
            let li = *levels.first().unwrap();
            for &pi in &members {
                assert!(
                    c.self_error >= errors(pi, li),
                    "a member never draws coarser than alone"
                );
            }
            if c.parent_error.is_finite() {
                assert!(c.parent_error > c.self_error);
            }
        }
        // The cull asks one cluster of a group whether the parent is refined.
        for g in dag.groups.iter().filter(|g| !g.is_root) {
            for &c in &g.clusters {
                let c = &dag.clusters[c as usize];
                assert_eq!((c.parent_error, c.parent_sphere), (g.error, g.sphere));
            }
        }
        for b in bundles(
            &parts,
            &parts
                .iter()
                .map(|p| {
                    Some(Prepared {
                        levels: Vec::new(),
                        errors: vec![0.0],
                        sphere: [0.0; 4],
                        finest: p.levels[0].indices.len() / 3,
                        rank: p.rank,
                        first_row: 0,
                    })
                })
                .collect::<Vec<_>>(),
        ) {
            let t: usize = b
                .iter()
                .map(|&pi| parts[pi].levels[0].indices.len() / 3)
                .sum();
            assert!(t <= BUNDLE_TRIANGLES || b.len() == 1);
            assert!(b.len() <= BUNDLE_PARTS);
        }
    }

    /// Bundles sized by detailed finest levels would leave their coarser clusters nearly empty; they
    /// join as they coarsen, and packing puts what is left into full clusters: the same triangles,
    /// each still naming its own part's coarsest row. The
    /// cut draws the packs from far, every part's finest level from near, and never both.
    #[test]
    fn nearly_empty_coarsest_levels_are_packed_without_changing_a_triangle() {
        let mut positions = Vec::new();
        // 64 parts of 200 triangles that end in two: two parts a bundle, so 32 bundles.
        let chains: Vec<[Vec<u32>; 2]> = (0..64)
            .map(|i| {
                [
                    strip(&mut positions, 100, i as f32 * 0.3),
                    strip(&mut positions, 1, i as f32 * 0.3),
                ]
            })
            .collect();
        let parts: Vec<PartChain<'_>> = chains
            .iter()
            .enumerate()
            .map(|(i, c)| PartChain {
                levels: vec![
                    PartLevel {
                        indices: &c[0],
                        tri_material: &[],
                        error: 0.0,
                    },
                    PartLevel {
                        indices: &c[1],
                        tri_material: &[],
                        error: 0.1 + i as f32 * 1e-3,
                    },
                ],
                class: 0,
                rank: rank_of(i as u32),
            })
            .collect();
        let a = attrs(positions.len());
        let input = PartChainsInput {
            positions: &positions,
            attributes: &a,
            attribute_stride: helio_vg_format::ATTR_STRIDE as usize,
            parts: &parts,
            merged: &[],
        };
        let (dag, rows) = part_chain_dag(&input).expect("dag");
        let footprint = Footprint::new(input.attribute_stride, false, true);
        let load_of = |clusters: &[u32]| {
            clusters
                .iter()
                .map(|&c| footprint.load_of(&dag.clusters[c as usize].tris))
                .sum::<Load>()
        };
        assert!(
            dag.groups.iter().all(|g| load_of(&g.clusters).fits()),
            "every group fits a page"
        );
        let at = |level: u32| dag.clusters.iter().filter(move |c| c.level == level);
        // What a level's triangles are, by the part row each names.
        let drawn = |level: u32| {
            let mut out: Vec<(u32, [[u32; 3]; 3])> = at(level)
                .flat_map(|c| c.tris.iter().map(move |t| (c, t)))
                .map(|(c, t)| {
                    let named = t.map(|v| named_row(&dag, &rows, c, v));
                    assert!(
                        named[0] == named[1] && named[1] == named[2],
                        "a triangle names one part"
                    );
                    (
                        named[0],
                        t.map(|v| dag.vs.pos[v as usize].map(f32::to_bits)),
                    )
                })
                .collect();
            out.sort_unstable();
            out
        };
        assert_eq!(
            drawn(1),
            drawn(2),
            "the packs hold the coarsest levels' triangles, each under its own part"
        );
        assert_eq!(drawn(2).len(), 128);
        assert!(
            at(0).count() >= 64,
            "{} finest clusters: 32 bundles of two parts",
            at(0).count()
        );
        assert!(
            at(1).count() <= 8,
            "{} clusters: bundles join as they coarsen, none keeps one of its own",
            at(1).count()
        );
        assert!(at(2).count() <= 2, "{} clusters once packed", at(2).count());
        for c in at(1) {
            assert!(
                c.parent_error > c.self_error
                    && crate::math::sphere_contains(c.parent_sphere, c.sphere, 1e-4)
            );
        }
        assert!(at(2).all(|c| c.parent_error.is_infinite()));

        let asset = build_part_chains(&input, &BuildOptions::default()).expect("vgeo");
        assert_eq!(asset.root_clusters as usize, at(2).count());
        let reader = crate::VgeoReader::parse(&asset.vgeo).expect("reads");
        let triangles = |distance: f32| -> u32 {
            let selected = reader
                .select_clusters(
                    1.0,
                    &crate::Projection {
                        eye: [4.0, 4.0, distance],
                        scale: 1.0e5,
                    },
                )
                .expect("selects");
            selected.iter().map(|s| s.cluster.tri_count()).sum()
        };
        assert_eq!(
            triangles(1.0e9),
            128,
            "far: each part's coarsest level once"
        );
        assert_eq!(
            triangles(0.5),
            64 * 200,
            "near: each part's finest level once"
        );
    }

    /// Of a prototype's coarsest clusters a placement draws about the share of its parts it draws,
    /// not all of them: filled in rank order, a cluster is a short span of ranks. At every density
    /// the share kept is at most the density plus one cluster a bundle (the ends of the drawn arc),
    /// and no cluster with a drawn part is dropped.
    #[test]
    fn the_clusters_drawn_follow_the_density_the_parts_are_drawn_at() {
        let (positions, chains) = leaves(3000, 3);
        let parts: Vec<PartChain<'_>> = chains
            .iter()
            .enumerate()
            .map(|(i, c)| PartChain {
                levels: c
                    .iter()
                    .enumerate()
                    .map(|(l, ix)| PartLevel {
                        indices: ix,
                        tri_material: &[],
                        error: 0.01 * (l + 1) as f32,
                    })
                    .collect(),
                class: 0,
                rank: rank_of(i as u32),
            })
            .collect();
        let a = attrs(positions.len());
        let input = PartChainsInput {
            positions: &positions,
            attributes: &a,
            attribute_stride: helio_vg_format::ATTR_STRIDE as usize,
            parts: &parts,
            merged: &[],
        };
        let (dag, rows) = part_chain_dag(&input).expect("dag");
        let coarsest: Vec<&ClusterNode> = dag
            .clusters
            .iter()
            .filter(|c| c.parent_error.is_infinite())
            .collect();
        let bundles = dag
            .groups
            .iter()
            .filter(|g| {
                !g.is_root
                    && g.produced
                        .first()
                        .is_some_and(|&c| dag.clusters[c as usize].parent_error.is_infinite())
            })
            .count();
        assert!(
            coarsest.len() >= 3000 / 64 && coarsest.len() >= 8 * bundles,
            "{} clusters in {bundles} bundles",
            coarsest.len()
        );
        // Each cluster's span as the caller's table holds it, and its parts' ranks.
        let spans: Vec<(ComposedPart, Vec<u32>)> = coarsest
            .iter()
            .map(|c| {
                let members: Vec<ComposedPart> = cluster_rows(&rows, c.part)
                    .iter()
                    .map(|r| ComposedPart {
                        piece: r / 3,
                        radius: 0.1,
                        ..Default::default()
                    })
                    .collect();
                (
                    ComposedPart::cluster(&members),
                    members.iter().map(|m| rank_of(m.piece)).collect(),
                )
            })
            .collect();
        for density in [1.0f32, 0.5, 0.25, 1.0 / 9.0] {
            let placements = 256u32;
            let mut kept = 0usize;
            for k in 0..placements {
                let offset = placement_offset(k * 3000);
                for (row, ranks) in &spans {
                    let (from, extent) = row.rank_span();
                    let keeps =
                        span_survives_at(from.wrapping_add(offset), extent, density, Some(k));
                    let drawn = ranks
                        .iter()
                        .any(|r| span_survives_at(r.wrapping_add(offset), 0, density, Some(k)));
                    assert!(
                        keeps || !drawn,
                        "a cluster with a drawn part is dropped at density {density}"
                    );
                    kept += usize::from(keeps);
                }
            }
            let share = kept as f64 / (placements as usize * spans.len()) as f64;
            let ideal = f64::from(density);
            println!(
                "density {density:.3}: {:.1}% of {} clusters kept, in {bundles} bundles",
                share * 100.0,
                spans.len()
            );
            assert!(
                share >= ideal * 0.95
                    && share <= (ideal + 1.1 * bundles as f64 / spans.len() as f64).min(1.0),
                "{share} of the clusters at density {density}"
            );
        }
    }

    /// Two parts sharing a vertex cannot be told apart per vertex: the build refuses them.
    #[test]
    fn parts_sharing_a_vertex_are_refused() {
        let positions = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let (t0, t1) = ([0u32, 1, 2], [0u32, 2, 3]);
        let parts = [
            PartChain {
                levels: vec![PartLevel {
                    indices: &t0,
                    tri_material: &[],
                    error: 0.0,
                }],
                class: 0,
                rank: rank_of(0),
            },
            PartChain {
                levels: vec![PartLevel {
                    indices: &t1,
                    tri_material: &[],
                    error: 0.0,
                }],
                class: 0,
                rank: rank_of(1),
            },
        ];
        let a = attrs(positions.len());
        let input = PartChainsInput {
            positions: &positions,
            attributes: &a,
            attribute_stride: helio_vg_format::ATTR_STRIDE as usize,
            parts: &parts,
            merged: &[],
        };
        assert!(matches!(
            part_chain_dag(&input),
            Err(BuildError::SharedPartVertex)
        ));
    }

    /// `count` quads of side `size` over the leaves' grid, on vertices of their own appended to
    /// `positions`: a merged level's triangles.
    fn merged_quads(positions: &mut Vec<[f32; 3]>, count: usize, size: f32) -> Vec<u32> {
        let mut ix = Vec::new();
        for q in 0..count {
            let base = positions.len() as u32;
            let (x, y) = ((q % 8) as f32, (q / 8) as f32 * 1.5);
            positions.extend([
                [x, y, 0.1],
                [x + size, y, 0.1],
                [x + size, y + size, 0.1],
                [x, y + size, 0.1],
            ]);
            ix.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        ix
    }

    /// Levels above the bundles: the bundles' coarsest clusters are consumed in chunks of one
    /// group by the first merged level, that by the next, and only the last is a root. Every
    /// chunk of a merged level shares its sphere and error, a merged cluster names its own row
    /// and its vertices offset 0, and the cut of the file draws the last merged level from far,
    /// the first from between and every leaf from near.
    #[test]
    fn merged_levels_take_over_from_the_bundles_and_end_in_few_roots() {
        let (mut positions, chains) = leaves(1500, 3);
        let m0 = merged_quads(&mut positions, 40, 0.5);
        let m1 = merged_quads(&mut positions, 2, 4.0);
        let parts: Vec<PartChain<'_>> = chains
            .iter()
            .enumerate()
            .map(|(i, c)| PartChain {
                levels: c
                    .iter()
                    .enumerate()
                    .map(|(l, ix)| PartLevel {
                        indices: ix,
                        tri_material: &[],
                        error: 0.01 * l as f32,
                    })
                    .collect(),
                class: 0,
                rank: rank_of(i as u32),
            })
            .collect();
        let merged = [
            PartLevel {
                indices: &m0,
                tri_material: &[],
                error: 0.1,
            },
            PartLevel {
                indices: &m1,
                tri_material: &[],
                error: 0.5,
            },
        ];
        let a = attrs(positions.len());
        let input = PartChainsInput {
            positions: &positions,
            attributes: &a,
            attribute_stride: helio_vg_format::ATTR_STRIDE as usize,
            parts: &parts,
            merged: &merged,
        };
        let (dag, rows) = part_chain_dag(&input).expect("dag");
        let part_rows = 1500 * 3;
        assert_eq!(merged_row(&parts, 1), part_rows as u32 + 1);
        // The merged levels' rows are the last, one each and none for their clusters.
        let first_merged = rows.len() - 2;
        assert_eq!(
            rows[first_merged..],
            [
                PartRow::Part(part_rows as u32),
                PartRow::Part(part_rows as u32 + 1)
            ]
        );
        assert_eq!(
            rows[..first_merged]
                .iter()
                .filter(|r| matches!(r, PartRow::Part(_)))
                .count(),
            part_rows,
            "every part's level once"
        );
        let footprint = Footprint::new(input.attribute_stride, false, true);
        let load_of = |clusters: &[u32]| {
            clusters
                .iter()
                .map(|&c| footprint.load_of(&dag.clusters[c as usize].tris))
                .sum::<Load>()
        };
        // Levels: the leaves' 0, 1 and 2, then the merged 3 and 4.
        let at = |level: u32| {
            dag.clusters
                .iter()
                .enumerate()
                .filter(move |(_, c)| c.level == level)
        };
        assert!(
            !load_of(&at(2).map(|(i, _)| i as u32).collect::<Vec<_>>()).fits(),
            "enough bundle roots for several chunks: {}",
            at(2).count()
        );
        let sphere = at(3).next().expect("a merged cluster").1.sphere;
        for (_, c) in at(2) {
            assert_eq!((c.parent_error, c.parent_sphere), (0.1, sphere));
            assert!(crate::math::sphere_contains(sphere, c.sphere, 1e-4));
            assert!((c.part as usize) < first_merged);
            let g = &dag.groups[c.consumer as usize];
            assert!(
                !g.is_root
                    && g.error == 0.1
                    && g.sphere == sphere
                    && g.level == 2
                    && load_of(&g.clusters).fits()
            );
            assert!(
                !g.produced.is_empty(),
                "every chunk has its share of the merged level"
            );
        }
        for (i, c) in at(3) {
            assert_eq!(
                (
                    c.self_error,
                    c.parent_error,
                    c.sphere,
                    c.parent_sphere,
                    c.part as usize,
                    c.leaf
                ),
                (0.1, 0.5, sphere, sphere, first_merged, false)
            );
            assert!(dag.groups[c.producer as usize]
                .produced
                .contains(&(i as u32)));
            assert!(c
                .tris
                .iter()
                .flatten()
                .all(|&v| dag.vertex_part[v as usize] == 0));
            assert!(!dag.groups[c.consumer as usize].is_root);
        }
        for (i, c) in at(4) {
            assert_eq!(
                (c.self_error, c.part as usize, c.sphere),
                (0.5, first_merged + 1, sphere)
            );
            let g = &dag.groups[c.consumer as usize];
            assert!(c.parent_error.is_infinite() && g.is_root && g.level == 4);
            assert!(dag.groups[c.producer as usize]
                .produced
                .contains(&(i as u32)));
        }
        assert_eq!(at(3).map(|(_, c)| c.tris.len()).sum::<usize>(), 80);
        assert_eq!(at(4).map(|(_, c)| c.tris.len()).sum::<usize>(), 4);
        // Only the last merged level is a root.
        assert!(dag
            .clusters
            .iter()
            .filter(|c| c.parent_error.is_infinite())
            .all(|c| c.level == 4));
        assert!(dag
            .groups
            .iter()
            .filter(|g| g.is_root)
            .all(|g| g.level == 4));

        let asset = build_part_chains(&input, &BuildOptions::default()).expect("vgeo");
        assert_eq!(
            (asset.root_clusters, asset.root_error),
            (at(4).count() as u32, 0.5)
        );
        assert!(asset.root_clusters <= 2, "{}", asset.root_clusters);
        let reader = crate::VgeoReader::parse(&asset.vgeo).expect("reads");
        let triangles = |distance: f32| -> u32 {
            let selected = reader
                .select_clusters(
                    1.0,
                    &crate::Projection {
                        eye: [4.0, 4.0, distance],
                        scale: 1.0e5,
                    },
                )
                .expect("selects");
            selected.iter().map(|s| s.cluster.tri_count()).sum()
        };
        assert_eq!(triangles(1.0e9), 4, "far: the last merged level alone");
        assert_eq!(triangles(2.0e4), 80, "between: the first merged level");
        assert_eq!(triangles(0.5), 1500 * 4, "near: every leaf at its finest");
    }

    /// A merged level's vertices are its own: one a part uses is refused, as an index past the
    /// vertices is. Over its own vertices it becomes the asset's one root, with its own row.
    #[test]
    fn a_merged_level_may_not_use_a_parts_vertex() {
        let positions = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
        ];
        let (t0, shared, own, beyond) = ([0u32, 1, 2], [0u32, 2, 3], [4u32, 5, 6], [4u32, 5, 7]);
        let parts = [PartChain {
            levels: vec![PartLevel {
                indices: &t0,
                tri_material: &[],
                error: 0.0,
            }],
            class: 0,
            rank: rank_of(0),
        }];
        let a = attrs(positions.len());
        let stride = helio_vg_format::ATTR_STRIDE as usize;
        let shared_level = [PartLevel {
            indices: &shared,
            tri_material: &[],
            error: 1.0,
        }];
        let input = PartChainsInput {
            positions: &positions,
            attributes: &a,
            attribute_stride: stride,
            parts: &parts,
            merged: &shared_level,
        };
        assert!(matches!(
            part_chain_dag(&input),
            Err(BuildError::SharedPartVertex)
        ));
        let beyond_level = [PartLevel {
            indices: &beyond,
            tri_material: &[],
            error: 1.0,
        }];
        let input = PartChainsInput {
            positions: &positions,
            attributes: &a,
            attribute_stride: stride,
            parts: &parts,
            merged: &beyond_level,
        };
        assert!(matches!(
            part_chain_dag(&input),
            Err(BuildError::IndexOutOfRange)
        ));
        let own_level = [PartLevel {
            indices: &own,
            tri_material: &[],
            error: 1.0,
        }];
        let input = PartChainsInput {
            positions: &positions,
            attributes: &a,
            attribute_stride: stride,
            parts: &parts,
            merged: &own_level,
        };
        let (dag, rows) = part_chain_dag(&input).expect("dag");
        assert_eq!(
            rows,
            vec![
                PartRow::Cluster { parts: 1 },
                PartRow::Part(0),
                PartRow::Part(1)
            ]
        );
        assert_eq!(dag.clusters.len(), 2);
        let roots: Vec<&ClusterNode> = dag
            .clusters
            .iter()
            .filter(|c| c.parent_error.is_infinite())
            .collect();
        assert_eq!(roots.len(), 1);
        assert_eq!(
            (roots[0].part, roots[0].self_error, roots[0].level),
            (2, 1.0, 1)
        );
    }
}
