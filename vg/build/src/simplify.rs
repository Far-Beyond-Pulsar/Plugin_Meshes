//! Group simplification using meshoptimizer.
//!
//! Collapse ordering and vertex placement come from meshoptimizer; the error
//! stored for a group is not taken from it but measured by `deviation`.
//!
//! A group's triangles fall into two classes:
//! * **anchored** geometry (connected surfaces that touch other groups, or big
//!   open/non-manifold components): group-boundary and non-manifold edges stay
//!   locked (bit-exact), so neighbouring groups never crack. Everything else is
//!   simplified with attribute-aware quadrics (normal, uv0, uv1, weighted into
//!   object-space length, see [`AttrWeights`]) and every collapse places the
//!   surviving vertex at the quadric optimum, updating its position and
//!   attributes (`meshopt_simplifyWithUpdate`). Attribute seams are not
//!   locked: the simplifier moves seam vertices only along their seam and
//!   keeps all wedges of a vertex at one position. Simplification stops at the
//!   group's error limit (see `dag`), so a hard region keeps its triangles
//!   instead of being forced to the target.
//! * **small** pieces (connected components that lie entirely inside the group:
//!   leaves, needles, stems): nothing outside the group references them, so
//!   only their outline holds them, within the group's error limit. Each is
//!   simplified by itself, none is lost to it. Where that is not enough some are
//!   left out, once they are about a pixel at that error, and others stand for
//!   them (`thin`). Specks, far narrower than the error, are thinned also where
//!   the group got small enough without it.
//!
//! Material sections are always simplified independently. Output references
//! existing vertices where they did not move and [`NewVertex`]es where the
//! simplifier placed one.

use crate::deviation::{uv_scale, Surface as Shaded};
use crate::math::{add, dist, dot, edge_key, scale, sub, V3};
use crate::mesh::{Tri, VertexStore};
use crate::widen::{widen, Surface};
use helio_vg_format::{VertexAttr, COLORED_STRIDE};
use meshopt::SimplifyVertex;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::dag::ACCEPT;
use crate::nearest::{bounds, Stack, TriSet};
use crate::skin::{self, Skin};
use crate::thin::{regain, thin, thin_specks, Candidate};
use crate::widen::Piece;

/// A connected piece of the source with at most this many triangles is small:
/// the triangles of the smallest group the partitioner typically forms (a third
/// under its target), so it usually lies inside one group.
pub const SMALL_MAX_TRIS: usize =
    crate::partition::TARGET_GROUP * 3 / 4 * helio_vg_format::CLUSTER_MAX_TRIS as usize;
/// Attribute record of a [`NewVertex`].
#[derive(Clone, Copy, Debug)]
pub enum NewAttr {
    /// An existing record (index for [`VertexStore::attr`]).
    Record(u32),
    /// A record the simplifier computed.
    Bytes([u8; COLORED_STRIDE as usize]),
}

/// Position id of a [`NewVertex`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NewPid {
    /// The vertex sits exactly on an existing vertex's position.
    Existing(u32),
    /// A new position; new vertices with the same wedge number share it
    /// (wedges of one placed vertex). Numbered from 0 per group.
    Wedge(u32),
}

/// A vertex placed by this simplification.
#[derive(Clone, Copy, Debug)]
pub struct NewVertex {
    pub pos: V3,
    pub attr: NewAttr,
    pub pid: NewPid,
    /// See [`VertexStore::piece`].
    pub piece: u32,
}

pub struct SimplifyResult {
    pub tris: Vec<([u32; 3], u32)>,
    /// Vertices placed by this simplification; output corners reference them
    /// as `vs.len() + index`.
    pub new_verts: Vec<NewVertex>,
    /// Number of distinct [`NewPid::Wedge`] positions in `new_verts`.
    pub wedges: u32,
    /// Diagnostics: locked / total vertices of the input group.
    pub locked: usize,
    pub verts: usize,
    /// Diagnostics: input triangles in small pieces.
    pub small: usize,
    /// The error of leaving pieces out, 0 when none was (`thin`), and which.
    pub thinned: f32,
    pub left_out: Vec<u32>,
}

/// Edges of one DAG level whose global use count is not 2 (open, non-manifold),
/// used to tell a group-boundary edge (shared with another group) from a
/// genuinely open one.
pub struct GlobalEdges {
    special: Vec<(u64, u32)>,
}

impl GlobalEdges {
    pub fn build<'a>(vs: &VertexStore, tris: impl Iterator<Item = &'a [u32; 3]>) -> Self {
        use rayon::prelude::*;
        let mut keys: Vec<u64> = Vec::new();
        for t in tris {
            for e in 0..3 {
                keys.push(edge_key(
                    vs.pid[t[e] as usize],
                    vs.pid[t[(e + 1) % 3] as usize],
                ));
            }
        }
        keys.par_sort_unstable();
        let mut special = Vec::new();
        let mut i = 0;
        while i < keys.len() {
            let mut j = i + 1;
            while j < keys.len() && keys[j] == keys[i] {
                j += 1;
            }
            if j - i != 2 {
                special.push((keys[i], (j - i) as u32));
            }
            i = j;
        }
        Self { special }
    }

    fn count(&self, key: u64) -> u32 {
        match self.special.binary_search_by_key(&key, |e| e.0) {
            Ok(i) => self.special[i].1,
            Err(_) => 2,
        }
    }
}

// Include non-manifold multiplicities: locking vertices alone does not stop
// a simplifier from removing a duplicate face incident to a locked edge.
fn edge_counts(tris: &[[u32; 3]], pid: &dyn Fn(u32) -> u32) -> BTreeMap<u64, usize> {
    let mut edges = BTreeMap::new();
    for t in tris {
        for e in 0..3 {
            *edges
                .entry(edge_key(pid(t[e]), pid(t[(e + 1) % 3])))
                .or_insert(0) += 1;
        }
    }
    edges
}

fn boundary_signature(
    tris: &[[u32; 3]],
    pid: &dyn Fn(u32) -> u32,
    strict: bool,
) -> BTreeMap<u64, usize> {
    let mut edges = edge_counts(tris, pid);
    edges.retain(|_, n| *n == 1 || (strict && *n > 2));
    edges
}

/// Number of edges used by more than two triangles.
fn nonmanifold(tris: &[[u32; 3]], pid: &dyn Fn(u32) -> u32) -> usize {
    edge_counts(tris, pid).values().filter(|&&n| n > 2).count()
}

/// Weights that turn attribute differences into object-space length, the
/// unit of the position error, so the simplifier's combined error is the
/// same quantity `deviation` measures and the error limit bounds:
/// * normal: a tilt `t` (the chord `|n_a - n_b|`) acting over half an output
///   edge displaces the shaded surface by `t * e / 2`. Output edges of a
///   group simplified to half its triangles are `sqrt(2)` times the input's
///   mean edge `m`, so the weight is `m / sqrt(2)`.
/// * uv: object-space length per uv unit of the section
///   (`sqrt(area / uv area)`, per channel), i.e. how far the texture slides
///   along the surface.
/// * colour, where vertices are painted: as the normal, a full step being the
///   surface seen a radian off.
///
/// Tangents carry no weight: they are re-derived from the normal when a
/// record is written ([`VertexAttr::encode`]).
struct AttrWeights([f32; ATTR_FLOATS]);

/// Floats per vertex handed to the simplifier: normal xyz, uv0, uv1, colour. A mesh
/// nobody painted has the first [`SHAPED_FLOATS`].
const ATTR_FLOATS: usize = 11;
const SHAPED_FLOATS: usize = 7;
/// The most floats a vertex the simplifier takes.
const MAX_FLOATS: usize = 32;

impl AttrWeights {
    fn of(vs: &VertexStore, section: &[[u32; 3]], surf: &Shaded) -> Self {
        let mut sum = 0.0f64;
        for t in section {
            let p = t.map(|v| vs.pos[v as usize]);
            sum += f64::from(dist(p[0], p[1]) + dist(p[1], p[2]) + dist(p[2], p[0]));
        }
        let mean_edge = (sum / (3 * section.len().max(1)) as f64) as f32;
        let n = mean_edge * std::f32::consts::FRAC_1_SQRT_2;
        let [u0, u1] = uv_scale(section, surf);
        Self([n, n, n, u0, u0, u1, u1, n, n, n, n])
    }
}

fn attr_floats(a: &VertexAttr) -> [f32; ATTR_FLOATS] {
    [
        a.normal[0],
        a.normal[1],
        a.normal[2],
        a.uv0[0],
        a.uv0[1],
        a.uv1[0],
        a.uv1[1],
        a.color[0],
        a.color[1],
        a.color[2],
        a.color[3],
    ]
}

/// Per triangle: does it belong to a small piece that lies in this group alone?
/// `edges` = sorted edge keys of the group (one entry per use).
fn whole_pieces(
    vs: &VertexStore,
    tris: &[Tri],
    edges: &[u64],
    global: Option<&GlobalEdges>,
) -> Vec<bool> {
    let cross = |key: u64| -> bool {
        let Some(global) = global else { return false };
        let lo = edges.partition_point(|&e| e < key);
        let hi = edges.partition_point(|&e| e <= key);
        (hi - lo) as u32 != global.count(key)
    };
    let mut elsewhere: Vec<u32> = Vec::new();
    for t in tris.iter().filter(|t| vs.kind(t.v[0]).small) {
        for e in 0..3 {
            let key = edge_key(vs.pid[t.v[e] as usize], vs.pid[t.v[(e + 1) % 3] as usize]);
            if cross(key) {
                elsewhere.push(vs.piece[t.v[0] as usize]);
            }
        }
    }
    elsewhere.sort_unstable();
    elsewhere.dedup();
    tris.iter()
        .map(|t| {
            let piece = &vs.piece[t.v[0] as usize];
            vs.kind(t.v[0]).small && elsewhere.binary_search(piece).is_err()
        })
        .collect()
}

/// The vertices of an open border that keep every other one within `limit` of
/// the polyline through them, sorted. `edges` are the border's edges; a vertex
/// that is `fixed`, or where not exactly two of them meet, is kept.
fn outline(
    edges: &[[u32; 2]],
    at: &dyn Fn(u32) -> V3,
    fixed: &dyn Fn(u32) -> bool,
    limit: f32,
) -> Vec<u32> {
    let mut around: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for &[a, b] in edges {
        around.entry(a).or_default().push(b);
        around.entry(b).or_default().push(a);
    }
    let ends = |p: u32| fixed(p) || around[&p].len() != 2;
    let mut kept: Vec<u32> = around.keys().copied().filter(|&p| ends(p)).collect();
    let mut seen: std::collections::BTreeSet<u32> = kept.iter().copied().collect();
    // The chain from `a` through `b` to the next end, or back to `a`.
    let chain = |a: u32, b: u32| {
        let mut chain = vec![a, b];
        let (mut last, mut p) = (a, b);
        while p != a && !ends(p) {
            let n = &around[&p];
            let next = if n[0] == last { n[1] } else { n[0] };
            (last, p) = (p, next);
            chain.push(p);
        }
        chain
    };
    let keep_between = |chain: &[u32], kept: &mut Vec<u32>| {
        let mut open = vec![(0, chain.len() - 1)];
        while let Some((i, j)) = open.pop() {
            let (a, b) = (at(chain[i]), at(chain[j]));
            let far = (i + 1..j)
                .map(|k| (segment_distance(at(chain[k]), a, b), k))
                .fold((limit, i), |m, x| if x.0 > m.0 { x } else { m });
            if far.1 > i {
                kept.push(chain[far.1]);
                open.extend([(i, far.1), (far.1, j)]);
            }
        }
    };
    for a in kept.clone() {
        for &b in &around[&a] {
            if !ends(b) && !seen.contains(&b) {
                let chain = chain(a, b);
                seen.extend(&chain);
                keep_between(&chain, &mut kept);
            }
        }
    }
    // Closed loops, from the vertex with the lowest id; one that stays within
    // the limit of it keeps nothing and may vanish.
    for &a in around.keys() {
        if !seen.contains(&a) {
            let chain = chain(a, around[&a][0]);
            seen.extend(&chain);
            let before = kept.len();
            keep_between(&chain, &mut kept);
            if kept.len() > before {
                kept.push(a);
            }
        }
    }
    kept.sort_unstable();
    kept.dedup();
    kept
}

/// Distance of `p` to the segment from `a` to `b`.
fn segment_distance(p: V3, a: V3, b: V3) -> f32 {
    let ab = sub(b, a);
    let len2 = dot(ab, ab);
    let t = if len2 > 0.0 {
        (dot(sub(p, a), ab) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    dist(p, add(a, scale(ab, t)))
}

/// Simplify a group toward `target` triangles with its boundary locked.
///
/// `limit` is the largest object-space error (position, and attributes in
/// the same unit, see [`AttrWeights`]) any collapse may introduce; the
/// simplifier stops there, so the result can keep more than `target`
/// triangles (the caller decides whether that is progress).
///
/// `whole` marks a single group covering every remaining cluster: there is no
/// neighbour to crack against, so only open (single-use) edges are protected
/// and non-manifold edges may simplify like any other.
///
/// `global` gives the level's open/non-manifold edge counts (needed to tell
/// small pieces from group-boundary geometry); `None` when the group is
/// the whole level.
///
/// `free` lets go of what keeps a level from getting smaller at any error (see
/// `dag`): vertices where several attribute seams meet or a seam ends may
/// collapse, all their wedges to one place, the mesh's own open border may
/// move, and so may edges of more than two triangles (what thin tubes fold
/// into). What other groups or material sections share stays locked. The open
/// border of a leaf or frond (`PieceKind::outlined`) may move from the start.
///
/// `keep_cover` widens thin pieces so that they cover what they did (`widen`).
///
/// `attr` decodes a vertex's record when the mesh uses the format's attribute
/// layout (`None` for opaque layouts: positions are then placed optimally and
/// the record of the surviving vertex is kept).
///
/// With a `skin`, what the joints would do to a collapse counts as error too
/// (`skin::Region::attributes`); the influences of placed vertices are `skin::of_placed`'s.
pub fn simplify_group(
    vs: &VertexStore,
    tris: &[Tri],
    target: usize,
    limit: f32,
    whole: bool,
    free: bool,
    keep_cover: bool,
    global: Option<&GlobalEdges>,
    attr: Option<&(dyn Fn(u32) -> Option<VertexAttr> + Sync)>,
    skin: Option<&Skin>,
) -> SimplifyResult {
    let mut edges = Vec::with_capacity(tris.len() * 3);
    for t in tris {
        for e in 0..3 {
            edges.push(edge_key(
                vs.pid[t.v[e] as usize],
                vs.pid[t.v[(e + 1) % 3] as usize],
            ));
        }
    }
    edges.sort_unstable();
    // Edges another group also uses (or non-manifold ones) lock their
    // vertices: the neighbour must meet this group exactly. The mesh's own
    // open border is locked too, so separate meshes placed edge to edge (a
    // modular kit) keep meeting at every level of detail; not that of a leaf.
    let mut outlined: Vec<u32> = tris
        .iter()
        .filter(|t| vs.kind(t.v[0]).outlined)
        .flat_map(|t| t.v.map(|v| vs.pid[v as usize]))
        .collect();
    outlined.sort_unstable();
    outlined.dedup();
    let rim = |key: u64| free || outlined.binary_search(&(key as u32)).is_ok();
    let mut boundary = Vec::new();
    let mut i = 0;
    while i < edges.len() {
        let mut end = i + 1;
        while end < edges.len() && edges[end] == edges[i] {
            end += 1;
        }
        let n = end - i;
        let shared = global.is_some_and(|g| g.count(edges[i]) != n as u32);
        let ends = [(edges[i] >> 32) as u32, edges[i] as u32];
        if shared || (n == 1 && !rim(edges[i])) || (!free && !whole && n > 2) {
            boundary.extend(ends);
        }
        i = end;
    }
    boundary.sort_unstable();
    boundary.dedup();

    // Without level-wide edge counts nothing can be proven isolated.
    let small = if global.is_some() || whole {
        whole_pieces(vs, tris, &edges, global)
    } else {
        vec![false; tris.len()]
    };
    let n_small = small.iter().filter(|&&f| f).count();

    // (material, small) sections.
    let mut sections: BTreeMap<(u32, bool), Vec<[u32; 3]>> = BTreeMap::new();
    for (t, &f) in tris.iter().zip(&small) {
        sections.entry((t.mat, f)).or_default().push(t.v);
    }
    let base0 = vs.len() as u32;
    let mut placed = Placed {
        base0,
        verts: Vec::new(),
        wedges: 0,
    };
    let mut output = Vec::new();
    let (mut n_locked, mut n_verts) = (0usize, 0usize);
    for ((material, is_small), section) in sections {
        let want = (target * section.len() / tris.len()).max(1);
        let (reduced, locked, verts) = simplify_anchored(
            vs,
            &section,
            &edges,
            want,
            &boundary,
            whole,
            free,
            is_small,
            &rim,
            limit,
            attr,
            skin,
            &mut placed,
        );
        n_locked += locked;
        n_verts += verts;
        output.extend(reduced.into_iter().map(|t| (t, material)));
    }
    if whole && !free {
        // At a coarse limit two sections can fold onto the same surface between
        // the edges they share. Each is sound by itself, the mesh is not.
        let input: Vec<[u32; 3]> = tris.iter().map(|t| t.v).collect();
        let folded: Vec<[u32; 3]> = output.iter().map(|t: &([u32; 3], u32)| t.0).collect();
        if nonmanifold(&folded, &|v| placed.pid(vs, v))
            > nonmanifold(&input, &|v| vs.pid[v as usize])
        {
            output = tris.iter().map(|t| (t.v, t.mat)).collect();
            placed.verts.clear();
            placed.wedges = 0;
        }
    }
    if n_small > 0 {
        placed.regain(vs, tris, &small, &mut output);
    }
    let (thinned, left_out) = if n_small > 0 {
        // Only specks go where the group got small enough as it is.
        let stalled = output.len() * ACCEPT.1 > tris.len() * ACCEPT.0;
        let want = stalled.then_some(target);
        placed.thin(vs, tris, &small, &mut output, want, limit)
    } else {
        (0.0, Vec::new())
    };
    if keep_cover {
        // What stands for a piece left out has its cover already.
        let input: Vec<Tri> = tris
            .iter()
            .filter(|t| left_out.binary_search(&vs.piece[t.v[0] as usize]).is_err())
            .copied()
            .collect();
        placed.widen(vs, &input, &mut output, &boundary, limit);
    }
    SimplifyResult {
        tris: output,
        new_verts: placed.verts,
        wedges: placed.wedges,
        locked: n_locked,
        verts: n_verts,
        small: n_small,
        thinned,
        left_out,
    }
}

/// Vertices one group's simplification placed so far.
struct Placed {
    base0: u32,
    verts: Vec<NewVertex>,
    wedges: u32,
}

impl Placed {
    fn pos(&self, vs: &VertexStore, v: u32) -> V3 {
        if v >= self.base0 {
            self.verts[(v - self.base0) as usize].pos
        } else {
            vs.pos[v as usize]
        }
    }

    fn piece(&self, vs: &VertexStore, v: u32) -> u32 {
        if v >= self.base0 {
            self.verts[(v - self.base0) as usize].piece
        } else {
            vs.piece[v as usize]
        }
    }

    /// Position id for topology checks; placed positions get ids past every
    /// existing one.
    fn pid(&self, vs: &VertexStore, v: u32) -> u32 {
        if v < self.base0 {
            return vs.pid[v as usize];
        }
        match self.verts[(v - self.base0) as usize].pid {
            NewPid::Existing(p) => p,
            NewPid::Wedge(w) => vs.pid_count() + w,
        }
    }

    /// Gives the thin pieces of `output`, made of `input`, their area back;
    /// `boundary` are the position ids that stay.
    fn widen(
        &mut self,
        vs: &VertexStore,
        input: &[Tri],
        output: &mut [([u32; 3], u32)],
        boundary: &[u32],
        limit: f32,
    ) {
        let mut pos: HashMap<u32, V3> = HashMap::new();
        for &v in input.iter().flat_map(|t| &t.v) {
            pos.insert(vs.pid[v as usize], vs.pos[v as usize]);
        }
        let before: Vec<[u32; 3]> = input
            .iter()
            .map(|t| t.v.map(|v| vs.pid[v as usize]))
            .collect();
        for &v in output.iter().flat_map(|(t, _)| t) {
            pos.insert(self.pid(vs, v), self.pos(vs, v));
        }
        let after: Vec<[u32; 3]> = output
            .iter()
            .map(|(t, _)| t.map(|v| self.pid(vs, v)))
            .collect();
        let fixed = |p: u32| boundary.binary_search(&p).is_ok();
        let moved = widen(
            &Surface {
                tris: &before,
                pos: &pos,
            },
            &Surface {
                tris: &after,
                pos: &pos,
            },
            &fixed,
            limit,
        );
        let moved: HashMap<u32, V3> = moved
            .into_iter()
            .map(|(p, to)| (p, vs.inside(to)))
            .collect();
        self.move_to(vs, output, &moved);
    }

    /// Moves the vertices of `output` at the position ids in `moved`, to places of their own.
    fn move_to(
        &mut self,
        vs: &VertexStore,
        output: &mut [([u32; 3], u32)],
        moved: &HashMap<u32, V3>,
    ) {
        let mut wedges: HashMap<u32, u32> = HashMap::new();
        let mut copies: HashMap<u32, u32> = HashMap::new();
        for v in output.iter_mut().flat_map(|(t, _)| t) {
            let p = &self.pid(vs, *v);
            let Some(&to) = moved.get(p) else { continue };
            *v = *copies.entry(*v).or_insert_with(|| {
                // A place of its own, shared by the vertices that were at one.
                let wedge = *wedges.entry(*p).or_insert_with(|| {
                    self.wedges += 1;
                    self.wedges - 1
                });
                let (attr, piece) = match self.verts.get((*v).wrapping_sub(self.base0) as usize) {
                    Some(v) => (v.attr, v.piece),
                    None => (NewAttr::Record(vs.attr[*v as usize]), vs.piece[*v as usize]),
                };
                self.verts.push(NewVertex {
                    pos: to,
                    attr,
                    pid: NewPid::Wedge(wedge),
                    piece,
                });
                self.base0 + self.verts.len() as u32 - 1
            });
        }
    }

    /// The pieces of `output` that lie in this group alone (`small` says which
    /// triangles of `input` do): their triangles there, and what they look like.
    fn pieces(
        &self,
        vs: &VertexStore,
        input: &[Tri],
        small: &[bool],
        output: &[([u32; 3], u32)],
    ) -> (BTreeMap<u32, Vec<usize>>, Vec<Candidate>) {
        let mut whole: Vec<u32> = input
            .iter()
            .zip(small)
            .filter(|x| *x.1)
            .map(|(t, _)| vs.piece[t.v[0] as usize])
            .collect();
        whole.sort_unstable();
        whole.dedup();
        // Triangles of `output` by piece.
        let mut by_piece: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (i, (t, _)) in output.iter().enumerate() {
            by_piece.entry(self.piece(vs, t[0])).or_default().push(i);
        }
        by_piece.retain(|p, _| whole.binary_search(p).is_ok());
        let pieces: Vec<Candidate> = by_piece
            .values()
            .map(|ids| {
                let tris: Vec<[V3; 3]> = ids
                    .iter()
                    .map(|&i| output[i].0.map(|v| self.pos(vs, v)))
                    .collect();
                let pids: Vec<[u32; 3]> = ids
                    .iter()
                    .map(|&i| output[i].0.map(|v| self.pid(vs, v)))
                    .collect();
                let pos: HashMap<u32, V3> = pids
                    .iter()
                    .flatten()
                    .copied()
                    .zip(tris.iter().flatten().copied())
                    .collect();
                Candidate {
                    shape: Piece::of(pids, &pos, &|_| false),
                    pos,
                    tris,
                    mat: output[ids[0]].1,
                }
            })
            .collect();
        (by_piece, pieces)
    }

    /// Gives the small pieces of `output` the cover back that simplifying took.
    fn regain(
        &mut self,
        vs: &VertexStore,
        input: &[Tri],
        small: &[bool],
        output: &mut [([u32; 3], u32)],
    ) {
        let mut before: HashMap<u32, Vec<[V3; 3]>> = HashMap::new();
        for (t, _) in input.iter().zip(small).filter(|x| *x.1) {
            before
                .entry(vs.piece[t.v[0] as usize])
                .or_default()
                .push(t.v.map(|v| vs.pos[v as usize]));
        }
        let (by_piece, pieces) = self.pieces(vs, input, small, output);
        let mut moved: HashMap<u32, V3> = HashMap::new();
        for ((piece, ids), shape) in by_piece.iter().zip(&pieces) {
            let before = &before[piece];
            if before.len() == ids.len() {
                continue;
            }
            let grown = regain(shape, before, vs.bounds).unwrap_or_default();
            moved.extend(grown.into_iter().map(|(p, to)| (p, vs.inside(to))));
        }
        self.move_to(vs, output, &moved);
    }

    /// Leaves out small pieces of `output`, made of `input`, until about `want`
    /// triangles are left or `limit` lets no more go (`thin`); without `want`, only
    /// pieces too small to be seen (`thin_specks`). `small` says which input
    /// triangles are of pieces that lie in this group alone. The error that makes,
    /// and the pieces left out, sorted.
    fn thin(
        &mut self,
        vs: &VertexStore,
        input: &[Tri],
        small: &[bool],
        output: &mut Vec<([u32; 3], u32)>,
        want: Option<usize>,
        limit: f32,
    ) -> (f32, Vec<u32>) {
        let (mut by_piece, mut pieces) = self.pieces(vs, input, small, output);
        if want.is_none() {
            let mut is_speck = pieces.iter().map(|p| p.is_speck(limit));
            by_piece.retain(|_, _| is_speck.next() == Some(true));
            pieces.retain(|p| p.is_speck(limit));
        }
        let others = output.len() - pieces.iter().map(|p| p.tris.len()).sum::<usize>();
        let before: Vec<[V3; 3]> = input
            .iter()
            .zip(small)
            .filter(|x| *x.1 && by_piece.contains_key(&vs.piece[x.0.v[0] as usize]))
            .map(|(t, _)| t.v.map(|v| vs.pos[v as usize]))
            .collect();
        let thinned = match want {
            Some(want) => {
                let want = want.saturating_sub(others).max(1);
                thin(&pieces, &before, want, limit, vs.bounds)
            }
            None => thin_specks(&pieces, &before, vs.bounds),
        };
        let Some(thinned) = thinned else {
            return (0.0, Vec::new());
        };
        let mut moved: HashMap<u32, V3> = HashMap::new();
        let mut left_out = Vec::new();
        let mut gone = vec![false; output.len()];
        for ((&piece, ids), stays) in by_piece.iter().zip(&thinned.pieces) {
            match stays {
                None => {
                    left_out.push(piece);
                    for &i in ids {
                        gone[i] = true;
                    }
                }
                Some(Some(grown)) => moved.extend(grown.iter().map(|&(p, to)| (p, vs.inside(to)))),
                Some(None) => {}
            }
        }
        self.move_to(vs, output, &moved);
        let mut gone = gone.into_iter();
        output.retain(|_| !gone.next().unwrap_or(false));
        (thinned.error, left_out)
    }
}

/// Attempts made to hold the tips a section would lose.
const HOLDS: usize = 8;

/// Of the vertices `of` one piece, at `from`, that are farther than `limit` from what is
/// left of it, `tris`, the farthest of each place; another piece may well lie nearer, as
/// a leaf does to its stalk. The simplifier sees no error in pulling the end of a thin tube back
/// along it: its surface says nothing about where it ends.
fn lost_tips(from: &[V3], of: &[usize], tris: Vec<[V3; 3]>, limit: f32) -> Vec<usize> {
    let set = TriSet::new(tris);
    let (mut stack, mut hint) = (Stack::default(), u32::MAX);
    let mut lost: Vec<(f32, usize)> = Vec::new();
    for &i in of {
        let near = set.nearest(from[i], hint, &mut stack);
        hint = near.tri;
        if near.dist > limit {
            lost.push((near.dist, i));
        }
    }
    lost.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut tips: Vec<usize> = Vec::new();
    for (d, i) in lost {
        if tips.iter().all(|&t| dist(from[t], from[i]) > d) {
            tips.push(i);
        }
    }
    tips
}

/// One anchored section: attribute-aware simplification with optimal vertex
/// placement, verified crack-free. `boundary` are the position ids that must
/// not move (shared with other groups, the open border, or non-manifold).
/// Edges the section shares with the group's other material
/// sections are locked too. Returns (triangles, locked vertices, vertices).
#[expect(clippy::too_many_arguments)]
fn simplify_anchored(
    vs: &VertexStore,
    section: &[[u32; 3]],
    group_edges: &[u64],
    want: usize,
    boundary: &[u32],
    whole: bool,
    free: bool,
    small: bool,
    rim: &dyn Fn(u64) -> bool,
    limit: f32,
    attr: Option<&(dyn Fn(u32) -> Option<VertexAttr> + Sync)>,
    skin: Option<&Skin>,
    placed: &mut Placed,
) -> (Vec<[u32; 3]>, usize, usize) {
    let mut ids: Vec<u32> = section.iter().flatten().copied().collect();
    ids.sort_unstable();
    ids.dedup();
    let local = |g: &u32| ids.binary_search(g).unwrap() as u32;
    let positions: Vec<V3> = ids.iter().map(|&g| vs.pos[g as usize]).collect();
    let records: Option<Vec<VertexAttr>> =
        attr.and_then(|attr| ids.iter().map(|&g| attr(g)).collect());
    let used = if vs.painted() {
        ATTR_FLOATS
    } else {
        SHAPED_FLOATS
    };
    let (mut floats, mut weights): (Vec<f32>, Vec<f32>) = match (&records, attr) {
        (Some(r), Some(attr)) => (
            r.iter()
                .flat_map(|r| attr_floats(r).into_iter().take(used))
                .collect(),
            AttrWeights::of(
                vs,
                section,
                &Shaded {
                    pos: &vs.pos,
                    attr,
                    seam: &vs.seam,
                },
            )
            .0[..used]
                .to_vec(),
        ),
        _ => (Vec::new(), Vec::new()),
    };
    let shaded = weights.len();
    if let Some(skin) = skin {
        let joints = skin::Region::of(skin, ids.iter().map(|&g| vs.skin[g as usize]));
        let vertices: Vec<(V3, _)> = positions
            .iter()
            .zip(&ids)
            .map(|(&p, &g)| (p, vs.skin[g as usize]))
            .collect();
        let (bends, width) = joints.attributes(&vertices, (MAX_FLOATS - shaded) / 3);
        if width > 0 {
            let both = floats
                .chunks(shaded.max(1))
                .map(Some)
                .chain(std::iter::repeat(None));
            floats = bends
                .chunks(width)
                .zip(both)
                .flat_map(|(b, a)| a.unwrap_or_default().iter().chain(b).copied())
                .collect();
            // A length, which the simplifier compares with positions scaled to the unit box.
            let (lo, hi) = bounds(&positions);
            let extent = (0..3)
                .map(|k| hi[k] - lo[k])
                .fold(f32::MIN_POSITIVE, f32::max);
            weights.resize(shaded + width, 1.0 / extent);
        }
    }
    let stride = weights.len() * 4;
    // Locked position ids: the group's boundary plus edges shared with other
    // material sections of the group (simplified independently, they must
    // still meet).
    let orig_pid = |v: u32| vs.pid[v as usize];
    let mut fixed: Vec<u32> = boundary.to_vec();
    // The section's open border, where it is not locked: its edges.
    let mut rim_edges: Vec<[u32; 2]> = Vec::new();
    for (&key, &n) in &edge_counts(section, &orig_pid) {
        if n == 1 && rim(key) {
            rim_edges.push([(key >> 32) as u32, key as u32]);
        }
        let all =
            group_edges.partition_point(|&e| e <= key) - group_edges.partition_point(|&e| e < key);
        if all > n {
            fixed.push((key >> 32) as u32);
            fixed.push(key as u32);
        }
    }
    fixed.sort_unstable();
    fixed.dedup();
    let is_fixed = |p: u32| fixed.binary_search(&p).is_ok();
    // What the outline needs to stay within the limit does not move: the
    // simplifier sees no error in pulling the tip of a thin leaf back along it.
    let corners = if rim_edges.is_empty() {
        Vec::new()
    } else {
        let at: HashMap<u32, V3> = ids
            .iter()
            .zip(&positions)
            .map(|(&g, &p)| (vs.pid[g as usize], p))
            .collect();
        outline(&rim_edges, &|p| at[&p], &is_fixed, limit)
    };
    // With a border that may move, what is locked is checked more loosely.
    let loose = free || !rim_edges.is_empty();
    let mut rim: Vec<u32> = rim_edges.iter().flatten().copied().collect();
    rim.sort_unstable();
    let mut locks: Vec<SimplifyVertex> = ids
        .iter()
        .map(|&g| {
            let p = vs.pid[g as usize];
            if is_fixed(p) || corners.binary_search(&p).is_ok() {
                SimplifyVertex::Lock
            } else {
                SimplifyVertex::None
            }
        })
        .collect();
    let n_locked = locks
        .iter()
        .filter(|l| l.contains(SimplifyVertex::Lock))
        .count();
    let indices: Vec<u32> = section.iter().flatten().map(local).collect();
    // The locked edges must survive exactly: open (or non-manifold) edges
    // between two locked vertices.
    let protected = |tris: &[[u32; 3]], pid: &dyn Fn(u32) -> u32| {
        let mut e = boundary_signature(tris, pid, !whole && !free);
        e.retain(|&k, _| is_fixed((k >> 32) as u32) && is_fixed(k as u32));
        e
    };
    let expected = protected(section, &orig_pid);
    let nm_in = if whole {
        nonmanifold(section, &orig_pid)
    } else {
        0
    };
    // Existing positions of the section, so a placed vertex landing exactly
    // on one shares its position id.
    let existing: HashMap<[u32; 3], u32> = positions
        .iter()
        .zip(&ids)
        .map(|(p, &g)| (p.map(f32::to_bits), vs.pid[g as usize]))
        .collect();
    let (mark_verts, mark_wedges) = (placed.verts.len(), placed.wedges);
    let mut options = meshopt::SimplifyOptions::ErrorAbsolute;
    if free {
        options |= meshopt::SimplifyOptions::Permissive;
        if !small {
            options |= meshopt::SimplifyOptions::Prune;
        }
    }
    // Locking less at a time takes more attempts.
    let attempts = if loose { 48 } else { 16 } + HOLDS;
    let mut held = 0;
    let mut tried: BTreeSet<u32> = BTreeSet::new();
    for _ in 0..attempts {
        let mut idx = indices.clone();
        let mut pos = positions.clone();
        let mut att = floats.clone();
        let n = meshopt::simplify_with_update(
            &mut idx,
            &mut pos,
            &mut att,
            &weights,
            stride,
            Some(&locks),
            want * 3,
            limit,
            options,
            None,
        );
        idx.truncate(n);
        for p in &mut pos {
            *p = vs.inside(*p);
        }
        // Vertices whose position or attributes changed become new vertices;
        // the rest keep their ids (and locked ones are bit-exact by contract).
        let mut remap: HashMap<u32, u32> = HashMap::new();
        let mut wedge_of: HashMap<[u32; 3], u32> = HashMap::new();
        let mut out: Vec<[u32; 3]> = Vec::with_capacity(n / 3);
        for t in idx.as_chunks::<3>().0 {
            let mut tri = [0u32; 3];
            for (k, &l) in t.iter().enumerate() {
                let li = l as usize;
                tri[k] = *remap.entry(l).or_insert_with(|| {
                    let g = ids[li];
                    let a = &att[li * weights.len()..(li + 1) * weights.len()];
                    let a0 = &floats[li * weights.len()..(li + 1) * weights.len()];
                    let moved = pos[li].map(f32::to_bits) != positions[li].map(f32::to_bits);
                    let reshaded = a
                        .iter()
                        .zip(a0)
                        .take(shaded)
                        .any(|(x, y)| x.to_bits() != y.to_bits());
                    if locks[li].contains(SimplifyVertex::Lock) || (!moved && !reshaded) {
                        return g;
                    }
                    let key = pos[li].map(f32::to_bits);
                    let pid = match existing.get(&key) {
                        Some(&p) => NewPid::Existing(p),
                        None => {
                            let next = placed.wedges;
                            let w = *wedge_of.entry(key).or_insert(next);
                            if w == next {
                                placed.wedges += 1;
                            }
                            NewPid::Wedge(w)
                        }
                    };
                    let rec = match &records {
                        Some(r) if reshaded => {
                            let base = r[li];
                            NewAttr::Bytes(
                                VertexAttr {
                                    normal: [a[0], a[1], a[2]],
                                    uv0: [a[3], a[4]],
                                    uv1: [a[5], a[6]],
                                    color: if used == ATTR_FLOATS {
                                        [a[7], a[8], a[9], a[10]]
                                    } else {
                                        base.color
                                    },
                                    ..base
                                }
                                .encode_colored(),
                            )
                        }
                        _ => NewAttr::Record(vs.attr[g as usize]),
                    };
                    placed.verts.push(NewVertex {
                        pos: pos[li],
                        attr: rec,
                        pid,
                        piece: vs.piece[g as usize],
                    });
                    placed.base0 + placed.verts.len() as u32 - 1
                });
            }
            out.push(tri);
        }
        let pid = |v: u32| placed.pid(vs, v);
        // Two wedges of a pole can come to lie at one place: such a triangle covers nothing,
        // and its edge from that place to itself is one no later level could keep.
        out.retain(|t| {
            let [a, b, c] = t.map(pid);
            a != b && b != c && c != a
        });
        let actual = protected(&out, &pid);
        // Any other open edge is a hole.
        let open_edges = edge_counts(&out, &pid);
        // Source vertex of every output vertex (placed ones: the slot they
        // came from).
        let source: HashMap<u32, u32> = remap.iter().map(|(&l, &o)| (o, ids[l as usize])).collect();
        let border_ok = |v: u32| {
            (v < placed.base0 && is_fixed(vs.pid[v as usize]))
                || rim.binary_search(&vs.pid[source[&v] as usize]).is_ok()
        };
        let mut hole_pids: Vec<u32> = Vec::new();
        for t in &out {
            for e in 0..3 {
                let (a, b) = (t[e], t[(e + 1) % 3]);
                if open_edges[&edge_key(pid(a), pid(b))] == 1 && !(border_ok(a) && border_ok(b)) {
                    hole_pids.extend([a, b].map(|v| vs.pid[source[&v] as usize]));
                }
            }
        }
        let holes = !hole_pids.is_empty();
        let kept = if loose {
            // The neighbour still meets every locked edge. A piece folded onto
            // one uses it more often, and the open border may have come to run
            // between two locked vertices on it; neither is a crack.
            let on_rim = |p: u32| rim.binary_search(&p).is_ok();
            expected.keys().all(|k| actual.contains_key(k))
                && actual.keys().all(|&k| {
                    expected.contains_key(&k) || (on_rim((k >> 32) as u32) && on_rim(k as u32))
                })
        } else {
            expected == actual
        };
        if kept && !holes && !out.is_empty() && (!whole || free || nonmanifold(&out, &pid) <= nm_in)
        {
            let mut pieces: BTreeMap<u32, (Vec<usize>, Vec<[V3; 3]>)> = BTreeMap::new();
            for (i, &g) in ids.iter().enumerate() {
                pieces.entry(vs.piece[g as usize]).or_default().0.push(i);
            }
            for t in &out {
                let tris = &mut pieces.entry(placed.piece(vs, t[0])).or_default().1;
                tris.push(t.map(|v| placed.pos(vs, v)));
            }
            // The pieces that lost a tip or are gone, and the tips.
            let (mut short, mut tips) = (Vec::new(), Vec::new());
            for (piece, (of, tris)) in pieces {
                let gone = tris.is_empty();
                let leaf = vs.pieces[piece as usize].outlined;
                let lost = if gone || !leaf {
                    Vec::new()
                } else {
                    lost_tips(&positions, &of, tris, limit)
                };
                if gone || !lost.is_empty() {
                    short.push(piece);
                }
                tips.extend(lost.iter().map(|&i| vs.pid[ids[i] as usize]));
            }
            tips.sort_unstable();
            if held < HOLDS && !tips.is_empty() {
                held += 1;
                // A tip that is held and still lost is the end of a tube thinner than
                // the limit, whose sides fell together: it needs its triangles.
                let mut hold: Vec<u32> = tips.clone();
                for t in section.iter().map(|t| t.map(orig_pid)) {
                    if t.iter()
                        .any(|p| tried.contains(p) && tips.binary_search(p).is_ok())
                    {
                        hold.extend(t);
                    }
                }
                hold.sort_unstable();
                tried.extend(tips);
                let mut changed = false;
                for (lock, &g) in locks.iter_mut().zip(&ids) {
                    if !lock.contains(SimplifyVertex::Lock)
                        && hold.binary_search(&vs.pid[g as usize]).is_ok()
                    {
                        *lock = SimplifyVertex::Lock;
                        changed = true;
                    }
                }
                if changed {
                    placed.verts.truncate(mark_verts);
                    placed.wedges = mark_wedges;
                    continue;
                }
            }
            if small {
                // They stay as they were; which pieces go is for `thin` to say.
                out.retain(|t| short.binary_search(&placed.piece(vs, t[0])).is_err());
                out.extend(
                    section
                        .iter()
                        .filter(|t| short.binary_search(&vs.piece[t[0] as usize]).is_ok()),
                );
            }
            return (out, n_locked, ids.len());
        }
        // Pruning also takes pieces that end at a locked border.
        if !kept && options.contains(meshopt::SimplifyOptions::Prune) {
            options.remove(meshopt::SimplifyOptions::Prune);
            placed.verts.truncate(mark_verts);
            placed.wedges = mark_wedges;
            continue;
        }
        let mut frozen = false;
        if loose {
            // Most of a coarse group is near its border, so only what took an
            // edge away is frozen: the corners of the triangles on it.
            let mut affected = hole_pids.clone();
            let changed_edge = |key: u64| expected.contains_key(&key) != actual.contains_key(&key);
            for t in section {
                let p = t.map(orig_pid);
                if (0..3).any(|e| changed_edge(edge_key(p[e], p[(e + 1) % 3]))) {
                    affected.extend(p);
                }
            }
            for t in &out {
                let p = t.map(&pid);
                if (0..3).any(|e| changed_edge(edge_key(p[e], p[(e + 1) % 3]))) {
                    affected.extend(t.map(|v| vs.pid[source[&v] as usize]));
                }
            }
            affected.sort_unstable();
            for (lock, &g) in locks.iter_mut().zip(&ids) {
                if !lock.contains(SimplifyVertex::Lock)
                    && affected.binary_search(&vs.pid[g as usize]).is_ok()
                {
                    *lock = SimplifyVertex::Lock;
                    frozen = true;
                }
            }
        }
        placed.verts.truncate(mark_verts);
        placed.wedges = mark_wedges;
        if frozen {
            continue;
        }
        // Freeze the one-ring around changed topology (around a hole, the
        // one-ring of every triangle the hole touches), then retry the original
        // section. Preserve as much safe reduction as possible.
        let mut affected = BTreeSet::new();
        for edge in expected.keys().chain(actual.keys()) {
            if expected.get(edge) != actual.get(edge) {
                affected.insert((edge >> 32) as u32);
                affected.insert(*edge as u32);
            }
        }
        affected.extend(hole_pids);
        let mut changed = false;
        for t in section {
            if t.iter().any(|&w| affected.contains(&vs.pid[w as usize])) {
                for v in t {
                    let l = &mut locks[local(v) as usize];
                    changed |= !l.contains(SimplifyVertex::Lock);
                    *l = SimplifyVertex::Lock;
                }
            }
        }
        if !changed {
            break;
        }
    }
    // Malformed/non-manifold input must retain its geometry instead of
    // opening a crack between independently selected groups.
    (section.to_vec(), n_locked, ids.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{mark_pieces, weld, MeshInput};

    /// `LEAVES` flat leaves of 8 x 8 quads, 10 wide, each with a closed stalk end,
    /// a tetrahedron of edge `speck`, beside it.
    fn leaves_and_specks(speck: f32) -> (VertexStore, Vec<Tri>) {
        let (mut p, mut idx): (Vec<[f32; 3]>, Vec<u32>) = (Vec::new(), Vec::new());
        for leaf in 0..LEAVES {
            let at = [(leaf % 8) as f32 * 20.0, (leaf / 8) as f32 * 20.0, 0.0];
            let base = p.len() as u32;
            for i in 0..=8u32 {
                for j in 0..=8u32 {
                    p.push(add(at, [i as f32 * 1.25, j as f32 * 1.25, 0.0]));
                }
            }
            for i in 0..8u32 {
                for j in 0..8u32 {
                    let a = base + i * 9 + j;
                    idx.extend([a, a + 9, a + 10, a, a + 10, a + 1]);
                }
            }
            let base = p.len() as u32;
            for c in [
                [1.0, 1.0, 1.0],
                [1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
            ] {
                p.push(add(
                    add(at, [13.0, 5.0, 0.0]),
                    scale(c, speck / 8f32.sqrt()),
                ));
            }
            for t in [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]] {
                idx.extend(t.map(|v| base + v));
            }
        }
        let attributes: Vec<u8> = p.iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
        let (mut vs, tris) = weld(
            &MeshInput {
                positions: &p,
                attributes: &attributes,
                attribute_stride: 12,
                indices: &idx,
                tri_material: &[],
            },
            None,
        );
        mark_pieces(&mut vs, &tris, SMALL_MAX_TRIS);
        (vs, tris)
    }

    const LEAVES: usize = 64;

    fn halve(vs: &VertexStore, tris: &[Tri]) -> SimplifyResult {
        let half = tris.len() / 2;
        simplify_group(vs, tris, half, 1.0, true, false, false, None, None, None)
    }

    #[test]
    fn specks_go_from_a_group_that_simplified_well_enough() {
        let (vs, tris) = leaves_and_specks(0.1);
        let result = halve(&vs, &tris);
        assert!(result.tris.len() * ACCEPT.1 <= tris.len() * ACCEPT.0);
        // About one of four stays, and no leaf goes. The share is of triangles,
        // rounded up: one more stays when the simplifier took an odd number of
        // specks down to two triangles.
        let stay = LEAVES - result.left_out.len();
        assert!((LEAVES / 4..=LEAVES / 4 + 1).contains(&stay), "{stay}");
        assert!(result
            .left_out
            .iter()
            .all(|&p| vs.pieces[p as usize].size < 1.0));
        // Its error is that of the grown ones, within the limit.
        assert!(
            result.thinned > 0.0 && result.thinned <= 1.0,
            "{}",
            result.thinned
        );
    }

    #[test]
    fn what_shows_at_the_error_stays() {
        // 0.54 of its edge wide: more than a quarter of the limit.
        let (vs, tris) = leaves_and_specks(0.8);
        assert!(halve(&vs, &tris).left_out.is_empty());
    }
}
