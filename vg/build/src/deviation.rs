//! Measured object-space deviation of a simplified group from the original
//! surface.
//!
//! Every cluster of the current level stands for a set of *original*
//! (level-0) triangles; each original triangle belongs to exactly one of
//! them. When a group is simplified, its result `S` is compared with the
//! original triangles `O` its input clusters stand for, in both directions,
//! as a two-sided Hausdorff distance:
//!
//! * `O -> S`: how far any point of the original surface is from `S` (detail
//!   that was removed);
//! * `S -> O`: how far any point of `S` is from the original surface
//!   (triangles bridging gaps or cutting corners).
//!
//! Each is a rigorous upper bound, not a sample maximum. The distance to one
//! triangle is a convex function of the query point, so over a triangle `T`
//! its maximum lies at a corner of `T`: for any candidate triangle `s` of the
//! other surface, `max_{x in T} d(x, S) <= max_{x in T} d(x, s) = max over the
//! corners of T of d(corner, s)`. The candidates are the nearest triangles to
//! `T`'s corners and centroid; the smallest such corner maximum bounds `T`.
//! Where the bound is loose (`T` straddles several candidates) and could
//! decide the group's error, `T` is split at its edge midpoints and the halves
//! bounded again (branch and bound). The bound is exact on smooth regions,
//! where one candidate covers the whole triangle, and never underestimates.
//!
//! Because `O` is the original surface (not the previous level), the measured
//! value already contains everything earlier levels changed: the parent error
//! is `max(children, measured)`, kept only for monotonicity, never a sum and
//! never a safety factor.
//!
//! Original triangles then follow their nearest simplified triangle into the
//! produced cluster, so the next level measures against the original surface
//! again.
//!
//! Position is not the only thing a swap can change. When the vertex records
//! use the format's layout (`VertexAttr`), the original surface's shading
//! attributes (normal, uv0, uv1) at the corners and centroid of every original
//! triangle are compared with the attributes `S` interpolates at the nearest
//! point, and the difference is converted to the unit of the position error,
//! an object-space length (`Measured::shading`):
//!
//! * normal: the chord `|n_orig - n_interp|` is the tilt in radians; a tilt
//!   `t` acting over half an output edge `e/2` displaces the shaded surface by
//!   `t * e / 2`;
//! * uv: the uv difference mapped through the original triangle's own
//!   uv-to-surface Jacobian, i.e. how far the texture slides along the surface
//!   there. Local, so a degenerate mapping (the poles of a sphere's uv grid,
//!   where u spans every value around one point) slides by its true, tiny
//!   amount instead of the mesh's average length per uv unit.
//!
//! Shading is a sampled appearance measure (attributes have no distance
//! bound). Corners on attribute seams (vertices shared by several attribute
//! records) are not compared: their nearest triangle may lie on the other
//! side of the seam, where the attributes legitimately differ.

use helio_vg_format::VertexAttr;

use rayon::prelude::*;

use crate::math::*;
use crate::nearest::{bounds, Near, Stack, TriSet};
use std::f32::consts::{PI, TAU};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

/// A triangle's distance bound is refined only while it exceeds the group's
/// sampled maximum by more than this fraction. The result is a rigorous bound
/// whatever the value; it trades build time against how tight the bound is.
const REFINE_SLACK: f32 = 1.0 / 16.0;
/// Bounds are not tightened below this fraction of the simplified surface's
/// mean edge. A group whose error is that small is swapped in once its
/// triangles are `1 / REFINE_FLOOR` pixels across at the error threshold, so
/// a tighter bound could only coarsen surfaces already drawn with triangles
/// that large (a flat wall filling a 2000 pixel screen keeps a few thousand
/// triangles instead of two), while proving it costs subdivision everywhere
/// on exactly flat surfaces, where the true distance is zero.
const REFINE_FLOOR: f32 = 1.0 / 4096.0;
/// Triangles refined together (in parallel) against one proven bound.
const REFINE_BATCH: usize = 256;
/// `1 / sqrt(3)`: a triangle's points lie within this fraction of its longest
/// edge of one of its corners.
const FRAC_1_SQRT_3: f32 = 0.577_350_3;
/// Midpoint subdivisions of one triangle at most when tightening its bound
/// (4^depth pieces).
const REFINE_DEPTH: u32 = 8;
/// More triangles than this are searched through their hierarchy.
const MANY: usize = 48;
/// More triangles than this are looked through again for each piece.
const FEW: usize = 8;

/// Closest point of triangle `abc` to `p` (Ericson, RTCD 5.1.5): squared
/// distance and the barycentric weights of `a`, `b` and `c` at that point.
pub fn closest_on_tri(p: V3, a: V3, b: V3, c: V3) -> (f32, [f32; 3]) {
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let q = |q: V3, w: [f32; 3]| {
        let d = sub(p, q);
        (dot(d, d), w)
    };
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return q(a, [1.0, 0.0, 0.0]);
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return q(b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let t = d1 / (d1 - d3);
        return q(add(a, scale(ab, t)), [1.0 - t, t, 0.0]);
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return q(c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let t = d2 / (d2 - d6);
        return q(add(a, scale(ac, t)), [1.0 - t, 0.0, t]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return q(add(b, scale(sub(c, b), w)), [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc);
    let (v, w) = (vb * denom, vc * denom);
    q(add(add(a, scale(ab, v)), scale(ac, w)), [1.0 - v - w, v, w])
}

/// Squared distance from `p` to triangle `abc`.
pub fn point_tri_dist2(p: V3, a: V3, b: V3, c: V3) -> f32 {
    closest_on_tri(p, a, b, c).0
}

/// Shading attributes of a point of the original surface.
#[derive(Clone, Copy, Debug)]
pub struct Shading {
    /// Unit normal.
    pub normal: V3,
    pub uv: [[f32; 2]; 2],
}

impl Shading {
    pub fn of(a: &VertexAttr) -> Option<Self> {
        let len = length(a.normal);
        (len > 1e-3 && a.uv0.iter().chain(&a.uv1).all(|x| x.is_finite())).then(|| Self {
            normal: scale(a.normal, 1.0 / len),
            uv: [a.uv0, a.uv1],
        })
    }

    /// Weighted blend of three corners (weights sum to 1).
    pub fn blend(c: [&Shading; 3], w: [f32; 3]) -> Option<Self> {
        let mut n = [0.0; 3];
        let mut uv = [[0.0; 2]; 2];
        for k in 0..3 {
            n = add(n, scale(c[k].normal, w[k]));
            for (ch, out) in uv.iter_mut().enumerate() {
                for (i, o) in out.iter_mut().enumerate() {
                    *o += c[k].uv[ch][i] * w[k];
                }
            }
        }
        let len = length(n);
        (len > 1e-3).then(|| Self {
            normal: scale(n, 1.0 / len),
            uv,
        })
    }
}

/// Object-space length per uv unit of the triangles `ids`, per uv channel:
/// `sqrt(surface area / uv area)`, 0 when the channel has no area.
pub(crate) fn uv_scale(ids: &[[u32; 3]], surf: &Surface) -> [f32; 2] {
    let mut area = 0.0f64;
    let mut uv_area = [0.0f64; 2];
    for t in ids {
        let attrs = t.map(|v| (surf.attr)(v));
        let (Some(a0), Some(a1), Some(a2)) = (attrs[0], attrs[1], attrs[2]) else {
            continue;
        };
        let p = t.map(|v| surf.pos[v as usize]);
        area += 0.5 * f64::from(length(cross(sub(p[1], p[0]), sub(p[2], p[0]))));
        for (ch, ua) in uv_area.iter_mut().enumerate() {
            let uv = |a: &VertexAttr| if ch == 0 { a.uv0 } else { a.uv1 };
            let (u0, u1, u2) = (uv(&a0), uv(&a1), uv(&a2));
            let e1 = [u1[0] - u0[0], u1[1] - u0[1]];
            let e2 = [u2[0] - u0[0], u2[1] - u0[1]];
            *ua += 0.5 * f64::from((e1[0] * e2[1] - e1[1] * e2[0]).abs());
        }
    }
    uv_area.map(|u| {
        if u > 1e-12 && area > 0.0 {
            (area / u).sqrt() as f32
        } else {
            0.0
        }
    })
}

/// What `measure` needs to know about the vertices of one build.
pub struct Surface<'a> {
    pub pos: &'a [V3],
    /// Attributes of a unified vertex, `None` when the vertex records do not
    /// use the format layout (position-only measurement).
    pub attr: &'a (dyn Fn(u32) -> Option<VertexAttr> + Sync),
    /// Vertex is one of several records at its position (attribute seam).
    pub seam: &'a [bool],
}

pub struct Measured {
    /// Two-sided Hausdorff distance bound between the simplified surface and
    /// the original surface (see the module docs).
    pub position: f32,
    /// Max normal / uv deviation, as an object-space length (see the module
    /// docs); 0 without attributes.
    pub shading: f32,
    /// Original triangles (indices into the original list) each output piece
    /// owns (nearest simplified triangle).
    pub piece_refs: Vec<Vec<u32>>,
    /// Further originals each piece claims (see [`Region::claimed`]).
    pub piece_claimed: Vec<Vec<u32>>,
}

/// Triangles handled together; they share a [`Scratch`].
const BATCH: usize = 256;

/// The fan around a vertex, when its triangles allow one.
type FanAt = (V3, Option<Fan>);

/// A surface distances are bounded to.
struct Target {
    set: TriSet,
    /// Fans already worked out, by a hash of their vertex. A slot keeps the
    /// first fan it gets; which one that is changes no result.
    fans: Vec<OnceLock<Box<FanAt>>>,
}

impl std::ops::Deref for Target {
    type Target = TriSet;
    fn deref(&self) -> &TriSet {
        &self.set
    }
}

impl Target {
    /// Most fans kept (about 1 KiB each).
    const FANS: usize = 1 << 15;

    fn new(tris: Vec<[V3; 3]>) -> Self {
        let slots = (tris.len() * 2).next_power_of_two().min(Self::FANS);
        let set = TriSet::new(tris);
        Self { set, fans: std::iter::repeat_with(OnceLock::new).take(slots).collect() }
    }

    /// The fan around the corner `v`.
    fn fan<'a>(&'a self, v: V3, scratch: &'a mut Scratch) -> Option<&'a Fan> {
        let bits = v.map(f32::to_bits);
        let mut make = || {
            self.set.fan(v, &mut scratch.stack, &mut scratch.ids);
            let tris: Vec<[V3; 3]> = scratch.ids.iter().map(|&i| self.set.tris[i as usize]).collect();
            (v, Fan::new(v, &tris))
        };
        let slot = &self.fans[hash(bits) as usize & (self.fans.len() - 1)];
        let kept = slot.get_or_init(|| Box::new(make()));
        if kept.0.map(f32::to_bits) == bits {
            return kept.1.as_ref();
        }
        let fan = make();
        scratch.fan = Some(fan);
        scratch.fan.as_ref()?.1.as_ref()
    }
}

/// A hash of a position's bits.
fn hash(bits: [u32; 3]) -> u32 {
    let h = bits.iter().fold(0u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    (h >> 32) as u32
}

/// What the bounds of one batch of triangles against one surface reuse. It
/// holds only what is a function of that surface, never a result that depends
/// on what came before.
#[derive(Default)]
struct Scratch {
    stack: Stack,
    /// Nearest triangles of points asked before (most triangles share their
    /// corners with their neighbours), by a hash of the point.
    known: Vec<Option<(V3, Near)>>,
    around: Vec<u32>,
    ids: Vec<u32>,
    /// A fan its [`Target`] had no room for.
    fan: Option<FanAt>,
    arc: Vec<(f32, f32)>,
}

impl Scratch {
    /// [`TriSet::nearest`] of a point several triangles ask about.
    fn nearest(&mut self, set: &Target, p: V3, hint: u32) -> Near {
        const KNOWN: usize = 512;
        if self.known.is_empty() {
            self.known.resize(KNOWN, None);
        }
        let bits = p.map(f32::to_bits);
        let slot = hash(bits) as usize % KNOWN;
        if let Some((q, near)) = self.known[slot] {
            if q.map(f32::to_bits) == bits {
                return near;
            }
        }
        let near = set.nearest(p, hint, &mut self.stack);
        self.known[slot] = Some((p, near));
        near
    }
}

/// A triangle's sampled distance and proven distance bound to a surface, with
/// the nearest triangles of its corners and its centroid (last).
#[derive(Clone, Copy)]
struct Bound {
    lower: f32,
    upper: f32,
    near: [Near; 4],
}

pub(crate) fn centroid(t: &[V3; 3]) -> V3 {
    scale(add(add(t[0], t[1]), t[2]), 1.0 / 3.0)
}

/// Sampled and rigorous distance bound of triangle `t` to the surface of
/// `set`; `near` are the nearest triangles of its corners and centroid.
///
/// The bound is the smallest of: for one candidate `s`, the largest corner
/// distance to `s` (convexity, see the module docs); for two candidates, the
/// same over the two parts of `t` on either side of a plane separating them
/// ([`split_bound`]); and the corners' distances plus `t`'s covering radius.
/// Any plane gives a valid bound; the one between the
/// candidates' regions makes it tight where `t` straddles their shared edge.
fn tri_bound(set: &Target, t: [V3; 3], near: [Near; 4], enough: f32, scratch: &mut Scratch) -> Bound {
    let lower = near.iter().fold(0.0f32, |m, x| m.max(x.dist));
    // Distance is 1-Lipschitz and every point of a triangle lies within
    // longest edge / sqrt(3) of a corner, so the corners' distances bound it
    // too. On a triangle small against the error this already suffices; it
    // also closes small pieces around the other surface's vertices, where
    // several candidates meet.
    let longest = dist(t[0], t[1]).max(dist(t[1], t[2])).max(dist(t[2], t[0]));
    let corners = near[..3].iter().fold(0.0f32, |m, x| m.max(x.dist));
    let lipschitz = (corners + longest * FRAC_1_SQRT_3).max(lower);
    if lipschitz <= enough {
        return Bound { lower, upper: lipschitz, near };
    }
    let mut cand = near.map(|x| x.tri);
    cand.sort_unstable();
    let mut n = 1;
    for i in 1..4 {
        if cand[i] != cand[n - 1] {
            cand[n] = cand[i];
            n += 1;
        }
    }
    let cand = &cand[..n];
    // Squared distance of every corner to every candidate.
    let mut far = [[0.0f32; 3]; 4];
    for (far, &a) in far.iter_mut().zip(cand) {
        let s = &set.tris[a as usize];
        *far = t.map(|p| point_tri_dist2(p, s[0], s[1], s[2]));
    }
    let mut upper = f32::INFINITY;
    for i in 0..n {
        upper = upper.min(far[i].iter().copied().fold(0.0f32, f32::max));
        for j in i + 1..n {
            // Every corner is measured against one of the two.
            let least = (0..3).map(|k| far[i][k].min(far[j][k])).fold(0.0f32, f32::max);
            if least < upper {
                let [a, b] = [cand[i], cand[j]].map(|x| &set.tris[x as usize]);
                upper = upper.min(split_bound(t, (a, far[i]), (b, far[j]), upper));
            }
        }
    }
    // Fans around the candidates' vertices near `t`, while still loose.
    let loose = |u: f32| u.sqrt() > (lower * (1.0 + REFINE_SLACK)).max(enough);
    if loose(upper) {
        let mut tried = [[0u32; 3]; 12];
        let mut n = 0;
        for &a in cand {
            for v in set.tris[a as usize] {
                let key = v.map(f32::to_bits);
                if tried[..n].contains(&key) || t.iter().all(|&p| dist(p, v) > longest) {
                    continue;
                }
                tried[n] = key;
                n += 1;
                let mut arc = std::mem::take(&mut scratch.arc);
                if let Some(fan) = set.fan(v, scratch) {
                    if let Some(b) = fan.bound(&t, upper, &mut arc) {
                        upper = upper.min(b);
                    }
                }
                scratch.arc = arc;
                if !loose(upper) {
                    break;
                }
            }
        }
    }
    Bound { lower, upper: upper.sqrt().min(lipschitz).max(lower), near }
}

/// Squared distance bound of `t` against `s1` on one side of a plane
/// separating `s1` and `s2`, and against `s2` on the other. Each part of `t` is
/// convex, so its maximum distance to its triangle is at the part's corners:
/// `t`'s own corners on that side and the points where `t`'s edges cross the
/// plane (which belong to both parts). Anything from `enough` up when the bound
/// is not below it. `far1` and `far2` are the squared distances of `t`'s corners
/// to `s1` and `s2`.
fn split_bound(
    t: [V3; 3],
    (s1, far1): (&[V3; 3], [f32; 3]),
    (s2, far2): (&[V3; 3], [f32; 3]),
    enough: f32,
) -> f32 {
    let (n, d) = separating_plane(s1, s2);
    let side = t.map(|p| dot(n, p) - d);
    let d1 = |p: V3| point_tri_dist2(p, s1[0], s1[1], s1[2]);
    let d2 = |p: V3| point_tri_dist2(p, s2[0], s2[1], s2[2]);
    let mut worst = 0.0f32;
    for k in 0..3 {
        if worst >= enough {
            break;
        }
        worst = worst.max(if side[k] >= 0.0 { far1[k] } else { far2[k] });
        let j = (k + 1) % 3;
        if (side[k] < 0.0) != (side[j] < 0.0) {
            let s = side[k] / (side[k] - side[j]);
            let x = add(t[k], scale(sub(t[j], t[k]), s));
            worst = worst.max(d1(x)).max(d2(x));
        }
    }
    worst
}

/// A plane (unit normal `n`, offset `d`; `s1` on the positive side) between
/// two triangles: through their shared edge, perpendicular to their mean
/// surface, when they share one; else the bisector of their centroids.
fn separating_plane(s1: &[V3; 3], s2: &[V3; 3]) -> (V3, f32) {
    let c1 = scale(add(add(s1[0], s1[1]), s1[2]), 1.0 / 3.0);
    let c2 = scale(add(add(s2[0], s2[1]), s2[2]), 1.0 / 3.0);
    let mut shared = s1.iter().copied().filter(|p| s2.contains(p));
    if let (Some(e0), Some(e1), None) = (shared.next(), shared.next(), shared.next()) {
        let n1 = cross(sub(s1[1], s1[0]), sub(s1[2], s1[0]));
        let n2 = cross(sub(s2[1], s2[0]), sub(s2[2], s2[0]));
        let m = add(normalize(n1), normalize(n2));
        let n = normalize(cross(sub(e1, e0), if length(m) > 1e-6 { m } else { n1 }));
        if length(n) > 0.5 {
            let n = if dot(n, sub(c1, e0)) < 0.0 {
                scale(n, -1.0)
            } else {
                n
            };
            return (n, dot(n, e0));
        }
    }
    let n = normalize(sub(c1, c2));
    (n, dot(n, scale(add(c1, c2), 0.5)))
}

/// Squared distance bound of `t` against the fan of triangles `fan` around
/// the vertex `v` they share. Seen along the fan's mean normal `n`, every
/// fan triangle covers an angular wedge around `v`; when the wedges cover the
/// full circle, every point of `t` lies in the wedge (a prism along `n`) of
/// some fan triangle, and its distance to the surface is at most its distance
/// to that triangle. Each wedge cuts a convex part out of `t`, whose maximum
/// distance to its triangle is at the part's corners (convexity). Exact on a
/// flat fan, where one candidate (or two, [`split_bound`]) leaves the points
/// beside it in-plane distances that only deep subdivision would remove.
/// `None` when the wedges leave a gap (an open fan, or a folded one).
struct Fan {
    v: V3,
    /// Mean normal, and the two directions across it angles are measured in.
    n: V3,
    u: V3,
    w: V3,
    /// Box of its triangles.
    lo: V3,
    hi: V3,
    wedges: Vec<Wedge>,
}

/// The directions around a fan's vertex one of its triangles covers.
struct Wedge {
    start: f32,
    span: f32,
    tri: [V3; 3],
    /// Inward normals of the two planes along the fan's normal that bound it.
    sides: [V3; 2],
}

impl Fan {
    fn new(v: V3, fan: &[[V3; 3]]) -> Option<Self> {
    let mut n = [0.0f32; 3];
    for s in fan {
        n = add(n, cross(sub(s[1], s[0]), sub(s[2], s[0])));
    }
    let n = normalize(n);
    if length(n) < 0.5 {
        return None;
    }
    let u = {
        let a = if n[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        normalize(sub(a, scale(n, dot(a, n))))
    };
    let w = cross(n, u);
    let (lo, hi) = bounds(fan.as_flattened());
    let mut out = Self { v, n, u, w, lo, hi, wedges: Vec::with_capacity(fan.len()) };
    for s in fan {
        let mut others = s.iter().copied().filter(|p| *p != v);
        let (Some(a), Some(b), None) = (others.next(), others.next(), others.next()) else {
            return None;
        };
        let (ta, tb) = (out.angle(a), out.angle(b));
        let mut span = (tb - ta).rem_euclid(TAU);
        let start = if span <= PI {
            ta
        } else {
            span = TAU - span;
            tb
        };
        if span > 0.0 {
            let start = start.rem_euclid(TAU);
            let dir = |a: f32| add(scale(u, a.cos()), scale(w, a.sin()));
            // Counter-clockwise of the start edge, clockwise of the end edge.
            let sides = [cross(n, dir(start)), scale(cross(n, dir(start + span)), -1.0)];
            out.wedges.push(Wedge { start, span, tri: *s, sides });
        }
    }
    Some(out)
    }

    fn angle(&self, p: V3) -> f32 {
        let d = sub(p, self.v);
        dot(d, self.w).atan2(dot(d, self.u))
    }

    /// The squared distance bound of `t`, or anything from `enough` up when it
    /// is not below that, which `None` stands for too; `None` when the fan does
    /// not cover `t`.
    fn bound(&self, t: &[V3; 3], enough: f32, order: &mut Vec<(f32, f32)>) -> Option<f32> {
    // A corner is measured against one triangle of the fan. A little room, for
    // a corner that rounding leaves between two wedges.
    let out = enough * (1.0 + 1e-3) + 1e-30;
    for p in t {
        let d2 = (0..3).map(|k| (self.lo[k] - p[k]).max(p[k] - self.hi[k]).max(0.0).powi(2));
        if d2.sum::<f32>() > out {
            return None;
        }
    }
    for &p in t {
        let far = |w: &Wedge| point_tri_dist2(p, w.tri[0], w.tri[1], w.tri[2]) > out;
        if self.wedges.iter().all(far) {
            return None;
        }
    }
    let (v, n) = (self.v, self.n);
    // The wedges must cover every direction from `v` that `t` reaches: the
    // arc of `t`'s corners when `v` lies outside `t` (seen along `n`), else
    // the full circle. An open fan (the mesh border) can still cover a
    // triangle that lies inside the mesh.
    let mut rel = [0.0f32; 3];
    let mut count = 0;
    for &p in t {
        if length(sub(sub(p, v), scale(n, dot(sub(p, v), n)))) > 0.0 {
            rel[count] = self.angle(p);
            count += 1;
        }
    }
    let (arc_start, arc_span) = {
        let a = &mut rel[..count];
        a.sort_unstable_by(f32::total_cmp);
        // Largest gap between consecutive corner directions: the arc is its
        // complement, when that is less than half a turn.
        let mut best = (0.0f32, 0.0f32);
        for k in 0..a.len() {
            let next = if k + 1 < a.len() {
                a[k + 1]
            } else {
                a[0] + TAU
            };
            if next - a[k] > best.0 {
                best = (next - a[k], next);
            }
        }
        if a.is_empty() || TAU - best.0 >= PI {
            (0.0, TAU)
        } else {
            (best.1.rem_euclid(TAU), TAU - best.0)
        }
    };
    order.clear();
    for &Wedge { start, span, .. } in &self.wedges {
        let s = (start - arc_start).rem_euclid(TAU);
        order.push((s, span));
        if s + span > TAU {
            order.push((s - TAU, span));
        }
    }
    order.sort_by(|x, y| x.0.total_cmp(&y.0));
    let tol = 1e-4;
    let mut reach = 0.0f32;
    for &(start, span) in order.iter() {
        if reach >= arc_span - tol {
            break;
        }
        if start > reach + tol {
            return None;
        }
        reach = reach.max(start + span);
    }
    if reach < arc_span - tol {
        return None;
    }
    let mut worst = 0.0f32;
    for wedge in &self.wedges {
        if worst >= enough {
            break;
        }
        let (part, corners) = clip(t, v, wedge.sides[0]);
        let (part, corners) = clip(&part[..corners], v, wedge.sides[1]);
        let s = &wedge.tri;
        for &p in &part[..corners] {
            worst = worst.max(point_tri_dist2(p, s[0], s[1], s[2]));
        }
    }
    Some(worst)
    }
}

/// The part of the convex polygon `poly` (at most a triangle cut once) where
/// `dot(p - o, m) >= 0`, and its number of corners.
fn clip(poly: &[V3], o: V3, m: V3) -> ([V3; 8], usize) {
    let mut out = [[0.0f32; 3]; 8];
    let mut n = 0;
    let mut push = |p: V3| {
        out[n] = p;
        n += 1;
    };
    for (k, &p) in poly.iter().enumerate() {
        let q = poly[if k + 1 == poly.len() { 0 } else { k + 1 }];
        let (dp, dq) = (dot(sub(p, o), m), dot(sub(q, o), m));
        if dp >= 0.0 {
            push(p);
        }
        if (dp >= 0.0) != (dq >= 0.0) {
            push(add(p, scale(sub(q, p), dp / (dp - dq))));
        }
    }
    (out, n)
}

/// Tighten the bound of `t` by midpoint subdivision until it is below `goal`
/// or the depth runs out; always an upper bound. The goal rises to what `t`
/// is already known to reach (its sampled distance, then each finished
/// piece's bound): the maximum over `t` is at least that, so proving any
/// piece tighter is wasted, and a triangle that genuinely exceeds the goal
/// does not subdivide all the way down.
///
/// `b` is the bound of `t` for this goal. No point of `t` is farther from the
/// surface than it says, so only the triangles that close to `t` can be nearest
/// to one: the pieces look among those.
fn refine(set: &Target, t: [V3; 3], b: Bound, depth: u32, goal: f32, scratch: &mut Scratch) -> f32 {
    let mut around = std::mem::take(&mut scratch.around);
    set.around(&t, b.upper, &mut scratch.stack, &mut around);
    let r = refine_among(set, t, b, depth, goal, &around, scratch);
    scratch.around = around;
    r
}

fn refine_among(
    set: &Target,
    t: [V3; 3],
    b: Bound,
    depth: u32,
    goal: f32,
    around: &[u32],
    scratch: &mut Scratch,
) -> f32 {
    let mut goal = goal.max(b.lower * (1.0 + REFINE_SLACK));
    if b.upper <= goal || depth == 0 {
        return b.upper;
    }
    // Fewer triangles are near a piece.
    let mut fewer = Vec::new();
    let around = if around.len() > FEW {
        set.keep_around(&t, b.upper, around, &mut fewer);
        &fewer[..]
    } else {
        around
    };
    let nearest = |p: V3, hint: u32, stack: &mut Stack| {
        if around.is_empty() || around.len() > MANY {
            return set.nearest(p, hint, stack);
        }
        around.iter().fold(Near::NONE, |best, &i| set.nearer(p, &set.tris[i as usize], i, best))
    };
    let m = |a: usize, b: usize| scale(add(t[a], t[b]), 0.5);
    let mid = [m(0, 1), m(1, 2), m(2, 0)];
    let [ab, bc, ca] = mid;
    let [na, nb, nc, _] = b.near;
    let [nab, nbc, nca] = [0, 1, 2].map(|k| nearest(mid[k], b.near[k].tri, &mut scratch.stack));
    let mut worst = 0.0f32;
    for (c, n) in [
        ([t[0], ab, ca], [na, nab, nca]),
        ([ab, t[1], bc], [nab, nb, nbc]),
        ([ca, bc, t[2]], [nca, nbc, nc]),
        ([ab, bc, ca], [nab, nbc, nca]),
    ] {
        let near = [n[0], n[1], n[2], nearest(centroid(&c), n[0].tri, &mut scratch.stack)];
        let b = tri_bound(set, c, near, goal, scratch);
        let r = refine_among(set, c, b, depth - 1, goal, around, scratch);
        worst = worst.max(r);
        goal = goal.max(r);
    }
    worst
}

/// The sampled distance and the cheap (Lipschitz) bound of every triangle of
/// `tris` to the surface of `set`, with the nearest triangles of its corners
/// and centroid.
fn sample(tris: &[[V3; 3]], set: &Target) -> Vec<Bound> {
    tris.par_chunks(BATCH)
        .flat_map_iter(|tris| {
            let mut scratch = Scratch::default();
            let mut hint = u32::MAX;
            tris.iter()
                .map(|t| {
                    let mut near = [Near::NONE; 4];
                    for k in 0..3 {
                        near[k] = scratch.nearest(set, t[k], hint);
                        hint = near[k].tri;
                    }
                    near[3] = set.nearest(centroid(t), hint, &mut scratch.stack);
                    hint = near[3].tri;
                    tri_bound(set, *t, near, f32::INFINITY, &mut scratch)
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Two-sided distance bound: from the triangles `a` to the surface of
/// `b_set` and from the triangles `b` to the surface of `a_set`, given what
/// [`sample`] found. `lower` is the largest sampled distance and `edge` the
/// mean edge of `b`. A bound up to `enough` is not tightened.
fn prove(
    (a, b_set, fwd): (&[[V3; 3]], &Target, &[Bound]),
    (b, a_set, back): (&[[V3; 3]], &Target, &[Bound]),
    lower: f32,
    edge: f32,
    enough: f32,
) -> f32 {
    // A bound tighter than a small fraction of the simplified triangles' own
    // size is never worth proving (see `REFINE_FLOOR`).
    let goal0 = (lower * (1.0 + REFINE_SLACK)).max(REFINE_FLOOR * edge).max(enough);
    // ... then the exact candidate bounds only where the cheap one does not
    // already stay under it.
    let exact = |tris: &[[V3; 3]], bounds: &[Bound], set: &Target| -> Vec<f32> {
        bounds
            .par_chunks(BATCH)
            .zip(tris.par_chunks(BATCH))
            .flat_map_iter(|(bounds, tris)| {
                let mut scratch = Scratch::default();
                let bound = |(x, &t): (&Bound, &[V3; 3])| {
                    if x.upper > goal0 {
                        tri_bound(set, t, x.near, goal0, &mut scratch).upper
                    } else {
                        x.upper
                    }
                };
                bounds.iter().zip(tris).map(bound).collect::<Vec<_>>()
            })
            .collect()
    };
    let (upper, upper_back) = rayon::join(|| exact(a, fwd, b_set), || exact(b, back, a_set));
    // Branch and bound: refine the loosest triangles first. Whatever they
    // prove becomes the bound every later triangle only has to stay under, so
    // most never need refining. Triangles are refined in fixed batches, each
    // in parallel against the bound proven before it, so the result does not
    // depend on thread scheduling.
    // Only those above the first goal can be refined; the largest of the others
    // is what they all stay under.
    let mut open: Vec<(f32, bool, u32)> = Vec::new();
    let mut rest = 0.0f32;
    for (bounds, is_back) in [(&upper, false), (&upper_back, true)] {
        for (i, &x) in bounds.iter().enumerate() {
            if x > goal0 {
                open.push((x, is_back, i as u32));
            } else {
                rest = rest.max(x);
            }
        }
    }
    open.par_sort_unstable_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
    let mut bound = goal0;
    // Every triangle's bound counts: refined ones by what refinement proved,
    // the rest by their own (smaller) initial bound.
    let mut proven = lower;
    let mut done = 0;
    for batch in open.chunks(REFINE_BATCH) {
        let goal = bound;
        let mut todo: Vec<(bool, u32)> =
            batch.iter().take_while(|x| x.0 > goal).map(|x| (x.1, x.2)).collect();
        if todo.is_empty() {
            break;
        }
        done += todo.len();
        // Neighbours together: they look at the same surface.
        todo.sort_unstable();
        let r = todo
            .par_chunks(8)
            .map(|todo| {
                let mut scratch = [Scratch::default(), Scratch::default()];
                todo.iter()
                    .map(|&(is_back, i)| {
                        let (t, set, x) = if is_back {
                            (b[i as usize], a_set, back[i as usize])
                        } else {
                            (a[i as usize], b_set, fwd[i as usize])
                        };
                        // The bound at this goal, which may have risen since.
                        let scratch = &mut scratch[usize::from(is_back)];
                        let x = tri_bound(set, t, x.near, goal, scratch);
                        refine(set, t, x, REFINE_DEPTH, goal, scratch)
                    })
                    .fold(0.0f32, f32::max)
            })
            .reduce(|| 0.0f32, f32::max);
        proven = proven.max(r);
        bound = bound.max(r);
    }
    proven.max(open.get(done).map_or(rest, |x| x.0))
}

/// The original surface a group stands for, as indices into the build's
/// original triangle list.
pub struct Region<'a> {
    /// Originals the group owns: every original triangle is owned by exactly
    /// one cluster of a level. These are measured against the result.
    pub owned: &'a [u32],
    /// Further originals near the group's surface (claimed by its input
    /// clusters' triangles, see `measure`, or owned by the clusters it
    /// borders): targets for the result's distance to the original surface,
    /// never measured themselves.
    pub claimed: &'a [u32],
}

/// The surface's object-space length per uv unit at one original triangle,
/// per uv channel: the uv-to-surface Jacobian `J` with `J * duv` the
/// displacement a uv difference `duv` means there. `None` for a channel whose
/// uvs are degenerate on the triangle (no texture is mapped across it).
fn uv_jacobian(p: [V3; 3], s: [&Shading; 3], ch: usize) -> Option<[V3; 2]> {
    let (e1, e2) = (sub(p[1], p[0]), sub(p[2], p[0]));
    let d1 = [
        s[1].uv[ch][0] - s[0].uv[ch][0],
        s[1].uv[ch][1] - s[0].uv[ch][1],
    ];
    let d2 = [
        s[2].uv[ch][0] - s[0].uv[ch][0],
        s[2].uv[ch][1] - s[0].uv[ch][1],
    ];
    let det = d1[0] * d2[1] - d1[1] * d2[0];
    let scale_uv = (d1[0].abs() + d1[1].abs() + d2[0].abs() + d2[1].abs()).max(1e-30);
    if det.abs() <= 1e-6 * scale_uv * scale_uv {
        return None;
    }
    // [e1 e2] = J [d1 d2]  =>  J = [e1 e2] [d1 d2]^-1.
    let inv = [[d2[1] / det, -d2[0] / det], [-d1[1] / det, d1[0] / det]];
    Some([
        add(scale(e1, inv[0][0]), scale(e2, inv[1][0])),
        add(scale(e1, inv[0][1]), scale(e2, inv[1][1])),
    ])
}

/// Percentile of the per-sample shading errors that becomes the group's shading error.
const SHADING_PERCENTILE_PERCENT: usize = 99;
/// Shading error is at most this many times the position error (plus a quarter mean edge).
const SHADING_GAIN: f32 = 4.0;

/// Most original triangles whose shading is compared. A coarse group stands for
/// millions, each with every triangle of the result within its error to look
/// at; evenly picked, this many place the percentile as well.
const SHADED: usize = 1 << 14;

/// Corners whose matches a batch remembers.
const MATCHES: usize = 257;

/// The simplified surface's attributes around one point.
#[derive(Default)]
struct Matches {
    vertex: Option<u32>,
    /// The triangles near enough, those before `next` already in `found`.
    tris: Vec<u32>,
    next: usize,
    found: Vec<Shading>,
}

/// Measure the simplified `pieces` (triangles per produced cluster) against
/// the original surface `region` the group's input stands for, and hand that
/// surface on to the pieces. `neighbours` are the triangles of the level's other
/// clusters that touch the group's border.
///
/// An owned original triangle can straddle the group border; its part beyond
/// the border is rendered by the neighbour, which shares the border exactly
/// and accounts for its own changes, so originals are measured against the
/// result together with the neighbours' surface.
///
/// `piece` is the small separate piece a vertex belongs to, if any, and how large
/// it is: what such an original stands for is what is left of the same piece, not a
/// leaf nearer by, and a wrong texture on it changes no more than another leaf would.
///
/// `crosses` says that triangles of the result can reach across uv charts.
///
/// `enough` is an error the group has anyway: when neither term exceeds it,
/// both are only reported not to; and a shading term that does not exceed the
/// position term, only that.
pub fn measure(
    original: &[[u32; 3]],
    region: Region,
    pieces: &[&[[u32; 3]]],
    neighbours: &[[V3; 3]],
    surf: &Surface,
    piece: &(dyn Fn(u32) -> Option<(u32, f32)> + Sync),
    crosses: bool,
    enough: f32,
) -> Measured {
    let pos = surf.pos;
    let mut s_ids = Vec::new();
    let mut owner = Vec::new();
    for (pi, p) in pieces.iter().enumerate() {
        for t in p.iter() {
            s_ids.push(*t);
            owner.push(pi as u32);
        }
    }
    let mut piece_refs: Vec<Vec<u32>> = vec![Vec::new(); pieces.len()];
    let mut piece_claimed: Vec<Vec<u32>> = vec![Vec::new(); pieces.len()];
    if s_ids.is_empty() || region.owned.is_empty() {
        return Measured {
            position: 0.0,
            shading: 0.0,
            piece_refs,
            piece_claimed,
        };
    }
    let tri_of = |i: u32| original[i as usize].map(|v| pos[v as usize]);
    let s_tris: Vec<[V3; 3]> = s_ids.iter().map(|t| t.map(|v| pos[v as usize])).collect();
    let o_tris: Vec<[V3; 3]> = region.owned.iter().map(|&i| tri_of(i)).collect();
    let targets: Vec<u32> = region.owned.iter().chain(region.claimed).copied().collect();
    let (mut s_set, mut sn_set, mut t_set) = (None, None, None);
    rayon::scope(|s| {
        s.spawn(|_| t_set = Some(Target::new(targets.iter().map(|&i| tri_of(i)).collect())));
        s_set = Some(Target::new(s_tris.clone()));
        sn_set = Some(Target::new(s_tris.iter().chain(neighbours).copied().collect()));
    });
    let (Some(s_set), Some(sn_set), Some(t_set)) = (s_set, sn_set, t_set) else {
        unreachable!("the scope waits for all three");
    };
    let (o_near, s_near) = rayon::join(|| sample(&o_tris, &sn_set), || sample(&s_tris, &t_set));
    let lower = o_near.iter().chain(&s_near).fold(0.0f32, |m, x| m.max(x.lower));
    // Every owned original goes to the piece of the simplified triangle
    // nearest its centroid. Every simplified triangle also claims the
    // originals nearest its corners and centroid: a small simplified triangle
    // that is nearest to no original centroid must still have the surface it
    // replaced near it, or the next level would measure it against an
    // original surface that does not reach it.
    let s_count = s_tris.len() as u32;
    let mut stack = Stack::default();
    let mut of_piece: std::collections::HashMap<u32, Vec<u32>> = Default::default();
    for (s, t) in s_ids.iter().enumerate() {
        if let Some((p, _)) = piece(t[0]) {
            of_piece.entry(p).or_default().push(s as u32);
        }
    }
    for ((&i, b), t) in region.owned.iter().zip(&o_near).zip(&o_tris) {
        let n = b.near[3].tri;
        let s = if n < s_count {
            n
        } else {
            s_set.nearest(centroid(t), u32::MAX, &mut stack).tri
        };
        let own = piece(original[i as usize][0]);
        let s = match own.and_then(|(p, _)| of_piece.get(&p)) {
            Some(own_tris) if piece(s_ids[s as usize][0]) != own => {
                let c = centroid(t);
                let off = |s: u32| {
                    let [a, b, d] = s_tris[s as usize];
                    point_tri_dist2(c, a, b, d)
                };
                *own_tris.iter().min_by(|&&a, &&b| off(a).total_cmp(&off(b)).then(a.cmp(&b))).unwrap_or(&s)
            }
            _ => s,
        };
        piece_refs[owner[s as usize] as usize].push(i);
    }
    for (s, b) in s_near.iter().enumerate() {
        for o in b.near {
            piece_claimed[owner[s] as usize].push(targets[o.tri as usize]);
        }
    }
    for (owned, claimed) in piece_refs.iter_mut().zip(&mut piece_claimed) {
        owned.sort_unstable();
        claimed.sort_unstable();
        claimed.dedup();
        claimed.retain(|i| owned.binary_search(i).is_err());
    }

    // Shading at the corners and centroid of every original triangle.
    let mean_edge = {
        let sum: f64 = s_tris
            .iter()
            .map(|t| f64::from(dist(t[0], t[1]) + dist(t[1], t[2]) + dist(t[2], t[0])))
            .sum();
        (sum / (3 * s_tris.len()) as f64) as f32
    };
    let prove = |enough: f32| {
        prove((&o_tris, &sn_set, &o_near), (&s_tris, &t_set, &s_near), lower, mean_edge, enough)
    };
    let shade = |a: Option<VertexAttr>| a.as_ref().and_then(Shading::of);
    let step = region.owned.len().div_ceil(SHADED).max(1);
    let shaded: Vec<u32> = region.owned.iter().copied().step_by(step).collect();
    let samples = ShadingSamples {
        original,
        owned: &shaded,
        surf,
        // `None` when one of the corners has no attributes.
        result: s_ids
            .par_iter()
            .map(|t| {
                let [a, b, c] = t.map(|v| shade((surf.attr)(v)));
                Some([a?, b?, c?])
            })
            .collect(),
        result_tris: &s_tris,
        set: &s_set,
        mean_edge,
        piece,
    };
    let done = |position: f32, shading: f32| Measured { position, shading, piece_refs, piece_claimed };
    // Appearance can refine the geometric bound but cannot disable the level of
    // detail: at most SHADING_GAIN times the measured position error plus a
    // quarter of a mean edge. Where uvs jump within a triangle, what is wrong is
    // as large as the triangle.
    let cap = |position: f32| {
        let bound = SHADING_GAIN * position + 0.25 * mean_edge;
        if crosses { bound.max(mean_edge) } else { bound }
    };
    // When neither term can exceed `enough`, their values do not matter: the
    // position is then only proven to stay under it. Samples compared within
    // the sampled distance alone find no better matches than within the proven
    // one, so what they show to be small enough is.
    if lower <= enough
        && (cap(enough) <= enough || samples.stay_under(enough, lower))
    {
        let position = prove(enough);
        if position <= enough {
            return done(position, 0.0);
        }
    }
    let position = prove(0.0);
    let cap = cap(position);
    // The error is the largest of these terms: what stays under another of them
    // is not worked out.
    let enough = enough.max(position);
    if cap <= enough {
        return done(position, 0.0);
    }
    // A robust statistic, bounded by the geometry: the 99th percentile of the samples (a few
    // uv-seam or flipped-normal outliers must not set the group error), and never more than `cap`.
    let mut errors = samples.errors(enough, position, None);
    let robust = match errors.len() {
        0 => 0.0,
        n => *errors.select_nth_unstable_by(n * SHADING_PERCENTILE_PERCENT / 100, f32::total_cmp).1,
    };
    done(position, robust.min(cap))
}

/// The attributes at the corners and centroid of every original triangle a
/// group owns, compared with the simplified surface's.
struct ShadingSamples<'a> {
    original: &'a [[u32; 3]],
    owned: &'a [u32],
    surf: &'a Surface<'a>,
    /// Attributes at the corners of the simplified triangles.
    result: Vec<Option<[Shading; 3]>>,
    result_tris: &'a [[V3; 3]],
    set: &'a TriSet,
    mean_edge: f32,
    piece: &'a (dyn Fn(u32) -> Option<(u32, f32)> + Sync),
}

impl ShadingSamples<'_> {
    /// Whether the percentile of [`Self::errors`] is at most `enough`.
    fn stay_under(&self, enough: f32, within: f32) -> bool {
        // More than these above it, and the percentile is, whatever the
        // number of samples (at most four a triangle).
        let most = self.owned.len() * 4 * (100 - SHADING_PERCENTILE_PERCENT) / 100 + 1;
        let above = AtomicUsize::new(0);
        let errors = self.errors(enough, within, Some((&above, most)));
        let above = above.into_inner();
        above <= most && {
            let n = errors.len();
            n == 0 || above < n - n * SHADING_PERCENTILE_PERCENT / 100
        }
    }

    /// The error of every sample as an object-space length (see the module
    /// docs); one that is at most `enough` as some value that is.
    ///
    /// The point of the result that stands for a sample lies within the
    /// group's position bound `within` of it, not necessarily at the nearest
    /// point: beside an attribute seam that simplification straightened, the
    /// nearest point can be on the seam's other side, where the uvs
    /// legitimately differ. The sample is compared with the best match within
    /// that bound.
    ///
    /// With `above`, counts the samples above `enough` there, those without a
    /// match included, and stops once there are more than it says.
    fn errors(&self, enough: f32, within: f32, above: Option<(&AtomicUsize, usize)>) -> Vec<f32> {
        let Self { original, owned, surf, result, result_tris, set, mean_edge, piece } = self;
        let (pos, mean_edge) = (surf.pos, *mean_edge);
        let shade = |a: Option<VertexAttr>| a.as_ref().and_then(Shading::of);
        let reach = |d: f32| d.max(within) * (1.0 + 1e-5) + 1e-5 * mean_edge;
        owned
            .par_chunks(BATCH)
            .flat_map_iter(|owned| {
                let mut stack = Stack::default();
                let mut hint = u32::MAX;
                // Most samples are corners several triangles share.
                let mut matches: Vec<Matches> = (0..MATCHES).map(|_| Matches::default()).collect();
                let mut out = Vec::with_capacity(owned.len() * 4);
                for &i in owned {
                    if above.is_some_and(|(n, most)| n.load(Ordering::Relaxed) > most) {
                        break;
                    }
                    let t = original[i as usize];
                    let corners = t.map(|v| shade((surf.attr)(v)));
                    let most = piece(t[0]).map_or(f32::INFINITY, |(_, size)| size);
                    let p = t.map(|v| pos[v as usize]);
                    let middle = match &corners {
                        [Some(a), Some(b), Some(c)] => Shading::blend([a, b, c], [1.0 / 3.0; 3]),
                        _ => None,
                    };
                    let jacobian: [Option<[V3; 2]>; 2] = match &corners {
                        [Some(a), Some(b), Some(c)] => [0, 1].map(|ch| uv_jacobian(p, [a, b, c], ch)),
                        _ => [None, None],
                    };
                    for k in 0..4 {
                        // (slot, vertex, point, what is wanted there)
                        let (slot, vertex, q, want) = if k < 3 {
                            let want = corners[k].filter(|_| !surf.seam[t[k] as usize]);
                            (t[k] as usize % (MATCHES - 1), t[k], p[k], want)
                        } else {
                            (MATCHES - 1, u32::MAX, centroid(&p), middle)
                        };
                        let Some(want) = want else { continue };
                        let known = &mut matches[slot];
                        if k == 3 || known.vertex != Some(vertex) {
                            let near = set.nearest(q, hint, &mut stack);
                            hint = near.tri;
                            known.vertex = Some(vertex);
                            known.found.clear();
                            known.next = 0;
                            set.within(q, reach(near.dist), &mut stack, &mut known.tris);
                            // The nearest is the likeliest match.
                            if let Some(at) = known.tris.iter().position(|&s| s == near.tri) {
                                known.tris.swap(0, at);
                            }
                        }
                        let mut best = f32::INFINITY;
                        let mut at = 0;
                        while best > enough {
                            if at == known.found.len() {
                                let Some(&s) = known.tris.get(known.next) else { break };
                                known.next += 1;
                                let Some([c0, c1, c2]) = &result[s as usize] else { continue };
                                let st = &result_tris[s as usize];
                                let (_, w) = closest_on_tri(q, st[0], st[1], st[2]);
                                let Some(got) = Shading::blend([c0, c1, c2], w) else { continue };
                                known.found.push(got);
                            }
                            let got = &known.found[at];
                            at += 1;
                            let tilt = length(sub(want.normal, got.normal));
                            let mut len = 0.5 * tilt * mean_edge;
                            for (ch, j) in jacobian.iter().enumerate() {
                                let Some([ju, jv]) = j else { continue };
                                let slide = add(
                                    scale(*ju, want.uv[ch][0] - got.uv[ch][0]),
                                    scale(*jv, want.uv[ch][1] - got.uv[ch][1]),
                                );
                                len = len.max(length(slide));
                            }
                            best = best.min(len);
                        }
                        if best.is_finite() {
                            best = best.min(most);
                        }
                        if let Some((n, _)) = above.filter(|_| best > enough) {
                            n.fetch_add(1, Ordering::Relaxed);
                        }
                        if best.is_finite() || above.is_some() {
                            out.push(best);
                        }
                    }
                }
                out
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: usize = 24;

    /// A height field of `(N / step)^2 * 2` triangles over the same square,
    /// its vertices added to `pos`.
    fn field(step: usize, height: f32, pos: &mut Vec<V3>) -> Vec<[u32; 3]> {
        let first = pos.len() as u32;
        let n = N / step;
        for i in 0..(n + 1) * (n + 1) {
            let (x, y) = ((i % (n + 1) * step) as f32, (i / (n + 1) * step) as f32);
            pos.push([x, y, height * ((x * 0.7).sin() + (y * 0.4).cos())]);
        }
        let at = |x: usize, y: usize| first + (y * (n + 1) + x) as u32;
        (0..n * n)
            .flat_map(|i| {
                let (x, y) = (i % n, i / n);
                [
                    [at(x, y), at(x + 1, y), at(x + 1, y + 1)],
                    [at(x, y), at(x + 1, y + 1), at(x, y + 1)],
                ]
            })
            .collect()
    }

    /// What a group's error is at least decides how much is worked out, and
    /// never the error.
    #[test]
    fn an_error_the_group_has_anyway_changes_no_result() {
        for (height, slide) in [(0.0, 0.0), (0.0, 0.4), (0.05, 0.0), (0.6, 0.0), (0.6, 0.4)] {
            let mut pos = Vec::new();
            let original = field(1, height, &mut pos);
            let fine = pos.len();
            let result = field(4, height, &mut pos);
            let attr = |v: u32| {
                let p = pos[v as usize];
                // Uvs the coarse surface holds at other places than the fine one.
                let slid = if (v as usize) < fine { slide * (p[0] * 0.9).sin() } else { 0.0 };
                Some(VertexAttr {
                    normal: [0.0, 0.0, 1.0],
                    uv0: [p[0] / N as f32 + slid / N as f32, p[1] / N as f32],
                    uv1: [0.0; 2],
                    ..VertexAttr::decode(&[0; helio_vg_format::ATTR_STRIDE as usize]).unwrap()
                })
            };
            let seam = vec![false; pos.len()];
            let surface = Surface { pos: &pos, attr: &attr, seam: &seam };
            let owned: Vec<u32> = (0..original.len() as u32).collect();
            let run = |enough: f32| {
                let region = Region { owned: &owned, claimed: &[] };
                measure(&original, region, &[&result], &[], &surface, &|_| None, false, enough)
            };
            let full = run(0.0);
            let error = full.position.max(full.shading);
            for part in [0.0, 0.3, 0.7, 0.999, 1.001, 1.5, 10.0, 1000.0] {
                let enough = part * error.max(1e-3);
                let m = run(enough);
                assert_eq!(
                    m.position.max(m.shading).max(enough),
                    error.max(enough),
                    "height {height} slide {slide} enough {enough}"
                );
                assert_eq!(m.piece_refs, full.piece_refs);
                assert_eq!(m.piece_claimed, full.piece_claimed);
            }
        }
    }
}
