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
//! decide the group's error, `T` is cut along all the triangles it lies over
//! ([`cover`]): the part over each is convex, so its own corners bound it. That
//! needs the other surface to be whole there; where it is not (an open edge, a
//! fold), or a part genuinely exceeds what is asked, `T` is split at its edge
//! midpoints and the halves bounded again (branch and bound). The bound is
//! exact where the two surfaces face each other, and never underestimates.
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
//!   amount instead of the mesh's average length per uv unit;
//! * colour, of painted vertices: the largest difference of a channel, as a tilt
//!   of so many radians (from white to black is a surface turned away).
//!
//! Shading is a sampled appearance measure (attributes have no distance
//! bound). Corners on attribute seams (vertices shared by several attribute
//! records) are not compared: their nearest triangle may lie on the other
//! side of the seam, where the attributes legitimately differ.

use helio_vg_format::VertexAttr;

use rayon::prelude::*;

use crate::math::*;
use crate::nearest::{Near, Stack, TriSet};
use std::sync::atomic::{AtomicUsize, Ordering};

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
/// Most triangles [`cover`] looks at for one. A triangle over more is halved
/// first: where one part fails, not all of the others are looked at again.
const COVER_MOST: usize = 1024;
/// Midpoint subdivisions of one triangle at most when tightening its bound
/// (4^depth pieces).
const REFINE_DEPTH: u32 = 8;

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
    pub color: [f32; 4],
}

impl Shading {
    pub fn of(a: &VertexAttr) -> Option<Self> {
        let len = length(a.normal);
        (len > 1e-3 && a.uv0.iter().chain(&a.uv1).all(|x| x.is_finite())).then(|| Self {
            normal: scale(a.normal, 1.0 / len),
            uv: [a.uv0, a.uv1],
            color: a.color,
        })
    }

    /// Weighted blend of three corners (weights sum to 1).
    pub fn blend(c: [&Shading; 3], w: [f32; 3]) -> Option<Self> {
        let mut n = [0.0; 3];
        let mut uv = [[0.0; 2]; 2];
        let mut color = [0.0; 4];
        for k in 0..3 {
            for (o, c) in color.iter_mut().zip(c[k].color) {
                *o += c * w[k];
            }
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
            color,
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

/// A hash of a position's bits.
fn hash(bits: [u32; 3]) -> u32 {
    let h = bits.iter().fold(0u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    });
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
    ids: Vec<u32>,
    /// Edges [`cover`] found, each with which way round a triangle has it.
    edges: Vec<([u32; 3], [u32; 3], i32)>,
}

impl Scratch {
    /// [`TriSet::nearest`] of a point several triangles ask about.
    fn nearest(&mut self, set: &TriSet, p: V3, hint: u32) -> Near {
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
/// distance to `s` (convexity, see the module docs); the corners' distances plus
/// `t`'s covering radius; and, while those exceed `enough` and what the samples
/// already show, the bound of [`cover`].
fn tri_bound(
    set: &TriSet,
    t: [V3; 3],
    near: [Near; 4],
    enough: f32,
    scratch: &mut Scratch,
) -> Bound {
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
        return Bound {
            lower,
            upper: lipschitz,
            near,
        };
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
    let mut upper = f32::INFINITY;
    for &a in cand {
        let s = &set.tris[a as usize];
        upper = upper.min(
            t.iter()
                .fold(0.0f32, |m, &p| m.max(point_tri_dist2(p, s[0], s[1], s[2]))),
        );
    }
    let goal = (lower * (1.0 + REFINE_SLACK)).max(enough);
    if upper.sqrt().min(lipschitz) > goal {
        let covered = match along_edge(&t, &set.tris[near[3].tri as usize]) {
            Some((beside, height)) if 2.0 * height <= goal => {
                cover(set, &beside, goal - height, scratch).map(|x| x + height)
            }
            _ => cover(set, &t, goal, scratch),
        };
        if let Some(x) = covered {
            return Bound {
                lower,
                upper: x.max(lower),
                near,
            };
        }
    }
    Bound {
        lower,
        upper: upper.sqrt().min(lipschitz).max(lower),
        near,
    }
}

/// The normal of `t`, as long as twice its area.
fn face(t: &[V3; 3]) -> V3 {
    cross(sub(t[1], t[0]), sub(t[2], t[0]))
}

/// Most corners of a polygon [`clip`] cuts; each cut adds at most one.
const CORNERS: usize = 15;
/// A convex polygon: its corners, and how many there are.
type Polygon = ([V3; CORNERS + 1], usize);

/// The part of the convex polygon `poly` where `dot(p - o, m) >= 0`.
fn clip(poly: &[V3], o: V3, m: V3) -> Polygon {
    let mut out = [[0.0f32; 3]; CORNERS + 1];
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

/// Squared distance from `p` to the segment `ab`.
fn segment_dist2(p: V3, a: V3, b: V3) -> f32 {
    let ab = sub(b, a);
    let u = (dot(sub(p, a), ab) / dot(ab, ab).max(f32::MIN_POSITIVE)).clamp(0.0, 1.0);
    let d = sub(p, add(a, scale(ab, u)));
    dot(d, d)
}

/// A triangle on the longest edge of `t` that faces as `s` does, on the side
/// `s` is, and the height of `t` over that edge: no point of `t` is farther
/// from the triangle than that. A sliver faces anywhere; this is how to look at
/// it from the surface it lies on.
fn along_edge(t: &[V3; 3], s: &[V3; 3]) -> Option<([V3; 3], f32)> {
    let length2 = |k: usize| {
        let e = sub(t[(k + 1) % 3], t[k]);
        dot(e, e)
    };
    let k = (1..3).fold(0, |k, j| if length2(j) > length2(k) { j } else { k });
    let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
    let across = scale(cross(normalize(face(s)), sub(b, a)), 0.5);
    let middle = scale(add(a, b), 0.5);
    let ([a, b], across) = if dot(across, sub(centroid(s), middle)) < 0.0 {
        ([b, a], scale(across, -1.0))
    } else {
        ([a, b], across)
    };
    let height = segment_dist2(c, a, b).sqrt();
    (dot(across, across) > 0.0).then(|| ([a, b, add(middle, across)], height))
}

/// A bound of `t` of at most `goal` (`t`'s distance to the surface of `set`), from
/// the triangles it lies over, seen along its normal: the part of `t` over a
/// triangle is convex, so its corners' distances to that triangle bound it.
/// `None` when they do not show that every point of `t` is that close.
///
/// How many of the triangles that close, and facing as `t` does, lie over a
/// point changes only across an open edge (one that no other of them has the
/// other way round). So where one of them lies over some point of `t` and no
/// open edge crosses it, they cover it. An open edge near a side of `t` (a
/// surface often ends where `t` does, give or take the simplifier's
/// placement) takes only a strip away: each point of the strip is close to the
/// rest of `t`, and so are its distances.
///
/// Simplifying a flat surface can fold it: `t`, or some of what it lies over, then faces the
/// other way. So where that shows nothing, those that face away count too, against the
/// others: how many more lie over a point one way than the other also changes only across an
/// open edge. (Not at once: the two sides of a sheet thinner than `goal` count to nothing.)
fn cover(set: &TriSet, t: &[V3; 3], goal: f32, scratch: &mut Scratch) -> Option<f32> {
    let mut away = false;
    cover_by(set, t, goal, &mut away, scratch).or_else(|| {
        if away {
            cover_by(set, t, goal, &mut away, scratch)
        } else {
            None
        }
    })
}

/// [`cover`] by the triangles that face as `t` does; with `away`, by those that face away
/// too. Leaves in `away` whether there are any.
fn cover_by(
    set: &TriSet,
    t: &[V3; 3],
    goal: f32,
    away: &mut bool,
    scratch: &mut Scratch,
) -> Option<f32> {
    let n = normalize(face(t));
    if length(n) < 0.5 {
        return None;
    }
    // Of side `k`, from corner `k` to the next: the direction into `t`.
    let sides: [V3; 3] = std::array::from_fn(|k| normalize(cross(n, sub(t[(k + 1) % 3], t[k]))));
    let inside = |k: usize, p: V3| dot(sub(p, t[k]), sides[k]);
    let Scratch {
        stack, ids, edges, ..
    } = scratch;
    if !set.around(t, goal, COVER_MOST, stack, ids) {
        return None;
    }
    edges.clear();
    let mut worst = 0.0f32;
    let both = std::mem::take(away);
    ids.retain(|&i| {
        let s = &set.tris[i as usize];
        // What lies beyond one side of `t` is not over it, and crosses it nowhere.
        let beyond: [[bool; 3]; 3] = std::array::from_fn(|side| s.map(|p| inside(side, p) <= 0.0));
        let up = dot(face(s), n);
        if beyond.iter().any(|b| b.iter().all(|&x| x)) {
            return false;
        }
        *away |= up < 0.0;
        if up == 0.0 || (up < 0.0 && !both) {
            return false;
        }
        let round = scale(n, up.signum());
        let mut over = clip(t, s[0], cross(round, sub(s[1], s[0])));
        for k in 1..3 {
            over = clip(
                &over.0[..over.1],
                s[k],
                cross(round, sub(s[(k + 1) % 3], s[k])),
            );
        }
        let over = &over.0[..over.1];
        let mut d = over.iter().fold(0.0, |m: f32, &p| {
            m.max(point_tri_dist2(p, s[0], s[1], s[2]))
        });
        if d > goal * goal {
            // On a sliver rounding decides where the closest point is, and by how much the
            // corners miss it. One on its edges is no nearer than the closest, nor is the one
            // each corner lies over.
            let edges = |p: V3| {
                (0..3)
                    .map(|k| segment_dist2(p, s[k], s[(k + 1) % 3]))
                    .fold(f32::INFINITY, f32::min)
            };
            let below = |p: V3| dot(sub(p, s[0]), face(s)) / up;
            d = over.iter().fold(0.0, |m, &p| {
                m.max(
                    edges(p)
                        .min(point_tri_dist2(p, s[0], s[1], s[2]))
                        .min(below(p) * below(p)),
                )
            });
        }
        let d = d.sqrt();
        if d > goal {
            return false;
        }
        worst = worst.max(d);
        for k in 0..3 {
            if beyond.iter().any(|b| b[k] && b[(k + 1) % 3]) {
                continue;
            }
            let (a, b) = (s[k].map(f32::to_bits), s[(k + 1) % 3].map(f32::to_bits));
            edges.push(if a < b { (a, b, 1) } else { (b, a, -1) });
        }
        true
    });
    // How wide a strip the open edges take from each side.
    let mut strip = [0.0f32; 3];
    edges.sort_unstable();
    for same in edges.chunk_by(|x, y| (x.0, x.1) == (y.0, y.1)) {
        if same.iter().map(|x| x.2).sum::<i32>() == 0 {
            continue;
        }
        let (a, b) = (same[0].0.map(f32::from_bits), same[0].1.map(f32::from_bits));
        // What of the edge is inside `t`.
        let (mut from, mut to) = (0.0f32, 1.0f32);
        let ends: [(f32, f32); 3] = std::array::from_fn(|k| (inside(k, a), inside(k, b)));
        for (da, db) in ends {
            if da < 0.0 {
                from = from.max(da / (da - db));
            } else if db < 0.0 {
                to = to.min(da / (da - db));
            }
        }
        if from < to {
            let reach = ends.map(|(da, db)| (da + (db - da) * from).max(da + (db - da) * to));
            let k = (1..3).fold(0, |k, j| if reach[j] < reach[k] { j } else { k });
            strip[k] = strip[k].max(reach[k]);
        }
    }
    // What the strips leave is `t` made smaller. While it is at least half as
    // large, a point of a strip gets out of it along one of the other two
    // sides, which meet the strip's at angles of these sines.
    let share: [f32; 3] = std::array::from_fn(|k| strip[k] / inside(k, t[(k + 2) % 3]));
    let out = (0..3).fold(0.0, |sum, k| {
        let sine = |j: usize| length(cross(sides[k], sides[j]));
        sum + strip[k] / sine((k + 1) % 3).min(sine((k + 2) % 3))
    });
    let bound = worst + out;
    let left = 1.0 - share.iter().sum::<f32>();
    // (A sliver's shares can be anything; they fail this.)
    if !(left >= 0.5 && bound <= goal) {
        return None;
    }
    // Some triangle must lie over the middle of what is left, more of them one way than the
    // other. Side `k` is opposite corner `k + 2`.
    let middle = (0..3).fold([0.0; 3], |m, k| {
        add(m, scale(t[(k + 2) % 3], share[k] + left / 3.0))
    });
    let over = |&i: &u32| {
        let s = &set.tris[i as usize];
        let way = dot(face(s), n).signum();
        let round = scale(n, way);
        let over =
            (0..3).all(|k| dot(cross(round, sub(s[(k + 1) % 3], s[k])), sub(middle, s[k])) >= 0.0);
        if over {
            way as i32
        } else {
            0
        }
    };
    (ids.iter().map(over).sum::<i32>() != 0).then_some(bound)
}

/// Tighten the bound `b` of `t` by midpoint subdivision until it is below
/// `goal` or the depth runs out; always an upper bound. The goal rises to what
/// `t` is already known to reach (its sampled distance, then each finished
/// piece's bound): the maximum over `t` is at least that, so proving any
/// piece tighter is wasted, and a triangle that genuinely exceeds the goal
/// does not subdivide all the way down.
fn refine(set: &TriSet, t: [V3; 3], b: Bound, depth: u32, goal: f32, scratch: &mut Scratch) -> f32 {
    let mut goal = goal.max(b.lower * (1.0 + REFINE_SLACK));
    if b.upper <= goal || depth == 0 {
        return b.upper;
    }
    let m = |a: usize, b: usize| scale(add(t[a], t[b]), 0.5);
    let mid = [m(0, 1), m(1, 2), m(2, 0)];
    let [ab, bc, ca] = mid;
    let [na, nb, nc, _] = b.near;
    let [nab, nbc, nca] = [0, 1, 2].map(|k| set.nearest(mid[k], b.near[k].tri, &mut scratch.stack));
    let mut worst = 0.0f32;
    for (c, n) in [
        ([t[0], ab, ca], [na, nab, nca]),
        ([ab, t[1], bc], [nab, nb, nbc]),
        ([ca, bc, t[2]], [nca, nbc, nc]),
        ([ab, bc, ca], [nab, nbc, nca]),
    ] {
        let near = [
            n[0],
            n[1],
            n[2],
            set.nearest(centroid(&c), n[0].tri, &mut scratch.stack),
        ];
        let b = tri_bound(set, c, near, goal, scratch);
        let r = refine(set, c, b, depth - 1, goal, scratch);
        worst = worst.max(r);
        goal = goal.max(r);
    }
    worst
}

/// The sampled distance and the cheap (Lipschitz) bound of every triangle of
/// `tris` to the surface of `set`, with the nearest triangles of its corners
/// and centroid.
fn sample(tris: &[[V3; 3]], set: &TriSet) -> Vec<Bound> {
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
    (a, b_set, fwd): (&[[V3; 3]], &TriSet, &[Bound]),
    (b, a_set, back): (&[[V3; 3]], &TriSet, &[Bound]),
    lower: f32,
    edge: f32,
    enough: f32,
) -> f32 {
    // A bound tighter than a small fraction of the simplified triangles' own
    // size is never worth proving (see `REFINE_FLOOR`).
    let goal0 = (lower * (1.0 + REFINE_SLACK))
        .max(REFINE_FLOOR * edge)
        .max(enough);
    // ... then the exact candidate bounds only where the cheap one does not
    // already stay under it.
    let exact = |tris: &[[V3; 3]], bounds: &[Bound], set: &TriSet| -> Vec<f32> {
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
        let mut todo: Vec<(bool, u32)> = batch
            .iter()
            .take_while(|x| x.0 > goal)
            .map(|x| (x.1, x.2))
            .collect();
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
pub(crate) const SHADING_PERCENTILE_PERCENT: usize = 99;
/// Shading error is at most this many times the position error (plus a quarter mean edge).
const SHADING_GAIN: f32 = 4.0;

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
        s.spawn(|_| t_set = Some(TriSet::new(targets.iter().map(|&i| tri_of(i)).collect())));
        s_set = Some(TriSet::new(s_tris.clone()));
        sn_set = Some(TriSet::new(
            s_tris.iter().chain(neighbours).copied().collect(),
        ));
    });
    let (Some(s_set), Some(sn_set), Some(t_set)) = (s_set, sn_set, t_set) else {
        unreachable!("the scope waits for all three");
    };
    let (o_near, s_near) = rayon::join(|| sample(&o_tris, &sn_set), || sample(&s_tris, &t_set));
    let lower = o_near
        .iter()
        .chain(&s_near)
        .fold(0.0f32, |m, x| m.max(x.lower));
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
                *own_tris
                    .iter()
                    .min_by(|&&a, &&b| off(a).total_cmp(&off(b)).then(a.cmp(&b)))
                    .unwrap_or(&s)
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
        prove(
            (&o_tris, &sn_set, &o_near),
            (&s_tris, &t_set, &s_near),
            lower,
            mean_edge,
            enough,
        )
    };
    let shade = |a: Option<VertexAttr>| a.as_ref().and_then(Shading::of);
    let samples = ShadingSamples {
        original,
        owned: region.owned,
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
    let done = |position: f32, shading: f32| Measured {
        position,
        shading,
        piece_refs,
        piece_claimed,
    };
    // Appearance can refine the geometric bound but cannot disable the level of
    // detail: at most SHADING_GAIN times the measured position error plus a
    // quarter of a mean edge. Where uvs jump within a triangle, what is wrong is
    // as large as the triangle.
    let cap = |position: f32| {
        let bound = SHADING_GAIN * position + 0.25 * mean_edge;
        if crosses {
            bound.max(mean_edge)
        } else {
            bound
        }
    };
    // When neither term can exceed `enough`, their values do not matter: the
    // position is then only proven to stay under it. Samples compared within
    // the sampled distance alone find no better matches than within the proven
    // one, so what they show to be small enough is.
    if lower <= enough && (cap(enough) <= enough || samples.stay_under(enough, lower)) {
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
        n => {
            *errors
                .select_nth_unstable_by(n * SHADING_PERCENTILE_PERCENT / 100, f32::total_cmp)
                .1
        }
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
        let Self {
            original,
            owned,
            surf,
            result,
            result_tris,
            set,
            mean_edge,
            piece,
        } = self;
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
                        [Some(a), Some(b), Some(c)] => {
                            [0, 1].map(|ch| uv_jacobian(p, [a, b, c], ch))
                        }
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
                                let Some(&s) = known.tris.get(known.next) else {
                                    break;
                                };
                                known.next += 1;
                                let Some([c0, c1, c2]) = &result[s as usize] else {
                                    continue;
                                };
                                let st = &result_tris[s as usize];
                                let (_, w) = closest_on_tri(q, st[0], st[1], st[2]);
                                let Some(got) = Shading::blend([c0, c1, c2], w) else {
                                    continue;
                                };
                                known.found.push(got);
                            }
                            let got = &known.found[at];
                            at += 1;
                            let tilt = length(sub(want.normal, got.normal));
                            let recolored = (0..4)
                                .map(|k| (want.color[k] - got.color[k]).abs())
                                .fold(0.0, f32::max);
                            let mut len = 0.5 * tilt.max(recolored) * mean_edge;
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

    /// A triangle lies as close to a flat surface when it faces away, and a surface with a fold
    /// in it covers what it did.
    #[test]
    fn a_fold_of_a_flat_surface_covers_it() {
        let mut pos = Vec::new();
        let flat = field(4, 0.0, &mut pos)
            .into_iter()
            .map(|t| t.map(|v| pos[v as usize]));
        let flat: Vec<[V3; 3]> = flat.collect();
        let t = [[3.0, 2.0, 0.0], [17.0, 5.0, 0.0], [9.0, 21.0, 0.0]];
        let turned = [t[0], t[2], t[1]];
        let cover = |tris: &[[V3; 3]], t: &[V3; 3]| {
            cover(
                &TriSet::new(tris.to_vec()),
                t,
                0.01,
                &mut Scratch::default(),
            )
        };
        assert!(cover(&flat, &t).is_some_and(|x| x < 1e-5));
        assert!(cover(&flat, &turned).is_some_and(|x| x < 1e-5));
        // One of its triangles goes too far and comes back: `[a, b, c]` as `[a, b, d]`,
        // `[b, c, d]` and `[c, a, d]` with `d` past the side from `b` to `c`.
        let mut folded = flat.clone();
        let [a, b, c] = folded.swap_remove(30);
        let d = sub(scale(add(b, c), 0.65), scale(a, 0.3));
        folded.extend([[a, b, d], [b, c, d], [c, a, d]]);
        assert!(dot(face(&[b, c, d]), face(&[a, b, c])) < 0.0);
        assert!(cover(&folded, &t).is_some_and(|x| x < 1e-5));
        // A hole is still one.
        let mut open = flat.clone();
        open.swap_remove(30);
        assert_eq!(cover(&open, &t), None);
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
                let slid = if (v as usize) < fine {
                    slide * (p[0] * 0.9).sin()
                } else {
                    0.0
                };
                Some(VertexAttr {
                    normal: [0.0, 0.0, 1.0],
                    uv0: [p[0] / N as f32 + slid / N as f32, p[1] / N as f32],
                    uv1: [0.0; 2],
                    facet: 0,
                    ..VertexAttr::decode(&[0; helio_vg_format::ATTR_STRIDE as usize]).unwrap()
                })
            };
            let seam = vec![false; pos.len()];
            let surface = Surface {
                pos: &pos,
                attr: &attr,
                seam: &seam,
            };
            let owned: Vec<u32> = (0..original.len() as u32).collect();
            let run = |enough: f32| {
                let region = Region {
                    owned: &owned,
                    claimed: &[],
                };
                measure(
                    &original,
                    region,
                    &[&result],
                    &[],
                    &surface,
                    &|_| None,
                    false,
                    enough,
                )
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

    /// What `cover` proves holds at every point of the triangle, and it proves
    /// it wherever the surface is whole, but not across a hole.
    #[test]
    fn a_cover_holds_everywhere_and_sees_holes() {
        for height in [0.0, 0.2] {
            let mut pos = Vec::new();
            let corners = |t: &[u32; 3], pos: &[V3]| t.map(|v| pos[v as usize]);
            let fine: Vec<_> = field(1, height, &mut pos)
                .iter()
                .map(|t| corners(t, &pos))
                .collect();
            let coarse: Vec<_> = field(6, height, &mut pos)
                .iter()
                .map(|t| corners(t, &pos))
                .collect();
            let hole = 2 * (N * 7 + 9);
            let mut holed = fine.clone();
            holed.swap_remove(hole);
            let gap = centroid(&fine[hole]);
            let (whole, holed) = (TriSet::new(fine), TriSet::new(holed));
            let mut scratch = Scratch::default();
            let mut proven = 0;
            for t in &coarse {
                let far = |set: &TriSet, stack: &mut Stack| {
                    (0..=40)
                        .flat_map(|i| (0..=40 - i).map(move |j| (i, j)))
                        .fold(0.0f32, |m, (i, j)| {
                            let (u, v) = (i as f32 / 40.0, j as f32 / 40.0);
                            let p = add(
                                add(scale(t[0], u), scale(t[1], v)),
                                scale(t[2], 1.0 - u - v),
                            );
                            m.max(set.nearest(p, u32::MAX, stack).dist)
                        })
                };
                let sampled = far(&whole, &mut scratch.stack);
                for goal in [0.5, 0.9, 1.1, 1.5].map(|x| x * sampled + 1e-3 * (x - 0.6)) {
                    let bound = (goal > 0.0)
                        .then(|| cover(&whole, t, goal, &mut scratch))
                        .flatten();
                    if let Some(bound) = bound {
                        assert!(
                            (sampled - 1e-5..=goal).contains(&bound),
                            "{sampled} {bound} {goal}"
                        );
                    }
                    proven += usize::from(bound.is_some());
                }
                let n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
                let over =
                    (0..3).all(|k| dot(cross(n, sub(t[(k + 1) % 3], t[k])), sub(gap, t[k])) > 0.0);
                let goal = 1.5 * sampled + 1e-3;
                let expected = cover(&whole, t, goal, &mut scratch).filter(|_| !over);
                assert_eq!(cover(&holed, t, goal, &mut scratch), expected);
            }
            // Two or three of the four are true.
            assert!(
                2 * proven >= 3 * coarse.len(),
                "{proven} of {}",
                coarse.len()
            );
        }
    }
}
