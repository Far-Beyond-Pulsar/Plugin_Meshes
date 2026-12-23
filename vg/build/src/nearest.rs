//! Nearest-triangle queries over the triangles of one group's surface.
//!
//! A bounding-volume hierarchy, eight boxes a node, over the triangles in
//! Morton order. It prunes only what cannot be nearest: every query answers
//! what comparing the point with all triangles would.
//!
//! Many triangles tie exactly (those around a vertex, for every point nearest
//! to it), and the answer decides which cluster an original triangle follows,
//! so a tie needs a rule that no traversal order changes: the triangle a
//! search of a uniform grid in growing shells of cells around the point meets
//! first ([`TriSet::rank`]), which cooks have used since revision 13.

use rayon::prelude::*;

use crate::deviation::point_tri_dist2;
use crate::math::*;

const LEAF: usize = 4;
const WIDE: usize = 8;
/// Relative rounding of a computed distance, generously: what is pruned is
/// farther than the best by more than this, so rounding never prunes a tie.
const ROUNDING: f32 = 4e-6;
/// Sets at least this large are sorted by several threads.
const PARALLEL: usize = 1 << 15;

/// Eight boxes, by axis.
#[derive(Clone, Copy)]
struct Boxes {
    lo: [[f32; WIDE]; 3],
    hi: [[f32; WIDE]; 3],
}

const NO_BOXES: Boxes = Boxes {
    lo: [[f32::INFINITY; WIDE]; 3],
    hi: [[f32::NEG_INFINITY; WIDE]; 3],
};

impl Boxes {
    /// Squared distance of every box to the box `lo..hi` (a point: both the
    /// same); infinite for the unused ones.
    #[inline]
    fn distance2(&self, lo: V3, hi: V3) -> [f32; WIDE] {
        let mut out = [0.0f32; WIDE];
        for k in 0..3 {
            for (i, out) in out.iter_mut().enumerate() {
                let below = self.lo[k][i] - hi[k];
                let above = lo[k] - self.hi[k][i];
                let d = if below > above { below } else { above };
                let d = if d > 0.0 { d } else { 0.0 };
                *out += d * d;
            }
        }
        out
    }

    fn set(&mut self, i: usize, lo: V3, hi: V3) {
        for k in 0..3 {
            self.lo[k][i] = lo[k];
            self.hi[k][i] = hi[k];
        }
    }

    fn union(&self) -> (V3, V3) {
        (
            std::array::from_fn(|k| self.lo[k].iter().copied().fold(f32::INFINITY, f32::min)),
            std::array::from_fn(|k| self.hi[k].iter().copied().fold(f32::NEG_INFINITY, f32::max)),
        )
    }
}

pub(crate) fn bounds(points: &[V3]) -> (V3, V3) {
    let (mut lo, mut hi) = (points[0], points[0]);
    for p in &points[1..] {
        for k in 0..3 {
            lo[k] = if p[k] < lo[k] { p[k] } else { lo[k] };
            hi[k] = if p[k] > hi[k] { p[k] } else { hi[k] };
        }
    }
    (lo, hi)
}

/// Squared distance between the box of `t` and the box `lo..hi`.
fn apart2(t: &[V3; 3], lo: V3, hi: V3) -> f32 {
    let (l, h) = bounds(t);
    let mut d2 = 0.0;
    for k in 0..3 {
        let d = (l[k] - hi[k]).max(lo[k] - h[k]).max(0.0);
        d2 += d * d;
    }
    d2
}

/// The nearest triangle found so far.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Near {
    pub dist: f32,
    pub tri: u32,
}

impl Near {
    pub const NONE: Self = Self { dist: f32::INFINITY, tri: u32::MAX };
}

/// What queries reuse between calls.
#[derive(Default)]
pub(crate) struct Stack(Vec<(f32, u32, u32)>);

pub(crate) struct TriSet {
    pub tris: Vec<[V3; 3]>,
    /// The triangles in Morton order, and which each is.
    sorted: Vec<([V3; 3], u32)>,
    /// `levels[0]` holds the boxes of the leaves, box `i` of a level the
    /// boxes `8 i ..` of the level before it.
    levels: Vec<Vec<Boxes>>,
    /// Largest coordinate, for [`ROUNDING`].
    reach: f32,
    // The cells of the tie rule.
    lo: V3,
    cell: f32,
    dims: [i32; 3],
}

impl TriSet {
    pub fn new(tris: Vec<[V3; 3]>) -> Self {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        let mut area = 0.0f64;
        for t in &tris {
            for v in t {
                for k in 0..3 {
                    lo[k] = lo[k].min(v[k]);
                    hi[k] = hi[k].max(v[k]);
                }
            }
            area += 0.5 * length(cross(sub(t[1], t[0]), sub(t[2], t[0]))) as f64;
        }
        // Cells about the size of a triangle, not many more than triangles.
        let by_area = (2.0 * area / tris.len().max(1) as f64).sqrt() as f32;
        let span: [f32; 3] = std::array::from_fn(|k| (hi[k] - lo[k]).max(by_area));
        let by_count =
            ((span[0] * span[1] * span[2]) as f64 / (8 * tris.len().max(1)) as f64).cbrt() as f32;
        let cell = by_area.max(by_count).max(1e-12);
        let dims = std::array::from_fn(|k| (((hi[k] - lo[k]) / cell) as i32 + 1).max(1));
        let reach = lo.iter().chain(&hi).fold(0.0f32, |m, x| m.max(x.abs()));

        let extent = (0..3).map(|k| hi[k] - lo[k]).fold(0.0f32, f32::max);
        let frame = (lo, if extent > 0.0 { 1.0 / extent } else { 1.0 });
        let code = |(i, t): (usize, &[V3; 3])| {
            (morton3(scale(add(add(t[0], t[1]), t[2]), 1.0 / 3.0), frame), i as u32)
        };
        let mut order: Vec<(u64, u32)>;
        if tris.len() >= PARALLEL {
            order = tris.par_iter().enumerate().map(code).collect();
            order.par_sort_unstable();
        } else {
            order = tris.iter().enumerate().map(code).collect();
            order.sort_unstable();
        }
        let sorted: Vec<([V3; 3], u32)> =
            order.iter().map(|&(_, i)| (tris[i as usize], i)).collect();
        drop(order);
        let mut level: Vec<Boxes> = sorted
            .chunks(LEAF * WIDE)
            .map(|node| {
                let mut b = NO_BOXES;
                for (i, leaf) in node.chunks(LEAF).enumerate() {
                    let (mut lo, mut hi) = bounds(&leaf[0].0);
                    for (t, _) in &leaf[1..] {
                        let (l, h) = bounds(t);
                        for k in 0..3 {
                            lo[k] = lo[k].min(l[k]);
                            hi[k] = hi[k].max(h[k]);
                        }
                    }
                    b.set(i, lo, hi);
                }
                b
            })
            .collect();
        let mut levels = Vec::new();
        while level.len() > 1 {
            let up = level
                .chunks(WIDE)
                .map(|nodes| {
                    let mut b = NO_BOXES;
                    for (i, node) in nodes.iter().enumerate() {
                        let (lo, hi) = node.union();
                        b.set(i, lo, hi);
                    }
                    b
                })
                .collect();
            levels.push(std::mem::replace(&mut level, up));
        }
        levels.push(level);
        Self { tris, sorted, levels, reach, lo, cell, dims }
    }

    /// `d` with room for what rounding may have added to it.
    fn loose(&self, d: f32) -> f32 {
        d + ROUNDING * (d + self.reach)
    }

    /// Calls `leaf` with the triangles of every leaf within `limit` of the box
    /// `lo..hi`; it returns the limit from there on. Nearer nodes first.
    #[inline]
    fn visit(
        &self,
        lo: V3,
        hi: V3,
        mut limit: f32,
        stack: &mut Stack,
        mut leaf: impl FnMut(&[([V3; 3], u32)]) -> f32,
    ) {
        let stack = &mut stack.0;
        stack.clear();
        stack.push((0.0, self.levels.len() as u32 - 1, 0));
        while let Some((d2, level, node)) = stack.pop() {
            if d2 > limit * limit {
                continue;
            }
            let Some(boxes) = self.levels[level as usize].get(node as usize) else {
                continue;
            };
            let d2 = boxes.distance2(lo, hi);
            let first = stack.len();
            for (i, &d2) in d2.iter().enumerate() {
                if d2 <= limit * limit && d2 < f32::INFINITY {
                    // Farthest first, so the nearest is popped first.
                    let mut at = stack.len();
                    stack.push((d2, level, node * WIDE as u32 + i as u32));
                    while at > first && stack[at - 1].0 < stack[at].0 {
                        stack.swap(at - 1, at);
                        at -= 1;
                    }
                }
            }
            if level > 0 {
                for s in &mut stack[first..] {
                    s.1 = level - 1;
                }
                continue;
            }
            while stack.len() > first {
                let (d2, _, i) = stack.pop().unwrap();
                if d2 <= limit * limit {
                    let at = i as usize * LEAF;
                    limit = leaf(&self.sorted[at..(at + LEAF).min(self.sorted.len())]);
                }
            }
        }
    }

    fn cell_of(&self, p: V3) -> [i32; 3] {
        std::array::from_fn(|k| {
            (((p[k] - self.lo[k]) / self.cell).floor() as i32).clamp(0, self.dims[k] - 1)
        })
    }

    /// When a search of the cells around `p` in growing shells, each in z, y,
    /// x order, meets triangle `i`: the first cell its box covers.
    fn rank(&self, p: V3, i: u32) -> ([i32; 4], u32) {
        let c = self.cell_of(p);
        let (lo, hi) = bounds(&self.tris[i as usize]);
        let (a, b) = (self.cell_of(lo), self.cell_of(hi));
        let shell = (0..3).map(|k| (a[k] - c[k]).max(c[k] - b[k])).fold(0, i32::max);
        let first = |k: usize| a[k].max(c[k] - shell);
        ([shell, first(2), first(1), first(0)], i)
    }

    /// `best`, or triangle `i` when that is nearer to `p`.
    #[inline]
    pub fn nearer(&self, p: V3, t: &[V3; 3], i: u32, best: Near) -> Near {
        let dist = point_tri_dist2(p, t[0], t[1], t[2]).sqrt();
        if dist < best.dist
            || (dist == best.dist
                && i != best.tri
                && best.tri != u32::MAX
                && self.rank(p, i) < self.rank(p, best.tri))
        {
            Near { dist, tri: i }
        } else {
            best
        }
    }

    /// Nearest triangle to `p`; `hint` is one that may be near.
    pub fn nearest(&self, p: V3, hint: u32, stack: &mut Stack) -> Near {
        let mut best = Near::NONE;
        if let Some(t) = self.tris.get(hint as usize) {
            best = self.nearer(p, t, hint, best);
        }
        self.visit(p, p, self.loose(best.dist), stack, |leaf| {
            for (t, i) in leaf {
                best = self.nearer(p, t, *i, best);
            }
            self.loose(best.dist)
        });
        best
    }

    /// Every triangle within `r` of `p`, ascending.
    pub fn within(&self, p: V3, r: f32, stack: &mut Stack, out: &mut Vec<u32>) {
        out.clear();
        let limit = self.loose(r);
        self.visit(p, p, limit, stack, |leaf| {
            for (t, i) in leaf {
                if point_tri_dist2(p, t[0], t[1], t[2]) <= r * r {
                    out.push(*i);
                }
            }
            limit
        });
        out.sort_unstable();
    }

    /// Triangles that may be the nearest of some point of triangle `t`, none
    /// of whose points is farther than `reach` from the set.
    pub fn around(&self, t: &[V3; 3], reach: f32, stack: &mut Stack, out: &mut Vec<u32>) {
        out.clear();
        let (lo, hi) = bounds(t);
        let limit = self.loose(reach);
        self.visit(lo, hi, limit, stack, |leaf| {
            out.extend(leaf.iter().filter(|(s, _)| apart2(s, lo, hi) <= limit * limit).map(|x| x.1));
            limit
        });
    }

    /// Those of `ids` that [`Self::around`] finds around `t`.
    pub fn keep_around(&self, t: &[V3; 3], reach: f32, ids: &[u32], out: &mut Vec<u32>) {
        let (lo, hi) = bounds(t);
        let limit = self.loose(reach);
        let near = |i: &u32| apart2(&self.tris[*i as usize], lo, hi) <= limit * limit;
        out.extend(ids.iter().copied().filter(near));
    }

    /// The triangles with a corner exactly at `v`, ascending.
    pub fn fan(&self, v: V3, stack: &mut Stack, out: &mut Vec<u32>) {
        out.clear();
        let bits = v.map(f32::to_bits);
        self.visit(v, v, 0.0, stack, |leaf| {
            for (t, i) in leaf {
                for p in t {
                    if p.map(f32::to_bits) == bits {
                        out.push(*i);
                    }
                }
            }
            0.0
        });
        out.sort_unstable();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bumpy grid (flat with `height` 0) of `2 n n` triangles, whose
    /// vertices tie exactly for many points.
    fn grid(n: usize, height: f32) -> Vec<[V3; 3]> {
        let p = |x: usize, y: usize| {
            [x as f32, y as f32, height * ((x * 7 + y * 13) % 5) as f32]
        };
        (0..n * n)
            .flat_map(|i| {
                let (x, y) = (i % n, i / n);
                let (a, b, c, d) = (p(x, y), p(x + 1, y), p(x + 1, y + 1), p(x, y + 1));
                [[a, b, c], [a, c, d]]
            })
            .collect()
    }

    #[test]
    fn a_search_answers_what_comparing_with_every_triangle_does() {
        for height in [0.0, 0.3] {
            let set = TriSet::new(grid(23, height));
            let mut stack = Stack::default();
            let mut ids = Vec::new();
            for i in 0..4000u32 {
                // Half of the points lie on vertices, edges and cell borders.
                let step = if i % 2 == 0 { 0.5 } else { 0.173 };
                let p = [
                    (i % 57) as f32 * step - 1.0,
                    (i / 57) as f32 * step - 1.0,
                    (i % 3) as f32 * 0.5 - 0.5,
                ];
                let all = set
                    .tris
                    .iter()
                    .enumerate()
                    .fold(Near::NONE, |best, (i, t)| set.nearer(p, t, i as u32, best));
                for hint in [u32::MAX, i % 1058] {
                    let found = set.nearest(p, hint, &mut stack);
                    assert_eq!((found.dist, found.tri), (all.dist, all.tri), "{p:?} hint {hint}");
                }
                set.within(p, 1.5, &mut stack, &mut ids);
                let near = |t: &[V3; 3]| point_tri_dist2(p, t[0], t[1], t[2]) <= 1.5 * 1.5;
                assert!((0..set.tris.len() as u32).filter(|&i| near(&set.tris[i as usize])).eq(ids.iter().copied()));
            }
        }
    }
}
