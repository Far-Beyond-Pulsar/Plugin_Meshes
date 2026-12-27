//! Keeps what thin things cover.
//!
//! A tube or leaf narrower than the error a level may make loses width to it: a
//! strand of ivy folds flat, a leaf's outline is cut back, and from afar the
//! plant fades out although no point of it moved further than allowed. What
//! remains is therefore widened until it covers what it did, on average over
//! all directions ([`covered`]). The moved surface is what `deviation` measures
//! afterwards, so the level's error counts it.

use crate::deviation::centroid;
use crate::math::*;
use std::collections::{BTreeMap, HashMap};

/// Widest a piece may be, in error limits, to be widened: what is wider keeps
/// its outline within the limit and its cover with it.
const THIN: f32 = 8.0;
/// Farthest a vertex may move, in error limits.
const REACH: f32 = 2.0;

/// The sides a piece is seen from to tell what it covers: the axes and the
/// diagonals between them.
const SIDES: [V3; 7] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, -1.0],
];
/// Most samples along one axis of a side.
const SAMPLES: f32 = 512.0;

/// The area `tris` cover, the mean over [`SIDES`], sampled every `step`. Folds,
/// grooves and back sides count once, which a surface's area does not tell.
pub(crate) fn covered(tris: &[[V3; 3]], step: f32, hit: &mut Vec<u64>) -> f32 {
    let mut sum = 0.0;
    for side in SIDES {
        let n = normalize(side);
        let u = normalize(cross(
            n,
            if n[0].abs() > 0.9 {
                [0.0, 1.0, 0.0]
            } else {
                [1.0, 0.0, 0.0]
            },
        ));
        let v = cross(n, u);
        let flat = |p: V3| [dot(p, u), dot(p, v)];
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for p in tris.iter().flatten().map(|&p| flat(p)) {
            for k in 0..2 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let step = step
            .max((hi[0] - lo[0]).max(hi[1] - lo[1]) / SAMPLES)
            .max(1e-30);
        let row = ((hi[0] - lo[0]) / step) as usize + 1;
        let rows = ((hi[1] - lo[1]) / step) as usize + 1;
        hit.clear();
        hit.resize((row * rows).div_ceil(64), 0);
        for t in tris {
            let p = t.map(|p| {
                let [x, y] = flat(p);
                [(x - lo[0]) / step - 0.5, (y - lo[1]) / step - 0.5]
            });
            let range = |k: usize, n: usize| {
                let (a, b) = (
                    p[0][k].min(p[1][k]).min(p[2][k]),
                    p[0][k].max(p[1][k]).max(p[2][k]),
                );
                (
                    a.ceil().max(0.0) as usize,
                    (b.floor() + 1.0).clamp(0.0, n as f32) as usize,
                )
            };
            let edge = |a: [f32; 2], b: [f32; 2], x: f32, y: f32| {
                (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
            };
            let ((x0, x1), (y0, y1)) = (range(0, row), range(1, rows));
            for y in y0..y1 {
                for x in x0..x1 {
                    let e = [0, 1, 2].map(|k| edge(p[k], p[(k + 1) % 3], x as f32, y as f32));
                    if e.iter().all(|&e| e >= 0.0) || e.iter().all(|&e| e <= 0.0) {
                        let at = y * row + x;
                        hit[at / 64] |= 1 << (at % 64);
                    }
                }
            }
        }
        let hits: u32 = hit.iter().map(|w| w.count_ones()).sum();
        sum += hits as f32 * step * step;
    }
    sum / SIDES.len() as f32
}

/// About the area a surface covers seen from a random side, from its area and
/// the length of its rim: a quarter of what bounds its convex hull (Cauchy),
/// which is exact for a closed convex shape, a flat disc and half a sphere.
fn cover(area: f32, rim: f32) -> f32 {
    0.25 * (area + area.min(rim * rim / (4.0 * std::f32::consts::PI)))
}

/// A surface by position ids.
pub(crate) struct Surface<'a> {
    pub tris: &'a [[u32; 3]],
    pub pos: &'a HashMap<u32, V3>,
}

/// One connected piece of a surface.
#[derive(Default)]
pub(crate) struct Piece {
    pub tris: Vec<[u32; 3]>,
    pub area: f32,
    /// Its open edges and their length.
    open: Vec<(u32, u32)>,
    rim: f32,
    /// Of a sheet with a back face on each face, the length of its outline; 0 otherwise.
    sheet_rim: f32,
    /// What it encloses, taken from its middle.
    volume: f32,
    /// Its area vectors added: near zero where every side has an opposite one.
    facing: V3,
    pub middle: V3,
}

impl Surface<'_> {
    fn at(&self, t: [u32; 3]) -> [V3; 3] {
        t.map(|p| self.pos[&p])
    }

    /// Its connected pieces. Edges between two `fixed` vertices go on in another
    /// surface and are no rim.
    fn pieces(&self, fixed: &dyn Fn(u32) -> bool) -> Vec<Piece> {
        let mut parent: BTreeMap<u32, u32> = BTreeMap::new();
        fn root(parent: &mut BTreeMap<u32, u32>, mut p: u32) -> u32 {
            while parent[&p] != p {
                let up = parent[&parent[&p]];
                parent.insert(p, up);
                p = up;
            }
            p
        }
        for t in self.tris {
            for &p in t {
                parent.entry(p).or_insert(p);
            }
            for e in 0..3 {
                let (a, b) = (root(&mut parent, t[e]), root(&mut parent, t[(e + 1) % 3]));
                parent.insert(a.max(b), a.min(b));
            }
        }
        let mut pieces: BTreeMap<u32, Vec<[u32; 3]>> = BTreeMap::new();
        for &t in self.tris {
            pieces.entry(root(&mut parent, t[0])).or_default().push(t);
        }
        pieces
            .into_values()
            .map(|tris| Piece::of(tris, self.pos, fixed))
            .collect()
    }
}

impl Piece {
    /// The piece of `tris`; edges between two `fixed` vertices are no rim.
    pub fn of(tris: Vec<[u32; 3]>, pos: &HashMap<u32, V3>, fixed: &dyn Fn(u32) -> bool) -> Self {
        let mut edges: HashMap<u64, u32> = HashMap::with_capacity(tris.len() * 2);
        for t in &tris {
            for e in 0..3 {
                *edges.entry(edge_key(t[e], t[(e + 1) % 3])).or_default() += 1;
            }
        }
        let mut piece = Self::default();
        for &t in &tris {
            let [a, b, c] = t.map(|p| pos[&p]);
            let n = scale(cross(sub(b, a), sub(c, a)), 0.5);
            let area = length(n);
            piece.area += area;
            piece.facing = add(piece.facing, n);
            piece.middle = add(piece.middle, scale(add(add(a, b), c), area / 3.0));
            for e in 0..3 {
                let open = edges[&edge_key(t[e], t[(e + 1) % 3])] == 1;
                if open && !(fixed(t[e]) && fixed(t[(e + 1) % 3])) {
                    piece.open.push((t[e], t[(e + 1) % 3]));
                    piece.rim += dist(pos[&t[e]], pos[&t[(e + 1) % 3]]);
                }
            }
        }
        piece.middle = scale(piece.middle, 1.0 / piece.area.max(1e-30));
        for t in &tris {
            let [a, b, c] = t.map(|p| sub(pos[&p], piece.middle));
            piece.volume += dot(a, cross(b, c)) / 6.0;
        }
        if piece.open.is_empty() {
            piece.sheet_rim = sheet_rim(&tris, pos);
        }
        piece.tris = tris;
        piece
    }

    /// New positions of its vertices that make it cover `grow` times what it does,
    /// none farther than `most` from where it was.
    pub fn offset(
        &self,
        pos: &HashMap<u32, V3>,
        fixed: &dyn Fn(u32) -> bool,
        grow: f32,
        most: f32,
    ) -> Vec<(u32, V3)> {
        let want = cover(self.area, self.rim) * grow;
        // The way each vertex moves to gain area: outwards from a tube's axis,
        // away from a sheet; nowhere inside a flat surface.
        let mut pull: BTreeMap<u32, (V3, f32)> = BTreeMap::new();
        for &t in &self.tris {
            let p = t.map(|p| pos[&p]);
            let n = cross(sub(p[1], p[0]), sub(p[2], p[0]));
            let len = length(n);
            if len <= 1e-30 {
                continue;
            }
            for k in 0..3 {
                let across = sub(p[(k + 2) % 3], p[(k + 1) % 3]);
                let g = scale(cross(n, across), 0.5 / len);
                let sum = pull.entry(t[k]).or_default();
                sum.0 = add(sum.0, g);
                sum.1 += 0.5 * length(across);
            }
        }
        pull.retain(|&p, sum| !fixed(p) && sum.1 > 0.0);
        let along = |p: u32| {
            pull.get(&p)
                .map_or([0.0; 3], |(g, whole)| scale(*g, 1.0 / whole))
        };
        let at = |p: u32, by: f32| add(pos[&p], scale(along(p), by));
        let covers = |by: f32| {
            let area = |t: &[u32; 3]| {
                let [a, b, c] = t.map(|p| at(p, by));
                0.5 * length(cross(sub(b, a), sub(c, a)))
            };
            let rim = self
                .open
                .iter()
                .map(|&(a, b)| dist(at(a, by), at(b, by)))
                .sum();
            cover(self.tris.iter().map(area).sum(), rim)
        };
        let mut by = most;
        if covers(most) > want {
            let (mut lo, mut hi) = (0.0, most);
            for _ in 0..12 {
                by = 0.5 * (lo + hi);
                if covers(by) < want {
                    lo = by;
                } else {
                    hi = by;
                }
            }
        }
        pull.keys().map(|&p| (p, at(p, by))).collect()
    }

    /// How large it looks at most across: the side of a square, twice the width of
    /// a strip or tube.
    pub fn size(&self) -> f32 {
        2.0 * self.width()
    }

    /// About how wide it is: a tube by what it encloses, a sheet by its rim.
    fn width(&self) -> f32 {
        if self.sheet_rim > 0.0 {
            // Half its area is one side's: 2 * (area / 2) / rim.
            self.area / self.sheet_rim
        } else if length(self.facing) < 0.25 * self.area {
            4.0 * self.volume.abs() / self.area.max(1e-30)
        } else {
            2.0 * self.area / self.rim.max(1e-30)
        }
    }
}

/// The outline of a sheet made two-sided by a second face on the same corners, 0
/// when `tris` are not one. It encloses nothing and has no open edge, so as a tube
/// it would be no wide at all, and a large leaf would go like a speck.
fn sheet_rim(tris: &[[u32; 3]], pos: &HashMap<u32, V3>) -> f32 {
    let mut faces: Vec<[u32; 3]> = tris
        .iter()
        .map(|&t| {
            let mut t = t;
            t.sort_unstable();
            t
        })
        .collect();
    faces.sort_unstable();
    if faces.chunk_by(|a, b| a == b).any(|c| c.len() != 2) {
        return 0.0;
    }
    // Sorted, so that the sum does not depend on the order of a hash map.
    let mut edges: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for [a, b, c] in faces.iter().step_by(2).copied() {
        for edge in [(a, b), (b, c), (a, c)] {
            *edges.entry(edge).or_default() += 1;
        }
    }
    edges
        .into_iter()
        .filter(|&(_, uses)| uses == 1)
        .map(|((a, b), _)| dist(pos[&a], pos[&b]))
        .sum()
}

/// New positions of vertices of `after`, the simplified `before`, that give its
/// thin pieces their cover back. `limit` is the error the simplification was
/// allowed; vertices that are `fixed` stay.
pub(crate) fn widen(
    before: &Surface,
    after: &Surface,
    fixed: &dyn Fn(u32) -> bool,
    limit: f32,
) -> BTreeMap<u32, V3> {
    let mut moved = BTreeMap::new();
    let had = before.pieces(fixed);
    let has = after.pieces(fixed);
    if has.is_empty() {
        return moved;
    }
    // What a thin piece covered at a triangle counts for the nearest piece there
    // is: a piece may have come apart, or have taken in others.
    let step = 0.25 * limit;
    let mut hit = Vec::new();
    let mut stack = crate::nearest::Stack::default();
    let set = crate::nearest::TriSet::new(
        has.iter()
            .flat_map(|p| &p.tris)
            .map(|&t| after.at(t))
            .collect(),
    );
    let owner: Vec<usize> = has
        .iter()
        .enumerate()
        .flat_map(|(i, p)| p.tris.iter().map(move |_| i))
        .collect();
    let mut want = vec![0.0f32; has.len()];
    // Area that came from thin pieces, less that from others.
    let mut thin = vec![0.0f32; has.len()];
    for piece in &had {
        let is_thin = piece.width() <= THIN * limit;
        let tris: Vec<[V3; 3]> = piece.tris.iter().map(|&t| before.at(t)).collect();
        let covers = if is_thin {
            covered(&tris, step, &mut hit)
        } else {
            0.0
        };
        for t in &tris {
            let area = 0.5 * length(cross(sub(t[1], t[0]), sub(t[2], t[0])));
            let to = owner[set.nearest(centroid(t), u32::MAX, &mut stack).tri as usize];
            want[to] += covers * area / piece.area.max(1e-30);
            thin[to] += if is_thin { area } else { -area };
        }
    }
    // Only what thin pieces lost comes back, and no more than all of them lost:
    // some may have grown.
    let now: Vec<f32> = (has.iter().zip(&thin))
        .map(|(piece, &thin)| {
            if thin <= 0.0 {
                return 0.0;
            }
            let tris: Vec<[V3; 3]> = piece.tris.iter().map(|&t| after.at(t)).collect();
            covered(&tris, step, &mut hit)
        })
        .collect();
    let (mut lost, mut gains) = (0.0f32, 0.0f32);
    for i in (0..has.len()).filter(|&i| thin[i] > 0.0) {
        lost += want[i] - now[i];
        gains += (want[i] - now[i]).max(0.0);
    }
    let share = (lost / gains.max(1e-30)).clamp(0.0, 1.0);
    for (i, piece) in has.iter().enumerate() {
        // Less than a thousandth is rounding.
        if thin[i] <= 0.0 || now[i] <= 0.0 || share * (want[i] - now[i]) <= 1e-3 * now[i] {
            continue;
        }
        let grow = 1.0 + share * (want[i] / now[i] - 1.0);
        moved.extend(piece.offset(after.pos, fixed, grow, REACH * limit));
    }
    moved
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tube along x of `sides` sides, its ids from `first`.
    fn tube(first: u32, sides: u32, radius: f32, pos: &mut HashMap<u32, V3>) -> Vec<[u32; 3]> {
        const RINGS: u32 = 40;
        let mut tris = Vec::new();
        for ring in 0..=RINGS {
            for side in 0..sides {
                let (sin, cos) = (side as f32 / sides as f32 * std::f32::consts::TAU).sin_cos();
                let id = first + ring * sides + side;
                pos.insert(id, [ring as f32, radius * cos, radius * sin]);
                if ring < RINGS {
                    let next = first + ring * sides + (side + 1) % sides;
                    tris.push([id, next, id + sides]);
                    tris.push([id + sides, next, next + sides]);
                }
            }
        }
        tris
    }

    fn covers(tris: &[[u32; 3]], pos: &HashMap<u32, V3>) -> f32 {
        let tris: Vec<[V3; 3]> = tris.iter().map(|t| t.map(|p| pos[&p])).collect();
        covered(&tris, 0.05, &mut Vec::new())
    }

    #[test]
    fn a_square_is_covered_by_what_it_projects_to() {
        let p = [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 10.0, 0.0],
            [0.0, 10.0, 0.0],
        ];
        let square = [[p[0], p[1], p[2]], [p[0], p[2], p[3]]];
        // From the front, edge on twice, and at 1 / sqrt(3) from the diagonals.
        let expect = 100.0 * (1.0 + 4.0 / 3.0f32.sqrt()) / 7.0;
        let is = covered(&square, 0.05, &mut Vec::new());
        assert!((is / expect - 1.0).abs() < 0.02, "{is} for {expect}");
        // A second layer covers nothing more.
        let twice = [square, square].concat();
        assert_eq!(covered(&twice, 0.05, &mut Vec::new()), is);
    }

    #[test]
    fn a_two_sided_sheet_is_as_wide_as_one_side() {
        let p = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let pos: HashMap<u32, V3> = (0u32..).zip(p.map(|[x, y]| [x, y, 0.0])).collect();
        let front = vec![[0, 1, 2], [0, 2, 3]];
        let mut both = front.clone();
        both.extend(front.iter().map(|&[a, b, c]| [a, c, b]));
        let size = |tris| Piece::of(tris, &pos, &|_| false).size();
        assert!((size(front) - 10.0).abs() < 1e-4);
        assert!((size(both) - 10.0).abs() < 1e-4);
    }

    #[test]
    fn a_tube_that_shrank_covers_what_it_did() {
        let mut pos = HashMap::new();
        let before = tube(0, 10, 1.0, &mut pos);
        // The ring at the start is another group's too.
        let after = tube(1000, 3, 0.6, &mut pos);
        let fixed = |p: u32| (1000..1003).contains(&p);
        let surfaces = (
            Surface {
                tris: &before,
                pos: &pos,
            },
            Surface {
                tris: &after,
                pos: &pos,
            },
        );
        let moved = widen(&surfaces.0, &surfaces.1, &fixed, 1.0);
        assert!(!moved.keys().any(|&p| fixed(p)));
        let (had, lost) = (covers(&before, &pos), covers(&after, &pos));
        assert!(lost < 0.6 * had);
        pos.extend(moved);
        let kept = covers(&after, &pos) / had;
        assert!((0.93..1.03).contains(&kept), "{kept}");
    }

    #[test]
    fn what_is_wide_or_lost_nothing_stays() {
        let mut pos = HashMap::new();
        let before = tube(0, 10, 1.0, &mut pos);
        let after = tube(1000, 3, 0.6, &mut pos);
        let none = |_: u32| false;
        let (before, after) = (
            Surface {
                tris: &before,
                pos: &pos,
            },
            Surface {
                tris: &after,
                pos: &pos,
            },
        );
        // Twenty limits wide.
        assert!(widen(&before, &after, &none, 0.1).is_empty());
        assert!(widen(&before, &before, &none, 1.0).is_empty());
    }
}
