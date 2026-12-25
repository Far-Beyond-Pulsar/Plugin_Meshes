//! What a plant is made of, and the same plant made of less (the merged levels of `crate::coarse`).
//!
//! [`Anatomy::of`] reads a prototype as bark curves ([`crate::skeleton`]), foliage pieces and what
//! is neither (lumps of bark). [`Anatomy::level`] builds it again for a cell size: the size under
//! which detail may move.
//!
//! - Bark is a tube around its curve, straightened within a share of the cell, with the sides its
//!   width needs.
//! - A piece of foliage is one of its own levels ([`crate::leaf`]), the coarsest whose outline is
//!   within a share of the cell, its area restored about its centroid.
//! - Neighbouring pieces become one of them, at the group's middle, with the group's area, while that
//!   moves little cover (`grouped`: what hides behind the rest counts for less, [`Anatomy::weigh`]);
//!   which of them stands for the group keeps the way the foliage faces. This is pruning with the area
//!   kept (Cook, Halstead, Planck, Ryu, SIGGRAPH 2007).
//! - Twigs short for the cell are pruned the same way, but the longest of a group stands for it where it
//!   grows, wider: a twig in the middle of a group would be a branch where the plant has none.
//!
//! Every level is made from the full plant's own parts, so what one level loses the next does not
//! inherit. Everything is real geometry of the plant: a leaf stands for leaves, a tube for a tube.
//!
//! Area kept is not cover kept (pieces hide each other), so the caller scales foliage and bark by
//! what it measures, in all and as seen from each direction ([`Balance`]).

use std::sync::Arc;

use rayon::prelude::*;

use crate::cook::{components, sub_proto};
use crate::fidelity::{Placement, Proto, V3};
use crate::leaf::{area_and_middle, facing, levels, Level};
use crate::picture::shown;
use crate::skeleton::{apply, cross, curves, dot, mean_scale, sub, tube, unit, Curve, TubeShape};

/// How the cell size turns into what may move ([`Anatomy::level`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Recipe {
    /// A curve, its radius and its outline may move by this share of the cell.
    pub bend: f32,
    /// A foliage piece's outline may be off by this share of the cell, on its mean.
    pub leaf: f32,
    /// Pieces become one while that moves their cover, together, by at most this share of a cell's
    /// area by a cell (`grouped`).
    pub group: f32,
    /// A curve shorter than this share of the cell is a piece.
    pub twig: f32,
    /// The radius a piece of bark may be given to stand for its neighbours, as a share of the cell.
    pub thick: f32,
}

impl Recipe {
    pub const DEFAULT: Self = Self {
        bend: 0.15,
        leaf: 0.1,
        group: 0.1,
        twig: 3.0,
        thick: 0.15,
    };
}

/// What the covered area asks of a level: foliage scaled about each piece's middle, bark widened,
/// and foliage given more or less area by how it faces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Balance {
    pub foliage: f32,
    pub bark: f32,
    /// A symmetric tensor (as [`facing_of`] lays it out): a piece of normal `n` has `1 + n S n` times
    /// its area. A total can be right with too much seen from the side and too little from above;
    /// this is what makes each direction right.
    pub facing: [f32; 6],
}

impl Balance {
    pub const NONE: Self = Self {
        foliage: 1.0,
        bark: 1.0,
        facing: [0.0; 6],
    };

    fn by_facing(&self, facing: [f32; 6]) -> f32 {
        (1.0 + self
            .facing
            .iter()
            .zip(facing)
            .map(|(s, f)| s * f)
            .sum::<f32>())
        .clamp(0.6, 1.6)
    }

    /// Corrects [`Self::facing`] for `foliage` (a level's, as it is now) covering `ratios[d]` of
    /// what it should seen along `along[d]`: least squares over the directions, each piece's
    /// change seen by its projected area.
    pub fn face(&mut self, foliage: &Proto, along: &[V3], ratios: &[f64]) {
        let mut normal = [[0.0f64; 7]; 6];
        let tris: Vec<([f32; 6], V3)> = foliage
            .tris
            .iter()
            .filter_map(|t| {
                let [a, b, c] = t.map(|i| foliage.verts[i as usize].p);
                let n = cross(sub(b, a), sub(c, a));
                Some((facing_of(unit(n)?), n))
            })
            .collect();
        for (d, ratio) in along.iter().zip(ratios) {
            let (mut row, mut all) = ([0.0f64; 6], 0.0f64);
            for (f, n) in &tris {
                let seen = f64::from(dot(*n, *d).abs());
                all += seen;
                for (r, f) in row.iter_mut().zip(f) {
                    *r += seen * f64::from(*f);
                }
            }
            if all <= 0.0 || *ratio <= 0.0 {
                continue;
            }
            let row = row.map(|r| r / all);
            for i in 0..6 {
                for j in 0..6 {
                    normal[i][j] += row[i] * row[j];
                }
                normal[i][6] += row[i] * (1.0 / ratio - 1.0);
            }
        }
        // A little damping: directions that say nothing about an axis leave it as it was.
        let trace: f64 = (0..6).map(|i| normal[i][i]).sum();
        for (i, row) in normal.iter_mut().enumerate() {
            row[i] += 1e-3 * trace + 1e-12;
        }
        for i in 0..6 {
            let pivot = normal[i];
            for (j, row) in normal.iter_mut().enumerate() {
                if j != i {
                    let by = row[i] / pivot[i];
                    for (x, p) in row.iter_mut().zip(pivot) {
                        *x -= by * p;
                    }
                }
            }
        }
        for (i, s) in self.facing.iter_mut().enumerate() {
            *s = (*s + (normal[i][6] / normal[i][i]) as f32).clamp(-0.5, 0.5);
        }
    }
}

/// The outer product of a normal with itself (xx, yy, zz, xy, yz, zx): how a piece faces, without a
/// side; off the diagonal counted twice, as the tensor's length does.
fn facing_of([x, y, z]: V3) -> [f32; 6] {
    let twice = std::f32::consts::SQRT_2;
    [
        x * x,
        y * y,
        z * z,
        twice * x * y,
        twice * y * z,
        twice * z * x,
    ]
}

/// One foliage piece or lump of bark, placed.
#[derive(Clone, Debug)]
struct Part {
    levels: Arc<Vec<Level>>,
    m: [[f32; 4]; 3],
    scale: f32,
    middle: V3,
    area: f32,
    /// The direction it faces, either way round.
    normal: V3,
}

/// A plant's parts (module doc).
#[derive(Clone, Debug, Default)]
pub struct Anatomy {
    curves: Vec<Curve>,
    leaves: Vec<Part>,
    lumps: Vec<Part>,
    /// Per leaf, and per curve: the share of it that shows ([`Self::weigh`]); empty: all of it.
    leaves_show: Vec<f32>,
    curves_show: Vec<f32>,
}

impl Part {
    fn facing(&self) -> [f32; 6] {
        facing_of(self.normal)
    }

    fn new(piece: &Proto, sheet: bool) -> Option<Self> {
        let (area, middle) = area_and_middle(piece);
        let normal = facing(piece)?;
        let levels = Arc::new(levels(piece, sheet));
        (area > 0.0 && !levels.is_empty()).then_some(Self {
            levels,
            m: helio_clade_format::source::IDENTITY,
            scale: 1.0,
            middle,
            area,
            normal,
        })
    }

    /// Appends the coarsest level within `error`, its area made `area`, its middle put at `to`.
    fn put(&self, out: &mut Proto, error: f32, area: f32, to: V3) {
        let Some(level) = self
            .levels
            .iter()
            .rfind(|l| l.error * self.scale <= error)
            .or(self.levels.first())
        else {
            return;
        };
        let proto = &level.proto;
        let grow = (area / (level.area * self.scale * self.scale)).sqrt();
        let from = out.verts.len();
        crate::coarse::append_placed(out, proto, &self.m);
        let mut placed = Proto {
            verts: out.verts[from..].to_vec(),
            ..Proto::default()
        };
        placed.tris = proto.tris.clone();
        let about = area_and_middle(&placed).1;
        for v in &mut out.verts[from..] {
            v.p = std::array::from_fn(|k| to[k] + (v.p[k] - about[k]) * grow);
        }
    }
}

/// A normal under a placement (a rotation and one scale; a mirror image turns its sign, which a
/// facing does not have).
fn turned(m: &[[f32; 4]; 3], n: V3) -> V3 {
    unit(std::array::from_fn(|r| {
        m[r][0] * n[0] + m[r][1] * n[1] + m[r][2] * n[2]
    }))
    .unwrap_or(n)
}

/// The indices of `points` in groups whose picture moves by at most `most` when each becomes one
/// piece: a group's longest side times the cover (`covers`, seen area) it moves. Split at the middle
/// of the longest side until they fit, so what covers much is gathered near by and what covers
/// little from farther: every split buys about the same.
fn grouped(points: &[V3], covers: impl Fn(u32) -> f32, most: f32) -> Vec<Vec<u32>> {
    let mut done = Vec::new();
    let mut stack: Vec<Vec<u32>> = vec![(0..points.len() as u32).collect()];
    while let Some(group) = stack.pop() {
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for &i in &group {
            for k in 0..3 {
                lo[k] = lo[k].min(points[i as usize][k]);
                hi[k] = hi[k].max(points[i as usize][k]);
            }
        }
        let axis = (0..3)
            .max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])))
            .unwrap_or(0);
        if group.len() < 2
            || (hi[axis] - lo[axis]) * group.iter().map(|&i| covers(i)).sum::<f32>() <= most
        {
            if !group.is_empty() {
                done.push(group);
            }
            continue;
        }
        let middle = 0.5 * (lo[axis] + hi[axis]);
        let (a, b): (Vec<u32>, Vec<u32>) = group
            .iter()
            .partition(|&&i| points[i as usize][axis] <= middle);
        stack.push(b);
        stack.push(a);
    }
    done
}

/// A group's area and its area-weighted middle.
fn gathered(group: &[u32], of: impl Fn(u32) -> (f32, V3)) -> (f32, V3) {
    let (mut area, mut sum) = (0.0f32, [0.0f32; 3]);
    for &i in group {
        let (a, p) = of(i);
        area += a;
        for k in 0..3 {
            sum[k] += a * p[k];
        }
    }
    (area, sum.map(|x| x / area.max(1e-30)))
}

impl Anatomy {
    /// The parts of `proto`: `foliage[m]` says whether material `m` is foliage.
    pub fn of(proto: &Proto, foliage: &[bool]) -> Self {
        let leaf = |ti: usize| {
            foliage
                .get(proto.tri_material[ti] as usize)
                .copied()
                .unwrap_or(false)
        };
        let (leafy, bark): (Vec<usize>, Vec<usize>) =
            (0..proto.tris.len()).partition(|&ti| leaf(ti));
        let split = |tris: &[usize]| -> Vec<Proto> {
            let sub = sub_proto(proto, tris);
            components(&sub)
                .iter()
                .map(|c| sub_proto(&sub, c))
                .collect()
        };
        let leaves = split(&leafy)
            .into_par_iter()
            .filter_map(|p| Part::new(&p, true))
            .collect();
        let read: Vec<Result<Vec<Curve>, Proto>> = split(&bark)
            .into_par_iter()
            .map(|piece| curves(&piece).ok_or(piece))
            .collect();
        let mut out = Self {
            leaves,
            ..Self::default()
        };
        for piece in read {
            match piece {
                Ok(c) => out.curves.extend(c),
                Err(lump) => out.lumps.extend(Part::new(&lump, false)),
            }
        }
        out
    }

    /// The parts of every placement of `prototypes`, in the plant's space.
    pub fn placed(prototypes: &[Self], placements: &[Placement]) -> Self {
        let mut out = Self::default();
        for pl in placements {
            let Some(from) = prototypes.get(pl.proto as usize) else {
                continue;
            };
            let scale = mean_scale(&pl.m);
            let part = |p: &Part| Part {
                levels: p.levels.clone(),
                m: crate::source::compose(&pl.m, &p.m),
                scale: p.scale * scale,
                middle: apply(&pl.m, p.middle),
                area: p.area * scale * scale,
                normal: turned(&pl.m, p.normal),
            };
            out.curves
                .extend(from.curves.iter().map(|c| c.placed(&pl.m)));
            out.leaves.extend(from.leaves.iter().map(part));
            out.lumps.extend(from.lumps.iter().map(part));
        }
        out
    }

    pub fn is_empty(&self) -> bool {
        self.curves.is_empty() && self.leaves.is_empty() && self.lumps.is_empty()
    }

    /// Finds how much of each leaf and curve shows, seen from `along` (directions): the share of the
    /// places it covers where nothing is in front of it. What hides behind the rest is gathered
    /// from farther ([`grouped`] weighs a piece by the cover it shows), its area kept, so a dense
    /// crown spends its triangles on its outside.
    pub fn weigh(&mut self, along: &[V3]) {
        let mut parts: Vec<Proto> = Vec::with_capacity(self.leaves.len() + self.curves.len());
        for p in &self.leaves {
            let mut one = Proto::default();
            p.put(&mut one, f32::INFINITY, p.area, p.middle);
            parts.push(one);
        }
        for c in &self.curves {
            let mut one = Proto::default();
            tube(
                &mut one,
                c,
                &TubeShape {
                    tolerance: 0.05 * c.length(),
                    widen: 1.0,
                    pointed: true,
                },
            );
            parts.push(one);
        }
        let shows = shown(&parts, along);
        self.curves_show = shows[self.leaves.len()..].to_vec();
        self.leaves_show = shows[..self.leaves.len()].to_vec();
    }

    /// The plant with detail under `cell` gathered (module doc): its bark, then its foliage.
    pub fn level(&self, cell: f32, recipe: &Recipe, balance: &Balance) -> [Proto; 2] {
        let most = recipe.group * cell * cell * cell;
        let show = |shown: &[f32], i: u32| shown.get(i as usize).copied().unwrap_or(1.0);
        // `stay`: what stands for a group stays where it is (bark: elsewhere it would hang in the air).
        let gather = |parts: &[Part], shown: &[f32], balance: &Balance, stay: bool| {
            let mut out = Proto::default();
            let points: Vec<V3> = parts.iter().map(|p| p.middle).collect();
            // How the foliage faces, over what was placed for it: what one group's piece gets wrong the
            // next ones make up for, so the whole keeps the full plant's distribution.
            let mut owed = [0.0f32; 6];
            for group in grouped(
                &points,
                |i| 0.5 * parts[i as usize].area * show(shown, i),
                most,
            ) {
                let (area, middle) = gathered(&group, |i| {
                    (parts[i as usize].area, parts[i as usize].middle)
                });
                for &i in &group {
                    let p = &parts[i as usize];
                    for (o, f) in owed.iter_mut().zip(p.facing()) {
                        *o += p.area * f;
                    }
                }
                let left = |i: u32| {
                    owed.iter()
                        .zip(parts[i as usize].facing())
                        .map(|(o, f)| (o - area * f).powi(2))
                        .sum::<f32>()
                };
                // The piece that leaves the least owed stands for the group (the first of equals).
                if let Some(stands) = group
                    .iter()
                    .copied()
                    .min_by(|&a, &b| left(a).total_cmp(&left(b)).then(a.cmp(&b)))
                {
                    let part = &parts[stands as usize];
                    for (o, f) in owed.iter_mut().zip(part.facing()) {
                        *o -= area * f;
                    }
                    part.put(
                        &mut out,
                        recipe.leaf * cell,
                        area * balance.foliage * balance.foliage * balance.by_facing(part.facing()),
                        if stay { part.middle } else { middle },
                    );
                }
            }
            out
        };
        let foliage = gather(&self.leaves, &self.leaves_show, balance, false);
        let mut bark = gather(&self.lumps, &[], &Balance::NONE, true);
        let shape = TubeShape {
            tolerance: recipe.bend * cell,
            widen: balance.bark,
            pointed: true,
        };
        let (short, long): (Vec<usize>, Vec<usize>) =
            (0..self.curves.len()).partition(|&i| self.curves[i].length() < recipe.twig * cell);
        let shown: Vec<f32> = short
            .iter()
            .map(|&i| show(&self.curves_show, i as u32))
            .collect();
        let short: Vec<&Curve> = short.into_iter().map(|i| &self.curves[i]).collect();
        for curve in long.into_iter().map(|i| &self.curves[i]) {
            tube(&mut bark, curve, &shape);
        }
        let middles: Vec<V3> = short
            .iter()
            .map(|c| {
                gathered(&(0..c.nodes.len() as u32).collect::<Vec<_>>(), |i| {
                    (c.nodes[i as usize].r, c.nodes[i as usize].p)
                })
                .1
            })
            .collect();
        for group in grouped(
            &middles,
            |i| 0.25 * short[i as usize].area * show(&shown, i),
            most,
        ) {
            let area: f32 = group.iter().map(|&i| short[i as usize].area).sum();
            let longest = group.iter().copied().max_by(|&a, &b| {
                short[a as usize]
                    .length()
                    .total_cmp(&short[b as usize].length())
                    .then(b.cmp(&a))
            });
            if let Some(i) = longest {
                // The longest stays where it grows, with its own bends: moved to the group's middle it
                // was a branch in the air. It takes the others' area as width, up to `thick`.
                let c = short[i as usize];
                let own = c.area / (std::f32::consts::TAU * c.length()).max(1e-30);
                let most = (recipe.thick * cell / own.max(1e-30)).max(1.0);
                tube(
                    &mut bark,
                    &Curve {
                        nodes: c.nodes.clone(),
                        area: area.min(c.area * most),
                        material: c.material,
                    },
                    &shape,
                );
            }
        }
        [bark, foliage]
    }
}

/// `parts` as one mesh.
pub fn joined(parts: &[Proto]) -> Proto {
    let mut out = Proto::default();
    for p in parts {
        let base = out.verts.len() as u32;
        out.verts.extend_from_slice(&p.verts);
        out.tris.extend(p.tris.iter().map(|t| t.map(|i| i + base)));
        out.tri_material.extend_from_slice(&p.tri_material);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acceptance::directions;
    use crate::fidelity::Vertex;
    use crate::skeleton::Node;

    /// Leaves of two triangles on a jittered grid, facing up and east by turns, over a bark tube.
    fn plant() -> Proto {
        let mut p = Proto::default();
        for i in 0..200u32 {
            let t = i as f32;
            let c = [
                (t * 0.618).fract(),
                (t * 0.381).fract() + 0.2,
                (t * 0.237).fract(),
            ];
            let base = p.verts.len() as u32;
            for (a, b) in [(-1.0f32, 0.0f32), (0.0, -0.5), (1.0, 0.0), (0.0, 0.5)] {
                let at = if i % 4 == 0 { [0.0, a, b] } else { [a, 0.0, b] };
                p.verts.push(Vertex {
                    p: std::array::from_fn(|k| c[k] + 0.03 * at[k]),
                    ..Vertex::default()
                });
            }
            p.tris
                .extend([[base, base + 1, base + 2], [base, base + 2, base + 3]]);
        }
        p.tri_material = vec![1; p.tris.len()];
        let node = |y: f32| Node {
            p: [0.5, y, 0.5],
            r: 0.01,
            uv: [0.0; 2],
        };
        let curve = Curve {
            nodes: (0..20).map(|i| node(i as f32 * 0.05)).collect(),
            area: std::f32::consts::TAU * 0.01 * 0.95,
            material: 0,
        };
        let mut bark = Proto::default();
        tube(
            &mut bark,
            &curve,
            &TubeShape {
                tolerance: 1e-5,
                widen: 1.0,
                pointed: false,
            },
        );
        joined(&[bark, p])
    }

    fn area(p: &Proto) -> f32 {
        area_and_middle(p).0
    }

    /// A larger cell never has more triangles; the foliage keeps its area at every one, and the way
    /// it faces while there are leaves enough to say it.
    #[test]
    fn a_larger_cell_gathers_more_and_keeps_the_area() {
        let full = plant();
        let a = Anatomy::of(&full, &[false, true]);
        assert_eq!((a.leaves.len(), a.curves.len(), a.lumps.len()), (200, 1, 0));
        let mut last = usize::MAX;
        for cell in [0.02f32, 0.1, 0.2, 0.4, 0.8] {
            let [bark, foliage] = a.level(cell, &Recipe::DEFAULT, &Balance::NONE);
            let n = bark.tris.len() + foliage.tris.len();
            assert!(
                n <= last && !foliage.tris.is_empty() && !bark.tris.is_empty(),
                "{cell}: {n} after {last}"
            );
            last = n;
            assert!(
                (area(&foliage) / (200.0 * 0.0009) - 1.0).abs() < 1e-2,
                "{cell}: {}",
                area(&foliage)
            );
            if foliage.tris.len() >= 40 {
                let up: f32 = foliage
                    .tris
                    .iter()
                    .map(|t| {
                        let [a, b, c] = t.map(|i| foliage.verts[i as usize].p);
                        0.5 * cross(sub(b, a), sub(c, a))[1].abs()
                    })
                    .sum();
                assert!(
                    (up / area(&foliage) - 0.75).abs() < 0.08,
                    "{cell}: {}",
                    up / area(&foliage)
                );
            }
        }
        assert!(last < 40, "{last}");
    }

    /// Too little cover seen from above and right from the sides: pieces facing up gain area.
    #[test]
    fn a_direction_short_of_cover_gains_it() {
        let a = Anatomy::of(&plant(), &[false, true]);
        let [_, foliage] = a.level(0.05, &Recipe::DEFAULT, &Balance::NONE);
        let along = directions();
        let ratios: Vec<f64> = along
            .iter()
            .map(|d| 1.0 - 0.1 * f64::from(d[1].powi(2)))
            .collect();
        let mut b = Balance::NONE;
        b.face(&foliage, &along, &ratios);
        assert!(
            b.by_facing(facing_of([0.0, 1.0, 0.0])) > 1.03
                && b.by_facing(facing_of([0.0, 1.0, 0.0]))
                    > b.by_facing(facing_of([1.0, 0.0, 0.0])),
            "{b:?}"
        );
        assert!(b.facing.iter().all(|s| s.abs() <= 0.5));
    }

    /// A leaf buried behind others shows less than one in front of them.
    #[test]
    fn what_hides_shows_less() {
        let mut p = Proto::default();
        for z in 0..7 {
            let base = p.verts.len() as u32;
            let half = if z == 3 { 0.2 } else { 1.0 };
            for (x, y) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                p.verts.push(Vertex {
                    p: [x * half, y * half, z as f32 * 0.05],
                    ..Vertex::default()
                });
            }
            p.tris
                .extend([[base, base + 1, base + 2], [base, base + 2, base + 3]]);
        }
        p.tri_material = vec![0; p.tris.len()];
        let mut a = Anatomy::of(&p, &[true]);
        a.weigh(&directions());
        let small = (0..a.leaves.len())
            .min_by(|&i, &j| a.leaves[i].area.total_cmp(&a.leaves[j].area))
            .unwrap();
        let most = a.leaves_show.iter().copied().fold(0.0, f32::max);
        assert!(
            a.leaves_show[small] < 0.3 && most > 0.4,
            "{:?}",
            a.leaves_show
        );
    }
}
