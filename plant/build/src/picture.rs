//! From how near a coarser form may stand in for a full one, by its picture (coverage from every side,
//! measured at every pixel size at once).
//!
//! A geometric distance between two surfaces says little about a merged level: a dropped twig is
//! as far as the nearest one left (centimetres, or metres on a trunk) though the picture misses a
//! pixel's fraction, so a level allowed by that distance is allowed far too late, and one that
//! lost a third of its cover is allowed as early as one that kept it. What a level may do is
//! change the picture by no more than a quarter-pixel move of the full prototype does, so that is
//! what is measured: the size of the smallest pixel (in the prototype's units) from which on the
//! level clears the acceptance's floor and area bound. A level's error is that pixel size times
//! the pixel error the cut chooses under; the cut then takes the level exactly where it passes.
//!
//! [`Reference`] holds the full prototype's coverage at a ladder of pixel sizes from a set of
//! directions (all around: [`crate::acceptance::directions`]); [`Reference::curve`] rasterises a form once a direction
//! and reads every size from it.

use rayon::prelude::*;

use crate::acceptance::{basis, directions, Coverage};
use crate::fidelity::{Material, Proto, V3};

/// Fine cells along the longest side of a direction's image, and in the image, at most.
const MAX_SIDE: f32 = 4096.0;
const MAX_CELLS: f32 = 4.0 * 1024.0 * 1024.0;
/// A piece's picture: cells across its thinnest part, and along its longest side at least and at most.
const CELLS_IN_THIN: f32 = 4.0;
const MIN_SIDE: f32 = 384.0;
const MAX_PIECE_SIDE: f32 = 2048.0;
/// The ladder: pixels of this many fine cells a side (multiples of 4: a quarter pixel is whole
/// cells), up to a quarter of the prototype's extent.
const FINEST: usize = 4;
const STEP: f32 = 1.19;
const FEWEST_ACROSS: f32 = 4.0;

/// Fine coverage of one direction: `rows x columns` cells, each hit or not.
pub(crate) struct Cells {
    columns: usize,
    rows: usize,
    /// Per row, `columns + 1` running counts of hit cells.
    sums: Vec<u16>,
}

struct Direction {
    u: V3,
    v: V3,
    origin: [f32; 2],
    columns: usize,
    rows: usize,
    /// Per ladder size and pixel grid ([`grids`]): the full form's coverage.
    full: Vec<[Vec<u32>; 4]>,
    /// Per ladder size: the soft intersection and union of those two (the floor), in cells.
    floor: Vec<(f64, f64)>,
    /// Hit cells of the full form.
    covered: u64,
}

/// The full prototype as every level is compared with it.
pub struct Reference {
    cell: f32,
    extent: f32,
    ladder: Vec<usize>,
    directions: Vec<Direction>,
}

/// The four pixel grids every size is measured on, half a pixel apart: where the prototype is a few
/// pixels wide, one grid's edges falling on its own decide the measure.
fn grids(k: usize) -> [[usize; 2]; 4] {
    [[0, 0], [k / 2, 0], [0, k / 2], [k / 2, k / 2]]
}

/// How a form covers at one pixel size.
#[derive(Clone, Copy, Debug)]
pub struct At {
    /// The pixel's side, in the prototype's units.
    pub pixel: f32,
    pub coverage: Coverage,
}

/// Every triangle of `forms` projected on (`u`, `v`) and filled (a cell is hit when its middle is
/// inside a triangle, on what its cut-out leaves of it).
pub(crate) fn fill(
    form: &dyn Triangles,
    d: (V3, V3, [f32; 2]),
    cell: f32,
    columns: usize,
    rows: usize,
) -> Cells {
    let mut hit = vec![0u8; columns * rows];
    let (u, v, origin) = d;
    form.each_cut(&mut |t: [V3; 3], cut: Option<([[f32; 2]; 3], &Cutout)>| {
        let p: [[f32; 2]; 3] = t.map(|q| {
            let on = |a: V3| q[0] * a[0] + q[1] * a[1] + q[2] * a[2];
            [
                (on(u) - origin[0]) / cell - 0.5,
                (on(v) - origin[1]) / cell - 0.5,
            ]
        });
        let (lo, hi) = (
            p[0][1].min(p[1][1]).min(p[2][1]),
            p[0][1].max(p[1][1]).max(p[2][1]),
        );
        let (y0, y1) = (lo.ceil().max(0.0), hi.floor().min(rows as f32 - 1.0));
        let mut y = y0;
        while y <= y1 {
            let (mut from, mut to) = (f32::INFINITY, f32::NEG_INFINITY);
            for k in 0..3 {
                let (a, b) = (p[k], p[(k + 1) % 3]);
                if (a[1] <= y && b[1] >= y) || (b[1] <= y && a[1] >= y) {
                    let span = b[1] - a[1];
                    let (x0, x1) = if span.abs() < 1e-12 {
                        (a[0], b[0])
                    } else {
                        let x = a[0] + (b[0] - a[0]) * (y - a[1]) / span;
                        (x, x)
                    };
                    from = from.min(x0).min(x1);
                    to = to.max(x0).max(x1);
                }
            }
            let (x0, x1) = (from.ceil().max(0.0), to.floor().min(columns as f32 - 1.0));
            if x0 <= x1 {
                let row = y as usize * columns;
                let cells = &mut hit[row + x0 as usize..=row + x1 as usize];
                match cut {
                    None => cells.fill(1),
                    Some((uv, mask)) => {
                        let det = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1])
                            - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]);
                        // On edge it covers nothing a cell wide.
                        let by = if det.abs() < 1e-12 { 0.0 } else { 1.0 / det };
                        for (x, cell) in (x0 as usize..).zip(cells) {
                            let (dx, dy) = (x as f32 - p[0][0], y - p[0][1]);
                            let b = (dx * (p[2][1] - p[0][1]) - dy * (p[2][0] - p[0][0])) * by;
                            let c = (dy * (p[1][0] - p[0][0]) - dx * (p[1][1] - p[0][1])) * by;
                            *cell |= u8::from(mask.keeps(std::array::from_fn(|k| {
                                uv[0][k] + b * (uv[1][k] - uv[0][k]) + c * (uv[2][k] - uv[0][k])
                            })));
                        }
                    }
                }
            }
            y += 1.0;
        }
    });
    let mut sums = Vec::with_capacity((columns + 1) * rows);
    for row in hit.chunks_exact(columns) {
        let mut n = 0u16;
        sums.push(0);
        for &c in row {
            n += u16::from(c);
            sums.push(n);
        }
    }
    Cells {
        columns,
        rows,
        sums,
    }
}

impl Cells {
    /// Hit cells per pixel of `k x k` cells, the grid's corner `shift` cells into the first pixel.
    fn pixels(&self, k: usize, shift: [usize; 2]) -> Vec<u32> {
        // Two more than the image holds: room for any shift under two pixels.
        let (nx, ny) = (self.columns.div_ceil(k) + 2, self.rows.div_ceil(k) + 2);
        let mut out = vec![0u32; nx * ny];
        let edges: Vec<usize> = (0..=nx)
            .map(|x| (x * k).saturating_sub(shift[0]).min(self.columns))
            .collect();
        for y in 0..self.rows {
            let row = &self.sums[y * (self.columns + 1)..(y + 1) * (self.columns + 1)];
            if row[self.columns] == 0 {
                continue;
            }
            let to = &mut out[(y + shift[1]) / k * nx..][..nx];
            for (o, e) in to.iter_mut().zip(edges.windows(2)) {
                *o += u32::from(row[e[1]] - row[e[0]]);
            }
        }
        out
    }

    /// Cells only one of the two hits (images of one size), and cells on this one's rim.
    pub(crate) fn differ(&self, other: &Self) -> (u64, u64) {
        let hit = |c: &Self, x: usize, y: usize| {
            c.sums[y * (c.columns + 1) + x + 1] != c.sums[y * (c.columns + 1) + x]
        };
        let (mut differ, mut rim) = (0, 0);
        for y in 0..self.rows {
            for x in 0..self.columns {
                let own = hit(self, x, y);
                differ += u64::from(own != hit(other, x, y));
                rim += u64::from(
                    own && (x == 0
                        || y == 0
                        || x + 1 == self.columns
                        || y + 1 == self.rows
                        || !hit(self, x - 1, y)
                        || !hit(self, x + 1, y)
                        || !hit(self, x, y - 1)
                        || !hit(self, x, y + 1)),
                );
            }
        }
        (differ, rim)
    }

    fn covered(&self) -> u64 {
        (0..self.rows)
            .map(|y| u64::from(self.sums[y * (self.columns + 1) + self.columns]))
            .sum()
    }
}

fn soft(a: &[u32], b: &[u32]) -> (f64, f64) {
    let (mut i, mut u) = (0u64, 0u64);
    for (&x, &y) in a.iter().zip(b) {
        i += u64::from(x.min(y));
        u += u64::from(x.max(y));
    }
    (i as f64, u as f64)
}

fn summed(of: impl Iterator<Item = (f64, f64)>) -> (f64, f64) {
    of.fold((0.0, 0.0), |s, x| (s.0 + x.0, s.1 + x.1))
}

/// A form as its triangles.
pub trait Triangles: Sync {
    fn each(&self, to: &mut dyn FnMut([V3; 3]));

    /// The same, each with its corners' uvs and what cuts it out, if anything does.
    fn each_cut<'a>(&'a self, to: &mut dyn FnMut([V3; 3], Option<([[f32; 2]; 3], &'a Cutout)>)) {
        self.each(&mut |t| to(t, None));
    }
}

/// What a material's alpha test leaves of a surface.
#[derive(Clone, Debug)]
pub struct Cutout {
    w: usize,
    h: usize,
    alpha: Vec<f32>,
    cutoff: f32,
}

impl Cutout {
    /// Per material: its cut-out, when it has a texture and tests it.
    pub fn of(materials: &[Material]) -> Vec<Option<Self>> {
        materials
            .iter()
            .map(|m| {
                let (t, cutoff) = (m.albedo.as_ref()?, m.alpha_cutoff?);
                Some(Self {
                    w: t.w as usize,
                    h: t.h as usize,
                    alpha: t.texels.iter().map(|x| x[3]).collect(),
                    cutoff,
                })
            })
            .collect()
    }

    /// Whether the surface at `uv` is there (bilinear, wrapping, as [`crate::fidelity::Texture::sample`]).
    pub fn keeps(&self, uv: [f32; 2]) -> bool {
        let (x, y) = (uv[0] * self.w as f32 - 0.5, uv[1] * self.h as f32 - 0.5);
        let (fx, fy) = (x - x.floor(), y - y.floor());
        let at = |i: i64, j: i64| {
            self.alpha[(y.floor() as i64 + j).rem_euclid(self.h as i64) as usize * self.w
                + (x.floor() as i64 + i).rem_euclid(self.w as i64) as usize]
        };
        let row = |j| at(0, j) + (at(1, j) - at(0, j)) * fx;
        row(0) + (row(1) - row(0)) * fy >= self.cutoff
    }
}

/// A form with its materials' cut-outs ([`Cutout::of`]; empty: none).
pub struct Cut<'a> {
    pub form: &'a Proto,
    pub masks: &'a [Option<Cutout>],
}

impl Cut<'_> {
    fn mask(&self, triangle: usize) -> Option<&Cutout> {
        self.masks
            .get(*self.form.tri_material.get(triangle)? as usize)?
            .as_ref()
    }

    /// The share of the form's area its cut-outs leave (1 for a form without any).
    pub fn kept(&self) -> f32 {
        /// Samples along a triangle's side.
        const N: usize = 12;
        let (mut all, mut kept) = (0.0f64, 0.0f64);
        for (i, t) in self.form.tris.iter().enumerate() {
            let [a, b, c] = t.map(|i| &self.form.verts[i as usize]);
            let (ab, ac) = (
                crate::skeleton::sub(b.p, a.p),
                crate::skeleton::sub(c.p, a.p),
            );
            let area = f64::from(crate::skeleton::length(crate::skeleton::cross(ab, ac)));
            all += area;
            let Some(mask) = self.mask(i) else {
                kept += area;
                continue;
            };
            let (mut hit, mut of) = (0u32, 0u32);
            for y in 0..N {
                for x in 0..N - y {
                    let (s, r) = (
                        (x as f32 + 1.0 / 3.0) / N as f32,
                        (y as f32 + 1.0 / 3.0) / N as f32,
                    );
                    hit += u32::from(mask.keeps(std::array::from_fn(|k| {
                        a.uv[k] + s * (b.uv[k] - a.uv[k]) + r * (c.uv[k] - a.uv[k])
                    })));
                    of += 1;
                }
            }
            kept += area * f64::from(hit) / f64::from(of);
        }
        if all > 0.0 {
            (kept / all) as f32
        } else {
            1.0
        }
    }
}

impl Triangles for Cut<'_> {
    fn each(&self, to: &mut dyn FnMut([V3; 3])) {
        self.form.each(to);
    }

    fn each_cut<'a>(&'a self, to: &mut dyn FnMut([V3; 3], Option<([[f32; 2]; 3], &'a Cutout)>)) {
        for (i, t) in self.form.tris.iter().enumerate() {
            to(
                t.map(|i| self.form.verts[i as usize].p),
                self.mask(i)
                    .map(|m| (t.map(|i| self.form.verts[i as usize].uv), m)),
            );
        }
    }
}

impl Triangles for Proto {
    fn each(&self, to: &mut dyn FnMut([V3; 3])) {
        for t in &self.tris {
            to(t.map(|i| self.verts[i as usize].p));
        }
    }
}

impl Reference {
    pub fn of(full: &dyn Triangles) -> Option<Self> {
        Self::new(full, &directions())
    }

    /// The reference seen along `along`; `None` for a form with no extent.
    pub fn new(full: &dyn Triangles, along: &[V3]) -> Option<Self> {
        Self::sampled(full, along, MAX_SIDE)
    }

    /// The reference of one piece whose thinnest part is `thin`: no finer than that part needs (a
    /// plant has hundreds of pieces, most of them a leaf). `masks`: its materials' cut-outs.
    pub fn of_piece(full: &Proto, thin: f32, masks: &[Option<Cutout>]) -> Option<Self> {
        let across = full
            .verts
            .iter()
            .fold(([f32::MAX; 3], [f32::MIN; 3]), |(lo, hi), v| {
                (
                    std::array::from_fn(|k| lo[k].min(v.p[k])),
                    std::array::from_fn(|k| hi[k].max(v.p[k])),
                )
            });
        let extent = (0..3)
            .map(|k| across.1[k] - across.0[k])
            .fold(0.0f32, f32::max);
        Self::sampled(
            &Cut { form: full, masks },
            &directions(),
            (CELLS_IN_THIN * extent / thin.max(1e-9)).clamp(MIN_SIDE, MAX_PIECE_SIDE),
        )
    }

    fn sampled(full: &dyn Triangles, along: &[V3], side: f32) -> Option<Self> {
        let views: Vec<(V3, V3)> = along.iter().map(|&d| basis(d)).collect();
        let bounds: Vec<([f32; 2], [f32; 2])> = views
            .par_iter()
            .map(|(u, v)| {
                let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
                full.each(&mut |t| {
                    for q in t {
                        for (k, a) in [u, v].into_iter().enumerate() {
                            let x = q[0] * a[0] + q[1] * a[1] + q[2] * a[2];
                            lo[k] = lo[k].min(x);
                            hi[k] = hi[k].max(x);
                        }
                    }
                });
                (lo, hi)
            })
            .collect();
        let size =
            |b: &([f32; 2], [f32; 2])| [(b.1[0] - b.0[0]).max(0.0), (b.1[1] - b.0[1]).max(0.0)];
        let extent = bounds.iter().flat_map(size).fold(0.0f32, f32::max);
        if !extent.is_finite() || extent <= 0.0 {
            return None;
        }
        let largest = bounds
            .iter()
            .map(|b| size(b)[0] * size(b)[1])
            .fold(0.0f32, f32::max);
        // A tenth more on every side: a form's rim may lie past the full one's.
        let cell = (1.2 * extent / side).max((1.44 * largest / MAX_CELLS).sqrt());
        let mut ladder: Vec<usize> = Vec::new();
        let mut k = FINEST as f32;
        while k * cell * FEWEST_ACROSS <= extent {
            let step = (k / 4.0).round() as usize * 4;
            if ladder.last() != Some(&step) {
                ladder.push(step);
            }
            k *= STEP;
        }
        let directions = views
            .into_par_iter()
            .zip(&bounds)
            .map(|((u, v), b)| {
                let margin = 0.05 * extent;
                let origin = [b.0[0] - margin, b.0[1] - margin];
                let [w, h] = size(b);
                let (columns, rows) = (
                    ((w + 2.0 * margin) / cell).ceil() as usize,
                    ((h + 2.0 * margin) / cell).ceil() as usize,
                );
                let cells = fill(full, (u, v, origin), cell, columns, rows);
                let full: Vec<[Vec<u32>; 4]> = ladder
                    .iter()
                    .map(|&k| grids(k).map(|at| cells.pixels(k, at)))
                    .collect();
                let floor =
                    ladder
                        .iter()
                        .zip(&full)
                        .map(|(&k, full)| {
                            summed(grids(k).iter().zip(full).map(|(at, full)| {
                                soft(full, &cells.pixels(k, at.map(|x| x + k / 4)))
                            }))
                        })
                        .collect();
                Direction {
                    u,
                    v,
                    origin,
                    columns,
                    rows,
                    full,
                    floor,
                    covered: cells.covered(),
                }
            })
            .collect();
        Some(Self {
            cell,
            extent,
            ladder,
            directions,
        })
    }

    /// The smallest pixel anything is measured at; `None` when the form is too small for any.
    pub fn finest(&self) -> Option<f32> {
        self.ladder.first().map(|&k| k as f32 * self.cell)
    }

    /// The longest side the full form shows from any direction.
    pub fn extent(&self) -> f32 {
        self.extent
    }

    /// The covered area of `form` over the full prototype's, over the directions, and from each of
    /// them alone ([`Self::along`]).
    pub fn areas(&self, form: &dyn Triangles) -> (f64, Vec<f64>) {
        let covered: Vec<u64> = self
            .directions
            .par_iter()
            .map(|d| fill(form, (d.u, d.v, d.origin), self.cell, d.columns, d.rows).covered())
            .collect();
        let all = covered.iter().sum::<u64>() as f64
            / (self.directions.iter().map(|d| d.covered).sum::<u64>() as f64).max(1.0);
        (
            all,
            covered
                .iter()
                .zip(&self.directions)
                .map(|(&c, d)| c as f64 / (d.covered as f64).max(1.0))
                .collect(),
        )
    }

    /// The directions it is seen along.
    pub fn along(&self) -> Vec<V3> {
        self.directions
            .iter()
            .map(|d| crate::skeleton::cross(d.u, d.v))
            .collect()
    }

    /// How `form` covers at each size of the ladder, finest first.
    pub fn curve(&self, form: &Proto) -> Vec<At> {
        let mut out: Vec<At> = self.coarsest_first(form, |_| true).collect();
        out.reverse();
        out
    }

    /// The smallest size from which `accepted` holds at every larger one (`None` when it fails at the
    /// largest), and how `form` covers at the largest: [`from_size`] of [`Self::curve`], measured
    /// no finer than the first failure.
    pub fn nearest(
        &self,
        form: &dyn Triangles,
        accepted: impl Fn(&Coverage) -> bool,
    ) -> (Option<At>, Option<At>) {
        let (mut nearest, mut largest) = (None, None);
        for at in self.coarsest_first(form, &accepted) {
            largest = largest.or(Some(at));
            if accepted(&at.coverage) {
                nearest = Some(at);
            }
        }
        (nearest, largest)
    }

    /// `form` at each size, coarsest first, until one is not worth going `on` from.
    fn coarsest_first<'a>(
        &'a self,
        form: &dyn Triangles,
        on: impl Fn(&Coverage) -> bool + 'a,
    ) -> impl Iterator<Item = At> + 'a {
        let cells: Vec<Cells> = self
            .directions
            .par_iter()
            .map(|d| fill(form, (d.u, d.v, d.origin), self.cell, d.columns, d.rows))
            .collect();
        let area = cells.iter().map(Cells::covered).sum::<u64>() as f64
            / (self.directions.iter().map(|d| d.covered).sum::<u64>() as f64).max(1.0);
        let mut going = true;
        (0..self.ladder.len()).rev().map_while(move |i| {
            if !going {
                return None;
            }
            let k = self.ladder[i];
            let per: Vec<(f64, f64)> = self
                .directions
                .par_iter()
                .zip(&cells)
                .map(|(d, cells)| {
                    summed(
                        grids(k)
                            .iter()
                            .zip(&d.full[i])
                            .map(|(&at, full)| soft(&cells.pixels(k, at), full)),
                    )
                })
                .collect();
            let (inter, union) = summed(per.into_iter());
            let (f_inter, f_union) = summed(self.directions.iter().map(|d| d.floor[i]));
            let at = At {
                pixel: k as f32 * self.cell,
                coverage: Coverage {
                    iou: inter / union.max(1.0),
                    floor: f_inter / f_union.max(1.0),
                    area,
                },
            };
            going = on(&at.coverage);
            Some(at)
        })
    }
}

/// Samples along the longest side of the pictures [`shown`] reads, and the least share it gives.
const SHOWN_SIDE: f32 = 768.0;
const LEAST_SHOWN: f32 = 0.05;

/// Per part: the share of the samples it covers, seen from `along`, at which it is the nearest; at
/// least [`LEAST_SHOWN`], and 1 for a part too small to cover any.
pub fn shown(parts: &[Proto], along: &[V3]) -> Vec<f32> {
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for v in parts.iter().flat_map(|p| &p.verts) {
        for k in 0..3 {
            lo[k] = lo[k].min(v.p[k]);
            hi[k] = hi[k].max(v.p[k]);
        }
    }
    let middle: V3 = std::array::from_fn(|k| 0.5 * (lo[k] + hi[k]));
    let reach = 0.5 * crate::skeleton::dist(lo, hi);
    if !reach.is_finite() || reach <= 0.0 {
        return vec![1.0; parts.len()];
    }
    let cell = 2.0 * reach / SHOWN_SIDE;
    let side = SHOWN_SIDE as usize + 2;
    // Per view and part: samples it covers, samples it is the nearest at.
    let counts: Vec<Vec<(u32, u32)>> = along
        .par_iter()
        .map(|&d| {
            let (u, v) = basis(d);
            let on = |p: V3, a: V3| (0..3).map(|k| (p[k] - middle[k]) * a[k]).sum::<f32>();
            let mut nearest = vec![(f32::INFINITY, u32::MAX); side * side];
            let mut count = vec![(0u32, 0u32); parts.len()];
            for (i, part) in parts.iter().enumerate() {
                for t in &part.tris {
                    let p = t.map(|k| {
                        let q = part.verts[k as usize].p;
                        [
                            on(q, u) / cell + 0.5 * side as f32,
                            on(q, v) / cell + 0.5 * side as f32,
                            on(q, d),
                        ]
                    });
                    let twice = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1])
                        - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]);
                    if twice.abs() < 1e-9 {
                        continue;
                    }
                    let range = |k: usize| {
                        (
                            p.iter()
                                .map(|q| q[k])
                                .fold(f32::MAX, f32::min)
                                .ceil()
                                .max(0.0) as usize,
                            p.iter()
                                .map(|q| q[k])
                                .fold(f32::MIN, f32::max)
                                .floor()
                                .max(-1.0) as i64,
                        )
                    };
                    let ((x0, x1), (y0, y1)) = (range(0), range(1));
                    for y in y0 as i64..=y1.min(side as i64 - 1) {
                        for x in x0 as i64..=x1.min(side as i64 - 1) {
                            let (fx, fy) = (x as f32, y as f32);
                            let w0 = ((p[1][0] - fx) * (p[2][1] - fy)
                                - (p[1][1] - fy) * (p[2][0] - fx))
                                / twice;
                            let w1 = ((p[2][0] - fx) * (p[0][1] - fy)
                                - (p[2][1] - fy) * (p[0][0] - fx))
                                / twice;
                            let w2 = 1.0 - w0 - w1;
                            if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                                continue;
                            }
                            count[i].0 += 1;
                            let depth = w0 * p[0][2] + w1 * p[1][2] + w2 * p[2][2];
                            let at = &mut nearest[y as usize * side + x as usize];
                            if depth < at.0 {
                                *at = (depth, i as u32);
                            }
                        }
                    }
                }
            }
            for &(_, i) in nearest.iter().filter(|n| n.1 != u32::MAX) {
                count[i as usize].1 += 1;
            }
            count
        })
        .collect();
    (0..parts.len())
        .map(|i| {
            let (all, front) = counts.iter().fold((0u64, 0u64), |s, c| {
                (s.0 + u64::from(c[i].0), s.1 + u64::from(c[i].1))
            });
            if all == 0 {
                1.0
            } else {
                (front as f32 / all as f32).clamp(LEAST_SHOWN, 1.0)
            }
        })
        .collect()
}

/// The first size from which `accepted` holds at every larger one; `None` when it fails at the largest.
pub fn from_size(curve: &[At], accepted: impl Fn(&Coverage) -> bool) -> Option<At> {
    let failed = curve.iter().rposition(|a| !accepted(&a.coverage));
    curve.get(failed.map_or(0, |i| i + 1)).copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acceptance::Acceptance;
    use crate::fidelity::Vertex;

    fn quads(at: &[(V3, f32)]) -> Proto {
        let mut p = Proto::default();
        for &(c, half) in at {
            let base = p.verts.len() as u32;
            for (x, y) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                p.verts.push(Vertex {
                    p: [c[0] + x * half, c[1] + y * half, c[2] + 0.3 * x * half],
                    ..Vertex::default()
                });
            }
            p.tris
                .extend([[base, base + 1, base + 2], [base, base + 2, base + 3]]);
        }
        p.tri_material = vec![0; p.tris.len()];
        p
    }

    fn cloud(n: usize, half: f32, shift: f32) -> Proto {
        quads(
            &(0..n)
                .map(|i| {
                    let t = i as f32;
                    (
                        [
                            (t * 0.618).fract() + shift,
                            (t * 0.381).fract(),
                            (t * 0.237).fract(),
                        ],
                        half,
                    )
                })
                .collect::<Vec<_>>(),
        )
    }

    /// The form itself passes from the finest pixel on; one moved by some distance passes only
    /// where a quarter pixel is about that far; one of another size never does.
    #[test]
    fn a_form_passes_from_where_its_move_is_a_quarter_pixel() {
        let full = cloud(60, 0.04, 0.0);
        let r = Reference::of(&full).unwrap();
        let ok = |c: &Coverage| c.accepted(&Acceptance::DEFAULT) && c.area_within(0.03);
        let same = r.curve(&full);
        assert!(same.iter().all(|a| (a.coverage.iou - 1.0).abs() < 1e-9
            && (a.coverage.area - 1.0).abs() < 1e-9
            && a.coverage.floor < 1.0));
        assert_eq!(from_size(&same, ok).unwrap().pixel, r.finest().unwrap());
        for form in [cloud(60, 0.04, 0.01), cloud(60, 0.05, 0.0), full.clone()] {
            let (curve, (nearest, largest)) = (r.curve(&form), r.nearest(&form, ok));
            assert_eq!(
                nearest.map(|a| a.pixel),
                from_size(&curve, ok).map(|a| a.pixel)
            );
            assert_eq!(largest.map(|a| a.pixel), curve.last().map(|a| a.pixel));
        }
        assert!(same.windows(2).all(|w| w[1].pixel > w[0].pixel));
        for by in [0.005f32, 0.01, 0.02] {
            let at = from_size(&r.curve(&cloud(60, 0.04, by)), ok)
                .expect("passes somewhere")
                .pixel;
            assert!(at > 1.5 * by && at < 8.0 * by, "moved {by}: from {at}");
        }
        assert!(from_size(&r.curve(&cloud(60, 0.05, 0.0)), ok).is_none());
        assert!((r.areas(&cloud(60, 0.04, 0.01)).0 - 1.0).abs() < 0.01);
        assert!(Reference::of(&Proto::default()).is_none());
    }

    /// Below the ladder's end a failure at a coarse size hides every finer pass.
    #[test]
    fn it_must_hold_at_every_larger_size() {
        let at = |iou: f64, pixel: f32| At {
            pixel,
            coverage: Coverage {
                iou,
                floor: 0.5,
                area: 1.0,
            },
        };
        let ok = |c: &Coverage| c.iou >= c.floor;
        assert_eq!(
            from_size(&[at(0.6, 1.0), at(0.4, 2.0), at(0.6, 3.0)], ok)
                .unwrap()
                .pixel,
            3.0
        );
        assert!(from_size(&[at(0.6, 1.0), at(0.4, 2.0)], ok).is_none());
        assert!(from_size(&[], ok).is_none());
    }
}
