//! A form as grid cells that each block a share of the light through them: what a merged level can
//! be where leaves and twigs are smaller than a pixel.
//!
//! A cell holds how much of its face the form covers seen along each axis ([`Voxel::depth`], as
//! optical depth). Along any direction a cell with a [`Look`] stops light by the area of its
//! surfaces seen from there ([`Voxels::depth_along`]), and a ray crossing part of the cell meets
//! its share by length. A triangle level must turn a dropped leaf's area into a larger leaf
//! elsewhere; a cell keeps the area where it was.
//!
//! What a cell looks like is its [`Look`] ([`look`]). [`hybrid`] makes levels of cells and
//! triangles together, [`draw`] draws them, [`score`] says how far a picture's local contrast is off.

pub mod draw;
pub mod hybrid;
pub mod look;
pub mod score;

use std::collections::BTreeMap;

use crate::fidelity::{Material, Proto, V3};
use crate::picture::Triangles;
use crate::skeleton::{cross, dot, sub, unit};
use look::{outer, own_axes, Look};

/// Samples along a cell's side; a face's samples are the bits of a `u64`.
const SAMPLES: i32 = 8;
/// The most of a face that counts as covered: half a sample short of all of it.
const FULL: f32 = 63.5 / 64.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Voxel {
    pub at: [i32; 3],
    /// Optical depth over the cell's side, seen along each axis.
    pub depth: [f32; 3],
}

#[derive(Clone, Debug)]
pub struct Voxels {
    /// A cell's side.
    pub cell: f32,
    /// The corner of cell (0, 0, 0).
    pub origin: V3,
    pub cells: Vec<Voxel>,
    /// One a cell; empty for cells made from positions alone ([`Voxels::of`]).
    pub looks: Vec<Look>,
}

/// A sample of a triangle on one face grid.
struct Sample {
    at: [i32; 3],
    axis: usize,
    /// Its bit among the face's.
    bit: u32,
    /// The corners' weights.
    weights: [f32; 3],
}

/// Every sample a triangle covers, seen along each axis in turn.
fn sampled(t: &[V3; 3], origin: V3, cell: f32, to: &mut impl FnMut(Sample)) {
    let fine = cell / SAMPLES as f32;
    for axis in 0..3 {
        let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
        // Samples lie at whole numbers.
        let p = t.map(|q| [(q[b] - origin[b]) / fine - 0.5, (q[c] - origin[c]) / fine - 0.5, (q[axis] - origin[axis]) / cell]);
        let twice = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]);
        if twice.abs() < 1e-9 {
            continue;
        }
        let range = |k: usize| (p.iter().map(|q| q[k]).fold(f32::MAX, f32::min).ceil() as i32, p.iter().map(|q| q[k]).fold(f32::MIN, f32::max).floor() as i32);
        let ((x0, x1), (y0, y1)) = (range(0), range(1));
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (fx, fy) = (x as f32, y as f32);
                let w0 = ((p[1][0] - fx) * (p[2][1] - fy) - (p[1][1] - fy) * (p[2][0] - fx)) / twice;
                let w1 = ((p[2][0] - fx) * (p[0][1] - fy) - (p[2][1] - fy) * (p[0][0] - fx)) / twice;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let mut at = [0; 3];
                at[axis] = (w0 * p[0][2] + w1 * p[1][2] + w2 * p[2][2]).floor() as i32;
                at[b] = x.div_euclid(SAMPLES);
                at[c] = y.div_euclid(SAMPLES);
                to(Sample { at, axis, bit: (y.rem_euclid(SAMPLES) * SAMPLES + x.rem_euclid(SAMPLES)) as u32, weights: [w0, w1, w2] });
            }
        }
    }
}

fn depth(bits: u64) -> f32 {
    -(1.0 - (bits.count_ones() as f32 / 64.0).min(FULL)).ln()
}

/// Every sample of `form` that `materials` draw: where, the area it stands for (in samples), its
/// shading normal, its albedo, and whether it is foliage.
fn drawn(form: &Proto, materials: &[Material], foliage: &[bool], origin: V3, cell: f32, to: &mut impl FnMut(Sample, f32, V3, V3, bool)) {
    for (t, &m) in form.tris.iter().zip(&form.tri_material) {
        let v = t.map(|i| form.verts[i as usize]);
        let Some(flat) = unit(cross(sub(v[1].p, v[0].p), sub(v[2].p, v[0].p))) else { continue };
        // A surface is sampled along each axis as often as it faces it.
        let area = 1.0 / flat.iter().map(|x| x.abs()).sum::<f32>();
        let (material, leafy) = (materials.get(m as usize), foliage.get(m as usize).copied().unwrap_or(false));
        sampled(&v.map(|v| v.p), origin, cell, &mut |s| {
            let mean = |of: [f32; 3]| of.iter().zip(s.weights).map(|(x, w)| x * w).sum::<f32>();
            let (mut albedo, tint) = ([1.0f32; 3], material.map_or([0.5; 3], |m| m.tint));
            if let Some(texture) = material.and_then(|m| m.albedo.as_ref()) {
                let [r, g, b, a] = texture.sample([mean(v.map(|v| v.uv[0])), mean(v.map(|v| v.uv[1]))]);
                if material.and_then(|m| m.alpha_cutoff).is_some_and(|cutoff| a < cutoff) {
                    return;
                }
                albedo = [r, g, b];
            }
            let n = unit(std::array::from_fn(|k| mean(v.map(|v| v.n[k])))).unwrap_or(flat);
            to(s, area, n, std::array::from_fn(|k| albedo[k] * tint[k]), leafy);
        });
    }
}

/// What the samples of a form say about one cell.
#[derive(Default)]
struct Gathered {
    faces: [u64; 3],
    /// Surface area, in samples.
    area: f32,
    leafy: f32,
    albedo: V3,
    /// Normals' outer products, then the axes read from them and the area seen along each.
    second: [f32; 6],
    axes: [V3; 3],
    across: V3,
}

impl Voxels {
    pub fn of(form: &dyn Triangles, cell: f32) -> Self {
        let mut origin = [f32::MAX; 3];
        form.each(&mut |t| t.iter().for_each(|p| (0..3).for_each(|k| origin[k] = origin[k].min(p[k]))));
        let mut faces: BTreeMap<[i32; 3], [u64; 3]> = BTreeMap::new();
        form.each(&mut |t| sampled(&t, origin, cell, &mut |s| faces.entry(s.at).or_default()[s.axis] |= 1u64 << s.bit));
        Self { cell, origin, cells: faces.into_iter().map(|(at, f)| Voxel { at, depth: f.map(depth) }).collect(), looks: Vec::new() }
    }

    /// [`Self::of`] with each cell's [`Look`], what `materials` cut out left out. `foliage[m]`:
    /// whether material `m` is foliage.
    pub fn seen(form: &Proto, materials: &[Material], foliage: &[bool], cell: f32) -> Self {
        let mut origin = [f32::MAX; 3];
        form.each(&mut |t| t.iter().for_each(|p| (0..3).for_each(|k| origin[k] = origin[k].min(p[k]))));
        let mut cells: BTreeMap<[i32; 3], Gathered> = BTreeMap::new();
        drawn(form, materials, foliage, origin, cell, &mut |s, area, n, albedo, leafy| {
            let c = cells.entry(s.at).or_default();
            c.faces[s.axis] |= 1u64 << s.bit;
            c.area += area;
            c.leafy += if leafy { area } else { 0.0 };
            c.albedo = std::array::from_fn(|k| c.albedo[k] + area * albedo[k]);
            c.second = std::array::from_fn(|k| c.second[k] + area * outer(n)[k]);
        });
        cells.values_mut().for_each(|c| c.axes = own_axes(c.second.map(|x| x / c.area)));
        drawn(form, materials, foliage, origin, cell, &mut |s, area, n, _, _| {
            if let Some(c) = cells.get_mut(&s.at) {
                c.across = std::array::from_fn(|k| c.across[k] + area * dot(n, c.axes[k]).abs());
            }
        });
        let looks = cells.values().map(|c| Look::new(c.albedo.map(|x| x / c.area), c.leafy / c.area, c.axes, c.across.map(|x| x / c.area))).collect();
        Self { cell, origin, cells: cells.into_iter().map(|(at, c)| Voxel { at, depth: c.faces.map(depth) }).collect(), looks }
    }

    /// The optical depth met by the ray through every sample of an image (`columns` x `rows` samples
    /// `sample` apart from `corner`, on the axes `u` and `v`).
    /// The optical depth over its side of cell `i` along `d`, of any length (the result scales
    /// with it).
    ///
    /// With a [`Look`], it follows the area seen along `d`, `sqrt(d . S d)` of the normals'
    /// ellipsoid, scaled so the three axes together hold what was measured on the faces. Adding
    /// the axes' depths by `|d[k]|` instead (all that cells without a look have) counts a slanted
    /// view up to 1.7 times over.
    pub fn depth_along(&self, i: usize, d: V3) -> f32 {
        let depth = self.cells[i].depth;
        let Some(look) = self.looks.get(i) else {
            return (0..3).map(|k| depth[k] * d[k].abs()).sum();
        };
        let s = &look.normals;
        let seen = s[0] * d[0] * d[0] + s[1] * d[1] * d[1] + s[2] * d[2] * d[2] + 2.0 * (s[3] * d[0] * d[1] + s[4] * d[1] * d[2] + s[5] * d[2] * d[0]);
        let axes = s[0].sqrt() + s[1].sqrt() + s[2].sqrt();
        depth.iter().sum::<f32>() * seen.max(0.0).sqrt() / axes
    }

    pub fn depths(&self, (u, v, corner): (V3, V3, [f32; 2]), sample: f32, columns: usize, rows: usize) -> Vec<f32> {
        let d = cross(u, v);
        let mut out = vec![0f32; columns * rows];
        let half: [f32; 2] = [u, v].map(|a| 0.5 * self.cell * a.iter().map(|x| x.abs()).sum::<f32>());
        for (i, c) in self.cells.iter().enumerate() {
            let middle: V3 = std::array::from_fn(|k| self.origin[k] + (c.at[k] as f32 + 0.5) * self.cell);
            let on = |a: V3| (0..3).map(|k| middle[k] * a[k]).sum::<f32>();
            let m = [on(u) - corner[0], on(v) - corner[1]];
            let through = self.depth_along(i, d) / self.cell;
            let span = |k: usize, n: usize| (((m[k] - half[k]) / sample - 0.5).ceil().max(0.0) as usize, (((m[k] + half[k]) / sample - 0.5).floor() + 1.0).clamp(0.0, n as f32) as usize);
            let ((x0, x1), (y0, y1)) = (span(0, columns), span(1, rows));
            for y in y0..y1 {
                for x in x0..x1 {
                    let s = [(x as f32 + 0.5) * sample - m[0], (y as f32 + 0.5) * sample - m[1]];
                    let (mut from, mut to) = (f32::NEG_INFINITY, f32::INFINITY);
                    for k in 0..3 {
                        let o = s[0] * u[k] + s[1] * v[k];
                        if d[k].abs() < 1e-6 {
                            if o.abs() > 0.5 * self.cell {
                                to = f32::NEG_INFINITY;
                            }
                            continue;
                        }
                        let (a, b) = ((-0.5 * self.cell - o) / d[k], (0.5 * self.cell - o) / d[k]);
                        from = from.max(a.min(b));
                        to = to.min(a.max(b));
                    }
                    if to > from {
                        out[y * columns + x] += through * (to - from);
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fidelity::Vertex;

    /// A square facing z covers half of a cell's face: half the light is stopped along z, none along
    /// x or y, and the rays through the cell agree.
    #[test]
    fn a_cell_blocks_what_its_form_covers() {
        let mut p = Proto::default();
        for q in [[0.0, 0.0, 0.5], [1.0, 0.0, 0.5], [1.0, 0.5, 0.5], [0.0, 0.5, 0.5], [0.0, 0.0, 0.0]] {
            p.verts.push(Vertex { p: q, ..Vertex::default() });
        }
        p.tris = vec![[0, 1, 2], [0, 2, 3], [4, 4, 4]];
        p.tri_material = vec![0; 3];
        let v = Voxels::of(&p, 1.0);
        assert_eq!(v.cells.len(), 1);
        let kept = |d: f32| (-d).exp();
        assert!((kept(v.cells[0].depth[2]) - 0.5).abs() < 0.01 && v.cells[0].depth[0] == 0.0 && v.cells[0].depth[1] == 0.0);
        let image = v.depths(([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0; 2]), 0.25, 4, 4);
        assert!(image.iter().all(|&d| (kept(d) - 0.5).abs() < 0.01), "{image:?}");
    }

    /// A cell of one slanted surface stops light by the area seen: seen edge on, next to nothing.
    #[test]
    fn a_slanted_surface_is_seen_by_its_area() {
        let mut p = Proto::default();
        for q in [[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]] {
            p.verts.push(Vertex { p: q, n: [-0.707, 0.0, 0.707], uv: [0.0; 2] });
        }
        p.tris = vec![[0, 1, 2], [0, 2, 3]];
        p.tri_material = vec![0; 2];
        let v = Voxels::seen(&p, &[Material::default()], &[true], 1.01);
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let (on, across) = (v.depth_along(0, [-h, 0.0, h]), v.depth_along(0, [h, 0.0, h]));
        assert!(across < 0.1 * on, "{across} {on}");
    }
}
