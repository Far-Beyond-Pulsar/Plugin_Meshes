//! A form as grid cells that each block a share of the light through them: what a merged level can
//! be where leaves and twigs are smaller than a pixel.
//!
//! A cell holds how much of its face the form covers seen along each axis ([`Voxel::depth`], as
//! optical depth). Along any direction `d` the cell's optical depth over its side is the sum of
//! `depth[k] * |d[k]|`, and a ray crossing part of the cell meets its share by length, so
//! neighbouring cells add up with neither gaps nor double cover. A triangle level must turn a
//! dropped leaf's area into a larger leaf elsewhere; a cell keeps the area where it was.

use std::collections::BTreeMap;

use crate::fidelity::V3;
use crate::picture::Triangles;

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
}

impl Voxels {
    pub fn of(form: &dyn Triangles, cell: f32) -> Self {
        let mut origin = [f32::MAX; 3];
        form.each(&mut |t| t.iter().for_each(|p| (0..3).for_each(|k| origin[k] = origin[k].min(p[k]))));
        let mut faces: BTreeMap<[i32; 3], [u64; 3]> = BTreeMap::new();
        let fine = cell / SAMPLES as f32;
        form.each(&mut |t| {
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
                        faces.entry(at).or_default()[axis] |= 1u64 << (y.rem_euclid(SAMPLES) * SAMPLES + x.rem_euclid(SAMPLES));
                    }
                }
            }
        });
        let depth = |bits: u64| -(1.0 - (bits.count_ones() as f32 / 64.0).min(FULL)).ln();
        Self { cell, origin, cells: faces.into_iter().map(|(at, f)| Voxel { at, depth: f.map(depth) }).collect() }
    }

    /// The optical depth met by the ray through every sample of an image (`columns` x `rows` samples
    /// `sample` apart from `corner`, on the axes `u` and `v`).
    pub fn depths(&self, (u, v, corner): (V3, V3, [f32; 2]), sample: f32, columns: usize, rows: usize) -> Vec<f32> {
        let d = crate::skeleton::cross(u, v);
        let mut out = vec![0f32; columns * rows];
        let half: [f32; 2] = [u, v].map(|a| 0.5 * self.cell * a.iter().map(|x| x.abs()).sum::<f32>());
        for c in &self.cells {
            let middle: V3 = std::array::from_fn(|k| self.origin[k] + (c.at[k] as f32 + 0.5) * self.cell);
            let on = |a: V3| (0..3).map(|k| middle[k] * a[k]).sum::<f32>();
            let m = [on(u) - corner[0], on(v) - corner[1]];
            let through: f32 = (0..3).map(|k| c.depth[k] * d[k].abs()).sum::<f32>() / self.cell;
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
    use crate::fidelity::{Proto, Vertex};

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
}
