//! Levels made of cells and triangles together.
//!
//! What is wider than a cell has an outline a cell cannot hold: a trunk drawn as cells is a row of
//! blocks. [`Kind::Hybrid`] keeps it as triangles (the wide stretches of the bark's curves, meshed as
//! tubes, [`crate::skeleton`]) and makes cells of the rest, the leaves and the twigs thinner than a
//! cell. [`Kind::Cells`] makes cells of everything.
//!
//! A form fills its cells unevenly, a cell is even: the cells' depths are scaled by the one factor
//! that gives them the form's covered area, over all directions ([`Reference::curve_of_depths`]).

use crate::coarse::append_placed;
use crate::cook::{components, sub_proto};
use crate::fidelity::{Material, Placement, Proto};
use crate::picture::Reference;
use crate::skeleton::{curves, dist, tube, Curve, Node, TubeShape};

use super::Voxels;

/// How far what stays triangles may be off, in cells.
const BEND: f32 = 0.25;
/// How far the twigs that become cells may be off before they do, in cells: under a cell's samples.
const FINE: f32 = 1.0 / 32.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Cells,
    Hybrid,
}

#[derive(Clone, Debug)]
pub struct Level {
    pub cells: Voxels,
    pub solid: Proto,
}

impl Level {
    /// Cells and triangles drawn.
    pub fn pieces(&self) -> usize {
        self.cells.cells.len() + self.solid.tris.len()
    }
}

/// Bark that is no curve: its smallest side, and its levels with how far each is off.
struct Lump {
    thin: f32,
    levels: Vec<(f32, Proto)>,
}

/// A form taken apart into what may become cells and what may stay triangles.
pub struct Parts<'a> {
    form: &'a Proto,
    materials: &'a [Material],
    foliage: &'a [bool],
    leaves: Proto,
    curves: Vec<Curve>,
    lumps: Vec<Lump>,
    extent: f32,
}

fn sides(p: &Proto) -> [f32; 3] {
    std::array::from_fn(|k| {
        let on = || p.verts.iter().map(|v| v.p[k]);
        (on().fold(f32::MIN, f32::max) - on().fold(f32::MAX, f32::min)).max(0.0)
    })
}

/// The stretches of `c` at least as wide as `cell` and those that are not, in order, each with its
/// share of the area.
fn runs(c: &Curve, cell: f32) -> Vec<(Curve, bool)> {
    let cone = |w: &[Node]| (w[0].r + w[1].r) * dist(w[0].p, w[1].p);
    let total: f32 = c.nodes.windows(2).map(cone).sum();
    let mut out: Vec<(Curve, bool)> = Vec::new();
    for w in c.nodes.windows(2).filter(|_| total > 0.0) {
        let (wide, area) = (w[0].r + w[1].r >= cell, c.area * cone(w) / total);
        match out.last_mut() {
            Some((run, was)) if *was == wide => {
                run.nodes.push(w[1]);
                run.area += area;
            }
            _ => out.push((Curve { nodes: w.to_vec(), area, material: c.material }, wide)),
        }
    }
    out
}

impl<'a> Parts<'a> {
    /// `foliage[m]`: whether material `m` is foliage.
    pub fn of(form: &'a Proto, materials: &'a [Material], foliage: &'a [bool]) -> Self {
        let (leafy, woody): (Vec<usize>, Vec<usize>) = (0..form.tris.len()).partition(|&i| foliage.get(form.tri_material[i] as usize).copied().unwrap_or(false));
        let bark = sub_proto(form, &woody);
        let (mut found, mut lumps) = (Vec::new(), Vec::new());
        for piece in components(&bark) {
            let piece = sub_proto(&bark, &piece);
            match curves(&piece) {
                Some(c) => found.extend(c),
                None => {
                    let thin = sides(&piece).into_iter().fold(f32::MAX, f32::min);
                    let mut levels: Vec<(f32, Proto)> = crate::leaf::levels(&piece, false).into_iter().map(|l| (l.error, l.proto)).collect();
                    if levels.is_empty() {
                        levels.push((0.0, piece));
                    }
                    lumps.push(Lump { thin, levels });
                }
            }
        }
        let extent = sides(form).into_iter().fold(0.0, f32::max);
        Self { form, materials, foliage, leaves: sub_proto(form, &leafy), curves: found, lumps, extent }
    }

    /// What becomes cells and what stays triangles at this cell size.
    fn split(&self, kind: Kind, cell: f32) -> (Proto, Proto) {
        if kind == Kind::Cells {
            return (self.form.clone(), Proto::default());
        }
        let (mut small, mut solid) = (self.leaves.clone(), Proto::default());
        for c in &self.curves {
            let runs = runs(c, cell);
            for (i, (run, wide)) in runs.iter().enumerate() {
                // Only a curve's own end may be a point: a stretch goes on in cells at its full width.
                let (to, tolerance, pointed) = if *wide { (&mut solid, BEND, i + 1 == runs.len()) } else { (&mut small, FINE, false) };
                tube(to, run, &TubeShape { tolerance: tolerance * cell, widen: 1.0, pointed });
            }
        }
        for l in &self.lumps {
            let (to, most) = if l.thin >= cell { (&mut solid, BEND * cell) } else { (&mut small, FINE * cell) };
            if let Some((_, level)) = l.levels.iter().rev().find(|(error, _)| *error <= most).or(l.levels.first()) {
                append_placed(to, level, &Placement::IDENTITY);
            }
        }
        (small, solid)
    }

    /// The smallest cell, `finest` at least, at which the level holds at most `most` pieces (the
    /// form's own extent when none does).
    pub fn cell(&self, kind: Kind, most: usize, finest: f32) -> f32 {
        let fits = |cell: f32| {
            let (small, solid) = self.split(kind, cell);
            Voxels::of(&small, cell).cells.len() + solid.tris.len() <= most
        };
        // From the coarsest down: a try costs as many samples as it makes cells, so none is made that
        // is much finer than what fits.
        let (mut under, mut over) = (finest, self.extent.max(finest));
        while over > finest {
            let next = (0.5 * over).max(finest);
            if !fits(next) {
                under = next;
                break;
            }
            over = next;
        }
        if over <= finest {
            return finest;
        }
        for _ in 0..6 {
            let mid = (under * over).sqrt();
            if fits(mid) { over = mid } else { under = mid }
        }
        over
    }

    pub fn level(&self, kind: Kind, cell: f32) -> Level {
        let (small, solid) = self.split(kind, cell);
        let mut cells = Voxels::seen(&small, self.materials, self.foliage, cell);
        if let Some(form) = Reference::of_piece(&small, 0.5 * cell) {
            let (gain, _) = form.curve_of_depths(|view, sample, columns, rows| cells.depths(view, sample, columns, rows));
            cells.cells.iter_mut().for_each(|c| c.depth = c.depth.map(|d| d * gain));
        }
        Level { cells, solid }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fidelity::Vertex;

    /// A limb that tapers from 0.2 to nothing over a length of 4, with a row of small leaves.
    fn branch() -> Proto {
        let (rings, round) = (80u32, 12u32);
        let mut p = Proto::default();
        for i in 0..=rings {
            let t = i as f32 / rings as f32;
            for k in 0..round {
                let (s, c) = (k as f32 / round as f32 * std::f32::consts::TAU).sin_cos();
                let r = 0.1 * (1.0 - t) + 1e-3;
                p.verts.push(Vertex { p: [4.0 * t, r * c, r * s], n: [0.0, c, s], uv: [0.0, t] });
            }
        }
        for i in 0..rings {
            for k in 0..round {
                let (a, b) = (i * round + k, i * round + (k + 1) % round);
                p.tris.extend([[a, b, b + round], [a, b + round, a + round]]);
                p.tri_material.extend([0; 2]);
            }
        }
        for i in 0..200 {
            let (x, base) = (0.02 * i as f32, p.verts.len() as u32);
            for q in [[x, 0.3, 0.0], [x + 0.015, 0.3, 0.0], [x, 0.33, 0.01]] {
                p.verts.push(Vertex { p: q, n: [0.0, 0.0, 1.0], uv: [0.0; 2] });
            }
            p.tris.push([base, base + 1, base + 2]);
            p.tri_material.push(1);
        }
        p
    }

    #[test]
    fn wide_bark_stays_triangles_and_the_rest_becomes_cells() {
        let (form, materials) = (branch(), vec![Material::default(); 2]);
        let parts = Parts::of(&form, &materials, &[false, true]);
        let level = parts.level(Kind::Hybrid, 0.1);
        let end = level.solid.verts.iter().map(|v| v.p[0]).fold(0.0, f32::max);
        assert!((1.5..2.5).contains(&end), "the limb is a cell wide half way along: {end}");
        assert!(level.solid.tri_material.iter().all(|&m| m == 0));
        let leafy = level.cells.looks.iter().filter(|l| l.leafy > 0.99).count();
        let woody = level.cells.looks.iter().filter(|l| l.leafy < 0.01).count();
        assert!(leafy > 20 && woody > 10, "{leafy} {woody}");
        assert!(parts.level(Kind::Cells, 0.1).solid.tris.is_empty());
    }

    #[test]
    fn a_level_holds_no_more_than_it_may() {
        let (form, materials) = (branch(), vec![Material::default(); 2]);
        let parts = Parts::of(&form, &materials, &[false, true]);
        for kind in [Kind::Cells, Kind::Hybrid] {
            let cell = parts.cell(kind, 150, 1e-2);
            let n = parts.level(kind, cell).pieces();
            assert!(n <= 150 && n > 50, "{kind:?}: {n} at {cell}");
        }
    }
}
