//! The coarser forms a piece may take, before any is judged ([`crate::cook`] judges them on their
//! picture and keeps the ones worth their place).
//!
//! - Every piece: its simplified levels ([`crate::levels::build_levels`]), on its own vertices,
//!   drawn grown (foliage) or widened (a tube) back to its area.
//! - Foliage: outline levels of two to six triangles ([`crate::leaf::outlines`]).
//! - A tube: tubes re-meshed around its curve ([`crate::skeleton`]), down to three sides and one
//!   stretch, where the simplifier stalls at a few hundred triangles or loses the tube.
//!
//! The last two bring vertices of their own and already have the piece's area.

use crate::cook::PieceShape;
use crate::fidelity::{Proto, Vertex};
use crate::leaf::{area_and_middle, axes, outlines};
use crate::levels::build_levels;
use crate::skeleton::{curves, tube, TubeShape};

/// A form of a piece: triangles over the piece's vertices followed by `own`.
#[derive(Clone, Debug)]
pub(crate) struct Form {
    pub tris: Vec<[u32; 3]>,
    pub tri_material: Vec<u32>,
    pub own: Vec<Vertex>,
    pub grow: f32,
    pub widen: f32,
    /// The farthest its surface is off by the simplifier's account, as drawn.
    pub moved: f32,
}

/// Every coarser form of `p` (`leafy`: it holds foliage; `sheet`: it is foliage alone).
pub(crate) fn forms(p: &Proto, shape: &PieceShape, leafy: bool, sheet: bool) -> Vec<Form> {
    let area = area_and_middle(p).0;
    let reach = p
        .verts
        .iter()
        .map(|v| crate::skeleton::dist(v.p, shape.centre))
        .fold(0.0, f32::max);
    let own_area = |tris: &[[u32; 3]]| {
        area_and_middle(&Proto {
            verts: p.verts.clone(),
            tris: tris.to_vec(),
            tri_material: Vec::new(),
        })
        .0
    };
    let mut out: Vec<Form> = build_levels(p)
        .into_iter()
        .skip(1)
        .map(|l| {
            let (grow, widen) = if leafy {
                (l.grow, 1.0)
            } else if shape.tube_radius > 0.0 {
                (1.0, (area / own_area(&l.tris).max(1e-30)).clamp(1.0, 4.0))
            } else {
                (1.0, 1.0)
            };
            // Growth and widening move the surface too.
            let moved = l
                .error
                .max((grow - 1.0).abs() * reach)
                .max(shape.offset_radius * (widen - 1.0).abs());
            Form {
                tris: l.tris,
                tri_material: l.tri_material,
                own: Vec::new(),
                grow,
                widen,
                moved,
            }
        })
        .collect();
    let first = p.verts.len() as u32;
    let mut add = |made: Proto| {
        let (a, middle) = area_and_middle(&made);
        if a <= 0.0 || made.tris.len() >= p.tris.len() {
            return;
        }
        // What is left of the area's difference (an outline's straight edges, a bent tube's joints).
        let grow = if sheet { (area / a).sqrt() } else { 1.0 };
        let own = made
            .verts
            .iter()
            .map(|v| Vertex {
                p: std::array::from_fn(|k| middle[k] + (v.p[k] - middle[k]) * grow),
                ..*v
            })
            .collect();
        out.push(Form {
            tris: made.tris.iter().map(|t| t.map(|i| i + first)).collect(),
            tri_material: made.tri_material,
            own,
            grow: 1.0,
            widen: 1.0,
            moved: f32::INFINITY,
        });
    };
    if sheet {
        if let Some(axes) = axes(p) {
            outlines(p, &axes).into_iter().for_each(&mut add);
        }
    } else if shape.tube_radius > 0.0 {
        if let Some(curves) = curves(p) {
            let mut last = usize::MAX;
            let mut tolerance = 0.05 * shape.tube_radius;
            while tolerance < 2.0 * reach {
                let mut made = Proto::default();
                for c in &curves {
                    tube(
                        &mut made,
                        c,
                        &TubeShape {
                            tolerance,
                            widen: 1.0,
                            pointed: false,
                        },
                    );
                }
                if !made.tris.is_empty() && made.tris.len() < last {
                    last = made.tris.len();
                    add(made);
                }
                tolerance *= 1.4;
            }
        }
    }
    out
}
