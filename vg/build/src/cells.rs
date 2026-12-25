//! Coarse levels of what is made of loose pieces, as volume cells.
//!
//! A leaf far away is smaller than a pixel. Simplified as triangles, a crown keeps a few
//! triangles a leaf until leaves go missing, and ends as some huge triangles. A *cell* stands
//! for whatever leaves are inside a cube of space: a point of one of them, picked at random by
//! area (its position's mean, its normal, its uv), and how much of the cube's face they cover.
//! It is drawn as a square of the cube's size, each pixel of it or not by that cover, so that
//! many cells behind each other are as dense as the leaves were.
//!
//! The error of a level is its cell size: measured against trees at 15 to 500 pixels, cells of
//! a size look as far from the whole tree as triangles simplified to that error do. So a mesh
//! goes on in cells from the level on where they are fewer ([`start`]), and never goes back.
//!
//! One leaf in a cube stands for all of them, so neighbouring cells differ as leaves do, and
//! their mean is the crown's; a mean of normals or colours in each cell would be neither.
//!
//! Leaves are not spread at random: they cover each other within a twig more than behind it.
//! Taken as independent, cells are too dense, so all of a level's covers are thinned by the one
//! exponent with which its cells hide as much as the leaves do, seen from all around ([`thinning`]).

use std::collections::HashMap;

use helio_vg_format::{VertexAttr, CLUSTER_MAX_TRIS};
use rayon::prelude::*;

use crate::dag::ClusterNode;
use crate::math::*;
use crate::mesh::VertexStore;

/// Cells of a level are this much larger than the last's: about half as many.
pub(crate) const GROWTH: f32 = std::f32::consts::SQRT_2;
/// A mesh of so many cells across is as coarse as it gets: it covers a few pixels.
const FEWEST_ACROSS: f32 = 4.0;
/// Points each way over a cube's face at which its cover is taken: as many as a word has bits.
const POINTS: i32 = 8;

/// What makes a cluster one of cells.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cells {
    /// Edge of a cell's cube.
    pub size: f32,
    /// How far uv0 goes over a unit of the surface.
    pub uv_density: f32,
}

/// The original surface, whose cells are taken.
pub(crate) struct Source<'a> {
    pub vs: &'a VertexStore,
    pub tris: &'a [[u32; 3]],
    pub material: &'a [u16],
    pub attr: &'a (dyn Fn(u32) -> Option<VertexAttr> + Sync),
}

impl Source<'_> {
    fn corners(&self, t: u32) -> [V3; 3] {
        self.tris[t as usize].map(|v| self.vs.pos[v as usize])
    }
}

type Cube = [i32; 3];

fn cube_of(p: V3, size: f32) -> Cube {
    p.map(|x| (x / size).floor() as i32)
}

/// Whether `tris` are mostly loose pieces, the only ones cells are for.
pub(crate) fn loose(vs: &VertexStore, tris: &[[u32; 3]]) -> bool {
    2 * tris.iter().filter(|t| vs.kind(t[0]).small).count() > tris.len()
}

/// The size of cells with which a level of `triangles`, off by `error`, goes on as half as
/// many; `None` while triangles do that with a smaller error (at `limit` cells' size).
pub(crate) fn start(source: &Source, triangles: usize, error: f32, limit: f32) -> Option<f32> {
    let cells = |size: f32| -> usize {
        let mut all: Vec<(u16, Cube)> = (0..source.tris.len() as u32)
            .into_par_iter()
            .map(|t| {
                let p = source.corners(t);
                let middle = scale(add(add(p[0], p[1]), p[2]), 1.0 / 3.0);
                (source.material[t as usize], cube_of(middle, size))
            })
            .collect();
        all.par_sort_unstable();
        all.dedup();
        all.len()
    };
    if error <= 0.0 || cells(limit) * 2 > triangles {
        return None;
    }
    // The smallest, in steps finer than a level.
    let mut size = limit;
    while size * std::f32::consts::FRAC_1_SQRT_2 >= error
        && cells(size * std::f32::consts::FRAC_1_SQRT_2) * 2 <= triangles
    {
        size *= std::f32::consts::FRAC_1_SQRT_2;
    }
    Some(size)
}

/// Whether a mesh `across` large has levels of cells this large.
pub(crate) fn coarsest(size: f32, across: f32) -> bool {
    size * GROWTH * FEWEST_ACROSS > across
}

/// A cube that has some of the surface in it.
pub(crate) struct Cell {
    material: u16,
    cube: Cube,
    /// The points of its face covered, looking along each axis.
    seen: [u64; 3],
    /// Sum and number of the points of the surface looked at.
    sum: [f64; 3],
    points: u32,
    /// The one of them it stands for: triangle and place on it.
    of: (u32, [f32; 3]),
}

impl Cell {
    /// The share of the face its surface covers, the way it covers most: a trunk is as solid
    /// from the side as it is, though nothing of it is seen from above.
    fn cover(&self) -> f32 {
        let most = self.seen.iter().map(|s| s.count_ones()).max().unwrap_or(0);
        most as f32 / (POINTS * POINTS) as f32
    }

    /// Where it is drawn: the middle of the surface in it.
    fn place(&self) -> V3 {
        self.sum.map(|x| (x / f64::from(self.points)) as f32)
    }
}

fn hash(words: [u32; 4]) -> u32 {
    words.iter().fold(0x9e37_79b9u32, |h, &w| {
        let h = (h ^ w).wrapping_mul(0x7feb_352d);
        h ^ (h >> 15)
    })
}

/// The cells of the triangles `refs`, in a fixed order.
pub(crate) fn cells_of(source: &Source, refs: &[u32], size: f32) -> Vec<Cell> {
    let step = size / POINTS as f32;
    let mut found: HashMap<(u16, Cube), Cell> = HashMap::new();
    for &t in refs {
        let p = source.corners(t);
        let material = source.material[t as usize];
        for axis in 0..3 {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let q = p.map(|p| [f64::from(p[u] / step), f64::from(p[v] / step)]);
            let side = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| {
                (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            };
            let area = side(q[0], q[1], q[2]);
            if area.abs() < 1e-9 {
                continue;
            }
            // Points are at the middles of the steps.
            let first = |k: usize| (q[0][k].min(q[1][k]).min(q[2][k]) - 0.5).ceil() as i32;
            let last = |k: usize| (q[0][k].max(q[1][k]).max(q[2][k]) - 0.5).floor() as i32;
            for y in first(1)..=last(1) {
                for x in first(0)..=last(0) {
                    let at = [f64::from(x) + 0.5, f64::from(y) + 0.5];
                    let w = [
                        side(q[1], q[2], at) / area,
                        side(q[2], q[0], at) / area,
                        side(q[0], q[1], at) / area,
                    ];
                    if w.iter().any(|&w| w < 0.0) {
                        continue;
                    }
                    let w = w.map(|w| w as f32);
                    let on: V3 =
                        std::array::from_fn(|k| w[0] * p[0][k] + w[1] * p[1][k] + w[2] * p[2][k]);
                    let mut cube = [0i32; 3];
                    cube[axis] = (on[axis] / size).floor() as i32;
                    cube[u] = x.div_euclid(POINTS);
                    cube[v] = y.div_euclid(POINTS);
                    let cell = found.entry((material, cube)).or_insert(Cell {
                        material,
                        cube,
                        seen: [0; 3],
                        sum: [0.0; 3],
                        points: 0,
                        of: (t, w),
                    });
                    cell.seen[axis] |= 1 << (x.rem_euclid(POINTS) * POINTS + y.rem_euclid(POINTS));
                    for k in 0..3 {
                        cell.sum[k] += f64::from(on[k]);
                    }
                    cell.points += 1;
                    // Each point so far is as likely to be the one.
                    let pick = hash([cube[0] as u32, cube[1] as u32, cube[2] as u32, cell.points]);
                    if pick % cell.points == 0 {
                        cell.of = (t, w);
                    }
                }
            }
        }
    }
    let mut cells: Vec<Cell> = found.into_values().collect();
    cells.sort_unstable_by_key(|c| (c.material, c.cube));
    cells
}

/// The ways a level is looked at to know how much it hides: along the six axes of an
/// icosahedron, so evenly from all around.
fn views() -> [[V3; 2]; 6] {
    let g = 0.5 * (1.0 + 5.0f32.sqrt());
    [
        [0.0, 1.0, g],
        [0.0, 1.0, -g],
        [1.0, g, 0.0],
        [1.0, -g, 0.0],
        [g, 0.0, 1.0],
        [g, 0.0, -1.0],
    ]
    .map(|along| {
        let along = normalize(along);
        let right = normalize(cross(along, [along[1], along[2], along[0]]));
        [right, cross(along, right)]
    })
}

/// A picture of what is hidden, `POINTS` to a cell's size.
struct Picture {
    lo: [f32; 2],
    step: f32,
    size: [usize; 2],
}

impl Picture {
    fn of(bounds: [V3; 2], view: [V3; 2], cell: f32) -> Self {
        let corners = (0..8).map(|i| [0, 1, 2].map(|k| bounds[i >> k & 1][k]));
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for c in corners {
            for k in 0..2 {
                lo[k] = lo[k].min(dot(c, view[k]) - cell);
                hi[k] = hi[k].max(dot(c, view[k]) + cell);
            }
        }
        let step = cell / POINTS as f32;
        Self {
            lo,
            step,
            size: [0, 1].map(|k| ((hi[k] - lo[k]) / step).ceil() as usize + 1),
        }
    }

    fn at(&self, p: V3, view: [V3; 2]) -> [f32; 2] {
        [0, 1].map(|k| (dot(p, view[k]) - self.lo[k]) / self.step)
    }

    /// The points between `lo` and `hi`.
    fn between(&self, lo: [f32; 2], hi: [f32; 2]) -> [std::ops::Range<usize>; 2] {
        [0, 1].map(|k| {
            let end = ((hi[k] - 0.5).floor() as i64 + 1).clamp(0, self.size[k] as i64) as usize;
            ((lo[k] - 0.5).ceil().max(0.0) as usize).min(end)..end
        })
    }
}

/// The exponent `k` for the covers `c` of a level, drawn as `1 - (1 - c)^k`: with it the
/// level's cells hide as much of the mesh's [`views`], summed, as its surface does. A cell that
/// covers all of its face still does.
pub(crate) fn thinning(source: &Source, level: &[&Cell], size: f32) -> f32 {
    /// The logarithm of what a full cell lets through.
    const NOTHING: f32 = -64.0;
    // Of each view, how many points the surface hides, and what the cells let through where
    // there are some, unthinned.
    let seen: Vec<(usize, Vec<f32>)> = views()
        .into_par_iter()
        .map(|view| {
            let picture = Picture::of(source.vs.bounds, view, size);
            let row = picture.size[0];
            let mut hidden = vec![0u64; (row * picture.size[1]).div_ceil(64)];
            for t in 0..source.tris.len() as u32 {
                let q = source.corners(t).map(|p| picture.at(p, view));
                let side = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| {
                    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
                };
                let turned = side(q[0], q[1], q[2]).signum();
                let least = |k: usize| q[0][k].min(q[1][k]).min(q[2][k]);
                let most = |k: usize| q[0][k].max(q[1][k]).max(q[2][k]);
                let [xs, ys] = picture.between([least(0), least(1)], [most(0), most(1)]);
                for y in ys {
                    for x in xs.clone() {
                        let at = [x as f32 + 0.5, y as f32 + 0.5];
                        if (0..3).all(|k| side(q[k], q[(k + 1) % 3], at) * turned >= 0.0) {
                            hidden[(y * row + x) / 64] |= 1 << ((y * row + x) % 64);
                        }
                    }
                }
            }
            let mut through = vec![0.0f32; row * picture.size[1]];
            let reach = 0.5 * POINTS as f32;
            for cell in level {
                let at = picture.at(cell.place(), view);
                let [xs, ys] = picture.between(at.map(|x| x - reach), at.map(|x| x + reach));
                let lets = (1.0 - cell.cover()).ln().max(NOTHING);
                for y in ys {
                    through[y * row..][xs.clone()]
                        .iter_mut()
                        .for_each(|p| *p += lets);
                }
            }
            through.retain(|&p| p < 0.0);
            (
                hidden.iter().map(|w| w.count_ones() as usize).sum(),
                through,
            )
        })
        .collect();
    let hidden: usize = seen.iter().map(|s| s.0).sum();
    let (mut lo, mut hi) = (1.0f32 / 64.0, 8.0f32);
    for _ in 0..12 {
        let k = (lo * hi).sqrt();
        let drawn: f64 = seen
            .iter()
            .map(|s| {
                s.1.iter()
                    .map(|&p| f64::from(1.0 - (k * p).exp()))
                    .sum::<f64>()
            })
            .sum();
        if drawn < hidden as f64 {
            lo = k;
        } else {
            hi = k;
        }
    }
    (lo * hi).sqrt()
}

/// The clusters of a group's cells, and which of its triangles each stands for. The cells
/// become vertices of `vs`.
pub(crate) struct Piece {
    pub material: u32,
    pub tris: Vec<[u32; 3]>,
    pub cells: Cells,
    pub refs: Vec<u32>,
}

/// One cell as a vertex, before it is one.
pub(crate) struct Placed {
    pos: V3,
    record: [u8; helio_vg_format::ATTR_STRIDE as usize],
    piece: u32,
}

/// Cells of one cluster, and the triangles it stands for.
pub(crate) struct Laid {
    material: u16,
    cells: Vec<Placed>,
    uv_density: f32,
    refs: Vec<u32>,
}

/// Puts a group's `cells` into clusters.
pub(crate) fn lay_out(
    source: &Source,
    refs: &[u32],
    cells: &[Cell],
    size: f32,
    thinning: f32,
) -> Vec<Laid> {
    let mut out: Vec<Vec<u32>> = Vec::new();
    let mut waiting: Vec<Vec<u32>> = Vec::new();
    for of_one in (0..cells.len() as u32)
        .collect::<Vec<_>>()
        .chunk_by(|&a, &b| cells[a as usize].material == cells[b as usize].material)
    {
        waiting.push(of_one.to_vec());
    }
    waiting.reverse();
    // Halves along the longest axis, the first of whole clusters.
    while let Some(mut own) = waiting.pop() {
        let full = CLUSTER_MAX_TRIS as usize;
        if own.len() <= full {
            out.push(own);
            continue;
        }
        let span = |axis: usize| {
            let along = || own.iter().map(|&c| cells[c as usize].cube[axis]);
            along().max().unwrap_or(0) - along().min().unwrap_or(0)
        };
        let axis = (0..3).max_by_key(|&a| span(a)).unwrap_or(0);
        own.sort_unstable_by_key(|&c| (cells[c as usize].cube[axis], c));
        let right = own.split_off(own.len().div_ceil(full).div_ceil(2) * full);
        waiting.push(right);
        waiting.push(own);
    }
    // Which cluster has each triangle: the one its middle's cell is in, or the nearest.
    let mut cluster_of: HashMap<(u16, Cube), u32> = HashMap::new();
    for (i, own) in out.iter().enumerate() {
        for &c in own {
            let c = &cells[c as usize];
            cluster_of.insert((c.material, c.cube), i as u32);
        }
    }
    let middles: Vec<V3> = out
        .iter()
        .map(|own| {
            scale(
                own.iter()
                    .fold([0.0; 3], |s, &c| add(s, cells[c as usize].place())),
                1.0 / own.len() as f32,
            )
        })
        .collect();
    let mut stands_for: Vec<Vec<u32>> = vec![Vec::new(); out.len()];
    let mut areas = vec![[0.0f64; 2]; out.len()];
    for &t in refs {
        let p = source.corners(t);
        let material = source.material[t as usize];
        let middle = scale(add(add(p[0], p[1]), p[2]), 1.0 / 3.0);
        let nearest = || {
            (0..out.len() as u32)
                .filter(|&i| cells[out[i as usize][0] as usize].material == material)
                .min_by(|&a, &b| {
                    dist(middles[a as usize], middle).total_cmp(&dist(middles[b as usize], middle))
                })
        };
        // A group whose only cell of a material was missed has no cluster of it: any will do.
        let i = cluster_of
            .get(&(material, cube_of(middle, size)))
            .copied()
            .or_else(nearest)
            .unwrap_or(0) as usize;
        if let Some(own) = stands_for.get_mut(i) {
            own.push(t);
            let uv = source.tris[t as usize].map(|v| (source.attr)(v).map_or([0.0; 2], |a| a.uv0));
            let d = |a: usize| [uv[a][0] - uv[0][0], uv[a][1] - uv[0][1]];
            let (a, b) = (d(1), d(2));
            areas[i][0] += f64::from(length(cross(sub(p[1], p[0]), sub(p[2], p[0]))));
            areas[i][1] += f64::from((a[0] * b[1] - a[1] * b[0]).abs());
        }
    }
    out.into_iter()
        .zip(stands_for)
        .zip(areas)
        .map(|((own, refs), [area, uv_area])| Laid {
            material: cells[own[0] as usize].material,
            cells: own
                .iter()
                .map(|&c| {
                    let cell = &cells[c as usize];
                    let (t, w) = cell.of;
                    let corners = source.tris[t as usize];
                    let cover = 1.0 - (1.0 - cell.cover()).powf(thinning);
                    Placed {
                        pos: source.vs.inside(cell.place()),
                        record: helio_vg_format::cell_record(&between(source, corners, w), cover),
                        piece: source.vs.piece[corners[0] as usize],
                    }
                })
                .collect(),
            uv_density: (uv_area / area.max(1e-30)).sqrt() as f32,
            refs,
        })
        .collect()
}

/// The attributes at a place on a triangle.
fn between(source: &Source, corners: [u32; 3], w: [f32; 3]) -> VertexAttr {
    let of = corners.map(|v| {
        (source.attr)(v).unwrap_or(VertexAttr {
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0],
            bitangent_sign: 1.0,
            uv0: [0.0; 2],
            uv1: [0.0; 2],
        })
    });
    fn mix<const N: usize>(
        of: &[VertexAttr; 3],
        w: [f32; 3],
        get: impl Fn(&VertexAttr) -> [f32; N],
    ) -> [f32; N] {
        std::array::from_fn(|k| (0..3).map(|i| w[i] * get(&of[i])[k]).sum())
    }
    VertexAttr {
        normal: mix(&of, w, |a| a.normal),
        tangent: mix(&of, w, |a| a.tangent),
        bitangent_sign: of[0].bitangent_sign,
        uv0: mix(&of, w, |a| a.uv0),
        uv1: mix(&of, w, |a| a.uv1),
    }
}

/// Makes the cells vertices of `vs`.
pub(crate) fn place(vs: &mut VertexStore, laid: Vec<Laid>, size: f32) -> Vec<Piece> {
    laid.into_iter()
        .map(|l| Piece {
            material: u32::from(l.material),
            tris: l
                .cells
                .iter()
                .map(|c| {
                    let (record, pid) = (vs.add_record(&c.record), vs.new_pid());
                    [vs.push_placed(c.pos, record, pid, false, c.piece, None); 3]
                })
                .collect(),
            cells: Cells {
                size,
                uv_density: l.uv_density,
            },
            refs: l.refs,
        })
        .collect()
}

/// The error of the middle triangle of a level.
pub(crate) fn middle_error(level: &[u32], clusters: &[ClusterNode]) -> f32 {
    let mut all: Vec<(f32, usize)> = level
        .iter()
        .map(|&c| {
            (
                clusters[c as usize].self_error,
                clusters[c as usize].tris.len(),
            )
        })
        .collect();
    all.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let half = all.iter().map(|x| x.1).sum::<usize>() / 2;
    let mut so_far = 0;
    all.iter()
        .find(|x| {
            so_far += x.1;
            so_far > half
        })
        .map_or(0.0, |x| x.0)
}
