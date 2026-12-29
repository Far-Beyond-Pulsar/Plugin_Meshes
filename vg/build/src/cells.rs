//! Coarse levels of what is made of loose pieces, as volume cells.
//!
//! A leaf far away is smaller than a pixel. Simplified as triangles, a crown keeps a few
//! triangles a leaf until leaves go missing, and ends as some huge triangles. A *cell* stands
//! for whatever leaves are inside a cube of space: a point of one of them, picked at random by
//! area (its position's mean, its normal, its uv), and how much of the cube's face they cover.
//! It is drawn as a rectangle as long and wide as what is in the cube ([`Cell::shape`]), so that a
//! twig stays a line, and each pixel of it or not by that cover, so that many cells behind each
//! other are as dense as the leaves were. More of it are drawn the more the leaf is turned to the
//! eye (`vg_cell_seen`), so that what is seen of a crown is lit as its leaves are.
//!
//! The error of a level is its cell size: measured against trees at 15 to 500 pixels, cells of
//! a size look as far from the whole tree as triangles simplified to that error do. So the loose
//! pieces of a mesh go on in cells from the level on where they are fewer ([`start`]), and what
//! else it has beside them, cluster by cluster, once it is thinner than a cell ([`fewer`]). What
//! is in cells never goes back.
//!
//! One leaf in a cube stands for all of them, so neighbouring cells differ as leaves do, and
//! their mean is the crown's; a mean of normals or colours in each cell would be neither.
//!
//! Leaves are not spread at random: they cover each other within a twig more than behind it.
//! Taken as independent, their cells are too dense, while those of a trunk, with nothing behind
//! them, are not. So each cell is thinned until, seen from all around, as much is hidden where it
//! is as the mesh hides there ([`covers`]).

use std::collections::HashMap;

use helio_vg_format::{CellShape, VertexAttr, CLUSTER_MAX_TRIS};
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

    /// The mean of a triangle's normals.
    fn facing(&self, t: u32) -> V3 {
        let normals = self.tris[t as usize].map(|v| (self.attr)(v).map_or([0.0; 3], |a| a.normal));
        normalize(add(add(normals[0], normals[1]), normals[2]))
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

/// What of the surface the clusters stand for, where all of it is loose pieces.
fn loose_refs<'a>(source: &Source, cluster: &'a ClusterNode) -> Option<Vec<&'a u32>> {
    let refs: Vec<&u32> = cluster.refs.iter().chain(&cluster.left_out).collect();
    let small = |&&t: &&u32| source.vs.kind(source.tris[t as usize][0]).small;
    refs.iter().all(small).then_some(refs)
}

/// The size of cells with which the loose pieces of level `cur` go on as half as many; `None`
/// while triangles do that with a smaller error, `growth` times that of the level.
pub(crate) fn start(
    source: &Source,
    clusters: &[ClusterNode],
    cur: &[u32],
    growth: f32,
) -> Option<f32> {
    let (loose, refs): (Vec<u32>, Vec<Vec<&u32>>) = cur
        .par_iter()
        .filter_map(|&c| loose_refs(source, &clusters[c as usize]).map(|refs| (c, refs)))
        .unzip();
    let triangles: usize = loose.iter().map(|&c| clusters[c as usize].tris.len()).sum();
    let error = middle_error(&loose, clusters);
    let limit = growth * error;
    let cells = |size: f32| -> usize {
        let mut all: Vec<(u16, Cube)> = refs
            .par_iter()
            .flatten_iter()
            .map(|&&t| {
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

/// Which clusters of level `cur` go on in cells `size` large: those of which that makes no more
/// than they have triangles, being loose pieces or thinner than a cell.
///
/// A leaf shares its cubes with others, so a crown goes at once. A twig runs through many alone,
/// and stays the few triangles it is until it is hardly longer than a cell. A trunk wider than a
/// cell has a straight edge, which a row of cells has not. One thinner than that is missed by
/// as many pixels as triangles as it is as cells, each as wide as the trunk is ([`Cell::shape`]).
///
/// A plane crosses as many cubes as faces its shadows along the three axes cover together,
/// however it is turned. Those of a strip `w` cells wide lie in `w + 1` cubes across on average,
/// so it fills `w / (w + 1)` of each: half, where it is as wide as a cell.
pub(crate) fn fewer(
    source: &Source,
    clusters: &[ClusterNode],
    cur: &[u32],
    size: f32,
) -> Vec<bool> {
    let cubes: Vec<Vec<(u16, Cube)>> = cur
        .par_iter()
        .map(|&c| {
            let c = &clusters[c as usize];
            if c.self_error > size {
                return Vec::new();
            }
            let refs: Vec<u32> = c.refs.iter().chain(&c.left_out).copied().collect();
            let cells = cells_of(source, &refs, size);
            let filled: f32 = cells.iter().map(Cell::covers).sum();
            if loose_refs(source, c).is_none() && 2.0 * filled > cells.len() as f32 {
                return Vec::new();
            }
            cells.iter().map(|c| (c.material, c.cube)).collect()
        })
        .collect();
    let mut shared: HashMap<(u16, Cube), u32> = HashMap::new();
    for cube in cubes.iter().flatten() {
        *shared.entry(*cube).or_default() += 1;
    }
    cur.par_iter()
        .zip(&cubes)
        .map(|(&c, own)| {
            let cells: f32 = own.iter().map(|cube| 1.0 / shared[cube] as f32).sum();
            !own.is_empty() && cells <= clusters[c as usize].tris.len() as f32
        })
        .collect()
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
    /// Sum of the products of their places in the cube, in its size: xx, yy, zz, xy, yz, zx.
    products: [f64; 6],
    /// Sum of the surface's normals at them.
    facing: V3,
    /// The one of them it stands for: triangle and place on it.
    of: (u32, [f32; 3]),
}

impl Cell {
    /// The faces its surface covers, along the three axes together.
    fn covers(&self) -> f32 {
        let all: u32 = self.seen.iter().map(|s| s.count_ones()).sum();
        all as f32 / (POINTS * POINTS) as f32
    }

    /// The share of the face its surface covers, the way it covers most: a trunk is as solid
    /// from the side as it is, though nothing of it is seen from above.
    fn cover(&self) -> f32 {
        let most = self.seen.iter().map(|s| s.count_ones()).max().unwrap_or(0);
        most as f32 / (POINTS * POINTS) as f32
    }

    /// Its normal, that of its leaf being `picked`. Where the surface in it faces one way, as a
    /// trunk's does, that way; the more ways it faces, the more its leaf's: a mean of leaves would
    /// be the normal of none.
    fn normal(&self, picked: V3) -> V3 {
        let mean = scale(self.facing, 1.0 / self.points as f32);
        normalize(add(mean, scale(picked, 1.0 - length(mean).min(1.0))))
    }

    /// The way the surface in it is longest, and how long and wide it is: as a block over which
    /// points spread as far from the middle as they do over the surface, as wide as it is thick.
    fn shape(&self, size: f32) -> (V3, CellShape) {
        let n = f64::from(self.points);
        let middle: [f64; 3] =
            std::array::from_fn(|k| self.sum[k] / n / f64::from(size) - f64::from(self.cube[k]));
        let spread = |i: usize, a: usize, b: usize| self.products[i] / n - middle[a] * middle[b];
        let (xy, yz, zx) = (spread(3, 0, 1), spread(4, 1, 2), spread(5, 2, 0));
        let (along, axes) = eigen([
            [spread(0, 0, 0), xy, zx],
            [xy, spread(1, 1, 1), yz],
            [zx, yz, spread(2, 2, 2)],
        ]);
        // Points all over a line of length 1 have a variance of a twelfth.
        let length = |variance: f64| (12.0 * variance.max(0.0)).sqrt() as f32;
        let shape = CellShape {
            long: length(along[0]),
            wide: length(0.5 * (along[1] + along[2])),
        };
        (axes[0], shape)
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
        let facing = source.facing(t);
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
                        products: [0.0; 6],
                        facing: [0.0; 3],
                        of: (t, w),
                    });
                    cell.seen[axis] |= 1 << (x.rem_euclid(POINTS) * POINTS + y.rem_euclid(POINTS));
                    for (sum, on) in cell.sum.iter_mut().zip(on) {
                        *sum += f64::from(on);
                    }
                    cell.points += 1;
                    let place: [f64; 3] = std::array::from_fn(|k| {
                        f64::from(on[k]) / f64::from(size) - f64::from(cube[k])
                    });
                    for k in 0..3 {
                        cell.products[k] += place[k] * place[k];
                        cell.products[3 + k] += place[k] * place[(k + 1) % 3];
                    }
                    cell.facing = add(cell.facing, facing);
                    // Each point so far is as likely to be the one.
                    let pick = hash([cube[0] as u32, cube[1] as u32, cube[2] as u32, cell.points]);
                    if pick.is_multiple_of(cell.points) {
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

/// Points across a picture at the most: a mesh far larger than its cells is looked at more coarsely.
const PICTURE: f32 = 4096.0;

/// A picture of what is hidden, `POINTS` to a cell's size or as many as [`PICTURE`] allows.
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
        let step = (cell / POINTS as f32).max((hi[0] - lo[0]).max(hi[1] - lo[1]) / PICTURE);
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

/// The covers with which the cells of a level hide as much of the mesh's [`views`] as the surface
/// `refs` they stand for does: each [`Cell::cover`] `c` as `1 - (1 - c)^k`, with a `k` of its own
/// that makes it right around the cell, then one for all that makes it right in sum.
pub(crate) fn covers(source: &Source, refs: &[u32], level: &[&Cell], size: f32) -> Vec<f32> {
    /// The logarithm of what a full cell lets through.
    const NOTHING: f32 = -64.0;
    /// Each round brings a cell as near as its neighbours allow; they settle in a few.
    const ROUNDS: usize = 4;
    struct Seen {
        picture: Picture,
        view: [V3; 2],
        /// A bit for each point the surface hides, and their number.
        hidden: Vec<u64>,
        all: usize,
    }
    let seen: Vec<Seen> = views()
        .into_par_iter()
        .map(|view| {
            let picture = Picture::of(source.vs.bounds, view, size);
            let row = picture.size[0];
            let mut hidden = vec![0u64; (row * picture.size[1]).div_ceil(64)];
            for &t in refs {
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
            Seen {
                all: hidden.iter().map(|w| w.count_ones() as usize).sum(),
                picture,
                view,
                hidden,
            }
        })
        .collect();
    let around = |s: &Seen, cell: &Cell| {
        let at = s.picture.at(cell.place(), s.view);
        let reach = 0.5 * size / s.picture.step;
        s.picture
            .between(at.map(|x| x - reach), at.map(|x| x + reach))
    };
    // What the cells let through at each point, as a logarithm.
    let through = |s: &Seen, lets: &[f32]| {
        let row = s.picture.size[0];
        let mut through = vec![0.0f32; row * s.picture.size[1]];
        for (cell, lets) in level.iter().zip(lets) {
            let [xs, ys] = around(s, cell);
            for y in ys {
                through[y * row..][xs.clone()]
                    .iter_mut()
                    .for_each(|p| *p += lets);
            }
        }
        through
    };
    let mut lets: Vec<f32> = level
        .iter()
        .map(|cell| (1.0 - cell.cover()).ln().max(NOTHING))
        .collect();
    for _ in 0..ROUNDS {
        // Of the points each cell is before, how many there are, the surface hides and the cells do.
        let found: Vec<Vec<[f32; 3]>> = seen
            .par_iter()
            .map(|s| {
                let through = through(s, &lets);
                let row = s.picture.size[0];
                let of = |cell: &&Cell| {
                    let [xs, ys] = around(s, cell);
                    let mut sum = [0.0f32; 3];
                    for y in ys {
                        for i in xs.clone().map(|x| y * row + x) {
                            sum[0] += 1.0;
                            sum[1] += (s.hidden[i / 64] >> (i % 64) & 1) as f32;
                            sum[2] += 1.0 - through[i].exp();
                        }
                    }
                    sum
                };
                level.iter().map(of).collect()
            })
            .collect();
        for (i, lets) in lets.iter_mut().enumerate() {
            let [points, hidden, drawn] = found
                .iter()
                .fold([0.0f32; 3], |s, of| [0, 1, 2].map(|k| s[k] + of[i][k]));
            // Known to half a point.
            let depth = |hides: f32| -(1.0 - hides.clamp(0.5, points - 0.5) / points).ln();
            if points > 1.0 {
                *lets = (*lets * depth(hidden) / depth(drawn)).clamp(NOTHING, 0.0);
            }
        }
    }
    let settled: Vec<Vec<f32>> = seen
        .par_iter()
        .map(|s| {
            let mut through = through(s, &lets);
            through.retain(|&p| p < 0.0);
            through
        })
        .collect();
    let hidden: usize = seen.iter().map(|s| s.all).sum();
    let (mut lo, mut hi) = (1.0f32 / 64.0, 8.0f32);
    for _ in 0..12 {
        let k = (lo * hi).sqrt();
        let drawn: f64 = settled
            .par_iter()
            .map(|s| {
                s.iter()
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
    let k = (lo * hi).sqrt();
    lets.iter().map(|lets| 1.0 - (k * lets).exp()).collect()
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

/// Puts a group's `cells`, which hide their `covers`, into clusters.
pub(crate) fn lay_out(
    source: &Source,
    refs: &[u32],
    cells: &[Cell],
    covers: &[f32],
    size: f32,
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
                    let mut look = between(source, corners, w);
                    look.normal = cell.normal(look.normal);
                    let (axis, shape) = cell.shape(size);
                    look.tangent = axis;
                    Placed {
                        pos: source.vs.inside(cell.place()),
                        record: helio_vg_format::cell_record(&look, covers[c as usize], shape),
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
fn middle_error(level: &[u32], clusters: &[ClusterNode]) -> f32 {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The cells of one flat strip from `from` along `along`, `wide` across, in cubes of size 1.
    fn strip(from: V3, along: V3, side: V3, long: f32, wide: f32) -> Vec<Cell> {
        let mut vs = VertexStore::new(0, 0);
        let corner = |l: f32, w: f32| {
            add(
                from,
                add(scale(along, l * long), scale(side, (w - 0.5) * wide)),
            )
        };
        let v = [
            corner(0.0, 0.0),
            corner(1.0, 0.0),
            corner(1.0, 1.0),
            corner(0.0, 1.0),
        ]
        .map(|p| vs.push(p, 0));
        let source = Source {
            vs: &vs,
            tris: &[[v[0], v[1], v[2]], [v[0], v[2], v[3]]],
            material: &[0, 0],
            attr: &|_| None,
        };
        cells_of(&source, &[0, 1], 1.0)
    }

    /// A twig's cells are long along it and as thin as it is, whichever way it runs: a flat strip `w`
    /// wide spreads its points as a block does that is `w / sqrt(2)` wide and as thick. A cell of
    /// which it only cuts a corner has too few points to say.
    #[test]
    fn a_twigs_cells_lie_along_it() {
        const WIDE: f32 = 0.2;
        for along in [
            [1.0, 0.0, 0.0],
            [0.3, 0.9, 0.2],
            [-0.5, 0.4, 0.7],
            [1.0, 1.0, 1.0],
        ] {
            let along = normalize(along);
            let side = normalize(cross(along, [0.2, 0.3, -0.9]));
            let cells = strip([0.31, 0.47, 0.62], along, side, 12.0, WIDE);
            let most = cells.iter().map(|c| c.points).max().unwrap();
            let whole = cells.iter().filter(|c| 2 * c.points > most);
            let mut seen = 0;
            for cell in whole {
                let (axis, shape) = cell.shape(1.0);
                assert!(dot(axis, along).abs() > 0.98, "{along:?}: {axis:?}");
                assert!(
                    (shape.wide - WIDE * 0.5f32.sqrt()).abs() < 0.05,
                    "{shape:?}"
                );
                assert!(shape.long > 3.0 * shape.wide && shape.long < 1.8);
                seen += 1;
            }
            assert!(seen >= 5, "{seen} of {}", cells.len());
        }
    }

    /// A surface all over its cell is stored as one, and is its whole square seen from the front.
    /// (The points on the edge between its two triangles count twice, so they spread a little more.)
    #[test]
    fn a_sheets_cell_is_full() {
        let cells = strip([0.0, 0.5, 0.5], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 1.0, 1.0);
        assert_eq!(cells.len(), 1);
        let (axis, shape) = cells[0].shape(1.0);
        let look = VertexAttr {
            normal: [0.0, 0.0, 1.0],
            tangent: axis,
            bitangent_sign: 1.0,
            uv0: [0.0; 2],
            uv1: [0.0; 2],
        };
        let stored = helio_vg_format::cell_shape(&helio_vg_format::cell_record(&look, 1.0, shape));
        assert_eq!(stored.long, 1.0, "{shape:?}");
        let drawn = helio_vg_format::cell_footprint([1.0, 0.0], stored, 1.0);
        assert_eq!(drawn.size, [1.0, 1.0]);
        assert_eq!(drawn.keep, 1.0);
    }
}
