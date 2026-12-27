//! Fewer leaves from afar.
//!
//! A plant is thousands of small separate pieces: leaves, needles, stems. Each
//! can be simplified within a level's error (`simplify`), but not below a
//! triangle or two, so coarser levels need fewer of them. A piece is left out
//! only once it is about a pixel wide at the level's error ([`SMALL`]): of a
//! few neighbours the largest stays where it is, grown so that the group covers
//! what it did ([`covered`], which sees what overlaps). A long piece grows
//! across before it grows along, so a stem widens and does not become a pole.
//! No piece grows out of the mesh's bounds.
//!
//! What such a level changes is the size of the pieces left out and of those
//! that stand for them, which is its error. The distance from a piece left out
//! to what is left says little: it is that of the leaves from each other,
//! whether one can see a single one or not.
//!
//! A level that simplification alone got small enough still leaves out its
//! specks ([`thin_specks`]): a closed leaf stalk or twig cannot go below a few
//! triangles, however far under a pixel it is, and a tree has tens of thousands.

use std::collections::{BTreeMap, HashMap};

use crate::math::*;
use crate::widen::{covered, Piece};

/// The error of leaving a piece out, in its widths. At 1, a piece goes once it is
/// as wide as the error the cut allows, which is about a pixel.
const SMALL: f32 = 1.0;
/// Samples across a piece to tell what it covers.
const FINE: f32 = 12.0;
/// Most a piece grows for what its own simplification took.
const MOST: f32 = 4.0;
/// A piece more than this many times as long as its size grows across first.
const SLIM: f32 = 3.0;

/// Where the vertices of a piece go that grows, by position id.
pub(crate) type Grown = Vec<(u32, V3)>;

/// Which pieces of a group stay.
pub(crate) struct Thinned {
    /// `None`: left out. Otherwise how it grows, if it does.
    pub pieces: Vec<Option<Option<Grown>>>,
    /// The error this makes.
    pub error: f32,
}

/// Leaves out most specks of `pieces`, those [`Candidate::is_speck`] tells: one of
/// about [`MOST`] stays and covers what they did, so that even grown that much it
/// is within the error. `before` is their surface before they were simplified.
pub(crate) fn thin_specks(
    pieces: &[Candidate],
    before: &[[V3; 3]],
    bounds: [V3; 2],
) -> Option<Thinned> {
    let total: usize = pieces.iter().map(|p| p.tris.len()).sum();
    let widest = pieces.iter().map(|p| p.shape.size()).fold(0.0, f32::max);
    // `thin` lets a piece go up to the limit over the root of the rate it has to
    // thin by, here two: every speck may, and is sampled as finely as the widest.
    let want = total.div_ceil(MOST as usize);
    thin(pieces, before, want, 2.0 * SMALL * widest, bounds)
}

/// A piece that lies in the group alone, ready to be weighed against its neighbours.
pub(crate) struct Candidate {
    pub shape: Piece,
    pub pos: HashMap<u32, V3>,
    pub tris: Vec<[V3; 3]>,
    pub mat: u32,
}

/// How `piece` has to grow to cover what `before`, the same piece before its level
/// simplified it, did: a leaf whose outline is cut back within a level's error
/// loses a large share of itself, and a plant of such leaves fades.
pub(crate) fn regain(piece: &Candidate, before: &[[V3; 3]], bounds: [V3; 2]) -> Option<Grown> {
    let step = piece.shape.size() / FINE;
    let mut hit = Vec::new();
    let (had, has) = (
        covered(before, step, &mut hit),
        covered(&piece.tris, step, &mut hit),
    );
    let lost = had / has.max(1e-30);
    if !(lost > 1.01 && lost.is_finite()) {
        return None;
    }
    Some(piece.grow(lost.min(MOST), bounds))
}

/// Leaves out pieces of `pieces` until about `want` triangles are left, as far as
/// `limit`, the error the level may make, lets it. `before` is the surface of the same
/// pieces before they were simplified. `None` when nothing can go.
pub(crate) fn thin(
    pieces: &[Candidate],
    before: &[[V3; 3]],
    want: usize,
    limit: f32,
    bounds: [V3; 2],
) -> Option<Thinned> {
    let total: usize = pieces.iter().map(|p| p.tris.len()).sum();
    let rate = (total as f32 / want.max(1) as f32).max(1.0);
    // What stands for others is wider by then.
    let may = |p: &Candidate| SMALL * p.shape.size() * rate.sqrt() <= limit;
    let mut by_mat: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (i, p) in pieces.iter().enumerate().filter(|(_, p)| may(p)) {
        by_mat.entry(p.mat).or_default().push(i);
    }
    let small: usize = by_mat
        .values()
        .flatten()
        .map(|&i| pieces[i].tris.len())
        .sum();
    if small == 0 || total <= want {
        return None;
    }
    // The share of the small pieces' triangles that stays.
    let share = 1.0 - ((total - want) as f32 / small as f32).min(1.0);
    let mut cells = Vec::new();
    for ids in by_mat.into_values() {
        let cells_wanted = ((ids.len() as f32 * share).ceil() as usize).clamp(1, ids.len());
        split(pieces, ids, cells_wanted, &mut cells);
    }
    cells.retain(|c| c.len() > 1);
    if cells.is_empty() {
        return None;
    }
    let mut result: Vec<Option<Option<Grown>>> = vec![Some(None); pieces.len()];
    let mut size = 0.0f32;
    // The piece that stays in each cell and the area it stands for, in its own.
    let mut stays: Vec<(usize, f32)> = Vec::with_capacity(cells.len());
    for cell in cells {
        // By chance, a piece as likely as it is large: the largest of each would
        // make a plant of its largest kind of leaf, in its colour.
        let area: f32 = cell.iter().map(|&i| pieces[i].shape.area).sum();
        let mut at = area * chance(pieces[cell[0]].shape.middle);
        let keep = *cell
            .iter()
            .find(|&&i| {
                at -= pieces[i].shape.area;
                at < 0.0
            })
            .unwrap_or(&cell[0]);
        for i in cell {
            size = size.max(pieces[i].shape.size());
            if i != keep {
                result[i] = None;
            }
        }
        stays.push((keep, (area / pieces[keep].shape.area.max(1e-30)).max(1.0)));
    }
    // Pieces hide each other, so growing each by the area it stands for covers
    // more than the group did: only as far as needed.
    let grown = |share: f32| -> Vec<(usize, Grown)> {
        stays
            .iter()
            .map(|&(i, area)| (i, pieces[i].grow(area.powf(share), bounds)))
            .collect()
    };
    let step = (0.25 * limit).max(1e-30);
    let mut hit = Vec::new();
    let had = covered(before, step, &mut hit);
    let mut covers = |by: &[(usize, Grown)]| {
        let mut tris: Vec<[V3; 3]> = Vec::with_capacity(want);
        for (p, _) in pieces.iter().zip(&result).filter(|(_, r)| r.is_some()) {
            tris.extend_from_slice(&p.tris);
        }
        // A grown piece covers what it did; that it is in there twice does not matter.
        for (i, g) in by {
            tris.extend(pieces[*i].at(g).1);
        }
        covered(&tris, step, &mut hit)
    };
    let (mut lo, mut hi) = (0.0f32, 1.5f32);
    for _ in 0..5 {
        let mid = 0.5 * (lo + hi);
        if covers(&grown(mid)) < had {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    for (i, g) in grown(0.5 * (lo + hi)) {
        let (pos, tris) = pieces[i].at(&g);
        let ids = pieces[i].shape.tris.clone();
        debug_assert_eq!(ids.len(), tris.len());
        size = size.max(Piece::of(ids, &pos, &|_| false).size());
        result[i] = Some(Some(g));
    }
    Some(Thinned {
        pieces: result,
        error: SMALL * size,
    })
}

/// Splits `ids` into `k` cells of about as many pieces each, halving along the
/// widest axis.
fn split(pieces: &[Candidate], mut ids: Vec<usize>, k: usize, out: &mut Vec<Vec<usize>>) {
    if k <= 1 || ids.len() <= 1 {
        out.push(ids);
        return;
    }
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for &i in &ids {
        for a in 0..3 {
            lo[a] = lo[a].min(pieces[i].shape.middle[a]);
            hi[a] = hi[a].max(pieces[i].shape.middle[a]);
        }
    }
    let axis = (0..3)
        .max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])))
        .unwrap_or(0);
    ids.sort_unstable_by(|&a, &b| {
        pieces[a].shape.middle[axis]
            .total_cmp(&pieces[b].shape.middle[axis])
            .then(a.cmp(&b))
    });
    let left = k / 2;
    let cut = (ids.len() * left / k).clamp(1, ids.len() - 1);
    let right = ids.split_off(cut);
    split(pieces, ids, left, out);
    split(pieces, right, k - left, out);
}

/// A number from 0 to 1 that is always the same for a place.
fn chance(p: V3) -> f32 {
    let mix = |h: u32, x: f32| (h ^ x.to_bits()).wrapping_mul(0x9e37_79b1).rotate_left(15);
    let h = p
        .iter()
        .fold(0x85eb_ca6b, |h, &x| mix(h, x))
        .wrapping_mul(0xc2b2_ae35);
    (h >> 8) as f32 / (1 << 24) as f32
}

impl Candidate {
    /// Its vertices and triangles grown.
    fn at(&self, grown: &Grown) -> (HashMap<u32, V3>, Vec<[V3; 3]>) {
        let mut pos = self.pos.clone();
        pos.extend(grown.iter().copied());
        let tris = self.shape.tris.iter().map(|t| t.map(|p| pos[&p])).collect();
        (pos, tris)
    }

    /// Across the longest way, from its middle.
    fn long(&self) -> f32 {
        2.0 * self
            .pos
            .values()
            .map(|&p| dist(p, self.shape.middle))
            .fold(0.0, f32::max)
    }

    /// Too small to be seen at an error of `limit`: far narrower than it, and not
    /// much longer. A long twig holds others up and stays while its length shows.
    pub(crate) fn is_speck(&self, limit: f32) -> bool {
        MOST * SMALL * self.shape.size() <= limit && self.long() <= MOST * limit
    }

    /// Grows to cover `area` times what it does.
    fn grow(&self, area: f32, bounds: [V3; 2]) -> Grown {
        // A long piece grows away from its middle line until it is about as wide
        // as it is long, wherever it bends; a leaf as it is.
        let long = self.long();
        let slim = long / self.shape.size().max(1e-30);
        let across = if slim > SLIM {
            area.min(slim / SLIM * 2.0)
        } else {
            1.0
        };
        let mut pos = self.pos.clone();
        if across > 1.0 {
            pos.extend(self.shape.offset(&self.pos, &|_| false, across, long));
        }
        let even = (area / across).max(1.0).sqrt();
        let mut grown: Grown = pos
            .into_iter()
            .map(|(id, p)| {
                (
                    id,
                    add(self.shape.middle, scale(sub(p, self.shape.middle), even)),
                )
            })
            .collect();
        for k in 0..3 {
            let (lo, hi) = grown.iter().fold((f32::MAX, f32::MIN), |(l, h), g| {
                (l.min(g.1[k]), h.max(g.1[k]))
            });
            let (up, down) = ((bounds[0][k] - lo).max(0.0), (hi - bounds[1][k]).max(0.0));
            // One larger than the mesh is centred; the caller cuts it off there.
            let shift = if up > 0.0 && down > 0.0 {
                0.5 * (up - down)
            } else {
                up - down
            };
            for g in &mut grown {
                g.1[k] += shift;
            }
        }
        grown.sort_unstable_by_key(|g| g.0);
        grown
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat strip at `at`, `long` by `wide`.
    fn strip(at: V3, long: f32, wide: f32) -> Candidate {
        let p = [[0.0, 0.0], [long, 0.0], [long, wide], [0.0, wide]]
            .map(|q| add(at, [q[0], q[1], 0.0]));
        let ids = [[0, 1, 2], [0, 2, 3]];
        let pos: HashMap<u32, V3> = (0u32..4).zip(p).collect();
        Candidate {
            shape: Piece::of(ids.to_vec(), &pos, &|_| false),
            tris: ids.map(|t: [u32; 3]| t.map(|i| p[i as usize])).to_vec(),
            pos,
            mat: 0,
        }
    }

    /// How far `grown` reaches along each axis.
    fn reach(grown: &Grown) -> V3 {
        std::array::from_fn(|k| {
            let (lo, hi) = grown.iter().fold((f32::MAX, f32::MIN), |(l, h), g| {
                (l.min(g.1[k]), h.max(g.1[k]))
            });
            hi - lo
        })
    }

    fn all(pieces: &[Candidate]) -> Vec<[V3; 3]> {
        pieces.iter().flat_map(|p| p.tris.iter().copied()).collect()
    }

    const FAR: [V3; 2] = [[-1e6; 3], [1e6; 3]];

    #[test]
    fn a_stem_grows_wide_and_not_long() {
        let pieces: Vec<_> = (0..16)
            .map(|i| strip([0.0, i as f32 * 20.0, 0.0], 100.0, 1.0))
            .collect();
        let thinned = thin(&pieces, &all(&pieces), 8, 10.0, FAR).unwrap();
        let kept: Vec<_> = thinned.pieces.iter().flatten().collect();
        assert_eq!(kept.len(), 4);
        for g in kept {
            let [long, wide, _] = reach(g.as_ref().unwrap());
            assert!(long < 105.0 && (3.0..5.0).contains(&wide), "{long} {wide}");
        }
    }

    #[test]
    fn a_leaf_the_level_can_show_stays() {
        let pieces: Vec<_> = (0..16)
            .map(|i| strip([0.0, i as f32 * 20.0, 0.0], 9.0, 9.0))
            .collect();
        assert!(thin(&pieces, &all(&pieces), 8, 5.0, FAR).is_none());
        assert!(thin(&pieces, &all(&pieces), 8, 40.0, FAR).is_some());
    }

    #[test]
    fn leaves_in_front_of_each_other_do_not_grow_for_all_of_them() {
        // Sixteen at one place: one of them covers what all did.
        let pieces: Vec<_> = (0..16).map(|_| strip([0.0; 3], 9.0, 9.0)).collect();
        let thinned = thin(&pieces, &all(&pieces), 2, 100.0, FAR).unwrap();
        let kept: Vec<_> = thinned.pieces.iter().flatten().flatten().collect();
        assert_eq!(kept.len(), 1);
        assert!(reach(kept[0])[0] < 9.0 * 1.15, "{:?}", kept[0]);
    }

    #[test]
    fn nothing_grows_out_of_the_mesh() {
        let pieces: Vec<_> = (0..16)
            .map(|i| strip([i as f32, 0.0, 0.0], 1.0, 1.0))
            .collect();
        let bounds = [[0.0, 0.0, 0.0], [16.0, 1.0, 0.0]];
        let thinned = thin(&pieces, &all(&pieces), 4, 100.0, bounds).unwrap();
        for g in thinned.pieces.iter().flatten().flatten() {
            assert!(g.iter().all(|g| (-1e-4..=16.0001).contains(&g.1[0])));
            let middle = g.iter().map(|g| g.1[1]).sum::<f32>() / g.len() as f32;
            assert!((middle - 0.5).abs() < 1e-4);
        }
    }
}
