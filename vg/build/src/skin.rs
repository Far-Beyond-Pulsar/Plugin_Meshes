//! What joints do to a simplified surface.
//!
//! A skinned mesh is simplified at rest but seen posed, and a coarse triangle that lies
//! exactly on the rest surface can leave it once a joint turns: a long triangle across a
//! straight knee cuts through the bent one, and a vertex whose weights are not the
//! surface's there goes elsewhere with them. So a group's error is the larger of what it is
//! at rest and what it is posed, measured the same way in both: the distance between the
//! original surface and the simplified one, in a few poses with every joint turned
//! ([`Poses`]).
//!
//! A bound that holds in *any* pose exists: the brackets below, twice their length, summed
//! over the joints. It takes every joint folded back on itself and all of them pulling the
//! same way, and counts a point that slid along the surface as one that left it. On a
//! character it is three to six times what any pose does, and keeps eight times the
//! triangles at a distance.
//!
//! The simplifier has to see it coming, or it makes collapses the measure then finds bad.
//! A vertex at `x` with weights `w_j` is posed to `sum_j w_j M_j x`, `M_j` the rigid motion
//! of joint `j` from rest. A joint `e` and its parent `p(e)` move the joint's pivot `o_e`
//! alike, so along the skeleton, from any joint `r` taken as its root,
//!
//! `M_j x = M_r x + sum over the joints e from r to j of (R_e - R_p(e)) (x - o_e)`,
//!
//! `R` the rotations. With `W_e` the part of a vertex's weight that hangs on `e`'s side, two
//! vertices posed are as far apart as at rest, turned by `R_r`, plus for each joint
//! `(R_e - R_p(e))` of the difference of their `W_e (x - o_e)`. Those brackets are the
//! attributes it gets ([`Region::attributes`]), each as long as the turn takes it.

use std::collections::HashMap;

use helio_vg_format::skin::Influences;

use crate::deviation::{centroid, closest_on_tri, SHADING_PERCENTILE_PERCENT};
use crate::math::*;
use crate::mesh::{BuildError, Tri, VertexStore};
use crate::nearest::{Stack, TriSet};
use crate::simplify::{NewPid, SimplifyResult};

/// How far each joint is turned in [`Poses`]: as far as an elbow or a knee of an animation
/// goes from the pose it is bound in.
const POSED: f32 = std::f32::consts::FRAC_PI_2;

/// How many poses. Sixteen give the same errors as four within a cluster or two.
const POSES: usize = 4;

/// How far a turn by [`POSED`] takes the end of a unit vector.
const TURN: f32 = std::f32::consts::SQRT_2;

/// The skeleton a mesh hangs on and what moves each vertex.
#[derive(Clone, Copy)]
pub struct Skin<'a> {
    /// The joints of each vertex of the mesh.
    pub influences: &'a [Influences],
    /// The parent of each joint; [`Self::NO_PARENT`] for one that has none.
    pub parents: &'a [u32],
    /// Where each joint turns about, in the mesh's space at rest: the origin of its bind pose.
    pub pivots: &'a [V3],
}

impl Skin<'_> {
    pub const NO_PARENT: u32 = u32::MAX;

    pub(crate) fn validate(&self, vertices: usize) -> Result<(), BuildError> {
        let joints = self.parents.len();
        let known = |j: u32| (j as usize) < joints;
        let ok = self.influences.len() == vertices
            && self.pivots.len() == joints
            && self.pivots.iter().flatten().all(|x| x.is_finite())
            && self.parents.iter().all(|&p| p == Self::NO_PARENT || known(p))
            && self.influences.iter().all(|v| {
                v.iter().all(|(j, _)| known(u32::from(j)))
                    && v.weights.iter().map(|w| u32::from(*w)).sum::<u32>() == helio_vg_format::skin::WEIGHT_ONE
            })
            // No joint is its own ancestor: every walk to a root ends within the skeleton.
            && (0..joints as u32).all(|j| self.up(j).take(joints + 1).count() <= joints);
        ok.then_some(()).ok_or(BuildError::BadSkin)
    }

    /// `joint` and its ancestors.
    fn up(&self, joint: u32) -> impl Iterator<Item = u32> + '_ {
        std::iter::successors(Some(joint), |&j| {
            self.parents
                .get(j as usize)
                .copied()
                .filter(|&p| p != Self::NO_PARENT)
        })
    }
}

/// The joints that can bend one part of the surface.
pub(crate) struct Region {
    /// Pivots of the joints whose side holds some of the region's weight and not all of it.
    pivots: Vec<V3>,
    /// Which of [`Self::pivots`] each joint of the region hangs on.
    sides: HashMap<u16, Vec<u16>>,
}

impl Region {
    /// The joints that bend a surface with these vertices.
    pub fn of(skin: &Skin, vertices: impl Iterator<Item = Influences>) -> Self {
        let mut joints: Vec<u16> = vertices
            .flat_map(|v| v.iter().map(|x| x.0).collect::<Vec<_>>())
            .collect();
        joints.sort_unstable();
        joints.dedup();
        // How many of the region's joints hang on each joint.
        let mut on: HashMap<u32, usize> = HashMap::new();
        for &j in &joints {
            for e in skin.up(u32::from(j)) {
                *on.entry(e).or_default() += 1;
            }
        }
        let mut bends: Vec<u32> = on
            .iter()
            .filter(|(_, &n)| n < joints.len())
            .map(|x| *x.0)
            .collect();
        bends.sort_unstable();
        Self {
            pivots: bends.iter().map(|&e| skin.pivots[e as usize]).collect(),
            sides: joints
                .iter()
                .map(|&j| {
                    let up = skin
                        .up(u32::from(j))
                        .filter_map(|e| bends.binary_search(&e).ok());
                    (j, up.map(|e| e as u16).collect())
                })
                .collect(),
        }
    }

    /// The part of `v`'s weight on the side of each of [`Self::pivots`].
    fn hang(&self, v: &Influences, sides: &mut Vec<f32>) {
        sides.clear();
        sides.resize(self.pivots.len(), 0.0);
        for (j, w) in v.iter() {
            for &e in self.sides.get(&j).into_iter().flatten() {
                sides[e as usize] += w;
            }
        }
    }

    /// Floats a vertex for the simplifier, three for each of at most `most` joints, those
    /// that bend these vertices the most; the difference of two vertices' is the length
    /// their weights differ by. In the order of `vertices`.
    pub fn attributes(&self, vertices: &[(V3, Influences)], most: usize) -> (Vec<f32>, usize) {
        let mut hang = Vec::new();
        let sides: Vec<Vec<f32>> = vertices
            .iter()
            .map(|(_, v)| {
                self.hang(v, &mut hang);
                hang.clone()
            })
            .collect();
        let mut bends: Vec<(f32, usize)> = (0..self.pivots.len())
            .filter_map(|e| {
                let of =
                    |f: fn(f32, f32) -> f32, from: f32| sides.iter().map(|s| s[e]).fold(from, f);
                let spread = of(f32::max, 0.0) - of(f32::min, 1.0);
                let reach = vertices
                    .iter()
                    .map(|(p, _)| dist(*p, self.pivots[e]))
                    .fold(0.0, f32::max);
                (spread > 0.0).then_some((spread * reach, e))
            })
            .collect();
        bends.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        bends.truncate(most);
        let floats = vertices
            .iter()
            .zip(&sides)
            .flat_map(|((p, _), sides)| {
                bends
                    .iter()
                    .flat_map(move |&(_, e)| scale(sub(*p, self.pivots[e]), TURN * sides[e]))
            })
            .collect();
        (floats, bends.len() * 3)
    }
}

/// The vertices of a build as this module reads them.
#[derive(Clone, Copy)]
pub(crate) struct Vertices<'a> {
    pub pos: &'a [V3],
    pub moved: &'a [Influences],
}

impl Vertices<'_> {
    fn triangle(&self, t: [u32; 3]) -> [V3; 3] {
        t.map(|v| self.pos[v as usize])
    }
}

/// The skeleton in the poses a skinned mesh's errors are measured in: [`POSES`] of them, in
/// each every joint turned by [`POSED`] about an axis of its own, the axes spread evenly.
pub(crate) struct Poses {
    /// Of each pose, how each joint moves a point at rest.
    joints: Vec<Vec<Motion>>,
}

/// `x -> turn x + shift`.
#[derive(Clone, Copy)]
struct Motion {
    turn: [V3; 3],
    shift: V3,
}

impl Motion {
    fn at(&self, p: V3) -> V3 {
        add(self.turn.map(|row| dot(row, p)), self.shift)
    }

    /// The turn by [`POSED`] about the unit vector `axis` through `pivot`.
    fn about(axis: V3, pivot: V3) -> Self {
        let (sin, cos) = POSED.sin_cos();
        let across = [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ];
        let turn = std::array::from_fn(|r| {
            std::array::from_fn(|c| {
                f32::from(r == c) * cos + sin * across[r][c] + (1.0 - cos) * axis[r] * axis[c]
            })
        });
        Self {
            turn,
            shift: sub(pivot, turn.map(|row: V3| dot(row, pivot))),
        }
    }

    /// This after `first`.
    fn after(&self, first: &Self) -> Self {
        let column = |c: usize| {
            self.turn
                .map(|row| (0..3).map(|k| row[k] * first.turn[k][c]).sum::<f32>())
        };
        let columns = [column(0), column(1), column(2)];
        Self {
            turn: std::array::from_fn(|r| columns.map(|c| c[r])),
            shift: self.at(first.shift),
        }
    }
}

impl Poses {
    pub fn new(skin: &Skin) -> Self {
        // A sequence of points that fills the square evenly wherever it is cut off: steps by
        // the powers of the plastic number's inverse.
        const STEP: [f64; 2] = [0.754_877_666_246_693, 0.569_840_290_998_053];
        let axis = |n: usize| {
            let [a, b] = STEP.map(|s| ((n + 1) as f64 * s).fract() as f32);
            let (z, around) = (2.0 * a - 1.0, std::f32::consts::TAU * b);
            let r = (1.0 - z * z).sqrt();
            [r * around.cos(), r * around.sin(), z]
        };
        let count = skin.parents.len();
        let pose = |k: usize| {
            let own = |j: u32| Motion::about(axis(k * count + j as usize), skin.pivots[j as usize]);
            let all = |j: u32| skin.up(j).skip(1).fold(own(j), |m, up| own(up).after(&m));
            (0..count as u32).map(all).collect()
        };
        Self {
            joints: (0..POSES).map(pose).collect(),
        }
    }

    /// How far the original triangles `owned` lie from the simplified ones, `result`, in these
    /// poses: the distance of their corners and centres from it, the percentile of them the
    /// shading error takes. Nothing where all move as one.
    pub fn apart(&self, v: Vertices, owned: &[[u32; 3]], result: &[[u32; 3]]) -> f32 {
        let mut joints = owned
            .iter()
            .chain(result)
            .flatten()
            .flat_map(|&i| v.moved[i as usize].iter().map(|x| x.0));
        let first = joints.next();
        if result.is_empty() || joints.all(|j| Some(j) == first) {
            return 0.0;
        }
        let mut corners: Vec<u32> = owned.iter().flatten().copied().collect();
        corners.sort_unstable();
        corners.dedup();
        let (mut stack, mut apart) = (Stack::default(), Vec::new());
        for pose in &self.joints {
            let at = |i: u32| {
                let p = v.pos[i as usize];
                v.moved[i as usize].iter().fold([0.0; 3], |sum, (j, w)| {
                    add(sum, scale(pose[j as usize].at(p), w))
                })
            };
            let set = TriSet::new(result.iter().map(|t| t.map(at)).collect());
            let centres = owned.iter().map(|t| centroid(&t.map(at)));
            let mut hint = u32::MAX;
            for p in corners.iter().map(|&i| at(i)).chain(centres) {
                let nearest = set.nearest(p, hint, &mut stack);
                hint = nearest.tri;
                apart.push(nearest.dist);
            }
        }
        let at = apart.len() * SHADING_PERCENTILE_PERCENT / 100;
        *apart.select_nth_unstable_by(at, f32::total_cmp).1
    }
}

/// The original surface, for the influences of vertices the simplifier placed.
pub(crate) struct Source<'a> {
    v: Vertices<'a>,
    tris: Vec<[u32; 3]>,
    set: TriSet,
}

impl<'a> Source<'a> {
    pub fn new(v: Vertices<'a>, tris: Vec<[u32; 3]>) -> Self {
        let set = TriSet::new(tris.iter().map(|&t| v.triangle(t)).collect());
        Self { v, tris, set }
    }

    /// What moves the original surface at `p`: of the triangles within `reach` that face as
    /// `normal` does, the nearest, blended over it. Through a thin limb the nearest alone may
    /// be the far side.
    pub fn at(
        &self,
        p: V3,
        normal: V3,
        reach: f32,
        stack: &mut Stack,
        near: &mut Vec<u32>,
    ) -> Influences {
        let nearest = self.set.nearest(p, u32::MAX, stack);
        self.set.within(p, nearest.dist.max(reach), stack, near);
        let faces = |s: u32| {
            let [a, b, c] = self.set.tris[s as usize];
            dot(cross(sub(b, a), sub(c, a)), normal) > 0.0
        };
        let from = |s: u32| {
            let [a, b, c] = self.set.tris[s as usize];
            closest_on_tri(p, a, b, c)
        };
        let s = near
            .iter()
            .copied()
            .filter(|&s| faces(s))
            .min_by(|&a, &b| from(a).0.total_cmp(&from(b).0).then(a.cmp(&b)))
            .unwrap_or(nearest.tri);
        let t = self.tris[s as usize];
        let (_, parts) = from(s);
        let blend = t.iter().zip(parts).flat_map(|(&v, part)| {
            self.v.moved[v as usize]
                .iter()
                .map(move |(j, w)| (j, w * part))
                .collect::<Vec<_>>()
        });
        Influences::of(blend).unwrap_or(self.v.moved[t[0] as usize])
    }
}

/// The influences of the vertices `result`, simplified from `input`, placed: those of the
/// `original` surface where they are, one for all vertices at a place. Of that surface only
/// the connected piece a vertex is of counts: where a character is made of parts that reach
/// into each other, a head into its neck, the nearest surface may be another joint's.
/// `reach` is how far the simplifier may have moved them from it.
pub(crate) fn of_placed(
    vs: &VertexStore,
    input: &[Tri],
    result: &SimplifyResult,
    original: Vec<[u32; 3]>,
    reach: f32,
) -> Vec<Influences> {
    let base = vs.len() as u32;
    let at = |v: u32| match v.checked_sub(base) {
        Some(new) => result.new_verts[new as usize].pos,
        None => vs.pos[v as usize],
    };
    let mut normals = vec![[0.0; 3]; result.wedges as usize];
    for (t, _) in &result.tris {
        let [a, b, c] = t.map(at);
        let normal = cross(sub(b, a), sub(c, a));
        for &v in t {
            if let Some(new) = v.checked_sub(base) {
                if let NewPid::Wedge(w) = result.new_verts[new as usize].pid {
                    normals[w as usize] = add(normals[w as usize], normal);
                }
            }
        }
    }
    // A place that was there keeps what moves it.
    let mut there: HashMap<u32, u32> = HashMap::new();
    for &v in input.iter().flat_map(|t| &t.v) {
        there
            .entry(vs.pid[v as usize])
            .and_modify(|x| *x = v.min(*x))
            .or_insert(v);
    }
    let v = Vertices {
        pos: &vs.pos,
        moved: &vs.skin,
    };
    let mut sources: HashMap<u32, Vec<[u32; 3]>> = HashMap::new();
    for t in original {
        sources.entry(vs.piece[t[0] as usize]).or_default().push(t);
    }
    // The original triangles follow their nearest cluster, which may be of another piece: one
    // that has none here is what its input is.
    let mut own: HashMap<u32, Vec<[u32; 3]>> = HashMap::new();
    for t in input {
        let piece = vs.piece[t.v[0] as usize];
        if !sources.contains_key(&piece) {
            own.entry(piece).or_default().push(t.v);
        }
    }
    sources.extend(own);
    let sources: HashMap<u32, Source> = sources
        .into_iter()
        .map(|(piece, t)| (piece, Source::new(v, t)))
        .collect();
    let (mut stack, mut near) = (Stack::default(), Vec::new());
    let mut wedges: Vec<Option<Influences>> = vec![None; result.wedges as usize];
    result
        .new_verts
        .iter()
        .map(|v| match v.pid {
            NewPid::Existing(p) => vs.skin[there[&p] as usize],
            NewPid::Wedge(w) => *wedges[w as usize].get_or_insert_with(|| {
                sources[&v.piece].at(v.pos, normals[w as usize], reach, &mut stack, &mut near)
            }),
        })
        .collect()
}
