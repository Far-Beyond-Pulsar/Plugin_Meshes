//! A binned surface-area-heuristic bounding volume hierarchy for the baker's
//! rays: millions of triangles, nearest hits with barycentrics.

use glam::Vec3;

const LEAF: usize = 4;
const BINS: usize = 16;
const PARALLEL: usize = 8192;
const STACK: usize = 128;

#[derive(Clone, Copy)]
struct Bounds {
    min: Vec3,
    max: Vec3,
}

impl Bounds {
    const EMPTY: Self = Self {
        min: Vec3::INFINITY,
        max: Vec3::NEG_INFINITY,
    };
    fn grow(&mut self, other: &Self) {
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }
    fn area(&self) -> f32 {
        let e = (self.max - self.min).max(Vec3::ZERO);
        e.x * e.y + e.y * e.z + e.z * e.x
    }
}

#[derive(Clone, Copy)]
struct Prim {
    bounds: Bounds,
    triangle: u32,
}

struct Node {
    bounds: Bounds,
    /// A leaf's first triangle, or an inner node's offset to its right child
    /// (the left child follows the node).
    first: u32,
    count: u32,
}

#[derive(Clone, Copy)]
struct Tri {
    a: Vec3,
    ab: Vec3,
    ac: Vec3,
    source: u32,
}

/// The nearest intersection of a ray.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub t: f32,
    /// Index of the triangle in the mesh.
    pub triangle: u32,
    /// Barycentrics of the second and third corner.
    pub u: f32,
    pub v: f32,
}

pub struct Bvh {
    nodes: Vec<Node>,
    triangles: Vec<Tri>,
}

fn build(prims: &mut [Prim], first: u32, depth: usize) -> Vec<Node> {
    let mut bounds = Bounds::EMPTY;
    let mut centres = Bounds::EMPTY;
    for p in prims.iter() {
        bounds.grow(&p.bounds);
        let c = (p.bounds.min + p.bounds.max) * 0.5;
        centres.grow(&Bounds { min: c, max: c });
    }
    if prims.len() <= LEAF {
        return vec![Node {
            bounds,
            first,
            count: prims.len() as u32,
        }];
    }
    let extent = centres.max - centres.min;
    let axis = if extent.x >= extent.y && extent.x >= extent.z {
        0
    } else if extent.y >= extent.z {
        1
    } else {
        2
    };
    // Past this depth, halving keeps the tree within the traversal stack.
    let split = if extent[axis] > 0.0 && depth < 64 {
        let scale = BINS as f32 / extent[axis];
        let bin = |p: &Prim| {
            let c = (p.bounds.min[axis] + p.bounds.max[axis]) * 0.5;
            (((c - centres.min[axis]) * scale) as usize).min(BINS - 1)
        };
        let mut bins = [(Bounds::EMPTY, 0usize); BINS];
        for p in prims.iter() {
            let b = &mut bins[bin(p)];
            b.0.grow(&p.bounds);
            b.1 += 1;
        }
        let mut right = [0.0f32; BINS];
        let (mut acc, mut n) = (Bounds::EMPTY, 0);
        for i in (1..BINS).rev() {
            acc.grow(&bins[i].0);
            n += bins[i].1;
            right[i] = acc.area() * n as f32;
        }
        let (mut acc, mut n) = (Bounds::EMPTY, 0);
        let mut best = (f32::INFINITY, 0);
        for i in 1..BINS {
            acc.grow(&bins[i - 1].0);
            n += bins[i - 1].1;
            let cost = acc.area() * n as f32 + right[i];
            if n > 0 && n < prims.len() && cost < best.0 {
                best = (cost, i);
            }
        }
        let mut mid = 0;
        for i in 0..prims.len() {
            if bin(&prims[i]) < best.1 {
                prims.swap(i, mid);
                mid += 1;
            }
        }
        mid
    } else {
        0
    };
    let split = if split == 0 || split == prims.len() {
        prims.len() / 2
    } else {
        split
    };
    let len = prims.len();
    let (a, b) = prims.split_at_mut(split);
    let (mut left, mut right) = if len > PARALLEL {
        rayon::join(
            || build(a, first, depth + 1),
            || build(b, first + split as u32, depth + 1),
        )
    } else {
        (
            build(a, first, depth + 1),
            build(b, first + split as u32, depth + 1),
        )
    };
    let mut nodes = Vec::with_capacity(1 + left.len() + right.len());
    nodes.push(Node {
        bounds,
        first: 1 + left.len() as u32,
        count: 0,
    });
    nodes.append(&mut left);
    nodes.append(&mut right);
    nodes
}

impl Bvh {
    pub fn new(positions: &[Vec3], indices: &[u32]) -> Self {
        let corner = |t: usize, c: usize| positions[indices[t * 3 + c] as usize];
        let mut prims: Vec<Prim> = (0..indices.len() / 3)
            .filter_map(|t| {
                let (a, b, c) = (corner(t, 0), corner(t, 1), corner(t, 2));
                let bounds = Bounds {
                    min: a.min(b).min(c),
                    max: a.max(b).max(c),
                };
                (bounds.min.is_finite() && bounds.max.is_finite()).then_some(Prim {
                    bounds,
                    triangle: t as u32,
                })
            })
            .collect();
        let nodes = if prims.is_empty() {
            Vec::new()
        } else {
            build(&mut prims, 0, 0)
        };
        let triangles = prims
            .iter()
            .map(|p| {
                let t = p.triangle as usize;
                let a = corner(t, 0);
                Tri {
                    a,
                    ab: corner(t, 1) - a,
                    ac: corner(t, 2) - a,
                    source: p.triangle,
                }
            })
            .collect();
        Self { nodes, triangles }
    }

    /// The nodes, root first, as a traversal reads them: bounds, `first` and
    /// `count` (a leaf's first triangle of [`Self::triangles`] and how many,
    /// or `0` and the offset to the right child, the left one following).
    pub fn nodes(&self) -> impl ExactSizeIterator<Item = (Vec3, Vec3, u32, u32)> + '_ {
        self.nodes
            .iter()
            .map(|n| (n.bounds.min, n.bounds.max, n.first, n.count))
    }

    /// The triangles in leaf order: a corner, the two edges from it, and the
    /// triangle's index in the mesh.
    pub fn triangles(&self) -> impl ExactSizeIterator<Item = (Vec3, Vec3, Vec3, u32)> + '_ {
        self.triangles.iter().map(|t| (t.a, t.ab, t.ac, t.source))
    }

    /// The first hit in order of distance, then triangle, after (`t_min`,
    /// `skip`) and before `t_max`: a ray that goes on from a hit meets each
    /// other triangle at that distance once. `skip` `u32::MAX`: from `t_min`.
    pub fn intersect(
        &self,
        origin: Vec3,
        direction: Vec3,
        t_min: f32,
        t_max: f32,
        skip: u32,
    ) -> Option<Hit> {
        if self.nodes.is_empty() {
            return None;
        }
        let inverse = direction.recip();
        let entry = |node: &Node, limit: f32| {
            let a = (node.bounds.min - origin) * inverse;
            let b = (node.bounds.max - origin) * inverse;
            let near = a.min(b).max_element().max(t_min);
            let far = a.max(b).min_element().min(limit);
            (near <= far).then_some(near)
        };
        let mut best: Option<Hit> = None;
        let mut limit = t_max;
        let mut stack = [0u32; STACK];
        let mut depth = 0usize;
        let mut at = 0u32;
        entry(&self.nodes[0], limit)?;
        loop {
            let node = &self.nodes[at as usize];
            if node.count > 0 {
                let first = node.first as usize;
                for tri in &self.triangles[first..first + node.count as usize] {
                    let p = direction.cross(tri.ac);
                    let det = tri.ab.dot(p);
                    if det == 0.0 {
                        continue;
                    }
                    let inv = 1.0 / det;
                    let s = origin - tri.a;
                    let u = s.dot(p) * inv;
                    if !(0.0..=1.0).contains(&u) {
                        continue;
                    }
                    let q = s.cross(tri.ab);
                    let v = direction.dot(q) * inv;
                    if v < 0.0 || u + v > 1.0 {
                        continue;
                    }
                    let t = tri.ac.dot(q) * inv;
                    let passed =
                        t < t_min || (t == t_min && skip != u32::MAX && tri.source <= skip);
                    let beyond = t >= t_max
                        || t > limit
                        || (t == limit && best.is_some_and(|b| tri.source >= b.triangle));
                    if passed || beyond {
                        continue;
                    }
                    limit = t;
                    best = Some(Hit {
                        t,
                        triangle: tri.source,
                        u,
                        v,
                    });
                }
            } else {
                let (left, right) = (at + 1, at + node.first);
                let l = entry(&self.nodes[left as usize], limit);
                let r = entry(&self.nodes[right as usize], limit);
                match (l, r) {
                    (Some(l), Some(r)) => {
                        let (near, far) = if l <= r { (left, right) } else { (right, left) };
                        stack[depth] = far;
                        depth += 1;
                        at = near;
                        continue;
                    }
                    (Some(_), None) => {
                        at = left;
                        continue;
                    }
                    (None, Some(_)) => {
                        at = right;
                        continue;
                    }
                    (None, None) => {}
                }
            }
            if depth == 0 {
                return best;
            }
            depth -= 1;
            at = stack[depth];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_hits_match_a_linear_search() {
        let mut state = 7u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32
        };
        let positions: Vec<Vec3> = (0..600)
            .flat_map(|_| {
                let c = Vec3::new(next(), next(), next()) * 10.0;
                [
                    c,
                    c + Vec3::new(next(), next(), next()),
                    c + Vec3::new(next(), next(), next()),
                ]
            })
            .collect();
        let indices: Vec<u32> = (0..positions.len() as u32).collect();
        let bvh = Bvh::new(&positions, &indices);
        let single: Vec<Bvh> = (0..600)
            .map(|t| Bvh::new(&positions[t * 3..t * 3 + 3], &[0, 1, 2]))
            .collect();
        let mut hits = 0;
        for _ in 0..400 {
            let o = Vec3::new(next(), next(), next()) * 14.0 - 2.0;
            let d = (Vec3::new(next(), next(), next()) * 10.0 - o).normalize();
            let found = bvh.intersect(o, d, 0.0, f32::INFINITY, u32::MAX);
            let expected = single
                .iter()
                .filter_map(|s| s.intersect(o, d, 0.0, f32::INFINITY, u32::MAX))
                .map(|h| h.t)
                .min_by(f32::total_cmp);
            assert_eq!(found.map(|h| h.t), expected);
            hits += found.is_some() as u32;
        }
        assert!(hits > 50);
    }
}
