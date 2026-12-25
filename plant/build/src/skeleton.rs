//! Bark as curves with a radius, and tubes re-meshed from them.
//!
//! An edge collapse or a vertex cluster cannot reduce a thin tube: past a few sides a ring
//! collapses onto its own axis and the tube keeps its place but loses its width (covered area fell
//! to 0.33 to 0.68 of the full branch's). A twig, a limb or a trunk is a curve with a radius, so it
//! is reduced as one: [`curves`] reads the curve out of the mesh, [`tube`] builds a tube around a
//! simplified copy of it with as many sides as its width on screen needs and the same area.
//!
//! # Reading the curve
//!
//! Edge distance from one end of the piece is a height over its surface; the level sets of that
//! height are its rings. Between two consecutive heights the surface falls into connected bands,
//! one per branch: the bands and the rings between them are the piece's skeleton graph (the Reeb
//! graph of the distance: Lazarus, Verroust, "Level set diagrams of polyhedral objects", 1999). A
//! ring's centroid is a point of the curve. A stretch's radius is its band's surface area over
//! `2 pi` times its length, so the tube built around it has the band's area: a convex tube covers
//! a quarter of its surface seen from all around (Cauchy), so equal area is equal cover.

use std::collections::{BinaryHeap, HashMap};

use crate::fidelity::{Proto, Vertex, V3};

/// Heights a piece is cut at, at most (its ring spacing is its length over this, or its mean
/// radius times [`RING_SPACING`], whichever is longer).
const MAX_RINGS: f32 = 256.0;
const RING_SPACING: f32 = 2.0;
/// A piece whose curves are shorter than this many times their mean radius is not a tube.
const MIN_SLENDER: f32 = 8.0;

/// One point of a curve: where, how thick, and the texture coordinate of the bark there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node {
    pub p: V3,
    pub r: f32,
    pub uv: [f32; 2],
}

/// A bark curve, its thick end first, and the surface area of the bark it stands for.
#[derive(Clone, Debug, PartialEq)]
pub struct Curve {
    pub nodes: Vec<Node>,
    pub area: f32,
    pub material: u32,
}

impl Curve {
    pub fn length(&self) -> f32 {
        self.nodes.windows(2).map(|w| dist(w[0].p, w[1].p)).sum()
    }

    /// The curve under an affine placement: its radii scale as the square root of the area does
    /// on the average of the axes (a placement of a plant is a rotation and one scale).
    pub fn placed(&self, m: &[[f32; 4]; 3]) -> Self {
        let scale = mean_scale(m);
        Self {
            nodes: self
                .nodes
                .iter()
                .map(|n| Node {
                    p: apply(m, n.p),
                    r: n.r * scale,
                    uv: n.uv,
                })
                .collect(),
            area: self.area * scale * scale,
            material: self.material,
        }
    }
}

pub(crate) fn mean_scale(m: &[[f32; 4]; 3]) -> f32 {
    crate::source::det3(m).abs().cbrt()
}

pub(crate) fn apply(m: &[[f32; 4]; 3], p: V3) -> V3 {
    std::array::from_fn(|r| m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3])
}

pub(crate) fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub(crate) fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub(crate) fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub(crate) fn length(a: V3) -> f32 {
    dot(a, a).sqrt()
}
pub(crate) fn dist(a: V3, b: V3) -> f32 {
    length(sub(a, b))
}
pub(crate) fn unit(a: V3) -> Option<V3> {
    let l = length(a);
    (l > 1e-20).then(|| a.map(|x| x / l))
}
fn lerp(a: V3, b: V3, t: f32) -> V3 {
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t)
}

fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        parent[x as usize] = parent[parent[x as usize] as usize];
        x = parent[x as usize];
    }
    x
}

fn union(parent: &mut [u32], a: u32, b: u32) {
    let (a, b) = (find(parent, a), find(parent, b));
    // The smaller index stands for the set, whatever the order of the unions.
    parent[a.max(b) as usize] = a.min(b);
}

/// Edge distance of every welded vertex from `start` (infinite where unreachable).
fn distances(adjacent: &[Vec<(u32, f32)>], start: u32) -> Vec<f32> {
    let mut d = vec![f32::INFINITY; adjacent.len()];
    let mut heap = BinaryHeap::new();
    d[start as usize] = 0.0;
    heap.push((std::cmp::Reverse(0u32), start));
    while let Some((std::cmp::Reverse(bits), v)) = heap.pop() {
        let at = f32::from_bits(bits);
        if at > d[v as usize] {
            continue;
        }
        for &(w, l) in &adjacent[v as usize] {
            if at + l < d[w as usize] {
                d[w as usize] = at + l;
                // Distances are not negative: their bit patterns order as they do.
                heap.push((std::cmp::Reverse((at + l).to_bits()), w));
            }
        }
    }
    d
}

/// The area of a triangle of area `area` whose corners have heights `h` (ascending) below `at`.
fn area_below(h: [f32; 3], area: f32, at: f32) -> f32 {
    let [a, b, c] = h;
    if at <= a {
        0.0
    } else if at >= c {
        area
    } else if at < b {
        area * (at - a) * (at - a) / ((b - a) * (c - a))
    } else {
        area * (1.0 - (c - at) * (c - at) / ((c - a) * (c - b)))
    }
}

/// The curves of one connected piece of bark (the module doc); `None` when it is no tube (a lump,
/// a plate) or has no size.
pub fn curves(piece: &Proto) -> Option<Vec<Curve>> {
    let mut first = HashMap::new();
    let mut points: Vec<V3> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let weld: Vec<u32> = piece
        .verts
        .iter()
        .map(|v| {
            *first.entry(v.p.map(f32::to_bits)).or_insert_with(|| {
                points.push(v.p);
                uvs.push(v.uv);
                points.len() as u32 - 1
            })
        })
        .collect();
    let tris: Vec<[u32; 3]> = piece
        .tris
        .iter()
        .map(|t| t.map(|v| weld[v as usize]))
        .filter(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0])
        .collect();
    if tris.is_empty() {
        return None;
    }
    let mut adjacent: Vec<Vec<(u32, f32)>> = vec![Vec::new(); points.len()];
    for t in &tris {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            let l = dist(points[a as usize], points[b as usize]);
            adjacent[a as usize].push((b, l));
            adjacent[b as usize].push((a, l));
        }
    }
    let farthest = |d: &[f32]| {
        (0..d.len() as u32)
            .filter(|&v| d[v as usize].is_finite())
            .max_by(|&a, &b| d[a as usize].total_cmp(&d[b as usize]).then(b.cmp(&a)))
    };
    let start = farthest(&distances(&adjacent, tris[0][0]))?;
    let height = distances(&adjacent, start);
    let top = height[farthest(&height)? as usize];
    let areas: Vec<f32> = tris
        .iter()
        .map(|t| {
            0.5 * length(cross(
                sub(points[t[1] as usize], points[t[0] as usize]),
                sub(points[t[2] as usize], points[t[0] as usize]),
            ))
        })
        .collect();
    let total: f32 = areas.iter().sum();
    if top <= 0.0 || total <= 0.0 {
        return None;
    }
    let mean_radius = total / (std::f32::consts::TAU * top);
    let bands = (top / (RING_SPACING * mean_radius))
        .clamp(1.0, MAX_RINGS)
        .floor() as u32;
    let step = top / bands as f32;
    let band_of = |h: f32| ((h / step) as u32).min(bands - 1);

    // A triangle has one part in every band its heights reach; parts joined across a shared edge
    // in the same band are one branch there.
    let mut offset: Vec<u32> = Vec::with_capacity(tris.len() + 1);
    let mut reach: Vec<(u32, u32)> = Vec::with_capacity(tris.len());
    let mut parts = 0u32;
    for t in &tris {
        let h = t.map(|v| height[v as usize]);
        let (lo, hi) = (
            band_of(h[0].min(h[1]).min(h[2])),
            band_of(h[0].max(h[1]).max(h[2])),
        );
        offset.push(parts);
        reach.push((lo, hi));
        parts += hi - lo + 1;
    }
    let mut parent: Vec<u32> = (0..parts).collect();
    let mut edges: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for (ti, t) in tris.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            edges
                .entry((a.min(b), a.max(b)))
                .or_default()
                .push(ti as u32);
        }
    }
    for (ti, t) in tris.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            let (ha, hb) = (height[a as usize], height[b as usize]);
            for &other in &edges[&(a.min(b), a.max(b))] {
                if other as usize <= ti {
                    continue;
                }
                for band in band_of(ha.min(hb))..=band_of(ha.max(hb)) {
                    union(
                        &mut parent,
                        offset[ti] + band - reach[ti].0,
                        offset[other as usize] + band - reach[other as usize].0,
                    );
                }
            }
        }
    }

    // Per branch of a band: its area, the rings at its ends, its lowest and highest corner.
    #[derive(Default, Clone)]
    struct Band {
        area: f32,
        rings: Vec<u32>,
        low: (f32, V3),
        high: (f32, V3),
    }
    // Per ring: its length, its weighted middle, the texture coordinate nearest it, the bands it parts.
    #[derive(Default, Clone)]
    struct Ring {
        length: f32,
        middle: V3,
        uv: [f32; 2],
        uv_from: f32,
        bands: [u32; 2],
    }
    let mut ids: HashMap<u32, u32> = HashMap::new();
    let mut nodes: Vec<Band> = Vec::new();
    let mut rings: Vec<Ring> = Vec::new();
    let mut ring_ids: HashMap<(u32, u32), u32> = HashMap::new();
    for (ti, t) in tris.iter().enumerate() {
        let mut c = t.map(|v| (height[v as usize], points[v as usize], uvs[v as usize]));
        c.sort_by(|a, b| a.0.total_cmp(&b.0));
        let h = [c[0].0, c[1].0, c[2].0];
        let (lo, hi) = reach[ti];
        let mut before = 0.0;
        let mut below = u32::MAX;
        for band in lo..=hi {
            let root = find(&mut parent, offset[ti] + band - lo);
            let id = *ids.entry(root).or_insert_with(|| {
                nodes.push(Band {
                    low: (f32::INFINITY, [0.0; 3]),
                    high: (f32::NEG_INFINITY, [0.0; 3]),
                    ..Band::default()
                });
                nodes.len() as u32 - 1
            });
            let upto = if band == hi {
                areas[ti]
            } else {
                area_below(h, areas[ti], (band + 1) as f32 * step)
            };
            let node = &mut nodes[id as usize];
            node.area += (upto - before).max(0.0);
            before = upto;
            for &(hv, p, _) in &c {
                if band_of(hv) == band {
                    if hv < node.low.0 {
                        node.low = (hv, p);
                    }
                    if hv > node.high.0 {
                        node.high = (hv, p);
                    }
                }
            }
            if below != u32::MAX {
                // The ring between the band below and this one crosses the triangle at `at`.
                let at = band as f32 * step;
                let ring = *ring_ids.entry((below, id)).or_insert_with(|| {
                    rings.push(Ring {
                        uv_from: f32::INFINITY,
                        bands: [below, id],
                        ..Ring::default()
                    });
                    rings.len() as u32 - 1
                });
                let cut = |a: usize, b: usize| {
                    let span = h[b] - h[a];
                    let s = if span > 0.0 {
                        ((at - h[a]) / span).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    lerp(c[a].1, c[b].1, s)
                };
                let (p, q) = (cut(0, 2), if at < h[1] { cut(0, 1) } else { cut(1, 2) });
                let l = dist(p, q);
                let r = &mut rings[ring as usize];
                r.length += l;
                for k in 0..3 {
                    r.middle[k] += l * 0.5 * (p[k] + q[k]);
                }
                for &(hv, _, uv) in &c {
                    if (hv - at).abs() < r.uv_from {
                        (r.uv, r.uv_from) = (uv, (hv - at).abs());
                    }
                }
            }
            below = id;
        }
    }
    for (i, ring) in rings.iter_mut().enumerate() {
        ring.middle = ring.middle.map(|x| x / ring.length.max(1e-30));
        for band in ring.bands {
            nodes[band as usize].rings.push(i as u32);
        }
    }

    // The skeleton: a vertex per ring and per end, an edge per stretch, its radius from its area.
    let mut at: Vec<V3> = rings.iter().map(|r| r.middle).collect();
    let mut uv: Vec<[f32; 2]> = rings.iter().map(|r| r.uv).collect();
    // Its ends, its radius, the area of the bark it stands for.
    let mut stretches: Vec<(u32, u32, f32, f32)> = Vec::new();
    let any_uv = uvs[start as usize];
    for (i, node) in nodes.iter().enumerate() {
        let mut ends = node.rings.clone();
        match node.rings.len() {
            // The whole piece is one band: its two ends.
            0 => {
                for p in [node.low.1, node.high.1] {
                    ends.push(at.len() as u32);
                    at.push(p);
                    uv.push(any_uv);
                }
            }
            // An end: straight on from its last ring as far as its farthest corner lies (the corner
            // itself is on the rim, not on the curve).
            1 => {
                let ring = &rings[node.rings[0] as usize];
                let over = ring.bands[1] == i as u32;
                let corner = if over { node.high.1 } else { node.low.1 };
                let before = &nodes[ring.bands[usize::from(!over)] as usize].rings;
                let on = before
                    .iter()
                    .find(|&&r| r != node.rings[0])
                    .and_then(|&r| unit(sub(ring.middle, rings[r as usize].middle)));
                let to = sub(corner, ring.middle);
                ends.push(at.len() as u32);
                at.push(match on.map(|d| (d, dot(d, to))) {
                    Some((d, reach)) if reach > 0.0 => {
                        std::array::from_fn(|k| ring.middle[k] + d[k] * reach)
                    }
                    _ => corner,
                });
                uv.push(ring.uv);
            }
            _ => {}
        }
        if ends.len() < 2 {
            continue;
        }
        let span: f32 = ends[1..]
            .iter()
            .map(|&e| dist(at[ends[0] as usize], at[e as usize]))
            .sum();
        if span <= 0.0 {
            continue;
        }
        // A short end cap holds more area than its length says: its ring's own girth bounds it.
        let girth = node
            .rings
            .iter()
            .map(|&r| rings[r as usize].length)
            .fold(0.0, f32::max);
        let r = (node.area / span).min(if girth > 0.0 {
            1.5 * girth
        } else {
            f32::INFINITY
        }) / std::f32::consts::TAU;
        stretches.extend(ends[1..].iter().map(|&e| {
            (
                ends[0],
                e,
                r,
                node.area * dist(at[ends[0] as usize], at[e as usize]) / span,
            )
        }));
    }
    let long: f32 = stretches
        .iter()
        .map(|s| dist(at[s.0 as usize], at[s.1 as usize]))
        .sum();
    if long <= 0.0 || long < MIN_SLENDER * total / (std::f32::consts::TAU * long) {
        return None;
    }

    // The graph as paths that use every stretch once: each follows the straightest thick stretch on.
    let mut around: Vec<Vec<u32>> = vec![Vec::new(); at.len()];
    for (i, s) in stretches.iter().enumerate() {
        around[s.0 as usize].push(i as u32);
        around[s.1 as usize].push(i as u32);
    }
    let mut used = vec![false; stretches.len()];
    let material = piece.tri_material.first().copied().unwrap_or(0);
    let mut out = Vec::new();
    let ends: Vec<u32> = (0..at.len() as u32)
        .filter(|&v| around[v as usize].len() == 1)
        .collect();
    let mut starts: Vec<u32> = ends;
    starts.sort_by(|&a, &b| {
        stretches[around[b as usize][0] as usize]
            .2
            .total_cmp(&stretches[around[a as usize][0] as usize].2)
            .then(a.cmp(&b))
    });
    starts.extend(0..at.len() as u32);
    for from in starts {
        while let Some(&next) = around[from as usize].iter().find(|&&e| !used[e as usize]) {
            let (mut v, mut edge) = (from, next);
            let mut path = vec![from];
            let mut radii: Vec<f32> = Vec::new();
            let mut area = 0.0;
            loop {
                used[edge as usize] = true;
                let s = stretches[edge as usize];
                let to = if s.0 == v { s.1 } else { s.0 };
                let along = sub(at[to as usize], at[v as usize]);
                area += s.3;
                radii.push(s.2);
                path.push(to);
                v = to;
                let score = |e: u32| {
                    let n = stretches[e as usize];
                    let onto = if n.0 == v { n.1 } else { n.0 };
                    let turn = dot(
                        unit(along).unwrap_or([0.0; 3]),
                        unit(sub(at[onto as usize], at[v as usize])).unwrap_or([0.0; 3]),
                    );
                    n.2 * (1.5 + turn)
                };
                let Some(&on) = around[v as usize]
                    .iter()
                    .filter(|&&e| !used[e as usize])
                    .max_by(|&&a, &&b| score(a).total_cmp(&score(b)).then(b.cmp(&a)))
                else {
                    break;
                };
                edge = on;
            }
            let last = radii.len() - 1;
            let mut nodes: Vec<Node> = path
                .iter()
                .enumerate()
                .map(|(i, &v)| Node {
                    p: at[v as usize],
                    r: 0.5 * (radii[i.min(last)] + radii[i.saturating_sub(1)]),
                    uv: uv[v as usize],
                })
                .collect();
            if nodes[0].r < nodes[nodes.len() - 1].r {
                nodes.reverse();
            }
            out.push(Curve {
                nodes,
                area,
                material,
            });
        }
    }
    // A bump on the bark is a branch no longer than it is wide: its area goes to the real ones.
    if out.len() > 1 {
        let real = |c: &Curve| c.length() >= 2.0 * c.nodes.iter().map(|n| n.r).fold(0.0, f32::max);
        if out.iter().any(real) {
            out.retain(real);
        }
        let kept: f32 = out.iter().map(|c| c.area).sum();
        for c in &mut out {
            c.area *= total / kept.max(1e-30);
        }
    }
    (!out.is_empty()).then_some(out)
}

/// `nodes` without the ones a straight, evenly tapering stretch passes within `tolerance` of
/// (Ramer, 1972; Douglas, Peucker, 1973), the radius a fourth coordinate.
pub fn straightened(nodes: &[Node], tolerance: f32) -> Vec<Node> {
    if nodes.len() < 3 {
        return nodes.to_vec();
    }
    let mut keep = vec![false; nodes.len()];
    keep[0] = true;
    keep[nodes.len() - 1] = true;
    let mut stack = vec![(0usize, nodes.len() - 1)];
    while let Some((a, b)) = stack.pop() {
        let (na, nb) = (nodes[a], nodes[b]);
        let along = sub(nb.p, na.p);
        let l2 = dot(along, along);
        let mut worst = (tolerance, 0usize);
        for (i, n) in nodes.iter().enumerate().take(b).skip(a + 1) {
            let t = if l2 > 0.0 {
                (dot(sub(n.p, na.p), along) / l2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let off = dist(n.p, lerp(na.p, nb.p, t)).max((n.r - (na.r + (nb.r - na.r) * t)).abs());
            if off > worst.0 {
                worst = (off, i);
            }
        }
        if worst.1 > 0 {
            keep[worst.1] = true;
            stack.push((a, worst.1));
            stack.push((worst.1, b));
        }
    }
    nodes
        .iter()
        .zip(&keep)
        .filter(|(_, &k)| k)
        .map(|(n, _)| *n)
        .collect()
}

/// Sides a tube of radius `r` needs so its outline is within `tolerance` of a circle's.
pub fn sides(r: f32, tolerance: f32, most: u32) -> u32 {
    if tolerance >= 0.5 * r {
        return 3;
    }
    ((std::f32::consts::PI / (1.0 - tolerance / r).acos()).ceil() as u32).clamp(3, most.max(3))
}

/// How a curve is meshed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TubeShape {
    /// How far the curve, its radius and its outline may move.
    pub tolerance: f32,
    /// Every radius times this (the correction of the covered area).
    pub widen: f32,
    /// A thin end narrows to a point (half the triangles for the same area). Not for a tube that is
    /// widened along its normals when it is drawn: a point has no width to widen.
    pub pointed: bool,
}

/// Appends the tube around `curve`, straightened, its surface area kept (`widen` 1). Always closed
/// around, three sides at least: bark is drawn from its outside only, and a sheet of it is nothing
/// seen from behind or edge-on. (Strips turning along the curve were measured: no fewer triangles
/// for the same picture, and whole twigs missing from some directions.)
pub fn tube(out: &mut Proto, curve: &Curve, shape: &TubeShape) {
    let nodes = straightened(&curve.nodes, shape.tolerance);
    let cone = |w: &[Node]| std::f32::consts::PI * (w[0].r + w[1].r) * dist(w[0].p, w[1].p);
    let area: f32 = nodes.windows(2).map(cone).sum();
    if nodes.len() < 2 || area <= 0.0 {
        return;
    }
    let widen = shape.widen * curve.area / area;
    // A frame carried along the curve without twist.
    let mut side = [0.0f32; 3];
    let mut run: Option<(u32, u32)> = None; // the last ring's first vertex, and its sides
    let last = nodes.len() - 2;
    for (i, w) in nodes.windows(2).enumerate() {
        let Some(along) = unit(sub(w[1].p, w[0].p)) else {
            continue;
        };
        let kept = sub(side, along.map(|x| x * dot(side, along)));
        side = unit(kept)
            .filter(|_| length(kept) > 1e-3)
            .unwrap_or_else(|| {
                let axis = if along[1].abs() < 0.9 {
                    [0.0, 1.0, 0.0]
                } else {
                    [1.0, 0.0, 0.0]
                };
                unit(cross(along, axis)).unwrap_or([1.0, 0.0, 0.0])
            });
        let up = cross(along, side);
        let (r0, r1) = (w[0].r * widen, w[1].r * widen);
        let n = sides(r0.max(r1), shape.tolerance, 24);
        // A polygon of the circle's girth.
        let corner = std::f32::consts::PI / (n as f32 * (std::f32::consts::PI / n as f32).sin());
        let mut ring = |node: &Node, r: f32| {
            let base = out.verts.len() as u32;
            for k in 0..n {
                let (s, c) = (k as f32 / n as f32 * std::f32::consts::TAU).sin_cos();
                let d: V3 = std::array::from_fn(|x| side[x] * c + up[x] * s);
                out.verts.push(Vertex {
                    p: std::array::from_fn(|x| node.p[x] + d[x] * r * corner),
                    n: d,
                    uv: node.uv,
                });
            }
            base
        };
        if shape.pointed && i == last && n == 3 {
            let from = ring(&w[0], r0 + r1);
            let tip = out.verts.len() as u32;
            out.verts.push(Vertex {
                p: w[1].p,
                n: along,
                uv: w[1].uv,
            });
            for k in 0..n {
                out.tris.push([from + k, from + (k + 1) % n, tip]);
                out.tri_material.push(curve.material);
            }
            continue;
        }
        let from = match run {
            Some((base, sides)) if sides == n => base,
            _ => ring(&w[0], r0),
        };
        let to = ring(&w[1], r1);
        for k in 0..n {
            let (a, b) = (k, (k + 1) % n);
            out.tris
                .extend([[from + a, from + b, to + b], [from + a, to + b, to + a]]);
            out.tri_material.extend([curve.material; 2]);
        }
        run = Some((to, n));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tube of `sides` around the points of `path`, `r(t)` thick at the share `t` of the way.
    fn pipe(path: &[V3], sides: u32, r: impl Fn(f32) -> f32) -> Proto {
        let mut p = Proto::default();
        for (i, &c) in path.iter().enumerate() {
            let along = unit(sub(
                path[(i + 1).min(path.len() - 1)],
                path[i.saturating_sub(1)],
            ))
            .unwrap();
            let side = unit(cross(along, [0.0, 0.0, 1.0])).unwrap();
            let up = cross(along, side);
            for k in 0..sides {
                let (s, co) = (k as f32 / sides as f32 * std::f32::consts::TAU).sin_cos();
                let n: V3 = std::array::from_fn(|x| side[x] * co + up[x] * s);
                let radius = r(i as f32 / (path.len() - 1) as f32);
                p.verts.push(Vertex {
                    p: std::array::from_fn(|x| c[x] + n[x] * radius),
                    n,
                    uv: [0.0; 2],
                });
            }
        }
        for i in 0..path.len() as u32 - 1 {
            for k in 0..sides {
                let (a, b) = (i * sides + k, i * sides + (k + 1) % sides);
                p.tris
                    .extend([[a, b, b + sides], [a, b + sides, a + sides]]);
            }
        }
        p.tri_material = vec![0; p.tris.len()];
        p
    }

    fn arc(n: usize) -> Vec<V3> {
        (0..n)
            .map(|i| {
                let t = i as f32 / (n - 1) as f32 * 1.5;
                [t.sin(), 1.0 - t.cos(), 0.0]
            })
            .collect()
    }

    fn area(p: &Proto) -> f32 {
        crate::leaf::area_and_middle(p).0
    }

    /// A bent, tapering tube is one curve down its middle, its thick end first, its length, radii
    /// and area the tube's.
    #[test]
    fn a_tube_is_read_as_its_curve() {
        let p = pipe(&arc(40), 8, |t| 0.03 - 0.02 * t);
        let c = curves(&p).expect("a tube");
        assert_eq!(c.len(), 1);
        let c = &c[0];
        assert!((c.length() / 1.5 - 1.0).abs() < 0.03, "{}", c.length());
        assert!((c.area / area(&p) - 1.0).abs() < 1e-3);
        assert!(
            c.nodes[0].r > 0.025 && c.nodes[c.nodes.len() - 1].r < 0.015,
            "{:?}",
            c.nodes
        );
        for n in &c.nodes[1..c.nodes.len() - 1] {
            let off = (length(sub(n.p, [0.0, 1.0, 0.0])) - 1.0).abs();
            assert!(off < 0.006 && n.p[2].abs() < 0.006, "{n:?}");
        }
        assert_eq!(curves(&p), Some(vec![c.clone()]), "deterministic");
    }

    /// Two branches off one trunk are more than one curve, all the area among them; a cube is none.
    #[test]
    fn a_fork_is_several_curves_and_a_lump_is_none() {
        // A Y of three thin walls sharing an edge ring: a trunk whose top ring is split in two.
        let trunk = pipe(&[[0.0; 3], [0.0, 1.0, 0.0], [0.0, 2.0, 0.0]], 8, |_| 0.05);
        let mut p = trunk.clone();
        let ring = 16u32;
        for (dx, from) in [(-0.6f32, 0u32), (0.6, 4)] {
            // Five corners of the top ring, carried away and closed around.
            let corners: Vec<u32> = (0..5).map(|k| ring + (from + k) % 8).collect();
            let base = p.verts.len() as u32;
            for &c in &corners {
                let v = p.verts[c as usize];
                p.verts.push(Vertex {
                    p: [v.p[0] + dx, v.p[1] + 1.0, v.p[2]],
                    ..v
                });
            }
            for k in 0..5u32 {
                let j = (k + 1) % 5;
                p.tris.extend([
                    [corners[k as usize], corners[j as usize], base + j],
                    [corners[k as usize], base + j, base + k],
                ]);
            }
        }
        p.tri_material = vec![0; p.tris.len()];
        let c = curves(&p).expect("a fork");
        assert!(c.len() >= 2, "{}", c.len());
        assert!((c.iter().map(|c| c.area).sum::<f32>() / area(&p) - 1.0).abs() < 1e-3);
        // A ball: rings of a sphere from pole to pole.
        let lump = pipe(
            &(0..=12)
                .map(|i| [-(i as f32 / 12.0 * std::f32::consts::PI).cos(), 0.0, 0.0])
                .collect::<Vec<_>>(),
            12,
            |t| (t * std::f32::consts::PI).sin().max(1e-3),
        );
        assert!(curves(&lump).is_none());
        assert!(curves(&Proto::default()).is_none());
    }

    /// A re-meshed tube has fewer triangles the more may move, never fewer than a three-sided one's,
    /// always the curve's area, and faces outward.
    #[test]
    fn a_tube_is_built_again_with_its_area() {
        let p = pipe(&arc(60), 12, |t| 0.03 - 0.01 * t);
        let c = curves(&p).unwrap().remove(0);
        let mut last = p.tris.len();
        for tolerance in [0.001, 0.005, 0.02, 0.1, 1.0] {
            for pointed in [false, true] {
                let mut out = Proto::default();
                tube(
                    &mut out,
                    &c,
                    &TubeShape {
                        tolerance,
                        widen: 1.0,
                        pointed,
                    },
                );
                assert!(out.tris.len() <= last, "{} after {last}", out.tris.len());
                assert!(
                    (area(&out) / area(&p) - 1.0).abs() < 0.08,
                    "{tolerance}: {}",
                    area(&out) / area(&p)
                );
                let outward = out
                    .tris
                    .iter()
                    .filter(|t| {
                        let [a, b, d] = t.map(|i| out.verts[i as usize]);
                        let n: V3 = std::array::from_fn(|k| a.n[k] + b.n[k] + d.n[k]);
                        dot(cross(sub(b.p, a.p), sub(d.p, a.p)), n) > 0.0
                    })
                    .count();
                assert_eq!(outward, out.tris.len());
                last = out.tris.len();
            }
        }
        assert_eq!(last, 3, "one stretch to a point");
    }

    #[test]
    fn a_straight_run_keeps_its_ends_alone() {
        let nodes: Vec<Node> = (0..9)
            .map(|i| Node {
                p: [i as f32, 0.0, if i == 4 { 0.5 } else { 0.0 }],
                r: 0.1,
                uv: [0.0; 2],
            })
            .collect();
        assert_eq!(straightened(&nodes, 1.0).len(), 2);
        assert_eq!(straightened(&nodes, 0.45).len(), 3);
        assert_eq!((sides(1.0, 0.9, 24), sides(1.0, 1e-6, 24)), (3, 24));
    }
}
