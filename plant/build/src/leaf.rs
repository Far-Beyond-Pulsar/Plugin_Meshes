//! A foliage piece in fewer triangles: levels of its own, each with how far its outline is off.
//!
//! A leaf a few pixels wide is its outline. An edge collapse keeps the corners it starts with, so
//! its last levels (one to six triangles) are slivers of the leaf; here a flat piece also gets
//! levels made for its outline: a kite through both tips and its widest place, then two and three
//! places across. All candidates are judged alike and the best of each size is kept.
//!
//! **How far a level is off** is measured on its picture, as everything merged is: the area where
//! only one of the two is seen, over the length of the piece's outline, along the piece's own three
//! axes, the level at the piece's area. That is the mean distance its outline moved.

use crate::cook::sub_proto;
use crate::fidelity::{Proto, Vertex, V3};
use crate::levels::build_levels;
use crate::picture::fill;
use crate::skeleton::{cross, dist, dot, length, sub, unit};

/// Cells along the longest side of a piece's picture, and the places its width is read at.
const CELLS: f32 = 96.0;
const PLACES: usize = 24;
/// Most places across an outline level (`2 n` triangles).
const MOST_ACROSS: usize = 3;
/// A piece thicker than this share of its width is not flat.
const FLAT: f32 = 0.6;

/// One level of a piece.
#[derive(Clone, Debug)]
pub struct Level {
    pub proto: Proto,
    /// The mean distance its outline is off the piece's, in the piece's units (module doc).
    pub error: f32,
    pub area: f32,
}

pub(crate) fn area_and_middle(p: &Proto) -> (f32, V3) {
    let (mut area, mut sum) = (0.0f64, [0.0f64; 3]);
    for t in &p.tris {
        let [a, b, c] = t.map(|i| p.verts[i as usize].p);
        let w = 0.5 * f64::from(length(cross(sub(b, a), sub(c, a))));
        area += w;
        for k in 0..3 {
            sum[k] += w * f64::from(a[k] + b[k] + c[k]) / 3.0;
        }
    }
    (area as f32, sum.map(|x| (x / area.max(1e-30)) as f32))
}

/// The direction a piece covers most in: its triangles' area vectors, all turned to one side.
pub(crate) fn facing(p: &Proto) -> Option<V3> {
    let mut sum = [0.0f32; 3];
    for t in &p.tris {
        let [a, b, c] = t.map(|i| p.verts[i as usize].p);
        let n = cross(sub(b, a), sub(c, a));
        let s = if dot(n, sum) < 0.0 { -1.0 } else { 1.0 };
        sum = std::array::from_fn(|k| sum[k] + s * n[k]);
    }
    unit(sum)
}

/// The piece's axes: along it, across it, through it.
pub(crate) fn axes(p: &Proto) -> Option<[V3; 3]> {
    let along = crate::cook::principal_axis(p).0;
    let faces = facing(p)?;
    let through = unit(sub(faces, along.map(|x| x * dot(along, faces))))?;
    Some([along, cross(through, along), through])
}

/// The mean distance `level`, grown about its middle to `area`, is off `piece` (module doc).
fn off(piece: &Proto, level: &Proto, area: f32, axes: &[V3; 3]) -> f32 {
    let (own, middle) = area_and_middle(level);
    if own <= 0.0 {
        return f32::INFINITY;
    }
    let grow = (area / own).sqrt();
    let to = area_and_middle(piece).1;
    let grown = Proto {
        verts: level
            .verts
            .iter()
            .map(|v| Vertex {
                p: std::array::from_fn(|k| to[k] + (v.p[k] - middle[k]) * grow),
                ..*v
            })
            .collect(),
        tris: level.tris.clone(),
        tri_material: level.tri_material.clone(),
    };
    let (mut differ, mut rim) = (0.0f64, 0.0f64);
    for (u, v) in [(axes[0], axes[1]), (axes[0], axes[2]), (axes[1], axes[2])] {
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for q in piece.verts.iter().chain(&grown.verts) {
            for (k, a) in [u, v].into_iter().enumerate() {
                lo[k] = lo[k].min(dot(q.p, a));
                hi[k] = hi[k].max(dot(q.p, a));
            }
        }
        let cell = (hi[0] - lo[0]).max(hi[1] - lo[1]) / CELLS;
        if cell.is_nan() || cell <= 0.0 {
            continue;
        }
        let (columns, rows) = (
            ((hi[0] - lo[0]) / cell).ceil() as usize + 2,
            ((hi[1] - lo[1]) / cell).ceil() as usize + 2,
        );
        let at = (u, v, [lo[0] - cell, lo[1] - cell]);
        let (a, b) = (
            fill(piece, at, cell, columns, rows),
            fill(&grown, at, cell, columns, rows),
        );
        let (d, r) = a.differ(&b);
        differ += d as f64 * f64::from(cell * cell);
        rim += r as f64 * f64::from(cell);
    }
    if rim > 0.0 {
        (differ / rim) as f32
    } else {
        f32::INFINITY
    }
}

/// Outline levels of a flat piece: `n` places across, then both tips (module doc).
pub(crate) fn outlines(piece: &Proto, axes: &[V3; 3]) -> Vec<Proto> {
    let [along, across, through] = *axes;
    let on = |p: V3| [dot(p, along), dot(p, across), dot(p, through)];
    let points: Vec<[f32; 3]> = piece.verts.iter().map(|v| on(v.p)).collect();
    let range = |k: usize| {
        points.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| {
            (lo.min(p[k]), hi.max(p[k]))
        })
    };
    let ((from, to), (left, right), (down, up)) = (range(0), range(1), range(2));
    if to <= from || up - down > FLAT * (right - left) {
        return Vec::new();
    }
    // The width and the height of the surface at each place along it.
    let place = |i: usize| from + (to - from) * i as f32 / (PLACES - 1) as f32;
    let mut wide = [(f32::MAX, f32::MIN); PLACES];
    let mut high = [(0.0f32, 0.0f32); PLACES];
    for t in &piece.tris {
        let c = t.map(|i| points[i as usize]);
        for k in 0..3 {
            let (a, b) = (c[k], c[(k + 1) % 3]);
            let (lo, hi) = (a[0].min(b[0]), a[0].max(b[0]));
            for i in 0..PLACES {
                // The tips themselves are read a little inside.
                let x = place(i).clamp(from + 1e-3 * (to - from), to - 1e-3 * (to - from));
                if x < lo || x > hi || hi <= lo {
                    continue;
                }
                let s = (x - a[0]) / (b[0] - a[0]);
                let (y, z) = (a[1] + (b[1] - a[1]) * s, a[2] + (b[2] - a[2]) * s);
                wide[i] = (wide[i].0.min(y), wide[i].1.max(y));
                high[i] = (high[i].0 + z, high[i].1 + 1.0);
            }
        }
    }
    if high.iter().any(|h| h.1 == 0.0) {
        return Vec::new();
    }
    let mid = |i: usize| 0.5 * (wide[i].0 + wide[i].1);
    // How far straight edges through the places are off the width, summed over the places.
    let cost = |stops: &[usize]| -> f32 {
        let mut sum = 0.0;
        let ends = |i: usize| {
            if i == 0 || i == PLACES - 1 {
                (mid(i), mid(i))
            } else {
                wide[i]
            }
        };
        for w in stops.windows(2) {
            let (a, b) = (ends(w[0]), ends(w[1]));
            for i in w[0]..w[1] {
                let s = (i - w[0]) as f32 / (w[1] - w[0]) as f32;
                sum += (a.0 + (b.0 - a.0) * s - wide[i].0).abs()
                    + (a.1 + (b.1 - a.1) * s - wide[i].1).abs();
            }
        }
        sum
    };
    let mut out = Vec::new();
    for n in 1..=MOST_ACROSS {
        let mut stops: Vec<usize> = (0..=n).collect();
        stops.push(PLACES - 1);
        let mut best = (f32::INFINITY, stops.clone());
        // Every choice of n places in order.
        loop {
            let c = cost(&stops);
            if c < best.0 {
                best = (c, stops.clone());
            }
            let Some(k) = (1..=n).rev().find(|&k| stops[k] < PLACES - 1 - (n + 1 - k)) else {
                break;
            };
            stops[k] += 1;
            for j in k + 1..=n {
                stops[j] = stops[j - 1] + 1;
            }
        }
        let mut proto = Proto::default();
        let mut put = |i: usize, y: f32| {
            let (x, z) = (place(i), high[i].0 / high[i].1);
            let p: V3 = std::array::from_fn(|k| along[k] * x + across[k] * y + through[k] * z);
            let near = piece
                .verts
                .iter()
                .min_by(|a, b| dist(a.p, p).total_cmp(&dist(b.p, p)));
            proto.verts.push(Vertex {
                p,
                ..near.copied().unwrap_or_default()
            });
        };
        let stops = best.1;
        put(0, mid(0));
        for &i in &stops[1..=n] {
            put(i, wide[i].0);
            put(i, wide[i].1);
        }
        put(PLACES - 1, mid(PLACES - 1));
        let last = 2 * n as u32 + 1;
        proto.tris.push([0, 1, 2]);
        for k in 0..n as u32 - 1 {
            let a = 1 + 2 * k;
            proto
                .tris
                .extend([[a, a + 2, a + 1], [a + 1, a + 2, a + 3]]);
        }
        proto.tris.push([last - 2, last, last - 1]);
        // Seen from the side the piece's own triangles are.
        let facing: f32 = piece
            .tris
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| piece.verts[i as usize].p);
                dot(cross(sub(b, a), sub(c, a)), through)
            })
            .sum();
        let [a, b, c] = proto.tris[0].map(|i| proto.verts[i as usize].p);
        if dot(cross(sub(b, a), sub(c, a)), through) * facing < 0.0 {
            for t in &mut proto.tris {
                t.swap(1, 2);
            }
        }
        proto.tri_material =
            vec![piece.tri_material.first().copied().unwrap_or(0); proto.tris.len()];
        out.push(proto);
    }
    out
}

/// The levels of `piece`, finest first: triangles fall and errors rise strictly. `sheet`: a piece
/// of foliage, which may become an outline (a closed lump of bark may not).
pub fn levels(piece: &Proto, sheet: bool) -> Vec<Level> {
    let (area, _) = area_and_middle(piece);
    let axes = axes(piece);
    let mut all: Vec<Level> = build_levels(piece)
        .into_iter()
        .enumerate()
        .map(|(i, l)| {
            let whole = Proto {
                verts: piece.verts.clone(),
                tris: l.tris,
                tri_material: l.tri_material,
            };
            let proto = sub_proto(&whole, &(0..whole.tris.len()).collect::<Vec<_>>());
            let error = match &axes {
                _ if i == 0 => 0.0,
                Some(axes) => off(piece, &proto, area, axes),
                None => l.error,
            };
            Level {
                area: area_and_middle(&proto).0,
                proto,
                error,
            }
        })
        .collect();
    if let Some(axes) = axes.filter(|_| sheet) {
        all.extend(outlines(piece, &axes).into_iter().map(|proto| Level {
            area: area_and_middle(&proto).0,
            error: off(piece, &proto, area, &axes),
            proto,
        }));
    }
    all.retain(|l| l.area > 1e-3 * area && l.error.is_finite());
    all.sort_by(|a, b| {
        a.proto
            .tris
            .len()
            .cmp(&b.proto.tris.len())
            .then(a.error.total_cmp(&b.error))
    });
    // From the coarsest: a level of more triangles is worth its place only when it is less off.
    let mut out: Vec<Level> = Vec::new();
    for l in all {
        if out.last().is_none_or(|last| l.error < last.error) {
            out.push(l);
        }
    }
    out.reverse();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lens-shaped leaf along x, one long, `half` wide to each side, curled by `curl`.
    fn lens(half: f32, curl: f32) -> Proto {
        let mut p = Proto::default();
        let n = 32u32;
        for i in 0..=n {
            let t = i as f32 / n as f32;
            for s in [-1.0f32, 0.0, 1.0] {
                p.verts.push(Vertex {
                    p: [t, s * half * (std::f32::consts::PI * t).sin(), curl * t * t],
                    n: [0.0, 0.0, 1.0],
                    uv: [t, s],
                });
            }
        }
        for i in 0..n {
            for k in 0..2 {
                let a = 3 * i + k;
                p.tris.extend([[a, a + 3, a + 4], [a, a + 4, a + 1]]);
            }
        }
        p.tri_material = vec![1; p.tris.len()];
        p
    }

    /// A leaf goes down to two triangles; triangles fall, how far its outline is off rises, and
    /// two triangles are within a few hundredths of its length.
    #[test]
    fn a_leaf_becomes_a_kite() {
        for p in [lens(0.25, 0.0), lens(0.3, 0.2)] {
            let l = levels(&p, true);
            assert!(l[0].proto.tris.len() <= p.tris.len());
            assert_eq!(l[0].error, 0.0);
            for w in l.windows(2) {
                assert!(w[1].proto.tris.len() < w[0].proto.tris.len() && w[1].error > w[0].error);
            }
            let two = l.iter().find(|l| l.proto.tris.len() == 2).expect("a kite");
            assert!(two.error < 0.05, "{}", two.error);
            // It faces the way the leaf does, in the leaf's material.
            for k in l.iter() {
                for (t, &m) in k.proto.tris.iter().zip(&k.proto.tri_material) {
                    let [a, b, c] = t.map(|i| k.proto.verts[i as usize].p);
                    let up = cross(sub(b, a), sub(c, a))[2];
                    let was = cross(
                        sub(p.verts[3].p, p.verts[0].p),
                        sub(p.verts[4].p, p.verts[0].p),
                    )[2];
                    assert!(m == 1 && (up * was >= 0.0 || up.abs() < 1e-7), "{up} {was}");
                }
            }
        }
    }

    /// A lump is no sheet: no outline stands for it.
    #[test]
    fn a_thick_piece_has_no_outline() {
        let mut p = lens(0.1, 0.0);
        let sheet = p.clone();
        for (k, z) in [0.1f32, -0.1].into_iter().enumerate() {
            let base = p.verts.len() as u32;
            p.verts.extend(sheet.verts.iter().map(|v| Vertex {
                p: [v.p[0], v.p[1], z],
                ..*v
            }));
            p.tris.extend(sheet.tris.iter().map(|t| {
                if k == 0 {
                    t.map(|i| i + base)
                } else {
                    [t[0] + base, t[2] + base, t[1] + base]
                }
            }));
        }
        p.tri_material = vec![1; p.tris.len()];
        assert!(outlines(&p, &axes(&p).unwrap()).is_empty());
    }
}
