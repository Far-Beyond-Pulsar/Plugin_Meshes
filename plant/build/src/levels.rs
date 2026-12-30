//! Geometry levels of a prototype and the projected-error choice between them
//! (`docs/public/docs/engine-dev/geometry/clade.md`, cook stage 6 "L1", and the cull's level rule of section 3.4,
//! here as its CPU twin).
//!
//! A level is the prototype's triangles simplified (meshoptimizer, absolute error, each material
//! on its own so bark never eats a leaf), down by halves until nothing shrinks. Its `error` is the
//! simplifier's largest deviation in the prototype's units; a placement multiplies it by its
//! largest axis scale. [`choose`] picks, per placement, the coarsest level whose error projects
//! under `pixel_error` pixels at the placement's nearest point to the eye.
//!
//! A level also stores `grow`, the enlargement about the prototype's centre that gives it back
//! L0's one-sided area: a simplified leaf shrinks inward, and a placement
//! drawn with `grow` keeps its coverage ([`apply`] with `grow` on).
//!
//! Not yet here (stage 6's other parts): the acceptance by rendered coverage over 26 views and
//! the card levels (L2, L3).

use crate::fidelity::{Camera, Placement, Plant, Proto, V3};
use rayon::prelude::*;

#[derive(Clone, Debug, Default)]
pub struct Level {
    pub tris: Vec<[u32; 3]>,
    pub tri_material: Vec<u32>,
    /// Largest deviation from the prototype, in its own units.
    pub error: f32,
    /// Enlargement about the prototype's centre that restores L0's area (1 at L0, at most 4).
    pub grow: f32,
    /// How far `grow` moves the prototype's farthest point, in its own units: the level's error
    /// when it is drawn grown is the larger of this and `error`.
    pub grow_error: f32,
}

/// Every vertex mapped to the first vertex at the same position, so the simplifier sees one
/// surface where the source split corners for normals or uvs.
fn weld(proto: &Proto) -> Vec<u32> {
    let mut first = std::collections::HashMap::new();
    proto
        .verts
        .iter()
        .enumerate()
        .map(|(i, v)| *first.entry(v.p.map(f32::to_bits)).or_insert(i as u32))
        .collect()
}

/// Per material of `proto`, ascending: the welded indices of its triangles.
fn material_indices(proto: &Proto) -> Vec<(u32, Vec<u32>)> {
    let remap = weld(proto);
    let mut materials: Vec<u32> = proto.tri_material.clone();
    materials.sort_unstable();
    materials.dedup();
    materials
        .iter()
        .map(|&m| {
            let idx = proto
                .tris
                .iter()
                .zip(&proto.tri_material)
                .filter(|(_, &tm)| tm == m)
                .flat_map(|(t, _)| t.map(|i| remap[i as usize]))
                .collect();
            (m, idx)
        })
        .collect()
}

/// L0 (the prototype) and its simplified levels, coarsest last.
pub fn build_levels(proto: &Proto) -> Vec<Level> {
    let l0 = Level {
        tris: proto.tris.clone(),
        tri_material: proto.tri_material.clone(),
        error: 0.0,
        grow: 1.0,
        grow_error: 0.0,
    };
    if proto.tris.len() < 4 {
        return vec![l0];
    }
    let positions: Vec<f32> = proto.verts.iter().flat_map(|v| v.p).collect();
    let bytes: &[u8] = bytemuck::cast_slice(&positions);
    let Ok(adapter) = meshopt::VertexDataAdapter::new(bytes, 12, 0) else {
        return vec![l0];
    };
    let per_mat = material_indices(proto);
    let a0 = area(proto, &proto.tris);
    let (centre, _) = proto_sphere(proto);
    let reach = proto
        .verts
        .iter()
        .map(|v| dist(v.p, centre))
        .fold(0.0, f32::max);
    // meshoptimizer's scale for relative errors: the bounding box's largest side.
    let extent = {
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for v in &proto.verts {
            for i in 0..3 {
                lo[i] = lo[i].min(v.p[i]);
                hi[i] = hi[i].max(v.p[i]);
            }
        }
        (0..3).map(|i| hi[i] - lo[i]).fold(0.0, f32::max)
    };
    let mut levels = vec![l0];
    let mut targets: Vec<usize> = per_mat.iter().map(|(_, idx)| idx.len() / 3 / 2).collect();
    loop {
        let mut level = Level::default();
        let mut shrank = false;
        for (k, (m, idx)) in per_mat.iter().enumerate() {
            let prev = levels
                .last()
                .unwrap()
                .tri_material
                .iter()
                .filter(|&&tm| tm == *m)
                .count();
            let target = targets[k].max(1);
            let mut err = 0.0f32;
            let mut out = meshopt::simplify(
                idx,
                &adapter,
                target * 3,
                f32::MAX,
                meshopt::SimplifyOptions::ErrorAbsolute,
                Some(&mut err),
            );
            if out.is_empty() || out.len() / 3 >= prev {
                // Topology stops the simplifier (thin tubes, separate pieces): cluster vertices
                // instead. Its own error estimate misses what vanishes (a twig collapsed to nothing),
                // so the level's error is measured: the farthest source vertex of this material from
                // the simplified surface.
                let mut rel = 0.0f32;
                let sloppy =
                    meshopt::simplify_sloppy(idx, &adapter, target * 3, f32::MAX, Some(&mut rel));
                if !sloppy.is_empty() && sloppy.len() / 3 < prev {
                    err = (rel * extent).max(deviation(proto, idx, &sloppy));
                    out = sloppy;
                }
            }
            let n = out.len() / 3;
            let (out, err) = if n == 0 || n >= prev {
                // This material cannot shrink further: keep the previous level's triangles.
                let prev_level = levels.last().unwrap();
                let keep: Vec<[u32; 3]> = prev_level
                    .tris
                    .iter()
                    .zip(&prev_level.tri_material)
                    .filter(|(_, &tm)| tm == *m)
                    .map(|(t, _)| *t)
                    .collect();
                (
                    keep.into_iter().flatten().collect::<Vec<u32>>(),
                    prev_level.error,
                )
            } else {
                shrank = true;
                (out, err)
            };
            level.error = level.error.max(err);
            for t in out.as_chunks::<3>().0 {
                level.tris.push(*t);
                level.tri_material.push(*m);
            }
            targets[k] /= 2;
        }
        if !shrank {
            break;
        }
        level.grow = (a0 / area(proto, &level.tris).max(1e-30))
            .sqrt()
            .clamp(1.0, 4.0);
        level.grow_error = (level.grow - 1.0) * reach;
        levels.push(level);
    }
    levels
}

/// The farthest vertex of the source triangles `source` (welded indices) from the triangles
/// `simplified`: a one-sided Hausdorff distance, what a level loses (a piece that collapses to
/// nothing is as far as the nearest surface left).
fn deviation(proto: &Proto, source: &[u32], simplified: &[u32]) -> f32 {
    let tris: Vec<[V3; 3]> = simplified
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| t.map(|i| proto.verts[i as usize].p))
        .collect();
    let mut verts = source.to_vec();
    verts.sort_unstable();
    verts.dedup();
    let points: Vec<V3> = verts.iter().map(|&v| proto.verts[v as usize].p).collect();
    distance_to_surface(&points, &tris)
}

/// The largest distance from any of `points` to the surface `tris`: a one-sided Hausdorff distance
/// sampled at the points (infinite when there are points and no surface, 0 for no points). A
/// triangle whose bounding sphere is farther from a point than the nearest found so far is skipped
/// without the exact test. The same value on any number of threads (a maximum of minima).
pub fn distance_to_surface(points: &[V3], tris: &[[V3; 3]]) -> f32 {
    if points.is_empty() {
        return 0.0;
    }
    if tris.is_empty() {
        return f32::INFINITY;
    }
    let bounds: Vec<(V3, f32)> = tris
        .iter()
        .map(|t| {
            let c: V3 = std::array::from_fn(|k| (t[0][k] + t[1][k] + t[2][k]) / 3.0);
            (c, dist(c, t[0]).max(dist(c, t[1])).max(dist(c, t[2])))
        })
        .collect();
    points
        .par_iter()
        .map(|&p| {
            let mut best = f32::INFINITY;
            for (t, &(c, r)) in tris.iter().zip(&bounds) {
                if dist(p, c) - r >= best {
                    continue;
                }
                best = best.min(point_triangle(p, t));
                if best <= 0.0 {
                    break;
                }
            }
            best
        })
        .reduce(|| 0.0f32, f32::max)
}

/// Distance from `p` to the triangle `t` (Ericson, "Real-Time Collision Detection", 5.1.5).
fn point_triangle(p: V3, t: &[V3; 3]) -> f32 {
    let sub = |a: V3, b: V3| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: V3, b: V3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let [a, b, c] = *t;
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    let closest = if d1 <= 0.0 && d2 <= 0.0 {
        a
    } else {
        let bp = sub(p, b);
        let (d3, d4) = (dot(ab, bp), dot(ac, bp));
        let cp = sub(p, c);
        let (d5, d6) = (dot(ab, cp), dot(ac, cp));
        let (vc, vb, va) = (d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4);
        let along = |o: V3, e: V3, s: f32| [o[0] + e[0] * s, o[1] + e[1] * s, o[2] + e[2] * s];
        if d3 >= 0.0 && d4 <= d3 {
            b
        } else if d6 >= 0.0 && d5 <= d6 {
            c
        } else if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
            along(a, ab, d1 / (d1 - d3))
        } else if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
            along(a, ac, d2 / (d2 - d6))
        } else if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
            along(b, sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6)))
        } else {
            let denom = 1.0 / (va + vb + vc);
            let (v, w) = (vb * denom, vc * denom);
            [
                a[0] + ab[0] * v + ac[0] * w,
                a[1] + ab[1] * v + ac[1] * w,
                a[2] + ab[2] * v + ac[2] * w,
            ]
        }
    };
    dist(p, closest)
}

fn dist(a: V3, b: V3) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// One-sided area of `tris`.
fn area(proto: &Proto, tris: &[[u32; 3]]) -> f32 {
    tris.iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| proto.verts[i as usize].p);
            let (u, v) = (
                [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
                [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
            );
            let n = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt()
        })
        .sum()
}

/// Centre and radius of the prototype's bounding box.
fn proto_sphere(p: &Proto) -> (V3, f32) {
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for v in &p.verts {
        for i in 0..3 {
            lo[i] = lo[i].min(v.p[i]);
            hi[i] = hi[i].max(v.p[i]);
        }
    }
    let c = [
        (lo[0] + hi[0]) * 0.5,
        (lo[1] + hi[1]) * 0.5,
        (lo[2] + hi[2]) * 0.5,
    ];
    (c, dist(lo, hi) * 0.5)
}

fn largest_scale(m: &[[f32; 4]; 3]) -> f32 {
    (0..3)
        .map(|c| (m[0][c] * m[0][c] + m[1][c] * m[1][c] + m[2][c] * m[2][c]).sqrt())
        .fold(0.0, f32::max)
}

/// The level each placement draws: the coarsest whose `error x scale` projects under
/// `pixel_error` pixels at the distance from the eye to the placement's bounding sphere. With
/// `grow` the levels are drawn grown, and their error counts the growth too.
pub fn choose(
    plant: &Plant,
    levels: &[Vec<Level>],
    cam: &Camera,
    h: u32,
    pixel_error: f32,
    grow: bool,
) -> Vec<usize> {
    let spheres: Vec<(V3, f32)> = plant.protos.iter().map(proto_sphere).collect();
    let px_at_unit = cam.scale(h);
    plant
        .placements
        .iter()
        .map(|pl| {
            let (c, r) = spheres[pl.proto as usize];
            let s = largest_scale(&pl.m);
            let wc: V3 = std::array::from_fn(|k| {
                pl.m[k][0] * c[0] + pl.m[k][1] * c[1] + pl.m[k][2] * c[2] + pl.m[k][3]
            });
            let d = ((wc[0] - cam.eye[0]).powi(2)
                + (wc[1] - cam.eye[1]).powi(2)
                + (wc[2] - cam.eye[2]).powi(2))
            .sqrt();
            let dist = (d - r * s).max(1e-3);
            let px_per_unit = px_at_unit / dist * s;
            let chain = &levels[pl.proto as usize];
            (0..chain.len())
                .rev()
                .find(|&l| {
                    let e = if grow {
                        chain[l].error.max(chain[l].grow_error)
                    } else {
                        chain[l].error
                    };
                    e * px_per_unit <= pixel_error
                })
                .unwrap_or(0)
        })
        .collect()
}

/// The plant as drawn with the chosen levels: one prototype per (prototype, level) used. With
/// `grow` each placement is enlarged about its prototype's centre by its level's `grow`.
pub fn apply(plant: &Plant, levels: &[Vec<Level>], chosen: &[usize], grow: bool) -> Plant {
    let centres: Vec<V3> = plant.protos.iter().map(|p| proto_sphere(p).0).collect();
    let mut index = std::collections::HashMap::new();
    let mut out = Plant {
        protos: Vec::new(),
        placements: Vec::with_capacity(plant.placements.len()),
        materials: plant.materials.clone(),
    };
    for (pl, &l) in plant.placements.iter().zip(chosen) {
        let key = (pl.proto, l);
        let id = *index.entry(key).or_insert_with(|| {
            let lv = &levels[pl.proto as usize][l];
            out.protos.push(Proto {
                verts: plant.protos[pl.proto as usize].verts.clone(),
                tris: lv.tris.clone(),
                tri_material: lv.tri_material.clone(),
            });
            out.protos.len() as u32 - 1
        });
        let g = if grow {
            levels[pl.proto as usize][l].grow
        } else {
            1.0
        };
        let mut m = pl.m;
        if g != 1.0 {
            // world = M (c + g (p - c)) + t = g M p + (1 - g) M c + t
            let c = centres[pl.proto as usize];
            for (r, row) in m.iter_mut().enumerate() {
                let mc = pl.m[r][0] * c[0] + pl.m[r][1] * c[1] + pl.m[r][2] * c[2];
                for v in row.iter_mut().take(3) {
                    *v *= g;
                }
                row[3] = pl.m[r][3] + (1.0 - g) * mc;
            }
        }
        out.placements.push(Placement { proto: id, m });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fidelity::Vertex;

    /// A finely tessellated square (n x n quads) in the xy plane.
    fn sheet(n: u32) -> Proto {
        let mut p = Proto::default();
        for y in 0..=n {
            for x in 0..=n {
                p.verts.push(Vertex {
                    p: [x as f32 / n as f32, y as f32 / n as f32, 0.0],
                    n: [0.0, 0.0, 1.0],
                    uv: [0.0; 2],
                });
            }
        }
        for y in 0..n {
            for x in 0..n {
                let i = y * (n + 1) + x;
                p.tris.push([i, i + 1, i + n + 2]);
                p.tris.push([i, i + n + 2, i + n + 1]);
                p.tri_material.extend([0, 0]);
            }
        }
        p
    }

    #[test]
    fn levels_shrink_and_errors_grow() {
        let l = build_levels(&sheet(16));
        assert!(l.len() >= 3, "{}", l.len());
        for w in l.windows(2) {
            assert!(w[1].tris.len() < w[0].tris.len());
            assert!(w[1].error >= w[0].error);
        }
    }

    /// A disc (a leaf's outline) loses area as it is simplified; `grow` gives it back.
    #[test]
    fn grow_restores_the_area() {
        let mut p = Proto::default();
        p.verts.push(Vertex {
            p: [0.0; 3],
            n: [0.0, 0.0, 1.0],
            uv: [0.0; 2],
        });
        let k = 96;
        for i in 0..k {
            let a = i as f32 / k as f32 * std::f32::consts::TAU;
            p.verts.push(Vertex {
                p: [a.cos(), a.sin(), 0.0],
                n: [0.0, 0.0, 1.0],
                uv: [0.0; 2],
            });
            p.tris.push([0, 1 + i, 1 + (i + 1) % k]);
            p.tri_material.push(0);
        }
        let levels = build_levels(&p);
        let a0 = area(&p, &p.tris);
        assert!(levels.len() > 2);
        for l in &levels {
            let a = area(&p, &l.tris);
            assert!(l.grow >= 1.0);
            if l.grow < 4.0 {
                assert!(
                    (a * l.grow * l.grow / a0 - 1.0).abs() < 1e-3,
                    "{a} {} {a0}",
                    l.grow
                );
            }
            assert!(
                (l.grow_error - (l.grow - 1.0)).abs() < 1e-4,
                "reach 1: {} {}",
                l.grow_error,
                l.grow
            );
        }
    }

    /// The sampled one-sided distance: a point above a triangle is its height away, one beside it
    /// its distance to the edge; no surface is infinitely far; no points are nowhere.
    #[test]
    fn the_distance_to_a_surface_is_the_farthest_points() {
        let tri = [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]];
        assert!(distance_to_surface(&[[0.2, 0.2, 0.0]], &tri) < 1e-6);
        assert!(
            (distance_to_surface(&[[0.2, 0.2, 0.5], [0.1, 0.1, 0.25]], &tri) - 0.5).abs() < 1e-6
        );
        assert!((distance_to_surface(&[[-2.0, 0.5, 0.0]], &tri) - 2.0).abs() < 1e-6);
        assert_eq!(distance_to_surface(&[[0.0; 3]], &[]), f32::INFINITY);
        assert_eq!(distance_to_surface(&[], &tri), 0.0);
        // A far triangle listed first does not hide a near one.
        let two = [
            [[9.0, 9.0, 9.0], [10.0, 9.0, 9.0], [9.0, 10.0, 9.0]],
            tri[0],
        ];
        assert!((distance_to_surface(&[[0.2, 0.2, 0.5]], &two) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn far_placements_take_coarser_levels() {
        let proto = sheet(16);
        let levels = vec![build_levels(&proto)];
        let far = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -500.0],
        ];
        let near = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -3.0],
        ];
        let plant = Plant {
            protos: vec![proto],
            placements: vec![
                Placement { proto: 0, m: near },
                Placement { proto: 0, m: far },
            ],
            materials: vec![],
        };
        let cam = Camera {
            eye: [0.5, 0.5, 0.0],
            yaw: 0.0,
            pitch: 0.0,
            fov_y: std::f32::consts::FRAC_PI_4,
        };
        let c = choose(&plant, &levels, &cam, 720, 1.0, false);
        assert!(c[1] >= c[0], "{c:?}");
        let drawn = apply(&plant, &levels, &c, false);
        assert!(drawn.triangles() <= plant.triangles());
    }
}
