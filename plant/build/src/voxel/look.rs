//! What a cell looks like: the mean albedo of what is in it, how much of that is foliage, and how
//! its surfaces are turned.
//!
//! The normals are held as one ellipsoid (Heitz, Dupuy, Crassin, Dachsbacher, "The SGGX microflake
//! distribution", 2015): a symmetric 3x3 matrix, six numbers, with `sqrt(d . S d)` the share of the
//! surface seen along `d`. It has no sign, as a leaf has none: a surface is lit on the side that is
//! seen. Its axes are those of the normals' second moment, its lengths the area measured along each,
//! so the area seen is exact along the three axes.

use crate::fidelity::{Light, V3};
use crate::skeleton::{cross, dot, unit};

/// No surface is thinner than this, squared, in the ellipsoid: a plane has a normal to sample.
const ROUGH: f32 = 1e-3;
/// Directions a side the mean light is taken over.
const LIT_STEPS: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    /// Linear, the mean over the surface in the cell.
    pub albedo: V3,
    /// The share of that surface which is foliage; the rest is bark.
    pub leafy: f32,
    /// The normals' ellipsoid: xx, yy, zz, xy, yz, zx.
    pub normals: [f32; 6],
}

/// `n n^T`, as [`Look::normals`] orders it.
pub(crate) fn outer(n: V3) -> [f32; 6] {
    [n[0] * n[0], n[1] * n[1], n[2] * n[2], n[0] * n[1], n[1] * n[2], n[2] * n[0]]
}

fn times(s: &[f32; 6], v: V3) -> V3 {
    [s[0] * v[0] + s[3] * v[1] + s[5] * v[2], s[3] * v[0] + s[1] * v[1] + s[4] * v[2], s[5] * v[0] + s[4] * v[1] + s[2] * v[2]]
}

/// The axes of a symmetric matrix (Jacobi's rotations), of unit length and square to each other.
pub(crate) fn own_axes(m: [f32; 6]) -> [V3; 3] {
    let mut a = [[m[0], m[3], m[5]], [m[3], m[1], m[4]], [m[5], m[4], m[2]]];
    let mut axes: [V3; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for (p, q) in [(0, 1), (0, 2), (1, 2)].into_iter().cycle().take(18) {
        if a[p][q].abs() < 1e-9 {
            continue;
        }
        let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
        let c = 1.0 / (t * t + 1.0).sqrt();
        let s = t * c;
        for row in &mut a {
            (row[p], row[q]) = (c * row[p] - s * row[q], s * row[p] + c * row[q]);
        }
        let (x, y) = (a[p], a[q]);
        a[p] = std::array::from_fn(|k| c * x[k] - s * y[k]);
        a[q] = std::array::from_fn(|k| s * x[k] + c * y[k]);
        let (x, y) = (axes[p], axes[q]);
        axes[p] = std::array::from_fn(|k| c * x[k] - s * y[k]);
        axes[q] = std::array::from_fn(|k| s * x[k] + c * y[k]);
    }
    axes
}

impl Look {
    /// `across[k]`: the share of the surface seen along `axes[k]`.
    pub(crate) fn new(albedo: V3, leafy: f32, axes: [V3; 3], across: V3) -> Self {
        let mut normals = [ROUGH, ROUGH, ROUGH, 0.0, 0.0, 0.0];
        for (a, s) in axes.into_iter().zip(across) {
            let part = outer(a);
            normals = std::array::from_fn(|k| normals[k] + s * s * part[k]);
        }
        Self { albedo, leafy, normals }
    }

    /// A normal of the surface seen from `toward` (unit, to the viewer), chosen by `u` in 0..1: over
    /// all `u`, each normal as often as its surface is seen.
    pub fn normal_toward(&self, toward: V3, u: [f32; 2]) -> V3 {
        let (radius, turn) = (u[0].sqrt(), std::f32::consts::TAU * u[1]);
        let (a, b, c) = (radius * turn.cos(), radius * turn.sin(), (1.0 - u[0]).max(0.0).sqrt());
        let up = if toward[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
        let k = unit(cross(up, toward)).unwrap_or([1.0, 0.0, 0.0]);
        let j = cross(toward, k);
        let [sk, sj, si] = [k, j, toward].map(|x| times(&self.normals, x));
        let (kk, jj, ii, kj, ki, ji) = (dot(k, sk), dot(j, sj), dot(toward, si), dot(k, sj), dot(k, si), dot(j, si));
        let det = (kk * jj * ii - kj * kj * ii - ki * ki * jj - ji * ji * kk + 2.0 * kj * ki * ji).max(0.0).sqrt();
        let (long, flat) = (1.0 / ii.sqrt(), (jj * ii - ji * ji).max(1e-12).sqrt());
        let on = [a * det / flat - b * long * (ki * ji - kj * ii) / flat + c * long * ki, b * flat * long + c * long * ji, c * long * ii];
        unit(std::array::from_fn(|x| on[0] * k[x] + on[1] * j[x] + on[2] * toward[x])).unwrap_or(toward)
    }

    /// The share of its albedo a surface of normal `n` shows, as [`crate::fidelity`] lights it.
    pub(crate) fn lit(n: V3, light: &Light) -> f32 {
        light.ambient + (1.0 - light.ambient) * dot(n, light.to_light).max(0.0)
    }

    /// The mean of [`Self::lit`] over the surface seen from `toward`.
    pub fn mean_lit(&self, toward: V3, light: &Light) -> f32 {
        let step = |i: u32| (i as f32 + 0.5) / LIT_STEPS as f32;
        let sum: f32 = (0..LIT_STEPS * LIT_STEPS).map(|i| Self::lit(self.normal_toward(toward, [step(i % LIT_STEPS), step(i / LIT_STEPS)]), light)).sum();
        sum / (LIT_STEPS * LIT_STEPS) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The look of a surface with these normals, each of the same area.
    fn of(normals: &[V3]) -> Look {
        let n = normals.len() as f32;
        let second = normals.iter().fold([0.0f32; 6], |s, &x| std::array::from_fn(|k| s[k] + outer(x)[k] / n));
        let axes = own_axes(second);
        Look::new([1.0; 3], 1.0, axes, axes.map(|a| normals.iter().map(|&x| dot(x, a).abs()).sum::<f32>() / n))
    }

    #[test]
    fn a_plane_keeps_its_normal_and_shows_the_side_that_is_seen() {
        let n = unit([1.0, 2.0, 3.0]).unwrap();
        for toward in [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]] {
            for u in [[0.1, 0.2], [0.5, 0.7], [0.8, 0.4]] {
                let got = of(&[n]).normal_toward(toward, u);
                assert!((dot(got, n) * toward[2]) > 0.97, "{got:?}");
            }
        }
    }

    /// Normals all around, tilted up: the mean light is that of the normals themselves, each counted
    /// as it is seen.
    #[test]
    fn the_mean_light_is_that_of_the_normals() {
        let normals: Vec<V3> = (0..4000)
            .map(|i| {
                let z = 1.0 - 2.0 * (i as f32 + 0.5) / 4000.0;
                let (s, c) = (i as f32 * 2.399_963).sin_cos();
                let r = (1.0 - z * z).sqrt();
                unit([0.6 * r * c, z, 0.6 * r * s]).unwrap()
            })
            .collect();
        let (look, light) = (of(&normals), Light::default());
        for toward in [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], unit([1.0, 0.4, -0.3]).unwrap()] {
            let (mut seen, mut lit) = (0.0, 0.0);
            for &n in &normals {
                let c = dot(n, toward);
                seen += c.abs();
                lit += c.abs() * Look::lit(n.map(|x| x * c.signum()), &light);
            }
            let got = look.mean_lit(toward, &light);
            assert!((got - lit / seen).abs() < 0.04, "{toward:?}: {got} for {}", lit / seen);
        }
    }
}
