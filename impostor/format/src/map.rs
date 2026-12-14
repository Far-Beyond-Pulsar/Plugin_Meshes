//! Octahedral view mappings and the three views around a direction.

use glam::{Vec2, Vec3};

/// Which directions an atlas holds views for. +Y is up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewMapping {
    /// The upper hemisphere: meshes that stand on the ground.
    Hemisphere,
    /// Every direction.
    Sphere,
}

fn sign_not_zero(v: f32) -> f32 {
    if v >= 0.0 {
        1.0
    } else {
        -1.0
    }
}

/// `direction` to `0..1` squared.
pub fn oct_encode(mapping: ViewMapping, direction: Vec3) -> Vec2 {
    let mut d = direction;
    match mapping {
        ViewMapping::Hemisphere => {
            d.y = d.y.max(0.0);
            let sum = (d.x.abs() + d.y + d.z.abs()).max(1e-8);
            d /= sum;
            Vec2::new(d.x + d.z, d.x - d.z) * 0.5 + 0.5
        }
        ViewMapping::Sphere => {
            let sum = (d.x.abs() + d.y.abs() + d.z.abs()).max(1e-8);
            d /= sum;
            let p = if d.y < 0.0 {
                Vec2::new(
                    (1.0 - d.z.abs()) * sign_not_zero(d.x),
                    (1.0 - d.x.abs()) * sign_not_zero(d.z),
                )
            } else {
                Vec2::new(d.x, d.z)
            };
            p * 0.5 + 0.5
        }
    }
}

/// The unit direction at `uv` in `0..1` squared.
pub fn oct_decode(mapping: ViewMapping, uv: Vec2) -> Vec3 {
    let o = uv * 2.0 - 1.0;
    match mapping {
        ViewMapping::Hemisphere => {
            let p = Vec2::new(o.x + o.y, o.x - o.y) * 0.5;
            Vec3::new(p.x, 1.0 - p.x.abs() - p.y.abs(), p.y).normalize()
        }
        ViewMapping::Sphere => {
            let mut d = Vec3::new(o.x, 1.0 - o.x.abs() - o.y.abs(), o.y);
            if d.y < 0.0 {
                let (x, z) = (d.x, d.z);
                d.x = (1.0 - z.abs()) * sign_not_zero(x);
                d.z = (1.0 - x.abs()) * sign_not_zero(z);
            }
            d.normalize()
        }
    }
}

/// The direction from the mesh towards the viewer of view `cell`.
pub fn frame_dir(mapping: ViewMapping, cell: [u32; 2], grid: u32) -> Vec3 {
    let last = (grid - 1) as f32;
    oct_decode(
        mapping,
        Vec2::new(cell[0] as f32 / last, cell[1] as f32 / last),
    )
}

/// Right and up of the orthographic view from `f`.
pub fn frame_basis(f: Vec3) -> (Vec3, Vec3) {
    let up = if f.y.abs() > 0.999 {
        Vec3::NEG_Z
    } else {
        Vec3::Y
    };
    let right = up.cross(f).normalize();
    (right, f.cross(right))
}

/// The three views around `direction` and their barycentric weights.
pub fn pick_frames(mapping: ViewMapping, direction: Vec3, grid: u32) -> [([u32; 2], f32); 3] {
    let at = oct_encode(mapping, direction) * (grid - 1) as f32;
    let base = at.floor().clamp(Vec2::ZERO, Vec2::splat((grid - 2) as f32));
    let f = at - base;
    let (x, y) = (base.x as u32, base.y as u32);
    if f.x + f.y < 1.0 {
        [
            ([x, y], 1.0 - f.x - f.y),
            ([x + 1, y], f.x),
            ([x, y + 1], f.y),
        ]
    } else {
        [
            ([x + 1, y + 1], f.x + f.y - 1.0),
            ([x + 1, y], 1.0 - f.y),
            ([x, y + 1], 1.0 - f.x),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn directions() -> impl Iterator<Item = Vec3> {
        (0..500).map(|i| {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / 500.0;
            let r = (1.0 - y * y).sqrt();
            let a = i as f32 * 2.399_963;
            Vec3::new(r * a.cos(), y, r * a.sin())
        })
    }

    #[test]
    fn mappings_round_trip() {
        for d in directions() {
            let back = oct_decode(ViewMapping::Sphere, oct_encode(ViewMapping::Sphere, d));
            assert!(back.dot(d) > 0.9999, "{d} {back}");
            if d.y >= 0.0 {
                let uv = oct_encode(ViewMapping::Hemisphere, d);
                let back = oct_decode(ViewMapping::Hemisphere, uv);
                assert!(back.dot(d) > 0.9999, "{d} {back}");
            }
        }
    }

    #[test]
    fn picked_frames_surround_the_direction() {
        for d in directions().filter(|d| d.y >= 0.0) {
            let picked = pick_frames(ViewMapping::Hemisphere, d, 12);
            let sum: f32 = picked.iter().map(|p| p.1).sum();
            assert!((sum - 1.0).abs() < 1e-4);
            assert!(picked
                .iter()
                .all(|p| p.1 >= -1e-4 && p.0[0] < 12 && p.0[1] < 12));
            for (cell, weight) in picked {
                if weight > 0.5 {
                    assert!(frame_dir(ViewMapping::Hemisphere, cell, 12).dot(d) > 0.95);
                }
            }
        }
    }
}
