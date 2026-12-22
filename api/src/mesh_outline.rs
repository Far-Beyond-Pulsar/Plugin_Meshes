//! The coarse shape of a loaded mesh for the CPU: how wide it is at each height.
//!
//! Owners that draw a mesh without an entity (stored foliage) hold no geometry, and a box around a
//! tree is mostly air under its crown. An outline is a stack of boxes, one a height band, each
//! around exactly what the triangles do inside its band, so a ray beside the trunk and under the
//! crown misses. It is small (one cache line a band pair) and does not grow with the mesh.
//!
//! The meshes' host makes one a mesh where it loads the geometry, on the loading worker, and writes
//! it into the owner's want ([`crate::ImpostorWant::outline`]).

use glam::Vec3;

/// Height bands of an outline.
pub const OUTLINE_BANDS: usize = 8;

/// A mesh's extent at each of [`OUTLINE_BANDS`] equal height bands, in the mesh's own space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshOutline {
    /// A band's box, lowest first; `None` where the mesh has nothing.
    bands: [Option<(Vec3, Vec3)>; OUTLINE_BANDS],
    bounds: (Vec3, Vec3),
}

impl MeshOutline {
    /// The outline of a triangle list. `None` for a mesh without a finite triangle.
    pub fn of_triangles(
        positions: impl Fn(u32) -> Option<[f32; 3]>,
        indices: &[u32],
    ) -> Option<Self> {
        let corners = |triangle: &[u32; 3]| -> Option<[Vec3; 3]> {
            let mut out = [Vec3::ZERO; 3];
            for (corner, index) in out.iter_mut().zip(triangle) {
                *corner = Vec3::from(positions(*index)?);
            }
            out.iter().all(|p| p.is_finite()).then_some(out)
        };
        let triangles = || indices.as_chunks::<3>().0.iter().filter_map(corners);
        let mut low = Vec3::INFINITY;
        let mut high = Vec3::NEG_INFINITY;
        for p in triangles().flatten() {
            low = low.min(p);
            high = high.max(p);
        }
        if low.x > high.x {
            return None;
        }
        let height = high.y - low.y;
        let edge = |band: usize| low.y + height * band as f32 / OUTLINE_BANDS as f32;
        let band_of = |y: f32| {
            if height > 0.0 {
                (((y - low.y) / height * OUTLINE_BANDS as f32) as usize).min(OUTLINE_BANDS - 1)
            } else {
                0
            }
        };
        let mut bands: [Option<(Vec3, Vec3)>; OUTLINE_BANDS] = [None; OUTLINE_BANDS];
        let mut take = |band: usize, p: Vec3| {
            let held = bands[band].get_or_insert((p, p));
            *held = (held.0.min(p), held.1.max(p));
        };
        for triangle in triangles() {
            for (a, b) in [(0, 1), (1, 2), (2, 0)] {
                let (a, b) = (triangle[a], triangle[b]);
                let (from, to) = (band_of(a.y), band_of(b.y));
                take(from, a);
                // An edge that leaves its band goes on in the next ones from where it crosses: a
                // trunk whose triangles run its whole length is as wide in every band.
                for band in from.min(to)..from.max(to) {
                    let y = edge(band + 1);
                    let mut p = a.lerp(b, ((y - a.y) / (b.y - a.y)).clamp(0.0, 1.0));
                    p.y = y;
                    take(band, p);
                    take(band + 1, p);
                }
            }
        }
        Some(Self {
            bands,
            bounds: (low, high),
        })
    }

    /// The box around the whole mesh.
    pub fn bounds(&self) -> (Vec3, Vec3) {
        self.bounds
    }

    /// The nearest parameter, zero or more, at which the ray `origin + t * direction` (in the
    /// mesh's space) enters a band's box.
    pub fn ray(&self, origin: Vec3, direction: Vec3) -> Option<f32> {
        ray_box(self.bounds, origin, direction)?;
        self.bands
            .iter()
            .flatten()
            .filter_map(|band| ray_box(*band, origin, direction))
            .min_by(f32::total_cmp)
    }
}

/// The slab test. A box's faces belong to it.
fn ray_box((min, max): (Vec3, Vec3), origin: Vec3, direction: Vec3) -> Option<f32> {
    let (mut enter, mut leave) = (0.0_f32, f32::INFINITY);
    for axis in 0..3 {
        if direction[axis] == 0.0 {
            if origin[axis] < min[axis] || origin[axis] > max[axis] {
                return None;
            }
            continue;
        }
        let a = (min[axis] - origin[axis]) / direction[axis];
        let b = (max[axis] - origin[axis]) / direction[axis];
        enter = enter.max(a.min(b));
        leave = leave.min(a.max(b));
    }
    (enter <= leave).then_some(enter)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A square column of `half` metres to each side, from `low` to `high`, as side walls whose
    /// triangles run its whole height.
    fn column(
        half: f32,
        low: f32,
        high: f32,
        positions: &mut Vec<[f32; 3]>,
        indices: &mut Vec<u32>,
    ) {
        let corners = [[-half, -half], [half, -half], [half, half], [-half, half]];
        for side in 0..4 {
            let (a, b) = (corners[side], corners[(side + 1) % 4]);
            let first = positions.len() as u32;
            positions.extend([
                [a[0], low, a[1]],
                [b[0], low, b[1]],
                [b[0], high, b[1]],
                [a[0], high, a[1]],
            ]);
            indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
        }
    }

    /// A 16 m tree: a 0.25 m trunk to 8 m and a crown 3 m to each side above it.
    fn tree() -> MeshOutline {
        let (mut positions, mut indices) = (Vec::new(), Vec::new());
        column(0.25, 0.0, 8.0, &mut positions, &mut indices);
        column(3.0, 8.0, 16.0, &mut positions, &mut indices);
        MeshOutline::of_triangles(|i| positions.get(i as usize).copied(), &indices).unwrap()
    }

    #[test]
    fn a_ray_meets_the_trunk_and_the_crown_and_not_the_air_beside_either() {
        let tree = tree();
        assert_eq!(
            tree.bounds(),
            (Vec3::new(-3.0, 0.0, -3.0), Vec3::new(3.0, 16.0, 3.0))
        );
        let along_x = |y: f32, z: f32| tree.ray(Vec3::new(-10.0, y, z), Vec3::X);
        assert_eq!(along_x(12.0, 2.5), Some(7.0), "the crown's face");
        assert_eq!(along_x(12.0, 3.5), None, "beside the crown");
        assert_eq!(
            along_x(4.0, 0.0),
            Some(9.75),
            "the trunk, whose triangles end in no middle band"
        );
        assert_eq!(along_x(4.0, 1.0), None, "beside the trunk, under the crown");
        assert_eq!(along_x(17.0, 0.0), None, "above it");
        assert_eq!(
            tree.ray(Vec3::new(10.0, 12.0, 0.0), Vec3::X),
            None,
            "behind the ray"
        );
        assert_eq!(
            tree.ray(Vec3::new(0.0, 12.0, 0.0), Vec3::X),
            Some(0.0),
            "from inside"
        );
    }

    #[test]
    fn a_ray_down_an_axis_through_a_face_plane_is_a_hit() {
        assert_eq!(
            tree().ray(Vec3::new(3.0, 20.0, 0.0), Vec3::NEG_Y),
            Some(4.0)
        );
    }

    #[test]
    fn a_flat_mesh_has_an_outline_and_one_without_triangles_has_none() {
        let quad = [[0.0, 1.0, 0.0], [2.0, 1.0, 0.0], [2.0, 1.0, 2.0]];
        let flat =
            MeshOutline::of_triangles(|i| quad.get(i as usize).copied(), &[0, 1, 2]).unwrap();
        assert_eq!(flat.ray(Vec3::new(1.0, 5.0, 1.0), Vec3::NEG_Y), Some(4.0));
        assert!(MeshOutline::of_triangles(|i| quad.get(i as usize).copied(), &[]).is_none());
        assert!(MeshOutline::of_triangles(|i| quad.get(i as usize).copied(), &[0, 1, 9]).is_none());
        assert!(MeshOutline::of_triangles(|_| Some([f32::NAN; 3]), &[0, 1, 2]).is_none());
    }
}
