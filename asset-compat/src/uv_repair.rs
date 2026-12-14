//! New texture coordinates for faces whose own are collapsed or badly
//! stretched, for sources where such faces smear their textures into streaks
//! (a scene textured by projection in its authoring tool, say, whose export
//! carries UVs nothing used).
//!
//! This replaces authored data, so it is an import option, off by default.
//! Only the stretched triangles change. Each is box projected: along the axis
//! its face is most turned to, in the mesh's own space, at the texel density
//! of the primitive's sound triangles, so its texture comes out near the size
//! its neighbours draw it at.

use solid_rs::geometry::Vertex;
use solid_rs::glam::{Vec2, Vec3};
use std::collections::HashMap;

/// A triangle is stretched when its UVs scale its two directions by more than
/// this ratio of one another.
const MAX_STRETCH: f32 = 20.0;

/// A primitive with its stretched triangles re-projected.
pub(crate) struct Repaired {
    /// Only the vertices the indices use.
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    /// How many triangles were re-projected.
    pub triangles: usize,
}

/// How much a triangle's UVs stretch it.
enum Mapping {
    /// No area in the mesh: nothing is drawn, whatever its UVs.
    Empty,
    Stretched,
    /// UV units per mesh unit.
    Sound(f32),
}

fn mapping(p: [Vec3; 3], uv: [Vec2; 3]) -> Mapping {
    let (e1, e2) = (p[1] - p[0], p[2] - p[0]);
    let doubled = e1.cross(e2).length();
    let length = e1.length();
    if !(doubled > 1e-12 && length > 0.0) {
        return Mapping::Empty;
    }
    // The triangle in its own plane: `e1` along x, `e2` at (along, height).
    let along = e2.dot(e1) / length;
    let height = doubled / length;
    let (d1, d2) = (uv[1] - uv[0], uv[2] - uv[0]);
    // The 2x2 map from the plane to UVs.
    let x = d1 / length;
    let y = (d2 - x * along) / height;
    let squares = x.length_squared() + y.length_squared();
    let determinant = (x.x * y.y - x.y * y.x).abs();
    let root = (squares * squares - 4.0 * determinant * determinant)
        .max(0.0)
        .sqrt();
    let largest = ((squares + root) / 2.0).sqrt();
    if !(largest > 0.0) || determinant / (largest * largest) < 1.0 / MAX_STRETCH {
        return Mapping::Stretched;
    }
    Mapping::Sound(determinant.sqrt())
}

/// The six box faces a triangle can be projected from.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Side {
    axis: u8,
    positive: bool,
}

impl Side {
    fn of(normal: Vec3) -> Self {
        let size = normal.abs();
        let axis = if size.x >= size.y && size.x >= size.z {
            0
        } else if size.y >= size.z {
            1
        } else {
            2
        };
        Self {
            axis,
            positive: normal[axis as usize] >= 0.0,
        }
    }

    /// `p` seen from in front of this side, unmirrored, with V down the
    /// image (the loaders' UVs). Upright on the four walls.
    fn project(self, p: Vec3) -> Vec2 {
        let sign = if self.positive { 1.0 } else { -1.0 };
        match self.axis {
            0 => Vec2::new(-sign * p.z, -p.y),
            1 => Vec2::new(p.x, sign * p.z),
            _ => Vec2::new(sign * p.x, -p.y),
        }
    }
}

/// `indices` into `vertices` with the stretched triangles box projected, or
/// `None` when there is none. `flip_uv_y` says the conversion will flip V
/// after this, so the new coordinates are given flipped to come out right.
pub(crate) fn repair(vertices: &[Vertex], indices: &[u32], flip_uv_y: bool) -> Option<Repaired> {
    if indices.len() % 3 != 0 || indices.iter().any(|&i| i as usize >= vertices.len()) {
        return None;
    }
    let mut stretched = Vec::new();
    let mut densities = Vec::new();
    let (mut low, mut high) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for (triangle, corners) in indices.chunks_exact(3).enumerate() {
        let corner = |k: usize| &vertices[corners[k] as usize];
        let p = [corner(0).position, corner(1).position, corner(2).position];
        for point in p {
            low = low.min(point);
            high = high.max(point);
        }
        let uv = [0, 1, 2].map(|k| corner(k).uvs[0].unwrap_or(Vec2::ZERO));
        match mapping(p, uv) {
            Mapping::Empty => {}
            Mapping::Stretched => stretched.push((triangle, Side::of((p[1] - p[0]).cross(p[2] - p[0])))),
            Mapping::Sound(density) => densities.push(density),
        }
    }
    if stretched.is_empty() {
        return None;
    }
    // The median of the sound triangles; with none, the texture spans the
    // primitive once.
    let density = if densities.is_empty() {
        1.0 / (high - low).max_element().max(1e-6)
    } else {
        let middle = densities.len() / 2;
        *densities.select_nth_unstable_by(middle, f32::total_cmp).1
    };

    let mut out = vertices.to_vec();
    let mut new_indices = indices.to_vec();
    let mut projected: HashMap<(u32, Side), u32> = HashMap::new();
    for &(triangle, side) in &stretched {
        for index in &mut new_indices[triangle * 3..triangle * 3 + 3] {
            let source = *index;
            *index = *projected.entry((source, side)).or_insert_with(|| {
                let mut vertex = vertices[source as usize].clone();
                let mut uv = side.project(vertex.position) * density;
                if flip_uv_y {
                    uv.y = 1.0 - uv.y;
                }
                vertex.uvs[0] = Some(uv);
                // A tangent follows the UVs it was made for: make it again.
                vertex.tangent = None;
                out.push(vertex);
                (out.len() - 1) as u32
            });
        }
    }

    // Drop the vertices nothing uses any more.
    let mut remap = vec![u32::MAX; out.len()];
    let mut compact = Vec::with_capacity(out.len());
    for index in &mut new_indices {
        let old = *index as usize;
        if remap[old] == u32::MAX {
            remap[old] = compact.len() as u32;
            compact.push(out[old].clone());
        }
        *index = remap[old];
    }
    Some(Repaired {
        vertices: compact,
        indices: new_indices,
        triangles: stretched.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vertex(p: [f32; 3], uv: [f32; 2]) -> Vertex {
        let mut v = Vertex::new(Vec3::from(p));
        v.uvs[0] = Some(Vec2::from(uv));
        v
    }

    /// A quad facing `side`'s way, four units across, with `uv(corner)`.
    fn quad(side: Side, uv: impl Fn(usize) -> [f32; 2]) -> Vec<Vertex> {
        let mut normal = Vec3::ZERO;
        normal[side.axis as usize] = if side.positive { 1.0 } else { -1.0 };
        let a = if side.axis == 0 { Vec3::Y } else { Vec3::X };
        let b = normal.cross(a);
        [(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)]
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| vertex((a * x + b * y + normal).to_array(), uv(i)))
            .collect()
    }

    const QUAD: [u32; 6] = [0, 1, 2, 0, 2, 3];

    fn sides() -> impl Iterator<Item = Side> {
        (0..3).flat_map(|axis| [true, false].map(|positive| Side { axis, positive }))
    }

    /// Twice the signed UV area of a triangle: negative for a front face that
    /// shows its image unmirrored, with V down the image.
    fn uv_winding(r: &Repaired, triangle: usize) -> f32 {
        let uv = |k: usize| r.vertices[r.indices[triangle * 3 + k] as usize].uvs[0].unwrap();
        (uv(1) - uv(0)).perp_dot(uv(2) - uv(0))
    }

    #[test]
    fn collapsed_faces_project_unmirrored_from_every_side() {
        for side in sides() {
            let r = repair(&quad(side, |_| [0.5, 0.5]), &QUAD, false).expect("stretched");
            assert_eq!(r.triangles, 2);
            assert_eq!(r.vertices.len(), 4, "the replaced vertices are dropped");
            for triangle in 0..2 {
                assert!(uv_winding(&r, triangle) < 0.0, "axis {}", side.axis);
            }
        }
    }

    #[test]
    fn sound_faces_keep_their_uvs_and_set_the_density() {
        let side = Side {
            axis: 2,
            positive: true,
        };
        // A sound quad at a quarter of a UV unit a mesh unit, then a
        // collapsed one.
        let mut vertices = quad(side, |i| [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]][i]);
        let sound = vertices.clone();
        vertices.extend(quad(side, |_| [0.0, 0.0]));
        let mut indices = QUAD.to_vec();
        indices.extend(QUAD.map(|i| i + 4));
        let r = repair(&vertices, &indices, false).expect("stretched");
        assert_eq!(r.triangles, 2);
        for (k, &i) in r.indices.iter().enumerate().take(6) {
            assert_eq!(r.vertices[i as usize].uvs[0], sound[QUAD[k] as usize].uvs[0]);
        }
        let uv = |k: usize| r.vertices[r.indices[6 + k] as usize].uvs[0].unwrap();
        // Four mesh units cover one UV unit, as beside it.
        assert!((uv(0).distance(uv(1)) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn a_sound_primitive_is_left_alone() {
        let vertices = quad(
            Side {
                axis: 1,
                positive: true,
            },
            |i| [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]][i],
        );
        assert!(repair(&vertices, &QUAD, false).is_none());
    }

    #[test]
    fn a_later_flip_gets_the_same_final_coordinates() {
        let vertices = quad(
            Side {
                axis: 0,
                positive: false,
            },
            |_| [0.0, 0.0],
        );
        let plain = repair(&vertices, &QUAD, false).unwrap();
        let flipped = repair(&vertices, &QUAD, true).unwrap();
        for (a, b) in plain.vertices.iter().zip(&flipped.vertices) {
            let (a, b) = (a.uvs[0].unwrap(), b.uvs[0].unwrap());
            assert!(a.distance(Vec2::new(b.x, 1.0 - b.y)) < 1e-5);
        }
    }
}
