//! The coarse shape a mesh instance set's small casters are drawn as where a
//! shadow face would pass its triangle budget: a box of 12 triangles whose
//! corners are the mesh's own outermost vertices, grown until it covers as
//! much as the mesh does. A mesh it cannot stand for (scattered parts, leaves)
//! gets none, and its casters are drawn as they are.

use glam::Vec3;
use helio_mesh_api::{MESH_SET_PROXY_INDICES, PackedVertex};

/// Cells along each side of the grid a silhouette is measured on: one bit of a row each.
const GRID: usize = 64;
/// The most of its silhouette a box may cover wrongly and still stand for a mesh.
const MOST_MISMATCH: f32 = 1.0 / 3.0;
/// The mean outline offset, in shadow texels, up to which a box stands for a mesh.
const OUTLINE_TEXELS: f32 = 0.5;
/// The widest a box is drawn for, whatever its shape, in shadow texels.
const MOST_TEXELS: f32 = 64.0;
/// What a mesh is looked at from: the axes and the cube's diagonals.
const VIEWS: [[f32; 3]; 7] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, -1.0],
];

/// A mesh's box, in its own space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ShadowProxy {
    /// Bit 0, 1 and 2 of the place say which side of x, y and z
    /// ([`MESH_SET_PROXY_INDICES`]).
    pub corners: [[f32; 3]; 8],
    /// Shadow texels across up to which a caster may be drawn as the box.
    pub texels: f32,
}

/// The cells of the grid something covers, a row a word.
type Silhouette = [u64; GRID];

/// One view: where a point lands on the grid.
struct View {
    across: Vec3,
    up: Vec3,
    from: [f32; 2],
    per_unit: [f32; 2],
}

impl View {
    /// Frames what `points` span seen along `direction`, with room for a box twice as wide.
    fn of(direction: [f32; 3], points: impl Iterator<Item = Vec3>) -> Self {
        let direction = Vec3::from(direction).normalize();
        let across = direction.any_orthonormal_vector();
        let up = direction.cross(across);
        let (mut low, mut high) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
        for point in points {
            for (k, axis) in [across, up].into_iter().enumerate() {
                low[k] = low[k].min(point.dot(axis));
                high[k] = high[k].max(point.dot(axis));
            }
        }
        let span: [f32; 2] = std::array::from_fn(|k| (high[k] - low[k]).max(1e-6) * 2.0);
        Self {
            across,
            up,
            from: std::array::from_fn(|k| (low[k] + high[k] - span[k]) * 0.5),
            per_unit: std::array::from_fn(|k| GRID as f32 / span[k]),
        }
    }

    fn place(&self, point: Vec3) -> [f32; 2] {
        [
            (point.dot(self.across) - self.from[0]) * self.per_unit[0],
            (point.dot(self.up) - self.from[1]) * self.per_unit[1],
        ]
    }

    /// Marks the cells whose middle lies in the triangle, either way round.
    fn cover(&self, corners: [Vec3; 3], silhouette: &mut Silhouette) {
        let [a, b, c] = corners.map(|corner| self.place(corner));
        let side = |p: [f32; 2], q: [f32; 2], at: [f32; 2]| {
            (q[0] - p[0]) * (at[1] - p[1]) - (q[1] - p[1]) * (at[0] - p[0])
        };
        let turn = side(a, b, c);
        if turn == 0.0 {
            return;
        }
        let cells = |k: usize| {
            let low = a[k].min(b[k]).min(c[k]);
            let high = a[k].max(b[k]).max(c[k]);
            let first = (low - 0.5).ceil().max(0.0) as usize;
            let end = ((high - 0.5).floor() + 1.0).clamp(0.0, GRID as f32) as usize;
            first..end
        };
        for y in cells(1) {
            for x in cells(0) {
                let at = [x as f32 + 0.5, y as f32 + 0.5];
                if [side(a, b, at), side(b, c, at), side(c, a, at)]
                    .into_iter()
                    .all(|own| own * turn >= 0.0)
                {
                    silhouette[y] |= 1 << x;
                }
            }
        }
    }
}

fn silhouettes(
    views: &[View],
    triangles: impl Iterator<Item = [Vec3; 3]> + Clone,
) -> Vec<Silhouette> {
    views
        .iter()
        .map(|view| {
            let mut silhouette = [0; GRID];
            for triangle in triangles.clone() {
                view.cover(triangle, &mut silhouette);
            }
            silhouette
        })
        .collect()
}

fn cells(silhouettes: &[Silhouette]) -> u32 {
    silhouettes
        .iter()
        .flatten()
        .map(|row| row.count_ones())
        .sum()
}

/// The box that stands for the triangles `indices` make of `vertices`, or `None` where none does.
pub(crate) fn shadow_proxy(vertices: &[PackedVertex], indices: &[u32]) -> Option<ShadowProxy> {
    let indices = &indices[..indices.len() / 3 * 3];
    if indices.is_empty() || indices.iter().any(|&at| at as usize >= vertices.len()) {
        return None;
    }
    let at = |index: u32| Vec3::from(vertices[index as usize].position);
    let used = || indices.iter().map(|&index| at(index));
    let (low, high) = used().fold(
        (Vec3::INFINITY, Vec3::NEG_INFINITY),
        |(low, high), point| (low.min(point), high.max(point)),
    );
    let middle = (low + high) * 0.5;
    let half = (high - low) * 0.5;
    if !(half.is_finite() && half.max_element() > 0.0) {
        return None;
    }
    let half = half.max(Vec3::splat(half.max_element() * 1e-3));
    // The vertex farthest towards each corner of the mesh's box.
    let mut corners: [Vec3; 8] = std::array::from_fn(|corner| {
        let towards = Vec3::from(std::array::from_fn::<f32, 3, _>(|k| {
            if corner & (1 << k) == 0 { -1.0 } else { 1.0 }
        }));
        let mut best = (f32::NEG_INFINITY, middle);
        for point in used() {
            let far = ((point - middle) / half).dot(towards);
            if far > best.0 {
                best = (far, point);
            }
        }
        best.1
    });

    let views: Vec<View> = VIEWS.iter().map(|&view| View::of(view, used())).collect();
    let mesh = silhouettes(
        &views,
        indices
            .chunks_exact(3)
            .map(|t| [at(t[0]), at(t[1]), at(t[2])]),
    );
    let of_box = |corners: &[Vec3; 8]| {
        silhouettes(
            &views,
            MESH_SET_PROXY_INDICES
                .chunks_exact(3)
                .map(|t| [t[0], t[1], t[2]].map(|corner| corners[corner as usize])),
        )
    };
    let (covered, boxed) = (cells(&mesh), cells(&of_box(&corners)));
    // Too thin to be measured.
    if covered < 64 || boxed == 0 {
        return None;
    }
    // A box inside the mesh covers less than it: grown about its middle until it covers as much.
    let grown = (covered as f32 / boxed as f32).sqrt().clamp(1.0, 2.0);
    corners = corners.map(|corner| middle + (corner - middle) * grown);
    let wrong: u32 = mesh
        .iter()
        .zip(of_box(&corners))
        .flat_map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a ^ b).count_ones()))
        .sum();
    let mismatch = wrong as f32 / covered as f32;
    // The outline of a round shape is off by about a quarter of the mismatched share of its width.
    (mismatch <= MOST_MISMATCH).then(|| ShadowProxy {
        corners: corners.map(Into::into),
        texels: (OUTLINE_TEXELS * 4.0 / mismatch.max(1e-6)).min(MOST_TEXELS),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;

    fn vertex(position: [f32; 3]) -> PackedVertex {
        PackedVertex {
            position,
            ..PackedVertex::default()
        }
    }

    /// The end-to-end tests' lumpy sphere of 480 triangles.
    fn lumpy() -> (Vec<PackedVertex>, Vec<u32>) {
        let (rings, segments) = (12u32, 20u32);
        let mut vertices = Vec::new();
        for ring in 0..=rings {
            for segment in 0..=segments {
                let theta = std::f32::consts::PI * ring as f32 / rings as f32;
                let phi = std::f32::consts::TAU * (segment % segments) as f32 / segments as f32;
                let s = if ring == 0 || ring == rings {
                    0.0
                } else {
                    theta.sin()
                };
                let lump = 1.0 + 0.18 * (5.0 * phi).sin() * (6.0 * theta).sin() * s;
                vertices.push(vertex(
                    [s * phi.cos(), theta.cos(), s * phi.sin()].map(|v| v * 32.8 * lump),
                ));
            }
        }
        let stride = segments + 1;
        let mut indices = Vec::new();
        for ring in 0..rings {
            for segment in 0..segments {
                let a = ring * stride + segment;
                let b = a + stride;
                indices.extend([a, a + 1, b, a + 1, b + 1, b]);
            }
        }
        (vertices, indices)
    }

    #[test]
    fn a_solid_lump_gets_a_box_that_covers_as_much() {
        let (vertices, indices) = lumpy();
        let proxy = shadow_proxy(&vertices, &indices).expect("a box stands for it");
        println!("{} texels", proxy.texels);
        assert!(proxy.texels >= 4.0, "{}", proxy.texels);
        let views: Vec<View> = VIEWS
            .iter()
            .map(|&view| View::of(view, vertices.iter().map(|v| Vec3::from(v.position))))
            .collect();
        let at = |index: u32| Vec3::from(vertices[index as usize].position);
        let mesh = cells(&silhouettes(
            &views,
            indices
                .chunks_exact(3)
                .map(|t| [at(t[0]), at(t[1]), at(t[2])]),
        ));
        let boxed = cells(&silhouettes(
            &views,
            MESH_SET_PROXY_INDICES
                .chunks_exact(3)
                .map(|t| [t[0], t[1], t[2]].map(|c| Vec3::from(proxy.corners[c as usize]))),
        ));
        let ratio = boxed as f32 / mesh as f32;
        assert!((0.93..1.07).contains(&ratio), "{ratio}");
    }

    #[test]
    fn scattered_parts_get_no_box() {
        let (mut vertices, mut indices) = (Vec::new(), Vec::new());
        for i in 0..27u32 {
            let at = [i % 3, i / 3 % 3, i / 9].map(|k| k as f32 * 4.0);
            for corner in [[0.0, 0.0, 0.0], [1.0, 0.0, 0.3], [0.2, 1.0, 0.0]] {
                indices.push(vertices.len() as u32);
                vertices.push(vertex(std::array::from_fn(|k| at[k] + corner[k])));
            }
        }
        assert_eq!(shadow_proxy(&vertices, &indices), None);
    }

    #[test]
    fn indices_past_the_vertices_get_no_box() {
        assert_eq!(shadow_proxy(&[vertex([0.0; 3])], &[0, 1, 2]), None);
    }
}
