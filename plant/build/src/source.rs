//! A [`PlantSource`] (the instanced source, `helio_clade_format::source`) as the measure's
//! [`Plant`], in either of its two shapes:
//!
//! - [`Shape::Pieces`]: every mesh is a prototype, placed once per (placement, piece): the finest
//!   instancing the asset was authored with (single leaves placed 10^5 times);
//! - [`Shape::Clusters`]: every source prototype (a twig or branch with its leaves) merged into one
//!   prototype, placed as authored: the cook's parts.
//!
//! Both draw the same triangles.
//!
//! A plant with no authored source gets one derived from its flat mesh, accepted only by the
//! fidelity gate: [`from_mesh`].

use helio_clade_format::source::{Affine, PlantSource};

use crate::fidelity::{Material, Placement, Plant, Proto, Vertex};

// Declared here, beside the source it produces, with its file next to this one (`src/from_mesh.rs`).
#[path = "from_mesh.rs"]
pub mod from_mesh;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Pieces,
    Clusters,
}

/// `a * b` of two affine transforms (rows of 3x4, column vectors).
pub fn compose(a: &Affine, b: &Affine) -> Affine {
    std::array::from_fn(|r| {
        std::array::from_fn(|c| {
            a[r][0] * b[0][c]
                + a[r][1] * b[1][c]
                + a[r][2] * b[2][c]
                + if c == 3 { a[r][3] } else { 0.0 }
        })
    })
}

/// The determinant of a transform's 3x3 part (negative: a mirror image).
pub fn det3(m: &Affine) -> f32 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn mesh_proto(src: &PlantSource, mesh: usize) -> Proto {
    let m = &src.meshes[mesh];
    Proto {
        verts: m
            .vertices
            .iter()
            .map(|v| Vertex {
                p: v.position,
                n: v.normal,
                uv: v.uv,
            })
            .collect(),
        tris: m.triangles.clone(),
        tri_material: m.triangle_material.clone(),
    }
}

/// One source prototype's pieces merged into one mesh in the prototype's space (a mirrored piece
/// keeps its outward winding).
pub fn merged_prototype(src: &PlantSource, prototype: usize) -> Proto {
    let mut out = Proto::default();
    for pc in &src.prototypes[prototype].pieces {
        let mesh = &src.meshes[pc.mesh as usize];
        let t = &pc.transform;
        let base = out.verts.len() as u32;
        // The cofactor matrix carries normals (inverse transpose up to a positive scale).
        let a = |r: usize, c: usize| t[r][c];
        let co = [
            [
                a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1),
                a(1, 2) * a(2, 0) - a(1, 0) * a(2, 2),
                a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0),
            ],
            [
                a(0, 2) * a(2, 1) - a(0, 1) * a(2, 2),
                a(0, 0) * a(2, 2) - a(0, 2) * a(2, 0),
                a(0, 1) * a(2, 0) - a(0, 0) * a(2, 1),
            ],
            [
                a(0, 1) * a(1, 2) - a(0, 2) * a(1, 1),
                a(0, 2) * a(1, 0) - a(0, 0) * a(1, 2),
                a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0),
            ],
        ];
        let sign = det3(t).signum();
        for v in &mesh.vertices {
            let p = v.position;
            let n = v.normal;
            let wp =
                std::array::from_fn(|r| t[r][0] * p[0] + t[r][1] * p[1] + t[r][2] * p[2] + t[r][3]);
            let wn: [f32; 3] = std::array::from_fn(|r| {
                (co[r][0] * n[0] + co[r][1] * n[1] + co[r][2] * n[2]) * sign
            });
            let l = (wn[0] * wn[0] + wn[1] * wn[1] + wn[2] * wn[2])
                .sqrt()
                .max(1e-20);
            out.verts.push(Vertex {
                p: wp,
                n: wn.map(|x| x / l),
                uv: v.uv,
            });
        }
        for tri in &mesh.triangles {
            let tri = if sign < 0.0 {
                [tri[0], tri[2], tri[1]]
            } else {
                *tri
            };
            out.tris.push(tri.map(|i| i + base));
        }
        out.tri_material.extend_from_slice(&mesh.triangle_material);
    }
    out
}

/// The source as a [`Plant`] of `shape`, drawn with `materials` (by the source's material index).
pub fn plant(src: &PlantSource, shape: Shape, materials: Vec<Material>) -> Plant {
    match shape {
        Shape::Pieces => Plant {
            protos: (0..src.meshes.len()).map(|m| mesh_proto(src, m)).collect(),
            placements: src
                .placements
                .iter()
                .flat_map(|pl| {
                    src.prototypes[pl.prototype as usize]
                        .pieces
                        .iter()
                        .map(move |pc| Placement {
                            proto: pc.mesh,
                            m: compose(&pl.transform, &pc.transform),
                        })
                })
                .collect(),
            materials,
        },
        Shape::Clusters => Plant {
            protos: (0..src.prototypes.len())
                .map(|p| merged_prototype(src, p))
                .collect(),
            placements: src
                .placements
                .iter()
                .map(|pl| Placement {
                    proto: pl.prototype,
                    m: pl.transform,
                })
                .collect(),
            materials,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::{plant, Shape};
    use crate::fidelity::{compare, render, Camera, Light, Material};
    use helio_clade_format::source::{
        MaterialRole, Piece, Placement, PlantSource, Prototype, SourceMaterial, SourceMesh,
        SourceVertex, IDENTITY,
    };

    #[test]
    fn both_shapes_draw_the_same_picture() {
        let quad = SourceMesh {
            vertices: (0..4)
                .map(|i| SourceVertex {
                    position: [(i & 1) as f32 * 0.3, (i >> 1) as f32 * 0.3, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0; 2],
                })
                .collect(),
            triangles: vec![[0, 1, 3], [0, 3, 2]],
            triangle_material: vec![0, 0],
        };
        let mirror_up = [
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.4],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let src = PlantSource {
            materials: vec![SourceMaterial {
                name: "leaf".into(),
                role: MaterialRole::Foliage,
                albedo: String::new(),
                base_color: [1.0; 3],
                alpha_cutoff: None,
                two_sided: true,
                opacity: None,
            }],
            meshes: vec![quad],
            prototypes: vec![Prototype {
                pieces: vec![
                    Piece {
                        mesh: 0,
                        transform: IDENTITY,
                    },
                    Piece {
                        mesh: 0,
                        transform: mirror_up,
                    },
                ],
            }],
            placements: vec![
                Placement {
                    prototype: 0,
                    transform: [
                        [0.0, -1.0, 0.0, 0.2],
                        [1.0, 0.0, 0.0, -0.3],
                        [0.0, 0.0, 1.0, 0.1],
                    ],
                },
                Placement {
                    prototype: 0,
                    transform: IDENTITY,
                },
            ],
        };
        let mats = vec![Material::default()];
        let (a, b) = (
            plant(&src, Shape::Pieces, mats.clone()),
            plant(&src, Shape::Clusters, mats),
        );
        assert_eq!(a.triangles(), b.triangles());
        assert_eq!(a.triangles(), src.drawn_triangles());
        let cam = Camera {
            eye: [0.0, 0.0, 3.0],
            yaw: 0.0,
            pitch: 0.0,
            fov_y: 0.8,
        };
        let f = compare(
            &render(&a, &cam, 96, 96, 2, &Light::default()),
            &render(&b, &cam, 96, 96, 2, &Light::default()),
        );
        assert!(f.iou > 0.9999 && f.mean_abs < 1e-3, "{f:?}");
    }
}
