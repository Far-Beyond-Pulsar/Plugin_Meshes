//! The outer surface of the filled cells: one mesh that holds every source.
//!
//! Its faces are those between a filled and an empty cell. A corner is where
//! the grid has it, pulled into the box of the surface in the cells round it,
//! so a single box stays itself and neighbours are joined across their gap.

use std::collections::HashMap;

use glam::{IVec3, Vec3};
use helio_mesh_api::{MeshUpload, PackedVertex};

use super::unwrap::root;
use super::voxels::{Bounds, Voxels};

/// No box is thinner than this part of a cell, so that the two sides of a
/// floor do not lie in one plane.
const THINNEST: f32 = 1.0 / 64.0;

pub(super) fn surface(grid: &Voxels) -> MeshUpload {
    let faces = faces(grid);
    let mut corners: HashMap<IVec3, u32> = HashMap::new();
    let mut positions: Vec<Vec3> = Vec::new();
    let quads: Vec<[u32; 4]> = faces
        .iter()
        .map(|face| {
            face.corners().map(|at| {
                *corners.entry(at).or_insert_with(|| {
                    positions.push(corner(grid, at));
                    positions.len() as u32 - 1
                })
            })
        })
        .collect();
    let seen = outside(grid, &faces, &quads, &positions);
    let triangles = quads
        .iter()
        .zip(seen)
        .filter(|(_, seen)| *seen)
        .flat_map(|(q, _)| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]);
    let indices = triangles
        .filter(|t| area(&positions, t) > 0.0)
        .flatten()
        .collect();
    shaded(&positions, indices)
}

/// The side of a filled cell that looks at an empty one.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Face {
    cell: IVec3,
    /// The step to the empty cell.
    out: IVec3,
}

impl Face {
    /// Its corners, counter-clockwise seen from the empty cell.
    fn corners(self) -> [IVec3; 4] {
        let axis = (0..3).find(|&a| self.out[a] != 0).unwrap_or(0);
        let (u, v) = (IVec3::AXES[(axis + 1) % 3], IVec3::AXES[(axis + 2) % 3]);
        let low = self.cell + self.out.max(IVec3::ZERO);
        let quad = [low, low + u, low + u + v, low + v];
        if self.out[axis] > 0 {
            quad
        } else {
            [quad[0], quad[3], quad[2], quad[1]]
        }
    }

    /// The face that continues this one's side of the empty space over the
    /// edge toward `along`. Cells that touch along an edge only do not close
    /// the empty space between them.
    fn next(self, grid: &Voxels, along: IVec3) -> Self {
        let filled = |cell: IVec3| grid.cells.contains_key(&cell.to_array());
        let beside = self.cell + self.out + along;
        if filled(beside) {
            Self {
                cell: beside,
                out: -along,
            }
        } else if filled(self.cell + along) {
            Self {
                cell: self.cell + along,
                out: self.out,
            }
        } else {
            Self {
                cell: self.cell,
                out: along,
            }
        }
    }
}

fn faces(grid: &Voxels) -> Vec<Face> {
    let steps = IVec3::AXES.into_iter().flat_map(|a| [-a, a]);
    let cells = grid.cells.keys().map(|&key| IVec3::from(key));
    cells
        .flat_map(|cell| steps.clone().map(move |out| Face { cell, out }))
        .filter(|face| !grid.cells.contains_key(&(face.cell + face.out).to_array()))
        .collect()
}

/// Which faces are on a surface that the outside sees. The others close a
/// hollow: their surface encloses less than nothing.
fn outside(grid: &Voxels, faces: &[Face], quads: &[[u32; 4]], positions: &[Vec3]) -> Vec<bool> {
    let ids: HashMap<Face, u32> = faces.iter().copied().zip(0..).collect();
    let mut parent: Vec<u32> = (0..faces.len() as u32).collect();
    for (i, face) in faces.iter().enumerate() {
        let steps = IVec3::AXES.into_iter().flat_map(|a| [-a, a]);
        for along in steps.filter(|a| a.dot(face.out) == 0) {
            if let Some(&other) = ids.get(&face.next(grid, along)) {
                let (a, b) = (root(&mut parent, i as u32), root(&mut parent, other));
                parent[a.max(b) as usize] = a.min(b);
            }
        }
    }
    let surfaces: Vec<usize> = (0..faces.len() as u32)
        .map(|i| root(&mut parent, i) as usize)
        .collect();
    let mut volumes = vec![0.0f64; faces.len()];
    for (quad, &surface) in quads.iter().zip(&surfaces) {
        let [a, b, c, d] = quad.map(|i| (positions[i as usize] - grid.origin).as_dvec3());
        volumes[surface] += a.dot(b.cross(c)) + a.dot(c.cross(d));
    }
    surfaces.iter().map(|&s| volumes[s] > 0.0).collect()
}

fn corner(grid: &Voxels, at: IVec3) -> Vec3 {
    let mut around = Bounds::NONE;
    let thinnest = Vec3::splat(grid.cell * THINNEST * 0.5);
    for i in 0..8 {
        let step = IVec3::new(i & 1, i >> 1 & 1, i >> 2 & 1);
        if let Some(cell) = grid.cells.get(&(at - step).to_array()) {
            let middle = (cell.low + cell.high) * 0.5;
            around.join(Bounds {
                low: cell.low.min(middle - thinnest),
                high: cell.high.max(middle + thinnest),
            });
        }
    }
    (grid.origin + at.as_vec3() * grid.cell).clamp(around.low, around.high)
}

fn area(positions: &[Vec3], t: &[u32; 3]) -> f32 {
    let [a, b, c] = t.map(|i| positions[i as usize]);
    (b - a).cross(c - a).length()
}

/// The vertices with the mean normal of their faces, which the simplifier
/// reads.
fn shaded(positions: &[Vec3], indices: Vec<u32>) -> MeshUpload {
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for t in indices.as_chunks::<3>().0 {
        let [a, b, c] = t.map(|i| positions[i as usize]);
        let face = (b - a).cross(c - a);
        t.iter().for_each(|&i| normals[i as usize] += face);
    }
    let vertices = positions.iter().zip(normals).map(|(p, n)| {
        let n = n.normalize_or(Vec3::Y);
        let tangent = n.any_orthonormal_vector();
        PackedVertex::from_components(
            p.to_array(),
            n.to_array(),
            [0.0; 2],
            tangent.to_array(),
            1.0,
        )
    });
    MeshUpload {
        vertices: vertices.collect(),
        indices,
    }
}
