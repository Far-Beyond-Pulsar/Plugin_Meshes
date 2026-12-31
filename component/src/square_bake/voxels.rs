//! The sparse grid under the merged surface: of each cell that any triangle
//! passes through, the box of the surface inside it.
//!
//! A thin wall, a floor or an open sheet fills its cells like a solid does, so
//! nothing needs to be watertight and nothing is thinner than what it was.

use std::collections::BTreeMap;

use glam::Vec3;
use helio_mesh_api::MeshUpload;

/// The box of the surface in one cell.
#[derive(Clone, Copy, Debug)]
pub(super) struct Bounds {
    pub low: Vec3,
    pub high: Vec3,
}

impl Bounds {
    pub const NONE: Self = Self {
        low: Vec3::INFINITY,
        high: Vec3::NEG_INFINITY,
    };

    pub fn join(&mut self, other: Self) {
        self.low = self.low.min(other.low);
        self.high = self.high.max(other.high);
    }
}

pub(super) struct Voxels {
    pub origin: Vec3,
    /// The side of a cell, in metres.
    pub cell: f32,
    pub cells: BTreeMap<[i32; 3], Bounds>,
}

/// The most cells a grid holds and the most slabs it cuts triangles into: the
/// bound on memory and on time.
#[derive(Clone, Copy)]
pub(super) struct Limit {
    pub cells: usize,
    pub visits: usize,
}

impl Voxels {
    /// The cells of `mesh`, or `None` when they are more than `limit`.
    pub fn of(mesh: &MeshUpload, origin: Vec3, cell: f32, limit: Limit) -> Option<Self> {
        let mut grid = Self {
            origin,
            cell,
            cells: BTreeMap::new(),
        };
        let mut left = limit;
        for t in mesh.indices.as_chunks::<3>().0 {
            let corners = t.map(|i| Vec3::from(mesh.vertices[i as usize].position));
            grid.split(&corners, 0, [0; 3], &mut left)?;
        }
        Some(grid)
    }

    /// Cut `polygon` into the slabs of `axis`, then each piece into those of
    /// the next: only cells the triangle reaches are looked at.
    fn split(
        &mut self,
        polygon: &[Vec3],
        axis: usize,
        mut key: [i32; 3],
        left: &mut Limit,
    ) -> Option<()> {
        let mut bounds = Bounds::NONE;
        for &p in polygon {
            bounds.join(Bounds { low: p, high: p });
        }
        let along = |at: f32| (at - self.origin[axis]) / self.cell;
        let first = along(bounds.low[axis]).floor() as i32;
        // What ends on a boundary does not reach into the next cell.
        let last = (along(bounds.high[axis]).ceil() as i32 - 1).max(first);
        for slab in first..=last {
            left.visits = left.visits.checked_sub(1)?;
            let piece = if first == last {
                polygon.to_vec()
            } else {
                let at = |i: i32| self.origin[axis] + i as f32 * self.cell;
                let above = clip(polygon, axis, at(slab), 1.0);
                clip(&above, axis, at(slab + 1), -1.0)
            };
            if piece.is_empty() {
                continue;
            }
            key[axis] = slab;
            if axis < 2 {
                self.split(&piece, axis + 1, key, left)?;
            } else {
                let new = !self.cells.contains_key(&key);
                if new {
                    left.cells = left.cells.checked_sub(1)?;
                }
                let held = self.cells.entry(key).or_insert(Bounds::NONE);
                for p in piece {
                    held.join(Bounds { low: p, high: p });
                }
            }
        }
        Some(())
    }
}

/// The part of `polygon` on the side of `at` that `side` points to.
fn clip(polygon: &[Vec3], axis: usize, at: f32, side: f32) -> Vec<Vec3> {
    let mut out = Vec::with_capacity(polygon.len() + 1);
    for (i, &a) in polygon.iter().enumerate() {
        let b = polygon[(i + 1) % polygon.len()];
        let (da, db) = ((a[axis] - at) * side, (b[axis] - at) * side);
        if da >= 0.0 {
            out.push(a);
        }
        if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
            let mut crossing = a.lerp(b, da / (da - db));
            crossing[axis] = at;
            out.push(crossing);
        }
    }
    out
}
