//! The connected parts of a mesh: what is measured, kept and left out whole.

use std::collections::HashMap;

use glam::Vec3;
use helio_mesh_api::{MeshUpload, PackedVertex};
use helio_vg_build::{Stack, TriSet};
use meshopt::VertexDataAdapter;
use rayon::prelude::*;

/// A connected part with more triangles than this may have its hard edges
/// smoothed to get under the limit. A box has 12, and stays a box.
const BOX: usize = 32;

/// The connected parts of a mesh: what shares no position with another.
pub(super) struct Parts {
    /// Of each vertex.
    of: Vec<u32>,
    triangles: Vec<usize>,
    /// The diagonal of each part's box.
    size: Vec<f32>,
    /// The first vertex of each part's place in space, to order equal parts.
    spread: Vec<u64>,
    /// The diagonal of the whole.
    pub extent: f32,
}

impl Parts {
    pub fn of(mesh: &MeshUpload) -> Self {
        let mut first: HashMap<[u32; 3], u32> = HashMap::new();
        let mut parent: Vec<u32> = (0..mesh.vertices.len() as u32).collect();
        fn root(parent: &mut [u32], mut i: u32) -> u32 {
            while parent[i as usize] != i {
                parent[i as usize] = parent[parent[i as usize] as usize];
                i = parent[i as usize];
            }
            i
        }
        let join = |parent: &mut [u32], a: u32, b: u32| {
            let (a, b) = (root(parent, a), root(parent, b));
            parent[a.max(b) as usize] = a.min(b);
        };
        for (i, v) in mesh.vertices.iter().enumerate() {
            let other = *first
                .entry(v.position.map(f32::to_bits))
                .or_insert(i as u32);
            join(&mut parent, i as u32, other);
        }
        for t in mesh.indices.as_chunks::<3>().0 {
            join(&mut parent, t[0], t[1]);
            join(&mut parent, t[0], t[2]);
        }
        let mut names: HashMap<u32, u32> = HashMap::new();
        let mut boxes: Vec<(Vec3, Vec3)> = Vec::new();
        let of: Vec<u32> = (0..mesh.vertices.len() as u32)
            .map(|i| {
                let next = names.len() as u32;
                let part = *names.entry(root(&mut parent, i)).or_insert(next);
                let at = Vec3::from(mesh.vertices[i as usize].position);
                if part == next {
                    boxes.push((at, at));
                }
                let it = &mut boxes[part as usize];
                *it = (it.0.min(at), it.1.max(at));
                part
            })
            .collect();
        let mut triangles = vec![0; boxes.len()];
        for t in mesh.indices.as_chunks::<3>().0 {
            triangles[of[t[0] as usize] as usize] += 1;
        }
        let whole = boxes
            .iter()
            .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(low, high), it| {
                (low.min(it.0), high.max(it.1))
            });
        let spread = boxes.iter().map(|it| {
            let bytes = bytemuck::bytes_of(&((it.0 + it.1) * 0.5).to_array()).to_vec();
            twox_hash::XxHash3_64::oneshot(&bytes)
        });
        Self {
            triangles,
            size: boxes.iter().map(|it| (it.1 - it.0).length()).collect(),
            spread: spread.collect(),
            extent: if boxes.is_empty() {
                0.0
            } else {
                (whole.1 - whole.0).length()
            },
            of,
        }
    }

    fn part(&self, triangle: &[u32; 3]) -> usize {
        self.of[triangle[0] as usize] as usize
    }

    /// How far `indices` are from `original`, at the corners, edge middles and
    /// centres of both. A part that is gone altogether counts as its size.
    pub fn distance(&self, original: &MeshUpload, indices: &[u32]) -> f32 {
        let at = |i: u32| original.vertices[i as usize].position;
        let mut stays = vec![false; self.size.len()];
        for &i in indices {
            stays[self.of[i as usize] as usize] = true;
        }
        let gone = self
            .size
            .iter()
            .zip(&stays)
            .filter(|(_, stays)| !**stays)
            .fold(0.0f32, |worst, (size, _)| worst.max(*size));
        if indices.is_empty() {
            return gone;
        }
        let corners = |indices: &[u32]| -> Vec<[[f32; 3]; 3]> {
            let triangles = indices.as_chunks::<3>().0.iter();
            triangles.map(|t| t.map(at)).collect()
        };
        let mut before = original.indices.clone();
        let mut triangles = before.as_chunks::<3>().0.to_vec();
        triangles.retain(|t| stays[self.part(t)]);
        before = triangles.into_flattened();
        let (before, after) = (corners(&before), corners(indices));
        let off = |from: &[[[f32; 3]; 3]], to: Vec<[[f32; 3]; 3]>| {
            let set = TriSet::new(to);
            from.par_iter()
                .map_init(Stack::default, |stack, t| {
                    let [a, b, c] = t.map(Vec3::from);
                    let points = [
                        a,
                        b,
                        c,
                        (a + b) * 0.5,
                        (b + c) * 0.5,
                        (c + a) * 0.5,
                        (a + b + c) / 3.0,
                    ];
                    points.into_iter().fold(0.0f32, |worst, p| {
                        worst.max(set.nearest(p.to_array(), u32::MAX, stack).dist)
                    })
                })
                .reduce(|| 0.0, f32::max)
        };
        gone.max(off(&before, after.clone()))
            .max(off(&after, before))
    }

    /// Add to `after` the triangles of `before` of each part it has none of.
    pub fn restore(&self, before: &[u32], after: &mut Vec<u32>) {
        let mut there = vec![false; self.size.len()];
        for t in after.as_chunks::<3>().0 {
            there[self.part(t)] = true;
        }
        let lost = before.as_chunks::<3>().0.iter();
        after.extend(lost.filter(|t| !there[self.part(t)]).flatten());
    }

    /// `indices` with the hard edges of the parts larger than a box smoothed:
    /// corners at one position with one UV become one.
    pub fn smooth(&self, mesh: &MeshUpload, indices: &[u32]) -> Vec<u32> {
        let mut first: HashMap<([u32; 3], [u32; 2]), u32> = HashMap::new();
        indices
            .iter()
            .map(|&i| {
                if self.triangles[self.of[i as usize] as usize] <= BOX {
                    return i;
                }
                let v = &mesh.vertices[i as usize];
                let key = (
                    v.position.map(f32::to_bits),
                    v.tex_coords0.map(f32::to_bits),
                );
                *first.entry(key).or_insert(i)
            })
            .collect()
    }

    /// The triangles of the largest parts that fit `limit`. Equal parts are
    /// taken from all over, not from one side.
    pub fn largest(&self, mesh: &MeshUpload, indices: &[u32], limit: usize) -> Vec<u32> {
        let triangles = indices.as_chunks::<3>().0;
        let mut counts = vec![0usize; self.size.len()];
        for t in triangles {
            counts[self.part(t)] += 1;
        }
        let mut order: Vec<usize> = (0..counts.len()).filter(|&p| counts[p] > 0).collect();
        order.sort_by(|&a, &b| {
            self.size[b]
                .total_cmp(&self.size[a])
                .then(self.spread[a].cmp(&self.spread[b]))
                .then(a.cmp(&b))
        });
        if let Some(&first) = order.first().filter(|&&p| counts[p] > limit) {
            // The largest is over the limit by itself: cluster it, at
            // whatever it costs.
            return self.clustered(mesh, indices, first, limit);
        }
        let mut left = limit;
        let mut keep = vec![false; counts.len()];
        for &part in &order {
            if counts[part] <= left {
                keep[part] = true;
                left -= counts[part];
            }
        }
        let kept = triangles.iter().filter(|t| keep[self.part(t)]);
        kept.flatten().copied().collect()
    }

    fn clustered(&self, mesh: &MeshUpload, indices: &[u32], part: usize, limit: usize) -> Vec<u32> {
        let triangles = indices.as_chunks::<3>().0.iter();
        let of_part = triangles.filter(|t| self.part(t) == part);
        let one: Vec<u32> = of_part.flatten().copied().collect();
        let positions: &[u8] = bytemuck::cast_slice(&mesh.vertices);
        let stride = std::mem::size_of::<PackedVertex>();
        match VertexDataAdapter::new(positions, stride, 0) {
            Ok(vertices) => meshopt::simplify_sloppy(&one, &vertices, limit * 3, f32::MAX, None),
            Err(_) => Vec::new(),
        }
    }
}
