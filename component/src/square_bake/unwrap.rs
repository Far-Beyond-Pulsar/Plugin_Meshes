//! The charts of the merged surface: neighbouring triangles that face the same
//! way along an axis, seen along that axis.

use std::collections::HashMap;

use glam::Vec3;
use helio_mesh_api::{MeshUpload, PackedVertex};

/// One chart: its triangles as vertices of the unwrapped mesh, its axes, and
/// where it is along them, in metres.
pub(super) struct Island {
    pub triangles: Vec<[u32; 3]>,
    pub axes: [usize; 2],
    pub low: [f32; 2],
    pub size: [f32; 2],
}

pub(super) struct Unwrapped {
    /// With a vertex for each chart it is in, and no UVs yet.
    pub mesh: MeshUpload,
    pub charts: Vec<Island>,
}

/// The first of the set `i` is in, halving the way there.
pub(super) fn root(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        parent[i as usize] = parent[parent[i as usize] as usize];
        i = parent[i as usize];
    }
    i
}

/// Which of the six directions each triangle faces most.
fn facing(mesh: &MeshUpload) -> Vec<usize> {
    let triangles = mesh.indices.as_chunks::<3>().0.iter();
    triangles
        .map(|t| {
            let [a, b, c] = t.map(|i| Vec3::from(mesh.vertices[i as usize].position));
            let n = (b - a).cross(c - a);
            let size = n.abs();
            let axis = if size.x >= size.y && size.x >= size.z {
                0
            } else if size.y >= size.z {
                1
            } else {
                2
            };
            axis * 2 + usize::from(n[axis] < 0.0)
        })
        .collect()
}

impl Unwrapped {
    pub fn of(mesh: &MeshUpload) -> Self {
        let triangles = mesh.indices.as_chunks::<3>().0;
        let facing = facing(mesh);
        let mut parent: Vec<u32> = (0..triangles.len() as u32).collect();
        let mut edges: HashMap<(u32, u32, usize), u32> = HashMap::new();
        for (i, t) in triangles.iter().enumerate() {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let other = *edges
                    .entry((a.min(b), a.max(b), facing[i]))
                    .or_insert(i as u32);
                let (a, b) = (root(&mut parent, i as u32), root(&mut parent, other));
                parent[a.max(b) as usize] = a.min(b);
            }
        }
        let mut names: HashMap<u32, usize> = HashMap::new();
        let mut charts: Vec<Island> = Vec::new();
        let mut known: HashMap<(usize, u32), u32> = HashMap::new();
        let mut out = MeshUpload {
            vertices: Vec::new(),
            indices: Vec::new(),
        };
        for (i, t) in triangles.iter().enumerate() {
            let next = charts.len();
            let chart = *names.entry(root(&mut parent, i as u32)).or_insert(next);
            if chart == next {
                let axis = facing[i] / 2;
                charts.push(Island {
                    triangles: Vec::new(),
                    axes: [(axis + 1) % 3, (axis + 2) % 3],
                    low: [0.0; 2],
                    size: [0.0; 2],
                });
            }
            let corners = t.map(|old| {
                *known.entry((chart, old)).or_insert_with(|| {
                    out.vertices.push(mesh.vertices[old as usize]);
                    out.vertices.len() as u32 - 1
                })
            });
            charts[chart].triangles.push(corners);
            out.indices.extend(corners);
        }
        charts.iter_mut().for_each(|chart| measure(chart, &out));
        shade(&mut out, &charts);
        Self { mesh: out, charts }
    }
}

fn measure(chart: &mut Island, mesh: &MeshUpload) {
    let mut low = [f32::INFINITY; 2];
    let mut high = [f32::NEG_INFINITY; 2];
    for &i in chart.triangles.iter().flatten() {
        for (side, &axis) in chart.axes.iter().enumerate() {
            let at = mesh.vertices[i as usize].position[axis];
            low[side] = low[side].min(at);
            high[side] = high[side].max(at);
        }
    }
    chart.low = low;
    chart.size = [high[0] - low[0], high[1] - low[1]];
}

/// Normals of a chart's own faces, so that edges between charts stay hard,
/// and tangents along its first axis with green toward the top of the image.
fn shade(mesh: &mut MeshUpload, charts: &[Island]) {
    let mut normals = vec![Vec3::ZERO; mesh.vertices.len()];
    for t in mesh.indices.as_chunks::<3>().0 {
        let [a, b, c] = t.map(|i| Vec3::from(mesh.vertices[i as usize].position));
        let face = (b - a).cross(c - a);
        t.iter().for_each(|&i| normals[i as usize] += face);
    }
    for chart in charts {
        let [u, v] = chart.axes.map(|axis| Vec3::AXES[axis]);
        for &i in chart.triangles.iter().flatten() {
            let position = mesh.vertices[i as usize].position;
            let n = normals[i as usize].normalize_or(Vec3::Y);
            let tangent = (u - n * n.dot(u)).normalize_or(n.any_orthonormal_vector());
            let sign = if n.cross(tangent).dot(-v) < 0.0 {
                -1.0
            } else {
                1.0
            };
            mesh.vertices[i as usize] = PackedVertex::from_components(
                position,
                n.to_array(),
                [0.0; 2],
                tangent.to_array(),
                sign,
            );
        }
    }
}
