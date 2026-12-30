//! Simpler levels of detail for an imported skinned mesh whose source has one.
//!
//! Each level is made from the finest one, so errors do not add up, and keeps
//! that one's vertices, so its weights, normals and texture coordinates are
//! the source's. A level is shown where what it gets wrong is under a pixel
//! ([`MeshLod::screen_size_threshold`]): the simplifier says how far it moved
//! the surface, so nobody sets distances.
//!
//! How others do it: another engine makes its skeletal levels on import from a
//! table of triangle shares and screen sizes; here the sizes come from the
//! error.

use std::collections::HashMap;

use glam::Vec3;
use skeletal_assets::morph::MorphDelta;
use skeletal_assets::skmesh::{Joint, MeshLod, MeshSection, SkinnedVertex};

/// Triangles of a level for one of the level before.
const SHARE: f32 = 0.4;
/// A level has no fewer triangles, and there are no more levels.
const FEWEST: usize = 120;
const MOST_LEVELS: usize = 6;
/// A try that leaves more of the level before than this is no level.
const WORTH: f32 = 0.75;
/// The height of the view a level's error is measured against: under one of
/// its pixels. A sharper screen shows levels a little early.
const PIXELS: f32 = 1080.0;
/// A level is shown from at most this part of the last one's size on.
const APART: f32 = 0.7;
/// What a normal turned around counts for, as a part of the mesh's size, and
/// how much of its distance a vertex that moves to other joints, or that morph
/// targets move elsewhere, does.
const NORMALS: f32 = 0.02;
const JOINTS: f32 = 0.3;

/// The levels that go under `finest`, whose vertices follow `joints`.
pub fn levels(finest: &MeshLod, joints: &[Joint]) -> Vec<MeshLod> {
    let mut levels: Vec<MeshLod> = Vec::new();
    let Some(shape) = Shape::of(finest, joints) else {
        return levels;
    };
    let mut before = finest.indices.len() / 3;
    let mut shown = finest.screen_size_threshold.min(1.0);
    while levels.len() + 1 < MOST_LEVELS {
        let wanted = (before as f32 * SHARE) as usize;
        if wanted < FEWEST {
            break;
        }
        let (sections, error) = shape.simplified(finest, wanted);
        let triangles = sections.iter().map(|(_, s)| s.len() / 3).sum::<usize>();
        if triangles == 0 || triangles as f32 > before as f32 * WORTH {
            break;
        }
        // Its size on the screen where `error` is a pixel of it.
        let hidden = shape.size / (error.max(1e-6) * PIXELS);
        shown = hidden.min(shown * APART);
        levels.push(level(finest, sections, shown));
        before = triangles;
    }
    levels
}

/// What the simplifier reads of a mesh.
struct Shape {
    positions: Vec<[f32; 3]>,
    /// For each vertex its normal, where its joints are, and where all morph
    /// targets together move it: lips that part are not one surface.
    attributes: Vec<[f32; 9]>,
    /// Vertices on the edge between two sections: each is simplified on its
    /// own, and they stay closed because these stay.
    held: Vec<bool>,
    /// The diameter of the sphere around it.
    size: f32,
}

impl Shape {
    /// `None` for a mesh without a surface.
    fn of(mesh: &MeshLod, joints: &[Joint]) -> Option<Self> {
        let positions: Vec<[f32; 3]> = mesh.vertices.iter().map(|v| v.position).collect();
        let (low, high) = positions
            .iter()
            .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(low, high), &p| {
                (low.min(p.into()), high.max(p.into()))
            });
        let size = (high - low).length();
        if mesh.indices.is_empty() || !size.is_finite() || size <= 0.0 {
            return None;
        }
        let at: Vec<Vec3> = joints
            .iter()
            .map(|joint| {
                let bind = glam::Mat4::from_cols_array(&joint.inverse_bind).inverse();
                Some(bind.w_axis.truncate())
                    .filter(|at| at.is_finite())
                    .unwrap_or_default()
            })
            .collect();
        let mut moved = vec![Vec3::ZERO; mesh.vertices.len()];
        for delta in mesh.morphs.iter().flatten() {
            if let Some(moved) = moved.get_mut(delta.vertex as usize) {
                *moved += Vec3::from(delta.position);
            }
        }
        let attributes = mesh.vertices.iter().zip(moved).map(|(v, moved)| {
            let normal = Vec3::from(v.normal).normalize_or_zero();
            let joint = |(joint, weight): (&u16, &f32)| {
                at.get(usize::from(*joint)).copied().unwrap_or_default() * *weight
            };
            let joints: Vec3 = v.joints.iter().zip(&v.weights).map(joint).sum();
            let [a, b, c] = normal.to_array();
            let [d, e, f] = joints.to_array();
            let [g, h, i] = moved.to_array();
            [a, b, c, d, e, f, g, h, i]
        });
        Some(Self {
            attributes: attributes.collect(),
            held: between_sections(mesh),
            positions,
            size,
        })
    }

    /// Each section with its slot, `wanted` triangles together, and how far
    /// the surface moved.
    fn simplified(&self, mesh: &MeshLod, wanted: usize) -> (Vec<(u32, Vec<u32>)>, f32) {
        let share = wanted as f32 / (mesh.indices.len() / 3) as f32;
        let positions = bytemuck::cast_slice(&self.positions);
        let vertices = meshopt::VertexDataAdapter::new(positions, 12, 0)
            .expect("three floats for every vertex");
        let normal = NORMALS * self.size;
        let n = normal;
        let weights = [n, n, n, JOINTS, JOINTS, JOINTS, JOINTS, JOINTS, JOINTS];
        let mut moved = 0.0f32;
        let sections = mesh.sections.iter().map(|section| {
            let first = section.first_index as usize;
            let indices = &mesh.indices[first..first + section.index_count as usize];
            let mut error = 0.0;
            let target = ((indices.len() / 3) as f32 * share) as usize * 3;
            let left = meshopt::simplify_with_attributes_and_locks(
                indices,
                &vertices,
                self.attributes.as_flattened(),
                &weights,
                std::mem::size_of::<[f32; 9]>(),
                &self.held,
                target,
                f32::MAX,
                meshopt::SimplifyOptions::ErrorAbsolute | meshopt::SimplifyOptions::Prune,
                Some(&mut error),
            );
            moved = moved.max(error);
            (section.material_slot, left)
        });
        let sections = sections.collect();
        (sections, moved)
    }
}

/// Which vertices are at a place that more than one section has.
fn between_sections(mesh: &MeshLod) -> Vec<bool> {
    const SEVERAL: usize = usize::MAX;
    if mesh.sections.len() < 2 {
        return vec![false; mesh.vertices.len()];
    }
    let place = |v: u32| mesh.vertices[v as usize].position.map(f32::to_bits);
    let mut of: HashMap<[u32; 3], usize> = HashMap::new();
    for (i, section) in mesh.sections.iter().enumerate() {
        let first = section.first_index as usize;
        for &v in &mesh.indices[first..first + section.index_count as usize] {
            let section = of.entry(place(v)).or_insert(i);
            if *section != i {
                *section = SEVERAL;
            }
        }
    }
    (0..mesh.vertices.len() as u32)
        .map(|v| of.get(&place(v)) == Some(&SEVERAL))
        .collect()
}

/// A level of `finest` with the triangles of `sections` and the vertices they
/// use.
fn level(finest: &MeshLod, sections: Vec<(u32, Vec<u32>)>, shown: f32) -> MeshLod {
    let mut level = MeshLod {
        screen_size_threshold: shown,
        ..Default::default()
    };
    let mut at: HashMap<u32, u32> = HashMap::new();
    for (material_slot, triangles) in sections {
        if triangles.is_empty() {
            continue;
        }
        let triangles = meshopt::optimize_vertex_cache(&triangles, finest.vertices.len());
        level.sections.push(MeshSection {
            first_index: level.indices.len() as u32,
            index_count: triangles.len() as u32,
            material_slot,
        });
        for v in triangles {
            let new = *at.entry(v).or_insert_with(|| {
                let vertex: SkinnedVertex = finest.vertices[v as usize];
                level.vertices.push(vertex);
                level.vertices.len() as u32 - 1
            });
            level.indices.push(new);
        }
    }
    let morphs = finest.morphs.iter().map(|deltas| {
        let kept = deltas.iter().filter_map(|delta| {
            let vertex = *at.get(&delta.vertex)?;
            Some(MorphDelta { vertex, ..*delta })
        });
        kept.collect()
    });
    level.morphs = morphs.collect();
    level
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A capsule-like tube 2 m tall and 0.4 m across, on two joints, its
    /// lower half one section and its upper half another.
    fn tube(rings: u32, around: u32) -> (MeshLod, Vec<Joint>) {
        let mut mesh = MeshLod {
            screen_size_threshold: 1.0,
            ..Default::default()
        };
        for r in 0..=rings {
            let y = 2.0 * r as f32 / rings as f32;
            for s in 0..around {
                let (sin, cos) = (std::f32::consts::TAU * s as f32 / around as f32).sin_cos();
                let up = (y - 0.5).clamp(0.0, 1.0);
                mesh.vertices.push(SkinnedVertex {
                    position: [cos * 0.2, y, sin * 0.2],
                    normal: [cos, 0.0, sin],
                    uv: [s as f32 / around as f32, y],
                    joints: [0, 1, 0, 0],
                    weights: [1.0 - up, up, 0.0, 0.0],
                });
            }
        }
        for half in 0..2 {
            let first_index = mesh.indices.len() as u32;
            for r in half * rings / 2..(half + 1) * rings / 2 {
                for s in 0..around {
                    let next = (s + 1) % around;
                    let (a, b) = (r * around + s, r * around + next);
                    let (c, d) = (a + around, b + around);
                    mesh.indices.extend([a, c, b, b, c, d]);
                }
            }
            mesh.sections.push(MeshSection {
                first_index,
                index_count: mesh.indices.len() as u32 - first_index,
                material_slot: half,
            });
        }
        let joint = |y: f32| Joint {
            bone: format!("at {y}"),
            inverse_bind: glam::Mat4::from_translation(Vec3::NEG_Y * y).to_cols_array(),
        };
        (mesh, vec![joint(0.0), joint(1.0)])
    }

    #[test]
    fn levels_shrink_and_are_shown_where_they_look_the_same() {
        let (mut mesh, joints) = tube(60, 64);
        // The upper half bends to the side.
        let bent = (mesh.vertices.iter().zip(0..)).filter(|(v, _)| v.position[1] > 1.0);
        let bent = bent.map(|(v, vertex)| MorphDelta {
            vertex,
            position: [v.position[1] - 1.0, 0.0, 0.0],
            normal: [0.0; 3],
        });
        mesh.morphs = vec![Vec::new(), bent.collect()];
        let levels = levels(&mesh, &joints);
        assert!(levels.len() >= 3, "{} levels", levels.len());
        let mut before = &mesh;
        for level in &levels {
            assert!(level.indices.len() < before.indices.len() * 3 / 4);
            assert!(level.vertices.len() < before.vertices.len());
            assert!(level.screen_size_threshold < before.screen_size_threshold);
            assert!(level.screen_size_threshold > 0.0);
            assert_eq!(level.sections.len(), 2, "both materials are still there");
            // A pixel of 1080 at the size it is first shown at.
            let pixel = 2.05 / (level.screen_size_threshold * PIXELS);
            for vertex in &level.vertices {
                assert!(mesh.vertices.contains(vertex), "a vertex of the source");
            }
            for triangle in level.indices.chunks_exact(3) {
                let at = |i: usize| Vec3::from(level.vertices[triangle[i] as usize].position);
                let middle = (at(0) + at(1) + at(2)) / 3.0;
                let off = 0.2 - Vec3::new(middle.x, 0.0, middle.z).length();
                assert!(off < pixel * 1.5, "{off} m inside, a pixel is {pixel} m");
            }
            let upper = level.vertices.iter().filter(|v| v.position[1] > 1.0);
            assert_eq!(level.morphs[1].len(), upper.count());
            for delta in &level.morphs[1] {
                let at = level.vertices[delta.vertex as usize].position;
                assert_eq!(delta.position[0], at[1] - 1.0, "its own vertex's");
            }
            before = level;
        }
    }

    #[test]
    fn sections_stay_closed_where_they_meet() {
        let (mesh, joints) = tube(60, 64);
        for level in levels(&mesh, &joints) {
            let seam = |section: &MeshSection| {
                let first = section.first_index as usize;
                let mut places: Vec<[u32; 3]> = level.indices
                    [first..first + section.index_count as usize]
                    .iter()
                    .map(|v| level.vertices[*v as usize].position)
                    .filter(|p| p[1] == 1.0)
                    .map(|p| p.map(f32::to_bits))
                    .collect();
                places.sort_unstable();
                places.dedup();
                places
            };
            assert_eq!(seam(&level.sections[0]), seam(&level.sections[1]));
        }
    }

    #[test]
    fn a_small_mesh_stays_as_it_is() {
        let (mesh, joints) = tube(4, 8);
        assert!(levels(&mesh, &joints).is_empty());
        assert!(levels(&MeshLod::default(), &[]).is_empty());
    }
}
