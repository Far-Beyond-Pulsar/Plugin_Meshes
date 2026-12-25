//! Why a mesh cannot become virtual geometry and what to do, in words.

use crate::{BuildError, MeshInput, MAX_ROOT_PAGES};
use std::collections::HashMap;

/// From this many of 100 corners with a vertex of their own on
/// ([`unshared_corners`]), a mesh is not indexed at all.
const LOOSE: usize = 90;

/// Of 100 triangle corners, how many have a vertex no other corner uses though
/// another corner is at the same place: what a mesh loses that is not indexed.
fn unshared_corners(mesh: &MeshInput) -> usize {
    let mut uses = vec![0u32; mesh.positions.len()];
    let mut places: HashMap<[u32; 3], u32> = HashMap::new();
    let place = |v: u32| mesh.positions[v as usize].map(|x| (x + 0.0).to_bits());
    for &v in mesh.indices {
        uses[v as usize] += 1;
        *places.entry(place(v)).or_default() += 1;
    }
    let alone = mesh
        .indices
        .iter()
        .filter(|&&v| uses[v as usize] == 1 && places[&place(v)] > 1);
    alone.count() * 100 / mesh.indices.len().max(1)
}

/// What `error` means for `mesh`, and what helps.
pub fn explain(error: &BuildError, mesh: &MeshInput) -> String {
    match error {
        BuildError::RootTooLarge { pages } => {
            let mut said = format!(
                "RootTooLarge: its simplest version still takes {pages} pages of memory, and {MAX_ROOT_PAGES} is the most."
            );
            let alone = unshared_corners(mesh);
            if alone >= LOOSE {
                said += &format!(
                    " {alone} % of its triangle corners have a vertex of their own, so nothing in it is connected. Export it with shared vertices (an indexed mesh, smooth normals, one tangent a vertex) and import it again"
                );
            } else {
                said += &format!(
                    " It is made of very many separate or folded parts ({alone} % of its triangle corners have a vertex of their own). Split it into several meshes, or reduce it, and import it again"
                );
            }
            said
        }
        BuildError::EmptyMesh => "EmptyMesh: every triangle has no area, or there are none. Check the export".into(),
        BuildError::NonFinitePosition => "NonFinitePosition: a vertex is at no valid position. Repair the mesh where it was made and import it again".into(),
        BuildError::FileTooLarge => "FileTooLarge: its cluster data exceeds what one file may hold. Split the mesh".into(),
        BuildError::MaterialTooLarge => "MaterialTooLarge: it has more material sections than virtual geometry can number. Merge some of its materials".into(),
        error => format!("{error}: the mesh's data does not fit together. Import it again"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mesh_without_shared_vertices_is_told_so() {
        // A strip of quads, indexed and with a vertex for every corner.
        let mut positions = Vec::new();
        let mut indices = Vec::new();
        for i in 0..50u32 {
            positions.extend([[i as f32, 0.0, 0.0], [i as f32, 1.0, 0.0]]);
            if i > 0 {
                let a = 2 * i - 2;
                indices.extend([a, a + 2, a + 1, a + 1, a + 2, a + 3]);
            }
        }
        let loose: Vec<[f32; 3]> = indices.iter().map(|&i| positions[i as usize]).collect();
        let all: Vec<u32> = (0..loose.len() as u32).collect();
        let input = |positions, indices| MeshInput {
            positions,
            attributes: &[],
            attribute_stride: 0,
            indices,
            tri_material: &[],
        };
        let error = BuildError::RootTooLarge { pages: 40 };
        let (shared, apart) = (input(&positions, &indices), input(&loose, &all));
        assert_eq!(unshared_corners(&shared), 0);
        assert!(unshared_corners(&apart) >= LOOSE);
        assert!(explain(&error, &apart).contains("shared vertices"));
        assert!(explain(&error, &shared).contains("Split it"));
        assert!(explain(&error, &shared)
            .starts_with("RootTooLarge: its simplest version still takes 40 pages"));
    }
}
