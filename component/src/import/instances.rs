//! Where the meshes of an instanced source are drawn: the `.meshinstances`
//! file an import with "Keep instances" on writes beside its `.mesh` files
//! ([`helio_mesh_api::instance_sets`]), a set a mesh the source holds, in the
//! order of its files and under their names. An `InstancedMeshComponent` a set
//! draws the model.

#![cfg_attr(test, expect(clippy::disallowed_methods))]

use std::path::Path;

use helio_asset_compat::MeshInstance;
use helio_mesh_api::{MeshInstanceRecord, random_of, write_mesh_instances};

use crate::mesh_cache::WrittenPart;

pub use helio_mesh_api::MESH_INSTANCES_EXTENSION as EXTENSION;

/// The [`asset_import::db::ImportOutput::kind`] of an instance file.
pub const OUTPUT_KIND: &str = "mesh_instances";

/// Write the placements of `written`'s meshes to `path`. A placement of a part
/// that made no mesh file (it had no geometry) is left out. How many there are
/// is bounded by `helio_asset_compat`'s instance limit.
pub fn write(path: &Path, written: &[WrittenPart], placed: &[MeshInstance]) -> Result<(), String> {
    let mut sets: Vec<(String, Vec<MeshInstanceRecord>)> = Vec::with_capacity(written.len());
    let mut set_of = std::collections::HashMap::with_capacity(written.len());
    for part in written {
        let name = part
            .path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| format!("{} has no file name", part.path.display()))?;
        set_of.insert(part.part, sets.len());
        sets.push((name.to_string(), Vec::new()));
    }
    for instance in placed {
        let Some(&set) = set_of.get(&instance.part) else {
            continue;
        };
        let matrix = glam::Affine3A::from_mat4(instance.transform);
        let position = matrix.translation.to_array();
        let record = MeshInstanceRecord::new(
            position,
            matrix.matrix3.to_cols_array_2d(),
            random_of(position),
        )
        .ok_or("an instance has a transform that is not finite")?;
        sets[set].1.push(record);
    }
    let mut bytes = Vec::new();
    write_mesh_instances(&mut bytes, &mut sets).map_err(|e| e.to_string())?;
    engine_fs::virtual_fs::save_file(path, &bytes)
        .map_err(|e| format!("failed to write {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::settings::KEEP_INSTANCES as KEEP;
    use asset_import::{Importer, OptionValues, Previous};
    use glam::Vec3;
    use helio_mesh_api::MeshInstanceIndex;

    /// A leaf drawn three times under nested transforms by reference, and a
    /// trunk once.
    fn referenced() -> String {
        plant(
            &format!("class \"Leaf\" {{ {BLADE} }}"),
            "(references = </Plant/Leaf>)",
            "",
        )
    }

    /// The same drawing with every leaf its own mesh, which no composition
    /// makes instances of: what imported before instancing was composed.
    fn copied() -> String {
        plant("", "", BLADE)
    }

    const BLADE: &str = r#"def Mesh "Blade" {
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
    }"#;

    fn plant(prototype: &str, arc: &str, body: &str) -> String {
        format!(
            r#"#usda 1.0
def Xform "Plant" {{
    {prototype}
    def Mesh "Trunk" {{
        point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 4, 0), (0, 4, 0)]
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
    }}
    def Xform "Branch" {{
        double3 xformOp:translate = (10, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Xform "Twig" {{
            float3 xformOp:scale = (2, 2, 2)
            uniform token[] xformOpOrder = ["xformOp:scale"]
            def Xform "A" {arc} {{ {body} }}
            def Xform "B" {arc} {{
                double3 xformOp:translate = (0, 1, 0)
                uniform token[] xformOpOrder = ["xformOp:translate"]
                {body}
            }}
        }}
    }}
    def Xform "C" {arc} {{ {body} }}
}}
"#
        )
    }

    fn import(dir: &Path, usda: &str, options: &OptionValues) -> asset_import::Imported {
        let source = dir.join("plant.usda");
        std::fs::write(&source, usda).unwrap();
        let previous = Previous {
            project_root: dir,
            outputs: &[],
        };
        crate::import::ModelImporter
            .import(&source, &dir.join("plant.mesh"), options, &previous)
            .unwrap()
    }

    fn folder(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("pulsar_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn options(on: &[&str]) -> OptionValues {
        let mut options = OptionValues::new();
        for key in on {
            options.insert(key.to_string(), Box::new(true));
        }
        options
    }

    /// The names of the files an import wrote, and their contents, each sorted:
    /// which copy of a mesh gets which suffix is not part of the result.
    fn written(dir: &Path) -> (Vec<String>, Vec<Vec<u8>>) {
        let mut names = Vec::new();
        let mut contents = Vec::new();
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "usda") {
                continue;
            }
            names.push(path.file_name().unwrap().to_string_lossy().into_owned());
            contents.push(std::fs::read(path).unwrap());
        }
        names.sort();
        contents.sort();
        (names, contents)
    }

    /// The triangles of a `.mesh`, as sorted corner positions.
    fn triangles(path: &Path) -> Vec<[[u32; 3]; 3]> {
        let bytes = std::fs::read(path).unwrap();
        let (mesh, _) = crate::mesh_cache::decode_asset(&bytes).unwrap();
        let mut triangles: Vec<_> = mesh
            .geometry
            .indices
            .chunks_exact(3)
            .map(|t| {
                [0, 1, 2].map(|k| {
                    mesh.geometry.vertices[t[k] as usize]
                        .position
                        .map(f32::to_bits)
                })
            })
            .collect();
        triangles.sort();
        triangles
    }

    #[test]
    fn by_default_a_repeated_mesh_imports_as_a_copy_per_placement() {
        let (by_reference, by_copy) = (folder("usd_referenced"), folder("usd_copied"));
        let first = import(&by_reference, &referenced(), &OptionValues::new());
        let second = import(&by_copy, &copied(), &OptionValues::new());
        assert_eq!(first.parts.len(), 4);
        assert_eq!(second.parts.len(), 4);
        assert_eq!(written(&by_reference), written(&by_copy));

        let combined = options(&[crate::import::settings::COMBINE_MESHES]);
        let first = import(&by_reference, &referenced(), &combined);
        let second = import(&by_copy, &copied(), &combined);
        assert!(first.outputs.is_empty());
        assert_eq!(triangles(&first.asset), triangles(&second.asset));
        assert_eq!(triangles(&first.asset).len(), 5);
        let _ = std::fs::remove_dir_all(&by_reference);
        let _ = std::fs::remove_dir_all(&by_copy);
    }

    #[test]
    fn keeping_instances_writes_each_mesh_once_and_its_placements() {
        let dir = folder("usd_instances");
        let keep = options(&[KEEP]);
        let imported = import(&dir, &referenced(), &keep);
        assert_eq!(imported.parts.len(), 2);
        let list_output = imported
            .outputs
            .iter()
            .find(|o| o.kind == OUTPUT_KIND)
            .expect("the instance list is an output of the import");
        assert_eq!(list_output.path, "plant.meshinstances");

        let mut file = std::fs::File::open(dir.join("plant.meshinstances")).unwrap();
        let list = MeshInstanceIndex::read(&mut file).unwrap();
        assert_eq!(list.sets.len(), 2);
        assert_eq!(list.sets.iter().map(|set| set.record_count).sum::<u32>(), 4);
        let blade = list
            .sets
            .iter()
            .position(|set| set.name.contains("Blade"))
            .unwrap();
        let mut corners: Vec<Vec3> = list
            .records(&mut file, blade, 0, 3)
            .unwrap()
            .iter()
            .map(|record| record.place([1.0, 0.0, 0.0]).into())
            .collect();
        corners.sort_by(|a, b| a.to_array().partial_cmp(&b.to_array()).unwrap());
        let expected = [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(12.0, 0.0, 0.0),
            Vec3::new(12.0, 2.0, 0.0),
        ];
        assert_eq!(corners.len(), 3);
        for (corner, expected) in corners.iter().zip(expected) {
            assert!(
                corner.distance(expected) < 1e-4,
                "{corner} is not {expected}"
            );
        }

        // The mesh stays in its own space, whatever places it.
        let bytes = std::fs::read(dir.join(&list.sets[blade].name)).unwrap();
        let (mesh, _) = crate::mesh_cache::decode_asset(&bytes).unwrap();
        assert_eq!(mesh.geometry.indices.len(), 3);
        assert_eq!(mesh.bounds.max, [1.0, 1.0, 0.0]);

        // Importing again writes the same files. Windows does not replace a
        // file that is still open, so the list is closed first.
        drop(file);
        // Importing again writes the same files.
        let again = import(&dir, &referenced(), &keep);
        assert_eq!(again.asset, imported.asset);
        assert_eq!(again.outputs, imported.outputs);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
