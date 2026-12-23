//! Where the meshes of an instanced source are drawn: the `.meshinstances`
//! file an import with "Keep instances" on writes beside its `.mesh` files,
//! one per mesh the source holds. It is data for whatever places the model;
//! nothing in the engine places it yet.
//!
//! The file is JSON: the mesh files, named relative to its folder, and one
//! entry per placement with the mesh's index and its transform from mesh space
//! to model space, as the four columns of an affine matrix (x, y, z,
//! translation). A negative determinant mirrors the mesh.

use std::path::Path;

use helio_asset_compat::MeshInstance;
use serde::{Deserialize, Serialize};

use crate::mesh_cache::WrittenPart;

/// The extension of an instance list.
pub const EXTENSION: &str = "meshinstances";
/// The [`asset_import::db::ImportOutput::kind`] of an instance list.
pub const OUTPUT_KIND: &str = "mesh_instances";
const VERSION: u32 = 1;

/// The placements of an imported model's meshes.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct InstanceList {
    pub version: u32,
    /// Mesh file names, in the list's own folder.
    pub meshes: Vec<String>,
    pub instances: Vec<Placement>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Placement {
    /// Index into [`InstanceList::meshes`].
    pub mesh: u32,
    pub transform: [f32; 12],
}

impl Placement {
    pub fn matrix(&self) -> glam::Mat4 {
        glam::Mat4::from(glam::Affine3A::from_cols_array(&self.transform))
    }
}

/// Write the placements of `written`'s meshes to `path`. A placement of a part
/// that made no mesh file (it had no geometry) is left out. The list is bounded
/// by `helio_asset_compat`'s instance limit.
pub fn write(path: &Path, written: &[WrittenPart], placed: &[MeshInstance]) -> Result<(), String> {
    let mut meshes = Vec::with_capacity(written.len());
    let mut mesh_of = std::collections::HashMap::with_capacity(written.len());
    for part in written {
        let name = part
            .path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| format!("{} has no file name", part.path.display()))?;
        mesh_of.insert(part.part, meshes.len() as u32);
        meshes.push(name.to_string());
    }
    let mut instances = Vec::with_capacity(placed.len());
    for instance in placed {
        let Some(&mesh) = mesh_of.get(&instance.part) else {
            continue;
        };
        if !instance.transform.is_finite() {
            return Err("an instance has a transform that is not finite".to_string());
        }
        let transform = glam::Affine3A::from_mat4(instance.transform).to_cols_array();
        instances.push(Placement { mesh, transform });
    }
    let list = InstanceList {
        version: VERSION,
        meshes,
        instances,
    };
    let bytes = serde_json::to_vec(&list).map_err(|e| e.to_string())?;
    engine_fs::virtual_fs::write_file(path, &bytes)
        .map_err(|e| format!("failed to write {}: {e}", path.display()))
}

/// Read an instance list, refusing one that names a mesh it does not list.
pub fn read(path: &Path) -> Result<InstanceList, String> {
    let bytes = engine_fs::virtual_fs::read_file(path)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    let list: InstanceList =
        serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    if list.version != VERSION {
        return Err(format!(
            "{}: unknown version {}",
            path.display(),
            list.version
        ));
    }
    if list
        .instances
        .iter()
        .any(|i| i.mesh as usize >= list.meshes.len())
    {
        return Err(format!("{}: an instance names no mesh", path.display()));
    }
    Ok(list)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::settings::KEEP_INSTANCES as KEEP;
    use asset_import::{Importer, OptionValues, Previous};
    use glam::Vec3;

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

        let list = read(&dir.join("plant.meshinstances")).unwrap();
        assert_eq!(list.meshes.len(), 2);
        assert_eq!(list.instances.len(), 4);
        let blade = list
            .meshes
            .iter()
            .position(|m| m.contains("Blade"))
            .unwrap();
        let mut corners: Vec<Vec3> = list
            .instances
            .iter()
            .filter(|i| i.mesh as usize == blade)
            .map(|i| i.matrix().transform_point3(Vec3::X))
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
        let bytes = std::fs::read(dir.join(&list.meshes[blade])).unwrap();
        let (mesh, _) = crate::mesh_cache::decode_asset(&bytes).unwrap();
        assert_eq!(mesh.geometry.indices.len(), 3);
        assert_eq!(mesh.bounds.max, [1.0, 1.0, 0.0]);

        // Importing again writes the same files.
        let again = import(&dir, &referenced(), &keep);
        assert_eq!(again.asset, imported.asset);
        assert_eq!(again.outputs, imported.outputs);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
