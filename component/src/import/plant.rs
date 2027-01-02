//! A USD imported as a plant (the "Plant" option): the whole file as one
//! `.mesh`, the plant's far representation and materials, and beside it the
//! instanced plant source (`.plantsrc`) of the meshes the file draws several
//! times, which the Clade preparer cooks ([`crate::clade_prepare`]).
//!
//! Every mesh of the file is one prototype of one piece, placed where the file
//! draws it, so the source holds each mesh once and draws what the `.mesh`
//! does. The source's materials are the `.mesh`'s sections, in order.

use std::collections::HashMap;
use std::path::Path;

use asset_import::db::ImportOutput;
use asset_import::{Imported, OptionValues, Previous};
use helio_asset_compat::{ConvertedScene, ConvertedSectionedMesh};
use helio_clade_build::fidelity::Texture;
use helio_clade_build::source::from_mesh;
use helio_clade_format::source::{
    EXTENSION, IDENTITY, MAX_OPACITY_SIDE, MaterialRole, Piece, Placement, PlantSource, Prototype,
    SourceMaterial, SourceMesh,
};
use plugin_editor_api::SourceSurface;

use crate::clade_store::{is_foliage, source_vertex};
use crate::mesh_cache;

/// The [`ImportOutput::kind`] of a plant source.
pub const OUTPUT_KIND: &str = "plant_source";

/// Write `asset` (the file whole) and the plant source of `instanced`, the same
/// file loaded keeping its instances.
pub fn import(
    instanced: &ConvertedScene,
    source: &Path,
    asset: &Path,
    options: &OptionValues,
    previous: &Previous,
    surfaces: Vec<SourceSurface>,
) -> Result<Imported, String> {
    let baked = mesh_cache::load_import_scene(source, options, false)?;
    let sections: Vec<Option<usize>> = baked
        .sectioned_mesh
        .as_ref()
        .ok_or("the model has no geometry")?
        .sections
        .iter()
        .map(|section| section.material_index)
        .collect();
    let plant = plant_source(instanced, &sections)?;
    let bytes = plant.encode().map_err(|e| e.to_string())?;
    let path = asset.with_extension(EXTENSION);
    let mut new_files = super::rig::NewFiles::default();
    new_files.add(asset);
    new_files.add(&path);
    let asset = mesh_cache::write_static_mesh(baked, asset)?;
    engine_fs::virtual_fs::write_file_atomically(&path, &bytes)
        .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
    new_files.keep();
    Ok(Imported {
        asset,
        outputs: vec![ImportOutput {
            path: asset_import::db::relative_key(previous.project_root, &path),
            kind: OUTPUT_KIND.to_string(),
            id: None,
            source_name: None,
            source_skin: None,
        }],
        surfaces,
        ..Default::default()
    })
}

/// The plant source of `scene`, a scene that kept its instances: material `i`
/// is the source material `sections[i]`.
fn plant_source(scene: &ConvertedScene, sections: &[Option<usize>]) -> Result<PlantSource, String> {
    let mut textures: HashMap<std::path::PathBuf, Option<Texture>> = HashMap::new();
    let materials = sections
        .iter()
        .enumerate()
        .map(|(section, &material)| source_material(scene, section, material, &mut textures))
        .collect();
    let meshes = scene
        .parts
        .iter()
        .map(|part| source_mesh(part, sections))
        .collect::<Result<Vec<_>, _>>()?;
    let prototypes = (0..meshes.len() as u32)
        .map(|mesh| Prototype {
            pieces: vec![Piece {
                mesh,
                transform: IDENTITY,
            }],
        })
        .collect();
    let placements = scene
        .instances
        .iter()
        .map(|instance| Placement {
            prototype: instance.part as u32,
            transform: std::array::from_fn(|row| instance.transform.row(row).to_array()),
        })
        .collect();
    Ok(PlantSource {
        materials,
        meshes,
        prototypes,
        placements,
    })
}

fn source_mesh(
    part: &ConvertedSectionedMesh,
    sections: &[Option<usize>],
) -> Result<SourceMesh, String> {
    let mut mesh = SourceMesh {
        vertices: part.vertices.iter().map(source_vertex).collect(),
        ..SourceMesh::default()
    };
    for section in &part.sections {
        let material = sections
            .iter()
            .position(|&s| s == section.material_index)
            .ok_or_else(|| format!("{} has a material the whole mesh does not", part.name))?;
        for triangle in section.indices.chunks_exact(3) {
            mesh.triangles.push([triangle[0], triangle[1], triangle[2]]);
            mesh.triangle_material.push(material as u32);
        }
    }
    Ok(mesh)
}

/// What the cook reads of a section's material: the same reading a derived
/// plant has of a mesh's slots (`crate::clade_store`).
fn source_material(
    scene: &ConvertedScene,
    section: usize,
    material: Option<usize>,
    textures: &mut HashMap<std::path::PathBuf, Option<Texture>>,
) -> SourceMaterial {
    let converted = material.and_then(|i| scene.materials.get(i));
    let named = material.and_then(|i| scene.material_sources.get(i));
    let flags = converted.map_or(0, |m| m.gpu.flags);
    let alpha_cutoff = converted
        .filter(|_| flags & helio_mats::FLAG_ALPHA_TEST != 0)
        .map(|m| m.textures.alpha_cutoff);
    let two_sided = flags & helio_mats::FLAG_DOUBLE_SIDED != 0;
    let mut base_color = converted.map_or([1.0; 3], |m| {
        [
            m.gpu.base_color[0],
            m.gpu.base_color[1],
            m.gpu.base_color[2],
        ]
    });
    let mut opacity = None;
    let image = named.and_then(|source| {
        source
            .images
            .iter()
            .find(|i| i.semantic == helio_asset_compat::TextureSemantic::BaseColor)
    });
    if let Some(image) = image {
        let texture = textures.entry(image.path.clone()).or_insert_with(|| {
            let decoded = engine_fs::virtual_fs::read_file(&image.path)
                .map_err(|e| e.to_string())
                .and_then(|bytes| image::load_from_memory(&bytes).map_err(|e| e.to_string()));
            match decoded {
                Ok(decoded) => {
                    let rgba = decoded.to_rgba8();
                    Some(Texture::from_srgb8(
                        rgba.as_raw(),
                        rgba.width(),
                        rgba.height(),
                        MAX_OPACITY_SIDE,
                    ))
                }
                Err(error) => {
                    tracing::warn!(
                        "plant import: {} is not read ({error}); its material is cooked whole",
                        image.path.display()
                    );
                    None
                }
            }
        });
        if let Some(texture) = texture {
            let (mean, mask) = from_mesh::surface_of(texture, alpha_cutoff);
            base_color = std::array::from_fn(|k| mean[k] * base_color[k]);
            if image.transform == helio_mats::TextureTransform::IDENTITY {
                opacity = mask;
            }
        }
    }
    SourceMaterial {
        name: named
            .map(|m| m.name.clone())
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| format!("section {section}")),
        role: if is_foliage(alpha_cutoff, two_sided) {
            MaterialRole::Foliage
        } else {
            MaterialRole::Solid
        },
        albedo: String::new(),
        base_color,
        alpha_cutoff,
        two_sided,
        opacity,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::settings::PLANT;
    use asset_import::Importer;

    /// Three leaves drawn by reference and a trunk.
    const PLANT_FILE: &str = r#"#usda 1.0
def Xform "Plant" {
    class "Leaf" {
        def Mesh "Blade" {
            point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
        }
    }
    def Mesh "Trunk" {
        point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 4, 0), (0, 4, 0)]
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
    }
    def "A" (references = </Plant/Leaf>) {}
    def "B" (references = </Plant/Leaf>) {
        double3 xformOp:translate = (10, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def "C" (references = </Plant/Leaf>) {
        double3 xformOp:translate = (0, 5, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
}
"#;

    /// A plant whose source cannot be written leaves no mesh behind.
    #[test]
    fn a_failed_plant_import_leaves_no_new_mesh() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let source = root.join("plant.usda");
        std::fs::write(&source, PLANT_FILE).unwrap();
        // A folder where the plant source goes cannot be written over.
        std::fs::create_dir(root.join("plant.plantsrc")).unwrap();
        let mut options = OptionValues::new();
        options.insert(PLANT.into(), Box::new(true));
        let previous = Previous {
            project_root: root,
            outputs: &[],
        };
        let imported = crate::import::ModelImporter.import(
            &source,
            &root.join("plant.mesh"),
            &options,
            &previous,
        );
        assert!(imported.is_err());
        assert!(!root.join("plant.mesh").exists());
        assert!(root.join("plant.plantsrc").is_dir());
    }

    /// The expanded triangles of the plant source are the whole mesh's.
    #[test]
    fn a_plant_is_its_whole_mesh_and_the_source_of_its_instances() {
        let dir = std::env::temp_dir().join(format!("usd_plant_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("plant.usda");
        std::fs::write(&source, PLANT_FILE).unwrap();
        let mut options = OptionValues::new();
        options.insert(PLANT.into(), Box::new(true));
        let imported = crate::import::ModelImporter
            .import(
                &source,
                &dir.join("plant.mesh"),
                &options,
                &Previous {
                    project_root: &dir,
                    outputs: &[],
                },
            )
            .unwrap();
        assert_eq!(imported.outputs[0].path, "plant.plantsrc");
        let plant =
            PlantSource::decode(&std::fs::read(dir.join("plant.plantsrc")).unwrap()).unwrap();
        let bytes = std::fs::read(&imported.asset).unwrap();
        let (mesh, _) = mesh_cache::decode_asset(&bytes).unwrap();
        assert_eq!(plant.drawn_triangles(), 5);
        assert_eq!(
            plant.drawn_triangles(),
            mesh.geometry.indices.len() as u64 / 3
        );
        assert_eq!((plant.meshes.len(), plant.placements.len()), (2, 4));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
