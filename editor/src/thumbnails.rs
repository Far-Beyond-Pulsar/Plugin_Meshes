//! Asset-browser thumbnails of the meshes' files: source models (FBX, glTF,
//! OBJ, USD, ...) drawn by the meshes' snapshot renderer, and native
//! `.mesh` assets drawn by the meshes' CPU rasteriser.
//!
//! Native `.mesh` thumbnails:
//! A still of the mesh's own triangles (`helio_clade_build::raster`, the one
//! rasteriser behind every still picture). Each section is tinted with the base colour of the material
//! its slot resolves to — the mesh's default material when one is assigned —
//! so a thumbnail shows what the mesh will look like placed. The file's
//! modification time is part of the thumbnail cache key, so assigning a new
//! default material (which rewrites the `.mesh`) refreshes it.

use std::path::Path;

use helio_clade_build::fidelity::{Material, Plant, Proto, Vertex};
use helio_clade_build::raster::{self, Look};
use meshes_component::components::{StaticMeshMaterialSlot, resolve_slot_material};
use meshes_component::mesh_cache::MeshMaterialSlot;

const SIZE: u32 = 128;
const BACKGROUND: [u8; 4] = [0, 0, 0, 255];

/// The source model extensions drawn by [`render_model_thumbnail`].
pub const MODEL_EXTENSIONS: [&str; 10] = [
    "fbx", "gltf", "glb", "obj", "usd", "usda", "usdc", "usdz", "uasset", "umap",
];

/// A source model's thumbnail: the meshes' snapshot renderer.
pub fn render_model_thumbnail(path: &Path) -> Option<image::RgbaImage> {
    match helio_snapshot::render_preview(
        path,
        helio_snapshot::SnapshotConfig {
            width: 128,
            height: 128,
            fit_margin: 1.12,
            ..Default::default()
        },
    ) {
        Ok(image) => Some(image),
        Err(error) => {
            tracing::warn!("mesh thumbnail render failed for {:?}: {error}", path);
            None
        }
    }
}

pub fn render_mesh_thumbnail(path: &Path) -> Option<image::RgbaImage> {
    let asset = meshes_component::mesh_files::load_mesh_asset_upload(path)?;
    let mut mesh = Proto {
        verts: asset
            .geometry
            .vertices
            .iter()
            .map(|v| Vertex { p: v.position, uv: v.tex_coords0, ..Vertex::default() })
            .collect(),
        ..Proto::default()
    };
    for section in &asset.sections {
        let start = section.first_index as usize;
        let end = (start + section.index_count as usize).min(asset.geometry.indices.len());
        let triangles = asset.geometry.indices.get(start..end)?.as_chunks::<3>().0;
        mesh.tris.extend(
            triangles
                .iter()
                .filter(|t| t.iter().all(|&i| (i as usize) < mesh.verts.len())),
        );
        mesh.tri_material
            .resize(mesh.tris.len(), section.material_slot);
    }
    let materials: Vec<Material> = asset.material_slots.iter().map(slot_material).collect();
    let mesh = Plant::single(mesh, Vec::new());
    // Three-quarter view, looking at the mesh's bounds centre.
    let view = raster::fit(&mesh, 0.6, 0.45, SIZE, SIZE, 0.86)?;
    let materials: Vec<&Material> = materials.iter().collect();
    let still = raster::draw(&mesh, &materials, &view, SIZE, SIZE, 3, &Look::default());
    let mut image = image::RgbaImage::from_raw(SIZE, SIZE, still.rgba)?;
    for pixel in image.pixels_mut() {
        let alpha = u32::from(pixel[3]);
        for channel in 0..3 {
            let over = u32::from(pixel[channel]) * alpha + u32::from(BACKGROUND[channel]) * (255 - alpha);
            pixel[channel] = ((over + 127) / 255) as u8;
        }
        pixel[3] = 255;
    }
    Some(image)
}

/// The colour of the material a slot resolves to.
fn slot_material(meta: &MeshMaterialSlot) -> Material {
    let slot = StaticMeshMaterialSlot {
        source_material: meta.source_material,
        name: meta.name.clone(),
        imported_surface: meta.surface,
        mesh_default_material: meta.material_asset.clone(),
        ..Default::default()
    };
    let color = resolve_slot_material(Some(&slot), None).row.base_color;
    Material { tint: [color[0], color[1], color[2]], ..Material::default() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_mesh_api::{MeshUpload, PackedVertex};
    use meshes_component::mesh_cache::{
        ImportedSurfaceMaterial, MeshAssetUpload, MeshSection, encode_asset,
    };

    #[test]
    fn a_mesh_thumbnail_shows_the_section_colour() {
        let vertex = |x, y| {
            PackedVertex::from_components(
                [x, y, 0.0],
                [0.0, 0.0, 1.0],
                [0.0; 2],
                [1.0, 0.0, 0.0],
                1.0,
            )
        };
        let asset = MeshAssetUpload {
            geometry: MeshUpload {
                vertices: vec![vertex(-1.0, -1.0), vertex(1.0, -1.0), vertex(0.0, 1.0)],
                indices: vec![0, 1, 2],
            },
            sections: vec![MeshSection {
                first_index: 0,
                index_count: 3,
                material_slot: 0,
            }],
            material_slots: vec![MeshMaterialSlot {
                surface: ImportedSurfaceMaterial {
                    base_color: [1.0, 0.0, 0.0, 1.0],
                    ..Default::default()
                },
                ..Default::default()
            }],
            bounds: meshes_component::mesh_cache::MeshLocalBounds::from_geometry(&MeshUpload {
                vertices: vec![vertex(-1.0, -1.0), vertex(1.0, -1.0), vertex(0.0, 1.0)],
                indices: vec![0, 1, 2],
            })
            .unwrap(),
            settings: Default::default(),
        };
        let dir = std::env::temp_dir().join(format!("mesh-thumb-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.mesh");
        std::fs::write(&path, encode_asset(&asset, 1)).unwrap();
        let image = render_mesh_thumbnail(&path).expect("renders");
        let centre = image.get_pixel(SIZE / 2, SIZE / 2).0;
        assert!(
            centre[0] > 60 && centre[1] == 0 && centre[2] == 0,
            "{centre:?}"
        );
        assert_eq!(image.get_pixel(0, 0).0, BACKGROUND);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
