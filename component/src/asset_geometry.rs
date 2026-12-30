//! The geometry of a `.mesh` file a component names, for code that needs it
//! without a component showing it (`engine_backend::scene::asset_geometry`).

use std::path::{Path, PathBuf};

use engine_backend::scene::asset_geometry::AssetGeometry;
use helio_component::subsystems::resolve_asset_path;

use crate::mesh_cache::content_id_for_path;
use crate::mesh_files::open_mesh_asset;

/// The file `path` stands for: absolute, or in the open project.
fn file_of(path: &str) -> Option<PathBuf> {
    let root = engine_state::get_project_path()?;
    Some(resolve_asset_path(Path::new(&root), path))
}

/// The content id of the mesh at `path`.
pub fn mesh_asset_version(path: &str) -> Option<u128> {
    content_id_for_path(&file_of(path)?)
}

/// The full geometry of the mesh at `path`: every section, at its most
/// detailed level.
pub fn mesh_asset_geometry(path: &str) -> Option<AssetGeometry> {
    profiling::profile_scope!("Meshes::AssetGeometry");
    let (asset, _) = open_mesh_asset(&file_of(path)?)?;
    let vertices = asset
        .vertices
        .iter()
        .map(|vertex| vertex.position)
        .collect();
    let count = asset.vertices.len();
    let (triangles, _) = asset.indices.as_chunks::<3>();
    let triangles = triangles
        .iter()
        .copied()
        // A damaged file must not put an index past the vertices.
        .filter(|triangle| triangle.iter().all(|&index| (index as usize) < count))
        .collect();
    Some(AssetGeometry {
        vertices,
        triangles,
    })
}
