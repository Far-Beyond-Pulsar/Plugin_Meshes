//! What loading a mesh takes, for the budget of the loads in flight
//! (`pulsar_scenedb::set_load_budget`), and how large meshes are, for loading
//! those that are large on screen first.

#![cfg_attr(test, expect(clippy::disallowed_methods))]

use std::collections::HashMap;
use std::path::Path;
use std::sync::{PoisonError, RwLock};

use helio_mesh_api::PackedVertex;
use pulsar_scenedb::AssetId;

#[cfg(any(feature = "gpu", test))]
use crate::mesh_cache::MeshLocalBounds;

/// The bytes loading the mesh file at `source` takes at its height beyond what
/// the loaded mesh keeps: decoding it, writing its converted form to the
/// project's cache, cutting its fallback, and the copy waiting for the GPU. An
/// estimate on the high side, from the file's header.
pub(crate) fn load_cost(source: &str, _tier: u8) -> u64 {
    let path = Path::new(source);
    let Some(file) = crate::mesh_cache::geometry_counts(path) else {
        // A source model: its bytes, the parsed scene, the mesh made of it.
        return engine_fs::virtual_fs::metadata(path).map_or(0, |file| file.size * 4);
    };
    let whole = geometry_bytes([file.vertices as u64, file.indices as u64]);
    let decode = if file.mappable || crate::mesh_cache::is_converted(path) {
        0
    } else {
        // The file's bytes and the decoded geometry, then that and the cache
        // file's bytes.
        whole * 2
    };
    decode + uploaded(path, &file, whole)
}

fn geometry_bytes([vertices, indices]: [u64; 2]) -> u64 {
    vertices * std::mem::size_of::<PackedVertex>() as u64 + indices * 4
}

/// What goes to the GPU, or the cut of it still to make.
#[cfg(feature = "gpu")]
fn uploaded(path: &Path, file: &crate::mesh_cache::GeometryCounts, whole: u64) -> u64 {
    crate::expected_geometry::counts_of(path, file).map_or(whole, geometry_bytes)
}

#[cfg(not(feature = "gpu"))]
fn uploaded(_: &Path, _: &crate::mesh_cache::GeometryCounts, _: u64) -> u64 {
    0
}

/// The radii of the meshes whose headers were read.
static EXTENTS: RwLock<Option<HashMap<AssetId, f32>>> = RwLock::new(None);

/// The radius of `asset`, if its file's header was read.
pub(crate) fn extent(asset: AssetId) -> Option<f32> {
    EXTENTS
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()?
        .get(&asset)
        .copied()
}

/// `asset`'s file says its geometry lies within `bounds`.
#[cfg(feature = "gpu")]
pub(crate) fn note_extent(asset: AssetId, bounds: &MeshLocalBounds) {
    if let Some(radius) = radius(bounds) {
        EXTENTS
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .get_or_insert_default()
            .insert(asset, radius);
    }
}

#[cfg(any(feature = "gpu", test))]
fn radius(bounds: &MeshLocalBounds) -> Option<f32> {
    let half = [0, 1, 2].map(|axis| (bounds.max[axis] - bounds.min[axis]) * 0.5);
    let radius = half.iter().map(|side| side * side).sum::<f32>().sqrt();
    (!bounds.is_empty && radius.is_finite() && radius > 0.0).then_some(radius)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file that is mapped costs its upload; one that is decoded more.
    #[test]
    fn a_load_costs_what_its_header_says() {
        let upload = helio_mesh_api::MeshUpload {
            vertices: vec![PackedVertex::default(); 300],
            indices: (0..300).collect(),
        };
        let dir = std::env::temp_dir();
        let old = dir.join(format!("load-cost-{}.mesh", std::process::id()));
        std::fs::write(&old, crate::mesh_cache::encode(&upload, 7)).unwrap();
        let bytes = geometry_bytes([300, 300]);
        let shown = if cfg!(feature = "gpu") { bytes } else { 0 };
        assert_eq!(load_cost(old.to_str().unwrap(), 0), bytes * 2 + shown);
        let _ = std::fs::remove_file(&old);

        let model = dir.join(format!("load-cost-{}.obj", std::process::id()));
        std::fs::write(&model, [b'#'; 100]).unwrap();
        assert_eq!(load_cost(model.to_str().unwrap(), 0), 400);
        let _ = std::fs::remove_file(&model);
        assert_eq!(load_cost(model.to_str().unwrap(), 0), 0, "no such file");
    }

    #[test]
    fn a_mesh_is_as_large_as_its_bounds() {
        let mut bounds = MeshLocalBounds {
            min: [-3.0, 0.0, 0.0],
            max: [3.0, 8.0, 0.0],
            is_empty: false,
        };
        assert_eq!(radius(&bounds), Some(5.0));
        bounds.is_empty = true;
        assert_eq!(radius(&bounds), None);
    }
}
