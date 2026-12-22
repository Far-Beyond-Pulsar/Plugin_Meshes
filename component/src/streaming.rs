//! How far a mesh matters around its object, for a level that streams
//! (`engine_backend::scene::ClassSpec::streams`).

use std::any::Any;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use crate::mesh_cache::{read_local_bounds, MeshLocalBounds};
use crate::StaticMeshComponent;

/// The radius around the object's origin that holds the mesh. `None` for a mesh
/// that has to stay in the world: one whose size its file does not state, or
/// one the level's foliage stands on.
pub fn static_mesh_reach(component: &dyn Any) -> Option<f32> {
    let component = component.downcast_ref::<StaticMeshComponent>()?;
    if component.foliage_ground {
        return None;
    }
    let project = engine_state::get_project_path()?;
    let path = helio_component::subsystems::resolve_asset_path(
        Path::new(&project),
        component.mesh_asset.as_str().trim(),
    );
    radius(&bounds_of(&path)?)
}

fn radius(bounds: &MeshLocalBounds) -> Option<f32> {
    let furthest = |axis: usize| bounds.min[axis].abs().max(bounds.max[axis].abs());
    (!bounds.is_empty).then(|| glam::Vec3::from([0, 1, 2].map(furthest)).length())
}

/// What a file stated, as of its size and time.
type Stated = (Option<u128>, u64, Option<MeshLocalBounds>);

/// [`read_local_bounds`], once per version of a file: a level names the same
/// few meshes thousands of times. One entry per mesh file looked at.
fn bounds_of(path: &Path) -> Option<MeshLocalBounds> {
    static READ: Mutex<Option<HashMap<PathBuf, Stated>>> = Mutex::new(None);
    let file = engine_fs::virtual_fs::metadata(path).ok()?;
    let version = (file.modified_nanos(), file.size);
    let mut read = READ.lock().unwrap_or_else(PoisonError::into_inner);
    let read = read.get_or_insert_default();
    if let Some((modified, size, bounds)) = read.get(path) {
        if (*modified, *size) == version {
            return *bounds;
        }
    }
    let bounds = read_local_bounds(path);
    read.insert(path.to_path_buf(), (version.0, version.1, bounds));
    bounds
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh_cache::{encode_asset, MeshAssetUpload};
    use helio_mesh_api::{MeshUpload, PackedVertex};

    #[test]
    fn a_native_mesh_states_its_radius_and_another_file_does_not() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.mesh");
        let corner = |x: f32| {
            let mut vertex: PackedVertex = bytemuck::Zeroable::zeroed();
            vertex.position = [x, 0.0, 4.0];
            vertex
        };
        let asset = MeshAssetUpload {
            geometry: MeshUpload {
                vertices: vec![corner(-3.0), corner(1.0), corner(2.0)],
                indices: vec![0, 1, 2],
            },
            ..Default::default()
        };
        std::fs::write(&path, encode_asset(&asset, 7)).unwrap();
        let stated = bounds_of(&path).expect("the header states them");
        assert_eq!(radius(&stated), Some(5.0));

        std::fs::write(&path, b"not a mesh, but longer than a header would be: ............................................").unwrap();
        assert_eq!(bounds_of(&path), None, "the file changed");
        assert_eq!(radius(&MeshLocalBounds::EMPTY), None);
    }
}
