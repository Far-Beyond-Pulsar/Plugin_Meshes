//! How far a mesh matters around its object, for a level that streams
//! (`engine_backend::scene::ClassSpec::streams`).

use std::any::Any;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::StaticMeshComponent;
use crate::mesh_cache::{MeshLocalBounds, read_local_bounds};

/// The radius around the object's origin that holds the mesh. `None` for a mesh
/// that has to stay in the world: one that is not a native `.mesh`, or one the
/// level's foliage stands on.
pub fn static_mesh_reach(component: &dyn Any) -> Option<f32> {
    let component = component.downcast_ref::<StaticMeshComponent>()?;
    if component.foliage_ground {
        return None;
    }
    radius(&asset_bounds(component)?)
}

/// The bounds the mesh's file states.
fn asset_bounds(component: &StaticMeshComponent) -> Option<MeshLocalBounds> {
    let project = engine_state::get_project_path()?;
    let file = crate::components::mesh_source(&project, component.mesh_asset.as_str().trim());
    bounds_of(Path::new(&file), LOOKED_AT)
}

/// The sphere around the bounds the mesh's file states, in the mesh's space:
/// its centre and radius.
#[cfg(feature = "gpu")]
pub(crate) fn static_mesh_sphere(component: &StaticMeshComponent) -> Option<[f32; 4]> {
    let bounds = asset_bounds(component).filter(|bounds| !bounds.is_empty)?;
    let [min, max] = [bounds.min, bounds.max].map(glam::Vec3::from);
    let radius = (max - min).length() * 0.5;
    Some(((min + max) * 0.5).extend(radius).to_array())
}

fn radius(bounds: &MeshLocalBounds) -> Option<f32> {
    let furthest = |axis: usize| bounds.min[axis].abs().max(bounds.max[axis].abs());
    (!bounds.is_empty).then(|| glam::Vec3::from([0, 1, 2].map(furthest)).length())
}

/// For how long a file is taken to be as it was: the objects of one level.
const LOOKED_AT: Duration = Duration::from_secs(1);

/// A file's bounds, as of its size and time.
struct Known {
    version: (Option<u128>, u64),
    bounds: Option<MeshLocalBounds>,
    looked_at: Instant,
}

/// [`read_local_bounds`], once per version of a file: a level names the same
/// few meshes thousands of times. A file looked at within `lasts` is not looked
/// at again. One entry per mesh file.
fn bounds_of(path: &Path, lasts: Duration) -> Option<MeshLocalBounds> {
    static READ: Mutex<Option<HashMap<PathBuf, Known>>> = Mutex::new(None);
    let mut read = READ.lock().unwrap_or_else(PoisonError::into_inner);
    let read = read.get_or_insert_default();
    if let Some(known) = read.get(path) {
        if known.looked_at.elapsed() < lasts {
            return known.bounds;
        }
    }
    let file = engine_fs::virtual_fs::metadata(path).ok()?;
    let version = (file.modified_nanos(), file.size);
    let bounds = match read.get(path) {
        Some(known) if known.version == version => known.bounds,
        _ => read_local_bounds(path),
    };
    let known = Known {
        version,
        bounds,
        looked_at: Instant::now(),
    };
    read.insert(path.to_path_buf(), known);
    bounds
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh_cache::{MeshAssetUpload, encode, encode_asset};
    use helio_mesh_api::{MeshUpload, PackedVertex};

    #[test]
    fn a_native_mesh_of_any_version_has_a_radius_and_another_file_does_not() {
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
        engine_fs::virtual_fs::write_file(&path, &encode_asset(&asset, 7)).unwrap();
        let stated = bounds_of(&path, Duration::ZERO).expect("the header states them");
        assert_eq!(radius(&stated), Some(5.0));

        // v2, as older projects hold it: its vertices are read.
        let old = dir.path().join("old.mesh");
        let mut geometry = asset.geometry.clone();
        geometry.vertices.resize(40_000, corner(1.0));
        geometry.vertices.push(corner(-3.0));
        let bytes = encode(&geometry, 7);
        engine_fs::virtual_fs::write_file(&old, &bytes).unwrap();
        assert_eq!(bounds_of(&old, Duration::ZERO), Some(stated));
        engine_fs::virtual_fs::write_file(&old, &bytes[..bytes.len() / 2]).unwrap();
        assert_eq!(bounds_of(&old, Duration::ZERO), None, "cut short");

        engine_fs::virtual_fs::write_file(&path, &[b'.'; 256]).unwrap();
        assert_eq!(bounds_of(&path, Duration::ZERO), None, "the file changed");
        assert_eq!(radius(&MeshLocalBounds::EMPTY), None);
    }
}
