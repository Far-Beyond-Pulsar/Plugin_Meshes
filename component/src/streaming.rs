//! How far a mesh matters around its object, for a level that streams
//! (`engine_backend::scene::ClassSpec::streams`).

use std::any::Any;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::StaticMeshComponent;
use crate::components::{SkeletalMeshComponent, rest_radius};
use crate::mesh_cache::{MeshLocalBounds, read_local_bounds};

/// The radius around the object's origin that holds the mesh. `None` for a mesh
/// that has to stay in the world: one that is not a native `.mesh`, or one the
/// level's foliage stands on.
pub fn static_mesh_reach(component: &dyn Any) -> Option<f32> {
    let component = component.downcast_ref::<StaticMeshComponent>()?;
    if component.foliage_ground {
        return None;
    }
    reach_of(&mesh_file(component)?, LOOKED_AT, static_radius)
}

fn mesh_file(component: &StaticMeshComponent) -> Option<PathBuf> {
    let project = engine_state::get_project_path()?;
    let file = crate::components::mesh_source(&project, component.mesh_asset.as_str().trim());
    Some(PathBuf::from(file))
}

/// The sphere around the bounds the mesh's file states, in the mesh's space:
/// its centre and radius. Reads the file.
#[cfg(feature = "gpu")]
pub(crate) fn static_mesh_sphere(component: &StaticMeshComponent) -> Option<[f32; 4]> {
    let bounds = read_local_bounds(&mesh_file(component)?).filter(|bounds| !bounds.is_empty)?;
    let [min, max] = [bounds.min, bounds.max].map(glam::Vec3::from);
    let radius = (max - min).length() * 0.5;
    Some(((min + max) * 0.5).extend(radius).to_array())
}

/// How much further than at rest a skinned mesh is taken to go in a pose. One
/// that an animator or a rig poses stays in the world with it; this is for a
/// pose that something else shows.
const POSED: f32 = 2.0;

/// [`static_mesh_reach`] of a skinned mesh. `None` for one whose file or
/// skeleton is not there.
pub fn skeletal_mesh_reach(component: &dyn Any) -> Option<f32> {
    let component = component.downcast_ref::<SkeletalMeshComponent>()?;
    let file = component.mesh_file()?;
    Some(reach_of(&file, LOOKED_AT, rest_radius)? * POSED)
}

fn static_radius(path: &Path) -> Option<f32> {
    radius(&read_local_bounds(path)?)
}

/// The material slots a level's mesh has once its file is loaded: a level need
/// not list them, and the file may have changed since it was saved.
pub fn static_mesh_as_loaded(now: &dyn Any, authored: &mut dyn Any) {
    if let (Some(now), Some(authored)) = (
        now.downcast_ref::<StaticMeshComponent>(),
        authored.downcast_mut::<StaticMeshComponent>(),
    ) {
        authored.take_slots_as_loaded(now);
    }
}

fn radius(bounds: &MeshLocalBounds) -> Option<f32> {
    let furthest = |axis: usize| bounds.min[axis].abs().max(bounds.max[axis].abs());
    (!bounds.is_empty).then(|| glam::Vec3::from([0, 1, 2].map(furthest)).length())
}

/// For how long a file is taken to be as it was: the objects of one level.
const LOOKED_AT: Duration = Duration::from_secs(1);

/// How far a file's mesh goes, as of its size and time.
struct Known {
    version: (Option<u128>, u64),
    reach: Option<f32>,
    looked_at: Instant,
}

/// What `read` says, once per version of a file: a level names the same
/// few meshes thousands of times. A file looked at within `lasts` is not looked
/// at again. One entry per mesh file.
fn reach_of(path: &Path, lasts: Duration, read_file: fn(&Path) -> Option<f32>) -> Option<f32> {
    static READ: Mutex<Option<HashMap<PathBuf, Known>>> = Mutex::new(None);
    let mut read = READ.lock().unwrap_or_else(PoisonError::into_inner);
    let read = read.get_or_insert_default();
    if let Some(known) = read.get(path) {
        if known.looked_at.elapsed() < lasts {
            return known.reach;
        }
    }
    let file = engine_fs::virtual_fs::metadata(path).ok()?;
    let version = (file.modified_nanos(), file.size);
    let reach = match read.get(path) {
        Some(known) if known.version == version => known.reach,
        _ => read_file(path),
    };
    let known = Known {
        version,
        reach,
        looked_at: Instant::now(),
    };
    read.insert(path.to_path_buf(), known);
    reach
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
        let of = |path: &Path| reach_of(path, Duration::ZERO, static_radius);
        assert_eq!(of(&path), Some(5.0), "the header states it");

        // v2, as older projects hold it: its vertices are read.
        let old = dir.path().join("old.mesh");
        let mut geometry = asset.geometry.clone();
        geometry.vertices.resize(40_000, corner(1.0));
        geometry.vertices.push(corner(-3.0));
        let bytes = encode(&geometry, 7);
        engine_fs::virtual_fs::write_file(&old, &bytes).unwrap();
        assert_eq!(of(&old), Some(5.0));
        engine_fs::virtual_fs::write_file(&old, &bytes[..bytes.len() / 2]).unwrap();
        assert_eq!(of(&old), None, "cut short");

        engine_fs::virtual_fs::write_file(&path, &[b'.'; 256]).unwrap();
        assert_eq!(of(&path), None, "the file changed");
        assert_eq!(radius(&MeshLocalBounds::EMPTY), None);
    }
}
