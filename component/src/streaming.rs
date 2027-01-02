//! How far a mesh matters around its object, for a level that streams
//! (`engine_backend::scene::ClassSpec::streams`).

#![cfg_attr(test, expect(clippy::disallowed_methods))]

use std::any::Any;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, UNIX_EPOCH};

use crate::StaticMeshComponent;
use crate::components::SkeletalMeshComponent;
use crate::mesh_cache::{MeshLocalBounds, read_local_bounds};
use crate::mesh_files::primitive_bounds;

/// The radius around the object's origin that holds the mesh. `None` for a mesh
/// that has to stay in the world: one that is neither a native `.mesh` nor an
/// engine primitive, or one the level's foliage stands on.
pub fn static_mesh_reach(component: &dyn Any) -> Option<f32> {
    let component = component.downcast_ref::<StaticMeshComponent>()?;
    if component.foliage_ground {
        return None;
    }
    file_radius(component.mesh_asset.as_str().trim())
}

/// How far the mesh asset at `mesh` reaches from its origin. Reads the file once per version.
pub(crate) fn file_radius(mesh: &str) -> Option<f32> {
    let project = engine_state::get_project_path()?;
    let file = crate::components::mesh_source(&project, mesh);
    let file = Path::new(&file);
    reach_of(vec![Version::of(file)], || static_radius(file))
}

/// The files [`static_mesh_reach`] reads: the mesh, unless it is generated.
pub fn static_mesh_assets(component: &dyn Any) -> Vec<String> {
    let component = component.downcast_ref::<StaticMeshComponent>();
    let mesh = component.filter(|component| {
        !component.foliage_ground && component.mesh_asset.generated_content_id().is_none()
    });
    let mesh = mesh.map(|component| component.mesh_asset.as_str().trim());
    let mesh = mesh.filter(|mesh| !mesh.is_empty());
    mesh.map(str::to_owned).into_iter().collect()
}

/// How much further than at rest a skinned mesh is taken to go in a pose. One
/// that an animator or a rig poses stays in the world with it; this is for a
/// pose that something else shows.
const POSED: f32 = 2.0;

/// [`static_mesh_reach`] of a skinned mesh. `None` for one whose file is not
/// there, is bound to another skeleton by now, or has a skeleton that cannot be
/// read; with one that is not indexed it goes as far as its vertices are stored.
pub fn skeletal_mesh_reach(component: &dyn Any) -> Option<f32> {
    let component = component.downcast_ref::<SkeletalMeshComponent>()?;
    let files = component.shape_paths()?.into_iter().map(Version::of);
    Some(reach_of(files.collect(), || component.rest_radius())? * POSED)
}

/// The files [`skeletal_mesh_reach`] reads: the mesh, and the skeleton whose
/// rest pose places its vertices.
pub fn skeletal_mesh_assets(component: &dyn Any) -> Vec<String> {
    let component = component.downcast_ref::<SkeletalMeshComponent>();
    component.map_or_else(Vec::new, SkeletalMeshComponent::shape_files)
}

fn static_radius(path: &Path) -> Option<f32> {
    let bounds = read_local_bounds(path).or_else(|| primitive_bounds(path));
    radius(&bounds?)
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

/// A file may be written again within one tick of its disk's clock, and look
/// as it did: one written this short a time ago is read again.
const SETTLED: Duration = Duration::from_secs(2);

const VERSION: &str = "mesh.version";

/// Which version of a file there is.
#[derive(PartialEq)]
struct Version {
    file: PathBuf,
    /// `None` for one that is not there.
    size: Option<u64>,
    /// In nanoseconds since the Unix epoch. `None` where files have no time, as
    /// in a packaged game: there, only the size tells.
    written: Option<u128>,
}

impl Version {
    /// Asked once per file while a level is planned
    /// ([`engine_fs::read_ahead`]): it names the same few meshes thousands of
    /// times, and each question to the disk takes a while on Windows.
    fn of(file: &Path) -> Self {
        let found = engine_fs::read_ahead::remembered(VERSION, file, || {
            engine_fs::virtual_fs::metadata(file).ok()
        });
        Self::new(file, found.as_ref())
    }

    fn new(file: &Path, found: Option<&engine_fs::FsMetadata>) -> Self {
        Self {
            file: file.to_path_buf(),
            size: found.map(|found| found.size),
            written: found.and_then(engine_fs::FsMetadata::modified_nanos),
        }
    }

    /// Whether another version would look different. A time that is far ahead is
    /// not one of a moment ago either.
    fn is_settled(&self) -> bool {
        let now = UNIX_EPOCH.elapsed().unwrap_or_default().as_nanos();
        self.written
            .is_none_or(|written| now.abs_diff(written) > SETTLED.as_nanos())
    }
}

/// What `read` says of the first of `files`, once per version of them all: a
/// level names the same few meshes thousands of times. The others are what it
/// reads besides. The versions are asked for every time, once per level load,
/// because a level's files state which version a reach is from. One entry per mesh file.
fn reach_of(files: Vec<Version>, read: impl FnOnce() -> Option<f32>) -> Option<f32> {
    #[derive(Default)]
    struct Known {
        of: Vec<Version>,
        reach: Arc<OnceLock<Option<f32>>>,
    }
    static KNOWN: Mutex<Option<HashMap<PathBuf, Known>>> = Mutex::new(None);

    if !files.iter().all(Version::is_settled) {
        return read();
    }
    let mesh = files.first()?.file.clone();
    let mut known = KNOWN.lock().unwrap_or_else(PoisonError::into_inner);
    let of_mesh = known.get_or_insert_default().entry(mesh).or_default();
    if of_mesh.of != files {
        *of_mesh = Known {
            of: files,
            reach: Arc::default(),
        };
    }
    let reach = Arc::clone(&of_mesh.reach);
    // Not while the file is read: the threads that plan a level wait only for
    // the mesh they ask about.
    drop(known);
    *reach.get_or_init(read)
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
        let of = |path: &Path| reach_of(vec![Version::of(path)], || static_radius(path));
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

    #[test]
    fn a_primitive_has_a_radius_with_and_without_its_model() {
        let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../assets");
        // To the corner of a box of 200 units.
        let want = 100.0 * 3.0_f32.sqrt();
        for name in ["SM_Cube", "SM_Sphere", "SM_Cylinder"] {
            let file = Path::new("meshes/primitives")
                .join(name)
                .with_extension("fbx");
            for path in [models.join(&file), Path::new("nowhere").join(&file)] {
                let radius = static_radius(&path).expect("known");
                assert!((radius - want).abs() < 0.01 * want, "{name}: {radius}");
            }
        }
        assert_eq!(static_radius(Path::new("nowhere/house.fbx")), None);
        assert_eq!(static_radius(Path::new("nowhere/SM_Cube.mesh")), None);
    }

    /// How often `reach_of` reads in `times` asks.
    fn reads(times: usize, files: impl Fn() -> Vec<Version>) -> usize {
        let count = std::cell::Cell::new(0);
        for _ in 0..times {
            let reach = reach_of(files(), || {
                count.set(count.get() + 1);
                Some(1.0)
            });
            assert_eq!(reach, Some(1.0));
        }
        count.get()
    }

    #[test]
    fn a_file_is_read_once_per_version() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("dated.mesh");
        let write = |seconds: u64| {
            engine_fs::virtual_fs::write_file(&path, b"mesh").unwrap();
            let at = std::time::SystemTime::now() - Duration::from_secs(seconds);
            let file = std::fs::File::options().write(true).open(&path).unwrap();
            file.set_modified(at).unwrap();
        };
        let asked = || vec![Version::of(&path)];
        write(100);
        assert_eq!(reads(5, asked), 1);
        write(50);
        assert_eq!(reads(5, asked), 1, "another version");
        assert_eq!(reads(5, asked), 0, "known");

        // With a second file that is not there.
        let gone = dir.path().join("gone.skeleton");
        let asked = || vec![Version::of(&path), Version::of(&gone)];
        assert_eq!(reads(5, asked), 1);
    }

    #[test]
    fn the_disk_is_asked_once_while_a_level_is_planned() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("often.mesh");
        let ahead = engine_fs::read_ahead::ReadAhead::default();
        let size = || ahead.during(|| Version::of(&path).size);
        assert_eq!(size(), None);
        engine_fs::virtual_fs::write_file(&path, b"mesh").unwrap();
        assert_eq!(
            size(),
            Some(4),
            "one that was not there is looked for again"
        );
        engine_fs::virtual_fs::write_file(&path, b"longer").unwrap();
        assert_eq!(size(), Some(4), "the same level");
        assert_eq!(Version::of(&path).size, Some(6), "and what comes after it");
    }

    /// A packaged game's files have none.
    #[test]
    fn a_file_without_a_time_is_read_once() {
        use engine_fs::FsProvider as _;
        let root = Path::new("a_file_without_a_time_is_read_once");
        let mut packaged = engine_fs::PackagedFsProvider::new(root);
        packaged.insert("a.mesh", b"mesh".to_vec()).unwrap();
        let path = root.join("a.mesh");
        let found = packaged.metadata(&path).unwrap();
        assert_eq!(found.modified_nanos(), None);
        assert_eq!(reads(5, || vec![Version::new(&path, Some(&found))]), 1);
    }

    /// Each thread that plans a level may be the first to ask.
    #[test]
    fn threads_that_ask_at_once_read_a_file_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        const THREADS: usize = 4;
        let reads = AtomicUsize::new(0);
        let start = std::sync::Barrier::new(THREADS);
        let ask = || {
            let found = Version {
                file: "threads_that_ask_at_once_read_a_file_once".into(),
                size: Some(4),
                written: None,
            };
            start.wait();
            let reach = reach_of(vec![found], || {
                reads.fetch_add(1, Ordering::Relaxed);
                // For the others to ask meanwhile.
                std::thread::sleep(Duration::from_millis(50));
                Some(1.0)
            });
            assert_eq!(reach, Some(1.0));
        };
        std::thread::scope(|scope| {
            for _ in 0..THREADS {
                scope.spawn(ask);
            }
        });
        assert_eq!(reads.into_inner(), 1);
    }
}
