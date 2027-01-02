//! What a level's meshes will put in the mesh pools, told to the pools while
//! the meshes load.
//!
//! The pools grow as geometry arrives, and each growth copies what is there
//! into a larger buffer while both exist. The files say how large their
//! geometry is long before it is loaded, so once a level names its meshes a job
//! reads their headers, and the pools' next growth makes room for all of them
//! (`VarLenGpuPool::expect`). An estimate that is wrong costs a growth as
//! before, or some room until the next one; nothing depends on it.

#![cfg_attr(test, expect(clippy::disallowed_methods))]

use std::collections::HashMap;
use std::path::Path;
use std::sync::mpsc;

use helio_mesh_api::PackedVertex;
use pulsar_scenedb::gpu::SceneGpuStore;
use pulsar_scenedb::{AssetId, ChangeCursor, ChangeRead, ComponentChange, World};

use crate::components::{MeshGeometryKey, StaticMeshComponent};
use crate::mesh_cache::GeometryCounts;
use crate::virtual_geometry_host::FallbackSize;

/// Vertices and indices.
type Counts = [u64; 2];

/// The meshes a world waits for and what they will upload.
#[derive(Default)]
pub(crate) struct ExpectedGeometry {
    cursor: Option<ChangeCursor>,
    changes: Vec<ComponentChange>,
    /// The meshes named and not bound yet; `None` until the job read the file.
    waiting: HashMap<AssetId, Option<Counts>>,
    /// Meshes to read next.
    ask: Vec<AssetId>,
    job: Option<mpsc::Receiver<Vec<(AssetId, Counts)>>>,
    announced: Counts,
}

impl ExpectedGeometry {
    /// Follows `world`'s changes and tells `store`'s pools what is still to
    /// come, when that changed. No work while nothing loads.
    pub fn update(&mut self, world: &World, store: &SceneGpuStore) {
        let mut changed = self.follow(world);
        if !self.waiting.is_empty() && !world.asset_work_pending() {
            // What is left failed to load, or left the level.
            self.waiting.clear();
            self.ask.clear();
            changed = true;
        }
        if let Some(read) = self.job.as_ref().and_then(|job| match job.try_recv() {
            Ok(read) => Some(read),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => Some(Vec::new()),
        }) {
            self.job = None;
            for (asset, counts) in read {
                // Not one that was bound meanwhile.
                if let Some(waiting) = self.waiting.get_mut(&asset) {
                    *waiting = Some(counts);
                    changed = true;
                }
            }
        }
        if self.job.is_none() && !self.ask.is_empty() {
            self.job = Some(spawn_read(std::mem::take(&mut self.ask)));
        }
        if changed {
            self.announce(store);
        }
    }

    fn announce(&mut self, store: &SceneGpuStore) {
        let [vertices, indices] = self.waiting.values().flatten().fold([0; 2], add);
        if [vertices, indices] == self.announced {
            return;
        }
        let pools = (
            store.interned_var_len_pool::<PackedVertex>(helio_mesh_api::MESH_VERTICES.key()),
            store.interned_var_len_pool::<u32>(helio_mesh_api::MESH_INDICES.key()),
        );
        // The pools exist from the first mesh component's first write.
        if let (Some(vertex_pool), Some(index_pool)) = pools {
            vertex_pool.underlying().expect(vertices);
            index_pool.underlying().expect(indices);
            self.announced = [vertices, indices];
        }
    }

    /// Takes in the mesh components that changed; whether a mesh stopped being
    /// waited for.
    fn follow(&mut self, world: &World) -> bool {
        let rescan = match self.cursor.as_mut() {
            None => true,
            Some(cursor) => {
                self.changes.clear();
                world.read_changes(cursor, &mut self.changes) == ChangeRead::Overflowed
            }
        };
        if rescan {
            // Open first: a change made during the scan is read next frame.
            self.cursor = Some(world.open_change_cursor::<StaticMeshComponent>());
            let mut arrived = false;
            for (_, mesh) in world.query::<&StaticMeshComponent>() {
                arrived |= self.track(mesh);
            }
            return arrived;
        }
        let changes = std::mem::take(&mut self.changes);
        let mut arrived = false;
        for change in &changes {
            if let Some(mesh) = world.get::<StaticMeshComponent>(change.entity) {
                arrived |= self.track(mesh);
            }
        }
        self.changes = changes;
        arrived
    }

    fn track(&mut self, mesh: &StaticMeshComponent) -> bool {
        if mesh.mesh.is_zero() {
            return false;
        }
        if mesh.geometry_key != MeshGeometryKey::NONE {
            return self.waiting.remove(&mesh.mesh).is_some();
        }
        self.waiting.entry(mesh.mesh).or_insert_with(|| {
            self.ask.push(mesh.mesh);
            None
        });
        false
    }
}

fn add(a: Counts, b: &Counts) -> Counts {
    [a[0] + b[0], a[1] + b[1]]
}

/// Reads what each of `assets` will upload, on a task.
fn spawn_read(assets: Vec<AssetId>) -> mpsc::Receiver<Vec<(AssetId, Counts)>> {
    let (tx, rx) = mpsc::channel();
    helio_tasks::submit(
        helio_tasks::JobSpec::new("Read mesh sizes").owner("meshes"),
        move |_| {
            let mut read = Vec::with_capacity(assets.len());
            for asset in assets {
                let Some((_, source)) = asset.source() else {
                    continue;
                };
                let path = Path::new(source.as_ref());
                let Some(file) = crate::mesh_cache::geometry_counts(path) else {
                    continue;
                };
                if let Some(bounds) = &file.bounds {
                    crate::load_cost::note_extent(asset, bounds);
                }
                if let Some(counts) = counts_of(path, &file) {
                    read.push((asset, counts));
                }
            }
            let _ = tx.send(read);
        },
    );
    rx
}

/// What loading the mesh file at `path` will put in the pools, from its header
/// (`file`) and that of its stored fallback cut. `None` when the fallback was
/// never cut, so its size is not known.
pub(crate) fn counts_of(path: &Path, file: &GeometryCounts) -> Option<Counts> {
    let whole = [file.vertices as u64, file.indices as u64];
    if !file.has_clusters {
        return Some(whole);
    }
    let cut = crate::virtual_geometry_host::fallback_size(
        path,
        file.content_id,
        file.settings.vg_fallback_error,
    );
    match cut {
        FallbackSize::None => Some(whole),
        FallbackSize::Unknown => None,
        // The full geometry is uploaded where an instance draws it instead:
        // a mesh whose instances take no virtual geometry when placed.
        FallbackSize::Known(cut) if file.settings.virtual_geometry => Some(cut),
        FallbackSize::Known(cut) => Some(add(cut, &whole)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mesh(asset: u128, geometry: u128) -> StaticMeshComponent {
        StaticMeshComponent {
            mesh: AssetId(asset),
            geometry_key: MeshGeometryKey(geometry),
            ..Default::default()
        }
    }

    #[test]
    fn a_mesh_is_waited_for_once_until_it_is_bound() {
        let mut expected = ExpectedGeometry::default();
        assert!(!expected.track(&mesh(0, 0)), "names no mesh");
        assert!(!expected.track(&mesh(5, 0)));
        assert!(!expected.track(&mesh(5, 0)), "another instance of it");
        assert!(!expected.track(&mesh(6, 60)), "bound before it was seen");
        assert_eq!(expected.ask, [AssetId(5)]);
        assert_eq!(expected.waiting.len(), 1);
        assert!(expected.track(&mesh(5, 50)));
        assert!(expected.waiting.is_empty());
    }

    /// The header says what loading the file uploads.
    #[test]
    fn a_files_header_says_what_it_uploads() {
        let mut upload = helio_mesh_api::MeshUpload {
            vertices: vec![PackedVertex::default(); 300],
            indices: (0..300).collect(),
        };
        upload.vertices[1].position = [1.0; 3];
        let path =
            std::env::temp_dir().join(format!("expected-geometry-{}.mesh", std::process::id()));
        std::fs::write(&path, crate::mesh_cache::encode(&upload, 7)).unwrap();
        let file = crate::mesh_cache::geometry_counts(&path).unwrap();
        assert_eq!(counts_of(&path, &file), Some([300, 300]));
        let _ = std::fs::remove_file(&path);
        assert!(crate::mesh_cache::geometry_counts(&path).is_none());
    }
}
