//! Which meshes the shared vertex and index pools hold, for the Memory Explorer.
//!
//! SceneDB keeps one record a geometry content in each pool: its size and how
//! many rows and leases use it. The content is a key, so the asset it was
//! loaded from is noted as a component binds it. Nothing runs until a tool asks
//! for the table.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

/// The asset each geometry key was last loaded from.
static NAMES: Mutex<Option<HashMap<u128, String>>> = Mutex::new(None);

/// Notes that the geometry `key` is the asset at `path`.
pub(crate) fn name(key: u128, path: &str) {
    if key == 0 || path.is_empty() {
        return;
    }
    let mut names = NAMES.lock().unwrap_or_else(PoisonError::into_inner);
    let names = names.get_or_insert_with(HashMap::new);
    if names.get(&key).map(String::as_str) != Some(path) {
        names.insert(key, path.to_owned());
    }
}

#[cfg(feature = "gpu")]
pub use table::{memory_rows, track, MEMORY_COLUMNS};

#[cfg(feature = "gpu")]
mod table {
    use std::collections::{BTreeSet, HashMap};
    use std::sync::{Arc, Mutex, PoisonError, Weak};
    use std::time::Duration;

    use helio_mesh_api::PackedVertex;
    use pulsar_scene_model::attachments::ComponentOwner;
    use pulsar_scene_model::components::Name;
    use pulsar_scene_model::SceneWorldExt as _;
    use pulsar_scenedb::gpu::{GpuMirrorHandle, SceneGpuStore};

    use super::NAMES;

    /// The most object names one row spells out.
    const SHOWN: usize = 4;

    /// The stores whose pools are listed.
    static STORES: Mutex<Vec<Weak<SceneGpuStore>>> = Mutex::new(Vec::new());

    /// Lists what `mirror`'s pools hold, for as long as its store lives.
    pub fn track(mirror: &GpuMirrorHandle) {
        let mut stores = STORES.lock().unwrap_or_else(PoisonError::into_inner);
        stores.retain(|store| store.strong_count() > 0);
        let store = Arc::downgrade(&mirror.store);
        if !stores.iter().any(|known| known.ptr_eq(&store)) {
            stores.push(store);
        }
    }

    /// The columns of [`memory_rows`].
    pub const MEMORY_COLUMNS: &[&str] = &["Vertices", "Indices"];

    #[derive(Default)]
    struct Held {
        vertex_bytes: u64,
        index_bytes: u64,
        users: u64,
    }

    /// The names of the objects that show each mesh asset. A scene busy being
    /// written for longer than a moment is left out this time.
    fn objects() -> HashMap<String, BTreeSet<String>> {
        let mut objects: HashMap<String, BTreeSet<String>> = HashMap::new();
        for scene in engine_backend::scene::live_scenes() {
            let Some(scene) = scene.try_read_for(Duration::from_millis(20)) else {
                continue;
            };
            let world = &scene.world;
            let meshes = world.query::<(&crate::StaticMeshComponent, &ComponentOwner)>();
            for (_, (mesh, owner)) in meshes {
                let asset = mesh.mesh_asset.as_str();
                if asset.is_empty() {
                    continue;
                }
                let name = world.get::<Name>(owner.entity()).map(|name| name.0.clone());
                let name = name.or_else(|| world.stable_id_of(owner.entity()).map(str::to_owned));
                if let Some(name) = name {
                    objects.entry(asset.to_owned()).or_default().insert(name);
                }
            }
        }
        objects
    }

    /// ": a, b and 2 more", or nothing for no objects.
    fn spelled(objects: Option<&BTreeSet<String>>) -> String {
        let Some(objects) = objects else {
            return String::new();
        };
        let shown: Vec<_> = objects.iter().take(SHOWN).map(String::as_str).collect();
        let mut text = format!(": {}", shown.join(", "));
        if objects.len() > SHOWN {
            text += &format!(" and {} more", objects.len() - SHOWN);
        }
        text
    }

    /// Every geometry content in the live stores' mesh pools, the largest first:
    /// its asset, how many rows and leases use it, the objects that show it,
    /// and its bytes in each pool.
    /// Meshes whose vertices move have ranges of their own and are not here.
    pub fn memory_rows() -> Vec<engine_backend::services::memory_owners::MemoryRow> {
        let stores: Vec<_> = STORES
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter_map(Weak::upgrade)
            .collect();
        let mut held: HashMap<u128, Held> = HashMap::new();
        for store in stores {
            let vertices =
                store.interned_var_len_pool::<PackedVertex>(helio_mesh_api::MESH_VERTICES.key());
            let indices = store.interned_var_len_pool::<u32>(helio_mesh_api::MESH_INDICES.key());
            // Stores of one device share a content's range, so its bytes count
            // once; each store counts its own users.
            for (id, users, bytes) in vertices.map_or_else(Vec::new, |pool| pool.audit()) {
                let entry = held.entry(id.0).or_default();
                entry.vertex_bytes = entry.vertex_bytes.max(bytes);
                entry.users += users;
            }
            for (id, _, bytes) in indices.map_or_else(Vec::new, |pool| pool.audit()) {
                let entry = held.entry(id.0).or_default();
                entry.index_bytes = entry.index_bytes.max(bytes);
            }
        }
        let mut held: Vec<_> = held.into_iter().collect();
        held.sort_by_key(|(key, held)| {
            (
                std::cmp::Reverse(held.vertex_bytes + held.index_bytes),
                *key,
            )
        });
        let objects = objects();
        let names = NAMES.lock().unwrap_or_else(PoisonError::into_inner);
        held.into_iter()
            .map(|(key, held)| {
                let asset = names.as_ref().and_then(|names| names.get(&key));
                let name = asset.cloned().unwrap_or_else(|| format!("{key:032x}"));
                let users = if held.users == 1 { "use" } else { "uses" };
                engine_backend::services::memory_owners::MemoryRow {
                    label: format!(
                        "{name} ({} {users}){}",
                        held.users,
                        spelled(asset.and_then(|asset| objects.get(asset)))
                    ),
                    bytes: vec![held.vertex_bytes, held.index_bytes],
                }
            })
            .collect()
    }
}
