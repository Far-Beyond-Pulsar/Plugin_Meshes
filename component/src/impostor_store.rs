//! Where a mesh's impostor atlas is kept.
//!
//! A mesh with a `.mesh` file keeps its atlas in a file beside it:
//! `tree.mesh.impostor` for the asset's own materials, and one more
//! (`tree.mesh.<variant>.impostor`) for each set of materials an instance
//! assigns over them. These files are part of the project and ship with the
//! mesh ([`atlas_files`]). A mesh with no `.mesh` file (a generated one, a
//! source format) or whose folder cannot be written uses the project cache.
//!
//! The editor takes a stored atlas only while its mesh and the contents of
//! its materials, textures included, are what it was baked from
//! ([`Identity`]). A shipped game reads the file beside the mesh and never
//! bakes. Its materials are the cooked ones, so it checks the geometry and
//! the baker ([`Identity::shape`]) and trusts the editor's bake for the rest.

use std::path::{Path, PathBuf};
use std::time::Duration;

use helio_impostor_format::{decode, encode, Identity, Impostor, FORMAT_VERSION};

use crate::components::{StaticMeshComponent, StaticMeshMaterialSlot};

/// What every atlas file beside a mesh ends in.
const SUFFIX: &str = ".impostor";

/// What the project's atlas cache may hold.
pub const CACHE: engine_fs::disk_budget::Budget = engine_fs::disk_budget::Budget {
    max_bytes: 16 << 30,
    max_entries: 1024,
    keep_newest: 16,
    min_idle: Duration::from_secs(60 * 60),
};

/// The atlas files beside the `.mesh` at `mesh`, sorted: what ships with it.
pub fn atlas_files(mesh: &Path) -> Vec<PathBuf> {
    let (Some(folder), Some(name)) = (mesh.parent(), mesh.file_name()) else {
        return Vec::new();
    };
    let prefix = format!("{}.", name.to_string_lossy());
    let Ok(entries) = engine_fs::virtual_fs::list_dir(folder) else {
        return Vec::new();
    };
    let mut found: Vec<PathBuf> = entries
        .into_iter()
        .filter(|entry| {
            !entry.is_dir
                && entry.name.starts_with(&prefix)
                // The prefix ends in the dot the bare suffix starts with.
                && entry.name[prefix.len() - 1..].ends_with(SUFFIX)
        })
        .map(|entry| folder.join(entry.name))
        .collect();
    found.sort();
    found
}

/// The name of the atlas file of the mesh file called `mesh` for `variant`
/// (0: the asset's own materials).
fn atlas_name(mesh: &str, variant: u64) -> String {
    match variant {
        0 => format!("{mesh}{SUFFIX}"),
        _ => format!("{mesh}.{variant:016x}{SUFFIX}"),
    }
}

/// An authored asset path as it reads in a project and in its shipped
/// content alike.
fn portable(path: &str) -> String {
    let source = helio_component::asset_component::asset_source(path).unwrap_or_default();
    source
        .strip_prefix("assets/")
        .map_or(source.clone(), str::to_owned)
}

/// Which set of materials `slots` is: 0 when every slot draws the mesh
/// asset's own, else an identity of the ones assigned over them.
fn variant(slots: &[StaticMeshMaterialSlot]) -> u64 {
    let assigned: Vec<_> = slots
        .iter()
        .enumerate()
        .filter_map(|(index, slot)| {
            let own = portable(&slot.material_asset);
            let differs = !own.is_empty() && own != portable(&slot.mesh_default_material);
            (differs || slot.surface_override.is_some())
                .then(|| (index, own, slot.surface_override))
        })
        .collect();
    if assigned.is_empty() {
        return 0;
    }
    serde_json::to_vec(&assigned)
        .map_or(0, |bytes| twox_hash::XxHash3_64::oneshot(&bytes))
        .max(1)
}

/// Which file of the project `mesh`'s atlas belongs to: part of what tells
/// two atlases apart, so that each mesh gets its own file.
pub(crate) fn place(mesh: &StaticMeshComponent) -> (String, u64) {
    (
        portable(mesh.mesh_asset.as_str()),
        variant(&mesh.material_slots.slots),
    )
}

/// Where one atlas is read from and saved to.
#[derive(Default)]
pub(crate) struct Store {
    beside: Option<PathBuf>,
    cache: Option<PathBuf>,
    /// A shipped game: only what came with it.
    pub shipped: bool,
}

// A game only reads what came with it.
#[cfg_attr(not(feature = "prepare"), allow(dead_code))]
impl Store {
    /// The store of the atlas `mesh` wants under `identity`.
    pub fn of(mesh: &StaticMeshComponent, identity: Identity) -> Self {
        let shipped = pulsar_content::current().is_some_and(|content| content.is_packaged());
        let Some(root) = engine_state::get_project_path() else {
            return Self {
                shipped,
                ..Self::default()
            };
        };
        let asset = &mesh.mesh_asset;
        let file = (asset.generated_content_id().is_none() && !asset.as_str().trim().is_empty())
            .then(|| PathBuf::from(crate::components::mesh_source(&root, asset.as_str())))
            .filter(|file| file.extension().and_then(|e| e.to_str()) == Some("mesh"));
        let beside = file.and_then(|file| {
            let name = file.file_name()?.to_string_lossy().into_owned();
            Some(file.with_file_name(atlas_name(&name, variant(&mesh.material_slots.slots))))
        });
        let cache = (!shipped).then(|| {
            Path::new(&root)
                .join(".pulsar")
                .join("cache")
                .join("impostor")
                .join(format!("{:032x}.v{FORMAT_VERSION}.pimp", identity.content))
        });
        Self {
            beside,
            cache,
            shipped,
        }
    }

    /// Where an unfinished bake of this atlas is kept: a folder of the cache.
    pub fn progress(&self) -> Option<PathBuf> {
        self.cache.as_ref().map(|path| path.with_extension("partial"))
    }

    /// Holds the cache to [`CACHE`].
    pub fn trim(&self) {
        if let Some(folder) = self.cache.as_ref().and_then(|path| path.parent()) {
            engine_fs::disk_budget::enforce(folder, &CACHE);
        }
    }

    /// The stored atlas, if one is current. One found only in the cache is
    /// put beside the mesh, where it ships from.
    pub fn load(&self, identity: Identity) -> Option<Impostor> {
        let accepts = |stored: Identity| {
            if self.shipped {
                stored.shape == identity.shape
            } else {
                stored.content == identity.content && stored.materials == identity.materials
            }
        };
        let read = |path: &PathBuf| {
            let bytes = engine_fs::virtual_fs::read_file(path).ok()?;
            match decode(&bytes) {
                Ok((impostor, stored)) => accepts(stored).then_some(impostor),
                Err(error) => {
                    tracing::warn!("impostor: {} is not read ({error})", path.display());
                    None
                }
            }
        };
        if let Some(impostor) = self.beside.as_ref().and_then(read) {
            return Some(impostor);
        }
        let impostor = self.cache.as_ref().and_then(read)?;
        if let Some(path) = &self.beside {
            if let Err(error) = write(path, &encode(&impostor, identity)) {
                tracing::warn!("impostor: {} is not written ({error})", path.display());
            }
        }
        Some(impostor)
    }

    /// Keeps a finished bake. A failure costs a rebake, not this run's atlas.
    pub fn save(&self, impostor: &Impostor, identity: Identity) {
        let bytes = encode(impostor, identity);
        if let Some(path) = &self.beside {
            match write(path, &bytes) {
                Ok(()) => {
                    tracing::info!("impostor: saved to {}", path.display());
                    return;
                }
                Err(error) => tracing::warn!(
                    "impostor: {} is not written ({error}); it will not ship with the mesh",
                    path.display()
                ),
            }
        }
        let Some(path) = &self.cache else {
            tracing::warn!("impostor: no project is open; baked again next run");
            return;
        };
        if let Err(error) = write(path, &bytes) {
            tracing::warn!("impostor: not saved ({error}); baked again next run");
        }
    }
}

/// Replaces the file at `path` whole, so a reader never sees part of one.
fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    engine_fs::virtual_fs::write_file_atomically(path, bytes).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_variant_names_only_what_an_instance_assigns() {
        let own = StaticMeshMaterialSlot {
            mesh_default_material: "assets/bark.mat".into(),
            ..Default::default()
        };
        let same = StaticMeshMaterialSlot {
            material_asset: "bark.mat".into(),
            ..own.clone()
        };
        let other = StaticMeshMaterialSlot {
            material_asset: "assets/birch.mat".into(),
            ..own.clone()
        };
        assert_eq!(variant(std::slice::from_ref(&own)), 0);
        assert_eq!(variant(&[same]), 0);
        let assigned = variant(std::slice::from_ref(&other));
        assert_ne!(assigned, 0);
        // The same in a project and in its shipped content.
        let cooked = StaticMeshMaterialSlot {
            material_asset: "birch.mat".into(),
            ..own.clone()
        };
        assert_eq!(variant(&[cooked]), assigned);
        assert_ne!(variant(&[own, other]), assigned, "the slot counts");
    }

    fn flat_impostor() -> Impostor {
        let desc = helio_impostor_format::ImpostorDesc {
            mapping: helio_impostor_format::ViewMapping::Hemisphere,
            grid: 4,
            frame: [8, 8],
            square: 8,
            mips: 1,
            center: glam::Vec3::ZERO,
            radius: 1.0,
            bounds_min: glam::Vec3::NEG_ONE,
            bounds_max: glam::Vec3::ONE,
        };
        let levels = vec![std::array::from_fn(|_| {
            vec![[0; 4]; desc.level_texels(0)]
        })];
        Impostor { desc, levels }
    }

    #[test]
    fn a_shipped_game_takes_the_atlas_of_the_same_geometry() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("tree.mesh.impostor");
        let baked = Identity {
            content: 1,
            shape: 2,
            materials: 5,
        };
        let store = |shipped| Store {
            beside: Some(path.clone()),
            cache: None,
            shipped,
        };
        store(false).save(&flat_impostor(), baked);
        assert!(store(false).load(baked).is_some());
        // The cooked materials read differently, the geometry does not.
        let cooked = Identity {
            content: 3,
            ..baked
        };
        let repainted = Identity {
            materials: 6,
            ..baked
        };
        assert!(store(false).load(repainted).is_none(), "the editor rebakes");
        assert!(store(false).load(cooked).is_none(), "the editor rebakes");
        assert!(store(true).load(cooked).is_some());
        let reimported = Identity {
            content: 3,
            shape: 4,
            ..baked
        };
        assert!(store(true).load(reimported).is_none());
    }

    #[test]
    fn the_files_beside_a_mesh_are_its_own() {
        let folder = tempfile::tempdir().unwrap();
        let mesh = folder.path().join("tree.mesh");
        for name in [
            "tree.mesh",
            "tree.mesh.impostor",
            "tree.mesh.00000000000000ab.impostor",
            "tree.mesh.tmp",
            "oak.mesh.impostor",
        ] {
            engine_fs::virtual_fs::write_file(&folder.path().join(name), b"x").unwrap();
        }
        let names: Vec<_> = atlas_files(&mesh)
            .into_iter()
            .map(|path| path.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            names,
            [atlas_name("tree.mesh", 0xab), atlas_name("tree.mesh", 0)]
        );
    }
}
