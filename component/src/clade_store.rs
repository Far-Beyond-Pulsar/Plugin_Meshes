//! Where a plant's cooked Clade (`.clade`, `helio_clade_format::cooked`) is kept
//! (`.agents/CLADE_PLAN.md`, section 3.8).
//!
//! A cooked plant lives beside its instanced source: `beech_B.plantsrc` -> `beech_B.clade`, part of
//! the project and shipped with it. It is rewritten in place when the source, the cook revision or
//! the cook options change, so it never accumulates, and each file is bounded by
//! `helio_clade_format::cooked::MAX_ASSET_BYTES` (256 MiB). A source whose folder cannot be
//! written keeps its cooked file in `.pulsar/cache/clade/` instead, held to [`CACHE`] after
//! every save.
//!
//! A stored file is current when its header names this cook's revision and options and the
//! source's content hash ([`is_current`]); reading the header does not decode the file.

use std::path::{Path, PathBuf};
use std::time::Duration;

use helio_clade_format::cooked::{Clade, EXTENSION};

/// The cook report's file extension (`helio_clade_build::report::REPORT_EXTENSION`; the store is built without the cook, so it is named here and a test of the cook crate compares them).
pub const REPORT_EXTENSION: &str = "cladereport";

/// What the project's Clade cache may hold (only sources whose folder cannot be written).
pub const CACHE: engine_fs::disk_budget::Budget = engine_fs::disk_budget::Budget {
    max_bytes: 8 << 30,
    max_entries: 1024,
    keep_newest: 16,
    min_idle: Duration::from_secs(60 * 60),
};

/// The cook revision and options a current file must carry (the cook's, when this build can cook).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wanted {
    pub cook_revision: u32,
    pub options_hash: u64,
    /// `helio_clade_format::fnv1a64` of the source file's bytes.
    pub source_hash: u64,
}

/// Where one source's cooked plant is read from and saved to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Store {
    /// Beside the source.
    pub beside: PathBuf,
    /// In the project's cache, named by the source's path within the project.
    pub cache: Option<PathBuf>,
}

impl Store {
    /// The store of the source file at `source`; `project` (its root) gives the cache.
    pub fn of(source: &Path, project: Option<&Path>) -> Self {
        let beside = source.with_extension(EXTENSION);
        let cache = project.map(|root| {
            let relative = source.strip_prefix(root).unwrap_or(source).to_string_lossy().replace('\\', "/");
            root.join(".pulsar").join("cache").join("clade").join(format!("{:016x}.{EXTENSION}", helio_clade_format::fnv1a64(relative.as_bytes())))
        });
        Self { beside, cache }
    }

    /// Where the plant's composed form (`crate::clade_vg`, `.cladevg`) is kept: beside the cooked plant,
    /// else in the cache, under the same rules.
    pub fn composed(&self) -> Self {
        let ext = crate::clade_vg::EXTENSION;
        Self { beside: self.beside.with_extension(ext), cache: self.cache.as_ref().map(|c| c.with_extension(ext)) }
    }

    /// Where the cook's report (`helio_clade_build::report`, `.cladereport`) is kept: beside the cooked plant,
    /// else in the cache, under the same rules.
    pub fn report(&self) -> Self {
        let ext = REPORT_EXTENSION;
        Self { beside: self.beside.with_extension(ext), cache: self.cache.as_ref().map(|c| c.with_extension(ext)) }
    }

    /// The first stored bytes that `accept` takes (beside the source, then the cache).
    pub fn read_where(&self, accept: impl Fn(&[u8]) -> bool) -> Option<Vec<u8>> {
        self.places().find_map(|path| engine_fs::virtual_fs::read_file(path).ok().filter(|bytes| accept(bytes)))
    }

    fn places(&self) -> impl Iterator<Item = &PathBuf> {
        std::iter::once(&self.beside).chain(self.cache.iter())
    }

    /// Whether a current cooked file is stored (beside the source or in the cache).
    pub fn is_current(&self, wanted: Wanted) -> bool {
        self.places().any(|path| engine_fs::virtual_fs::read_file_prefix(path, 56).ok().is_some_and(|bytes| is_current(&bytes, wanted)))
    }

    /// The stored plant, when one is current and reads whole.
    pub fn load(&self, wanted: Wanted) -> Option<Clade> {
        self.places().find_map(|path| {
            let bytes = engine_fs::virtual_fs::read_file(path).ok()?;
            if !is_current(&bytes, wanted) {
                return None;
            }
            match Clade::decode(&bytes) {
                Ok(plant) => Some(plant),
                Err(error) => {
                    tracing::warn!("clade: {} is not read ({error})", path.display());
                    None
                }
            }
        })
    }

    /// Keeps a cooked plant's bytes beside the source, or in the cache (then held to [`CACHE`])
    /// when that folder cannot be written. Each write replaces the file whole (`*.tmp`, then a
    /// rename).
    pub fn save(&self, bytes: &[u8]) -> Result<PathBuf, String> {
        match engine_fs::virtual_fs::write_file_atomically(&self.beside, bytes) {
            Ok(()) => return Ok(self.beside.clone()),
            Err(error) => tracing::warn!("clade: {} is not written ({error}); keeping it in the project cache", self.beside.display()),
        }
        let path = self.cache.as_ref().ok_or("no project is open and the source's folder cannot be written")?;
        if let Some(folder) = path.parent() {
            engine_fs::virtual_fs::create_dir_all(folder).map_err(|e| e.to_string())?;
        }
        engine_fs::virtual_fs::write_file_atomically(path, bytes).map_err(|e| e.to_string())?;
        if let Some(folder) = path.parent() {
            engine_fs::disk_budget::enforce(folder, &CACHE);
        }
        Ok(path.clone())
    }
}

/// Whether `bytes` (a stored file) are the cooked plant `wanted` describes, by the header only.
pub fn is_current(bytes: &[u8], wanted: Wanted) -> bool {
    Clade::peek(bytes) == Some((wanted.cook_revision, wanted.source_hash, wanted.options_hash))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plant(hash: u64) -> Clade {
        Clade { cook_revision: 7, source_hash: hash, options_hash: 1, ..Clade::default() }
    }

    #[test]
    fn a_cooked_plant_is_stored_beside_its_source_and_read_while_current() {
        let dir = std::env::temp_dir().join(format!("clade_store_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("trees")).unwrap();
        let source = dir.join("trees").join("beech.plantsrc");
        let store = Store::of(&source, Some(&dir));
        assert_eq!(store.beside, dir.join("trees").join("beech.clade"));
        assert!(store.cache.as_ref().unwrap().starts_with(dir.join(".pulsar").join("cache").join("clade")));
        let wanted = Wanted { cook_revision: 7, options_hash: 1, source_hash: 99 };
        assert!(!store.is_current(wanted));
        let saved = store.save(&plant(99).encode().unwrap()).unwrap();
        assert_eq!(saved, store.beside);
        assert!(store.is_current(wanted));
        // The report and the composed plant sit beside the cooked plant, under the same rules.
        assert_eq!(store.report().beside, dir.join("trees").join("beech.cladereport"));
        assert_eq!(store.report().cache.as_ref().map(|c| c.extension().map(|e| e.to_owned())), Some(Some("cladereport".into())));
        assert_eq!(store.report().save(b"report").unwrap(), store.report().beside);
        assert!(store.is_current(wanted), "a report beside the plant leaves the plant current");
        assert!(store.report().beside.is_file());
        std::fs::remove_file(store.report().beside).unwrap();
        assert_eq!(store.load(wanted), Some(plant(99)));
        // A changed source, cook or options makes it stale.
        assert!(!store.is_current(Wanted { source_hash: 98, ..wanted }));
        assert!(!store.is_current(Wanted { cook_revision: 8, ..wanted }));
        assert!(!store.is_current(Wanted { options_hash: 2, ..wanted }));
        // Rewritten in place: one file.
        store.save(&plant(98).encode().unwrap()).unwrap();
        let files: Vec<_> = std::fs::read_dir(dir.join("trees")).unwrap().filter_map(|e| e.ok()).map(|e| e.file_name()).collect();
        assert_eq!(files, vec![std::ffi::OsString::from("beech.clade")]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
