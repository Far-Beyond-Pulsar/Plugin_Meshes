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

use helio_impostor_format::{decode_header, MAGIC_BLOCKS, MAGIC_RAW};
use helio_pass_impostor::AtlasTexels;

use crate::components::{StaticMeshComponent, StaticMeshMaterialSlot};
use crate::impostor_blocks::{decode_blocks, encode_blocks, has_skip_grids, is_blocks, SKIP_TAIL};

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
            if is_blocks(&bytes) {
                // The compressed form is read by `load_blocks`.
                return None;
            }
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

    /// The stored atlas as a renderer uploads it, if one is current and is in the compressed form
    /// ([`crate::impostor_blocks`]): one read, nothing to decode or encode.
    ///
    /// Where assets are prepared (the editor and packaging, feature `prepare`), a current file stored before the march's skip grids existed gets them
    /// here, once, and is written back with them (as an old RGBA8 file is converted once when it is
    /// read): the grids are made from the stored depth blocks alone. A shipped game takes what came
    /// with it and marches without grids when none did.
    pub fn load_blocks(&self, identity: Identity) -> Option<AtlasTexels> {
        let path = self.beside.as_ref()?;
        let bytes = engine_fs::virtual_fs::read_file(path).ok()?;
        if !is_blocks(&bytes) {
            return None;
        }
        match decode_blocks(&bytes) {
            Ok((texels, stored)) => {
                let current = if self.shipped {
                    stored.shape == identity.shape
                } else {
                    stored.content == identity.content && stored.materials == identity.materials
                };
                current.then(|| {
                    // Only where assets are prepared: a game built without the preparer writes nothing.
                    if self.shipped || !cfg!(feature = "prepare") || texels.coarse.is_some() {
                        texels
                    } else {
                        self.with_skip_grids(path, texels, stored)
                    }
                })
            }
            Err(error) => {
                tracing::warn!("impostor: {} is not read ({error})", path.display());
                None
            }
        }
    }

    /// `texels`, read from the file at `path` that holds no skip grids, with them, and the file
    /// written again with them under the identity it had. A failure to write costs the making again.
    fn with_skip_grids(&self, path: &Path, texels: AtlasTexels, stored: Identity) -> AtlasTexels {
        let started = std::time::Instant::now();
        let texels = texels.with_coarse();
        let Some(coarse) = &texels.coarse else {
            return texels;
        };
        tracing::info!(
            "impostor: skip grids of {} made in {:.0} ms ({} KiB beside {} KiB of texels)",
            path.display(),
            started.elapsed().as_secs_f64() * 1000.0,
            coarse.bytes() / 1024,
            texels.bytes() / 1024
        );
        if let Err(error) = write(path, &encode_blocks(&texels, stored)) {
            tracing::warn!("impostor: {} is not written ({error})", path.display());
        }
        texels
    }

    /// Whether the atlas beside the mesh is in the compressed form and holds no skip grids of this
    /// version (`impostor_blocks`): reads the header and the last bytes only.
    pub fn lacks_skip_grids(&self) -> bool {
        use std::io::{Read, Seek, SeekFrom};
        let Some(path) = &self.beside else {
            return false;
        };
        let Ok(mut file) = engine_fs::virtual_fs::open_read(path) else {
            return false;
        };
        let mut head = vec![0u8; helio_impostor_format::HEAD_BYTES];
        if file.read_exact(&mut head).is_err() || !is_blocks(&head) {
            return false;
        }
        let mut tail = [0u8; SKIP_TAIL];
        let read = file
            .seek(SeekFrom::End(-(SKIP_TAIL as i64)))
            .and_then(|_| file.read_exact(&mut tail));
        read.is_ok() && !has_skip_grids(&tail)
    }

    /// Gives the compressed atlas beside the mesh its skip grids if it holds none: the preparer's
    /// second job (`impostor_prepare::jobs`), which reads the stored file and no mesh, material or
    /// device. Whether the file was written.
    pub fn add_skip_grids(&self) -> Result<bool, String> {
        let path = self.beside.as_ref().ok_or("the atlas has no file beside its mesh")?;
        let bytes = engine_fs::virtual_fs::read_file(path).map_err(|error| error.to_string())?;
        let (texels, stored) = decode_blocks(&bytes)?;
        drop(bytes);
        if texels.coarse.is_some() {
            return Ok(false);
        }
        let texels = texels.with_coarse();
        if texels.coarse.is_none() {
            return Err("the atlas's depth map is in a form skip grids are not made from".into());
        }
        write(path, &encode_blocks(&texels, stored))?;
        Ok(true)
    }

    /// Whether an atlas of `identity` is stored, in either form: reads the header only.
    pub fn is_current(&self, identity: Identity) -> bool {
        use std::io::Read;
        let header = |path: &PathBuf| -> Option<Identity> {
            let mut file = engine_fs::virtual_fs::open_read(path).ok()?;
            let mut head = vec![0u8; helio_impostor_format::HEAD_BYTES];
            file.read_exact(&mut head).ok()?;
            let magic = if is_blocks(&head) { MAGIC_BLOCKS } else { MAGIC_RAW };
            decode_header(&head, magic).ok().map(|(_, stored)| stored)
        };
        let accepts = |stored: Identity| {
            if self.shipped {
                stored.shape == identity.shape
            } else {
                stored.content == identity.content && stored.materials == identity.materials
            }
        };
        self.beside.iter().chain(self.cache.iter()).filter_map(header).any(accepts)
    }

    /// Why no stored atlas is current for `identity`: for each stored file, which parts of its
    /// identity differ (content, shape, materials), or that there is none. For the log of an atlas
    /// that has to be prepared.
    pub fn mismatch(&self, identity: Identity) -> String {
        use std::io::Read;
        let mut found = Vec::new();
        for path in self.beside.iter().chain(self.cache.iter()) {
            let Ok(mut file) = engine_fs::virtual_fs::open_read(path) else {
                continue;
            };
            let mut head = vec![0u8; helio_impostor_format::HEAD_BYTES];
            if file.read_exact(&mut head).is_err() {
                found.push(format!("{}: shorter than a header", path.display()));
                continue;
            }
            let magic = if is_blocks(&head) { MAGIC_BLOCKS } else { MAGIC_RAW };
            match decode_header(&head, magic) {
                Ok((_, stored)) => {
                    let parts: Vec<String> = [
                        ("content", stored.content, identity.content),
                        ("shape", stored.shape, identity.shape),
                        ("materials", stored.materials, identity.materials),
                    ]
                    .into_iter()
                    .filter(|(_, s, w)| s != w)
                    .map(|(part, s, w)| format!("{part} stored {s:032x} wanted {w:032x}"))
                    .collect();
                    let parts = if parts.is_empty() { "nothing differs".to_string() } else { parts.join(", ") };
                    found.push(format!("{}: {parts}", path.display()));
                }
                Err(error) => found.push(format!("{}: not read ({error:?})", path.display())),
            }
        }
        if found.is_empty() {
            "no stored file".into()
        } else {
            found.join("; ")
        }
    }

    /// Keeps `texels` (a finished bake, or an old RGBA8 file read once) in the compressed form,
    /// beside the mesh. A failure costs the conversion again, not this run's atlas.
    pub fn save_blocks(&self, texels: &AtlasTexels, identity: Identity) {
        let Some(path) = &self.beside else {
            return;
        };
        match write(path, &encode_blocks(texels, identity)) {
            Ok(()) => tracing::info!("impostor: saved to {} (compressed)", path.display()),
            Err(error) => tracing::warn!("impostor: {} is not written ({error})", path.display()),
        }
    }

    /// Keeps a finished bake, compressed when `compress` and the atlas can be (what a renderer
    /// uploads, so loading it is a read), else as RGBA8. A failure costs a rebake, not this run's
    /// atlas.
    pub fn save_atlas(&self, impostor: &Impostor, identity: Identity, compress: bool) {
        if compress && self.beside.is_some() {
            let texels = crate::impostor_host::gpu_texels(impostor, true);
            if texels.maps.iter().any(|map| map.format != helio_pass_impostor::TexelFormat::Rgba8) {
                self.save_blocks(&texels, identity);
                return;
            }
        }
        self.save(impostor, identity);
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

/// Holds the skip grids of the stored atlas file at `path` (either form; made from its texels when
/// the file has none) to the reference march over `rays` random rays
/// (`helio_impostor_bake::reference::check_skip`): what was found, and whether the file held the
/// grids. `Err` names a ray the grids answer differently. For tests and tools that measure a
/// project's atlases.
pub fn check_skip_grids(
    path: &Path,
    rays: u32,
) -> Result<(helio_impostor_bake::reference::SkipCheck, bool), String> {
    let bytes = engine_fs::virtual_fs::read_file(path).map_err(|error| error.to_string())?;
    let texels = if is_blocks(&bytes) {
        decode_blocks(&bytes)?.0
    } else {
        AtlasTexels::raw(&decode(&bytes).map_err(|error| error.to_string())?.0)
    };
    drop(bytes);
    let atlas = crate::impostor_host::reference_atlas(texels);
    let coarse = atlas.coarse.ok_or("the atlas's depth map is in a form skip grids are not made from")?;
    let found = helio_impostor_bake::reference::check_skip(&atlas.impostor, &atlas.bounds, &coarse, rays, 1)?;
    Ok((found, atlas.stored_grids))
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
    fn a_compressed_atlas_is_read_back_whole_and_an_old_raw_one_is_still_read_and_found_current() {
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
        let impostor = flat_impostor();
        // An old RGBA8 file: the raw reader takes it, the compressed one does not, and the
        // header check finds it current.
        store(false).save(&impostor, baked);
        assert!(store(false).load(baked).is_some());
        assert!(store(false).load_blocks(baked).is_none());
        assert!(store(false).is_current(baked));
        let raw_len = std::fs::metadata(&path).unwrap().len();

        // Converted once: the file is smaller, loads as blocks and is not an RGBA8 atlas any more.
        let texels = crate::impostor_host::gpu_texels(&impostor, true);
        store(false).save_blocks(&texels, baked);
        assert!(std::fs::metadata(&path).unwrap().len() < raw_len);
        assert_eq!(store(false).load_blocks(baked), Some(texels.clone()));
        // A file stored before the skip grids existed: a game reads it as it is; the preparer's
        // job, or the editor's first load, gives it the grids of its own blocks, once.
        let old = AtlasTexels { coarse: None, ..texels.clone() };
        assert!(texels.coarse.is_some() && !store(false).lacks_skip_grids());
        store(false).save_blocks(&old, baked);
        assert!(store(false).lacks_skip_grids());
        assert_eq!(store(true).load_blocks(baked), Some(old.clone()), "a game changes nothing");
        assert!(store(false).lacks_skip_grids());
        assert_eq!(store(false).add_skip_grids(), Ok(true));
        assert!(!store(false).lacks_skip_grids());
        assert_eq!(store(false).add_skip_grids(), Ok(false), "once");
        assert_eq!(store(true).load_blocks(baked), Some(texels.clone()));
        if cfg!(feature = "prepare") {
            store(false).save_blocks(&old, baked);
            assert_eq!(store(false).load_blocks(baked), Some(texels.clone()), "the editor's load makes them");
            assert!(!store(false).lacks_skip_grids(), "and stores them");
        }
        assert!(store(false).load(baked).is_none(), "the raw reader leaves it alone");
        assert!(store(false).is_current(baked));
        // The same checks as the raw form: other materials rebake, a game takes the shape.
        let repainted = Identity {
            materials: 6,
            ..baked
        };
        assert!(store(false).load_blocks(repainted).is_none());
        assert!(!store(false).is_current(repainted));
        let cooked = Identity {
            content: 3,
            ..baked
        };
        assert!(store(true).load_blocks(cooked).is_some());
        assert!(store(true).is_current(cooked));
        assert!(!store(true).is_current(Identity { shape: 9, ..cooked }));
        // A bake saves compressed when it can, raw when it is asked not to.
        store(false).save_atlas(&impostor, baked, true);
        assert!(store(false).load_blocks(baked).is_some());
        store(false).save_atlas(&impostor, baked, false);
        assert!(store(false).load(baked).is_some());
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
