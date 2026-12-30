//! Where a plant's cooked Clade (`.clade`, `helio_clade_format::cooked`) is kept
//! (`docs/public/docs/engine-dev/geometry/clade.md`, section 3.8).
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
//!
//! # A plant with no source beside its mesh
//!
//! [`source_for`] gives every mesh a plant source: the `.plantsrc` beside it, else one derived from the
//! mesh itself (`docs/public/docs/engine-dev/geometry/clade-performance.md`, R4a, "As built, P6").
//!
//! ```text
//! source_for(mesh)                       two small reads: the stamp, the mesh's metadata
//!   beside the mesh                      Authored
//!   .pulsar/cache/clade/<id>.plantsrc    Ready    stamped for the mesh as it is now
//!                                        Missing  derive(): the preparation thread
//!                                        Failed   stamped; listed in the Problems panel
//!                                        Leafless stamped; listed as a warning: no Clade is made of it
//! derive (helio_vg_build::group_parts -> helio_clade_build::source::from_mesh)
//!   leaves   a mesh none of whose triangles is cut out or seen from both sides is no plant: only the stamp
//!   group    connected pieces fitted onto prototypes; the rest is one prototype
//!   cook     as an authored source (the same function and key)
//!   gate     the cooked plant against the mesh at the harness's cameras, the floor rule
//!   pass     <id>.plantsrc, <id>.clade, <id>.cladereport, <id>.cladederived (the stamp)
//!   fail     every derived file of the mesh removed; the stamp keeps the reason; a finding
//! ```
//!
//! A derived cook that does not pass is not kept, and nothing is written
//! that could be drawn in its place. The derived files live in `.pulsar/cache/clade/` (they are made
//! from the mesh and can be made again), one name a mesh, each rewritten in place, the folder held to
//! [`CACHE`] after every save: at most five files a mesh (source, stamp, cooked plant, composed plant,
//! report). A derived source is bounded like any source (`helio_clade_format::source::MAX_SOURCE_BYTES`),
//! a stamp by [`MAX_STAMP_BYTES`].

use std::path::{Path, PathBuf};
use std::time::Duration;

use helio_clade_format::cooked::{Clade, EXTENSION};

/// The cook report's file extension (`helio_clade_build::report::REPORT_EXTENSION`; the store is built without the cook, so it is named here and a test of the cook crate compares them).
pub const REPORT_EXTENSION: &str = "cladereport";

/// What the project's Clade cache may hold: the cooked files of sources whose folder cannot be written,
/// and every file of a derived source (module doc). Both can be made again from what the project keeps.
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
            let relative = source
                .strip_prefix(root)
                .unwrap_or(source)
                .to_string_lossy()
                .replace('\\', "/");
            cache_folder(root).join(format!(
                "{:016x}.{EXTENSION}",
                helio_clade_format::fnv1a64(relative.as_bytes())
            ))
        });
        Self { beside, cache }
    }

    /// Where the plant's composed form (`crate::clade_vg`, `.cladevg`) is kept: beside the cooked plant,
    /// else in the cache, under the same rules.
    pub fn composed(&self) -> Self {
        let ext = crate::clade_vg::EXTENSION;
        Self {
            beside: self.beside.with_extension(ext),
            cache: self.cache.as_ref().map(|c| c.with_extension(ext)),
        }
    }

    /// Where the cook's report (`helio_clade_build::report`, `.cladereport`) is kept: beside the cooked plant,
    /// else in the cache, under the same rules.
    pub fn report(&self) -> Self {
        let ext = REPORT_EXTENSION;
        Self {
            beside: self.beside.with_extension(ext),
            cache: self.cache.as_ref().map(|c| c.with_extension(ext)),
        }
    }

    /// The first stored bytes that `accept` takes (beside the source, then the cache).
    pub fn read_where(&self, accept: impl Fn(&[u8]) -> bool) -> Option<Vec<u8>> {
        self.places().find_map(|path| {
            engine_fs::virtual_fs::read_file(path)
                .ok()
                .filter(|bytes| accept(bytes))
        })
    }

    fn places(&self) -> impl Iterator<Item = &PathBuf> {
        std::iter::once(&self.beside).chain(self.cache.iter())
    }

    /// Whether a current cooked file is stored (beside the source or in the cache).
    pub fn is_current(&self, wanted: Wanted) -> bool {
        self.places().any(|path| {
            engine_fs::virtual_fs::read_file_prefix(path, 56)
                .ok()
                .is_some_and(|bytes| is_current(&bytes, wanted))
        })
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

    /// Keeps a cooked plant's bytes beside the source, or in the cache when that folder cannot be
    /// written. Whatever lands in the cache folder holds it to [`CACHE`]: the fallback, and every file
    /// of a derived source, whose own folder is the cache. Each write replaces the file whole (`*.tmp`,
    /// then a rename).
    pub fn save(&self, bytes: &[u8]) -> Result<PathBuf, String> {
        match engine_fs::virtual_fs::write_file_atomically(&self.beside, bytes) {
            Ok(()) => {
                if let Some(folder) = self.beside.parent().filter(|_| in_cache(&self.beside)) {
                    engine_fs::disk_budget::enforce(folder, &CACHE);
                }
                return Ok(self.beside.clone());
            }
            Err(error) => tracing::warn!(
                "clade: {} is not written ({error}); keeping it in the project cache",
                self.beside.display()
            ),
        }
        let path = self
            .cache
            .as_ref()
            .ok_or("no project is open and the source's folder cannot be written")?;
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
    Clade::peek(bytes)
        == Some((
            wanted.cook_revision,
            wanted.source_hash,
            wanted.options_hash,
        ))
}

/// Whether `path` is a file of the project's Clade cache folder (`.pulsar/cache/clade/`).
fn in_cache(path: &Path) -> bool {
    let mut up = path.components().rev().skip(1).map(|c| c.as_os_str());
    let mut is = |name: &str| up.next() == Some(std::ffi::OsStr::new(name));
    is("clade") && is("cache") && is(".pulsar")
}

/// The project's Clade cache folder.
fn cache_folder(project: &Path) -> PathBuf {
    project.join(".pulsar").join("cache").join("clade")
}

// ---------------------------------------------------------------------------------------------
// A plant's source: authored beside its mesh, else derived from the mesh.
// ---------------------------------------------------------------------------------------------

/// The extension of the stamp beside a derived source (`<name>.cladederived`).
pub const DERIVED_STAMP_EXTENSION: &str = "cladederived";
/// The largest stamp read or written.
pub const MAX_STAMP_BYTES: usize = 16 << 10;
/// The most of a failure's text a stamp keeps.
const MAX_FAILURE_CHARS: usize = 2000;
const STAMP_MAGIC: &str = "clade-derived 1";

/// What says a derived source is the one of its mesh as it is now, or that deriving it failed. A few
/// lines of text beside the derived source, rewritten in place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DerivedStamp {
    /// `helio_clade_build::source::from_mesh::DERIVE_REVISION` and `helio_clade_build::cook::COOK_REVISION`
    /// when it was written: a failure is tried again when either moves (the cook was fixed).
    pub derive_revision: u32,
    pub cook_revision: u32,
    /// The mesh file's size and modification time (nanoseconds), read without opening it.
    pub mesh_bytes: u64,
    pub mesh_modified: u128,
    /// `helio_clade_format::fnv1a64` of the mesh file's bytes.
    pub mesh_hash: u64,
    /// The same of the derived source's bytes; 0 for a failure.
    pub source_hash: u64,
    /// Why no derived source is stored: the derivation's error or the gate's numbers.
    pub failure: Option<String>,
    /// The mesh has no leaves, so no source is derived from it ([`SourceState::Leafless`]).
    pub leafless: bool,
    /// The mesh's materials that sample its second uv set, which no Clade has: they draw wrong on it.
    pub second_uv: Vec<String>,
    /// The materials whose cut-out the cook could not read, and why: their leaves were taken as whole.
    pub uncut: Vec<String>,
    /// The material files the source was made from, as they were: another size or time makes it stale.
    pub read: Vec<ReadFile>,
}

/// A file a derived source was made from besides its mesh.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadFile {
    pub path: PathBuf,
    pub bytes: u64,
    pub modified: u128,
}

impl ReadFile {
    fn is_unchanged(&self) -> bool {
        mesh_stat(&self.path) == Some((self.bytes, self.modified))
    }
}

impl DerivedStamp {
    pub fn encode(&self) -> String {
        let mut out = format!(
            "{STAMP_MAGIC}\nrevisions {} {}\nmesh {} {} {:016x}\nsource {:016x}\n",
            self.derive_revision,
            self.cook_revision,
            self.mesh_bytes,
            self.mesh_modified,
            self.mesh_hash,
            self.source_hash
        );
        let mut line = |what: &str, text: &str| {
            out.push_str(what);
            out.extend(
                text.chars()
                    .map(|c| if c.is_control() { ' ' } else { c })
                    .take(MAX_FAILURE_CHARS),
            );
            out.push('\n');
        };
        for material in &self.second_uv {
            line("second-uv ", material);
        }
        for material in &self.uncut {
            line("uncut ", material);
        }
        for file in &self.read {
            line(
                "read ",
                &format!("{} {} {}", file.bytes, file.modified, file.path.display()),
            );
        }
        if self.leafless {
            line("leafless ", "yes");
        }
        if let Some(failure) = &self.failure {
            line("failed ", failure);
        }
        out
    }

    pub fn decode(text: &str) -> Option<Self> {
        let mut lines = text.lines();
        if lines.next()? != STAMP_MAGIC {
            return None;
        }
        let mut revisions = lines.next()?.strip_prefix("revisions ")?.split(' ');
        let (derive_revision, cook_revision) = (
            revisions.next()?.parse().ok()?,
            revisions.next()?.parse().ok()?,
        );
        let mut mesh = lines.next()?.strip_prefix("mesh ")?.split(' ');
        let (mesh_bytes, mesh_modified) = (mesh.next()?.parse().ok()?, mesh.next()?.parse().ok()?);
        let mesh_hash = u64::from_str_radix(mesh.next()?, 16).ok()?;
        let source_hash = u64::from_str_radix(lines.next()?.strip_prefix("source ")?, 16).ok()?;
        let (mut failure, mut leafless, mut second_uv, mut uncut, mut read) =
            (None, false, Vec::new(), Vec::new(), Vec::new());
        for line in lines {
            match line.split_once(' ')? {
                ("second-uv", material) => second_uv.push(material.to_owned()),
                ("uncut", material) => uncut.push(material.to_owned()),
                ("read", file) => {
                    let mut file = file.splitn(3, ' ');
                    read.push(ReadFile {
                        bytes: file.next()?.parse().ok()?,
                        modified: file.next()?.parse().ok()?,
                        path: file.next()?.into(),
                    });
                }
                ("leafless", "yes") => leafless = true,
                ("failed", reason) => failure = Some(reason.to_owned()),
                _ => return None,
            }
        }
        Some(Self {
            derive_revision,
            cook_revision,
            mesh_bytes,
            mesh_modified,
            mesh_hash,
            source_hash,
            failure,
            leafless,
            second_uv,
            uncut,
            read,
        })
    }

    /// Whether this build's derivation and cook wrote it. A build that cannot derive (a game) takes what
    /// it is given.
    fn of_this_build(&self) -> bool {
        #[cfg(feature = "prepare")]
        {
            self.derive_revision == helio_clade_build::source::from_mesh::DERIVE_REVISION
                && self.cook_revision == helio_clade_build::cook::COOK_REVISION
        }
        #[cfg(not(feature = "prepare"))]
        {
            true
        }
    }
}

/// Where a plant's source stands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SourceState {
    /// A plant source lies beside the mesh: the user's, cooked as it is.
    Authored,
    /// The derived source of the mesh as it is now is stored.
    Ready,
    /// No derived source of the mesh as it is now is stored: [`derive`] makes it.
    Missing,
    /// Deriving it failed, for the mesh, derivation and cook as they are now: the reason. Nothing is stored,
    /// and the Problems panel says so; it is tried again when the mesh or a revision changes.
    Failed(String),
    /// The mesh has no leaves (nothing it draws is cut out or seen from both sides: a root, a bare vine), so it
    /// is not made a Clade and stays ordinary geometry. Decided again when the mesh or its materials change.
    Leafless,
}

/// The plant source of a mesh ([`source_for`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlantSourceFor {
    /// The source file (`.plantsrc`): beside the mesh, or the derived one in the project's cache. Its cooked
    /// files are [`Store::of`] this path, as for any source.
    pub path: PathBuf,
    /// The mesh file.
    pub mesh: PathBuf,
    /// The mesh as the project names it: what a finding about it is filed under.
    pub name: String,
    pub state: SourceState,
}

impl PlantSourceFor {
    /// Derived from the mesh (not authored). Its materials are the mesh's sections, in order: material `i`
    /// draws with section `i`, with no guess by what a material is.
    pub fn is_derived(&self) -> bool {
        self.state != SourceState::Authored
    }

    /// Whether a source file is there to load or cook.
    pub fn is_stored(&self) -> bool {
        matches!(self.state, SourceState::Authored | SourceState::Ready)
    }
}

/// Where the derived source of the mesh file `mesh` of `project` is kept: in the Clade cache, named by the
/// mesh's path within the project. Its stamp, cooked plant, composed plant and cook report lie beside it
/// under the same name ([`Store::of`]), all held to [`CACHE`].
pub fn derived_path(project: &Path, mesh: &Path) -> PathBuf {
    let relative = mesh
        .strip_prefix(project)
        .unwrap_or(mesh)
        .to_string_lossy()
        .replace('\\', "/");
    cache_folder(project).join(format!(
        "{:016x}.{}",
        helio_clade_format::fnv1a64(format!("derived:{relative}").as_bytes()),
        helio_clade_format::source::EXTENSION
    ))
}

fn read_stamp(derived: &Path) -> Option<DerivedStamp> {
    let bytes =
        engine_fs::virtual_fs::read_file(&derived.with_extension(DERIVED_STAMP_EXTENSION)).ok()?;
    (bytes.len() <= MAX_STAMP_BYTES)
        .then(|| DerivedStamp::decode(std::str::from_utf8(&bytes).ok()?))
        .flatten()
}

/// The mesh file's size and modification time in nanoseconds (0 where the provider knows none).
fn mesh_stat(mesh: &Path) -> Option<(u64, u128)> {
    let meta = engine_fs::virtual_fs::metadata(mesh).ok()?;
    Some((meta.size, meta.modified_nanos().unwrap_or(0)))
}

/// The state of the derived source of `mesh`: two small reads (the stamp, the mesh's metadata), no decode.
/// Never [`SourceState::Authored`].
pub fn derived_state(project: &Path, mesh: &Path) -> SourceState {
    let path = derived_path(project, mesh);
    let (Some(stamp), Some((bytes, modified))) = (read_stamp(&path), mesh_stat(mesh)) else {
        return SourceState::Missing;
    };
    // A build that cannot derive (a game) takes what it is given.
    let read_changed = cfg!(feature = "prepare") && !stamp.read.iter().all(ReadFile::is_unchanged);
    if !stamp.of_this_build()
        || stamp.mesh_bytes != bytes
        || stamp.mesh_modified != modified
        || read_changed
    {
        return SourceState::Missing;
    }
    match stamp.failure {
        Some(reason) => SourceState::Failed(reason),
        None if stamp.leafless => SourceState::Leafless,
        None if engine_fs::virtual_fs::exists(&path).unwrap_or(false) => SourceState::Ready,
        None => SourceState::Missing,
    }
}

/// [`source_for`] with the project and the mesh file given.
pub fn source_in(project: &Path, mesh: &Path, name: &str) -> PlantSourceFor {
    let beside = mesh.with_extension(helio_clade_format::source::EXTENSION);
    if engine_fs::virtual_fs::exists(&beside).unwrap_or(false) {
        return PlantSourceFor {
            path: beside,
            mesh: mesh.to_path_buf(),
            name: name.to_owned(),
            state: SourceState::Authored,
        };
    }
    let state = derived_state(project, mesh);
    // What an earlier session found is said again in this one, without running it again.
    match &state {
        SourceState::Failed(reason) => report_derivation(
            name,
            Derivation {
                failure: Some(reason),
                ..Derivation::default()
            },
        ),
        SourceState::Leafless => report_derivation(
            name,
            Derivation {
                leafless: true,
                ..Derivation::default()
            },
        ),
        SourceState::Ready => {
            let (second_uv, uncut) = read_stamp(&derived_path(project, mesh))
                .map_or_else(Default::default, |s| (s.second_uv, s.uncut));
            report_derivation(
                name,
                Derivation {
                    second_uv: &second_uv,
                    uncut: &uncut,
                    ..Derivation::default()
                },
            );
        }
        _ => {}
    }
    PlantSourceFor {
        path: derived_path(project, mesh),
        mesh: mesh.to_path_buf(),
        name: name.to_owned(),
        state,
    }
}

/// The plant source of the mesh at `mesh_asset` (project-relative): the one beside the mesh, else the one
/// derived from the mesh (`docs/public/docs/engine-dev/geometry/clade-performance.md`, R4a). `None` without an open project.
///
/// Cheap enough for the thread that makes a holder: it reads a stamp and the mesh's metadata. Every mesh
/// has a source this way, a failure the Problems panel lists, or no leaves (listed there too); the mesh is
/// never quietly drawn in a Clade's place.
///
/// What a host does with each state: [`SourceState::Authored`] and [`SourceState::Ready`] load and prepare
/// `path` as before; [`SourceState::Missing`] waits for [`derive`], then asks again; [`SourceState::Failed`]
/// and [`SourceState::Leafless`] have no Clade (the finding is published here).
pub fn source_for(mesh_asset: &str) -> Option<PlantSourceFor> {
    let root = engine_state::get_project_path()?;
    let mesh = PathBuf::from(crate::components::mesh_source(&root, mesh_asset));
    Some(source_in(Path::new(&root), &mesh, mesh_asset))
}

/// The meshes whose derived cook failed, by name, for the Problems panel.
static DERIVE_FAILURES: std::sync::Mutex<std::collections::BTreeMap<String, String>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The materials of derived plants that sample the second uv set, by mesh name.
static SECOND_UV: std::sync::Mutex<std::collections::BTreeMap<String, Vec<String>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The materials of derived plants whose cut-out the cook could not read, by mesh name.
static UNCUT: std::sync::Mutex<std::collections::BTreeMap<String, Vec<String>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The meshes without leaves a Clade was asked of, by name.
static LEAFLESS: std::sync::Mutex<std::collections::BTreeSet<String>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// The source name the findings are published under.
pub const FINDINGS_SOURCE: &str = "Clade";

/// How the derivation of a mesh ended.
#[derive(Clone, Copy, Default)]
struct Derivation<'a> {
    /// Why it has no Clade: an error, listed until that mesh derives.
    failure: Option<&'a str>,
    /// It has no leaves: a warning, as whoever asked for its Clade gets none.
    leafless: bool,
    /// The materials a derived plant draws wrong: a warning.
    second_uv: &'a [String],
    /// The materials whose cut-out was not read: a warning.
    uncut: &'a [String],
}

/// Records how the derivation of the mesh named `name` ended and republishes the findings of every mesh.
fn report_derivation(name: &str, ended: Derivation<'_>) {
    let Derivation {
        failure,
        leafless,
        second_uv,
        uncut,
    } = ended;
    use pulsar_findings::{Category, Finding, Severity};
    let mut failed = DERIVE_FAILURES.lock().unwrap_or_else(|e| e.into_inner());
    let changed = match failure {
        Some(reason) => {
            failed.insert(name.to_owned(), reason.to_owned()).as_deref() != Some(reason)
        }
        None => failed.remove(name).is_some(),
    };
    let mut sampled = SECOND_UV.lock().unwrap_or_else(|e| e.into_inner());
    let was = sampled.remove(name).unwrap_or_default();
    if !second_uv.is_empty() {
        sampled.insert(name.to_owned(), second_uv.to_vec());
    }
    let mut whole = UNCUT.lock().unwrap_or_else(|e| e.into_inner());
    let was_uncut = whole.remove(name).unwrap_or_default();
    if !uncut.is_empty() {
        whole.insert(name.to_owned(), uncut.to_vec());
    }
    let mut bare = LEAFLESS.lock().unwrap_or_else(|e| e.into_inner());
    let bare_changed = if leafless {
        bare.insert(name.to_owned())
    } else {
        bare.remove(name)
    };
    if !changed && !bare_changed && was == second_uv && was_uncut == uncut {
        return;
    }
    let findings = failed
        .iter()
        .map(|(name, reason)| {
            Finding::new(format!("clade-derive:{name}"), Category::Project, Severity::Error, format!("No Clade for {name}: its derived cook was refused"))
                .detail(format!(
                    "{reason}. This mesh has no plant source beside it, so one is derived from the mesh, and its cook is kept only when it matches the mesh at every camera of the fidelity gate. This one is not kept and nothing is stored in its place. Fix the derivation or the cook (the check runs again when the mesh or their revisions change), or put an authored plant source (.plantsrc) beside the mesh."
                ))
                .subject(name.clone())
        })
        .chain(sampled.iter().map(|(name, materials)| {
            Finding::new(format!("clade-second-uv:{name}"), Category::Project, Severity::Warning, format!("The Clade of {name} has no second uv set, and a material samples it"))
                .detail(format!(
                    "A Clade's vertices have one uv set. These materials read the mesh's second one and get (0, 0) wherever the plant is drawn as a Clade: {}. Sample the first uv set in them, or draw this mesh without a Clade.",
                    materials.join(", ")
                ))
                .subject(name.clone())
        }))
        .chain(whole.iter().map(|(name, materials)| {
            Finding::new(format!("clade-uncut:{name}"), Category::Project, Severity::Warning, format!("The Clade of {name} was made without the cut-out of a material"))
                .detail(format!(
                    "Its simpler levels are held to what the plant covers with its leaves whole, so it can look too thin or too dense from far. {}. Fix the material; the Clade is made again when its files change.",
                    materials.join(". ")
                ))
                .subject(name.clone())
        }))
        .chain(bare.iter().map(|name| {
            Finding::new(format!("clade-leafless:{name}"), Category::Project, Severity::Warning, format!("{name} has no leaves, so it is not made a Clade: it stays ordinary geometry"))
                .detail(
                    "Nothing this mesh draws is cut out or seen from both sides, so there are no leaves to repeat or to thin. Place it as a mesh or in a mesh instance set, where it is drawn as ordinary geometry (with virtual geometry where that is on). In a foliage volume drawn with virtual geometry it is drawn by its impostor only, near ones too. If it does have leaves, give their material a cut-out, or make their material slot two-sided; to make a Clade of it as it is, put an authored plant source (.plantsrc) beside the mesh.",
                )
                .subject(name.clone())
        }))
        .collect();
    pulsar_findings::publish(FINDINGS_SOURCE, findings);
}

/// Why the mesh named `name` has no derived Clade, when its derivation failed this session or a stamp said so.
pub fn derive_failure(name: &str) -> Option<String> {
    DERIVE_FAILURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(name)
        .cloned()
}

#[cfg(feature = "prepare")]
pub use deriving::{MeshData, check_authored, derive, derive_and_store};
#[cfg(feature = "prepare")]
pub(crate) use deriving::{is_foliage, source_vertex};

/// Deriving a source: the editor's and the packager's side, on the preparation thread.
#[cfg(feature = "prepare")]
mod deriving {
    use super::*;

    use helio_clade_build::cook::{COOK_REVISION, CookOptions, cook_asset_reported};
    use helio_clade_build::fidelity::Texture;
    use helio_clade_build::report::ReportStamp;
    use helio_clade_build::source::from_mesh::{self, DERIVE_REVISION, FlatMesh, Gate};
    use helio_clade_format::source::{MaterialRole, Opacity, SourceMaterial, SourceVertex};
    use helio_mesh_api::PackedVertex;

    use crate::mesh_cache::{MeshMaterialSlot, MeshSection};

    /// A mesh as its file holds it.
    #[derive(Clone, Copy)]
    pub struct MeshData<'a> {
        pub vertices: &'a [PackedVertex],
        pub indices: &'a [u32],
        pub sections: &'a [MeshSection],
        pub slots: &'a [MeshMaterialSlot],
    }

    /// What [`instanced`] makes: the source, and the mesh as the gate reads it.
    struct Instanced {
        source: helio_clade_format::source::PlantSource,
        stats: from_mesh::DeriveStats,
        vertices: Vec<SourceVertex>,
        triangles: Vec<[u32; 3]>,
        triangle_material: Vec<u32>,
    }

    /// Whether a material is a leaf's: cut out, or seen from both sides.
    pub(crate) fn is_foliage(alpha_cutoff: Option<f32>, two_sided: bool) -> bool {
        alpha_cutoff.is_some() || two_sided
    }

    /// A mesh file's vertex as a plant source's: the normal as the builder's attribute record holds it.
    pub(crate) fn source_vertex(v: &PackedVertex) -> SourceVertex {
        let record = helio_vg_format::attr_record(
            v.normal,
            v.tangent,
            v.bitangent_sign(),
            v.tex_coords0,
            v.lightmap_uv(),
        );
        SourceVertex {
            position: v.position,
            normal: helio_vg_format::VertexAttr::decode(&record).map_or([0.0; 3], |a| a.normal),
            uv: v.tex_coords0,
        }
    }

    /// Which source material each triangle of the mesh has, and the materials: one a mesh section, in order (a
    /// mesh without sections: one); a section is foliage when its imported surface is cut out or seen from both
    /// sides. `surfaces`: each slot's ([`surfaces`]).
    fn materials_of(data: &MeshData<'_>, surfaces: &[Surface]) -> (Vec<u32>, Vec<SourceMaterial>) {
        let mut triangle_material = vec![0u32; data.indices.len() / 3];
        for (section, s) in data.sections.iter().enumerate() {
            for material in triangle_material
                .iter_mut()
                .skip((s.first_index / 3) as usize)
                .take((s.index_count / 3) as usize)
            {
                *material = section as u32;
            }
        }
        let material = |section: usize, slot: usize| {
            let (slot, drawn) = (
                data.slots.get(slot),
                surfaces.get(slot).cloned().unwrap_or_default(),
            );
            let surface = slot.map(|s| s.surface.clone()).unwrap_or_default();
            let alpha_cutoff = drawn.alpha_cutoff.or(surface.alpha_cutoff);
            let foliage = is_foliage(alpha_cutoff, surface.double_sided);
            SourceMaterial {
                name: slot
                    .map(|s| s.name.clone())
                    .filter(|n| !n.is_empty())
                    .unwrap_or_else(|| format!("section {section}")),
                role: if foliage {
                    MaterialRole::Foliage
                } else {
                    MaterialRole::Solid
                },
                albedo: String::new(),
                base_color: drawn.base_color.unwrap_or([
                    surface.base_color[0],
                    surface.base_color[1],
                    surface.base_color[2],
                ]),
                alpha_cutoff,
                two_sided: surface.double_sided,
                opacity: drawn.opacity,
            }
        };
        let materials: Vec<SourceMaterial> = if data.sections.is_empty() {
            vec![material(0, 0)]
        } else {
            data.sections
                .iter()
                .enumerate()
                .map(|(i, s)| material(i, s.material_slot as usize))
                .collect()
        };
        (triangle_material, materials)
    }

    /// The mesh as an instanced source: the builder's grouping (`helio_vg_build::group_parts`: connected
    /// pieces fitted onto prototypes) handed to `from_mesh::source_from_mesh`, with [`materials_of`] the mesh.
    fn instanced(
        data: &MeshData<'_>,
        triangle_material: Vec<u32>,
        materials: Vec<SourceMaterial>,
    ) -> Result<Instanced, String> {
        let stride = helio_vg_format::ATTR_STRIDE as usize;
        let positions: Vec<[f32; 3]> = data.vertices.iter().map(|v| v.position).collect();
        // The builder's attribute records (`helio_vg_format::attr_record`), as the virtual-geometry build feeds it.
        let attributes: Vec<u8> = data
            .vertices
            .iter()
            .flat_map(|v| {
                helio_vg_format::attr_record(
                    v.normal,
                    v.tangent,
                    v.bitangent_sign(),
                    v.tex_coords0,
                    v.lightmap_uv(),
                )
            })
            .collect();
        let indices = &data.indices[..data.indices.len() / 3 * 3];
        let grouped = helio_vg_build::group_parts(
            &helio_vg_build::MeshInput {
                positions: &positions,
                attributes: &attributes,
                attribute_stride: stride,
                indices,
                tri_material: &triangle_material,
            },
            &helio_vg_build::PartsOptions::plant_source(),
        );
        let grouping = from_mesh::Grouping {
            instances: grouped
                .instances
                .iter()
                .enumerate()
                .map(|(i, instance)| (instance.proto, grouped.placement(i)))
                .collect(),
            prototypes: grouped.protos,
            remainder: grouped.remainder,
        };
        let vertices: Vec<SourceVertex> = data.vertices.iter().map(source_vertex).collect();
        let triangles: Vec<[u32; 3]> = indices
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]])
            .collect();
        let flat = FlatMesh {
            vertices: &vertices,
            triangles: &triangles,
            triangle_material: &triangle_material,
        };
        let (source, stats) =
            from_mesh::source_from_mesh(&flat, materials, &grouping).map_err(|e| e.to_string())?;
        Ok(Instanced {
            source,
            stats,
            vertices,
            triangles,
            triangle_material,
        })
    }

    /// What a slot's material draws, as far as the cook reads it.
    #[derive(Clone, Debug, Default)]
    struct Surface {
        /// Its base colour texture's mean where it is there; `None`: the slot's imported colour stands.
        base_color: Option<[f32; 3]>,
        alpha_cutoff: Option<f32>,
        opacity: Option<Opacity>,
    }

    /// Each slot's material as it is drawn: the same on every run, for the mesh's own slots (a placed plant's
    /// override may cut differently; its colour variants do not). Every file read goes to `stamp.read`, a cut-out
    /// that could not be read to `stamp.uncut`.
    fn surfaces(project: &Path, data: &MeshData<'_>, stamp: &mut DerivedStamp) -> Vec<Surface> {
        use helio_mats::asset::{MATERIAL_ASSET_KIND, MaterialPayload};
        let mut read = |path: &Path| {
            if let Some((bytes, modified)) =
                mesh_stat(path).filter(|_| !stamp.read.iter().any(|f| f.path == path))
            {
                stamp.read.push(ReadFile {
                    path: path.to_path_buf(),
                    bytes,
                    modified,
                });
            }
        };
        let mut textures: std::collections::HashMap<PathBuf, Result<Texture, String>> =
            std::collections::HashMap::new();
        data.slots
            .iter()
            .map(|slot| {
                if slot.material_asset.is_empty() {
                    return Surface::default();
                }
                read(
                    &project
                        .join(&slot.material_asset)
                        .join(helio_mats::asset::SHADER_GRAPH_FILE),
                );
                let mut whole = |why: String| {
                    let line = format!("{}: {why}", slot.material_asset);
                    if !stamp.uncut.contains(&line) {
                        stamp.uncut.push(line);
                    }
                };
                let still = match helio_component::asset_component::load_asset_now(
                    MATERIAL_ASSET_KIND,
                    &slot.material_asset,
                )
                .map(|p| p.downcast::<MaterialPayload>())
                {
                    Ok(Ok(material)) => material.0.still(&slot.surface),
                    Ok(Err(_)) => None,
                    Err(error) => {
                        whole(format!("it did not load ({error})"));
                        None
                    }
                };
                let Some(still) = still else {
                    return Surface::default();
                };
                let Some(path) = still.texture else {
                    return Surface {
                        base_color: Some(still.tint),
                        ..Surface::default()
                    };
                };
                read(&path);
                let texture = textures.entry(path.clone()).or_insert_with(|| {
                    let bytes =
                        engine_fs::virtual_fs::read_file(&path).map_err(|e| e.to_string())?;
                    let image = image::load_from_memory(&bytes)
                        .map_err(|e| e.to_string())?
                        .to_rgba8();
                    Ok(Texture::from_srgb8(
                        image.as_raw(),
                        image.width(),
                        image.height(),
                        helio_clade_format::source::MAX_OPACITY_SIDE,
                    ))
                });
                let texture = match texture {
                    Ok(texture) => texture,
                    Err(error) => {
                        if still.alpha_cutoff.is_some() {
                            whole(format!("{} is not read ({error})", path.display()));
                        }
                        return Surface {
                            alpha_cutoff: still.alpha_cutoff,
                            ..Surface::default()
                        };
                    }
                };
                let (mean, mut opacity) = from_mesh::surface_of(texture, still.alpha_cutoff);
                if opacity.is_some() && still.transform != helio_mats::TextureTransform::IDENTITY {
                    whole("its cut-out is moved or tiled over the mesh's uvs".into());
                    opacity = None;
                }
                Surface {
                    base_color: Some(std::array::from_fn(|k| mean[k] * still.tint[k])),
                    alpha_cutoff: still.alpha_cutoff,
                    opacity,
                }
            })
            .collect()
    }

    /// The materials assigned to the mesh's slots whose graph reads the second uv set (`frag_uv1`), when the
    /// mesh has one: a set of one value holds nothing.
    fn second_uv_materials(project: &Path, data: &MeshData<'_>) -> Vec<String> {
        let first = data.vertices.first().map(PackedVertex::lightmap_uv);
        if data.vertices.iter().all(|v| Some(v.lightmap_uv()) == first) {
            return Vec::new();
        }
        let mut found: Vec<String> = data
            .slots
            .iter()
            .filter(|slot| !slot.material_asset.is_empty())
            .filter(|slot| {
                let graph = project
                    .join(&slot.material_asset)
                    .join(helio_mats::asset::SHADER_GRAPH_FILE);
                engine_fs::virtual_fs::read_file(&graph)
                    .is_ok_and(|bytes| bytes.windows(10).any(|w| w == b"\"frag_uv1\""))
            })
            .map(|slot| slot.material_asset.clone())
            .collect();
        found.sort();
        found.dedup();
        found
    }

    /// The mesh file `bytes` as the mesh is drawn: a native file decoded from the bytes given (with the uv
    /// it is given when it has none), any other through the loader.
    fn drawn_mesh(mesh: &Path, bytes: &[u8]) -> Option<crate::mesh_cache::MeshAssetUpload> {
        if mesh.extension().and_then(|e| e.to_str()) == Some("mesh") {
            crate::mesh_cache::decode_asset(bytes).map(|(mut asset, _)| {
                crate::mesh_cache::ensure_uv0(&mut asset.geometry);
                asset
            })
        } else {
            crate::mesh_files::load_mesh_asset_upload(mesh)
        }
    }

    /// How far the surface of one kind (bark, leaves) of an authored source may be from its mesh's before the
    /// two are called different plants: what a Clade may cover over its mesh from below (Plugin_Meshes#50).
    const AREA_TOLERANCE: f64 = 0.05;

    /// Twice the area of the triangle with these edges.
    fn twice_area(a: glam::Vec3, b: glam::Vec3) -> f64 {
        f64::from(a.cross(b).length())
    }

    fn linear(m: &helio_clade_format::source::Affine) -> glam::Mat3 {
        glam::Mat3::from_cols_array_2d(&std::array::from_fn(|c| std::array::from_fn(|r| m[r][c])))
    }

    /// The square metres of bark and of leaves `source` draws, every placement counted.
    fn source_areas(source: &helio_clade_format::source::PlantSource) -> [f64; 2] {
        let mut areas = [0.0f64; 2];
        for placement in &source.placements {
            let Some(prototype) = source.prototypes.get(placement.prototype as usize) else {
                continue;
            };
            for piece in &prototype.pieces {
                let Some(mesh) = source.meshes.get(piece.mesh as usize) else {
                    continue;
                };
                let turn = linear(&placement.transform) * linear(&piece.transform);
                for (triangle, &material) in mesh.triangles.iter().zip(&mesh.triangle_material) {
                    let [a, b, c] = triangle.map(|i| {
                        glam::Vec3::from(
                            mesh.vertices
                                .get(i as usize)
                                .map_or([0.0; 3], |v| v.position),
                        )
                    });
                    let leaf = source
                        .materials
                        .get(material as usize)
                        .is_some_and(|m| m.role == MaterialRole::Foliage);
                    areas[usize::from(leaf)] += 0.5 * twice_area(turn * (b - a), turn * (c - a));
                }
            }
        }
        areas
    }

    /// The same of a flat mesh.
    fn mesh_areas(
        data: &MeshData<'_>,
        triangle_material: &[u32],
        materials: &[SourceMaterial],
    ) -> [f64; 2] {
        let mut areas = [0.0f64; 2];
        for (triangle, &material) in data.indices.chunks_exact(3).zip(triangle_material) {
            let [a, b, c] = std::array::from_fn(|k| {
                let vertex = data.vertices.get(triangle[k] as usize);
                glam::Vec3::from(vertex.map_or([0.0; 3], |v| v.position))
            });
            let leaf = materials
                .get(material as usize)
                .is_some_and(|m| m.role == MaterialRole::Foliage);
            areas[usize::from(leaf)] += 0.5 * twice_area(b - a, c - a);
        }
        areas
    }

    /// What differs between the bark and leaf areas of a source and of its mesh: `None` while both are
    /// within [`AREA_TOLERANCE`].
    fn mismatch(source: [f64; 2], mesh: [f64; 2]) -> Option<String> {
        let differs: Vec<String> = ["bark", "leaves"]
            .into_iter()
            .zip(source.into_iter().zip(mesh))
            .filter(|&(_, (s, m))| (s - m).abs() > AREA_TOLERANCE * s.max(m))
            .map(|(what, (s, m))| {
                format!("{what}: {s:.1} m2 in the plant source, {m:.1} m2 in the mesh")
            })
            .collect();
        (!differs.is_empty()).then(|| differs.join("; "))
    }

    /// Whether the authored source beside the mesh at `mesh` still draws that mesh's plant: what differs, or
    /// `None`. Nothing is held to the mesh but this: an authored source is cooked as it is, so one that is
    /// another export of the plant draws branches and leaves the mesh does not have. `None` too where a
    /// material's cut-out is not read, as bark and leaves cannot be told apart then.
    pub fn check_authored(
        project: &Path,
        source: &helio_clade_format::source::PlantSource,
        mesh: &Path,
    ) -> Result<Option<String>, String> {
        let bytes = engine_fs::virtual_fs::read_file(mesh)
            .map_err(|e| format!("{}: {e}", mesh.display()))?;
        let asset = drawn_mesh(mesh, &bytes)
            .ok_or_else(|| format!("{}: not a mesh this build reads", mesh.display()))?;
        drop(bytes);
        let data = MeshData {
            vertices: &asset.geometry.vertices,
            indices: &asset.geometry.indices,
            sections: &asset.sections,
            slots: &asset.material_slots,
        };
        let mut stamp = DerivedStamp {
            derive_revision: DERIVE_REVISION,
            cook_revision: COOK_REVISION,
            mesh_bytes: 0,
            mesh_modified: 0,
            mesh_hash: 0,
            source_hash: 0,
            failure: None,
            leafless: false,
            second_uv: Vec::new(),
            uncut: Vec::new(),
            read: Vec::new(),
        };
        let surfaces = surfaces(project, &data, &mut stamp);
        if !stamp.uncut.is_empty() {
            return Ok(None);
        }
        let (triangle_material, materials) = materials_of(&data, &surfaces);
        Ok(mismatch(
            source_areas(source),
            mesh_areas(&data, &triangle_material, &materials),
        ))
    }

    #[cfg(test)]
    mod match_tests {
        use super::*;
        use helio_clade_format::source::{
            IDENTITY, Piece, Placement, PlantSource, Prototype, SourceMesh,
        };

        fn material(role: MaterialRole) -> SourceMaterial {
            SourceMaterial {
                name: String::new(),
                role,
                albedo: String::new(),
                base_color: [1.0; 3],
                alpha_cutoff: None,
                two_sided: false,
                opacity: None,
            }
        }

        /// A right triangle of 0.5 m2 of bark, placed `bark` times, and one of leaf, placed once at twice
        /// the size.
        fn source(bark: usize) -> PlantSource {
            let triangle = |material| SourceMesh {
                vertices: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
                    .map(|position| SourceVertex {
                        position,
                        normal: [0.0, 0.0, 1.0],
                        uv: [0.0; 2],
                    })
                    .to_vec(),
                triangles: vec![[0, 1, 2]],
                triangle_material: vec![material],
            };
            let piece = |mesh, transform| Prototype {
                pieces: vec![Piece { mesh, transform }],
            };
            let twice = [
                [2.0, 0.0, 0.0, 5.0],
                [0.0, 2.0, 0.0, 0.0],
                [0.0, 0.0, 2.0, 0.0],
            ];
            PlantSource {
                materials: vec![
                    material(MaterialRole::Solid),
                    material(MaterialRole::Foliage),
                ],
                meshes: vec![triangle(0), triangle(1)],
                prototypes: vec![piece(0, IDENTITY), piece(1, twice)],
                placements: (0..bark)
                    .map(|_| Placement {
                        prototype: 0,
                        transform: IDENTITY,
                    })
                    .chain([Placement {
                        prototype: 1,
                        transform: IDENTITY,
                    }])
                    .collect(),
            }
        }

        /// A source whose bark is more than the mesh's is named with both areas; the leaves, which agree,
        /// are not. Areas count every placement at its size.
        #[test]
        fn a_source_with_more_bark_than_its_mesh_is_another_plant() {
            let areas = source_areas(&source(3));
            assert!(
                (areas[0] - 1.5).abs() < 1e-6 && (areas[1] - 2.0).abs() < 1e-6,
                "{areas:?}"
            );
            assert_eq!(mismatch(areas, areas), None);
            assert_eq!(mismatch(areas, [1.45, 2.05]), None, "within the tolerance");
            let found = mismatch(areas, [1.0, 2.0]).expect("half again as much bark");
            assert!(
                found.contains("bark: 1.5 m2") && !found.contains("leaves"),
                "{found}"
            );
            assert!(mismatch(areas, [1.5, 1.7]).is_some_and(|m| m.contains("leaves")));
        }
    }

    fn stamp_path(derived: &Path) -> PathBuf {
        derived.with_extension(DERIVED_STAMP_EXTENSION)
    }

    fn write_stamp(derived: &Path, stamp: &DerivedStamp) -> Result<(), String> {
        if let Some(folder) = derived.parent() {
            engine_fs::virtual_fs::create_dir_all(folder).map_err(|e| e.to_string())?;
        }
        engine_fs::virtual_fs::write_file_atomically(
            &stamp_path(derived),
            stamp.encode().as_bytes(),
        )
        .map_err(|e| e.to_string())
    }

    /// Removes the derived source and everything cooked from it (not the stamp).
    fn remove_derived(derived: &Path) {
        let store = Store::of(derived, None);
        for path in [
            derived.to_path_buf(),
            store.beside.clone(),
            store.composed().beside,
            store.report().beside,
        ] {
            if engine_fs::virtual_fs::exists(&path).unwrap_or(false) {
                if let Err(error) = engine_fs::virtual_fs::delete_path(&path) {
                    tracing::warn!("clade: {} is not removed ({error})", path.display());
                }
            }
        }
    }

    /// The failure's one outcome: nothing derived stays stored, the stamp says why (so the next session
    /// says it again without running it), the Problems panel lists it, and the job fails with it.
    fn refuse(derived: &Path, name: &str, mut stamp: DerivedStamp, reason: String) -> String {
        remove_derived(derived);
        stamp.source_hash = 0;
        stamp.failure = Some(reason.clone());
        if let Err(error) = write_stamp(derived, &stamp) {
            tracing::warn!(
                "clade: the failure of {name} is not recorded ({error}); it is derived again next session"
            );
        }
        tracing::error!("clade: {name} has no derived Clade: {reason}");
        report_derivation(
            name,
            Derivation {
                failure: Some(&reason),
                ..Derivation::default()
            },
        );
        reason
    }

    /// Derives the source of the mesh `data` (the file `mesh` of `project`, `mesh_hash` its bytes' hash), cooks
    /// it, measures the cook against the mesh with `gate`, and only if every camera is within the floor stores
    /// the source, its cooked plant (so the preparer does not cook it again), the cook's report and the
    /// stamp. `None`: the mesh has no leaves ([`SourceState::Leafless`]), nothing but the stamp is stored.
    /// Anything else is [`SourceState::Failed`]: nothing stored, the reason in the stamp and in the Problems
    /// panel, and returned.
    pub fn derive_and_store(
        task: Option<&asset_preparation::TaskContext>,
        project: &Path,
        mesh: &Path,
        name: &str,
        data: &MeshData<'_>,
        mesh_hash: u64,
        gate: &Gate,
    ) -> Result<Option<PathBuf>, String> {
        let phase = |text: &str| {
            if let Some(task) = task {
                task.set_phase(text);
            }
        };
        let derived = derived_path(project, mesh);
        let (mesh_bytes, mesh_modified) = mesh_stat(mesh).unwrap_or((0, 0));
        let mut stamp = DerivedStamp {
            derive_revision: DERIVE_REVISION,
            cook_revision: COOK_REVISION,
            mesh_bytes,
            mesh_modified,
            mesh_hash,
            source_hash: 0,
            failure: None,
            leafless: false,
            second_uv: second_uv_materials(project, data),
            uncut: Vec::new(),
            read: Vec::new(),
        };
        let started = std::time::Instant::now();
        phase("Reading the materials' cut-outs");
        let surfaces = surfaces(project, data, &mut stamp);
        let (triangle_material, materials) = materials_of(data, &surfaces);
        // A cut-out that could not be read may be the leaves': such a mesh is derived as before, with its warning.
        if stamp.uncut.is_empty() && !from_mesh::has_leaves(&triangle_material, &materials) {
            stamp.leafless = true;
            stamp.second_uv.clear();
            remove_derived(&derived);
            write_stamp(&derived, &stamp).map_err(|error| {
                format!("{name}: that it has no leaves is not recorded ({error})")
            })?;
            report_derivation(
                name,
                Derivation {
                    leafless: true,
                    ..Derivation::default()
                },
            );
            tracing::info!(
                "clade: {name} has no leaves; it is not made a Clade and stays ordinary geometry"
            );
            return Ok(None);
        }
        phase("Grouping the mesh into repeated pieces");
        let Instanced {
            source,
            stats,
            vertices,
            triangles,
            triangle_material,
        } = match instanced(data, triangle_material, materials) {
            Ok(made) => made,
            Err(reason) => {
                return Err(refuse(
                    &derived,
                    name,
                    stamp,
                    format!("The mesh could not be made a plant source: {reason}"),
                ));
            }
        };
        let source_bytes = match source.encode() {
            Ok(bytes) => bytes,
            Err(error) => {
                return Err(refuse(
                    &derived,
                    name,
                    stamp,
                    format!("The derived plant source is refused: {error}"),
                ));
            }
        };
        let source_hash = helio_clade_format::fnv1a64(&source_bytes);
        phase("Cooking levels");
        let (plant, report) = cook_asset_reported(&source, source_hash, &CookOptions::DEFAULT);
        let encoded = match plant.encode() {
            Ok(bytes) => bytes,
            Err(error) => {
                return Err(refuse(
                    &derived,
                    name,
                    stamp,
                    format!("The derived cook is refused: {error}"),
                ));
            }
        };
        if task.is_some_and(|t| t.is_cancelled()) {
            return Err("cancelled".into());
        }
        phase(&format!(
            "Measuring the cook against the mesh ({} cameras)",
            gate.views.len()
        ));
        let measured = from_mesh::check(
            &FlatMesh {
                vertices: &vertices,
                triangles: &triangles,
                triangle_material: &triangle_material,
            },
            &source,
            &plant,
            gate,
        );
        if !measured.passed() {
            let instanced_share =
                stats.instanced_triangles as f64 / stats.triangles.max(1) as f64 * 100.0;
            return Err(refuse(
                &derived,
                name,
                stamp,
                format!(
                    "The derived cook does not match the mesh: {} ({} prototypes, {} placements, {instanced_share:.0}% of {} triangles instanced)",
                    measured.summary(),
                    stats.prototypes,
                    stats.placements,
                    stats.triangles
                ),
            ));
        }
        if task.is_some_and(|t| t.is_cancelled()) {
            return Err("cancelled".into());
        }
        phase("Saving");
        let saved = (|| -> Result<(), String> {
            if let Some(folder) = derived.parent() {
                engine_fs::virtual_fs::create_dir_all(folder).map_err(|e| e.to_string())?;
            }
            // A source of another mesh content must not stay beside a cooked plant of this one.
            remove_derived(&derived);
            engine_fs::virtual_fs::write_file_atomically(&derived, &source_bytes)
                .map_err(|e| e.to_string())?;
            let store = Store::of(&derived, Some(project));
            store.save(&encoded)?;
            if let Err(error) = store.report().save(&report.encode(ReportStamp::of(&plant))) {
                tracing::warn!("clade: {name}: the derived cook's report is not written ({error})");
            }
            // Last: a stamp without its files would say ready for nothing.
            write_stamp(
                &derived,
                &DerivedStamp {
                    source_hash,
                    ..stamp.clone()
                },
            )
        })();
        if let Err(error) = saved {
            // Not a verdict on the cook: nothing is stamped, so it is derived again when asked.
            remove_derived(&derived);
            return Err(format!(
                "{name}: the derived source is not stored ({error})"
            ));
        }
        if let Some(folder) = derived.parent() {
            engine_fs::disk_budget::enforce(folder, &CACHE);
        }
        report_derivation(
            name,
            Derivation {
                second_uv: &stamp.second_uv,
                uncut: &stamp.uncut,
                ..Derivation::default()
            },
        );
        tracing::info!(
            "clade: {name} derived in {:.1} s: {} triangles as {} prototypes and {} placements ({} stored), within the floor at all {} cameras -> {}",
            started.elapsed().as_secs_f32(),
            stats.triangles,
            stats.prototypes,
            stats.placements,
            stats.stored_triangles,
            measured.views.len(),
            derived.display()
        );
        Ok(Some(derived))
    }

    fn run(
        task: &asset_preparation::TaskContext,
        project: &Path,
        mesh: &Path,
        name: &str,
    ) -> Result<(), String> {
        task.set_phase("Reading the mesh");
        let bytes = engine_fs::virtual_fs::read_file(mesh)
            .map_err(|e| format!("{}: {e}", mesh.display()))?;
        let mesh_hash = helio_clade_format::fnv1a64(&bytes);
        let derived = derived_path(project, mesh);
        // The same mesh bytes under a new modification time: the stamp is brought up to date, nothing is made again.
        if let (Some(stamp), Some((mesh_bytes, mesh_modified))) =
            (read_stamp(&derived), mesh_stat(mesh))
        {
            if stamp.of_this_build()
                && stamp.mesh_hash == mesh_hash
                && stamp.read.iter().all(ReadFile::is_unchanged)
                && (stamp.failure.is_some()
                    || stamp.leafless
                    || engine_fs::virtual_fs::exists(&derived).unwrap_or(false))
            {
                let stamp = DerivedStamp {
                    mesh_bytes,
                    mesh_modified,
                    ..stamp
                };
                write_stamp(&derived, &stamp)?;
                return match stamp.failure {
                    Some(reason) => {
                        report_derivation(
                            name,
                            Derivation {
                                failure: Some(&reason),
                                ..Derivation::default()
                            },
                        );
                        Err(reason)
                    }
                    None => Ok(()),
                };
            }
        }
        // As the mesh is drawn, decoded from the bytes just hashed.
        let asset = drawn_mesh(mesh, &bytes);
        let asset =
            asset.ok_or_else(|| format!("{}: not a mesh this build reads", mesh.display()))?;
        drop(bytes);
        let data = MeshData {
            vertices: &asset.geometry.vertices,
            indices: &asset.geometry.indices,
            sections: &asset.sections,
            slots: &asset.material_slots,
        };
        match derive_and_store(
            Some(task),
            project,
            mesh,
            name,
            &data,
            mesh_hash,
            &Gate::plan(),
        ) {
            // A cancelled job is not a failed one: it runs again when asked.
            Err(_) if task.is_cancelled() => Ok(()),
            outcome => outcome.map(|_| ()),
        }
    }

    /// Queues the derivation of `source` on the preparation thread, when it is [`SourceState::Missing`]:
    /// the mesh grouped into an instanced source, cooked, and held to the fidelity gate
    /// ([`derive_and_store`]). `None` for any other state. When the ticket answers, ask [`source_for`]
    /// again: [`SourceState::Ready`] is prepared and loaded like an authored source, and its cooked plant
    /// is already stored; [`SourceState::Leafless`] has no Clade.
    ///
    /// A failed derivation is not queued again this session (the queue remembers the key) nor in the next
    /// (the stamp); it is tried again when the mesh, the derivation or the cook changes.
    pub fn derive(project: &Path, source: &PlantSourceFor) -> Option<asset_preparation::Ticket> {
        if source.state != SourceState::Missing {
            return None;
        }
        let (bytes, modified) = mesh_stat(&source.mesh).unwrap_or((0, 0));
        let key = format!(
            "clade-derive:{:016x}:{bytes}:{modified}:{DERIVE_REVISION}:{COOK_REVISION}",
            helio_clade_format::fnv1a64(source.path.to_string_lossy().as_bytes())
        );
        let title = format!(
            "Derive Clade source: {}",
            source
                .mesh
                .file_name()
                .map_or_else(|| source.name.clone(), |n| n.to_string_lossy().into_owned())
        );
        let (project, mesh, name) = (
            project.to_path_buf(),
            source.mesh.clone(),
            source.name.clone(),
        );
        let file = mesh.clone();
        let job =
            asset_preparation::Job::new(key, title, move |task| run(task, &project, &mesh, &name));
        Some(asset_preparation::request(
            job.touches(&file).input_bytes(bytes),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plant(hash: u64) -> Clade {
        Clade {
            cook_revision: 7,
            source_hash: hash,
            options_hash: 1,
            ..Clade::default()
        }
    }

    #[test]
    fn a_cooked_plant_is_stored_beside_its_source_and_read_while_current() {
        let dir = std::env::temp_dir().join(format!("clade_store_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("trees")).unwrap();
        let source = dir.join("trees").join("beech.plantsrc");
        let store = Store::of(&source, Some(&dir));
        assert_eq!(store.beside, dir.join("trees").join("beech.clade"));
        assert!(
            store
                .cache
                .as_ref()
                .unwrap()
                .starts_with(dir.join(".pulsar").join("cache").join("clade"))
        );
        let wanted = Wanted {
            cook_revision: 7,
            options_hash: 1,
            source_hash: 99,
        };
        assert!(!store.is_current(wanted));
        let saved = store.save(&plant(99).encode().unwrap()).unwrap();
        assert_eq!(saved, store.beside);
        assert!(store.is_current(wanted));
        // The report and the composed plant sit beside the cooked plant, under the same rules.
        assert_eq!(
            store.report().beside,
            dir.join("trees").join("beech.cladereport")
        );
        assert_eq!(
            store
                .report()
                .cache
                .as_ref()
                .map(|c| c.extension().map(|e| e.to_owned())),
            Some(Some("cladereport".into()))
        );
        assert_eq!(
            store.report().save(b"report").unwrap(),
            store.report().beside
        );
        assert!(
            store.is_current(wanted),
            "a report beside the plant leaves the plant current"
        );
        assert!(store.report().beside.is_file());
        std::fs::remove_file(store.report().beside).unwrap();
        assert_eq!(store.load(wanted), Some(plant(99)));
        // A changed source, cook or options makes it stale.
        assert!(!store.is_current(Wanted {
            source_hash: 98,
            ..wanted
        }));
        assert!(!store.is_current(Wanted {
            cook_revision: 8,
            ..wanted
        }));
        assert!(!store.is_current(Wanted {
            options_hash: 2,
            ..wanted
        }));
        // Rewritten in place: one file.
        store.save(&plant(98).encode().unwrap()).unwrap();
        let files: Vec<_> = std::fs::read_dir(dir.join("trees"))
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name())
            .collect();
        assert_eq!(files, vec![std::ffi::OsString::from("beech.clade")]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("clade_store_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("trees")).unwrap();
        dir
    }

    /// The revisions a stamp of this build carries.
    fn revisions() -> (u32, u32) {
        #[cfg(feature = "prepare")]
        {
            (
                helio_clade_build::source::from_mesh::DERIVE_REVISION,
                helio_clade_build::cook::COOK_REVISION,
            )
        }
        #[cfg(not(feature = "prepare"))]
        {
            (1, 1)
        }
    }

    fn stamp_of(mesh: &Path, failure: Option<&str>) -> DerivedStamp {
        let (mesh_bytes, mesh_modified) = mesh_stat(mesh).unwrap();
        let (derive_revision, cook_revision) = revisions();
        DerivedStamp {
            derive_revision,
            cook_revision,
            mesh_bytes,
            mesh_modified,
            mesh_hash: 7,
            source_hash: 9,
            failure: failure.map(str::to_owned),
            leafless: false,
            second_uv: Vec::new(),
            uncut: Vec::new(),
            read: Vec::new(),
        }
    }

    fn write_stamp(derived: &Path, stamp: &DerivedStamp) {
        std::fs::create_dir_all(derived.parent().unwrap()).unwrap();
        std::fs::write(
            derived.with_extension(DERIVED_STAMP_EXTENSION),
            stamp.encode(),
        )
        .unwrap();
    }

    #[test]
    fn a_derived_source_has_one_name_a_mesh_in_the_clade_cache() {
        let project = Path::new("project");
        let hazel = derived_path(project, &project.join("trees").join("hazel.mesh"));
        assert_eq!(
            hazel,
            derived_path(project, &project.join("trees").join("hazel.mesh"))
        );
        assert_ne!(
            hazel,
            derived_path(project, &project.join("trees").join("alder.mesh"))
        );
        assert!(in_cache(&hazel), "{}", hazel.display());
        assert_eq!(
            hazel.extension().and_then(|e| e.to_str()),
            Some(helio_clade_format::source::EXTENSION)
        );
        assert_eq!(hazel.parent(), Some(cache_folder(project).as_path()));
        // Not the name the cache keeps an authored source's cooked plant under, and an asset folder is no cache.
        let authored = Store::of(&project.join("trees").join("hazel.plantsrc"), Some(project));
        assert_eq!(
            authored.cache.as_ref().and_then(|c| c.parent()),
            hazel.parent()
        );
        assert_ne!(
            authored.cache.as_ref().and_then(|c| c.file_stem()),
            hazel.file_stem()
        );
        assert!(!in_cache(&authored.beside));
        // Its cooked files lie beside it, in the cache.
        assert!(in_cache(
            &Store::of(&hazel, Some(project)).composed().beside
        ));
    }

    #[test]
    fn a_stamp_round_trips_and_anything_else_is_no_stamp() {
        let ok = DerivedStamp {
            derive_revision: 3,
            cook_revision: 4,
            mesh_bytes: 1 << 40,
            mesh_modified: u128::from(u64::MAX) * 3,
            mesh_hash: 0xdead_beef_0000_0001,
            source_hash: 2,
            failure: None,
            leafless: false,
            second_uv: vec!["materials/leaf.material".into()],
            uncut: vec!["materials/leaf.material: it did not load (no such file)".into()],
            read: vec![ReadFile {
                path: "a folder/leaf.png".into(),
                bytes: 12,
                modified: 34,
            }],
        };
        assert_eq!(DerivedStamp::decode(&ok.encode()), Some(ok.clone()));
        let failed = DerivedStamp {
            source_hash: 0,
            failure: Some("outside the floor at 3 of 48 cameras; worst at yaw 45".into()),
            ..ok.clone()
        };
        assert_eq!(DerivedStamp::decode(&failed.encode()), Some(failed.clone()));
        let bare = DerivedStamp {
            source_hash: 0,
            leafless: true,
            ..ok.clone()
        };
        assert_eq!(DerivedStamp::decode(&bare.encode()), Some(bare));
        // A reason is one line, and bounded.
        let long = DerivedStamp {
            failure: Some(format!("first\nsecond {}", "x".repeat(5000))),
            ..ok.clone()
        };
        let text = long.encode();
        assert!(text.len() < MAX_STAMP_BYTES && text.lines().count() == 8);
        assert!(
            DerivedStamp::decode(&text)
                .unwrap()
                .failure
                .unwrap()
                .starts_with("first second x")
        );
        for damaged in [
            "",
            "clade-derived 2\n",
            "clade-derived 1\nrevisions 1\n",
            ok.encode().replace("mesh ", "mash ").as_str(),
            format!("{}more\n", ok.encode()).as_str(),
        ] {
            assert_eq!(DerivedStamp::decode(damaged), None, "{damaged:?}");
        }
    }

    #[test]
    fn a_meshs_source_is_the_one_beside_it_else_the_derived_one_as_its_stamp_says() {
        let dir = scratch("source_for");
        let mesh = dir.join("trees").join("hazel.mesh");
        std::fs::write(&mesh, b"a mesh").unwrap();
        let name = "trees/hazel.mesh (source_for test)";
        // Nothing derived yet.
        let source = source_in(&dir, &mesh, name);
        assert_eq!(
            (source.path.clone(), source.state.clone()),
            (derived_path(&dir, &mesh), SourceState::Missing)
        );
        assert!(source.is_derived() && !source.is_stored());
        // A stamp of the mesh as it is, without its source, is still missing; with it, ready.
        write_stamp(&source.path, &stamp_of(&mesh, None));
        assert_eq!(derived_state(&dir, &mesh), SourceState::Missing);
        std::fs::write(&source.path, b"source").unwrap();
        let ready = source_in(&dir, &mesh, name);
        assert_eq!(ready.state, SourceState::Ready);
        assert!(ready.is_derived() && ready.is_stored());
        assert_eq!(derive_failure(name), None);
        // A failure is carried by the stamp and said again when the source is asked for.
        write_stamp(
            &source.path,
            &stamp_of(&mesh, Some("outside the floor at 2 of 48 cameras")),
        );
        assert_eq!(
            source_in(&dir, &mesh, name).state,
            SourceState::Failed("outside the floor at 2 of 48 cameras".into())
        );
        assert_eq!(
            derive_failure(name).as_deref(),
            Some("outside the floor at 2 of 48 cameras")
        );
        // So does a changed file of its materials, in a build that can derive.
        let leaf = dir.join("leaf.png");
        std::fs::write(&leaf, b"leaf").unwrap();
        let (bytes, modified) = mesh_stat(&leaf).unwrap();
        write_stamp(
            &source.path,
            &DerivedStamp {
                read: vec![ReadFile {
                    path: leaf.clone(),
                    bytes,
                    modified,
                }],
                ..stamp_of(&mesh, None)
            },
        );
        assert_eq!(derived_state(&dir, &mesh), SourceState::Ready);
        std::fs::write(&leaf, b"another leaf").unwrap();
        assert_eq!(
            derived_state(&dir, &mesh),
            if cfg!(feature = "prepare") {
                SourceState::Missing
            } else {
                SourceState::Ready
            }
        );
        write_stamp(&source.path, &stamp_of(&mesh, None));
        // A changed mesh makes either stale.
        std::fs::write(&mesh, b"a larger mesh").unwrap();
        assert_eq!(derived_state(&dir, &mesh), SourceState::Missing);
        // An authored source beside the mesh is the plant's source, whatever was derived.
        let beside = mesh.with_extension(helio_clade_format::source::EXTENSION);
        std::fs::write(&beside, b"authored").unwrap();
        let authored = source_in(&dir, &mesh, name);
        assert!(!authored.is_derived() && authored.is_stored());
        assert_eq!(
            (authored.path, authored.state),
            (beside, SourceState::Authored)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "prepare")]
    #[test]
    fn a_stamp_of_another_derivation_or_cook_is_missing() {
        let dir = scratch("revisions");
        let mesh = dir.join("trees").join("hazel.mesh");
        std::fs::write(&mesh, b"a mesh").unwrap();
        let derived = derived_path(&dir, &mesh);
        let current = stamp_of(&mesh, Some("refused"));
        write_stamp(&derived, &current);
        assert_eq!(
            derived_state(&dir, &mesh),
            SourceState::Failed("refused".into())
        );
        // The cook was changed: the failure is tried again.
        write_stamp(
            &derived,
            &DerivedStamp {
                cook_revision: current.cook_revision + 1,
                ..current.clone()
            },
        );
        assert_eq!(derived_state(&dir, &mesh), SourceState::Missing);
        write_stamp(
            &derived,
            &DerivedStamp {
                derive_revision: current.derive_revision + 1,
                ..current
            },
        );
        assert_eq!(derived_state(&dir, &mesh), SourceState::Missing);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "prepare")]
    mod derived_cooks {
        use super::*;

        use helio_clade_build::cook::{COOK_REVISION, DEFAULT_PIXEL_ERROR, OPTIONS_HASH, Thinning};
        use helio_clade_build::fidelity::{Resolve, View};
        use helio_clade_build::source::from_mesh::Gate;
        use helio_clade_format::source::{MaterialRole, PlantSource};
        use helio_mesh_api::PackedVertex;

        use crate::mesh_cache::{ImportedSurfaceMaterial, MeshMaterialSlot, MeshSection};

        struct Mesh {
            vertices: Vec<PackedVertex>,
            indices: Vec<u32>,
            sections: Vec<MeshSection>,
            slots: Vec<MeshMaterialSlot>,
        }

        /// A solid piece (a tetrahedron, section 0) and `n` copies of one small quad, each turned, scaled and moved
        /// (section 1, seen from both sides and cut out).
        fn plant(n: usize) -> Mesh {
            let at = |position: [f32; 3]| PackedVertex {
                position,
                ..PackedVertex::default()
            };
            let mut vertices = vec![
                at([0.0, 0.0, 0.0]),
                at([4.0, 0.0, 0.0]),
                at([0.0, 4.0, 0.0]),
                at([0.0, 0.0, 4.0]),
            ];
            let mut indices: Vec<u32> = vec![0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];
            for k in 0..n {
                let (s, c) = (0.7 * k as f32).sin_cos();
                let size = 0.5 + 0.05 * k as f32;
                let base = vertices.len() as u32;
                for (x, y) in [(0.0, 0.0), (1.0, 0.0), (1.0, 0.6), (0.0, 0.6)] {
                    vertices.push(at([
                        4.5 + 0.8 * k as f32 + size * (c * x - s * y),
                        1.0 + size * (s * x + c * y),
                        0.4 * k as f32,
                    ]));
                }
                indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
            }
            let leaf = ImportedSurfaceMaterial {
                double_sided: true,
                alpha_cutoff: Some(0.5),
                ..ImportedSurfaceMaterial::default()
            };
            Mesh {
                sections: vec![
                    MeshSection {
                        first_index: 0,
                        index_count: 12,
                        material_slot: 0,
                    },
                    MeshSection {
                        first_index: 12,
                        index_count: indices.len() as u32 - 12,
                        material_slot: 1,
                    },
                ],
                slots: vec![
                    MeshMaterialSlot {
                        name: "bark".into(),
                        ..MeshMaterialSlot::default()
                    },
                    MeshMaterialSlot {
                        name: "leaf".into(),
                        surface: leaf,
                        ..MeshMaterialSlot::default()
                    },
                ],
                vertices,
                indices,
            }
        }

        impl Mesh {
            fn data(&self) -> MeshData<'_> {
                MeshData {
                    vertices: &self.vertices,
                    indices: &self.indices,
                    sections: &self.sections,
                    slots: &self.slots,
                }
            }
        }

        /// A gate small enough for a unit test: two cameras, the plant filling a 128-pixel picture, levels by the
        /// default error and no thinning (a leaf here is several pixels).
        fn gate() -> Gate {
            let views = [20.0f32, 200.0]
                .into_iter()
                .map(|yaw| View {
                    yaw: yaw.to_radians(),
                    pitch: (-25f32).to_radians(),
                    diameter_share: 0.9,
                })
                .collect();
            Gate {
                views,
                resolve: Resolve {
                    height: 128,
                    ss: 2,
                    frames: 4,
                    fov_y: std::f32::consts::FRAC_PI_4,
                },
                pixel_error: DEFAULT_PIXEL_ERROR,
                thinning: Thinning::OFF,
                temporal: false,
            }
        }

        #[test]
        fn a_mesh_of_repeated_leaves_is_derived_cooked_gated_and_stored_with_its_cook() {
            let dir = scratch("derive");
            let mesh = dir.join("trees").join("hazel.mesh");
            std::fs::write(&mesh, b"the mesh file").unwrap();
            let name = "trees/hazel.mesh (derive test)";
            let made = plant(5);
            let derived = derive_and_store(None, &dir, &mesh, name, &made.data(), 11, &gate())
                .unwrap()
                .expect("it has leaves");
            assert_eq!(derived, derived_path(&dir, &mesh));
            let bytes = std::fs::read(&derived).unwrap();
            let source = PlantSource::decode(&bytes).unwrap();
            // One prototype: the tetrahedron, and the leaf kept once and placed five times in it; a material a section.
            assert_eq!(
                (
                    source.prototypes.len(),
                    source.placements.len(),
                    source.drawn_triangles(),
                    source.stored_triangles()
                ),
                (1, 1, 14, 6)
            );
            assert_eq!(
                source
                    .materials
                    .iter()
                    .map(|m| (m.name.as_str(), m.role))
                    .collect::<Vec<_>>(),
                [
                    ("bark", MaterialRole::Solid),
                    ("leaf", MaterialRole::Foliage)
                ]
            );
            // The cooked plant is the preparer's own (its key), so the preparer does not cook it again.
            let store = Store::of(&derived, Some(&dir));
            assert!(store.is_current(Wanted {
                cook_revision: COOK_REVISION,
                options_hash: OPTIONS_HASH,
                source_hash: helio_clade_format::fnv1a64(&bytes)
            }));
            assert!(store.report().beside.is_file());
            let source = source_in(&dir, &mesh, name);
            assert_eq!(source.state, SourceState::Ready);
            assert_eq!(derive_failure(name), None);
            assert!(
                derive(&dir, &source).is_none(),
                "nothing to derive for a ready source"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }

        /// Bark only: no Clade, no failure, and it is said. A leaf material no triangle has does not make leaves.
        #[test]
        fn a_mesh_without_leaves_is_not_made_a_clade_until_it_has_some() {
            let dir = scratch("leafless");
            let mesh = dir.join("trees").join("root.mesh");
            std::fs::write(&mesh, b"the mesh file").unwrap();
            let name = "trees/root.mesh (leafless test)";
            let listed = || {
                LEAFLESS
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .contains(name)
            };
            let leafy = plant(4);
            let mut bare = plant(4);
            bare.slots[1].surface = ImportedSurfaceMaterial::default();
            bare.sections.push(MeshSection {
                first_index: bare.indices.len() as u32,
                index_count: 0,
                material_slot: 2,
            });
            bare.slots.push(leafy.slots[1].clone());
            // An earlier derivation's files go with it.
            let derived = derive_and_store(None, &dir, &mesh, name, &leafy.data(), 11, &gate())
                .unwrap()
                .expect("it has leaves");
            let store = Store::of(&derived, Some(&dir));
            assert!(derived.is_file() && store.beside.is_file() && !listed());
            assert_eq!(
                derive_and_store(None, &dir, &mesh, name, &bare.data(), 12, &gate()),
                Ok(None)
            );
            assert!(!derived.exists() && !store.beside.exists());
            let source = source_in(&dir, &mesh, name);
            assert_eq!(source.state, SourceState::Leafless);
            assert!(source.is_derived() && !source.is_stored());
            assert!(
                listed() && derive_failure(name).is_none(),
                "said, and not as a failure"
            );
            assert!(
                derive(&dir, &source).is_none(),
                "not asked again while nothing changed"
            );
            // Seen from both sides is enough to be a leaf.
            bare.slots[1].surface.double_sided = true;
            derive_and_store(None, &dir, &mesh, name, &bare.data(), 13, &gate())
                .unwrap()
                .expect("it has leaves");
            assert_eq!(source_in(&dir, &mesh, name).state, SourceState::Ready);
            assert!(!listed());
            // An authored source is cooked whatever the mesh is.
            write_stamp(
                &derived,
                &DerivedStamp {
                    leafless: true,
                    ..stamp_of(&mesh, None)
                },
            );
            assert_eq!(source_in(&dir, &mesh, name).state, SourceState::Leafless);
            std::fs::write(
                mesh.with_extension(helio_clade_format::source::EXTENSION),
                b"authored",
            )
            .unwrap();
            assert_eq!(source_in(&dir, &mesh, name).state, SourceState::Authored);
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn a_derived_cook_the_gate_refuses_is_not_stored_and_is_reported() {
            let dir = scratch("refuse");
            let mesh = dir.join("trees").join("alder.mesh");
            std::fs::write(&mesh, b"the mesh file").unwrap();
            let name = "trees/alder.mesh (refuse test)";
            let made = plant(4);
            // An earlier derivation's files, of another mesh content.
            let derived = derive_and_store(None, &dir, &mesh, name, &made.data(), 11, &gate())
                .unwrap()
                .expect("it has leaves");
            let store = Store::of(&derived, Some(&dir));
            std::fs::write(&store.composed().beside, b"composed").unwrap();
            assert!(derived.is_file() && store.beside.is_file());
            // A gate nothing passes (no camera measured).
            let none = Gate {
                views: Vec::new(),
                ..gate()
            };
            let reason =
                derive_and_store(None, &dir, &mesh, name, &made.data(), 12, &none).unwrap_err();
            assert!(
                reason.contains("does not match the mesh")
                    && reason.contains("no camera was measured"),
                "{reason}"
            );
            for gone in [
                &derived,
                &store.beside,
                &store.composed().beside,
                &store.report().beside,
            ] {
                assert!(!gone.exists(), "{} stays", gone.display());
            }
            let source = source_in(&dir, &mesh, name);
            assert_eq!(source.state, SourceState::Failed(reason.clone()));
            assert!(!source.is_stored());
            assert_eq!(derive_failure(name), Some(reason));
            assert!(
                derive(&dir, &source).is_none(),
                "a failure is not queued again while nothing changed"
            );
            // Once it passes, the failure is gone.
            derive_and_store(None, &dir, &mesh, name, &made.data(), 12, &gate()).unwrap();
            assert_eq!(source_in(&dir, &mesh, name).state, SourceState::Ready);
            assert_eq!(derive_failure(name), None);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
