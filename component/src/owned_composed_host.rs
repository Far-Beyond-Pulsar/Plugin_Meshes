//! Owned meshes drawn as composed virtual-geometry instances (`helio_mesh_api::owned_composed`):
//! the meshes' side of a Clade drawn near through virtual geometry
//! (`docs/public/docs/engine-dev/geometry/clade.md`, "As built", M3; `docs/public/docs/engine-dev/geometry/clade-performance.md`, "As built, P6b").
//!
//! ```text
//! holder of mesh `trees/beech_B/beech_B.mesh`
//!   its plant source (`clade_store::source_for`): the `.plantsrc` beside it, else the one derived from the mesh
//!     Missing   editor: derive it (a task on the preparation thread: group, cook, fidelity gate), ask again
//!     Failed    no Clade: the store's error finding stays in the Problems panel
//!   editor: prepare it (asset_preparation: .clade, then .cladevg)      a game: read the stored .cladevg
//!   load the .cladevg (a task) -> VgRuntime::request_asset per prototype
//!   every prototype resident (vg_asset_ready rows) -> placements and part rows for the table
//! ```
//!
//! There is no fallback to the full mesh. While a plant has no resident Clade (deriving, cooking,
//! streaming, or refused by the gate) its row says not ready (`OWNED_GEOMETRY_NOT_READY`), and the
//! owner draws it by its far representation or not at all, never as its mesh.
//!
//! An authored plant's materials map onto the mesh's sections by what they are: a foliage material
//! onto the first section whose material is alpha-tested, a solid one onto the first that is not;
//! several foliage materials (leaves and flowers) onto a section each, in order (`map_materials`). A
//! derived plant has one material a mesh section, in order, so material `i` draws with section `i`.
//! A mesh whose sections offer no match has no Clade (logged).
//!
//! A plant whose cook made a proxy (`ComposedPlant::proxy`: the whole plant as a few clusters) has
//! it asked of the runtime beside the prototypes. The plant is drawn composed as soon as its
//! prototypes are resident; the proxy's slot is published when it is, and until then the row says
//! not ready (`OwnedComposedRow::proxy_asset_slot`) and the owner draws placements at every size.
//!
//! The row also says the fewest clusters the plant can be drawn with ([`LeastClusters`]), found once
//! where the plant is loaded: the owner keeps the plants it draws under what the cull's bins hold.

use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};

use helio_mesh_api::{OWNED_GEOMETRY_NOT_READY, OwnedComposedRow, OwnedPlacement, StaticObjectRow};
use helio_vg_format::composed::ComposedPart;
use helio_vg_stream::{VgRuntime, VgeoBytes};

#[cfg(not(feature = "prepare"))]
use crate::clade_store::Store;
use crate::clade_store::{PlantSourceFor, SourceState};
use crate::clade_vg::ComposedPlant;

/// The fewest clusters a plant puts in the cull's bins: the root clusters of everything it is drawn with
/// (`helio_mesh_api::OwnedComposedRow::placement_clusters` and `proxy_clusters`). 0: not known.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LeastClusters {
    /// As its placements, all of them in view.
    pub placements: u32,
    /// As its proxy.
    pub proxy: u32,
}

impl LeastClusters {
    /// Of `plant`: a prototype's count as its cook recorded it, else counted in its asset. One that
    /// cannot be told leaves the plant's not known (never an underestimate).
    pub fn of(plant: &ComposedPlant) -> Self {
        let roots: Vec<Option<u64>> = plant
            .prototypes
            .iter()
            .map(|p| {
                Some(p.root_clusters)
                    .filter(|&n| n != 0)
                    .or_else(|| root_clusters(&p.vgeo))
                    .map(u64::from)
            })
            .collect();
        let placements: Option<u64> = plant
            .placements
            .iter()
            .map(|p| roots.get(p.prototype as usize).copied().flatten())
            .sum();
        Self {
            placements: placements.map_or(0, |n| u32::try_from(n).unwrap_or(u32::MAX)),
            proxy: plant
                .proxy
                .as_ref()
                .and_then(|p| root_clusters(&p.vgeo))
                .unwrap_or(0),
        }
    }
}

/// The root clusters of a `.vgeo` (`helio_vg_format::GpuCluster::FLAG_ROOT`); `None` for one that does not
/// read or has none.
fn root_clusters(vgeo: &[u8]) -> Option<u32> {
    let reader = helio_vg_build::VgeoReader::parse(vgeo).ok()?;
    let mut roots = 0;
    for page in 0..reader.page_dir.len() as u32 {
        let clusters = reader.page(page).ok()?.clusters().ok()?;
        roots += clusters
            .iter()
            .filter(|c| c.flags & helio_vg_format::GpuCluster::FLAG_ROOT != 0)
            .count() as u32;
    }
    Some(roots).filter(|&n| n != 0)
}

/// A stored plant as the loader hands it over.
#[derive(Clone)]
struct LoadedPlant {
    plant: Arc<ComposedPlant>,
    /// Counted in the loading task: it reads the plant's assets.
    least: LeastClusters,
}

impl LoadedPlant {
    fn of(plant: ComposedPlant) -> Self {
        Self {
            least: LeastClusters::of(&plant),
            plant: Arc::new(plant),
        }
    }
}

/// A loaded composed plant on its way from a task; `None`: no current one is stored.
type Loaded = mpsc::Receiver<Option<LoadedPlant>>;

/// Work on the preparation thread, asked whether it ended (`asset_preparation::Ticket::poll`).
type Pending = Box<dyn FnMut() -> Option<Result<(), String>> + Send>;

enum Stage {
    /// The mesh has no plant source yet: one is being derived from it (`clade_store::derive`).
    Deriving(Pending),
    #[cfg(feature = "prepare")]
    Preparing(asset_preparation::Ticket),
    Loading(Loaded),
    /// Loaded; its prototypes (and its proxy) asked of the runtime. `slots` once every prototype is
    /// resident; `proxy_slot` the proxy's, or `OWNED_GEOMETRY_NOT_READY`.
    Ready {
        plant: Arc<ComposedPlant>,
        least: LeastClusters,
        slots: Option<Vec<u32>>,
        proxy_slot: u32,
        version: Option<u64>,
    },
    /// No Clade (its derivation was refused, no current file, a bad one): nothing is drawn composed,
    /// and nothing of the mesh is drawn in its place.
    Off,
}

/// How a holder reaches the store, the preparation thread and the loader (tests put their own).
#[derive(Clone, Copy)]
struct Hooks {
    /// The plant source of a mesh asset (`clade_store::source_for`).
    source: fn(&str) -> Option<PlantSourceFor>,
    /// Derives a missing source: the work, or `None` where nothing derives (a game).
    derive: fn(&PlantSourceFor) -> Option<Pending>,
    /// Prepares a plant source: the preparation's stage, or `None` where nothing prepares.
    prepare: fn(&Path) -> Option<Stage>,
    /// Loads the stored composed plant of a plant source.
    load: fn(PathBuf) -> Loaded,
}

const IN_PROJECT: Hooks = Hooks {
    source: crate::clade_store::source_for,
    derive: derive_in_project,
    prepare: prepare_in_project,
    load,
};

/// One holder's composed plant.
///
/// The stored composed plant is loaded first and preparation runs only when it is not current: the
/// preparation thread is one queue (atlas bakes, cooks), and a plant whose files are current must not
/// wait behind it. A layer toggled off and on while atlases baked once left its plants waiting behind
/// the bakes with nothing drawn composed (2026-12-11, the A/B suite's re-landing).
pub struct ComposedHolder {
    /// The mesh asset, as the project names it: what the source is asked for again by once derived.
    mesh_asset: String,
    source: PathBuf,
    /// The source was derived from the mesh: material `i` draws with section `i`.
    derived: bool,
    stage: Stage,
    hooks: Hooks,
    /// Taken when used: a source is derived at most once.
    derive: bool,
    /// Taken when used: a plant is prepared at most once, and a second missing load is final.
    prepare: bool,
    /// Whether the plant's proxy was asked of the runtime (the plant has one and its asset reads).
    proxy: bool,
}

/// The editor's derivation of a missing source (`clade_store::derive`: a task on the preparation
/// thread), with a project.
fn derive_in_project(source: &PlantSourceFor) -> Option<Pending> {
    #[cfg(feature = "prepare")]
    {
        let root = engine_state::get_project_path()?;
        let ticket = crate::clade_store::derive(Path::new(&root), source)?;
        Some(Box::new(move || ticket.poll()))
    }
    #[cfg(not(feature = "prepare"))]
    {
        let _ = source;
        None
    }
}

/// The editor's preparation of `source` (`asset_preparation`), with a project.
fn prepare_in_project(source: &Path) -> Option<Stage> {
    #[cfg(feature = "prepare")]
    {
        let root = engine_state::get_project_path()?;
        Some(Stage::Preparing(asset_preparation::prepare_asset(
            Path::new(&root),
            source,
        )))
    }
    #[cfg(not(feature = "prepare"))]
    {
        let _ = source;
        None
    }
}

/// What a holder adds to the table when its plant is drawn composed.
pub struct ComposedRows<'a> {
    pub plant: &'a ComposedPlant,
    pub slots: &'a [u32],
    /// The proxy's asset slot (`OWNED_GEOMETRY_NOT_READY` while it is not resident); `None`: the
    /// plant has no proxy to draw.
    pub proxy_slot: Option<u32>,
    /// The fewest clusters it can be drawn with.
    pub least: LeastClusters,
}

fn load(source: PathBuf) -> Loaded {
    let (tx, rx) = mpsc::channel();
    let name = source
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    helio_tasks::submit(
        helio_tasks::JobSpec::new(format!("Load Clade: {name}")).owner("meshes"),
        move |task| {
            task.set_phase("Reading the composed plant");
            let loaded = (|| {
                let bytes = engine_fs::virtual_fs::read_file(&source).ok()?;
                let project = engine_state::get_project_path();
                let project = project.as_deref().map(Path::new);
                // Where plants are prepared (the editor), current is what the preparer says is current; a
                // game reads what was packaged: its source and virtual-geometry cook.
                #[cfg(feature = "prepare")]
                let stored = crate::clade_prepare::current_composed(project, &source, &bytes)?;
                #[cfg(not(feature = "prepare"))]
                let stored = {
                    let source_hash = helio_clade_format::fnv1a64(&bytes);
                    let current = |b: &[u8]| {
                        ComposedPlant::peek(b).is_some_and(|(hash, _, vg)| {
                            hash == source_hash && vg == helio_vg_build::COOK_REVISION
                        })
                    };
                    Store::of(&source, project).composed().read_where(current)?
                };
                match ComposedPlant::decode(&stored) {
                    Ok(plant) => Some(LoadedPlant::of(plant)),
                    Err(error) => {
                        tracing::warn!("clade: {}: {error}", source.display());
                        None
                    }
                }
            })();
            let _ = tx.send(loaded);
        },
    );
    rx
}

impl ComposedHolder {
    /// The composed plant of the mesh at `mesh_asset`: of the plant source beside it, else of the one
    /// derived from the mesh (`clade_store::source_for`). `None` only without an open project.
    pub fn of(mesh_asset: &str) -> Option<Self> {
        Self::with(mesh_asset, IN_PROJECT)
    }

    fn with(mesh_asset: &str, hooks: Hooks) -> Option<Self> {
        let source = (hooks.source)(mesh_asset)?;
        let mut holder = Self {
            mesh_asset: mesh_asset.to_owned(),
            derived: source.is_derived(),
            source: source.path.clone(),
            stage: Stage::Off,
            hooks,
            derive: true,
            prepare: true,
            proxy: false,
        };
        holder.stage = holder.begin(&source);
        Some(holder)
    }

    /// The stage a source in `source.state` starts at. A stored source is loaded; a missing one is
    /// derived, once; a refused one and a mesh without leaves have no Clade (the store published why).
    fn begin(&mut self, source: &PlantSourceFor) -> Stage {
        match &source.state {
            SourceState::Authored | SourceState::Ready => {
                Stage::Loading((self.hooks.load)(source.path.clone()))
            }
            SourceState::Missing => match std::mem::take(&mut self.derive)
                .then(|| (self.hooks.derive)(source))
                .flatten()
            {
                Some(pending) => Stage::Deriving(pending),
                None => {
                    tracing::warn!(
                        "clade: {} has no plant source and none is derived here; it is not drawn near (its far representation stands in)",
                        self.mesh_asset
                    );
                    Stage::Off
                }
            },
            SourceState::Failed(_) | SourceState::Leafless => Stage::Off,
        }
    }

    /// Which mesh section each of the plant's materials draws with (`scores[s]` a section,
    /// [`section_foliage_score`]), and the overrides that named nothing: a derived plant's by order
    /// ([`derived_sections`]), an authored one's by what they are with the loaded plant's overrides
    /// (of its edit layer) over them ([`map_materials_with`]). `None`: the mesh's sections offer no match.
    pub fn material_sections(
        &self,
        material_foliage: &[bool],
        scores: &[u8],
    ) -> Option<(Vec<usize>, Vec<(u32, u32)>)> {
        if self.derived {
            return derived_sections(material_foliage.len(), scores.len())
                .map(|map| (map, Vec::new()));
        }
        let overrides = match &self.stage {
            Stage::Ready { plant, .. } => plant.section_overrides.as_slice(),
            _ => &[],
        };
        map_materials_with(material_foliage, scores, overrides)
    }

    /// Whether nothing more will come of this plant without a new holder: it has no Clade. A plant
    /// that is deriving, preparing, loading or resident still moves (its assets stream).
    pub fn is_off(&self) -> bool {
        matches!(self.stage, Stage::Off)
    }

    /// Whether a derivation, a preparation or a load runs: only
    /// [`Self::advance`] takes its result.
    pub(crate) fn is_loading(&self) -> bool {
        !matches!(self.stage, Stage::Off | Stage::Ready { .. })
    }

    /// Moves the plant along (derivation, preparation, load, residency). Returns whether what it
    /// adds to the table changed.
    pub fn advance(&mut self, runtime: &VgRuntime) -> bool {
        loop {
            let proxy_asked = self.proxy;
            match &mut self.stage {
                Stage::Deriving(pending) => {
                    // A failure is the store's to say (its finding, its log line): here only what follows.
                    if pending().is_none() {
                        return false;
                    }
                    let Some(source) = (self.hooks.source)(&self.mesh_asset) else {
                        self.stage = Stage::Off;
                        return false;
                    };
                    self.source = source.path.clone();
                    self.derived = source.is_derived();
                    // Still missing (the job was cancelled): `derive` was taken, so this ends at `Off`.
                    self.stage = self.begin(&source);
                }
                #[cfg(feature = "prepare")]
                Stage::Preparing(ticket) => {
                    let Some(outcome) = ticket.poll() else {
                        return false;
                    };
                    if let Err(error) = outcome {
                        tracing::warn!(
                            "clade: {} was not prepared: {error}",
                            self.source.display()
                        );
                    }
                    self.stage = Stage::Loading((self.hooks.load)(self.source.clone()));
                }
                Stage::Loading(rx) => match rx.try_recv() {
                    Ok(Some(LoadedPlant { plant, least })) => {
                        let assets: Result<Vec<_>, _> = plant
                            .prototypes
                            .iter()
                            .map(|prototype| {
                                Ok((prototype.content, VgeoBytes::new(prototype.vgeo.clone())?))
                            })
                            .collect::<Result<_, String>>();
                        match assets {
                            Ok(assets) => {
                                for (content, bytes) in assets {
                                    runtime.request_asset(content, Arc::new(bytes));
                                }
                            }
                            Err(error) => {
                                tracing::warn!(
                                    "clade: {}: a prototype's asset: {error}",
                                    self.source.display()
                                );
                                self.stage = Stage::Off;
                                return false;
                            }
                        }
                        // The proxy is an asset like a prototype's. One that does not read is left out:
                        // the plant then draws as its placements at every size (said once, here).
                        self.proxy = match &plant.proxy {
                            Some(proxy) => match VgeoBytes::new(proxy.vgeo.clone()) {
                                Ok(bytes) => {
                                    runtime.request_asset(proxy.content, Arc::new(bytes));
                                    true
                                }
                                Err(error) => {
                                    tracing::warn!(
                                        "clade: {}: the plant's proxy asset: {error}; it is drawn as its placements at every size",
                                        self.source.display()
                                    );
                                    false
                                }
                            },
                            None => false,
                        };
                        self.stage = Stage::Ready {
                            plant,
                            least,
                            slots: None,
                            proxy_slot: OWNED_GEOMETRY_NOT_READY,
                            version: None,
                        };
                    }
                    Ok(None) | Err(mpsc::TryRecvError::Disconnected) => {
                        match std::mem::take(&mut self.prepare)
                            .then(|| (self.hooks.prepare)(&self.source))
                            .flatten()
                        {
                            Some(stage) => self.stage = stage,
                            None => {
                                tracing::warn!(
                                    "clade: {} has no current composed plant; it is not drawn near (its far representation stands in)",
                                    self.source.display()
                                );
                                self.stage = Stage::Off;
                                return false;
                            }
                        }
                    }
                    Err(mpsc::TryRecvError::Empty) => return false,
                },
                Stage::Ready {
                    plant,
                    slots,
                    proxy_slot,
                    version,
                    ..
                } => {
                    if *version == Some(runtime.asset_ready_version()) {
                        return false;
                    }
                    let (rows, now) = runtime.asset_ready_rows(0);
                    *version = Some(now);
                    let slot_of = |content: u128| {
                        let words = [
                            content as u32,
                            (content >> 32) as u32,
                            (content >> 64) as u32,
                            (content >> 96) as u32,
                        ];
                        rows.iter()
                            .find(|row| {
                                row.content == words
                                    && row.flags & helio_vg_format::VG_ASSET_READY_FLAG_READY != 0
                            })
                            .map(|row| row.asset_slot)
                    };
                    let found: Option<Vec<u32>> = plant
                        .prototypes
                        .iter()
                        .map(|p| slot_of(p.content))
                        .collect();
                    let proxy = plant
                        .proxy
                        .as_ref()
                        .filter(|_| proxy_asked)
                        .and_then(|proxy| slot_of(proxy.content))
                        .unwrap_or(OWNED_GEOMETRY_NOT_READY);
                    let changed = found != *slots || proxy != *proxy_slot;
                    *slots = found;
                    *proxy_slot = proxy;
                    return changed;
                }
                Stage::Off => return false,
            }
        }
    }

    /// The plant and its prototypes' slots once every one is resident.
    pub fn rows(&self) -> Option<ComposedRows<'_>> {
        match &self.stage {
            Stage::Ready {
                plant,
                least,
                slots: Some(slots),
                proxy_slot,
                ..
            } => Some(ComposedRows {
                plant,
                slots,
                proxy_slot: self.proxy.then_some(*proxy_slot),
                least: *least,
            }),
            _ => None,
        }
    }

    /// Stops asking the runtime for the plant's prototypes.
    pub fn release(&self, runtime: &VgRuntime) {
        if let Stage::Ready { plant, .. } = &self.stage {
            for prototype in &plant.prototypes {
                runtime.release_asset(prototype.content);
            }
            if let Some(proxy) = plant.proxy.as_ref().filter(|_| self.proxy) {
                runtime.release_asset(proxy.content);
            }
        }
    }
}

/// How leaf-like a mesh section's material is: alpha-tested counts most, two-sided next.
pub fn section_foliage_score(alpha_tested: bool, two_sided: bool) -> u8 {
    u8::from(alpha_tested) * 2 + u8::from(two_sided)
}

/// Which of a mesh's sections a plant material draws with (`scores[s]` per section,
/// [`section_foliage_score`]): foliage onto the first most leaf-like section, solid onto the first
/// least. Where every section scores the same (a mesh whose leaves are neither cut out nor
/// two-sided) and there are as many sections as materials, the materials take the sections in
/// order. Several foliage materials (leaves and flowers) each keep a section of their own
/// (`separate_foliage_sections`). `None` without sections.
pub fn map_materials(material_foliage: &[bool], scores: &[u8]) -> Option<Vec<usize>> {
    let (lo, hi) = (*scores.iter().min()?, *scores.iter().max()?);
    if lo == hi && scores.len() == material_foliage.len() {
        return Some((0..scores.len()).collect());
    }
    let mut map: Vec<usize> = material_foliage
        .iter()
        .map(|&foliage| {
            scores
                .iter()
                .position(|&s| s == if foliage { hi } else { lo })
        })
        .collect::<Option<_>>()?;
    separate_foliage_sections(&mut map, material_foliage, scores);
    Some(map)
}

/// Gives each of two or more foliage materials of `map` its own section, so that one does not draw
/// with another's colour: of the sections no solid material draws with, as many of the most
/// leaf-like as there are foliage materials, taken in mesh order by the materials in plant order
/// (what a mesh written from its plant holds: a section a material). `map` stands as it is with
/// one foliage material, or where the mesh has too few such sections.
fn separate_foliage_sections(map: &mut [usize], material_foliage: &[bool], scores: &[u8]) {
    let foliage: Vec<usize> = (0..material_foliage.len())
        .filter(|&m| material_foliage[m])
        .collect();
    if foliage.len() < 2 {
        return;
    }
    let solid = |section: usize| {
        map.iter()
            .zip(material_foliage)
            .any(|(&s, &leafy)| !leafy && s == section)
    };
    let mut sections: Vec<usize> = (0..scores.len()).filter(|&s| !solid(s)).collect();
    if sections.len() < foliage.len() {
        return;
    }
    // Stable: of sections that score alike, the earlier in the mesh are taken.
    sections.sort_by_key(|&s| std::cmp::Reverse(scores[s]));
    sections.truncate(foliage.len());
    sections.sort_unstable();
    for (material, section) in foliage.into_iter().zip(sections) {
        map[material] = section;
    }
}

/// Which of a mesh's `sections` sections each of a derived plant's `materials` materials draws with:
/// material `i` with section `i` (`clade_store::PlantSourceFor::is_derived`: a derived source has one
/// material a mesh section, in section order, so nothing is guessed from what a material is). `None`
/// when the plant has no material or more materials than the mesh has sections (not this mesh's).
pub fn derived_sections(materials: usize, sections: usize) -> Option<Vec<usize>> {
    (materials != 0 && materials <= sections).then(|| (0..materials).collect())
}

/// [`map_materials`] with the plant's `(material, section)` overrides over it: an override names the section
/// a material draws with. One that names a material or a section the mesh does not have is skipped (and
/// returned, so the caller can say so); the default stands for it. Without overrides this is [`map_materials`].
pub fn map_materials_with(
    material_foliage: &[bool],
    scores: &[u8],
    overrides: &[(u32, u32)],
) -> Option<(Vec<usize>, Vec<(u32, u32)>)> {
    let mut map = map_materials(material_foliage, scores)?;
    let mut skipped = Vec::new();
    for &(material, section) in overrides {
        match map.get_mut(material as usize) {
            Some(slot) if (section as usize) < scores.len() => *slot = section as usize,
            _ => skipped.push((material, section)),
        }
    }
    Some((map, skipped))
}

/// Appends one holder's composed rows: the section templates its plant's materials draw with
/// (to `sections`), its placements (with their bounds, coarsest error and crown sky, as the cook
/// wrote them: zero where it wrote none, which culls and darkens nothing) and part rows. Returns the holder's
/// [`OwnedComposedRow`]: the placements, and the proxy where the plant has one. A proxy's clusters
/// carry the plant's material indices, as a prototype's do, so it draws with the same sections.
/// `only`: that prototype's placements alone, and no proxy (it is the whole plant). Also returns where
/// each prototype's part rows start.
pub fn lay_out(
    rows: &ComposedRows<'_>,
    only: Option<u32>,
    templates: &[StaticObjectRow],
    material_sections: &[usize],
    sections: &mut Vec<StaticObjectRow>,
    placements: &mut Vec<OwnedPlacement>,
    parts: &mut Vec<ComposedPart>,
) -> (OwnedComposedRow, Vec<u32>) {
    let section_first = sections.len() as u32;
    sections.extend(material_sections.iter().map(|&s| templates[s]));
    let section_count = material_sections.len() as u32;
    let parts_bases: Vec<u32> = rows
        .plant
        .prototypes
        .iter()
        .map(|p| {
            let base = parts.len() as u32;
            parts.extend_from_slice(&p.parts);
            base
        })
        .collect();
    let placement_first = placements.len() as u32;
    let drawn = rows
        .plant
        .placements
        .iter()
        .filter(|p| only.is_none_or(|only| p.prototype == only));
    for (index, placement) in drawn.enumerate() {
        let prototype = placement.prototype as usize;
        placements.push(OwnedPlacement {
            transform: placement.transform,
            asset_slot: rows
                .slots
                .get(prototype)
                .copied()
                .unwrap_or(OWNED_GEOMETRY_NOT_READY),
            section_first,
            section_count,
            parts_base: parts_bases[prototype],
            rank_base: placement.rank_base,
            object_offset: index as u32 * section_count,
            sphere: placement.sphere,
            max_error: placement.max_error,
            sky: placement.sky,
        });
    }
    let mut row = OwnedComposedRow {
        placement_first,
        placement_count: placements.len() as u32 - placement_first,
        placement_clusters: rows.least.placements,
        ..Default::default()
    };
    if let (Some(proxy), Some(slot), None) = (&rows.plant.proxy, rows.proxy_slot, only) {
        row.proxy_asset_slot = slot;
        row.proxy_section_first = section_first;
        row.proxy_section_count = section_count;
        row.proxy_error = proxy.error;
        row.proxy_pixels = proxy.pixels;
        row.proxy_clusters = rows.least.proxy;
        row.proxy_sky = proxy.sky;
    }
    (row, parts_bases)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::atomic::{AtomicUsize, Ordering};

    fn plant() -> Arc<ComposedPlant> {
        Arc::new(ComposedPlant::default())
    }

    fn received(plant: Option<Arc<ComposedPlant>>) -> Loaded {
        let (tx, rx) = mpsc::channel();
        tx.send(plant.map(|plant| LoadedPlant {
            least: LeastClusters::of(&plant),
            plant,
        }))
        .unwrap();
        rx
    }

    fn loaded(plant: Option<Arc<ComposedPlant>>) -> Stage {
        Stage::Loading(received(plant))
    }

    /// Hooks of a holder that is given its stage: only `prepare` may be reached.
    fn given(prepare: fn(&Path) -> Option<Stage>) -> Hooks {
        Hooks {
            source: |_| panic!("a holder with a source asked for it again"),
            derive: |_| panic!("a holder with a source asked for a derivation"),
            prepare,
            load: |_| panic!("a holder given its stage loaded on its own"),
        }
    }

    fn holder(stage: Stage, prepare: fn(&Path) -> Option<Stage>) -> ComposedHolder {
        ComposedHolder {
            mesh_asset: "plant.mesh".into(),
            source: PathBuf::from("plant.plantsrc"),
            derived: false,
            stage,
            hooks: given(prepare),
            derive: true,
            prepare: true,
            proxy: false,
        }
    }

    fn source_of(mesh: &str, state: SourceState) -> PlantSourceFor {
        let path = if state == SourceState::Authored {
            "trees/plant.plantsrc"
        } else {
            ".pulsar/cache/clade/0000000000000001.plantsrc"
        };
        PlantSourceFor {
            path: PathBuf::from(path),
            mesh: PathBuf::from(mesh),
            name: mesh.to_owned(),
            state,
        }
    }

    #[test]
    fn a_plant_loads_until_it_is_ready_or_off() {
        let mut ready = holder(loaded(Some(plant())), |_| None);
        assert!(ready.is_loading(), "its result waits for a frame");
        ready.advance(&VgRuntime::default());
        assert!(
            !ready.is_loading(),
            "ready: the runtime streams it from here"
        );
        assert!(!holder(Stage::Off, |_| None).is_loading());
    }

    /// A mesh with no plant source beside it gets one derived from it, once, on the preparation thread;
    /// while that runs the holder has no rows (so its row says not ready and nothing of the mesh is drawn
    /// near), and when it ends the source is asked for again and loaded like an authored one.
    #[test]
    fn a_mesh_with_no_source_is_derived_once_and_then_loaded() {
        static ASKED: AtomicUsize = AtomicUsize::new(0);
        static DERIVED: AtomicUsize = AtomicUsize::new(0);
        fn source(mesh: &str) -> Option<PlantSourceFor> {
            let first = ASKED.fetch_add(1, Ordering::SeqCst) == 0;
            Some(source_of(
                mesh,
                if first {
                    SourceState::Missing
                } else {
                    SourceState::Ready
                },
            ))
        }
        fn derive(_: &PlantSourceFor) -> Option<Pending> {
            DERIVED.fetch_add(1, Ordering::SeqCst);
            let mut polls = 0;
            Some(Box::new(move || {
                polls += 1;
                (polls > 1).then_some(Ok(()))
            }))
        }
        let hooks = Hooks {
            source,
            derive,
            prepare: |_| panic!("a current plant asked the preparation queue"),
            load: |_| received(Some(plant())),
        };
        let mut holder = ComposedHolder::with("trees/hazel.mesh", hooks).expect("a project");
        assert!(matches!(holder.stage, Stage::Deriving(_)) && holder.derived && !holder.is_off());
        let runtime = VgRuntime::default();
        assert!(!holder.advance(&runtime), "still deriving");
        assert!(
            holder.rows().is_none(),
            "no rows while it derives: the row says not ready"
        );
        assert!(holder.advance(&runtime), "derived, loaded and landed");
        assert!(holder.rows().is_some() && holder.derived);
        assert_eq!(
            (ASKED.load(Ordering::SeqCst), DERIVED.load(Ordering::SeqCst)),
            (2, 1)
        );
    }

    /// A derivation the gate refused leaves the plant with no Clade: no rows, no second derivation, no
    /// preparation. The same when the job ended without a source (cancelled): it is not queued again by
    /// this holder.
    #[test]
    fn a_refused_or_unfinished_derivation_ends_with_no_clade_and_is_not_asked_again() {
        static REFUSED: AtomicUsize = AtomicUsize::new(0);
        static UNFINISHED: AtomicUsize = AtomicUsize::new(0);
        fn refused(mesh: &str) -> Option<PlantSourceFor> {
            let first = REFUSED.fetch_add(1, Ordering::SeqCst) == 0;
            Some(source_of(
                mesh,
                if first {
                    SourceState::Missing
                } else {
                    SourceState::Failed("outside the floor at 3 of 48 cameras".into())
                },
            ))
        }
        fn unfinished(mesh: &str) -> Option<PlantSourceFor> {
            UNFINISHED.fetch_add(1, Ordering::SeqCst);
            Some(source_of(mesh, SourceState::Missing))
        }
        static DERIVED: AtomicUsize = AtomicUsize::new(0);
        fn derive(_: &PlantSourceFor) -> Option<Pending> {
            DERIVED.fetch_add(1, Ordering::SeqCst);
            Some(Box::new(|| Some(Err("refused".into()))))
        }
        let runtime = VgRuntime::default();
        for source in [refused as fn(&str) -> Option<PlantSourceFor>, unfinished] {
            let hooks = Hooks {
                source,
                derive,
                prepare: |_| panic!("no source: nothing to prepare"),
                load: |_| panic!("no source: nothing to load"),
            };
            let mut holder = ComposedHolder::with("trees/alder.mesh", hooks).expect("a project");
            for _ in 0..3 {
                assert!(!holder.advance(&runtime));
            }
            assert!(
                holder.is_off() && holder.rows().is_none(),
                "no Clade, and no mesh in its place"
            );
        }
        assert_eq!(
            DERIVED.load(Ordering::SeqCst),
            2,
            "each holder derived once"
        );
        assert_eq!(
            (
                REFUSED.load(Ordering::SeqCst),
                UNFINISHED.load(Ordering::SeqCst)
            ),
            (2, 2),
            "asked when made and once after the derivation"
        );
    }

    /// A source the store already knows refused, and a missing one where nothing derives (a game), start
    /// with no Clade; an authored or a ready one is loaded without a derivation.
    #[test]
    fn a_holder_starts_by_what_the_store_says_of_its_source() {
        let none: fn(&PlantSourceFor) -> Option<Pending> = |_| None;
        let never: fn(&PlantSourceFor) -> Option<Pending> =
            |_| panic!("a stored or refused source asked for a derivation");
        let with = |source: fn(&str) -> Option<PlantSourceFor>, derive| {
            ComposedHolder::with(
                "trees/aspen.mesh",
                Hooks {
                    source,
                    derive,
                    prepare: |_| None,
                    load: |_| received(Some(plant())),
                },
            )
        };
        let failed = with(
            |mesh| Some(source_of(mesh, SourceState::Failed("refused".into()))),
            never,
        )
        .expect("a project");
        assert!(failed.is_off() && failed.derived);
        let leafless =
            with(|mesh| Some(source_of(mesh, SourceState::Leafless)), never).expect("a project");
        assert!(leafless.is_off() && leafless.rows().is_none());
        let game =
            with(|mesh| Some(source_of(mesh, SourceState::Missing)), none).expect("a project");
        assert!(
            game.is_off(),
            "nothing derives here: no Clade, not the mesh"
        );
        let ready =
            with(|mesh| Some(source_of(mesh, SourceState::Ready)), never).expect("a project");
        assert!(matches!(ready.stage, Stage::Loading(_)) && ready.derived);
        let authored =
            with(|mesh| Some(source_of(mesh, SourceState::Authored)), never).expect("a project");
        assert!(matches!(authored.stage, Stage::Loading(_)) && !authored.derived);
        assert_eq!(authored.source, PathBuf::from("trees/plant.plantsrc"));
        assert!(with(|_| None, never).is_none(), "no project: no holder");
    }

    /// The overrides come with the loaded plant, as in a packaged game.
    #[test]
    fn the_loaded_plants_section_overrides_are_drawn() {
        let (solid, cut) = (
            section_foliage_score(false, false),
            section_foliage_score(true, true),
        );
        let plant = Arc::new(ComposedPlant {
            section_overrides: vec![(0, 2)],
            ..Default::default()
        });
        let mut holder = holder(loaded(Some(plant)), |_| {
            panic!("a current plant asked the preparation queue")
        });
        holder.advance(&VgRuntime::default());
        assert_eq!(
            holder.material_sections(&[false, true], &[solid, cut, solid]),
            Some((vec![2, 1], vec![]))
        );
    }

    /// A derived plant's materials are the mesh's sections in order, whatever each looks like; an
    /// authored plant's are matched by what they are.
    #[test]
    fn a_derived_plant_s_materials_take_the_mesh_s_sections_in_order() {
        let (solid, cut) = (
            section_foliage_score(false, false),
            section_foliage_score(true, true),
        );
        // The mesh's leaves are section 0, its bark section 1; the plant's materials are in that order.
        let (materials, scores) = ([true, false], [cut, solid]);
        let mut holder = holder(Stage::Off, |_| None);
        assert_eq!(
            holder.material_sections(&materials, &scores),
            Some((vec![0, 1], vec![]))
        );
        // By what they are, a plant whose first material is bark would take section 1.
        assert_eq!(
            holder.material_sections(&[false, true], &scores),
            Some((vec![1, 0], vec![]))
        );
        holder.derived = true;
        assert_eq!(
            holder.material_sections(&[false, true], &scores),
            Some((vec![0, 1], vec![])),
            "by order, not by look"
        );
        // Two leaf-like sections and two foliage materials: a section each.
        assert_eq!(
            map_materials(&[true, true, false], &[cut, cut, solid]),
            Some(vec![0, 1, 2])
        );
        assert_eq!(derived_sections(3, 3), Some(vec![0, 1, 2]));
        assert_eq!(
            derived_sections(1, 3),
            Some(vec![0]),
            "a mesh stored without sections is one material"
        );
        assert_eq!(
            (derived_sections(4, 3), derived_sections(0, 3)),
            (None, None),
            "not this mesh's source"
        );
    }

    /// A plant whose stored files are current lands without asking the preparation queue, which may be
    /// busy for minutes (atlas bakes): a layer toggled off and on once waited behind it with nothing
    /// drawn composed (2026-12-11, the A/B suite's re-landing).
    #[test]
    fn a_current_plant_lands_without_waiting_for_preparation() {
        let mut current = holder(loaded(Some(plant())), |_| {
            panic!("a current plant asked the preparation queue")
        });
        current.advance(&VgRuntime::default());
        assert!(current.rows().is_some(), "landed on its first advance");
    }

    /// A plant with nothing current is prepared once, then loaded; still nothing after that, it has no Clade
    /// (its far representation stands in, not its mesh) and is never queued again.
    #[test]
    fn a_missing_plant_is_prepared_once() {
        static ASKED: AtomicUsize = AtomicUsize::new(0);
        let mut prepared = holder(loaded(None), |_| {
            ASKED.fetch_add(1, Ordering::SeqCst);
            Some(loaded(Some(plant())))
        });
        prepared.advance(&VgRuntime::default());
        assert!(prepared.rows().is_some(), "prepared, then loaded");
        let mut missing = holder(loaded(None), |_| {
            ASKED.fetch_add(1, Ordering::SeqCst);
            Some(loaded(None))
        });
        for _ in 0..3 {
            missing.advance(&VgRuntime::default());
        }
        assert!(
            missing.rows().is_none() && matches!(missing.stage, Stage::Off),
            "no Clade, and never queued again"
        );
        assert_eq!(ASKED.load(Ordering::SeqCst), 2, "each holder asked once");
    }

    /// The rows a plant of two placements of one prototype lays out, with `proxy_slot` as the
    /// holder would hand it.
    fn laid_out(
        plant: &ComposedPlant,
        proxy_slot: Option<u32>,
    ) -> (OwnedComposedRow, Vec<StaticObjectRow>, Vec<OwnedPlacement>) {
        let rows = ComposedRows {
            plant,
            slots: &[7],
            proxy_slot,
            least: LeastClusters {
                placements: 10,
                proxy: 3,
            },
        };
        let templates: [StaticObjectRow; 3] = [bytemuck::Zeroable::zeroed(); 3];
        // An earlier holder's rows, so the firsts are not zero.
        let mut sections = vec![templates[0]; 5];
        let mut placements = vec![OwnedPlacement::default(); 4];
        let mut parts = Vec::new();
        let (row, _) = lay_out(
            &rows,
            None,
            &templates,
            &[2, 0],
            &mut sections,
            &mut placements,
            &mut parts,
        );
        (row, sections, placements)
    }

    fn two_placements() -> ComposedPlant {
        use crate::clade_vg::{ComposedPlacement, PrototypeAsset};
        ComposedPlant {
            material_foliage: vec![false, true],
            prototypes: vec![PrototypeAsset::default()],
            placements: vec![
                ComposedPlacement {
                    prototype: 0,
                    sphere: [1.0, 2.0, 3.0, 0.5],
                    max_error: 0.04,
                    sky: 0x0102_0380,
                    rank_base: 0,
                    ..Default::default()
                },
                ComposedPlacement {
                    prototype: 0,
                    rank_base: 9,
                    ..Default::default()
                },
            ],
            ..Default::default()
        }
    }

    /// One prototype alone: its placements packed with their own object rows, no proxy, and every
    /// prototype's part rows still there (the bases a highlight names).
    #[test]
    fn one_prototype_can_be_laid_out_alone() {
        use crate::clade_vg::{ComposedPlacement, PlantProxy, PrototypeAsset};
        let placed = |prototype, rank_base| ComposedPlacement {
            prototype,
            rank_base,
            ..Default::default()
        };
        let part = |n| PrototypeAsset {
            parts: vec![ComposedPart::default(); n],
            ..Default::default()
        };
        let plant = ComposedPlant {
            material_foliage: vec![false, true],
            prototypes: vec![part(3), part(2)],
            placements: vec![placed(0, 1), placed(1, 2), placed(0, 3), placed(1, 4)],
            proxy: Some(PlantProxy::default()),
            ..Default::default()
        };
        let rows = ComposedRows {
            plant: &plant,
            slots: &[7, 8],
            proxy_slot: Some(9),
            least: LeastClusters::default(),
        };
        let templates: [StaticObjectRow; 2] = [bytemuck::Zeroable::zeroed(); 2];
        let (mut sections, mut placements, mut parts) =
            (Vec::new(), Vec::new(), vec![ComposedPart::default()]);
        let (row, bases) = lay_out(
            &rows,
            Some(1),
            &templates,
            &[0, 1],
            &mut sections,
            &mut placements,
            &mut parts,
        );
        assert_eq!((row.placement_count, row.has_proxy()), (2, false));
        assert_eq!(
            placements
                .iter()
                .map(|p| (p.asset_slot, p.rank_base, p.object_offset))
                .collect::<Vec<_>>(),
            [(8, 2, 0), (8, 4, 2)]
        );
        assert_eq!((bases, parts.len()), (vec![1, 4], 6));
    }

    /// A placement's row carries the bounds, the coarsest error and the crown sky the cook wrote, and
    /// zeros (not known: nothing culled or darkened by them) where it wrote none.
    #[test]
    fn a_placement_s_row_carries_its_bounds_and_error() {
        let plant = two_placements();
        let (row, sections, placements) = laid_out(&plant, None);
        assert_eq!((row.placement_first, row.placement_count), (4, 2));
        assert_eq!(
            (row.placement_clusters, row.proxy_clusters),
            (10, 0),
            "no proxy: no cost for one"
        );
        assert_eq!(sections.len(), 7, "a section a plant material");
        let (a, b) = (&placements[4], &placements[5]);
        assert_eq!((a.sphere, a.max_error), ([1.0, 2.0, 3.0, 0.5], 0.04));
        assert_eq!((b.sphere, b.max_error), ([0.0; 4], 0.0));
        assert_eq!((a.sky, b.sky), (0x0102_0380, 0));
        assert_eq!(
            (
                a.asset_slot,
                a.section_first,
                a.section_count,
                b.rank_base,
                b.object_offset
            ),
            (7, 5, 2, 9, 2)
        );
        assert!(!row.has_proxy(), "no proxy in the plant: none in the row");
    }

    /// The fewest clusters a plant costs are its placements' prototypes' root clusters summed, and its
    /// proxy's. A prototype whose cook recorded none and whose asset does not read leaves the plant's not
    /// known: an owner then draws it far, where an underestimate would let the cull's bins overflow.
    #[test]
    fn a_plant_costs_at_least_the_root_clusters_of_everything_it_places() {
        use crate::clade_vg::{ComposedPlacement, PlantProxy, PrototypeAsset};
        let of = |roots: &[u32], placed: &[u32]| {
            LeastClusters::of(&ComposedPlant {
                prototypes: roots
                    .iter()
                    .map(|&root_clusters| PrototypeAsset {
                        root_clusters,
                        ..Default::default()
                    })
                    .collect(),
                placements: placed
                    .iter()
                    .map(|&prototype| ComposedPlacement {
                        prototype,
                        ..Default::default()
                    })
                    .collect(),
                ..Default::default()
            })
        };
        assert_eq!(
            of(&[4, 7], &[0, 0, 1]),
            LeastClusters {
                placements: 15,
                proxy: 0
            }
        );
        assert_eq!(
            of(&[4, 0], &[0, 0]).placements,
            8,
            "a prototype nothing places costs nothing"
        );
        assert_eq!(
            of(&[4, 0], &[0, 1]).placements,
            0,
            "one of the placed prototypes is not known"
        );
        assert_eq!(
            of(&[4], &[0, 9]).placements,
            0,
            "a placement of no prototype"
        );
        assert_eq!(
            of(&[u32::MAX], &[0, 0]).placements,
            u32::MAX,
            "held at the most, never wrapped"
        );
        let unread = ComposedPlant {
            proxy: Some(PlantProxy {
                vgeo: vec![1, 2, 3],
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(
            LeastClusters::of(&unread).proxy,
            0,
            "a proxy that does not read"
        );
    }

    /// A plant with a proxy publishes it with the plant's sections, its error and its size; its slot
    /// is not ready until the runtime holds it. A proxy the holder could not ask for is left out.
    #[test]
    fn a_plant_s_proxy_is_published_with_its_error_and_size() {
        use crate::clade_vg::PlantProxy;
        let mut plant = two_placements();
        plant.proxy = Some(PlantProxy {
            content: 42,
            error: 0.03,
            pixels: 96.0,
            sky: [0.1, -0.2, 0.0, 0.5],
            ..Default::default()
        });
        let (waiting, ..) = laid_out(&plant, Some(OWNED_GEOMETRY_NOT_READY));
        assert!(waiting.has_proxy());
        assert_eq!(
            waiting.proxy_asset_slot, OWNED_GEOMETRY_NOT_READY,
            "named, not resident"
        );
        let (ready, ..) = laid_out(&plant, Some(31));
        assert_eq!(
            (
                ready.proxy_asset_slot,
                ready.proxy_section_first,
                ready.proxy_section_count
            ),
            (31, 5, 2)
        );
        assert_eq!((ready.proxy_error, ready.proxy_pixels), (0.03, 96.0));
        assert_eq!(ready.proxy_sky, [0.1, -0.2, 0.0, 0.5]);
        assert_eq!(
            (ready.placement_clusters, ready.proxy_clusters),
            (10, 3),
            "what each form costs at the least"
        );
        assert_eq!(
            ready.placement_count, 2,
            "the placements are published beside it"
        );
        let (unread, ..) = laid_out(&plant, None);
        assert!(
            !unread.has_proxy(),
            "a proxy that could not be asked for is not offered"
        );
    }

    /// A loaded plant's proxy is asked of the runtime with its prototypes, and offered as not ready
    /// until it is resident; a proxy whose asset does not read is not offered, and the plant still
    /// lands.
    #[test]
    fn a_proxy_is_offered_once_asked_for_and_left_out_when_it_does_not_read() {
        use crate::clade_vg::PlantProxy;
        let unread = Arc::new(ComposedPlant {
            proxy: Some(PlantProxy {
                content: 42,
                vgeo: vec![1, 2, 3],
                ..Default::default()
            }),
            ..Default::default()
        });
        let mut unread_holder = holder(loaded(Some(unread)), |_| {
            panic!("a current plant asked the preparation queue")
        });
        unread_holder.advance(&VgRuntime::default());
        let rows = unread_holder
            .rows()
            .expect("the plant lands without its proxy");
        assert_eq!(rows.proxy_slot, None);
        let mut none = holder(loaded(Some(plant())), |_| {
            panic!("a current plant asked the preparation queue")
        });
        none.advance(&VgRuntime::default());
        assert_eq!(
            none.rows().expect("landed").proxy_slot,
            None,
            "a plant with no proxy offers none"
        );
    }

    #[test]
    fn plant_materials_map_onto_the_most_and_least_leaf_like_sections() {
        let (solid, cut, two_sided) = (
            section_foliage_score(false, false),
            section_foliage_score(true, true),
            section_foliage_score(false, true),
        );
        assert_eq!(
            map_materials(&[false, true], &[solid, cut]),
            Some(vec![0, 1])
        );
        assert_eq!(
            map_materials(&[true, false], &[solid, cut]),
            Some(vec![1, 0])
        );
        // Leaves only two-sided still find their section.
        assert_eq!(
            map_materials(&[true, false], &[solid, two_sided]),
            Some(vec![1, 0])
        );
        // Sections alike: by order when the counts agree.
        assert_eq!(
            map_materials(&[false, true], &[solid, solid]),
            Some(vec![0, 1])
        );
        assert_eq!(map_materials(&[true], &[]), None);
    }

    /// A plant with leaves and flowers (heather: bark, leaf, flower) keeps each one's own section
    /// (Plugin_Meshes#115: both once drew with the leaves' and the flowers lost their colour).
    #[test]
    fn leaf_and_flower_materials_keep_their_own_sections() {
        let (solid, cut, two_sided) = (
            section_foliage_score(false, false),
            section_foliage_score(true, true),
            section_foliage_score(false, true),
        );
        let heather = [false, true, true];
        // As the generator writes its mesh.
        assert_eq!(
            map_materials(&heather, &[solid, two_sided, two_sided]),
            Some(vec![0, 1, 2])
        );
        // A cut-out leaf material assigned on the mesh does not take the flowers with it, whether the
        // flowers are two-sided or solid petals; nor does two-sided bark.
        assert_eq!(
            map_materials(&heather, &[solid, cut, two_sided]),
            Some(vec![0, 1, 2])
        );
        assert_eq!(
            map_materials(&heather, &[solid, cut, solid]),
            Some(vec![0, 1, 2])
        );
        assert_eq!(
            map_materials(&heather, &[two_sided, cut, two_sided]),
            Some(vec![0, 1, 2])
        );
        // Sections in another order than bark, leaf, flower: the foliage keeps mesh order.
        assert_eq!(
            map_materials(&heather, &[two_sided, two_sided, solid]),
            Some(vec![2, 0, 1])
        );
        // The most leaf-like sections are the ones taken.
        assert_eq!(
            map_materials(&heather, &[solid, two_sided, cut, cut]),
            Some(vec![0, 2, 3])
        );
        // Flowers only, no solid material.
        assert_eq!(
            map_materials(&[true, true], &[cut, two_sided]),
            Some(vec![0, 1])
        );
        // One leaf section for two foliage materials: both draw with it, as before.
        assert_eq!(map_materials(&heather, &[solid, cut]), Some(vec![0, 1, 1]));
        // One foliage material is mapped as before, however many sections look like leaves.
        assert_eq!(
            map_materials(&[false, true], &[solid, two_sided, two_sided]),
            Some(vec![0, 1])
        );
    }

    #[test]
    fn a_section_override_names_the_section_a_material_draws_with() {
        let (solid, cut) = (
            section_foliage_score(false, false),
            section_foliage_score(true, true),
        );
        let scores = [solid, cut, solid];
        // No overrides: the default mapping, nothing skipped.
        assert_eq!(
            map_materials_with(&[false, true], &scores, &[]),
            Some((map_materials(&[false, true], &scores).unwrap(), vec![]))
        );
        // Material 0 (bark) moved to section 2, the leaf material left alone.
        assert_eq!(
            map_materials_with(&[false, true], &scores, &[(0, 2)]),
            Some((vec![2, 1], vec![]))
        );
        // A material or a section the mesh does not have is skipped and reported, the default stands.
        assert_eq!(
            map_materials_with(&[false, true], &scores, &[(5, 0), (1, 9), (0, 2)]),
            Some((vec![2, 1], vec![(5, 0), (1, 9)]))
        );
        assert_eq!(
            map_materials_with(&[true], &[], &[(0, 0)]),
            None,
            "a mesh without sections stays undrawn"
        );
    }
}
