//! Owned meshes drawn as composed virtual-geometry instances (`helio_mesh_api::owned_composed`):
//! the meshes' side of a Clade drawn near through virtual geometry
//! (`.agents/CLADE_PLAN.md`, "As built", M3).
//!
//! ```text
//! holder of mesh `trees/beech_B/beech_B.mesh`
//!   its plant source `trees/beech_B/beech_B.plantsrc` beside it?   (none: an ordinary owned mesh)
//!   editor: prepare it (asset_preparation: .clade, then .cladevg)      a game: read the stored .cladevg
//!   load the .cladevg (a task) -> VgRuntime::request_asset per prototype
//!   every prototype resident (vg_asset_ready rows) -> placements and part rows for the table
//! ```
//!
//! The plant's materials map onto the mesh's sections by what they are: a foliage material onto
//! the first section whose material is alpha-tested, a solid one onto the first that is not. A
//! mesh whose sections offer no match is drawn as one instance, as before (logged once).

use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc};

use helio_mesh_api::{OwnedComposedRow, OwnedPlacement, StaticObjectRow, OWNED_GEOMETRY_NOT_READY};
use helio_vg_format::composed::ComposedPart;
use helio_vg_stream::{VgRuntime, VgeoBytes};

#[cfg(not(feature = "prepare"))]
use crate::clade_store::Store;
use crate::clade_vg::ComposedPlant;

/// The plant source beside `mesh_asset` (project-relative), if there is one.
pub fn plant_source_of(mesh_asset: &str) -> Option<PathBuf> {
    let root = engine_state::get_project_path()?;
    let mesh = PathBuf::from(crate::components::mesh_source(&root, mesh_asset));
    let source = mesh.with_extension(helio_clade_format::source::EXTENSION);
    engine_fs::virtual_fs::exists(&source).unwrap_or(false).then_some(source)
}

enum Stage {
    #[cfg(feature = "prepare")]
    Preparing(asset_preparation::Ticket),
    Loading(mpsc::Receiver<Option<Arc<ComposedPlant>>>),
    /// Loaded; its prototypes asked of the runtime. `slots` once every one is resident.
    Ready { plant: Arc<ComposedPlant>, slots: Option<Vec<u32>>, version: Option<u64> },
    /// Nothing to draw composed (no current file, a bad one, no section match): drawn as before.
    Off,
}

/// Prepares a plant source: the preparation's stage, or `None` where nothing prepares.
type Prepare = fn(&Path) -> Option<Stage>;

/// One holder's composed plant.
///
/// The stored composed plant is loaded first and preparation runs only when it is not current: the
/// preparation thread is one queue (atlas bakes, cooks), and a plant whose files are current must not
/// wait behind it. A layer toggled off and on while atlases baked once left its plants waiting behind
/// the bakes with nothing drawn composed (2026-12-11, the A/B suite's re-landing).
pub struct ComposedHolder {
    source: PathBuf,
    stage: Stage,
    /// Taken when used: a plant is prepared at most once, and a second missing load is final.
    prepare: Option<Prepare>,
    /// The plant's material overrides of the mesh section a material draws with (`<name>.plantedit`, `(material,
    /// section)`), read when the holder is made: applied when the rows are laid out, with no recook (the cooked
    /// plant does not know the mesh's sections). A game reads none (it has no editor layer).
    section_overrides: Vec<(u32, u32)>,
}

/// The editor's preparation of `source` (`asset_preparation`), with a project.
fn prepare_in_project(source: &Path) -> Option<Stage> {
    #[cfg(feature = "prepare")]
    {
        let root = engine_state::get_project_path()?;
        Some(Stage::Preparing(asset_preparation::prepare_asset(Path::new(&root), source)))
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
}

fn load(source: PathBuf) -> mpsc::Receiver<Option<Arc<ComposedPlant>>> {
    let (tx, rx) = mpsc::channel();
    let name = source.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    helio_tasks::submit(helio_tasks::JobSpec::new(format!("Load Clade: {name}")).owner("meshes"), move |task| {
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
                    ComposedPlant::peek(b).is_some_and(|(hash, _, vg)| hash == source_hash && vg == helio_vg_build::COOK_REVISION)
                };
                Store::of(&source, project).composed().read_where(current)?
            };
            match ComposedPlant::decode(&stored) {
                Ok(plant) => Some(Arc::new(plant)),
                Err(error) => {
                    tracing::warn!("clade: {}: {error}", source.display());
                    None
                }
            }
        })();
        let _ = tx.send(loaded);
    });
    rx
}

impl ComposedHolder {
    /// The composed plant of the mesh at `mesh_asset`, if a plant source lies beside it.
    pub fn of(mesh_asset: &str) -> Option<Self> {
        let source = plant_source_of(mesh_asset)?;
        let stage = Stage::Loading(load(source.clone()));
        let section_overrides = section_overrides_of(&source);
        Some(Self { source, stage, prepare: Some(prepare_in_project), section_overrides })
    }

    /// The plant's section overrides: `(material, section)`, to hand to [`map_materials_with`].
    pub fn section_overrides(&self) -> &[(u32, u32)] {
        &self.section_overrides
    }

    /// Moves the plant along (preparation, load, residency). Returns whether what it adds to
    /// the table changed.
    pub fn advance(&mut self, runtime: &VgRuntime) -> bool {
        loop {
            match &mut self.stage {
                #[cfg(feature = "prepare")]
                Stage::Preparing(ticket) => {
                    let Some(outcome) = ticket.poll() else { return false };
                    if let Err(error) = outcome {
                        tracing::warn!("clade: {} was not prepared: {error}", self.source.display());
                    }
                    self.stage = Stage::Loading(load(self.source.clone()));
                }
                Stage::Loading(rx) => match rx.try_recv() {
                    Ok(Some(plant)) => {
                        for prototype in &plant.prototypes {
                            match VgeoBytes::new(prototype.vgeo.clone()) {
                                Ok(bytes) => runtime.request_asset(prototype.content, Arc::new(bytes)),
                                Err(error) => {
                                    tracing::warn!("clade: {}: a prototype's asset: {error}", self.source.display());
                                    self.stage = Stage::Off;
                                    return false;
                                }
                            }
                        }
                        self.stage = Stage::Ready { plant, slots: None, version: None };
                    }
                    Ok(None) | Err(mpsc::TryRecvError::Disconnected) => {
                        match self.prepare.take().and_then(|prepare| prepare(&self.source)) {
                            Some(stage) => self.stage = stage,
                            None => {
                                tracing::warn!("clade: {} has no current composed plant; it is drawn as its mesh", self.source.display());
                                self.stage = Stage::Off;
                                return false;
                            }
                        }
                    }
                    Err(mpsc::TryRecvError::Empty) => return false,
                },
                Stage::Ready { plant, slots, version } => {
                    let (rows, now) = runtime.asset_ready_rows(0);
                    if *version == Some(now) {
                        return false;
                    }
                    *version = Some(now);
                    let found: Option<Vec<u32>> = plant
                        .prototypes
                        .iter()
                        .map(|p| {
                            let words = [p.content as u32, (p.content >> 32) as u32, (p.content >> 64) as u32, (p.content >> 96) as u32];
                            rows.iter()
                                .find(|row| row.content == words && row.flags & helio_vg_format::VG_ASSET_READY_FLAG_READY != 0)
                                .map(|row| row.asset_slot)
                        })
                        .collect();
                    let changed = found != *slots;
                    *slots = found;
                    return changed;
                }
                Stage::Off => return false,
            }
        }
    }

    /// The plant and its prototypes' slots once every one is resident.
    pub fn rows(&self) -> Option<ComposedRows<'_>> {
        match &self.stage {
            Stage::Ready { plant, slots: Some(slots), .. } => Some(ComposedRows { plant, slots }),
            _ => None,
        }
    }

    /// Stops asking the runtime for the plant's prototypes.
    pub fn release(&self, runtime: &VgRuntime) {
        if let Stage::Ready { plant, .. } = &self.stage {
            for prototype in &plant.prototypes {
                runtime.release_asset(prototype.content);
            }
        }
    }
}

/// The section overrides of the layer beside `source`: where plants are prepared (the editor) its
/// `<name>.plantedit`, else none. A layer that cannot be read applies none (the preparer reports it).
fn section_overrides_of(source: &Path) -> Vec<(u32, u32)> {
    #[cfg(feature = "prepare")]
    {
        crate::clade_prepare::layer_of(source).map(|l| l.section_overrides()).unwrap_or_default()
    }
    #[cfg(not(feature = "prepare"))]
    {
        let _ = source;
        Vec::new()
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
/// order. `None` without sections.
pub fn map_materials(material_foliage: &[bool], scores: &[u8]) -> Option<Vec<usize>> {
    let (lo, hi) = (*scores.iter().min()?, *scores.iter().max()?);
    if lo == hi && scores.len() == material_foliage.len() {
        return Some((0..scores.len()).collect());
    }
    material_foliage
        .iter()
        .map(|&foliage| scores.iter().position(|&s| s == if foliage { hi } else { lo }))
        .collect()
}

/// [`map_materials`] with the plant's `(material, section)` overrides over it: an override names the section
/// a material draws with. One that names a material or a section the mesh does not have is skipped (and
/// returned, so the caller can say so); the default stands for it. Without overrides this is [`map_materials`].
pub fn map_materials_with(material_foliage: &[bool], scores: &[u8], overrides: &[(u32, u32)]) -> Option<(Vec<usize>, Vec<(u32, u32)>)> {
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
/// (to `sections`), its placements and part rows. Returns the holder's [`OwnedComposedRow`].
pub fn lay_out(
    rows: &ComposedRows<'_>,
    templates: &[StaticObjectRow],
    material_sections: &[usize],
    sections: &mut Vec<StaticObjectRow>,
    placements: &mut Vec<OwnedPlacement>,
    parts: &mut Vec<ComposedPart>,
) -> OwnedComposedRow {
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
    for (index, placement) in rows.plant.placements.iter().enumerate() {
        let prototype = placement.prototype as usize;
        placements.push(OwnedPlacement {
            transform: placement.transform,
            asset_slot: rows.slots.get(prototype).copied().unwrap_or(OWNED_GEOMETRY_NOT_READY),
            section_first,
            section_count,
            parts_base: parts_bases[prototype],
            rank_base: placement.rank_base,
            object_offset: index as u32 * section_count,
            _pad: [0; 2],
        });
    }
    OwnedComposedRow {
        placement_first,
        placement_count: rows.plant.placements.len() as u32,
        object_rows: rows.plant.placements.len() as u32 * section_count,
        _pad: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::atomic::{AtomicUsize, Ordering};

    fn plant() -> Arc<ComposedPlant> {
        Arc::new(ComposedPlant { source_hash: 0, clade_cook: 0, vg_cook: 0, material_foliage: Vec::new(), prototypes: Vec::new(), placements: Vec::new() })
    }

    fn loaded(plant: Option<Arc<ComposedPlant>>) -> Stage {
        let (tx, rx) = mpsc::channel();
        tx.send(plant).unwrap();
        Stage::Loading(rx)
    }

    fn holder(stage: Stage, prepare: Prepare) -> ComposedHolder {
        ComposedHolder { source: PathBuf::from("plant.plantsrc"), stage, prepare: Some(prepare), section_overrides: Vec::new() }
    }

    /// A plant whose stored files are current lands without asking the preparation queue, which may be
    /// busy for minutes (atlas bakes): a layer toggled off and on once waited behind it with nothing
    /// drawn composed (2026-12-11, the A/B suite's re-landing).
    #[test]
    fn a_current_plant_lands_without_waiting_for_preparation() {
        let mut current = holder(loaded(Some(plant())), |_| panic!("a current plant asked the preparation queue"));
        current.advance(&VgRuntime::default());
        assert!(current.rows().is_some(), "landed on its first advance");
    }

    /// A plant with nothing current is prepared once, then loaded; still nothing after that, it is drawn as
    /// its mesh and never queued again.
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
        assert!(missing.rows().is_none() && matches!(missing.stage, Stage::Off), "drawn as its mesh");
        assert_eq!(ASKED.load(Ordering::SeqCst), 2, "each holder asked once");
    }

    #[test]
    fn plant_materials_map_onto_the_most_and_least_leaf_like_sections() {
        let (solid, cut, two_sided) = (section_foliage_score(false, false), section_foliage_score(true, true), section_foliage_score(false, true));
        assert_eq!(map_materials(&[false, true], &[solid, cut]), Some(vec![0, 1]));
        assert_eq!(map_materials(&[true, false], &[solid, cut]), Some(vec![1, 0]));
        // Leaves only two-sided still find their section.
        assert_eq!(map_materials(&[true, false], &[solid, two_sided]), Some(vec![1, 0]));
        // Sections alike: by order when the counts agree.
        assert_eq!(map_materials(&[false, true], &[solid, solid]), Some(vec![0, 1]));
        assert_eq!(map_materials(&[true], &[]), None);
    }

    #[test]
    fn a_section_override_names_the_section_a_material_draws_with() {
        let (solid, cut) = (section_foliage_score(false, false), section_foliage_score(true, true));
        let scores = [solid, cut, solid];
        // No overrides: the default mapping, nothing skipped.
        assert_eq!(map_materials_with(&[false, true], &scores, &[]), Some((map_materials(&[false, true], &scores).unwrap(), vec![])));
        // Material 0 (bark) moved to section 2, the leaf material left alone.
        assert_eq!(map_materials_with(&[false, true], &scores, &[(0, 2)]), Some((vec![2, 1], vec![])));
        // A material or a section the mesh does not have is skipped and reported, the default stands.
        assert_eq!(map_materials_with(&[false, true], &scores, &[(5, 0), (1, 9), (0, 2)]), Some((vec![2, 1], vec![(5, 0), (1, 9)])));
        assert_eq!(map_materials_with(&[true], &[], &[(0, 0)]), None, "a mesh without sections stays undrawn");
    }
}
