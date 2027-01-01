//! Preparing a plant's Clade (`docs/public/docs/engine-dev/geometry/clade.md`, section 3.2): the editor's and the
//! packager's side, never a game's.
//!
//! ```text
//! preparation thread (asset_preparation)
//!   check    is the `.clade` beside the `.plantsrc` current (cook revision, options, source hash)?
//!   cook     bark split into its pieces, every piece's geometry levels (helio_clade_build)
//!   save     beside the source, else the project cache ([`crate::clade_store`]); the cook's report
//!            (every level built or refused, with the numbers) beside it as `<name>.cladereport`
//!   compose  the prototypes' virtual geometry with the hierarchy above the pieces, the plant's
//!            proxy and mean look ([`crate::clade_vg_cook`]) -> `<name>.cladevg`
//!   gate     where that hierarchy fell short (a prototype left with many root clusters, no proxy
//!            within the floor, no mean look): an error finding a failure, source `Clade cook#<path>`
//!   budget   a plant drawing more than `plant_tuning::BUDGET` triangles at its hand-over: a warning
//!            in the same source (it only reports; the plant is saved and drawn as cooked). The count
//!            is kept in the `.cladevg`, so a scan of a current plant reads it and counts nothing
//! ```
//!
//! There is no fallback to the full mesh. Nothing that failed a gate is in the composed plant, so
//! it is saved and drawn within its error; the findings stay until a cook of the plant passes
//! (a current plant republishes its own from the stored file when the project is scanned).
//!
//! The input is an instanced plant source (`.plantsrc`): what the species generator writes and what
//! a USD imported as a plant writes beside its `.mesh` ([`crate::import`], "Plant"): the meshes the
//! file instances, each as one prototype, placed where the file draws them.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use asset_preparation::{Job, TaskContext};
use helio_clade_build::cook::{COOK_REVISION, CookOptions, OPTIONS_HASH, cook_layered};
use helio_clade_build::layer::{self, Layer};
use helio_clade_build::plant_tuning::{BUDGET, hand_over_of};
use helio_clade_build::report::{HierarchyReport, PrototypeHierarchy, ProxyReport, ReportStamp};
use helio_clade_format::source::{EXTENSION, PlantSource};

use crate::clade_job::{Details, Key, Output};
use crate::clade_store::{Store, Wanted};
use crate::clade_vg::ComposedPlant;

/// The files written beside a plant with its `.clade` that nobody opens: the composed plant and the cook's report.
pub const DERIVED: [&str; 2] = [
    crate::clade_vg::EXTENSION,
    helio_clade_build::report::REPORT_EXTENSION,
];

fn wanted(source_bytes: &[u8], layer: &Layer) -> Wanted {
    Wanted {
        cook_revision: COOK_REVISION,
        options_hash: OPTIONS_HASH ^ layer.cook_hash(),
        source_hash: helio_clade_format::fnv1a64(source_bytes),
    }
}

/// The plant's edit layer, `<name>.plantedit` beside the source: empty when there is
/// none. A layer that is there and cannot be read is an error, never a silent cook without its edits.
pub fn layer_of(asset: &Path) -> Result<Layer, String> {
    let path = asset.with_extension(layer::EXTENSION);
    match engine_fs::virtual_fs::read_file(&path) {
        Ok(bytes) => layer::decode(&bytes).map_err(|e| format!("{}: {e}", path.display())),
        Err(_) => Ok(Layer::default()),
    }
}

/// The stored composed plant of the plant source at `asset` (its bytes `source_bytes`), when its
/// `.clade` and its composed file are both current: this preparer's own test, which the holder's load
/// shares (`crate::owned_composed_host`) so a current plant is drawn without queueing for preparation.
pub fn current_composed(
    project: Option<&Path>,
    asset: &Path,
    source_bytes: &[u8],
) -> Option<Vec<u8>> {
    let wanted = wanted(source_bytes, &layer_of(asset).ok()?);
    let store = Store::of(asset, project);
    // The options hash too: a cook stopped between saving the `.clade` and the composed plant leaves one
    // composed for another edit layer.
    let current = |bytes: &[u8]| {
        ComposedPlant::peek(bytes)
            == Some((
                wanted.source_hash,
                COOK_REVISION,
                helio_vg_build::COOK_REVISION,
            ))
            && ComposedPlant::peek_options_hash(bytes) == wanted.options_hash
    };
    store
        .is_current(wanted)
        .then(|| store.composed().read_where(current))
        .flatten()
}

/// Prototype lines of the hierarchy's report a cook writes to its task log (then a count of the rest).
const HIERARCHY_LOG_PROTOTYPES: usize = 64;

/// The findings source of one plant's gate: one a plant source, by its path, so a plant's failures
/// are replaced by its next cook's and cleared when one passes (`docs/public/docs/engine-dev/foundations/problems.md`).
fn gate_source(source: &Path) -> String {
    format!("Clade cook#{}", source.to_string_lossy().replace('\\', "/"))
}

/// The gate's failures as findings (none: the plant's source is cleared). Each is an error under
/// Project, grouped under the plant's name, keyed by what it is about.
fn gate_findings(
    name: &str,
    source: &Path,
    failures: &[helio_clade_build::report::GateFailure],
) -> Vec<pulsar_findings::Finding> {
    use pulsar_findings::{Category, Finding, Severity};
    failures
        .iter()
        .map(|failure| {
            Finding::new(
                format!("clade-gate:{}", failure.key),
                Category::Project,
                Severity::Error,
                format!(
                    "Clade cook of {name} fails the fidelity gate: {}",
                    failure.title
                ),
            )
            .detail(format!("{} Source: {}.", failure.detail, source.display()))
            .subject(name.to_string())
        })
        .collect()
}

/// The warning for a plant that draws `triangles` at its hand-over, when that is over [`BUDGET`].
fn budget_finding(name: &str, source: &Path, triangles: f64) -> Option<pulsar_findings::Finding> {
    use pulsar_findings::{Category, Finding, Severity};
    (triangles > BUDGET).then(|| {
        Finding::new("clade-budget", Category::Project, Severity::Warning, format!("Clade plant {name} draws {triangles:.0} triangles at its hand-over, over the budget of {BUDGET:.0}"))
            .detail(format!("Mean of the hand-over views at the default thinning. Source: {}.", source.display()))
            .subject(name.to_string())
    })
}

/// What a stored composed plant says of its own hierarchy: each prototype's root clusters, whether
/// it has a proxy and a mean look. The levels tried and the gate's runs are in the task log of the
/// cook that made it, not in the file.
fn stored_hierarchy(composed: &ComposedPlant) -> HierarchyReport {
    HierarchyReport {
        prototypes: composed.prototypes.iter().map(|p| PrototypeHierarchy { root_clusters: p.root_clusters, ..PrototypeHierarchy::default() }).collect(),
        proxy: ProxyReport {
            refused: composed.proxy.is_none().then(|| "the cook that made the stored plant made none (cook it again for the gate's numbers)".to_string()),
            ..ProxyReport::default()
        },
        mean_look: composed.mean_look.mean.albedo[3] != 0.0,
    }
}

/// The hand-over triangles of the current stored plant `composed`: what its cook kept in it. A file
/// without the count gets it from `count` once, and is written back with it. `None`: `count` has none.
fn stored_hand_over(
    store: &Store,
    composed: &mut ComposedPlant,
    count: impl FnOnce() -> Option<f64>,
) -> Option<f64> {
    if composed.hand_over.is_none() {
        composed.hand_over = Some(count()?);
        if let Err(error) = store.composed().save(&composed.encode()) {
            tracing::warn!(
                "clade: the hand-over count is not kept, so the next scan counts again ({error})"
            );
        }
    }
    composed.hand_over
}

/// The findings source of one authored source's match against its mesh.
fn match_source(source: &Path) -> String {
    format!(
        "Clade source#{}",
        source.to_string_lossy().replace('\\', "/")
    )
}

/// The key of the match last checked for each source. The preparation queue
/// remembers only jobs that failed, and [`jobs`] is asked on every use of a
/// plant, so without this each use decoded the mesh again.
static CHECKED: Mutex<BTreeMap<PathBuf, String>> = Mutex::new(BTreeMap::new());

fn checked() -> std::sync::MutexGuard<'static, BTreeMap<PathBuf, String>> {
    CHECKED.lock().unwrap_or_else(|poison| poison.into_inner())
}

/// Drop what was found for the source at `asset`: there is nothing to check it against.
fn forget_match(asset: &Path) {
    checked().remove(asset);
    pulsar_findings::publish(&match_source(asset), Vec::new());
}

/// The warning for an authored source that draws another plant than the mesh beside it (`differs`).
fn match_findings(
    name: &str,
    source: &Path,
    differs: Option<String>,
) -> Vec<pulsar_findings::Finding> {
    use pulsar_findings::{Category, Finding, Severity};
    differs
        .into_iter()
        .map(|differs| {
            Finding::new("clade-source-mesh", Category::Project, Severity::Warning, format!("The plant source of {name} does not match its mesh, so its Clade is another plant"))
                .detail(format!(
                    "{differs}. Up close the plant source is drawn, elsewhere the mesh, so the two look different. Export the mesh and the plant source from the same model, or delete the plant source so that one is derived from the mesh. Source: {}.",
                    source.display()
                ))
                .subject(name.to_string())
        })
        .collect()
}

/// The check of the source `bytes` at `asset` against the mesh beside it: none without one, and none
/// while the source and the mesh are as they were last checked.
fn match_job(project: &Path, asset: &Path, bytes: &[u8]) -> Option<Job> {
    let mesh = asset.with_extension("mesh");
    let Ok(meta) = engine_fs::virtual_fs::metadata(&mesh) else {
        forget_match(asset);
        return None;
    };
    let key = format!(
        "clade-match:{:016x}:{:016x}:{}:{}",
        helio_clade_format::fnv1a64(asset.to_string_lossy().as_bytes()),
        helio_clade_format::fnv1a64(bytes),
        meta.size,
        meta.modified_nanos().unwrap_or(0)
    );
    if checked().get(asset) == Some(&key) {
        return None;
    }
    let done = key.clone();
    let name = asset
        .file_stem()
        .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
    let (project, path, bytes) = (project.to_path_buf(), asset.to_path_buf(), bytes.to_vec());
    let input = meta.size + bytes.len() as u64;
    let touched = mesh.clone();
    Some(
        Job::new(key, format!("Check plant source: {name}"), move |_| {
            let source = PlantSource::decode(&bytes).map_err(|e| {
                forget_match(&path);
                format!("{}: {e}", path.display())
            })?;
            // A check that cannot be made is logged: it never fails what waits for the plant.
            match crate::clade_store::check_authored(&project, &source, &mesh) {
                Ok(differs) => {
                    if let Some(differs) = &differs {
                        tracing::warn!(
                            "clade: {} does not match its mesh: {differs}",
                            path.display()
                        );
                    }
                    pulsar_findings::publish(
                        &match_source(&path),
                        match_findings(&name, &path, differs),
                    );
                }
                Err(error) => {
                    tracing::warn!(
                        "clade: {} is not checked against its mesh ({error})",
                        path.display()
                    );
                    // A warning about the files as they were no longer holds.
                    pulsar_findings::publish(&match_source(&path), Vec::new());
                }
            }
            checked().insert(path.clone(), done);
            Ok(())
        })
        .touches(&touched)
        .input_bytes(input),
    )
}

/// What the file at `asset` of `project` needs: nothing unless it is an instanced plant source
/// whose cooked Clade is missing or out of date, or has a mesh beside it to be checked against.
pub fn jobs(_task: &TaskContext, project: &Path, asset: &Path) -> Result<Vec<Job>, String> {
    if asset.extension().and_then(|e| e.to_str()) != Some(EXTENSION) {
        return Ok(Vec::new());
    }
    let bytes =
        engine_fs::virtual_fs::read_file(asset).map_err(|e| format!("{}: {e}", asset.display()))?;
    if let Some(stored) = current_composed(Some(project), asset, &bytes) {
        // A current plant keeps the verdict of the cook that made it: the same findings, from
        // what the stored file holds, so a plant that fell short stays in the Problems panel
        // across editor runs until a cook of it passes.
        if let Ok(mut composed) = ComposedPlant::decode(&stored) {
            let name = asset
                .file_stem()
                .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
            let mut findings = gate_findings(&name, asset, &stored_hierarchy(&composed).failures());
            // Counting needs the pieces: with no count kept and no `.clade` that reads, the gate's findings only.
            let store = Store::of(asset, Some(project));
            let count = || {
                layer_of(asset)
                    .ok()
                    .and_then(|layer| store.load(wanted(&bytes, &layer)))
                    .map(|plant| hand_over_of(&plant))
            };
            let triangles = stored_hand_over(&store, &mut composed, count);
            findings
                .extend(triangles.and_then(|triangles| budget_finding(&name, asset, triangles)));
            pulsar_findings::publish(&gate_source(asset), findings);
        }
        return Ok(match_job(project, asset, &bytes).into_iter().collect());
    }
    let check = match_job(project, asset, &bytes);
    Ok([cook_job(project, asset, bytes, false)?]
        .into_iter()
        .chain(check)
        .collect())
}

/// The key of the preparation job that cooks the source `wanted` describes (`asset_preparation::job_state`).
fn key_of(wanted: Wanted) -> String {
    format!(
        "clade:{:016x}:{COOK_REVISION}:{:016x}:{}",
        wanted.source_hash,
        wanted.options_hash,
        helio_vg_build::COOK_REVISION
    )
}

/// [`key_of`] the plant source at `asset` as it and its edit layer are now. Reads both: never on the UI thread.
pub fn job_key(asset: &Path) -> Result<String, String> {
    let bytes =
        engine_fs::virtual_fs::read_file(asset).map_err(|e| format!("{}: {e}", asset.display()))?;
    Ok(key_of(wanted(&bytes, &layer_of(asset)?)))
}

/// The findings source of one plant's failed build, by its source's path.
fn build_source(source: &Path) -> String {
    format!(
        "Clade build#{}",
        source.to_string_lossy().replace('\\', "/")
    )
}

/// What a build of the plant at `source` that ended with `outcome` says in the Problems panel: an error while the
/// last one failed, nothing once one succeeds.
fn publish_build(name: &str, source: &Path, outcome: &Result<(), String>) {
    use pulsar_findings::{Category, Finding, Severity};
    let findings = outcome.as_ref().err().map(|error| {
        Finding::new(
            "clade-build",
            Category::Project,
            Severity::Error,
            format!("The Clade of {name} failed to build"),
        )
        .detail(format!("{error}. Source: {}.", source.display()))
        .subject(name.to_string())
    });
    pulsar_findings::publish(&build_source(source), findings.into_iter().collect());
}

/// Cooks the plant source at `asset` again, current or not: what a person asks for in the Clade editor. The
/// stored files stay until the new ones replace them, and an earlier failure is no reason not to try. Reads
/// the source: never on the UI thread.
pub fn rebuild(project: &Path, asset: &Path) -> Result<asset_preparation::Ticket, String> {
    let bytes =
        engine_fs::virtual_fs::read_file(asset).map_err(|e| format!("{}: {e}", asset.display()))?;
    asset_preparation::retry_failed();
    Ok(asset_preparation::request(cook_job(project, asset, bytes, true)?).asked())
}

/// The cook of the source `bytes` at `asset`; `again`: also the levels a current `.clade` already holds.
/// Cancelled, it answers with an error: whoever waits for the plant (packaging) must not go on without it.
fn cook_job(project: &Path, asset: &Path, bytes: Vec<u8>, again: bool) -> Result<Job, String> {
    let layer = layer_of(asset)?;
    let wanted = wanted(&bytes, &layer);
    let store = Store::of(asset, Some(project));
    let composed_store = store.composed();
    let report_store = store.report();
    let name = asset
        .file_stem()
        .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
    let path = asset.to_path_buf();
    let input = bytes.len() as u64;
    let title = if layer.cook_hash() == 0 {
        format!("Prepare Clade: {name}")
    } else {
        format!("Prepare Clade: {name} (edited)")
    };
    let (finding_name, finding_path) = (name.clone(), path.clone());
    let cook = move |task: &TaskContext| -> Result<(), String> {
        task.set_phase("Reading the source");
        let source = PlantSource::decode(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        if task.is_cancelled() {
            return Err("cancelled".into());
        }
        let started = std::time::Instant::now();
        let mut job = Details {
            layer: Some((layer.edits.len(), layer.materials.len())),
            ..Details::default()
        };
        let stored = if again { None } else { store.load(wanted) };
        let (plant, saved, report) = match stored {
            // A stored plant keeps the report it was cooked with: it is not rewritten from a cook that did not run.
            Some(plant) => (plant, None, None),
            None => {
                task.set_phase(format!(
                    "Applying the edit layer ({} placement edits, {} material overrides)",
                    layer.edits.len(),
                    layer.materials.len()
                ));
                task.set_phase("Cooking levels");
                let (plant, report, notes) =
                    cook_layered(&source, wanted.source_hash, &layer, &CookOptions::DEFAULT);
                job.orphans = notes.orphans.iter().map(|e| format!("{e:?}")).collect();
                job.unknown_materials = notes.unknown_materials.clone();
                if !notes.orphans.is_empty() || !notes.unknown_materials.is_empty() {
                    tracing::warn!(
                        "clade: {} edit layer: {} edits found no placement, {} material overrides name no material",
                        path.display(),
                        notes.orphans.len(),
                        notes.unknown_materials.len()
                    );
                }
                if plant.tuning.twig_px > 0.0 {
                    task.info(format!(
                        "twigs are thinned under {} times the twig width setting",
                        plant.tuning.twig_px
                    ));
                }
                if task.is_cancelled() {
                    return Err("cancelled".into());
                }
                task.set_phase("Saving");
                let encoded = plant
                    .encode()
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                let saved = store.save(&encoded)?;
                // The report is a sidecar of the cook: a failure to write it is logged, never the cook's failure.
                let report_bytes = report.encode(ReportStamp::of(&plant));
                match report_store.save(&report_bytes) {
                    Ok(at) => {
                        job.report_written = Some(true);
                        job.outputs.push(Output {
                            kind: "cladereport".into(),
                            path: at.display().to_string(),
                            bytes: report_bytes.len() as u64,
                        });
                    }
                    Err(error) => {
                        job.report_written = Some(false);
                        tracing::warn!(
                            "clade: {} cook report is not written ({error})",
                            path.display()
                        );
                    }
                }
                (plant, Some((saved, encoded.len())), Some(report))
            }
        };
        if task.is_cancelled() {
            return Err("cancelled".into());
        }
        task.set_phase("Building the hierarchy above the pieces (prototypes, proxy, mean look)");
        let (mut composed, hierarchy) =
            crate::clade_vg_cook::cook(&plant).map_err(|e| format!("{}: {e}", path.display()))?;
        composed.section_overrides = layer.section_overrides();
        if task.is_cancelled() {
            return Err("cancelled".into());
        }
        // The gate. Nothing that failed is in the composed plant (a refused level is not written, a
        // proxy outside the floor is not made), so it is saved and drawn within its error; where the
        // hierarchy fell short is an error in the Problems panel until a cook of this plant passes.
        // There is no fallback to the full mesh: the cook has to be fixed.
        let failures = hierarchy.failures();
        for line in hierarchy.lines(HIERARCHY_LOG_PROTOTYPES) {
            if failures.is_empty() {
                task.info(&line)
            } else {
                task.warn(&line)
            }
        }
        job.gate = Some(failures.is_empty());
        job.gate_failures = failures.iter().map(|f| f.title.clone()).collect();
        if !failures.is_empty() {
            tracing::error!(
                "clade: {} fails the fidelity gate: {}",
                path.display(),
                job.gate_failures.join("; ")
            );
        }
        let mut findings = gate_findings(&name, &path, &failures);
        // Over the budget is reported, not a gate failure.
        let triangles = hand_over_of(&plant);
        task.info(format!(
            "{triangles:.0} triangles at the hand-over (budget {BUDGET:.0})"
        ));
        findings.extend(budget_finding(&name, &path, triangles));
        composed.hand_over = Some(triangles);
        pulsar_findings::publish(&gate_source(&path), findings);
        let composed_bytes = composed.encode();
        let composed_saved = composed_store.save(&composed_bytes)?;
        job.key = Some(Key {
            cook_revision: plant.cook_revision,
            source_hash: plant.source_hash,
            options_hash: plant.options_hash,
        });
        if let Some((at, len)) = &saved {
            job.outputs.push(Output {
                kind: "clade".into(),
                path: at.display().to_string(),
                bytes: *len as u64,
            });
        }
        job.outputs.push(Output {
            kind: "cladevg".into(),
            path: composed_saved.display().to_string(),
            bytes: composed_bytes.len() as u64,
        });
        task.set_details(job.to_pairs());
        tracing::info!(
            "clade: {} composed: {} prototypes, {} placements, {} triangles in its assets, {:.1} MB -> {}",
            path.display(),
            composed.prototypes.len(),
            composed.placements.len(),
            composed.prototypes.iter().map(|p| p.triangles).sum::<u64>(),
            composed_bytes.len() as f64 / 1e6,
            composed_saved.display()
        );
        let Some((saved, encoded_len)) = saved else {
            return Ok(());
        };
        let levels = report.as_ref().map_or_else(String::new, |r| {
            let (all, refused) = r.counts();
            format!(
                "; {all} levels built, {refused} refused{}",
                if r.truncated {
                    " (report truncated)"
                } else {
                    ""
                }
            )
        });
        tracing::info!(
            "clade: {} cooked in {:.1} s: {} meshes, {} triangles stored, {:.1} MB -> {}{levels}",
            path.display(),
            started.elapsed().as_secs_f32(),
            plant.meshes.len(),
            plant.stored_triangles(),
            encoded_len as f64 / 1e6,
            saved.display()
        );
        Ok(())
    };
    Ok(Job::new(key_of(wanted), title, move |task| {
        // A cook that panics is a failed one too.
        let outcome = catch_unwind(AssertUnwindSafe(move || cook(task))).unwrap_or_else(|panic| {
            publish_build(
                &finding_name,
                &finding_path,
                &Err("the cook panicked".into()),
            );
            resume_unwind(panic)
        });
        // A cancelled cook says nothing about the plant: what the last one said stays.
        if !(task.is_cancelled() && outcome.is_err()) {
            publish_build(&finding_name, &finding_path, &outcome);
        }
        outcome
    })
    .touches(asset)
    .input_bytes(input))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clade_vg::{PlantProxy, PrototypeAsset};
    use helio_clade_build::report::GateFailure;

    /// A stored plant is current only for the edit layer it was cooked with: a changed `section`
    /// alone, and a composed plant left behind by a stopped cook, both make it stale.
    #[test]
    fn a_changed_edit_layer_makes_the_stored_plant_stale() {
        use helio_clade_build::layer::{MaterialOverride, encode};
        use helio_clade_format::cooked::Clade;

        let dir = std::env::temp_dir().join(format!("clade_layer_current_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("plant.plantsrc");
        let bytes = b"source".to_vec();
        let layer = |section| Layer {
            materials: vec![MaterialOverride {
                material: 1,
                section: Some(section),
                ..Default::default()
            }],
            ..Layer::default()
        };
        let write_layer = |l: &Layer| {
            std::fs::write(source.with_extension(layer::EXTENSION), encode(l).unwrap()).unwrap()
        };
        let store = Store::of(&source, None);
        let clade = |options_hash| {
            let plant = Clade {
                cook_revision: COOK_REVISION,
                source_hash: helio_clade_format::fnv1a64(&bytes),
                options_hash,
                tuning: helio_clade_format::thinning::PlantTuning::NONE,
                materials: Vec::new(),
                meshes: Vec::new(),
                prototypes: Vec::new(),
                placements: Vec::new(),
            };
            std::fs::write(&store.beside, plant.encode().unwrap()).unwrap();
        };
        let composed = |options_hash| {
            let plant = ComposedPlant {
                source_hash: helio_clade_format::fnv1a64(&bytes),
                clade_cook: COOK_REVISION,
                vg_cook: helio_vg_build::COOK_REVISION,
                options_hash,
                ..Default::default()
            };
            std::fs::write(store.composed().beside, plant.encode()).unwrap();
        };

        write_layer(&layer(0));
        let first = layer(0).cook_hash();
        assert_ne!(first, 0, "a section override is part of the key");
        assert_ne!(first, layer(1).cook_hash());
        clade(first);
        composed(first);
        assert!(current_composed(None, &source, &bytes).is_some());
        write_layer(&layer(1));
        assert!(
            current_composed(None, &source, &bytes).is_none(),
            "the layer changed"
        );
        // The `.clade` cooked again, the composed plant not yet.
        clade(layer(1).cook_hash());
        assert!(
            current_composed(None, &source, &bytes).is_none(),
            "composed for the old layer"
        );
        composed(layer(1).cook_hash());
        assert!(current_composed(None, &source, &bytes).is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A source and mesh already checked are not checked again, a changed mesh is (also one changed
    /// back), and the warning goes with the mesh.
    #[test]
    fn a_match_is_checked_once_for_the_files_as_they_are() {
        let dir = std::env::temp_dir().join(format!("clade_match_once_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("plant.plantsrc");
        let mesh = source.with_extension("mesh");
        std::fs::write(&mesh, b"one").unwrap();

        let first = match_job(&dir, &source, b"source").expect("never checked");
        checked().insert(source.clone(), first.key.clone());
        assert!(match_job(&dir, &source, b"source").is_none());

        std::fs::write(&mesh, b"another").unwrap();
        let second = match_job(&dir, &source, b"source").expect("the mesh changed");
        checked().insert(source.clone(), second.key);
        assert!(
            match_job(&dir, &source, b"sauce").is_some(),
            "the source changed"
        );

        pulsar_findings::publish(
            &match_source(&source),
            match_findings("plant", &source, Some("differs".into())),
        );
        std::fs::remove_file(&mesh).unwrap();
        assert!(match_job(&dir, &source, b"source").is_none());
        assert!(!pulsar_findings::snapshot().contains_key(&match_source(&source)));
        assert!(!checked().contains_key(&source));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A stored plant without the hand-over count is counted once: the count is kept in its file.
    #[test]
    fn a_stored_plant_is_counted_once() {
        let dir = std::env::temp_dir().join(format!("clade_hand_over_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = Store::of(&dir.join("plant.plantsrc"), None);
        let mut composed = ComposedPlant::default();
        assert_eq!(stored_hand_over(&store, &mut composed, || None), None);
        assert!(!store.composed().beside.exists(), "nothing to keep");
        assert_eq!(
            stored_hand_over(&store, &mut composed, || Some(400_000.0)),
            Some(400_000.0)
        );
        let mut read =
            ComposedPlant::decode(&std::fs::read(&store.composed().beside).unwrap()).unwrap();
        assert_eq!(
            stored_hand_over(&store, &mut read, || panic!("counted again")),
            Some(400_000.0)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A stored plant tells its own verdict: a prototype with many roots, no proxy and no mean look
    /// are the failures a cook of it reported, under the same keys; one that has all three passes.
    #[test]
    fn a_stored_plant_republishes_its_gate() {
        let mut plant = ComposedPlant {
            prototypes: vec![
                PrototypeAsset {
                    root_clusters: 3,
                    ..Default::default()
                },
                PrototypeAsset {
                    root_clusters: 138,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let keys = |p: &ComposedPlant| {
            stored_hierarchy(p)
                .failures()
                .into_iter()
                .map(|f| f.key)
                .collect::<Vec<_>>()
        };
        assert_eq!(keys(&plant), ["prototype-roots:1", "proxy", "mean-look"]);
        plant.prototypes[1].root_clusters = 5;
        plant.proxy = Some(PlantProxy {
            pixels: 40.0,
            ..Default::default()
        });
        plant.mean_look.mean.albedo[3] = 0.2;
        assert!(keys(&plant).is_empty() && stored_hierarchy(&plant).passed());
    }

    /// A failed build is an error of the plant until one succeeds, under a source of its own.
    #[test]
    fn a_failed_build_is_a_finding_until_one_succeeds() {
        let source = Path::new("trees/elm/elm.plantsrc");
        publish_build("elm", source, &Err("no room".into()));
        let found = pulsar_findings::snapshot();
        let finding = &found[&build_source(source)][0];
        assert_eq!(finding.severity, pulsar_findings::Severity::Error);
        assert!(finding.detail.contains("no room"));
        publish_build("elm", source, &Ok(()));
        assert!(!pulsar_findings::snapshot().contains_key(&build_source(source)));
    }

    /// The key asked for is the key the cook's job has.
    #[test]
    fn the_job_key_is_the_cooks() {
        let dir = std::env::temp_dir().join(format!("clade_job_key_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("plant.plantsrc");
        std::fs::write(&source, b"source").unwrap();
        let job = cook_job(&dir, &source, b"source".to_vec(), false).unwrap();
        assert_eq!(job_key(&source).unwrap(), job.key);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Only a count over the budget is reported, as a warning of the plant.
    #[test]
    fn a_plant_over_the_hand_over_budget_is_a_warning() {
        let source = Path::new("trees/spruce_A/spruce_A.plantsrc");
        assert!(budget_finding("spruce_A", source, BUDGET).is_none());
        let f = budget_finding("spruce_A", source, BUDGET + 1.0).unwrap();
        assert_eq!(
            (f.key.as_str(), f.category, f.severity, f.subject.as_deref()),
            (
                "clade-budget",
                pulsar_findings::Category::Project,
                pulsar_findings::Severity::Warning,
                Some("spruce_A")
            )
        );
        assert!(
            f.title.contains("364001")
                && f.title.contains("364000")
                && f.detail.contains("spruce_A.plantsrc")
        );
    }

    /// One findings source a plant source; each failure an error under Project with a stable key,
    /// the plant as its subject; no failures publish nothing (which clears the source).
    #[test]
    fn gate_failures_are_error_findings_of_the_plants_own_source() {
        let source = Path::new("trees/beech_B/beech_B.plantsrc");
        assert_eq!(
            gate_source(source),
            "Clade cook#trees/beech_B/beech_B.plantsrc"
        );
        assert_ne!(
            gate_source(source),
            gate_source(Path::new("trees/hazel_B/hazel_B.plantsrc"))
        );
        let failures = [GateFailure {
            key: "proxy".into(),
            title: "The plant has no proxy".into(),
            detail: "It is outside the floor.".into(),
        }];
        let findings = gate_findings("beech_B", source, &failures);
        assert_eq!(findings.len(), 1);
        let f = &findings[0];
        assert_eq!(
            (f.key.as_str(), f.category, f.severity, f.subject.as_deref()),
            (
                "clade-gate:proxy",
                pulsar_findings::Category::Project,
                pulsar_findings::Severity::Error,
                Some("beech_B")
            )
        );
        assert!(
            f.title.contains("beech_B fails the fidelity gate")
                && f.detail.contains("outside the floor")
                && f.detail.contains("beech_B.plantsrc")
        );
        assert!(gate_findings("beech_B", source, &[]).is_empty());
    }
}
