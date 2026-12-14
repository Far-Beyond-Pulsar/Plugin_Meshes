//! Preparing a plant's Clade (`.agents/CLADE_PLAN.md`, section 3.2): the editor's and the
//! packager's side, never a game's.
//!
//! ```text
//! preparation thread (asset_preparation)
//!   check    is the `.clade` beside the `.plantsrc` current (cook revision, options, source hash)?
//!   cook     bark split into its pieces, every piece's geometry levels (helio_clade_build)
//!   save     beside the source, else the project cache ([`crate::clade_store`]); the cook's report
//!            (every level built or refused, with the numbers) beside it as `<name>.cladereport`
//! ```
//!
//! The input is an instanced plant source (`.plantsrc`): what the species generator writes and what
//! a composed USD plant becomes. A `.mesh` flagged as a plant is cooked through the same function
//! once the import keeps instancing (plan, "As built", M0 revision 4).

use std::path::Path;

use asset_preparation::{Job, TaskContext};
use helio_clade_build::cook::{cook_layered, CookOptions, COOK_REVISION, OPTIONS_HASH};
use helio_clade_build::layer::{self, Layer};
use helio_clade_build::report::ReportStamp;
use helio_clade_format::source::{PlantSource, EXTENSION};

use crate::clade_job::{Details, Key, Output};
use crate::clade_store::{Store, Wanted};
use crate::clade_vg::ComposedPlant;

fn wanted(source_bytes: &[u8], layer: &Layer) -> Wanted {
    Wanted { cook_revision: COOK_REVISION, options_hash: OPTIONS_HASH ^ layer.cook_hash(), source_hash: helio_clade_format::fnv1a64(source_bytes) }
}

/// The plant's edit layer, `<name>.plantedit` beside the source (the editor writes it): empty when there is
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
pub fn current_composed(project: Option<&Path>, asset: &Path, source_bytes: &[u8]) -> Option<Vec<u8>> {
    let wanted = wanted(source_bytes, &layer_of(asset).ok()?);
    let store = Store::of(asset, project);
    let current = |bytes: &[u8]| ComposedPlant::peek(bytes) == Some((wanted.source_hash, COOK_REVISION, helio_vg_build::COOK_REVISION));
    store.is_current(wanted).then(|| store.composed().read_where(current)).flatten()
}

/// What the file at `asset` of `project` needs: nothing unless it is an instanced plant source
/// whose cooked Clade is missing or out of date.
pub fn jobs(_task: &TaskContext, project: &Path, asset: &Path) -> Result<Vec<Job>, String> {
    if asset.extension().and_then(|e| e.to_str()) != Some(EXTENSION) {
        return Ok(Vec::new());
    }
    let bytes = engine_fs::virtual_fs::read_file(asset).map_err(|e| format!("{}: {e}", asset.display()))?;
    if current_composed(Some(project), asset, &bytes).is_some() {
        return Ok(Vec::new());
    }
    let layer = layer_of(asset)?;
    let wanted = wanted(&bytes, &layer);
    let store = Store::of(asset, Some(project));
    let composed_store = store.composed();
    let report_store = store.report();
    let name = asset.file_stem().map_or_else(String::new, |s| s.to_string_lossy().into_owned());
    let path = asset.to_path_buf();
    Ok(vec![Job::new(format!("clade:{:016x}:{COOK_REVISION}:{:016x}:{}", wanted.source_hash, wanted.options_hash, helio_vg_build::COOK_REVISION), if layer.cook_hash() == 0 { format!("Prepare Clade: {name}") } else { format!("Prepare Clade: {name} (edited)") }, move |task| {
        task.set_phase("Reading the source");
        let source = PlantSource::decode(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        if task.is_cancelled() {
            return Ok(());
        }
        let started = std::time::Instant::now();
        let mut job = Details { layer: Some((layer.edits.len(), layer.materials.len())), ..Details::default() };
        let (plant, saved, report) = match store.load(wanted) {
            // A stored plant keeps the report it was cooked with: it is not rewritten from a cook that did not run.
            Some(plant) => (plant, None, None),
            None => {
                task.set_phase(&format!("Applying the edit layer ({} placement edits, {} material overrides)", layer.edits.len(), layer.materials.len()));
                task.set_phase("Cooking levels");
                let (plant, report, notes) = cook_layered(&source, wanted.source_hash, &layer, &CookOptions::DEFAULT);
                job.orphans = notes.orphans.iter().map(|e| format!("{e:?}")).collect();
                job.unknown_materials = notes.unknown_materials.clone();
                if !notes.orphans.is_empty() || !notes.unknown_materials.is_empty() {
                    tracing::warn!("clade: {} edit layer: {} edits found no placement, {} material overrides name no material", path.display(), notes.orphans.len(), notes.unknown_materials.len());
                }
                if task.is_cancelled() {
                    return Ok(());
                }
                task.set_phase("Saving");
                let encoded = plant.encode().map_err(|e| format!("{}: {e}", path.display()))?;
                let saved = store.save(&encoded)?;
                // The report is a sidecar of the cook: a failure to write it is logged, never the cook's failure.
                let report_bytes = report.encode(ReportStamp::of(&plant));
                match report_store.save(&report_bytes) {
                    Ok(at) => {
                        job.report_written = Some(true);
                        job.outputs.push(Output { kind: "cladereport".into(), path: at.display().to_string(), bytes: report_bytes.len() as u64 });
                    }
                    Err(error) => {
                        job.report_written = Some(false);
                        tracing::warn!("clade: {} cook report is not written ({error})", path.display());
                    }
                }
                (plant, Some((saved, encoded.len())), Some(report))
            }
        };
        if task.is_cancelled() {
            return Ok(());
        }
        task.set_phase("Building the prototypes' virtual geometry");
        let composed = crate::clade_vg_cook::cook(&plant).map_err(|e| format!("{}: {e}", path.display()))?;
        let composed_bytes = composed.encode();
        let composed_saved = composed_store.save(&composed_bytes)?;
        job.key = Some(Key { cook_revision: plant.cook_revision, source_hash: plant.source_hash, options_hash: plant.options_hash });
        if let Some((at, len)) = &saved {
            job.outputs.push(Output { kind: "clade".into(), path: at.display().to_string(), bytes: *len as u64 });
        }
        job.outputs.push(Output { kind: "cladevg".into(), path: composed_saved.display().to_string(), bytes: composed_bytes.len() as u64 });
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
            format!("; {all} levels built, {refused} refused{}", if r.truncated { " (report truncated)" } else { "" })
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
    })])
}
