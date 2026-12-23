//! The Problems panel's finding for meshes stored in an older `.mesh` format.
//!
//! The current format is mapped from the disk and its geometry takes memory
//! only while something reads it; an older file is read into memory for as long
//! as the mesh is in use. Loading a level never rewrites a project's files, so
//! the finding offers to: each file is rewritten by the asset preparation
//! thread, beside the old one and then in its place. An import, or any change
//! to a mesh's settings, writes the current format by itself.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use pulsar_findings::{Action, Callback, Category, Finding, Severity};

/// Less than this held in memory is not worth a person's attention.
const WORTH_TELLING: u64 = 256 << 20;

const SOURCE: &str = "Mesh files in an older format";

/// The files read into memory this session, and the bytes each took.
static HELD: Mutex<BTreeMap<PathBuf, u64>> = Mutex::new(BTreeMap::new());

/// `path`, of an older format, was read into memory.
pub(crate) fn read_into_memory(path: &Path, bytes: u64) {
    change(|held| held.insert(path.to_path_buf(), bytes) != Some(bytes));
}

fn change(edit: impl FnOnce(&mut BTreeMap<PathBuf, u64>) -> bool) {
    let mut held = HELD.lock().unwrap_or_else(PoisonError::into_inner);
    if edit(&mut held) {
        pulsar_findings::publish(SOURCE, finding(&held).into_iter().collect());
    }
}

fn finding(held: &BTreeMap<PathBuf, u64>) -> Option<Finding> {
    let bytes: u64 = held.values().sum();
    if bytes < WORTH_TELLING {
        return None;
    }
    let gigabytes = bytes as f64 / (1u64 << 30) as f64;
    let files = held.len();
    let paths: Vec<PathBuf> = held.keys().cloned().collect();
    // The id names the files: the closure of a finding published again is kept
    // when its id is the same.
    let id = format!("old-mesh-files:{paths:?}");
    Some(
        Finding::new(
            "old-mesh-files",
            Category::Performance,
            Severity::Info,
            format!("{files} meshes are held in memory because their files are in an older format"),
        )
        .detail(
            "Files in the current format are read from the disk when they are needed. Rewriting keeps each \
             mesh as it is (geometry, materials, settings and virtual geometry) and changes the files in the \
             project. The memory is free the next time the level is opened.",
        )
        .metric(format!("{gigabytes:.1} GB"))
        .action(
            "Rewrite these files",
            Action::Run(Callback::new(id, move || {
                for path in &paths {
                    rewrite(path);
                }
            })),
        ),
    )
}

/// Queues the rewrite of the file at `path`.
fn rewrite(path: &Path) {
    let path = path.to_path_buf();
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let job = asset_preparation::Job::new(
        format!("mesh-format:{}", path.display()),
        format!("Rewrite {name} in the current format"),
        {
            let path = path.clone();
            move |_| {
                crate::mesh_cache::upgrade_asset(&path)?;
                change(|held| held.remove(&path).is_some());
                Ok(())
            }
        },
    )
    .touches(&path);
    let _ = asset_preparation::request(job).asked();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_worthwhile_amount_is_told_and_names_what_it_would_rewrite() {
        let mut held = BTreeMap::from([(PathBuf::from("a.mesh"), WORTH_TELLING - 1)]);
        assert!(finding(&held).is_none());
        held.insert("b.mesh".into(), 1);
        let first = finding(&held).unwrap();
        assert_eq!(first.actions.len(), 1);
        held.insert("c.mesh".into(), 1);
        assert_ne!(finding(&held).unwrap().actions, first.actions);
    }
}
