//! The engine's import service with the meshes' model importer: linking a
//! source, re-importing it, converting in place, unlinking.

// The plugin as a game links it: its root, with every registration.

#![expect(clippy::disallowed_methods)]

use meshes_plugin as _;

// The model importer registers itself (`asset_import::ImporterRegistration`).
use meshes_component as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use asset_import::{
    ImportDb, ImportMode, OptionValues, TRASH_DIR, ignore_sources, submit_import, submit_reimport,
    unignore_sources, unlink_source,
};
use editor_task_queue::{TaskId, TaskStatus};
use parking_lot::Mutex;

fn wait(id: TaskId) -> (TaskStatus, Option<String>) {
    for _ in 0..600 {
        if let Some(snapshot) = editor_task_queue::global()
            .snapshots()
            .into_iter()
            .find(|snapshot| snapshot.id == id)
            && !matches!(snapshot.status, TaskStatus::Queued | TaskStatus::Running)
        {
            return (snapshot.status, snapshot.error);
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    panic!("task did not finish");
}

fn cube() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../assets/meshes/primitives/SM_Cube.fbx")
}

#[test]
fn link_records_the_source_and_reimport_follows_edits() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_path_buf();
    let source = root.join("cube.fbx");
    std::fs::copy(cube(), &source).unwrap();
    let options = Arc::new(Mutex::new(OptionValues::new()));

    let ids = submit_import(
        root.clone(),
        vec![source.clone()],
        ImportMode::Link,
        options,
    );
    assert_eq!(wait(ids[0]), (TaskStatus::Succeeded, None));
    assert!(source.exists() && root.join("cube.mesh").exists());
    let db = ImportDb::load(&root);
    let record = db.find_source("cube.fbx").expect("linked");
    assert_eq!(record.asset, "cube.mesh");
    assert_eq!(db.status(&root, record), asset_import::LinkStatus::Current);

    let mut bytes = std::fs::read(&source).unwrap();
    bytes.push(0);
    std::fs::write(&source, bytes).unwrap();
    assert_eq!(
        db.status(&root, record),
        asset_import::LinkStatus::OutOfDate
    );
}

#[test]
fn reimport_keeps_default_materials_and_refreshes_the_record() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_path_buf();
    let source = root.join("cube.fbx");
    std::fs::copy(cube(), &source).unwrap();
    let options = Arc::new(Mutex::new(OptionValues::new()));
    let ids = submit_import(
        root.clone(),
        vec![source.clone()],
        ImportMode::Link,
        options,
    );
    assert_eq!(wait(ids[0]).0, TaskStatus::Succeeded);

    let asset = root.join("cube.mesh");
    meshes_component::mesh_cache::set_default_materials(&asset, &["materials/Keep.mat".into()])
        .unwrap();
    let mut bytes = std::fs::read(&source).unwrap();
    bytes.push(0);
    std::fs::write(&source, bytes).unwrap();

    let id = submit_reimport(root.clone(), "cube.fbx").expect("linked");
    assert_eq!(wait(id), (TaskStatus::Succeeded, None));
    let (decoded, _) =
        meshes_component::mesh_cache::decode_asset(&std::fs::read(&asset).unwrap()).unwrap();
    assert_eq!(
        decoded.material_slots[0].material_asset,
        "materials/Keep.mat"
    );
    let db = ImportDb::load(&root);
    assert_eq!(
        db.status(&root, db.find_source("cube.fbx").unwrap()),
        asset_import::LinkStatus::Current
    );
}

#[test]
fn convert_in_place_replaces_the_source_and_keeps_no_record() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_path_buf();
    let source = root.join("cube.fbx");
    std::fs::copy(cube(), &source).unwrap();
    let options = Arc::new(Mutex::new(OptionValues::new()));

    let ids = submit_import(
        root.clone(),
        vec![source.clone()],
        ImportMode::ConvertInPlace,
        options,
    );
    assert_eq!(wait(ids[0]), (TaskStatus::Succeeded, None));
    assert!(!source.exists() && root.join("cube.mesh").exists());
    assert!(ImportDb::load(&root).records.is_empty());

    // The source is recoverable from the trash, byte for byte.
    let trashed: Vec<_> = std::fs::read_dir(root.join(TRASH_DIR))
        .unwrap()
        .map(|entry| entry.unwrap().path().join("cube.fbx"))
        .collect();
    assert_eq!(trashed.len(), 1);
    assert_eq!(
        std::fs::read(&trashed[0]).unwrap(),
        std::fs::read(cube()).unwrap()
    );
}
#[test]
fn unlink_keeps_both_files_and_unignore_offers_the_source_again() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_path_buf();
    let source = root.join("cube.fbx");
    std::fs::copy(cube(), &source).unwrap();
    let options = Arc::new(Mutex::new(OptionValues::new()));
    let ids = submit_import(
        root.clone(),
        vec![source.clone()],
        ImportMode::Link,
        options,
    );
    assert_eq!(wait(ids[0]).0, TaskStatus::Succeeded);

    let before = asset_import::db_revision();
    unlink_source(&root, "cube.fbx").unwrap();
    assert!(
        asset_import::db_revision() > before,
        "a database write bumps the revision"
    );
    assert!(source.exists() && root.join("cube.mesh").exists());
    let states = asset_import::import_states(&root, &[source.clone(), root.join("cube.mesh")]);
    assert_eq!(states[&source], asset_import::FileImportState::Unlinked);
    assert!(
        !states.contains_key(&root.join("cube.mesh")),
        "the asset is no longer linked"
    );

    ignore_sources(&root, &[source.clone()]).unwrap();
    assert_eq!(
        asset_import::import_states(&root, &[source.clone()])[&source],
        asset_import::FileImportState::Ignored
    );
    unignore_sources(&root, &[source.clone()]).unwrap();
    assert_eq!(
        asset_import::import_states(&root, &[source.clone()])[&source],
        asset_import::FileImportState::Unlinked
    );
}

/// Every file of a project by its path in it, but for what can be made again.
fn contents(root: &Path) -> std::collections::BTreeMap<PathBuf, Vec<u8>> {
    let mut found = std::collections::BTreeMap::new();
    let mut folders = vec![root.to_path_buf()];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.ends_with(".pulsar/cache") {
                continue;
            }
            if path.is_dir() {
                folders.push(path);
            } else {
                let name = path.strip_prefix(root).unwrap().to_path_buf();
                found.insert(name, std::fs::read(&path).unwrap());
            }
        }
    }
    found
}

fn link(root: &Path, name: &str) {
    let options = Arc::new(Mutex::new(OptionValues::new()));
    let ids = submit_import(
        root.to_path_buf(),
        vec![root.join(name)],
        ImportMode::Link,
        options,
    );
    assert_eq!(wait(ids[0]), (TaskStatus::Succeeded, None), "{name}");
}

fn assert_same(name: &str, first: &std::collections::BTreeMap<PathBuf, Vec<u8>>, root: &Path) {
    let second = contents(root);
    assert_eq!(
        first.keys().collect::<Vec<_>>(),
        second.keys().collect::<Vec<_>>(),
        "{name}"
    );
    for (file, bytes) in first {
        assert!(second[file] == *bytes, "{name}: {} differs", file.display());
    }
}

#[test]
fn two_projects_that_import_one_model_hold_the_same_bytes() {
    let import = || {
        let dir = tempfile::tempdir().unwrap();
        std::fs::copy(cube(), dir.path().join("cube.fbx")).unwrap();
        link(dir.path(), "cube.fbx");
        dir
    };
    let (first, second) = (import(), import());
    assert_same("cube.fbx", &contents(first.path()), second.path());
}

/// A rig's ids are new the first time and kept after that, so importing it
/// again changes nothing.
#[test]
fn importing_a_rig_again_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let name = "cubic_spline.gltf";
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    std::fs::copy(fixture, root.join(name)).unwrap();
    link(root, name);
    let first = contents(root);
    let id = submit_reimport(root.to_path_buf(), name).expect("linked");
    assert_eq!(wait(id), (TaskStatus::Succeeded, None));
    assert_same(name, &first, root);
}

/// A project copied elsewhere, with the first one gone, still knows its
/// imports, and no file it holds names where it was.
#[test]
fn a_moved_project_keeps_its_imports() {
    let first = tempfile::tempdir().unwrap();
    let old = first.path().to_path_buf();
    std::fs::create_dir_all(old.join("models")).unwrap();
    std::fs::copy(cube(), old.join("models/cube.fbx")).unwrap();
    link(&old, "models/cube.fbx");

    let second = tempfile::tempdir().unwrap();
    let new = second.path().join("moved");
    for (file, bytes) in contents(&old) {
        std::fs::create_dir_all(new.join(&file).parent().unwrap()).unwrap();
        std::fs::write(new.join(file), bytes).unwrap();
    }
    let old_root = old.to_string_lossy().into_owned();
    drop(first);

    let db = ImportDb::load(&new);
    let record = db.find_source("models/cube.fbx").expect("still linked");
    assert_eq!(db.status(&new, record), asset_import::LinkStatus::Current);
    assert!(new.join(&record.asset).exists());
    for (file, bytes) in contents(&new) {
        let text = String::from_utf8_lossy(&bytes);
        assert!(!text.contains(&old_root), "{} names it", file.display());
    }
    let id = submit_reimport(new.clone(), "models/cube.fbx").expect("linked");
    assert_eq!(wait(id), (TaskStatus::Succeeded, None));
}

#[test]
fn a_preview_says_what_the_settings_make_and_writes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("cube.fbx");
    std::fs::copy(cube(), &source).unwrap();
    let importer = asset_import::importer_for("fbx").expect("registered");
    assert!(importer.previews());
    let preview = |scale: f64| {
        let asset = importer.asset_path(dir.path(), &source);
        let saved = serde_json::json!({ "unit_scale": scale });
        let options = importer.stored_options(&asset, "fbx", Some(&saved));
        importer.preview(&source, &options).expect("a preview")
    };
    let value = |lines: &[(String, String)], label: &str| {
        let line = lines.iter().find(|line| line.0.starts_with(label));
        line.unwrap_or_else(|| panic!("no {label} in {lines:?}"))
            .1
            .clone()
    };
    let small = preview(1.0);
    assert_eq!(value(&small, "Mesh assets"), "1");
    assert_eq!(value(&small, "Triangles"), "12");
    let large = preview(10.0);
    assert_ne!(value(&small, "Size"), value(&large, "Size"));
    let written = std::fs::read_dir(dir.path()).unwrap().count();
    assert_eq!(written, 1, "only the source is there");
}
