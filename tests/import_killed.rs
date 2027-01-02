//! The editor is killed at a random moment of an import, again and again. Whenever that is, each
//! file is whole, no source is lost, and the next import goes on as if nothing had been.
//!
//! The editor is this test program, started a second time ([`the_importer_that_is_killed`]).

// The plugin as a game links it: its root, with every registration.

#![expect(clippy::disallowed_methods)]

use meshes_plugin as _;

// The model importer registers itself (`asset_import::ImporterRegistration`).
use meshes_component as _;

use std::collections::BTreeSet;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use asset_import::{
    ImportDb, ImportMode, LinkStatus, OptionValues, submit_import, submit_reimport,
};
use editor_task_queue::{TaskId, TaskStatus};
use parking_lot::Mutex;

const PROJECT: &str = "PULSAR_KILLED_IMPORT";
const KILLS: u32 = 24;
/// Two skins: three kinds of files for each, which name one another.
const LINKED: &str = "two.gltf";
/// Becomes `cube.mesh` and goes to the trash.
const CONVERTED: &str = "cube.fbx";

fn linked(edit: usize) -> Vec<u8> {
    let mut text = include_bytes!("fixtures/multi_skin.gltf").to_vec();
    text.extend(vec![b' '; edit % 3]);
    text
}

fn cube() -> Vec<u8> {
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../assets");
    std::fs::read(assets.join("meshes/primitives/SM_Cube.fbx")).unwrap()
}

/// Put a source into the project whole: who copies files there is not what is tested.
fn put(project: &Path, name: &str, bytes: &[u8]) {
    let beside = project.with_extension(name);
    std::fs::write(&beside, bytes).unwrap();
    std::fs::rename(beside, project.join(name)).unwrap();
}

fn wait(id: TaskId) {
    let since = Instant::now();
    loop {
        let snapshots = editor_task_queue::global().snapshots();
        let task = snapshots.into_iter().find(|it| it.id == id).unwrap();
        if !matches!(task.status, TaskStatus::Queued | TaskStatus::Running) {
            assert_eq!((task.status, task.error), (TaskStatus::Succeeded, None));
            return;
        }
        assert!(since.elapsed() < Duration::from_secs(60), "never done");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn import(project: &Path, name: &str, mode: ImportMode) {
    let options = Arc::new(Mutex::new(OptionValues::new()));
    let sources = vec![project.join(name)];
    wait(submit_import(project.to_path_buf(), sources, mode, options)[0]);
}

fn link(project: &Path) {
    match submit_reimport(project.to_path_buf(), LINKED) {
        Some(task) => wait(task),
        None => import(project, LINKED, ImportMode::Link),
    }
}

/// Not a test: the editor that the test below kills.
#[test]
#[ignore = "started by the test that kills it"]
fn the_importer_that_is_killed() {
    let Ok(project) = std::env::var(PROJECT) else {
        return;
    };
    let project = Path::new(&project);
    let mut edit = 0;
    loop {
        edit += 1;
        put(project, LINKED, &linked(edit));
        println!("starts");
        link(project);
        put(project, CONVERTED, &cube());
        import(project, CONVERTED, ImportMode::ConvertInPlace);
        println!("imported");
    }
}

/// Every file under `folder`.
fn files(folder: &Path) -> BTreeSet<PathBuf> {
    let mut found = BTreeSet::new();
    for entry in std::fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            found.extend(files(&path));
        } else {
            found.insert(path);
        }
    }
    found
}

/// The native assets of the project, each of which must load.
fn assets(project: &Path) -> BTreeSet<PathBuf> {
    let mut found = files(project);
    found.retain(|file| {
        let loaded = match file.extension().and_then(|it| it.to_str()) {
            Some("mesh") => {
                meshes_component::mesh_cache::decode_asset(&std::fs::read(file).unwrap()).is_some()
            }
            Some("skmesh") => skeletal_assets::skmesh::load_skmesh_asset(file).is_ok(),
            Some("skeleton") => skeletal_assets::assets::load_skeleton_asset(file).is_ok(),
            Some("animseq") => skeletal_assets::assets::load_animseq_asset(file).is_ok(),
            _ => return false,
        };
        assert!(loaded, "{} is broken", file.display());
        true
    });
    found
}

/// Kill an editor that is importing into `project` some time after it said `line`.
fn kill_after(project: &Path, line: &str, time: Duration) {
    let mut editor = Command::new(std::env::current_exe().unwrap())
        .args(["the_importer_that_is_killed", "--exact"])
        .args(["--ignored", "--nocapture", "--test-threads=1"])
        .env(PROJECT, project)
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut says = BufReader::new(editor.stdout.take().unwrap()).lines();
    assert!(says.any(|said| said.unwrap().ends_with(line)));
    std::thread::sleep(time);
    editor.kill().unwrap();
    editor.wait().unwrap();
}

/// What must hold of a project whose editor was just killed.
fn check(project: &Path) {
    assets(project);
    let db = project.join(".pulsar/import_db.json");
    if db.exists() {
        serde_json::from_slice::<ImportDb>(&std::fs::read(db).unwrap()).expect("whole");
    }
    for record in &ImportDb::load(project).records {
        assert!(project.join(&record.asset).is_file(), "{}", record.asset);
        for output in &record.outputs {
            assert!(project.join(&output.path).is_file(), "{}", output.path);
        }
    }
    let linked = std::fs::read(project.join(LINKED)).unwrap();
    assert!(linked.starts_with(include_bytes!("fixtures/multi_skin.gltf")));
    // A source is given up only once its asset is there, and then it is in the trash.
    let cube = cube();
    for file in files(project) {
        if file.file_name().is_some_and(|name| name == CONVERTED) {
            assert!(std::fs::read(&file).unwrap() == cube, "{}", file.display());
            assert!(file.parent() == Some(project) || project.join("cube.mesh").is_file());
        }
    }
}

/// The import that was killed is done again, and is then like one that was not.
fn go_on(project: &Path) {
    link(project);
    let db = ImportDb::load(project);
    let record = db.find_source(LINKED).expect("linked");
    assert_eq!(db.status(project, record), LinkStatus::Current);
    check(project);
}

fn project() -> (tempfile::TempDir, PathBuf) {
    let folder = tempfile::tempdir().unwrap();
    let project = folder.path().join("project");
    std::fs::create_dir(&project).unwrap();
    (folder, project)
}

#[test]
fn a_kill_during_later_imports_loses_nothing_and_leaves_no_copies() {
    let (_folder, project) = project();
    let mut first: Option<BTreeSet<PathBuf>> = None;
    for kill in 0..KILLS {
        let time = Duration::from_micros(u64::from(kill) * 7_919 % 40_000);
        kill_after(&project, "imported", time);
        check(&project);
        go_on(&project);
        let there = assets(&project);
        assert_eq!(
            &there,
            first.get_or_insert_with(|| there.clone()),
            "kill {kill}"
        );
    }
}

#[test]
fn a_kill_during_the_first_import_leaves_a_project_that_imports() {
    for kill in 0..KILLS {
        let (_folder, project) = project();
        kill_after(
            &project,
            "starts",
            Duration::from_micros(u64::from(kill) * 700),
        );
        check(&project);
        let left = assets(&project);
        go_on(&project);
        println!(
            "{} files were left, then {}",
            left.len(),
            assets(&project).len()
        );
    }
}
