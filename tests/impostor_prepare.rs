//! A `.mesh` asset whose settings ask for an impostor is prepared on the
//! preparation thread, with no renderer and no frames: the atlas is written
//! beside the mesh, and asking again does nothing.
//!
//! Needs a GPU; skips without one. Run with `--features meshes_plugin/prepare`.
#![cfg(feature = "prepare")]

use std::path::Path;

use meshes_component::{impostor_store, mesh_cache};
// The plugin as the editor links it: its root, with every registration.
use meshes_plugin as _;

fn tasks() -> Vec<editor_task_queue::TaskSnapshot> {
    editor_task_queue::global()
        .snapshots()
        .into_iter()
        .filter(|task| task.title.starts_with("Prepare impostor"))
        .collect()
}

#[test]
fn an_asset_is_prepared_once_without_a_renderer() {
    if engine_backend::services::render_runtimes::global()
        .device()
        .is_none()
    {
        return;
    }
    let project = tempfile::tempdir().unwrap();
    let meshes = project.path().join("meshes");
    std::fs::create_dir_all(&meshes).unwrap();
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../assets/meshes/primitives/SM_Torus.fbx");
    std::fs::copy(source, meshes.join("torus.fbx")).unwrap();
    engine_state::EngineContext::new().set_global();
    engine_state::set_project_path(project.path().display().to_string());
    let mesh = mesh_cache::import_model_to_native_default(&meshes.join("torus.fbx"), &meshes)
        .expect("import");

    // Nothing is asked of a mesh without the setting.
    assert_eq!(asset_preparation::prepare_asset(project.path(), &mesh).wait(), Ok(()));
    assert!(impostor_store::atlas_files(&mesh).is_empty());

    let mut settings = mesh_cache::read_asset_settings(&mesh);
    settings.impostor = true;
    mesh_cache::set_asset_settings(&mesh, settings).expect("settings");

    let started = std::time::Instant::now();
    let report = asset_preparation::prepare_all(project.path(), std::slice::from_ref(&mesh));
    for task in tasks() {
        for line in editor_task_queue::log_of_task(task.id.get()).iter().flat_map(|log| log.read_from(0).lines) {
            println!("{line}");
        }
    }
    assert!(report.succeeded(), "{:?}", report.failures);
    println!("first preparation took {:.1} s", started.elapsed().as_secs_f32());
    let atlases = impostor_store::atlas_files(&mesh);
    assert_eq!(atlases.len(), 1, "the atlas is beside the mesh");
    assert_eq!(tasks().len(), 1);

    let started = std::time::Instant::now();
    let again = asset_preparation::prepare_all(project.path(), std::slice::from_ref(&mesh));
    println!("asking again took {:.2} s", started.elapsed().as_secs_f32());
    assert!(again.succeeded(), "{:?}", again.failures);
    assert_eq!(tasks().len(), 1, "a current atlas is no work");

    // The march's skip grids (`helio_impostor_format::CoarseDepth`): stored with the atlas, exact against
    // the reference march, and given to a file that was stored without them by the preparer's second
    // job, which bakes nothing.
    let atlas = atlases[0].clone();
    let (found, stored) = impostor_store::check_skip_grids(&atlas, 300_000).unwrap_or_else(|error| panic!("{error}"));
    println!("torus: {found:?}, grids stored: {stored}");
    assert!(found.hits > 0 && found.samples_skipping < found.samples_plain, "{found:?}");
    let bytes = std::fs::read(&atlas).unwrap();
    if !stored {
        // The project stores RGBA8 atlases (no block compression on this device): no section to lose.
        return;
    }
    // The file as it was stored before the grids existed: without its trailing section, whose last
    // 16 bytes begin with its word count.
    let words = u32::from_le_bytes(bytes[bytes.len() - 16..bytes.len() - 12].try_into().unwrap()) as usize;
    let section = words * 4 + 16;
    println!("{} bytes of skip grids in an atlas file of {}", section, bytes.len());
    assert!(section * 50 < bytes.len(), "the grids are under 2% of the file");
    std::fs::write(&atlas, &bytes[..bytes.len() - section]).unwrap();
    assert_eq!(impostor_store::check_skip_grids(&atlas, 1000).map(|(_, stored)| stored), Ok(false));
    let before = editor_task_queue::global()
        .snapshots()
        .into_iter()
        .filter(|task| task.title.starts_with("Prepare impostor skip grid"))
        .count();
    let again = asset_preparation::prepare_all(project.path(), std::slice::from_ref(&mesh));
    assert!(again.succeeded(), "{:?}", again.failures);
    let after = editor_task_queue::global()
        .snapshots()
        .into_iter()
        .filter(|task| task.title.starts_with("Prepare impostor skip grid"))
        .count();
    assert_eq!(after, before + 1, "one job, and not a bake");
    assert_eq!(std::fs::read(&atlas).unwrap(), bytes, "the grids of the stored blocks are the bake's");
    let third = asset_preparation::prepare_all(project.path(), std::slice::from_ref(&mesh));
    assert!(third.succeeded(), "{:?}", third.failures);
}

/// The forest's stored atlases, when the bench project is on this machine: `IMPOSTOR_FOREST_PROJECT`
/// names its folder (the one holding `assets/fab/trees`). Every atlas's skip grids (the stored ones,
/// or the ones its blocks give) against the reference march, a million rays each, exact. Skipped
/// without the variable or the folder. Needs no GPU.
#[test]
fn the_forest_s_atlases_skip_grids_change_no_sample() {
    let Some(project) = std::env::var_os("IMPOSTOR_FOREST_PROJECT") else {
        eprintln!("IMPOSTOR_FOREST_PROJECT not set: skipped");
        return;
    };
    let trees = Path::new(&project).join("assets/fab/trees");
    let Ok(folders) = std::fs::read_dir(&trees) else {
        eprintln!("{} is not there: skipped", trees.display());
        return;
    };
    let mut atlases = 0;
    for folder in folders.flatten() {
        for file in std::fs::read_dir(folder.path()).into_iter().flatten().flatten() {
            let path = file.path();
            if !path.to_string_lossy().ends_with(".mesh.impostor") {
                continue;
            }
            let (found, stored) =
                impostor_store::check_skip_grids(&path, 1_000_000).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
            println!(
                "{}: {found:?}, grids stored: {stored}, {:.2} of the atlas reads left",
                path.display(),
                found.samples_skipping as f64 / found.samples_plain.max(1) as f64
            );
            assert!(found.samples_skipping <= found.samples_plain);
            atlases += 1;
        }
    }
    assert!(atlases > 0, "no atlas under {}", trees.display());
}
