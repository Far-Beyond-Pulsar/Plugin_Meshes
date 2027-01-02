//! A `.mesh` asset whose settings ask for an impostor is prepared on the
//! preparation thread, with no renderer and no frames: the atlas is written
//! beside the mesh, and asking again does nothing.
//!
//! Needs a GPU; skips without one. Run with `--features meshes_plugin/prepare`.
#![cfg(feature = "prepare")]
#![expect(clippy::disallowed_methods)]

mod common;

use std::path::Path;
use std::sync::{Arc, Mutex};

use meshes_component::{impostor_store, mesh_cache};
// The plugin as the editor links it: its root, with every registration.
use meshes_plugin as _;
use pulsar_nebula::proto::{BuildId, Event, EventKind, Graph, LaneKind, Outcome};

fn tasks() -> Vec<editor_task_queue::TaskSnapshot> {
    editor_task_queue::global()
        .snapshots()
        .into_iter()
        .filter(|task| task.title.starts_with("Prepare impostor"))
        .collect()
}

/// The impostor jobs that have succeeded in Nebula's GPU lane.
#[derive(Default)]
struct Lane(Mutex<Vec<String>>);

impl pulsar_nebula::Observer for Lane {
    fn event(&self, _: BuildId, graph: &Graph, event: &Event) {
        let job = &graph.jobs()[event.job.0 as usize];
        if job.lane == LaneKind::Gpu && event.kind == EventKind::Finished(Outcome::Succeeded) {
            self.0.lock().unwrap().push(job.title.clone());
        }
    }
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
    common::bake_small_impostors();
    let mesh = mesh_cache::import_model_to_native_default(&meshes.join("torus.fbx"), &meshes)
        .expect("import");

    // Nothing is asked of a mesh without the setting.
    assert_eq!(
        asset_preparation::prepare_asset(project.path(), &mesh).wait(),
        Ok(())
    );
    assert!(impostor_store::atlas_files(&mesh).is_empty());

    let mut settings = mesh_cache::read_asset_settings(&mesh);
    settings.impostor = true;
    mesh_cache::set_asset_settings(&mesh, settings).expect("settings");

    let lane = Arc::new(Lane::default());
    pulsar_nebula::local().observe(lane.clone());
    let started = std::time::Instant::now();
    // Two loads of one mesh at once: one bake.
    let loads = [(); 2].map(|()| asset_preparation::prepare_asset(project.path(), &mesh));
    let report = loads.map(|load| load.wait());
    for task in tasks() {
        for line in editor_task_queue::log_of_task(task.id.get())
            .iter()
            .flat_map(|log| log.read_from(0).lines)
        {
            println!("{line}");
        }
    }
    assert_eq!(report, [Ok(()), Ok(())]);
    println!(
        "first preparation took {:.1} s",
        started.elapsed().as_secs_f32()
    );
    let atlases = impostor_store::atlas_files(&mesh);
    assert_eq!(atlases.len(), 1, "the atlas is beside the mesh");
    assert_eq!(tasks().len(), 1);
    assert_eq!(*lane.0.lock().unwrap(), ["Impostor: torus.mesh"]);

    let started = std::time::Instant::now();
    let again = asset_preparation::prepare_all(project.path(), std::slice::from_ref(&mesh));
    println!("asking again took {:.2} s", started.elapsed().as_secs_f32());
    assert!(again.succeeded(), "{:?}", again.failures);
    assert_eq!(tasks().len(), 1, "a current atlas is no work");
}
