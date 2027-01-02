//! An impostor turned on only on a placed instance, over a mesh asset that
//! does not ask for one, is prepared from the component's saved form.
//!
//! Needs a GPU; skips without one. Run with `--features meshes_plugin/prepare`.
#![cfg(feature = "prepare")]
#![expect(clippy::disallowed_methods)]

mod common;

use std::path::Path;

use asset_preparation::Placed;
use meshes_component::components::StaticMeshComponent;
use meshes_component::{impostor_store, mesh_cache};
// The plugin as the editor links it: its root, with every registration.
use meshes_plugin as _;

#[test]
fn an_impostor_of_one_instance_is_prepared() {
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
    let relative = mesh
        .strip_prefix(project.path())
        .expect("the mesh is in the project")
        .to_string_lossy()
        .replace('\\', "/");

    let placed = |impostor: bool| {
        let mut component = StaticMeshComponent::for_mesh_asset(&relative);
        component.impostor = impostor;
        Placed {
            class_name: "StaticMeshComponent".into(),
            data: serde_json::to_value(component).expect("the component saves"),
        }
    };

    // An instance that asks for nothing bakes nothing.
    let plain = asset_preparation::prepare_placed(project.path(), placed(false));
    assert_eq!(plain.wait(), Ok(()));
    assert!(impostor_store::atlas_files(&mesh).is_empty());

    let asked = asset_preparation::prepare_placed(project.path(), placed(true));
    assert_eq!(asked.wait(), Ok(()));
    assert_eq!(
        impostor_store::atlas_files(&mesh).len(),
        1,
        "the atlas is beside the mesh, where it ships from"
    );
}
