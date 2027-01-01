//! The impostor bake as a machine with no project does it: the `mesh.impostor`
//! builder, given only its input bytes and a graphics device, makes the same
//! atlas, byte for byte, as the preparation on the machine that has the project.
//!
//! "Another machine" is this test run again as a process of its own, which
//! opens no project and never sees the first one's folder.
//!
//! Needs a GPU; skips without one. Run with `--features meshes_plugin/prepare`.
#![cfg(feature = "prepare")]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use asset_preparation::Placed;
use engine_fs::virtual_fs;
use engine_state::settings::{NS_PROJECT, global_config};
// As the editor links them: their roots, with every registration.
use materials_plugin as _;
use meshes_component::components::{StaticMeshComponent, StaticMeshMaterialSlot};
use meshes_component::{impostor_build, impostor_store, mesh_cache};
use meshes_plugin as _;
use pulsar_nebula::{JobContext, Resources};

/// Set in the second process to the folder holding `input`.
const WORK: &str = "PULSAR_TEST_IMPOSTOR_WORK";

/// A graph whose base colour samples `texture`.
fn write_graph(folder: &Path, texture: &str) {
    use psgc::*;
    fn node(id: &str, kind: &str) -> NodeInstance {
        let meta = get_shader_nodes()
            .into_iter()
            .find(|m| m.name == kind)
            .unwrap_or_else(|| panic!("no shader node {kind}"));
        let mut node = NodeInstance::new(id, kind, Position { x: 0.0, y: 0.0 });
        for p in meta.params {
            node.inputs.push(PinInstance::new(
                &p.name,
                Pin::new(
                    &p.name,
                    &p.name,
                    DataType::Data(TypeInfo::new(&p.param_type)),
                    PinType::Input,
                ),
            ));
        }
        node
    }
    let connect = |graph: &mut GraphDescription, from: &str, to: &str, pin: &str| {
        graph.add_connection(Connection::new(
            from,
            "result",
            to,
            pin,
            ConnectionType::Data,
        ));
    };
    let mut graph = GraphDescription::new("impostor builder test");
    graph.add_node(node("output", "fragment_output"));
    graph.add_node(node("uv", "frag_uv"));
    let mut sample = node("texture", "sample_texture");
    sample
        .properties
        .insert("texture".into(), serde_json::json!(texture));
    graph.add_node(sample);
    connect(&mut graph, "uv", "texture", "uv");
    connect(&mut graph, "texture", "output", "base_color");
    virtual_fs::create_dir_all(folder).unwrap();
    virtual_fs::write_file(
        &folder.join("shader_graph_save.json"),
        serde_json::json!({ "main_graph": graph })
            .to_string()
            .as_bytes(),
    )
    .unwrap();
}

/// A 64 by 64 checker of `a` and `b`.
fn write_checker(path: &Path, a: [u8; 4], b: [u8; 4]) {
    let texels: Vec<u8> = (0..64u32 * 64)
        .flat_map(|i| {
            if (i % 64 / 8 + i / 64 / 8) % 2 == 0 {
                a
            } else {
                b
            }
        })
        .collect();
    image::save_buffer(path, &texels, 64, 64, image::ColorType::Rgba8).unwrap();
}

/// A box of one material slot, every face mapped to the whole texture. (The
/// primitives in `assets/` have no material slot to assign to.)
fn write_box(folder: &Path) {
    let mut obj = String::from("mtllib box.mtl\n");
    for z in [-50.0, 50.0] {
        for y in [-50.0, 50.0] {
            for x in [-50.0, 50.0] {
                obj.push_str(&format!("v {x} {y} {z}\n"));
            }
        }
    }
    obj.push_str("vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nusemtl paint\n");
    for face in [
        [1, 3, 4, 2],
        [5, 6, 8, 7],
        [1, 2, 6, 5],
        [3, 7, 8, 4],
        [1, 5, 7, 3],
        [2, 4, 8, 6],
    ] {
        let [a, b, c, d] = face;
        obj.push_str(&format!("f {a}/1 {b}/2 {c}/3 {d}/4\n"));
    }
    virtual_fs::write_file(&folder.join("box.obj"), obj.as_bytes()).unwrap();
    virtual_fs::write_file(&folder.join("box.mtl"), b"newmtl paint\nKd 0.5 0.5 0.5\n").unwrap();
}

fn settings() {
    common::bake_small_impostors();
    // Saved as the bake made it, to compare with what the builder returns.
    global_config()
        .owner_handle(NS_PROJECT, "impostors")
        .expect("the impostor settings")
        .set("atlas_compression", false)
        .expect("atlas_compression");
}

/// The second process: one job, as a builder host runs it.
fn another_machine(work: &Path) {
    engine_state::EngineContext::new().set_global();
    pulsar_settings::register_all_settings(global_config());
    assert_eq!(engine_state::get_project_path(), None);
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
    let adapter = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()))
        .into_iter()
        .next()
        .expect("an adapter");
    let (device, queue) = engine_backend::services::render_runtimes::request_engine_device(
        &adapter,
        &wgpu::DeviceDescriptor {
            label: Some("another machine"),
            ..Default::default()
        },
        &engine_state::settings::DevicePolicy::project(),
    )
    .expect("a device");
    let resources = Resources::default()
        .with(Arc::new(device))
        .with(Arc::new(queue));
    let input = virtual_fs::read_file(&work.join("input")).unwrap();
    let step = |_| {};
    let log = |line: String| println!("{line}");
    let context = JobContext::new(&step, &log, &[]);
    let builder = impostor_build::builder("test");
    let output = (builder.build)(&context, &resources, &input).expect("the bake");
    virtual_fs::write_file(&work.join("output"), &output).unwrap();
}

#[test]
fn another_machine_bakes_the_same_atlas_from_the_input_alone() {
    if let Some(work) = std::env::var_os(WORK) {
        return another_machine(&PathBuf::from(work));
    }
    if engine_backend::services::render_runtimes::global()
        .device()
        .is_none()
    {
        return;
    }
    let project = tempfile::tempdir().unwrap();
    let meshes = project.path().join("meshes");
    let textures = project.path().join("textures");
    virtual_fs::create_dir_all(&meshes).unwrap();
    virtual_fs::create_dir_all(&textures).unwrap();
    write_box(&meshes);
    write_checker(
        &textures.join("checker.png"),
        [230, 20, 20, 255],
        [20, 200, 40, 255],
    );
    write_graph(
        &project.path().join("materials/checker"),
        "textures/checker.png",
    );
    engine_state::EngineContext::new().set_global();
    engine_state::set_project_path(project.path().display().to_string());
    settings();
    let mesh = mesh_cache::import_model_to_native_default(&meshes.join("box.obj"), &meshes)
        .expect("import");
    let relative = mesh
        .strip_prefix(project.path())
        .expect("the mesh is in the project")
        .to_string_lossy()
        .replace('\\', "/");
    let mut component = StaticMeshComponent::for_mesh_asset(&relative);
    component.impostor = true;
    component.material_slots.slots = vec![StaticMeshMaterialSlot {
        source_material: Some(0),
        name: "paint".into(),
        material_asset: "materials/checker".into(),
        ..Default::default()
    }];
    let placed = || Placed {
        class_name: "StaticMeshComponent".into(),
        data: serde_json::to_value(&component).expect("the component saves"),
    };

    // Here, as the editor does it.
    let prepared = || {
        assert_eq!(
            asset_preparation::prepare_placed(project.path(), placed()).wait(),
            Ok(())
        );
        impostor_store::atlas_files(&mesh)
    };
    let atlases = prepared();
    assert_eq!(atlases.len(), 1);
    let here = virtual_fs::read_file(&atlases[0]).unwrap();

    // There, from the bytes alone.
    let input = impostor_build::bake_input(component.clone()).expect("the input");
    let work = tempfile::tempdir().unwrap();
    virtual_fs::write_file(&work.path().join("input"), &input).unwrap();
    let status = Command::new(std::env::current_exe().unwrap())
        .args([
            "another_machine_bakes_the_same_atlas_from_the_input_alone",
            "--exact",
            "--nocapture",
        ])
        .env(WORK, work.path())
        .status()
        .unwrap();
    assert!(status.success(), "the other machine's bake failed");
    let there = virtual_fs::read_file(&work.path().join("output")).unwrap();
    println!(
        "input {} KiB, atlas {} KiB here and {} KiB there",
        input.len() / 1024,
        here.len() / 1024,
        there.len() / 1024
    );
    assert!(here == there, "the two bakes differ");

    // The texture is part of what was baked: another one, another atlas.
    write_checker(
        &textures.join("checker.png"),
        [20, 20, 230, 255],
        [240, 240, 20, 255],
    );
    let atlases = prepared();
    assert_eq!(atlases.len(), 1);
    assert!(
        virtual_fs::read_file(&atlases[0]).unwrap() != here,
        "the texture did not reach the atlas"
    );
}
