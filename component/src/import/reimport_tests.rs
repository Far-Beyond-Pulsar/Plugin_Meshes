//! Importing a source with several meshes again writes each one where its file
//! is now.

use super::ModelImporter;
use asset_import::db::ImportOutput;
use asset_import::{ImportRecord, Imported, Importer, OptionValues, Previous};
use std::path::{Path, PathBuf};

/// A USD file with one triangle mesh per `(name, width)`. Meshes that share a
/// name sit under different parents.
fn source(meshes: &[(&str, f32)]) -> String {
    let mut text = String::from("#usda 1.0\ndef Xform \"House\" {\n");
    for (index, (name, width)) in meshes.iter().enumerate() {
        text.push_str(&format!(
            "def Xform \"At{index}\" {{ def Mesh \"{name}\" {{\n\
             point3f[] points = [(0, 0, 0), ({width}, 0, 0), (0, 1, 0)]\n\
             int[] faceVertexCounts = [3]\n\
             int[] faceVertexIndices = [0, 1, 2]\n}} }}\n"
        ));
    }
    text.push_str("}\n");
    text
}

fn import(root: &Path, file: &str, text: &str, earlier: &[ImportOutput]) -> Imported {
    let source = root.join(file);
    std::fs::write(&source, text).unwrap();
    let previous = Previous {
        project_root: root,
        outputs: earlier,
    };
    let asset = source.with_extension("mesh");
    ModelImporter
        .import(&source, &asset, &OptionValues::new(), &previous)
        .unwrap()
}

/// `outputs` after the user renamed or moved `from` to `to`, as the import
/// record holds them.
fn moved(root: &Path, outputs: &mut [ImportOutput], from: &str, to: &str) {
    std::fs::create_dir_all(root.join(to).parent().unwrap()).unwrap();
    std::fs::rename(root.join(from), root.join(to)).unwrap();
    let output = outputs.iter_mut().find(|o| o.path == from).unwrap();
    output.path = to.to_string();
}

fn meshes_in(root: &Path) -> Vec<String> {
    let mut found = Vec::new();
    let mut folders = vec![root.to_path_buf()];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
            } else if path.extension().is_some_and(|e| e == "mesh") {
                let relative: PathBuf = path.strip_prefix(root).unwrap().into();
                found.push(relative.to_string_lossy().replace('\\', "/"));
            }
        }
    }
    found.sort();
    found
}

/// The widest x of the mesh in `file`.
fn width(root: &Path, file: &str) -> f32 {
    let bytes = std::fs::read(root.join(file)).unwrap();
    let (mesh, _) = crate::mesh_cache::decode_asset(&bytes).unwrap();
    mesh.bounds.max[0]
}

#[test]
fn renamed_and_moved_meshes_are_updated_in_place() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let first = source(&[("Door", 1.0), ("Wall", 2.0), ("Roof", 3.0)]);
    let mut outputs = import(root, "house.usda", &first, &[]).outputs;
    assert_eq!(outputs.len(), 3, "every mesh is recorded, the first too");

    // The first is the main asset; one is renamed, one moved on its own.
    moved(root, &mut outputs, "house_Door.mesh", "FrontDoor.mesh");
    moved(
        root,
        &mut outputs,
        "house_Wall.mesh",
        "walls/house_Wall.mesh",
    );

    // The source is renamed too, and gained a mesh.
    let second = source(&[("Door", 4.0), ("Wall", 5.0), ("Roof", 6.0), ("Step", 7.0)]);
    let again = import(root, "cottage.usda", &second, &outputs);

    assert_eq!(
        meshes_in(root),
        [
            "FrontDoor.mesh",
            "cottage_Step.mesh",
            "house_Roof.mesh",
            "walls/house_Wall.mesh"
        ]
    );
    assert_eq!(width(root, "FrontDoor.mesh"), 4.0);
    assert_eq!(width(root, "walls/house_Wall.mesh"), 5.0);
    assert_eq!(width(root, "house_Roof.mesh"), 6.0);
    assert_eq!(width(root, "cottage_Step.mesh"), 7.0);
    assert_eq!(again.asset, root.join("FrontDoor.mesh"));
}

#[test]
fn meshes_that_share_a_name_are_paired_in_order() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let first = source(&[("Pane", 1.0), ("Pane", 2.0)]);
    let mut outputs = import(root, "window.usda", &first, &[]).outputs;
    moved(root, &mut outputs, "window_Pane_2.mesh", "right.mesh");

    let second = source(&[("Pane", 3.0), ("Pane", 4.0), ("Pane", 5.0)]);
    import(root, "window.usda", &second, &outputs);

    assert_eq!(width(root, "window_Pane.mesh"), 3.0);
    assert_eq!(width(root, "right.mesh"), 4.0);
    // The new one takes a name no earlier mesh holds.
    assert_eq!(width(root, "window_Pane_2.mesh"), 5.0);
}

#[test]
fn a_file_another_source_made_since_is_left_alone() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let text = source(&[("Door", 1.0), ("Wall", 2.0)]);
    let outputs = import(root, "house.usda", &text, &[]).outputs;

    // Another source's record now names one of the files.
    std::fs::create_dir_all(root.join(".pulsar")).unwrap();
    std::fs::write(
        root.join(".pulsar/import_db.json"),
        r#"{"version":1,"records":[{"source":"other.usda","source_hash":"","source_size":0,
            "asset":"house_Wall.mesh","importer":"mesh"}]}"#,
    )
    .unwrap();

    let second = source(&[("Door", 3.0), ("Wall", 4.0)]);
    import(root, "house.usda", &second, &outputs);

    assert_eq!(width(root, "house_Wall.mesh"), 2.0);
    assert_eq!(width(root, "house_Wall_2.mesh"), 4.0);
    assert_eq!(width(root, "house_Door.mesh"), 3.0);
}

#[test]
fn an_import_that_fails_part_way_takes_its_new_files_away() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let first = source(&[("Door", 1.0)]);
    import(root, "house.usda", &first, &[]);
    let door = std::fs::read(root.join("house.mesh")).unwrap();

    // A folder where the third mesh belongs stops the import there.
    std::fs::create_dir(root.join("house_Roof.mesh")).unwrap();
    let second = root.join("house.usda");
    std::fs::write(
        &second,
        source(&[("Door", 2.0), ("Wall", 3.0), ("Roof", 4.0)]),
    )
    .unwrap();
    let previous = Previous {
        project_root: root,
        outputs: &[],
    };
    let failed = ModelImporter.import(
        &second,
        &root.join("house.mesh"),
        &OptionValues::new(),
        &previous,
    );

    assert!(failed.is_err());
    assert!(!root.join("house_Door.mesh").exists());
    assert!(!root.join("house_Wall.mesh").exists());
    assert_eq!(
        std::fs::read(root.join("house.mesh")).unwrap(),
        door,
        "what was there before is left"
    );
}

#[test]
fn a_new_import_takes_the_files_unit_and_an_older_one_keeps_its_size() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let file = root.join("crate.usda");
    let text =
        source(&[("Box", 100.0)]).replacen("usda 1.0\n", "usda 1.0\n(metersPerUnit = 0.01)\n", 1);
    std::fs::write(&file, text).unwrap();
    let asset = root.join("crate.mesh");
    // The options of the import window for a file, as the import service runs them.
    let run = |earlier: Option<&ImportRecord>| {
        let mut options = ModelImporter.stored_options(
            &asset,
            "usda",
            Some(&serde_json::json!({ "file_units": "auto" })),
        );
        ModelImporter.settle_options(&mut options, &asset, earlier);
        let previous = Previous {
            project_root: root,
            outputs: &[],
        };
        ModelImporter
            .import(&file, &asset, &options, &previous)
            .unwrap();
        (
            ModelImporter.serialize_options(&options),
            width(root, "crate.mesh"),
        )
    };
    let record = |options| ImportRecord {
        source: "crate.usda".into(),
        source_hash: String::new(),
        source_size: 0,
        asset: "crate.mesh".into(),
        importer: "mesh".into(),
        options: Some(options),
        outputs: Vec::new(),
        companions: Vec::new(),
    };

    let (kept, size) = run(None);
    assert_eq!(kept["file_units"], "file");
    assert_eq!(size, 1.0);

    // A record made before the option existed, with the scale set by hand.
    let (older, size) = run(Some(&record(serde_json::json!({ "import_scale": 0.01 }))));
    assert_eq!(older["file_units"], "ignore");
    assert_eq!(size, 100.0);
    assert_eq!(run(Some(&record(older))).1, 100.0);
    assert_eq!(run(Some(&record(kept))).1, 1.0);

    // Its file is there and no record says how it was made.
    assert_eq!(run(None).1, 100.0);
}
