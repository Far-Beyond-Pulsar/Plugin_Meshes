//! What a plant's Clade is cooked from (`.agents/CLADE_PLAN.md`, "What the cook's cache key holds"): the source file, its
//! edit layer and the cook's revisions. A project's settings are not in it, so two projects with the same plant
//! and different rendering settings share one cook.
//!
//! No GPU. Run with `--features meshes_plugin/prepare`.
#![cfg(feature = "prepare")]

use std::path::{Path, PathBuf};

use engine_state::settings::{NS_PROJECT, global_config};
use helio_clade_format::source::{
    IDENTITY, MaterialRole, Piece, Placement, PlantSource, Prototype, SourceMaterial, SourceMesh,
    SourceVertex,
};
use meshes_component::clade_store;
// The plugin as the editor links it: its root, with every registration.
use meshes_plugin as _;

/// A leaf of 32 triangles, placed twice.
fn plant() -> PlantSource {
    let n = 4u32;
    let mut leaf = SourceMesh::default();
    for y in 0..=n {
        for x in 0..=n {
            let (u, v) = (x as f32 / n as f32, y as f32 / n as f32);
            leaf.vertices.push(SourceVertex {
                position: [0.05 * (u - 0.5), 0.08 * v, 0.004 * (u * 5.0).sin()],
                normal: [0.0, 0.0, 1.0],
                uv: [u, v],
            });
        }
    }
    for y in 0..n {
        for x in 0..n {
            let i = y * (n + 1) + x;
            leaf.triangles
                .extend([[i, i + 1, i + n + 2], [i, i + n + 2, i + n + 1]]);
        }
    }
    leaf.triangle_material = vec![0; leaf.triangles.len()];
    let mut aside = IDENTITY;
    aside[0][3] = 1.0;
    PlantSource {
        materials: vec![SourceMaterial {
            name: "leaf".into(),
            role: MaterialRole::Foliage,
            albedo: "leaf.png".into(),
            base_color: [0.2, 0.5, 0.1],
            alpha_cutoff: Some(0.5),
            two_sided: true,
            opacity: None,
        }],
        meshes: vec![leaf],
        prototypes: vec![Prototype {
            pieces: vec![Piece {
                mesh: 0,
                transform: IDENTITY,
            }],
        }],
        placements: vec![
            Placement {
                prototype: 0,
                transform: IDENTITY,
            },
            Placement {
                prototype: 0,
                transform: aside,
            },
        ],
    }
}

/// How many Clade cooks this process has run.
fn cooks() -> usize {
    editor_task_queue::global()
        .snapshots()
        .iter()
        .filter(|task| task.title.starts_with("Prepare Clade"))
        .count()
}

/// Prepares `source` of `project` and returns how many cooks that took.
fn prepare(project: &Path, source: &Path) -> usize {
    let before = cooks();
    let report =
        asset_preparation::prepare_all(project, std::slice::from_ref(&source.to_path_buf()));
    assert!(report.succeeded(), "{:?}", report.failures);
    cooks() - before
}

/// The files a cook makes beside `source`: the plant and its composed form (the report holds how long it took).
fn made(source: &Path) -> [Vec<u8>; 2] {
    let store = clade_store::Store::of(source, None);
    [store.beside.clone(), store.composed().beside]
        .map(|path| std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
}

/// Moves every number and switch of the project's settings off its value; returns the changed keys by owner.
fn change_every_project_setting() -> Vec<String> {
    use engine_state::settings::ConfigValue;
    let mut changed = Vec::new();
    for (ns, owner) in global_config().list_all_owners() {
        let owner = owner.join("/");
        let Some(handle) = (ns == NS_PROJECT)
            .then(|| global_config().owner_handle(&ns, &owner))
            .flatten()
        else {
            continue;
        };
        for setting in handle.list_settings() {
            let others: Vec<ConfigValue> = match &setting.current_value {
                ConfigValue::Bool(on) => vec![ConfigValue::Bool(!on)],
                ConfigValue::Float(n) => [n * 2.0, n * 0.5, n + 1.0]
                    .into_iter()
                    .map(ConfigValue::Float)
                    .collect(),
                ConfigValue::Int(n) => [n + 1, n - 1].into_iter().map(ConfigValue::Int).collect(),
                _ => continue,
            };
            // The first value the setting's range takes.
            if others.into_iter().any(|value| {
                value != setting.current_value && handle.set(&setting.key, value).is_ok()
            }) {
                changed.push(format!("{owner}.{}", setting.key));
            }
        }
    }
    changed
}

#[test]
fn projects_with_the_same_plant_and_other_settings_share_its_cook() {
    pulsar_settings::register_all_settings(global_config());
    let folder = tempfile::tempdir().unwrap();
    let place = |project: &str| -> (PathBuf, PathBuf) {
        let root = folder.path().join(project);
        let source = root.join("trees").join("beech.plantsrc");
        std::fs::create_dir_all(source.parent().unwrap()).unwrap();
        std::fs::write(&source, plant().encode().unwrap()).unwrap();
        (root, source)
    };

    let (first, first_source) = place("first");
    assert_eq!(
        prepare(&first, &first_source),
        1,
        "a plant with no cooked file is cooked"
    );
    let cooked = made(&first_source);
    assert_eq!(
        prepare(&first, &first_source),
        0,
        "a current plant is no work"
    );

    let changed = change_every_project_setting();
    for key in ["clade.level_error", "clade.max_boost", "clade.temporal"] {
        assert!(
            changed.iter().any(|k| k == key),
            "{key} was not changed: {changed:?}"
        );
    }
    for owner in ["rendering.", "impostors."] {
        assert!(
            changed.iter().any(|k| k.starts_with(owner)),
            "no {owner} setting was changed: {changed:?}"
        );
    }
    assert_eq!(
        prepare(&first, &first_source),
        0,
        "a changed setting does not cook again"
    );

    // The cooked files carried to another project are current there.
    let (second, second_source) = place("second");
    for extension in ["clade", "cladevg"] {
        std::fs::copy(
            first_source.with_extension(extension),
            second_source.with_extension(extension),
        )
        .unwrap();
    }
    assert_eq!(
        prepare(&second, &second_source),
        0,
        "another project takes the cook as it is"
    );

    // And a cook under the changed settings makes the same bytes.
    let (third, third_source) = place("third");
    assert_eq!(prepare(&third, &third_source), 1);
    assert!(
        made(&third_source) == cooked,
        "the settings do not reach the cooked data"
    );

    // What is in the key does cook again: the source's bytes.
    let mut edited = plant();
    edited.placements.pop();
    std::fs::write(&first_source, edited.encode().unwrap()).unwrap();
    assert_eq!(
        prepare(&first, &first_source),
        1,
        "a changed source is cooked again"
    );
    assert!(made(&first_source) != cooked);
}
