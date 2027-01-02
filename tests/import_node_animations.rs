//! Import of a model without a skin whose animations move its nodes: the
//! moving parts keep their clips as a rigid rig, when the import asks for it.
//!
//! What each vertex must do follows from the source's node tree alone: at any
//! time it is at its node's world transform times its own position. The
//! expected positions here are worked out by hand from the nodes below, not
//! from the importer's bones.

// The plugin as a game links it: its root, with every registration.

#![expect(clippy::disallowed_methods)]

use meshes_plugin as _;

// The meshes' model importer registers itself with the import service.
use meshes_component as _;

use std::path::Path;

use asset_import::{ImportOutput, Imported, OptionValues, Previous, importer_for};
use meshes_component::import::settings::RIG_NODE_ANIMATIONS;
use skeletal_assets::animation::evaluate_world_transforms;
use skeletal_assets::assets::{
    AnimSeqAsset, SkeletonAsset, load_animseq_asset, load_skeleton_asset,
};
use skeletal_assets::skinning::{joint_matrices, skin_lod};
use skeletal_assets::skmesh::{
    SkeletalMeshAsset, load_skmesh_asset, save_skmesh_asset, validate_mesh,
};

// ── The model ──────────────────────────────────────────────────────────────

fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let n = (0..3).fold(0u32, |n, i| n << 8 | u32::from(*chunk.get(i).unwrap_or(&0)));
        for i in 0..4 {
            out.push(if i <= chunk.len() {
                ALPHABET[(n >> (18 - 6 * i) & 63) as usize] as char
            } else {
                '='
            });
        }
    }
    out
}

/// A ship: a still hull two units up, a landing gear on a pivot at the hull's
/// (1, 0, 0), and three parts beside it. Every mesh is the triangle (0,0),
/// (1,0), (0,1) facing +Z.
///
/// `Deploy` (one second) turns the pivot 90 degrees about Z, lifts the
/// mirrored part three units and grows `Lamp` from nothing. It also keys
/// `Crate`, but only with the value it rests at, as exporters do.
fn ship() -> String {
    let half = std::f32::consts::FRAC_PI_4;
    let f32s =
        |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let parts = [
        f32s(&[0., 0., 0., 1., 0., 0., 0., 1., 0.]),
        f32s(&[0., 0., 1., 0., 0., 1., 0., 0., 1.]),
        f32s(&[0., 1.]),
        f32s(&[0., 0., 0., 1., 0., 0., half.sin(), half.cos()]),
        f32s(&[-5., 0., 0., -5., 3., 0.]),
        f32s(&[5., 0., 0., 5., 0., 0.]),
        f32s(&[0., 0., 0., 1., 1., 1.]),
        [0u16, 1, 2].iter().flat_map(|v| v.to_le_bytes()).collect(),
    ];
    let (mut buffer, mut views) = (Vec::new(), Vec::new());
    for part in &parts {
        views.push(format!(
            r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#,
            buffer.len(),
            part.len()
        ));
        buffer.extend_from_slice(part);
    }
    let mesh = |name: &str, material: u32| {
        format!(
            r#"{{"name":"{name}","primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1}},"indices":7,"material":{material}}}]}}"#
        )
    };
    let channel = |sampler: u32, node: u32, path: &str| {
        format!(r#"{{"sampler":{sampler},"target":{{"node":{node},"path":"{path}"}}}}"#)
    };
    format!(
        r#"{{
  "asset": {{"version":"2.0"}}, "scene": 0, "scenes": [{{"nodes":[0,3,4,5]}}],
  "nodes": [
    {{"name":"Hull","mesh":0,"translation":[0,2,0],"children":[1]}},
    {{"name":"GearPivot","translation":[1,0,0],"children":[2]}},
    {{"name":"Strut","mesh":1,"translation":[0,-1,0]}},
    {{"name":"Crate","mesh":1,"translation":[5,0,0]}},
    {{"name":"Mirrored","mesh":1,"translation":[-5,0,0],"scale":[-1,1,1]}},
    {{"name":"Lamp","mesh":1,"translation":[8,0,0],"scale":[0,0,0]}}
  ],
  "materials": [{{"name":"Paint"}},{{"name":"Metal"}}],
  "meshes": [{},{}],
  "animations": [{{"name":"Deploy","channels":[{},{},{},{}],"samplers":[
    {{"input":2,"output":3}},{{"input":2,"output":4}},{{"input":2,"output":5}},{{"input":2,"output":6}}]}}],
  "buffers": [{{"byteLength":{},"uri":"data:application/octet-stream;base64,{}"}}],
  "bufferViews": [{}],
  "accessors": [
    {{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}},
    {{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}},
    {{"bufferView":2,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]}},
    {{"bufferView":3,"componentType":5126,"count":2,"type":"VEC4"}},
    {{"bufferView":4,"componentType":5126,"count":2,"type":"VEC3"}},
    {{"bufferView":5,"componentType":5126,"count":2,"type":"VEC3"}},
    {{"bufferView":6,"componentType":5126,"count":2,"type":"VEC3"}},
    {{"bufferView":7,"componentType":5123,"count":3,"type":"SCALAR"}}
  ]
}}"#,
        mesh("HullMesh", 0),
        mesh("PartMesh", 1),
        channel(0, 1, "rotation"),
        channel(1, 4, "translation"),
        channel(2, 3, "translation"),
        channel(3, 5, "scale"),
        buffer.len(),
        base64(&buffer),
        views.join(",")
    )
}

// ── Helpers ────────────────────────────────────────────────────────────────

fn import(
    root: &Path,
    document: &str,
    rig: bool,
    scale: f64,
    previous: &[ImportOutput],
) -> Imported {
    let source = root.join("ship.gltf");
    std::fs::write(&source, document).unwrap();
    let mut options = OptionValues::new();
    options.insert(RIG_NODE_ANIMATIONS.into(), Box::new(rig));
    options.insert("import_scale".into(), Box::new(scale));
    importer_for("gltf")
        .unwrap()
        .import(
            &source,
            &root.join("ship.mesh"),
            &options,
            &Previous {
                project_root: root,
                outputs: previous,
            },
        )
        .unwrap()
}

struct Set {
    skeleton: SkeletonAsset,
    mesh: SkeletalMeshAsset,
    clip: AnimSeqAsset,
}

fn load(root: &Path, imported: &Imported) -> Set {
    let path = |kind: &str| {
        let found: Vec<_> = imported.outputs.iter().filter(|o| o.kind == kind).collect();
        assert_eq!(found.len(), 1, "one {kind}");
        root.join(&found[0].path)
    };
    assert_eq!(imported.asset, path("skmesh"));
    Set {
        skeleton: load_skeleton_asset(&path("skeleton")).unwrap(),
        mesh: load_skmesh_asset(&path("skmesh")).unwrap(),
        clip: load_animseq_asset(&path("animseq")).unwrap(),
    }
}

/// Every vertex of the mesh at `time`, a triangle a part.
fn posed(set: &Set, time: f32) -> Vec<[[f32; 3]; 3]> {
    let world = evaluate_world_transforms(&set.skeleton.skeleton(), &set.clip.clip, time);
    let lod = &set.mesh.lods[0];
    let vertices = skin_lod(lod, &joint_matrices(&set.mesh, &world));
    vertices
        .chunks_exact(3)
        .map(|part| {
            std::array::from_fn(|n| [part[n].position.x, part[n].position.y, part[n].position.z])
        })
        .collect()
}

#[track_caller]
fn assert_parts(actual: &[[[f32; 3]; 3]], expected: &[[[f32; 3]; 3]], scale: f32) {
    assert_eq!(actual.len(), expected.len());
    for part in expected {
        let near = |a: &[[f32; 3]; 3]| {
            a.iter()
                .flatten()
                .zip(part.iter().flatten())
                .all(|(a, e)| (a - e * scale).abs() < 1e-4)
        };
        assert!(
            actual.iter().any(near),
            "no part at {part:?} (x{scale}) in {actual:?}"
        );
    }
}

// ── Tests ──────────────────────────────────────────────────────────────────

#[test]
fn a_skinless_models_parts_follow_their_nodes() {
    for scale in [1.0, 2.0] {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let imported = import(root, &ship(), true, scale, &[]);
        let set = load(root, &imported);
        assert!(validate_mesh(&set.mesh, Some(&set.skeleton.skeleton())).is_empty());
        assert_eq!(set.mesh.skeleton.as_ref(), Some(&set.skeleton.id));
        assert_eq!(set.clip.skeleton.as_ref(), Some(&set.skeleton.id));
        assert_eq!(set.clip.clip.name, "Deploy");
        assert!(
            set.clip
                .clip
                .orphan_tracks(&set.skeleton.skeleton())
                .is_empty()
        );

        // The hull and the crate, which only repeats its rest value, share the
        // still joint; the strut, the mirrored part and the lamp have their own.
        let joints: Vec<&str> = set.mesh.joints.iter().map(|j| j.bone.as_str()).collect();
        assert_eq!(joints.len(), 4, "{joints:?}");
        assert!(
            ["Strut", "Mirrored", "Lamp"]
                .iter()
                .all(|name| joints.contains(name))
        );
        assert!(!set.skeleton.bones.iter().any(|bone| bone.id == "Crate"));

        let hull = [[0., 2., 0.], [1., 2., 0.], [0., 3., 0.]];
        let still = [[5., 0., 0.], [6., 0., 0.], [5., 1., 0.]];
        let nothing = [[8., 0., 0.]; 3];
        let scale = scale as f32;
        assert_parts(
            &posed(&set, 0.0),
            &[
                hull,
                [[1., 1., 0.], [2., 1., 0.], [1., 2., 0.]],
                still,
                [[-5., 0., 0.], [-6., 0., 0.], [-5., 1., 0.]],
                nothing,
            ],
            scale,
        );
        // The pivot is at (1, 2); a point (x, y) from it goes to (-y, x).
        assert_parts(
            &posed(&set, 1.0),
            &[
                hull,
                [[2., 2., 0.], [2., 3., 0.], [1., 2., 0.]],
                still,
                [[-5., 3., 0.], [-6., 3., 0.], [-5., 4., 0.]],
                [[8., 0., 0.], [9., 0., 0.], [8., 1., 0.]],
            ],
            scale,
        );
        // Half way the strut's far corner is on the pivot's own height: it is
        // sqrt(2) from it, at -45 degrees turned by 45.
        let corner = [1.0 + std::f32::consts::SQRT_2, 2.0, 0.0].map(|v| v * scale);
        assert!(
            posed(&set, 0.5)
                .iter()
                .flatten()
                .any(|p| p.iter().zip(corner).all(|(a, e)| (a - e).abs() < 1e-4))
        );

        // A triangle still winds around its normal, the mirrored one too.
        let lod = &set.mesh.lods[0];
        for triangle in lod.indices.chunks_exact(3) {
            let [a, b, c] = std::array::from_fn(|n| &lod.vertices[triangle[n] as usize]);
            let edge = |to: &skeletal_assets::skmesh::SkinnedVertex| {
                [
                    to.position[0] - a.position[0],
                    to.position[1] - a.position[1],
                ]
            };
            let (u, v) = (edge(b), edge(c));
            assert!((u[0] * v[1] - u[1] * v[0]) * a.normal[2] > 0.0);
        }
    }
}

#[test]
fn without_the_option_the_model_is_the_static_mesh_it_was() {
    let dir = tempfile::tempdir().unwrap();
    let imported = import(dir.path(), &ship(), false, 1.0, &[]);
    assert!(imported.outputs.iter().all(|output| output.kind == "mesh"));
    assert!(imported.asset.extension().is_some_and(|ext| ext == "mesh"));
    // What the import leaves out has a name to report.
    let scene = helio_asset_compat::load_scene_bytes_with_config(
        ship().as_bytes(),
        "gltf",
        None,
        helio_asset_compat::LoadConfig::default(),
    )
    .unwrap();
    assert_eq!(scene.unrigged_animations, ["Deploy"]);
}

#[test]
fn a_model_whose_keys_only_repeat_its_rest_pose_stays_static() {
    // One channel: the crate's, which holds it where it is.
    let document = ship();
    let from = document.find(r#""channels":["#).unwrap();
    let to = document[from..].find(r#"],"samplers""#).unwrap() + from;
    let document = format!(
        r#"{}"channels":[{{"sampler":2,"target":{{"node":3,"path":"translation"}}}}{}"#,
        &document[..from],
        &document[to..]
    );
    let dir = tempfile::tempdir().unwrap();
    let imported = import(dir.path(), &document, true, 1.0, &[]);
    assert!(imported.outputs.iter().all(|output| output.kind == "mesh"));
}

#[test]
fn the_rig_takes_the_sources_materials_and_keeps_its_ids_and_the_users_edits() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let first = import(root, &ship(), true, 1.0, &[]);
    let set = load(root, &first);

    // The whole model is one part of the import, a slot per source material.
    assert_eq!(first.parts.len(), 1);
    assert_eq!(first.parts[0].asset, first.asset);
    let names: Vec<_> = set
        .mesh
        .material_slots
        .iter()
        .map(|s| s.name.as_str())
        .collect();
    assert_eq!(names, ["Paint", "Metal"]);
    assert_eq!(first.parts[0].slots, [Some(0), Some(1)]);
    assert_eq!(
        first.surfaces.len(),
        2,
        "what the companions make materials from"
    );

    // What a companion made fills the empty slot only.
    let mut mine = set.mesh.clone();
    mine.material_slots[0].material = Some("materials/mine.mat".into());
    save_skmesh_asset(&first.asset, &mine).unwrap();
    importer_for("gltf")
        .unwrap()
        .assign_default_materials(
            &first.asset,
            &[(0, "made/paint.mat".into()), (1, "made/metal.mat".into())],
        )
        .unwrap();

    let second = import(root, &ship(), true, 1.0, &first.outputs);
    assert_eq!(
        second.outputs, first.outputs,
        "the same ids at the same paths"
    );
    let materials: Vec<_> = load(root, &second)
        .mesh
        .material_slots
        .iter()
        .map(|slot| slot.material.clone().unwrap())
        .collect();
    assert_eq!(materials, ["materials/mine.mat", "made/metal.mat"]);
}

#[test]
fn a_source_that_gains_a_skin_leaves_the_node_rigs_files_alone() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let nodes = import(root, &ship(), true, 1.0, &[]);
    let before = std::fs::read(&nodes.asset).unwrap();
    let skins = include_str!("fixtures/multi_skin.gltf");
    let imported = import(root, skins, true, 1.0, &nodes.outputs);
    assert_ne!(imported.asset, nodes.asset);
    assert_eq!(std::fs::read(&nodes.asset).unwrap(), before);
    for output in &nodes.outputs {
        assert!(
            imported.outputs.contains(output),
            "still recorded: {output:?}"
        );
    }
    assert!(
        imported
            .outputs
            .iter()
            .any(|output| output.source_skin == Some(0))
    );
}
