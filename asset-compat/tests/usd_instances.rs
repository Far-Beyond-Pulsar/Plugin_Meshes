//! A USD that draws a mesh several times: baked, held to a limit counting
//! every placement, or kept as one part with placements.

#![expect(clippy::disallowed_methods)]

use std::fs;

use helio_asset_compat::{load_scene_file_with_config, ConvertedScene, LoadConfig};

/// A leaf drawn three times under nested transforms, and a trunk once.
const PLANT: &str = r#"#usda 1.0
def Xform "Plant" {
    class "Leaf" {
        def Mesh "Blade" {
            point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
        }
    }
    def Mesh "Trunk" {
        point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 4, 0), (0, 4, 0)]
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
    }
    def Xform "Branch" {
        double3 xformOp:translate = (10, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Xform "Twig" {
            float3 xformOp:scale = (2, 2, 2)
            uniform token[] xformOpOrder = ["xformOp:scale"]
            def "A" (references = </Plant/Leaf>) {}
            def "B" (references = </Plant/Leaf>) {
                double3 xformOp:translate = (0, 1, 0)
                uniform token[] xformOpOrder = ["xformOp:translate"]
            }
        }
    }
    def "C" (references = </Plant/Leaf>) {}
}
"#;

fn load(name: &str, config: LoadConfig) -> helio_asset_compat::Result<ConvertedScene> {
    let dir =
        std::env::temp_dir().join(format!("helio_asset_compat_{name}_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("plant.usda"), PLANT).unwrap();
    let scene = load_scene_file_with_config(dir.join("plant.usda"), config);
    let _ = fs::remove_dir_all(&dir);
    scene
}

fn keeping() -> LoadConfig {
    LoadConfig {
        merge_meshes: true,
        keep_instances: true,
        ..LoadConfig::default()
    }
}

/// The placed positions of every vertex of the part named like `name`.
fn placed(scene: &ConvertedScene, name: &str, scale: f32) -> Vec<glam::Vec3> {
    scene
        .instances
        .iter()
        .filter(|i| scene.parts[i.part].name.contains(name))
        .flat_map(|i| {
            scene.parts[i.part]
                .vertices
                .iter()
                .map(move |v| i.transform.transform_point3(glam::Vec3::from(v.position)) / scale)
        })
        .collect()
}

#[test]
fn repeated_meshes_are_one_part_each_with_their_placements() {
    for scale in [1.0, 0.5] {
        let scene = load(
            &format!("instances_{}", (scale * 10.0) as u32),
            LoadConfig {
                import_scale: glam::Vec3::splat(scale),
                ..keeping()
            },
        )
        .unwrap();
        assert_eq!(scene.parts.len(), 2);
        assert_eq!(scene.instances.len(), 4);
        assert!(scene.meshes.is_empty() && scene.sectioned_mesh.is_none());
        let leaves = placed(&scene, "Blade", scale);
        // The far corner of the leaf moved up the twig: (1, 1, 0) doubled,
        // then out along the branch.
        for expected in [
            glam::Vec3::new(12.0, 2.0, 0.0),
            glam::Vec3::new(10.0, 4.0, 0.0),
            glam::Vec3::new(1.0, 0.0, 0.0),
        ] {
            assert!(
                leaves.iter().any(|p| p.distance(expected) < 1e-4),
                "{expected} is missing from {leaves:?}"
            );
        }
    }
}

#[test]
fn without_keeping_instances_each_placement_is_baked() {
    let scene = load(
        "baked",
        LoadConfig {
            merge_meshes: true,
            ..LoadConfig::default()
        },
    )
    .unwrap();
    assert!(scene.instances.is_empty());
    assert_eq!(scene.parts.len(), 4);
    let merged = scene.sectioned_mesh.unwrap();
    let triangles: usize = merged.sections.iter().map(|s| s.indices.len() / 3).sum();
    assert_eq!(triangles, 5);
}

#[test]
fn the_bake_limit_counts_every_placement_and_spares_kept_instances() {
    // Four triangles held, five drawn.
    let limited = |keep_instances, limit| {
        let config = LoadConfig {
            keep_instances,
            baked_instance_budget: Some(limit),
            ..keeping()
        };
        load("limit", config).err().map(|e| e.to_string())
    };
    let error = limited(false, 4).expect("five triangles are over four");
    for part in ["5 triangles", "limit of 4", "Keep instances"] {
        assert!(error.contains(part), "{part}: {error}");
    }
    assert!(limited(false, 5).is_none());
    assert!(limited(true, 4).is_none());
}
