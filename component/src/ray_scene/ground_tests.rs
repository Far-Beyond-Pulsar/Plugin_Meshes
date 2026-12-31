//! The boxes the ray-traced scene reports as ground meshes come, move and go.
//! Needs a device with ray queries; skips without one.

use glam::DVec3;
use helio_mesh_api::PackedVertex;
use pulsar_scene_model::Transform;

use super::crowd_tests::Stage;
use super::*;
use crate::mesh_cache::MeshSection;

/// A triangle mesh under an owner of its own at `x`.
fn mesh_at(stage: &mut Stage, x: f64, foliage_ground: bool) -> Entity {
    let vertex = |x: f32, z: f32| {
        let (up, along) = ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0]);
        PackedVertex::from_components([x, 0.0, z], up, [0.0; 2], along, 1.0)
    };
    let mut mesh = StaticMeshComponent::default();
    mesh.vertices = vec![vertex(0.0, 0.0), vertex(0.0, 1.0), vertex(1.0, 0.0)].into();
    mesh.indices = vec![0, 1, 2].into();
    mesh.mesh_sections = vec![MeshSection {
        first_index: 0,
        index_count: 3,
        material_slot: 0,
    }];
    mesh.bounds_local = [0.0, 0.0, 0.0, 1.5];
    mesh.geometry_key = MeshGeometryKey(11);
    mesh.foliage_ground = foliage_ground;
    let owner = stage.world.spawn();
    stage.world.insert(owner, Transform::default());
    let entity = stage.world.spawn();
    stage.world.insert(entity, ComponentOwner::new(owner, true));
    stage
        .world
        .insert(entity, MeshMaterials(vec![stage.material]));
    stage.world.insert(entity, mesh);
    stage.walk_to(entity, [x, 0.0, 0.0]);
    entity
}

/// Frames until `traced` meshes are in the TLAS, then what changed.
fn changes(stage: &mut Stage, traced: usize) -> Vec<[DVec3; 2]> {
    for _ in 0..8 {
        stage.frame();
        if stage.rays.instance_count() == traced {
            break;
        }
    }
    assert_eq!(stage.rays.instance_count(), traced);
    stage.rays.ground_changes().take()
}

fn covers(boxes: &[[DVec3; 2]], x: f64) -> bool {
    let p = DVec3::new(x, 0.0, 0.0);
    boxes
        .iter()
        .any(|[lo, hi]| p.cmpge(*lo).all() && p.cmple(*hi).all())
}

#[test]
fn ground_that_loads_moves_or_goes_reports_where() {
    let Some(mut stage) = Stage::new() else {
        eprintln!("skipping: no ray-query device");
        return;
    };
    mesh_at(&mut stage, 0.0, true);
    let rock = mesh_at(&mut stage, 5.0, false);
    let loaded = changes(&mut stage, 2);
    assert!(covers(&loaded, 0.0), "{loaded:?}");
    assert!(!covers(&loaded, 5.0), "a rock is no ground: {loaded:?}");
    assert!(changes(&mut stage, 2).is_empty(), "at rest");

    stage.walk_to(rock, [8.0, 0.0, 0.0]);
    assert!(changes(&mut stage, 2).is_empty());

    // A second ground streams in late, moves, and is deleted.
    let late = mesh_at(&mut stage, 20.0, true);
    let streamed = changes(&mut stage, 3);
    assert!(covers(&streamed, 20.0), "{streamed:?}");

    stage.walk_to(late, [40.0, 0.0, 0.0]);
    let moved = changes(&mut stage, 3);
    assert!(covers(&moved, 20.0) && covers(&moved, 40.0), "{moved:?}");

    stage.world.despawn(late);
    let gone = changes(&mut stage, 2);
    assert!(covers(&gone, 40.0), "{gone:?}");
}
