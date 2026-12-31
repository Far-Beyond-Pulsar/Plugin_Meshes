use engine_backend::scene::level_streaming::sources;
use helio_mesh_api::write_mesh_instances;
use pulsar_world_registry::SessionKind;
use serde_json::json;

use super::*;
use crate::components::MeshAssetPath;

/// A host with sets, in a world of its own.
struct Test {
    host: InstancedMeshHost,
    world: World,
    scope: SessionScope,
    files: tempfile::TempDir,
}

impl Test {
    /// In a game of a level with 64 m cells and a 256 m range.
    fn streaming() -> Self {
        let mut test = Self::editor();
        test.scope.set_settings(json!({
            "level_streaming": true, "streaming_cell_size": 64.0, "streaming_load_range": 256.0
        }));
        publish(&test.world, &mut test.scope);
        test
    }

    /// Where no game runs: nothing says how the level streams.
    fn editor() -> Self {
        Self {
            host: InstancedMeshHost::new(),
            world: World::new(),
            scope: SessionScope::new(SessionKind::PlayInEditor),
            files: tempfile::tempdir().unwrap(),
        }
    }

    /// A set of `mesh`, `radius` metres from its origin to its furthest vertex, at each of
    /// `at` along x, read and loaded.
    fn set(&mut self, mesh: &str, radius: f32, at: &[f32], draw_distance: f32) -> Entity {
        let records = at.iter().map(|&x| {
            let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            MeshInstanceRecord::new([x, 0.0, 0.0], axes, 0).unwrap()
        });
        let mut named = [(String::new(), records.collect::<Vec<_>>())];
        let mut bytes = Vec::new();
        write_mesh_instances(&mut bytes, &mut named).unwrap();
        let index = MeshInstanceIndex::read(&mut std::io::Cursor::new(&bytes)).unwrap();
        let cells = index.sets[0].cells.len() as u32;
        let reach = index.sets[0]
            .cells
            .iter()
            .map(|cell| {
                let own = &named[0].1[cell.first as usize..][..cell.count as usize];
                MeshSetCell::new(cell, own, 0, 0).reach
            })
            .collect();
        let entity = self.world.spawn();
        let authored = InstancedMeshComponent {
            mesh_asset: MeshAssetPath::new(mesh),
            draw_distance,
            ..Default::default()
        };
        let placements = Arc::new(Placements {
            path: self.files.path().join("unused"),
            index: Arc::new(index),
            set: 0,
            reach: RwLock::new(reach),
            clumps: Default::default(),
            mesh: Default::default(),
        });
        self.host.distance.radii.insert(
            authored.mesh_asset.as_str().trim().to_owned(),
            Radius::Read(Some(radius)),
        );
        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        self.host.sets.insert(
            entity,
            Set {
                owner: entity,
                source: Source {
                    path: placements.path.clone(),
                    set: 0,
                },
                want: want_of(&authored),
                released: true,
                authored,
                load: 0,
                state: Loading::Placed {
                    placements,
                    records: Range { start: 0, len: 0 },
                    cells: Range {
                        start: 0,
                        len: cells,
                    },
                    cells_asked: cells,
                    cells_held: cells,
                },
                object: identity,
                judged: identity,
                prev_object: identity,
                shown: true,
            },
        );
        self.host.distance.stale = true;
        entity
    }

    /// A frame with the source at `x`, and a camera that shows a 1 m sphere 1 m away `pixels`
    /// wide: writes what the host would.
    fn frame(&mut self, x: f64, pixels: f32) {
        sources::collect(&self.world, vec![StreamingSource::at([x, 0.0, 0.0])]);
        let mut writes = Vec::new();
        self.host
            .follow_distance(&self.world, Some(pixels), false, &mut writes);
        for (entity, write) in writes {
            match write {
                Write::Want(want) => {
                    self.world.insert(entity, OwnedGeometryWants(vec![want]));
                }
                Write::Release => {
                    self.world.remove::<OwnedGeometryWants>(entity);
                }
                _ => unreachable!("only wants"),
            }
        }
    }

    fn holds(&self, set: Entity) -> bool {
        let want = self.world.get::<OwnedGeometryWants>(set).is_some();
        assert_eq!(want, !self.host.sets[&set].released);
        want
    }

    /// The meshes the owned geometry's host is asked to hold.
    fn meshes(&self) -> usize {
        OwnedGeometryHost::wanted(&self.world).len()
    }
}

#[test]
fn a_far_set_lets_go_of_its_mesh_and_takes_it_again_before_it_is_in_range() {
    let mut test = Test::streaming();
    let set = test.set("a.mesh", 0.1, &[0.0], 0.0);
    test.frame(0.0, 1000.0);
    assert!(test.holds(set));
    test.frame(360.0, 1000.0);
    assert!(test.holds(set), "not past one and a half ranges");
    test.frame(1000.0, 1000.0);
    assert!(!test.holds(set));
    assert_eq!(test.meshes(), 0);
    test.frame(360.0, 1000.0);
    assert!(!test.holds(set), "no flapping");
    test.frame(310.0, 1000.0);
    assert!(test.holds(set), "back before the range of 256 m");
    assert_eq!(test.meshes(), 1);
}

#[test]
fn a_level_that_does_not_stream_and_the_editor_keep_every_mesh() {
    let mut test = Test::editor();
    let set = test.set("a.mesh", 0.1, &[0.0], 0.0);
    test.frame(100_000.0, 1000.0);
    assert!(test.holds(set));

    test.scope.set_settings(json!({"level_streaming": false}));
    publish(&test.world, &mut test.scope);
    test.frame(200_000.0, 1000.0);
    assert!(test.holds(set));

    // A game that ends leaves the world to the editor, which has it all again.
    let mut test = Test::streaming();
    let set = test.set("a.mesh", 0.1, &[0.0], 0.0);
    test.frame(100_000.0, 1000.0);
    assert!(!test.holds(set));
    test.scope.clear_resources();
    test.frame(100_000.0, 1000.0);
    assert!(test.holds(set));
}

#[test]
fn large_pieces_stay_while_they_are_seen() {
    let mut test = Test::streaming();
    let pebble = test.set("pebble.mesh", 0.1, &[0.0], 0.0);
    let cliff = test.set("cliff.mesh", 30.0, &[0.0], 0.0);
    let culled = test.set("culled.mesh", 30.0, &[0.0], 600.0);
    test.frame(2000.0, 1000.0);
    assert!(!test.holds(pebble));
    assert!(test.holds(cliff), "a pixel or more");
    assert!(!test.holds(culled), "beyond its draw distance");

    // Seen by nothing, a large piece still comes in from further out.
    let mut test = Test::streaming();
    let pebble = test.set("pebble.mesh", 0.1, &[0.0], 0.0);
    let cliff = test.set("cliff.mesh", 30.0, &[0.0], 0.0);
    test.frame(660.0, 0.001);
    assert!(!test.holds(pebble));
    assert!(test.holds(cliff));
}

#[test]
fn sets_of_one_mesh_keep_it_while_any_of_them_is_wanted() {
    let mut test = Test::streaming();
    let near = test.set("a.mesh", 0.1, &[0.0], 0.0);
    let far = test.set("a.mesh", 0.1, &[5000.0], 0.0);
    test.frame(0.0, 1000.0);
    assert!(test.holds(near) && test.holds(far));
    assert_eq!(test.meshes(), 1);
    test.frame(2500.0, 1000.0);
    assert!(!test.holds(near) && !test.holds(far));
    test.frame(5000.0, 1000.0);
    assert!(test.holds(near) && test.holds(far));
}

#[test]
fn returning_meshes_are_asked_for_nearest_first_a_few_a_frame() {
    let mut test = Test::streaming();
    let sets: Vec<Entity> = (0..MESHES_A_FRAME + 2)
        .map(|i| test.set(&format!("{i}.mesh"), 0.1, &[i as f32 * 10.0], 0.0))
        .collect();
    test.frame(0.0, 1000.0);
    let held: Vec<bool> = sets.iter().map(|&set| test.holds(set)).collect();
    assert_eq!(
        held,
        [[true; MESHES_A_FRAME].as_slice(), &[false; 2]].concat()
    );
    test.frame(0.0, 1000.0);
    assert_eq!(test.meshes(), sets.len());
}

#[test]
fn a_set_whose_records_are_not_read_is_left_alone() {
    let mut test = Test::streaming();
    let set = test.set("a.mesh", 0.1, &[0.0], 0.0);
    let Loading::Placed { cells_held, .. } = &mut test.host.sets.get_mut(&set).unwrap().state
    else {
        unreachable!()
    };
    *cells_held = 0;
    test.frame(0.0, 1000.0);
    assert!(!test.holds(set), "not asked for before it is judged");
}

/// Run with `--nocapture` for the times.
#[test]
fn frames_in_which_nothing_moves_walk_no_cells() {
    let mut test = Test::streaming();
    // 1,500 groups of 40 cells each.
    let at: Vec<f32> = (0..40).map(|i| i as f32 * 100.0).collect();
    for i in 0..1500 {
        test.set(&format!("{i}.mesh"), 0.1, &at, 0.0);
    }
    while test.host.distance.stale {
        test.frame(100_000.0, 1000.0);
    }
    let judged = test.host.distance.judged;
    let start = Instant::now();
    for _ in 0..1000 {
        test.frame(100_001.0, 1000.0);
    }
    let idle = start.elapsed() / 1000;
    assert_eq!(test.host.distance.judged, judged);
    let start = Instant::now();
    test.frame(100_010.0, 1000.0);
    let walk = start.elapsed();
    assert_eq!(test.host.distance.judged, judged + 1);
    println!("an idle frame {idle:?}, a walk of 60,000 cells {walk:?}");
}

#[test]
fn a_set_that_is_carried_away_lets_go_of_its_mesh() {
    let mut test = Test::streaming();
    let set = test.set("a.mesh", 0.1, &[0.0], 0.0);
    test.frame(0.0, 1000.0);
    let judged = test.host.distance.judged;
    test.host.sets.get_mut(&set).unwrap().object[0][3] = 1.0;
    test.frame(0.0, 1000.0);
    assert_eq!(
        test.host.distance.judged, judged,
        "a metre is no reason to look"
    );
    test.host.sets.get_mut(&set).unwrap().object[0][3] = 5000.0;
    test.frame(0.0, 1000.0);
    assert!(!test.holds(set));
}
