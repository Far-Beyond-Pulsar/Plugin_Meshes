//! The visibility builder, and baking with it on a renderer's device.

use std::sync::Arc;

use helio_mesh_api::BakedPvsData;
use pulsar_nebula::bakers::core::{BakePass, NullReporter, SceneGeometry};
use pulsar_nebula::bakers::visibility::{PvsBaker, PvsGrid, PvsOutput};
use pulsar_nebula::baking::{self, Bake, BakeError, Cards, Split};
use pulsar_nebula::proto::LaneKind;
use pulsar_nebula::{Builder, ByteStore, Input, JobContext, NamedOutput, Resources, ResultStore};
use serde::{Deserialize, Serialize};

use crate::PvsConfig;

/// The builders of the visibility bake, which the plugin's root registers so
/// that hosts that look them up (a cluster's agents) have them:
///
/// - `bake.visibility`: a `(SceneGeometry, PvsConfig)` in, the grid and its
///   bitfield out.
/// - `bake.visibility.piece` finds the rows of a batch of cells, and
///   `bake.visibility.merge` puts all the rows together.
pub fn builders(origin: &'static str) -> [Builder; 3] {
    [
        visibility_builder(origin),
        piece_builder(origin),
        merge_builder(origin),
    ]
}

const fn visibility_builder(origin: &'static str) -> Builder {
    Builder {
        origin,
        id: "bake.visibility",
        version: 1,
        lane: LaneKind::Gpu,
        build: build_visibility,
    }
}

const fn piece_builder(origin: &'static str) -> Builder {
    Builder {
        origin,
        id: "bake.visibility.piece",
        version: 1,
        lane: LaneKind::Gpu,
        build: build_piece,
    }
}

const fn merge_builder(origin: &'static str) -> Builder {
    Builder {
        origin,
        id: "bake.visibility.merge",
        version: 1,
        lane: LaneKind::Cpu,
        build: merge_pieces,
    }
}

/// The builders a bake on this device runs, the same as [`builders`] gives.
const ENGINE: &str = env!("CARGO_PKG_NAME");
static VISIBILITY: Builder = visibility_builder(ENGINE);
static PIECE: Builder = piece_builder(ENGINE);
static MERGE: Builder = merge_builder(ENGINE);

/// The input of `bake.visibility.piece`: the scene, the settings, and the
/// first cell and number of cells of its batch.
type PieceInput = (SceneGeometry, PvsConfig, u32, u32);

/// The rows of a batch of cells.
#[derive(Serialize, Deserialize)]
struct Piece {
    world_min: [f32; 3],
    world_max: [f32; 3],
    grid_dims: [u32; 3],
    first_cell: u32,
    cells: u32,
    rows: Vec<u64>,
}

/// A set as its builder makes it.
#[derive(Serialize, Deserialize)]
struct CachedPvs {
    world_min: [f32; 3],
    world_max: [f32; 3],
    grid_dims: [u32; 3],
    cell_size: f32,
    cell_count: u32,
    words_per_cell: u32,
    bits: Vec<u64>,
}

fn cached(out: PvsOutput) -> CachedPvs {
    CachedPvs {
        world_min: out.world_min,
        world_max: out.world_max,
        grid_dims: out.grid_dims,
        cell_size: out.cell_size,
        cell_count: out.cell_count,
        words_per_cell: out.words_per_cell,
        bits: out.bits,
    }
}

fn build_visibility(
    job: &JobContext<'_>,
    resources: &Resources,
    input: &[u8],
) -> Result<Vec<u8>, String> {
    let (scene, config): (SceneGeometry, PvsConfig) = baking::decode(input)?;
    let context = baking::context(resources)?;
    job.log(format!(
        "Baking PVS (cell_size={}, ray_budget={})",
        config.cell_size, config.ray_budget
    ));
    let out = pollster::block_on(PvsBaker.execute(&scene, &config, &context, &NullReporter))
        .map_err(|e| e.to_string())?;
    baking::encode(&cached(out))
}

fn build_piece(
    job: &JobContext<'_>,
    resources: &Resources,
    input: &[u8],
) -> Result<Vec<u8>, String> {
    let (scene, config, first_cell, cells): PieceInput = baking::decode(input)?;
    let context = baking::context(resources)?;
    let grid = PvsBaker::grid(&scene, &config);
    job.log(format!(
        "Baking PVS of {cells} of {} cells",
        grid.cell_count()
    ));
    let rows = PvsBaker::rows(
        &scene,
        &config,
        &context,
        &grid,
        first_cell..first_cell + cells,
        &NullReporter,
    )
    .map_err(|e| e.to_string())?;
    baking::encode(&Piece {
        world_min: grid.world_min,
        world_max: grid.world_max,
        grid_dims: grid.dims,
        first_cell,
        cells,
        rows,
    })
}

/// Put the rows of the batches, in the order of the cells, together and finish
/// the set. The input is the [`PvsConfig`].
fn merge_pieces(
    job: &JobContext<'_>,
    _resources: &Resources,
    input: &[u8],
) -> Result<Vec<u8>, String> {
    let config: PvsConfig = baking::decode(input)?;
    let mut grid: Option<PvsGrid> = None;
    let mut rows = Vec::new();
    let mut next_cell = 0;
    for bytes in job.needed() {
        let piece: Piece = baking::decode(bytes)?;
        let of = PvsGrid {
            world_min: piece.world_min,
            world_max: piece.world_max,
            dims: piece.grid_dims,
        };
        if *grid.get_or_insert(of) != of || piece.first_cell != next_cell {
            return Err(format!("the rows of cell {next_cell} are missing"));
        }
        next_cell += piece.cells;
        rows.extend(piece.rows);
    }
    match grid {
        Some(grid) if next_cell == grid.cell_count() => {
            baking::encode(&cached(PvsBaker::finish(&grid, &config, rows)))
        }
        _ => Err("the set lacks cells".to_owned()),
    }
}

/// The grid's cells cut into batches for `cards`. The kinds of card may mix: a
/// cell's row is one card's findings, as good as another's.
fn split<'a>(scene: &'a SceneGeometry, config: &'a PvsConfig, cards: Cards) -> Split<'a> {
    let grid = PvsBaker::grid(scene, config);
    let inputs = grid
        .batches(cards.pieces(grid.cell_count()))
        .into_iter()
        .map(|cells| {
            Input::lazy(move || {
                baking::encode(&(scene, config, cells.start, cells.end - cells.start))
            })
        })
        .collect();
    Split {
        piece: &PIECE,
        inputs,
        merge: &MERGE,
        merge_input: baking::encode(config).unwrap_or_default(),
        requirements: cards.requirements().clone(),
    }
}

/// Bake `scene`'s visibility on the renderer's device. Blocks until done.
///
/// A set that `store` holds under `{scene_name}_pvs` for the same inputs (the
/// scene, the settings, the builder's version) is read from it without GPU
/// work; any other is baked and stored. Without a store the bake runs. It is a
/// job in Nebula's GPU lane. On a cluster with several cards it is cut into
/// batches of cells, and comes out as it would have whole.
pub fn run_bake_blocking(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    scene: &SceneGeometry,
    config: &PvsConfig,
    scene_name: &str,
    store: Option<&dyn ByteStore>,
) -> Result<Arc<BakedPvsData>, BakeError> {
    let cards = || Cards::available(false);
    bake_across(device, queue, scene, config, scene_name, store, &cards)
}

/// [`run_bake_blocking`] across the cards `cards` gives.
fn bake_across(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    scene: &SceneGeometry,
    config: &PvsConfig,
    scene_name: &str,
    store: Option<&dyn ByteStore>,
    cards: &dyn Fn() -> Cards,
) -> Result<Arc<BakedPvsData>, BakeError> {
    let store = store.map(|store| NamedOutput::new(store, format!("{scene_name}_pvs")));
    let bake = Bake {
        title: format!("Visibility: {scene_name}"),
        whole: &VISIBILITY,
        input: baking::encode(&(scene, config)).map_err(BakeError)?,
        store: store.as_ref().map(|store| store as &dyn ResultStore),
        split: Some(Box::new(move || split(scene, config, cards()))),
    };
    let bytes = baking::bake(vec![bake], &baking::resources(device, queue))?
        .pop()
        .ok_or_else(|| BakeError("the visibility bake made nothing".into()))?;
    let pvs: CachedPvs = baking::decode(&bytes).map_err(BakeError)?;
    log::info!(
        "[baked-visibility] PVS of '{scene_name}': {} cells of {:.1}m",
        pvs.cell_count,
        pvs.cell_size
    );
    Ok(Arc::new(BakedPvsData {
        world_min: pvs.world_min,
        world_max: pvs.world_max,
        grid_dims: pvs.grid_dims,
        cell_size: pvs.cell_size,
        cell_count: pvs.cell_count,
        words_per_cell: pvs.words_per_cell,
        bits: pvs.bits,
    }))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Mutex;

    use pulsar_nebula::bakers::core::BakeMesh;
    use pulsar_nebula::proto::{BuildId, Event, EventKind, Graph, Outcome};

    use super::*;

    /// A store in memory.
    #[derive(Default)]
    struct Memory(Mutex<HashMap<String, Vec<u8>>>);

    impl ByteStore for Memory {
        fn read(&self, name: &str) -> Option<Vec<u8>> {
            self.0.lock().unwrap().get(name).cloned()
        }

        fn write(&self, name: &str, bytes: &[u8]) -> std::io::Result<()> {
            self.0
                .lock()
                .unwrap()
                .insert(name.to_owned(), bytes.to_vec());
            Ok(())
        }
    }

    fn gpu() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;
        Some((Arc::new(device), Arc::new(queue)))
    }

    /// A wall across x = 0, from floor to ceiling of a room, and one cell long.
    fn wall() -> BakeMesh {
        let positions = vec![
            [0.0, 0.0, -6.0],
            [0.0, 6.0, -6.0],
            [0.0, 6.0, 6.0],
            [0.0, 0.0, 6.0],
        ];
        BakeMesh {
            positions,
            normals: vec![[1.0, 0.0, 0.0]; 4],
            uvs: vec![[0.0; 2]; 4],
            indices: vec![0, 1, 2, 0, 2, 3],
            material_ids: vec![0; 2],
            ..BakeMesh::default()
        }
    }

    /// The titles of the merge jobs that have succeeded, of every build: a
    /// bake whose pieces failed would have run again whole and shown none.
    #[derive(Default)]
    struct Merged(Mutex<Vec<String>>);

    impl pulsar_nebula::Observer for Merged {
        fn event(&self, _: BuildId, graph: &Graph, event: &Event) {
            if event.kind == EventKind::Finished(Outcome::Succeeded) {
                let title = &graph.jobs()[event.job.0 as usize].title;
                if title.ends_with("(merge)") {
                    self.0.lock().unwrap().push(title.clone());
                }
            }
        }
    }

    /// A set baked in batches of cells (here on one device) is byte for byte
    /// the set baked whole, and is stored the same way.
    #[test]
    fn a_set_baked_in_batches_is_the_whole_set() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter: skipped");
            return;
        };
        let mut scene = SceneGeometry::new();
        scene.add_mesh(wall());
        let mut corner = wall();
        for position in &mut corner.positions {
            *position = [position[0] + 5.0, position[1] * 0.5, position[2] * 0.5];
        }
        scene.add_mesh(corner);
        let config = PvsConfig {
            cell_size: 2.0,
            ray_budget: 24,
            conservative: false,
            ..PvsConfig::default()
        };
        let baked = |cards: u32| {
            let store = Memory::default();
            let pvs = bake_across(
                &device,
                &queue,
                &scene,
                &config,
                "split",
                Some(&store),
                &move || Cards::new(cards, Default::default()),
            )
            .expect("bake");
            let seen: u32 = pvs.bits.iter().map(|word| word.count_ones()).sum();
            assert!(
                seen < pvs.cell_count * pvs.cell_count,
                "the wall hides something, or the comparison says little"
            );
            let stored = store.read("split_pvs").expect("a stored set");
            assert_eq!(store.0.lock().unwrap().len(), 1);
            stored
        };
        let grid = PvsBaker::grid(&scene, &config);
        let batches = grid.batches(Cards::new(3, Default::default()).pieces(grid.cell_count()));
        assert_eq!(batches.len(), 6, "{} cells", grid.cell_count());
        assert!(
            batches.windows(2).all(|pair| pair[0].end == pair[1].start)
                && batches.last().is_some_and(|b| b.end == grid.cell_count())
        );
        let merged = Arc::new(Merged::default());
        pulsar_nebula::local().observe(merged.clone());
        assert!(baked(1) == baked(3), "the sets differ");
        assert_eq!(*merged.0.lock().unwrap(), ["Visibility: split (merge)"]);
    }
}
