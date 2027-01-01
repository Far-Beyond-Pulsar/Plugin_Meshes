//! The visibility builder, and baking with it on a renderer's device.

use std::sync::Arc;

use helio_mesh_api::BakedPvsData;
use pulsar_nebula::bakers::core::{BakePass, NullReporter, SceneGeometry};
use pulsar_nebula::baking::{self, BakeError};
use pulsar_nebula::proto::{BuildId, LaneKind};
use pulsar_nebula::{
    Build, Builder, BuilderJob, ByteStore, JobContext, NamedOutput, Resources, ResultStore,
};
use serde::{Deserialize, Serialize};

use crate::PvsConfig;

/// Bakes the potentially visible set: a `(SceneGeometry, PvsConfig)` in, the
/// grid and its bitfield out.
pub const fn visibility_builder(origin: &'static str) -> Builder {
    Builder {
        origin,
        id: "bake.visibility",
        version: 1,
        lane: LaneKind::Gpu,
        build: build_visibility,
    }
}

/// The builder a bake on this device runs. The plugin's root registers the
/// same one, for hosts that look it up.
static VISIBILITY: Builder = visibility_builder(env!("CARGO_PKG_NAME"));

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
    let out = pollster::block_on(pulsar_nebula::bakers::visibility::PvsBaker.execute(
        &scene,
        &config,
        &context,
        &NullReporter,
    ))
    .map_err(|e| e.to_string())?;
    baking::encode(&CachedPvs {
        world_min: out.world_min,
        world_max: out.world_max,
        grid_dims: out.grid_dims,
        cell_size: out.cell_size,
        cell_count: out.cell_count,
        words_per_cell: out.words_per_cell,
        bits: out.bits,
    })
}

/// Bake `scene`'s visibility on the renderer's device. Blocks until done.
///
/// A set that `store` holds under `{scene_name}_pvs` for the same inputs (the
/// scene, the settings, the builder's version) is read from it without GPU
/// work; any other is baked and stored. Without a store the bake runs. It is a
/// job in Nebula's GPU lane.
pub fn run_bake_blocking(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    scene: &SceneGeometry,
    config: &PvsConfig,
    scene_name: &str,
    store: Option<&dyn ByteStore>,
) -> Result<Arc<BakedPvsData>, BakeError> {
    let store = store.map(|store| NamedOutput::new(store, format!("{scene_name}_pvs")));
    let mut output = None;
    let mut build = Build::new(BuildId::new());
    build
        .builder_job(
            BuilderJob {
                title: format!("Visibility: {scene_name}"),
                builder: &VISIBILITY,
                input: baking::encode(&(scene, config)).map_err(BakeError)?.into(),
                store: store.as_ref().map(|store| store as &dyn ResultStore),
                resources: baking::resources(device, queue),
                output: &mut output,
            },
            &[],
        )
        .map_err(|e| BakeError(e.to_string()))?;
    baking::run(build)?;
    let bytes = output.ok_or_else(|| BakeError("the visibility bake made nothing".into()))?;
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
