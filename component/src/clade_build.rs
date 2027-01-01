//! Cooking a plant's Clade as a Nebula builder: the plant source in, the
//! `.clade`, its report and the composed plant out. Pure CPU and a function of
//! its input alone, so it runs on any machine of a cluster. The preparer
//! ([`crate::clade_prepare`]) reads and writes the files and reports; in its
//! own process it lends the builder its task, which then says what it is doing
//! and stops between steps when cancelled.

use editor_task_queue::TaskContext;
use helio_clade_build::cook::{COOK_REVISION, CookOptions, cook_layered};
use helio_clade_build::layer::Layer;
use helio_clade_build::plant_tuning::hand_over_of;
use helio_clade_build::report::{GateFailure, ReportStamp};
use helio_clade_format::cooked::Clade;
use helio_clade_format::source::PlantSource;
use pulsar_nebula::proto::LaneKind;
use pulsar_nebula::{Builder, JobContext, Resources};
use serde::{Deserialize, Serialize};

const ID: &str = "mesh.clade";

/// The builder, which the plugin's root registers so that hosts that look it
/// up (a cluster's agents) have it.
pub const fn builder(origin: &'static str) -> Builder {
    Builder {
        origin,
        id: ID,
        // Either cook changes what the same input gives.
        version: COOK_REVISION * 1000 + helio_vg_build::COOK_REVISION,
        lane: LaneKind::Cpu,
        build: run_builder,
    }
}

/// The builder this process's preparation runs, the same as [`builder`] gives.
static CLADE: Builder = builder(env!("CARGO_PKG_NAME"));

#[derive(Serialize, Deserialize)]
pub(crate) struct Input {
    /// The `.plantsrc` file.
    pub source: Vec<u8>,
    pub source_hash: u64,
    /// The `.plantedit` file; empty when there is none.
    pub layer: Vec<u8>,
    /// A current `.clade`, which only the composed plant is made from then.
    pub stored: Option<Vec<u8>>,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Output {
    /// The `.clade` and its report, when they were cooked now.
    pub plant: Option<Cooked>,
    /// The composed plant's file.
    pub composed: Vec<u8>,
    pub cook_revision: u32,
    pub source_hash: u64,
    pub options_hash: u64,
    pub meshes: usize,
    pub stored_triangles: u64,
    /// Triangles drawn at the hand-over.
    pub hand_over: f64,
    pub prototypes: usize,
    pub placements: usize,
    pub asset_triangles: u64,
    /// The gate's failures: each key, title and detail.
    pub failures: Vec<(String, String, String)>,
    /// The hierarchy as log lines.
    pub lines: Vec<String>,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Cooked {
    pub clade: Vec<u8>,
    pub report: Vec<u8>,
    pub orphans: Vec<String>,
    pub unknown_materials: Vec<u32>,
    pub twig_px: f32,
    /// How many levels were built and refused, and whether the report is short.
    pub levels: (usize, usize, bool),
}

impl Output {
    pub fn gate_failures(&self) -> Vec<GateFailure> {
        self.failures
            .iter()
            .map(|(key, title, detail)| GateFailure {
                key: key.clone(),
                title: title.clone(),
                detail: detail.clone(),
            })
            .collect()
    }
}

fn layer(bytes: &[u8]) -> Result<Layer, String> {
    if bytes.is_empty() {
        return Ok(Layer::default());
    }
    helio_clade_build::layer::decode(bytes).map_err(|e| format!("the edit layer: {e}"))
}

fn run_builder(
    job: &JobContext<'_>,
    resources: &Resources,
    input: &[u8],
) -> Result<Vec<u8>, String> {
    let input: Input = pulsar_nebula::decode(input)?;
    let task = resources.get::<TaskContext>();
    // The next step: said where this runs, and not started for a cancelled task.
    let step = |phase: String| match task {
        Some(task) if task.is_cancelled() => Err("cancelled".to_owned()),
        Some(task) => {
            task.set_phase(phase);
            Ok(())
        }
        None => {
            job.log(phase);
            Ok(())
        }
    };
    pulsar_nebula::encode(&cook(&step, input)?)
}

fn cook(step: &dyn Fn(String) -> Result<(), String>, input: Input) -> Result<Output, String> {
    let layer = layer(&input.layer)?;
    let (plant, cooked) = match &input.stored {
        Some(bytes) => (Clade::decode(bytes).map_err(|e| e.to_string())?, None),
        None => {
            let source = PlantSource::decode(&input.source).map_err(|e| e.to_string())?;
            step(format!(
                "Applying the edit layer ({} placement edits, {} material overrides)",
                layer.edits.len(),
                layer.materials.len()
            ))?;
            step("Cooking levels".to_owned())?;
            let (plant, report, notes) =
                cook_layered(&source, input.source_hash, &layer, &CookOptions::DEFAULT);
            let (all, refused) = report.counts();
            let cooked = Cooked {
                clade: plant.encode().map_err(|e| e.to_string())?,
                report: report.encode(ReportStamp::of(&plant)),
                orphans: notes.orphans.iter().map(|e| format!("{e:?}")).collect(),
                unknown_materials: notes.unknown_materials.clone(),
                twig_px: plant.tuning.twig_px,
                levels: (all, refused, report.truncated),
            };
            (plant, Some(cooked))
        }
    };
    step("Building the hierarchy above the pieces (prototypes, proxy, mean look)".to_owned())?;
    let (mut composed, hierarchy) = crate::clade_vg_cook::cook(&plant)?;
    composed.section_overrides = layer.section_overrides();
    let hand_over = hand_over_of(&plant);
    composed.hand_over = Some(hand_over);
    Ok(Output {
        cook_revision: plant.cook_revision,
        source_hash: plant.source_hash,
        options_hash: plant.options_hash,
        meshes: plant.meshes.len(),
        stored_triangles: plant.stored_triangles(),
        hand_over,
        prototypes: composed.prototypes.len(),
        placements: composed.placements.len(),
        asset_triangles: composed.prototypes.iter().map(|p| p.triangles).sum(),
        failures: hierarchy
            .failures()
            .into_iter()
            .map(|f| (f.key, f.title, f.detail))
            .collect(),
        lines: hierarchy.lines(crate::clade_prepare::HIERARCHY_LOG_PROTOTYPES),
        composed: composed.encode(),
        plant: cooked,
    })
}

/// Cook as a job of Nebula, here or on its cluster. Blocks.
pub(crate) fn run(title: String, input: &Input, task: &TaskContext) -> Result<Output, String> {
    let output = pulsar_nebula::run_job(
        &CLADE,
        title,
        pulsar_nebula::encode(input)?,
        Resources::default().with(task.clone()),
        Some(&|| task.is_cancelled()),
    )?;
    pulsar_nebula::decode(&output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_clade_format::source::{
        IDENTITY, MaterialRole, Piece, Placement, Prototype, SourceMaterial, SourceMesh,
        SourceVertex,
    };

    /// A leaf of four by four squares, placed twice.
    fn plant() -> PlantSource {
        const N: u32 = 4;
        let mut leaf = SourceMesh::default();
        for y in 0..=N {
            for x in 0..=N {
                let (u, v) = (x as f32 / N as f32, y as f32 / N as f32);
                leaf.vertices.push(SourceVertex {
                    position: [0.05 * (u - 0.5), 0.08 * v, 0.004 * (u * 5.0).sin()],
                    normal: [0.0, 0.0, 1.0],
                    uv: [u, v],
                });
            }
        }
        for y in 0..N {
            for x in 0..N {
                let i = y * (N + 1) + x;
                leaf.triangles
                    .extend([[i, i + 1, i + N + 2], [i, i + N + 2, i + N + 1]]);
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

    /// The builder, given only bytes, writes the files that calling the cooks
    /// writes, byte for byte; and from the stored `.clade` the same composed
    /// plant.
    #[test]
    fn the_builder_writes_what_the_cooks_write() {
        let source = plant().encode().unwrap();
        let (clade, report, _) = cook_layered(
            &PlantSource::decode(&source).unwrap(),
            7,
            &Layer::default(),
            &CookOptions::DEFAULT,
        );
        let (mut composed, _) = crate::clade_vg_cook::cook(&clade).unwrap();
        composed.section_overrides = Layer::default().section_overrides();
        composed.hand_over = Some(hand_over_of(&clade));

        let run = |stored: Option<Vec<u8>>| {
            let input = Input {
                source: source.clone(),
                source_hash: 7,
                layer: Vec::new(),
                stored,
            };
            let step = |_| {};
            let log = |_| {};
            let job = JobContext::new(&step, &log, &[]);
            let output = run_builder(
                &job,
                &Resources::default(),
                &pulsar_nebula::encode(&input).unwrap(),
            )
            .unwrap();
            pulsar_nebula::decode::<Output>(&output).unwrap()
        };
        let cooked = run(None);
        let plant = cooked.plant.expect("it was cooked");
        assert!(plant.clade == clade.encode().unwrap(), ".clade differs");
        assert!(
            plant.report == report.encode(ReportStamp::of(&clade)),
            "the report differs"
        );
        assert!(
            cooked.composed == composed.encode(),
            "the composed plant differs"
        );
        let again = run(Some(plant.clade));
        assert!(again.plant.is_none());
        assert!(
            again.composed == cooked.composed,
            "the stored plant composes differently"
        );
    }
}
