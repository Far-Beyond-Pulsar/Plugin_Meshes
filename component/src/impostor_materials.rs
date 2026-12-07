//! The host's side of an impostor bake: the atlas's texels traced on its
//! renderer's GPU ([`helio_pass_impostor::bake`]), with the materials the
//! scene draws the mesh with, and the streamed textures.
//!
//! ```text
//! bake task                          frame thread (ImpostorHost::sync)
//!   BakeJob (BVH, layout) ─────────▶  Evaluation: rows and programs of the
//!        ▲                            slots, batches of texels to the
//!        │   progress                 renderer, several at a time
//!        └── the texels ────────────  each accepted only when every texture
//!                                     level its reads wanted was resident
//! ```
//!
//! The textures are the streamed ones: a bake asks the residency for the
//! levels it reads ([`helio_component::texture_demand`]) until it holds them,
//! then traces that batch again. It keeps no copies of its own. A level the
//! streaming budget never gives ends the bake with that reason.

use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::mpsc::{self, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use helio_component::texture_demand::{self, DemandEntry};
use helio_impostor_bake::Texel;
use helio_mats::asset::MaterialInputs;
use helio_mats::instance::{resolved_key, resolved_row, row_of, MaterialInstanceComponent};
use helio_mats::{MaterialProgram, MaterialPrograms};
use helio_pass_impostor::{
    BakeAnswer, BakeBatch, BakeJob, BakeReply, BakeSession, BakeSlot, ImpostorRuntime, MAX_LAYERS,
};
use pulsar_scenedb::gpu::GpuMirrorHandle;
use pulsar_scenedb::{Entity, World};

use crate::mesh_materials::MeshMaterials;

/// How long a bake goes without a batch accepted (its materials to load, its
/// programs to compile, its textures to arrive) while frames are drawn.
const STALL: Duration = Duration::from_secs(120);

/// The most a single frame counts towards [`STALL`]: time without frames is
/// no wait.
const STALL_STEP: Duration = Duration::from_millis(250);

/// Batches waiting on the renderer at once, once the first has said which
/// textures the bake reads.
const AHEAD: usize = 16;

/// What the bake task asks of its host.
pub(crate) enum Request {
    /// What the mesh's materials are made of, once they have loaded.
    Surfaces(Told),
    /// To trace a job.
    Bake(BakeRequest),
}

/// Where the task is told of the materials.
pub(crate) type Told = mpsc::Sender<Result<Vec<MaterialInputs>, String>>;

/// The job, and where to tell the task of it.
pub(crate) struct BakeRequest {
    pub job: Arc<BakeJob>,
    pub updates: mpsc::Sender<Update>,
}

pub(crate) enum Update {
    /// Texels traced so far, of the atlas's.
    Progress(usize, usize),
    /// The traced sheet (`Plan::sheet`, every view placed), or why there will be no atlas. `batches` counts those
    /// traced, `again` those traced more than once.
    Done(Result<Vec<Texel>, String>, Tally),
}

/// What a bake took of its renderer.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Tally {
    pub batches: u32,
    pub again: u32,
}

/// The material instances of `entity`'s slots.
fn instances(
    world: &World,
    entity: Entity,
) -> impl Iterator<Item = Option<&MaterialInstanceComponent>> {
    world
        .get::<MeshMaterials>(entity)
        .into_iter()
        .flat_map(|held| &held.0)
        .map(move |&instance| world.get::<MaterialInstanceComponent>(instance))
}

/// What the materials `entity`'s slots name are made of, or which has not
/// loaded. A slot with a surface of its own names none.
fn inputs(world: &World, entity: Entity) -> Result<Vec<MaterialInputs>, String> {
    if world
        .get::<MeshMaterials>(entity)
        .is_none_or(|held| held.0.is_empty())
    {
        return Err("the mesh has no material instances".into());
    }
    instances(world, entity)
        .filter_map(|instance| {
            let Some(instance) = instance else {
                return Some(Err("a material instance is missing".into()));
            };
            let source = instance.source();
            if source.asset_id().is_zero() {
                return None;
            }
            Some(match instance.bound() {
                Some(material) => Ok(material.inputs()),
                None => Err(format!("the material '{}' did not load", source.asset)),
            })
        })
        .collect()
}

/// Which material contents are bound to `entity`'s slots: moves when one
/// loads, changes or is replaced. Only compared within a run.
pub(crate) fn signature(world: &World, entity: Entity) -> u64 {
    let mut hasher = std::hash::DefaultHasher::new();
    for instance in instances(world, entity) {
        instance
            .and_then(MaterialInstanceComponent::bound_version)
            .hash(&mut hasher);
    }
    hasher.finish()
}

/// The materials of `entity`'s slots as a bake traces them, and the programs
/// they name; or which is not there yet.
fn slots(
    world: &World,
    mirror: &GpuMirrorHandle,
    entity: Entity,
) -> Result<(Vec<BakeSlot>, MaterialPrograms), String> {
    let instances = world
        .get::<MeshMaterials>(entity)
        .filter(|held| !held.0.is_empty())
        .ok_or("the mesh has no material instances")?;
    let mut programs = MaterialPrograms::default();
    let slots = instances
        .0
        .iter()
        .map(|&instance| {
            let component = world
                .get::<MaterialInstanceComponent>(instance)
                .ok_or("a material instance is missing")?;
            let source = component.source();
            if !source.asset_id().is_zero() && component.bound().is_none() {
                return Err(format!("the material '{}' did not load", source.asset));
            }
            let (Some(row), Some(key)) = (
                resolved_row(mirror, instance),
                resolved_key(mirror, instance),
            ) else {
                return Err("a material has no row in video memory".to_owned());
            };
            let program = MaterialProgram {
                template: key.material_class,
                graph_hash: key.graph_hash,
            };
            Ok(slot(row_of(instance), row.flags, program, &mut programs))
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok((slots, programs))
}

/// The slot of the material in row `row` with `flags`, evaluated by `program`.
fn slot(row: u32, flags: u32, program: MaterialProgram, programs: &mut MaterialPrograms) -> BakeSlot {
    BakeSlot {
        row,
        program: programs.index(program),
        two_sided: flags & helio_mats::FLAG_DOUBLE_SIDED != 0,
        solid: flags & helio_mats::FLAG_ALPHA_TEST == 0 && program == MaterialProgram::TABLE,
    }
}

/// The level of a texture a bake reads, `ANY` while it only knows the texture
/// is read.
type Levels = HashMap<u32, u8>;

const ANY: u8 = u8::MAX;

/// Whether `held` serves a read of `level`: it holds that level, or the
/// finest its own settings ever let it hold.
fn serves(held: &texture_demand::HeldTexture, level: u8) -> bool {
    held.first_level
        .is_some_and(|first| first <= u32::from(level).max(held.finest))
}

/// A batch the renderer is tracing.
struct InFlight {
    batch: BakeBatch,
    answer: mpsc::Receiver<BakeReply>,
    /// The levels that were resident when it was sent.
    verified: Arc<Levels>,
}

/// A job being traced.
struct Tracing {
    request: BakeRequest,
    /// Level 0 of the atlas, each accepted batch laid in where the atlas
    /// holds it (`Plan::place`): the one copy of the traced views.
    sheet: Vec<Texel>,
    done: usize,
    /// The first texel not yet handed out.
    next: u32,
    /// Batches to hand out again, with the layers they now need (0: as made).
    again: VecDeque<(u32, u32)>,
    in_flight: Vec<InFlight>,
    /// The cut-out layers the bake has been found to need.
    layers: u32,
    accepted: bool,
    tally: Tally,
}

/// The host's side of one bake.
pub(crate) struct Evaluation {
    requests: mpsc::Receiver<Request>,
    /// Keeps the renderer drawing frames while the bake lasts.
    _session: BakeSession,
    tracing: Option<Tracing>,
    /// The task waiting to be told what the materials are made of.
    asked: Option<Told>,
    /// The materials as they were bound when the task was told ([`signature`]).
    signature: Option<u64>,
    /// The levels the bake has been found to read, by texture id.
    levels: Levels,
    stalled: Duration,
    last: Instant,
}

/// Whether an answer's reads were all of resident levels; those that were not
/// are added to `levels`.
fn verify(
    mirror: &GpuMirrorHandle,
    answer: &BakeAnswer,
    verified: &Levels,
    levels: &mut Levels,
) -> bool {
    let mut accepted = true;
    for read in &answer.demand {
        let Some(held) = texture_demand::held(mirror, read.id) else {
            // No asset's: nothing streams it.
            continue;
        };
        let known = read.level.is_some_and(|level| {
            verified.get(&read.id).is_some_and(|&v| v <= level) && serves(&held, level)
        });
        if !known {
            accepted = false;
            let level = read.level.unwrap_or(ANY);
            let needed = levels.entry(read.id).or_insert(level);
            *needed = (*needed).min(level);
        }
    }
    accepted
}

impl Evaluation {
    pub(crate) fn new(runtime: &ImpostorRuntime) -> (mpsc::Sender<Request>, Self) {
        let (sender, requests) = mpsc::channel();
        (
            sender,
            Self {
                requests,
                _session: runtime.bake_session(),
                tracing: None,
                asked: None,
                signature: None,
                levels: Levels::new(),
                stalled: Duration::ZERO,
                last: Instant::now(),
            },
        )
    }

    /// The [`signature`] of the materials the task was told of, once it was.
    pub(crate) fn signature(&self) -> Option<u64> {
        self.signature
    }

    /// Answers the task about the materials, once they have loaded or have
    /// not for too long.
    fn tell(&mut self, world: &World, entity: Entity, step: Duration) {
        let answer = match inputs(world, entity) {
            Ok(inputs) => Ok(inputs),
            Err(reason) => {
                self.stalled += step;
                if self.stalled < STALL {
                    return;
                }
                Err(reason)
            }
        };
        self.signature = Some(signature(world, entity));
        self.stalled = Duration::ZERO;
        if let Some(reply) = self.asked.take() {
            // The task may have given up.
            let _ = reply.send(answer);
        }
    }

    /// Serves the bake for a frame, from the materials of `entity`. `demand`
    /// takes the texture levels to ask the residency for.
    pub(crate) fn serve(
        &mut self,
        runtime: &ImpostorRuntime,
        world: &World,
        mirror: &GpuMirrorHandle,
        entity: Entity,
        demand: &mut Vec<DemandEntry>,
    ) {
        let step = self.last.elapsed().min(STALL_STEP);
        self.last = Instant::now();
        if self.tracing.is_none() {
            if self.asked.is_some() {
                self.tell(world, entity, step);
                return;
            }
            let request = match self.requests.try_recv() {
                Ok(Request::Bake(request)) => request,
                Ok(Request::Surfaces(reply)) => {
                    self.asked = Some(reply);
                    self.stalled = Duration::ZERO;
                    self.tell(world, entity, Duration::ZERO);
                    return;
                }
                // The task still reads, or lays the job out.
                Err(_) => return,
            };
            self.stalled = Duration::ZERO;
            self.tracing = Some(Tracing {
                sheet: request.job.plan.sheet(),
                request,
                done: 0,
                next: 0,
                again: VecDeque::new(),
                in_flight: Vec::new(),
                layers: 0,
                accepted: false,
                tally: Tally::default(),
            });
        }
        demand.extend(self.levels.iter().map(|(&id, &level)| DemandEntry {
            id,
            needed_mip: level,
        }));
        self.stalled += step;
        let finished = self.advance(runtime, world, mirror, entity);
        let Some(tracing) = &self.tracing else { return };
        let result = match finished {
            Ok(false) => return,
            Ok(true) => Ok(()),
            Err(reason) => Err(reason),
        };
        let tally = tracing.tally;
        if let Some(tracing) = self.tracing.take() {
            let result = result.map(|()| tracing.sheet);
            // The task may have given the bake up.
            let _ = tracing.request.updates.send(Update::Done(result, tally));
        }
        self.levels.clear();
    }

    /// Moves the tracing on; whether every texel is there.
    fn advance(
        &mut self,
        runtime: &ImpostorRuntime,
        world: &World,
        mirror: &GpuMirrorHandle,
        entity: Entity,
    ) -> Result<bool, String> {
        let Some(tracing) = &mut self.tracing else {
            return Ok(false);
        };
        let mut progressed = false;
        let mut index = 0;
        while index < tracing.in_flight.len() {
            let answer = match tracing.in_flight[index].answer.try_recv() {
                Err(TryRecvError::Empty) => {
                    index += 1;
                    continue;
                }
                Err(TryRecvError::Disconnected) => {
                    return Err("the renderer dropped the bake".into());
                }
                Ok(answer) => answer?,
            };
            let flown = tracing.in_flight.remove(index);
            tracing.tally.batches += 1;
            if answer.tiled {
                return Err("a material reads a tiled texture, whose resident tiles a bake \
                            cannot verify"
                    .into());
            }
            let first = flown.batch.first_texel;
            if !verify(mirror, &answer, &flown.verified, &mut self.levels) {
                tracing.tally.again += 1;
                tracing.again.push_back((first, flown.batch.layers));
            } else if answer.unfinished > 0 && flown.batch.layers < MAX_LAYERS {
                tracing.tally.again += 1;
                tracing.layers = tracing.layers.max((flown.batch.layers * 2).min(MAX_LAYERS));
                tracing.again.push_back((first, tracing.layers));
                progressed = true;
            } else {
                let at = first as usize;
                tracing.request.job.plan.place(&mut tracing.sheet, at, &answer.texels);
                tracing.done += answer.texels.len();
                tracing.accepted = true;
                progressed = true;
            }
        }
        if progressed {
            self.stalled = Duration::ZERO;
            let update = Update::Progress(tracing.done, tracing.request.job.plan.texels());
            if tracing.request.updates.send(update).is_err() {
                return Err("cancelled".into());
            }
        }
        if tracing.done == tracing.request.job.plan.texels() {
            return Ok(true);
        }
        if self.stalled >= STALL {
            return Err(self.why(world, mirror, entity));
        }
        let resident = self.levels.iter().all(|(&id, &level)| {
            texture_demand::held(mirror, id).is_none_or(|held| serves(&held, level))
        });
        let Ok((slots, programs)) = slots(world, mirror, entity) else {
            return Ok(false);
        };
        if !resident {
            return Ok(false);
        }
        // One batch first, to learn what the bake reads.
        let ahead = if tracing.accepted { AHEAD } else { 1 };
        let (slots, programs): (Arc<[BakeSlot]>, _) = (slots.into(), Arc::new(programs));
        let verified = Arc::new(self.levels.clone());
        let texels = tracing.request.job.plan.texels() as u32;
        while tracing.in_flight.len() < ahead {
            let (first, layers) = match tracing.again.pop_front() {
                Some(again) => again,
                None if tracing.next < texels => {
                    let first = tracing.next;
                    tracing.next += tracing.request.job.batch_texels().min(texels - first);
                    (first, 0)
                }
                None => break,
            };
            let mut batch = BakeBatch::new(
                tracing.request.job.clone(),
                slots.clone(),
                programs.clone(),
                first,
            );
            batch.layers = batch.layers.max(layers).max(tracing.layers);
            tracing.in_flight.push(InFlight {
                answer: runtime.evaluate(batch.clone()),
                batch,
                verified: verified.clone(),
            });
        }
        Ok(false)
    }

    /// Why a bake stalled.
    fn why(&self, world: &World, mirror: &GpuMirrorHandle, entity: Entity) -> String {
        let waited = STALL.as_secs();
        if let Err(reason) = slots(world, mirror, entity) {
            return format!("{reason} within {waited} s");
        }
        let short = self.levels.iter().find_map(|(&id, &level)| {
            let held = texture_demand::held(mirror, id)?;
            (!serves(&held, level)).then_some((level, held))
        });
        match short {
            Some((level, held)) if held.allowed > u32::from(level).max(held.finest) => format!(
                "the bake reads level {level} of a texture, and the texture streaming budget \
                 allowed no finer than level {} for {waited} s (raise \
                 streaming.texture_vram_budget_mb)",
                held.allowed
            ),
            Some((level, _)) => {
                format!("level {level} of a texture did not arrive within {waited} s")
            }
            None => format!("the renderer did not trace the bake within {waited} s"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_component::texture_demand::HeldTexture;

    #[test]
    fn a_texture_serves_its_level_or_the_finest_it_can_ever_hold() {
        let held = |first_level| HeldTexture {
            first_level,
            finest: 2,
            allowed: 2,
        };
        assert!(!serves(&held(None), ANY));
        assert!(serves(&held(Some(9)), ANY));
        assert!(serves(&held(Some(3)), 3));
        assert!(!serves(&held(Some(3)), 2));
        // Finer than the texture's own settings ever allow: what they allow
        // is what the mesh is drawn with.
        assert!(serves(&held(Some(2)), 0));
        assert!(!serves(&held(Some(3)), 0));
    }

    #[test]
    fn a_slot_is_solid_without_a_cut_out_or_a_graph() {
        let graph = MaterialProgram {
            template: 0,
            graph_hash: 7,
        };
        let mut programs = MaterialPrograms::default();
        let plain = slot(40, 0, MaterialProgram::TABLE, &mut programs);
        assert!(plain.solid && !plain.two_sided);
        let cut = slot(41, helio_mats::FLAG_ALPHA_TEST, MaterialProgram::TABLE, &mut programs);
        assert!(!cut.solid);
        let drawn = slot(42, helio_mats::FLAG_DOUBLE_SIDED, graph, &mut programs);
        assert!(!drawn.solid && drawn.two_sided);
        assert_eq!((plain.program, drawn.program), (0, 1));
        assert_eq!(programs.programs(), [MaterialProgram::TABLE, graph]);
    }
}
