//! Preparing a mesh's impostor atlas: the editor's and the packager's side,
//! never a game's.
//!
//! ```text
//! preparation thread (asset_preparation)
//!   Stage    a scene of its own holding the one mesh: its materials and the
//!            streamed textures, loaded as a level's are, on the engine's device
//!   check    is the stored atlas of this mesh and these materials current?
//!   bake     BakeJob (BVH, layout), then batches of texels traced
//!            ([`helio_pass_impostor::Baker`]) back to back, each accepted
//!            only when every texture level, and every tile of a tiled
//!            texture, its reads wanted was resident
//!   save     beside the mesh ([`crate::impostor_store`])
//! ```
//!
//! The bake is the `mesh.impostor` builder ([`crate::impostor_build`]), a job
//! of Nebula's GPU lane that may run on a cluster.
//!
//! No renderer's frames are involved. Each accepted batch is kept until the
//! atlas is saved ([`crate::impostor_progress`]), so an interrupted bake
//! carries on where it stopped.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{self, TryRecvError};
use std::time::{Duration, Instant};

use asset_preparation::{Job, TaskContext};
use helio_impostor_bake::{BakeOptions, Texel};
use helio_impostor_format::Identity;
use helio_mats::MaterialTextureTable;
use helio_pass_impostor::{
    BakeAnswer, BakeBatch, BakeJob, BakeReply, BakeSlot, Baker, ImpostorBakeSettings,
    ImpostorRuntime, MAX_LAYERS, cutout_layers,
};
use helio_textures::texture_demand::{self, DemandEntry};
use helio_textures::texture_tiles;
use pulsar_scenedb::Entity;
use pulsar_scenedb::gpu::GpuMirrorHandle;

use crate::components::{StaticMeshComponent, placed_static_mesh};
use crate::impostor_host::{Source, baked_with, fingerprint, identity, options_for};
use crate::impostor_materials::{inputs, refusal, slots};
use crate::impostor_progress::Checkpoint;
use crate::impostor_store::Store;

/// How long a bake goes without moving on (its materials to load, its
/// programs to compile, its textures to arrive) before it gives up.
const STALL: Duration = Duration::from_secs(120);

/// How often a long bake says how far it is.
const REPORT: Duration = Duration::from_secs(5);

/// The wait between looks at a stage that is still loading.
const LOADING: Duration = Duration::from_millis(5);

/// The job that makes the atlas `mesh` wants under `materials` (the
/// fingerprint of what its materials are made of).
pub(crate) fn job(
    mesh: StaticMeshComponent,
    settings: ImpostorBakeSettings,
    materials: u128,
) -> Job {
    let options = options_for(&mesh, &settings);
    let content = identity(&mesh).map_or(0, |identity| baked_with(identity, &options).content);
    let file = PathBuf::from(mesh.mesh_asset.as_str());
    Job::new(
        format!("impostor:{content:032x}:{materials:032x}"),
        format!("Prepare impostor: {}", name(&mesh)),
        move |task| {
            let turn = gpu_turn(task)?;
            let mut stage = Stage::of_renderers(mesh)?;
            let ready = stage.load(&Watch::Task(task), &settings)?;
            drop(turn);
            bake(task, stage, ready)
        },
    )
    .exclusive(GPU_GROUP)
    .touches(&file)
}

/// Preparations that use the device take turns: two bakes at once would hold
/// two meshes and their textures in video memory.
const GPU_GROUP: &str = "gpu";

/// The device, for one preparation at a time. A job declares [`GPU_GROUP`] too,
/// so that it is not started just to wait here; this covers what a preparer
/// loads to see what is needed.
fn gpu_turn(task: &TaskContext) -> Result<parking_lot::MutexGuard<'static, ()>, String> {
    turn(|| task.is_cancelled())
}

/// [`gpu_turn`] for the bake builder too.
pub(crate) fn turn(
    cancelled: impl Fn() -> bool,
) -> Result<parking_lot::MutexGuard<'static, ()>, String> {
    static DEVICE: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    loop {
        if let Some(turn) = DEVICE.try_lock_for(Duration::from_millis(100)) {
            return Ok(turn);
        }
        if cancelled() {
            return Err("cancelled".into());
        }
    }
}

/// What the `.mesh` file at `asset` of `project` needs: nothing unless its
/// asset settings ask for an impostor and the stored atlas of its own
/// materials is missing or out of date.
pub fn jobs(task: &TaskContext, project: &Path, asset: &Path) -> Result<Vec<Job>, String> {
    if asset.extension().and_then(|e| e.to_str()) != Some("mesh")
        || !crate::mesh_cache::read_asset_settings(asset).impostor
    {
        return Ok(Vec::new());
    }
    // The mesh is named as a level of the open project names it.
    let root = engine_state::get_project_path().ok_or("no project is open")?;
    let relative = asset
        .strip_prefix(project)
        .or_else(|_| asset.strip_prefix(&root))
        .map_err(|_| format!("{} is outside the project", asset.display()))?
        .to_string_lossy()
        .replace('\\', "/");
    mesh_jobs(task, StaticMeshComponent::for_mesh_asset(&relative))
}

/// What a placed mesh needs: the atlas of an impostor turned on for the
/// instance, or of the materials it assigns over the asset's.
pub fn placed_jobs(
    task: &TaskContext,
    _project: &Path,
    placed: &asset_preparation::Placed,
) -> Result<Vec<Job>, String> {
    match placed_static_mesh(placed, |mesh| mesh.impostor)? {
        Some(mesh) => mesh_jobs(task, mesh),
        None => Ok(Vec::new()),
    }
}

/// The bake `mesh`, with its materials, is missing.
fn mesh_jobs(task: &TaskContext, mesh: StaticMeshComponent) -> Result<Vec<Job>, String> {
    let file = PathBuf::from(mesh.mesh_asset.as_str());
    let turn = gpu_turn(task)?;
    let mut stage = Stage::of_renderers(mesh)?;
    let ready = stage.load(&Watch::Task(task), &settings())?;
    drop(turn);
    let Some(identity) = ready.identity else {
        // Not eligible (blended, deforming, no geometry): it draws itself.
        return Ok(Vec::new());
    };
    if ready.store.is_current(identity) {
        return Ok(Vec::new());
    }
    Ok(vec![
        Job::new(
            format!(
                "impostor:{:032x}:{:032x}",
                identity.content, identity.materials
            ),
            format!("Prepare impostor: {}", stage.name),
            move |task| bake(task, stage, ready),
        )
        .exclusive(GPU_GROUP)
        .touches(&file),
    ])
}

pub(crate) fn settings() -> ImpostorBakeSettings {
    use engine_backend::subsystems::render::helio_renderer::project_settings;
    helio_pass_impostor::ImpostorSettings::from_settings(&project_settings::resolved(
        &helio_pass_impostor::IMPOSTORS,
    ))
    .bake
}

pub(crate) fn name(mesh: &StaticMeshComponent) -> String {
    Path::new(mesh.mesh_asset.as_str()).file_name().map_or_else(
        || "generated mesh".into(),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// Where a bake says what it is doing, and hears that it is not wanted: the
/// preparation task on this machine, or a builder job elsewhere.
pub(crate) enum Watch<'a> {
    Task(&'a TaskContext),
    Job(&'a pulsar_nebula::JobContext<'a>),
}

impl Watch<'_> {
    pub(crate) fn set_phase(&self, phase: String) {
        match self {
            Self::Task(task) => task.set_phase(phase),
            Self::Job(job) => job.log(phase),
        }
    }

    pub(crate) fn info(&self, line: String) {
        match self {
            Self::Task(task) => task.info(line),
            Self::Job(job) => job.log(line),
        }
    }

    pub(crate) fn progress(&self, done: f32, detail: String) {
        if let Self::Task(task) = self {
            task.report_progress(done, detail);
        }
    }

    /// A job elsewhere is stopped by whoever runs it.
    pub(crate) fn is_cancelled(&self) -> bool {
        matches!(self, Self::Task(task) if task.is_cancelled())
    }
}

/// A scene holding one mesh, advanced as a renderer advances a level's.
pub(crate) struct Stage {
    pub(crate) name: String,
    /// The component as it was put on the stage. Loading fills the one in
    /// the scene in, and that one does not load a second time.
    asked: StaticMeshComponent,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    scene: engine_backend::scene::SharedScene,
    mirror: GpuMirrorHandle,
    entity: Entity,
    textures: MaterialTextureTable,
}

/// A stage whose mesh and materials have loaded.
pub(crate) struct Ready {
    /// `None` when the mesh gets no impostor.
    identity: Option<Identity>,
    store: Store,
    /// What the project's settings are for this mesh.
    options: BakeOptions,
}

impl Ready {
    /// `None` when the mesh gets no impostor.
    pub(crate) fn identity(&self) -> Option<Identity> {
        self.identity
    }
}

impl Stage {
    /// A stage on the renderers' device.
    fn of_renderers(mesh: StaticMeshComponent) -> Result<Self, String> {
        let (device, queue) = engine_backend::services::render_runtimes::global()
            .device()
            .ok_or("there is no GPU device to bake on")?;
        Self::new(mesh, Arc::new(device), Arc::new(queue))
    }

    pub(crate) fn new(
        mesh: StaticMeshComponent,
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
    ) -> Result<Self, String> {
        let _owner = helio_core::vram::root_scope("meshes.impostor.prepare");
        let mut db = engine_backend::scene::new_scene();
        pulsar_world_registry::install_scene_subsystems(&mut db);
        let mirror =
            engine_backend::scene::ensure_gpu_mirror(&mut db, device.clone(), queue.clone());
        let entity = db.world.spawn();
        let name = name(&mesh);
        let asked = mesh.clone();
        db.world.insert(entity, mesh);
        // Materials are read through the sampler the renderers draw them with:
        // without it the table clamps UVs to the edge and point-samples.
        let config = engine_backend::subsystems::render::helio_renderer::render_features::configure(
            helio::RendererConfig::new(1, 1, wgpu::TextureFormat::Rgba8Unorm),
        );
        let sampler = config.features.get::<helio_mats::MaterialSampler>();
        let textures = MaterialTextureTable::new(&device, &queue, sampler, None);
        Ok(Self {
            name,
            asked,
            device,
            queue,
            scene: Arc::new(parking_lot::RwLock::new(db)),
            mirror,
            entity,
            textures,
        })
    }

    /// One turn of loading: assets, the scene's subsystems, video memory.
    fn step(&mut self) -> Result<(), String> {
        engine_backend::scene::pump_assets(&self.scene);
        {
            let mut scene = self.scene.write();
            scene.step();
            scene.world.flush_gpu_mirror(&self.queue);
        }
        let registry = self.mirror.store().buffer_registry();
        let rows = registry.resolve(helio_mats::MATERIAL_TEXTURE_DATA.key());
        self.textures
            .set_texture_data(rows.as_ref().map(|rows| (&rows.buffer, rows.epoch)));
        let lists = registry.resolve(helio_mats::MATERIAL_GRAPH_TEXTURES.key());
        self.textures
            .set_graph_textures(lists.as_ref().map(|lists| (&lists.buffer, lists.epoch)));
        if let Some(store) = self.mirror.texture_store() {
            let store = store.read().map_err(|_| "the texture store is poisoned")?;
            self.textures.sync(&self.device, &self.queue, &store)?;
        }
        // The tiles of tiled textures: the pump above places them only while it has other
        // asset work, so a bake that waits for some places them itself.
        texture_tiles::advance(&self.mirror);
        self.queue.submit([]);
        Ok(())
    }

    /// Loads the mesh and its materials: what they are made of.
    pub(crate) fn wait_loaded(
        &mut self,
        task: &Watch<'_>,
    ) -> Result<Vec<helio_mats::asset::MaterialInputs>, String> {
        task.set_phase(format!("{}: loading the mesh and its materials", self.name));
        let started = Instant::now();
        let materials = loop {
            self.step()?;
            let scene = self.scene.read();
            // The geometry first: the identity is of it.
            let bound = scene
                .world
                .get::<StaticMeshComponent>(self.entity)
                .is_some_and(|mesh| mesh.source_key().0 != 0 && !mesh.source_vertices().is_empty());
            let waiting = match inputs(&scene.world, self.entity) {
                _ if !bound => "the mesh did not load".to_owned(),
                _ if scene.world.asset_work_pending() => "its assets were still loading".to_owned(),
                // A tiled texture reads white, and asks for nothing, before its smallest
                // levels are in.
                _ if texture_tiles::tails_pending(&self.mirror) => {
                    "a tiled texture's smallest levels were still loading".to_owned()
                }
                Ok(materials) => match slots(&scene.world, &self.mirror, self.entity) {
                    Ok(_) => break materials,
                    Err(reason) => reason,
                },
                Err(reason) => reason,
            };
            drop(scene);
            if task.is_cancelled() {
                return Err("cancelled".into());
            }
            if started.elapsed() > STALL {
                return Err(format!("{waiting} within {} s", STALL.as_secs()));
            }
            std::thread::sleep(LOADING);
        };
        task.info(format!(
            "{}: {} materials loaded in {:.1} s",
            self.name,
            materials.len(),
            started.elapsed().as_secs_f32()
        ));
        Ok(materials)
    }

    /// [`Self::wait_loaded`], and what the mesh is to get.
    pub(crate) fn load(
        &mut self,
        task: &Watch<'_>,
        settings: &ImpostorBakeSettings,
    ) -> Result<Ready, String> {
        let materials = self.wait_loaded(task)?;
        let scene = self.scene.read();
        let mesh = scene
            .world
            .get::<StaticMeshComponent>(self.entity)
            .ok_or("the mesh left its stage")?;
        let options = options_for(mesh, settings);
        let identity = match identity(mesh) {
            Some(identity) => match refusal(&materials) {
                // The host says so where the mesh asks for its atlas.
                Some(reason) => {
                    task.info(format!("{}: no impostor: {reason}", self.name));
                    None
                }
                None => Some(Identity {
                    materials: fingerprint(&materials)?,
                    ..baked_with(identity, &options)
                }),
            },
            None => None,
        };
        Ok(Ready {
            identity,
            store: Store::of(
                mesh,
                identity.unwrap_or(Identity {
                    content: 0,
                    shape: 0,
                    materials: 0,
                }),
            ),
            options,
        })
    }

    /// The geometry a bake traces.
    pub(crate) fn source(&self) -> Result<Source, String> {
        let scene = self.scene.read();
        scene
            .world
            .get::<StaticMeshComponent>(self.entity)
            .map(Source::of)
            .ok_or_else(|| "the mesh left its stage".to_owned())
    }

    /// The component the stage was made of, its material assets' sources and the image
    /// files those sample.
    pub(crate) fn assets(
        &self,
    ) -> Result<(StaticMeshComponent, Vec<String>, Vec<PathBuf>), String> {
        let scene = self.scene.read();
        let textures = inputs(&scene.world, self.entity)?
            .into_iter()
            .flat_map(|material| material.files)
            .collect();
        Ok((
            self.asked.clone(),
            crate::impostor_materials::sources(&scene.world, self.entity),
            textures,
        ))
    }
}

/// Kept between bakes, which run one at a time ([`turn`]): its compiled
/// material programs serve every later bake.
static BAKER: parking_lot::Mutex<Option<(wgpu::Device, Baker)>> = parking_lot::Mutex::new(None);

/// Bakes the atlas of the loaded `stage` and saves it, unless the stored one
/// is current. The bake is the `mesh.impostor` builder's
/// ([`crate::impostor_build`]), here or on a cluster.
fn bake(task: &TaskContext, stage: Stage, ready: Ready) -> Result<(), String> {
    let identity = ready.identity.ok_or("this mesh gets no impostor")?;
    if ready.store.is_current(identity) {
        task.info("the stored atlas is current");
        return Ok(());
    }
    let started = Instant::now();
    let name = stage.name.clone();
    task.set_phase(format!("{name}: gathering what the bake reads"));
    let turn = gpu_turn(task)?;
    let input = crate::impostor_build::gather(&stage, &ready.options, identity)?;
    let device = (stage.device.clone(), stage.queue.clone());
    // The builder stages its own copy.
    drop(stage);
    drop(turn);
    let progress = ready.store.progress();
    let impostor = crate::impostor_build::run(
        format!("Impostor: {name}"),
        &input,
        crate::impostor_build::Local {
            task: task.clone(),
            progress,
            device: device.0,
            queue: device.1,
        },
    )?;
    task.set_phase(format!("{name}: saving the atlas"));
    ready
        .store
        .save_atlas(&impostor, identity, settings().compress);
    ready.store.trim();
    task.info(format!(
        "{name}: atlas of {} KiB prepared in {:.1} s",
        impostor.bytes() / 1024,
        started.elapsed().as_secs_f32()
    ));
    Ok(())
}

/// Traces the atlas of the loaded `stage`, carrying on what is kept in
/// `progress` and keeping each batch there. The caller has the device's
/// [`turn`].
pub(crate) fn bake_atlas(
    task: &Watch<'_>,
    stage: &mut Stage,
    options: &BakeOptions,
    identity: Identity,
    batches_per_submission: u32,
    progress: Option<PathBuf>,
) -> Result<helio_impostor_format::Impostor, String> {
    task.set_phase(format!("{}: laying the atlas out", stage.name));
    let source = stage.source()?;
    let job = Arc::new(BakeJob::new(&source.mesh(), options)?);
    let texels = job.plan.texels();
    task.info(format!(
        "{} triangles into {} texels, batches of {}",
        source.indices.len() / 3,
        texels,
        job.batch_texels()
    ));
    let mut checkpoint = Checkpoint::new(progress, identity, texels as u32, job.batch_texels());
    let mut sheet = job.plan.sheet();
    let traced = checkpoint.restore(&job.plan, &mut sheet);
    let held = held_texels(&job, &traced);
    if held > 0 {
        task.info(format!(
            "carrying on a bake: {held} of {texels} texels already traced"
        ));
    }
    if held < texels {
        let mut tracing = Tracing::new(job.clone(), sheet, traced, held);
        tracing.run(task, stage, batches_per_submission, &mut checkpoint)?;
        task.info(format!(
            "{} texels traced in {} batches, {} of them again, rays through at most {} layers, \
             {:.1} s on the GPU and its read back",
            texels - held,
            tracing.tally.batches,
            tracing.tally.again,
            tracing.tally.deepest,
            tracing.tally.tracing.as_secs_f32()
        ));
        sheet = tracing.sheet;
    }
    task.set_phase(format!("{}: building the atlas's mips", stage.name));
    let atlas = job.plan.finish(sheet);
    // Traced whole: nothing is left to carry on with.
    checkpoint.remove();
    Ok(atlas)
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

/// The texels of the batches of `job` that `traced` marks.
fn held_texels(job: &BakeJob, traced: &[bool]) -> usize {
    let (per, texels) = (job.batch_texels() as usize, job.plan.texels());
    traced
        .iter()
        .enumerate()
        .filter(|&(_, &held)| held)
        .map(|(batch, _)| per.min(texels.saturating_sub(batch * per)))
        .sum()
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

/// Whether every tile a batch's reads wanted was resident: when it was sent
/// (`verified`), and still is (a page may have been taken since). A read of
/// another took a coarser tile. Wanted tiles are added to `seen`, whose
/// residency the next batches are sent with.
fn tiles_verified(
    wanted: &[u32],
    verified: &HashSet<u32>,
    resident: &HashSet<u32>,
    seen: &mut HashSet<u32>,
) -> bool {
    seen.extend(wanted.iter().copied());
    wanted
        .iter()
        .all(|word| verified.contains(word) && resident.contains(word))
}

/// What a bake took of the device.
#[derive(Default)]
struct Tally {
    batches: u32,
    again: u32,
    /// The most cut-out layers a ray went through.
    deepest: u32,
    /// Spent submitting batches and waiting for their answers.
    tracing: Duration,
}

/// A batch the device is tracing.
struct InFlight {
    batch: BakeBatch,
    answer: mpsc::Receiver<BakeReply>,
    /// The levels that were resident when it was sent.
    verified: Arc<Levels>,
    /// The tiles, of those seen, that were.
    resident: Arc<HashSet<u32>>,
    /// The tiles it wanted the last time it was traced.
    tiles: Arc<[u32]>,
}

/// A batch to hand out again.
struct Again {
    first: u32,
    /// The layers it now needs (0: as made).
    layers: u32,
    /// The tiles its reads wanted.
    tiles: Arc<[u32]>,
}

/// A job being traced.
struct Tracing {
    job: Arc<BakeJob>,
    /// Level 0 of the atlas, each accepted batch laid in where the atlas
    /// holds it (`Plan::place`): the one copy of the traced views.
    sheet: Vec<Texel>,
    traced: Vec<bool>,
    done: usize,
    /// The first texel not yet handed out.
    next: u32,
    /// Batches to hand out again.
    again: VecDeque<Again>,
    in_flight: Vec<InFlight>,
    /// The cut-out layers the bake's rays have been found to need.
    needed: u32,
    accepted: bool,
    /// The levels the bake has been found to read, by texture id.
    levels: Levels,
    /// The tiles it has been found to read, by page-table word.
    seen: HashSet<u32>,
    tally: Tally,
}

impl Tracing {
    fn new(job: Arc<BakeJob>, sheet: Vec<Texel>, traced: Vec<bool>, done: usize) -> Self {
        Self {
            job,
            sheet,
            traced,
            done,
            next: 0,
            again: VecDeque::new(),
            in_flight: Vec::new(),
            needed: 0,
            accepted: false,
            levels: Levels::new(),
            seen: HashSet::new(),
            tally: Tally::default(),
        }
    }

    /// Traces every texel left, a submission at a time.
    fn run(
        &mut self,
        task: &Watch<'_>,
        stage: &mut Stage,
        batches_per_submission: u32,
        checkpoint: &mut Checkpoint,
    ) -> Result<(), String> {
        let (device, queue) = (stage.device.clone(), stage.queue.clone());
        let _owner = helio_core::vram::root_scope("meshes.impostor.prepare");
        let runtime = ImpostorRuntime::default();
        let _session = runtime.bake_session();
        runtime.set_bake_batches(batches_per_submission);
        let mut baker = BAKER
            .lock()
            .take()
            .filter(|(held, _)| *held == *device)
            .map_or_else(|| Baker::new(None), |(_, baker)| baker);
        let total = self.job.plan.texels();
        let (mut moved, mut reported) = (Instant::now(), Instant::now());
        task.set_phase(format!("{}: baking the atlas", stage.name));
        let result = loop {
            if self.done == total {
                break Ok(());
            }
            if task.is_cancelled() {
                break Err("cancelled".to_owned());
            }
            let demand: Vec<DemandEntry> = self
                .levels
                .iter()
                .map(|(&id, &needed_mip)| DemandEntry { id, needed_mip })
                .collect();
            if !demand.is_empty() {
                texture_demand::submit(&stage.mirror, &demand);
            }
            // Only the tiles of the batches on their way and of the next to be
            // traced again: a pool smaller than all of the mesh's tiles gives the
            // pages of the others to these.
            let mut wanted: Vec<u32> = self
                .again
                .front()
                .into_iter()
                .map(|again| &again.tiles)
                .chain(self.in_flight.iter().map(|flown| &flown.tiles))
                .flat_map(|tiles| tiles.iter().copied())
                .collect();
            if !wanted.is_empty() {
                wanted.sort_unstable();
                wanted.dedup();
                texture_tiles::submit_requests(&stage.mirror, &wanted);
            }
            if let Err(error) = stage.step() {
                break Err(error);
            }
            if let Err(error) = self.hand_out(stage, &runtime) {
                break Err(error);
            }
            let started = Instant::now();
            baker.prepare(
                &device,
                &queue,
                |buffer, offset, bytes| queue.write_buffer(buffer, offset, bytes),
                &runtime,
            );
            let staged = baker.staged();
            if staged {
                let rows = stage
                    .mirror
                    .store()
                    .buffer_registry()
                    .resolve(helio_mats::MATERIALS.key());
                let mut encoder = device.create_command_encoder(&Default::default());
                match &rows {
                    Some(rows) => {
                        let mut cmds = helio_core::CommandRecorder::from_encoder(&mut encoder);
                        let textures = stage.textures.bindings();
                        baker.record(&device, &mut cmds, (&rows.buffer, textures));
                    }
                    None => baker.unstage(&runtime),
                }
                queue.submit([encoder.finish()]);
            }
            if let Err(error) = device.poll(wgpu::PollType::wait_indefinitely()) {
                break Err(format!("the device was lost: {error}"));
            }
            if staged {
                self.tally.tracing += started.elapsed();
            }
            match self.collect(&stage.mirror, checkpoint) {
                Err(error) => break Err(error),
                Ok(true) => moved = Instant::now(),
                Ok(false) if staged => {}
                // Programs compiling, or textures on their way.
                Ok(false) => std::thread::sleep(LOADING),
            }
            checkpoint.tick();
            task.progress(
                self.done as f32 / total.max(1) as f32,
                format!("{} of {total} texels", self.done),
            );
            if reported.elapsed() >= REPORT {
                reported = Instant::now();
                task.info(format!(
                    "{}%: {} of {total} texels, {} batches ({} again), {} textures asked for",
                    self.done * 100 / total.max(1),
                    self.done,
                    self.tally.batches,
                    self.tally.again,
                    self.levels.len()
                ));
            }
            if moved.elapsed() >= STALL {
                break Err(self.why(stage));
            }
        };
        *BAKER.lock() = Some(((*device).clone(), baker));
        result
    }

    /// Queues batches up to what a few submissions take.
    fn hand_out(&mut self, stage: &Stage, runtime: &ImpostorRuntime) -> Result<(), String> {
        let resident = self.levels.iter().all(|(&id, &level)| {
            texture_demand::held(&stage.mirror, id).is_none_or(|held| serves(&held, level))
        });
        let scene = stage.scene.read();
        let Ok((slots, programs)) = slots(&scene.world, &stage.mirror, stage.entity) else {
            return Ok(());
        };
        if !resident {
            return Ok(());
        }
        // One batch first, to learn what the bake reads.
        let ahead = if self.accepted {
            2 * runtime.bake_batches()
        } else {
            1
        };
        let (slots, programs): (Arc<[BakeSlot]>, _) = (slots.into(), Arc::new(programs));
        let verified = Arc::new(self.levels.clone());
        let on_hand = Arc::new(texture_tiles::resident_words(
            &stage.mirror,
            self.seen.iter().copied(),
        ));
        let texels = self.job.plan.texels() as u32;
        while self.in_flight.len() < ahead {
            // The next batch to trace again waits for its tiles.
            if self
                .again
                .front()
                .is_some_and(|again| !again.tiles.iter().all(|word| on_hand.contains(word)))
            {
                break;
            }
            let (first, layers, tiles) = match self.again.pop_front() {
                Some(again) => (again.first, again.layers, again.tiles),
                None => {
                    let per = self.job.batch_texels();
                    while self.next < texels
                        && self.traced.get((self.next / per) as usize) == Some(&true)
                    {
                        self.next += per.min(texels - self.next);
                    }
                    if self.next >= texels {
                        break;
                    }
                    let first = self.next;
                    self.next += per.min(texels - first);
                    (first, 0, Arc::from(Vec::new()))
                }
            };
            let mut batch =
                BakeBatch::new(self.job.clone(), slots.clone(), programs.clone(), first);
            // 1: nothing is cut out.
            if batch.layers > 1 {
                batch.layers = layers.max(cutout_layers(self.needed));
            }
            self.in_flight.push(InFlight {
                answer: runtime.evaluate(batch.clone()),
                batch,
                verified: verified.clone(),
                resident: on_hand.clone(),
                tiles,
            });
        }
        Ok(())
    }

    /// Takes the answered batches; whether the bake moved on.
    fn collect(
        &mut self,
        mirror: &GpuMirrorHandle,
        checkpoint: &mut Checkpoint,
    ) -> Result<bool, String> {
        let mut progressed = false;
        let mut index = 0;
        while index < self.in_flight.len() {
            let answer = match self.in_flight[index].answer.try_recv() {
                Err(TryRecvError::Empty) => {
                    index += 1;
                    continue;
                }
                Err(TryRecvError::Disconnected) => {
                    return Err("a batch was dropped".into());
                }
                Ok(answer) => answer?,
            };
            let flown = self.in_flight.remove(index);
            self.tally.batches += 1;
            self.tally.deepest = self.tally.deepest.max(answer.deepest);
            let first = flown.batch.first_texel;
            let resident = texture_tiles::resident_words(mirror, answer.tiles.iter().copied());
            let tiles: Arc<[u32]> = Arc::from(answer.tiles.as_slice());
            let tiled = tiles_verified(&tiles, &flown.resident, &resident, &mut self.seen);
            let levels = verify(mirror, &answer, &flown.verified, &mut self.levels);
            if !(tiled && levels) {
                self.tally.again += 1;
                self.again.push_back(Again {
                    first,
                    layers: flown.batch.layers,
                    tiles,
                });
            } else if answer.unfinished > 0 && flown.batch.layers < MAX_LAYERS {
                self.tally.again += 1;
                // Rays went further than recorded: this batch twice as far,
                // and the ones after it somewhat further.
                let layers = flown.batch.layers;
                self.needed = self.needed.max(layers + layers / 2);
                self.again.push_back(Again {
                    first,
                    layers: (layers * 2).min(MAX_LAYERS),
                    tiles,
                });
                progressed = true;
            } else {
                self.job
                    .plan
                    .place(&mut self.sheet, first as usize, &answer.texels);
                self.done += answer.texels.len();
                self.accepted = true;
                progressed = true;
                self.needed = self.needed.max(answer.deepest);
                checkpoint.record(first, &answer.texels);
            }
        }
        Ok(progressed)
    }

    /// Why a bake stalled.
    fn why(&self, stage: &Stage) -> String {
        let waited = STALL.as_secs();
        let scene = stage.scene.read();
        if let Err(reason) = slots(&scene.world, &stage.mirror, stage.entity) {
            return format!("{reason} within {waited} s");
        }
        let short = self.levels.iter().find_map(|(&id, &level)| {
            let held = texture_demand::held(&stage.mirror, id)?;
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
            None if self.tiles_missing(&stage.mirror) => format!(
                "the tiles a batch of the bake reads did not all become resident within \
                 {waited} s (raise streaming.texture_tiled_pool_mb)"
            ),
            None => format!("the device did not trace the bake within {waited} s"),
        }
    }

    /// Whether the next batch to trace again still waits for a tile.
    fn tiles_missing(&self, mirror: &GpuMirrorHandle) -> bool {
        self.again.front().is_some_and(|again| {
            let resident = texture_tiles::resident_words(mirror, again.tiles.iter().copied());
            !again.tiles.iter().all(|word| resident.contains(word))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_textures::texture_demand::HeldTexture;

    #[test]
    fn a_batch_is_accepted_only_if_its_tiles_were_resident_throughout() {
        let set = |words: &[u32]| words.iter().copied().collect::<HashSet<u32>>();
        let mut seen = HashSet::new();
        // Nothing tiled read: nothing to wait for.
        assert!(tiles_verified(&[], &set(&[]), &set(&[]), &mut seen));
        // First met: not known to have been resident when the batch went.
        assert!(!tiles_verified(
            &[7, 9],
            &set(&[]),
            &set(&[7, 9]),
            &mut seen
        ));
        assert_eq!(seen, set(&[7, 9]));
        // Resident when sent and after.
        assert!(tiles_verified(
            &[7, 9],
            &set(&[7, 9]),
            &set(&[7, 9]),
            &mut seen
        ));
        // Arrived only while it was on its way, or gone by the time it answered.
        assert!(!tiles_verified(
            &[7, 9],
            &set(&[7]),
            &set(&[7, 9]),
            &mut seen
        ));
        assert!(!tiles_verified(
            &[7, 9],
            &set(&[7, 9]),
            &set(&[9]),
            &mut seen
        ));
    }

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
}
