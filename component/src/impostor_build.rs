//! Baking a mesh's impostor atlas as a Nebula builder (`mesh.impostor`), so
//! that a cluster's graphics cards can do it.
//!
//! The input holds everything the bake reads: the mesh as the scene holds it,
//! the bake's options, and the project's files it loads (the `.mesh`, the
//! material documents and graph folders, their textures, the project's
//! settings and the ids its textures are named by). On the machine that asked
//! ([`Local`]) the builder reads the project in place; elsewhere it writes the
//! files into a scratch project of its own and loads from that. Both stage the
//! mesh and trace it with the same code ([`crate::impostor_prepare`]), and the
//! materials it loads must have the fingerprint the input names.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use engine_fs::{FsProvider as _, LocalFsProvider, virtual_fs};
use helio_impostor_bake::BakeOptions;
use helio_impostor_format::{FORMAT_VERSION, Identity, Impostor, ViewMapping, decode, encode};
use pulsar_nebula::proto::LaneKind;
use pulsar_nebula::{Builder, JobContext, Resources};
use serde::{Deserialize, Serialize};

use crate::components::{StaticMeshComponent, decode_static_mesh_component};
use crate::impostor_host::{BAKE_REVISION, fingerprint};
use crate::impostor_prepare::{Stage, Watch, bake_atlas, turn};

const ID: &str = "mesh.impostor";

/// The builder, which the plugin's root registers so that hosts that look it
/// up (a cluster's agents) have it.
pub const fn builder(origin: &'static str) -> Builder {
    Builder {
        origin,
        id: ID,
        version: BAKE_REVISION * 1000 + FORMAT_VERSION,
        lane: LaneKind::Gpu,
        build: run_builder,
    }
}

/// The builder this process's preparation runs, the same as [`builder`] gives.
static IMPOSTOR: Builder = builder(env!("CARGO_PKG_NAME"));

/// What the machine that asks lends a bake that runs in its own process: its
/// open project, whose files the input's are, its device, the task to report
/// to and where an interrupted bake is kept.
pub(crate) struct Local {
    pub task: editor_task_queue::TaskContext,
    pub progress: Option<PathBuf>,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
}

#[derive(Serialize, Deserialize)]
struct Options {
    sphere: bool,
    grid: u32,
    resolution: u32,
    texel: f32,
    max_resolution: u32,
    supersample: u32,
    occlusion_rays: u32,
    occlusion_range: f32,
    visibility_rays: u32,
}

impl From<BakeOptions> for Options {
    fn from(o: BakeOptions) -> Self {
        Self {
            sphere: matches!(o.mapping, ViewMapping::Sphere),
            grid: o.grid,
            resolution: o.resolution,
            texel: o.texel,
            max_resolution: o.max_resolution,
            supersample: o.supersample,
            occlusion_rays: o.occlusion_rays,
            occlusion_range: o.occlusion_range,
            visibility_rays: o.visibility_rays,
        }
    }
}

impl From<&Options> for BakeOptions {
    fn from(o: &Options) -> Self {
        Self {
            mapping: if o.sphere {
                ViewMapping::Sphere
            } else {
                ViewMapping::Hemisphere
            },
            grid: o.grid,
            resolution: o.resolution,
            texel: o.texel,
            max_resolution: o.max_resolution,
            supersample: o.supersample,
            occlusion_rays: o.occlusion_rays,
            occlusion_range: o.occlusion_range,
            visibility_rays: o.visibility_rays,
        }
    }
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Input {
    /// The [`StaticMeshComponent`] as a level saves it (JSON).
    component: Vec<u8>,
    options: Options,
    batches_per_submission: u32,
    identity: [u128; 3],
    /// The project's files the bake loads, by project-relative path.
    files: BTreeMap<String, Vec<u8>>,
    /// The ids textures are named by, each with its file's path.
    texture_ids: Vec<(String, String)>,
    /// Files it loads that are outside the project: a scratch project cannot
    /// hold them.
    outside: Vec<String>,
}

impl Input {
    fn identity(&self) -> Identity {
        let [content, shape, materials] = self.identity;
        Identity {
            content,
            shape,
            materials,
        }
    }

    /// Take the file at `path`, which the bake reads as `relative`.
    fn take(&mut self, relative: &Path, path: &Path) -> Result<(), String> {
        let relative = relative.to_string_lossy().replace('\\', "/");
        let bytes = virtual_fs::read_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
        self.files.insert(relative, bytes);
        Ok(())
    }

    /// Take `path`, or every file under it.
    fn take_all(&mut self, relative: &Path, path: &Path) -> Result<(), String> {
        if !virtual_fs::is_dir(path) {
            return self.take(relative, path);
        }
        let entries = virtual_fs::list_dir(path).map_err(|e| format!("{}: {e}", path.display()))?;
        for entry in entries {
            self.take_all(&relative.join(&entry.name), &path.join(&entry.name))?;
        }
        Ok(())
    }

    /// Take a file named by its absolute path.
    fn take_absolute(&mut self, root: &Path, path: &Path) -> Result<(), String> {
        match path.strip_prefix(root) {
            Ok(relative) => self.take_all(relative, path),
            Err(_) => {
                self.outside.push(path.display().to_string());
                Ok(())
            }
        }
    }
}

/// Everything the bake of the loaded `stage` reads.
pub(crate) fn gather(
    stage: &Stage,
    options: &BakeOptions,
    identity: Identity,
) -> Result<Input, String> {
    let root = engine_state::get_project_path().ok_or("no project is open")?;
    let (component, materials, textures) = stage.assets()?;
    let mut input = Input {
        component: serde_json::to_vec(&component).map_err(|e| e.to_string())?,
        options: (*options).into(),
        batches_per_submission: crate::impostor_prepare::settings().batches_per_submission,
        identity: [identity.content, identity.shape, identity.materials],
        files: BTreeMap::new(),
        texture_ids: Vec::new(),
        outside: Vec::new(),
    };
    let root_path = Path::new(&root);
    let asset = component.mesh_asset.as_str();
    let mesh = PathBuf::from(crate::components::mesh_source(&root, asset));
    input.take_absolute(root_path, &mesh)?;
    for source in materials {
        let path = helio_component::subsystems::resolve_asset_path(root_path, &source);
        // By the name it is asked for, which a scratch project then answers:
        // one of the engine's own materials goes with the rest.
        if Path::new(&source).is_relative() {
            input.take_all(Path::new(&source), &path)?;
        } else {
            input.take_absolute(root_path, &path)?;
        }
    }
    let index = engine_fs::open_project_file_index(root_path).ok().flatten();
    for texture in textures {
        input.take_absolute(root_path, &texture)?;
        if let (Some(index), Ok(relative)) = (&index, texture.strip_prefix(root_path)) {
            let relative = relative.to_string_lossy().replace('\\', "/");
            for id in index
                .asset_ids_for_path_kind(&texture, "texture")
                .unwrap_or_default()
            {
                input.texture_ids.push((id, relative.clone()));
            }
        }
    }
    for relative in [
        "Pulsar.toml",
        ".pulsar/texture_groups.json",
        ".pulsar/project",
    ] {
        let path = root_path.join(relative);
        if virtual_fs::exists(&path).unwrap_or(false) {
            input.take_all(Path::new(relative), &path)?;
        }
    }
    Ok(input)
}

/// The input the bake of `mesh` would be sent with, as bytes: what a cluster's
/// agent is given. Loads the mesh on the renderers' device to gather it.
pub fn bake_input(mesh: StaticMeshComponent) -> Result<Vec<u8>, String> {
    let (device, queue) = engine_backend::services::render_runtimes::global()
        .device()
        .ok_or("there is no GPU device to load on")?;
    let settings = crate::impostor_prepare::settings();
    let options = crate::impostor_host::options_for(&mesh, &settings);
    let mut stage = Stage::new(mesh, Arc::new(device), Arc::new(queue))?;
    let step = |_| {};
    let log = |_| {};
    let quiet = JobContext::new(&step, &log, &[]);
    let ready = stage.load(&Watch::Job(&quiet), &settings)?;
    let identity = ready.identity().ok_or("this mesh gets no impostor")?;
    pulsar_nebula::encode(&gather(&stage, &options, identity)?)
}

/// Bake `input`'s atlas as a job of Nebula, here or on its cluster. Blocks.
pub(crate) fn run(title: String, input: &Input, local: Local) -> Result<Impostor, String> {
    let task = local.task.clone();
    let output = pulsar_nebula::run_job(
        &IMPOSTOR,
        title,
        pulsar_nebula::encode(input)?,
        Resources::default().with(local),
        Some(&|| task.is_cancelled()),
    )?;
    decode(&output)
        .map(|(impostor, _)| impostor)
        .map_err(|e| format!("the bake's atlas is not read: {e}"))
}

/// The scratch project of the last bake done for another machine.
static SCRATCH: parking_lot::Mutex<Option<tempfile::TempDir>> = parking_lot::Mutex::new(None);

/// Make a scratch project of `input`'s files this process's project.
fn mount(input: &Input) -> Result<(), String> {
    if !input.outside.is_empty() {
        return Err(format!(
            "the bake reads files outside the project, which another machine does not have: {}",
            input.outside.join(", ")
        ));
    }
    let mut scratch = SCRATCH.lock();
    // A process with a project of its own (an editor) keeps it: its bakes are
    // lent `Local`.
    if let Some(open) = engine_state::get_project_path()
        && scratch
            .as_ref()
            .is_none_or(|dir| dir.path() != Path::new(&open))
    {
        return Err("a bake cannot replace the project this process has open".to_owned());
    }
    let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let disk = LocalFsProvider::new();
    for (relative, bytes) in &input.files {
        let relative = Path::new(relative);
        let inside = relative
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)));
        if !inside {
            return Err(format!("`{}` is no path in a project", relative.display()));
        }
        let path = dir.path().join(relative);
        if let Some(parent) = path.parent() {
            disk.create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        disk.write_file_atomically(&path, bytes)
            .map_err(|e| e.to_string())?;
    }
    engine_state::set_project_path(dir.path().display().to_string());
    if !input.texture_ids.is_empty() {
        let index = engine_fs::open_project_file_index(dir.path())
            .map_err(|e| e.to_string())?
            .ok_or("the scratch project has no file index")?;
        for (id, relative) in &input.texture_ids {
            index
                .record_typed_asset_id("texture", id, &dir.path().join(relative))
                .map_err(|e| e.to_string())?;
        }
    }
    *scratch = Some(dir);
    Ok(())
}

fn run_builder(
    job: &JobContext<'_>,
    resources: &Resources,
    bytes: &[u8],
) -> Result<Vec<u8>, String> {
    let input: Input = pulsar_nebula::decode(bytes)?;
    let saved = serde_json::from_slice(&input.component).map_err(|e| e.to_string())?;
    let local = resources.get::<Local>();
    let _turn = turn(|| local.is_some_and(|local| local.task.is_cancelled()))?;
    let (device, queue, watch, progress) = match local {
        Some(local) => (
            local.device.clone(),
            local.queue.clone(),
            Watch::Task(&local.task),
            local.progress.clone(),
        ),
        None => {
            let (Some(device), Some(queue)) = (
                resources.get::<Arc<wgpu::Device>>(),
                resources.get::<Arc<wgpu::Queue>>(),
            ) else {
                return Err("no graphics device to bake on".to_owned());
            };
            // What the engine sets from its device.
            helio_textures::texture_assets::set_preferred_cook_format(
                helio_textures::cooked_texture::CookFormat::best_for(device.features(), 4, 4),
            );
            mount(&input)?;
            (device.clone(), queue.clone(), Watch::Job(job), None)
        }
    };
    let identity = input.identity();
    // Decoded as a level's is, once the project its paths are resolved
    // against is open.
    let component = decode_static_mesh_component(&saved)?;
    let mut stage = Stage::new(component, device, queue)?;
    let materials = stage.wait_loaded(&watch)?;
    if fingerprint(&materials)? != identity.materials {
        return Err("the materials loaded here are not the ones the bake was asked of".to_owned());
    }
    let impostor = bake_atlas(
        &watch,
        &mut stage,
        &(&input.options).into(),
        identity,
        input.batches_per_submission,
        progress,
    )?;
    Ok(encode(&impostor, identity))
}
