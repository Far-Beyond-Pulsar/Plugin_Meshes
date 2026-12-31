//! What a caster that comes or goes costs the shadow maps, by the number of
//! shadow faces and of movable casters.
//!
//! A movable caster that comes or goes dirties the dynamic layer of the faces that
//! see it. The atlas visits every face in that frame, and the GPU skips the clean
//! ones; the drawer lists the casters a face can see for a few faces only and
//! draws every movable caster into the others. That frame is the one to watch. A static caster that comes dirties no dynamic
//! layer: its rows show the cost of the visits themselves, and of the static
//! layers it makes stale.
//!
//! Run the table with:
//! `cargo test --release -p meshes-examples --test shadow_caster_change_cost -- --ignored --nocapture`
//!
//! A row's scene draws its movers from their mesh or, as `clusters`, as virtual
//! geometry. Those cast from their clusters into the faces with a list, and from
//! the whole mesh into the others; the sphere here is small, and a detailed
//! mesh costs these in proportion to its triangles.
//!
//! `window` is what a change costs in all the frames up to the next one, over as
//! many at rest: the mean of the changes whose frames were all timed (`timed`).
//!
//! For a before and after, copy this file into a checkout from before new casters
//! were drawn in the frame they come (the parents of Plugin_Meshes#227 and
//! Plugin_Lights#83 on main). Run old, new and old again, and compare
//! `window` as well as `change`: the same redraws may come frames later there.

//!
//! To find the piece that upsets a driver, run fewer scenes, or slower ones, with
//! these variables:
//!
//! | Variable | What |
//! |---|---|
//! | `SHADOW_COST_LAMPS` | only the scenes with this many lamps: `0`, `8`, `16`, `32` |
//! | `SHADOW_COST_MOVERS` | only those with this many movers: `16`, `256`, `1024` |
//! | `SHADOW_COST_DRAWN` | only those whose movers are drawn as `mesh` or `clusters` |
//! | `SHADOW_COST_CASTER` | only a `movable` or a `static` caster that comes and goes |
//! | `SHADOW_COST_REPEAT` | how often to go over the chosen scenes (1) |
//! | `SHADOW_COST_REST_MS` | the rest after each caster of a scene (3000) |
//! | `SHADOW_COST_PAUSE_MS` | the rest after each frame (0) |
//! | `SHADOW_COST_WITHOUT` | device features to leave out, by commas: `timestamps`, `draw_count` |
//! | `SHADOW_COST_LOG` | a file that is told what comes next, on the disk before it starts |
//! | `SHADOW_COST_LOG_FRAMES` | `1`: the file is told every frame, not every change |
//!
//! The first three take several values, by commas. `WGPU_BACKEND` chooses the API.

use meshes_examples::v3_demo_common;

use glam::{Mat4, Vec3};
use helio::{Camera, Movability, Renderer, RendererBuilder, RendererConfig};
use helio_light_api::SHADOW_ATLAS_TARGET;
use helio_vg_build::{build_vgeo_observed, BuildOptions, MeshInput};
use helio_vg_format::{
    GpuVgInstance, VertexAttr, ATTR_STRIDE, INST_CONE_CULL, INST_ENABLED, INST_SHADOW_CASTER,
};
use helio_vg_stream::{VgRuntime, VgRuntimeSettings, VgeoBytes};
use pulsar_scenedb::{Entity, SceneDb};
use std::collections::{HashMap, VecDeque};
use std::io::Write as _;
use std::sync::Arc;
use std::time::{Duration, Instant};
use v3_demo_common::*;
use wgpu::util::DeviceExt;

const SIZE: [u32; 2] = [640, 360];
/// Point lights besides the sun: six faces each.
const LAMPS: [usize; 4] = [0, 8, 16, 32];
/// Movable casters, spheres of 1024 triangles, and whether they are drawn as
/// virtual geometry.
const MOVERS: [(usize, bool); 4] = [(16, false), (256, false), (1024, false), (256, true)];
/// Frames from one change to the next: more than the atlas's budget needs to
/// redraw the static layers of every face.
const PERIOD: usize = 64;
/// Changes timed for a scene: half of them come, half go.
const CHANGES: usize = 24;
/// Frames the CPU may be ahead of the GPU: few enough that the timestamps, read
/// back through three buffers, always find a free one.
const AHEAD: usize = 1;
/// The spheres' virtual geometry asset.
const ASSET: u64 = 7;
/// The rest after each caster of a scene, milliseconds: the table is minutes of
/// work without a pause, and a laptop's driver has crashed under it.
const REST_MS: u64 = 3000;
/// Object rows the scene's columns start with: more than there are entities.
const ROWS: usize = 4096;
/// Half the side of the ground the lights and casters stand over, metres.
const HALF: f32 = 24.0;

/// The value of a variable, `None` where it is not set or empty.
fn asked(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.is_empty())
}

/// A number from a variable.
fn number(name: &str, otherwise: u64) -> u64 {
    asked(name).map_or(otherwise, |value| {
        value
            .parse()
            .unwrap_or_else(|_| panic!("{name} is {value}, not a number"))
    })
}

/// Whether the list in a variable names `value`; a variable that is not set names all.
fn chosen(name: &str, value: &str) -> bool {
    asked(name).is_none_or(|list| list.split(',').any(|item| item.trim() == value))
}

/// How the frames are paced, and where they are written down.
struct Pace {
    pause: Duration,
    rest: Duration,
    log: Option<std::fs::File>,
    log_frames: bool,
    begun: Instant,
}

impl Pace {
    fn from_env() -> Self {
        let log = asked("SHADOW_COST_LOG").map(|path| {
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .unwrap_or_else(|error| panic!("{path}: {error}"))
        });
        Self {
            pause: Duration::from_millis(number("SHADOW_COST_PAUSE_MS", 0)),
            rest: Duration::from_millis(number("SHADOW_COST_REST_MS", REST_MS)),
            log,
            log_frames: number("SHADOW_COST_LOG_FRAMES", 0) != 0,
            begun: Instant::now(),
        }
    }

    /// Writes down what comes next. It is on the disk when this returns, so it
    /// outlives a crash of the whole computer.
    fn note(&mut self, next: std::fmt::Arguments<'_>) {
        if let Some(log) = &mut self.log {
            let at = self.begun.elapsed().as_secs_f64();
            writeln!(log, "{at:9.3} {next}").expect("the log is written");
            log.sync_all().expect("the log reaches the disk");
        }
    }
}

struct Stage {
    pace: Pace,
    frames: u64,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    scene: SceneDb,
    renderer: Renderer,
    view: wgpu::TextureView,
    sphere: Entity,
    white: Entity,
    runtime: Option<VgRuntime>,
}

/// The rows that virtualise the movers, as the meshes' host derives them.
struct Virtualised {
    instances: wgpu::Buffer,
    suppressed: wgpu::Buffer,
}

impl helio_core::SceneDerivation for Virtualised {
    fn name(&self) -> &'static str {
        "TestVirtualised"
    }

    fn derive(
        &mut self,
        _ctx: &helio_core::SceneDerivationContext<'_>,
        _encoder: &mut wgpu::CommandEncoder,
    ) -> helio_core::SceneDerivationOutput {
        let handle = |buffer: &wgpu::Buffer, row_bytes| helio_core::BufferHandle {
            buffer: buffer.clone(),
            epoch: 1,
            row_bytes,
            content_generation: 1,
        };
        helio_core::SceneDerivationOutput {
            buffers: vec![
                (
                    helio_mesh_api::VG_INSTANCE_ROWS.key(),
                    handle(&self.instances, 16),
                ),
                (
                    helio_mesh_api::CLASSIC_SUPPRESSED.key(),
                    handle(&self.suppressed, 4),
                ),
            ],
            ..Default::default()
        }
    }
}

impl Virtualised {
    fn new(device: &wgpu::Device, movers: &[Entity]) -> Self {
        let instances: Vec<_> = movers
            .iter()
            .map(|mover| GpuVgInstance {
                asset_slot: 0,
                flags: INST_ENABLED | INST_CONE_CULL | INST_SHADOW_CASTER,
                lod_error_scale: 1.0,
                object_row: mover.index(),
            })
            .collect();
        let mut suppressed = vec![0u32; ROWS];
        for mover in movers {
            suppressed[mover.index() as usize] = helio_mesh_api::REPRESENTATION_SUPPRESSED;
        }
        let init = |label, contents: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        Self {
            instances: init("test instances", bytemuck::cast_slice(&instances)),
            suppressed: init("test suppressed", bytemuck::cast_slice(&suppressed)),
        }
    }
}

fn ball() -> helio_mesh_api::MeshUpload {
    sphere_mesh([0.0; 3], 0.3)
}

/// [`ball`] as a virtual geometry file.
fn ball_clusters() -> Vec<u8> {
    let mesh = ball();
    let positions: Vec<[f32; 3]> = mesh.vertices.iter().map(|v| v.position).collect();
    let attributes: Vec<u8> = positions
        .iter()
        .flat_map(|&at| {
            VertexAttr {
                normal: Vec3::from(at).normalize().to_array(),
                tangent: [1.0, 0.0, 0.0],
                bitangent_sign: 1.0,
                uv0: [0.0; 2],
                uv1: [0.0; 2],
                color: VertexAttr::WHITE,
                facet: 0,
            }
            .encode()
        })
        .collect();
    // Without the triangles that have no area, at the poles.
    let indices: Vec<u32> = mesh
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|corners| {
            let [a, b, c] = corners.map(|corner| Vec3::from(positions[corner as usize]));
            (b - a).cross(c - a).length() > 1.0e-6
        })
        .flatten()
        .copied()
        .collect();
    build_vgeo_observed(
        &MeshInput {
            positions: &positions,
            attributes: &attributes,
            attribute_stride: ATTR_STRIDE as usize,
            indices: &indices,
            tri_material: &[],
        },
        None,
        &BuildOptions {
            content_id: [ASSET, 0],
            ..Default::default()
        },
        false,
        &mut |_| {},
    )
    .expect("the sphere's clusters")
}

fn spawn_ball(
    scene: &mut SceneDb,
    [sphere, white]: [Entity; 2],
    at: Vec3,
    movability: Movability,
) -> Entity {
    spawn_object_with_movability(
        &mut scene.world,
        sphere,
        white,
        Mat4::from_translation(at),
        0.3,
        Some(movability),
    )
    .expect("a sphere")
}

/// The `i`th of `count` places in a square grid over the ground.
fn spread(i: usize, count: usize, height: f32) -> Vec3 {
    let side = (count as f32).sqrt().ceil() as usize;
    let step = 2.0 * HALF / side as f32;
    let along = |k: usize| (k as f32 + 0.5) * step - HALF;
    Vec3::new(along(i % side), height, along(i / side))
}

impl Stage {
    fn new(
        device: &Arc<wgpu::Device>,
        queue: &Arc<wgpu::Queue>,
        lamps: usize,
        movers: usize,
        clusters: Option<&[u8]>,
        pace: Pace,
    ) -> Self {
        let mut scene = new_scene_db_with_gpu_mirror(device, queue);
        let world = &mut scene.world;
        let white = spawn_material(world, make_material([0.8; 4], 1.0, 0.0, [0.0; 3], 0.0));
        let ground = spawn_mesh(world, plane_mesh([0.0; 3], HALF));
        spawn_object(world, ground, white, Mat4::IDENTITY, HALF * 1.5).expect("ground");
        let sphere = spawn_mesh(world, ball());
        let sun = Vec3::new(0.4, -0.8, 0.2).normalize().to_array();
        let mut sun = directional_light(sun, [1.0; 3], 3.0);
        sun.shadow_index = 0;
        spawn_light(world, sun);
        for i in 0..lamps {
            let at = spread(i, lamps, 4.0).to_array();
            let mut lamp = point_light(at, [1.0; 3], 40.0, 20.0);
            lamp.shadow_index = 0;
            spawn_light(world, lamp);
        }
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let [width, height] = SIZE;
        let movers: Vec<Entity> = (0..movers)
            .map(|i| {
                let at = spread(i, movers, 1.0);
                spawn_ball(&mut scene, [sphere, white], at, Movability::Movable)
            })
            .collect();
        let runtime = clusters.map(|file| {
            let runtime = VgRuntime::new(VgRuntimeSettings::default());
            let file = VgeoBytes::new(file.to_vec()).expect("the sphere's file");
            runtime.request_asset(ASSET.into(), Arc::new(file));
            runtime
        });
        let mut config = RendererConfig::new(width, height, format).with_render_scale(1.0);
        if let Some(runtime) = &runtime {
            config = helio_pass_vg::with_virtual_geometry(config, runtime);
        }
        let mut builder = RendererBuilder::new(config, scene_db_handle(&scene));
        if runtime.is_some() {
            builder = builder.with_scene_derivation(Box::new(Virtualised::new(device, &movers)));
        }
        let renderer = builder
            .with_external_device()
            .with_pass_build_context(Box::new(helio_mesh_host::presets::deferred))
            .build(Arc::clone(device), Arc::clone(queue), width, height, format);
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        Self {
            pace,
            frames: 0,
            device: Arc::clone(device),
            queue: Arc::clone(queue),
            scene,
            renderer,
            view: target.create_view(&Default::default()),
            sphere,
            white,
            runtime,
        }
    }

    /// Draws a frame and returns the milliseconds the CPU took to record it.
    fn frame(&mut self) -> f64 {
        self.frames += 1;
        if self.pace.log_frames {
            self.pace.note(format_args!("frame {}", self.frames));
        }
        std::thread::sleep(self.pace.pause);
        flush_scene_db(&self.scene, &self.queue);
        let camera = Camera::perspective_look_at(
            Vec3::new(0.0, 22.0, 34.0),
            Vec3::ZERO,
            Vec3::Y,
            1.0,
            SIZE[0] as f32 / SIZE[1] as f32,
            0.1,
            200.0,
        );
        let begun = Instant::now();
        self.renderer.render(&camera, &self.view).expect("frame");
        begun.elapsed().as_secs_f64() * 1000.0
    }

    /// Draws until the virtual geometry and the pipelines are there, then `frames` more.
    fn settle(&mut self, frames: usize) {
        let begun = Instant::now();
        while self
            .runtime
            .as_ref()
            .is_some_and(|runtime| !runtime.any_ready())
        {
            assert!(
                begun.elapsed().as_secs() < 120,
                "the virtual geometry never came"
            );
            self.frame();
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("the GPU finishes the frame");
        }
        let device = Arc::clone(&self.device);
        settle(&device, frames, || {
            self.frame();
        });
    }
}

/// What each frame after a change took, change by change; not a number where it
/// was not timed.
#[derive(Default)]
struct Samples(Vec<[f64; PERIOD]>);

impl Samples {
    fn set(&mut self, change: usize, after: usize, value: f64) {
        if self.0.len() <= change {
            self.0.resize(change + 1, [f64::NAN; PERIOD]);
        }
        self.0[change][after] = value;
    }

    /// The median of the frames `after` a change.
    fn median(&self, after: usize) -> f64 {
        let mut samples: Vec<f64> = self.0.iter().map(|change| change[after]).collect();
        samples.retain(|sample| !sample.is_nan());
        samples.sort_by(f64::total_cmp);
        samples.get(samples.len() / 2).copied().unwrap_or(f64::NAN)
    }

    /// A frame long after a change.
    fn rest(&self) -> f64 {
        self.median(PERIOD - 1)
    }

    /// The mean over the changes of all their frames, less as many at rest, and
    /// how many changes had every frame timed.
    fn window(&self) -> (f64, usize) {
        let sums: Vec<f64> = self
            .0
            .iter()
            .map(|change| change.iter().sum::<f64>())
            .filter(|sum| !sum.is_nan())
            .collect();
        let mean = sums.iter().sum::<f64>() / sums.len() as f64;
        (mean - PERIOD as f64 * self.rest(), sums.len())
    }
}

/// A number of the table, or a dash where nothing was timed.
fn cell(value: f64) -> String {
    if value.is_nan() {
        "-".to_owned()
    } else {
        format!("{value:.3}")
    }
}

/// The samples of the changes of one kind: a caster comes, or it goes.
#[derive(Default)]
struct Kind {
    cpu: Samples,
    gpu: Samples,
    faces: Samples,
}

/// Takes the GPU times that have arrived for the frames of `timed`, each a
/// change and how long after it the frame was. Returns whether a frame of a
/// change drew clusters.
fn take_gpu_times(
    stage: &Stage,
    timed: &mut HashMap<u64, (usize, usize)>,
    kinds: &mut [Kind; 2],
) -> bool {
    let tick_ms = f64::from(stage.renderer.gpu_timestamp_period_ns()) / 1.0e6;
    let mut clusters = false;
    for done in stage.renderer.completed_gpu_frames() {
        // A frame is offered several times, and counted once.
        let Some((change, after)) = timed.remove(&done.frame_index) else {
            continue;
        };
        let ticks: u64 = done
            .spans
            .iter()
            .filter(|span| {
                ["MeshShadow: ", "ShadowAtlas: ", "Shadow Dirty: "]
                    .iter()
                    .any(|of| span.name.starts_with(of))
            })
            .map(|span| span.end.saturating_sub(span.begin))
            .sum();
        kinds[change % 2]
            .gpu
            .set(change / 2, after, ticks as f64 * tick_ms);
        clusters |= done
            .spans
            .iter()
            .any(|span| span.name == "MeshShadow: clusters");
    }
    clusters
}

fn caster_name(movability: Movability) -> &'static str {
    if movability.can_move() {
        "movable"
    } else {
        "static"
    }
}

/// Lets a caster of `movability` come and go, a change every [`PERIOD`] frames,
/// and prints what the frames cost, a row for coming and one for going.
fn measure(stage: &mut Stage, scene: &str, movability: Movability) {
    let at = Vec3::new(0.5, 2.0, 0.5);
    let meshes = [stage.sphere, stage.white];
    let caster = caster_name(movability);
    stage.pace.note(format_args!(
        "{scene} {caster}: warm up, frame {}",
        stage.frames
    ));
    // Both changes once, so the timed ones ask for nothing new.
    let first = spawn_ball(&mut stage.scene, meshes, at, movability);
    stage.settle(PERIOD);
    stage.scene.world.despawn(first);
    stage.settle(PERIOD);

    let mut kinds = [Kind::default(), Kind::default()];
    let mut guest = None;
    let mut submitted = VecDeque::new();
    let mut timed = HashMap::new();
    let mut clusters = false;
    // The frames past the last change's only bring in the GPU times of its own.
    for frame in 0..CHANGES * PERIOD + 8 {
        let (change, after) = (frame / PERIOD, frame % PERIOD);
        let counted = change < CHANGES;
        if counted && after == 0 {
            stage.pace.note(format_args!(
                "{scene} {caster}: change {change}, frame {}",
                stage.frames
            ));
            guest = match guest.take() {
                Some(guest) => {
                    stage.scene.world.despawn(guest);
                    None
                }
                None => Some(spawn_ball(&mut stage.scene, meshes, at, movability)),
            };
        }
        let cpu = stage.frame();
        if counted {
            let index = stage.renderer.timing_snapshot().cpu_frame_index;
            timed.insert(index, (change, after));
            let atlas = stage
                .renderer
                .offered(SHADOW_ATLAS_TARGET)
                .expect("the shadow atlas");
            let kind = &mut kinds[change % 2];
            kind.cpu.set(change / 2, after, cpu);
            kind.faces
                .set(change / 2, after, atlas.selected.len() as f64);
        }
        submitted.push_back(stage.queue.submit(std::iter::empty()));
        if submitted.len() > AHEAD {
            stage
                .device
                .poll(wgpu::PollType::Wait {
                    submission_index: submitted.pop_front().flatten(),
                    timeout: None,
                })
                .expect("the GPU finishes the frame");
        }
        clusters |= take_gpu_times(stage, &mut timed, &mut kinds);
    }

    for (kind, way) in kinds.iter().zip(["comes", "goes"]) {
        let (gpu, changes) = kind.gpu.window();
        println!(
            "{scene} {caster:>7} {way:>5} | {:>6} {:>6.1} | {:>7} {:>7} {:>8} {:>5} | {:>7} {:>7} {:>8}",
            kind.faces.median(0),
            kind.faces.window().0,
            cell(kind.gpu.rest()),
            cell(kind.gpu.median(0)),
            cell(gpu),
            format!("{changes}/{}", CHANGES / 2),
            cell(kind.cpu.rest()),
            cell(kind.cpu.median(0)),
            cell(kind.cpu.window().0),
        );
        assert_eq!(
            kind.faces.rest(),
            0.0,
            "faces are still visited {PERIOD} frames after a change: that is no frame at rest"
        );
    }
    let timed_any = kinds.iter().any(|kind| !kind.gpu.rest().is_nan());
    assert!(
        clusters || !timed_any || stage.runtime.is_none() || !movability.can_move(),
        "the movers did not cast from their clusters"
    );
}

#[test]
#[ignore = "a measurement; run by hand"]
fn what_a_caster_that_comes_or_goes_costs() {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    })) else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    // Without ray queries the lights are shadowed from the maps.
    let mut features = adapter.features() - wgpu::Features::EXPERIMENTAL_RAY_QUERY;
    for without in asked("SHADOW_COST_WITHOUT")
        .iter()
        .flat_map(|l| l.split(','))
    {
        features.remove(match without.trim() {
            "timestamps" => {
                wgpu::Features::TIMESTAMP_QUERY
                    | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
                    | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES
            }
            "draw_count" => wgpu::Features::MULTI_DRAW_INDIRECT_COUNT,
            other => panic!("SHADOW_COST_WITHOUT does not know {other}"),
        });
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: helio::required_wgpu_features(features),
        required_limits: helio::required_wgpu_limits(adapter.limits()),
        experimental_features: helio::required_experimental_features(adapter.features()),
        ..Default::default()
    }))
    .expect("device");
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let info = adapter.get_info();
    println!("{} ({:?}), milliseconds, medians", info.name, info.backend);
    if !device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS)
    {
        println!("GPU times unavailable: the device has no timestamp queries");
    }
    let virtualised = helio_pass_vg::virtual_geometry_supported(&device);
    if !virtualised {
        println!("no rows with clusters: the device has no virtual geometry");
    }
    println!(
        "{:>5} {:>6} {:>8} {:>7} {:>5} | {:>13} | {:^30} | {:^24}",
        "", "", "", "", "", "faces visited", "GPU, shadow scopes", "CPU, whole frame"
    );
    println!(
        "{:>5} {:>6} {:>8} {:>7} {:>5} | {:>6} {:>6} | {:>7} {:>7} {:>8} {:>5} | {:>7} {:>7} {:>8}",
        "lamps",
        "movers",
        "drawn",
        "caster",
        "way",
        "change",
        "window",
        "rest",
        "change",
        "window",
        "timed",
        "rest",
        "change",
        "window"
    );
    let file = ball_clusters();
    let mut pace = Pace::from_env();
    let mut drawn_any = false;
    pace.note(format_args!("{} ({:?})", info.name, info.backend));
    for _ in 0..number("SHADOW_COST_REPEAT", 1) {
        for lamps in LAMPS {
            for (movers, clusters) in MOVERS {
                let drawn = if clusters { "clusters" } else { "mesh" };
                if clusters && !virtualised
                    || !chosen("SHADOW_COST_LAMPS", &lamps.to_string())
                    || !chosen("SHADOW_COST_MOVERS", &movers.to_string())
                    || !chosen("SHADOW_COST_DRAWN", drawn)
                {
                    continue;
                }
                drawn_any = true;
                let scene = format!("{lamps:>5} {movers:>6} {drawn:>8}");
                pace.note(format_args!("{scene}: build the scene"));
                let file = clusters.then_some(file.as_slice());
                let mut stage = Stage::new(&device, &queue, lamps, movers, file, pace);
                stage.pace.note(format_args!("{scene}: first frames"));
                // The atlas draws a few faces a frame at first.
                stage.settle(120);
                for movability in [Movability::Movable, Movability::Static] {
                    if chosen("SHADOW_COST_CASTER", caster_name(movability)) {
                        measure(&mut stage, &scene, movability);
                        stage.pace.note(format_args!("{scene}: rest"));
                        std::thread::sleep(stage.pace.rest);
                    }
                }
                pace = stage.pace;
            }
        }
    }
    assert!(
        drawn_any,
        "no scene has the lamps, movers and drawing asked for"
    );
    pace.note(format_args!("done"));
}
