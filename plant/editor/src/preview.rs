//! The viewport's real renders (`docs/public/docs/engine-dev/geometry/clade-editor-plan.md`): the original mesh and the Clade, each drawn by a
//! private Helio renderer over a private scene, with one camera.
//!
//! ```text
//! Viewport   the camera, the pointer and the keys, where the halves lie (side by side, a wipe, one alone)
//!   Half     Original: the stored plant drawn classically, its mesh
//!   Half     Clade:    the same plant drawn as its placements through virtual geometry; the scene's `CladeView`
//!                      says which part, which highlight and from what distance it is decided
//! ```
//!
//! A wipe draws each half only where it is seen: its surface is a strip of the view ([`strip`]) flush with its own
//! edge, and the renderer draws that window of the whole picture ([`ViewWindow`]), so the two halves together cost
//! about one view, not two.
//!
//! A half is an engine render runtime (`render_runtimes`, [`UpdateMode::WhenVisible`]) drawing into a surface of the
//! editor's device. Its scene is level JSON (a ground plane, the default level's sun and sky, one object whose
//! `FoliageVolume` names a one-plant layer) built in an editor task: nothing here reads a file or makes a
//! renderer on the UI thread. A half is made when a compare mode first draws it and hidden while none does.

#![cfg_attr(test, expect(clippy::disallowed_methods))]

use crate::drawn::{px_per_metre_at_one, side_yaw};
use crate::look::Compare;
use crate::model::SIDES;
use crate::viewport_input::{self, Capture, Change, Keys, Rig};
use editor_task_queue::{TaskDescription, TaskDuration};
use engine_backend::scene::{RuntimeLevel, SharedScene, new_scene};
use engine_backend::services::gpu_renderer::{GpuRenderer, GpuRendererBuilder};
use engine_backend::services::render_runtimes::{
    self, RuntimeDescription, RuntimeHandle, UpdateMode,
};
use engine_backend::subsystems::render::EditorCameraState;
use engine_backend::subsystems::render::helio_renderer::{HelioEditorMailbox, ViewWindow};
use gpui::*;
use helio_foliage_api::{PlacedInstance, StoredFoliage, StoredType};
use helio_vg_format::debug_view::PLANT_HIGHLIGHT_MODE;
use meshes_component::clade_view::CladeView;
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU32, AtomicU64};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use ui::spinner::Spinner;
use ui::{ActiveTheme as _, Icon, IconName, Sizable as _, v_flex};
use ui_common::in_task::InTask as _;
use ui_helio_viewport::capture::{self, PointerCapture, Polled};

/// The folder under the project's `.pulsar/cache/` the scenes are written in, and what it may hold: two files of a
/// few KB a half, named by the plant and rewritten in place.
pub const CACHE_FOLDER: &str = "clade_preview";
const CACHE: engine_fs::disk_budget::Budget = engine_fs::disk_budget::Budget {
    max_bytes: 4 << 20,
    max_entries: 64,
    keep_newest: 8,
    min_idle: Duration::from_secs(60 * 60),
};
/// The name of a scene's one plant.
const OBJECT_NAME: &str = "Clade preview";
/// The camera looks down a little at first, as the pictures of the whole plant do.
const OPENING_PITCH: f32 = -0.1;
/// A `coarser` within this share of the one in force is not worth a scene write.
const COARSER_STEP: f32 = 0.02;
/// A wipe half's surface is a multiple of this share of the view. A divider moving within a strip changes nothing in
/// the renderers (they keep their temporal history); only a step past it resizes one.
const STRIP_STEP: f32 = 0.125;
/// The divider stays this far from the edges.
const SPLIT: (f32, f32) = (0.03, 0.97);

/// The share of the view a half showing `shown` of it draws: `shown` rounded up to [`STRIP_STEP`]. While the divider is
/// dragged a half never shrinks below `held`, so a drag resizes each renderer at most once a step.
fn strip(shown: f32, held: f32, dragging: bool) -> f32 {
    let wanted = ((shown / STRIP_STEP - 1e-3).ceil() * STRIP_STEP).clamp(STRIP_STEP, 1.0);
    if dragging { wanted.max(held) } else { wanted }
}

/// Where the divider stands for a pointer `x` pixels across a view `width` pixels wide.
fn split_at(x: f32, width: f32) -> f32 {
    (x / width.max(1.0)).clamp(SPLIT.0, SPLIT.1)
}

/// The plant the viewport draws.
#[derive(Clone, Debug, PartialEq)]
pub struct Plant {
    pub project: PathBuf,
    /// Its mesh, as the level names it (project-relative).
    pub mesh: String,
    /// Crown radius and height, metres.
    pub radius: f32,
    pub height: f32,
}

/// The mesh a plant's source or cook stands beside (`trees/beech_B/beech_B.plantsrc` -> `.../beech_B.mesh`): what a
/// stored foliage type names, since the meshes' host finds a plant's Clade, atlas and classic sections by its mesh.
pub(crate) fn mesh_beside(source: &str) -> String {
    Path::new(source)
        .with_extension("mesh")
        .to_string_lossy()
        .replace('\\', "/")
}

/// What the viewport shows of the plant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shown {
    pub compare: Compare,
    /// The prototype drawn alone, or highlighted.
    pub only: Option<u32>,
    pub highlight: Option<u32>,
    /// The distance the Clade is decided for, metres.
    pub from: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Original,
    Clade,
}

impl Side {
    fn name(self) -> &'static str {
        match self {
            Self::Original => "original",
            Self::Clade => "clade",
        }
    }
}

// ── The scene ───────────────────────────────────────────────────────────────

fn level_json(layer: &str, virtual_geometry: bool) -> String {
    use serde_json::{from_str, json};
    // The ground, the sun and the sky are the shipped default level's own objects (see `preview_level`).
    let ground = json!({"id": "ground", "name": "Ground", "object_type": "Empty",
        "transform": {"position": [0.0, -0.5, 0.0], "rotation": [0.0, 0.0, 0.0], "scale": [0.4, 0.005, 0.4]},
        "visible": true, "locked": false, "parent": null, "children": [], "scene_path": "Ground", "props": {},
        "component_instances": [{"index": 0, "class_name": "StaticMeshComponent", "enabled": true,
            "data": {"mesh_asset": "meshes/primitives/SM_Cube.fbx", "movability": "Static",
                "legacy_material_override": {"base_color": [0.30, 0.34, 0.26, 1.0], "metallic": 0.0, "roughness": 0.95,
                    "emissive_color": [0.0, 0.0, 0.0], "emissive_intensity": 0.0, "alpha": 1.0}}}]});
    let plants = json!({"id": "plants", "name": OBJECT_NAME, "object_type": "Empty",
        "transform": {"position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0]},
        "visible": true, "locked": false, "parent": null, "children": [], "scene_path": OBJECT_NAME, "props": {},
        "component_instances": [{"index": 0, "class_name": "FoliageVolume", "enabled": true,
            "data": {"file": layer, "enabled": true, "virtual_geometry": virtual_geometry}}]});
    let sun =
        from_str::<serde_json::Value>(crate::preview_level::SUN).unwrap_or(serde_json::Value::Null);
    let sky =
        from_str::<serde_json::Value>(crate::preview_level::SKY).unwrap_or(serde_json::Value::Null);
    json!({"version": "2.1", "objects": [ground, sun, sky, plants], "world_settings": {"physics_enabled": false}, "metadata": {}, "editor": {}}).to_string()
}

/// Writes one half's scene (its layer of one plant at the origin and the level that names it) and returns the
/// level's path. Named by the plant, so two plants open at once never read each other's.
fn write_scene(plant: &Plant, side: Side) -> Result<PathBuf, String> {
    let folder = plant
        .project
        .join(".pulsar")
        .join("cache")
        .join(CACHE_FOLDER);
    engine_fs::virtual_fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
    let stem = format!(
        "{:016x}-{}",
        helio_clade_format::fnv1a64(plant.mesh.as_bytes()),
        side.name()
    );
    let placed = std::iter::once(PlacedInstance::upright(0, [0.0; 3], 0.0, 1.0));
    let types = vec![StoredType {
        mesh: plant.mesh.clone(),
        materials: String::new(),
        radius: plant.radius,
        height: plant.height,
    }];
    let layer = StoredFoliage::build(64.0, types, placed);
    let write = |name: &str, bytes: &[u8]| {
        engine_fs::virtual_fs::write_file_atomically(&folder.join(name), bytes)
            .map_err(|e| e.to_string())
    };
    let (layer_name, level_name) = (format!("{stem}.foliage"), format!("{stem}.level.json"));
    write(&layer_name, &layer.encode())?;
    write(
        &level_name,
        level_json(
            &format!(".pulsar/cache/{CACHE_FOLDER}/{layer_name}"),
            side == Side::Clade,
        )
        .as_bytes(),
    )?;
    engine_fs::disk_budget::enforce(&folder, &CACHE);
    Ok(folder.join(level_name))
}

/// A renderer over one half's scene, made off the UI thread.
struct Built {
    engine: Arc<Mutex<GpuRenderer>>,
    scene: SharedScene,
    mailbox: Option<HelioEditorMailbox>,
}

/// The file both halves draw: the imported `.mesh`, else the source model beside it (the meshes' host loads
/// either, and finds the plant's Clade by the same stem). `None`: neither is there.
fn drawn_mesh(project: &Path, mesh: &str) -> Option<String> {
    std::iter::once("mesh")
        .chain(crate::original::EXTENSIONS)
        .map(|e| {
            Path::new(mesh)
                .with_extension(e)
                .to_string_lossy()
                .replace('\\', "/")
        })
        .find(|file| engine_fs::virtual_fs::is_file(&project.join(file)))
}

fn build(plant: &Plant, side: Side) -> Result<Built, String> {
    let mesh = drawn_mesh(&plant.project, &plant.mesh)
        .ok_or_else(|| rust_i18n::t!("Clade.Preview.NoMesh", path = plant.mesh).to_string())?;
    let level = write_scene(
        &Plant {
            mesh,
            ..plant.clone()
        },
        side,
    )
    .map_err(|e| rust_i18n::t!("Clade.Preview.NotWritten", error = e).to_string())?;
    let scene = Arc::new(parking_lot::RwLock::new(new_scene()));
    // Never waits for the assets: the frame pump binds them as they finish.
    let prepared = RuntimeLevel::prepare_for_project(&level)
        .map_err(|e| rust_i18n::t!("Clade.Preview.NotLoaded", error = e).to_string())?;
    RuntimeLevel::apply_prepared(prepared, &mut scene.write().world)
        .map_err(|e| rust_i18n::t!("Clade.Preview.NotLoaded", error = e).to_string())?;
    let engine = GpuRendererBuilder::new(1, 1)
        .scene_db(scene.clone())
        .build();
    let mailbox = engine.editor_mailbox();
    // A renderer draws nothing without a render pipeline. The level editor assigns the level's (World Settings);
    // this scene has no such setting, so it runs the shipped default (found through the old default's id),
    // registered with the project's pipelines first.
    use engine_backend::subsystems::render::helio_renderer::pipelines;
    pipelines::ensure_project_pipelines();
    if let Some(mailbox) = &mailbox {
        mailbox.set_render_pipeline(Some(pipelines::migrate_pipeline_id(
            pipelines::LEGACY_DEFAULT_PIPELINE.to_string(),
        )));
    }
    Ok(Built {
        engine: Arc::new(Mutex::new(engine)),
        scene,
        mailbox,
    })
}

// ── One half ────────────────────────────────────────────────────────────────

/// One renderer's picture. It only draws: the camera and what is shown come from its [`Viewport`].
pub struct Half {
    scene: SharedScene,
    /// The UI thread never takes the engine's lock (the render thread holds it for a whole frame): it queues the
    /// camera and the debug mode here.
    mailbox: Option<HelioEditorMailbox>,
    runtime: RuntimeHandle,
    presence: Option<Subscription>,
    surface: Option<WgpuSurfaceHandle>,
    frames: Arc<AtomicU64>,
    refresh_millihertz: Arc<AtomicU32>,
    pump: ui_helio_viewport::PublishedFramePump,
    /// The [`CladeView`] the scene should hold, until it is written.
    pending: Option<CladeView>,
    shows: CladeView,
    /// The window of the view the renderer draws, when it draws a wipe's strip.
    window: Option<ViewWindow>,
}

impl Half {
    fn new(built: Built, side: Side, origin: &'static str) -> Self {
        let runtime = render_runtimes::global().create(
            RuntimeDescription {
                label: if side == Side::Original {
                    rust_i18n::t!("Clade.Renderer.Original").to_string()
                } else {
                    rust_i18n::t!("Clade.Renderer.Clade").to_string()
                },
                origin,
                scene_label: rust_i18n::t!("Clade.Renderer.Scene").to_string(),
                priority: 0,
                mode: UpdateMode::WhenVisible,
            },
            built.engine,
        );
        Self {
            scene: built.scene,
            mailbox: built.mailbox,
            runtime,
            presence: None,
            surface: None,
            frames: Arc::default(),
            refresh_millihertz: Arc::default(),
            pump: ui_helio_viewport::PublishedFramePump::new(),
            pending: None,
            shows: CladeView::default(),
            window: None,
        }
    }

    fn set_window(&mut self, window: Option<ViewWindow>) {
        if self.window != window {
            self.window = window;
            if let Some(mailbox) = &self.mailbox {
                mailbox.set_view_window(window);
            }
        }
    }

    fn look(&self, rig: &Rig, change: Change) {
        if let Some(mailbox) = &self.mailbox {
            let camera = EditorCameraState {
                position: rig.eye,
                yaw: rig.yaw,
                pitch: rig.pitch,
            };
            // A cut every frame of a drag leaves the temporal resolve no history (grain).
            if change.is_cut() {
                mailbox.queue_camera(camera);
            } else {
                mailbox.move_camera(camera);
            }
        }
    }

    fn show(&mut self, view: CladeView) {
        let want = self.pending.unwrap_or(self.shows);
        let near = (view.coarser / want.coarser.max(f32::EPSILON) - 1.0).abs() < COARSER_STEP;
        if (view.only, view.highlight) == (want.only, want.highlight) && near {
            return;
        }
        self.pending = Some(view);
        if let Some(mailbox) = &self.mailbox {
            mailbox.set_viewport_debug_mode(if view.highlight.is_some() {
                PLANT_HIGHLIGHT_MODE
            } else {
                0
            });
        }
        self.write_view();
    }

    /// Writes the waiting view into the scene, unless the render thread is reading it (then the next frame does).
    fn write_view(&mut self) {
        let Some(view) = self.pending else { return };
        let Some(mut store) = self.scene.try_write() else {
            return;
        };
        view.show(&mut store.world);
        drop(store);
        (self.shows, self.pending) = (view, None);
    }

    fn create_surface(&mut self, window: &mut Window, cx: &App) {
        match window.create_wgpu_surface_with_color_conversion(
            960,
            540,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            SurfaceColorConversion::LinearToSrgb,
        ) {
            Some(surface) if surface.is_device_lost() => {}
            Some(surface) => {
                if let Some(rate) = window
                    .display(cx)
                    .or_else(|| cx.primary_display())
                    .and_then(|d| d.refresh_rate_millihertz())
                    .filter(|rate| *rate > 0)
                {
                    self.refresh_millihertz
                        .store(rate, std::sync::atomic::Ordering::Relaxed);
                }
                self.runtime
                    .set_output(Arc::new(ui_helio_viewport::SurfaceTarget::new(
                        surface.clone(),
                        self.frames.clone(),
                        self.refresh_millihertz.clone(),
                    )));
                self.surface = Some(surface);
            }
            None => tracing::warn!("Clade editor: no surface to draw into"),
        }
    }
}

impl Render for Half {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if self.presence.is_none() {
            self.presence = Some(ui_helio_viewport::follow_window(
                self.runtime.clone(),
                window,
                cx,
            ));
        }
        if self.surface.is_none() {
            self.create_surface(window, cx);
        }
        if self.surface.is_some() {
            self.pump.start(self.frames.clone(), window, cx);
        }
        self.write_view();
        if self.pending.is_some() {
            // Still waiting for the scene: again next frame.
            cx.notify();
        }
        div().relative().size_full().overflow_hidden().children(
            self.surface
                .clone()
                .map(|surface| wgpu_surface(surface).absolute().inset_0()),
        )
    }
}

/// Where a half stands.
#[derive(Default)]
enum Slot {
    #[default]
    Unmade,
    Making {
        _task: Task<()>,
    },
    Ready(Entity<Half>),
    Failed(SharedString),
}

// ── The viewport ────────────────────────────────────────────────────────────

pub struct Viewport {
    /// The plugin that owns the renderers (`RuntimeDescription::origin`).
    origin: &'static str,
    plant: Plant,
    original: Slot,
    clade: Slot,
    shown: Shown,
    /// The editor's tab is in front, and its Viewport tab: nothing draws otherwise.
    visible: bool,
    rig: Rig,
    /// The user moved the camera: a resize no longer frames the plant.
    moved: bool,
    framed_for: f32,
    move_speed: f32,
    capture: Capture,
    last_pointer: Option<Point<Pixels>>,
    /// A left drag: where the pointer last was.
    turning: Option<Point<Pixels>>,
    keys: Keys,
    fly: Option<Task<()>>,
    /// The OS pointer capture while the camera is held (`ui_helio_viewport::capture`). None where the platform could
    /// not give it: the ordinary mouse-move events drive the camera then.
    pointer: Option<PointerCapture>,
    /// The button holding the camera; only its release ends the hold.
    held: Option<capture::Button>,
    /// Where the wipe's divider stands, 0 to 1 of the width.
    pub(crate) split: f32,
    /// Whether the divider is held (followed by window listeners until the button goes up).
    wiping: bool,
    /// The shares of the view the wipe's halves draw (original, Clade), see [`strip`].
    strips: [f32; 2],
    /// Where the viewport last drew.
    bounds: Rc<Cell<Bounds<Pixels>>>,
    scale_factor: f32,
    focus: FocusHandle,
}

/// The camera turned: the difference picture follows the side it sees.
pub struct Turned;

impl EventEmitter<Turned> for Viewport {}

impl Viewport {
    pub fn new(plant: Plant, shown: Shown, origin: &'static str, cx: &mut Context<Self>) -> Self {
        let mut this = Self {
            origin,
            plant,
            original: Slot::Unmade,
            clade: Slot::Unmade,
            shown,
            visible: true,
            rig: Rig {
                eye: [0.0; 3],
                yaw: -side_yaw(0),
                pitch: OPENING_PITCH,
            },
            moved: false,
            framed_for: 1.0,
            move_speed: viewport_input::configured_speed(),
            capture: Capture::None,
            last_pointer: None,
            turning: None,
            keys: Keys::default(),
            fly: None,
            pointer: None,
            held: None,
            split: 0.5,
            wiping: false,
            strips: [0.0; 2],
            bounds: Rc::default(),
            scale_factor: 1.0,
            focus: cx.focus_handle(),
        };
        this.frame(1.0);
        this.follow(cx);
        this
    }

    /// The side of the pictures (`Picture::Difference::side`) the camera is nearest.
    pub fn side(&self) -> u32 {
        nearest_side(self.rig.yaw)
    }

    pub fn show(&mut self, shown: Shown, cx: &mut Context<Self>) {
        if self.shown != shown {
            self.shown = shown;
            self.follow(cx);
            cx.notify();
        }
    }

    pub fn set_visible(&mut self, visible: bool, cx: &mut Context<Self>) {
        if self.visible != visible {
            self.visible = visible;
            if !visible {
                self.release();
            }
            self.follow(cx);
        }
    }

    /// The plant was built again: its Clade is loaded anew (the original did not change).
    pub fn rebuilt(&mut self, plant: Plant, cx: &mut Context<Self>) {
        if self.plant != plant {
            self.original = Slot::Unmade;
        }
        self.plant = plant;
        self.clade = Slot::Unmade;
        self.follow(cx);
        cx.notify();
    }

    fn draws(&self, side: Side) -> bool {
        self.visible
            && match side {
                Side::Original => self.shown.compare.draws_original(),
                Side::Clade => self.shown.compare.draws_clade(),
            }
    }

    fn slot(&mut self, side: Side) -> &mut Slot {
        match side {
            Side::Original => &mut self.original,
            Side::Clade => &mut self.clade,
        }
    }

    /// Makes the halves this mode draws, hides the others, and hands them the camera and the view.
    fn follow(&mut self, cx: &mut Context<Self>) {
        if self.shown.compare != Compare::Wipe {
            self.wiping = false;
        }
        for side in [Side::Original, Side::Clade] {
            let draws = self.draws(side);
            if draws && matches!(self.slot(side), Slot::Unmade) {
                let plant = self.plant.clone();
                let task = cx.in_task(
                    TaskDescription::new(
                        if side == Side::Original {
                            rust_i18n::t!("Clade.Task.OpenOriginalView").to_string()
                        } else {
                            rust_i18n::t!("Clade.Task.OpenCladeView").to_string()
                        },
                        "meshes.clade_editor",
                        TaskDuration::Short,
                    ),
                    move |ctx| {
                        ctx.set_phase(rust_i18n::t!("Clade.Phase.Renderer").to_string());
                        build(&plant, side)
                    },
                    move |this, built, cx| {
                        let origin = this.origin;
                        *this.slot(side) = match built {
                            Ok(built) => Slot::Ready(cx.new(|_| Half::new(built, side, origin))),
                            Err(why) => {
                                tracing::warn!("Clade editor: {why}");
                                Slot::Failed(why.into())
                            }
                        };
                        this.follow(cx);
                        cx.notify();
                    },
                );
                *self.slot(side) = Slot::Making { _task: task };
            }
            if let Slot::Ready(half) = self.slot(side) {
                half.read(cx).runtime.set_visible(draws);
            }
        }
        self.aim(Change::Step, cx);
    }

    /// Hands both halves the camera, as this kind of change, and the Clade what it shows from there.
    fn aim(&mut self, change: Change, cx: &mut Context<Self>) {
        let rig = self.rig;
        let view = CladeView {
            only: self.shown.only,
            highlight: self.shown.highlight.filter(|_| self.shown.only.is_none()),
            coarser: self.coarser(),
        };
        if let Slot::Ready(half) = &self.original {
            half.read(cx).look(&rig, change);
        }
        if let Slot::Ready(half) = &self.clade {
            half.update(cx, |half, _| {
                half.look(&rig, change);
                half.show(view);
            });
        }
        cx.emit(Turned);
    }

    /// What the pixel sizes are multiplied by so the plant, near the camera, is decided as it is from
    /// [`Shown::from`] in the view the editor's numbers are for ([`px_per_metre_at_one`]).
    fn coarser(&self) -> f32 {
        let height = f32::from(self.bounds.get().size.height) * self.scale_factor;
        coarser(
            self.rig.distance(self.pivot()) as f32,
            height,
            fov_y(),
            self.shown.from,
        )
    }

    fn pivot(&self) -> [f64; 3] {
        [0.0, f64::from(self.plant.height) * 0.5, 0.0]
    }

    /// Stands back until the whole plant fits a pane of this width over height.
    fn frame(&mut self, aspect: f32) {
        self.framed_for = aspect;
        self.rig = self.rig.framed(
            self.pivot(),
            fit(self.plant.radius, self.plant.height, fov_y(), aspect),
        );
    }

    /// F: the whole plant again, from the side it is seen from.
    fn frame_again(&mut self, cx: &mut Context<Self>) {
        self.moved = false;
        self.rig.pitch = OPENING_PITCH;
        self.frame(self.pane_aspect());
        self.aim(Change::Cut, cx);
    }

    fn pane_aspect(&self) -> f32 {
        let size = self.bounds.get().size;
        let across = if self.shown.compare == Compare::SideBySide {
            2.0
        } else {
            1.0
        };
        (f32::from(size.width) / across).max(1.0) / f32::from(size.height).max(1.0)
    }

    /// The camera moved by the user's hand.
    fn moved(&mut self, cx: &mut Context<Self>) {
        self.moved = true;
        self.aim(Change::Step, cx);
    }

    /// An arrow key: straight to the next of the eight sides, a cut.
    fn turn_cut(&mut self, yaw: f32, cx: &mut Context<Self>) {
        self.rig.turn(self.pivot(), yaw, 0.0);
        self.moved = true;
        self.aim(Change::Cut, cx);
    }

    pub fn turn(&mut self, yaw: f32, pitch: f32, cx: &mut Context<Self>) {
        self.rig.turn(self.pivot(), yaw, pitch);
        self.moved(cx);
    }

    // ── The held camera ──

    fn begin_capture(
        &mut self,
        capture: Capture,
        button: capture::Button,
        at: Point<Pixels>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if capture == Capture::None || self.capture != Capture::None {
            return;
        }
        self.capture = capture;
        self.held = Some(button);
        self.last_pointer = Some(at);
        self.pointer = PointerCapture::begin(window, at, button);
        window.focus(&self.focus, cx);
        self.fly = Some(cx.spawn(async move |this, cx| {
            let mut last = std::time::Instant::now();
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(4))
                    .await;
                let dt = last.elapsed().as_secs_f32().min(0.1);
                last = std::time::Instant::now();
                if this.update(cx, |this, cx| this.tick(dt, cx)).is_err() {
                    break;
                }
            }
        }));
    }

    /// Ends whatever the pointer does: the cursor is shown and put back, the fly keys forgotten. Safe at any time
    /// (the tab went behind another, Escape, focus loss).
    fn release(&mut self) {
        self.pointer = None;
        self.held = None;
        self.capture = Capture::None;
        self.last_pointer = None;
        self.turning = None;
        self.wiping = false;
        self.fly = None;
        self.keys = Keys::default();
    }

    /// A camera button went up: ends the hold it started, not one the other button holds.
    fn button_up(&mut self, button: capture::Button) {
        if capture::released_ends(self.held, button) {
            self.release();
        }
    }

    /// One tick of a held camera: the pointer's raw motion (look, or pan), then the fly keys.
    fn tick(&mut self, dt: f32, cx: &mut Context<Self>) {
        if self.capture == Capture::None {
            return;
        }
        match self.pointer.as_mut().map(PointerCapture::poll) {
            Some(Polled::Delta(dx, dy)) if dx != 0.0 || dy != 0.0 => self.drive(dx, dy, cx),
            // Focus or the button was lost without a mouse-up.
            Some(Polled::Lost) => return self.release(),
            _ => {}
        }
        if self.capture == Capture::Rotate && (self.keys.any_fly_key() || self.keys.ctrl) {
            self.rig.fly(&self.keys, self.move_speed, dt);
            self.moved(cx);
        }
    }

    /// Looks or pans by a pointer movement in pixels.
    fn drive(&mut self, dx: f32, dy: f32, cx: &mut Context<Self>) {
        match self.capture {
            Capture::Rotate => self.rig.look(dx, dy),
            Capture::Pan => self.rig.pan(dx, dy, self.move_speed),
            Capture::None => return,
        }
        self.moved(cx);
    }

    fn pointer_moved(&mut self, event: &MouseMoveEvent, cx: &mut Context<Self>) {
        if self.capture != Capture::None {
            if !matches!(
                event.pressed_button,
                Some(MouseButton::Right | MouseButton::Middle)
            ) {
                return self.release(); // The release was missed.
            }
            // With the OS capture the cursor stays put and the raw motion comes through the tick.
            if self.pointer.is_none()
                && let Some(last) = self.last_pointer.replace(event.position)
            {
                self.drive(
                    f32::from(event.position.x - last.x),
                    f32::from(event.position.y - last.y),
                    cx,
                );
            }
            return;
        }
        // The divider is followed by the window's own listeners (`Render`): the handle under the pointer hides this view
        // from the pointer.
        if self.wiping {
            return;
        }
        if event.pressed_button != Some(MouseButton::Left) {
            self.turning = None;
            return;
        }
        if let Some(last) = self.turning.replace(event.position) {
            let by = |d: Pixels| f32::from(d) * viewport_input::TURN;
            self.turn(
                by(event.position.x - last.x),
                -by(event.position.y - last.y),
                cx,
            );
        }
    }

    fn key(&mut self, event: &KeyDownEvent, cx: &mut Context<Self>) {
        let key = event.keystroke.key.as_str();
        (self.keys.shift, self.keys.ctrl) = (
            event.keystroke.modifiers.shift,
            event.keystroke.modifiers.control,
        );
        match key {
            "escape" => self.release(),
            "left" => self.turn_cut(-viewport_input::EIGHTH, cx),
            "right" => self.turn_cut(viewport_input::EIGHTH, cx),
            "f" => self.frame_again(cx),
            _ => {
                self.keys.set(key, true);
            }
        }
    }

    /// The pointer moved while the divider is held, anywhere over the window.
    fn drag_divider(&mut self, event: &MouseMoveEvent, cx: &mut Context<Self>) {
        if event.pressed_button != Some(MouseButton::Left) {
            return self.drop_divider(cx); // The release was missed.
        }
        let bounds = self.bounds.get();
        let split = split_at(
            f32::from(event.position.x - bounds.origin.x),
            f32::from(bounds.size.width),
        );
        if split != self.split {
            self.split = split;
            cx.notify();
        }
    }

    /// The divider was let go: the strips may shrink to what is seen.
    fn drop_divider(&mut self, cx: &mut Context<Self>) {
        if self.wiping {
            self.wiping = false;
            cx.notify();
        }
    }

    /// Sizes the wipe's strips and tells each renderer which window of the view it draws. Every other mode draws
    /// whole views.
    fn window_halves(&mut self, cx: &mut Context<Self>) {
        let width = (f32::from(self.bounds.get().size.width) * self.scale_factor)
            .round()
            .max(0.0) as u32;
        let wipe = self.shown.compare == Compare::Wipe;
        self.strips = if !wipe {
            [0.0; 2]
        } else if width == 0 {
            [1.0; 2] // Not laid out yet: whole views, until it is.
        } else {
            [
                strip(self.split, self.strips[0], self.wiping),
                strip(1.0 - self.split, self.strips[1], self.wiping),
            ]
        };
        for (slot, right) in [(&self.original, false), (&self.clade, true)] {
            if let Slot::Ready(half) = slot {
                let window = (wipe && width > 0).then_some(ViewWindow {
                    full_width: width,
                    right,
                });
                half.update(cx, |half, _| half.set_window(window));
            }
        }
    }

    /// A wipe's side: clipped to the `shown` share of the view at its edge, holding the half's strip flush with that
    /// edge (the whole side while there is no picture to put in it).
    fn wipe_side(&self, side: Side, shown: f32, cx: &App) -> Div {
        let (strip, right) = match side {
            Side::Original => (self.strips[0], false),
            Side::Clade => (self.strips[1], true),
        };
        let ready = matches!(
            if right { &self.clade } else { &self.original },
            Slot::Ready(_)
        );
        let inner = if ready { strip / shown } else { 1.0 };
        let held = div()
            .absolute()
            .top_0()
            .bottom_0()
            .w(relative(inner))
            .child(self.pane(side, cx));
        let outer = div()
            .absolute()
            .top_0()
            .bottom_0()
            .w(relative(shown))
            .overflow_hidden();
        if right {
            outer.right_0().child(held.right_0())
        } else {
            outer.left_0().child(held.left_0())
        }
    }

    /// One pane: the half's picture, or what stands in for it.
    fn pane(&self, side: Side, cx: &App) -> AnyElement {
        let theme = cx.theme();
        let note = |icon: AnyElement, text: SharedString| {
            v_flex()
                .size_full()
                .items_center()
                .justify_center()
                .gap_2()
                .px_6()
                .text_sm()
                .text_center()
                .text_color(theme.muted_foreground)
                .child(icon)
                .child(text)
                .into_any_element()
        };
        match if side == Side::Original {
            &self.original
        } else {
            &self.clade
        } {
            Slot::Ready(half) => half.clone().into_any_element(),
            Slot::Failed(why) => note(
                Icon::new(IconName::TriangleAlert)
                    .text_color(theme.warning)
                    .into_any_element(),
                why.clone(),
            ),
            Slot::Unmade | Slot::Making { .. } => note(
                Spinner::new().small().into_any_element(),
                if side == Side::Original {
                    rust_i18n::t!("Clade.Preview.OpeningOriginal").to_string()
                } else {
                    rust_i18n::t!("Clade.Preview.OpeningClade").to_string()
                }
                .into(),
            ),
        }
    }

    fn divider(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        div()
            .id("clade-wipe")
            .absolute()
            .top_0()
            .bottom_0()
            .left(relative(self.split))
            .ml(px(-12.0))
            .w(px(24.0))
            .flex()
            .items_center()
            .justify_center()
            .cursor_col_resize()
            .occlude()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.wiping = true;
                    cx.stop_propagation();
                    cx.notify();
                }),
            )
            .child(
                div()
                    .absolute()
                    .top_0()
                    .bottom_0()
                    .w(px(2.0))
                    .bg(theme.foreground),
            )
            .child(
                div()
                    .size_7()
                    .rounded_full()
                    .flex()
                    .items_center()
                    .justify_center()
                    .bg(theme.foreground)
                    .text_color(theme.background)
                    .child(Icon::new(IconName::ChevronLeft).xsmall())
                    .child(Icon::new(IconName::ChevronRight).xsmall()),
            )
    }
}

/// The renderer's vertical field of view, radians (the project's `rendering.camera_fov_y_degrees`).
fn fov_y() -> f32 {
    engine_state::settings::global_config()
        .get(
            engine_state::settings::NS_PROJECT,
            "rendering",
            "camera_fov_y_degrees",
        )
        .ok()
        .and_then(|v| v.as_float().ok())
        .filter(|v| (5.0..170.0).contains(v))
        .map_or(45.0, |v| v as f32)
        .to_radians()
}

/// How far back a plant standing in the middle fits a view of this field of view and width over height.
fn fit(radius: f32, height: f32, fov_y: f32, aspect: f32) -> f32 {
    let (radius, height) = (radius.max(0.05), height.max(0.05));
    let half = (fov_y * 0.5).tan();
    // Its near side is a radius closer than its middle.
    (radius + 1.06 * (height * 0.5 / half).max(radius / (half * aspect.max(0.1))))
        .clamp(0.3, 2000.0)
}

/// The pictures' side a camera at `yaw` is nearest. A picture's yaw is where its viewer stands, the camera's where it
/// looks, so they run opposite ways.
fn nearest_side(yaw: f32) -> u32 {
    let turns = (-yaw - side_yaw(0)) / std::f32::consts::TAU;
    ((turns.rem_euclid(1.0) * SIDES as f32).round() as u32) % SIDES
}

/// See [`Viewport::coarser`]: the pixels a metre covers here over what it covers from `from` metres in the view the
/// editor's numbers are for.
fn coarser(away: f32, height_px: f32, fov_y: f32, from: f32) -> f32 {
    if height_px < 1.0 {
        return 1.0;
    }
    let here = height_px * 0.5 / (fov_y * 0.5).tan() / away.max(0.05);
    (here * from / px_per_metre_at_one()).clamp(0.05, 1000.0)
}

impl Focusable for Viewport {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl Render for Viewport {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.scale_factor = window.scale_factor();
        let aspect = self.pane_aspect();
        if !self.moved
            && self.bounds.get().size.height > px(1.0)
            && (aspect / self.framed_for - 1.0).abs() > 0.01
        {
            self.frame(aspect);
            self.aim(Change::Step, cx);
        }
        self.window_halves(cx);
        let split = self.split;
        let compare = self.shown.compare;
        let border = cx.theme().border;
        let panes = match compare {
            Compare::SideBySide => div()
                .size_full()
                .flex()
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .h_full()
                        .child(self.pane(Side::Original, cx)),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .h_full()
                        .border_l_1()
                        .border_color(border)
                        .child(self.pane(Side::Clade, cx)),
                ),
            Compare::Wipe => div()
                .size_full()
                .relative()
                .child(self.wipe_side(Side::Original, split, cx))
                .child(self.wipe_side(Side::Clade, 1.0 - split, cx))
                .child(self.divider(cx)),
            Compare::Original => div().size_full().child(self.pane(Side::Original, cx)),
            Compare::Clade => div().size_full().child(self.pane(Side::Clade, cx)),
            // A picture, drawn by the editor over this view: the pointer still turns the plant.
            Compare::Difference => div().size_full(),
        };
        let cell = self.bounds.clone();
        let (viewport, wiping) = (cx.entity(), self.wiping);
        let id = viewport.entity_id();
        div()
            .id("clade-viewport")
            .relative()
            .size_full()
            .overflow_hidden()
            .track_focus(&self.focus)
            .cursor_grab()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, event: &MouseDownEvent, window, cx| {
                    window.focus(&this.focus, cx);
                    this.turning = Some(event.position);
                }),
            )
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(|this, event: &MouseDownEvent, window, cx| {
                    this.begin_capture(
                        viewport_input::capture_for(
                            viewport_input::Button::Right,
                            event.modifiers.shift,
                        ),
                        capture::Button::Right,
                        event.position,
                        window,
                        cx,
                    );
                }),
            )
            .on_mouse_down(
                MouseButton::Middle,
                cx.listener(|this, event: &MouseDownEvent, window, cx| {
                    this.begin_capture(
                        viewport_input::capture_for(viewport_input::Button::Middle, false),
                        capture::Button::Middle,
                        event.position,
                        window,
                        cx,
                    );
                }),
            )
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _, _, _| this.turning = None),
            )
            .on_mouse_up(
                MouseButton::Right,
                cx.listener(|this, _, _, _| this.button_up(capture::Button::Right)),
            )
            .on_mouse_up(
                MouseButton::Middle,
                cx.listener(|this, _, _, _| this.button_up(capture::Button::Middle)),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|this, _, _, _| this.turning = None),
            )
            .on_mouse_up_out(
                MouseButton::Right,
                cx.listener(|this, _, _, _| this.button_up(capture::Button::Right)),
            )
            .on_mouse_up_out(
                MouseButton::Middle,
                cx.listener(|this, _, _, _| this.button_up(capture::Button::Middle)),
            )
            .on_mouse_move(
                cx.listener(|this, event: &MouseMoveEvent, _, cx| this.pointer_moved(event, cx)),
            )
            .on_scroll_wheel(cx.listener(|this, event: &ScrollWheelEvent, _, cx| {
                let dy = f32::from(event.delta.pixel_delta(px(16.0)).y);
                if this.capture == Capture::Rotate {
                    this.move_speed = viewport_input::scrolled_speed(this.move_speed, dy);
                } else {
                    let pivot = this.pivot();
                    this.rig.zoom(pivot, dy);
                    this.moved(cx);
                }
            }))
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| this.key(event, cx)))
            .on_key_up(cx.listener(|this, event: &KeyUpEvent, _, _| {
                (this.keys.shift, this.keys.ctrl) = (
                    event.keystroke.modifiers.shift,
                    event.keystroke.modifiers.control,
                );
                this.keys.set(event.keystroke.key.as_str(), false);
            }))
            .on_modifiers_changed(cx.listener(|this, event: &ModifiersChangedEvent, _, _| {
                (this.keys.shift, this.keys.ctrl) = (event.modifiers.shift, event.modifiers.control)
            }))
            .child(panes)
            .child(
                canvas(
                    move |bounds, window, _| {
                        if cell.replace(bounds) != bounds {
                            // The strips and the camera's framing were made for the old size.
                            window.on_next_frame(move |_, cx| cx.notify(id));
                        }
                    },
                    move |_, _, window, _| {
                        if !wiping {
                            return;
                        }
                        let moving = viewport.clone();
                        window.on_mouse_event(move |event: &MouseMoveEvent, phase, _, cx| {
                            if phase == DispatchPhase::Capture {
                                moving.update(cx, |this, cx| this.drag_divider(event, cx));
                            }
                        });
                        let dropping = viewport.clone();
                        window.on_mouse_event(move |event: &MouseUpEvent, phase, _, cx| {
                            if phase == DispatchPhase::Capture && event.button == MouseButton::Left
                            {
                                dropping.update(cx, |this, cx| this.drop_divider(cx));
                            }
                        });
                    },
                )
                .absolute()
                .inset_0(),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::{
        SIDES, SPLIT, STRIP_STEP, coarser, drawn_mesh, fit, level_json, mesh_beside, nearest_side,
        side_yaw, split_at, strip,
    };
    use crate::drawn::{FOV_DEGREES, HEIGHT_PX};

    #[::core::prelude::v1::test]
    fn a_wipe_draws_about_one_view_and_covers_both_sides() {
        assert_eq!(
            (strip(0.5, 0.0, false), strip(1.0 - 0.5, 0.0, false)),
            (0.5, 0.5),
            "the opening divider halves the cost"
        );
        for step in 0..=940 {
            let split = SPLIT.0 + step as f32 * 0.001;
            let (left, right) = (strip(split, 0.0, false), strip(1.0 - split, 0.0, false));
            assert!(
                left >= split - 1e-4 && right >= 1.0 - split - 1e-4,
                "{split}: the strips cover what is seen"
            );
            assert!(
                left + right <= 1.0 + 2.0 * STRIP_STEP + 1e-4,
                "{split}: {left} + {right}"
            );
        }
    }

    #[::core::prelude::v1::test]
    fn a_dragged_divider_resizes_a_half_only_past_its_strip() {
        // Back and forth across a strip's edge while dragging: one resize, then none.
        let mut held = strip(0.45, 0.0, true);
        assert_eq!(held, 0.5);
        for split in [0.48, 0.5, 0.52, 0.49, 0.3] {
            held = strip(split, held, true);
        }
        assert_eq!(held, 0.625);
        assert_eq!(
            strip(0.3, held, false),
            0.375,
            "let go, it shrinks to what is seen"
        );
    }

    #[::core::prelude::v1::test]
    fn the_divider_stays_inside_the_view() {
        assert_eq!(split_at(250.0, 1000.0), 0.25);
        assert_eq!((split_at(-80.0, 1000.0), split_at(4000.0, 1000.0)), SPLIT);
        assert_eq!(split_at(5.0, 0.0), SPLIT.1, "not laid out: still in range");
    }

    #[::core::prelude::v1::test]
    fn a_scene_has_a_sun_a_sky_a_ground_and_the_plant() {
        for clade in [false, true] {
            let level: serde_json::Value =
                serde_json::from_str(&level_json("x.foliage", clade)).expect("valid JSON");
            let objects = level["objects"].as_array().unwrap();
            let has = |class: &str| {
                objects
                    .iter()
                    .any(|o| o["component_instances"][0]["class_name"] == class)
            };
            assert!(
                [
                    "StaticMeshComponent",
                    "LightComponent",
                    "AtmosphereComponent",
                    "FoliageVolume"
                ]
                .into_iter()
                .all(has)
            );
            let plant = &objects
                .iter()
                .find(|o| o["name"] == super::OBJECT_NAME)
                .unwrap()["component_instances"][0]["data"];
            assert_eq!(
                (&plant["file"], &plant["virtual_geometry"]),
                (&"x.foliage".into(), &clade.into())
            );
        }
    }

    #[::core::prelude::v1::test]
    fn the_whole_plant_fits_a_tall_pane_and_a_wide_one() {
        let (radius, height, fov) = (6.0f32, 23.7f32, 45f32.to_radians());
        for aspect in [0.5, 1.0, 2.2] {
            let away = fit(radius, height, fov, aspect);
            let half = (fov * 0.5).tan() * (away - radius);
            assert!(
                height * 0.5 <= half && radius <= half * aspect,
                "aspect {aspect}: {away} m"
            );
            assert!(
                height * 0.5 > half * 0.8 || radius > half * aspect * 0.8,
                "and fills it"
            );
        }
    }

    #[::core::prelude::v1::test]
    fn the_camera_finds_the_picture_taken_from_its_side() {
        for side in 0..SIDES {
            for off in [-0.35f32, 0.0, 0.35] {
                assert_eq!(nearest_side(-side_yaw(side) + off), side);
                assert_eq!(
                    nearest_side(-side_yaw(side) + off + std::f32::consts::TAU),
                    side
                );
            }
        }
    }

    #[::core::prelude::v1::test]
    fn the_scale_takes_the_near_view_to_the_far_one() {
        let (height, fov) = (HEIGHT_PX as f32, FOV_DEGREES.to_radians());
        // The same view twice as close decides by twice the pixels.
        assert!((coarser(30.0, height, fov, 60.0) - 2.0).abs() < 1e-3);
        assert!((coarser(25.0, height, fov, 25.0) - 1.0).abs() < 1e-3);
        assert!(
            (coarser(25.0, height * 0.5, fov, 25.0) - 0.5).abs() < 1e-3,
            "a small pane has fewer pixels a metre"
        );
        assert_eq!(coarser(25.0, 0.0, 1.0, 25.0), 1.0, "not laid out yet");
    }

    #[::core::prelude::v1::test]
    fn a_stored_type_names_the_mesh_beside_the_source() {
        assert_eq!(
            mesh_beside("trees/beech_B/beech_B.plantsrc"),
            "trees/beech_B/beech_B.mesh"
        );
        assert_eq!(mesh_beside("a\\b\\x.clade"), "a/b/x.mesh");
    }

    #[::core::prelude::v1::test]
    fn the_views_draw_the_source_model_until_it_is_imported() {
        let project =
            std::env::temp_dir().join(format!("clade_editor_drawn_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&project);
        std::fs::create_dir_all(project.join("trees")).unwrap();
        let drawn = || drawn_mesh(&project, "trees/beech.mesh");
        assert_eq!(drawn(), None);
        std::fs::write(project.join("trees/beech.gltf"), "{}").unwrap();
        assert_eq!(drawn().as_deref(), Some("trees/beech.gltf"));
        std::fs::write(project.join("trees/beech.mesh"), "").unwrap();
        assert_eq!(
            drawn().as_deref(),
            Some("trees/beech.mesh"),
            "the import is what a level names"
        );
        std::fs::remove_dir_all(&project).unwrap();
    }
}
