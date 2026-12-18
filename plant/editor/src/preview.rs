//! The preview viewport (`.agents/CLADE_EDITOR_PLAN.md`, D5): the plant's placements drawn by a
//! private Helio renderer in the editor, with the gizmo for the selected placement.
//!
//! Built on the pattern of `plugins/vendor/render_bps/src/preview.rs`: an engine render runtime
//! (`render_runtimes`, [`UpdateMode::WhenVisible`]) drawing into a surface of the editor's wgpu
//! device, over a private scene (its own SceneDB) made from level JSON: a ground plane, a sun and
//! one object with a `StoredFoliageComponent` naming a one-file layer written under
//! `.pulsar/cache/clade_preview/`. The layer alternates between two names (a.foliage, b.foliage) with every edit (three files in all, never
//! accumulating). **Virtual geometry is off by default** (`PreviewScene::virtual_geometry`): it draws trees badly today.
//!
//! Compiled only with the `preview` feature, which needs the engine render crates; the meshes
//! plugin's window 1 adds them (`.agents/CLADE_EDITOR_PLAN.md`, "Windows"). Written against the
//! APIs `render_bps` uses; **not yet compiled or run**.
//!
//! What it shows today is the placements through the engine's stored-foliage path (the plant as
//! the engine draws it now). The Clade draw path itself (M9) is not connected: the viewport does
//! not yet show what the Clade does.

use crate::place::{self, Axis, Ray};
use engine_backend::scene::{new_scene, RuntimeLevel, SharedScene};
use engine_backend::services::gpu_renderer::{GpuRenderer, GpuRendererBuilder};
use engine_backend::services::render_runtimes::{self, RuntimeDescription, RuntimeHandle, UpdateMode};
use engine_backend::subsystems::render::helio_renderer::HelioEditorMailbox;
use engine_backend::subsystems::render::EditorCameraState;
use gpui::*;
use helio_clade_format::source::Affine;
use helio_foliage_api::{PlacedInstance, StoredFoliage, StoredType};
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU32, AtomicU64};
use std::sync::{Arc, Mutex};
use ui::dock::{Panel, PanelEvent};
use ui::button::{Button, ButtonVariants as _};
use ui::{h_flex, ActiveTheme as _, Disableable as _, Sizable as _};

/// The folder under the project's `.pulsar/cache/` the preview writes its two files in.
pub const CACHE_FOLDER: &str = "clade_preview";
/// The vertical field of view the gizmo's picking assumes, degrees (to be checked against the
/// renderer's camera in the screenshot session).
const FOV_DEGREES: f32 = 60.0;
/// How long the gizmo's handles are, metres (the picking uses the same).
const GIZMO_LENGTH: f32 = 2.0;

/// What the preview draws.
#[derive(Clone, Debug)]
pub struct PreviewScene {
    pub project: PathBuf,
    /// The plant, as the level names a mesh (project-relative).
    pub plant: String,
    /// Bounding radius and height of the plant at scale 1, metres.
    pub radius: f32,
    pub height: f32,
    pub placements: Vec<Affine>,
    /// Draw near plants through the Clade (virtual geometry) path; off draws the classic drawer
    /// and impostors. Off by default: virtual geometry draws trees badly today. The Clade / Classic
    /// toolbar choice sets it. The renderer also needs a session override forcing VG mode on (the
    /// project's mode is off); that override is staged elsewhere and the project file is never written.
    pub virtual_geometry: bool,
    /// Counts rewrites, to alternate the layer's file name.
    pub revision: u32,
}

/// What the viewport tells the editor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PreviewEvent {
    /// The gizmo's axis was dragged: the selected placement should move by `delta` metres along it.
    Drag { axis: Axis, delta: f32 },
    /// A drag ended (one undo step).
    DragEnd,
    /// A level chip was clicked: the editor applies it as a session override of the clade settings.
    Forced(crate::debug::Forced),
}

impl EventEmitter<PreviewEvent> for PlantPreview {}

pub struct PlantPreview {
    /// The plugin that owns the renderer (`RuntimeDescription::origin`).
    origin: &'static str,
    engine: Arc<Mutex<GpuRenderer>>,
    /// The preview's private scene: an edit that keeps the renderer writes the layer component here.
    scene_db: SharedScene,
    /// The renderer's mailbox: the UI thread never takes the engine's lock (the render thread holds it for the
    /// whole frame, 50 ms and more on a first frame), it queues the camera and the debug view here.
    mailbox: Option<HelioEditorMailbox>,
    runtime: RuntimeHandle,
    window_presence: Option<gpui::Subscription>,
    surface: Option<WgpuSurfaceHandle>,
    frames: Arc<AtomicU64>,
    display_refresh_millihertz: Arc<AtomicU32>,
    frame_pump: ui_helio_viewport::PublishedFramePump,
    scene: PreviewScene,
    /// The camera, a free fly camera as in the level editor (`viewport_input`).
    eye: [f64; 3],
    yaw: f32,
    pitch: f32,
    /// Fly speed, units per second: the editor's `viewport/camera_move_speed`, changed by the wheel while the
    /// right button is held.
    move_speed: f32,
    /// What the pointer is doing to the camera (right: look and fly, middle or Shift+right: pan).
    capture: crate::viewport_input::Capture,
    last_pointer: Option<Point<Pixels>>,
    keys: crate::viewport_input::Keys,
    fly_task: Option<Task<()>>,
    /// The OS pointer capture while the camera is held: cursor hidden and locked, raw relative motion (the level
    /// editor's, `ui_helio_viewport::capture`). None where the platform could not give it over: the ordinary
    /// mouse-move events drive the camera then.
    pointer: Option<ui_helio_viewport::capture::PointerCapture>,
    /// The selected placement's position, where the gizmo stands.
    gizmo_at: Option<[f32; 3]>,
    drag: Drag,
    /// Where the viewport last drew, for turning a pointer position into a ray.
    bounds: Rc<Cell<Bounds<Pixels>>>,
    status: Option<String>,
    /// Placements waiting for the rebuild that follows the last edit by [`REBUILD_DELAY`].
    coalesce: Coalesce,
    rebuild_task: Option<Task<()>>,
    /// The renderer's debug view (0: the lit image).
    debug_view: u32,
    /// The forced level or thinning-off choice. A local setting: it drives the renderer's D6 word once that
    /// exists (`debug::FORCE_WORD_BUILT`); until then its controls are disabled.
    forced: crate::debug::Forced,
    focus_handle: FocusHandle,
    /// Whether the editor's tab is in front, and whether the inner dock shows this panel: the runtime draws only
    /// when both are.
    tab_active: bool,
    dock_active: bool,
    /// A passive preview only draws (the Wipe's classic half): no input, no gizmo, its camera is its leader's.
    passive: bool,
    /// The passive previews this one drives: their mailboxes get this camera, their runtimes this visibility.
    followers: Vec<(HelioEditorMailbox, RuntimeHandle)>,
}

/// Whether the preview's runtime should draw.
pub(crate) fn shown(tab_active: bool, dock_active: bool) -> bool {
    tab_active && dock_active
}

#[derive(Clone, Copy)]
enum Drag {
    None,
    Axis { axis: Axis, from: Ray, sent: f32 },
}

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
        "component_instances": [{"index": 0, "class_name": "StoredFoliageComponent", "enabled": true,
            "data": {"file": layer, "enabled": true, "virtual_geometry": virtual_geometry, "switch_scale": 1.0}}]});
    let sun = from_str::<serde_json::Value>(crate::preview_level::SUN).unwrap_or(serde_json::Value::Null);
    let sky = from_str::<serde_json::Value>(crate::preview_level::SKY).unwrap_or(serde_json::Value::Null);
    json!({"version": "2.1", "objects": [ground, sun, sky, plants], "world_settings": {"physics_enabled": false}, "metadata": {}, "editor": {}}).to_string()
}

/// The mesh a plant's source or cook stands beside (`trees/beech_B/beech_B.plantsrc` -> `.../beech_B.mesh`): what a
/// stored foliage type names, since the meshes' host finds a plant's Clade, atlas and classic sections by its mesh.
pub(crate) fn mesh_beside(source: &str) -> String {
    Path::new(source).with_extension("mesh").to_string_lossy().replace('\\', "/")
}

/// Writes the preview's files and returns the level's path: the layer under one of two alternating
/// names (`a.foliage`, `b.foliage`, by the scene's revision, so a rewrite never depends on in-place
/// hot reload) and the level that names it. Three files at most, ever.
pub fn write_scene(scene: &PreviewScene) -> Result<PathBuf, String> {
    let dir = scene.project.join(".pulsar").join("cache").join(CACHE_FOLDER);
    let relative = write_layer(scene)?;
    let level_path = dir.join("preview.level.json");
    engine_fs::virtual_fs::write_file_atomically(&level_path, level_json(&relative, scene.virtual_geometry).as_bytes()).map_err(|e| e.to_string())?;
    Ok(level_path)
}

/// Writes the layer file for the scene's placements under the name its revision picks, and returns its
/// project-relative path (what the component's `file` names).
fn write_layer(scene: &PreviewScene) -> Result<String, String> {
    let dir = scene.project.join(".pulsar").join("cache").join(CACHE_FOLDER);
    engine_fs::virtual_fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    // One plant at the origin: a stored instance is a whole plant (the mesh the type names, drawn through its
    // Clade), not one of the plant's twig or leaf placements. Those are edited in the document and show in the
    // preview after Recook, which cooks them into the Clade this instance draws.
    let placed = std::iter::once(PlacedInstance { kind: 0, position: [0.0; 3], yaw_degrees: 0.0, tilt_degrees: [0.0; 2], scale: 1.0, variant: 0 });
    let types = vec![StoredType { mesh: scene.plant.clone(), materials: String::new(), radius: scene.radius, height: scene.height }];
    let layer = StoredFoliage::build(64.0, types, placed);
    let name = if scene.revision % 2 == 0 { "a.foliage" } else { "b.foliage" };
    let layer_path = dir.join(name);
    engine_fs::virtual_fs::write_file_atomically(&layer_path, &layer.encode()).map_err(|e| e.to_string())?;
    Ok(format!(".pulsar/cache/{CACHE_FOLDER}/{name}"))
}

/// The name of the preview's one object (the one carrying the layer component).
const OBJECT_NAME: &str = "Clade preview";

fn build_engine(level: &Path) -> (Arc<Mutex<GpuRenderer>>, SharedScene, Option<String>) {
    let scene = Arc::new(parking_lot::RwLock::new(new_scene()));
    let mut note = None;
    {
        let mut store = scene.write();
        // Never waits for the assets: the frame pump binds them as they finish.
        if let Err(e) = RuntimeLevel::prepare_for_project(level).and_then(|prepared| RuntimeLevel::apply_prepared(prepared, &mut store.world)) {
            note = Some(format!("The preview scene did not load: {e}"));
        }
    }
    let engine = Arc::new(Mutex::new(GpuRendererBuilder::new(1, 1).scene_db(scene.clone()).build()));
    // A renderer draws nothing without a render pipeline. The level editor assigns the level's (World Settings);
    // the preview has no such setting, so it runs the shipped default (the `pulsar.default_pipelines` plugin's
    // Deferred graph, found through the old default's id), registered with the project's pipelines first.
    {
        use engine_backend::subsystems::render::helio_renderer::pipelines;
        pipelines::ensure_project_pipelines();
        let id = pipelines::migrate_pipeline_id(pipelines::LEGACY_DEFAULT_PIPELINE.to_string());
        if let Ok(engine) = engine.lock() {
            if let Some(mailbox) = engine.editor_mailbox() {
                mailbox.set_render_pipeline(Some(id));
            }
        }
    }
    (engine, scene, note)
}

impl PlantPreview {
    pub fn new(scene: PreviewScene, origin: &'static str, cx: &mut Context<Self>) -> Self {
        let (engine, scene_db, status) = match write_scene(&scene) {
            Ok(level) => build_engine(&level),
            Err(e) => {
                let (engine, scene_db, _) = build_engine(Path::new(""));
                (engine, scene_db, Some(format!("The preview files could not be written: {e}")))
            }
        };
        let status = status.or_else(|| {
            (!engine_fs::virtual_fs::is_file(&scene.project.join(&scene.plant))).then(|| format!("No mesh at {} beside the plant source: the preview has nothing to draw the plant with.", scene.plant))
        });
        let runtime = start_runtime(&engine, origin);
        let (focus, distance) = fit(scene.radius, scene.height);
        let opening = crate::viewport_input::Rig { eye: focus, yaw: 0.0, pitch: -0.2 }.framed(focus, distance);
        let mailbox = engine.lock().ok().and_then(|e| e.editor_mailbox());
        let this = Self {
            origin,
            engine,
            scene_db,
            mailbox,
            runtime,
            window_presence: None,
            surface: None,
            frames: Arc::new(AtomicU64::new(0)),
            display_refresh_millihertz: Arc::new(AtomicU32::new(0)),
            frame_pump: ui_helio_viewport::PublishedFramePump::new(),
            scene,
            eye: opening.eye,
            yaw: opening.yaw,
            pitch: opening.pitch,
            move_speed: crate::viewport_input::configured_speed(),
            capture: crate::viewport_input::Capture::None,
            last_pointer: None,
            keys: crate::viewport_input::Keys::default(),
            fly_task: None,
            pointer: None,
            gizmo_at: None,
            drag: Drag::None,
            bounds: Rc::new(Cell::new(Bounds::default())),
            status,
            coalesce: Coalesce::default(),
            rebuild_task: None,
            debug_view: 0,
            forced: crate::debug::Forced::Auto,
            focus_handle: cx.focus_handle(),
            tab_active: true,
            dock_active: true,
            passive: false,
            followers: Vec::new(),
        };
        this.apply_camera();
        this
    }

    /// A preview that only draws, for the Wipe's second half (see `editor::WipeState`).
    pub fn new_passive(scene: PreviewScene, origin: &'static str, cx: &mut Context<Self>) -> Self {
        let mut this = Self::new(scene, origin, cx);
        this.passive = true;
        this
    }

    /// What a follower of this preview needs: its camera channel and its runtime.
    pub fn follower_parts(&self) -> Option<(HelioEditorMailbox, RuntimeHandle)> {
        self.mailbox.clone().map(|m| (m, self.runtime.clone()))
    }

    /// Drives `follower` with this preview's camera and visibility from now on.
    pub fn add_follower(&mut self, follower: (HelioEditorMailbox, RuntimeHandle)) {
        follower.1.set_visible(shown(self.tab_active, self.dock_active));
        self.followers.push(follower);
        self.apply_camera();
    }

    pub fn clear_followers(&mut self) {
        self.followers.clear();
    }

    /// The scene this preview was made from (a follower is made from the same one).
    pub fn scene(&self) -> PreviewScene {
        self.scene.clone()
    }

    /// Draws `placements` (the edited plant): rewrites the preview's layer and level and builds a
    /// fresh private scene, since the layer is read once when its component binds.
    /// The plant's placements changed. A rebuild makes a renderer and compiles its pipelines, so it waits
    /// [`REBUILD_DELAY`] for the last of a run of edits (nudges, a drag's end): they coalesce into one.
    /// [`Self::flush_pending`] does it now.
    pub fn set_placements(&mut self, placements: Vec<Affine>, cx: &mut Context<Self>) {
        // The same placements need no new scene.
        if self.coalesce.latest_of(&self.scene.placements) == &placements {
            return;
        }
        self.coalesce.push(placements);
        self.rebuild_task = Some(cx.spawn(async move |this, cx| {
            cx.background_executor().timer(REBUILD_DELAY).await;
            _ = this.update(cx, |this, cx| {
                this.rebuild_task = None;
                this.flush_pending(cx);
            });
        }));
    }

    /// Rebuilds the scene now if edits are waiting (Save, Recook and closing do this).
    pub fn flush_pending(&mut self, cx: &mut Context<Self>) {
        self.rebuild_task = None;
        if let Some(placements) = self.coalesce.take() {
            self.rebuild(placements, cx);
        }
    }

    /// Applies new placements. First choice: write the layer file under its other name and point the existing
    /// component at it (`set_component_property`): the renderer, its pipelines and its runtime stay, the old
    /// plants draw until the new file binds. If that cannot be done, the whole scene is rebuilt.
    fn rebuild(&mut self, placements: Vec<Affine>, cx: &mut Context<Self>) {
        self.scene.placements = placements;
        self.scene.revision = self.scene.revision.wrapping_add(1);
        match self.repoint_layer() {
            Ok(()) => {
                cx.notify();
                return;
            }
            Err(why) => tracing::warn!("Clade preview: could not re-point the layer ({why}); rebuilding the scene"),
        }
        self.rebuild_scene(cx);
    }

    fn repoint_layer(&mut self) -> Result<(), String> {
        let relative = write_layer(&self.scene)?;
        let mut store = self.scene_db.write();
        let entity = engine_backend::scene::first_entity_named(&store.world, OBJECT_NAME).ok_or_else(|| format!("no object named {OBJECT_NAME}"))?;
        pulsar_world_registry::set_component_property(&mut store.world, entity, "StoredFoliageComponent", 0, "file", serde_json::json!(relative)).map_err(|e| format!("{e:?}"))
    }

    /// Whether near plants draw through the Clade path (virtual geometry on in the layer) or the classic drawer.
    /// The renderer's debug view now (0: the lit image).
    pub fn debug_view(&self) -> u32 {
        self.debug_view
    }

    /// What the preview has to say (a file that could not be written, a missing mesh), if anything.
    pub fn note(&self) -> Option<&str> {
        self.status.as_deref()
    }

    pub fn clade_path(&self) -> bool {
        self.scene.virtual_geometry
    }

    /// Switches the layer between the Clade path and the classic mesh and impostors, on the live scene (the layer's
    /// flag word follows the property; a scene rebuild only if the component cannot be reached).
    pub fn set_clade_path(&mut self, on: bool, cx: &mut Context<Self>) {
        if self.scene.virtual_geometry == on {
            return;
        }
        self.scene.virtual_geometry = on;
        let written = {
            let mut store = self.scene_db.write();
            engine_backend::scene::first_entity_named(&store.world, OBJECT_NAME)
                .ok_or_else(|| format!("no object named {OBJECT_NAME}"))
                .and_then(|entity| pulsar_world_registry::set_component_property(&mut store.world, entity, "StoredFoliageComponent", 0, "virtual_geometry", serde_json::json!(on)).map_err(|e| format!("{e:?}")))
        };
        if let Err(why) = written {
            tracing::warn!("Clade preview: could not switch the layer's virtual geometry ({why}); rebuilding the scene");
            self.rebuild_scene(cx);
        }
        cx.notify();
    }

    fn rebuild_scene(&mut self, cx: &mut Context<Self>) {
        match write_scene(&self.scene) {
            Ok(level) => {
                let (engine, scene_db, note) = build_engine(&level);
                self.scene_db = scene_db;
                // The old runtime ends when its handle drops; the new one draws into the same surface.
                self.runtime = start_runtime(&engine, self.origin);
                self.mailbox = engine.lock().ok().and_then(|e| e.editor_mailbox());
                self.engine = engine;
                self.window_presence = None;
                self.bind_output();
                self.apply_debug();
                self.status = note;
                self.apply_camera();
            }
            Err(e) => self.status = Some(format!("The preview files could not be written: {e}")),
        }
        cx.notify();
    }

    /// Sets the forced level (D6). Only the local setting changes until the renderer has the word.
    pub fn set_forced(&mut self, forced: crate::debug::Forced, cx: &mut Context<Self>) {
        cx.emit(PreviewEvent::Forced(forced));
    }

    /// Shows which forced choice is in force (the editor applies it and tells the preview).
    pub fn show_forced(&mut self, forced: crate::debug::Forced, cx: &mut Context<Self>) {
        self.forced = forced;
        cx.notify();
    }

    /// Frames the selected placement (or the whole plant with none): the camera backs off from it and the
    /// distance fits its size.
    pub fn frame(&mut self, at: Option<[f32; 3]>, cx: &mut Context<Self>) {
        let (radius, height) = (self.scene.radius.max(0.5), self.scene.height.max(0.5));
        let (focus, distance) = match at {
            Some(p) => ([f64::from(p[0]), f64::from(p[1]) + f64::from(height) * 0.5, f64::from(p[2])], (height * 2.5).clamp(1.5, 400.0)),
            None => fit(radius, height),
        };
        // As F does in the level editor: back off along the current view.
        self.eye = self.rig().framed(focus, distance).eye;
        self.apply_camera();
        // Only the gizmo overlay is drawn by this view's own render; the frame comes from the renderer.
        if self.gizmo_at.is_some() {
            cx.notify();
        }
    }

    /// Stands the gizmo at the selected placement (none: no gizmo).
    /// The editor's whole tab came to the front (draw again: `set_visible` wakes the scheduler for a frame) or went
    /// behind another (stop drawing).
    pub fn set_tab_active(&mut self, active: bool) {
        self.tab_active = active;
        if !active {
            self.release_pointer();
        }
        self.runtime.set_visible(shown(self.tab_active, self.dock_active));
        for (_, rt) in &self.followers {
            rt.set_visible(shown(self.tab_active, self.dock_active));
        }
    }

    pub fn set_selection(&mut self, at: Option<[f32; 3]>, cx: &mut Context<Self>) {
        self.gizmo_at = at;
        cx.notify();
    }

    fn rig(&self) -> crate::viewport_input::Rig {
        crate::viewport_input::Rig { eye: self.eye, yaw: self.yaw, pitch: self.pitch }
    }

    fn set_rig(&mut self, rig: crate::viewport_input::Rig) {
        (self.eye, self.yaw, self.pitch) = (rig.eye, rig.yaw, rig.pitch);
    }

    fn eye(&self) -> [f64; 3] {
        self.eye
    }

    /// Starts a camera capture (a button press) and the fly tick that moves the camera while keys are held.
    fn begin_capture(&mut self, capture: crate::viewport_input::Capture, button: ui_helio_viewport::capture::Button, at: Point<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        use crate::viewport_input::Capture;
        if capture == Capture::None || self.capture != Capture::None {
            return;
        }
        self.capture = capture;
        self.last_pointer = Some(at);
        self.pointer = ui_helio_viewport::capture::PointerCapture::begin(window, at, button);
        window.focus(&self.focus_handle, cx);
        if self.fly_task.is_none() {
            self.fly_task = Some(cx.spawn(async move |this, cx| {
                let mut last = std::time::Instant::now();
                loop {
                    cx.background_executor().timer(std::time::Duration::from_millis(4)).await;
                    let now = std::time::Instant::now();
                    let dt = (now - last).as_secs_f32().min(0.1);
                    last = now;
                    if this.update(cx, |this, cx| this.tick(dt, cx)).is_err() {
                        break;
                    }
                }
            }));
        }
        cx.notify();
    }

    fn end_capture(&mut self, cx: &mut Context<Self>) {
        self.release_pointer();
        cx.notify();
    }

    /// Ends any camera capture: the cursor is shown and put back, the fly keys forgotten. Safe to call at any time
    /// (the tab went behind another, the dock hid the view, Escape, focus loss).
    fn release_pointer(&mut self) {
        self.pointer = None;
        self.capture = crate::viewport_input::Capture::None;
        self.last_pointer = None;
        self.fly_task = None;
        self.keys = crate::viewport_input::Keys::default();
    }

    /// One tick of a held camera: the pointer's raw motion (look, or pan), then the fly keys.
    fn tick(&mut self, dt: f32, cx: &mut Context<Self>) {
        use ui_helio_viewport::capture::Polled;
        if self.capture == crate::viewport_input::Capture::None {
            return;
        }
        if let Some(pointer) = self.pointer.as_mut() {
            match pointer.poll() {
                Polled::Delta(dx, dy) if dx != 0.0 || dy != 0.0 => self.drive_by(dx, dy, cx),
                Polled::Delta(..) => {}
                // Focus or the button was lost without a mouse-up: end it.
                Polled::Lost => {
                    self.end_capture(cx);
                    return;
                }
            }
        }
        self.fly(dt, cx);
    }

    /// One fly tick: the held keys move the camera, only while the right button looks (the level editor).
    fn fly(&mut self, dt: f32, cx: &mut Context<Self>) {
        if self.capture != crate::viewport_input::Capture::Rotate || !self.keys.any_fly_key() && !self.keys.ctrl {
            return;
        }
        let mut rig = self.rig();
        rig.fly(&self.keys, self.move_speed, dt);
        self.set_rig(rig);
        self.apply_camera();
        // Only the gizmo overlay is drawn by this view's own render; the frame comes from the renderer.
        if self.gizmo_at.is_some() {
            cx.notify();
        }
    }

    /// A pointer movement while a camera capture is active.
    fn drive_camera(&mut self, at: Point<Pixels>, cx: &mut Context<Self>) {
        // With the OS capture the cursor stays put and the raw motion comes through the tick.
        if self.pointer.is_some() {
            return;
        }
        let Some(last) = self.last_pointer.replace(at) else { return };
        self.drive_by(f32::from(at.x - last.x), f32::from(at.y - last.y), cx);
    }

    /// Looks or pans by a pointer movement in pixels.
    fn drive_by(&mut self, dx: f32, dy: f32, cx: &mut Context<Self>) {
        use crate::viewport_input::Capture;
        let mut rig = self.rig();
        match self.capture {
            Capture::Rotate => rig.look(dx, dy),
            Capture::Pan => rig.pan(dx, dy, self.move_speed),
            Capture::None => return,
        }
        self.set_rig(rig);
        self.apply_camera();
        // Only the gizmo overlay is drawn by this view's own render; the frame comes from the renderer.
        if self.gizmo_at.is_some() {
            cx.notify();
        }
    }

    /// The renderer's latest Clade frame report, and a lease keeping it counted for the next two seconds (the report
    /// panel calls this every time it draws). Never blocks: it takes the engine's lock only if the render thread is
    /// not holding it, and None until a sample arrives (the renderer not built, no Clade drawn, a frame or two).
    pub fn clade_report(&self) -> Option<helio_vg_format::report::CladeFrameReport> {
        let engine = self.engine.try_lock().ok()?;
        let runtime = engine.with_host_part::<meshes_component::host_part::MeshesHostPart, _>(|part| part.virtual_geometry_runtime().clone())?;
        drop(engine);
        runtime.request_report_for(std::time::Duration::from_secs(2));
        runtime.clade_report().map(|(_, report)| report)
    }

    fn apply_camera(&self) {
        let state = || EditorCameraState { position: self.eye(), yaw: self.yaw, pitch: self.pitch };
        if let Some(mailbox) = &self.mailbox {
            mailbox.queue_camera(state());
        }
        for (mailbox, _) in &self.followers {
            mailbox.queue_camera(state());
        }
    }

    /// The camera as the picking and the gizmo's drawing see it.
    fn camera(&self) -> place::Camera {
        place::Camera { eye: self.eye().map(|v| v as f32), yaw: self.yaw, pitch: self.pitch, fov_degrees: FOV_DEGREES }
    }

    fn aspect(&self) -> f32 {
        let b = self.bounds.get();
        f32::from(b.size.width).max(1.0) / f32::from(b.size.height).max(1.0)
    }

    /// The world ray through a pointer position inside the viewport.
    fn ray_at(&self, pos: Point<Pixels>) -> Ray {
        let b = self.bounds.get();
        let (w, h) = (f32::from(b.size.width).max(1.0), f32::from(b.size.height).max(1.0));
        let nx = (f32::from(pos.x - b.origin.x) / w) * 2.0 - 1.0;
        let ny = 1.0 - (f32::from(pos.y - b.origin.y) / h) * 2.0;
        self.camera().ray(nx, ny, w / h)
    }

    /// Draws the renderer's debug view `id` (`VgDebugView`: 115 pieces, 116 level, 117 rank, 118
    /// enlargement, 109 error against tau); 0 is the lit image. The renderer applies it each frame.
    pub fn set_debug(&mut self, id: u32, cx: &mut Context<Self>) {
        self.debug_view = id;
        self.apply_debug();
        cx.notify();
    }

    fn apply_debug(&self) {
        if let Some(mailbox) = &self.mailbox {
            mailbox.set_viewport_debug_mode(self.debug_view);
        }
    }

    fn bind_output(&self) {
        if let Some(surface) = self.surface.clone() {
            self.runtime.set_output(Arc::new(ui_helio_viewport::SurfaceTarget::new(surface, self.frames.clone(), self.display_refresh_millihertz.clone())));
        }
    }

    fn create_surface(&mut self, window: &mut Window, refresh_hz: Option<f64>) {
        match window.create_wgpu_surface_with_color_conversion(960, 540, wgpu::TextureFormat::Rgba8UnormSrgb, gpui::SurfaceColorConversion::LinearToSrgb) {
            Some(surface) if surface.is_device_lost() => {}
            Some(surface) => {
                if let Some(hz) = refresh_hz {
                    self.display_refresh_millihertz.store((hz * 1000.0) as u32, std::sync::atomic::Ordering::Relaxed);
                }
                self.surface = Some(surface);
                self.bind_output();
            }
            None => tracing::warn!("Clade preview: no surface"),
        }
    }
}

/// How long after the last edit the preview rebuilds its scene.
pub const REBUILD_DELAY: std::time::Duration = std::time::Duration::from_millis(150);

/// Placements waiting to be drawn: a run of edits leaves one value, the last.
#[derive(Default)]
pub(crate) struct Coalesce {
    pending: Option<Vec<Affine>>,
    /// How many values were pushed.
    pushed: u32,
}

impl Coalesce {
    pub(crate) fn push(&mut self, placements: Vec<Affine>) {
        self.pending = Some(placements);
        self.pushed += 1;
    }

    /// What the scene will show once nothing is waiting: the pending placements, else `drawn`.
    pub(crate) fn latest_of<'a>(&'a self, drawn: &'a Vec<Affine>) -> &'a Vec<Affine> {
        self.pending.as_ref().unwrap_or(drawn)
    }

    /// The waiting placements, if any (and they are no longer waiting).
    pub(crate) fn take(&mut self) -> Option<Vec<Affine>> {
        self.pending.take()
    }
}

#[cfg(test)]
mod tests {
    use super::Coalesce;
    use helio_clade_format::source::Affine;

    fn at(x: f32) -> Affine {
        [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
    }

    #[::core::prelude::v1::test]
    fn a_run_of_edits_leaves_one_rebuild_with_the_last_placements() {
        let mut c = Coalesce::default();
        let drawn = vec![at(0.0)];
        for x in 1..=5 {
            c.push(vec![at(x as f32)]);
        }
        assert_eq!(c.pushed, 5);
        assert_eq!(c.latest_of(&drawn), &vec![at(5.0)]);
        assert_eq!(c.take(), Some(vec![at(5.0)]), "one rebuild, with the last edit");
        assert_eq!(c.take(), None, "nothing is left to rebuild");
        assert_eq!(c.latest_of(&drawn), &drawn);
    }

    #[::core::prelude::v1::test]
    fn the_preview_level_has_a_sun_a_sky_a_ground_and_the_layer() {
        let level: serde_json::Value = serde_json::from_str(&super::level_json(".pulsar/cache/clade_preview/a.foliage", false)).expect("valid JSON");
        let classes: Vec<String> = level["objects"].as_array().unwrap().iter().flat_map(|o| o["component_instances"].as_array().cloned().unwrap_or_default()).map(|c| c["class_name"].as_str().unwrap_or("").to_string()).collect();
        for want in ["StaticMeshComponent", "LightComponent", "AtmosphereComponent", "StoredFoliageComponent"] {
            assert!(classes.iter().any(|c| c == want), "{want} is missing from {classes:?}");
        }
        let layer = level["objects"].as_array().unwrap().iter().find(|o| o["name"] == "Clade preview").expect("the layer's object");
        assert_eq!(layer["component_instances"][0]["data"]["file"], ".pulsar/cache/clade_preview/a.foliage");
        assert_eq!(layer["component_instances"][0]["data"]["virtual_geometry"], false);
    }

    #[::core::prelude::v1::test]
    fn the_opening_camera_sees_the_whole_plant() {
        // The beech: 23.7 m tall, crown radius 6 m: its whole box is on screen at the opening angle.
        let (focus, distance) = super::fit(6.0, 23.7);
        let (yaw, pitch) = (0.0f32, -0.2f32);
        let f = [yaw.sin() * pitch.cos(), pitch.sin(), -yaw.cos() * pitch.cos()];
        let eye = [focus[0] as f32 - f[0] * distance, focus[1] as f32 - f[1] * distance, focus[2] as f32 - f[2] * distance];
        let cam = crate::place::Camera { eye, yaw, pitch, fov_degrees: super::FOV_DEGREES };
        for x in [-6.0, 6.0] {
            for z in [-6.0, 6.0] {
                for h in [0.0, 23.7] {
                    let p = [x, h, z];
                    let (nx, ny) = cam.project(p, 1.0).expect("in front of the camera");
                    assert!(nx.abs() <= 1.0 && ny.abs() <= 1.0, "corner {p:?} is off screen: {nx}, {ny}");
                }
            }
        }
        // And the camera is outside the crown.
        assert!(distance > 6.0 + 12.0, "{distance}");
    }

    #[::core::prelude::v1::test]
    fn a_stored_type_names_the_mesh_beside_the_source() {
        assert_eq!(super::mesh_beside("assets/fab/trees/beech_B/beech_B.plantsrc"), "assets/fab/trees/beech_B/beech_B.mesh");
        assert_eq!(super::mesh_beside("a\\b\\x.clade"), "a/b/x.mesh");
    }

    #[::core::prelude::v1::test]
    fn the_preview_draws_only_while_its_tab_and_its_dock_slot_are_shown() {
        assert!(super::shown(true, true));
        assert!(!super::shown(false, true));
        assert!(!super::shown(true, false));
        assert!(!super::shown(false, false));
    }

    #[::core::prelude::v1::test]
    fn flush_after_nothing_pending_does_nothing() {
        assert_eq!(Coalesce::default().take(), None);
    }
}

fn start_runtime(engine: &Arc<Mutex<GpuRenderer>>, origin: &'static str) -> RuntimeHandle {
    render_runtimes::global().create(
        RuntimeDescription { label: "Clade preview".into(), origin, scene_label: "clade preview scene".into(), priority: 0, mode: UpdateMode::WhenVisible },
        Arc::clone(engine),
    )
}

/// Where the camera looks and how far back it stands so every placement (and the plant's own size around it) is
/// in view at the opening angle: the centre of the placements' bounding box at half the plant's height, and the
/// distance at which a sphere around that box fits the vertical field of view with a margin (tall or wide
/// panels need no more: the vertical angle is the narrowest at the usual aspect, 1:1 is the floor).
pub(crate) fn fit(radius: f32, height: f32) -> ([f64; 3], f32) {
    let (radius, height) = (radius.max(0.5), height.max(0.5));
    // The plant's own bounds (its crown radius and height), standing at the origin: the sphere around that box.
    let sphere = 0.5 * ((2.0 * radius).powi(2) * 2.0 + height * height).sqrt();
    let distance = (sphere * 1.15 / (FOV_DEGREES.to_radians() * 0.5).sin()).clamp(1.5, 400.0);
    ([0.0, f64::from(height) * 0.5, 0.0], distance)
}

#[allow(dead_code)]
fn centre_of(placements: &[Affine]) -> [f64; 3] {
    if placements.is_empty() {
        return [0.0, 2.0, 0.0];
    }
    let n = placements.len() as f64;
    let sum = placements.iter().fold([0.0f64; 3], |a, t| [a[0] + f64::from(t[0][3]), a[1] + f64::from(t[1][3]), a[2] + f64::from(t[2][3])]);
    [sum[0] / n, sum[1] / n + 2.0, sum[2] / n]
}

impl Focusable for PlantPreview {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl EventEmitter<PanelEvent> for PlantPreview {}

impl Panel for PlantPreview {
    fn panel_name(&self) -> &'static str {
        "clade-preview"
    }

    fn title(&self, _window: &Window, _cx: &App) -> AnyElement {
        "Preview".into_any_element()
    }

    fn set_active(&mut self, active: bool, _window: &mut Window, _cx: &mut App) {
        self.dock_active = active;
        if !active {
            self.release_pointer();
        }
        self.runtime.set_visible(shown(self.tab_active, self.dock_active));
        for (_, rt) in &self.followers {
            rt.set_visible(shown(self.tab_active, self.dock_active));
        }
    }
}

impl Render for PlantPreview {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if self.window_presence.is_none() {
            self.window_presence = Some(ui_helio_viewport::follow_window(self.runtime.clone(), window, cx));
        }
        if self.surface.is_none() {
            let hz = window.display(cx).or_else(|| cx.primary_display()).and_then(|d| d.refresh_rate_millihertz()).filter(|m| *m > 0).map(|m| m as f64 / 1000.0);
            self.create_surface(window, hz);
        }
        if self.surface.is_some() {
            self.frame_pump.start(self.frames.clone(), window, cx);
        }
        let view = match self.surface.clone() {
            Some(surface) => wgpu_surface(surface).absolute().inset_0().into_any_element(),
            None => div().into_any_element(),
        };
        if self.passive {
            return div().id("clade-preview-classic").relative().size_full().overflow_hidden().bg(cx.theme().background).child(view).into_any_element();
        }
        let entity = cx.entity();
        div()
            .id("clade-preview")
            .relative()
            .size_full()
            .min_h(px(180.0))
            .overflow_hidden()
            .bg(cx.theme().background)
            .track_focus(&self.focus_handle)
            .on_mouse_down(MouseButton::Left, {
                let entity = entity.clone();
                move |event, _window, cx| {
                    entity.update(cx, |this, cx| {
                        let ray = this.ray_at(event.position);
                        this.drag = match this.gizmo_at.and_then(|at| place::pick_axis(&ray, at, GIZMO_LENGTH, 0.12).map(|axis| (axis, at))) {
                            Some((axis, _)) => Drag::Axis { axis, from: ray, sent: 0.0 },
                            None => Drag::None,
                        };
                        cx.notify();
                    });
                }
            })
            .on_mouse_up(MouseButton::Left, {
                let entity = entity.clone();
                move |_, _, cx| {
                    entity.update(cx, |this, cx| {
                        if matches!(this.drag, Drag::Axis { .. }) {
                            cx.emit(PreviewEvent::DragEnd);
                        }
                        this.drag = Drag::None;
                    });
                }
            })
            .on_mouse_down(MouseButton::Right, {
                let entity = entity.clone();
                move |event, window, cx| {
                    let capture = crate::viewport_input::capture_for(crate::viewport_input::Button::Right, event.modifiers.shift);
                    entity.update(cx, |this, cx| this.begin_capture(capture, ui_helio_viewport::capture::Button::Right, event.position, window, cx));
                }
            })
            .on_mouse_down(MouseButton::Middle, {
                let entity = entity.clone();
                move |event, window, cx| {
                    let capture = crate::viewport_input::capture_for(crate::viewport_input::Button::Middle, false);
                    entity.update(cx, |this, cx| this.begin_capture(capture, ui_helio_viewport::capture::Button::Middle, event.position, window, cx));
                }
            })
            .on_mouse_up(MouseButton::Right, {
                let entity = entity.clone();
                move |_, _, cx| entity.update(cx, |this, cx| this.end_capture(cx))
            })
            .on_mouse_up_out(MouseButton::Right, {
                let entity = entity.clone();
                move |_, _, cx| entity.update(cx, |this, cx| this.end_capture(cx))
            })
            .on_mouse_up(MouseButton::Middle, {
                let entity = entity.clone();
                move |_, _, cx| entity.update(cx, |this, cx| this.end_capture(cx))
            })
            .on_mouse_up_out(MouseButton::Middle, {
                let entity = entity.clone();
                move |_, _, cx| entity.update(cx, |this, cx| this.end_capture(cx))
            })
            .on_key_down({
                let entity = entity.clone();
                move |event, _, cx| {
                    entity.update(cx, |this, cx| {
                        if event.keystroke.key == "escape" && ui_helio_viewport::capture::ends(this.capture != crate::viewport_input::Capture::None, ui_helio_viewport::capture::Interrupt::Escape) {
                            this.end_capture(cx);
                            return;
                        }
                        this.keys.shift = event.keystroke.modifiers.shift;
                        this.keys.ctrl = event.keystroke.modifiers.control;
                        this.keys.set(event.keystroke.key.as_str(), true);
                    });
                }
            })
            .on_key_up({
                let entity = entity.clone();
                move |event, _, cx| {
                    entity.update(cx, |this, _| {
                        this.keys.shift = event.keystroke.modifiers.shift;
                        this.keys.ctrl = event.keystroke.modifiers.control;
                        this.keys.set(event.keystroke.key.as_str(), false);
                    });
                }
            })
            .on_modifiers_changed({
                let entity = entity.clone();
                move |event, _, cx| {
                    entity.update(cx, |this, _| {
                        this.keys.shift = event.modifiers.shift;
                        this.keys.ctrl = event.modifiers.control;
                    });
                }
            })
            .on_mouse_move({
                let entity = entity.clone();
                move |event, _window, cx| {
                    entity.update(cx, |this, cx| {
                        if this.capture != crate::viewport_input::Capture::None {
                            let held = matches!(event.pressed_button, Some(MouseButton::Right | MouseButton::Middle));
                            if held {
                                this.drive_camera(event.position, cx);
                            } else {
                                // The release was missed (focus loss): end the capture.
                                this.end_capture(cx);
                            }
                            return;
                        }
                        if event.pressed_button != Some(MouseButton::Left) {
                            this.drag = Drag::None;
                            return;
                        }
                        match this.drag {
                            Drag::Axis { axis, from, sent } => {
                                if let Some(at) = this.gizmo_at {
                                    let to = this.ray_at(event.position);
                                    if let Some(total) = place::drag_along(axis, at, &from, &to) {
                                        cx.emit(PreviewEvent::Drag { axis, delta: total - sent });
                                        this.drag = Drag::Axis { axis, from, sent: total };
                                    }
                                }
                            }
                            Drag::None => {}
                        }
                    });
                }
            })
            .on_scroll_wheel({
                let entity = entity.clone();
                move |event, _, cx| {
                    // As in the level editor: with the right button held the wheel sets the fly speed; otherwise
                    // it does nothing in a perspective view.
                    entity.update(cx, |this, cx| {
                        if this.capture == crate::viewport_input::Capture::Rotate {
                            let dy = f32::from(event.delta.pixel_delta(px(1.0)).y);
                            this.move_speed = crate::viewport_input::scrolled_speed(this.move_speed, dy);
                            cx.notify();
                        }
                    });
                }
            })
            .child(view)
            .child({
                let cell = self.bounds.clone();
                // The gizmo: dots along each axis handle (red x, green y, blue z), the tip larger,
                // through the camera the picking uses.
                let dots = self.gizmo_at.map(|at| place::gizmo_points(&self.camera(), self.aspect(), at, GIZMO_LENGTH, 14));
                canvas(
                    move |bounds, _, _| cell.set(bounds),
                    move |bounds, _, window, _| {
                        let Some(dots) = &dots else { return };
                        for (axis, colour) in dots.iter().zip([0xE5484D_u32, 0x46A758, 0x3E63DD]) {
                            for (i, (nx, ny)) in axis.iter().enumerate() {
                                let tip = i + 1 == axis.len();
                                let r = if tip { 5.0 } else { 2.0 };
                                let x = bounds.origin.x + bounds.size.width * ((nx + 1.0) * 0.5) - px(r);
                                let y = bounds.origin.y + bounds.size.height * ((1.0 - ny) * 0.5) - px(r);
                                window.paint_quad(fill(Bounds { origin: point(x, y), size: size(px(r * 2.0), px(r * 2.0)) }, rgb(colour)));
                            }
                        }
                    },
                )
                .absolute()
                .inset_0()
            })
            .into_any_element()
    }
}
