//! The editor's dock: every part of the editor is a panel in an engine dock workspace
//! (`.agents/CLADE_EDITOR_PLAN.md`, section 3; the sprite editor's arrangement).
//!
//! The document stays in the one [`CladeEditor`] entity; a [`CladePanel`] holds that entity and a
//! [`Kind`], and draws its part of it. The arrangement is saved (debounced) as the dock's own
//! state in the user's app data (`configs/clade_editor_layout_v2.json`, rewritten in place, one for
//! every Clade tab: D14) and read back when an editor opens. View > Reset layout and the Show
//! items bring a closed panel back.

use crate::editor::CladeEditor;
use gpui::*;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use ui::dock::{register_panel, DockArea, DockAreaState, DockEvent, DockItem, DockPlacement, Panel, PanelEvent, PanelInfo, PanelState, PanelView};
use ui::workspace::Workspace;
use ui::IconName;
use ui_common::in_task::InTask as _;

/// The dock channel the Clade editor's panels share (others use 0 to 9 and 21 to 23).
const DOCK_CHANNEL: u32 = 24;
/// How long the layout must stay unchanged before it is written.
const SAVE_DELAY: Duration = Duration::from_millis(600);
/// A saved layout larger than this is ignored (it is a few KB).
const MAX_LAYOUT_BYTES: usize = 256 * 1024;

actions!(clade_editor, [ResetLayout, ShowPlant, ShowMaterials, ShowProperties, ShowStats, ShowCook, ShowLevels, ShowGate, ShowEdit, ShowSettings, ShowSpecies, ShowPreview, ShowReport]);

/// The parts of the editor (C0: no viewport, no metrics yet).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Plant,
    Materials,
    Properties,
    Stats,
    Cook,
    Levels,
    Gate,
    Edit,
    Settings,
    Species,
    Preview,
    Report,
    UsedBy,
    Log,
    Impostors,
}

impl Kind {
    pub const ALL: [Kind; 15] = [Kind::Plant, Kind::Materials, Kind::Properties, Kind::Stats, Kind::Cook, Kind::Levels, Kind::Gate, Kind::Edit, Kind::Settings, Kind::Species, Kind::Preview, Kind::Report, Kind::UsedBy, Kind::Log, Kind::Impostors];

    fn name(self) -> &'static str {
        match self {
            Kind::Plant => "clade-plant",
            Kind::Materials => "clade-materials",
            Kind::Properties => "clade-properties",
            Kind::Stats => "clade-stats",
            Kind::Cook => "clade-cook",
            Kind::Levels => "clade-levels",
            Kind::Gate => "clade-gate",
            Kind::Edit => "clade-edit",
            Kind::Settings => "clade-settings",
            Kind::Species => "clade-species",
            Kind::Preview => "clade-preview",
            Kind::Report => "clade-report",
            Kind::UsedBy => "clade-used-by",
            Kind::Log => "clade-log",
            Kind::Impostors => "clade-impostors",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Kind::Plant => "Plant",
            Kind::Materials => "Materials",
            Kind::Properties => "Properties",
            Kind::Stats => "Stats",
            Kind::Cook => "Cook",
            Kind::Levels => "Levels",
            Kind::Gate => "A/B gate",
            Kind::Edit => "Edit",
            Kind::Settings => "Clade Settings",
            Kind::Species => "Species",
            Kind::Preview => "Preview",
            Kind::Report => "Clade",
            Kind::UsedBy => "Used by",
            Kind::Log => "Log",
            Kind::Impostors => "Impostors",
        }
    }

    /// Where a panel opens when it is shown again.
    fn home(self) -> DockPlacement {
        match self {
            Kind::Plant | Kind::Materials | Kind::Species | Kind::Report | Kind::UsedBy => DockPlacement::Left,
            Kind::Preview => DockPlacement::Center,
            Kind::Stats | Kind::Levels | Kind::Gate | Kind::Log | Kind::Cook => DockPlacement::Bottom,
            Kind::Properties | Kind::Edit | Kind::Settings | Kind::Impostors => DockPlacement::Right,
        }
    }
}

/// The editor a dock restore is building panels for. Set around `DockArea::load`, which builds
/// each panel through the global registry.
struct Restoring(WeakEntity<CladeEditor>);

impl Global for Restoring {}

/// One dock panel over the shared editor.
pub struct CladePanel {
    editor: WeakEntity<CladeEditor>,
    kind: Kind,
    focus: FocusHandle,
    _observe: Option<Subscription>,
}

impl CladePanel {
    pub fn new(editor: WeakEntity<CladeEditor>, kind: Kind, cx: &mut Context<Self>) -> Self {
        // The editor notifies when the document loads or the selection changes.
        let observe = editor.upgrade().map(|e| cx.observe(&e, |_, _, cx| cx.notify()));
        Self { editor, kind, focus: cx.focus_handle(), _observe: observe }
    }
}

impl EventEmitter<PanelEvent> for CladePanel {}

impl Focusable for CladePanel {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl Panel for CladePanel {
    fn set_active(&mut self, active: bool, _window: &mut Window, cx: &mut App) {
        let kind = self.kind;
        if let Some(editor) = self.editor.upgrade() {
            editor.update(cx, |ed, ecx| ed.set_panel_active(kind, active, ecx));
        }
    }

    fn panel_name(&self) -> &'static str {
        self.kind.name()
    }

    fn title(&self, _window: &Window, cx: &App) -> AnyElement {
        let count = self.editor.upgrade().and_then(|e| e.read(cx).count_for(self.kind));
        let title = match count {
            Some(n) => format!("{} ({n})", self.kind.title()),
            None => self.kind.title().to_string(),
        };
        div().text_sm().child(title).into_any_element()
    }

    fn tab_icon(&self, _cx: &App) -> Option<IconName> {
        None
    }

    fn dump(&self, _cx: &App) -> PanelState {
        PanelState { panel_name: self.panel_name().to_string(), ..Default::default() }
    }

    fn inner_padding(&self, _cx: &App) -> bool {
        false
    }
}

impl Render for CladePanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let kind = self.kind;
        match self.editor.upgrade() {
            Some(editor) => editor.update(cx, |ed, ecx| ed.panel_body(kind, window, ecx)),
            None => div().into_any_element(),
        }
    }
}

/// Teaches the dock's registry to build this editor's panels when it restores a layout.
fn register_panels(cx: &mut App) {
    static DONE: AtomicBool = AtomicBool::new(false);
    if DONE.swap(true, Ordering::SeqCst) {
        return;
    }
    for kind in Kind::ALL {
        register_panel(cx, kind.name(), move |_, _, _, _, cx| {
            let editor = cx.try_global::<Restoring>().map(|r| r.0.clone()).unwrap_or_else(WeakEntity::new_invalid);
            Box::new(cx.new(|cx| CladePanel::new(editor, kind, cx)))
        });
    }
}

impl CladeEditor {
    fn dock_area(&self, cx: &App) -> Option<Entity<DockArea>> {
        self.workspace.as_ref().map(|w| w.read(cx).dock_area().clone())
    }

    /// Puts the default arrangement in the dock.
    pub(crate) fn reset_layout(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(area) = self.dock_area(cx) else { return };
        let editor = cx.entity().downgrade();
        default_layout(&editor, &area, window, cx);
        cx.notify();
    }

    /// Opens `kind` where it belongs unless it is already somewhere in the dock.
    pub(crate) fn show_panel(&mut self, kind: Kind, window: &mut Window, cx: &mut Context<Self>) {
        let Some(area) = self.dock_area(cx) else { return };
        let state = area.read(cx).dump(cx);
        if names(&state).iter().any(|n| n == kind.name()) {
            return;
        }
        let editor = cx.entity().downgrade();
        let panel: Arc<dyn PanelView> = Arc::new(cx.new(|cx| CladePanel::new(editor, kind, cx)));
        area.update(cx, |area, cx| area.add_panel(panel, kind.home(), None, window, cx));
    }

    /// Writes the layout once it has stopped changing (the write in an editor task).
    fn schedule_layout_save(&mut self, cx: &mut Context<Self>) {
        self.layout_task = Some(cx.spawn(async move |this, cx| {
            cx.background_executor().timer(SAVE_DELAY).await;
            _ = this.update(cx, |this, cx| {
                this.layout_task = None;
                if let Some(area) = this.dock_area(cx) {
                    let state = area.read(cx).dump(cx);
                    let description = editor_task_queue::TaskDescription::new("Save the Clade editor layout", "meshes.clade_editor", editor_task_queue::TaskDuration::Short);
                    cx.in_task(description, move |_| write_layout(&state), |_, _, _| {}).detach();
                }
            });
        }));
    }
}

/// The panel names of the leaves under `state`.
fn leaves(state: &PanelState, out: &mut Vec<String>) {
    match state.info {
        PanelInfo::Panel(_) => out.push(state.panel_name.clone()),
        _ => state.children.iter().for_each(|c| leaves(c, out)),
    }
}

/// Every panel name in a dock state.
fn names(state: &DockAreaState) -> Vec<String> {
    let mut out = Vec::new();
    leaves(&state.center, &mut out);
    for dock in [&state.left_dock, &state.right_dock, &state.bottom_dock].into_iter().flatten() {
        leaves(dock.panel(), &mut out);
    }
    out
}

fn layout_path() -> PathBuf {
    pulsar_install_layout::appdata_dir().join("configs").join("clade_editor_layout_v3.json")
}

fn write_layout(state: &DockAreaState) {
    let path = layout_path();
    let Ok(bytes) = serde_json::to_vec_pretty(state) else { return };
    if let Some(dir) = path.parent() {
        let _ = engine_fs::virtual_fs::create_dir_all(dir);
    }
    if let Err(e) = engine_fs::virtual_fs::write_file_atomically(&path, &bytes) {
        tracing::warn!("clade editor: could not save the layout to {}: {e}", path.display());
    }
}

/// The saved arrangement, if there is one this build can restore: under the size limit, and
/// every leaf one of this editor's panels.
fn read_layout() -> Option<DockAreaState> {
    let bytes = engine_fs::virtual_fs::read_file(&layout_path()).ok()?;
    if bytes.len() > MAX_LAYOUT_BYTES {
        return None;
    }
    let state: DockAreaState = serde_json::from_slice(&bytes).ok()?;
    let names = names(&state);
    let known = |n: &String| Kind::ALL.iter().any(|k| k.name() == n);
    (!names.is_empty() && names.iter().all(known)).then_some(state)
}

/// The plant tree and materials on the left, the stats in the middle with the cook under them,
/// the properties on the right.
fn default_layout(editor: &WeakEntity<CladeEditor>, area: &Entity<DockArea>, window: &mut Window, cx: &mut App) {
    let dock = area.downgrade();
    let panel = |kind: Kind, cx: &mut App| -> Arc<dyn PanelView> { Arc::new(cx.new(|cx| CladePanel::new(editor.clone(), kind, cx))) };
    let tabs = |kinds: &[Kind], active: usize, window: &mut Window, cx: &mut App| DockItem::tabs(kinds.iter().map(|k| panel(*k, cx)).collect(), Some(active), &dock, window, cx);
    // As the mockup has it: the viewport is the large main area, the plant tree on the left, the properties
    // and edit over the settings on the right, and Levels / Report / Cook / A-B gate / Stats as tabs along the bottom.
    // Left: the Plant tree over the Clade report ("Clade | Used by"); centre: the viewport alone; right: Properties
    // over Clade Settings | Impostors; bottom: Cook | Log | A/B gate (then Levels and Stats).
    let left_top = tabs(&[Kind::Plant, Kind::Materials, Kind::Species], 0, window, cx);
    let left_bottom = tabs(&[Kind::Report, Kind::UsedBy], 0, window, cx);
    let left = DockItem::split_with_sizes(Axis::Vertical, vec![left_top, left_bottom], vec![None, Some(px(420.0))], &dock, window, cx);
    let centre = tabs(&[Kind::Preview], 0, window, cx);
    let bottom = tabs(&[Kind::Cook, Kind::Log, Kind::Gate, Kind::Levels, Kind::Stats], 0, window, cx);
    let right_top = tabs(&[Kind::Properties, Kind::Edit], 0, window, cx);
    let right_bottom = tabs(&[Kind::Settings, Kind::Impostors], 0, window, cx);
    let right = DockItem::split_with_sizes(Axis::Vertical, vec![right_top, right_bottom], vec![None, Some(px(330.0))], &dock, window, cx);
    area.update(cx, |area, cx| {
        area.set_center(centre, window, cx);
        area.set_left_dock(left, Some(px(380.0)), true, window, cx);
        area.set_right_dock(right, Some(px(360.0)), true, window, cx);
        area.set_bottom_dock(bottom, Some(px(200.0)), true, window, cx);
    });
}

/// The workspace for the editor `cx` belongs to: the saved arrangement if there is one, else the
/// default. The subscription keeps saving it as it changes.
pub fn build_workspace(window: &mut Window, cx: &mut Context<CladeEditor>) -> (Entity<Workspace>, Subscription) {
    register_panels(cx);
    let editor = cx.entity().downgrade();
    let workspace = cx.new(|cx| Workspace::new_with_channel("clade-editor-workspace", ui::dock::DockChannel(DOCK_CHANNEL), window, cx));
    let area = workspace.read(cx).dock_area().clone();
    let restored = read_layout().is_some_and(|state| {
        cx.set_global(Restoring(editor.clone()));
        DockArea::load(&area, state, window, cx).is_ok()
    });
    if !restored {
        default_layout(&editor, &area, window, cx);
    }
    let sub = cx.subscribe(&area, |this, _, ev: &DockEvent, cx| {
        if matches!(ev, DockEvent::LayoutChanged) {
            this.schedule_layout_save(cx);
        }
    });
    (workspace, sub)
}
