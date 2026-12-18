//! The editor entity: the document (loaded in an editor task), the tree's open nodes and
//! selection, and the dock workspace the panels live in.

use crate::document::{Document, Freshness, Node, Row};
use crate::dock::{self, Kind, ResetLayout, ShowCook, ShowEdit, ShowGate, ShowLevels, ShowMaterials, ShowPlant, ShowPreview, ShowProperties, ShowReport, ShowSettings, ShowSpecies, ShowStats};
use crate::distance::View;
use crate::edit::History;
use crate::editing::{read_layer, Loaded};
use crate::overrides::MaterialOverride;
use crate::species::{self, Listing};
use helio_clade_format::source::PlantSource;
use helio_clade_format::thinning::Tuning;
use editor_task_queue::{TaskDescription, TaskDuration};
use gpui::*;
use std::collections::HashSet;
use std::path::PathBuf;
use ui::dock::{Panel, PanelEvent};
use ui::button::{Button, ButtonVariants as _};
use ui::input::{InputEvent, InputState};
use ui::{h_flex, ActiveTheme as _, Disableable as _, Icon, IconName, Sizable as _};
use gpui::prelude::FluentBuilder as _;
use ui_common::in_task::InTask as _;

actions!(clade_editor, [Reload, UndoEdit, RedoEdit, SaveEdits, DeleteSelected, NudgeLeft, NudgeRight, NudgeForward, NudgeBack, NudgeUp, NudgeDown, FrameSelection]);

/// Binds the editor's keys once: undo, redo, save, delete, nudge and frame. The bindings are scoped to the
/// `CladeEditor` key context, and a focused text box handles its own keys first.
fn bind_keys(cx: &mut App) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let c = Some("CladeEditor");
        cx.bind_keys([
            KeyBinding::new("ctrl-z", UndoEdit, c),
            KeyBinding::new("ctrl-shift-z", RedoEdit, c),
            KeyBinding::new("ctrl-y", RedoEdit, c),
            KeyBinding::new("ctrl-s", SaveEdits, c),
            KeyBinding::new("delete", DeleteSelected, c),
            KeyBinding::new("left", NudgeLeft, c),
            KeyBinding::new("right", NudgeRight, c),
            KeyBinding::new("up", NudgeForward, c),
            KeyBinding::new("down", NudgeBack, c),
            KeyBinding::new("pageup", NudgeUp, c),
            KeyBinding::new("pagedown", NudgeDown, c),
            KeyBinding::new("f", FrameSelection, c),
        ]);
    });
}

/// The plant's state in the tab.
pub enum Load {
    Reading,
    Ready(Box<Document>),
}

pub struct CladeEditor {
    pub(crate) focus: FocusHandle,
    pub(crate) path: PathBuf,
    project: Option<PathBuf>,
    /// The plugin that owns the preview renderers.
    pub(crate) origin: &'static str,
    pub(crate) load: Load,
    /// The tree's expanded nodes, its selection and its visible rows (rebuilt when either changes).
    pub(crate) open: HashSet<Node>,
    pub(crate) selected: Node,
    pub(crate) rows: Vec<Row>,
    pub(crate) tree_scroll: UniformListScrollHandle,
    pub(crate) tree_scrollbar: ui::scroll::ScrollbarState,
    /// One scroll position and scrollbar per panel kind (`Kind::ALL` order): the engine's own scrollbar, as the file manager's lists have.
    pub(crate) scrolls: Vec<(ScrollHandle, ui::scroll::ScrollbarState)>,
    /// The tree's filter box and what it holds: a flat list of the rows that match, over every node.
    pub(crate) filter: Entity<InputState>,
    /// The settings pages' search box and what it holds.
    pub(crate) settings_search: Entity<InputState>,
    pub(crate) settings_query: String,
    pub(crate) query: String,
    /// The camera the Levels panel computes for, and the settings it computes under.
    pub(crate) view: View,
    /// The what-if settings the Levels and Gate panels decide under, and their undo.
    pub(crate) tuning: Tuning,
    pub(crate) tuning_undo: Vec<Tuning>,
    pub(crate) tuning_redo: Vec<Tuning>,
    /// The source as read, the placement edits over it and where they stand.
    pub(crate) base: Option<PlantSource>,
    pub(crate) history: History,
    /// The prototypes' content hashes (the part of a placement's key that is not its place), the
    /// source's own hash, and this plant's material overrides and the undo of its other overrides.
    pub(crate) proto_hashes: Vec<u64>,
    pub(crate) source_hash: u64,
    pub(crate) materials: Vec<MaterialOverride>,
    pub(crate) overrides_undo: Vec<crate::overrides::Overrides>,
    /// Undo and redo of the material overrides (whole lists, like the tuning overrides').
    pub(crate) materials_undo: Vec<Vec<MaterialOverride>>,
    pub(crate) materials_redo: Vec<Vec<MaterialOverride>>,
    pub(crate) overrides_redo: Vec<crate::overrides::Overrides>,
    pub(crate) edit_rev: u64,
    pub(crate) dirty: bool,
    pub(crate) orphans: usize,
    pub(crate) edit_note: Option<String>,
    pub(crate) step: f32,
    pub(crate) seed: u32,
    pub(crate) saving: Option<Task<()>>,
    /// Position boxes of the Edit panel, and which (selection, edit) they were last filled for.
    pub(crate) pos_inputs: [Entity<InputState>; 3],
    pub(crate) pos_synced: Option<(Node, u64)>,
    pub(crate) species: Listing,
    /// Prototypes the preview does not draw (the eye toggles in the tree).
    pub(crate) hidden: std::collections::HashSet<u32>,
    /// Placements the edit layer changed (moved or added), by row index; empty with no edits in force.
    pub(crate) edited: std::collections::HashSet<u32>,
    /// Placements from this index on were added by edits (Add appends); earlier edited ones were moved.
    pub(crate) added_from: u32,
    #[cfg(feature = "preview")]
    pub(crate) preview: Option<Entity<crate::preview::PlantPreview>>,
    /// An axis drag of the preview's gizmo in progress: the placement as it stood and what it was.
    #[cfg(feature = "preview")]
    pub(crate) gizmo_drag: Option<crate::editing::GizmoDrag>,
    /// What the plant draws at each of [`crate::distance::DISTANCES`], for the settings and edits
    /// it was computed under (computing it walks every piece: once per change, not per frame).
    pub(crate) summaries: Option<(crate::editing::SumKey, Vec<Option<crate::distance::Summary>>)>,
    pub(crate) workspace: Option<Entity<ui::workspace::Workspace>>,
    pub(crate) layout_task: Option<Task<()>>,
    /// The renderer's own counts for the last frame, when it reports them (`frame_report`); None until the
    /// shader window lands, and the report panel then shows the CPU estimate, labelled as such.
    /// The forced level or thinning-off choice (a session override of the clade settings, restored when the
    /// editor closes); `saved` is what the session had before the first one.
    pub(crate) forced: crate::debug::Forced,
    pub(crate) saved_settings: Option<crate::session::Saved>,
    pub(crate) frame_report: Option<crate::frame_report::CladeFrameReport>,
    /// The timer that repaints the Cook row and the status bar once a second while a cook job is queued or
    /// running; None otherwise (nothing ticks while idle).
    pub(crate) cook_poll: Option<Task<()>>,
    /// The Report panel's tab is behind another (the dock said so): it asks the renderer for no counters and
    /// repaints nothing for it. Not hidden until the dock says otherwise.
    pub(crate) report_hidden: bool,
    /// The toolbar's "Frame report" toggle: the renderer counts the Clade report only while it is on.
    pub(crate) report_on: bool,
    /// The piece whose Why card the user closed (the card returns for another).
    pub(crate) why_dismissed: Option<(usize, usize)>,
    /// Wipe: the classic half and the divider, while the toolbar's Wipe is on.
    #[cfg(feature = "preview")]
    pub(crate) wipe: Option<crate::mockup::WipeState>,
    /// The `clade` settings as they were when the editor opened (the project's): what Discard restores, closing
    /// restores and Write to project replaces.
    pub(crate) baseline: Vec<(&'static str, f64)>,
    /// What the last Write to project did, shown beside the button.
    pub(crate) write_note: Option<String>,
    pub(crate) loading: Option<Task<()>>,
    /// Live sharing of the edit layer with others in the session.
    pub(crate) share: ui::collab::ModelShare,
    pub(crate) subs: Vec<Subscription>,
}

impl CladeEditor {
    pub fn new(path: PathBuf, project: Option<PathBuf>, origin: &'static str, window: &mut Window, cx: &mut Context<Self>) -> Self {
        bind_keys(cx);
        let filter = cx.new(|cx| InputState::new(window, cx).placeholder("Filter prototypes, pieces, placements, materials"));
        let filter_sub = cx.subscribe_in(&filter, window, |this, input, event: &InputEvent, _window, cx| {
            if matches!(event, InputEvent::Change) {
                let query = input.read(cx).text().to_string();
                if query != this.query {
                    this.query = query;
                    this.tree_scroll.scroll_to_item(0, ScrollStrategy::Top);
                    this.refresh_rows();
                    cx.notify();
                }
            }
        });
        let settings_search = cx.new(|cx| InputState::new(window, cx).placeholder("Search settings"));
        let settings_sub = cx.subscribe_in(&settings_search, window, |this, input, event: &InputEvent, _window, cx| {
            if matches!(event, InputEvent::Change) {
                this.settings_query = input.read(cx).text().to_string().to_lowercase();
                cx.notify();
            }
        });
        let pos_inputs: [Entity<InputState>; 3] = std::array::from_fn(|i| cx.new(|cx| InputState::new(window, cx).placeholder(["x", "y", "z"][i])));
        let mut subs = vec![];
        for input in &pos_inputs {
            subs.push(cx.subscribe_in(input, window, |this, _, event: &InputEvent, _window, cx| {
                if matches!(event, InputEvent::PressEnter { .. }) {
                    this.apply_position_inputs(cx);
                }
            }));
        }
        subs.push(filter_sub);
        subs.push(settings_sub);
        let mut this = Self {
            focus: cx.focus_handle(),
            path,
            project,
            origin,
            load: Load::Reading,
            open: [Node::Prototypes].into_iter().collect(),
            selected: Node::Plant,
            rows: Vec::new(),
            tree_scroll: UniformListScrollHandle::new(),
            tree_scrollbar: ui::scroll::ScrollbarState::default(),
            scrolls: Kind::ALL.iter().map(|_| (ScrollHandle::new(), ui::scroll::ScrollbarState::default())).collect(),
            filter,
            settings_search,
            settings_query: String::new(),
            query: String::new(),
            view: View::default(),
            tuning: Tuning::DEFAULT,
            tuning_undo: Vec::new(),
            tuning_redo: Vec::new(),
            base: None,
            history: History::default(),
            proto_hashes: Vec::new(),
            source_hash: 0,
            materials: Vec::new(),
            overrides_undo: Vec::new(),
            materials_undo: Vec::new(),
            materials_redo: Vec::new(),
            overrides_redo: Vec::new(),
            edit_rev: 0,
            dirty: false,
            orphans: 0,
            edit_note: None,
            step: 0.1,
            seed: 0,
            saving: None,
            pos_inputs,
            pos_synced: None,
            species: Listing::default(),
            hidden: HashSet::new(),
            edited: HashSet::new(),
            added_from: u32::MAX,
            #[cfg(feature = "preview")]
            preview: None,
            #[cfg(feature = "preview")]
            gizmo_drag: None,
            summaries: None,
            workspace: None,
            layout_task: None,
            cook_poll: None,
            report_hidden: false,
            report_on: true,
            why_dismissed: None,
            #[cfg(feature = "preview")]
            wipe: None,
            baseline: crate::session::snapshot(),
            write_note: None,
            forced: crate::debug::Forced::Auto,
            saved_settings: None,
            frame_report: None,
            loading: None,
            share: ui::collab::share_model(crate::sharing::SHARED_FIELDS, window, cx),
            subs,
        };
        this.reload(cx);
        this
    }

    /// Reads the plant's files again, in an editor task; the tab keeps what it shows until then.
    pub(crate) fn reload(&mut self, cx: &mut Context<Self>) {
        let (path, project) = (self.path.clone(), self.project.clone());
        let title = format!("Open Clade: {}", path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned()));
        self.loading = Some(cx.in_task(
            TaskDescription::new(title, "meshes.clade_editor", TaskDuration::Short),
            move |ctx| {
                ctx.set_phase("Reading the plant's files");
                let doc = Document::open(&path, project.as_deref());
                for problem in &doc.problems {
                    tracing::warn!("clade editor: {problem}");
                }
                ctx.set_phase("Reading the placement edits and listing the project's plants");
                let layer = if doc.source.is_some() { read_layer(&doc.path) } else { Loaded::default() };
                let listing = project.as_deref().map(species::scan).unwrap_or_default();
                (doc, layer, listing)
            },
            |this, (doc, layer, listing), cx| {
                this.path = doc.path.clone();
                this.load = Load::Ready(Box::new(doc));
                this.loading = None;
                this.species = listing;
                // In a session the layer in memory is the shared one: a reload keeps it.
                if this.share.document().is_some() && this.base.is_some() {
                    this.rebase_edits();
                } else {
                    this.begin_edits(layer);
                }
                this.pos_synced = None;
                this.refresh_rows();
                cx.notify();
            },
        ));
    }

    pub(crate) fn doc(&self) -> Option<&Document> {
        match &self.load {
            Load::Ready(doc) => Some(doc.as_ref()),
            Load::Reading => None,
        }
    }

    pub(crate) fn refresh_rows(&mut self) {
        self.rows = match &self.load {
            Load::Ready(doc) if !self.query.trim().is_empty() => doc.rows_matching(&self.query),
            Load::Ready(doc) => doc.rows(&self.open),
            Load::Reading => Vec::new(),
        };
    }

    /// Selects `node`; a second click on an expandable node opens or closes it.
    pub(crate) fn click(&mut self, node: Node, expandable: bool, cx: &mut Context<Self>) {
        if expandable {
            if self.selected != node {
                self.open.insert(node);
            } else if !self.open.remove(&node) {
                self.open.insert(node);
            }
        }
        self.selected = node;
        self.refresh_rows();
        self.sync_selection(cx);
        cx.notify();
    }


    fn file_name(&self) -> String {
        self.path.file_name().map_or_else(|| "Clade".into(), |n| n.to_string_lossy().into_owned())
    }
}

impl Panel for CladeEditor {
    fn panel_name(&self) -> &'static str {
        "clade_editor"
    }

    fn tab_name(&self, _cx: &App) -> Option<SharedString> {
        Some(self.file_name().into())
    }

    fn tab_icon(&self, _cx: &App) -> Option<IconName> {
        Some(IconName::Tree)
    }

    fn panel_file_path(&self, _cx: &App) -> Option<PathBuf> {
        Some(self.path.clone())
    }

    fn title(&self, _window: &Window, _cx: &App) -> AnyElement {
        self.file_name().into_any_element()
    }

    /// The editor's tab came to the front or went behind another: a hidden tab draws nothing in the preview.
    fn set_active(&mut self, active: bool, _window: &mut Window, cx: &mut App) {
        #[cfg(feature = "preview")]
        if let Some(preview) = self.preview.clone() {
            preview.update(cx, |p, _| p.set_tab_active(active));
        }
        #[cfg(not(feature = "preview"))]
        let _ = (active, cx);
    }
}

impl EventEmitter<PanelEvent> for CladeEditor {}

impl Focusable for CladeEditor {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl Render for CladeEditor {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if self.workspace.is_none() {
            let (workspace, sub) = dock::build_workspace(window, cx);
            self.workspace = Some(workspace);
            self.subs.push(sub);
        }
        let theme = cx.theme().clone();
        let view_menu = plugin_editor_api::EditorMenu::new("View")
            .action("Show Plant", ShowPlant)
            .action("Show Materials", ShowMaterials)
            .action("Show Properties", ShowProperties)
            .action("Show Stats", ShowStats)
            .action("Show Levels", ShowLevels)
            .action("Show A/B gate", ShowGate)
            .action("Show Edit", ShowEdit)
            .action("Show Settings", ShowSettings)
            .action("Show Species", ShowSpecies)
            .action("Show Preview", ShowPreview)
            .action("Show Clade report", ShowReport)
            .action("Show Cook", ShowCook)
            .separator()
            .action("Reset layout", ResetLayout);
        let file_menu = plugin_editor_api::EditorMenu::new("File").action("Save placement edits", SaveEdits).action("Reload from disk", Reload);
        let edit_menu = plugin_editor_api::EditorMenu::new("Edit").action("Undo", UndoEdit).action("Redo", RedoEdit);
        let status = match &self.load {
            Load::Reading => "Reading the plant's files...".to_string(),
            Load::Ready(doc) => match (&doc.read_only, doc.problems.len()) {
                (Some(why), _) => format!("Read-only: {why}"),
                (None, 0) => doc.status(self.selected),
                (None, n) => format!("{n} file(s) did not read: see Cook"),
            },
        };
        // The freshness chip: a dot in the state's colour, then the cooked file's state and revision.
        let (chip, chip_color) = match &self.load {
            Load::Ready(doc) => (
                doc.chip(),
                match doc.cooked.as_ref().map(|c| c.freshness) {
                    Some(Freshness::Current) => theme.success,
                    Some(Freshness::Stale) => theme.warning,
                    _ => theme.muted_foreground,
                },
            ),
            Load::Reading => ("reading".to_string(), theme.muted_foreground),
        };
        let reload = Button::new("clade-reload").icon(IconName::Refresh).xsmall().ghost().tooltip("Reload the plant's files from disk").on_click(cx.listener(|this, _, _, cx| this.reload(cx)));
        let job = self.cook_job();
        self.watch_cook(job.as_ref().is_some_and(|j| j.active()), cx);
        let job_text = job.as_ref().map(|j| j.line());
        let edits = self.history.len();
        let undo_redo = h_flex()
            .gap_0p5()
            .ml_2()
            .child(Button::new("clade-undo").icon(IconName::Undo).xsmall().ghost().disabled(!self.history.can_undo()).tooltip(if self.history.can_undo() { "Undo the last placement edit" } else { "Nothing to undo" }).on_click(cx.listener(|this, _, _, cx| this.undo(cx))))
            .child(Button::new("clade-redo").icon(IconName::Redo).xsmall().ghost().disabled(!self.history.can_redo()).tooltip(if self.history.can_redo() { "Redo" } else { "Nothing to redo" }).on_click(cx.listener(|this, _, _, cx| this.redo(cx))));
        // The file and cook controls of the mockup's toolbar. Each that cannot work yet is disabled and says why.
        let can = self.can_edit();
        let save = Button::new("clade-save").label("Save plant").xsmall().disabled(!(can && self.dirty)).tooltip(if !can { "This plant has no source to put an edit layer beside" } else if !self.dirty { "Nothing to save: no edit since the last save" } else { "Write the edits and overrides to the .plantedit beside the source" }).on_click(cx.listener(|this, _, _, cx| this.save_edits(cx)));
        let can_recook = can && !self.dirty && self.doc().is_some_and(|d| d.root.is_some());
        let recook = Button::new("clade-recook").icon(IconName::Refresh).label("Recook").xsmall().ghost().disabled(!can_recook).tooltip(if !can { "This plant has no source to cook" } else if self.dirty { "Save the plant first: the cook applies the saved layer" } else { "Cook this plant again from its source and the saved layer (the asset preparer; the Cook panel shows the job, Reload shows the result)" }).on_click(cx.listener(|this, _, _, cx| this.recook(cx)));
        let changes = self.clade_changes();
        let session = self.tuning != Tuning::DEFAULT || !changes.is_empty();
        let discard = Button::new("clade-discard").label("Discard").xsmall().ghost().disabled(!session).tooltip(if session { "Drop the session's settings back to the project's" } else { "No session setting has changed" }).on_click(cx.listener(|this, _, _, cx| {
            this.reset_tuning(cx);
            this.discard_clade_settings(cx);
        }));
        let can_write = !changes.is_empty() && self.doc().is_some_and(|d| d.root.is_some());
        let write = Button::new("clade-write").label("Write to project").xsmall().primary().disabled(!can_write).tooltip(if can_write { "Write the changed clade settings to .pulsar/project/clade.toml, so the game draws as the preview does" } else { "No clade setting differs from the project's: change one in the Settings panel first" }).on_click(cx.listener(|this, _, _, cx| this.write_to_project(cx)));
        // Clade / Classic: which drawer the preview's layer uses. Wipe (both side by side) needs a second renderer.
        #[cfg(feature = "preview")]
        let clade_path = self.preview.as_ref().map(|p| p.read(cx).clade_path());
        #[cfg(not(feature = "preview"))]
        let clade_path: Option<bool> = None;
        #[cfg(feature = "preview")]
        let wiping = self.wipe.is_some();
        #[cfg(not(feature = "preview"))]
        let wiping = false;
        let mode_chip = |id: &'static str, label: &'static str, on: bool, value: bool, cx: &mut Context<Self>| {
            let on = on && !wiping;
            let b = Button::new(id).label(label).xsmall().disabled(clade_path.is_none());
            let b = if on { b.primary() } else { b.ghost() };
            if clade_path.is_none() {
                b.tooltip("The preview is not running")
            } else {
                b.tooltip(if value { "Draw near plants through the Clade (twigs and leaves, virtual geometry)" } else { "Draw near plants with the classic mesh and impostors, to compare" }).on_click(cx.listener(move |this, _, _, cx| {
                    this.set_wipe(false, cx);
                    this.set_clade_path(value, cx);
                }))
            }
        };
        let wipe = h_flex()
            .gap_0p5()
            .child(mode_chip("clade-mode-clade", "Clade", clade_path == Some(true), true, cx))
            .child(mode_chip("clade-mode-classic", "Classic", clade_path == Some(false), false, cx))
            .child({
                let b = Button::new("clade-mode-wipe").label("Wipe").xsmall().disabled(clade_path.is_none());
                let b = if wiping { b.primary() } else { b.ghost() };
                if clade_path.is_none() {
                    b.tooltip("The preview is not running")
                } else {
                    b.tooltip(if wiping { "Leave the split compare" } else { "Split compare: the classic mesh (A) left of the divider, the Clade (B) right of it, one camera" }).on_click(cx.listener(move |this, _, _, cx| this.set_wipe(!wiping, cx)))
                }
            });
        let pill = h_flex()
            .gap_1p5()
            .px_2()
            .h(px(24.0))
            .items_center()
            .rounded_md()
            .border_1()
            .border_color(theme.border)
            .text_xs()
            .child(Icon::new(IconName::Circle).xsmall().text_color(chip_color))
            .child(div().text_color(theme.muted_foreground).child(".clade"))
            .child(chip.clone());
        let report_toggle = Button::new("clade-report-toggle")
            .label(if self.report_on { "Frame report  on" } else { "Frame report  off" })
            .xsmall()
            .ghost()
            .tooltip(if self.report_on { "The renderer counts the Clade report while the Clade panel is showing: click to stop" } else { "Counting is off: the Clade panel shows the CPU estimate" })
            .on_click(cx.listener(|this, _, _, cx| {
                this.report_on = !this.report_on;
                cx.notify();
            }));
        let wipe = h_flex().p_0p5().rounded_md().border_1().border_color(theme.border).child(wipe);
        // Preview | In level: the second view was dropped from the plan, so it is shown disabled with the reason.
        let views = h_flex()
            .p_0p5()
            .gap_0p5()
            .rounded_md()
            .border_1()
            .border_color(theme.border)
            .child(Button::new("clade-view-preview").label("Preview").xsmall().primary().tooltip("The plant in its own private scene"))
            .child(Button::new("clade-view-level").label("In level").xsmall().ghost().disabled(true).tooltip("Not built: editing a plant in the level that places it was dropped from the plan"));
        v_flex_full()
            .bg(theme.background)
            .track_focus(&self.focus)
            .key_context("CladeEditor")
            .on_action(cx.listener(|this, _: &Reload, _, cx| this.reload(cx)))
            .on_action(cx.listener(|this, _: &UndoEdit, _, cx| this.undo(cx)))
            .on_action(cx.listener(|this, _: &RedoEdit, _, cx| this.redo(cx)))
            .on_action(cx.listener(|this, _: &SaveEdits, _, cx| this.save_edits(cx)))
            .on_action(cx.listener(|this, _: &DeleteSelected, _, cx| this.delete_selected(cx)))
            .on_action(cx.listener(|this, _: &NudgeLeft, _, cx| this.nudge(crate::place::Axis::X, -1.0, cx)))
            .on_action(cx.listener(|this, _: &NudgeRight, _, cx| this.nudge(crate::place::Axis::X, 1.0, cx)))
            .on_action(cx.listener(|this, _: &NudgeForward, _, cx| this.nudge(crate::place::Axis::Z, -1.0, cx)))
            .on_action(cx.listener(|this, _: &NudgeBack, _, cx| this.nudge(crate::place::Axis::Z, 1.0, cx)))
            .on_action(cx.listener(|this, _: &NudgeUp, _, cx| this.nudge(crate::place::Axis::Y, 1.0, cx)))
            .on_action(cx.listener(|this, _: &NudgeDown, _, cx| this.nudge(crate::place::Axis::Y, -1.0, cx)))
            .on_action(cx.listener(|this, _: &FrameSelection, _, cx| this.frame_selection(cx)))
            .on_action(cx.listener(|this, _: &ResetLayout, w, cx| this.reset_layout(w, cx)))
            .on_action(cx.listener(|this, _: &ShowPlant, w, cx| this.show_panel(Kind::Plant, w, cx)))
            .on_action(cx.listener(|this, _: &ShowMaterials, w, cx| this.show_panel(Kind::Materials, w, cx)))
            .on_action(cx.listener(|this, _: &ShowProperties, w, cx| this.show_panel(Kind::Properties, w, cx)))
            .on_action(cx.listener(|this, _: &ShowStats, w, cx| this.show_panel(Kind::Stats, w, cx)))
            .on_action(cx.listener(|this, _: &ShowLevels, w, cx| this.show_panel(Kind::Levels, w, cx)))
            .on_action(cx.listener(|this, _: &ShowCook, w, cx| this.show_panel(Kind::Cook, w, cx)))
            .on_action(cx.listener(|this, _: &ShowGate, w, cx| this.show_panel(Kind::Gate, w, cx)))
            .on_action(cx.listener(|this, _: &ShowEdit, w, cx| this.show_panel(Kind::Edit, w, cx)))
            .on_action(cx.listener(|this, _: &ShowSettings, w, cx| this.show_panel(Kind::Settings, w, cx)))
            .on_action(cx.listener(|this, _: &ShowSpecies, w, cx| this.show_panel(Kind::Species, w, cx)))
            .on_action(cx.listener(|this, _: &ShowPreview, w, cx| this.show_panel(Kind::Preview, w, cx)))
            .on_action(cx.listener(|this, _: &ShowReport, w, cx| this.show_panel(Kind::Report, w, cx)))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .w_full()
                    .h(px(36.0))
                    .px_2()
                    .gap_1()
                    .items_center()
                    .bg(theme.sidebar)
                    .border_b_1()
                    .border_color(theme.border)
                    .child(plugin_editor_api::EditorMenuStrip::new("clade-editor-menus").menu(file_menu).menu(edit_menu).menu(view_menu).action_context(self.focus.clone()))
                    .child(undo_redo)
                    .child(recook)
                    .child(div().w(px(1.0)).h(px(18.0)).bg(theme.border))
                    .child(pill)
                    .child(div().flex_none().child(wipe))
                    .child(div().flex_none().child(views))
                    .child(div().flex_none().child(report_toggle))
                    .when(!self.history.is_empty(), |d| d.child(h_flex().flex_shrink().min_w_0().overflow_hidden().whitespace_nowrap().gap_1().items_center().text_xs().text_color(theme.warning).child(Icon::new(IconName::TriangleAlert).xsmall()).child("Impostor and classic mesh show the unedited plant")))
                    .child(div().flex_1().min_w_0())
                    .child(
                        h_flex()
                            .flex_none()
                            .gap_1p5()
                            .items_center()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child(div().child(format!("Session overrides {}", usize::from(self.tuning != Tuning::DEFAULT) + changes.len() + usize::from(self.forced != crate::debug::Forced::Auto) + self.view.overrides.count() + self.materials.len())))
                            .child(discard)
                            .child(write)
                            .child(save)
                            .child(reload),
                    ),
            )
            .child(div().flex_1().min_h_0().w_full().child(match &self.workspace {
                Some(w) => w.clone().into_any_element(),
                None => div().size_full().into_any_element(),
            }))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .w_full()
                    .h(px(22.0))
                    .px_2()
                    .items_center()
                    .bg(theme.sidebar)
                    .border_t_1()
                    .border_color(theme.border)
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child(div().flex_1().min_w_0().child(status))
                    .child(
                        h_flex()
                            .gap_3()
                            .flex_none()
                            .child(format!("{edits} edit{} in force{}", if edits == 1 { "" } else { "s" }, if self.dirty { ", unsaved" } else { "" }))
                            .when(!self.hidden.is_empty(), |d| d.child(format!("{} prototype(s) hidden", self.hidden.len())))
                            .when_some(job_text, |d, t| d.child(format!("Cook: {t}"))),
                    ),
            )
    }
}

fn v_flex_full() -> Div {
    div().flex().flex_col().size_full()
}

/// The newest preparer job for `doc`'s plant (`meshes_component::clade_job::snapshot` by file stem).
pub(crate) fn job_of(doc: &Document) -> Option<meshes_component::clade_job::CookJob> {
    let stem = doc.path.file_stem()?.to_string_lossy().into_owned();
    meshes_component::clade_job::snapshot(&stem)
}

/// What the Cook row and the status bar say of a job.
pub(crate) trait JobText {
    fn active(&self) -> bool;
    fn line(&self) -> String;
}

impl JobText for meshes_component::clade_job::CookJob {
    fn active(&self) -> bool {
        use meshes_component::clade_job::State;
        matches!(self.state, State::Queued | State::Running)
    }

    /// A failed cook is remembered by its key: the same source, layer and revision is not retried until one of
    /// them changes.
    fn line(&self) -> String {
        use meshes_component::clade_job::State;
        let phase = self.phase.clone().unwrap_or_default();
        match self.state {
            State::Queued => format!("queued, {} waiting ahead", self.queue_position.unwrap_or(self.waiting)),
            State::Running => format!("running: {phase}"),
            State::Done => format!("done{}; Reload shows the new files", self.elapsed.map_or(String::new(), |e| format!(" in {:.1} s", e.as_secs_f32()))),
            State::Failed => format!("failed: {} (not retried until the source or the layer changes)", self.error.clone().unwrap_or_default()),
            State::Cancelled => "cancelled".to_string(),
        }
    }
}

impl CladeEditor {
    pub(crate) fn cook_job(&self) -> Option<meshes_component::clade_job::CookJob> {
        job_of(self.doc()?)
    }

    /// Repaints once a second while a cook job is queued or running, and not at all otherwise.
    /// A dock panel of this editor came to the front or went behind another.
    pub(crate) fn set_panel_active(&mut self, kind: crate::dock::Kind, active: bool, cx: &mut Context<Self>) {
        if kind == crate::dock::Kind::Report {
            self.report_hidden = !active;
            if !active {
                // Stop the repaint timer a report asked for.
                if !self.cook_job().is_some_and(|j| j.active()) {
                    self.cook_poll = None;
                }
            } else {
                cx.notify();
            }
        }
    }

    pub(crate) fn watch_cook(&mut self, active: bool, cx: &mut Context<Self>) {
        if !active || self.cook_poll.is_some() {
            return;
        }
        self.cook_poll = Some(cx.spawn(async move |this, cx| {
            cx.background_executor().timer(std::time::Duration::from_secs(1)).await;
            _ = this.update(cx, |this, cx| {
                this.cook_poll = None;
                cx.notify();
            });
        }));
    }
}

impl CladeEditor {
    /// F: frames the selected placement (or the plant) in the preview. Nothing to do without a preview.
    pub(crate) fn frame_selection(&mut self, cx: &mut Context<Self>) {
        #[cfg(feature = "preview")]
        {
            let at = self.selected_placement().map(|(_, _, t)| crate::place::position(&t));
            if let Some(p) = self.preview.clone() {
                p.update(cx, |p, cx| p.frame(at, cx));
            }
        }
        #[cfg(not(feature = "preview"))]
        let _ = cx;
    }
}

impl CladeEditor {
    /// Switches the preview between the Clade path and the classic drawer.
    pub(crate) fn set_clade_path(&mut self, on: bool, cx: &mut Context<Self>) {
        #[cfg(feature = "preview")]
        if let Some(p) = self.preview.clone() {
            p.update(cx, |p, cx| p.set_clade_path(on, cx));
        }
        #[cfg(not(feature = "preview"))]
        let _ = on;
        cx.notify();
    }

    /// Turns the Wipe split compare on or off (see `mockup::WipeState`).
    pub(crate) fn set_wipe(&mut self, on: bool, cx: &mut Context<Self>) {
        #[cfg(feature = "preview")]
        {
            if on == self.wipe.is_some() {
                return;
            }
            let Some(main) = self.preview.clone() else { return };
            if on {
                main.update(cx, |p, cx| p.set_clade_path(true, cx));
                let mut scene = main.read(cx).scene();
                scene.virtual_geometry = false;
                let origin = self.origin;
                let ghost = cx.new(|cx| crate::preview::PlantPreview::new_passive(scene, origin, cx));
                if let Some(parts) = ghost.read(cx).follower_parts() {
                    main.update(cx, |p, _| p.add_follower(parts));
                }
                self.wipe = Some(crate::mockup::WipeState::new(ghost));
            } else {
                // Dropping the classic half drops its renderer: Wipe costs a second one only while it is on.
                self.wipe = None;
                main.update(cx, |p, _| p.clear_followers());
            }
        }
        #[cfg(not(feature = "preview"))]
        let _ = on;
        cx.notify();
    }

    /// Sets one of the project's clade settings for this session (the preview's renderer reads it next frame).
    pub(crate) fn set_clade_setting(&mut self, row: crate::session::Row, value: f64, cx: &mut Context<Self>) {
        if let Err(e) = crate::session::set(&row, value) {
            tracing::warn!("clade editor: {e}");
        }
        self.write_note = None;
        cx.notify();
    }

    /// The settings this session changed from the project's.
    pub(crate) fn clade_changes(&self) -> Vec<&'static str> {
        crate::session::changed(&self.baseline, self.forced)
    }

    /// Puts every clade setting back to the project's values.
    pub(crate) fn discard_clade_settings(&mut self, cx: &mut Context<Self>) {
        if self.forced != crate::debug::Forced::Auto {
            self.set_forced(crate::debug::Forced::Auto, cx);
        }
        crate::session::restore_all(&self.baseline);
        self.write_note = None;
        cx.notify();
    }

    /// Writes the session's clade settings to `.pulsar/project/clade.toml` (the forced level is never written).
    pub(crate) fn write_to_project(&mut self, cx: &mut Context<Self>) {
        let Some(root) = self.doc().and_then(|d| d.root.clone()) else { return };
        let prior = self.forced;
        if prior != crate::debug::Forced::Auto {
            self.set_forced(crate::debug::Forced::Auto, cx);
        }
        let now = crate::session::snapshot();
        self.write_note = Some(match crate::session::write_project(&root, &now) {
            Ok(()) => {
                self.baseline = now;
                "Wrote the clade settings to .pulsar/project/clade.toml".to_string()
            }
            Err(e) => format!("Could not write the project's clade settings: {e}"),
        });
        if prior != crate::debug::Forced::Auto {
            self.set_forced(prior, cx);
        }
        cx.notify();
    }

    /// Forces the Clade to draw one level of every piece, or none thinned out (the preview's chips and the
    /// Settings panel's row). A session override: the project's files are not touched, and closing the editor
    /// puts the session's settings back.
    pub(crate) fn set_forced(&mut self, forced: crate::debug::Forced, cx: &mut Context<Self>) {
        // What the session has now is what a forced choice is made over, unless one already is (then the saved copy).
        let saved = if self.forced == crate::debug::Forced::Auto { crate::session::save() } else { self.saved_settings.unwrap_or_else(crate::session::save) };
        self.saved_settings = Some(saved);
        match crate::session::apply(forced, &saved) {
            Ok(()) => self.forced = forced,
            Err(e) => {
                tracing::warn!("clade editor: the forced level was not applied: {e}");
                return;
            }
        }
        #[cfg(feature = "preview")]
        if let Some(p) = self.preview.clone() {
            p.update(cx, |p, cx| p.show_forced(forced, cx));
        }
        cx.notify();
    }
}

impl Drop for CladeEditor {
    fn drop(&mut self) {
        if let Some(saved) = self.saved_settings.take() {
            crate::session::restore(&saved);
        }
        crate::session::restore_all(&self.baseline);
    }
}
