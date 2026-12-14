//! The panels the v2 mockup has beside the document panels: the Clade report in its mockup layout (levels drawn,
//! the funnel rows, the GPU pass line), Used by, Log, the Cook task table and the Impostors page. Every value is
//! either read from the renderer's report, the document or the cook job, or shown as `--` (not computed here),
//! with a one-line reason where a whole panel has no data yet.

use crate::document::{group, Field};
use crate::editor::{CladeEditor, JobText as _};
use crate::views::{fields_table, section};
use gpui::{prelude::FluentBuilder as _, *};
use pulsar_reflection::prims::style::summary_value;
use ui::{h_flex, v_flex, ActiveTheme as _, Sizable as _};

pub(crate) const NA: &str = "--";

/// A size as the mockup writes it: "31.8 MB".
pub(crate) fn bytes(n: u64) -> String {
    if n >= 1 << 20 { format!("{:.1} MB", n as f64 / (1u64 << 20) as f64) } else if n >= 1 << 10 { format!("{:.1} kB", n as f64 / 1024.0) } else { format!("{n} B") }
}

/// A count in thousands as the mockup's bars write it ("61 k"), small counts as they are.
pub(crate) fn thousands(n: u64) -> String {
    if n >= 10_000 { format!("{} k", group(n / 1000)) } else { group(n) }
}

/// One row of a table: fixed-width cells, the last one fills.
fn table_cells(cells: Vec<AnyElement>, widths: &[f32]) -> Div {
    let mut row = h_flex().w_full().px_2().py_0p5().gap_2().items_center().text_xs();
    for (i, cell) in cells.into_iter().enumerate() {
        row = row.child(if i + 1 == widths.len() { div().flex_1().min_w_0().child(cell) } else { div().w(px(widths[i])).flex_none().overflow_hidden().child(cell) });
    }
    row
}

impl CladeEditor {
    /// The left "Clade" panel: LEVELS DRAWN as bars, then the funnel as rows, then the GPU pass line.
    pub(crate) fn clade_report_view(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let theme = cx.theme().clone();
        let distance = self.view.distance;
        let Some(s) = self.summary_at(distance).cloned() else {
            return v_flex().child(div().px_2().py_2().child(summary_value("Nothing to report: there is no cooked file for these placements.", cx))).into_any_element();
        };
        // Ask the preview's renderer to count (a lease renewed by every repaint of this panel), only while it shows.
        #[cfg(feature = "preview")]
        if let Some(preview) = self.preview.clone().filter(|_| !self.report_hidden && self.report_on) {
            self.frame_report = preview.update(cx, |p, _| p.clade_report());
            self.watch_cook(true, cx);
        }
        let counted = |r: &crate::frame_report::CladeFrameReport| r.instances_walked + r.instances_not_ready + r.instances_impostor > 0 || r.totals().0 > 0;
        let live = self.frame_report.filter(counted);
        let (per_level, unit, source): (Vec<(u64, u64)>, &str, String) = match live {
            Some(r) => ((0..crate::frame_report::LEVELS).map(|l| (u64::from(r.level_clusters[l]), u64::from(r.level_triangles[l]))).collect(), "cl", "the renderer's last frame".into()),
            None => (s.per_level.clone(), "pc", format!("CPU estimate at {distance} m (no GPU counters yet)")),
        };
        let mut out = v_flex();
        out = out.child(h_flex().px_2().pt_2().pb_1().items_center().child(div().flex_1().child(crate::views::heading_text("LEVELS DRAWN", theme.muted_foreground))).child(div().text_xs().text_color(theme.muted_foreground).child(source)));
        out = out.child(crate::views::level_bars(&per_level, unit, cx));
        let n = |v: u64| group(v);
        let rows: Vec<Field> = match live {
            Some(r) => vec![
                ("Placements composed".into(), format!("{} / {}", n(u64::from(r.instances_walked)), n(s.placements as u64))),
                ("Culled frustum / occlusion".into(), format!("{NA} / {NA}")),
                ("Clusters tested / drawn".into(), format!("{NA} / {}", n(u64::from(r.clusters_kept)))),
                ("Dropped (no room)".into(), NA.into()),
                ("Parts drawn / thinned".into(), format!("{} / {}", n(u64::from(r.clusters_kept)), n(u64::from(r.clusters_thinned)))),
                ("Raster HW / SW".into(), format!("{NA} / {NA}")),
                ("Bins opaque / masked".into(), format!("{NA} / {NA}")),
                ("Budget scale".into(), NA.into()),
                ("Representation".into(), format!("composed, {} impostor, {} not ready", n(u64::from(r.instances_impostor)), n(u64::from(r.instances_not_ready)))),
                ("Shadow source".into(), "classic (M4)".into()),
            ],
            None => vec![
                ("Placements composed".into(), format!("{} / {}", n(s.placements as u64), n(s.placements as u64))),
                ("Culled frustum / occlusion".into(), format!("{NA} / {NA}")),
                ("Clusters tested / drawn".into(), format!("{NA} / {NA}")),
                ("Dropped (no room)".into(), NA.into()),
                ("Parts drawn / thinned".into(), format!("{} / {}", n(s.drawn), n(s.thinned()))),
                ("Raster HW / SW".into(), format!("{NA} / {NA}")),
                ("Bins opaque / masked".into(), format!("{NA} / {NA}")),
                ("Budget scale".into(), NA.into()),
                ("Representation".into(), format!("composed, {:.0}% of level-0 triangles", s.share() * 100.0)),
                ("Shadow source".into(), "classic (M4)".into()),
            ],
        };
        out = out.child(fields_table(&rows, cx));
        out = out.child(h_flex().px_2().pt_1().items_center().child(div().flex_1().child(crate::views::heading_text("GPU MS - CLADE PASSES", theme.muted_foreground))).child(div().text_xs().text_color(theme.muted_foreground).child(NA)));
        out = out.child(div().px_2().pb_2().child(summary_value("Per-pass GPU times of the Clade passes are not bound to this panel yet.", cx)));
        out.into_any_element()
    }

    /// The settings pages' search box.
    pub(crate) fn search_box(&self, cx: &mut Context<Self>) -> Div {
        div().w_full().px_2().py_1().border_b_1().border_color(cx.theme().border).child(ui::input::TextInput::new(&self.settings_search).small())
    }

    /// "Used by": the levels that place this plant, and how many are near. Needs the foliage plugin's query.
    pub(crate) fn used_by_panel(&mut self, cx: &mut Context<Self>) -> AnyElement {
        v_flex()
            .child(section("Used by", cx))
            .child(div().px_2().py_1().child(summary_value("Which levels place this plant, and how many instances are near the camera, needs a kind-neutral query on the foliage plugin's stored layers (plan D19). It is not built, so this list is empty rather than guessed.", cx)))
            .into_any_element()
    }

    /// "Log": the cook job's lines, the files that did not read, and what is queued ahead.
    pub(crate) fn log_panel(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let Some(doc) = self.doc() else { return div().into_any_element() };
        let theme = cx.theme().clone();
        let mut lines: Vec<(SharedString, bool)> = Vec::new();
        for p in &doc.problems {
            lines.push((p.clone().into(), true));
        }
        if let Some(job) = crate::editor::job_of(doc) {
            lines.push((format!("{}: {}", job.title, job.line()).into(), false));
            if let Some(e) = &job.error {
                lines.push((format!("error: {e}").into(), true));
            }
            for a in &job.ahead {
                lines.push((format!("ahead: {a}").into(), false));
            }
        }
        if let Some(why) = &doc.read_only {
            lines.push((format!("read-only: {why}").into(), false));
        }
        if lines.is_empty() {
            lines.push(("Nothing logged for this plant in this session.".into(), false));
        }
        v_flex()
            .py_1()
            .children(lines.into_iter().map(|(l, bad)| div().px_2().py_0p5().text_xs().font_family(pulsar_reflection::prims::style::MONO).text_color(if bad { theme.danger } else { theme.foreground }).child(l)))
            .into_any_element()
    }

    /// The Cook panel's task table: Task | Phase | Progress | Time | Output | Key.
    pub(crate) fn cook_table(&self, cx: &mut Context<Self>) -> AnyElement {
        let Some(doc) = self.doc() else { return div().into_any_element() };
        let theme = cx.theme().clone();
        let widths = [210.0, 330.0, 130.0, 60.0, 150.0, 120.0];
        let head = table_cells(["Task", "Phase", "Progress", "Time", "Output", "Key"].into_iter().map(|h| div().text_color(theme.muted_foreground).child(h).into_any_element()).collect(), &widths).border_b_1().border_color(theme.border);
        let name = doc.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let bar = |p: Option<f32>, cx: &App| -> AnyElement {
            let t = cx.theme();
            div().h(px(4.0)).w_full().rounded_sm().bg(t.border).child(div().h_full().w(relative(p.unwrap_or(0.0).clamp(0.0, 1.0))).rounded_sm().bg(t.primary)).into_any_element()
        };
        let text = |s: String| div().child(s).into_any_element();
        let muted = |s: String, cx: &App| div().text_color(cx.theme().muted_foreground).child(s).into_any_element();
        let job = crate::editor::job_of(doc);
        let key = doc.source.as_ref().map(|s| format!("clade:{:016x}", s.hash)).unwrap_or_else(|| NA.into());
        let mut rows: Vec<Div> = Vec::new();
        {
            let app: &App = cx;
            let (phase, progress, time) = match &job {
                Some(j) => (j.line(), if j.active() { j.progress } else { Some(1.0) }, j.elapsed.map(|d| format!("{:.2} s", d.as_secs_f32())).unwrap_or_else(|| NA.into())),
                None => ("no cook queued: the cooked file is as the last preparation left it".to_string(), None, NA.to_string()),
            };
            let out = doc.cooked.as_ref().map(|c| format!("{} ({})", bytes(c.info.bytes), c.freshness.label())).unwrap_or_else(|| NA.into());
            rows.push(table_cells(vec![text(format!("Prepare Clade: {name}")), muted(phase, app), bar(progress, app), text(time), text(out), muted(key, app)], &widths));
            let comp = doc.composed.as_ref();
            rows.push(table_cells(
                vec![
                    text(format!("Compose: {name}")),
                    muted(comp.map(|c| format!("composed file {}", c.freshness.label())).unwrap_or_else(|| "no composed file yet".into()), app),
                    bar(comp.map(|_| 1.0), app),
                    text(NA.into()),
                    text(comp.map(|c| bytes(c.info.bytes)).unwrap_or_else(|| NA.into())),
                    muted("cache".into(), app),
                ],
                &widths,
            ));
            rows.push(table_cells(vec![text(format!("Impostor atlas: {name}")), muted("not rebaked: baking from the Clade is not built (D18)".into(), app), bar(None, app), text(NA.into()), text(NA.into()), muted("stale".into(), app)], &widths));
            let waiting = job.as_ref().map_or(0, |j| j.waiting);
            rows.push(table_cells(vec![muted("Queue".into(), app), muted(if waiting == 0 { "preparation thread idle".into() } else { "preparation thread busy".into() }, app), div().into_any_element(), text(NA.into()), text(format!("{waiting} waiting")), div().into_any_element()], &widths));
        }
        let mut out = v_flex().w_full().child(head);
        for (i, r) in rows.into_iter().enumerate() {
            out = out.child(r.when(i % 2 == 1, |d| d.bg(theme.list_even)));
        }
        out.into_any_element()
    }

    /// The Impostors page: the project's `impostors` settings as they are now. Read here, edited in Project Settings.
    pub(crate) fn impostors_panel(&mut self, cx: &mut Context<Self>) -> AnyElement {
        use engine_state::settings::{global_config, ConfigValue, NS_PROJECT};
        use helio_settings::Kind;
        let mut out = v_flex().child(self.search_box(cx)).child(div().px_2().pt_2().child(summary_value("The project's mesh impostor settings (read-only here: the Clade hands over to an impostor at Switch pixels). Edit them in Project Settings > Mesh Impostors.", cx)));
        let mut page = "";
        for s in helio_pass_impostor::IMPOSTORS.settings.iter().filter(|s| matches!(s.kind, Kind::Toggle | Kind::Number { .. } | Kind::Integer { .. })) {
            if !self.settings_query.is_empty() && !s.label.to_lowercase().contains(&self.settings_query) && !s.page.to_lowercase().contains(&self.settings_query) {
                continue;
            }
            if s.page != page {
                page = s.page;
                out = out.child(section(page, cx));
            }
            let value = match global_config().get(NS_PROJECT, "impostors", s.key) {
                Ok(ConfigValue::Bool(b)) => (if b { "on" } else { "off" }).to_string(),
                Ok(ConfigValue::Int(i)) => i.to_string(),
                Ok(ConfigValue::Float(f)) => format!("{f}"),
                _ => NA.to_string(),
            };
            out = out.child(fields_table(&[(s.label.to_string(), value)], cx));
        }
        out.into_any_element()
    }
}

impl CladeEditor {
    /// The Clade report panel.
    pub(crate) fn report_panel(&mut self, cx: &mut Context<Self>) -> AnyElement {
        self.clade_report_view(cx)
    }
}

/// A floating group over the viewport: the engine's own look for the level editor's floating toolbars.
fn floating(cx: &App) -> Div {
    let t = cx.theme();
    h_flex().gap_0p5().items_center().px_1().h(px(30.0)).rounded_md().border_1().border_color(t.border).bg(t.background.opacity(0.88))
}

#[cfg(feature = "preview")]
impl CladeEditor {
    /// What floats over the viewport in the mockup: the tool group (top left), the debug view and pose (top right),
    /// and the distance, level and thinning bar (bottom). Every control works or is disabled with its reason.
    pub(crate) fn viewport_chrome(&mut self, cx: &mut Context<Self>) -> Vec<AnyElement> {
        use crate::debug::Forced;
        use ui::button::{Button, ButtonVariants as _};
        use ui::popup_menu::PopupMenuExt as _;
        use ui::{Disableable as _, IconName, Selectable as _, Sizable as _};
        let theme = cx.theme().clone();
        let can = self.can_edit();
        let has = can && self.selected_placement().is_some();
        let no: &'static str = if can { "Select a placement in the Plant tree first" } else { "This plant has no source to edit" };

        // Tool group.
        let tool = |id: &'static str, icon: IconName, tip: &'static str, on: bool, enabled: bool, why: &'static str, cx: &mut Context<Self>, f: Option<fn(&mut Self, &mut Context<Self>)>| {
            let b = Button::new(id).icon(icon).xsmall().ghost().selected(on).disabled(!enabled);
            match (enabled, f) {
                (true, Some(f)) => b.tooltip(tip).on_click(cx.listener(move |this, _, _, cx| f(this, cx))),
                (true, None) => b.tooltip(tip),
                _ => b.tooltip(why),
            }
        };
        let tools = floating(cx)
            .child(tool("clade-tool-select", IconName::PcMouse, "Select: click a placement in the Plant tree; the gizmo stands on it", !has, true, "", cx, None))
            .child(tool("clade-tool-move", IconName::Maximize, "Move: drag the gizmo's axes in the viewport, or use the Edit panel", has, has, no, cx, None))
            .child(tool("clade-tool-rotate", IconName::Refresh, "Rotate", false, false, "No rotate gizmo yet: the Edit panel's Turn buttons rotate the selection", cx, None))
            .child(tool("clade-tool-scale", IconName::Square, "Scale", false, false, "No scale gizmo yet: the Edit panel's Scale buttons resize the selection", cx, None))
            .child(div().w(px(1.0)).h(px(16.0)).mx_0p5().bg(theme.border))
            .child(tool("clade-tool-add", IconName::Plus, "Add a copy of the selected placement", false, has, no, cx, Some(|t, cx| t.add_copy(cx))))
            .child(tool("clade-tool-delete", IconName::Trash, "Delete the selected placement", false, has, no, cx, Some(|t, cx| t.delete_selected(cx))))
            .child(tool("clade-tool-pick", IconName::Circle, "Pick a tube to attach to", false, false, "Attaching along a branch needs the tube picker, which is not built", cx, None))
            .child(div().w(px(1.0)).h(px(16.0)).mx_0p5().bg(theme.border))
            .child(Button::new("clade-space").label("Local").xsmall().ghost().disabled(true).tooltip("The gizmo moves along the world axes; local space comes with the rotate gizmo"))
            .child({
                let step = self.step;
                Button::new("clade-snap").label(if step < 1.0 { format!("{} cm", step * 100.0) } else { format!("{step} m") }).xsmall().ghost().tooltip("Move step of the Edit panel's buttons: click for the next").on_click(cx.listener(move |this, _, _, cx| {
                    let i = crate::editing::STEPS.iter().position(|s| (s - step).abs() < 1e-6).map_or(0, |i| (i + 1) % crate::editing::STEPS.len());
                    this.step = crate::editing::STEPS[i];
                    cx.notify();
                }))
            });
        let tools = div().absolute().top(px(8.0)).left(px(8.0)).child(tools).into_any_element();

        // Top right: the debug view dropdown, pose, icons.
        let current = self.preview.as_ref().map_or(0, |p| p.read(cx).debug_view());
        let label = crate::debug::VIEWS.iter().find(|v| v.id.unwrap_or(0) == current).map_or("Shaded", |v| v.name);
        let preview = self.preview.clone();
        let debug = Button::new("clade-debug-menu").label(label).dropdown_caret(true).xsmall().ghost().popup_menu(move |menu, _, _| {
            let mut menu = menu;
            for (i, v) in crate::debug::VIEWS.iter().enumerate().filter(|(_, v)| v.shown) {
                let usable = i == 0 || v.id.is_some();
                let id = v.id.unwrap_or(0);
                let name = if usable { v.name.to_string() } else { format!("{} (not available: {})", v.name, v.needs.unwrap_or("not built")) };
                let preview = preview.clone();
                menu = menu.menu_handler_with_icon_and_disabled(name, if id == current { IconName::Check } else { IconName::Circle }, !usable, move |_, cx| {
                    if let Some(p) = &preview {
                        p.update(cx, |p, cx| p.set_debug(id, cx));
                    }
                });
            }
            menu
        });
        let top_right = floating(cx)
            .child(debug)
            .child(div().w(px(1.0)).h(px(16.0)).mx_0p5().bg(theme.border))
            .child(Button::new("clade-pose").label("Pose  --").xsmall().ghost().disabled(true).tooltip("Poses (wind, season) are not built: the plant stands in its cooked rest pose"))
            .child(Button::new("clade-shot").icon(IconName::Camera).xsmall().ghost().disabled(true).tooltip("Screenshots: use the editor's High res screenshot tool"))
            .child(Button::new("clade-light").icon(IconName::Sun).xsmall().ghost().disabled(true).tooltip("The preview's sun is fixed"))
            .child(Button::new("clade-grid").icon(IconName::LayoutDashboard).xsmall().ghost().disabled(true).tooltip("The ground slab is the preview's only reference"));
        let top_right = div().absolute().top(px(8.0)).right(px(8.0)).child(top_right).into_any_element();

        // Bottom bar: distance stops, level chips, thinning.
        let distance = self.view.distance;
        let levels = self.summary_at(distance).map_or(4, |s| s.per_level.iter().rposition(|l| l.0 > 0).map_or(1, |i| i + 1));
        let stops = h_flex().gap_0p5().items_center().children(crate::distance::DISTANCES.iter().map(|&d| {
            let on = (distance - d).abs() < 0.01;
            div()
                .id(SharedString::from(format!("clade-stop-{d}")))
                .w(px(14.0))
                .h(px(14.0))
                .rounded_full()
                .cursor_pointer()
                .bg(if on { theme.primary } else { theme.border })
                .tooltip(move |window, cx| ui::tooltip::Tooltip::new(format!("{d} m from the crown's axis")).build(window, cx))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.view.distance = d;
                    cx.notify();
                }))
        }));
        let chip = |id: String, text: String, value: Forced, enabled: bool, cx: &mut Context<Self>| {
            let on = self.forced == value;
            let b = Button::new(SharedString::from(id)).label(text).xsmall().ghost().selected(on).disabled(!enabled);
            if enabled { b.tooltip("Draw this level of every piece, whatever its error").on_click(cx.listener(move |this, _, _, cx| this.set_forced(value, cx))) } else { b.tooltip("This plant is cooked with fewer levels") }
        };
        let mut level_row = h_flex().gap_0p5().items_center().child(chip("clade-force-auto".into(), "Auto".into(), Forced::Auto, true, cx));
        for l in 0..8u8 {
            level_row = level_row.child(chip(format!("clade-force-{l}"), l.to_string(), Forced::Level(l), usize::from(l) < levels, cx));
        }
        let thinning_on = self.forced != Forced::NoThinning;
        let thinning = Button::new("clade-thinning").label(if thinning_on { "Thinning  on" } else { "Thinning  off" }).xsmall().ghost().selected(thinning_on).tooltip("Off draws every leaf and twig at the chosen level, none thinned out (session settings)").on_click(cx.listener(move |this, _, _, cx| this.set_forced(if thinning_on { Forced::NoThinning } else { Forced::Auto }, cx)));
        let bar = floating(cx)
            .h(px(32.0))
            .gap_3()
            .px_2()
            .child(div().text_xs().text_color(theme.muted_foreground).child("Distance"))
            .child(stops)
            .child(div().text_xs().child(format!("{distance} m")))
            .child(div().w(px(1.0)).h(px(16.0)).bg(theme.border))
            .child(div().text_xs().text_color(theme.muted_foreground).child("Level"))
            .child(level_row)
            .child(div().w(px(1.0)).h(px(16.0)).bg(theme.border))
            .child(thinning);
        let bar = div().absolute().bottom(px(8.0)).left_0().right_0().flex().justify_center().child(bar).into_any_element();
        vec![tools, top_right, bar]
    }

    /// The line under the viewport: the selection and edits on the left, the view and tool on the right.
    pub(crate) fn viewport_status(&self, cx: &mut Context<Self>) -> AnyElement {
        let theme = cx.theme().clone();
        let selection = match self.selected_placement() {
            Some((i, proto, _)) => format!("Selected: placement #{i} (P{proto})"),
            None => "Nothing selected".to_string(),
        };
        let note = self.preview.as_ref().and_then(|p| p.read(cx).note().map(str::to_string));
        h_flex()
            .w_full()
            .h(px(22.0))
            .px_2()
            .gap_4()
            .items_center()
            .text_xs()
            .text_color(theme.muted_foreground)
            .bg(theme.sidebar)
            .border_t_1()
            .border_color(theme.border)
            .child(selection)
            .child(format!("Edits: {}", self.history.len()))
            .child(div().flex_1().min_w_0().overflow_hidden().when_some(note, |d, n| d.text_color(theme.warning).child(n)))
            .child("Perspective")
            .child(format!("fov {}", 60))
            .child(format!("Tool: {}", if self.selected_placement().is_some() { "Move" } else { "Select" }))
            .into_any_element()
    }
}

/// Wipe, the split compare. One interactive preview (the Clade, B) and a second, passive one (the classic mesh
/// with its impostors, A) draw the same plant from the same camera; A is clipped to the left of a draggable divider
/// and laid over B. The camera is the leader's: it queues each camera into A's mailbox, and forwards the tab and dock
/// visibility to A's runtime, so A never takes input and never draws while the editor is hidden. The cost is a second
/// private renderer for as long as Wipe is on (it is dropped when Wipe ends); drawing both layers in one renderer
/// would need a per-layer scissor in the passes, which no pass has.
#[cfg(feature = "preview")]
pub(crate) struct WipeState {
    pub ghost: Entity<crate::preview::PlantPreview>,
    /// Where the divider stands, 0..1 of the viewport's width.
    pub split: f32,
    pub dragging: bool,
    bounds: std::rc::Rc<std::cell::Cell<Bounds<Pixels>>>,
}

#[cfg(feature = "preview")]
impl WipeState {
    pub fn new(ghost: Entity<crate::preview::PlantPreview>) -> Self {
        Self { ghost, split: 0.5, dragging: false, bounds: Default::default() }
    }
}

#[cfg(feature = "preview")]
impl CladeEditor {
    /// The viewport: the Clade preview alone, or with the classic half and the divider over it while Wipe is on.
    pub(crate) fn wipe_view(&mut self, clade: Entity<crate::preview::PlantPreview>, cx: &mut Context<Self>) -> AnyElement {
        let Some(w) = &self.wipe else { return clade.into_any_element() };
        let theme = cx.theme().clone();
        let split = w.split.clamp(0.05, 0.95);
        let bounds = w.bounds.clone();
        let cell = bounds.clone();
        let ghost = w.ghost.clone();
        let dragging = w.dragging;
        let handle = div()
            .id("clade-wipe-divider")
            .absolute()
            .top_0()
            .bottom_0()
            .left(relative(split))
            .ml(px(-6.0))
            .w(px(12.0))
            .flex()
            .justify_center()
            .items_center()
            .cursor_col_resize()
            .occlude()
            .on_mouse_down(MouseButton::Left, cx.listener(|this, _, _, cx| {
                if let Some(w) = this.wipe.as_mut() {
                    w.dragging = true;
                }
                cx.notify();
            }))
            .child(div().absolute().top_0().bottom_0().w(px(2.0)).bg(if dragging { theme.primary } else { theme.foreground.opacity(0.8) }))
            .child(
                div()
                    .size(px(22.0))
                    .rounded_full()
                    .bg(theme.background)
                    .border_1()
                    .border_color(theme.foreground.opacity(0.8))
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_xs()
                    .child("<>"),
            )
            .tooltip(|window, cx| ui::tooltip::Tooltip::new("Drag to compare: classic mesh on the left, Clade on the right").build(window, cx));
        div()
            .size_full()
            .relative()
            .on_mouse_move(cx.listener(|this, e: &MouseMoveEvent, _, cx| {
                if let Some(w) = this.wipe.as_mut().filter(|w| w.dragging) {
                    let b = w.bounds.get();
                    let width = f32::from(b.size.width).max(1.0);
                    w.split = (f32::from(e.position.x - b.origin.x) / width).clamp(0.05, 0.95);
                    cx.notify();
                }
            }))
            .on_mouse_up(MouseButton::Left, cx.listener(|this, _, _, cx| {
                if let Some(w) = this.wipe.as_mut() {
                    w.dragging = false;
                }
                cx.notify();
            }))
            .on_mouse_up_out(MouseButton::Left, cx.listener(|this, _, _, cx| {
                if let Some(w) = this.wipe.as_mut() {
                    w.dragging = false;
                }
            }))
            .child(clade)
            .child(div().absolute().top_0().left_0().bottom_0().w(relative(split)).overflow_hidden().child(div().h_full().flex_none().w(relative(1.0 / split)).child(ghost)))
            .child(gpui::canvas(move |b, _, _| cell.set(b), |_, _, _, _| {}).absolute().size_full())
            .child(handle)
            .into_any_element()
    }

    /// The two labels over the halves while Wipe is on.
    pub(crate) fn wipe_labels(&self, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let Some(w) = &self.wipe else { return Vec::new() };
        let theme = cx.theme().clone();
        let split = w.split.clamp(0.05, 0.95);
        let mesh = self.doc().and_then(|d| std::path::Path::new(&crate::preview::mesh_beside(&d.shown(&d.path))).file_name().map(|n| n.to_string_lossy().into_owned())).unwrap_or_default();
        let pill = |text: String| div().px_2().py_0p5().rounded_md().border_1().border_color(theme.border).bg(theme.background.opacity(0.88)).text_xs().child(text);
        vec![
            div().absolute().top(px(44.0)).left(px(8.0)).max_w(relative(split)).overflow_hidden().child(pill(format!("A - Classic {mesh}"))).into_any_element(),
            div().absolute().top(px(44.0)).right(px(8.0)).child(pill(format!("B - Clade level error {:.2} px", self.tuning.pixel_error))).into_any_element(),
        ]
    }
}
