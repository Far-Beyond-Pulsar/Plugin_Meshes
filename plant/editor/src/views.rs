//! The content of the editor's panels: the plant tree, the materials, the selection's
//! properties, the stats and the cook's state. Every value comes from
//! [`crate::document::Document`].
//!
//! Built only from the engine's shared pieces, so the editor reads like the other panels: rows
//! and values from `pulsar_reflection::prims::style` (the properties panel's and SceneDB
//! Inspector's look), banners from `ui::alert`, colours from the theme. No styling of its own.

use crate::distance::{why, DISTANCES};
use crate::document::{Field, Node, Row, SECTION};
use ui::button::{Button, ButtonVariants as _};
use crate::dock::Kind;
use crate::editor::{CladeEditor, JobText as _, Load};
use gpui::{prelude::FluentBuilder as _, *};
use pulsar_reflection::prims::style::{chevron, color_swatch, heading, mono, property_row, summary_value, table_row, INDENT, MONO, ROW_HEIGHT};
use ui::alert::Alert;
use ui::input::TextInput;
use ui::{Disableable as _, Sizable as _};
use ui::{h_flex, v_flex, ActiveTheme as _, Icon, IconName};

impl CladeEditor {
    /// What one panel shows.
    pub(crate) fn panel_body(&mut self, kind: Kind, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let theme = cx.theme().clone();
        let Load::Ready(_) = &self.load else {
            let app: &App = cx;
            return v_flex().size_full().p_2().bg(theme.sidebar).child(summary_value("Reading the plant's files...", app)).into_any_element();
        };
        if matches!(kind, Kind::Levels | Kind::Gate | Kind::Report) {
            self.ensure_summaries();
        }
        if kind == Kind::Properties {
            self.sync_position_inputs(window, cx);
        }
        // A plant whose files did not read has nothing to show in the document panels: say so, and where to look.
        if let Some(doc) = self.doc() {
            if doc.source.is_none() && doc.cooked.is_none() && !matches!(kind, Kind::Cook | Kind::Log | Kind::Species | Kind::Settings | Kind::Impostors | Kind::UsedBy | Kind::Preview) {
                let app: &App = cx;
                let msg = doc.problems.first().cloned().unwrap_or_else(|| "neither a source nor a cooked file could be read".to_string());
                return v_flex().size_full().p_2().gap_1().bg(theme.sidebar).child(Alert::error(SharedString::from(format!("clade-empty-{}", kind.title())), format!("Nothing to show: {msg}"))).child(summary_value("The Cook panel lists each file and why it did not read.", app)).into_any_element();
            }
        }
        let body = match kind {
            Kind::Plant => return self.tree(cx),
            Kind::Materials => self.materials(cx),
            Kind::Properties => {
                let fields = self.doc().map(|d| d.properties(self.selected)).unwrap_or_default();
                let editable = self.selected_placement().is_some() && self.can_edit();
                let boxes = editable.then(|| self.position_boxes(cx));
                v_flex().when_some(boxes, |d, b| d.child(b)).child(fields_table(&fields, cx)).into_any_element()
            }
            Kind::Stats => {
                let sections = self.doc().map(|d| d.stats()).unwrap_or_default();
                let app: &App = cx;
                v_flex().children(sections.iter().map(|(title, fields)| v_flex().child(section(title, app)).child(fields_table(fields, app)))).into_any_element()
            }
            Kind::Cook => self.cook(cx),
            Kind::Levels => self.levels(cx),
            Kind::Gate => self.gate_panel(cx),
            Kind::Edit => self.edit_panel(cx),
            Kind::Settings => self.settings_panel(cx),
            Kind::Species => self.species_panel(cx),
            Kind::Preview => return self.preview_body(cx),
            Kind::Report => self.report_panel(cx),
            Kind::UsedBy => self.used_by_panel(cx),
            Kind::Log => self.log_panel(cx),
            Kind::Impostors => self.impostors_panel(cx),
        };
        let at = Kind::ALL.iter().position(|k| *k == kind).unwrap_or(0);
        let (handle, state) = &self.scrolls[at];
        div()
            .relative()
            .size_full()
            .bg(theme.sidebar)
            .child(div().id(kind.title()).size_full().overflow_y_scroll().track_scroll(handle).child(body))
            .child(div().absolute().top_0().left_0().right_0().bottom_0().child(ui::scroll::Scrollbar::vertical(state, handle)))
            .into_any_element()
    }

    fn tree(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let theme = cx.theme().clone();
        let count = self.rows.len();
        let searching = !self.query.trim().is_empty();
        let (name, placements) = self.doc().map(|d| (d.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(), d.placements().len() as u64)).unwrap_or_default();
        let can = self.can_edit();
        let has = can && self.selected_placement().is_some();
        let counts = h_flex()
            .w_full()
            .px_2()
            .py_1p5()
            .gap_2()
            .items_center()
            .border_b_1()
            .border_color(theme.border)
            .child(div().text_sm().font_weight(FontWeight::SEMIBOLD).child(name.clone()))
            .child(div().px_1p5().rounded_md().bg(theme.secondary).text_xs().text_color(theme.muted_foreground).child(format!("{} placements", crate::document::group(placements))))
            .child(div().flex_1())
            .child(Button::new("clade-tree-add").icon(IconName::Plus).xsmall().ghost().disabled(!has).tooltip(if has { "Add a copy of the selected placement" } else if can { "Select a placement first" } else { "This plant has no source to edit" }).on_click(cx.listener(|this, _, _, cx| this.add_copy(cx))))
            .child(Button::new("clade-tree-delete").icon(IconName::Trash).xsmall().ghost().disabled(!has).tooltip(if has { "Delete the selected placement" } else if can { "Select a placement first" } else { "This plant has no source to edit" }).on_click(cx.listener(|this, _, _, cx| this.delete_selected(cx))));
        let edit_count = self.history.len();
        let header = h_flex().w_full().px_2().py_1().border_b_1().border_color(theme.border).child(div().flex_1().min_w_0().child(TextInput::new(&self.filter).small()));
        let footer = h_flex().w_full().px_2().py_1().gap_2().items_center().border_t_1().border_color(theme.border).text_xs().child(Icon::new(IconName::Folder).xsmall().text_color(theme.muted_foreground)).child(format!("{name}.plantedit")).child(div().flex_1()).child(div().text_color(if edit_count > 0 { theme.warning } else { theme.muted_foreground }).child(format!("{edit_count} edit{}", if edit_count == 1 { "" } else { "s" })));
        let empty = (searching && count == 0).then(|| {
            let app: &App = cx;
            div().px_3().py_2().child(summary_value(format!("Nothing matches \"{}\".", self.query.trim()), app))
        });
        v_flex()
            .size_full()
            .bg(theme.sidebar)
            .child(counts)
            .child(header)
            .when_some(empty, |d, e| d.child(e))
            .child(
                div().relative().flex_1().min_h_0().w_full().child(
                uniform_list(
                    "clade-plant-tree",
                    count,
                    cx.processor(|this, range: std::ops::Range<usize>, _window, cx| {
                        range.filter_map(|i| this.rows.get(i).cloned().map(|row| (i, row))).map(|(i, row)| this.tree_row(i, row, cx)).collect::<Vec<_>>()
                    }),
                )
                .track_scroll(&self.tree_scroll)
                .size_full(),
                )
                .child(div().absolute().top_0().left_0().right_0().bottom_0().child(ui::scroll::Scrollbar::uniform_scroll(&self.tree_scrollbar, &self.tree_scroll))),
            )
            .child(footer)
            .into_any_element()
    }

    fn tree_row(&self, index: usize, row: Row, cx: &mut Context<Self>) -> AnyElement {
        let theme = cx.theme().clone();
        let selected = row.node == self.selected;
        let (node, expandable) = (row.node, row.expandable);
        let open = self.open.contains(&node);
        let app: &App = cx;
        // The eye of a prototype row: hides its placements in the preview. Without the viewport in
        // this build it is disabled, and says why.
        let eye = if let Node::Prototype(p) = node {
            let hidden = self.hidden.contains(&p);
            let live = cfg!(feature = "preview");
            Some(
                Button::new(SharedString::from(format!("clade-eye-{p}")))
                    .icon(if hidden { IconName::EyeOff } else { IconName::Eye })
                    .xsmall()
                    .ghost()
                    .disabled(!live)
                    .tooltip(if !live { "Needs the preview viewport (not built into this editor yet)" } else if hidden { "Show this prototype in the preview" } else { "Hide this prototype in the preview" })
                    .on_click(cx.listener(move |this, _, _, cx| this.toggle_hidden(p, cx))),
            )
        } else {
            None
        };
        let marker = div().flex_none().w(px(INDENT)).when(expandable, |d| d.child(chevron(open, app)));
        // A refused level is muted, as a value with nothing to show is.
        let label_color = if row.dimmed { theme.muted_foreground } else { theme.foreground };
        let line = h_flex()
            .id(SharedString::from(format!("clade-row-{node:?}")))
            .w_full()
            .h(px(ROW_HEIGHT))
            .pl(px(4.0 + INDENT * row.depth as f32))
            .pr_2()
            .gap_1()
            .items_center()
            .text_xs()
            .child(marker)
            .child(Icon::new(node_icon(node)).xsmall().text_color(theme.muted_foreground))
            .child(div().flex_none().text_color(label_color).child(row.label))
            .child(div().flex_1().min_w_0().child(summary_value(row.detail, app)))
            .when(matches!(node, Node::Placement(i) if self.edited.contains(&i)), |d| {
                let added = matches!(node, Node::Placement(i) if i >= self.added_from);
                d.child(div().flex_none().text_xs().text_color(if added { theme.success } else { theme.warning }).child(if added { "added" } else { "moved" }))
            })
            .when_some(eye, |d, b| d.child(b))
            .on_click(cx.listener(move |this, _, window, cx| {
                window.focus(&this.focus, cx);
                this.click(node, expandable, cx)
            }));
        let line = table_row(line, index % 2 == 1, cx);
        if selected { line.bg(theme.list_active).into_any_element() } else { line.into_any_element() }
    }

    fn materials(&self, cx: &mut Context<Self>) -> AnyElement {
        let theme = cx.theme().clone();
        let Some(doc) = self.doc() else { return div().into_any_element() };
        if doc.materials().is_empty() {
            let app: &App = cx;
            return div().px_2().py_2().child(summary_value("This plant has no materials.", app)).into_any_element();
        }
        let rows: Vec<AnyElement> = doc
            .materials()
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let node = Node::Material(i as u32);
                // The material's own base colour (linear, shown as sRGB), the inspector's swatch.
                let c = m.base_color.map(|v| v.clamp(0.0, 1.0).powf(1.0 / 2.2));
                let swatch: Hsla = Rgba { r: c[0], g: c[1], b: c[2], a: 1.0 }.into();
                let app: &App = cx;
                let role = match m.role {
                    helio_clade_format::source::MaterialRole::Solid => "solid",
                    helio_clade_format::source::MaterialRole::Foliage => "foliage",
                };
                let line = h_flex()
                    .id(SharedString::from(format!("clade-material-{i}")))
                    .w_full()
                    .px_2()
                    .child(property_row(&m.name, h_flex().gap_2().items_center().child(color_swatch(swatch, app)).child(mono().child(role)), app))
                    .on_click(cx.listener(move |this, _, _, cx| this.click(node, false, cx)));
                let line = table_row(line, i % 2 == 1, cx);
                if self.selected == node { line.bg(theme.list_active).into_any_element() } else { line.into_any_element() }
            })
            .collect();
        let can = self.can_edit();
        let (undo, redo) = (!self.materials_undo.is_empty(), !self.materials_redo.is_empty());
        let bar = h_flex()
            .gap_1()
            .px_2()
            .py_1()
            .child(Button::new("clade-mat-undo").icon(IconName::Undo).xsmall().ghost().disabled(!undo).tooltip(if undo { "Undo the last material change" } else { "No material change to undo" }).on_click(cx.listener(|this, _, _, cx| this.undo_materials(cx))))
            .child(Button::new("clade-mat-redo").icon(IconName::Redo).xsmall().ghost().disabled(!redo).tooltip(if redo { "Redo" } else { "No material change to redo" }).on_click(cx.listener(|this, _, _, cx| this.redo_materials(cx))));
        let app: &App = cx;
        let note = div().px_2().pb_1().child(summary_value(if can { "Overrides are saved in the .plantedit and applied by the cook (a recook). Blank: the source's own value." } else { "Read-only: this plant has no source to put an edit layer beside." }, app));
        // The selected material's override rows: role, alpha cutoff, two-sided, and the section (disabled).
        let detail = match self.selected {
            Node::Material(i) if doc.materials().get(i as usize).is_some() => Some(self.material_rows(i, cx)),
            _ => None,
        };
        v_flex().child(bar).child(note).children(rows).when_some(detail, |d, r| d.child(r)).into_any_element()
    }

    /// The override rows of material `i`: each shows the source's value and the override, with a control that
    /// changes it and one that puts it back. `section` is stored by the cook but read at compose time, which is
    /// not built: its row is disabled and says so.
    fn material_rows(&self, i: u32, cx: &mut Context<Self>) -> AnyElement {
        use crate::overrides::Role;
        let Some(src) = self.doc().and_then(|d| d.materials().get(i as usize).cloned()) else { return div().into_any_element() };
        let o = self.material_override(i);
        let can = self.can_edit();
        let app: &App = cx;
        let none_why = "Read-only: no source to put an edit layer beside";
        let role_now = o.role.map_or(src.role == helio_clade_format::source::MaterialRole::Foliage, |r| r == Role::Foliage);
        let role_text = format!("{}{}", if role_now { "foliage" } else { "solid" }, if o.role.is_some() { " (override)" } else { "" });
        let alpha_text = match (o.alpha_cutoff, src.alpha_cutoff) {
            (Some(a), _) => format!("{a:.2} (override)"),
            (None, Some(a)) => format!("{a:.2}"),
            (None, None) => "none".to_string(),
        };
        let two_text = format!("{}{}", if o.two_sided.unwrap_or(src.two_sided) { "yes" } else { "no" }, if o.two_sided.is_some() { " (override)" } else { "" });
        let base_alpha = o.alpha_cutoff.or(src.alpha_cutoff).unwrap_or(0.5);
        let row = |label: &str, value: String, controls: Vec<Button>| {
            h_flex().w_full().px_2().gap_1().items_center().child(div().w(px(110.0)).text_xs().child(label.to_string())).child(div().flex_1().min_w_0().child(mono().child(value))).children(controls)
        };
        let step = |id: &'static str, icon: IconName, tip: &'static str, enabled: bool, why: &'static str| Button::new(SharedString::from(format!("clade-mat{i}-{id}"))).icon(icon).xsmall().ghost().disabled(!enabled).tooltip(if enabled { tip } else { why });
        let src_role_foliage = src.role == helio_clade_format::source::MaterialRole::Foliage;
        let rows = v_flex()
            .child(section(&format!("Overrides: {}", src.name), app))
            .child(row(
                "Role",
                role_text,
                vec![
                    step("role", IconName::Shuffle, "Switch between solid and foliage", can, none_why).on_click(cx.listener(move |this, _, _, cx| this.edit_material(i, |m| m.role = Some(if role_now { Role::Solid } else { Role::Foliage }), cx))),
                    step("role-reset", IconName::Close, "Back to the source's role", can && o.role.is_some(), "Already the source's role").on_click(cx.listener(move |this, _, _, cx| this.edit_material(i, |m| m.role = None, cx))),
                ],
            ))
            .child(row(
                "Alpha cutoff",
                alpha_text,
                vec![
                    step("alpha-down", IconName::Minus, "Lower the cutoff by 0.05", can && base_alpha > 0.05, "At the lowest cutoff").on_click(cx.listener(move |this, _, _, cx| this.edit_material(i, |m| m.alpha_cutoff = Some(((base_alpha - 0.05) * 100.0).round() / 100.0), cx))),
                    step("alpha-up", IconName::Plus, "Raise the cutoff by 0.05", can && base_alpha < 0.95, "At the highest cutoff").on_click(cx.listener(move |this, _, _, cx| this.edit_material(i, |m| m.alpha_cutoff = Some(((base_alpha + 0.05) * 100.0).round() / 100.0), cx))),
                    step("alpha-reset", IconName::Close, "Back to the source's cutoff", can && o.alpha_cutoff.is_some(), "Already the source's cutoff").on_click(cx.listener(move |this, _, _, cx| this.edit_material(i, |m| m.alpha_cutoff = None, cx))),
                ],
            ))
            .child(row(
                "Two-sided",
                two_text,
                vec![
                    step("two", IconName::Shuffle, "Toggle two-sided", can, none_why).on_click(cx.listener(move |this, _, _, cx| {
                        let now = this.material_override(i).two_sided.unwrap_or(this.doc().and_then(|d| d.materials().get(i as usize).map(|m| m.two_sided)).unwrap_or(false));
                        this.edit_material(i, |m| m.two_sided = Some(!now), cx)
                    })),
                    step("two-reset", IconName::Close, "Back to the source's value", can && o.two_sided.is_some(), "Already the source's value").on_click(cx.listener(move |this, _, _, cx| this.edit_material(i, |m| m.two_sided = None, cx))),
                ],
            ))
            .child(row(
                "Section (applies on reload, reopen the plant)",
                o.section.map_or("the source's".to_string(), |s| s.to_string()),
                vec![
                    step("section-down", IconName::Minus, "The previous mesh section", can && o.section.is_some_and(|s| s > 0), "Already the first section, or the source's own").on_click(cx.listener(move |this, _, _, cx| this.edit_material(i, |m| m.section = m.section.map(|s| s.saturating_sub(1)), cx))),
                    step("section-up", IconName::Plus, "The next mesh section: read when the plant's holder is made, so it applies on reload (reopen the plant)", can, none_why).on_click(cx.listener(move |this, _, _, cx| this.edit_material(i, |m| m.section = Some(m.section.map_or(0, |s| s + 1)), cx))),
                    step("section-reset", IconName::Close, "Back to the source's section", can && o.section.is_some(), "Already the source's section").on_click(cx.listener(move |this, _, _, cx| this.edit_material(i, |m| m.section = None, cx))),
                ],
            ))
            .child(div().px_2().pb_1().child(summary_value(if src_role_foliage { "Source role: foliage (cards and thinning apply)." } else { "Source role: solid." }, app)));
        rows.into_any_element()
    }

    /// The Levels panel: what the cooked levels do at a distance, from the same decision the GPU
    /// makes (`distance`), and why the selected piece is at its level.
    fn levels(&self, cx: &mut Context<Self>) -> AnyElement {
        let Some(doc) = self.doc() else { return div().into_any_element() };
        let view = self.view;
        let t = self.tuning;
        let chips = h_flex().gap_1().flex_wrap().px_2().py_1().children(DISTANCES.iter().map(|&d| {
            let on = (view.distance - d).abs() < 0.01;
            let b = Button::new(SharedString::from(format!("clade-distance-{d}"))).label(format!("{d} m")).xsmall();
            let b = if on { b.primary() } else { b.ghost() };
            b.on_click(cx.listener(move |this, _, _, cx| {
                this.view.distance = d;
                cx.notify();
            }))
        }));
        let app: &App = cx;
        let mut out = v_flex().child(section("Distance", app)).child(chips).child(div().px_2().pb_1().child(summary_value(
            format!("{} m from the crown's axis, eye 1.7 m, {:.0} degrees, {:.0} px high, the Settings panel's values (pixel error {}, part size {} px)", view.distance, view.fov_degrees, view.height_px, t.pixel_error, t.min_part_px),
            app,
        )));
        match self.summary_at(view.distance).cloned() {
            None => {
                out = out.child(div().px_2().py_2().child(summary_value("Nothing to decide: there is no cooked file for these placements (cook the plant, or it does not match its source).", app)));
            }
            Some(s) => {
                let n = |v: u64| crate::document::group(v);
                let rows: Vec<Field> = vec![
                    ("Placements".into(), n(s.placements as u64)),
                    ("Pieces drawn".into(), format!("{} of {} ({} thinned out)", n(s.drawn), n(s.pieces), n(s.thinned()))),
                    ("Triangles drawn".into(), format!("{} of {} at level 0 ({:.1}%)", n(s.triangles), n(s.full_triangles), s.share() * 100.0)),
                ];
                out = out.child(section("The whole plant", app)).child(fields_table(&rows, app)).child(section("Triangles per level", app)).child(level_bars(&s.per_level, "pc", cx));
                if let Some((placement, piece)) = doc.explain_target(self.selected) {
                    if let Some(w) = why(doc, &view, &t, placement, piece) {
                        out = out.child(section(&format!("Why: placement #{placement}, piece {piece}"), app)).child(fields_table(&w.lines, app));
                    }
                } else {
                    out = out.child(div().px_2().py_2().child(summary_value("Select a piece, a level or a placement in the Plant tree to see why it is drawn as it is.", app)));
                }
            }
        }
        out.into_any_element()
    }

    /// The "Why this level" card over the viewport: what the selected piece or placement is drawn as at the
    /// Levels panel's distance, from the same decision (`distance::why`). None with nothing to explain.
    pub(crate) fn why_overlay(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let doc = self.doc()?;
        let (placement, piece) = doc.explain_target(self.selected)?;
        if self.why_dismissed == Some((placement, piece)) {
            return None;
        }
        let w = why(doc, &self.view, &self.tuning, placement, piece)?;
        let theme = cx.theme().clone();
        let proto = doc.placements().get(placement).map(|p| p.0)?;
        let kind = doc
            .cooked
            .as_ref()
            .and_then(|c| c.plant.prototypes.get(proto as usize).and_then(|p| p.pieces.get(piece)).and_then(|p| c.pieces.get(p.mesh as usize)))
            .map_or("--".to_string(), |i| format!("{:?}", i.kind).to_lowercase());
        let row = |key: &str, from: &str| -> (String, String) {
            (key.to_string(), w.lines.iter().find(|(k, _)| k == from).map_or("--".to_string(), |(_, v)| v.clone()))
        };
        let lines: Vec<Field> = vec![
            row("Drawn", "Drawn"),
            row("Cut", "Cut"),
            row("Parent", "Parent"),
            row("Thinning", "Thinning"),
            row("Enlargement", "Enlargement"),
            // The raster path and bin are the GPU's choice; the CPU decision does not compute them.
            ("Raster / bin".to_string(), "-- (the GPU's choice, not computed here)".to_string()),
        ];
        let app: &App = cx;
        let close = Button::new("clade-why-close").icon(IconName::Close).xsmall().ghost().tooltip("Hide this card until another piece is selected").on_click(cx.listener(move |this, _, _, cx| {
            this.why_dismissed = Some((placement, piece));
            cx.notify();
        }));
        Some(
            div()
                .absolute()
                .top(px(76.0))
                .left(px(8.0))
                .w(px(330.0))
                .rounded_md()
                .border_1()
                .border_color(theme.border)
                .bg(theme.sidebar.opacity(0.94))
                .occlude()
                .child(
                    h_flex()
                        .w_full()
                        .px_2()
                        .py_1()
                        .items_center()
                        .border_b_1()
                        .border_color(theme.border)
                        .child(div().flex_1().text_sm().font_weight(FontWeight::SEMIBOLD).child(format!("P{proto} - #{placement:04} - piece {piece} ({kind})")))
                        .child(close),
                )
                .child(fields_table(&lines, app))
                .into_any_element(),
        )
    }

    fn cook(&self, cx: &mut Context<Self>) -> AnyElement {
        let Some(doc) = self.doc() else { return div().into_any_element() };
        let app: &App = cx;
        let mut out = v_flex().gap_1().p_2();
        if let Some(why) = &doc.read_only {
            out = out.child(Alert::warning("clade-read-only", format!("Read-only: {why}")));
        }
        for (i, problem) in doc.problems.iter().enumerate() {
            out = out.child(Alert::error(SharedString::from(format!("clade-problem-{i}")), problem.clone()));
        }
        let file = |path: Option<(&std::path::Path, &str)>| match path {
            Some((p, state)) => format!("{} ({state})", doc.shown(p)),
            None => "none".to_string(),
        };
        let files: Vec<Field> = vec![
            ("Source".into(), file(doc.source.as_ref().map(|s| (s.info.path.as_path(), "read")))),
            ("Cooked".into(), file(doc.cooked.as_ref().map(|c| (c.info.path.as_path(), c.freshness.label())))),
            ("Composed".into(), file(doc.composed.as_ref().map(|c| (c.info.path.as_path(), c.freshness.label())))),
        ];
        let layer: Vec<Field> = vec![
            ("Placement edits".into(), format!("{} in force{}", self.history.len(), if self.history.can_redo() { ", more to redo" } else { "" })),
            ("Overrides".into(), format!("{} set, {} material", self.view.overrides.count(), self.materials.len())),
            ("Orphans".into(), if self.orphans == 0 { "none".to_string() } else { format!("{} edit(s) found no placement", self.orphans) }),
            ("Layer file".into(), if self.dirty { "unsaved changes".to_string() } else { "as saved".to_string() }),
            ("Cook job".into(), cook_job_line(doc)),
        ];
        out = out.child(section("Tasks", app)).child(self.cook_table(cx));
        let app: &App = cx;
        out = out.child(section("Edit layer", app)).child(fields_table(&layer, app)).child(section("Files", app)).child(fields_table(&files, app)).child(section("Cook report", app));
        match &doc.report {
            Some(report) => {
                for line in report.lines(64) {
                    out = out.child(mono().px_2().child(line));
                }
            }
            None => {
                let why = doc.report_note.as_deref().unwrap_or("nothing cooked");
                out = out.child(div().px_2().child(summary_value(format!("No report: {why}. The cooked file keeps only the accepted levels."), app)))
            }
        }
        out.into_any_element()
    }
}

/// A heading over a group of rows, as the properties panel draws one.
pub(crate) fn section(title: &str, cx: &App) -> Div {
    div().px_2().pt_2().pb_1().child(heading(title, cx.theme().muted_foreground))
}

/// Label and value rows.
pub(crate) fn fields_table(fields: &[Field], cx: &App) -> AnyElement {
    v_flex()
        .px_2()
        .pb_2()
        .children(fields.iter().enumerate().map(|(i, (k, v))| {
            if k == SECTION {
                return div().pt_2().pb_1().child(heading(v, cx.theme().muted_foreground)).into_any_element();
            }
            // A long value (a path, a list of levels) wraps onto more lines instead of being cut off.
            let value = if v.chars().count() > 30 { div().min_w_0().font_family(MONO).text_xs().child(v.clone()) } else { mono().child(v.clone()) };
            table_row(div(), i % 2 == 1, cx).child(property_row(k, value, cx)).into_any_element()
        }))
        .into_any_element()
}

/// The icon of a tree row: what kind of node it is.
fn node_icon(node: Node) -> IconName {
    match node {
        Node::Plant => IconName::Tree,
        Node::Materials | Node::Prototypes | Node::Placements => IconName::Folder,
        Node::Material(_) | Node::Placement(_) => IconName::Circle,
        Node::Prototype(_) | Node::PlacementsOf(_) => IconName::Component,
        Node::Piece { .. } => IconName::Cube,
        Node::Level { .. } => IconName::List,
    }
}

/// The newest preparer job for this plant as one line (`meshes_component::clade_job`).
fn cook_job_line(doc: &crate::document::Document) -> String {
    match crate::editor::job_of(doc) {
        Some(job) => job.line(),
        None => "none queued (Recook cooks again from the source and the saved layer; the plant is already current if nothing is queued)".to_string(),
    }
}

/// One bar a level, as long as that level's share of the busiest level's triangles, with its counts.
/// A heading as a row's left side (uppercase, muted), apart from `section`'s padding.
pub(crate) fn heading_text(title: &str, color: Hsla) -> Div {
    heading(title, color)
}

pub(crate) fn level_bars(per_level: &[(u64, u64)], unit: &str, cx: &App) -> AnyElement {
    let theme = cx.theme().clone();
    let max = per_level.iter().map(|l| l.1).max().unwrap_or(1).max(1);
    let group = crate::document::group;
    v_flex()
        .children(per_level.iter().enumerate().map(|(l, (pieces, tris))| {
            let share = *tris as f32 / max as f32;
            h_flex()
                .gap_2()
                .px_2()
                .py_0p5()
                .items_center()
                .text_xs()
                .child(div().w(px(24.0)).child(format!("L{l}")))
                .child(div().flex_1().h(px(10.0)).child(div().h_full().w(relative(share.clamp(0.0, 1.0))).bg(theme.primary)))
                .child(div().w(px(130.0)).flex_none().flex().justify_end().gap_2().text_color(theme.muted_foreground).child(crate::mockup::thousands(*tris)).child(format!("{} {unit}", crate::mockup::thousands(*pieces))))
        }))
        .into_any_element()
}
