//! The panels that change something: Edit (placements), Settings (the what-if decision settings),
//! and the two that judge and list: the A/B gate and the species. Built, like the others, from
//! the engine's shared pieces (`prims::style`, `ui::button`, `ui::input`).

use crate::distance::{Summary, DISTANCES};
use crate::document::Field;
use crate::editing::STEPS;
use crate::editor::CladeEditor;
use crate::place::Axis;
use crate::views::{fields_table, section};
use gpui::{prelude::FluentBuilder as _, *};
use helio_clade_format::thinning::{PlantTuning, Tuning};
use pulsar_reflection::prims::style::{summary_value, table_row, ROW_HEIGHT};
use ui::button::{Button, ButtonVariants as _};
use ui::input::TextInput;
use ui::{Disableable as _, Sizable as _};
use ui::{h_flex, v_flex, ActiveTheme as _, Icon, IconName};

/// One setting: its name, how it reads and writes a [`Tuning`], its step and its smallest value.
struct Setting {
    name: &'static str,
    note: &'static str,
    get: fn(&Tuning) -> f32,
    set: fn(&mut Tuning, f32),
    step: f32,
    min: f32,
}

const SETTINGS: [Setting; 7] = [
    Setting { name: "Pixel error", note: "a level's error may project to this many pixels", get: |t| t.pixel_error, set: |t, v| t.pixel_error = v, step: 0.125, min: 0.0625 },
    Setting { name: "Bark error scale", note: "scales the pixel error for bark that is not foliage", get: |t| t.solid_error_scale, set: |t, v| t.solid_error_scale = v, step: 0.25, min: 0.25 },
    Setting { name: "Part size", note: "foliage whose bounding diameter projects under this many pixels is thinned (0: off)", get: |t| t.min_part_px, set: |t, v| t.min_part_px = v, step: 0.25, min: 0.0 },
    Setting { name: "Max boost", note: "the largest enlargement of a survivor", get: |t| t.max_boost, set: |t, v| t.max_boost = v, step: 0.5, min: 1.0 },
    Setting { name: "Twig width", note: "bark tubes thinner than this many pixels are thinned (0: off)", get: |t| t.min_twig_px, set: |t, v| t.min_twig_px = v, step: 0.25, min: 0.0 },
    Setting { name: "Twig length", note: "...when their bounding diameter projects under this many pixels", get: |t| t.max_twig_len_px, set: |t, v| t.max_twig_len_px = v, step: 4.0, min: 1.0 },
    Setting { name: "Twig widening", note: "the most a thinned twig is widened", get: |t| t.max_twig_widen, set: |t, v| t.max_twig_widen = v, step: 2.0, min: 1.0 },
];

impl CladeEditor {
    /// A text button. Disabled, its tooltip is the one-line reason (never silently dead).
    fn tool(&self, id: &'static str, label: &'static str, enabled: bool, why: &'static str, cx: &mut Context<Self>, f: impl Fn(&mut Self, &mut Context<Self>) + 'static) -> Button {
        Button::new(id).label(label).xsmall().disabled(!enabled).when(!enabled, |b| b.tooltip(why)).on_click(cx.listener(move |this, _, _, cx| f(this, cx)))
    }

    fn icon_tool(&self, id: SharedString, icon: IconName, tip: &'static str, enabled: bool, why: &'static str, cx: &mut Context<Self>, f: impl Fn(&mut Self, &mut Context<Self>) + 'static) -> Button {
        Button::new(id).icon(icon).xsmall().ghost().disabled(!enabled).tooltip(if enabled { tip } else { why }).on_click(cx.listener(move |this, _, _, cx| f(this, cx)))
    }

    /// The position boxes of the Properties panel for a selected placement: x, y, z in metres, Enter
    /// applies them as one move (undoable).
    pub(crate) fn position_boxes(&self, cx: &mut Context<Self>) -> AnyElement {
        let theme = cx.theme().clone();
        let app: &App = cx;
        v_flex()
            .child(section("Position (metres)", app))
            .child(h_flex().gap_1().px_2().py_1().children(self.pos_inputs.iter().zip(["x", "y", "z"]).map(|(i, name)| h_flex().flex_1().min_w_0().gap_1().items_center().child(div().text_xs().text_color(theme.muted_foreground).child(name)).child(div().flex_1().min_w_0().child(TextInput::new(i).small())))))
            .into_any_element()
    }

    /// The Edit panel: the selected placement's position boxes, the move, turn, size, slide and
    /// re-seed buttons, add and delete, and the layer's undo, redo and save.
    pub(crate) fn edit_panel(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let can = self.can_edit();
        let selected = self.selected_placement();
        let has = can && selected.is_some();
        let no: &'static str = if can { "Select a placement in the Plant tree first" } else { "This plant has no source to edit" };
        let app: &App = cx;
        let mut out = v_flex().gap_0();
        out = out.child(section("Selection", app));
        out = out.child(div().px_2().py_1().child(summary_value(
            match (&selected, can) {
                (_, false) => "Nothing to edit: the plant has no source to put an edit layer beside.".to_string(),
                (Some((i, p, _)), true) => format!("Placement #{i} of prototype {p}"),
                (None, true) => "Select a placement in the Plant tree.".to_string(),
            },
            app,
        )));
        out = out.child(section("Position", app));
        out = out.child(div().px_2().py_1().child(summary_value("Typed in the Properties panel (Enter applies). Edits are keyed by the placement's prototype and place, not its row.", cx)));

        out = out.child(section("Move", cx));
        let step = self.step;
        let chips = STEPS.iter().map(|&s| {
            let b = Button::new(SharedString::from(format!("clade-step-{s}"))).label(if s < 0.1 { format!("{} cm", s * 100.0) } else if s < 1.0 { format!("{} cm", s * 100.0) } else { format!("{s} m") }).xsmall();
            if (step - s).abs() < 1e-6 { b.primary() } else { b.ghost() }.on_click(cx.listener(move |this, _, _, cx| {
                this.step = s;
                cx.notify();
            }))
        });
        out = out.child(h_flex().gap_1().px_2().py_1().children(chips));
        let mut moves = h_flex().gap_1().px_2().pb_1().flex_wrap();
        for (axis, name) in [(Axis::X, "X"), (Axis::Y, "Y"), (Axis::Z, "Z")] {
            moves = moves
                .child(self.icon_tool(SharedString::from(format!("clade-nudge-{name}-")), IconName::Minus, "Move along -axis", has, no, cx, move |t, cx| t.nudge(axis, -1.0, cx)))
                .child(div().text_xs().child(name))
                .child(self.icon_tool(SharedString::from(format!("clade-nudge-{name}+")), IconName::Plus, "Move along +axis", has, no, cx, move |t, cx| t.nudge(axis, 1.0, cx)));
        }
        out = out.child(moves);

        out = out.child(section("Turn, size, seed", cx));
        out = out.child(
            h_flex()
                .gap_1()
                .px_2()
                .py_1()
                .flex_wrap()
                .child(self.tool("clade-turn-l", "Turn -15", has, no, cx, |t, cx| t.turn_by(-15.0, cx)))
                .child(self.tool("clade-turn-r", "Turn +15", has, no, cx, |t, cx| t.turn_by(15.0, cx)))
                .child(self.tool("clade-size-d", "Size x0.9", has, no, cx, |t, cx| t.scale_by(0.9, cx)))
                .child(self.tool("clade-size-u", "Size x1.1", has, no, cx, |t, cx| t.scale_by(1.1, cx)))
                .child(self.icon_tool("clade-reseed".into(), IconName::Shuffle, "New turn, tilt and size from the next seed", has, no, cx, |t, cx| t.reseed(cx))),
        );

        out = out.child(section("Branch", cx));
        out = out.child(
            h_flex()
                .gap_1()
                .px_2()
                .py_1()
                .child(self.icon_tool("clade-slide-d".into(), IconName::ArrowDown, "Slide 5% of the branch down", has, no, cx, |t, cx| t.slide(-0.05, cx)))
                .child(self.icon_tool("clade-slide-u".into(), IconName::ArrowUp, "Slide 5% of the branch up", has, no, cx, |t, cx| t.slide(0.05, cx)))
                .child(div().text_xs().text_color(cx.theme().muted_foreground).child("along the prototype's bark tubes")),
        );

        out = out.child(section("Placement", cx));
        out = out.child(
            h_flex()
                .gap_1()
                .px_2()
                .py_1()
                .child(self.icon_tool("clade-add".into(), IconName::Copy, "Add a copy a metre along x", has, no, cx, |t, cx| t.add_copy(cx)))
                .child(self.icon_tool("clade-delete".into(), IconName::Trash, "Delete the placement (the source keeps it)", has, no, cx, |t, cx| t.delete_selected(cx))),
        );

        out = out.child(section("Layer", cx));
        let (undo, redo) = (self.history.can_undo(), self.history.can_redo());
        out = out.child(
            h_flex()
                .gap_1()
                .px_2()
                .py_1()
                .child(self.icon_tool("clade-layer-undo".into(), IconName::Undo, "Undo", undo, "Nothing to undo", cx, |t, cx| t.undo(cx)))
                .child(self.icon_tool("clade-layer-redo".into(), IconName::Redo, "Redo", redo, "Nothing to redo", cx, |t, cx| t.redo(cx)))
                .child(self.tool("clade-layer-save", "Save", can && self.dirty, if can { "Nothing to save: no edit since the last save" } else { "This plant has no source to put an edit layer beside" }, cx, |t, cx| t.save_edits(cx))),
        );
        let mut state = format!("{} edit(s) in force, {}.", self.history.len(), if self.dirty { "not saved" } else { "saved" });
        if self.orphans > 0 {
            state.push_str(&format!(" {} edit(s) found no placement (the source changed) and are not applied.", self.orphans));
        }
        out = out.child(div().px_2().pb_1().child(summary_value(state, cx)));
        if let Some(note) = self.edit_note.clone() {
            out = out.child(div().px_2().pb_1().child(summary_value(note, cx)));
        }
        out.into_any_element()
    }

    /// The Settings panel: the decision's settings as what-ifs (the `clade` settings group is not
    /// registered yet), with undo, redo and reset; the plant's own cooked tuning, with a switch to
    /// decide without it.
    pub(crate) fn settings_panel(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let mut out = v_flex();
        out = out.child(self.search_box(cx));
        out = self.clade_settings_rows(out, cx);
        out = out.child(section("Decision settings", cx));
        out = out.child(div().px_2().py_1().child(summary_value("What-ifs for the Levels and A/B gate panels. They are not saved, and the engine's settings are untouched.", cx)));
        out = out.child(
            h_flex()
                .gap_1()
                .px_2()
                .py_1()
                .child(self.icon_tool("clade-set-undo".into(), IconName::Undo, "Undo the last setting change", !self.tuning_undo.is_empty(), "No setting change to undo", cx, |t, cx| t.undo_tuning(cx)))
                .child(self.icon_tool("clade-set-redo".into(), IconName::Redo, "Redo", !self.tuning_redo.is_empty(), "No setting change to redo", cx, |t, cx| t.redo_tuning(cx)))
                .child(self.tool("clade-set-reset", "Reset", self.tuning != Tuning::DEFAULT, "The settings are already the defaults", cx, |t, cx| t.reset_tuning(cx))),
        );
        for (i, s) in SETTINGS.iter().enumerate() {
            let value = (s.get)(&self.tuning);
            let (dec, inc) = {
                let mut d = self.tuning;
                (s.set)(&mut d, (value - s.step).max(s.min));
                let mut u = self.tuning;
                (s.set)(&mut u, value + s.step);
                (d, u)
            };
            let changed = value != (s.get)(&Tuning::DEFAULT);
            out = out.child(
                v_flex()
                    .px_2()
                    .py_1()
                    .child(
                        h_flex()
                            .gap_1()
                            .items_center()
                            .child(div().flex_1().text_xs().child(s.name))
                            .child(div().text_xs().when(changed, |d| d.text_color(cx.theme().warning)).child(format!("{value}")))
                              .child(Button::new(SharedString::from(format!("clade-set-{i}-dec"))).icon(IconName::Minus).xsmall().ghost().disabled(dec == self.tuning).when(dec == self.tuning, |b| b.tooltip("At the smallest value")).on_click(cx.listener(move |this, _, _, cx| this.set_tuning(dec, cx))))
                            .child(Button::new(SharedString::from(format!("clade-set-{i}-inc"))).icon(IconName::Plus).xsmall().ghost().on_click(cx.listener(move |this, _, _, cx| this.set_tuning(inc, cx)))),
                    )
                    .child(summary_value(s.note, cx)),
            );
        }
        // The forced level (a session override of `clade.force_level`; thinning off sets the part and twig sizes to 0).
        let (now, off) = crate::session::plan(self.forced);
        let to = |n: u32| if n == 0 { crate::debug::Forced::Auto } else { crate::debug::Forced::Level(n as u8 - 1) };
        let text = if off { "thinning off".to_string() } else if now == 0 { "by error".to_string() } else { format!("level {} of every piece", now - 1) };
        out = out.child(
            v_flex()
                .px_2()
                .py_1()
                .child(
                    h_flex()
                        .gap_1()
                        .items_center()
                        .child(div().flex_1().text_xs().child("Force level (session)"))
                        .child(div().text_xs().when(self.forced != crate::debug::Forced::Auto, |d| d.text_color(cx.theme().warning)).child(text))
                        .child(Button::new("clade-force-dec").icon(IconName::Minus).xsmall().ghost().disabled(now == 0).when(now == 0, |b| b.tooltip("Already chosen by error")).on_click(cx.listener(move |this, _, _, cx| this.set_forced(to(now.saturating_sub(1)), cx))))
                        .child(Button::new("clade-force-inc").icon(IconName::Plus).xsmall().ghost().disabled(now >= 8).when(now >= 8, |b| b.tooltip("The coarsest level the setting names")).on_click(cx.listener(move |this, _, _, cx| this.set_forced(to((now + 1).min(8)), cx)))),
                )
                .child(summary_value("clade.force_level: 0 chooses by error, n draws level n-1 of every piece (a piece with fewer levels shows its coarsest). Changed in memory for this session only, and put back when the editor closes.", cx)),
        );
        out = out.child(section("The plant's own tuning", cx));
        let plant = self.doc().and_then(|d| d.cooked.as_ref().map(|c| c.plant.tuning));
        let on = self.view.use_plant_tuning;
        let rows: Vec<Field> = match plant {
            None => vec![("Cooked tuning".into(), "no cooked file".into())],
            Some(p) if p == PlantTuning::NONE => vec![("Cooked tuning".into(), "none: the settings alone decide".into())],
            Some(p) => vec![
                ("Leaf exponent".into(), format!("{:.3}", p.exponents[0])),
                ("Twig exponent".into(), format!("{:.3}", p.exponents[1])),
                ("Twig cap".into(), if p.twig_cap > 0.0 { format!("{}x", p.twig_cap) } else { "the setting".into() }),
                ("Part size".into(), if p.part_px > 0.0 { format!("{} px (of 2)", p.part_px) } else { "the setting".into() }),
            ],
        };
        out = out.child(fields_table(&rows, cx));
        out = out.child(
            h_flex().px_2().py_1().child(
                Button::new("clade-plant-tuning")
                    .label(if on { "Using the plant's tuning" } else { "Ignoring the plant's tuning" })
                    .xsmall()
                    .when(on, |b| b.primary())
                    .when(!on, |b| b.ghost())
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.view.use_plant_tuning = !this.view.use_plant_tuning;
                        cx.notify();
                    })),
            ),
        );
        out = out.child(section("This plant's overrides", cx));
        out = out.child(div().px_2().py_1().child(summary_value("Saved with the plant's edits (Save in the Edit panel). Each shows the cook's own choice; the Levels and A/B panels use them at once. The cook writes the final values on the next recook.", cx)));
        out = self.overrides_rows(out, cx);
        out.into_any_element()
    }

    /// The per-plant override rows (plan 4.2): the live ones, then the cook and host ones as the
    /// disabled row they are until the recook path exists.
    /// The project's `clade` settings, live: each changes the preview's renderer next frame; the toolbar's Write to
    /// project keeps them, Discard puts the project's values back.
    fn clade_settings_rows(&mut self, mut out: Div, cx: &mut Context<Self>) -> Div {
        out = out.child(section("Clade settings (the project's, live in the preview)", cx));
        let forced_off = self.forced == crate::debug::Forced::NoThinning;
        let mut page = "";
        let query = self.settings_query.clone();
        for (i, row) in crate::session::rows().into_iter().enumerate() {
            if !query.is_empty() && !row.label.to_lowercase().contains(&query) && !row.page.to_lowercase().contains(&query) && !row.key.contains(&query) {
                continue;
            }
            if row.page != page {
                page = row.page;
                out = out.child(div().px_2().pt_1().text_xs().text_color(cx.theme().muted_foreground).child(page));
            }
            let now = crate::session::value(row.key).unwrap_or(row.default);
            let base = self.baseline.iter().find(|(k, _)| *k == row.key).map_or(now, |(_, v)| *v);
            let changed = (now - base).abs() > 1e-9;
            let locked = forced_off && matches!(row.key, "min_part_px" | "min_twig_px");
            let shown = if row.range.is_none() { (if now >= 0.5 { "on" } else { "off" }).to_string() } else { format!("{now}") };
            let mut controls = h_flex().gap_1().items_center();
            match row.range {
                Some((min, max, step)) => {
                    controls = controls
                        .child(Button::new(SharedString::from(format!("clade-cs-{i}-dec"))).icon(IconName::Minus).xsmall().ghost().disabled(locked || now <= min).tooltip(if locked { "Thinning is forced off: the preview holds this at 0" } else { "Smaller" }).on_click(cx.listener(move |this, _, _, cx| this.set_clade_setting(row, now - step, cx))))
                        .child(Button::new(SharedString::from(format!("clade-cs-{i}-inc"))).icon(IconName::Plus).xsmall().ghost().disabled(locked || now >= max).tooltip(if locked { "Thinning is forced off: the preview holds this at 0" } else { "Larger" }).on_click(cx.listener(move |this, _, _, cx| this.set_clade_setting(row, now + step, cx))));
                }
                None => {
                    controls = controls.child(Button::new(SharedString::from(format!("clade-cs-{i}-toggle"))).label(if now >= 0.5 { "Turn off" } else { "Turn on" }).xsmall().ghost().on_click(cx.listener(move |this, _, _, cx| this.set_clade_setting(row, if now >= 0.5 { 0.0 } else { 1.0 }, cx))));
                }
            }
            out = out.child(
                v_flex().px_2().py_0p5().child(
                    h_flex()
                        .gap_1()
                        .items_center()
                        .child(div().flex_1().text_xs().child(row.label))
                        .child(div().text_xs().when(changed, |d| d.text_color(cx.theme().warning)).child(shown))
                        .when(changed, |d| d.child(div().text_xs().text_color(cx.theme().muted_foreground).child(format!("proj {base}"))))
                        .child(controls),
                ),
            );
        }
        if let Some(note) = self.write_note.clone() {
            out = out.child(div().px_2().py_1().child(summary_value(&note, cx)));
        }
        out
    }

    fn overrides_rows(&mut self, mut out: Div, cx: &mut Context<Self>) -> Div {
        use crate::overrides::Overrides;
        use helio_clade_format::thinning::{quantize_exponent, PART_PX, TWIG_CAPS};
        let can = self.can_edit();
        let none_why: &'static str = "This plant has no source to put overrides beside";
        let o = self.view.overrides;
        let cooked = self.doc().and_then(|d| d.cooked.as_ref().map(|c| c.plant.tuning)).unwrap_or(PlantTuning::NONE);
        let own = |v: f32| if v > 0.0 { format!("{v}") } else { "the setting".to_string() };
        let exp = o.exponents.unwrap_or(cooked.exponents);
        let step_exp = |x: f32, up: bool| quantize_exponent(x + if up { 0.0625 } else { -0.0625 });
        let rows: Vec<(&'static str, String, String, Overrides, Overrides, Overrides)> = vec![
            ("Level bias", format!("{:.2}x", o.level_bias), "1x: the project's pixel error".to_string(),
                Overrides { level_bias: crate::overrides::step_bias(o.level_bias, false), ..o }, Overrides { level_bias: crate::overrides::step_bias(o.level_bias, true), ..o }, Overrides { level_bias: 1.0, ..o }),
            ("Twig cap", o.twig_cap.map_or_else(|| "cook's".to_string(), |c| format!("{c}x")), own(cooked.twig_cap),
                Overrides { twig_cap: crate::overrides::step_grid(&TWIG_CAPS, o.twig_cap, false), ..o }, Overrides { twig_cap: crate::overrides::step_grid(&TWIG_CAPS, o.twig_cap, true), ..o }, Overrides { twig_cap: None, ..o }),
            ("Part size", o.part_px.map_or_else(|| "cook's".to_string(), |p| format!("{p} px")), own(cooked.part_px),
                Overrides { part_px: crate::overrides::step_grid(&PART_PX, o.part_px, false), ..o }, Overrides { part_px: crate::overrides::step_grid(&PART_PX, o.part_px, true), ..o }, Overrides { part_px: None, ..o }),
            ("Leaf exponent", format!("{:.3}", exp[0]), format!("{:.3}", cooked.exponents[0]),
                Overrides { exponents: Some([step_exp(exp[0], false), exp[1]]), ..o }, Overrides { exponents: Some([step_exp(exp[0], true), exp[1]]), ..o }, Overrides { exponents: None, ..o }),
            ("Twig exponent", format!("{:.3}", exp[1]), format!("{:.3}", cooked.exponents[1]),
                Overrides { exponents: Some([exp[0], step_exp(exp[1], false)]), ..o }, Overrides { exponents: Some([exp[0], step_exp(exp[1], true)]), ..o }, Overrides { exponents: None, ..o }),
        ];
        for (i, (name, value, cook, dec, inc, reset)) in rows.into_iter().enumerate() {
            let changed = reset != o;
            let (no_dec, no_inc) = (dec == o, inc == o);
            out = out.child(
                h_flex()
                    .gap_1()
                    .px_2()
                    .py_1()
                    .items_center()
                    .child(div().flex_1().min_w_0().text_xs().child(name))
                    .child(div().text_xs().when(changed, |d| d.text_color(cx.theme().warning)).child(value))
                    .child(div().w(px(110.0)).text_xs().text_color(cx.theme().muted_foreground).child(format!("cook: {cook}")))
                    .child(Button::new(SharedString::from(format!("clade-ov-{i}-dec"))).icon(IconName::Minus).xsmall().ghost().disabled(!can || no_dec).tooltip(if !can { none_why } else if no_dec { "At the smallest value" } else { "Smaller" }).on_click(cx.listener(move |this, _, _, cx| this.set_overrides(dec, cx))))
                    .child(Button::new(SharedString::from(format!("clade-ov-{i}-inc"))).icon(IconName::Plus).xsmall().ghost().disabled(!can || no_inc).tooltip(if !can { none_why } else if no_inc { "At the largest value" } else { "Larger" }).on_click(cx.listener(move |this, _, _, cx| this.set_overrides(inc, cx))))
                    .child(Button::new(SharedString::from(format!("clade-ov-{i}-reset"))).icon(IconName::Close).xsmall().ghost().disabled(!can || !changed).tooltip(if !can { none_why } else if !changed { "Already the cook's own" } else { "Back to the cook's own" }).on_click(cx.listener(move |this, _, _, cx| this.set_overrides(reset, cx)))),
            );
        }
        let (undo, redo) = (!self.overrides_undo.is_empty(), !self.overrides_redo.is_empty());
        out = out.child(
            h_flex()
                .gap_1()
                .px_2()
                .py_1()
                .child(self.icon_tool("clade-ov-undo".into(), IconName::Undo, "Undo the last override change", undo, "No override change to undo", cx, |t, cx| t.undo_overrides(cx)))
                .child(self.icon_tool("clade-ov-redo".into(), IconName::Redo, "Redo", redo, "No override change to redo", cx, |t, cx| t.redo_overrides(cx)))
                .child(self.tool("clade-ov-all", "Reset all", can && !o.is_none(), if can { "No override is set" } else { none_why }, cx, |t, cx| t.set_overrides(Overrides::NONE, cx))),
        );
        out.child(
            div().px_2().py_1().child(summary_value(format!("Materials: {} overridden. Role, alpha cutoff and two-sided are set per material in the Materials panel.", self.materials.len()), cx)),
        )
    }

    /// The A/B gate: A is the plant at its finest level with nothing thinned, B what the decision
    /// draws, at each distance. The bar is the pixel error: no drawn piece may show more.
    pub(crate) fn gate_panel(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let mut out = v_flex();
        let t = self.tuning;
        out = out.child(section("A (level 0, nothing thinned) against B (the decision)", cx));
        out = out.child(div().px_2().py_1().child(summary_value(format!("Pass at a distance: no drawn piece shows more than {} px of error. Settings: Settings panel.", t.pixel_error), cx)));
        let rows: Vec<(f32, Option<&Summary>)> = DISTANCES.iter().map(|&d| (d, self.summary_at(d))).collect();
        if rows.iter().all(|(_, s)| s.is_none()) {
            out = out.child(div().px_2().py_2().child(summary_value("Nothing to judge: there is no cooked file for these placements.", cx)));
            return out.into_any_element();
        }
        let fields: Vec<Field> = rows
            .iter()
            .filter_map(|(d, s)| s.map(|s| (*d, s)))
            .map(|(d, s)| {
                let verdict = if s.over_budget == 0 { "pass" } else { "FAIL" };
                (
                    format!("{d} m"),
                    format!("{verdict}: B {:.1}% of A triangles ({} of {}), {} thinned, worst {:.2} px, {} over", s.share() * 100.0, group(s.triangles), group(s.full_triangles), group(s.thinned()), s.worst_px, s.over_budget),
                )
            })
            .collect();
        out = out.child(fields_table(&fields, cx));
        out = out.child(div().px_2().py_1().child(summary_value("A CPU read of the decision's own numbers, not an image comparison: the image gate (render_regress) measures what the pixels show.", cx)));
        out.into_any_element()
    }

    /// Every plant in the project, with the state of its cook.
    pub(crate) fn species_panel(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let mut out = v_flex();
        let current = self.doc().map(|d| d.path.clone());
        if self.species.species.is_empty() {
            return out.child(div().px_2().py_2().child(summary_value("No .plantsrc under the project's assets.", cx))).into_any_element();
        }
        let theme = cx.theme().clone();
        let mut list = v_flex();
        for (i, s) in self.species.species.iter().enumerate() {
            let state = match (s.cooked_bytes, s.has_report) {
                (None, _) => "not cooked".to_string(),
                (Some(b), false) => format!("cooked, {}", bytes(b)),
                (Some(b), true) => format!("cooked, {}, with report", bytes(b)),
            };
            let here = current.as_ref().is_some_and(|c| *c == s.path);
            let path = s.path.clone();
            let line = h_flex()
                .id(SharedString::from(format!("clade-species-{i}")))
                .w_full()
                .h(px(ROW_HEIGHT))
                .px_2()
                .gap_1()
                .items_center()
                .text_xs()
                .child(Icon::new(IconName::Tree).xsmall().text_color(theme.muted_foreground))
                .child(div().flex_none().child(if here { format!("{} (open)", s.name) } else { s.name.clone() }))
                .child(div().flex_1().min_w_0().child(summary_value(format!("{state}, source {}", bytes(s.source_bytes)), cx)))
                .on_click(move |_, window, cx| window.dispatch_action(Box::new(plugin_editor_api::OpenAsset { path: path.clone() }), cx));
            let line = table_row(line, i % 2 == 1, cx);
            list = list.child(if here { line.bg(theme.list_active).into_any_element() } else { line.into_any_element() });
        }
        out = out.child(section(&format!("{} plant(s): click one to open it in a tab", self.species.species.len()), cx)).child(list);
        if let Some(note) = self.edit_note.clone() {
            out = out.child(div().px_2().py_1().child(summary_value(note, cx)));
        }
        if self.species.truncated {
            out = out.child(div().px_2().py_1().child(summary_value(format!("Listing stopped at {} plants.", crate::species::MAX_SPECIES), cx)));
        }
        out.into_any_element()
    }
}

fn group(n: u64) -> String {
    crate::document::group(n)
}

fn bytes(n: u64) -> String {
    if n >= 1 << 20 { format!("{:.1} MB", n as f64 / (1u64 << 20) as f64) } else { format!("{:.1} KB", n as f64 / 1024.0) }
}
