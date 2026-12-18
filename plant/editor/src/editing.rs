//! The editor's commands: placement edits through [`crate::edit::History`] (undo, redo, the
//! `.plantedit` file beside the source) and the what-if settings with their own undo. The panels
//! call these; nothing here draws.
//!
//! The source file is never written: the layer is. A placement edit rebuilds the document's
//! placements from the source as read plus the edits in force ([`crate::edit::apply`]), so undoing
//! every edit shows the source again.

use crate::document::Node;
use crate::edit::{self, Edit, Key};
use crate::editor::{CladeEditor, Load};
use crate::place::{self, Axis, Jitter};
use editor_task_queue::{TaskDescription, TaskDuration};
use gpui::{prelude::FluentBuilder as _, *};
use helio_clade_format::thinning::Tuning;
use ui_common::in_task::InTask as _;

/// Where the `.plantedit` of the plant whose source is `source` lives.
pub fn layer_path(source: &std::path::Path) -> std::path::PathBuf {
    source.with_extension(edit::EXTENSION)
}

/// What a `.plantedit` read gave, for the load task to hand back.
#[derive(Default)]
pub struct Loaded {
    pub layer: edit::Layer,
    pub note: Option<String>,
}

/// Reads the layer beside `source` (none: no edits); a damaged one is reported and not applied.
pub fn read_layer(source: &std::path::Path) -> Loaded {
    let path = layer_path(source);
    if !engine_fs::virtual_fs::exists(&path).unwrap_or(false) {
        return Loaded::default();
    }
    match engine_fs::virtual_fs::read_file(&path).map_err(|e| e.to_string()).and_then(|b| edit::decode(&b)) {
        Ok(layer) => Loaded { layer, note: None },
        Err(e) => Loaded { layer: edit::Layer::default(), note: Some(format!("{}: {e}; not applied", path.display())) },
    }
}

/// The steps the Edit panel offers for a move, metres.
pub const STEPS: [f32; 4] = [0.01, 0.1, 0.5, 1.0];

impl CladeEditor {
    /// The selected placement's index, prototype and transform.
    pub(crate) fn selected_placement(&self) -> Option<(usize, u32, helio_clade_format::source::Affine)> {
        let Node::Placement(i) = self.selected else { return None };
        let doc = self.doc()?;
        doc.source.as_ref()?;
        let (p, t) = doc.placements().get(i as usize).copied()?;
        Some((i as usize, p, t))
    }

    /// Shows or hides a prototype in the preview.
    pub(crate) fn toggle_hidden(&mut self, prototype: u32, cx: &mut Context<Self>) {
        if !self.hidden.remove(&prototype) {
            self.hidden.insert(prototype);
        }
        self.sync_preview(cx);
        cx.notify();
    }

    /// Whether placements can be edited: there is a source to put a layer beside.
    pub(crate) fn can_edit(&self) -> bool {
        self.base.is_some() && self.doc().is_some_and(|d| d.read_only.is_none())
    }

    /// Puts `layer` over the freshly read source (the load task's result).
    pub(crate) fn begin_edits(&mut self, loaded: Loaded) {
        self.base = self.doc().and_then(|d| d.source.as_ref().map(|s| s.plant.clone()));
        self.source_hash = self.doc().and_then(|d| d.source.as_ref().map(|s| s.hash)).unwrap_or(0);
        self.proto_hashes = self.base.as_ref().map(edit::prototype_hashes).unwrap_or_default();
        let Loaded { layer, note } = loaded;
        self.edit_note = note.or_else(|| layer.base.filter(|b| *b != self.source_hash && !layer.edits.is_empty()).map(|_| "The source changed since these edits were made; they are matched by key, and any that found no placement are listed as orphans.".to_string()));
        self.history = edit::History::new(layer.edits);
        self.view.overrides = layer.overrides;
        self.materials = layer.materials;
        self.overrides_undo.clear();
        self.overrides_redo.clear();
        self.dirty = false;
        self.recompute();
    }

    /// Puts the layer in memory over the freshly read source.
    pub(crate) fn rebase_edits(&mut self) {
        self.base = self.doc().and_then(|d| d.source.as_ref().map(|s| s.plant.clone()));
        self.source_hash = self.doc().and_then(|d| d.source.as_ref().map(|s| s.hash)).unwrap_or(0);
        self.proto_hashes = self.base.as_ref().map(edit::prototype_hashes).unwrap_or_default();
        self.recompute();
    }

    /// A placement's key under this plant's prototypes.
    pub(crate) fn key_of(&self, prototype: u32, t: &helio_clade_format::source::Affine) -> Key {
        Key::of(self.proto_hashes.get(prototype as usize).copied().unwrap_or(0), t)
    }

    /// Rebuilds the document's placements: the source plus the edits in force.
    pub(crate) fn recompute(&mut self) {
        if let (Some(base), Load::Ready(doc)) = (self.base.as_ref(), &mut self.load) {
            let (plant, orphans) = edit::apply(base, self.history.active());
            if let Some(s) = doc.source.as_mut() {
                s.plant = plant;
                doc.refresh();
            }
            self.orphans = orphans.len();
        }
        self.edit_rev += 1;
        self.edited = self.edited_placements();
        let adds = self.history.active().iter().filter(|e| matches!(e, Edit::Add { .. })).count() as u32;
        self.added_from = self.doc().map_or(u32::MAX, |d| (d.placements().len() as u32).saturating_sub(adds));
        if let Some(doc) = self.doc() {
            let n = doc.placements().len() as u32;
            if matches!(self.selected, Node::Placement(i) if i >= n) {
                self.selected = Node::Plant;
            }
        }
        self.refresh_rows();
    }

    /// The placements now in the document whose key the unedited source does not have: moved or added by the
    /// edit layer. Empty (and no work) while no edit is in force.
    fn edited_placements(&self) -> std::collections::HashSet<u32> {
        let (Some(base), Some(doc)) = (self.base.as_ref(), self.doc()) else { return Default::default() };
        if self.history.active().is_empty() {
            return Default::default();
        }
        let hash = |p: u32| self.proto_hashes.get(p as usize).copied().unwrap_or(0);
        let original: std::collections::HashSet<Key> = base.placements.iter().map(|p| Key::of(hash(p.prototype), &p.transform)).collect();
        doc.placements().iter().enumerate().filter(|(_, (p, t))| !original.contains(&Key::of(hash(*p), t))).map(|(i, _)| i as u32).collect()
    }

    fn commit(&mut self, edit: Edit, cx: &mut Context<Self>) {
        if !self.can_edit() {
            return;
        }
        self.history.push(edit);
        self.dirty = true;
        self.recompute();
        self.sync_preview(cx);
        cx.notify();
    }

    pub(crate) fn undo(&mut self, cx: &mut Context<Self>) {
        if self.history.undo() {
            self.dirty = true;
            self.recompute();
            self.sync_preview(cx);
            cx.notify();
        }
    }

    pub(crate) fn redo(&mut self, cx: &mut Context<Self>) {
        if self.history.redo() {
            self.dirty = true;
            self.recompute();
            self.sync_preview(cx);
            cx.notify();
        }
    }

    fn move_selected_to(&mut self, f: impl FnOnce(usize, &helio_clade_format::source::Affine) -> helio_clade_format::source::Affine, cx: &mut Context<Self>) {
        let Some((i, proto, t)) = self.selected_placement() else { return };
        let to = f(i, &t);
        if to != t {
            let key = self.key_of(proto, &t);
            self.commit(Edit::Move { key, to }, cx);
        }
    }

    pub(crate) fn nudge(&mut self, axis: Axis, sign: f32, cx: &mut Context<Self>) {
        let d = self.step * sign;
        self.move_selected_to(|_, t| place::translate(t, axis, d), cx);
    }

    pub(crate) fn turn_by(&mut self, degrees: f32, cx: &mut Context<Self>) {
        self.move_selected_to(|_, t| place::turn(t, degrees), cx);
    }

    pub(crate) fn scale_by(&mut self, factor: f32, cx: &mut Context<Self>) {
        self.move_selected_to(|_, t| place::scale(t, factor), cx);
    }

    /// A new turn, tilt and size from the next seed.
    pub(crate) fn reseed(&mut self, cx: &mut Context<Self>) {
        self.seed = self.seed.wrapping_add(1);
        let seed = self.seed;
        self.move_selected_to(|_, t| place::reseed(t, seed, Jitter::DEFAULT), cx);
    }

    /// Moves along the placement's branch by `share` of its length (signed).
    pub(crate) fn slide(&mut self, share: f32, cx: &mut Context<Self>) {
        let Some((i, _, t)) = self.selected_placement() else { return };
        let path = self.doc().map(|d| place::branch_path(d, i)).unwrap_or_default();
        if path.len() < 2 {
            self.edit_note = Some("This prototype has no bark tubes to slide along.".into());
            cx.notify();
            return;
        }
        let f = (place::fraction_of(&path, place::position(&t)) + share).clamp(0.0, 1.0);
        if let Some(p) = place::along(&path, f) {
            self.move_selected_to(|_, t| place::place_at(t, p), cx);
        }
    }

    pub(crate) fn set_position(&mut self, to: [f32; 3], cx: &mut Context<Self>) {
        self.move_selected_to(|_, t| place::place_at(t, to), cx);
    }

    /// A copy of the selection a metre along x, selected.
    pub(crate) fn add_copy(&mut self, cx: &mut Context<Self>) {
        let Some((_, proto, t)) = self.selected_placement() else { return };
        let transform = place::translate(&t, Axis::X, 1.0);
        self.commit(Edit::Add { prototype: proto, transform }, cx);
        if let Some(doc) = self.doc() {
            self.selected = Node::Placement(doc.placements().len() as u32 - 1);
        }
        self.refresh_rows();
    }

    pub(crate) fn delete_selected(&mut self, cx: &mut Context<Self>) {
        let Some((_, proto, t)) = self.selected_placement() else { return };
        let key = self.key_of(proto, &t);
        self.commit(Edit::Delete { key }, cx);
    }

    /// Asks the asset preparer to cook this plant from its source and the saved layer. The cook runs as a
    /// preparer job (see the Cook panel's job row); when it is done, Reload shows the new files. A job that
    /// failed before is let run again; a plant already cooked for this source and layer queues nothing.
    pub(crate) fn recook(&mut self, cx: &mut Context<Self>) {
        self.flush_preview(cx);
        let Some(doc) = self.doc() else { return };
        let (Some(project), Some(source)) = (doc.root.clone(), doc.source.as_ref().map(|s| s.info.path.clone())) else { return };
        asset_preparation::retry_failed();
        drop(asset_preparation::prepare_asset(&project, &source));
        cx.notify();
    }

    /// Writes the layer beside the source, in an editor task.
    pub(crate) fn save_edits(&mut self, cx: &mut Context<Self>) {
        self.flush_preview(cx);
        let Some(path) = self.doc().filter(|d| d.source.is_some()).map(|d| layer_path(&d.path)) else { return };
        let layer = edit::Layer { base: Some(self.source_hash), overrides: self.view.overrides, materials: self.materials.clone(), edits: self.history.active().to_vec() };
        let bytes = match edit::encode(&layer) {
            Ok(b) => b,
            Err(e) => {
                self.edit_note = Some(format!("could not save: {e}"));
                cx.notify();
                return;
            }
        };
        let name = path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        self.saving = Some(cx.in_task(
            TaskDescription::new(format!("Save placement edits: {name}"), "meshes.clade_editor", TaskDuration::Short),
            move |_| engine_fs::virtual_fs::write_file_atomically(&path, &bytes).map_err(|e| format!("{}: {e}", path.display())),
            |this, result, cx| {
                this.saving = None;
                match result {
                    Ok(()) => {
                        this.dirty = false;
                        this.edit_note = None;
                    }
                    Err(e) => this.edit_note = Some(format!("could not save: {e}")),
                }
                cx.notify();
            },
        ));
    }

    /// Takes `new` as the what-if settings, keeping the old for undo.
    pub(crate) fn set_tuning(&mut self, new: Tuning, cx: &mut Context<Self>) {
        if new != self.tuning {
            self.tuning_undo.push(self.tuning);
            self.tuning_redo.clear();
            self.tuning = new;
            cx.notify();
        }
    }

    pub(crate) fn undo_tuning(&mut self, cx: &mut Context<Self>) {
        if let Some(old) = self.tuning_undo.pop() {
            self.tuning_redo.push(self.tuning);
            self.tuning = old;
            cx.notify();
        }
    }

    pub(crate) fn redo_tuning(&mut self, cx: &mut Context<Self>) {
        if let Some(new) = self.tuning_redo.pop() {
            self.tuning_undo.push(self.tuning);
            self.tuning = new;
            cx.notify();
        }
    }

    pub(crate) fn reset_tuning(&mut self, cx: &mut Context<Self>) {
        self.set_tuning(Tuning::DEFAULT, cx);
    }

    /// Takes `new` as this plant's overrides (saved with the layer), keeping the old for undo.
    pub(crate) fn set_overrides(&mut self, new: crate::overrides::Overrides, cx: &mut Context<Self>) {
        if new != self.view.overrides && self.can_edit() {
            self.overrides_undo.push(self.view.overrides);
            self.overrides_redo.clear();
            self.view.overrides = new;
            self.dirty = true;
            cx.notify();
        }
    }

    /// The override of material `i` (all None: the source's own values).
    pub(crate) fn material_override(&self, i: u32) -> crate::overrides::MaterialOverride {
        self.materials.iter().copied().find(|m| m.material == i).unwrap_or(crate::overrides::MaterialOverride { material: i, ..Default::default() })
    }

    /// Changes material `i`'s override through `f`, as one undo step. An override that sets nothing is dropped.
    pub(crate) fn edit_material(&mut self, i: u32, f: impl FnOnce(&mut crate::overrides::MaterialOverride), cx: &mut Context<Self>) {
        if !self.can_edit() {
            return;
        }
        let mut m = self.material_override(i);
        let before = m;
        f(&mut m);
        if m == before {
            return;
        }
        let mut next: Vec<_> = self.materials.iter().copied().filter(|o| o.material != i).collect();
        if m.role.is_some() || m.alpha_cutoff.is_some() || m.two_sided.is_some() || m.section.is_some() {
            next.push(m);
            next.sort_by_key(|o| o.material);
        }
        self.materials_undo.push(std::mem::replace(&mut self.materials, next));
        self.materials_redo.clear();
        self.dirty = true;
        cx.notify();
    }

    pub(crate) fn undo_materials(&mut self, cx: &mut Context<Self>) {
        if let Some(old) = self.materials_undo.pop() {
            self.materials_redo.push(std::mem::replace(&mut self.materials, old));
            self.dirty = true;
            cx.notify();
        }
    }

    pub(crate) fn redo_materials(&mut self, cx: &mut Context<Self>) {
        if let Some(new) = self.materials_redo.pop() {
            self.materials_undo.push(std::mem::replace(&mut self.materials, new));
            self.dirty = true;
            cx.notify();
        }
    }

    pub(crate) fn undo_overrides(&mut self, cx: &mut Context<Self>) {
        if let Some(old) = self.overrides_undo.pop() {
            self.overrides_redo.push(self.view.overrides);
            self.view.overrides = old;
            self.dirty = true;
            cx.notify();
        }
    }

    pub(crate) fn redo_overrides(&mut self, cx: &mut Context<Self>) {
        if let Some(new) = self.overrides_redo.pop() {
            self.overrides_undo.push(self.view.overrides);
            self.view.overrides = new;
            self.dirty = true;
            cx.notify();
        }
    }
}

/// What a cached [`crate::distance::Summary`] list was computed under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SumKey {
    edit_rev: u64,
    tuning: [u32; 8],
    plant_tuning: bool,
    overrides: u64,
}

impl CladeEditor {
    /// Computes the plant's summary at every offered distance if the edits, settings or the plant
    /// changed since last time.
    pub(crate) fn ensure_summaries(&mut self) {
        let key = SumKey { edit_rev: self.edit_rev, tuning: self.tuning.to_gpu().map(f32::to_bits), plant_tuning: self.view.use_plant_tuning, overrides: helio_clade_format::fnv1a64(format!("{:?}", self.view.overrides).as_bytes()) };
        if self.summaries.as_ref().is_some_and(|(k, _)| *k == key) {
            return;
        }
        let Some(doc) = self.doc() else { return };
        let list = crate::distance::DISTANCES.iter().map(|&distance| crate::distance::summarise(doc, &crate::distance::View { distance, ..self.view }, &self.tuning)).collect();
        self.summaries = Some((key, list));
    }

    /// The cached summary at one of the offered distances.
    pub(crate) fn summary_at(&self, distance: f32) -> Option<&crate::distance::Summary> {
        let i = crate::distance::DISTANCES.iter().position(|d| (d - distance).abs() < 0.01)?;
        self.summaries.as_ref()?.1.get(i)?.as_ref()
    }

    /// The count a panel's title shows.
    pub(crate) fn count_for(&self, kind: crate::dock::Kind) -> Option<usize> {
        use crate::dock::Kind;
        let doc = self.doc()?;
        match kind {
            Kind::Plant => Some(doc.placements().len()),
            Kind::Materials => Some(doc.materials().len()),
            Kind::Species => Some(self.species.species.len()),
            Kind::Edit if !self.history.is_empty() => Some(self.history.len()),
            Kind::Settings if self.view.overrides.count() > 0 => Some(self.view.overrides.count()),
            _ => None,
        }
    }

    /// Applies the three position boxes to the selected placement (on Enter).
    pub(crate) fn apply_position_inputs(&mut self, cx: &mut Context<Self>) {
        if self.selected_placement().is_none() || !self.can_edit() {
            self.edit_note = Some("Select a placement in the Plant tree before typing a position.".into());
            cx.notify();
            return;
        }
        let read = |i: usize, cx: &App| self.pos_inputs[i].read(cx).value().trim().parse::<f32>().ok();
        let (Some(x), Some(y), Some(z)) = (read(0, cx), read(1, cx), read(2, cx)) else {
            self.edit_note = Some("A position needs three numbers (metres).".into());
            cx.notify();
            return;
        };
        if [x, y, z].iter().all(|v| v.is_finite()) {
            self.set_position([x, y, z], cx);
        }
    }

    /// Fills the position boxes for the selection, when it or the edits changed since.
    pub(crate) fn sync_position_inputs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some((_, proto, t)) = self.selected_placement() {
            let key = self.key_of(proto, &t).0;
            for (input, axis) in self.pos_inputs.iter().zip(["x", "y", "z"]) {
                self.share.caret(input, &format!("placements/{key:016x}/{axis}"), window, cx);
            }
        }
        let state = (self.selected, self.edit_rev);
        if self.pos_synced == Some(state) {
            return;
        }
        self.pos_synced = Some(state);
        let at = self.selected_placement().map(|(_, _, t)| place::position(&t));
        for (i, input) in self.pos_inputs.iter().enumerate() {
            let text = at.map_or_else(String::new, |p| format!("{:.3}", p[i]));
            input.update(cx, |s, icx| s.set_value(text, window, icx));
        }
    }
}

#[cfg(not(feature = "preview"))]
impl CladeEditor {
    pub(crate) fn sync_preview(&mut self, _cx: &mut Context<Self>) {}

    pub(crate) fn sync_selection(&mut self, _cx: &mut Context<Self>) {}

    pub(crate) fn flush_preview(&mut self, _cx: &mut Context<Self>) {}

    /// The viewport is not in this build: say so, and what it needs.
    pub(crate) fn preview_body(&mut self, cx: &mut Context<Self>) -> AnyElement {
        use pulsar_reflection::prims::style::summary_value;
        use ui::ActiveTheme as _;
        let theme = cx.theme().clone();
        let app: &App = cx;
        div()
            .size_full()
            .p_3()
            .bg(theme.sidebar)
            .child(summary_value("The preview viewport is not built into this editor: it needs the engine's render crates as dependencies of this plugin (the preview feature, plan window 1), and the Clade draw path (M9) to show what the Clade does.", app))
            .into_any_element()
    }
}

/// An axis drag of the preview's gizmo in progress.
#[cfg(feature = "preview")]
pub(crate) struct GizmoDrag {
    prototype: u32,
    /// The placement as it stood when the drag began.
    start: helio_clade_format::source::Affine,
    total: f32,
    /// The drag has an edit in the history, which each step replaces.
    made: bool,
}

#[cfg(feature = "preview")]
impl CladeEditor {
    /// The plant as the preview draws it: the placements now, and the gizmo at the selection.
    pub(crate) fn sync_preview(&mut self, cx: &mut Context<Self>) {
        let Some(preview) = self.preview.clone() else { return };
        let placements: Vec<_> = self.doc().map(|d| d.placements().into_iter().filter(|(p, _)| !self.hidden.contains(p)).map(|(_, t)| t).collect()).unwrap_or_default();
        let at = self.selected_placement().map(|(_, _, t)| place::position(&t));
        preview.update(cx, |p, cx| {
            p.set_placements(placements, cx);
            p.set_selection(at, cx);
        });
    }

    /// Rebuilds the preview's scene now if edits are waiting for the debounce.
    pub(crate) fn flush_preview(&mut self, cx: &mut Context<Self>) {
        if let Some(p) = self.preview.clone() {
            p.update(cx, |p, cx| p.flush_pending(cx));
        }
    }

    /// The selection changed and nothing else: the gizmo moves, the scene does not rebuild.
    pub(crate) fn sync_selection(&mut self, cx: &mut Context<Self>) {
        let Some(preview) = self.preview.clone() else { return };
        let at = self.selected_placement().map(|(_, _, t)| place::position(&t));
        preview.update(cx, |p, cx| p.set_selection(at, cx));
    }

    pub(crate) fn preview_body(&mut self, cx: &mut Context<Self>) -> AnyElement {
        // A unit test must not start a renderer (it needs the engine's implementation libraries).
        if cfg!(test) {
            return div().size_full().p_3().child("The preview does not run under test.").into_any_element();
        }
        if self.preview.is_none() {
            let Some(doc) = self.doc() else { return div().into_any_element() };
            let Some(project) = doc.root.clone() else {
                return div().size_full().p_3().child("The preview needs the plant to be in an open project.").into_any_element();
            };
            let b = doc.bounds;
            let scene = crate::preview::PreviewScene {
                plant: crate::preview::mesh_beside(&doc.shown(&doc.path)),
                radius: b.map_or(1.0, |b| (b.max[0] - b.min[0]).max(b.max[2] - b.min[2]) * 0.5),
                height: b.map_or(1.0, |b| b.max[1] - b.min[1]),
                placements: doc.placements().into_iter().filter(|(p, _)| !self.hidden.contains(p)).map(|(_, t)| t).collect(),
                project,
                // The Clade path draws only in a layer with virtual geometry on (the project mode stays off).
                virtual_geometry: true,
                revision: 0,
            };
            let origin = self.origin;
            let preview = cx.new(|cx| crate::preview::PlantPreview::new(scene, origin, cx));
            let sub = cx.subscribe(&preview, |this, _, event: &crate::preview::PreviewEvent, cx| this.preview_event(*event, cx));
            self.subs.push(sub);
            self.preview = Some(preview);
        }
        let overlay = self.why_overlay(cx);
        let chrome = self.viewport_chrome(cx);
        let status = self.viewport_status(cx);
        match self.preview.clone() {
            Some(p) => ui::v_flex()
                .size_full()
                .child(div().flex_1().min_h_0().relative().child(self.wipe_view(p, cx)).children(chrome).children(self.wipe_labels(cx)).when_some(overlay, |d, o| d.child(o)))
                .child(status)
                .into_any_element(),
            None => div().into_any_element(),
        }
    }

    /// The gizmo moved the selected placement: one edit per drag (the drag's later steps replace it).
    fn preview_event(&mut self, event: crate::preview::PreviewEvent, cx: &mut Context<Self>) {
        match event {
            crate::preview::PreviewEvent::Forced(f) => self.set_forced(f, cx),
            crate::preview::PreviewEvent::DragEnd => {
                self.gizmo_drag = None;
                self.sync_preview(cx);
            }
            crate::preview::PreviewEvent::Drag { axis, delta } => {
                let Some((_, proto, t)) = self.selected_placement() else { return };
                let drag = self.gizmo_drag.get_or_insert(GizmoDrag { prototype: proto, start: t, total: 0.0, made: false });
                drag.total += delta;
                let (prototype, start, total, made) = (drag.prototype, drag.start, drag.total, drag.made);
                drag.made = true;
                if made {
                    self.history.undo();
                }
                let key = self.key_of(prototype, &start);
                self.history.push(Edit::Move { key, to: place::translate(&start, axis, total) });
                self.dirty = true;
                self.recompute();
                cx.notify();
            }
        }
    }
}
