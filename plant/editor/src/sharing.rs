//! Live multi-user editing of a plant's edit layer: placement edits, the plant's overrides and its material
//! overrides replicate field by field. The session's what-if settings, the tree, the selection and the camera
//! stay on this machine; the source and cooked files travel with file sync.

use std::collections::HashMap;
use std::path::PathBuf;

use gpui::*;
use serde_json::{json, Value};
use ui::collab::SharedModel;

use crate::document::Node;
use crate::edit::{self, Layer};
use crate::editing::layer_path;
use crate::editor::CladeEditor;

/// The fields that replicate.
pub(crate) const SHARED_FIELDS: &[&str] = &["overrides/**", "materials/**", "edits/**"];

impl SharedModel for CladeEditor {
    fn shared_file(&self, _cx: &App) -> Option<PathBuf> {
        if self.loading.is_some() || !self.can_edit() {
            return None;
        }
        self.doc().map(|d| layer_path(&d.path))
    }

    fn shared_snapshot(&self, cx: &App) -> Option<Value> {
        self.shared_file(cx)?;
        to_model(&self.layer())
    }

    fn shared_apply(&mut self, model: Value, window: &mut Window, cx: &mut Context<Self>) {
        let layer = match from_model(&model) {
            Ok(layer) => layer,
            Err(e) => {
                tracing::warn!("clade editor: others' edit layer was not taken: {e}");
                return;
            }
        };
        // Placements are selected by index: keep the selection on the same one.
        let selected = self.selected_placement().map(|(_, p, t)| self.key_of(p, &t));
        if layer.edits.as_slice() != self.history.active() {
            self.history.adopt(layer.edits);
            #[cfg(feature = "preview")]
            {
                self.gizmo_drag = None;
            }
        }
        // These stacks hold whole values: undoing one would take others' changes back with it.
        if layer.overrides != self.view.overrides {
            self.view.overrides = layer.overrides;
            self.overrides_undo.clear();
            self.overrides_redo.clear();
        }
        if layer.materials != self.materials {
            self.materials = layer.materials;
            self.materials_undo.clear();
            self.materials_redo.clear();
        }
        self.dirty = true;
        self.recompute();
        if let Some(key) = selected {
            let at = self.doc().and_then(|d| d.placements().iter().position(|(p, t)| self.key_of(*p, t) == key));
            self.selected = at.map_or(Node::Plant, |i| Node::Placement(i as u32));
            self.refresh_rows();
        }
        self.pos_synced = None;
        self.sync_position_inputs(window, cx);
        self.sync_preview(cx);
        cx.notify();
    }
}

impl CladeEditor {
    /// The layer as it would be saved, without the source hash it was made against.
    fn layer(&self) -> Layer {
        Layer { base: None, overrides: self.view.overrides, materials: self.materials.clone(), edits: self.history.active().to_vec() }
    }
}

/// The layer's JSON with every override present and an `id` on each list item.
fn to_model(layer: &Layer) -> Option<Value> {
    let mut model: Value = serde_json::from_slice(&edit::encode(layer).ok()?).ok()?;
    let overrides = model.get_mut("overrides")?.as_object_mut()?;
    overrides.entry("level_bias").or_insert(json!(1.0));
    for key in ["twig_cap", "part_px", "exponents"] {
        overrides.entry(key).or_insert(Value::Null);
    }
    for material in model.get_mut("materials")?.as_array_mut()? {
        let id = material.get("material")?.clone();
        material.as_object_mut()?.insert("id".into(), id);
    }
    // An edit's id is its content, numbered among equal ones.
    let mut seen: HashMap<u64, u32> = HashMap::new();
    for entry in model.get_mut("edits")?.as_array_mut()? {
        let hash = helio_clade_format::fnv1a64(entry.to_string().as_bytes());
        let n = seen.entry(hash).or_insert(0);
        entry.as_object_mut()?.insert("id".into(), Value::String(format!("{hash:016x}-{n}")));
        *n += 1;
    }
    model.as_object_mut()?.remove("version");
    Some(model)
}

fn from_model(model: &Value) -> Result<Layer, String> {
    let list = |key: &str| -> Vec<Value> {
        let mut items = model.get(key).and_then(Value::as_array).cloned().unwrap_or_default();
        for item in &mut items {
            if let Some(object) = item.as_object_mut() {
                object.remove("id");
                object.retain(|_, v| !v.is_null());
            }
        }
        items
    };
    let mut overrides = model.get("overrides").and_then(Value::as_object).cloned().unwrap_or_default();
    overrides.retain(|_, v| !v.is_null());
    let doc = json!({ "version": 1, "overrides": overrides, "materials": list("materials"), "edits": list("edits") });
    edit::decode(&serde_json::to_vec(&doc).map_err(|e| e.to_string())?)
}
