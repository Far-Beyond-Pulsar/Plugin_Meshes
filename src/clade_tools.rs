//! The Clade editor's numbers as MCP tools (`.agents/CLADE_EDITOR_PLAN.md`, C1): `clade_report` and `clade_why`.
//!
//! Both open the plant the way the Clade editor does (`clade_editor::document::Document::open`) and answer from
//! the same functions the Levels panel calls (`clade_editor::distance`), so an agent reads the numbers a person
//! sees. Neither needs the UI thread or a window; they read the files (a plant source and its cooked Clade).

use std::path::PathBuf;

use clade_editor::distance::{report_json, why_json, View, DISTANCES};
use clade_editor::document::Document;
use helio_clade_format::thinning::Tuning;
use pulsar_mcp::{Annotations, McpToolRegistration, ToolResult};
use serde_json::{json, Value};

/// The arguments of `clade_report`.
const REPORT_SCHEMA: &str = r#"{
  "type": "object",
  "properties": {
    "path": { "type": "string", "description": "A .plantsrc or .clade file: absolute, or relative to the open project." },
    "distances": { "type": "array", "items": { "type": "number" }, "description": "Camera distances in metres from the plant (default 2, 5, 10, 20, 40, 80, 160, 320)." },
    "fov_degrees": { "type": "number", "description": "Vertical field of view in degrees (default 60)." },
    "height_px": { "type": "number", "description": "Screen height in pixels (default 1080)." },
    "frame": { "type": "integer", "description": "The frame temporal thinning rotates by; omit for a still frame." },
    "use_plant_tuning": { "type": "boolean", "description": "Decide with the cooked tuning of the plant itself (default true)." }
  },
  "required": ["path"]
}"#;

/// The arguments of `clade_why`.
const WHY_SCHEMA: &str = r#"{
  "type": "object",
  "properties": {
    "path": { "type": "string", "description": "A .plantsrc or .clade file: absolute, or relative to the open project." },
    "placement": { "type": "integer", "description": "Index into the placements of the plant (0-based)." },
    "piece": { "type": "integer", "description": "Index into the pieces of the placed prototype (0-based)." },
    "distance": { "type": "number", "description": "Camera distance in metres from the plant (default 20)." },
    "fov_degrees": { "type": "number", "description": "Vertical field of view in degrees (default 60)." },
    "height_px": { "type": "number", "description": "Screen height in pixels (default 1080)." },
    "frame": { "type": "integer", "description": "The frame temporal thinning rotates by; omit for a still frame." },
    "use_plant_tuning": { "type": "boolean", "description": "Decide with the cooked tuning of the plant itself (default true)." }
  },
  "required": ["path", "placement", "piece"]
}"#;

/// What a call names: the document and the view it is for.
fn open(arguments: &Value) -> Result<(Document, View), String> {
    let given = arguments.get("path").and_then(Value::as_str).ok_or("`path` is required: a .plantsrc or .clade file")?;
    let project = engine_state::get_project_path().map(PathBuf::from);
    let path = match &project {
        Some(p) => p.join(given),
        None => PathBuf::from(given),
    };
    if !engine_fs::virtual_fs::is_file(&path) {
        return Err(format!("{} does not exist", path.display()));
    }
    let doc = Document::open(&path, project.as_deref());
    if doc.cooked.is_none() {
        let why = if doc.problems.is_empty() { "no cooked Clade for this plant (cook it first)".to_string() } else { doc.problems.join("; ") };
        return Err(format!("{}: {why}", path.display()));
    }
    let number = |key: &str, default: f32| arguments.get(key).and_then(Value::as_f64).map_or(default, |v| v as f32);
    let view = View {
        distance: number("distance", 20.0),
        fov_degrees: number("fov_degrees", 60.0),
        height_px: number("height_px", 1080.0),
        frame: arguments.get("frame").and_then(Value::as_u64).map(|f| f as u32),
        use_plant_tuning: arguments.get("use_plant_tuning").and_then(Value::as_bool).unwrap_or(true),
        ..View::default()
    };
    Ok((doc, view))
}

fn arguments_of(text: &str) -> Result<Value, ToolResult> {
    serde_json::from_str(if text.trim().is_empty() { "{}" } else { text }).map_err(|e| ToolResult::error(format!("the arguments are not JSON: {e}")))
}

fn report(arguments: &str) -> ToolResult {
    let arguments = match arguments_of(arguments) {
        Ok(a) => a,
        Err(e) => return e,
    };
    let (doc, view) = match open(&arguments) {
        Ok(x) => x,
        Err(e) => return ToolResult::error(e),
    };
    let distances: Vec<f32> = match arguments.get("distances").and_then(Value::as_array) {
        Some(list) => list.iter().filter_map(Value::as_f64).map(|d| d as f32).collect(),
        None => DISTANCES.to_vec(),
    };
    if distances.is_empty() {
        return ToolResult::error("`distances` must hold at least one number (metres)");
    }
    match report_json(&doc, &view, &Tuning::DEFAULT, &distances) {
        Some(levels) => ToolResult::json(&json!({ "plant": doc.chip(), "levels": levels })),
        None => ToolResult::error("the plant's placements name a prototype its cooked file does not have (re-cook it)"),
    }
}

fn why(arguments: &str) -> ToolResult {
    let arguments = match arguments_of(arguments) {
        Ok(a) => a,
        Err(e) => return e,
    };
    let (doc, view) = match open(&arguments) {
        Ok(x) => x,
        Err(e) => return ToolResult::error(e),
    };
    let index = |key: &str| arguments.get(key).and_then(Value::as_u64).map(|v| v as usize);
    let (Some(placement), Some(piece)) = (index("placement"), index("piece")) else {
        return ToolResult::error("`placement` and `piece` are required (indexes into the plant's placements and the prototype's pieces)");
    };
    match why_json(&doc, &view, &Tuning::DEFAULT, placement, piece) {
        Some(v) => ToolResult::json(&v),
        None => ToolResult::error(format!("no piece {piece} in placement {placement} (or no cooked Clade)")),
    }
}

/// Adds the two tools (from the plugin's `editor::build`).
pub(crate) fn add(p: &mut pulsar_plugins::PluginBuilder) {
    p.add(McpToolRegistration {
        origin: p.origin(),
        name: "clade_report",
        title: "Clade: what a plant draws at distances",
        description: "For a plant (.plantsrc or its cooked .clade) what its Clade draws as the camera moves away: per distance the pieces placed, the pieces drawn and thinned, triangles drawn against level 0, the pieces and triangles per level, the worst error shown in pixels and the pieces still over the pixel error. The numbers the Clade editor's Levels panel shows, from the same code the GPU's decision is checked against. Defaults to the panel's eight distances (2 to 320 m); pass `distances` for others. Read-only. Call `clade_why` next to see why one piece takes its level.",
        input_schema: REPORT_SCHEMA,
        annotations: Annotations::READ_ONLY,
        call: report,
    });
    p.add(McpToolRegistration {
        origin: p.origin(),
        name: "clade_why",
        title: "Clade: why a piece takes its level",
        description: "Why one piece of one placement of a plant is drawn as it is from `distance` metres: its level, enlargement, tube widening and the numbers behind them (the distance, the error against the pixel error, the cheaper levels refused, the thinning test and its rank). The Levels panel's \"Why this level\" readout, from the same `clade_editor::distance::why`. `placement` is an index into the plant's placements and `piece` into its prototype's pieces. Read-only.",
        input_schema: WHY_SCHEMA,
        annotations: Annotations::READ_ONLY,
        call: why,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The schemas are JSON objects that require what the tools read.
    #[test]
    fn the_schemas_are_json_and_require_what_the_tools_read() {
        for (schema, required) in [(REPORT_SCHEMA, &["path"][..]), (WHY_SCHEMA, &["path", "placement", "piece"][..])] {
            let v: Value = serde_json::from_str(schema).expect("a JSON schema");
            assert_eq!(v["type"], "object");
            let need: Vec<&str> = v["required"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
            assert_eq!(need, required);
            for key in required {
                assert!(v["properties"][key]["description"].is_string(), "{key} needs a description");
            }
        }
    }

    /// A bad call answers with an error a model can act on, never a panic.
    #[test]
    fn bad_calls_answer_with_errors() {
        for (call, args) in [(report as fn(&str) -> ToolResult, "{}"), (report, "not json"), (report, r#"{"path":"/nowhere/missing.plantsrc"}"#), (why, r#"{"path":"/nowhere/missing.plantsrc","placement":0,"piece":0}"#)] {
            let r = call(args);
            assert!(r.is_error, "{args}");
            assert!(!r.content.is_empty());
        }
    }
}
