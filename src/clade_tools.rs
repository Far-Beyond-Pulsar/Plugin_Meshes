//! The Clade editor's numbers as MCP tools (`docs/public/docs/engine-dev/geometry/clade-editor-plan.md`, C1): `clade_report` and `clade_why`,
//! and `clade_frame_report`, what the running renderers' Clade culls count, beside what each render runtime's
//! frame statistics say of the classic meshes and the impostors.
//!
//! Both open the plant the way the Clade editor does (`clade_editor::document::Document::open`) and answer from
//! `clade_editor::distance`, the CPU twin of the GPU's decision. With `parts` or `compare`, `clade_report` also
//! answers what the editor's window shows (`clade_editor::model::build` and `measure`). Neither needs the UI thread
//! or a window; they read the files (a plant source and its cooked Clade).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::Duration;

use asset_preparation::JobState;
use clade_editor::distance::{DISTANCES, View, report_json, why_json};
use clade_editor::document::Document;
use clade_editor::look::{self, Sort};
use clade_editor::model::{self, Level, Model};
use clade_editor::words::Build;
use editor_task_queue::{TaskDescription, TaskDuration};
use engine_fs::project_path::{Access, in_project};
use helio_clade_format::thinning::Tuning;
use pulsar_mcp::{Annotations, McpToolRegistration, ToolResult};
use serde_json::{Value, json};

/// The arguments of `clade_report`.
const REPORT_SCHEMA: &str = r#"{
  "type": "object",
  "properties": {
    "path": { "type": "string", "description": "A .plantsrc or .clade file in the open project: relative to it, or in full." },
    "distances": { "type": "array", "items": { "type": "number" }, "description": "Camera distances in metres from the plant (default 2, 5, 10, 20, 40, 80, 160, 320)." },
    "fov_degrees": { "type": "number", "description": "Vertical field of view in degrees (default 60)." },
    "height_px": { "type": "number", "description": "Screen height in pixels (default 1080)." },
    "frame": { "type": "integer", "description": "The frame temporal thinning rotates by; omit for a still frame." },
    "use_plant_tuning": { "type": "boolean", "description": "Decide with the cooked tuning of the plant itself (default true)." },
    "parts": { "type": "boolean", "description": "Also answer the plant's building blocks and pieces, what needs attention and how its build stands. Works for a plant that is not built." },
    "compare": { "type": "boolean", "description": "Also compare the plant with the original mesh beside it (outline and area at 10, 25, 60 and 150 m). Takes seconds." },
    "search": { "type": "string", "description": "With `parts`: list only the blocks and pieces this names (a piece name, \"leaves\", \"bark\", a block name)." }
  },
  "required": ["path"]
}"#;

/// The most blocks and the most pieces `clade_report` lists.
const MAX_LISTED: usize = 100;

/// How long `clade_report` waits for the comparison before it gives it up.
const COMPARE_LIMIT: Duration = Duration::from_secs(60);

/// The arguments of `clade_why`.
const WHY_SCHEMA: &str = r#"{
  "type": "object",
  "properties": {
    "path": { "type": "string", "description": "A .plantsrc or .clade file in the open project: relative to it, or in full." },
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

/// The arguments of `clade_frame_report`.
const FRAME_SCHEMA: &str = r#"{
  "type": "object",
  "properties": {
    "lease_seconds": { "type": "number", "description": "How long the renderers keep counting after this call (default 10, 1 to 600)." }
  }
}"#;

/// The lease a `clade_frame_report` call asks for, from its arguments.
fn lease(arguments: &Value) -> std::time::Duration {
    let seconds = arguments
        .get("lease_seconds")
        .and_then(Value::as_f64)
        .filter(|s| s.is_finite())
        .unwrap_or(10.0);
    std::time::Duration::from_secs_f64(seconds.clamp(1.0, 600.0))
}

/// What a render runtime's frame statistics say of the two farther tiers. `None` (JSON `null`): the renderer
/// has not counted it, which is not zero.
///
/// The classic meshes have no counter of their own: `vertices_all_geometry` is every draw of the renderer that
/// counts vertices (meshes, foliage, other passes; not the Clade compute raster), so it bounds them from above.
/// Impostors are counted as instances, not triangles; their fragments only while the pixel counts are on.
fn tiers(label: &str, stats: &[(String, u64)]) -> Value {
    use helio_mesh_api::stats as mesh;
    let get = |name: &str| stats.iter().find(|(n, _)| n == name).map(|(_, v)| *v);
    json!({
        "renderer": label,
        "classic": {
            "vertices_all_geometry": get("vertices"),
            "mesh_draws": get(mesh::DRAWS),
        },
        "impostor": {
            "instances": get(mesh::IMPOSTOR_INSTANCES),
            "instances_with_atlas_drawn_as_geometry": get(mesh::IMPOSTOR_AS_GEOMETRY),
            "fragments": get(mesh::IMPOSTOR_FRAGMENTS),
        },
    })
}

fn frame_report(arguments: &str) -> ToolResult {
    let arguments = match arguments_of(arguments) {
        Ok(a) => a,
        Err(e) => return e,
    };
    let renderers: Vec<Value> =
        meshes_component::virtual_geometry_host::clade_frame_reports(lease(&arguments))
            .into_iter()
            .map(|sample| match sample {
                None => Value::Null,
                Some((sample, r)) => {
                    let (clusters, triangles) = r.totals();
                    json!({
                        "sample": sample,
                        "clusters": clusters,
                        "triangles": triangles,
                        "level_clusters": r.level_clusters,
                        "level_triangles": r.level_triangles,
                        "instances_walked": r.instances_walked,
                        "instances_not_ready": r.instances_not_ready,
                        "instances_drawn_as_impostor": r.instances_impostor,
                        "clusters_kept": r.clusters_kept,
                        "clusters_thinned": r.clusters_thinned,
                        "clusters_enlarged_under_2x": r.clusters_enlarged,
                        "clusters_enlarged_2x_or_more": r.clusters_enlarged_more,
                    })
                }
            })
            .collect();
    let frame_tiers: Vec<Value> = engine_backend::services::render_runtimes::global()
        .performance(std::time::Duration::ZERO)
        .iter()
        .map(|runtime| tiers(&runtime.label, &runtime.stats))
        .collect();
    if renderers.is_empty() && frame_tiers.is_empty() {
        return ToolResult::error("no renderer is running (open a level with a viewport)");
    }
    ToolResult::json(&json!({ "clade": renderers, "frame_tiers": frame_tiers }))
}

/// What a call names: the document and the view it is for. Refused when the plant has no cooked Clade.
fn open(arguments: &Value) -> Result<(Document, View), String> {
    let (doc, view) = load(arguments)?;
    if doc.cooked.is_none() {
        let why = if doc.problems.is_empty() {
            "no cooked Clade for this plant (cook it first)".to_string()
        } else {
            doc.problems.join("; ")
        };
        return Err(format!("{}: {why}", doc.path.display()));
    }
    Ok((doc, view))
}

/// The document a call names, cooked or not, and the view it is for.
fn load(arguments: &Value) -> Result<(Document, View), String> {
    let given = arguments
        .get("path")
        .and_then(Value::as_str)
        .ok_or("`path` is required: a .plantsrc or .clade file")?;
    let project = engine_state::get_project_path().map(PathBuf::from);
    let path = match &project {
        Some(p) => {
            in_project(p, Path::new(given), Access::Read)
                .map_err(|refused| refused.to_string())?
                .path
        }
        None => PathBuf::from(given),
    };
    if !engine_fs::virtual_fs::is_file(&path) {
        return Err(format!("{} does not exist", path.display()));
    }
    let doc = Document::open(&path, project.as_deref());
    let number = |key: &str, default: f32| {
        arguments
            .get(key)
            .and_then(Value::as_f64)
            .map_or(default, |v| v as f32)
    };
    let view = View {
        distance: number("distance", 20.0),
        fov_degrees: number("fov_degrees", 60.0),
        height_px: number("height_px", 1080.0),
        frame: arguments
            .get("frame")
            .and_then(Value::as_u64)
            .map(|f| f as u32),
        use_plant_tuning: arguments
            .get("use_plant_tuning")
            .and_then(Value::as_bool)
            .unwrap_or(true),
        ..View::default()
    };
    Ok((doc, view))
}

fn arguments_of(text: &str) -> Result<Value, ToolResult> {
    serde_json::from_str(if text.trim().is_empty() { "{}" } else { text })
        .map_err(|e| ToolResult::error(format!("the arguments are not JSON: {e}")))
}

fn report(arguments: &str) -> ToolResult {
    let arguments = match arguments_of(arguments) {
        Ok(a) => a,
        Err(e) => return e,
    };
    let (parts, compare) = match (flag(&arguments, "parts"), flag(&arguments, "compare")) {
        (Ok(parts), Ok(compare)) => (parts, compare),
        (Err(e), _) | (_, Err(e)) => return ToolResult::error(e),
    };
    // The levels need a cooked Clade; the parts and the comparison do not.
    let loaded = if parts || compare {
        load(&arguments).and_then(|(doc, view)| plant_file(&doc).map(|()| (doc, view)))
    } else {
        open(&arguments)
    };
    let (doc, view) = match loaded {
        Ok(x) => x,
        Err(e) => return ToolResult::error(e),
    };
    let distances: Vec<f32> = match arguments.get("distances").and_then(Value::as_array) {
        Some(list) => list
            .iter()
            .filter_map(Value::as_f64)
            .map(|d| d as f32)
            .collect(),
        None => DISTANCES.to_vec(),
    };
    if distances.is_empty() {
        return ToolResult::error("`distances` must hold at least one number (metres)");
    }
    let levels = report_json(&doc, &view, &Tuning::DEFAULT, &distances);
    if !parts && !compare {
        return match levels {
            Some(levels) => ToolResult::json(&json!({ "plant": doc.chip(), "levels": levels })),
            None => ToolResult::error(
                "the plant's placements name a prototype its cooked file does not have (re-cook it)",
            ),
        };
    }
    let mut answer = json!({ "plant": doc.chip(), "levels": levels });
    let doc = Arc::new(doc);
    let mut model = model::build(&doc);
    if compare {
        let measured = match model.take() {
            Some(built) => compared(doc.clone(), built, COMPARE_LIMIT),
            None => Err("the plant's files do not read, so there is nothing to compare".into()),
        };
        match measured {
            Ok(measured) => {
                answer["compare"] = matches_json(&measured);
                model = Some(measured);
            }
            Err(e) => return ToolResult::error(e),
        }
    }
    if parts {
        let search = arguments
            .get("search")
            .and_then(Value::as_str)
            .unwrap_or("");
        answer["parts"] = parts_json(&doc, model.as_ref(), search);
    }
    ToolResult::json(&answer)
}

/// `arguments[key]`, false when absent.
fn flag(arguments: &Value, key: &str) -> Result<bool, String> {
    arguments.get(key).map_or(Ok(false), |value| {
        value
            .as_bool()
            .ok_or_else(|| format!("`{key}` must be true or false"))
    })
}

/// Refuses a document that was not opened from a plant's file.
fn plant_file(doc: &Document) -> Result<(), String> {
    let plant = doc.path.extension().is_some_and(|e| {
        e.eq_ignore_ascii_case(helio_clade_format::source::EXTENSION)
            || e.eq_ignore_ascii_case(helio_clade_format::cooked::EXTENSION)
    });
    plant
        .then_some(())
        .ok_or_else(|| format!("{} is not a .plantsrc or .clade", doc.path.display()))
}

/// `model` measured against its original, as the window measures it, in an editor task. Given up after `limit`.
fn compared(doc: Arc<Document>, model: Model, limit: Duration) -> Result<Model, String> {
    if model.original.is_none() {
        return Err(
            "`compare` needs an original mesh beside the plant (a .gltf, .glb, .fbx, .obj, .usd or .mesh of the same name)"
                .into(),
        );
    }
    let (send, receive) = mpsc::channel();
    let title = format!("Compare plant with its mesh: {}", model.name);
    let task = editor_task_queue::global().submit(
        TaskDescription::new(title, "meshes.clade_editor", TaskDuration::Long),
        move |task| {
            if let Some(measured) = model::measure_unless(&model, &doc, &|| task.is_cancelled()) {
                // Nobody listens once the call gave up.
                let _ = send.send(measured);
            }
            Ok(())
        },
    );
    let measured = receive.recv_timeout(limit).map_err(|error| match error {
        RecvTimeoutError::Timeout => {
            editor_task_queue::global().cancel(task);
            format!(
                "the comparison took more than {} s and was given up; nothing changed. Call again to start it anew",
                limit.as_secs()
            )
        }
        RecvTimeoutError::Disconnected => {
            "the comparison ended without a result (see its task's log)".to_string()
        }
    })?;
    if measured.matches.iter().all(Option::is_none) {
        let original = measured
            .original
            .as_ref()
            .map(|o| o.path.display().to_string());
        return Err(format!(
            "nothing could be compared: the geometry of the plant or of its original {} does not read",
            original.unwrap_or_default()
        ));
    }
    Ok(measured)
}

fn matches_json(model: &Model) -> Value {
    let at = model::DISTANCES
        .iter()
        .zip(&model.matches)
        .map(|(distance, found)| {
            json!({
                "distance_m": distance,
                "outline": found.map(|m| m.outline),
                "area": found.map(|m| m.area),
            })
        });
    Value::Array(at.collect())
}

fn levels_json(levels: &[Level]) -> Value {
    let levels = levels
        .iter()
        .map(|l| json!({ "triangles": l.triangles, "used_from_m": l.used_from }));
    Value::Array(levels.collect())
}

/// Whether the plant's build is current, and how a preparation job of it stands.
fn build_json(doc: &Document) -> (&'static str, Value) {
    let state = match Build::of(Some(doc), None) {
        Build::Current { .. } => "up_to_date",
        Build::Missing => "missing",
        Build::NoSource => "no_source",
        _ => "out_of_date",
    };
    let job = doc
        .source
        .as_ref()
        .and_then(|source| meshes_component::clade_prepare::job_key(&source.info.path).ok())
        .and_then(|key| asset_preparation::job_state(&key));
    (state, job.map_or(Value::Null, |job| job_json(&job)))
}

pub(crate) fn job_json(job: &JobState) -> Value {
    match job {
        JobState::Queued => json!({ "state": "queued" }),
        JobState::Running { progress } => json!({ "state": "running", "progress": progress }),
        JobState::Failed(reason) => json!({ "state": "failed", "reason": reason }),
    }
}

/// What the window's parts list and inspector show. A piece's `placement` and `piece` are the numbers `clade_why`
/// takes (`null` without a cooked Clade): one placement of the plant that draws it, and its place in that
/// placement's prototype.
fn parts_json(doc: &Document, model: Option<&Model>, search: &str) -> Value {
    let (build, job) = build_json(doc);
    let mut out = json!({
        "build": build,
        "job": job,
        "problems": doc.problems,
    });
    let Some(model) = model else { return out };
    // The cooked file the window takes the pieces from, if it does.
    let cooked = doc.cooked.as_ref().map(|c| &c.plant).filter(|c| {
        (doc.source.as_ref()).is_none_or(|s| s.plant.prototypes.len() == c.prototypes.len())
    });
    let placements = doc.placements();
    let why = |mesh: u32, prototype: u32| {
        let cooked = cooked?;
        let placement = placements.iter().position(|(p, _)| *p == prototype)?;
        let piece = cooked
            .prototypes
            .get(prototype as usize)?
            .pieces
            .iter()
            .position(|piece| piece.mesh == mesh)?;
        Some((placement, piece))
    };
    // In the model's own order, whatever the sort.
    let mut blocks = look::listed(model, search, Sort::Name, 0);
    blocks.sort_unstable();
    let mut seen = vec![false; model.pieces.len()];
    let pieces: Vec<usize> = blocks
        .iter()
        .flat_map(|&b| look::kept(model, search, b))
        .filter(|&p| !std::mem::replace(&mut seen[p], true))
        .collect();
    let listed_blocks: Vec<Value> = blocks
        .iter()
        .take(MAX_LISTED)
        .map(|&b| {
            let block = &model.blocks[b];
            json!({
                "name": block.name,
                "copies": block.copies,
                "pieces_placed": block.placed,
                "leaves": block.leaves,
                "size_m": block.size,
                "levels": levels_json(&block.levels),
            })
        })
        .collect();
    let listed_pieces: Vec<Value> = pieces
        .iter()
        .take(MAX_LISTED)
        .map(|&p| {
            let piece = &model.pieces[p];
            let block = &model.blocks[piece.block];
            let at = why(piece.mesh, block.prototype);
            json!({
                "name": piece.name,
                "block": block.name,
                "leaf": piece.leaf,
                "copies": piece.copies,
                "size_m": piece.size,
                "placement": at.map(|a| a.0),
                "piece": at.map(|a| a.1),
                "levels": levels_json(&piece.levels),
            })
        })
        .collect();
    let attention: Vec<Value> = model
        .concerns
        .iter()
        .map(|c| json!({ "serious": c.serious, "title": c.title, "detail": c.detail }))
        .collect();
    out["original"] = model.original.as_ref().map_or(
        Value::Null,
        |o| json!({ "path": o.path.display().to_string(), "triangles": o.triangles }),
    );
    out["attention"] = Value::Array(attention);
    out["blocks"] = Value::Array(listed_blocks);
    out["block_count"] = blocks.len().into();
    out["pieces"] = Value::Array(listed_pieces);
    out["piece_count"] = pieces.len().into();
    out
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
    let index = |key: &str| {
        arguments
            .get(key)
            .and_then(Value::as_u64)
            .map(|v| v as usize)
    };
    let (Some(placement), Some(piece)) = (index("placement"), index("piece")) else {
        return ToolResult::error(
            "`placement` and `piece` are required (indexes into the plant's placements and the prototype's pieces)",
        );
    };
    match why_json(&doc, &view, &Tuning::DEFAULT, placement, piece) {
        Some(v) => ToolResult::json(&v),
        None => ToolResult::error(format!(
            "no piece {piece} in placement {placement} (or no cooked Clade)"
        )),
    }
}

/// Adds the tools (from the plugin's `editor::build`).
pub(crate) fn add(p: &mut pulsar_plugins::PluginBuilder) {
    p.add(McpToolRegistration {
        origin: p.origin(),
        name: "clade_report",
        title: "Clade: what a plant draws at distances",
        description: "For a plant (.plantsrc or its cooked .clade) what its Clade draws as the camera moves away: per distance the pieces placed, the pieces drawn and thinned, triangles drawn against level 0, the pieces and triangles per level, the worst error shown in pixels and the pieces still over the pixel error. From the same code the GPU's decision is checked against. Defaults to eight distances (2 to 320 m); pass `distances` for others. `parts: true` adds what the Clade editor shows: building blocks and pieces with names, copies and detail levels (at most 100 of each, with the totals; `search` narrows), what needs attention, whether the build is up_to_date, out_of_date, missing or no_source, and the state of a build job (queued, running, failed). `compare: true` adds how much of the outline matches the original mesh beside the plant and the area covered against it, at 10, 25, 60 and 150 m (seconds; gives up after 60). With either, a plant that is not built is answered too, with `levels` null. Read-only. Call `clade_why` next with a piece's `placement` and `piece` to see why it takes its level.",
        input_schema: REPORT_SCHEMA,
        annotations: Annotations::READ_ONLY,
        call: report,
    });
    p.add(McpToolRegistration {
        origin: p.origin(),
        name: "clade_why",
        title: "Clade: why a piece takes its level",
        description: "Why one piece of one placement of a plant is drawn as it is from `distance` metres: its level, enlargement, tube widening and the numbers behind them (the distance, the error against the pixel error, the cheaper levels refused, the thinning test and its rank). `placement` is an index into the plant's placements and `piece` into its prototype's pieces. Read-only.",
        input_schema: WHY_SCHEMA,
        annotations: Annotations::READ_ONLY,
        call: why,
    });
    p.add(McpToolRegistration {
        origin: p.origin(),
        name: "clade_frame_report",
        title: "Clade: what the last frame drew",
        description: "Asks every running renderer to count what its Clade cull emits and returns each one's latest sample: clusters and triangles drawn per cooked level, plants walked, not yet resident and left to impostors, clusters kept, thinned and enlarged. `clade` is the near tier, one entry a Clade cull, not named after its renderer (a Clade preview open beside the level has one of its own). `frame_tiers` names each render runtime and gives the other tiers from its frame statistics: impostor instances (and fragments while pixel counts are on; no triangle count), and for classic meshes only the renderer's total vertices over all geometry, since they have no counter of their own. The first call starts the counting and returns null; call again after a moment with the viewport drawing (`sample` grows with each new count). Read-only.",
        input_schema: FRAME_SCHEMA,
        annotations: Annotations::READ_ONLY,
        call: frame_report,
    });
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The schemas are JSON objects that require what the tools read.
    #[test]
    fn the_schemas_are_json_and_require_what_the_tools_read() {
        for (schema, required) in [
            (REPORT_SCHEMA, &["path"][..]),
            (WHY_SCHEMA, &["path", "placement", "piece"][..]),
        ] {
            let v: Value = serde_json::from_str(schema).expect("a JSON schema");
            assert_eq!(v["type"], "object");
            let need: Vec<&str> = v["required"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(Value::as_str)
                .collect();
            assert_eq!(need, required);
            for key in required {
                assert!(
                    v["properties"][key]["description"].is_string(),
                    "{key} needs a description"
                );
            }
        }
    }

    /// One leaf strip and one twig in a prototype placed twice: enough for the cook and the window's lists.
    pub(crate) fn plant_source(second_at: f32) -> Vec<u8> {
        use helio_clade_format::source::{
            MaterialRole, Piece, Placement, PlantSource, Prototype, SourceMaterial, SourceMesh,
            SourceVertex,
        };
        let strip = |length: f32, width: f32, material: u32| {
            let mut mesh = SourceMesh::default();
            let n = 8u32;
            for i in 0..=n {
                let t = i as f32 / n as f32;
                for side in [-0.5f32, 0.5] {
                    mesh.vertices.push(SourceVertex {
                        position: [width * side, length * t, 0.002 * (t * 5.0).sin()],
                        normal: [0.0, 0.0, 1.0],
                        uv: [side + 0.5, t],
                    });
                }
            }
            for i in 0..n {
                let a = 2 * i;
                mesh.triangles.push([a, a + 1, a + 3]);
                mesh.triangles.push([a, a + 3, a + 2]);
            }
            mesh.triangle_material = vec![material; mesh.triangles.len()];
            mesh
        };
        let material = |name: &str, role| SourceMaterial {
            name: name.into(),
            role,
            albedo: String::new(),
            base_color: [0.3; 3],
            alpha_cutoff: None,
            two_sided: true,
            opacity: None,
        };
        let at = |x: f32| {
            [
                [1.0, 0.0, 0.0, x],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ]
        };
        PlantSource {
            materials: vec![
                material("bark", MaterialRole::Solid),
                material("leaf", MaterialRole::Foliage),
            ],
            meshes: vec![strip(0.5, 0.02, 0), strip(0.08, 0.04, 1)],
            prototypes: vec![Prototype {
                pieces: vec![
                    Piece {
                        mesh: 0,
                        transform: at(0.0),
                    },
                    Piece {
                        mesh: 1,
                        transform: at(0.05),
                    },
                ],
            }],
            placements: vec![
                Placement {
                    prototype: 0,
                    transform: at(0.0),
                },
                Placement {
                    prototype: 0,
                    transform: at(second_at),
                },
            ],
        }
        .encode()
        .expect("a small source encodes")
    }

    pub(crate) fn write(path: &Path, bytes: &[u8]) {
        engine_fs::virtual_fs::write_file(path, bytes).expect("a test file is written");
    }

    fn json_of(result: &ToolResult) -> Value {
        match result.content.first() {
            Some(pulsar_mcp::Content::Text(text)) => {
                serde_json::from_str(text).expect("a JSON answer")
            }
            _ => panic!("no text answer"),
        }
    }

    /// A plant that is not built answers its parts; once built, its pieces carry the numbers `clade_why` takes.
    #[test]
    fn parts_are_listed_before_and_after_the_build() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shrub.plantsrc");
        write(&path, &plant_source(0.3));
        let named = |extra: Value| {
            let mut arguments = json!({ "path": path.display().to_string() });
            for (k, v) in extra.as_object().unwrap() {
                arguments[k] = v.clone();
            }
            arguments.to_string()
        };

        assert!(report(&named(json!({}))).is_error, "not built, as before");
        let answer = json_of(&report(&named(json!({ "parts": true }))));
        assert!(answer["levels"].is_null());
        let parts = &answer["parts"];
        assert_eq!(parts["build"], "missing");
        assert_eq!(parts["piece_count"], 2);
        assert!(parts["pieces"][0]["placement"].is_null());
        let none = json_of(&report(&named(
            json!({ "parts": true, "search": "nothing" }),
        )));
        assert_eq!(none["parts"]["piece_count"], 0);
        let leaves = json_of(&report(&named(
            json!({ "parts": true, "search": "leaves" }),
        )));
        assert_eq!(leaves["parts"]["piece_count"], 1);
        assert!(
            report(&named(json!({ "compare": true }))).is_error,
            "no original beside it"
        );
        assert!(report(&named(json!({ "parts": 1 }))).is_error);

        meshes_component::clade_prepare::rebuild(dir.path(), &path)
            .unwrap()
            .wait()
            .expect("the plant builds");
        let parts = json_of(&report(&named(json!({ "parts": true }))))["parts"].clone();
        assert_eq!(parts["build"], "up_to_date");
        assert!(parts["job"].is_null());
        for piece in parts["pieces"].as_array().unwrap() {
            let arguments =
                named(json!({ "placement": piece["placement"], "piece": piece["piece"] }));
            assert!(!why(&arguments).is_error, "{piece}");
        }
    }

    #[test]
    fn a_comparison_given_up_stops_and_one_that_cannot_be_made_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shrub.plantsrc");
        write(&path, &plant_source(0.4));
        let doc = Arc::new(Document::open(&path, None));
        let mut built = model::build(&doc).expect("the source reads");
        assert!(model::measure_unless(&built, &doc, &|| true).is_none());
        // An original that is named and does not read gives no numbers.
        built.original = Some(model::Original {
            path: dir.path().join("shrub.glb"),
            triangles: 1,
        });
        let error = compared(doc, built, COMPARE_LIMIT).unwrap_err();
        assert!(error.contains("shrub.glb"), "{error}");
    }

    #[test]
    fn a_tier_nothing_counted_is_null_not_zero() {
        let stats = [
            ("vertices".to_string(), 300),
            ("meshes.impostor.instances".to_string(), 0),
        ];
        let v = tiers("Level viewport", &stats);
        assert_eq!(v["renderer"], "Level viewport");
        assert_eq!(v["classic"]["vertices_all_geometry"], 300);
        assert_eq!(v["impostor"]["instances"], 0);
        assert!(v["impostor"]["fragments"].is_null());
        assert!(v["classic"]["mesh_draws"].is_null());
    }

    #[test]
    fn the_lease_is_bounded() {
        assert_eq!(lease(&json!({})).as_secs(), 10);
        assert_eq!(lease(&json!({ "lease_seconds": 0 })).as_secs(), 1);
        assert_eq!(lease(&json!({ "lease_seconds": 1.0e12 })).as_secs(), 600);
        assert!(serde_json::from_str::<Value>(FRAME_SCHEMA).is_ok());
    }

    /// A bad call answers with an error a model can act on, never a panic.
    #[test]
    fn bad_calls_answer_with_errors() {
        for (call, args) in [
            (report as fn(&str) -> ToolResult, "{}"),
            (report, "not json"),
            (report, r#"{"path":"/nowhere/missing.plantsrc"}"#),
            (
                why,
                r#"{"path":"/nowhere/missing.plantsrc","placement":0,"piece":0}"#,
            ),
        ] {
            let r = call(args);
            assert!(r.is_error, "{args}");
            assert!(!r.content.is_empty());
        }
    }
}
