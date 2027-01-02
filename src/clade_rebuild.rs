//! `clade_rebuild`: the Clade editor's **Rebuild** as an MCP tool. It queues the cook the button queues
//! (`meshes_component::clade_prepare::rebuild`) and answers at once; `clade_report` with `parts` says how it goes on.
//! The tool keeps its own request for each plant, so that a second call joins it and `stop` gives up only that one.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use asset_preparation::{JobState, Ticket};
use engine_fs::project_path::{Access, in_project};
use helio_clade_format::{cooked, source};
use meshes_component::clade_prepare;
use pulsar_mcp::{Annotations, McpToolRegistration, ToolResult};
use serde_json::{Value, json};

use crate::clade_tools::job_json;

const SCHEMA: &str = r#"{
  "type": "object",
  "properties": {
    "path": { "type": "string", "description": "A .plantsrc file in the open project, or the .clade beside one." },
    "stop": { "type": "boolean", "description": "Give up this tool's request for the plant's build instead of asking for one." }
  },
  "required": ["path"]
}"#;

/// This tool's unfinished request for each plant source: its job's key and its ticket.
type Requests = HashMap<PathBuf, (String, Ticket)>;

static REQUESTS: Mutex<Option<Requests>> = Mutex::new(None);

/// The plant source the call names, checked to be in `project`: its Clade is written beside it.
fn plant_source(project: &Path, arguments: &Value) -> Result<PathBuf, String> {
    let given = arguments
        .get("path")
        .and_then(Value::as_str)
        .ok_or("`path` is required: a .plantsrc file of the project")?;
    let check = |path: &Path| {
        in_project(project, path, Access::Write)
            .map(|found| found.path)
            .map_err(|refused| refused.to_string())
    };
    let named = check(Path::new(given))?;
    let is = |extension: &str| {
        named
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case(extension))
    };
    if !is(source::EXTENSION) && !is(cooked::EXTENSION) {
        return Err(format!("{given} is not a .plantsrc or .clade"));
    }
    if !engine_fs::virtual_fs::is_file(&named) {
        return Err(format!("{given} does not exist"));
    }
    if is(source::EXTENSION) {
        return Ok(named);
    }
    let beside = check(&named.with_extension(source::EXTENSION))?;
    if !engine_fs::virtual_fs::is_file(&beside) {
        return Err(format!(
            "{given} has no source (a .plantsrc beside it), so it cannot be rebuilt"
        ));
    }
    Ok(beside)
}

/// How the request `ticket` for the job of `key` stands.
fn state_of(key: &str, ticket: Option<&Ticket>) -> Value {
    match ticket.and_then(Ticket::poll) {
        Some(Ok(())) => json!({ "state": "done" }),
        Some(Err(reason)) => json!({ "state": "failed", "reason": reason }),
        // Nothing queued, running or failed: it ended well.
        None => asset_preparation::job_state(key)
            .map_or_else(|| json!({ "state": "done" }), |job| job_json(&job)),
    }
}

fn answer(key: &str, job: Value) -> Value {
    let mut answer = json!({ "key": key });
    for (name, value) in job.as_object().into_iter().flatten() {
        answer[name] = value.clone();
    }
    answer
}

fn rebuild(project: &Path, arguments: &Value) -> Result<Value, String> {
    let stop = match arguments.get("stop") {
        None => false,
        Some(value) => value.as_bool().ok_or("`stop` must be true or false")?,
    };
    let path = plant_source(project, arguments)?;
    let mut requests = REQUESTS.lock().unwrap_or_else(PoisonError::into_inner);
    let requests = requests.get_or_insert_with(Requests::new);
    requests.retain(|_, (_, ticket)| ticket.poll().is_none());
    if stop {
        return Ok(match requests.remove(&path) {
            Some((key, ticket)) => {
                ticket.cancel();
                let goes_on = ticket.still_wanted();
                let job = match asset_preparation::job_state(&key) {
                    // Cancelled, and its task has not ended yet.
                    Some(JobState::Running { .. }) if !goes_on => json!({ "state": "stopping" }),
                    Some(job) => job_json(&job),
                    None => json!({ "state": "stopped" }),
                };
                let mut out = answer(&key, job);
                out["stopped"] = (!goes_on).into();
                out["note"] = if goes_on {
                    "this tool's request is given up; something else also asked for the build, so it goes on"
                } else {
                    "this tool's request was the only one, so the build is stopped"
                }
                .into();
                out
            }
            None => json!({
                "stopped": false,
                "note": "this tool has no unfinished request for this plant; a build asked for elsewhere goes on",
            }),
        });
    }
    let key = clade_prepare::job_key(&path)?;
    if let Some((held, ticket)) = requests.get(&path) {
        if *held == key {
            let mut out = answer(&key, state_of(&key, Some(ticket)));
            out["joined"] = true.into();
            return Ok(out);
        }
        // The source changed since: the earlier build is of what is gone.
        ticket.cancel();
        requests.remove(&path);
    }
    let joined = matches!(
        asset_preparation::job_state(&key),
        Some(JobState::Queued | JobState::Running { .. })
    );
    let ticket = clade_prepare::rebuild(project, &path)?;
    let mut out = answer(&key, state_of(&key, Some(&ticket)));
    out["joined"] = joined.into();
    requests.insert(path, (key, ticket));
    Ok(out)
}

fn call(arguments: &str) -> ToolResult {
    let text = if arguments.trim().is_empty() {
        "{}"
    } else {
        arguments
    };
    let arguments: Value = match serde_json::from_str(text) {
        Ok(value) => value,
        Err(e) => return ToolResult::error(format!("the arguments are not JSON: {e}")),
    };
    let Some(project) = engine_state::get_project_path() else {
        return ToolResult::error("no project is open");
    };
    match rebuild(Path::new(&project), &arguments) {
        Ok(value) => ToolResult::json(&value),
        Err(e) => ToolResult::error(e),
    }
}

/// Adds the tool (from the plugin's `editor::build`).
pub(crate) fn add(p: &mut pulsar_plugins::PluginBuilder) {
    p.add(McpToolRegistration {
        origin: p.origin(),
        name: "clade_rebuild",
        title: "Clade: rebuild a plant",
        description: "Cooks a plant's Clade again from its .plantsrc, as the Clade editor's Rebuild does, current or not. Answers at once with the job's `key` and `state` (queued, running, done or failed with the reason); `clade_report` with `parts: true` says how it goes on. A second call joins the queued or running job. `stop: true` gives up this tool's request; a job something else also asked for goes on, and the answer says so. A failed build also shows in the Problems panel until one succeeds. Writes only derived files beside the source (or in the project's cache), which the next build writes again, so there is nothing to undo.",
        input_schema: SCHEMA,
        annotations: Annotations::WRITES_IDEMPOTENT,
        call,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clade_tools::tests::{plant_source, write};

    #[test]
    fn a_plant_outside_the_project_or_without_a_source_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        write(&outside.path().join("elm.plantsrc"), &plant_source(0.5));
        write(&dir.path().join("lone.clade"), b"clade");
        write(&dir.path().join("rock.mesh"), b"mesh");
        let refused = |path: Value| rebuild(dir.path(), &json!({ "path": path })).unwrap_err();
        assert!(refused(json!(outside.path().join("elm.plantsrc"))).contains("outside"));
        assert!(refused(json!("lone.clade")).contains("no source"));
        assert!(refused(json!("rock.mesh")).contains("not a .plantsrc"));
        assert!(refused(json!("gone.plantsrc")).contains("does not exist"));
        assert!(
            rebuild(dir.path(), &json!({ "path": "lone.clade", "stop": "yes" }))
                .unwrap_err()
                .contains("`stop`")
        );
    }

    #[test]
    fn a_build_is_asked_for_and_a_stop_without_one_says_so() {
        let dir = tempfile::tempdir().unwrap();
        write(&dir.path().join("elm.plantsrc"), &plant_source(0.6));
        let call = json!({ "path": "elm.plantsrc" });
        let stop = json!({ "path": "elm.plantsrc", "stop": true });
        let none = rebuild(dir.path(), &stop).unwrap();
        assert_eq!(none["stopped"], false);

        let first = rebuild(dir.path(), &call).unwrap();
        assert!(first["key"].as_str().unwrap().starts_with("clade:"));
        assert!(first["state"].is_string());
        let second = rebuild(dir.path(), &call).unwrap();
        assert_eq!(second["key"], first["key"]);
        // Done or not by now, the answer says which request it was.
        let stopped = rebuild(dir.path(), &stop).unwrap();
        assert!(stopped["stopped"].is_boolean(), "{stopped}");
    }
}
