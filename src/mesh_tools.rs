//! A `.mesh` asset's own settings as MCP tools: `mesh_asset` reads the material of each slot, virtual geometry, its
//! fallback error and impostors, and `mesh_asset_set` changes them, as the mesh viewer does. Neither touches the
//! geometry, and neither needs the UI thread: a write publishes the asset as updated, and open levels and viewers
//! follow.

use std::path::{Component, Path, PathBuf};

use meshes_component::mesh_cache::{self, MeshAssetSettings};
use pulsar_mcp::{Annotations, McpToolRegistration, ToolResult};
use serde_json::{Value, json};

const READ_SCHEMA: &str = r#"{
  "type": "object",
  "properties": {
    "path": { "type": "string", "description": "A .mesh file, relative to the open project." }
  },
  "required": ["path"]
}"#;

const SET_SCHEMA: &str = r#"{
  "type": "object",
  "properties": {
    "path": { "type": "string", "description": "A .mesh file, relative to the open project." },
    "materials": {
      "type": "array",
      "description": "Default materials to set. Slots not named keep theirs.",
      "items": {
        "type": "object",
        "properties": {
          "slot": { "type": "integer", "description": "Index of the slot, as `mesh_asset` lists them." },
          "material": { "type": "string", "description": "A .mat file or shader-graph folder relative to the project; empty uses the imported surface." }
        },
        "required": ["slot", "material"]
      }
    },
    "virtual_geometry": { "type": "boolean", "description": "Whether newly placed instances draw through virtual geometry. Placed ones keep their own." },
    "impostor": { "type": "boolean", "description": "Whether instances draw as impostors where they are small on screen." },
    "fallback_error": { "type": ["number", "null"], "description": "Error of the virtual-geometry fallback as a fraction of the bounding radius; null takes the project's." }
  },
  "required": ["path"]
}"#;

/// `given` under `project`: a tool must not write, or point an asset, outside it.
fn inside(project: &Path, given: &str) -> Result<PathBuf, String> {
    let relative = Path::new(given);
    if relative
        .components()
        .any(|part| !matches!(part, Component::Normal(_) | Component::CurDir))
    {
        return Err(format!("{given} is not a path inside the project"));
    }
    Ok(project.join(relative))
}

/// The `.mesh` a call names.
fn mesh_in(project: &Path, arguments: &Value) -> Result<PathBuf, String> {
    let given = arguments
        .get("path")
        .and_then(Value::as_str)
        .ok_or("`path` is required: a .mesh file relative to the project")?;
    let path = inside(project, given)?;
    if !engine_fs::virtual_fs::is_file(&path) {
        return Err(format!("{given} does not exist"));
    }
    Ok(path)
}

/// Whether an impostor atlas is baked beside `mesh` (`<name>.mesh.impostor`, or one per material set).
fn has_atlas(mesh: &Path) -> bool {
    let (Some(folder), Some(name)) = (mesh.parent(), mesh.file_name().and_then(|n| n.to_str()))
    else {
        return false;
    };
    let prefix = format!("{name}.");
    engine_fs::virtual_fs::list_dir(folder).is_ok_and(|entries| {
        entries
            .iter()
            .any(|entry| entry.name.starts_with(&prefix) && entry.name.ends_with(".impostor"))
    })
}

fn describe(path: &Path) -> Result<Value, String> {
    let (_, slots, settings) = mesh_cache::read_metadata(path)
        .ok_or_else(|| format!("{} is not a .mesh with material slots", path.display()))?;
    let slots: Vec<Value> = slots
        .iter()
        .enumerate()
        .map(|(slot, meta)| json!({ "slot": slot, "name": meta.name, "material": meta.material_asset }))
        .collect();
    let mut notes = Vec::new();
    if settings.impostor && !has_atlas(path) {
        notes.push(
            "Impostors are on but no atlas is baked yet: a game shipped now draws the triangles.",
        );
    }
    Ok(json!({
        "slots": slots,
        "virtual_geometry": settings.virtual_geometry,
        "impostor": settings.impostor,
        "fallback_error": settings.vg_fallback_error,
        "notes": notes,
    }))
}

fn read(project: &Path, arguments: &Value) -> Result<Value, String> {
    describe(&mesh_in(project, arguments)?)
}

/// Checks every argument before it writes anything.
fn set(project: &Path, arguments: &Value) -> Result<Value, String> {
    let path = mesh_in(project, arguments)?;
    let (_, slots, mut settings) = mesh_cache::read_metadata(&path)
        .ok_or_else(|| format!("{} is not a .mesh with material slots", path.display()))?;
    let mut materials: Vec<String> = slots.into_iter().map(|slot| slot.material_asset).collect();
    let before: (Vec<String>, MeshAssetSettings) = (materials.clone(), settings);

    if let Some(list) = arguments.get("materials") {
        for entry in list.as_array().ok_or("`materials` must be a list")? {
            let slot = entry
                .get("slot")
                .and_then(Value::as_u64)
                .ok_or("each material needs a `slot`")? as usize;
            let material = entry
                .get("material")
                .and_then(Value::as_str)
                .ok_or("each material needs a `material` (empty clears it)")?;
            if !material.is_empty()
                && !engine_fs::virtual_fs::exists(&inside(project, material)?).unwrap_or(false)
            {
                return Err(format!("the material {material} does not exist"));
            }
            let count = materials.len();
            *materials
                .get_mut(slot)
                .ok_or_else(|| format!("there is no slot {slot}: the mesh has {count}"))? =
                material.to_owned();
        }
    }
    let flag = |key: &str| -> Result<Option<bool>, String> {
        arguments
            .get(key)
            .map(|v| {
                v.as_bool()
                    .ok_or_else(|| format!("`{key}` must be true or false"))
            })
            .transpose()
    };
    if let Some(on) = flag("virtual_geometry")? {
        settings.virtual_geometry = on;
    }
    if let Some(on) = flag("impostor")? {
        settings.impostor = on;
    }
    if let Some(error) = arguments.get("fallback_error") {
        settings.vg_fallback_error = match error {
            Value::Null => None,
            value => Some(
                value
                    .as_f64()
                    .map(|v| v as f32)
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .ok_or("`fallback_error` must be a positive number or null")?,
            ),
        };
    }

    if materials != before.0 {
        mesh_cache::set_default_materials(&path, &materials)?;
    }
    if settings != before.1 {
        mesh_cache::set_asset_settings(&path, settings)?;
    }
    describe(&path)
}

fn call(arguments: &str, tool: fn(&Path, &Value) -> Result<Value, String>) -> ToolResult {
    let arguments: Value = match serde_json::from_str(if arguments.trim().is_empty() {
        "{}"
    } else {
        arguments
    }) {
        Ok(value) => value,
        Err(e) => return ToolResult::error(format!("the arguments are not JSON: {e}")),
    };
    let Some(project) = engine_state::get_project_path() else {
        return ToolResult::error("no project is open");
    };
    match tool(Path::new(&project), &arguments) {
        Ok(value) => ToolResult::json(&value),
        Err(e) => ToolResult::error(e),
    }
}

/// Adds the tools (from the plugin's `editor::build`).
pub(crate) fn add(p: &mut pulsar_plugins::PluginBuilder) {
    p.add(McpToolRegistration {
        origin: p.origin(),
        name: "mesh_asset",
        title: "Mesh: materials and detail settings",
        description: "What a `.mesh` asset says about itself: each material slot with its name and default material, whether it uses virtual geometry and impostors, and its fallback error. Read-only.",
        input_schema: READ_SCHEMA,
        annotations: Annotations::READ_ONLY,
        call: |arguments| call(arguments, read),
    });
    p.add(McpToolRegistration {
        origin: p.origin(),
        name: "mesh_asset_set",
        title: "Mesh: change materials and detail settings",
        description: "Sets default materials of a `.mesh` asset's slots, virtual geometry, its fallback error and impostors. The geometry is not touched. Returns the asset as it is afterwards. `virtual_geometry` is what newly placed instances start with; placed ones keep their own.",
        input_schema: SET_SCHEMA,
        annotations: Annotations::WRITES_IDEMPOTENT,
        call: |arguments| call(arguments, set),
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_mesh_api::MeshUpload;
    use meshes_component::mesh_cache::{MeshAssetUpload, MeshMaterialSlot, MeshSection};
    use meshes_component::mesh_cache::{MeshLocalBounds, write_mesh_asset};

    fn project() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let geometry = MeshUpload {
            vertices: vec![bytemuck::Zeroable::zeroed(); 3],
            indices: vec![0, 1, 2],
        };
        let asset = MeshAssetUpload {
            bounds: MeshLocalBounds::from_geometry(&geometry).unwrap(),
            geometry,
            sections: vec![MeshSection {
                first_index: 0,
                index_count: 3,
                material_slot: 0,
            }],
            material_slots: vec![MeshMaterialSlot::default()],
            settings: MeshAssetSettings::default(),
        };
        let mesh = write_mesh_asset(asset, &dir.path().join("rock.mesh")).unwrap();
        engine_fs::virtual_fs::write_file(&dir.path().join("stone.mat"), b"{}").unwrap();
        (dir, mesh)
    }

    #[test]
    fn a_client_reads_and_changes_a_mesh_without_touching_its_geometry() {
        let (dir, mesh) = project();
        let id = mesh_cache::content_id_for_path(&mesh);
        let changed = set(
            dir.path(),
            &json!({
                "path": "rock.mesh",
                "materials": [{ "slot": 0, "material": "stone.mat" }],
                "impostor": true,
                "fallback_error": 0.02,
            }),
        )
        .unwrap();
        assert_eq!(changed["slots"][0]["material"], "stone.mat");
        assert_eq!(changed["impostor"], true);
        assert_eq!(
            changed["notes"].as_array().unwrap().len(),
            1,
            "no atlas yet"
        );
        assert_eq!(
            read(dir.path(), &json!({ "path": "rock.mesh" })).unwrap(),
            changed
        );
        assert_eq!(mesh_cache::content_id_for_path(&mesh), id);
    }

    #[test]
    fn a_bad_call_changes_nothing() {
        let (dir, _) = project();
        let before = read(dir.path(), &json!({ "path": "rock.mesh" })).unwrap();
        let project = dir.path().file_name().unwrap().to_str().unwrap();
        for bad in [
            json!({ "path": "../rock.mesh", "impostor": true }),
            json!({ "path": "rock.mesh", "impostor": true, "materials": [{ "slot": 7, "material": "" }] }),
            json!({ "path": "rock.mesh", "impostor": true, "materials": [{ "slot": 0, "material": "gone.mat" }] }),
            json!({ "path": "rock.mesh", "impostor": true, "materials": [{ "slot": 0, "material": format!("../{project}/stone.mat") }] }),
            json!({ "path": "rock.mesh", "impostor": true, "materials": [{ "slot": 0, "material": dir.path().join("stone.mat") }] }),
            json!({ "path": "rock.mesh", "impostor": true, "fallback_error": -1 }),
        ] {
            assert!(set(dir.path(), &bad).is_err(), "{bad}");
        }
        assert_eq!(
            read(dir.path(), &json!({ "path": "rock.mesh" })).unwrap(),
            before
        );
    }
}
