//! The preview's session overrides of the project's `clade` settings: changed in memory for this editor session
//! (`engine_state` settings, the way the level editor's `level_editor_set_session_setting` does), never written
//! to the project's files. They are the project's settings, so they also reach any other renderer of the
//! session; [`restore`] puts them back when the forced view ends.

use engine_state::settings::{global_config, ConfigValue, NS_PROJECT};

const OWNER: &str = "clade";

fn read(key: &str) -> Option<f64> {
    match global_config().get(NS_PROJECT, OWNER, key).ok()? {
        ConfigValue::Float(v) => Some(v),
        ConfigValue::Int(v) => Some(v as f64),
        ConfigValue::Bool(v) => Some(f64::from(u8::from(v))),
        _ => None,
    }
}

fn write(key: &str, value: f64) -> Result<(), String> {
    let current = global_config().get(NS_PROJECT, OWNER, key).map_err(|e| format!("clade/{key}: {e}"))?;
    let handle = global_config().owner_handle(NS_PROJECT, OWNER).ok_or("no clade settings page")?;
    let value = match current {
        ConfigValue::Int(_) => ConfigValue::Int(value.round() as _),
        ConfigValue::Bool(_) => ConfigValue::Bool(value >= 0.5),
        _ => ConfigValue::Float(value),
    };
    handle.set(key, value).map_err(|e| format!("clade/{key}: {e}"))
}

/// What the session had before the preview forced anything.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Saved {
    pub force_level: f64,
    pub min_part_px: f64,
    pub min_twig_px: f64,
}

pub fn save() -> Saved {
    Saved { force_level: read("force_level").unwrap_or(0.0), min_part_px: read("min_part_px").unwrap_or(0.0), min_twig_px: read("min_twig_px").unwrap_or(0.0) }
}

/// What a forced choice sets: (`force_level`, thinning off).
pub fn plan(forced: crate::debug::Forced) -> (u32, bool) {
    use crate::debug::Forced;
    match forced {
        Forced::Auto => (0, false),
        Forced::Level(l) => (u32::from(l) + 1, false),
        Forced::NoThinning => (0, true),
    }
}

/// Applies a forced choice over `saved` (what the session had), in memory.
pub fn apply(forced: crate::debug::Forced, saved: &Saved) -> Result<(), String> {
    let (level, off) = plan(forced);
    write("force_level", f64::from(level))?;
    write("min_part_px", if off { 0.0 } else { saved.min_part_px })?;
    write("min_twig_px", if off { 0.0 } else { saved.min_twig_px })
}

/// Puts the session's settings back as they were.
pub fn restore(saved: &Saved) {
    _ = write("force_level", saved.force_level);
    _ = write("min_part_px", saved.min_part_px);
    _ = write("min_twig_px", saved.min_twig_px);
}

/// One of the project's `clade` settings the Settings panel edits.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub key: &'static str,
    pub label: &'static str,
    pub page: &'static str,
    pub description: &'static str,
    /// Some((min, max, step)) for a number; None for a toggle.
    pub range: Option<(f64, f64, f64)>,
    pub default: f64,
}

/// The `clade` group's settings, as registered (`meshes_component::clade_settings::CLADE`), without
/// `force_level`, which the level chips own.
pub fn rows() -> Vec<Row> {
    use helio_settings::{Kind, Value};
    meshes_component::clade_settings::CLADE
        .settings
        .iter()
        .filter(|s| s.key != "force_level")
        .filter_map(|s| {
            let default = match s.default {
                Value::Bool(b) => f64::from(u8::from(b)),
                Value::Number(n) => n,
                _ => return None,
            };
            let range = match s.kind {
                Kind::Toggle => None,
                Kind::Number { min, max, step } => Some((min, max, step)),
                _ => return None,
            };
            Some(Row { key: s.key, label: s.label, page: s.page, description: s.description, range, default })
        })
        .collect()
}

/// The session's value of a `clade` setting.
pub fn value(key: &str) -> Option<f64> {
    read(key)
}

/// Sets a `clade` setting in memory (this session only), clamped to its range.
pub fn set(row: &Row, value: f64) -> Result<(), String> {
    let value = match row.range {
        Some((min, max, _)) => value.clamp(min, max),
        None => if value >= 0.5 { 1.0 } else { 0.0 },
    };
    write(row.key, value)
}

/// Every listed setting's value now (the baseline the panel compares against, and what closing restores).
pub fn snapshot() -> Vec<(&'static str, f64)> {
    rows().iter().filter_map(|r| read(r.key).map(|v| (r.key, v))).collect()
}

pub fn restore_all(values: &[(&'static str, f64)]) {
    for (key, value) in values {
        _ = write(key, *value);
    }
}

/// The keys whose value is not the baseline's. While thinning is forced off the two size settings are the force's,
/// not the user's, so they are left out.
pub fn changed(baseline: &[(&'static str, f64)], forced: crate::debug::Forced) -> Vec<&'static str> {
    baseline
        .iter()
        .filter(|(key, _)| !(forced == crate::debug::Forced::NoThinning && matches!(*key, "min_part_px" | "min_twig_px")))
        .filter(|(key, base)| read(key).is_some_and(|now| (now - base).abs() > 1e-9))
        .map(|(key, _)| *key)
        .collect()
}

/// `existing` (the project's `clade.toml`, or empty) with `values` set, every other entry kept, as the settings
/// store writes it. Toggles are written as booleans.
pub fn merged_toml(existing: &str, values: &[(&str, f64)], toggles: &[&str]) -> Result<String, String> {
    let mut table = if existing.trim().is_empty() { toml::Table::new() } else { toml::from_str::<toml::Table>(existing).map_err(|e| format!("clade.toml does not parse: {e}"))? };
    for (key, value) in values {
        let v = if toggles.contains(key) { toml::Value::Boolean(*value >= 0.5) } else { toml::Value::Float(*value) };
        table.insert((*key).to_string(), v);
    }
    let body = toml::to_string(&table).map_err(|e| e.to_string())?;
    Ok(format!("# PulsarConfig - project/clade
# Edit this file to override application defaults.
# Missing keys fall back to the schema default.
# Read-only settings are managed by the application and are not listed here.

{body}"))
}

/// Writes the listed settings' current values to `<project>/.pulsar/project/clade.toml`, keeping its other entries.
pub fn write_project(root: &std::path::Path, values: &[(&'static str, f64)]) -> Result<(), String> {
    let path = root.join(".pulsar").join("project").join("clade.toml");
    let existing = engine_fs::virtual_fs::read_to_string(&path).unwrap_or_default();
    let toggles: Vec<&str> = rows().iter().filter(|r| r.range.is_none()).map(|r| r.key).collect();
    let text = merged_toml(&existing, values, &toggles)?;
    if let Some(parent) = path.parent() {
        engine_fs::virtual_fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    engine_fs::virtual_fs::write_file_atomically(&path, text.as_bytes()).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::debug::Forced;

    #[test]
    fn the_listed_settings_are_the_clade_groups_without_the_forced_level() {
        let rows = rows();
        assert!(rows.iter().any(|r| r.key == "min_part_px" && r.range.is_some()));
        assert!(rows.iter().any(|r| r.key == "enabled" && r.range.is_none()));
        assert!(rows.iter().all(|r| r.key != "force_level"));
    }

    #[test]
    fn the_project_file_keeps_its_other_entries_and_writes_toggles_as_booleans() {
        let text = merged_toml("other = 3
min_part_px = 1.0
", &[("min_part_px", 2.5), ("enabled", 0.0)], &["enabled"]).unwrap();
        let t: toml::Table = toml::from_str(&text).unwrap();
        assert_eq!(t["other"].as_integer(), Some(3));
        assert_eq!(t["min_part_px"].as_float(), Some(2.5));
        assert_eq!(t["enabled"].as_bool(), Some(false));
        assert!(merged_toml("= not toml", &[], &[]).is_err());
    }

    #[test]
    fn chips_map_to_the_settings_the_composed_header_reads() {
        assert_eq!(plan(Forced::Auto), (0, false));
        assert_eq!(plan(Forced::Level(0)), (1, false));
        assert_eq!(plan(Forced::Level(3)), (4, false));
        assert_eq!(plan(Forced::NoThinning), (0, true));
    }
}
