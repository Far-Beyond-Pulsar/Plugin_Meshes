//! What a cooked plant (`.clade`) costs in its composed form, on the command line: the same cook the
//! editor and the packager run (`meshes_component::clade_vg_cook`), without a window or a device.
//!
//! ```text
//! composed_plants --out DIR [--threads N] [--only TEXT] <file.clade>...
//! ```
//!
//! Writes `<name>.cladevg` and a line of `composed.jsonl` per plant: bytes stored, placements, the
//! rows one plant in view takes, the clusters it puts in the cull's bins at least, and its proxy.

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

#[path = "../../vg/build/examples/support/process.rs"]
mod process;

fn main() -> Result<(), String> {
    let (mut out, mut threads, mut only, mut files) = (None, 12usize, None::<String>, Vec::new());
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a}: a value is missing"));
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(value()?)),
            "--threads" => threads = value()?.parse().map_err(|_| "--threads: a number")?,
            "--only" => only = Some(value()?),
            _ => files.push(PathBuf::from(a)),
        }
    }
    let out = out.ok_or("--out DIR is missing")?;
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let mut log = std::fs::OpenOptions::new().create(true).append(true).open(out.join("composed.jsonl")).map_err(|e| e.to_string())?;
    for file in files {
        let name = file.file_stem().and_then(|n| n.to_str()).unwrap_or("?").to_string();
        if only.as_ref().is_some_and(|t| !name.contains(t.as_str())) {
            continue;
        }
        let said = match one(&file, &out.join(&name).with_extension("cladevg")) {
            Ok(mut v) => {
                v["name"] = name.into();
                v
            }
            Err(e) => serde_json::json!({"name": name, "error": e}),
        };
        println!("{said}");
        writeln!(log, "{said}").map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn one(file: &std::path::Path, to: &std::path::Path) -> Result<serde_json::Value, String> {
    let bytes = std::fs::read(file).map_err(|e| e.to_string())?;
    let clade = helio_clade_format::cooked::Clade::decode(&bytes).map_err(|e| e.to_string())?;
    let (clock, cpu) = (Instant::now(), process::cpu_seconds());
    let (plant, report) = meshes_component::clade_vg_cook::cook(&clade)?;
    let (seconds, cpu) = (clock.elapsed().as_secs_f64(), process::cpu_seconds() - cpu);
    let encoded = plant.encode();
    std::fs::write(to, &encoded).map_err(|e| e.to_string())?;
    let roots: u64 = plant.placements.iter().map(|p| u64::from(plant.prototypes[p.prototype as usize].root_clusters)).sum();
    let geometry: usize = plant.prototypes.iter().map(|p| p.vgeo.len() + std::mem::size_of_val(&p.parts[..])).sum();
    Ok(serde_json::json!({
        "clade_bytes": bytes.len(), "composed_bytes": encoded.len(), "geometry_bytes": geometry,
        "prototypes": plant.prototypes.len(), "placements": plant.placements.len(),
        "placement_bytes": plant.placements.len() * std::mem::size_of::<helio_mesh_api::OwnedPlacement>(),
        // A plant in view writes these for every placement it keeps (one section each, at least).
        "view_bytes_a_placement": std::mem::size_of::<helio_mesh_api::StaticObjectRow>() + std::mem::size_of::<helio_mesh_api::GpuVgInstance>(),
        "root_clusters": roots,
        "merged_levels": report.prototypes.iter().map(|p| p.levels.len()).max(),
        "proxy_triangles": report.proxy.triangles, "proxy_error": report.proxy.error, "proxy_pixels": report.proxy.pixels, "proxy_refused": report.proxy.refused,
        "cook_s": seconds, "cook_cpu_s": cpu, "peak_mib": process::peak_bytes() >> 20,
    }))
}
