//! What a cooked plant (`.clade`) costs in its composed form, on the command line: the same cook the
//! editor and the packager run (`meshes_component::clade_vg_cook`), without a window or a device.
//!
//! ```text
//! composed_plants --out DIR [--threads N] [--only TEXT] <file.clade>...
//! ```
//!
//! Writes `<name>.cladevg` and a line of `composed.jsonl` per plant: bytes stored, placements, the
//! rows one plant in view takes, the clusters it puts in the cull's bins at least, its proxy, and per
//! size on screen what each stage would draw (clusters and triangles sent to the raster, instances) and
//! which stage the default settings take.

#![expect(clippy::disallowed_methods)]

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
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let mut log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(out.join("composed.jsonl"))
        .map_err(|e| e.to_string())?;
    for file in files {
        let name = file
            .file_stem()
            .and_then(|n| n.to_str())
            .unwrap_or("?")
            .to_string();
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
    let roots: u64 = plant
        .placements
        .iter()
        .map(|p| u64::from(plant.prototypes[p.prototype as usize].root_clusters))
        .sum();
    let geometry: usize = plant
        .prototypes
        .iter()
        .map(|p| p.vgeo.len() + std::mem::size_of_val(&p.parts[..]))
        .sum();
    Ok(serde_json::json!({
        "clade_bytes": bytes.len(), "composed_bytes": encoded.len(), "geometry_bytes": geometry,
        "prototypes": plant.prototypes.len(), "placements": plant.placements.len(),
        "placement_bytes": plant.placements.len() * std::mem::size_of::<helio_mesh_api::OwnedPlacement>(),
        // A plant in view writes these for every placement it keeps (one section each, at least).
        "view_bytes_a_placement": std::mem::size_of::<helio_mesh_api::StaticObjectRow>() + std::mem::size_of::<helio_mesh_api::GpuVgInstance>(),
        "root_clusters": roots,
        "merged_levels": report.prototypes.iter().map(|p| p.levels.len()).max(),
        "proxy_triangles": report.proxy.triangles, "proxy_error": report.proxy.error, "proxy_pixels": report.proxy.pixels, "proxy_refused": report.proxy.refused,
        "sizes": sizes(&plant)?,
        "cook_s": seconds, "cook_cpu_s": cpu, "peak_mib": process::peak_bytes() >> 20,
    }))
}

const HEIGHT: f32 = 900.0;
/// The impostors' default hand-over (`impostors.switch_size`), for a plant of this radius and more; a smaller
/// one's shrinks with it (`mesh_impostor_switch_width`).
const SWITCH: (f32, f32) = (680.0, 4.0);

/// What the renderer draws of the plant, seen level from the front, 45 degrees, frame 0, nothing hidden or out of view.
fn sizes(plant: &meshes_component::clade_vg::ComposedPlant) -> Result<serde_json::Value, String> {
    use helio_clade_format::thinning::Tuning;
    use helio_vg_build::{Projection, VgeoReader};
    use helio_vg_format::composed::{Columns, ComposedHeader, cluster_survives, part_survives};
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for p in &plant.placements {
        for k in 0..3 {
            lo[k] = lo[k].min(p.sphere[k] - p.sphere[3]);
            hi[k] = hi[k].max(p.sphere[k] + p.sphere[3]);
        }
    }
    let centre: [f32; 3] = std::array::from_fn(|k| 0.5 * (lo[k] + hi[k]));
    let radius = plant
        .placements
        .iter()
        .map(|p| {
            (0..3)
                .map(|k| (p.sphere[k] - centre[k]).powi(2))
                .sum::<f32>()
                .sqrt()
                + p.sphere[3]
        })
        .fold(0.0, f32::max);
    let focal = 1.0 / (std::f32::consts::FRAC_PI_4 * 0.5).tan();
    let scale = 0.5 * HEIGHT * focal;
    let header = ComposedHeader {
        tuning: Tuning::DEFAULT.to_gpu(),
        ..ComposedHeader::default()
    };
    let readers = plant
        .prototypes
        .iter()
        .map(|p| VgeoReader::parse(&p.vgeo).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let mut out = serde_json::Map::new();
    let switch = SWITCH.0 * (radius / SWITCH.1).min(1.0);
    for px in [800.0f32, 400.0, 200.0, 100.0, 50.0] {
        let away = 2.0 * radius * scale / px;
        let eye = [centre[0], centre[1], centre[2] + away];
        // Clip w is the depth along -z from the eye; only w and the length of the y row are read.
        let vp: Columns = [
            [focal, 0.0, 0.0, 0.0],
            [0.0, focal, 0.0, 0.0],
            [0.0, 0.0, 0.0, -1.0],
            [-focal * eye[0], -focal * eye[1], 0.0, eye[2]],
        ];
        let (mut clusters, mut triangles, mut merged) = (0u64, 0u64, 0u64);
        for p in &plant.placements {
            let t = &p.transform;
            let m: Columns = std::array::from_fn(|c| {
                [t[0][c], t[1][c], t[2][c], if c == 3 { 1.0 } else { 0.0 }]
            });
            let asset = &plant.prototypes[p.prototype as usize];
            for s in readers[p.prototype as usize]
                .select_clusters(
                    Tuning::DEFAULT.pixel_error,
                    &Projection {
                        eye: to_local(t, eye),
                        scale,
                    },
                )
                .map_err(|e| e.to_string())?
            {
                let c = &s.cluster;
                let row = &asset.parts[c.part_index() as usize];
                let whole =
                    c.flags & helio_vg_format::GpuCluster::FLAG_PARTS != 0 && !row.is_cluster();
                let drawn = match row.is_cluster() {
                    true => cluster_survives(&header, p.rank_base, row, &m, &vp, HEIGHT),
                    false => whole || part_survives(&header, p.rank_base, row, &m, &vp, HEIGHT),
                };
                if drawn {
                    clusters += 1;
                    merged += u64::from(whole);
                    triangles += u64::from(c.tri_count());
                }
            }
        }
        let mut stages = serde_json::json!({"pieces": {"instances": plant.placements.len(), "clusters": clusters, "of_merged_levels": merged, "triangles": triangles}});
        let mut picks = if px <= switch { "impostor" } else { "pieces" };
        if let Some(proxy) = &plant.proxy {
            let cut = VgeoReader::parse(&proxy.vgeo)
                .map_err(|e| e.to_string())?
                .select_clusters(Tuning::DEFAULT.pixel_error, &Projection { eye, scale })
                .map_err(|e| e.to_string())?;
            stages["proxy"] = serde_json::json!({"instances": 1, "clusters": cut.len(), "triangles": cut.iter().map(|s| u64::from(s.cluster.tri_count())).sum::<u64>()});
            if picks == "pieces" && px < proxy.pixels {
                picks = "proxy";
            }
        }
        stages["default"] = picks.into();
        out.insert(format!("{px}"), stages);
    }
    out.insert("radius_m".into(), radius.into());
    out.insert("impostor_below_px".into(), switch.into());
    Ok(out.into())
}

/// `p` of the plant's space in the space of a placement `t`.
fn to_local(t: &helio_clade_format::source::Affine, p: [f32; 3]) -> [f32; 3] {
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let [x, y, z]: [[f32; 3]; 3] = std::array::from_fn(|c| [t[0][c], t[1][c], t[2][c]]);
    let (yz, zx, xy) = (cross(y, z), cross(z, x), cross(x, y));
    let det = x[0] * yz[0] + x[1] * yz[1] + x[2] * yz[2];
    let q: [f32; 3] = std::array::from_fn(|k| p[k] - t[k][3]);
    [yz, zx, xy].map(|r| (r[0] * q[0] + r[1] * q[1] + r[2] * q[2]) / det)
}
