//! Derives, cooks and measures Clade plants from flat `.mesh` files on the command line: the same
//! grouping, source, cook and gate as the editor's (`meshes_component::clade_store::derive`), with
//! what each stage found, took and lost written down.
//!
//! ```text
//! derive_plants [options] <jobs.json>
//!   --out DIR       results (`results.jsonl`, one line a plant, appended), `.plantsrc`, `.clade`, pictures
//!   --cook          cook the plant and measure it (else only the grouping); a mesh without leaves is not
//!                   cooked, as in the store (`"leaves": false`)
//!   --pictures      full | grouped | cooked, near, middle and far, as PNG
//!   --gate          also the 48 cameras of the store's gate
//!   --threads N     worker threads (default 12)
//!   --uncut         cook as if no leaf were cut out (what a source without opacities gives)
//!   --vg            also the mesh as ordinary virtual geometry that keeps thin shapes, cut at one pixel
//!   --whole         group nothing: the plant is one prototype placed once
//!   --tolerance T   how far a piece's vertices may be from its prototype's, in piece sizes (default 0.06)
//!   --only TEXT     plants whose name holds TEXT
//! ```
//!
//! `jobs.json`: `[{"name", "mesh", "materials": [{"name", "albedo": png|null, "tint": [r,g,b],
//! "alpha_cutoff": x|null, "mask": file|null, "mask_channel": 0..3, "two_sided": bool}]}]`, one material a section of the mesh.

// A command-line tool outside the engine: it has no virtual file system.
#![allow(clippy::disallowed_methods)]

use helio_clade_build::cook::{
    apply, choose, components, cook_asset_reported, from_asset, roles, CookOptions, Thinning,
    DEFAULT_PIXEL_ERROR,
};
use helio_clade_build::fidelity::{
    camera_for, compare, quarter_pixel_moved, within_floor, Fidelity, Image, Light, Material,
    Plant, Resolve, Texture,
};
use helio_clade_build::source::from_mesh::{
    check, flat_plant, has_leaves, source_from_mesh, surface_of, FlatMesh, Gate, Grouping,
};
use helio_clade_build::source::{plant, Shape};
use helio_clade_format::source::{MaterialRole, SourceMaterial, SourceVertex};
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[path = "../../../vg/build/examples/support/mesh_file.rs"]
#[allow(dead_code)]
mod mesh_file;
#[path = "../../../vg/build/examples/support/process.rs"]
#[allow(dead_code)]
mod process;

/// The plant's bounding diameter in pixels: from inside its crown, whole, the impostor hand-over, a
/// quarter of it.
const SIZES: [(&str, f32); 4] = [
    ("close", 4000.0),
    ("near", 800.0),
    ("middle", 200.0),
    ("far", 50.0),
];
const HEIGHT: u32 = 900;

#[derive(Default)]
struct Options {
    out: PathBuf,
    cook: bool,
    pictures: bool,
    gate: bool,
    threads: usize,
    only: Option<String>,
    tolerance: Option<f32>,
    whole: bool,
    vg: bool,
    uncut: bool,
    jobs: PathBuf,
}

fn options() -> Result<Options, String> {
    let mut o = Options {
        threads: 12,
        out: ".".into(),
        ..Default::default()
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--out" => o.out = value()?.into(),
            "--cook" => o.cook = true,
            "--pictures" => o.pictures = true,
            "--gate" => o.gate = true,
            "--threads" => o.threads = value()?.parse().map_err(|_| "--threads: a number")?,
            "--vg" => o.vg = true,
            "--uncut" => o.uncut = true,
            "--whole" => o.whole = true,
            "--tolerance" => {
                o.tolerance = Some(value()?.parse().map_err(|_| "--tolerance: a number")?)
            }
            "--only" => o.only = Some(value()?),
            _ if a.starts_with("--") => return Err(format!("unknown option {a}")),
            _ => o.jobs = a.into(),
        }
    }
    Ok(o)
}

/// An sRGB picture as linear texels, at most 1024 wide (each texel the mean of what it covers).
fn texture(path: &Path, mask: Option<(&Path, usize)>) -> Result<Texture, String> {
    let mut img = image::open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .to_rgba8();
    if let Some((path, channel)) = mask {
        let mask = image::open(path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .to_rgba8();
        let (w, h) = img.dimensions();
        for (x, y, p) in img.enumerate_pixels_mut() {
            p.0[3] = mask
                .get_pixel(
                    (u64::from(x) * u64::from(mask.width()) / u64::from(w)) as u32,
                    (u64::from(y) * u64::from(mask.height()) / u64::from(h)) as u32,
                )
                .0[channel];
        }
    }
    Ok(Texture::from_srgb8(
        img.as_raw(),
        img.width(),
        img.height(),
        helio_clade_format::source::MAX_OPACITY_SIDE,
    ))
}

fn numbers(f: &Fidelity) -> Value {
    json!({"iou": f.iou, "area": f.area_ratio, "colour": f.mean_abs, "p99": f.p99})
}

/// The mean colour (sRGB levels) of what a picture covers.
fn mean_colour(i: &Image) -> [f64; 3] {
    let n: f64 = i.coverage.iter().map(|&c| c as f64).sum::<f64>().max(1e-9);
    std::array::from_fn(|k| i.rgb.iter().map(|p| p[k] as f64).sum::<f64>() / n)
}

fn save(path: &Path, images: &[Image], half: u32) -> Result<(), String> {
    let zoom = (400 / half.max(1)).max(1);
    let (side, gap) = (half * 2, 4);
    let out = image::RgbImage::from_fn(
        (side * zoom + gap) * images.len() as u32 - gap,
        side * zoom,
        |x, y| {
            let at = x / (side * zoom + gap);
            let img = &images[at as usize];
            let (px, py) = ((x - at * (side * zoom + gap)) / zoom, y / zoom);
            if px >= side {
                return image::Rgb([255, 255, 255]);
            }
            let i = ((img.h / 2 - half + py) * img.w + img.w / 2 - half + px) as usize;
            let sky = (1.0 - img.coverage[i]) * 150.0;
            image::Rgb(std::array::from_fn(|k| {
                (img.rgb[i][k] + sky).min(255.0) as u8
            }))
        },
    );
    out.save(path).map_err(|e| e.to_string())
}

/// The clusters of `file` the renderer draws from `cam` at an error of one pixel.
fn cut(
    file: &[u8],
    cam: &helio_clade_build::fidelity::Camera,
    height: u32,
    materials: &[Material],
) -> Result<Plant, String> {
    use helio_clade_build::fidelity::{Proto, Vertex};
    let reader = helio_vg_build::VgeoReader::parse(file).map_err(|e| e.to_string())?;
    let scale = height as f32 / (2.0 * (cam.fov_y * 0.5).tan());
    let mut all = Proto::default();
    for s in reader
        .select_clusters(
            1.0,
            &helio_vg_build::Projection {
                eye: cam.eye,
                scale,
            },
        )
        .map_err(|e| e.to_string())?
    {
        let c = reader.decode(&s).map_err(|e| e.to_string())?;
        let base = all.verts.len() as u32;
        all.verts.extend(
            c.positions
                .iter()
                .zip(
                    c.attributes
                        .chunks_exact(helio_vg_format::ATTR_STRIDE as usize),
                )
                .map(|(&p, a)| {
                    let a = helio_vg_format::VertexAttr::decode(a).unwrap();
                    Vertex {
                        p,
                        n: a.normal,
                        uv: a.uv0,
                    }
                }),
        );
        all.tris
            .extend(c.tris.iter().map(|t| t.map(|i| base + u32::from(i))));
        all.tri_material
            .extend(std::iter::repeat_n(s.cluster.material_slot(), c.tris.len()));
    }
    Ok(Plant::single(all, materials.to_vec()))
}

/// The largest factor `m` lengthens any direction by.
fn largest_stretch(m: &[[f32; 4]; 3]) -> f32 {
    let mut v = [0.577f32, 0.578, 0.576];
    let mut l = 0.0;
    for _ in 0..60 {
        let w: [f32; 3] = std::array::from_fn(|r| (0..3).map(|k| m[r][k] * v[k]).sum());
        let u: [f32; 3] = std::array::from_fn(|k| (0..3).map(|r| m[r][k] * w[r]).sum());
        l = u.iter().map(|x| x * x).sum::<f32>().sqrt();
        v = u.map(|x| x / l.max(1e-30));
    }
    l.sqrt()
}

fn one(job: &Value, o: &Options) -> Result<Value, String> {
    let name = job["name"].as_str().ok_or("a job without a name")?;
    let path = Path::new(job["mesh"].as_str().ok_or("a job without a mesh")?);
    let (head, _) = mesh_file::Head::read(path, false)?;
    let mesh = head.load(path)?;
    let mut clock = Instant::now();
    let mut lap = move || {
        std::mem::replace(&mut clock, Instant::now())
            .elapsed()
            .as_secs_f64()
    };
    let input = helio_vg_build::MeshInput {
        positions: &mesh.positions,
        attributes: &mesh.attributes,
        attribute_stride: helio_vg_format::ATTR_STRIDE as usize,
        indices: &mesh.indices,
        tri_material: &mesh.materials,
    };
    let mut parts = helio_vg_build::PartsOptions::plant_source();
    parts.tolerance = o.tolerance.unwrap_or(parts.tolerance);
    if o.whole {
        parts.min_instances = usize::MAX;
    }
    let grouped = helio_vg_build::group_parts(&input, &parts);
    let grouping_s = lap();
    let s = &grouped.stats;
    let grouping = Grouping {
        instances: grouped
            .instances
            .iter()
            .enumerate()
            .map(|(i, x)| (x.proto, grouped.placement(i)))
            .collect(),
        prototypes: grouped.protos.clone(),
        remainder: grouped.remainder.clone(),
    };
    let vertices: Vec<SourceVertex> = mesh
        .positions
        .iter()
        .zip(
            mesh.attributes
                .chunks_exact(helio_vg_format::ATTR_STRIDE as usize),
        )
        .map(|(&position, record)| {
            let a = helio_vg_format::VertexAttr::decode(record).unwrap();
            SourceVertex {
                position,
                normal: a.normal,
                uv: a.uv0,
            }
        })
        .collect();
    let triangles: Vec<[u32; 3]> = mesh
        .indices
        .chunks_exact(3)
        .map(|t| [t[0], t[1], t[2]])
        .collect();
    let flat = FlatMesh {
        vertices: &vertices,
        triangles: &triangles,
        triangle_material: &mesh.materials,
    };
    let mut drawn_with = Vec::new();
    let mut materials = Vec::new();
    for m in job["materials"]
        .as_array()
        .ok_or("a job without materials")?
    {
        let tint: [f32; 3] = std::array::from_fn(|k| m["tint"][k].as_f64().unwrap_or(1.0) as f32);
        let cutoff = m["alpha_cutoff"].as_f64().map(|c| c as f32);
        let two_sided = m["two_sided"].as_bool().unwrap_or(false);
        let albedo = match m["albedo"].as_str() {
            Some(p) if o.cook => {
                let mask = m["mask"].as_str().map(|f| {
                    (
                        Path::new(f),
                        m["mask_channel"].as_u64().unwrap_or(0) as usize,
                    )
                });
                Some(texture(Path::new(p), mask)?)
            }
            _ => None,
        };
        let (mean, opacity) = albedo
            .as_ref()
            .map_or(([1.0; 3], None), |t| surface_of(t, cutoff));
        materials.push(SourceMaterial {
            name: m["name"].as_str().unwrap_or("").to_string(),
            role: if cutoff.is_some() || two_sided {
                MaterialRole::Foliage
            } else {
                MaterialRole::Solid
            },
            albedo: String::new(),
            base_color: std::array::from_fn(|k| mean[k] * tint[k]),
            alpha_cutoff: cutoff,
            two_sided,
            opacity: opacity.filter(|_| !o.uncut),
        });
        drawn_with.push(Material {
            albedo,
            tint,
            alpha_cutoff: cutoff,
            hashed_alpha: false,
        });
    }
    let leaves = has_leaves(&mesh.materials, &materials);
    let (source, stats) =
        source_from_mesh(&flat, materials, &grouping).map_err(|e| e.to_string())?;
    let mut out = json!({
        "name": name, "triangles": triangles.len(), "vertices": vertices.len(),
        "connected_pieces": s.components, "leaf_like": s.leaf_like, "placed_parts": s.instanced, "prototypes": s.prototypes,
        "instanced_triangles": s.instanced_tris, "stored_triangles": stats.stored_triangles, "remainder_triangles": s.remainder_tris,
        "trunk_triangles": s.trunk_tris, "loose_triangles": s.loose_tris, "grouping_s": grouping_s,
        "tolerance": parts.tolerance, "affine_placements": s.affine, "leaves": leaves,
    });
    // How much further the placements reach than their longest axis says (shear), as counts past 1%, 5%, 10%, 20%.
    let past = |by: f32| {
        grouping
            .instances
            .iter()
            .filter(|(_, m)| largest_stretch(m) > by * helio_clade_build::cook::largest_scale(m))
            .count()
    };
    out["sheared_past"] = json!([past(1.01), past(1.05), past(1.1), past(1.2)]);
    if o.cook && !leaves {
        // The store's own rule (`meshes_component::clade_store`): no source and no cooked plant is written.
        eprintln!("{name} has no leaves, so it is not made a Clade: it stays ordinary geometry");
    }
    if !o.cook || !leaves {
        return Ok(out);
    }
    let bytes = source.encode().map_err(|e| e.to_string())?;
    std::fs::write(o.out.join(name).with_extension("plantsrc"), &bytes)
        .map_err(|e| e.to_string())?;
    lap();
    let cpu = process::cpu_seconds();
    let hash = helio_clade_format::fnv1a64(&bytes);
    let (clade, report) = cook_asset_reported(&source, hash, &CookOptions::DEFAULT);
    out["cook_s"] = json!(lap());
    out["cook_cpu_s"] = json!(process::cpu_seconds() - cpu);
    out["tuning"] = json!(format!("{:?}", clade.tuning));
    out["levels"] = json!(report.counts());
    let encoded = clade.encode().map_err(|e| e.to_string())?;
    out["clade_kb"] = json!(encoded.len() >> 10);
    std::fs::write(o.out.join(name).with_extension("clade"), &encoded)
        .map_err(|e| e.to_string())?;
    let biggest = clade.meshes.iter().max_by_key(|m| m.levels[0].triangles.len()).map(|m| {
        let whole = helio_clade_build::fidelity::Proto { verts: m.vertices.iter().map(|v| helio_clade_build::fidelity::Vertex { p: v.position, n: v.normal, uv: v.uv }).collect(), tris: m.levels[0].triangles.clone(), tri_material: Vec::new() };
        json!({"connected_pieces": components(&whole).len(), "levels": m.levels.iter().map(|l| json!([l.triangles.len(), l.error])).collect::<Vec<_>>()})
    });
    out["largest_piece"] = json!(biggest);

    let full = flat_plant(&flat, drawn_with.clone());
    let uncut = flat_plant(
        &flat,
        drawn_with
            .iter()
            .map(|m| Material {
                alpha_cutoff: None,
                ..m.clone()
            })
            .collect(),
    );
    let whole = plant(&source, Shape::Pieces, drawn_with.clone());
    let (pieces, cooked) = from_asset(&clade, drawn_with);
    let foliage: Vec<bool> = clade
        .materials
        .iter()
        .map(|m| m.role == MaterialRole::Foliage)
        .collect();
    let only = roles(&pieces, &foliage);
    let (centre, radius) = full.sphere();
    let light = Light::default();
    let res = Resolve {
        height: HEIGHT,
        ..Resolve::PLAN
    };
    out["placed_pieces"] = json!(pieces.placements.len());
    let vgeo = match o.vg {
        true => {
            lap();
            let cpu = process::cpu_seconds();
            let file = helio_vg_build::build_vgeo_observed(
                &input,
                None,
                &helio_vg_build::BuildOptions::default(),
                true,
                &mut |_| {},
            )
            .map_err(|e| format!("virtual geometry: {e}"))?;
            out["vg"] = json!({"bytes": file.len(), "cook_s": lap(), "cook_cpu_s": process::cpu_seconds() - cpu});
            Some(file)
        }
        false => None,
    };
    let mut sizes = serde_json::Map::new();
    for (label, pixels) in SIZES {
        let cam = camera_for(
            centre,
            radius,
            pixels / HEIGHT as f32,
            0.6,
            -0.45,
            res.fov_y,
        );
        let truth = res.render(&full, &cam, &light);
        let floor = compare(
            &res.render(
                &full,
                &quarter_pixel_moved(&cam, centre, res.height),
                &light,
            ),
            &truth,
        );
        let grouped = res.render(&whole, &cam, &light);
        let (drawn, parts) = (
            std::sync::atomic::AtomicU64::new(0),
            std::sync::atomic::AtomicU64::new(0),
        );
        let rep = res.render_temporal(
            &|frame: u32| {
                let chosen = choose(
                    &pieces,
                    &cooked,
                    &only,
                    &cam,
                    res.height,
                    DEFAULT_PIXEL_ERROR,
                    &Thinning::DEFAULT,
                    Some(frame),
                );
                let p = apply(&pieces, &cooked, &chosen);
                drawn.fetch_add(p.triangles(), std::sync::atomic::Ordering::Relaxed);
                parts.fetch_add(
                    p.placements.len() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
                p
            },
            &cam,
            &light,
        );
        let m = compare(&rep.resolved, &truth);
        let covered: f32 = truth.coverage.iter().sum();
        sizes.insert(label.into(), json!({
            "pixels": pixels, "covered_pixels": covered, "covered_pixels_uncut": res.render(&uncut, &cam, &light).coverage.iter().sum::<f32>(), "cooked": numbers(&m), "floor": numbers(&floor), "grouped": numbers(&compare(&grouped, &truth)),
            "within_floor": within_floor(&m, &floor), "triangles": drawn.into_inner() / u64::from(res.frames), "pieces_drawn": parts.into_inner() / u64::from(res.frames),
            "colour_full": mean_colour(&truth), "colour_cooked": mean_colour(&rep.resolved),
        }));
        let mut shown = vec![truth, grouped, rep.resolved];
        if let Some(file) = &vgeo {
            let cut = cut(file, &cam, res.height, &full.materials)?;
            let picture = res.render(&cut, &cam, &light);
            let m = compare(&picture, &shown[0]);
            sizes[label]["vg"] = json!({"measure": numbers(&m), "within_floor": within_floor(&m, &floor), "triangles": cut.triangles()});
            shown.push(picture);
        }
        if o.pictures {
            save(
                &o.out.join(format!("{name}_{label}.png")),
                &shown,
                ((pixels * 0.52) as u32).min(HEIGHT / 2),
            )?;
        }
    }
    out["sizes"] = Value::Object(sizes);
    out["measure_s"] = json!(lap());
    if o.gate {
        let g = check(&flat, &source, &clade, &Gate::plan());
        out["gate"] =
            json!({"passed": g.passed(), "failed": g.failed(), "summary": g.summary(), "s": lap()});
    }
    Ok(out)
}

fn main() -> Result<(), String> {
    let o = options()?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(o.threads)
        .build_global()
        .map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&o.out).map_err(|e| e.to_string())?;
    let jobs: Value = serde_json::from_slice(&std::fs::read(&o.jobs).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let mut log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(o.out.join("results.jsonl"))
        .map_err(|e| e.to_string())?;
    for job in jobs.as_array().ok_or("jobs: a list")? {
        let name = job["name"].as_str().unwrap_or("?");
        if o.only.as_ref().is_some_and(|t| !name.contains(t.as_str())) {
            continue;
        }
        let mut said = one(job, &o).unwrap_or_else(|e| json!({"name": name, "error": e}));
        said["peak_mib"] = json!(process::peak_bytes() >> 20);
        println!("{said}");
        writeln!(log, "{said}").map_err(|e| e.to_string())?;
    }
    Ok(())
}
