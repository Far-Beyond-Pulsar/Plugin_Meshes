//! The Clade fidelity harness (`docs/public/docs/engine-dev/geometry/clade.md`, section 1.2) on real plants.
//!
//! `m0_measure` (ignored: it reads plants outside the repository) measures representations of a
//! plant against the full plant at the plan's 48 cameras (8 yaws, 2 pitches, the hand-over and
//! 50% and 25% of its distance) and prints a summary per distance and filter scale, with
//! the plan's thresholds. A representation is a native `.mesh` (what the engine draws near today)
//! or a composed source (`.mpsrc`, prototypes and placements written by the bench tool that
//! composes the Clade USD files: references and point instancers expanded, nothing
//! simplified). The full plant is a composed source.
//!
//! `CLADE_PLANTS`: `name|representation|full|textures dir|species` items separated by `;`.
//! `CLADE_OUT`: a folder for review sheets (representation | full | difference x4, yaw 0
//! and pitch 0 at each distance). `CLADE_HANDOVER`: the plant's diameter as a share of
//! the image height at the hand-over (default 200/720: `impostors.switch_pixels` 200 at the
//! bench's 720-pixel internal frame). `CLADE_HEIGHT`: image height (default 768);
//! `CLADE_FRAMES`: jittered frames resolved per picture (default 16, the temporal pass's view).
//! Field of view 45 degrees vertical, the editor viewport's.

#![expect(clippy::disallowed_methods)]

use std::path::{Path, PathBuf};

use helio_clade_build::fidelity::*;

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn f32_at(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

fn snorm8(v: u32, shift: u32) -> f32 {
    (((v >> shift) & 0xff) as u8 as i8) as f32 / 127.0
}

/// A native `.mesh` (versions 3 to 5: 40-byte vertices, `u32` indices, sections as JSON after
/// the geometry; `material_slot` per section).
fn read_mesh(path: &Path) -> Proto {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&b[0..4], b"PMSH");
    let ver = u32_at(&b, 4);
    let vc = u64_at(&b, 8) as usize;
    let ic = u64_at(&b, 16) as usize;
    let header = match ver {
        3 => 48,
        4 => 56,
        5 => 81,
        _ => panic!("mesh version {ver}"),
    };
    let meta_len = u64_at(&b, 40) as usize;
    let mut verts = Vec::with_capacity(vc);
    for k in 0..vc {
        let o = header + k * 40;
        let n = u32_at(&b, o + 32);
        verts.push(Vertex {
            p: [f32_at(&b, o), f32_at(&b, o + 4), f32_at(&b, o + 8)],
            n: [snorm8(n, 0), snorm8(n, 8), snorm8(n, 16)],
            uv: [f32_at(&b, o + 16), f32_at(&b, o + 20)],
        });
    }
    let istart = header + vc * 40;
    let indices: Vec<u32> = (0..ic).map(|k| u32_at(&b, istart + k * 4)).collect();
    let tris: Vec<[u32; 3]> = indices.as_chunks::<3>().0.to_vec();
    let mut tri_material = vec![0u32; tris.len()];
    let meta = std::str::from_utf8(&b[istart + ic * 4..istart + ic * 4 + meta_len]).unwrap();
    // `[[{"first_index":..,"index_count":..,"material_slot":..},..],..]`: read the three numbers of
    // each section without a JSON dependency.
    let sections = meta.split("},{").filter(|s| s.contains("first_index"));
    for s in sections {
        let num = |key: &str| -> usize {
            let at = s.find(key).unwrap_or_else(|| panic!("{key} in {s}")) + key.len() + 2;
            s[at..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect::<String>()
                .parse()
                .unwrap()
        };
        let (first, count, slot) = (
            num("\"first_index"),
            num("\"index_count"),
            num("\"material_slot"),
        );
        for t in tri_material.iter_mut().skip(first / 3).take(count / 3) {
            *t = slot as u32;
        }
    }
    Proto {
        verts,
        tris,
        tri_material,
    }
}

/// The bench tool's composed source (`bench\tools\clade\usd_inst_src`): "MPSRC001", the
/// prototypes (vertices: position, normal, uv as f32; triangles: three indices and a material,
/// 0 bark and 1 leaf) and the placements (prototype and the rows of a 3x4 matrix).
fn read_mpsrc(path: &Path) -> (Vec<Proto>, Vec<Placement>) {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&b[0..8], b"MPSRC001");
    let mut o = 8;
    let mut next = || {
        let v = u32_at(&b, o);
        o += 4;
        v
    };
    let mut protos = Vec::new();
    for _ in 0..next() {
        let (nv, nt) = (next() as usize, next() as usize);
        let mut verts = Vec::with_capacity(nv);
        for _ in 0..nv {
            let f: [f32; 8] = std::array::from_fn(|_| f32::from_bits(next()));
            verts.push(Vertex {
                p: [f[0], f[1], f[2]],
                n: [f[3], f[4], f[5]],
                uv: [f[6], f[7]],
            });
        }
        let mut tris = Vec::with_capacity(nt);
        let mut tri_material = Vec::with_capacity(nt);
        for _ in 0..nt {
            tris.push([next(), next(), next()]);
            tri_material.push(next());
        }
        protos.push(Proto {
            verts,
            tris,
            tri_material,
        });
    }
    let mut placements = Vec::new();
    for _ in 0..next() {
        let proto = next();
        let m: [[f32; 4]; 3] =
            std::array::from_fn(|_| std::array::from_fn(|_| f32::from_bits(next())));
        placements.push(Placement { proto, m });
    }
    (protos, placements)
}

fn texture(path: &Path) -> Texture {
    let img = image::open(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .to_rgba8();
    let (w, h) = img.dimensions();
    let texels = img
        .pixels()
        .map(|p| {
            [
                srgb_to_linear(p[0] as f32 / 255.0),
                srgb_to_linear(p[1] as f32 / 255.0),
                srgb_to_linear(p[2] as f32 / 255.0),
                p[3] as f32 / 255.0,
            ]
        })
        .collect();
    Texture { w, h, texels }
}

/// Slot 0 bark, slot 1 leaf: the bench's tree materials (`<species>_bark_b.png`,
/// `<species>_leaf_b.png`), leaves alpha-tested at one half as the bench's near drawer does.
fn materials(dir: &Path, species: &str) -> Vec<Material> {
    vec![
        Material {
            albedo: Some(texture(&dir.join(format!("{species}_bark_b.png")))),
            tint: [1.0; 3],
            alpha_cutoff: None,
            ..Material::default()
        },
        Material {
            albedo: Some(texture(&dir.join(format!("{species}_leaf_b.png")))),
            tint: [1.0; 3],
            alpha_cutoff: Some(0.5),
            ..Material::default()
        },
    ]
}

fn load(path: &Path, mats: Vec<Material>) -> Plant {
    match path.extension().and_then(|e| e.to_str()) {
        Some("mpsrc") => {
            let (protos, placements) = read_mpsrc(path);
            Plant {
                protos,
                placements,
                materials: mats,
            }
        }
        _ => Plant::single(read_mesh(path), mats),
    }
}

fn to_rgb(img: &Image) -> image::RgbImage {
    image::RgbImage::from_fn(img.w, img.h, |x, y| {
        let c = img.rgb[(y * img.w + x) as usize];
        image::Rgb([c[0] as u8, c[1] as u8, c[2] as u8])
    })
}

fn diff_x4(a: &Image, b: &Image) -> image::RgbImage {
    image::RgbImage::from_fn(a.w, a.h, |x, y| {
        let i = (y * a.w + x) as usize;
        let d: [f32; 3] =
            std::array::from_fn(|k| ((a.rgb[i][k] - b.rgb[i][k]).abs() * 4.0).min(255.0));
        image::Rgb([d[0] as u8, d[1] as u8, d[2] as u8])
    })
}

/// `CLADE_HEIGHT` (default 768) and `CLADE_FRAMES` (resolved jittered frames, default
/// 16) over the plan's resolve.
fn resolve() -> Resolve {
    let var = |k: &str| std::env::var(k).ok().map(|v| v.parse::<u32>().unwrap());
    Resolve {
        height: var("CLADE_HEIGHT").unwrap_or(Resolve::PLAN.height),
        frames: var("CLADE_FRAMES").unwrap_or(Resolve::PLAN.frames),
        ..Resolve::PLAN
    }
}

/// The camera moved sideways and up by a quarter of a pixel at the plant's distance: a change no
/// viewer sees (the temporal pass's jitter moves the view by more every frame).
/// One camera's measurements: per representation, the fidelity at each of [`SCALES`] and the
/// triangles drawn.
struct Row {
    view: View,
    floor: [Fidelity; 3],
    reps: Vec<([Fidelity; 3], u64)>,
}

fn sheet(a: &Image, b: &Image, path: &Path) {
    let h = a.h;
    let mut s = image::RgbImage::new(a.w * 3, h);
    image::imageops::replace(&mut s, &to_rgb(a), 0, 0);
    image::imageops::replace(&mut s, &to_rgb(b), a.w as i64, 0);
    image::imageops::replace(&mut s, &diff_x4(a, b), 2 * a.w as i64, 0);
    s.save(path).unwrap();
}

/// M0's measurements, per plant and camera of section 1.2 (the full plant drawn once per camera):
///
/// - `floor`: the full plant from a camera moved by a quarter of a pixel (the measure's floor: a
///   threshold this fails cannot tell any representation from the plant itself);
/// - `near`: the representation named in `CLADE_PLANTS` (today's near `.mesh`);
/// - `levels pe`, `levels+grow pe`: the composed source with geometry levels chosen per placement
///   at a projected error of 0.5, 1 and 2 pixels, drawn as simplified or grown back to their area
///   ([`helio_clade_build::levels`]).
///
/// Prints, per representation, distance and filter scale: IoU, colour mean, p99, area, the
/// cameras passing section 1.2's thresholds, and the cameras within the floor (no worse than the
/// quarter-pixel move on IoU, colour mean and p99, and area within 1.5%).
#[test]
#[ignore = "reads plants outside the repository: CLADE_PLANTS (see the file's header)"]
fn m0_measure() {
    use helio_clade_build::levels::{apply, build_levels, choose};
    use rayon::prelude::*;
    let list = std::env::var("CLADE_PLANTS").expect("CLADE_PLANTS");
    let out = std::env::var_os("CLADE_OUT").map(PathBuf::from);
    let share: f32 = std::env::var("CLADE_HANDOVER")
        .ok()
        .map(|v| v.parse().unwrap())
        .unwrap_or(200.0 / 720.0);
    let res = resolve();
    let light = Light::default();
    if let Some(o) = &out {
        std::fs::create_dir_all(o).unwrap();
    }
    for item in list.split(';').filter(|s| !s.is_empty()) {
        let f: Vec<&str> = item.split('|').collect();
        let (name, rep_path, full_path, tex_dir, species) = (
            f[0],
            Path::new(f[1]),
            Path::new(f[2]),
            Path::new(f[3]),
            f[4],
        );
        let started = std::time::Instant::now();
        let near = load(rep_path, materials(tex_dir, species));
        let full = load(full_path, materials(tex_dir, species));
        let levels: Vec<_> = full.protos.par_iter().map(build_levels).collect();
        let (rb, fb) = (near.bounds(), full.bounds());
        println!(
            "PLANT {name}: near {} tris, bounds {:?}..{:?}; full {} tris drawn ({} stored, {} prototypes, {} placements), bounds {:?}..{:?}; levels {} stored over all levels",
            near.triangles(), rb.0, rb.1, full.triangles(), full.stored_triangles(), full.protos.len(), full.placements.len(), fb.0, fb.1,
            levels.iter().flat_map(|c| c.iter().map(|l| l.tris.len())).sum::<usize>()
        );
        let (c, r) = full.sphere();
        let views = plan_views(share);
        let rows: Vec<Row> = views
            .par_iter()
            .map(|v| {
                let cam = camera_for(c, r, v.diameter_share, v.yaw, v.pitch, res.fov_y);
                let truth = res.render(&full, &cam, &light);
                let floor = compare_scales(
                    &res.render(&full, &quarter_pixel_moved(&cam, c, res.height), &light),
                    &truth,
                );
                let mut reps = vec![(
                    compare_scales(&res.render(&near, &cam, &light), &truth),
                    near.triangles(),
                )];
                for (grow, pe) in variants() {
                    let drawn = apply(
                        &full,
                        &levels,
                        &choose(&full, &levels, &cam, res.height, pe, grow),
                        grow,
                    );
                    reps.push((
                        compare_scales(&res.render(&drawn, &cam, &light), &truth),
                        drawn.triangles(),
                    ));
                }
                Row {
                    view: *v,
                    floor,
                    reps,
                }
            })
            .collect();
        let labels: Vec<String> = std::iter::once("near".to_string())
            .chain(
                variants().map(|(g, pe)| format!("levels{} pe {pe}", if g { "+grow" } else { "" })),
            )
            .collect();
        for dist in [1.0f32, 0.5, 0.25] {
            let at: Vec<&Row> = rows
                .iter()
                .filter(|r| (r.view.diameter_share - share / dist).abs() < 1e-6)
                .collect();
            let n = at.len() as f64;
            for (si, k) in SCALES.iter().enumerate() {
                let fl = |g: &dyn Fn(&Fidelity) -> f64| {
                    at.iter().map(|r| g(&r.floor[si])).sum::<f64>() / n
                };
                println!(
                    "M0 {name} {:>3.0}% x{k} floor          : iou {:.4} colour {:5.2} p99 {:5.1} area {:.4}",
                    dist * 100.0, fl(&|m| m.iou), fl(&|m| m.mean_abs), fl(&|m| m.p99), fl(&|m| m.area_ratio)
                );
                for (ri, label) in labels.iter().enumerate() {
                    let g = |q: &dyn Fn(&Fidelity) -> f64| {
                        at.iter().map(|r| q(&r.reps[ri].0[si])).sum::<f64>() / n
                    };
                    let tris = at.iter().map(|r| r.reps[ri].1 as f64).sum::<f64>() / n;
                    let plan = at
                        .iter()
                        .filter(|r| Thresholds::PLAN.passes(&r.reps[ri].0[si]))
                        .count();
                    let floor_ok = at
                        .iter()
                        .filter(|r| within_floor(&r.reps[ri].0[si], &r.floor[si]))
                        .count();
                    println!(
                        "M0 {name} {:>3.0}% x{k} {label:<15}: iou {:.4} colour {:5.2} p99 {:5.1} area {:.4}; tris {:>10.0} ({:5.2}% of full); plan {plan}/{}; within floor {floor_ok}/{}",
                        dist * 100.0, g(&|m| m.iou), g(&|m| m.mean_abs), g(&|m| m.p99), g(&|m| m.area_ratio), tris, tris / full.triangles() as f64 * 100.0, at.len(), at.len()
                    );
                }
            }
            if let Some(o) = &out {
                // The first camera of the distance (yaw 0, pitch 0): near, levels at 1 px, floor.
                let v = at[0].view;
                let cam = camera_for(c, r, v.diameter_share, v.yaw, v.pitch, res.fov_y);
                let truth = res.render(&full, &cam, &light);
                let pct = dist * 100.0;
                sheet(
                    &res.render(&near, &cam, &light),
                    &truth,
                    &o.join(format!("{name}_{pct:.0}pct_near-full-diffx4.png")),
                );
                for grow in [false, true] {
                    let drawn = apply(
                        &full,
                        &levels,
                        &choose(&full, &levels, &cam, res.height, 1.0, grow),
                        grow,
                    );
                    let tag = if grow { "levels1px_grow" } else { "levels1px" };
                    sheet(
                        &res.render(&drawn, &cam, &light),
                        &truth,
                        &o.join(format!("{name}_{pct:.0}pct_{tag}-full-diffx4.png")),
                    );
                }
                sheet(
                    &res.render(&full, &quarter_pixel_moved(&cam, c, res.height), &light),
                    &truth,
                    &o.join(format!("{name}_{pct:.0}pct_floor-full-diffx4.png")),
                );
            }
        }
        println!(
            "PLANT {name}: measured in {:.1} s",
            started.elapsed().as_secs_f32()
        );
    }
}

/// The geometry-level variants measured: (drawn grown, projected error in pixels).
fn variants() -> impl Iterator<Item = (bool, f32)> {
    [false, true]
        .into_iter()
        .flat_map(|g| [0.5f32, 1.0, 2.0].into_iter().map(move |pe| (g, pe)))
}

/// An instanced source (`.plantsrc`, `helio_clade_format::source`) with its materials: albedo
/// from the paths the source names (relative to its folder), alpha test as authored; and which
/// materials are foliage.
fn load_source(
    path: &Path,
) -> (
    helio_clade_format::source::PlantSource,
    Vec<Material>,
    Vec<bool>,
) {
    use helio_clade_format::source::{MaterialRole, PlantSource};
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let src = PlantSource::decode(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let dir = path.parent().unwrap();
    let mats = src
        .materials
        .iter()
        .map(|m| Material {
            albedo: (!m.albedo.is_empty()).then(|| texture(&dir.join(&m.albedo))),
            tint: m.base_color,
            alpha_cutoff: m.alpha_cutoff,
            ..Material::default()
        })
        .collect();
    let foliage = src
        .materials
        .iter()
        .map(|m| m.role == MaterialRole::Foliage)
        .collect();
    (src, mats, foliage)
}

/// The cook's level chains ([`helio_clade_build::cook`], real geometry only) on instanced
/// sources, against the full plant at the plan's 48 cameras, with the quarter-pixel floor of each
/// camera; per representation also the triangles left after a hierarchical-depth occlusion test
/// of every piece ([`occlusion_survivors`]).
///
/// `CLADE_SOURCES`: `name|path.plantsrc` items separated by `;`. `CLADE_PE`: projected
/// errors in pixels, separated by `,` (default `0.5,1`). `CLADE_THIN_PX`: thinning below this
/// many pixels (default 0: off); `CLADE_MAX_BOOST` (default 2); `CLADE_SOLID_PE_SCALE`: the pixel
/// error of bark-only prototypes over the leaves' (default 1).
#[test]
#[ignore = "reads plants outside the repository: CLADE_SOURCES (see the test's doc)"]
fn m1_cook_study() {
    use helio_clade_build::cook::{apply, choose, cook, roles, triangles_by_role, Thinning};
    use helio_clade_build::source::{plant, Shape};
    use rayon::prelude::*;
    let list = std::env::var("CLADE_SOURCES").expect("CLADE_SOURCES");
    let out = std::env::var_os("CLADE_OUT").map(PathBuf::from);
    let share: f32 = std::env::var("CLADE_HANDOVER")
        .ok()
        .map(|v| v.parse().unwrap())
        .unwrap_or(200.0 / 720.0);
    let pes: Vec<f32> = std::env::var("CLADE_PE")
        .unwrap_or_else(|_| "0.5,1".into())
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    let thin = Thinning {
        min_part_px: std::env::var("CLADE_THIN_PX")
            .ok()
            .map(|v| v.parse().unwrap())
            .unwrap_or(0.0),
        max_boost: std::env::var("CLADE_MAX_BOOST")
            .ok()
            .map(|v| v.parse().unwrap())
            .unwrap_or(2.0),
        solid_error_scale: std::env::var("CLADE_SOLID_PE_SCALE")
            .ok()
            .map(|v| v.parse().unwrap())
            .unwrap_or(1.0),
        ..Thinning::OFF
    };
    let res = resolve();
    let light = Light::default();
    if let Some(o) = &out {
        std::fs::create_dir_all(o).unwrap();
    }
    for item in list.split(';').filter(|s| !s.is_empty()) {
        let (name, path) = item.split_once('|').unwrap();
        let (src, mats, foliage) = load_source(Path::new(path));
        let full = plant(&src, Shape::Pieces, mats);
        let started = std::time::Instant::now();
        let cooked = cook(&full, &foliage);
        let only = roles(&full, &foliage);
        println!(
            "COOK {name}: {} prototypes, {} placements, {} triangles drawn ({} stored); cooked in {:.1} s; thinning {thin:?}",
            full.protos.len(), full.placements.len(), full.triangles(), full.stored_triangles(), started.elapsed().as_secs_f32()
        );
        for (i, c) in cooked.chains.iter().enumerate() {
            let uses = full
                .placements
                .iter()
                .filter(|p| p.proto as usize == i)
                .count();
            println!(
                "COOK {name} proto {i:>2} x{uses:>6}: {}",
                c.iter()
                    .map(|r| format!("{}@{:.4}g{:.2}", r.proto.tris.len(), r.error, r.grow))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
        let (c, r) = full.sphere();
        let views = plan_views(share);
        // Per camera: floor; per projected error: fidelity, (solid, foliage) triangles, and the
        // triangles left after occlusion.
        let rows: Vec<(View, [Fidelity; 3], Vec<([Fidelity; 3], u64, u64, u64)>)> = views
            .par_iter()
            .map(|v| {
                let cam = camera_for(c, r, v.diameter_share, v.yaw, v.pitch, res.fov_y);
                let truth = res.render(&full, &cam, &light);
                let floor = compare_scales(
                    &res.render(&full, &quarter_pixel_moved(&cam, c, res.height), &light),
                    &truth,
                );
                let reps = pes
                    .iter()
                    .map(|&pe| {
                        let drawn = apply(
                            &full,
                            &cooked,
                            &choose(&full, &cooked, &only, &cam, res.height, pe, &thin, None),
                        );
                        let (s, f) = triangles_by_role(&drawn, &foliage);
                        let keep = occlusion_survivors(&drawn, &cam, res.height);
                        let after: u64 = drawn
                            .placements
                            .iter()
                            .zip(&keep)
                            .filter(|(_, k)| **k)
                            .map(|(p, _)| drawn.protos[p.proto as usize].tris.len() as u64)
                            .sum();
                        (
                            compare_scales(&res.render(&drawn, &cam, &light), &truth),
                            s,
                            f,
                            after,
                        )
                    })
                    .collect();
                (*v, floor, reps)
            })
            .collect();
        for dist in [1.0f32, 0.5, 0.25] {
            let at: Vec<_> = rows
                .iter()
                .filter(|r| (r.0.diameter_share - share / dist).abs() < 1e-6)
                .collect();
            let n = at.len() as f64;
            let fl = |g: &dyn Fn(&Fidelity) -> f64| at.iter().map(|r| g(&r.1[0])).sum::<f64>() / n;
            println!(
                "M1 {name} {:>3.0}% floor        : iou {:.4} colour {:5.2} p99 {:5.1}",
                dist * 100.0,
                fl(&|m| m.iou),
                fl(&|m| m.mean_abs),
                fl(&|m| m.p99)
            );
            for (ri, pe) in pes.iter().enumerate() {
                let g = |q: &dyn Fn(&Fidelity) -> f64| {
                    at.iter().map(|r| q(&r.2[ri].0[0])).sum::<f64>() / n
                };
                let mean = |k: usize| {
                    at.iter()
                        .map(|r| [r.2[ri].1, r.2[ri].2, r.2[ri].3][k] as f64)
                        .sum::<f64>()
                        / n
                };
                let floor_ok = at
                    .iter()
                    .filter(|r| within_floor(&r.2[ri].0[0], &r.1[0]))
                    .count();
                let worst_area = at
                    .iter()
                    .map(|r| (r.2[ri].0[0].area_ratio - 1.0).abs())
                    .fold(0.0, f64::max);
                println!(
                    "M1 {name} {:>3.0}% cook pe {pe:<4}: iou {:.4} colour {:5.2} p99 {:5.1} area {:.4} (worst {:.4}); tris {:>9.0} (solid {:>9.0} foliage {:>9.0}), after occlusion {:>9.0}; within floor {floor_ok}/{}",
                    dist * 100.0, g(&|m| m.iou), g(&|m| m.mean_abs), g(&|m| m.p99), g(&|m| m.area_ratio), worst_area, mean(0) + mean(1), mean(0), mean(1), mean(2), at.len()
                );
            }
            if let Some(o) = &out {
                let v = at[0].0;
                let cam = camera_for(c, r, v.diameter_share, v.yaw, v.pitch, res.fov_y);
                let truth = res.render(&full, &cam, &light);
                let pe = pes[0];
                let drawn = apply(
                    &full,
                    &cooked,
                    &choose(&full, &cooked, &only, &cam, res.height, pe, &thin, None),
                );
                sheet(
                    &res.render(&drawn, &cam, &light),
                    &truth,
                    &o.join(format!(
                        "{name}_{:.0}pct_cook_pe{pe}-full-diffx4.png",
                        dist * 100.0
                    )),
                );
            }
        }
        println!(
            "COOK {name}: measured in {:.1} s",
            started.elapsed().as_secs_f32()
        );
    }
}

/// Bark prototypes' connected components (welded by position): how a branch is built, for the
/// M2 budget work. `CLADE_SOURCES` as [`m1_cook_study`].
#[test]
#[ignore = "reads plants outside the repository: CLADE_SOURCES"]
fn m2_bark_components() {
    use helio_clade_build::cook::{components, roles, Role};
    use helio_clade_build::source::{plant, Shape};
    let list = std::env::var("CLADE_SOURCES").expect("CLADE_SOURCES");
    for item in list.split(';').filter(|s| !s.is_empty()) {
        let (name, path) = item.split_once('|').unwrap();
        let (src, mats, foliage) = load_source(Path::new(path));
        let full = plant(&src, Shape::Pieces, mats);
        let only = roles(&full, &foliage);
        for (i, p) in full.protos.iter().enumerate() {
            if only[i] == Role::Foliage {
                continue;
            }
            let comps = components(p);
            let mut sizes: Vec<usize> = comps.iter().map(|c| c.len()).collect();
            sizes.sort_unstable();
            let n = sizes.len();
            println!(
                "BARK {name} proto {i} ({:?}): {} tris, {n} components; tris per component min {} p25 {} median {} p75 {} max {}",
                only[i], p.tris.len(), sizes[0], sizes[n / 4], sizes[n / 2], sizes[3 * n / 4], sizes[n - 1]
            );
        }
    }
}

/// One representation of the M2 budget study: a name and its level and thinning settings.
struct M2Config {
    name: String,
    pe: f32,
    thin: helio_clade_build::cook::Thinning,
    temporal: bool,
    /// 0: every piece takes its levels; 1: foliage held at L0 (bark levels only); 2: bark held at L0.
    levels: u8,
    /// Overrides of the cooked exponents (leaves, twigs): `gl`, `gt`; `None` keeps the cook's.
    exponents: [Option<f32>; 2],
    /// Overrides of the cooked twig cap (`cap`, 0: the setting alone) and thinning size (`part`, 0 likewise).
    cap: Option<f32>,
    part: Option<f32>,
}

impl M2Config {
    /// The cooked per-plant values with this configuration's overrides.
    fn plant(
        &self,
        cooked: helio_clade_format::thinning::PlantTuning,
    ) -> helio_clade_format::thinning::PlantTuning {
        helio_clade_format::thinning::PlantTuning {
            exponents: [
                self.exponents[0].unwrap_or(cooked.exponents[0]),
                self.exponents[1].unwrap_or(cooked.exponents[1]),
            ],
            twig_cap: self.cap.unwrap_or(cooked.twig_cap),
            part_px: self.part.unwrap_or(cooked.part_px),
            twig_px: cooked.twig_px,
            max_boost: cooked.max_boost,
        }
    }
}

/// `CLADE_CONFIGS`: `name:key=value,key=value` items separated by `;`. Keys: `pe` (pixel
/// error, default 0.5), `thin` (foliage `min_part_px`, 0), `boost` (`max_boost`, 2), `bark`
/// (`solid_error_scale`, 1), `twig` (`min_twig_px`, 0), `twiglen` (`max_twig_len_px`, 8), `widen`
/// (`max_twig_widen`, 4), `temporal` (0 or 1: rotate the survivors every frame, 0), `levels` (0 all,
/// 1 foliage held at L0, 2 bark held at L0; for unthinned configurations).
fn m2_configs() -> Vec<M2Config> {
    use helio_clade_build::cook::Thinning;
    let list = std::env::var("CLADE_CONFIGS").unwrap_or_else(|_| "base:pe=0.5".into());
    list.split(';')
        .filter(|s| !s.is_empty())
        .map(|item| {
            let (name, kv) = item.split_once(':').unwrap_or((item, ""));
            let mut c = M2Config {
                name: name.into(),
                pe: 0.5,
                thin: Thinning {
                    max_boost: 2.0,
                    max_twig_len_px: 8.0,
                    max_twig_widen: 4.0,
                    ..Thinning::OFF
                },
                temporal: false,
                levels: 0,
                exponents: [None; 2],
                cap: None,
                part: None,
            };
            for pair in kv.split(',').filter(|s| !s.is_empty()) {
                let (k, v) = pair.split_once('=').unwrap();
                let v: f32 = v.parse().unwrap();
                match k {
                    "pe" => c.pe = v,
                    "thin" => c.thin.min_part_px = v,
                    "boost" => c.thin.max_boost = v,
                    "bark" => c.thin.solid_error_scale = v,
                    "twig" => c.thin.min_twig_px = v,
                    "twiglen" => c.thin.max_twig_len_px = v,
                    "widen" => c.thin.max_twig_widen = v,
                    "temporal" => c.temporal = v != 0.0,
                    "levels" => c.levels = v as u8,
                    "gl" => c.exponents[0] = Some(v),
                    "gt" => c.exponents[1] = Some(v),
                    "cap" => c.cap = Some(v),
                    "part" => c.part = Some(v),
                    _ => panic!("unknown key {k}"),
                }
            }
            c
        })
        .collect()
}

/// `CLADE_ACCEPT`: the cook's level acceptance ([`helio_clade_build::acceptance`]): `off`,
/// or `key=value` pairs separated by `,` over the defaults: `slack`
/// (`iou_slack`), `pe` (`pixel_error`). Unset: [`CookOptions::DEFAULT`].
fn cook_options() -> helio_clade_build::cook::CookOptions {
    use helio_clade_build::acceptance::Acceptance;
    use helio_clade_build::cook::CookOptions;
    match std::env::var("CLADE_ACCEPT").ok().as_deref() {
        None | Some("") => CookOptions::DEFAULT,
        Some("off") => CookOptions {
            acceptance: None,
            ..CookOptions::DEFAULT
        },
        Some(kv) => {
            let mut a = Acceptance::DEFAULT;
            let mut solve = true;
            for pair in kv.split(',') {
                let (k, v) = pair.split_once('=').unwrap();
                match k {
                    "slack" => a.iou_slack = v.parse().unwrap(),
                    "pe" => a.pixel_error = v.parse().unwrap(),
                    "grow" => a.max_grow = v.parse().unwrap(),
                    "tune" => solve = v != "0",
                    _ => panic!("unknown key {k}"),
                }
            }
            CookOptions {
                acceptance: Some(a),
                tune_plant: solve,
            }
        }
    }
}

/// The plant's edit layer as the editor saves and the cook reads it: `<name>.plantedit` beside the
/// source, the default (no change) when there is none. An unreadable layer stops the study.
fn edit_layer(source: &Path) -> helio_clade_build::layer::Layer {
    use helio_clade_build::layer;
    let path = source.with_extension(layer::EXTENSION);
    match std::fs::read(&path) {
        Ok(bytes) => layer::decode(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Default::default(),
        Err(e) => panic!("{}: {e}", path.display()),
    }
}

/// The M2 study gates what was saved: the layer beside a source is read, and only there.
#[test]
fn the_budget_study_reads_the_edit_layer_beside_the_source() {
    use helio_clade_build::layer::{encode, Layer, Overrides};
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let source = dir.join("layered.plantsrc");
    let layer = Layer {
        overrides: Overrides {
            twig_px: Some(0.75),
            ..Overrides::NONE
        },
        ..Layer::default()
    };
    std::fs::write(dir.join("layered.plantedit"), encode(&layer).unwrap()).unwrap();
    assert_eq!(edit_layer(&source), layer);
    assert_eq!(edit_layer(&dir.join("no_layer.plantsrc")), Layer::default());
}

/// The M2 budget study (`docs/public/docs/engine-dev/geometry/clade.md`, "As built", M2): the cook's level chains with
/// bark split into its pieces (`CLADE_SPLIT`, default 1), each configuration of
/// `CLADE_CONFIGS` against the full plant at the plan's 48 cameras, judged on the picture the
/// temporal pass resolves (16 jittered frames; a temporal configuration draws a different subset
/// every frame), with the quarter-pixel floor per camera, triangles drawn (mean over the frames),
/// and the flicker of a moving view (a running mean of [`MOVING_HISTORY_SAMPLES`] samples) against
/// the full plant's own (the jitter's).
///
/// A source's `.plantedit` layer is applied as the editor applies it: placement edits and material
/// roles to the source (the full plant too), its overrides over the cook's choice, its level bias
/// over `pe`. `CLADE_CONFIGS` keys win over it. The twig width override multiplies the setting, so
/// it acts only with `twig` above 0 (the setting's default is 1).
#[test]
#[ignore = "reads plants outside the repository: CLADE_SOURCES"]
fn m2_budget_study() {
    use helio_clade_build::cook::{
        apply, choose_at, cook_layered, cook_with, from_asset, roles, split_pieces,
        triangles_by_role, Role,
    };
    use helio_clade_build::source::{plant, Shape};
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    let list = std::env::var("CLADE_SOURCES").expect("CLADE_SOURCES");
    let out = std::env::var_os("CLADE_OUT").map(PathBuf::from);
    let share: f32 = std::env::var("CLADE_HANDOVER")
        .ok()
        .map(|v| v.parse().unwrap())
        .unwrap_or(200.0 / 720.0);
    let split = std::env::var("CLADE_SPLIT")
        .map(|v| v != "0")
        .unwrap_or(true);
    let only_dist: Option<Vec<f32>> = std::env::var("CLADE_DISTANCE")
        .ok()
        .map(|v| v.split(',').map(|d| d.parse().unwrap()).collect());
    let configs = m2_configs();
    let res = resolve();
    let light = Light::default();
    if let Some(o) = &out {
        std::fs::create_dir_all(o).unwrap();
    }
    for item in list.split(';').filter(|s| !s.is_empty()) {
        let (name, path) = item.split_once('|').unwrap();
        let (src, mats, _) = load_source(Path::new(path));
        let layer = edit_layer(Path::new(path));
        let edited = layer.apply_to_source(&src);
        let foliage: Vec<bool> = edited
            .source
            .materials
            .iter()
            .map(|m| m.role == helio_clade_format::source::MaterialRole::Foliage)
            .collect();
        if layer != Default::default() {
            println!("M2 {name}: .plantedit {:?}; {} edits ({} orphaned), {} material overrides ({} unknown)", layer.overrides, layer.edits.len(), edited.orphans.len(), layer.materials.len(), edited.unknown_materials.len());
        }
        let full = plant(&edited.source, Shape::Pieces, mats);
        let bias = layer.overrides.level_bias;
        let started = std::time::Instant::now();
        // Through the cooked file (the `.clade` the editor prepares), unless splitting is off.
        let opts = cook_options();
        let (pieces, cooked) = if split {
            let bytes = std::fs::read(path).unwrap();
            let encoded = cook_layered(&src, helio_clade_format::fnv1a64(&bytes), &layer, &opts)
                .0
                .encode()
                .unwrap();
            println!("M2 {name}: .clade {:.2} MB", encoded.len() as f64 / 1e6);
            let asset = helio_clade_format::cooked::Clade::decode(&encoded).unwrap();
            from_asset(&asset, full.materials.clone())
        } else {
            let pieces = split_pieces(&full, &foliage);
            let mut cooked = cook_with(&pieces, &foliage, &opts);
            cooked.plant = layer.overrides.apply(cooked.plant);
            (pieces, cooked)
        };
        let stored = |f: &dyn Fn(&helio_clade_build::cook::PieceShape) -> bool| -> (usize, usize) {
            cooked
                .chains
                .iter()
                .zip(&cooked.shapes)
                .filter(|(_, s)| f(s))
                .fold((0, 0), |(n, l), (c, _)| (n + 1, l + c.len()))
        };
        let (bark_n, bark_l) = stored(&|s| s.tube_radius > 0.0);
        let (other_n, other_l) = stored(&|s| s.tube_radius == 0.0);
        println!("M2 {name}: cook {opts:?}; plant {:?} (chosen in the cook); levels a piece: tubes {:.2}, others {:.2}", cooked.plant, bark_l as f64 / bark_n.max(1) as f64, other_l as f64 / other_n.max(1) as f64);
        // The foliage meshes' chains (few, placed many times): triangles, error, growth.
        for (i, (c, s)) in
            cooked
                .chains
                .iter()
                .zip(&cooked.shapes)
                .enumerate()
                .filter(|(_, (c, s))| {
                    s.tube_radius == 0.0
                        && !c[0].proto.tris.is_empty()
                        && c[0].proto.tri_material.iter().any(|&m| foliage[m as usize])
                })
        {
            println!(
                "M2 {name} mesh {i}{}: {}",
                if s.needle_axis.is_some() {
                    " (needle)"
                } else {
                    ""
                },
                c.iter()
                    .map(|r| format!("{}@{:.5}g{:.3}", r.proto.tris.len(), r.error, r.grow))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
        let only = roles(&pieces, &foliage);
        let tubes = cooked.shapes.iter().filter(|s| s.tube_radius > 0.0).count();
        let needles = cooked
            .shapes
            .iter()
            .filter(|s| s.needle_axis.is_some())
            .count();
        let tube_placements = pieces
            .placements
            .iter()
            .filter(|p| cooked.shapes[p.proto as usize].tube_radius > 0.0)
            .count();
        println!(
            "M2 {name}: {} prototypes ({tubes} bark tubes, {needles} needles), {} placements ({tube_placements} of tubes), {} triangles drawn; cooked in {:.1} s",
            pieces.protos.len(), pieces.placements.len(), pieces.triangles(), started.elapsed().as_secs_f32()
        );
        let (c, r) = full.sphere();
        let views: Vec<View> = plan_views(share)
            .into_iter()
            .filter(|v| {
                only_dist.as_ref().is_none_or(|ds| {
                    ds.iter()
                        .any(|d| (v.diameter_share - share / d).abs() < 1e-6)
                })
            })
            .collect();
        type Rep = ([Fidelity; 3], f64, f64, f64, f64, f64, f64);
        let rows: Vec<(View, [Fidelity; 3], f64, Vec<Rep>)> = views
            .par_iter()
            .map(|v| {
                let cam = camera_for(c, r, v.diameter_share, v.yaw, v.pitch, res.fov_y);
                let truth = res.render_temporal(&|_| full.clone(), &cam, &light);
                let floor = compare_scales(
                    &res.render(&full, &quarter_pixel_moved(&cam, c, res.height), &light),
                    &truth.resolved,
                );
                let reps = configs
                    .iter()
                    .map(|cfg| {
                        let (solid, leaf, tube, seen) = (
                            AtomicU64::new(0),
                            AtomicU64::new(0),
                            AtomicU64::new(0),
                            AtomicU64::new(0),
                        );
                        let draw = |f: u32| {
                            let ex = cfg.plant(cooked.plant);
                            let mut chosen = choose_at(
                                &pieces,
                                &cooked,
                                &only,
                                &cam,
                                res.height,
                                cfg.pe * bias,
                                &cfg.thin,
                                cfg.temporal.then_some(f),
                                ex,
                            );
                            if cfg.levels != 0 {
                                for (p, c) in pieces.placements.iter().zip(chosen.iter_mut()) {
                                    let leafy = only[p.proto as usize] != Role::Solid;
                                    if leafy == (cfg.levels == 1) {
                                        // (unthinned configurations: L0 is drawn as authored)
                                        c.rep = 0;
                                        c.widen = 1.0;
                                    }
                                }
                            }
                            let t: u64 = pieces
                                .placements
                                .iter()
                                .zip(&chosen)
                                .filter(|(p, c)| {
                                    c.scale > 0.0
                                        && cooked.shapes[p.proto as usize].tube_radius > 0.0
                                })
                                .map(|(p, c)| {
                                    cooked.chains[p.proto as usize][c.rep].proto.tris.len() as u64
                                })
                                .sum();
                            tube.fetch_add(t, Ordering::Relaxed);
                            let v: u64 = pieces
                                .placements
                                .iter()
                                .zip(&chosen)
                                .filter(|(p, c)| {
                                    c.scale > 0.0
                                        && in_view(
                                            &cam,
                                            res.height,
                                            &cooked.shapes[p.proto as usize],
                                            &p.m,
                                        )
                                })
                                .map(|(p, c)| {
                                    cooked.chains[p.proto as usize][c.rep].proto.tris.len() as u64
                                })
                                .sum();
                            seen.fetch_add(v, Ordering::Relaxed);
                            let drawn = apply(&pieces, &cooked, &chosen);
                            let (s, l) = triangles_by_role(&drawn, &foliage);
                            solid.fetch_add(s, Ordering::Relaxed);
                            leaf.fetch_add(l, Ordering::Relaxed);
                            drawn
                        };
                        let t = res.render_temporal(&draw, &cam, &light);
                        let frames = res.frames.max(1) as f64;
                        (
                            compare_scales(&t.resolved, &truth.resolved),
                            solid.into_inner() as f64 / frames,
                            leaf.into_inner() as f64 / frames,
                            t.flicker,
                            truth.flicker,
                            tube.into_inner() as f64 / frames,
                            seen.into_inner() as f64 / frames,
                        )
                    })
                    .collect();
                (*v, floor, truth.flicker, reps)
            })
            .collect();
        for dist in [1.0f32, 0.5, 0.25] {
            let at: Vec<_> = rows
                .iter()
                .filter(|r| (r.0.diameter_share - share / dist).abs() < 1e-6)
                .collect();
            if at.is_empty() {
                continue;
            }
            let n = at.len() as f64;
            let fl = |g: &dyn Fn(&Fidelity) -> f64| at.iter().map(|r| g(&r.1[0])).sum::<f64>() / n;
            println!(
                "M2 {name} {:>3.0}% floor              : iou {:.4} colour {:5.2} p99 {:5.1}; flicker {:.3}",
                dist * 100.0, fl(&|m| m.iou), fl(&|m| m.mean_abs), fl(&|m| m.p99), at.iter().map(|r| r.2).sum::<f64>() / n
            );
            for (ci, cfg) in configs.iter().enumerate() {
                let g = |q: &dyn Fn(&Fidelity) -> f64| {
                    at.iter().map(|r| q(&r.3[ci].0[0])).sum::<f64>() / n
                };
                let mean = |k: usize| {
                    at.iter()
                        .map(|r| {
                            [
                                r.3[ci].1, r.3[ci].2, r.3[ci].3, r.3[ci].4, r.3[ci].5, r.3[ci].6,
                            ][k]
                        })
                        .sum::<f64>()
                        / n
                };
                let floor_ok = at
                    .iter()
                    .filter(|r| within_floor(&r.3[ci].0[0], &r.1[0]))
                    .count();
                let worst_area = at
                    .iter()
                    .map(|r| (r.3[ci].0[0].area_ratio - 1.0).abs())
                    .fold(0.0, f64::max);
                let worst_iou = at
                    .iter()
                    .map(|r| r.3[ci].0[0].iou - r.1[0].iou)
                    .fold(f64::MAX, f64::min);
                let worst_flicker = at
                    .iter()
                    .map(|r| r.3[ci].3 / r.3[ci].4.max(1e-9))
                    .fold(0.0, f64::max);
                println!(
                    "M2 {name} {:>3.0}% {:<18}: iou {:.4} (worst vs floor {:+.4}) colour {:5.2} p99 {:5.1} area {:.4} (worst {:.4}); tris {:>9.0} (bark {:>9.0} of which tubes {:>8.0}, leaf {:>9.0}; in view {:>9.0}); flicker {:.3} vs full {:.3} (worst x{:.2}); within floor {floor_ok}/{}",
                    dist * 100.0, cfg.name, g(&|m| m.iou), worst_iou, g(&|m| m.mean_abs), g(&|m| m.p99), g(&|m| m.area_ratio), worst_area,
                    mean(0) + mean(1), mean(0), mean(4), mean(1), mean(5), mean(2), mean(3), worst_flicker, at.len()
                );
            }
            if let Some(o) = &out {
                let v = at[0].0;
                let cam = camera_for(c, r, v.diameter_share, v.yaw, v.pitch, res.fov_y);
                let truth = res.render(&full, &cam, &light);
                for cfg in &configs {
                    let t = res.render_temporal(
                        &|f| {
                            apply(
                                &pieces,
                                &cooked,
                                &choose_at(
                                    &pieces,
                                    &cooked,
                                    &only,
                                    &cam,
                                    res.height,
                                    cfg.pe * bias,
                                    &cfg.thin,
                                    cfg.temporal.then_some(f),
                                    cfg.plant(cooked.plant),
                                ),
                            )
                        },
                        &cam,
                        &light,
                    );
                    sheet(
                        &t.resolved,
                        &truth,
                        &o.join(format!(
                            "{name}_{:.0}pct_{}-full-diffx4.png",
                            dist * 100.0,
                            cfg.name
                        )),
                    );
                }
            }
        }
        println!(
            "M2 {name}: measured in {:.1} s",
            started.elapsed().as_secs_f32()
        );
    }
}

/// Whether a placed piece's bounding sphere meets the camera's view (the GPU cull's frustum test:
/// a square image of `h` pixels, near plane 1 cm).
fn in_view(
    cam: &Camera,
    h: u32,
    shape: &helio_clade_build::cook::PieceShape,
    m: &[[f32; 4]; 3],
) -> bool {
    let c = shape.centre;
    let w: V3 = std::array::from_fn(|k| m[k][0] * c[0] + m[k][1] * c[1] + m[k][2] * c[2] + m[k][3]);
    let s = (0..3)
        .map(|k| (m[0][k] * m[0][k] + m[1][k] * m[1][k] + m[2][k] * m[2][k]).sqrt())
        .fold(0.0, f32::max);
    let r = shape.radius * s;
    let f = cam.forward();
    let l = (f[0] * f[0] + f[2] * f[2]).sqrt().max(1e-6);
    let right = [-f[2] / l, 0.0, f[0] / l];
    let up = [
        right[1] * f[2] - right[2] * f[1],
        right[2] * f[0] - right[0] * f[2],
        right[0] * f[1] - right[1] * f[0],
    ];
    let d = [w[0] - cam.eye[0], w[1] - cam.eye[1], w[2] - cam.eye[2]];
    let dot = |a: V3, b: V3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let z = dot(d, f);
    let tan = 0.5 * h as f32 / cam.scale(h);
    let slack = r * (1.0 + tan * tan).sqrt();
    z + r > 0.01 && dot(d, right).abs() <= z * tan + slack && dot(d, up).abs() <= z * tan + slack
}
/// Merged branch levels (research step 2, instance merging before simplification): each source
/// prototype (a branch with its leaves and twigs) merged and simplified as one mesh; prints each
/// level's triangles, measured error and area growth.
#[test]
#[ignore = "reads plants outside the repository: CLADE_SOURCES"]
fn m2_merged_levels() {
    use helio_clade_build::levels::build_levels;
    use helio_clade_build::source::{plant, Shape};
    let list = std::env::var("CLADE_SOURCES").expect("CLADE_SOURCES");
    for item in list.split(';').filter(|s| !s.is_empty()) {
        let (name, path) = item.split_once('|').unwrap();
        let (src, mats, _) = load_source(Path::new(path));
        let clusters = plant(&src, Shape::Clusters, mats);
        for (i, p) in clusters.protos.iter().enumerate() {
            let started = std::time::Instant::now();
            let levels = build_levels(p);
            println!(
                "MERGED {name} proto {i} ({} tris): {} ({:.1} s)",
                p.tris.len(),
                levels
                    .iter()
                    .map(|l| format!("{}@{:.3}g{:.2}", l.tris.len(), l.error, l.grow))
                    .collect::<Vec<_>>()
                    .join(" "),
                started.elapsed().as_secs_f32()
            );
        }
    }
}
