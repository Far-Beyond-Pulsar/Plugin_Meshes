//! Voxel levels against triangle levels, on real cooked plants (`--ignored`: `CLADE_COOKED`).

mod plants;

use std::collections::BTreeMap;

use helio_clade_build::coarse::{prototype_levels, MergeOptions, MergedLevel};
use helio_clade_build::cook::{apply, choose, from_asset, largest_scale, roles, Cooked, Role, Thinning, DEFAULT_PIXEL_ERROR};
use helio_clade_build::fidelity::{compare, Camera, Image, Light, Material, Placement, Plant, Proto, Texture};
use helio_clade_build::voxel::draw::{Linear, Placed, Scene, View};
use helio_clade_build::voxel::hybrid::{Kind, Level, Parts};
use helio_clade_build::voxel::score::contrast;
use helio_clade_format::cooked::Clade;
use plants::{assemble, env, load, side_by_side, Assembled};
use rayon::prelude::*;

/// Cells against triangles: for each prototype and cell size, the smallest pixel the cells pass the
/// same floor at, how many there are, and the fewest triangles that pass at that pixel.
#[test]
#[ignore]
fn voxels_against_triangles() {
    use helio_clade_build::acceptance::{Acceptance, Coverage};
    use helio_clade_build::coarse::MAX_AREA_CHANGE;
    use helio_clade_build::picture::{from_size, Reference};
    use helio_clade_build::voxel::Voxels;
    let Some((name, plant)) = load() else { return };
    let (_, foliage, protos) = assemble(&plant);
    let materials = textured(&plant);
    let opts = MergeOptions::DEFAULT;
    let accepted = |c: &Coverage| c.accepted(&Acceptance::DEFAULT) && c.area_within(MAX_AREA_CHANGE);
    for (i, a) in protos.iter().enumerate().take(env("PROTOS", 3.0) as usize) {
        let Some(picture) = Reference::of(&a.full) else { continue };
        let (levels, _) = prototype_levels(&a.full, &|px| a.drawn(px), &foliage, &opts);
        println!("{name} prototype {i}: {} triangles, extent {:.2}", a.full.tris.len(), picture.extent());
        for l in &levels {
            println!("   triangles {:>7} pass from pixel {:.4}", l.proto.tris.len(), l.error / opts.acceptance.pixel_error);
        }
        // How close each form is at one pixel size: soft IoU, by how many pieces it draws.
        let curves: Vec<_> = levels.iter().map(|l| (l.proto.tris.len(), picture.curve(&l.proto))).collect();
        let mut rows: Vec<(usize, Vec<_>)> = Vec::new();
        let mut cell = 2.0 * picture.finest().unwrap();
        while cell < 0.25 * picture.extent() {
            let v = Voxels::seen(&a.full, &materials, &foliage, cell);
            let (scale, curve) = picture.curve_of_depths(|view, sample, w, h| v.depths(view, sample, w, h));
            rows.push((v.cells.len(), curve.clone()));
            match from_size(&curve, accepted) {
                Some(at) => {
                    let triangles = levels.iter().filter(|l| l.error / opts.acceptance.pixel_error <= at.pixel).map(|l| l.proto.tris.len() as f64).fold(a.drawn(1.0 / at.pixel), f64::min);
                    println!("   cell {cell:.4}: {:>7} cells pass from pixel {:.4} ({:.2} cells a pixel), depth x{scale:.2}, triangles there {triangles:.0}, cells/triangles {:.2}", v.cells.len(), at.pixel, at.pixel / cell, v.cells.len() as f64 / triangles);
                }
                None => println!("   cell {cell:.4}: {:>7} cells never pass, largest {:?}", v.cells.len(), curve.last().map(|c| c.coverage)),
            }
            cell *= 1.6;
        }
        for pixel in [0.006f32, 0.012, 0.02, 0.03, 0.05, 0.08] {
            let at = |c: &[helio_clade_build::picture::At]| c.iter().find(|a| a.pixel >= pixel).map(|a| a.coverage);
            let Some(floor) = curves.first().and_then(|c| at(&c.1)).map(|c| c.floor) else { continue };
            let list = |r: &[(usize, Vec<_>)]| r.iter().filter_map(|(n, c)| at(c).map(|c| format!("{n}:{:.3}", c.iou))).collect::<Vec<_>>().join(" ");
            println!("   pixel {pixel} ({:.0} m) floor {floor:.3}\n      triangles {}\n      cells     {}", pixel * 1247.0, list(&curves), list(&rows));
        }
    }
}

/// Every placed prototype's triangles, without holding them.
struct Whole<'a> {
    protos: &'a [Assembled],
    plant: &'a Clade,
}

impl helio_clade_build::picture::Triangles for Whole<'_> {
    fn each(&self, to: &mut dyn FnMut([[f32; 3]; 3])) {
        for p in &self.plant.placements {
            let (full, m) = (&self.protos[p.prototype as usize].full, &p.transform);
            for t in &full.tris {
                to(t.map(|i| {
                    let q = full.verts[i as usize].p;
                    std::array::from_fn(|k| m[k][0] * q[0] + m[k][1] * q[1] + m[k][2] * q[2] + m[k][3])
                }));
            }
        }
    }
}

/// One grid over the whole plant against the plant's own levels.
#[test]
#[ignore]
fn plant_voxels_against_proxies() {
    use helio_clade_build::acceptance::{directions, Acceptance, Coverage};
    use helio_clade_build::coarse::{proxy_levels, MAX_AREA_CHANGE};
    use helio_clade_build::picture::{from_size, Reference};
    use helio_clade_build::voxel::Voxels;
    let Some((name, plant)) = load() else { return };
    let (pieces, foliage, protos) = assemble(&plant);
    let whole = Whole { protos: &protos, plant: &plant };
    let accepted = |c: &Coverage| c.accepted(&Acceptance::DEFAULT) && c.area_within(MAX_AREA_CHANGE);
    let picture = Reference::new(&whole, &directions()).unwrap();
    let fulls: Vec<Proto> = protos.iter().map(|a| a.full.clone()).collect();
    let placed: Vec<_> = plant.placements.iter().map(|p| Placement { proto: p.prototype as _, m: p.transform }).collect();
    let proxies = proxy_levels(&fulls, &placed, &foliage, &pieces.materials, &MergeOptions::DEFAULT);
    println!("{name}: extent {:.1}, finest pixel {:.4}", picture.extent(), picture.finest().unwrap());
    let show = |what: &str, n: usize, curve: &[helio_clade_build::picture::At]| {
        let at: Vec<String> = [0.06f32, 0.1, 0.16, 0.25].iter().filter_map(|&p| curve.iter().find(|a| a.pixel >= p).map(|a| format!("{p}:{:.3}/{:.3}", a.coverage.iou, a.coverage.floor))).collect();
        println!("   {what} {n:>7} pass from {:?}, area {:.3}; {}", from_size(curve, accepted).map(|a| a.pixel), curve[0].coverage.area, at.join(" "));
    };
    for l in &proxies.levels {
        show("triangles", l.proto.tris.len(), &picture.curve(&l.proto));
    }
    let mut cell = env("CELL", 0.08);
    while cell < 0.7 {
        let v = Voxels::of(&whole, cell);
        let (_, curve) = picture.curve_of_depths(|view, sample, w, h| v.depths(view, sample, w, h));
        show(&format!("cell {cell:.3}"), v.cells.len(), &curve);
        cell *= 1.6;
    }
}

/// Pixels a unit covers at a distance of one: 1440 pixels over 60 degrees.
const PX: f32 = 1247.0;
/// The widest picture, in pixels: a larger form is seen through a window about its middle (moved by
/// `RIGHT` and `UP`, in the form's radii).
const WINDOW: f32 = 360.0;
/// Samples a side of a pixel in the averaged pictures.
const SAMPLES: u32 = 6;
/// Frames of one sample a pixel averaged in the third row.
const FRAMES: u32 = 8;
/// The background, 8-bit sRGB ([`side_by_side`]'s).
const SKY: f32 = 200.0;

/// The plant's materials, their textures from the folder beside the plant's, at most 512 pixels a
/// side: finer than a pixel is on a leaf at any distance measured.
fn textured(plant: &Clade) -> Vec<Material> {
    use helio_clade_build::fidelity::srgb_to_linear;
    let path = std::path::PathBuf::from(std::env::var_os("CLADE_COOKED").expect("CLADE_COOKED"));
    let folder = path.parent().and_then(|p| p.parent()).expect("a plant in a folder of its own").join("textures");
    let texture = |name: &str| {
        let path = folder.join(name);
        let full = image::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())).to_rgba8();
        let (w, h) = (full.width().min(512), full.height().min(512));
        let small = image::imageops::resize(&full, w, h, image::imageops::FilterType::Triangle);
        let texels = small.pixels().map(|p| p.0.map(|c| f32::from(c) / 255.0)).map(|[r, g, b, a]| [srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b), a]).collect();
        Texture { w, h, texels }
    };
    plant
        .materials
        .iter()
        .map(|m| {
            let name = m.albedo.rsplit('/').next().unwrap_or("");
            Material { albedo: (!name.is_empty()).then(|| texture(name)), tint: m.base_color, alpha_cutoff: m.alpha_cutoff, ..Material::default() }
        })
        .collect()
}

/// A plant, or one branch of it, with what draws it today.
struct Tree {
    clade: Clade,
    protos: Vec<Assembled>,
    foliage: Vec<bool>,
    chains: Vec<Vec<MergedLevel>>,
    pieces: Plant,
    cooked: Cooked,
    roles: Vec<Role>,
    /// Every piece at its finest level.
    truth: Plant,
}

/// What today's levels draw at one distance.
struct Today {
    plant: Plant,
    /// Triangles, by prototype, over all its placements.
    triangles: Vec<usize>,
    merged: usize,
}

impl Tree {
    fn of(clade: Clade) -> Self {
        let materials = textured(&clade);
        let (_, foliage, protos) = assemble(&clade);
        let (pieces, cooked) = from_asset(&clade, materials.clone());
        let placed = |p: usize| clade.placements.iter().any(|pl| pl.prototype as usize == p);
        let chains = protos
            .par_iter()
            .enumerate()
            .map(|(p, a)| if placed(p) { prototype_levels(&a.full, &|px| a.drawn(px), &foliage, &MergeOptions::DEFAULT).0 } else { Vec::new() })
            .collect();
        let truth = Plant {
            protos: protos.iter().map(|a| a.full.clone()).collect(),
            placements: clade.placements.iter().map(|pl| Placement { proto: pl.prototype, m: pl.transform }).collect(),
            materials,
        };
        Self { roles: roles(&pieces, &foliage), clade, protos, foliage, chains, pieces, cooked, truth }
    }

    /// Placements of a prototype, and their mean scale.
    fn placed(&self, p: usize) -> (usize, f32) {
        let scales: Vec<f32> = self.clade.placements.iter().filter(|pl| pl.prototype as usize == p).map(|pl| largest_scale(&pl.transform)).collect();
        (scales.len(), scales.iter().sum::<f32>() / scales.len().max(1) as f32)
    }

    /// Each placement's coarsest merged level that is fine enough where a unit covers `px` pixels,
    /// or else its pieces, each at its own level and thinned.
    fn today(&self, px: f32) -> Today {
        let mut out = Today { plant: Plant { materials: self.truth.materials.clone(), ..Plant::default() }, triangles: vec![0; self.protos.len()], merged: 0 };
        let mut index: BTreeMap<(usize, usize), u32> = BTreeMap::new();
        let (mut loose, mut first): (Vec<(usize, usize)>, usize) = (Vec::new(), 0);
        for pl in &self.clade.placements {
            let p = pl.prototype as usize;
            let pieces = self.clade.prototypes[p].pieces.len();
            let fine = |l: &MergedLevel| l.error * px * largest_scale(&pl.transform) <= DEFAULT_PIXEL_ERROR;
            if let Some(k) = self.chains[p].iter().rposition(fine) {
                let level = &self.chains[p][k].proto;
                let protos = &mut out.plant.protos;
                let proto = *index.entry((p, k)).or_insert_with(|| {
                    protos.push(level.clone());
                    protos.len() as u32 - 1
                });
                out.plant.placements.push(Placement { proto, m: pl.transform });
                out.triangles[p] += level.tris.len();
                out.merged += 1;
            } else {
                loose.extend((first..first + pieces).map(|i| (i, p)));
            }
            first += pieces;
        }
        // From so far that every piece is at one distance.
        let far = 1e4f32;
        let cam = Camera { eye: [0.0, 0.0, far], yaw: 0.0, pitch: 0.0, fov_y: 2.0 * (720.0 / (px * far)).atan() };
        let some = Plant { protos: self.pieces.protos.clone(), placements: loose.iter().map(|&(i, _)| self.pieces.placements[i]).collect(), materials: Vec::new() };
        let chosen = choose(&some, &self.cooked, &self.roles, &cam, 1440, DEFAULT_PIXEL_ERROR, &Thinning::DEFAULT, None);
        for ((&(_, p), pl), c) in loose.iter().zip(&some.placements).zip(&chosen).filter(|(_, c)| c.scale > 0.0) {
            out.triangles[p] += self.cooked.chains[pl.proto as usize][c.rep].proto.tris.len();
        }
        let drawn = apply(&some, &self.cooked, &chosen);
        let before = out.plant.protos.len() as u32;
        out.plant.protos.extend(drawn.protos);
        out.plant.placements.extend(drawn.placements.iter().map(|pl| Placement { proto: pl.proto + before, m: pl.m }));
        out
    }
}

/// A window on a form about `centre` in which a pixel is `pixel` units, from so far that the form is
/// seen almost straight on.
fn window(centre: [f32; 3], radius: f32, pixel: f32) -> View {
    let side = (2.1 * radius / pixel).ceil().clamp(32.0, WINDOW);
    let cam = Camera { eye: [0.0; 3], yaw: 0.6, pitch: -0.2, fov_y: 0.02 };
    let (f, distance) = (cam.forward(), side * pixel * 0.5 / (cam.fov_y * 0.5).tan());
    let (right, up) = (radius * env("RIGHT", 0.0), radius * env("UP", 0.0));
    let at = [centre[0] + right * cam.yaw.cos(), centre[1] + up, centre[2] + right * cam.yaw.sin()];
    View { cam: Camera { eye: std::array::from_fn(|k| at[k] - f[k] * distance), ..cam }, w: side as u32, h: side as u32, light: Light::default() }
}

/// The distances in `DISTANCES` (metres, commas between).
fn distances() -> Vec<f32> {
    std::env::var("DISTANCES").ok().map(|d| d.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_else(|| vec![10.0, 15.0, 25.0, 40.0, 60.0, 100.0])
}

/// How `rep` differs from the original's averaged picture.
fn scored(rep: &Image, truth: &Image) -> String {
    let (f, c) = (compare(rep, truth), contrast(rep, truth, SKY));
    format!(
        "cover {:.3} area {:.3} | colour {:>5.2} p99 {:>5.1} | contrast at 1,2,4,8 px {} | misplaced {}",
        f.iou,
        f.area_ratio,
        f.mean_abs,
        f.p99,
        c.map(|c| format!("{:.2}", c.ratio)).join(" "),
        c.map(|c| format!("{:.2}", c.off)).join(" ")
    )
}

/// The contact sheets of `tree` and their numbers, a sheet a distance.
///
/// Columns: the original, today's level, cells alone, cells with triangles. Rows: averaged, one
/// frame of one sample a pixel, [`FRAMES`] such frames averaged. Every branch is drawn as at the
/// sheet's distance.
///
/// Cost: a cell counts as one triangle (one lane of a raster group sets up either), and both cell
/// columns are given, for each prototype, the triangles today's level draws of it there. What each
/// then walks on screen is printed beside it, as a cell covers more pixels than a small triangle.
fn sheets(name: &str, tree: &Tree) {
    let started = std::time::Instant::now();
    let distances = distances();
    let today: Vec<Today> = distances.par_iter().map(|d| tree.today(PX / d)).collect();
    let used: Vec<usize> = (0..tree.protos.len()).filter(|&p| tree.placed(p).0 > 0).collect();
    let parts: Vec<Parts> = used.par_iter().map(|&p| Parts::of(&tree.protos[p].full, &tree.truth.materials, &tree.foliage)).collect();
    // Every level of cells: a distance, a kind, a prototype.
    let kinds = [Kind::Cells, Kind::Hybrid];
    let count = parts.len();
    let jobs: Vec<(usize, Kind, usize)> = (0..distances.len()).flat_map(|d| kinds.into_iter().flat_map(move |k| (0..count).map(move |p| (d, k, p)))).collect();
    let sized: Vec<(Kind, usize, f32)> = jobs
        .par_iter()
        .map(|&(d, kind, p)| {
            let (count, scale) = tree.placed(used[p]);
            // Cells finer than half a pixel would cost more and show nothing.
            // `CELL_PX` sets the cells' size in pixels; unset, cells are as many as today's triangles.
            let pixel = distances[d] / PX / scale;
            let cell = match env("CELL_PX", 0.0) {
                size if size > 0.0 => size * pixel,
                _ => parts[p].cell(kind, today[d].triangles[used[p]] / count, 0.5 * pixel),
            };
            (kind, p, cell)
        })
        .collect();
    let mut levels: Vec<Level> = Vec::new();
    // A few at a time: each is measured from every side, which takes memory.
    for some in sized.chunks(4) {
        levels.extend(some.par_iter().map(|&(kind, p, cell)| parts[p].level(kind, cell)).collect::<Vec<_>>());
    }
    println!("{name}: levels in {:.1} s", started.elapsed().as_secs_f32());
    let (centre, radius) = tree.truth.sphere();
    for (d, metres) in distances.iter().enumerate() {
        let view = window(centre, radius, metres / PX);
        let of = |kind: Kind| -> Vec<&Level> { jobs.iter().zip(&levels).filter(|(j, _)| j.0 == d && j.1 == kind).map(|(_, l)| l).collect() };
        let made = kinds.map(of);
        let solids: Vec<Plant> = made
            .iter()
            .map(|levels| {
                let mut protos = vec![Proto::default(); tree.protos.len()];
                used.iter().zip(levels).for_each(|(&p, l)| protos[p] = l.solid.clone());
                Plant { protos, ..tree.truth.clone() }
            })
            .collect();
        let mut scenes = vec![Scene { triangles: &tree.truth, cells: Vec::new() }, Scene { triangles: &today[d].plant, cells: Vec::new() }];
        let mut pieces = vec![tree.truth.triangles() as usize, today[d].triangles.iter().sum()];
        for (levels, triangles) in made.iter().zip(&solids) {
            let level = |p: u32| levels[used.iter().position(|&u| u == p as usize).unwrap()];
            pieces.push(tree.clade.placements.iter().map(|pl| level(pl.prototype).pieces()).sum());
            scenes.push(Scene { triangles, cells: tree.clade.placements.iter().map(|pl| Placed { cells: &level(pl.prototype).cells, m: pl.transform }).collect() });
        }
        let averaged: Vec<Image> = scenes.par_iter().map(|s| s.averaged(&view, SAMPLES, [0.0; 2]).image()).collect();
        let frames: Vec<Vec<Linear>> = scenes.par_iter().map(|s| (0..FRAMES).into_par_iter().map(|f| s.sampled(&view, f)).collect()).collect();
        let one: Vec<Image> = frames.iter().map(|f| f[0].image()).collect();
        let several: Vec<Image> = frames.iter().map(|f| Linear::mean(f).image()).collect();
        let walked: Vec<[u64; 2]> = scenes.par_iter().map(|s| s.walked(&view)).collect();
        let moved = scenes[0].averaged(&view, SAMPLES, [0.25; 2]).image();
        println!("{name} at {metres} m, {} pixels a side ({} of {} placements merged today)", view.w, today[d].merged, tree.clade.placements.len());
        for (kind, levels) in kinds.iter().zip(&made) {
            let of = used.iter().zip(levels).map(|(&p, l)| format!("{p}: {:.1} px, {}+{}", l.cells.cell * tree.placed(p).1 * PX / metres, l.cells.cells.len(), l.solid.tris.len()));
            println!("   {kind:?}, a prototype's cell, cells+triangles: {}", of.collect::<Vec<_>>().join("; "));
        }
        println!("   original moved 1/4 px: {}", scored(&moved, &averaged[0]));
        for (i, what) in ["original", "today", "cells", "hybrid"].into_iter().enumerate() {
            println!("   {what:<8} {:>9} pieces drawn, {:>9} pixels walked in the picture", pieces[i], walked[i][0] + walked[i][1]);
            for (row, picture) in [("averaged", &averaged[i]), ("one frame", &one[i]), ("frames averaged", &several[i])] {
                println!("      {row:<15} {}", scored(picture, &averaged[0]));
            }
        }
        if let Some(out) = std::env::var_os("CLADE_OUT").map(std::path::PathBuf::from) {
            let rows = [&averaged, &one, &several].map(|r| side_by_side(r, (WINDOW as u32 / view.w).max(1)));
            let mut sheet = image::RgbImage::new(rows[0].width(), rows.iter().map(|r| r.height()).sum());
            let mut top = 0;
            for r in &rows {
                image::imageops::replace(&mut sheet, r, 0, top);
                top += i64::from(r.height());
            }
            sheet.save(out.join(format!("{name}_{metres:.0}m.png"))).expect("saves the sheet");
        }
    }
    println!("{name}: {:.1} s", started.elapsed().as_secs_f32());
}

/// [`sheets`] of one branch (`PROTO`, else the first with leaves), as large as it is first placed.
#[test]
#[ignore]
fn branch_sheets() {
    let Some((name, plant)) = load() else { return };
    let (_, foliage, protos) = assemble(&plant);
    let leafy = |a: &Assembled| a.full.tri_material.iter().any(|&m| foliage[m as usize]);
    let wanted = env("PROTO", protos.iter().position(leafy).unwrap_or(0) as f32) as u32;
    let mut placement = *plant.placements.iter().find(|pl| pl.prototype == wanted).expect("a placed prototype");
    placement.transform.iter_mut().for_each(|row| row[3] = 0.0);
    sheets(&format!("{name}_branch{wanted}"), &Tree::of(Clade { placements: vec![placement], ..plant }));
}

/// [`sheets`] of the whole plant.
#[test]
#[ignore]
fn tree_sheets() {
    let Some((name, plant)) = load() else { return };
    sheets(&format!("{name}_tree"), &Tree::of(plant));
}
