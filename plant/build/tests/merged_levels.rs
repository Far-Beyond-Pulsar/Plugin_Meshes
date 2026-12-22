//! The hierarchy above the pieces, measured on real cooked plants (`--ignored`: it reads plants
//! outside the repository and writes nothing beside them).
//!
//! `CLADE_COOKED` names a `.clade`; `CLADE_OUT` a folder for pictures.

use helio_clade_build::cook::{components, drawn_positions, from_asset, largest_scale, principal_axis, thinnest};
use helio_clade_build::fidelity::{Material, Plant, Proto, Vertex};
use helio_clade_format::cooked::Clade;
use helio_clade_format::source::MaterialRole;
use helio_clade_format::thinning::{decide, density_for, PieceKind, PieceLevel, Tuning};

/// One prototype as the composed cook hands it to `prototype_levels`.
struct Assembled {
    full: Proto,
    base: Proto,
    base_error: f32,
    thin: f32,
    rules: Vec<(Vec<PieceLevel>, PieceKind, f32)>,
}

impl Assembled {
    /// Triangles the pieces draw where a unit covers `px` pixels, thinned as their rules thin them.
    fn drawn(&self, px: f32) -> f64 {
        self.rules.iter().map(|(levels, kind, scale)| drawn_by_piece(levels, kind, px * scale)).sum()
    }
}

/// The composed cook's rule (`clade_vg_cook::drawn_by_piece`).
fn drawn_by_piece(levels: &[PieceLevel], kind: &PieceKind, px: f32) -> f64 {
    let t = Tuning::DEFAULT;
    let Some(level) = levels.get(decide(levels, kind, px, 0, None, &t).level as usize) else { return 0.0 };
    let diameter_px = 2.0 * kind.radius * px;
    let mut density = 1.0f64;
    if t.min_part_px > 0.0 && kind.foliage {
        density *= f64::from(density_for(diameter_px, kind.plant.part_px(&t), t.max_boost));
    }
    if t.min_twig_px > 0.0 && kind.tube_radius > 0.0 && diameter_px <= t.max_twig_len_px {
        density *= f64::from((2.0 * kind.tube_radius * level.widen * px / t.min_twig_px).clamp(1.0 / kind.plant.twig_cap(&t).max(1.0), 1.0));
    }
    f64::from(level.triangles) * density
}

fn assemble(plant: &Clade) -> (Plant, Vec<bool>, Vec<Assembled>) {
    let materials: Vec<Material> = plant.materials.iter().map(|m| Material { tint: m.base_color, ..Material::default() }).collect();
    let foliage: Vec<bool> = plant.materials.iter().map(|m| m.role == MaterialRole::Foliage).collect();
    let (pieces, cooked) = from_asset(plant, materials);
    let mut out = Vec::new();
    for prototype in &plant.prototypes {
        let mut a = Assembled { full: Proto::default(), base: Proto::default(), base_error: 0.0, thin: f32::INFINITY, rules: Vec::new() };
        for piece in &prototype.pieces {
            let mesh = piece.mesh as usize;
            let (chain, shape, t) = (&cooked.chains[mesh], &cooked.shapes[mesh], &piece.transform);
            let scale = largest_scale(t);
            let leaf = |k: &u32| foliage[*k as usize];
            let mats = &plant.meshes[mesh].levels[0].triangle_material;
            let (leafy, all) = (mats.iter().any(leaf), mats.iter().all(leaf));
            a.thin = a.thin.min(thinnest(&chain[0].proto, shape.tube_radius) * scale);
            a.rules.push((
                chain.iter().map(|r| PieceLevel { error: r.error, triangles: r.proto.tris.len() as u32, widen: r.widen }).collect(),
                PieceKind { radius: shape.radius, tube_radius: shape.tube_radius, needle: shape.needle_axis.is_some(), solid: !leafy, foliage: all, plant: plant.tuning },
                scale,
            ));
            for (level, rep) in chain.iter().enumerate() {
                let last = level + 1 == chain.len();
                let drawn = drawn_positions(&rep.proto, shape, rep.grow, rep.widen);
                for (wanted, whole) in [(level == 0, &mut a.full), (last, &mut a.base)] {
                    if wanted {
                        let placed = Proto { verts: drawn.iter().zip(&rep.proto.verts).map(|(p, v)| Vertex { p: *p, ..*v }).collect(), tris: rep.proto.tris.clone(), tri_material: rep.proto.tri_material.clone() };
                        helio_clade_build::coarse::append_placed(whole, &placed, t);
                    }
                }
                if last {
                    a.base_error = a.base_error.max(rep.error * scale);
                }
            }
        }
        out.push(a);
    }
    (pieces, foliage, out)
}

fn load() -> Option<(String, Clade)> {
    let path = std::path::PathBuf::from(std::env::var_os("CLADE_COOKED")?);
    let name = path.file_stem()?.to_string_lossy().into_owned();
    Some((name, Clade::decode(&std::fs::read(&path).expect("reads the plant")).expect("decodes it")))
}

/// What a cooked plant is made of.
#[test]
#[ignore]
fn describe() {
    let Some((name, plant)) = load() else { return };
    let (pieces, foliage, protos) = assemble(&plant);
    println!("{name}: {} meshes, {} prototypes, {} placements, {} triangles, radius {:.2}, {:?}", plant.meshes.len(), protos.len(), plant.placements.len(), pieces.triangles(), pieces.sphere().1, plant.tuning);
    for (i, a) in protos.iter().enumerate() {
        let placed = plant.placements.iter().filter(|p| p.prototype as usize == i).count();
        let scales: Vec<f32> = plant.placements.iter().filter(|p| p.prototype as usize == i).map(|p| largest_scale(&p.transform)).collect();
        let share = |p: &Proto| p.tri_material.iter().filter(|&&m| foliage[m as usize]).count();
        let parts = &plant.prototypes[i].pieces;
        let tubes = a.rules.iter().filter(|r| r.1.tube_radius > 0.0).count();
        let solids = a.rules.iter().filter(|r| r.1.solid && r.1.tube_radius == 0.0).count();
        println!(
            "  {i}: x{placed} scale {:.2}..{:.2}, {} pieces ({tubes} tubes, {solids} solids), full {} ({} leaf), base {} ({} leaf) @{:.4}, thin {:.5}, length {:.2}",
            scales.iter().copied().fold(f32::MAX, f32::min),
            scales.iter().copied().fold(0.0, f32::max),
            parts.len(), a.full.tris.len(), share(&a.full), a.base.tris.len(), share(&a.base), a.base_error, a.thin, principal_axis(&a.full).1
        );
        let mut seen = std::collections::BTreeMap::new();
        for (r, pc) in a.rules.iter().zip(parts) {
            let e = seen.entry(pc.mesh).or_insert((0usize, r));
            e.0 += 1;
        }
        let mut rows: Vec<_> = seen.into_iter().collect();
        rows.sort_by_key(|(_, (_, r))| std::cmp::Reverse(r.0[0].triangles));
        for (mesh, (n, r)) in rows.iter().take(8) {
            let m = &plant.meshes[*mesh as usize];
            let p = Proto { verts: m.vertices.iter().map(|v| Vertex { p: v.position, n: v.normal, uv: v.uv }).collect(), tris: m.levels[0].triangles.clone(), tri_material: m.levels[0].triangle_material.clone() };
            println!("      mesh {mesh} x{n}: r {:.3} tube {:.4} solid {} needle {} comps {} levels {:?}", r.1.radius, r.1.tube_radius, r.1.solid, r.1.needle, components(&p).len(), r.0.iter().map(|l| (l.triangles, l.error, l.widen)).collect::<Vec<_>>());
        }
        for d in [15.0f32, 30.0, 60.0, 120.0, 250.0] {
            print!("   {d} m: {:.0}", a.drawn(1247.0 / d));
        }
        println!();
    }
}

fn role(p: &Proto, foliage: &[bool], want: bool) -> Proto {
    let mut out = Proto { verts: p.verts.clone(), ..Proto::default() };
    for (t, &m) in p.tris.iter().zip(&p.tri_material) {
        if foliage[m as usize] == want {
            out.tris.push(*t);
            out.tri_material.push(m);
        }
    }
    out
}

fn env(name: &str, default: f32) -> f32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// A form of a plant drawn so that a pixel is `pixel` of its units at its middle.
fn drawn(plant: &Plant, centre: [f32; 3], radius: f32, pixel: f32, yaw: f32) -> helio_clade_build::fidelity::Image {
    use helio_clade_build::fidelity::{render_resolved, Camera, Light};
    let side = ((2.1 * radius / pixel).ceil() as u32).clamp(8, 900);
    let fov = 0.05f32;
    let distance = side as f32 * pixel * 0.5 / (fov * 0.5).tan();
    let cam = Camera { eye: [0.0; 3], yaw, pitch: -0.2, fov_y: fov };
    let f = cam.forward();
    let cam = Camera { eye: std::array::from_fn(|k| centre[k] - f[k] * distance), ..cam };
    render_resolved(plant, &cam, side, side, 2, 16, &Light::default())
}

/// `full | level` over grey, each pixel `zoom` wide.
fn side_by_side(images: &[helio_clade_build::fidelity::Image], zoom: u32) -> image::RgbImage {
    let (w, h) = (images[0].w, images[0].h);
    image::RgbImage::from_fn(images.len() as u32 * w * zoom, h * zoom, |x, y| {
        let img = &images[(x / zoom / w) as usize];
        let i = (y / zoom * w + (x / zoom) % w) as usize;
        let sky = (1.0 - img.coverage[i]) * 200.0;
        image::Rgb(std::array::from_fn(|k| (img.rgb[i][k] + sky).min(255.0) as u8))
    })
}

fn picture(name: &str, full: &Proto, level: &Proto, materials: &[Material], pixel: f32) {
    let Some(out) = std::env::var_os("CLADE_OUT").map(std::path::PathBuf::from) else { return };
    std::fs::create_dir_all(&out).unwrap();
    let plants = [full, level].map(|p| Plant::single(p.clone(), materials.to_vec()));
    let (c, r) = plants[0].sphere();
    let images: Vec<_> = plants.iter().map(|p| drawn(p, c, r, pixel, 0.6)).collect();
    let zoom = (600 / images[0].w).max(1);
    side_by_side(&images, zoom).save(out.join(format!("{name}.png"))).unwrap();
}

/// Recipes compared: the whole plant's triangles where a pixel is so many units, each placement at
/// its cheapest level that is the same picture there. `RECIPES`: `bend,leaf,group,twig;...`.
#[test]
#[ignore]
fn compare_recipes() {
    use helio_clade_build::acceptance::Acceptance;
    use helio_clade_build::anatomy::{joined, Anatomy, Balance, Recipe};
    use helio_clade_build::picture::{from_size, Reference};
    let Some((name, plant)) = load() else { return };
    let (_, foliage, protos) = assemble(&plant);
    let recipes: Vec<Recipe> = std::env::var("RECIPES").unwrap_or_default().split(';').filter(|s| !s.is_empty()).map(|s| {
        let v: Vec<f32> = s.split(',').map(|x| x.parse().unwrap()).collect();
        Recipe { bend: v[0], leaf: v[1], group: v[2], twig: v[3] }
    }).collect();
    const PIXELS: [f32; 9] = [0.006, 0.01, 0.016, 0.025, 0.04, 0.065, 0.1, 0.16, 0.25];
    let mut sums = vec![[[0.0f64; 9]; 3]; recipes.len()];
    let big = protos.len() - 1;
    for (i, a) in protos.iter().enumerate() {
        let placed: Vec<f32> = plant.placements.iter().filter(|p| p.prototype as usize == i).map(|p| largest_scale(&p.transform)).collect();
        let scale = placed.iter().sum::<f32>() / placed.len().max(1) as f32;
        let anatomy = Anatomy::of(&a.full, &foliage);
        let whole = Reference::of(&a.full).unwrap();
        let roles = [false, true].map(|w| Reference::of(&role(&a.full, &foliage, w)));
        for (ri, recipe) in recipes.iter().enumerate() {
            let mut found = Vec::new();
            let mut cell = 0.012f32 / scale;
            while cell < 2.0 {
                let mut b = Balance::NONE;
                let mut parts = anatomy.level(cell, recipe, &b);
                for _ in 0..3 {
                    let r = |k: usize| roles[k].as_ref().map_or(1.0, |r| r.areas(&parts[k]).0.max(0.05)) as f32;
                    b = Balance { bark: b.bark / r(0), foliage: b.foliage / r(1).sqrt(), ..b };
                    parts = anatomy.level(cell, recipe, &b);
                }
                let level = joined(&parts);
                if let Some(at) = from_size(&whole.curve(&level), |c| c.accepted(&Acceptance::DEFAULT) && c.area_within(0.03)) {
                    found.push((level.tris.len(), at.pixel * scale));
                }
                cell *= 1.3;
            }
            for (k, px) in PIXELS.iter().enumerate() {
                let pieces = a.drawn(scale / px);
                let best = found.iter().filter(|f| f.1 <= *px).map(|f| f.0 as f64).fold(pieces, f64::min);
                let group = usize::from(i == big);
                sums[ri][group][k] += best * placed.len() as f64;
                if ri == 0 {
                    sums[ri][2][k] += pieces * placed.len() as f64;
                }
            }
        }
    }
    println!("{name}: triangles at pixels of {PIXELS:?} m ({:?} m away)", PIXELS.map(|p| (p * 1247.0) as u32));
    println!("  pieces: {:?}", sums[0][2].map(|x| x as u64));
    for (r, s) in recipes.iter().zip(&sums) {
        println!("  {:.2},{:.2},{:.2},{:.2}: branches {:?} trunk {:?}", r.bend, r.leaf, r.group, r.twig, s[0].map(|x| x as u64), s[1].map(|x| x as u64));
    }
}

const DISTANCES: [f32; 8] = [10.0, 15.0, 25.0, 30.0, 60.0, 120.0, 150.0, 250.0];

/// Triangles of the mesh the plant was composed from (its `.gltf` beside the `.clade`: a triangle
/// per three indices), or `ORIGINAL`; 0 when there is neither.
fn original_triangles() -> u64 {
    if let Some(n) = std::env::var("ORIGINAL").ok().and_then(|n| n.parse().ok()) {
        return n;
    }
    let Some(path) = std::env::var_os("CLADE_COOKED").map(|p| std::path::PathBuf::from(p).with_extension("gltf")) else { return 0 };
    let Ok(text) = std::fs::read_to_string(path) else { return 0 };
    text.split("\"componentType\":5125,\"count\":").skip(1).filter_map(|s| s.split(|c: char| !c.is_ascii_digit()).next()?.parse::<u64>().ok()).sum::<u64>() / 3
}

/// The cook's chains for a plant, the triangles of the whole plant at the distances (1440 pixels
/// high, 60 degrees, half a pixel of error) before and with them, and pictures of every level at
/// the size it takes over (`CLADE_OUT`).
#[test]
#[ignore]
fn chains() {
    use helio_clade_build::coarse::{prototype_levels, MergeOptions, MergedLevel};
    let Some((name, plant)) = load() else { return };
    let (pieces, _, protos) = assemble(&plant);
    let foliage: Vec<bool> = plant.materials.iter().map(|m| m.role == MaterialRole::Foliage).collect();
    let colours: Vec<Material> = foliage.iter().map(|&f| Material { tint: if f { [0.16, 0.34, 0.07] } else { [0.24, 0.17, 0.12] }, ..Material::default() }).collect();
    let started = std::time::Instant::now();
    let mut chains: Vec<Vec<MergedLevel>> = Vec::new();
    for (i, a) in protos.iter().enumerate() {
        let t = std::time::Instant::now();
        let (levels, report) = prototype_levels(&a.full, &|px| a.drawn(px), &foliage, &MergeOptions::DEFAULT);
        let placed = plant.placements.iter().filter(|p| p.prototype as usize == i).count();
        println!("{name} {i} (x{placed}, {:.1} s): full {}, pieces' coarsest {} @{:.4}; levels {}", t.elapsed().as_secs_f32(), a.full.tris.len(), a.base.tris.len(), a.base_error, levels.iter().map(|l| format!("{}({}b)@{:.4}", l.proto.tris.len(), l.proto.tri_material.iter().filter(|&&m| !foliage[m as usize]).count(), l.error)).collect::<Vec<_>>().join(" "));
        if std::env::var_os("TRIED").is_some() {
            for r in &report {
                println!("     cell {:.4}: {}@{:.4} {}", r.cell, r.triangles, r.error, r.verdict.describe());
            }
        }
        for (k, l) in levels.iter().enumerate() {
            picture(&format!("{name}_p{i}_l{k}_{}tris", l.proto.tris.len()), &a.full, &l.proto, &colours, l.error / 0.5);
        }
        chains.push(levels);
    }
    println!("{name}: chains in {:.1} s", started.elapsed().as_secs_f32());
    let (centre, _) = pieces.sphere();
    let bounds: Vec<_> = protos.iter().map(|a| Plant::single(a.full.clone(), Vec::new()).sphere()).collect();
    let original = original_triangles();
    let truth = Plant { materials: colours.clone(), ..pieces.clone() };
    let radius = truth.sphere().1;
    for d in DISTANCES {
        let (mut whole, mut thinned, mut now, mut merged) = (0.0, 0.0, 0.0, 0usize);
        // What is drawn there: a prototype per level used, the full one where no level is.
        let mut composed = Plant { protos: protos.iter().map(|a| a.full.clone()).collect(), placements: Vec::new(), materials: colours.clone() };
        let mut index = std::collections::BTreeMap::new();
        for pl in &plant.placements {
            let (a, (c, r)) = (&protos[pl.prototype as usize], bounds[pl.prototype as usize]);
            let s = largest_scale(&pl.transform);
            let at: [f32; 3] = std::array::from_fn(|k| (0..3).map(|j| pl.transform[k][j] * c[j]).sum::<f32>() + pl.transform[k][3]);
            let eye = [centre[0] + d, centre[1], centre[2]];
            let near = ((0..3).map(|k| (at[k] - eye[k]).powi(2)).sum::<f32>().sqrt() - r * s).max(0.1);
            let px = 1440.0 / (2.0 * 30f32.to_radians().tan()) / near * s;
            let t = Tuning::DEFAULT;
            whole += a.rules.iter().map(|(l, k, scale)| f64::from(l[decide(l, k, px * scale, 0, None, &t).level as usize].triangles)).sum::<f64>();
            thinned += a.drawn(px);
            let chosen = chains[pl.prototype as usize].iter().rposition(|l| l.error * px <= 0.5);
            let proto = match chosen {
                Some(k) => *index.entry((pl.prototype, k)).or_insert_with(|| {
                    composed.protos.push(chains[pl.prototype as usize][k].proto.clone());
                    composed.protos.len() as u32 - 1
                }),
                None => pl.prototype,
            };
            composed.placements.push(helio_clade_build::fidelity::Placement { proto, m: pl.transform });
            now += match chosen.map(|k| &chains[pl.prototype as usize][k]) {
                Some(l) => {
                    merged += 1;
                    l.proto.tris.len() as f64
                }
                None => a.drawn(px),
            };
        }
        let pixels = 2.0 * radius * 1440.0 / (2.0 * 30f32.to_radians().tan()) / d;
        println!("  {d:>4} m: pieces {whole:>9.0}, thinned {thinned:>9.0} -> {now:>8.0} ({merged}/{} placements merged), {:.3} of the original's {original}", plant.placements.len(), now / original as f64);
        if pixels <= 512.0 && std::env::var_os("GATE").is_some() {
            println!("         gate {}", helio_clade_build::coarse::gate(&truth, &composed, pixels).describe());
        }
        if let Some(out) = std::env::var_os("CLADE_OUT").map(std::path::PathBuf::from) {
            let (c, r) = truth.sphere();
            let images = [&truth, &composed].map(|p| drawn(p, c, r, 2.0 * r / pixels, 0.6));
            let zoom = (600 / images[0].w).max(1);
            side_by_side(&images, zoom).save(out.join(format!("{name}_whole_{d:.0}m_{now:.0}tris.png"))).unwrap();
        }
    }
}

/// The levels of a prototype's leaves (`ONLY`, else the first with foliage): triangles and how far
/// each outline is off, as a share of the leaf's length.
#[test]
#[ignore]
fn leaves() {
    let Some((name, plant)) = load() else { return };
    let (_, foliage, protos) = assemble(&plant);
    let only = env("ONLY", -1.0) as i32;
    let Some((i, a)) = protos.iter().enumerate().find(|(i, a)| if only >= 0 { *i as i32 == only } else { a.full.tri_material.iter().any(|&m| foliage[m as usize]) }) else { return };
    let leafy = role(&a.full, &foliage, true);
    for c in components(&leafy).iter().step_by(17).take(10) {
        let piece = Proto { verts: leafy.verts.clone(), tris: c.iter().map(|&t| leafy.tris[t]).collect(), tri_material: vec![leafy.tri_material[c[0]]; c.len()] };
        let used: Vec<Vertex> = piece.tris.iter().flatten().map(|&v| leafy.verts[v as usize]).collect();
        let piece = Proto { tris: (0..used.len() as u32 / 3).map(|t| [3 * t, 3 * t + 1, 3 * t + 2]).collect(), verts: used, tri_material: piece.tri_material };
        let l = principal_axis(&piece).1;
        println!("{name} {i}: length {l:.4}: {}", helio_clade_build::leaf::levels(&piece, true).iter().map(|v| format!("{}:{:.3}", v.proto.tris.len(), v.error / l)).collect::<Vec<_>>().join(" "));
    }
}

/// The plant's proxy chain: each level's triangles, error and the width it takes over at, and the
/// gate's verdict on it there; pictures of each (`CLADE_OUT`).
#[test]
#[ignore]
fn proxies() {
    use helio_clade_build::coarse::{proxy_levels, MergeOptions};
    use helio_clade_build::fidelity::Placement;
    let Some((name, plant)) = load() else { return };
    let (pieces, foliage, protos) = assemble(&plant);
    let colours: Vec<Material> = foliage.iter().map(|&f| Material { tint: if f { [0.16, 0.34, 0.07] } else { [0.24, 0.17, 0.12] }, ..Material::default() }).collect();
    let full: Vec<Proto> = protos.into_iter().map(|a| a.full).collect();
    let placed: Vec<Placement> = plant.placements.iter().map(|p| Placement { proto: p.prototype, m: p.transform }).collect();
    let started = std::time::Instant::now();
    let made = proxy_levels(&full, &placed, &foliage, &colours, &MergeOptions::DEFAULT);
    let (levels, report) = (&made.levels, &made.tried);
    println!("{name}: {} proxy levels in {:.1} s", levels.len(), started.elapsed().as_secs_f32());
    for r in report {
        println!("   cell {:.4}: {}@{:.4} {}", r.cell, r.triangles, r.error, r.verdict.describe());
    }
    for g in &made.gates {
        println!("   gate {}", g.describe());
    }
    let whole = Plant { materials: colours.clone(), ..pieces };
    let out = std::env::var_os("CLADE_OUT").map(std::path::PathBuf::from);
    for (k, l) in levels.iter().enumerate() {
        let level = Plant::single(l.proto.clone(), colours.clone());
        println!("  {} triangles @{:.3}, from {:.0} m", l.proto.tris.len(), l.error, l.error / 0.5 * 1247.0);
        if let Some(out) = &out {
            std::fs::create_dir_all(out).unwrap();
            let (c, r) = whole.sphere();
            let images = [&whole, &level].map(|p| drawn(p, c, r, l.error / 0.5, 0.6));
            let zoom = (600 / images[0].w).max(1);
            side_by_side(&images, zoom).save(out.join(format!("{name}_proxy{k}_{}tris.png", l.proto.tris.len()))).unwrap();
        }
    }
}

/// The pieces' own chains, cooked now from the plant's source (`.plantsrc` beside the `.clade`),
/// against the ones in the `.clade`: triangles of the whole plant from its pieces alone, unthinned.
/// `CLADE_SAVE` names a file for the new plant (never the one read).
#[test]
#[ignore]
fn piece_chains() {
    use helio_clade_format::source::PlantSource;
    let Some((name, old)) = load() else { return };
    let path = std::path::PathBuf::from(std::env::var_os("CLADE_COOKED").unwrap()).with_extension("plantsrc");
    let source = PlantSource::decode(&std::fs::read(path).expect("reads the source")).expect("decodes it");
    let started = std::time::Instant::now();
    let new = helio_clade_build::cook::cook_asset(&source, old.source_hash);
    println!("{name}: {} meshes cooked in {:.1} s", new.meshes.len(), started.elapsed().as_secs_f32());
    if let Some(to) = std::env::var_os("CLADE_SAVE") {
        std::fs::write(to, new.encode().unwrap()).unwrap();
    }
    let line = |plant: &Clade, m: usize| plant.meshes[m].levels.iter().map(|l| format!("{}@{:.4}", l.triangles.len(), l.error)).collect::<Vec<_>>().join(" ");
    let mut uses = vec![0usize; new.meshes.len()];
    for p in &new.placements {
        for piece in &new.prototypes[p.prototype as usize].pieces {
            uses[piece.mesh as usize] += 1;
        }
    }
    let mut order: Vec<usize> = (0..new.meshes.len()).collect();
    order.sort_by_key(|&m| std::cmp::Reverse(uses[m] * new.meshes[m].levels[0].triangles.len()));
    for &m in order.iter().take(8) {
        println!("  mesh {m} x{} (r {:.4}, tube {:.4})\n     was {}\n     now {}", uses[m], new.meshes[m].radius, new.meshes[m].tube_radius, if m < old.meshes.len() { line(&old, m) } else { String::new() }, line(&new, m));
    }
    let original = original_triangles();
    let both = [assemble(&old), assemble(&new)];
    let (centre, _) = both[0].0.sphere();
    let bounds: Vec<_> = both[0].2.iter().map(|a| Plant::single(a.full.clone(), Vec::new()).sphere()).collect();
    for d in DISTANCES {
        let sums: Vec<(f64, f64)> = both
            .iter()
            .map(|(_, _, protos)| {
                let (mut whole, mut thinned) = (0.0, 0.0);
                for pl in &old.placements {
                    let (a, (c, r)) = (&protos[pl.prototype as usize], bounds[pl.prototype as usize]);
                    let s = largest_scale(&pl.transform);
                    let at: [f32; 3] = std::array::from_fn(|k| (0..3).map(|j| pl.transform[k][j] * c[j]).sum::<f32>() + pl.transform[k][3]);
                    let near = ((at[0] - centre[0] - d).powi(2) + (at[1] - centre[1]).powi(2) + (at[2] - centre[2]).powi(2)).sqrt() - r * s;
                    let px = 1440.0 / (2.0 * 30f32.to_radians().tan()) / near.max(0.1) * s;
                    whole += a.rules.iter().map(|(l, k, scale)| f64::from(l[decide(l, k, px * scale, 0, None, &Tuning::DEFAULT).level as usize].triangles)).sum::<f64>();
                    thinned += a.drawn(px);
                }
                (whole, thinned)
            })
            .collect();
        println!("  {d:>4} m: pieces {:>9.0} -> {:>9.0} ({:.3} of the original), thinned {:>9.0} -> {:>9.0}", sums[0].0, sums[1].0, sums[1].0 / original as f64, sums[0].1, sums[1].1);
    }
}

/// The plant drawn from its pieces alone, against the full plant: `CLADE_COOKED` as it is and, if
/// `CLADE_SAVE` names one ([`piece_chains`] wrote it), the newly cooked one.
#[test]
#[ignore]
fn gate_of_pieces() {
    use helio_clade_build::cook::{apply, choose, roles, Thinning, DEFAULT_PIXEL_ERROR};
    use helio_clade_build::fidelity::Camera;
    let Some((name, old)) = load() else { return };
    let new = std::env::var_os("CLADE_SAVE").map(|p| Clade::decode(&std::fs::read(p).unwrap()).unwrap());
    let foliage: Vec<bool> = old.materials.iter().map(|m| m.role == MaterialRole::Foliage).collect();
    let colours: Vec<Material> = foliage.iter().map(|&f| Material { tint: if f { [0.16, 0.34, 0.07] } else { [0.24, 0.17, 0.12] }, ..Material::default() }).collect();
    for (label, clade) in [("was", Some(&old)), ("now", new.as_ref())] {
        let Some(clade) = clade else { continue };
        let (plant, cooked) = from_asset(clade, colours.clone());
        let roles = roles(&plant, &foliage);
        let (centre, radius) = plant.sphere();
        for d in [30.0f32, 60.0, 120.0] {
            let cam = Camera { eye: [centre[0] + d, centre[1], centre[2]], yaw: 0.0, pitch: 0.0, fov_y: 60f32.to_radians() };
            for (thin, thinning) in [("unthinned", Thinning::OFF), ("thinned", Thinning::DEFAULT)] {
                let drawn = apply(&plant, &cooked, &choose(&plant, &cooked, &roles, &cam, 1440, DEFAULT_PIXEL_ERROR, &thinning, None));
                let pixels = 2.0 * radius * 1440.0 / (2.0 * 30f32.to_radians().tan()) / d;
                println!("{name} {label} {d} m {thin}: {} triangles, gate {}", drawn.triangles(), helio_clade_build::coarse::gate(&plant, &drawn, pixels).describe());
            }
        }
    }
}
