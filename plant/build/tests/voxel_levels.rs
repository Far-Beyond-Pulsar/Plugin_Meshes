//! Voxel levels against triangle levels, on real cooked plants (`--ignored`: `CLADE_COOKED`).

mod plants;

use helio_clade_build::fidelity::Proto;
use helio_clade_format::cooked::Clade;
use plants::{assemble, env, load, Assembled};

/// Cells against triangles: for each prototype and cell size, the smallest pixel the cells pass the
/// same floor at, how many there are, and the fewest triangles that pass at that pixel.
#[test]
#[ignore]
fn voxels_against_triangles() {
    use helio_clade_build::acceptance::{Acceptance, Coverage};
    use helio_clade_build::coarse::{prototype_levels, MergeOptions, MAX_AREA_CHANGE};
    use helio_clade_build::picture::{from_size, Reference};
    use helio_clade_build::voxel::Voxels;
    let Some((name, plant)) = load() else { return };
    let (_, foliage, protos) = assemble(&plant);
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
            let v = Voxels::of(&a.full, cell);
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
    use helio_clade_build::coarse::{proxy_levels, MergeOptions, MAX_AREA_CHANGE};
    use helio_clade_build::picture::{from_size, Reference};
    use helio_clade_build::voxel::Voxels;
    let Some((name, plant)) = load() else { return };
    let (pieces, foliage, protos) = assemble(&plant);
    let whole = Whole { protos: &protos, plant: &plant };
    let accepted = |c: &Coverage| c.accepted(&Acceptance::DEFAULT) && c.area_within(MAX_AREA_CHANGE);
    let picture = Reference::new(&whole, &directions()).unwrap();
    let fulls: Vec<Proto> = protos.iter().map(|a| a.full.clone()).collect();
    let placed: Vec<_> = plant.placements.iter().map(|p| helio_clade_build::fidelity::Placement { proto: p.prototype as _, m: p.transform }).collect();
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
