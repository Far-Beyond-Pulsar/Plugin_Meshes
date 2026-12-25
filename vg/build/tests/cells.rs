//! Coarse levels of loose leaves as volume cells: when they are taken, and what they keep.
mod common;

use common::*;
use helio_vg_build::*;
use helio_vg_format::{cell_cover, GpuCluster, ATTR_STRIDE};

fn cook(mesh: &TestMesh) -> Vec<u8> {
    build_vgeo(&mesh.input(), &BuildOptions::default()).unwrap()
}

/// A cut as triangles, and as cells: place, size, share covered.
type Seen = (Vec<[[f32; 3]; 3]>, Vec<([f32; 3], f32, f32)>);

/// The clusters whose error is within `error` while that of what replaces them is not.
fn cut(r: &VgeoReader, error: f32) -> (Seen, usize) {
    let (mut seen, mut drawn): (Seen, usize) = Default::default();
    for page in 0..r.header.asset.page_count {
        let page = r.page(page).unwrap();
        for (i, c) in page.clusters().unwrap().iter().enumerate() {
            if !(c.self_error <= error && error < c.parent_error) {
                continue;
            }
            let d = page.decode_cluster(i as u32).unwrap();
            drawn += d.tris.len();
            if c.flags & GpuCluster::FLAG_CELLS == 0 {
                seen.0
                    .extend(d.tris.iter().map(|t| t.map(|v| d.positions[v as usize])));
                continue;
            }
            for t in &d.tris {
                assert!(t[0] == t[1] && t[1] == t[2], "a cell is one vertex");
                let record = &d.attributes[t[0] as usize * ATTR_STRIDE as usize..];
                seen.1.push((
                    d.positions[t[0] as usize],
                    c.cell_size(),
                    cell_cover(record),
                ));
            }
        }
    }
    (seen, drawn)
}

/// Whatever error is allowed, the crown hides as much of what is behind it as its leaves do, with
/// never more triangles as it grows, and in cells from some error on. Cells twice as large are a
/// quarter as many on a surface and an eighth in a filled volume; a crown is between the two.
#[test]
fn a_crown_of_cells_hides_what_its_leaves_do() {
    let mesh = crown(40_000, 0.02);
    let bytes = cook(&mesh);
    let r = VgeoReader::parse(&bytes).unwrap();
    let ((leaves, none), all) = cut(&r, 0.0);
    assert!(none.is_empty() && all == mesh.tri_count());
    let original = hidden(&leaves, &[]);
    let mut last = (all, false);
    for error in [0.0125f32, 0.025, 0.05, 0.1, 0.2] {
        let ((triangles, cells), drawn) = cut(&r, error);
        let share = hidden(&triangles, &cells) / original;
        println!(
            "error {error}: {drawn} drawn, {} of them cells, hides {share:.3} of what the leaves do",
            cells.len()
        );
        assert!((share - 1.0).abs() < 0.1, "at {error} it hides {share}");
        assert!(drawn <= last.0, "at {error} it draws more");
        let in_cells = drawn == cells.len();
        if last.1 {
            assert!(in_cells, "at {error} it is triangles again");
            let fewer = last.0 as f32 / drawn as f32;
            assert!(
                (4.0..8.0).contains(&fewer),
                "at {error} {fewer} times fewer"
            );
        }
        last = (drawn, in_cells);
    }
    assert!(last.1, "the coarsest cut is not cells");
}

/// A level of cells never goes back to triangles, each level's are larger, and an error is never
/// less than that of the clusters below it.
#[test]
fn levels_of_cells_only_grow() {
    let dag = build_dag(&crown(40_000, 0.02).input()).unwrap();
    let mut levels: Vec<Option<f32>> = Vec::new();
    for c in &dag.clusters {
        let level = c.level as usize;
        levels.resize(levels.len().max(level + 1), None);
        if let Some(cells) = c.cells {
            assert!(!c.leaf && cells.size > 0.0);
            assert!(c.tris.iter().all(|t| t[0] == t[1] && t[1] == t[2]));
            assert!(levels[level].is_none_or(|size| size == cells.size));
            levels[level] = Some(cells.size);
        }
        assert!(c.parent_error > c.self_error || c.parent_error.is_infinite());
    }
    let first = levels.iter().position(Option::is_some).expect("cells");
    assert!(first > 0 && levels.len() - first >= 3, "{levels:?}");
    for pair in levels[first..].windows(2) {
        assert!(
            pair[1].expect("cells again") > pair[0].unwrap(),
            "{levels:?}"
        );
    }
    for c in dag.clusters.iter().filter(|c| c.level as usize >= first) {
        assert!(c.cells.is_some());
    }
}

/// Each original leaf's material keeps its share of the cells: a cell is of one material.
#[test]
fn cells_keep_their_material() {
    let mesh = crown(40_000, 0.02);
    let dag = build_dag(&mesh.input()).unwrap();
    let top = dag.clusters.iter().map(|c| c.level).max().unwrap();
    for level in 1..=top {
        let of = |mat: u32| -> usize {
            dag.clusters
                .iter()
                .filter(|c| c.level == level && c.cells.is_some() && c.mat == mat)
                .map(|c| c.tris.len())
                .sum()
        };
        let cells = [of(0), of(1)];
        assert_eq!(cells[0] == 0, cells[1] == 0, "level {level}: {cells:?}");
    }
}

/// Connected surfaces are never drawn as cells, and neither is anything whose attributes the
/// builder cannot read. The same mesh cooks to the same bytes.
#[test]
fn only_loose_leaves_become_cells() {
    let mut plain = crown(20_000, 0.02);
    plain.attributes = vec![0; plain.positions.len() * 12];
    plain.stride = 12;
    for mesh in [torus(96, 48), icosphere(5), plain] {
        let dag = build_dag(&mesh.input()).unwrap();
        assert!(dag.clusters.iter().all(|c| c.cells.is_none()));
    }
    let mesh = crown(20_000, 0.02);
    assert!(cook(&mesh) == cook(&mesh), "two cooks differ");
}
