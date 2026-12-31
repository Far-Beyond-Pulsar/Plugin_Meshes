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

/// A trunk is not a cloud of dots: what stands for it is triangles as long as a cell is less than
/// half as wide as the trunk is, so that at least one of the cubes across it is full. A tree far
/// enough to be a few cells is only cells all the same.
#[test]
fn a_trunk_wider_than_a_cell_stays_triangles() {
    const RADIUS: f32 = 0.1;
    const AROUND: u32 = 24;
    const TRUNK: u32 = 2;
    let mut tree = crown(40_000, 0.02);
    let first = tree.positions.len() as u32;
    let rings = 121;
    for ring in 0..rings {
        let y = -3.0 * ring as f32 / (rings - 1) as f32;
        for k in 0..AROUND {
            let (sin, cos) = (std::f32::consts::TAU * k as f32 / AROUND as f32).sin_cos();
            tree.positions.push([RADIUS * cos, y, RADIUS * sin]);
            tree.attributes.extend(
                helio_vg_format::VertexAttr {
                    normal: [cos, 0.0, sin],
                    tangent: [0.0, 1.0, 0.0],
                    bitangent_sign: 1.0,
                    uv0: [k as f32 / AROUND as f32, y],
                    uv1: [0.0; 2],
                    color: helio_vg_format::VertexAttr::WHITE,
                    facet: 0,
                }
                .encode(),
            );
        }
    }
    for ring in 0..rings - 1 {
        for k in 0..AROUND {
            let [a, b] = [k, (k + 1) % AROUND].map(|k| first + ring * AROUND + k);
            let [c, d] = [a, b].map(|v| v + AROUND);
            tree.indices.extend([a, b, c, b, d, c]);
            tree.mats.extend([TRUNK; 2]);
        }
    }
    let dag = build_dag(&tree.input()).unwrap();
    let mut finest = f32::INFINITY;
    for c in &dag.clusters {
        if let Some(cells) = c.cells {
            finest = finest.min(cells.size);
            assert!(
                cells.size >= RADIUS || c.mat != TRUNK,
                "cells {} large stand for a trunk {} wide",
                cells.size,
                2.0 * RADIUS
            );
        }
    }
    assert!(finest < RADIUS, "no cells are that small: {finest}");
    let roots = dag.clusters.iter().filter(|c| c.parent_error.is_infinite());
    for c in roots {
        assert!(c.cells.is_some(), "a root of {} triangles", c.tris.len());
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

/// Leaves farther apart than the first limit reaches get simpler all the same, without cells too
/// (their attributes cannot be read here): not only the few groups that get through at once.
#[test]
fn scattered_leaves_get_simpler() {
    let mut mesh = crown(40_000, 0.02);
    mesh.attributes = vec![0; mesh.positions.len() * 12];
    mesh.stride = 12;
    let bytes = cook(&mesh);
    let r = VgeoReader::parse(&bytes).unwrap();
    // Five leaves across. An error twice as large halves the triangles, or it is not worth its level.
    let mut last = mesh.tri_count();
    for error in [0.1f32, 0.2, 0.4] {
        let (_, drawn) = cut(&r, error);
        println!("error {error}: {drawn} drawn");
        assert!(drawn * 2 <= last, "at {error}: {drawn} after {last}");
        last = drawn;
    }
}
