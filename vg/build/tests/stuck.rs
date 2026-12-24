//! Meshes whose full-detail seams or outline would keep too many root pages:
//! a surface of thousands of uv charts (a photo scan) and long outlines without
//! an inner vertex (fern fronds). The build frees those and reaches a small root.

mod common;
use common::*;
use helio_vg_build::*;
use helio_vg_format::{attr_record, ATTR_STRIDE};
use std::collections::{BTreeMap, HashMap};

fn snorm(n: [f32; 3]) -> u32 {
    let c = |x: f32| u32::from((x * 127.0).round() as i8 as u8);
    c(n[0]) | c(n[1]) << 8 | c(n[2]) << 16
}

fn mesh(vertices: Vec<([f32; 3], [f32; 3], [f32; 2])>, indices: Vec<u32>) -> TestMesh {
    let record = |v: &([f32; 3], [f32; 3], [f32; 2])| {
        attr_record(snorm(v.1), snorm([1.0, 0.0, 0.0]), 1.0, v.2, [0.0; 2])
    };
    TestMesh {
        attributes: vertices.iter().flat_map(record).collect(),
        positions: vertices.into_iter().map(|v| v.0).collect(),
        stride: ATTR_STRIDE as usize,
        mats: vec![0; indices.len() / 3],
        indices,
    }
}

/// A sphere of `20 * 4^level` triangles, four to a uv chart, the charts spread
/// over the texture.
fn quilt(level: u32) -> TestMesh {
    let sphere = icosphere(level);
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    for (chart, tris) in sphere.indices.chunks(12).enumerate() {
        let origin = [(chart * 37 % 286) as f32 / 286.0, (chart * 101 % 287) as f32 / 287.0];
        let mut own: HashMap<u32, u32> = HashMap::new();
        for &v in tris {
            let next = vertices.len() as u32;
            let id = *own.entry(v).or_insert(next);
            if id == next {
                let p = sphere.positions[v as usize];
                let q = sphere.positions[tris[0] as usize];
                let uv = [origin[0] + 0.1 * (p[0] - q[0]), origin[1] + 0.1 * (p[1] - q[1])];
                vertices.push((p, p, uv));
            }
            indices.push(id);
        }
    }
    mesh(vertices, indices)
}

/// 50 wavy ribbons of 4,000 triangles, every vertex on their outline.
fn fronds() -> TestMesh {
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    for ribbon in 0..50u32 {
        let first = vertices.len() as u32;
        for i in 0..=2000u32 {
            let x = i as f32 / 2000.0;
            let z = 0.1 * (x * 5.0 + ribbon as f32).sin();
            let half = 0.004 + 0.003 * (x * 400.0).sin();
            for side in [-half, half] {
                let y = ribbon as f32 * 0.02 + side;
                vertices.push(([x, y, z], [0.0, 0.0, 1.0], [x, y]));
            }
        }
        for i in 0..2000 {
            let a = first + 2 * i;
            indices.extend([a, a + 2, a + 1, a + 1, a + 2, a + 3]);
        }
    }
    mesh(vertices, indices)
}

/// How often each edge is used, by position.
fn uses(dag: &Dag, clusters: &[u32]) -> BTreeMap<(u32, u32), u32> {
    let mut uses = BTreeMap::new();
    for t in clusters.iter().flat_map(|&c| &dag.clusters[c as usize].tris) {
        let p = t.map(|v| dag.vs.pid[v as usize]);
        for e in 0..3 {
            let (a, b) = (p[e], p[(e + 1) % 3]);
            *uses.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    uses
}

fn check(mesh: &TestMesh, open: bool) {
    let dag = build_dag(&mesh.input()).unwrap();
    // The edges of each level's surface other groups use.
    let mut before: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (i, g) in dag.groups.iter().enumerate() {
        if !g.is_root {
            before.entry(g.level).or_default().push(i as u32);
        }
        // Errors only grow.
        for &c in &g.clusters {
            assert!(g.error > dag.clusters[c as usize].self_error);
        }
    }
    for groups in before.values() {
        let level: Vec<BTreeMap<(u32, u32), u32>> =
            groups.iter().map(|&g| uses(&dag, &dag.groups[g as usize].clusters)).collect();
        let mut all: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for (&edge, _) in level.iter().flatten() {
            *all.entry(edge).or_default() += 1;
        }
        for (&g, input) in groups.iter().zip(&level) {
            let output = uses(&dag, &dag.groups[g as usize].produced);
            for (edge, _) in input.iter().filter(|(e, _)| all[e] > 1) {
                assert!(output.contains_key(edge), "group {g} lost the edge {edge:?} it shares");
            }
            if !open {
                // A closed surface stays closed: a new edge is never used once.
                for (edge, n) in &output {
                    assert!(*n > 1 || input.contains_key(edge), "group {g} has a hole at {edge:?}");
                }
            }
        }
    }
    let bytes = build_vgeo(&mesh.input(), &BuildOptions::default()).unwrap();
    let r = VgeoReader::parse(&bytes).unwrap();
    assert!(r.header.asset.root_page_count <= MAX_ROOT_PAGES);
    let far = Projection { eye: [0.0, 0.0, 1e6], scale: 1000.0 };
    let (_, tris) = cut_tris(&r, 1.0, &far);
    println!("{} triangles, {} seen from far away", mesh.tri_count(), tris.len());
    assert!(tris.len() * 50 < mesh.tri_count(), "{} left", tris.len());
}

#[test]
fn a_surface_of_many_uv_charts_reaches_a_small_root() {
    check(&quilt(7), false);
}

#[test]
fn an_outline_without_inner_vertices_reaches_a_small_root() {
    check(&fronds(), true);
}

/// Where many charts meet in one triangle it would show all of the texture between them.
#[test]
fn every_triangle_keeps_to_one_chart() {
    let mesh = quilt(7);
    let dag = build_dag(&mesh.input()).unwrap();
    let uv = |v: u32| {
        let record = dag.vs.record(v, &mesh.attributes);
        helio_vg_format::VertexAttr::decode(record).unwrap().uv0
    };
    // A chart of the quilt is this large at most.
    let mut chart = 0.0f32;
    let mut most = 0.0f32;
    for (i, t) in dag.clusters.iter().flat_map(|c| c.tris.iter().map(move |t| (c.level, t))) {
        let [a, b, c] = t.map(uv);
        let edge = [(a, b), (b, c), (c, a)].map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]));
        let edge = edge.into_iter().fold(0.0, f32::max);
        if i == 0 {
            chart = chart.max(edge);
        }
        most = most.max(edge);
    }
    println!("{chart} in a chart, {most} at most");
    assert!(most < 4.0 * chart + 0.002, "{most} across, {chart} in one chart");
}

#[test]
fn a_build_says_whether_it_keeps_the_cover_of_thin_shapes() {
    let mesh = fronds();
    for keep in [false, true] {
        let options = BuildOptions::default();
        let bytes = build_vgeo_observed(&mesh.input(), &options, keep, &mut |_| {}).unwrap();
        let r = VgeoReader::parse(&bytes).unwrap();
        assert_eq!(keeps_cover(&r.header), keep);
        assert!(is_current_cook(&r.header));
    }
}

/// Its roots would fit, yet at 20,480 triangles it is drawn whole at any distance
/// when the seams of its charts hold every vertex.
#[test]
fn seams_alone_do_not_keep_a_group_from_getting_smaller() {
    let mesh = quilt(5);
    let dag = build_dag(&mesh.input()).unwrap();
    let roots = dag.groups.iter().filter(|g| g.is_root).flat_map(|g| &g.clusters);
    let left: usize = roots.map(|&c| dag.clusters[c as usize].tris.len()).sum();
    println!("{} triangles, {left} in the roots", mesh.tri_count());
    assert!(left < 500, "{left} left");
    // No level is skipped: what follows a cluster is not far coarser than it.
    let jumps = dag.clusters.iter().filter(|c| c.self_error > 0.0 && c.parent_error.is_finite());
    let far = jumps.clone().filter(|c| c.parent_error > 8.0 * c.self_error).count();
    assert!(far * 20 < jumps.count(), "{far} clusters jump");
}

/// Sheets placed edge to edge go on meeting: a mesh that gets small by itself
/// keeps its open border.
#[test]
fn a_mesh_that_gets_small_keeps_its_open_border() {
    const N: u32 = 96;
    let at = |i: u32| i as f32 / N as f32;
    let vertices = (0..=N).flat_map(|y| (0..=N).map(move |x| (x, y)));
    let vertices = vertices.map(|(x, y)| {
        let z = 0.02 * (at(x) * 9.0).sin() * (at(y) * 7.0).cos();
        ([at(x), at(y), z], [0.0, 0.0, 1.0], [at(x), at(y)])
    });
    let mut indices = Vec::new();
    for (x, y) in (0..N).flat_map(|y| (0..N).map(move |x| (x, y))) {
        let a = y * (N + 1) + x;
        indices.extend([a, a + 1, a + N + 1, a + 1, a + N + 2, a + N + 1]);
    }
    let mesh = mesh(vertices.collect(), indices);
    let dag = build_dag(&mesh.input()).unwrap();
    let roots: Vec<u32> =
        dag.groups.iter().filter(|g| g.is_root).flat_map(|g| g.clusters.clone()).collect();
    let mut at: HashMap<u32, [f32; 3]> = HashMap::new();
    for &v in roots.iter().flat_map(|&c| &dag.clusters[c as usize].tris).flatten() {
        at.insert(dag.vs.pid[v as usize], dag.vs.pos[v as usize]);
    }
    let border = uses(&dag, &roots).into_iter().filter(|(_, n)| *n == 1);
    let (mut length, mut off) = (0.0f32, 0.0f32);
    for ((a, b), _) in border {
        let (a, b) = (at[&a], at[&b]);
        length += (a[0] - b[0]).hypot(a[1] - b[1]);
        for p in [a, b] {
            off = off.max(p[0].min(1.0 - p[0]).min(p[1]).min(1.0 - p[1]).abs());
        }
    }
    assert!((length - 4.0).abs() < 1e-3 && off < 1e-5, "{length} long, {off} off");
}
