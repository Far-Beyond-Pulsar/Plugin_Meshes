//! CPU proxies: consistent cuts from a real `.vgeo`, decoded
//! positions identical to the reader's, background cache and budget.

#[path = "../../build/tests/common/mod.rs"]
mod common;

use helio_vg_build::{build_vgeo, BuildOptions, VgeoReader};
use helio_vg_format::ATTR_STRIDE;
use helio_vg_stream::*;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn asset(subdiv: u32) -> (Vec<u8>, usize) {
    let mesh = common::icosphere(subdiv);
    let bytes = build_vgeo(&mesh.input(), &BuildOptions::default()).expect("build");
    (bytes, mesh.tri_count())
}

/// Counts of how many triangles use each undirected edge, by lattice vertex id.
fn edge_uses(proxy: &ProxyBuild) -> HashMap<(u32, u32), u32> {
    let mut m = HashMap::new();
    for t in proxy.indices.chunks_exact(3) {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *m.entry((a.min(b), a.max(b))).or_insert(0) += 1;
        }
    }
    m
}

/// Every error bound, from below the finest cluster's error to above the root's,
/// gives a consistent cut: the original geometry at the finest, fewer triangles
/// and more error with each coarser bound, and at none a crack.
#[test]
fn proxies_are_consistent_cuts() {
    let (bytes, source_tris) = asset(5); // 20480 triangles
    let source = VgeoBytes::new(bytes).unwrap();
    let mut previous: Option<(usize, f32)> = None;
    for relative in [0.0, 0.002, 0.01, 0.05, 1.0] {
        let proxy = build_proxy(&source, &untextured_trace_at(relative), None).expect("proxy");
        assert_eq!(proxy.source_triangles as usize, source_tris);
        // A consistent cut of a closed manifold is itself closed: no edge has
        // more than two triangles and none has one. Cracks between clusters of
        // different depth would show up as open edges.
        let uses = edge_uses(&proxy);
        assert!(
            uses.values().all(|&n| n == 2),
            "bound {relative}: an open or non-manifold edge"
        );
        assert!(proxy
            .indices
            .iter()
            .all(|&i| (i as usize) < proxy.positions.len()));
        // Memory: welding keeps vertices near V = T/2 for a closed mesh.
        assert!(
            proxy.positions.len() * 10 < proxy.triangle_count() * 8,
            "bound {relative} is not welded"
        );
        match previous {
            None => assert_eq!(
                proxy.triangle_count(),
                source_tris,
                "the finest cut is the original geometry"
            ),
            Some((triangles, error)) => {
                assert!(
                    proxy.triangle_count() <= triangles && proxy.error > error,
                    "bound {relative}"
                );
            }
        }
        previous = Some((proxy.triangle_count(), proxy.error));
    }
    assert!(
        previous.unwrap().0 < source_tris / 10,
        "the root's cut is coarse"
    );
}

/// The proxy's triangles are the reader's decode of the clusters its error
/// selects, bit for bit (what the raster draws of the same clusters).
#[test]
fn proxy_triangles_match_the_reader() {
    let (bytes, _) = asset(4);
    let reader = VgeoReader::parse(&bytes).unwrap();
    let source = VgeoBytes::new(bytes.clone()).unwrap();
    let key = |t: [[f32; 3]; 3]| t.map(|p| p.map(f32::to_bits));
    for relative in [0.0, 0.01, 0.05] {
        let proxy = build_proxy(&source, &untextured_trace_at(relative), None).unwrap();
        let mut got: Vec<_> = proxy
            .indices
            .chunks_exact(3)
            .map(|t| key([t[0], t[1], t[2]].map(|i| proxy.positions[i as usize])))
            .collect();
        let mut want = Vec::new();
        for page in 0..reader.header.asset.page_count {
            let page = reader.page(page).unwrap();
            for (local, c) in page.clusters().unwrap().iter().enumerate() {
                if c.self_error <= proxy.error && proxy.error < c.parent_error {
                    let d = page.decode_cluster(local as u32).unwrap();
                    want.extend(
                        d.tris
                            .iter()
                            .map(|t| key(t.map(|i| d.positions[i as usize]))),
                    );
                }
            }
        }
        got.sort_unstable();
        want.sort_unstable();
        assert!(!got.is_empty() && got == want, "bound {relative}");
    }
}

/// Where the cut is of volume cells the proxy has a leaf for each: rays and the classic drawers find
/// a crown that hides as much as its leaves do, and the cut table counts and measures the same.
#[test]
fn cells_are_leaves_in_a_proxy() {
    let mesh = common::crown(40_000, 0.02);
    let source =
        VgeoBytes::new(build_vgeo(&mesh.input(), &BuildOptions::default()).unwrap()).unwrap();
    let table = measure_cuts(&source, None).unwrap();
    let triangles = |p: &ProxyBuild| -> Vec<[[f32; 3]; 3]> {
        p.indices
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]].map(|i| p.positions[i as usize]))
            .collect()
    };
    let leaves = build_proxy(&source, &ProxyOptions::fallback(0.0), None).unwrap();
    let all = common::hidden(&triangles(&leaves), &[]);
    for relative in [0.03f32, 0.06, 0.12, 0.2] {
        let options = ProxyOptions {
            relative_error: relative,
            largest_error: f32::MAX,
            ..ProxyOptions::fallback(0.0)
        };
        let proxy = build_proxy(&source, &options, None).unwrap();
        let share = common::hidden(&triangles(&proxy), &[]) / all;
        println!(
            "{relative}: {} triangles hide {share:.3}",
            proxy.triangle_count()
        );
        assert!((share - 1.0).abs() < 0.15, "at {relative} it hides {share}");
        assert!(table.triangles_at(proxy.error) as usize >= proxy.triangle_count());
        assert_eq!(proxy.sections.len(), 2, "both materials");
        for t in proxy.indices.chunks_exact(3) {
            let p = [t[0], t[1], t[2]].map(|i| proxy.positions[i as usize]);
            let n = helio_vg_format::VertexAttr::decode(&proxy.records[t[0] as usize])
                .unwrap()
                .normal;
            let (a, b): ([f32; 3], [f32; 3]) = (
                std::array::from_fn(|k| p[1][k] - p[0][k]),
                std::array::from_fn(|k| p[2][k] - p[0][k]),
            );
            let facing = n[0] * (a[1] * b[2] - a[2] * b[1])
                + n[1] * (a[2] * b[0] - a[0] * b[2])
                + n[2] * (a[0] * b[1] - a[1] * b[0]);
            assert!(facing > 0.0, "a leaf turned away from its normal");
        }
    }
}

/// The trace proxy without UVs: the test assets' attributes are their
/// positions, not the runtime's 16-byte records ([`ATTR_STRIDE`]).
fn untextured_trace() -> ProxyOptions {
    untextured_trace_at(ProxyOptions::DEFAULT_RELATIVE_ERROR)
}

fn untextured_trace_at(relative_error: f32) -> ProxyOptions {
    ProxyOptions {
        vertices: ProxyVertexData::Positions,
        ..ProxyOptions::trace(relative_error)
    }
}

/// f16 bits of `x` (normal numbers, truncated; zero as zero).
fn f16(x: f32) -> u32 {
    if x == 0.0 {
        return 0;
    }
    let b = x.to_bits();
    ((b >> 16) & 0x8000) | ((((b >> 23) & 0xff) - 112) << 10) | ((b >> 13) & 0x3ff)
}

/// The trace proxy's vertices keep their uv0 (decoded from the runtime's
/// attribute records): a grid whose uv0 is its position's x and z keeps
/// that pairing on every proxy vertex, coarse cut or not, on both sides of
/// a UV seam (the uv jumps along the middle column).
#[test]
fn trace_proxy_vertices_keep_their_uvs() {
    let mesh = common::grid(64);
    let n = 64;
    let mut positions = Vec::new();
    let mut attributes = Vec::new();
    let mut indices = Vec::new();
    // Two halves sharing the middle column's positions but not its UVs:
    // the right half's u starts again at 0.
    for (half, first) in [(0u32, 0u32), (1, n / 2)] {
        let base = (positions.len()) as u32;
        for j in 0..=n {
            for i in first..=first + n / 2 {
                let p = mesh.positions[(j * (n + 1) + i) as usize];
                positions.push(p);
                let u = if half == 0 { p[0] } else { p[0] - 0.5 };
                let mut record = [0u8; ATTR_STRIDE as usize];
                record[8..12].copy_from_slice(&(f16(u) | (f16(p[2]) << 16)).to_le_bytes());
                attributes.extend_from_slice(&record);
            }
        }
        let at = |i: u32, j: u32| base + j * (n / 2 + 1) + i;
        for j in 0..n {
            for i in 0..n / 2 {
                let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
                indices.extend([a, c, b, a, d, c]);
            }
        }
    }
    let input = helio_vg_build::MeshInput {
        positions: &positions,
        attributes: &attributes,
        attribute_stride: ATTR_STRIDE as usize,
        indices: &indices,
        tri_material: &[],
    };
    let source = VgeoBytes::new(build_vgeo(&input, &BuildOptions::default()).unwrap()).unwrap();
    for opts in [
        ProxyOptions::trace(ProxyOptions::DEFAULT_RELATIVE_ERROR),
        ProxyOptions::trace(0.08),
    ] {
        let proxy = build_proxy(&source, &opts, None).unwrap();
        assert_eq!(proxy.uvs.len(), proxy.positions.len());
        let mut seam = 0;
        // Placed vertices interpolate their uv at the optimum, so it may slide
        // along the surface by up to the cut's error (one uv unit is one unit of
        // length here); half-float rounding is the floor.
        let tol = proxy.error.max(2e-3);
        for (p, uv) in proxy.positions.iter().zip(&proxy.uvs) {
            let u = if (uv[0] - p[0]).abs() < tol {
                p[0]
            } else {
                p[0] - 0.5
            };
            assert!(
                (uv[0] - u).abs() < tol && (uv[1] - p[2]).abs() < tol,
                "vertex at {p:?} has uv {uv:?}"
            );
            seam += usize::from((p[0] - 0.5).abs() < 1e-4);
        }
        eprintln!(
            "trace proxy at error {}: {} triangles, {} vertices, {seam} on the seam",
            proxy.error,
            proxy.triangle_count(),
            proxy.positions.len()
        );
    }
}

/// The scene TLAS's proxy: one closed cut at 1 % of the bounding radius
/// (the unit sphere: about 0.01), far fewer triangles than the source, its
/// vertices on the surface within its error.
#[test]
fn trace_proxy_is_one_coarse_closed_cut_within_its_error() {
    let (bytes, source_tris) = asset(5);
    let source = VgeoBytes::new(bytes).unwrap();
    let proxy = build_proxy(&source, &untextured_trace(), None).unwrap();
    // 1 % of the bounding radius the build measured (the root cut's).
    let bound = ProxyOptions::DEFAULT_RELATIVE_ERROR * proxy.radius;
    assert!(
        proxy.error > 0.0 && proxy.error <= bound,
        "error {} over {bound}",
        proxy.error
    );
    assert!(
        proxy.triangle_count() * 4 < source_tris,
        "{} of {source_tris} triangles",
        proxy.triangle_count()
    );
    let open = edge_uses(&proxy).values().filter(|&&n| n != 2).count();
    assert_eq!(open, 0, "{open} open or non-manifold edges");
    let off = proxy
        .positions
        .iter()
        .map(|p| ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 1.0).abs())
        .fold(0.0, f32::max);
    assert!(
        off <= 2.0 * proxy.error + 1e-3,
        "a vertex {off} off the sphere (error {})",
        proxy.error
    );
}

/// A single cut's error bound is authoritative (#2047): each bound gives
/// exactly one cut at that bound, however many triangles it takes, never a
/// coarser one; a finer bound costs triangles, not error.
#[test]
fn a_single_cut_is_made_at_its_error_bound_whatever_it_costs() {
    let (bytes, source_tris) = asset(6);
    let source = VgeoBytes::new(bytes).unwrap();
    let mut previous: Option<(f32, usize)> = None;
    for relative in [0.0005, 0.002, 0.01, 0.04] {
        let proxy = build_proxy(&source, &untextured_trace_at(relative), None).unwrap();
        let bound = relative * proxy.radius;
        assert!(
            proxy.error <= bound,
            "relative {relative}: error {} over its bound {bound}",
            proxy.error
        );
        if let Some((error, tris)) = previous {
            assert!(proxy.error > error);
            assert!(
                proxy.triangle_count() <= tris,
                "relative {relative}: {} triangles, more than the finer bound's {tris}",
                proxy.triangle_count()
            );
        }
        eprintln!(
            "relative error {relative}: {} of {source_tris} triangles at error {}",
            proxy.triangle_count(),
            proxy.error
        );
        previous = Some((proxy.error, proxy.triangle_count()));
    }
}

/// What the table says of a cut is what making it gives: never fewer
/// triangles or less error than real, exact at the steps it counts, and the
/// surface of a sphere kept by every cut near 1 %.
#[test]
fn the_cut_table_foresees_the_cuts() {
    let (bytes, source_tris) = asset(6);
    let source = VgeoBytes::new(bytes).unwrap();
    let table = measure_cuts(&source, None).unwrap();
    assert_eq!(table.source_triangles as usize, source_tris);
    for relative in [0.0005f32, 0.002, 0.007, 0.01, 0.03, 0.05, 0.2] {
        let proxy = build_proxy(&source, &untextured_trace_at(relative), None).unwrap();
        assert_eq!(proxy.radius, table.radius);
        let foreseen = table.triangles_at(relative * table.radius) as usize;
        assert!(
            foreseen >= proxy.triangle_count(),
            "{relative}: {foreseen} foreseen"
        );
        if [0.01, 0.05].contains(&relative) {
            assert_eq!(
                foreseen,
                proxy.triangle_count(),
                "{relative} is a counted step"
            );
        }
        // Its vertices are no further off the unit sphere than foreseen, but
        // for the error metric's own slack.
        let off = proxy
            .positions
            .iter()
            .map(|p| ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 1.0).abs())
            .fold(0.0, f32::max);
        let error = table.surface_error_at(relative * table.radius);
        assert!(error <= relative * table.radius);
        assert!(
            off <= 2.0 * error + 1e-3,
            "{relative}: {off} off, {error} foreseen"
        );
    }
    let area = table.area_at(0.01 * table.radius).unwrap();
    let sphere = 4.0 * std::f32::consts::PI;
    assert!((area / sphere - 1.0).abs() < 0.05, "{area} of {sphere}");
    assert_eq!(
        table.area_at(1e-6 * table.radius),
        None,
        "too fine to be measured"
    );
}

/// Loose cards vanish as they are simplified, which their error does not
/// show: the coarsest cut allowed keeps the share of the surface asked for,
/// or is the reference.
#[test]
fn the_coarsest_cut_keeps_its_surface() {
    // Cards of 1 cm on a unit cube's diagonal planes: thousands, unconnected.
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    for i in 0..60u32 {
        for j in 0..60u32 {
            let (x, z) = (i as f32 / 60.0, j as f32 / 60.0);
            let y = ((i * 7 + j * 13) % 60) as f32 / 60.0;
            let base = positions.len() as u32;
            positions.extend([
                [x, y, z],
                [x + 0.01, y, z],
                [x + 0.01, y, z + 0.01],
                [x, y, z + 0.01],
            ]);
            indices.extend([base, base + 2, base + 1, base, base + 3, base + 2]);
        }
    }
    let input = helio_vg_build::MeshInput {
        positions: &positions,
        attributes: &[],
        attribute_stride: 0,
        indices: &indices,
        tri_material: &[],
    };
    let source = VgeoBytes::new(build_vgeo(&input, &BuildOptions::default()).unwrap()).unwrap();
    let table = measure_cuts(&source, None).unwrap();
    let (reference, most) = (0.01 * table.radius, 0.25 * table.radius);
    let kept = table.area_at(reference).unwrap();
    for share in [0.5, 0.8, 0.95, 2.0] {
        let error = table.coarsest_keeping(reference, most, share);
        assert!((reference..=most * 1.001).contains(&error));
        assert!(
            error == reference || table.area_at(error).unwrap() >= share * kept,
            "share {share}: {:?} of {kept} at {error}",
            table.area_at(error)
        );
    }
    assert_eq!(
        table.coarsest_keeping(reference, most, 2.0),
        reference,
        "nothing coarser keeps twice the surface"
    );
    // With no area asked for, the coarsest step allowed.
    let (coarse, _) = asset(6);
    let sphere = measure_cuts(&VgeoBytes::new(coarse).unwrap(), None).unwrap();
    let error = sphere.coarsest_keeping(0.01 * sphere.radius, 0.05 * sphere.radius, 0.8);
    assert!((error / sphere.radius - 0.05).abs() < 1e-4, "{error}");
}

/// A mesh's fallback cut carries each vertex's attribute record as the asset
/// stores it: normals of a sphere stay radial, uv0 matches the record.
#[test]
fn a_fallback_cut_carries_its_vertices_attribute_records() {
    let mesh = common::icosphere(5);
    let mut attributes = Vec::new();
    for p in &mesh.positions {
        let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let n = [p[0] / l, p[1] / l, p[2] / l];
        let record = helio_vg_format::VertexAttr {
            normal: n,
            tangent: [-n[1], n[0], 0.0],
            bitangent_sign: 1.0,
            uv0: [n[0] * 0.5 + 0.5, n[1] * 0.5 + 0.5],
            uv1: [0.0, 0.0],
            // Painted by direction.
            color: [n[0] * 0.5 + 0.5, n[1] * 0.5 + 0.5, 0.0, 1.0],
        }
        .encode_colored();
        attributes.extend_from_slice(&record);
    }
    let input = helio_vg_build::MeshInput {
        positions: &mesh.positions,
        attributes: &attributes,
        attribute_stride: helio_vg_format::COLORED_STRIDE as usize,
        indices: &mesh.indices,
        tri_material: &[],
    };
    let source = VgeoBytes::new(build_vgeo(&input, &BuildOptions::default()).unwrap()).unwrap();
    // Coarse enough to be made of simplified clusters.
    let proxy = build_proxy(&source, &ProxyOptions::fallback(0.04), None).unwrap();
    assert!(proxy.triangle_count() * 2 < mesh.tri_count());
    assert_eq!(proxy.records.len(), proxy.positions.len());
    assert_eq!(proxy.uvs.len(), proxy.positions.len());
    assert_eq!(proxy.colors.len(), proxy.positions.len());
    for (uv, &color) in proxy.uvs.iter().zip(&proxy.colors) {
        let [r, g, b, a] = helio_vg_format::unpack_color(color);
        assert!(
            (r - uv[0]).abs() < 0.03 && (g - uv[1]).abs() < 0.03,
            "{r} {g} {uv:?}"
        );
        assert_eq!([b, a], [0.0, 1.0]);
    }
    let mut worst = 1.0f32;
    for ((p, record), uv) in proxy.positions.iter().zip(&proxy.records).zip(&proxy.uvs) {
        let attr = helio_vg_format::VertexAttr::decode(record).expect("a whole record");
        let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let radial =
            attr.normal[0] * p[0] / l + attr.normal[1] * p[1] / l + attr.normal[2] * p[2] / l;
        worst = worst.min(radial);
        assert_eq!(attr.uv0, *uv);
    }
    assert!(
        worst > 0.95,
        "a fallback normal {worst} off the radial direction"
    );
}

fn wait_ready(cache: &mut ProxyCache, want: usize) -> Vec<(u64, Arc<ProxyBuild>)> {
    let start = Instant::now();
    let mut out = Vec::new();
    let mut frame = 1;
    while out.len() < want {
        cache.poll(frame);
        out.extend(cache.take_ready());
        frame += 1;
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "proxy builds never finished"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    out
}

#[test]
fn cache_builds_in_the_background_and_evicts_to_budget() {
    let a: Arc<dyn VgeoSource> = Arc::new(VgeoBytes::new(asset(4).0).unwrap());
    let b: Arc<dyn VgeoSource> = Arc::new(VgeoBytes::new(asset(5).0).unwrap());
    let mut cache = ProxyCache::new(usize::MAX, untextured_trace());
    cache.request(1, a.clone(), 1);
    cache.request(2, b.clone(), 1);
    cache.request(1, a.clone(), 1); // duplicate request is a no-op
                                    // The call returns immediately: nothing is built on this thread.
    assert!(matches!(cache.state(1), Some(ProxyState::Building)));
    assert_eq!(cache.stats().jobs_started, 0);
    let ready = wait_ready(&mut cache, 2);
    assert_eq!(ready.len(), 2);
    let stats = cache.stats();
    assert_eq!(stats.jobs_started, 2);
    assert_eq!(stats.entries, 2);
    let total = stats.bytes;
    assert!(total > 0);

    // Over budget: the least recently used, unprotected entry goes.
    cache.touch(2, 100, 0);
    cache.set_budget(ready.iter().find(|(k, _)| *k == 2).unwrap().1.bytes());
    let evicted = cache.poll(200);
    assert_eq!(evicted, vec![1]);
    assert_eq!(cache.stats().evictions, 1);
    assert!(cache.stats().bytes <= cache.stats().budget_bytes);

    // A protected entry is not evicted even when over budget.
    cache.touch(2, 300, 50);
    cache.set_budget(1);
    assert!(cache.poll(310).is_empty());
    assert_eq!(cache.poll(400), vec![2]);

    // A build bigger than the whole budget is rejected, not cached.
    let mut tiny = ProxyCache::new(64, untextured_trace());
    tiny.request(9, a, 1);
    let start = Instant::now();
    while matches!(tiny.state(9), Some(ProxyState::Building)) {
        tiny.poll(1);
        assert!(start.elapsed() < Duration::from_secs(60));
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(matches!(tiny.state(9), Some(ProxyState::Failed(_))));
    assert_eq!(tiny.stats().rejected_over_budget, 1);
    assert!(tiny.take_ready().is_empty());
}

/// Diagnostic (`--ignored --nocapture`): selected triangles of the real
/// vg_stress assets at 20 / 50 / 100 m from the surface, by the CPU reference
/// cut (tau 1 px, 1080p, 60 degrees), against the asset's triangle count.
#[test]
#[ignore = "a diagnostic to read; needs the real vg_stress assets"]
fn real_asset_cut_sizes() {
    let dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/assets/vg_stress/cache");
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return;
    };
    let scale = 1080.0 / (2.0 * (60f32.to_radians() * 0.5).tan());
    for e in rd.flatten() {
        let path = e.path();
        if path.extension().and_then(|s| s.to_str()) != Some("vgeo") {
            continue;
        }
        let bytes = std::fs::read(&path).unwrap();
        let Ok(r) = VgeoReader::parse(&bytes) else {
            continue;
        };
        let tris = r.header.asset.triangle_count;
        if tris < 500_000 {
            continue;
        }
        let root = &r.nodes[r.header.asset.root_node as usize];
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for i in 0..4 {
            if root.children[i] == helio_vg_format::NODE_INVALID {
                continue;
            }
            let s = root.spheres[i];
            for a in 0..3 {
                lo[a] = lo[a].min(s[a] - s[3]);
                hi[a] = hi[a].max(s[a] + s[3]);
            }
        }
        let c = [
            (lo[0] + hi[0]) / 2.0,
            (lo[1] + hi[1]) / 2.0,
            (lo[2] + hi[2]) / 2.0,
        ];
        let rad = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2))
            .sqrt()
            / 2.0;
        let mut line = format!(
            "{} tris {} extent {:.1}:",
            path.file_name().unwrap().to_string_lossy(),
            tris,
            rad * 2.0
        );
        for d in [20.0f32, 50.0, 100.0] {
            let proj = helio_vg_build::Projection {
                eye: [c[0] + rad + d, c[1], c[2]],
                scale,
            };
            let sel = r.select_clusters(1.0, &proj).unwrap();
            let t: u32 = sel.iter().map(|s| s.cluster.tri_count()).sum();
            line += &format!("  {d} m: {t} tris ({} clusters)", sel.len());
        }
        println!("{line}");
    }
}
