use super::*;
use helio_clade_build::cook::{cook_asset_reported, CookOptions};
use helio_clade_format::source::{Piece, Placement, Prototype, SourceMesh, SourceVertex, IDENTITY};

/// A small plant: a bark tube and a fine leaf in one prototype, placed three times (one mirrored).
pub(crate) fn sample() -> PlantSource {
    let mut leaf = SourceMesh::default();
    let n = 10u32;
    for y in 0..=n {
        for x in 0..=n {
            let (u, v) = (x as f32 / n as f32, y as f32 / n as f32);
            // A tapered, curved outline, so a coarser level loses area and is grown back.
            let width = 0.05 * (0.3 + 0.7 * (std::f32::consts::PI * v).sin());
            leaf.vertices.push(SourceVertex { position: [width * (u - 0.5), 0.08 * v, 0.003 * (u * 5.0).sin()], normal: [0.0, 0.0, 1.0], uv: [u, v] });
        }
    }
    for y in 0..n {
        for x in 0..n {
            let i = y * (n + 1) + x;
            leaf.triangles.push([i, i + 1, i + n + 2]);
            leaf.triangles.push([i, i + n + 2, i + n + 1]);
        }
    }
    leaf.triangle_material = vec![1; leaf.triangles.len()];
    let mut tube = SourceMesh::default();
    let (sides, segs) = (6u32, 6u32);
    for s in 0..=segs {
        for a in 0..sides {
            let t = a as f32 / sides as f32 * std::f32::consts::TAU;
            tube.vertices.push(SourceVertex { position: [0.5 * s as f32 / segs as f32, 0.01 * t.cos(), 0.01 * t.sin()], normal: [0.0, t.cos(), t.sin()], uv: [0.0; 2] });
        }
    }
    for s in 0..segs {
        for a in 0..sides {
            let (i, j) = (s * sides + a, s * sides + (a + 1) % sides);
            tube.triangles.push([i, j, j + sides]);
            tube.triangles.push([i, j + sides, i + sides]);
        }
    }
    tube.triangle_material = vec![0; tube.triangles.len()];
    let shift = |x: f32| [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
    let mirror = [[-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 2.0], [0.0, 0.0, 1.0, 0.0]];
    PlantSource {
        materials: vec![
            SourceMaterial { name: "bark".into(), role: MaterialRole::Solid, albedo: "bark.png".into(), base_color: [0.4; 3], alpha_cutoff: None, two_sided: false },
            SourceMaterial { name: "leaf".into(), role: MaterialRole::Foliage, albedo: "leaf.png".into(), base_color: [0.2, 0.5, 0.1], alpha_cutoff: Some(0.5), two_sided: true },
        ],
        meshes: vec![tube, leaf],
        prototypes: vec![Prototype { pieces: vec![Piece { mesh: 0, transform: IDENTITY }, Piece { mesh: 1, transform: shift(0.2) }, Piece { mesh: 1, transform: shift(0.4) }] }],
        placements: vec![Placement { prototype: 0, transform: IDENTITY }, Placement { prototype: 0, transform: shift(3.0) }, Placement { prototype: 0, transform: mirror }],
    }
}

pub(crate) fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("clade_editor_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn all_open(doc: &Document) -> HashSet<Node> {
    let mut open: HashSet<Node> = [Node::Materials, Node::Prototypes, Node::Placements].into_iter().collect();
    for (i, p) in doc.prototypes.iter().enumerate() {
        open.insert(Node::Prototype(i as u32));
        open.insert(Node::PlacementsOf(i as u32));
        for &(mesh, _) in &p.meshes {
            open.insert(Node::Piece { prototype: i as u32, mesh });
        }
    }
    open
}

/// A source with its current cooked file beside it: the numbers, the tree, the properties and the
/// stats come from the files, and the cook's report adds the levels it refused.
#[test]
fn a_cooked_plant_opens_with_its_numbers() {
    let d = dir("cooked");
    let src = sample();
    let bytes = src.encode().unwrap();
    let path = d.join("bush.plantsrc");
    std::fs::write(&path, &bytes).unwrap();
    std::fs::write(d.join("leaf.png"), b"x").unwrap();
    let strict = CookOptions { acceptance: Some(helio_clade_build::acceptance::Acceptance { max_grow: 1.0 + 1e-6, ..helio_clade_build::acceptance::Acceptance::DEFAULT }), ..CookOptions::DEFAULT };
    let (plant, report) = cook_asset_reported(&src, helio_clade_format::fnv1a64(&bytes), &CookOptions::DEFAULT);
    std::fs::write(d.join("bush.clade"), plant.encode().unwrap()).unwrap();

    let mut doc = Document::open(&path, None);
    assert!(doc.problems.is_empty(), "{:?}", doc.problems);
    assert!(doc.read_only.is_none());
    let s = doc.source.as_ref().unwrap();
    assert_eq!((s.plant.placements.len(), s.plant.stored_triangles(), s.plant.drawn_triangles()), (3, 72 + 200, 3 * (72 + 400)));
    assert_eq!(s.info.bytes, bytes.len() as u64);
    let c = doc.cooked.as_ref().unwrap();
    assert_eq!(c.freshness, Freshness::Current);
    assert_eq!(c.pieces.iter().map(|p| p.kind).collect::<Vec<_>>(), vec![PieceKind::Tube, PieceKind::Leaf]);
    assert!(doc.composed.is_none());
    assert_eq!(doc.albedo_found, vec![false, true]);
    assert_eq!(doc.rank_base, vec![0, 3, 6]);
    let p = &doc.prototypes[0];
    assert_eq!((p.pieces, p.placements, p.tubes, p.leaves), (3, 3, 1, 2));
    assert_eq!(p.meshes, vec![(0, 1), (1, 2)]);
    assert_eq!(p.triangles_per_level[0], 472);
    let b = doc.bounds.unwrap();
    assert!((b.min[0] + 0.5).abs() < 1e-4 && (b.max[0] - 3.5).abs() < 1e-4, "{b:?}");
    // The mirrored placement's leaf reaches y 2.08, the tube's underside y -0.01.
    assert!((b.height() - 2.09).abs() < 1e-3, "{b:?}");

    // The tree, everything open: one row per material, prototype, piece, level and placement.
    let open = all_open(&doc);
    let rows = doc.rows(&open);
    let count = |f: fn(&Node) -> bool| rows.iter().filter(|r| f(&r.node)).count();
    assert_eq!(count(|n| matches!(n, Node::Material(_))), 2);
    assert_eq!(count(|n| matches!(n, Node::Piece { .. })), 2);
    assert_eq!(count(|n| matches!(n, Node::Placement(_))), 3);
    let levels = |doc: &Document| plant_levels(doc);
    assert_eq!(count(|n| matches!(n, Node::Level { .. })), levels(&doc));
    assert!(rows.iter().all(|r| !r.dimmed), "nothing refused without a report");
    assert!(rows.iter().any(|r| r.node == Node::Placement(2) && r.detail.contains("mirrored")));
    assert!(rows[0].detail.starts_with("3 placements"), "{}", rows[0].detail);

    // Properties: every node has some, and none panics.
    for r in &rows {
        assert!(!doc.properties(r.node).is_empty(), "{:?}", r.node);
    }
    let mat = doc.properties(Node::Material(1));
    assert!(mat.iter().any(|(k, v)| k == "Albedo" && v.contains("found beside")), "{mat:?}");
    let plant_props = doc.properties(Node::Plant);
    assert!(plant_props.iter().any(|(k, v)| k == "Cook revision" && v.contains("current")), "{plant_props:?}");
    let stats = doc.stats();
    assert_eq!(stats.iter().map(|(s, _)| s.as_str()).collect::<Vec<_>>(), vec!["Source", "Cooked (.clade)", "Cook"]);

    // A report with a refused level: the tree lists it, greyed, with the bound that refused it.
    let (_, strict_report) = cook_asset_reported(&src, 0, &strict);
    assert!(strict_report.counts().1 > 0);
    doc.set_report(strict_report);
    let rows = doc.rows(&open);
    let dimmed: Vec<&Row> = rows.iter().filter(|r| r.dimmed).collect();
    assert!(!dimmed.is_empty() && dimmed.iter().all(|r| r.detail.contains("refused")), "{dimmed:?}");
    let level = dimmed[0].node;
    assert!(doc.properties(level).iter().any(|(_, v)| v.contains("refused")));
    // The report from the default cook keeps exactly the file's levels.
    doc.set_report(report);
    assert_eq!(doc.rows(&open).iter().filter(|r| matches!(r.node, Node::Level { .. })).count(), doc.report.as_ref().unwrap().counts().0);
    let _ = std::fs::remove_dir_all(&d);
}

fn plant_levels(doc: &Document) -> usize {
    // Each piece row lists its mesh's levels once per prototype that places it.
    doc.prototypes.iter().flat_map(|p| p.meshes.iter()).map(|&(m, _)| doc.cooked.as_ref().unwrap().plant.meshes[m as usize].levels.len()).sum()
}

/// The cook report beside the `.clade` opens with it when it is of that cook, and never when it
/// is of another cook or damaged.
#[test]
fn the_cook_report_sidecar_opens_only_with_its_own_cook() {
    use helio_clade_build::report::{ReportStamp, REPORT_EXTENSION};
    let d = dir("report");
    let src = sample();
    let bytes = src.encode().unwrap();
    let path = d.join("bush.plantsrc");
    std::fs::write(&path, &bytes).unwrap();
    let (plant, report) = cook_asset_reported(&src, helio_clade_format::fnv1a64(&bytes), &CookOptions::DEFAULT);
    std::fs::write(d.join("bush.clade"), plant.encode().unwrap()).unwrap();
    let sidecar = d.join("bush").with_extension(REPORT_EXTENSION);

    let doc = Document::open(&path, None);
    assert!(doc.report.is_none());
    assert!(doc.report_note.as_deref().is_some_and(|n| n.contains("older cook")), "{:?}", doc.report_note);

    std::fs::write(&sidecar, report.encode(ReportStamp::of(&plant))).unwrap();
    let doc = Document::open(&path, None);
    assert_eq!(doc.report.as_ref(), Some(&report));
    assert!(doc.report_note.is_none() && doc.problems.is_empty());

    let other = ReportStamp { source_hash: 1, ..ReportStamp::of(&plant) };
    std::fs::write(&sidecar, report.encode(other)).unwrap();
    let doc = Document::open(&path, None);
    assert!(doc.report.is_none());
    assert!(doc.report_note.as_deref().is_some_and(|n| n.contains("another cook")), "{:?}", doc.report_note);

    std::fs::write(&sidecar, b"CLRP damaged").unwrap();
    let doc = Document::open(&path, None);
    assert!(doc.report.is_none() && doc.report_note.is_some());
    assert!(doc.cooked.is_some(), "a bad report never costs the plant");
    let _ = std::fs::remove_dir_all(&d);
}

/// A changed source makes its cooked file stale; the document still shows it.
#[test]
fn a_cooked_file_of_another_source_is_stale() {
    let d = dir("stale");
    let src = sample();
    let path = d.join("bush.plantsrc");
    std::fs::write(&path, src.encode().unwrap()).unwrap();
    let (plant, _) = cook_asset_reported(&src, 12345, &CookOptions::DEFAULT);
    std::fs::write(d.join("bush.clade"), plant.encode().unwrap()).unwrap();
    let doc = Document::open(&path, None);
    assert_eq!(doc.cooked.as_ref().unwrap().freshness, Freshness::Stale);
    assert!(doc.problems.is_empty());
    let _ = std::fs::remove_dir_all(&d);
}

/// Damaged, truncated, foreign or missing files never fail the document: each is a problem line,
/// and the tab opens read-only with what did read.
#[test]
fn damaged_files_open_as_read_only_errors() {
    let d = dir("damaged");
    let src = sample();
    let bytes = src.encode().unwrap();
    let (plant, _) = cook_asset_reported(&src, helio_clade_format::fnv1a64(&bytes), &CookOptions::DEFAULT);
    let cooked = plant.encode().unwrap();
    let mut flipped = bytes.clone();
    flipped[100] ^= 0x40;
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("flipped", flipped),
        ("truncated", bytes[..bytes.len() / 2].to_vec()),
        ("empty", Vec::new()),
        ("foreign", b"not a plant at all, just some text that is long enough".to_vec()),
        ("cooked_bytes_as_source", cooked.clone()),
    ];
    for (tag, body) in cases {
        let path = d.join(format!("{tag}.plantsrc"));
        std::fs::write(&path, &body).unwrap();
        let doc = Document::open(&path, None);
        assert!(doc.source.is_none(), "{tag}");
        assert!(!doc.problems.is_empty(), "{tag}");
        assert!(doc.read_only.as_deref().is_some_and(|r| r.contains("cannot re-cook")), "{tag}: {:?}", doc.read_only);
        // Every view still answers.
        let rows = doc.rows(&all_open(&doc));
        assert_eq!(rows[0].node, Node::Plant, "{tag}");
        for r in &rows {
            let _ = doc.properties(r.node);
        }
        assert!(doc.stats().iter().any(|(s, _)| s == "Problems"), "{tag}");
    }
    // A missing source.
    let doc = Document::open(&d.join("missing.plantsrc"), None);
    assert!(doc.source.is_none() && !doc.problems.is_empty() && doc.read_only.is_some());

    // A good source beside a damaged cooked file: the source reads, the cooked file is a problem.
    let path = d.join("bush.plantsrc");
    std::fs::write(&path, &bytes).unwrap();
    let mut bad = cooked.clone();
    let n = bad.len();
    bad[n / 2] ^= 1;
    std::fs::write(d.join("bush.clade"), &bad).unwrap();
    let doc = Document::open(&path, None);
    assert!(doc.source.is_some() && doc.cooked.is_none() && doc.read_only.is_none());
    assert!(doc.problems.iter().any(|p| p.contains("bush.clade")), "{:?}", doc.problems);
    assert_eq!(doc.prototypes[0].triangles_per_level, vec![472], "the source's structure");

    // A cooked file with no source: read-only, its numbers still shown.
    let lone = d.join("lone.clade");
    std::fs::write(&lone, &cooked).unwrap();
    let doc = Document::open(&lone, None);
    assert!(doc.source.is_none() && doc.problems.is_empty());
    assert_eq!(doc.read_only.as_deref(), Some("no source: cannot re-cook"));
    let c = doc.cooked.as_ref().unwrap();
    assert_eq!(c.freshness, Freshness::Unknown);
    assert_eq!(doc.rows(&HashSet::new())[0].detail, format!("3 placements  {} drawn  {} stored (cooked)", short(c.plant.drawn_triangles()), short(c.plant.stored_triangles())));
    // Opening the cooked file of a source opens the source's document.
    let doc = Document::open(&d.join("bush.clade"), None);
    assert_eq!(doc.path, path);
    let _ = std::fs::remove_dir_all(&d);
}

/// The bench's plants (outside the repository): beech_B and hazel_B with their cooked files, and
/// the 15 generated species, give the plan's numbers (`.agents/CLADE_PLAN.md`, "As built", M1).
///
/// `CLADE_BENCH`: the bench folder (the one holding `ab_project` and `results`).
#[test]
#[ignore = "reads plants outside the repository: CLADE_BENCH"]
fn the_bench_plants_give_the_plan_numbers() {
    let bench = PathBuf::from(std::env::var("CLADE_BENCH").expect("CLADE_BENCH"));
    let trees = bench.join("ab_project").join("assets").join("fab").join("trees");
    // (name, placements, stored, drawn, source MB)
    let scanned = [("beech_B", 743usize, 177_294u64, 52_455_966u64, "6.26 MB"), ("hazel_B", 345, 320_912, 3_644_515, "11.43 MB")];
    for (name, placements, stored, drawn, size) in scanned {
        let started = std::time::Instant::now();
        let doc = Document::open(&trees.join(name).join(format!("{name}.plantsrc")), None);
        let opened = started.elapsed();
        assert!(doc.problems.is_empty(), "{name}: {:?}", doc.problems);
        let s = doc.source.as_ref().unwrap();
        assert_eq!((s.plant.placements.len(), s.plant.stored_triangles(), s.plant.drawn_triangles()), (placements, stored, drawn), "{name}");
        assert_eq!(mb(s.info.bytes), size, "{name}");
        let c = doc.cooked.as_ref().expect("a cooked file beside it");
        // The bark split keeps every triangle: the cooked plant draws the source's at L0.
        assert_eq!(c.plant.drawn_triangles(), drawn, "{name}");
        assert_eq!(c.plant.placements.len(), placements, "{name}");
        let rows = doc.rows(&all_open(&doc));
        for r in &rows {
            let _ = doc.properties(r.node);
        }
        println!("{name}: opened in {:.2} s, {} tree rows fully open", opened.as_secs_f32(), rows.len());
        for (section, fields) in doc.stats() {
            println!("  {section}");
            for (k, v) in fields {
                println!("    {k}: {v}");
            }
        }
        if let Some(b) = doc.bounds {
            println!("  bounds: height {}, crown radius {}", length(b.height()), length(b.crown_radius()));
        }
    }
    let species = bench.join("results").join("clade_m1").join("species");
    let mut opened = 0;
    for entry in std::fs::read_dir(&species).expect("the species folder") {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("plantsrc") {
            continue;
        }
        let doc = Document::open(&path, None);
        assert!(doc.problems.is_empty(), "{}: {:?}", path.display(), doc.problems);
        let s = doc.source.as_ref().unwrap();
        assert!(!s.plant.placements.is_empty() && s.plant.drawn_triangles() > 0);
        let b = doc.bounds.unwrap();
        println!(
            "{}: {} placements, {} stored, {} drawn, {}, height {}, crown radius {}",
            path.file_stem().unwrap().to_string_lossy(),
            group(s.plant.placements.len() as u64),
            group(s.plant.stored_triangles()),
            group(s.plant.drawn_triangles()),
            mb(s.info.bytes),
            length(b.height()),
            length(b.crown_radius())
        );
        let _ = doc.rows(&all_open(&doc));
        opened += 1;
    }
    assert_eq!(opened, 15);
}

/// The reported cook writes the same file the preparer wrote before the report existed: the bench's
/// `.clade` files (cook revision 4, written by the preparer at `CLADE_BENCH`) against
/// `cook_asset` of their sources now, byte for byte.
#[test]
#[ignore = "reads plants outside the repository: CLADE_BENCH"]
fn the_cook_writes_the_bench_files_byte_for_byte() {
    let bench = PathBuf::from(std::env::var("CLADE_BENCH").expect("CLADE_BENCH"));
    let trees = bench.join("ab_project").join("assets").join("fab").join("trees");
    for name in ["hazel_B", "beech_B"] {
        let dir = trees.join(name);
        let source = std::fs::read(dir.join(format!("{name}.plantsrc"))).unwrap();
        let stored = std::fs::read(dir.join(format!("{name}.clade"))).unwrap();
        let hash = helio_clade_format::fnv1a64(&source);
        let (revision, stored_hash, options) = Clade::peek(&stored).expect("a cooked file of this version");
        assert_eq!((revision, stored_hash, options), (COOK_REVISION, hash, OPTIONS_HASH), "{name}: the stored file is the current cook's");
        let plant = PlantSource::decode(&source).unwrap();
        let started = std::time::Instant::now();
        let cooked = helio_clade_build::cook::cook_asset(&plant, hash).encode().unwrap();
        let (reported, report) = cook_asset_reported(&plant, hash, &CookOptions::DEFAULT);
        println!("{name}: cooked twice in {:.1} s; {}", started.elapsed().as_secs_f32(), report.lines(8).join("\n"));
        assert_eq!(reported.encode().unwrap(), cooked, "{name}: reported and unreported cooks agree");
        assert!(cooked == stored, "{name}: {} bytes cooked now, {} stored", cooked.len(), stored.len());
    }
}

/// The document's placements are the source's and stay editable: moving one and refreshing
/// changes the bounds, removing one changes the ranks and counts, and the cooked pieces stay.
#[test]
fn placements_are_the_sources_and_follow_an_edit() {
    let d = dir("edit");
    let src = sample();
    let bytes = src.encode().unwrap();
    let path = d.join("bush.plantsrc");
    std::fs::write(&path, &bytes).unwrap();
    let (plant, _) = cook_asset_reported(&src, helio_clade_format::fnv1a64(&bytes), &CookOptions::DEFAULT);
    std::fs::write(d.join("bush.clade"), plant.encode().unwrap()).unwrap();
    let mut doc = Document::open(&path, None);
    let before = doc.bounds.unwrap();
    let s = doc.source.as_mut().unwrap();
    s.plant.placements[1].transform[0][3] = 10.0;
    s.plant.placements.remove(2);
    doc.refresh();
    let after = doc.bounds.unwrap();
    assert!((after.max[0] - 10.5).abs() < 1e-4 && after.max[0] > before.max[0], "{after:?}");
    assert_eq!(doc.rank_base, vec![0, 3]);
    assert_eq!(doc.prototypes[0].placements, 2);
    assert_eq!((doc.prototypes[0].tubes, doc.prototypes[0].leaves), (1, 2), "the cooked pieces stay");
    assert_eq!(doc.rows(&all_open(&doc)).iter().filter(|r| matches!(r.node, Node::Placement(_))).count(), 2);
    let _ = std::fs::remove_dir_all(&d);
}

/// Writes `<name>.cladereport` beside the cooked file of each plant in a project folder
/// (`CLADE_UI_PROJECT`, `assets/fab/trees/<name>/`), by the same cook the preparer runs: the
/// "with report" state of the editor, until the preparer writes the sidecar itself.
#[test]
#[ignore = "writes beside plants outside the repository: CLADE_UI_PROJECT"]
fn write_report_sidecars_for_a_project_folder() {
    use helio_clade_build::report::{ReportStamp, REPORT_EXTENSION};
    let Ok(root) = std::env::var("CLADE_UI_PROJECT") else { return };
    for name in ["hazel_B", "beech_B"] {
        let dir = PathBuf::from(&root).join("assets/fab/trees").join(name);
        let bytes = std::fs::read(dir.join(format!("{name}.plantsrc"))).unwrap();
        let stored = std::fs::read(dir.join(format!("{name}.clade"))).unwrap();
        let (plant, report) = cook_asset_reported(&PlantSource::decode(&bytes).unwrap(), helio_clade_format::fnv1a64(&bytes), &CookOptions::DEFAULT);
        let stamp = ReportStamp::of(&plant);
        assert_eq!(ReportStamp::peek(&stored), Some(stamp), "{name}: the stored .clade is of this cook");
        let sidecar = report.encode(stamp);
        println!("{name}: {} pieces, {} bytes", report.pieces.len(), sidecar.len());
        std::fs::write(dir.join(format!("{name}.{REPORT_EXTENSION}")), sidecar).unwrap();
    }
}

/// The tree's filter finds rows in nodes that are closed, and paths show relative to the project.
#[test]
fn the_filter_searches_every_node_and_paths_show_relative() {
    let d = dir("filter");
    let src = sample();
    let bytes = src.encode().unwrap();
    let path = d.join("assets").join("bush.plantsrc");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, &bytes).unwrap();
    let (plant, _) = cook_asset_reported(&src, helio_clade_format::fnv1a64(&bytes), &CookOptions::DEFAULT);
    std::fs::write(d.join("assets").join("bush.clade"), plant.encode().unwrap()).unwrap();
    let doc = Document::open(&path, Some(&d));
    assert_eq!(doc.shown(&path), "assets/bush.plantsrc");
    assert!(doc.shown(Path::new("C:/elsewhere/deep/er/file.clade")).ends_with("deep/er/file.clade"));
    // Nothing is open, yet "mirrored" finds the mirrored placement and a level row is found by its triangles.
    let found = doc.rows_matching("mirrored");
    assert_eq!(found.len(), 1);
    assert_eq!((found[0].node, found[0].depth), (Node::Placement(2), 0));
    assert!(doc.rows_matching("L1 ").iter().any(|r| matches!(r.node, Node::Level { .. })));
    assert!(doc.rows_matching("no such thing").is_empty());
    // Properties come in sections, each with fields.
    let props = doc.properties(Node::Plant);
    assert_eq!(props[0].0, SECTION);
    assert!(props.iter().filter(|(k, _)| k == SECTION).count() >= 3);
    assert!(doc.chip().contains("current"), "{}", doc.chip());
    assert!(doc.status(Node::Placement(1)).contains("placement #1"));
    let _ = std::fs::remove_dir_all(&d);
}

/// The Levels panel's numbers are the decision piece by piece: the whole plant's totals are the
/// sum of every piece's `why`, nearer draws no fewer triangles than farther, and the thinning
/// removes pieces only where the pieces are small on screen.
#[test]
fn the_levels_at_a_distance_are_the_decision_piece_by_piece() {
    use crate::distance::{summarise, why, View};
    use helio_clade_format::thinning::Tuning;
    let d = dir("levels");
    let src = sample();
    let bytes = src.encode().unwrap();
    let path = d.join("bush.plantsrc");
    std::fs::write(&path, &bytes).unwrap();
    let (plant, _) = cook_asset_reported(&src, helio_clade_format::fnv1a64(&bytes), &CookOptions::DEFAULT);
    std::fs::write(d.join("bush.clade"), plant.encode().unwrap()).unwrap();
    let doc = Document::open(&path, None);
    let t = Tuning::DEFAULT;
    let at = |distance: f32| View { distance, ..View::default() };
    let near = summarise(&doc, &at(2.0), &t).unwrap();
    let far = summarise(&doc, &at(2000.0), &t).unwrap();
    assert_eq!((near.placements, near.pieces), (3, 9));
    assert!(near.triangles >= far.triangles, "{near:?} {far:?}");
    assert!(far.triangles < near.full_triangles);
    for s in [&near, &far] {
        assert_eq!(s.per_level.iter().map(|l| l.0).sum::<u64>(), s.drawn);
        assert_eq!(s.per_level.iter().map(|l| l.1).sum::<u64>(), s.triangles);
        assert_eq!(s.thinned() + s.drawn, s.pieces);
    }
    // The sum of the pieces' own decisions is the totals.
    for distance in [2.0f32, 20.0, 200.0] {
        let s = summarise(&doc, &at(distance), &t).unwrap();
        let (mut drawn, mut tris) = (0u64, 0u64);
        for placement in 0..3 {
            for piece in 0..3 {
                let w = why(&doc, &at(distance), &t, placement, piece).unwrap();
                assert!(w.lines.iter().any(|(k, _)| k == "Drawn"));
                if w.decision.scale > 0.0 {
                    drawn += 1;
                    let chain = &doc.cooked.as_ref().unwrap().plant.meshes[doc.cooked.as_ref().unwrap().plant.prototypes[0].pieces[piece].mesh as usize].levels;
                    tris += chain[w.decision.level as usize].triangles.len() as u64;
                }
            }
        }
        assert_eq!((drawn, tris), (s.drawn, s.triangles), "at {distance} m");
    }
    assert!(why(&doc, &at(20.0), &t, 9, 0).is_none() && why(&doc, &at(20.0), &t, 0, 9).is_none());
    assert_eq!(doc.explain_target(Node::Placement(2)), Some((2, 0)));
    assert_eq!(doc.explain_target(Node::Piece { prototype: 0, mesh: 1 }), Some((0, 1)));
    assert_eq!(doc.explain_target(Node::Materials), None);
    let _ = std::fs::remove_dir_all(&d);
}

/// The tree is a uniform list over a flat row vector, so what must scale is building that vector:
/// 100,000 placements (a forest's worth, far past beech_B's 743) build, search and refresh in well
/// under a second each, and the explain target and the summary stay exact.
#[test]
fn a_hundred_thousand_placements_build_their_rows_quickly() {
    let d = dir("stress");
    let src = sample();
    let bytes = src.encode().unwrap();
    let path = d.join("bush.plantsrc");
    std::fs::write(&path, &bytes).unwrap();
    let (plant, _) = cook_asset_reported(&src, helio_clade_format::fnv1a64(&bytes), &CookOptions::DEFAULT);
    std::fs::write(d.join("bush.clade"), plant.encode().unwrap()).unwrap();
    let mut doc = Document::open(&path, None);
    let base = doc.source.as_ref().unwrap().plant.placements[0];
    let s = doc.source.as_mut().unwrap();
    s.plant.placements = (0..100_000u32)
        .map(|i| {
            let mut p = base;
            p.transform[0][3] = (i % 400) as f32;
            p.transform[2][3] = (i / 400) as f32;
            p
        })
        .collect();
    let t = std::time::Instant::now();
    doc.refresh();
    let refresh = t.elapsed();
    let open = all_open(&doc);
    let t = std::time::Instant::now();
    let rows = doc.rows(&open);
    let build = t.elapsed();
    let t = std::time::Instant::now();
    let found = doc.rows_matching("#99999");
    let search = t.elapsed();
    eprintln!("100k placements: refresh {refresh:?}, rows {} in {build:?}, search {} in {search:?}", rows.len(), found.len());
    assert!(rows.len() >= 100_000 && !found.is_empty());
    for (what, took) in [("refresh", refresh), ("rows", build), ("search", search)] {
        assert!(took < std::time::Duration::from_millis(1500), "{what} took {took:?}");
    }
    assert!(doc.status(Node::Plant).contains("100,000"), "{}", doc.status(Node::Plant));
    let _ = std::fs::remove_dir_all(&d);
}
