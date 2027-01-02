#![cfg_attr(test, expect(clippy::disallowed_methods))]

use super::*;
use helio_clade_build::cook::{CookOptions, cook_asset_reported};
use helio_clade_format::source::{
    IDENTITY, MaterialRole, Piece, Placement, Prototype, SourceMesh, SourceVertex,
};

/// A small plant: a bark tube and a fine leaf in one prototype, placed three times (one mirrored).
pub(crate) fn sample() -> PlantSource {
    let mut leaf = SourceMesh::default();
    let n = 10u32;
    for y in 0..=n {
        for x in 0..=n {
            let (u, v) = (x as f32 / n as f32, y as f32 / n as f32);
            // A tapered, curved outline, so a coarser level loses area and is grown back.
            let width = 0.05 * (0.3 + 0.7 * (std::f32::consts::PI * v).sin());
            leaf.vertices.push(SourceVertex {
                position: [width * (u - 0.5), 0.08 * v, 0.003 * (u * 5.0).sin()],
                normal: [0.0, 0.0, 1.0],
                uv: [u, v],
            });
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
            tube.vertices.push(SourceVertex {
                position: [0.5 * s as f32 / segs as f32, 0.01 * t.cos(), 0.01 * t.sin()],
                normal: [0.0, t.cos(), t.sin()],
                uv: [0.0; 2],
            });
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
    let shift = |x: f32| {
        [
            [1.0, 0.0, 0.0, x],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    };
    let mirror = [
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 2.0],
        [0.0, 0.0, 1.0, 0.0],
    ];
    PlantSource {
        materials: vec![
            SourceMaterial {
                name: "bark".into(),
                role: MaterialRole::Solid,
                albedo: "bark.png".into(),
                base_color: [0.4; 3],
                alpha_cutoff: None,
                two_sided: false,
                opacity: None,
            },
            SourceMaterial {
                name: "leaf".into(),
                role: MaterialRole::Foliage,
                albedo: "leaf.png".into(),
                base_color: [0.2, 0.5, 0.1],
                alpha_cutoff: Some(0.5),
                two_sided: true,
                opacity: None,
            },
        ],
        meshes: vec![tube, leaf],
        prototypes: vec![Prototype {
            pieces: vec![
                Piece {
                    mesh: 0,
                    transform: IDENTITY,
                },
                Piece {
                    mesh: 1,
                    transform: shift(0.2),
                },
                Piece {
                    mesh: 1,
                    transform: shift(0.4),
                },
            ],
        }],
        placements: vec![
            Placement {
                prototype: 0,
                transform: IDENTITY,
            },
            Placement {
                prototype: 0,
                transform: shift(3.0),
            },
            Placement {
                prototype: 0,
                transform: mirror,
            },
        ],
    }
}

pub(crate) fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("clade_editor_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A source with its current cooked file beside it: the numbers come from the files.
#[test]
fn a_cooked_plant_opens_with_its_numbers() {
    let d = dir("cooked");
    let src = sample();
    let bytes = src.encode().unwrap();
    let path = d.join("bush.plantsrc");
    std::fs::write(&path, &bytes).unwrap();
    std::fs::write(d.join("leaf.png"), b"x").unwrap();
    let (plant, _) = cook_asset_reported(
        &src,
        helio_clade_format::fnv1a64(&bytes),
        &CookOptions::DEFAULT,
    );
    std::fs::write(d.join("bush.clade"), plant.encode().unwrap()).unwrap();

    let doc = Document::open(&path, None);
    assert!(doc.problems.is_empty(), "{:?}", doc.problems);
    assert!(doc.read_only.is_none());
    let s = doc.source.as_ref().unwrap();
    assert_eq!(
        (
            s.plant.placements.len(),
            s.plant.stored_triangles(),
            s.plant.drawn_triangles()
        ),
        (3, 72 + 200, 3 * (72 + 400))
    );
    assert_eq!(s.info.bytes, bytes.len() as u64);
    let c = doc.cooked.as_ref().unwrap();
    assert_eq!(c.freshness, Freshness::Current);
    assert_eq!(
        c.pieces.iter().map(|p| p.kind).collect::<Vec<_>>(),
        vec![PieceKind::Tube, PieceKind::Leaf]
    );
    assert!(doc.composed.is_none());
    assert_eq!(doc.albedo_found, vec![false, true]);
    assert_eq!(doc.rank_base, vec![0, 3, 6]);
    let p = &doc.prototypes[0];
    assert_eq!((p.pieces, p.placements, p.tubes, p.leaves), (3, 3, 1, 2));
    assert_eq!(p.meshes, vec![(0, 1), (1, 2)]);
    assert_eq!(p.triangles_per_level[0], 472);
    let b = doc.bounds.unwrap();
    // The box holds every level, and a simplified one may stand a little outside the full one.
    assert!(
        (b.min[0] + 0.5).abs() < 0.02 && (b.max[0] - 3.5).abs() < 0.02,
        "{b:?}"
    );
    // The mirrored placement's leaf reaches y 2.08, the tube's underside y -0.01.
    assert!((b.height() - 2.09).abs() < 0.02, "{b:?}");
    assert!(doc.chip().contains("current"), "{}", doc.chip());
    let _ = std::fs::remove_dir_all(&d);
}

/// The cook report beside the `.clade` opens with it when it is of that cook, and never when it
/// is of another cook or damaged.
#[test]
fn the_cook_report_sidecar_opens_only_with_its_own_cook() {
    use helio_clade_build::report::{REPORT_EXTENSION, ReportStamp};
    let d = dir("report");
    let src = sample();
    let bytes = src.encode().unwrap();
    let path = d.join("bush.plantsrc");
    std::fs::write(&path, &bytes).unwrap();
    let (plant, report) = cook_asset_reported(
        &src,
        helio_clade_format::fnv1a64(&bytes),
        &CookOptions::DEFAULT,
    );
    std::fs::write(d.join("bush.clade"), plant.encode().unwrap()).unwrap();
    let sidecar = d.join("bush").with_extension(REPORT_EXTENSION);

    let doc = Document::open(&path, None);
    assert!(doc.report.is_none());
    assert!(
        doc.report_note
            .as_deref()
            .is_some_and(|n| n.contains("older cook")),
        "{:?}",
        doc.report_note
    );

    std::fs::write(&sidecar, report.encode(ReportStamp::of(&plant))).unwrap();
    let doc = Document::open(&path, None);
    assert_eq!(doc.report.as_ref(), Some(&report));
    assert!(doc.report_note.is_none() && doc.problems.is_empty());

    let other = ReportStamp {
        source_hash: 1,
        ..ReportStamp::of(&plant)
    };
    std::fs::write(&sidecar, report.encode(other)).unwrap();
    let doc = Document::open(&path, None);
    assert!(doc.report.is_none());
    assert!(
        doc.report_note
            .as_deref()
            .is_some_and(|n| n.contains("another cook")),
        "{:?}",
        doc.report_note
    );

    std::fs::write(&sidecar, b"CLRP damaged").unwrap();
    let doc = Document::open(&path, None);
    assert!(doc.report.is_none() && doc.report_note.is_some());
    assert!(doc.cooked.is_some(), "a bad report never costs the plant");
    let _ = std::fs::remove_dir_all(&d);
}

/// A plant cooked over its edit layer reads as current, and as stale once the layer changes.
#[test]
fn the_edit_layer_is_part_of_what_is_current() {
    use helio_clade_build::cook::cook_layered;
    use helio_clade_build::layer::{EXTENSION, Layer, MaterialOverride, Role, encode};
    let d = dir("layered");
    let src = sample();
    let bytes = src.encode().unwrap();
    let path = d.join("bush.plantsrc");
    std::fs::write(&path, &bytes).unwrap();
    let layer = |role| Layer {
        materials: vec![MaterialOverride {
            material: 1,
            role: Some(role),
            ..Default::default()
        }],
        ..Layer::default()
    };
    let write =
        |l: &Layer| std::fs::write(path.with_extension(EXTENSION), encode(l).unwrap()).unwrap();
    write(&layer(Role::Solid));
    let (plant, _, _) = cook_layered(
        &src,
        helio_clade_format::fnv1a64(&bytes),
        &layer(Role::Solid),
        &CookOptions::DEFAULT,
    );
    std::fs::write(d.join("bush.clade"), plant.encode().unwrap()).unwrap();
    assert_eq!(
        Document::open(&path, None).cooked.unwrap().freshness,
        Freshness::Current
    );
    write(&layer(Role::Foliage));
    assert_eq!(
        Document::open(&path, None).cooked.unwrap().freshness,
        Freshness::Stale
    );
    std::fs::write(path.with_extension(EXTENSION), b"not a layer").unwrap();
    let doc = Document::open(&path, None);
    assert_eq!(doc.cooked.as_ref().unwrap().freshness, Freshness::Stale);
    assert!(
        doc.problems.iter().any(|p| p.contains("bush.plantedit")),
        "{:?}",
        doc.problems
    );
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
    let (plant, _) = cook_asset_reported(
        &src,
        helio_clade_format::fnv1a64(&bytes),
        &CookOptions::DEFAULT,
    );
    let cooked = plant.encode().unwrap();
    let mut flipped = bytes.clone();
    flipped[100] ^= 0x40;
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("flipped", flipped),
        ("truncated", bytes[..bytes.len() / 2].to_vec()),
        ("empty", Vec::new()),
        (
            "foreign",
            b"not a plant at all, just some text that is long enough".to_vec(),
        ),
        ("cooked_bytes_as_source", cooked.clone()),
    ];
    for (tag, body) in cases {
        let path = d.join(format!("{tag}.plantsrc"));
        std::fs::write(&path, &body).unwrap();
        let doc = Document::open(&path, None);
        assert!(doc.source.is_none(), "{tag}");
        assert!(!doc.problems.is_empty(), "{tag}");
        assert!(
            doc.read_only
                .as_deref()
                .is_some_and(|r| r.contains("cannot re-cook")),
            "{tag}: {:?}",
            doc.read_only
        );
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
    assert!(
        doc.problems.iter().any(|p| p.contains("bush.clade")),
        "{:?}",
        doc.problems
    );
    assert_eq!(
        doc.prototypes[0].triangles_per_level,
        vec![472],
        "the source's structure"
    );

    // A cooked file with no source: read-only, its numbers still shown.
    let lone = d.join("lone.clade");
    std::fs::write(&lone, &cooked).unwrap();
    let doc = Document::open(&lone, None);
    assert!(doc.source.is_none() && doc.problems.is_empty());
    assert_eq!(doc.read_only.as_deref(), Some("no source: cannot re-cook"));
    let c = doc.cooked.as_ref().unwrap();
    assert_eq!(c.freshness, Freshness::Unknown);
    // Opening the cooked file of a source opens the source's document.
    let doc = Document::open(&d.join("bush.clade"), None);
    assert_eq!(doc.path, path);
    let _ = std::fs::remove_dir_all(&d);
}

/// The bench's plants (outside the repository): beech_B and hazel_B with their cooked files, and
/// the 15 generated species, give the plan's numbers (`docs/public/docs/engine-dev/geometry/clade.md`, "As built", M1).
///
/// `CLADE_BENCH`: the bench folder (the one holding `ab_project` and `results`).
#[test]
#[ignore = "reads plants outside the repository: CLADE_BENCH"]
fn the_bench_plants_give_the_plan_numbers() {
    let bench = PathBuf::from(std::env::var("CLADE_BENCH").expect("CLADE_BENCH"));
    let trees = bench
        .join("ab_project")
        .join("assets")
        .join("fab")
        .join("trees");
    // (name, placements, stored, drawn)
    let scanned = [
        ("beech_B", 743usize, 177_294u64, 52_455_966u64),
        ("hazel_B", 345, 320_912, 3_644_515),
    ];
    for (name, placements, stored, drawn) in scanned {
        let started = std::time::Instant::now();
        let doc = Document::open(&trees.join(name).join(format!("{name}.plantsrc")), None);
        let opened = started.elapsed();
        assert!(doc.problems.is_empty(), "{name}: {:?}", doc.problems);
        let s = doc.source.as_ref().unwrap();
        assert_eq!(
            (
                s.plant.placements.len(),
                s.plant.stored_triangles(),
                s.plant.drawn_triangles()
            ),
            (placements, stored, drawn),
            "{name}"
        );
        let c = doc.cooked.as_ref().expect("a cooked file beside it");
        // The bark split keeps every triangle: the cooked plant draws the source's at L0.
        assert_eq!(c.plant.drawn_triangles(), drawn, "{name}");
        assert_eq!(c.plant.placements.len(), placements, "{name}");
        println!("{name}: opened in {:.2} s", opened.as_secs_f32());
        if let Some(b) = doc.bounds {
            println!(
                "  bounds: height {:.2} m, crown radius {:.2} m",
                b.height(),
                b.crown_radius()
            );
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
        assert!(
            doc.problems.is_empty(),
            "{}: {:?}",
            path.display(),
            doc.problems
        );
        let s = doc.source.as_ref().unwrap();
        assert!(!s.plant.placements.is_empty() && s.plant.drawn_triangles() > 0);
        let b = doc.bounds.unwrap();
        println!(
            "{}: {} placements, {} stored, {} drawn, {} bytes, height {:.2} m, crown radius {:.2} m",
            path.file_stem().unwrap().to_string_lossy(),
            group(s.plant.placements.len() as u64),
            group(s.plant.stored_triangles()),
            group(s.plant.drawn_triangles()),
            group(s.info.bytes),
            b.height(),
            b.crown_radius()
        );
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
    let trees = bench
        .join("ab_project")
        .join("assets")
        .join("fab")
        .join("trees");
    for name in ["hazel_B", "beech_B"] {
        let dir = trees.join(name);
        let source = std::fs::read(dir.join(format!("{name}.plantsrc"))).unwrap();
        let stored = std::fs::read(dir.join(format!("{name}.clade"))).unwrap();
        let hash = helio_clade_format::fnv1a64(&source);
        let (revision, stored_hash, options) =
            Clade::peek(&stored).expect("a cooked file of this version");
        assert_eq!(
            (revision, stored_hash, options),
            (COOK_REVISION, hash, OPTIONS_HASH),
            "{name}: the stored file is the current cook's"
        );
        let plant = PlantSource::decode(&source).unwrap();
        let started = std::time::Instant::now();
        let cooked = helio_clade_build::cook::cook_asset(&plant, hash)
            .encode()
            .unwrap();
        let (reported, report) = cook_asset_reported(&plant, hash, &CookOptions::DEFAULT);
        println!(
            "{name}: cooked twice in {:.1} s; {}",
            started.elapsed().as_secs_f32(),
            report.lines(8).join("\n")
        );
        assert_eq!(
            reported.encode().unwrap(),
            cooked,
            "{name}: reported and unreported cooks agree"
        );
        assert!(
            cooked == stored,
            "{name}: {} bytes cooked now, {} stored",
            cooked.len(),
            stored.len()
        );
    }
}

/// Writes `<name>.cladereport` beside the cooked file of each plant in a project folder
/// (`CLADE_UI_PROJECT`, `assets/fab/trees/<name>/`), by the same cook the preparer runs: the
/// "with report" state of the editor, until the preparer writes the sidecar itself.
#[test]
#[ignore = "writes beside plants outside the repository: CLADE_UI_PROJECT"]
fn write_report_sidecars_for_a_project_folder() {
    use helio_clade_build::report::{REPORT_EXTENSION, ReportStamp};
    let Ok(root) = std::env::var("CLADE_UI_PROJECT") else {
        return;
    };
    for name in ["hazel_B", "beech_B"] {
        let dir = PathBuf::from(&root).join("assets/fab/trees").join(name);
        let bytes = std::fs::read(dir.join(format!("{name}.plantsrc"))).unwrap();
        let stored = std::fs::read(dir.join(format!("{name}.clade"))).unwrap();
        let (plant, report) = cook_asset_reported(
            &PlantSource::decode(&bytes).unwrap(),
            helio_clade_format::fnv1a64(&bytes),
            &CookOptions::DEFAULT,
        );
        let stamp = ReportStamp::of(&plant);
        assert_eq!(
            ReportStamp::peek(&stored),
            Some(stamp),
            "{name}: the stored .clade is of this cook"
        );
        let sidecar = report.encode(stamp);
        println!(
            "{name}: {} pieces, {} bytes",
            report.pieces.len(),
            sidecar.len()
        );
        std::fs::write(dir.join(format!("{name}.{REPORT_EXTENSION}")), sidecar).unwrap();
    }
}

/// The numbers at a distance are the decision piece by piece: the whole plant's totals are the
/// sum of every piece's `why`, nearer draws no fewer triangles than farther, and the thinning
/// removes pieces only where the pieces are small on screen.
#[test]
fn the_levels_at_a_distance_are_the_decision_piece_by_piece() {
    use crate::distance::{View, summarise, why};
    use helio_clade_format::thinning::Tuning;
    let d = dir("levels");
    let src = sample();
    let bytes = src.encode().unwrap();
    let path = d.join("bush.plantsrc");
    std::fs::write(&path, &bytes).unwrap();
    let (plant, _) = cook_asset_reported(
        &src,
        helio_clade_format::fnv1a64(&bytes),
        &CookOptions::DEFAULT,
    );
    std::fs::write(d.join("bush.clade"), plant.encode().unwrap()).unwrap();
    let doc = Document::open(&path, None);
    let t = Tuning::DEFAULT;
    let at = |distance: f32| View {
        distance,
        ..View::default()
    };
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
                    let chain = &doc.cooked.as_ref().unwrap().plant.meshes[doc
                        .cooked
                        .as_ref()
                        .unwrap()
                        .plant
                        .prototypes[0]
                        .pieces[piece]
                        .mesh
                        as usize]
                        .levels;
                    tris += chain[w.decision.level as usize].triangles.len() as u64;
                }
            }
        }
        assert_eq!((drawn, tris), (s.drawn, s.triangles), "at {distance} m");
    }
    assert!(why(&doc, &at(20.0), &t, 9, 0).is_none() && why(&doc, &at(20.0), &t, 0, 9).is_none());
    let _ = std::fs::remove_dir_all(&d);
}
