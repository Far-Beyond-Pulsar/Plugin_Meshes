#![cfg_attr(test, expect(clippy::disallowed_methods))]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::*;
use crate::distance::{View, summarise};
use crate::document::tests::{dir, sample};
use crate::original::Original as Mesh;
use helio_clade_build::cook::cook_asset;
use helio_clade_build::raster::Still;
use helio_clade_format::source::{IDENTITY, Piece as Placed, Placement, PlantSource, Prototype};
use helio_clade_format::thinning::Tuning;
use helio_mesh_api::{MeshUpload, PackedVertex};
use meshes_component::mesh_cache::{
    MeshAssetUpload, MeshLocalBounds, MeshMaterialSlot, MeshSection, encode_asset,
};

/// A trunk 4 m high (the sample's tube, stood up) with the sample's leafy twig placed on it three times.
fn tree() -> PlantSource {
    let mut src = sample();
    let up = [
        [0.0, -8.0, 0.0, 0.0],
        [8.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 8.0, 0.0],
    ];
    src.prototypes.insert(
        0,
        Prototype {
            pieces: vec![Placed {
                mesh: 0,
                transform: up,
            }],
        },
    );
    let at = |y: f32, side: f32| {
        [
            [side, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, y],
            [0.0, 0.0, 1.0, 0.0],
        ]
    };
    src.placements = vec![
        Placement {
            prototype: 0,
            transform: IDENTITY,
        },
        Placement {
            prototype: 1,
            transform: at(2.0, 1.0),
        },
        Placement {
            prototype: 1,
            transform: at(3.0, 1.0),
        },
        Placement {
            prototype: 1,
            transform: at(2.5, -1.0),
        },
    ];
    src
}

/// Every triangle of `src` written out as a `.mesh`, a section a material.
fn flat(src: &PlantSource) -> Vec<u8> {
    use helio_clade_build::source::{Shape, plant};
    let plant = plant(src, Shape::Pieces, Vec::new());
    let mut geometry = MeshUpload {
        vertices: Vec::new(),
        indices: Vec::new(),
    };
    let mut sections = Vec::new();
    for material in 0..src.materials.len() as u32 {
        let first_index = geometry.indices.len() as u32;
        for pl in &plant.placements {
            let proto = &plant.protos[pl.proto as usize];
            for (t, _) in proto
                .tris
                .iter()
                .zip(&proto.tri_material)
                .filter(|(_, m)| **m == material)
            {
                for &i in t {
                    let v = proto.verts[i as usize];
                    let p = std::array::from_fn(|r| {
                        (0..3).map(|c| pl.m[r][c] * v.p[c]).sum::<f32>() + pl.m[r][3]
                    });
                    geometry.indices.push(geometry.vertices.len() as u32);
                    geometry.vertices.push(PackedVertex::from_components(
                        p,
                        v.n,
                        v.uv,
                        [1.0, 0.0, 0.0],
                        1.0,
                    ));
                }
            }
        }
        sections.push(MeshSection {
            first_index,
            index_count: geometry.indices.len() as u32 - first_index,
            material_slot: material,
        });
    }
    let bounds = MeshLocalBounds::from_geometry(&geometry).unwrap();
    let material_slots = src
        .materials
        .iter()
        .map(|m| MeshMaterialSlot {
            name: m.name.clone(),
            ..Default::default()
        })
        .collect();
    encode_asset(
        &MeshAssetUpload {
            geometry,
            sections,
            material_slots,
            bounds,
            settings: Default::default(),
        },
        1,
    )
}

/// `src` in a folder of its own, with its cook and its original when asked.
fn on_disk(tag: &str, src: &PlantSource, cooked: bool, original: bool) -> (PathBuf, Document) {
    let d = dir(tag);
    let bytes = src.encode().unwrap();
    std::fs::write(d.join("tree.plantsrc"), &bytes).unwrap();
    if cooked {
        std::fs::write(
            d.join("tree.clade"),
            cook_asset(src, helio_clade_format::fnv1a64(&bytes))
                .encode()
                .unwrap(),
        )
        .unwrap();
    }
    if original {
        std::fs::write(d.join("tree.mesh"), flat(src)).unwrap();
    }
    let doc = Document::open(&d.join("tree.plantsrc"), Some(&d));
    (d, doc)
}

#[test]
fn a_small_tree_has_its_blocks_pieces_and_counts() {
    let src = tree();
    let (d, doc) = on_disk("model", &src, true, true);
    let model = build(&doc).unwrap();
    assert_eq!(model.name, "tree");
    let names: Vec<_> = model
        .blocks
        .iter()
        .map(|b| (b.name.as_str(), b.prototype, b.copies, b.placed, b.leaves))
        .collect();
    assert_eq!(
        names,
        [
            ("Leafy branch A", 1, 3, 3, 2),
            ("Trunk and limbs", 0, 1, 1, 0)
        ]
    );
    assert!(
        (model.blocks[1].size - 4.0).abs() < 0.02 && (model.blocks[0].size - 0.5).abs() < 0.02,
        "{:?}",
        model.blocks
    );
    // The leaf first; the tube belongs to the first block that places it and is listed by both.
    let leaf = &model.pieces[model.blocks[0].pieces[0]];
    assert_eq!(
        (leaf.name.as_str(), leaf.leaf, leaf.copies, leaf.mesh),
        ("Leaf 1", true, 6, 1)
    );
    assert!((leaf.size - 0.08).abs() < 1e-3, "{}", leaf.size);
    let twig = &model.pieces[model.blocks[0].pieces[1]];
    assert_eq!(
        (twig.name.as_str(), twig.leaf, twig.copies),
        ("Twig 1", false, 4)
    );
    assert_eq!(model.blocks[1].pieces, vec![model.blocks[0].pieces[1]]);

    for levels in model
        .blocks
        .iter()
        .map(|b| &b.levels)
        .chain(model.pieces.iter().map(|p| &p.levels))
    {
        assert_eq!(levels[0].used_from, 0.0);
        assert!(
            levels
                .windows(2)
                .all(|w| w[1].triangles <= w[0].triangles && w[1].used_from >= w[0].used_from),
            "{levels:?}"
        );
    }
    let whole: u64 = model
        .blocks
        .iter()
        .map(|b| b.levels[0].triangles * u64::from(b.copies))
        .sum();
    assert_eq!(whole, src.drawn_triangles());
    assert_eq!(model.original.as_ref().unwrap().triangles, whole);

    // The same totals as the "why this level" twin gives at the same camera.
    for (at, distance) in model.at.iter().zip(DISTANCES) {
        let view = View {
            distance,
            height_px: 1440.0,
            fov_degrees: 60.0,
            ..View::default()
        };
        let s = summarise(&doc, &view, &Tuning::DEFAULT).unwrap();
        assert_eq!(at.total(), s.triangles, "at {distance} m");
        assert_eq!(at.leaves, [6, 0]);
        assert!(at.leaves_drawn[0] <= 6);
    }
    assert!(model.at[3].total() < model.at[0].total());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_built_tree_is_counted_and_drawn_as_the_renderer_draws_it() {
    let src = tree();
    let (d, _) = on_disk("composed", &src, true, true);
    let cooked =
        helio_clade_format::cooked::Clade::decode(&std::fs::read(d.join("tree.clade")).unwrap())
            .unwrap();
    let (composed, _) = meshes_component::clade_vg_cook::cook(&cooked).unwrap();
    std::fs::write(d.join("tree.cladevg"), composed.encode()).unwrap();
    let doc = Document::open(&d.join("tree.plantsrc"), Some(&d));
    assert_eq!(
        doc.composed.as_ref().map(|c| c.freshness),
        Some(Freshness::Current)
    );
    let (model, drawn) = (build(&doc).unwrap(), Drawn::of(&doc).unwrap());

    // Full detail is the source's own, and each level is lighter and used from farther.
    for b in &model.blocks {
        assert!(
            b.levels[0].used_from == 0.0
                && b.levels
                    .windows(2)
                    .all(|w| w[1].triangles < w[0].triangles && w[1].used_from > w[0].used_from),
            "{:?}",
            b.levels
        );
        for (n, level) in b.levels.iter().enumerate() {
            let part = drawn.block(b.prototype, n as u32).unwrap();
            assert_eq!(part.protos[0].tris.len() as u64, level.triangles);
        }
    }
    let whole: u64 = model
        .blocks
        .iter()
        .map(|b| b.levels[0].triangles * u64::from(b.copies))
        .sum();
    assert_eq!(whole, src.drawn_triangles());
    // What is counted is what is drawn.
    for (at, distance) in model.at.iter().zip(DISTANCES) {
        let plant = drawn.plant(distance);
        assert_eq!(
            at.total(),
            plant
                .placements
                .iter()
                .map(|p| plant.protos[p.proto as usize].tris.len() as u64)
                .sum::<u64>(),
            "at {distance} m"
        );
        assert!(at.total() > 0 && at.total() <= whole);
        // A branch without leaves of its own is merged.
        assert!(
            at.whole.is_some() || at.merged[0] > 0 || at.leaves_drawn[0] > 0,
            "at {distance} m"
        );
    }
    // From close up it is the tree: the same place and size as the pieces whole.
    let near = drawn.plant(1.0);
    let ((a, ra), (b, rb)) = (
        near.sphere(),
        helio_clade_build::source::plant(
            &src,
            helio_clade_build::source::Shape::Pieces,
            Vec::new(),
        )
        .sphere(),
    );
    assert!(
        (0..3).all(|k| (a[k] - b[k]).abs() < 0.02) && (ra - rb).abs() < 0.03,
        "{a:?} {ra} against {b:?} {rb}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_level_is_used_from_the_distance_the_rule_first_takes_it() {
    // One leaf, thirty times as large, its middle at the height the plant is looked at from.
    let (scale, eye) = (30.0, 1.7);
    let mut src = sample();
    src.prototypes = vec![Prototype {
        pieces: vec![Placed {
            mesh: 1,
            transform: IDENTITY,
        }],
    }];
    src.placements = vec![Placement {
        prototype: 0,
        transform: [
            [scale, 0.0, 0.0, 0.0],
            [0.0, scale, 0.0, eye - 0.04 * scale],
            [0.0, 0.0, scale, 0.0],
        ],
    }];
    let (d, doc) = on_disk("used_from", &src, true, false);
    let model = build(&doc).unwrap();
    let drawn = Drawn::of(&doc).unwrap();
    let leaf = &model.pieces[0];
    let from = leaf
        .levels
        .get(1)
        .expect("the leaf has coarser levels")
        .used_from;
    // The rule measures to the near side of the sphere around the piece.
    let near = doc.cooked.as_ref().unwrap().plant.meshes[leaf.mesh as usize].radius * scale;
    let level = |distance: f32| drawn.at(distance)[0].2.rep;
    assert!(from > 5.0, "{:?}", leaf.levels);
    assert_eq!(level(near + from * 0.98), 0, "used from {from} m");
    assert!(level(near + from * 1.02) >= 1, "used from {from} m");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn without_a_cook_the_plant_is_whole_at_every_distance_and_says_so() {
    let src = tree();
    let (d, doc) = on_disk("uncooked", &src, false, false);
    let model = build(&doc).unwrap();
    assert!(
        model
            .at
            .iter()
            .all(|a| a.total() == src.drawn_triangles() && a.leaves == a.leaves_drawn)
    );
    assert!(model.blocks.iter().all(|b| b.levels.len() == 1));
    assert_eq!(model.original, None);
    assert_eq!(
        model
            .concerns
            .iter()
            .map(|c| c.title.as_str())
            .collect::<Vec<_>>(),
        ["Not built yet"]
    );
    assert_eq!(measure(&model, &doc).matches, [None; 4]);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_plant_is_measured_against_its_original_and_its_problems_are_named() {
    let src = tree();
    let (d, doc) = on_disk("measured", &src, true, true);
    let model = measure(&build(&doc).unwrap(), &doc);
    let near = model.matches[0].unwrap();
    assert!(
        near.outline > 0.95 && (near.area - 1.0).abs() < 0.03,
        "{near:?}"
    );
    // Six leaves on a tree 30 pixels tall may show a difference from 150 m, never a serious one.
    assert!(
        !model
            .concerns
            .iter()
            .any(|c| c.serious || c.title.contains("Heavier")),
        "{:?}",
        model.concerns
    );
    assert!(
        model.matches[..3].iter().flatten().all(|m| m.outline > 0.8),
        "{:?}",
        model.matches
    );

    // Two of the three branches missing from the original: the plant covers more than it.
    let mut half = src.clone();
    half.placements.truncate(2);
    std::fs::write(d.join("tree.mesh"), flat(&half)).unwrap();
    // And the source changed since the cook.
    let mut edited = src.clone();
    edited.placements[1].transform[1][3] += 0.1;
    std::fs::write(d.join("tree.plantsrc"), edited.encode().unwrap()).unwrap();
    let doc = Document::open(&d.join("tree.plantsrc"), Some(&d));
    let mut model = measure(&build(&doc).unwrap(), &doc);
    let fuller = model.matches[0].unwrap();
    assert!(
        fuller.area > near.area + 0.02 && fuller.outline < near.outline,
        "{fuller:?} {near:?}"
    );

    // Each problem once, worst first, from set numbers.
    model.original.as_mut().unwrap().triangles = model.at[0].total() / 2;
    model.matches = [
        Match {
            outline: 0.9,
            area: 1.02,
        },
        Match {
            outline: 0.9,
            area: 1.3,
        },
        Match {
            outline: 0.85,
            area: 1.0,
        },
        Match {
            outline: 0.6,
            area: 1.0,
        },
    ]
    .map(Some);
    let found = concerns(&model, &doc, &[]);
    let titles: Vec<(&str, Show)> = found.iter().map(|c| (c.title.as_str(), c.show)).collect();
    assert_eq!(
        titles,
        [
            ("Out of date", Show::Distance(0)),
            ("Heavier than the original", Show::Distance(0)),
            ("Shape differs from the original", Show::Distance(3)),
            ("Fuller than the original", Show::Distance(1))
        ],
        "{found:?}"
    );
    // A block is named only when it is much of the far tree and more than its pixels can show.
    let heavy = |pixels: f32| {
        concerns(&model, &doc, &[pixels, 1e9])
            .iter()
            .any(|c| c.show == Show::Block(0))
    };
    assert!(
        model.at[3].triangles[0] * 4 >= model.at[3].total(),
        "{:?}",
        model.at[3]
    );
    assert!(heavy(0.0) && !heavy(1e9));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_plant_whose_textures_are_not_there_takes_its_models() {
    let (d, doc) = on_disk("textures", &tree(), true, false);
    assert!(drawn::materials(&doc).iter().all(|m| m.albedo.is_none()));
    let green = image::RgbaImage::from_pixel(2, 2, image::Rgba([0, 255, 0, 255]));
    green.save(d.join("leaf_b.png")).unwrap();
    // The model calls them otherwise, in the same order.
    std::fs::write(
        d.join("tree.gltf"),
        r#"{"materials":[{"name":"tree_bark"},{"name":"tree_leaf","pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],
            "textures":[{"source":0}],"images":[{"uri":"leaf_b.png"}]}"#,
    )
    .unwrap();
    let materials = drawn::materials(&doc);
    assert!(materials[0].albedo.is_none());
    assert_eq!(
        materials[1].albedo.as_ref().unwrap().texels,
        [[0.0, 1.0, 0.0, 1.0]; 4]
    );

    let same = original::same_materials;
    assert_eq!(
        same(&["leaf", "bark"], &["Bark", "leaf"]),
        [Some(1), Some(0)]
    );
    assert_eq!(
        same(&["leaf", "twig"], &["bark", "leaf"]),
        [Some(1), None],
        "a name that matches rules out the order"
    );
    assert_eq!(same(&["leaf"], &["a", "b"]), [None]);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn the_difference_is_grey_red_and_blue() {
    let still = |alpha: [u8; 4]| Still {
        width: 4,
        height: 1,
        rgba: alpha.iter().flat_map(|&a| [9, 9, 9, a]).collect(),
    };
    let d = drawn::difference(&still([255, 0, 255, 0]), &still([255, 255, 0, 0]));
    let pixel = |i: usize| (&d.rgba[i * 4..i * 4 + 3], d.rgba[i * 4 + 3]);
    assert_eq!(pixel(0), (&drawn::SAME[..], 255));
    assert_eq!(pixel(1), (&drawn::MISSING[..], 255));
    assert_eq!(pixel(2), (&drawn::ADDED[..], 255));
    assert_eq!(pixel(3).1, 0);
}

fn wait(pictures: &Pictures, picture: Picture, pixels: u32) -> Option<Arc<gpui::RenderImage>> {
    let until = Instant::now() + Duration::from_secs(120);
    while Instant::now() < until {
        if let Some(image) = pictures.get(picture, pixels) {
            let size = image.size(0);
            if size.width.0.max(size.height.0) as u32 >= pixels {
                return Some(image);
            }
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    None
}

#[test]
fn pictures_arrive_and_whole_trees_are_kept_on_disk() {
    let (d, doc) = on_disk("pictures", &tree(), true, true);
    let doc = Arc::new(doc);
    let told = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let pictures = Pictures::new(doc.clone(), {
        let told = told.clone();
        move || {
            told.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    });
    let leaf = Picture::Piece { mesh: 1, level: 0 };
    assert!(
        pictures.get(leaf, 90).is_none(),
        "nothing is drawn by the call itself"
    );
    let image = wait(&pictures, leaf, 90).expect("the leaf");
    assert_eq!((image.size(0).width.0, image.size(0).height.0), (96, 96));
    // The larger size is on its way: the smaller one stands in.
    assert_eq!(pictures.get(leaf, 200), Some(image));
    assert!(wait(&pictures, leaf, 200).is_some());

    // One frame: the plant, the original and their difference have one size.
    let all = [
        Picture::Plant { distance: 0 },
        Picture::Plant { distance: 3 },
        Picture::Original,
        Picture::Difference {
            distance: 1,
            side: 7,
        },
    ];
    let sizes: Vec<_> = all
        .map(|p| {
            wait(&pictures, p, 256)
                .unwrap_or_else(|| panic!("{p:?}"))
                .size(0)
        })
        .to_vec();
    assert!(sizes.windows(2).all(|w| w[0] == w[1]), "{sizes:?}");
    assert!(told.load(std::sync::atomic::Ordering::Relaxed) >= 4);
    let kept = |d: &Path| {
        std::fs::read_dir(d.join(".pulsar/thumbnails"))
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
    };
    let files = kept(&d);
    assert_eq!(files.len(), 4, "whole trees only: {files:?}");
    assert!(
        files
            .iter()
            .all(|f| f.starts_with("clade-") && f.ends_with(".png"))
    );

    // What does not exist never arrives, and does not keep a task busy.
    for missing in [
        Picture::Piece { mesh: 99, level: 0 },
        Picture::Block {
            prototype: 0,
            level: 99,
        },
        Picture::Plant { distance: 9 },
        Picture::Difference {
            distance: 0,
            side: 8,
        },
    ] {
        assert!(pictures.get(missing, 64).is_none());
    }
    std::thread::sleep(Duration::from_millis(200));
    assert!(
        pictures
            .get(Picture::Piece { mesh: 99, level: 0 }, 64)
            .is_none()
    );

    assert_eq!(pictures.close().len(), 6);
    assert!(pictures.get(leaf, 90).is_none());
    // Another editor on the same plant reads the files: the same picture, and none written again.
    let again = Pictures::new(doc, || {});
    assert_eq!(
        wait(&again, Picture::Original, 256).unwrap().size(0),
        sizes[0]
    );
    assert_eq!(kept(&d).len(), 4);
    let _ = std::fs::remove_dir_all(&d);
}

/// The numbers and pictures of real plants: `CLADE_PLANTS`, sources separated by `;`; stills go to `CLADE_OUT`.
#[test]
#[ignore = "reads plants outside the repository: CLADE_PLANTS"]
fn real_plants() {
    let out = std::env::var_os("CLADE_OUT").map(PathBuf::from);
    let save = |name: String, still: Option<Still>| {
        if let (Some(out), Some(still)) = (&out, still) {
            std::fs::create_dir_all(out).unwrap();
            std::fs::write(
                out.join(name + ".png"),
                crate::pictures::png(&still).unwrap(),
            )
            .unwrap();
        }
    };
    for path in std::env::var("CLADE_PLANTS")
        .unwrap()
        .split(';')
        .filter(|p| !p.is_empty())
    {
        let time = |what: &str, since: Instant| {
            println!("  {what}: {:.0} ms", since.elapsed().as_secs_f64() * 1e3)
        };
        let t = Instant::now();
        // No project: nothing is written.
        let doc = Arc::new(Document::open(Path::new(path), None));
        println!("{path}");
        time("open", t);
        let t = Instant::now();
        let mesh: Arc<Mesh> = original::load(&doc).unwrap();
        time("original read", t);
        let t = Instant::now();
        let model = build(&doc).unwrap();
        time("build, original held", t);
        println!(
            "  original {} ({}), pieces {}",
            mesh.triangles(),
            mesh.path.display(),
            model.pieces.len()
        );
        assert_eq!(model.original.as_ref().unwrap().triangles, mesh.triangles());
        for (at, d) in model.at.iter().zip(DISTANCES) {
            println!(
                "  {d} m: {} triangles, by block {:?}, leaves {:?} of {:?}, level {:?}",
                at.total(),
                at.triangles,
                at.leaves_drawn,
                at.leaves,
                at.level
            );
        }
        for b in &model.blocks {
            println!(
                "  {} x{} {:.2} m, {} placed, {} leaves, {} shapes: {:?}",
                b.name,
                b.copies,
                b.size,
                b.placed,
                b.leaves,
                b.pieces.len(),
                b.levels
                    .iter()
                    .map(|l| (l.triangles, l.used_from))
                    .collect::<Vec<_>>()
            );
        }
        let t = Instant::now();
        let model = measure(&model, &doc);
        time("measure", t);
        for (m, d) in model.matches.iter().zip(DISTANCES) {
            println!("  {d} m: {m:?}");
        }
        for c in &model.concerns {
            println!(
                "  {} {}: {} ({:?})",
                if c.serious { "!!" } else { " !" },
                c.title,
                c.detail,
                c.show
            );
        }
        let t = Instant::now();
        let drawn = Drawn::of(&doc).unwrap();
        time("plant to draw from", t);
        let t = Instant::now();
        let paint = drawn::materials(&doc);
        time("textures", t);
        let materials: Vec<&Material> = paint.iter().collect();
        let slots = mesh.materials(&doc, &paint);
        println!(
            "  slots {:?}",
            mesh.slots.iter().map(|s| &s.name).collect::<Vec<_>>()
        );
        let name = &model.name;
        let look = Look::default();
        for side in [0, 2] {
            let (view, w, h) = drawn.frame(side, 768);
            let t = Instant::now();
            let whole = raster::draw(&mesh.plant, &slots, &view, w, h, 2, &look);
            time("original still", t);
            for d in 0..DISTANCES.len() as u32 {
                let t = Instant::now();
                let plant = drawn.plant(DISTANCES[d as usize]);
                time("plant levels", t);
                let t = Instant::now();
                let still = raster::draw(&plant, &materials, &view, w, h, 2, &look);
                time("plant still", t);
                save(
                    format!("{name}_difference_{}m_{side}", DISTANCES[d as usize]),
                    Some(drawn::difference(&still, &whole)),
                );
                save(
                    format!("{name}_{}m_{side}", DISTANCES[d as usize]),
                    Some(still),
                );
            }
            save(format!("{name}_original_{side}"), Some(whole));
        }
        let t = Instant::now();
        let thumbnail = crate::thumbnail::render(&doc.path.with_extension("clade")).unwrap();
        time("the asset browser's thumbnail", t);
        save(
            format!("{name}_thumbnail"),
            Some(Still {
                width: thumbnail.width(),
                height: thumbnail.height(),
                rgba: thumbnail.into_raw(),
            }),
        );
        // The pieces as one sheet, over the editor's grey.
        const CELL: u32 = 96;
        const ACROSS: u32 = 24;
        let t = Instant::now();
        let cells: Vec<Still> = model
            .pieces
            .iter()
            .map(|p| drawn::part_still(&drawn.piece(p.mesh, 0).unwrap(), &materials, CELL).unwrap())
            .collect();
        time("every piece, one after the other", t);
        save(format!("{name}_pieces"), Some(sheet(&cells, CELL, ACROSS)));
        let t = Instant::now();
        let blocks: Vec<Still> = model
            .blocks
            .iter()
            .flat_map(|b| (0..10).map(move |l| (b.prototype, l.min(b.levels.len() as u32 - 1))))
            .map(|(p, l)| drawn::part_still(&drawn.block(p, l).unwrap(), &materials, 256).unwrap())
            .collect();
        time("every block, ten levels", t);
        save(format!("{name}_blocks"), Some(sheet(&blocks, 256, 10)));
        drop((drawn, paint));

        let pictures = Pictures::new(doc.clone(), || {});
        let t = Instant::now();
        let mut waiting: Vec<Picture> = model
            .pieces
            .iter()
            .map(|p| Picture::Piece {
                mesh: p.mesh,
                level: 0,
            })
            .collect();
        while !waiting.is_empty() {
            waiting.retain(|&p| pictures.get(p, 96).is_none());
            std::thread::sleep(Duration::from_millis(4));
        }
        time("every piece through the pictures, from nothing", t);
        let t = Instant::now();
        for p in &model.pieces {
            std::hint::black_box(pictures.get(
                Picture::Piece {
                    mesh: p.mesh,
                    level: 0,
                },
                96,
            ));
        }
        println!(
            "  a ready picture: {:.0} ns",
            t.elapsed().as_secs_f64() * 1e9 / model.pieces.len() as f64
        );
        pictures.close();
    }
}

fn sheet(cells: &[Still], cell: u32, across: u32) -> Still {
    let (width, height) = (across * cell, (cells.len() as u32).div_ceil(across) * cell);
    let mut rgba = [20, 20, 20, 255].repeat((width * height) as usize);
    for (i, still) in cells.iter().enumerate() {
        let (x0, y0) = (i as u32 % across * cell, i as u32 / across * cell);
        for y in 0..cell {
            for x in 0..cell {
                let (from, to) = (
                    ((y * cell + x) * 4) as usize,
                    (((y0 + y) * width + x0 + x) * 4) as usize,
                );
                let a = u32::from(still.rgba[from + 3]);
                for k in 0..3 {
                    rgba[to + k] =
                        ((u32::from(still.rgba[from + k]) * a + 20 * (255 - a)) / 255) as u8;
                }
            }
        }
    }
    Still {
        width,
        height,
        rgba,
    }
}
