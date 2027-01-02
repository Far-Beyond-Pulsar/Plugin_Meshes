//! Headless UI tests: the Clade editor under GPUI's test context, with no window system and no GPU, on a small cooked
//! plant in a project of its own. Clicks land on the pixels the elements were laid out at. The viewport's renderers
//! are not made here (they need a GPU); what the viewport is told to show is.

#![cfg_attr(test, expect(clippy::disallowed_methods))]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use gpui::{
    AppContext as _, Entity, Modifiers, ScrollDelta, ScrollWheelEvent, TestAppContext,
    VisualTestContext, point, px, size,
};
use helio_clade_build::cook::{CookOptions, cook_asset_reported};
use helio_clade_format::source::PlantSource;
use meshes_component::clade_job::{CookJob, Details, State};
use ui::ContextModal as _;
use ui::dock::Panel as _;

use crate::document::tests::{dir, sample};
use crate::editor::CladeEditor;
use crate::look::{Compare, Look, Selection, Sort, Tab};
use crate::model::Model;
use crate::saved::Saved;
use crate::words::Build;

/// Writes `source` as `<name>.plantsrc` in the project, cooked beside it.
fn plant(root: &Path, name: &str, source: &PlantSource) -> PathBuf {
    let bytes = source.encode().unwrap();
    let path = root.join("assets").join(format!("{name}.plantsrc"));
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, &bytes).unwrap();
    let (cooked, _) = cook_asset_reported(
        source,
        helio_clade_format::fnv1a64(&bytes),
        &CookOptions::DEFAULT,
    );
    std::fs::write(path.with_extension("clade"), cooked.encode().unwrap()).unwrap();
    path
}

/// The editor in a window of this width, before its plant has been read.
fn open<'a>(
    cx: &'a mut TestAppContext,
    path: PathBuf,
    project: &Path,
    width: f32,
) -> (Entity<CladeEditor>, &'a mut VisualTestContext) {
    cx.update(|cx| {
        ui::init(cx);
        ui::themes::init(cx);
    });
    // Reading is an editor task on a worker thread: the test executor must be allowed to wait for it.
    cx.executor().allow_parking();
    let project = project.to_path_buf();
    let mut editor = None;
    let (_, cx) = cx.add_window_view(|window, cx| {
        let view = cx.new(|cx| CladeEditor::new(path, Some(project), "test", window, cx));
        editor = Some(view.clone());
        ui::Root::new(view.into(), window, cx)
    });
    cx.simulate_resize(size(px(width), px(900.0)));
    draw(cx);
    (editor.unwrap(), cx)
}

/// Draws twice: the lists are laid out for the widths the first draw measured.
fn draw(cx: &mut VisualTestContext) {
    for _ in 0..2 {
        cx.update(|window, cx| window.draw(cx).clear());
        cx.run_until_parked();
    }
}

fn until(
    cx: &mut VisualTestContext,
    what: &str,
    mut done: impl FnMut(&mut VisualTestContext) -> bool,
) {
    let limit = Instant::now() + Duration::from_secs(30);
    while !done(cx) {
        assert!(Instant::now() < limit, "{what}: not in 30 s");
        cx.run_until_parked();
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn read(editor: &Entity<CladeEditor>, cx: &mut VisualTestContext) {
    until(cx, "the plant is read", |cx| {
        editor.read_with(cx, |e, _| e.doc.is_some())
    });
    draw(cx);
}

/// Gives the editor a plant of three blocks and ten pieces with an original beside it (`look::tests::model`).
fn show_model(editor: &Entity<CladeEditor>, cx: &mut VisualTestContext) -> Arc<Model> {
    let model = Arc::new(crate::look::tests::model());
    editor.update(cx, |e, cx| {
        e.measuring = None;
        e.model = Some(model.clone());
        e.look = Look::default();
        cx.notify();
    });
    draw(cx);
    model
}

/// Whether the last frame drew it.
fn shown(cx: &mut VisualTestContext, selector: &'static str) -> bool {
    cx.debug_bounds(selector).is_some()
}

fn click(cx: &mut VisualTestContext, selector: &'static str) {
    let bounds = cx
        .debug_bounds(selector)
        .unwrap_or_else(|| panic!("{selector} is not on screen"));
    cx.simulate_click(bounds.center(), Modifiers::default());
    draw(cx);
}

fn look(editor: &Entity<CladeEditor>, cx: &mut VisualTestContext) -> Look {
    editor.read_with(cx, |e, _| e.look.clone())
}

#[gpui::test]
fn it_opens_on_a_small_plant(cx: &mut TestAppContext) {
    let root = dir("ui_open");
    let path = plant(&root, "bush", &sample());
    let (editor, cx) = open(cx, path, &root, 1400.0);
    read(&editor, cx);
    let model = editor
        .read_with(cx, |e, _| e.model.clone())
        .expect("a plant that reads has a model");
    assert_eq!(
        (model.name.as_str(), model.blocks.len(), model.pieces.len()),
        ("bush", 1, 2)
    );
    assert!(
        shown(cx, "block-0")
            && shown(cx, "distance-0")
            && shown(cx, "distance-3")
            && shown(cx, "label-clade")
    );
    assert!(
        !shown(cx, "label-original"),
        "it has no original mesh beside it"
    );
    assert!(editor.read_with(cx, |e, _| e.can_rebuild()));
    // Its real pieces open and select, and the atlas draws them.
    click(cx, "open-0");
    click(cx, "part-0");
    assert_eq!(look(&editor, cx).selection, Selection::Piece(0));
    editor.update(cx, |e, cx| e.act(cx, |look, _| look.tab = Tab::Atlas));
    draw(cx);
    assert!(shown(cx, "atlas-0") && shown(cx, "atlas-1"));
    let _ = std::fs::remove_dir_all(&root);
}

#[gpui::test]
fn selecting_in_one_place_selects_everywhere(cx: &mut TestAppContext) {
    let root = dir("ui_select");
    let path = plant(&root, "bush", &sample());
    let (editor, cx) = open(cx, path, &root, 1400.0);
    // Tall enough for the whole atlas.
    cx.simulate_resize(size(px(1400.0), px(2400.0)));
    read(&editor, cx);
    show_model(&editor, cx);

    // A card: the inspector shows the block, at the level drawn from 25 m.
    assert!(!shown(cx, "back"));
    click(cx, "block-1");
    assert_eq!(
        look(&editor, cx).selection,
        Selection::Block { block: 1, level: 1 }
    );
    assert!(shown(cx, "back") && shown(cx, "strip-1-1"));
    // A level in the inspector's strip.
    click(cx, "strip-1-0");
    assert_eq!(
        look(&editor, cx).selection,
        Selection::Block { block: 1, level: 0 }
    );

    // The atlas: a piece of another block opens that block in the parts list and shows the piece there.
    editor.update(cx, |e, cx| e.act(cx, |look, _| look.tab = Tab::Atlas));
    draw(cx);
    assert!(!shown(cx, "part-0"), "its block is closed");
    click(cx, "atlas-0");
    assert_eq!(look(&editor, cx).selection, Selection::Piece(0));
    assert!(shown(cx, "part-0"), "the parts list opened at it");
    // The way back is its block.
    click(cx, "back");
    assert_eq!(
        look(&editor, cx).selection,
        Selection::Block { block: 0, level: 1 }
    );
    // A level of a block, then a tree at a distance: the whole tree again.
    click(cx, "level-0-2");
    assert_eq!(
        look(&editor, cx).selection,
        Selection::Block { block: 0, level: 2 }
    );
    click(cx, "tree-4");
    let now = look(&editor, cx);
    assert_eq!((now.selection, now.distance), (Selection::Plant, 3));
    // The original is looked at in the viewport.
    click(cx, "tree-0");
    assert_eq!(
        (look(&editor, cx).tab, look(&editor, cx).compare),
        (Tab::Viewport, Compare::SideBySide)
    );

    // What needs attention leads to what it is about.
    click(cx, "concern-1");
    assert_eq!(
        look(&editor, cx).selection,
        Selection::Block { block: 2, level: 0 }
    );
    click(cx, "back");
    click(cx, "concern-0");
    assert_eq!(
        (look(&editor, cx).selection, look(&editor, cx).distance),
        (Selection::Plant, 0)
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[gpui::test]
fn every_compare_mode_and_distance_draws_and_says_what_it_shows(cx: &mut TestAppContext) {
    let root = dir("ui_compare");
    let path = plant(&root, "bush", &sample());
    let (editor, cx) = open(cx, path, &root, 1400.0);
    read(&editor, cx);
    let model = show_model(&editor, cx);
    for (compare, original, clade) in [
        (Compare::SideBySide, true, true),
        (Compare::Wipe, true, true),
        (Compare::Difference, false, true),
        (Compare::Original, true, false),
        (Compare::Clade, false, true),
    ] {
        editor.update(cx, |e, cx| e.act(cx, |look, _| look.compare_by(compare)));
        draw(cx);
        let labels = editor.read_with(cx, |e, _| e.labels(&model, e.look.compared(&model)));
        assert_eq!(
            (labels.0.is_some(), labels.1.is_some()),
            (original, clade),
            "{compare:?}"
        );
        assert_eq!(
            (shown(cx, "label-original"), shown(cx, "label-clade")),
            (original, clade),
            "{compare:?} on screen"
        );
    }
    click(cx, "distance-3");
    assert_eq!(look(&editor, cx).metres(), 150.0);
    let title = |e: &CladeEditor| e.labels(&model, Compare::SideBySide).1.unwrap();
    assert_eq!(
        editor.read_with(cx, |e, _| title(e)),
        ("Clade at 150 m".into(), "2,830 triangles".into())
    );
    click(cx, "distance-0");
    click(cx, "block-0");
    editor.update(cx, |e, cx| e.act(cx, |look, _| assert!(look.toggle_only())));
    draw(cx);
    assert_eq!(
        editor.read_with(cx, |e, _| title(e)),
        ("Leafy branch A".into(), "2,700 triangles".into())
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[gpui::test]
fn it_holds_together_at_1100_pixels(cx: &mut TestAppContext) {
    let root = dir("ui_narrow");
    let path = plant(&root, "bush", &sample());
    let (editor, cx) = open(cx, path, &root, 1100.0);
    read(&editor, cx);
    show_model(&editor, cx);
    let right_of = |cx: &mut VisualTestContext, selector: &'static str| {
        f32::from(cx.debug_bounds(selector).unwrap().right())
    };
    // The last distance ends before the inspector starts, and the inspector ends in the window.
    let concern = cx.debug_bounds("concern-0").unwrap();
    assert!(
        right_of(cx, "distance-3") <= f32::from(concern.left())
            && f32::from(concern.right()) <= 1100.0
    );
    assert!(right_of(cx, "block-0") <= f32::from(cx.debug_bounds("distance-0").unwrap().left()));
    editor.read_with(cx, |e, cx| {
        let (left, centre, right) = e.widths(cx);
        assert!(
            (left + centre + right - 1100.0).abs() < 4.0 && centre >= 500.0,
            "{left} {centre} {right}"
        );
    });
    let _ = std::fs::remove_dir_all(&root);
}

/// 4,000 pieces: only the rows on screen are built, and nothing is laid out again while nothing changes.
#[gpui::test]
fn thousands_of_pieces_are_a_list_of_the_visible_ones(cx: &mut TestAppContext) {
    let root = dir("ui_many");
    let path = plant(&root, "bush", &sample());
    let (editor, cx) = open(cx, path, &root, 1400.0);
    read(&editor, cx);
    let mut model = crate::look::tests::model();
    let piece = model.pieces[0].clone();
    model.pieces = (0..4000)
        .map(|mesh| crate::model::Piece {
            mesh,
            name: format!("Leaf {mesh}"),
            ..piece.clone()
        })
        .collect();
    model.blocks.truncate(1);
    model.blocks[0].pieces = (0..4000).collect();
    model.concerns.clear();
    editor.update(cx, |e, cx| {
        e.measuring = None;
        e.model = Some(Arc::new(model));
        e.look = Look {
            tab: Tab::Atlas,
            open: [0].into(),
            ..Look::default()
        };
        cx.notify();
    });
    draw(cx);
    assert!(shown(cx, "part-0") && !shown(cx, "part-3999") && !shown(cx, "atlas-3999"));
    let laid = editor.read_with(cx, |e, _| {
        (e.parts.sizes.clone(), e.atlas.rows.sizes.clone())
    });
    draw(cx);
    editor.read_with(cx, |e, _| {
        assert!(
            std::rc::Rc::ptr_eq(&laid.0, &e.parts.sizes)
                && std::rc::Rc::ptr_eq(&laid.1, &e.atlas.rows.sizes),
            "no layout per frame"
        )
    });
    // Selecting the last one brings it on screen in both lists.
    editor.update(cx, |e, cx| {
        e.act(cx, |look, model| look.pick_piece(3999, model))
    });
    draw(cx);
    assert!(shown(cx, "part-3999") && shown(cx, "atlas-3999"));
    let _ = std::fs::remove_dir_all(&root);
}

#[gpui::test]
fn a_toggle_without_a_part_says_what_to_do(cx: &mut TestAppContext) {
    let root = dir("ui_toggle");
    let path = plant(&root, "bush", &sample());
    let (editor, cx) = open(cx, path, &root, 1400.0);
    read(&editor, cx);
    show_model(&editor, cx);
    let before = look(&editor, cx);
    click(cx, "only");
    assert_eq!(look(&editor, cx), before);
    let notices =
        |cx: &mut VisualTestContext| cx.update(|window, cx| window.notifications(cx).len());
    assert_eq!(notices(cx), 1);
    // It goes by itself.
    for _ in 0..2 {
        cx.executor().advance_clock(Duration::from_secs(6));
        draw(cx);
    }
    assert_eq!(notices(cx), 0);
    click(cx, "block-0");
    click(cx, "only");
    assert!(look(&editor, cx).only);
    click(cx, "highlight");
    let now = look(&editor, cx);
    assert!(!now.only && !now.highlight);
    let _ = std::fs::remove_dir_all(&root);
}

#[gpui::test]
fn the_layout_is_remembered_in_one_small_file(cx: &mut TestAppContext) {
    let root = dir("ui_saved");
    let path = plant(&root, "bush", &sample());
    let (editor, cx) = open(cx, path.clone(), &root, 1400.0);
    read(&editor, cx);
    editor.update(cx, |e, cx| {
        e.act(cx, |look, _| {
            look.compare_by(Compare::Wipe);
            look.tab = Tab::Atlas;
            look.sort = Sort::Name;
        });
    });
    let file = crate::saved::file(Some(&root));
    assert!(!file.exists(), "it waits for the last change");
    cx.executor().advance_clock(Duration::from_secs(1));
    until(cx, "the layout is written", |_| file.exists());
    let saved = Saved::read(&file);
    assert_eq!(
        (saved.tab, saved.compare, saved.sort),
        (Tab::Atlas, Compare::Wipe, Sort::Name)
    );
    assert!(std::fs::metadata(&file).unwrap().len() < 200);
    // The next one opens as this one was left.
    let again = cx.update(|window, app| {
        app.new(|cx| CladeEditor::new(path, Some(root.clone()), "test", window, cx))
    });
    until(cx, "the plant is read again", |cx| {
        again.read_with(cx, |e, _| e.doc.is_some())
    });
    let now = look(&again, cx);
    assert_eq!(
        (now.tab, now.compare, now.sort),
        (Tab::Atlas, Compare::Wipe, Sort::Name)
    );
    let _ = std::fs::remove_dir_all(&root);
}

/// The app finds an open tab by this path: a `.clade` opened reads its source's document and stays the tab of the
/// `.clade`, so opening it again activates the tab instead of adding one.
#[gpui::test]
fn the_tab_stays_the_file_it_was_opened_with(cx: &mut TestAppContext) {
    let root = dir("ui_tab_path");
    let cooked = plant(&root, "bush", &sample()).with_extension("clade");
    let (editor, cx) = open(cx, cooked.clone(), &root, 1400.0);
    read(&editor, cx);
    editor.read_with(cx, |e, cx| {
        assert_eq!(
            e.doc.as_ref().unwrap().path,
            cooked.with_extension("plantsrc")
        );
        assert_eq!(e.panel_file_path(cx), Some(cooked.clone()));
    });
    let _ = std::fs::remove_dir_all(&root);
}

#[gpui::test]
fn a_finished_build_is_read_again(cx: &mut TestAppContext) {
    let root = dir("ui_build");
    let path = plant(&root, "bush", &sample());
    let (editor, cx) = open(cx, path, &root, 1400.0);
    read(&editor, cx);
    let job = |state, progress| CookJob {
        plant: "bush".into(),
        title: String::new(),
        state,
        phase: None,
        progress,
        elapsed: Some(Duration::from_secs(98)),
        queue_position: None,
        waiting: 0,
        ahead: Vec::new(),
        error: None,
        details: Details::default(),
    };
    let first = editor.read_with(cx, |e, _| e.doc.clone().unwrap());
    cx.update(|window, app| {
        editor.update(app, |e, cx| {
            e.take_job(Some(job(State::Running, Some(0.45))), window, cx)
        })
    });
    draw(cx);
    editor.read_with(cx, |e, _| {
        assert_eq!(
            e.build_state().text(),
            "Rebuilding, 45%. You can keep looking around"
        );
        assert!(!e.can_rebuild(), "one at a time");
    });
    cx.update(|window, app| {
        editor.update(app, |e, cx| {
            e.take_job(Some(job(State::Done, None)), window, cx)
        })
    });
    until(cx, "the new files are read", |cx| {
        editor.read_with(cx, |e, _| !Arc::ptr_eq(e.doc.as_ref().unwrap(), &first))
    });
    draw(cx);
    let _ = std::fs::remove_dir_all(&root);
}

#[gpui::test]
fn an_empty_plant_and_a_damaged_one_say_so_and_offer_nothing_that_fails(cx: &mut TestAppContext) {
    let root = dir("ui_broken");
    let assets = root.join("assets");
    std::fs::create_dir_all(&assets).unwrap();
    std::fs::write(assets.join("damaged.plantsrc"), b"not a plant").unwrap();
    std::fs::write(
        assets.join("empty.plantsrc"),
        PlantSource::default().encode().unwrap_or_default(),
    )
    .unwrap();
    let (editor, cx) = open(cx, assets.join("damaged.plantsrc"), &root, 1400.0);
    read(&editor, cx);
    editor.read_with(cx, |e, _| {
        assert!(e.model.is_none() && !e.can_rebuild());
        assert_eq!(e.build_state(), Build::NoSource);
    });
    // Nothing to act on: no panic, no change.
    editor.update(cx, |e, cx| e.act(cx, |look, _| look.tab = Tab::Atlas));
    assert_eq!(look(&editor, cx), Look::default());
    let empty = cx.update(|window, app| {
        app.new(|cx| {
            CladeEditor::new(
                assets.join("empty.plantsrc"),
                Some(root.clone()),
                "test",
                window,
                cx,
            )
        })
    });
    until(cx, "the empty plant is read", |cx| {
        empty.read_with(cx, |e, _| e.doc.is_some())
    });
    cx.update(|window, app| {
        window.replace_root(app, |window, cx| {
            ui::Root::new(empty.clone().into(), window, cx)
        })
    });
    draw(cx);
    for tab in [Tab::Atlas, Tab::Viewport] {
        empty.update(cx, |e, cx| e.act(cx, |look, _| look.tab = tab));
        draw(cx);
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// Scrolling the parts draws the parts: the atlas and the inspector stay as they were drawn, and so do their pictures.
#[gpui::test]
fn scrolling_the_parts_draws_nothing_else(cx: &mut TestAppContext) {
    let root = dir("ui_scroll");
    let path = plant(&root, "bush", &sample());
    let (editor, cx) = open(cx, path, &root, 1400.0);
    read(&editor, cx);
    let mut model = crate::look::tests::model();
    let piece = model.pieces[0].clone();
    model.pieces = (0..4000)
        .map(|mesh| crate::model::Piece {
            mesh,
            name: format!("Leaf {mesh}"),
            ..piece.clone()
        })
        .collect();
    model.blocks.truncate(1);
    model.blocks[0].pieces = (0..4000).collect();
    model.concerns.clear();
    editor.update(cx, |e, cx| {
        e.measuring = None;
        // No pictures arrive while the draws are counted.
        e.pictures = None;
        e.model = Some(Arc::new(model));
        e.look = Look {
            tab: Tab::Atlas,
            open: [0].into(),
            ..Look::default()
        };
        cx.notify();
    });
    draw(cx);
    draw(cx);
    let drawn = |cx: &mut VisualTestContext| {
        editor.read_with(cx, |e, cx| {
            [&e.regions.parts, &e.regions.atlas, &e.regions.inspector].map(|r| r.read(cx).drawn)
        })
    };
    let before = drawn(cx);
    let at = cx.debug_bounds("part-0").unwrap().center();
    cx.simulate_event(ScrollWheelEvent {
        position: at,
        delta: ScrollDelta::Pixels(point(px(0.0), px(-600.0))),
        ..Default::default()
    });
    draw(cx);
    let after = drawn(cx);
    assert!(
        after[0] > before[0],
        "the parts were scrolled: {before:?} {after:?}"
    );
    assert_eq!(
        after[1..],
        before[1..],
        "the atlas and the inspector were not drawn again"
    );
    // A change of the editor's own reaches all three.
    editor.update(cx, |e, cx| {
        e.act(cx, |look, model| look.pick_piece(3999, model))
    });
    draw(cx);
    let changed = drawn(cx);
    assert!(
        (0..3).all(|i| changed[i] > after[i]),
        "{after:?} {changed:?}"
    );
    let _ = std::fs::remove_dir_all(&root);
}
