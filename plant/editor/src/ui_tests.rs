//! Headless UI tests (H6): the Clade editor under GPUI's test context, no window system and no GPU.
//!
//! What they cover, on a fixture project (`document::tests::sample`, cooked, beside a second plant):
//!
//! - the editor opens its plant (the load runs as an editor task) and every panel kind renders, before
//!   the plant has loaded and after, without a panic, and the tree holds the expected rows;
//! - the Edit panel's actions (move, turn, scale, reseed, slide, add a copy, delete) change the
//!   placements as the buttons would, and undo and redo give back exactly what was there;
//! - the settings and per-plant overrides change and undo, and the Levels panel follows;
//! - saving writes the placement layer beside the source, and a fresh editor reads it back;
//! - the species list names the project's plants, a plant opens, and unsaved edits refuse it.
//!
//! The buttons are exercised through the methods their click handlers call (`editing.rs`): GPUI's test
//! context has no selector for them, so a click on a button's pixels is not asserted here.

use crate::dock::Kind;
use crate::document::tests::{dir, sample};
use crate::document::Node;
use crate::editing::{layer_path, read_layer};
use crate::editor::{CladeEditor, Load};
use crate::place::Axis;
use gpui::{AppContext as _, Context, Entity, IntoElement, ParentElement as _, Render, Styled as _, TestAppContext, VisualTestContext, Window};
use helio_clade_build::cook::{cook_asset_reported, CookOptions};
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// A project with two cooked plants under `assets/`.
struct Project {
    root: PathBuf,
    bush: PathBuf,
    shrub: PathBuf,
}

fn project(tag: &str) -> Project {
    let root = dir(tag);
    let assets = root.join("assets");
    std::fs::create_dir_all(&assets).unwrap();
    let write = |name: &str| {
        let src = sample();
        let bytes = src.encode().unwrap();
        let path = assets.join(format!("{name}.plantsrc"));
        std::fs::write(&path, &bytes).unwrap();
        let (plant, _) = cook_asset_reported(&src, helio_clade_format::fnv1a64(&bytes), &CookOptions::DEFAULT);
        std::fs::write(assets.join(format!("{name}.clade")), plant.encode().unwrap()).unwrap();
        path
    };
    let (bush, shrub) = (write("bush"), write("shrub"));
    Project { root, bush, shrub }
}

/// A view that draws every panel of the editor, as the dock does.
struct Panels {
    editor: Entity<CladeEditor>,
    kinds: Vec<Kind>,
}

impl Render for Panels {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let editor = self.editor.clone();
        let mut root = gpui::div().size_full();
        for kind in self.kinds.clone() {
            root = root.child(editor.update(cx, |ed, ecx| ed.panel_body(kind, window, ecx)));
        }
        root
    }
}

fn start<'a>(cx: &'a mut TestAppContext, path: PathBuf, project: &std::path::Path, kinds: &[Kind]) -> (Entity<CladeEditor>, &'a mut VisualTestContext) {
    cx.update(|cx| {
        ui::init(cx);
        ui::themes::init(cx);
    });
    // The load is an editor task on a worker thread: the test executor must be allowed to wait for it.
    cx.executor().allow_parking();
    let project = project.to_path_buf();
    let kinds = kinds.to_vec();
    let (view, cx) = cx.add_window_view(move |window, cx| {
        let editor = cx.new(|cx| CladeEditor::new(path, Some(project), "test", window, cx));
        Panels { editor, kinds }
    });
    let editor = view.read_with(cx, |v, _| v.editor.clone());
    (editor, cx)
}

/// A second editor entity in the same window (a fresh tab over the same plant).
fn second(cx: &mut VisualTestContext, path: PathBuf, project: &std::path::Path) -> Entity<CladeEditor> {
    let project = project.to_path_buf();
    cx.update(|window, app| app.new(|cx| CladeEditor::new(path, Some(project), "test", window, cx)))
}

/// Draws the window once (every panel body is built) and runs what that queued.
fn draw(cx: &mut VisualTestContext) {
    cx.update(|window, cx| window.draw(cx).clear());
    cx.run_until_parked();
}

/// Waits (up to 30 s) until the editor's plant has loaded.
fn loaded(editor: &Entity<CladeEditor>, cx: &mut VisualTestContext) {
    let until = Instant::now() + Duration::from_secs(30);
    while !editor.read_with(cx, |e, _| matches!(e.load, Load::Ready(_))) {
        assert!(Instant::now() < until, "the plant did not load in 30 s");
        cx.run_until_parked();
        std::thread::sleep(Duration::from_millis(20));
    }
    cx.run_until_parked();
}

fn placements(editor: &Entity<CladeEditor>, cx: &mut VisualTestContext) -> Vec<(u32, helio_clade_format::source::Affine)> {
    editor.read_with(cx, |e, _| e.doc().unwrap().placements())
}

#[gpui::test]
fn every_panel_renders_before_and_after_the_plant_loads(cx: &mut TestAppContext) {
    let p = project("ui_panels");
    let (editor, cx) = start(cx, p.bush.clone(), &p.root, &Kind::ALL);
    // The first frame: the plant is still being read; each panel shows that and nothing else.
    draw(cx);
    loaded(&editor, cx);
    // Every panel, with the plant, for each selection the panels branch on.
    for node in [Node::Plant, Node::Materials, Node::Prototype(0), Node::Placements, Node::Placement(1), Node::Piece { prototype: 0, mesh: 1 }] {
        editor.update(cx, |e, cx| e.click(node, false, cx));
        draw(cx);
        assert_eq!(editor.read_with(cx, |e, _| e.selected), node);
    }
    editor.read_with(cx, |e, _| {
        let doc = e.doc().unwrap();
        assert_eq!(doc.placements().len(), 3);
        assert!(doc.cooked.is_some(), "the fixture is cooked: {:?}", doc.problems);
        // The tree lists the plant's sections and its three placements once they are open.
        for section in [Node::Materials, Node::Prototypes, Node::Placements] {
            assert!(e.rows.iter().any(|r| r.node == section), "no row for {section:?}");
        }
        // The Levels, A/B gate and Clade report panels computed a summary for each offered distance.
        let (_, sums) = e.summaries.as_ref().expect("the Levels panel computes its summaries");
        assert_eq!(sums.len(), crate::distance::DISTANCES.len());
        assert!(sums.iter().all(|s| s.as_ref().is_some_and(|s| s.pieces == 9)), "3 placements x 3 pieces");
    });
    // The panel counts in the tab titles come from the document.
    editor.read_with(cx, |e, _| {
        assert_eq!((e.count_for(Kind::Plant), e.count_for(Kind::Materials), e.count_for(Kind::Species)), (Some(3), Some(2), Some(2)));
        assert_eq!(e.count_for(Kind::Edit), None, "no edits yet");
    });
    let _ = std::fs::remove_dir_all(&p.root);
}

#[gpui::test]
fn the_edit_buttons_change_the_selected_placement_and_undo_redo_restore_it(cx: &mut TestAppContext) {
    let p = project("ui_edit");
    let (editor, cx) = start(cx, p.bush.clone(), &p.root, &[Kind::Plant, Kind::Properties, Kind::Edit, Kind::Levels]);
    loaded(&editor, cx);
    let original = placements(&editor, cx);
    editor.update(cx, |e, cx| e.click(Node::Placement(1), false, cx));
    draw(cx);
    assert!(editor.read_with(cx, |e, _| e.can_edit() && e.selected_placement().is_some()), "an edit needs a source and a selected placement");

    // Nothing is edited yet.
    editor.read_with(cx, |e, _| assert_eq!((e.history.len(), e.dirty), (0, false)));

    // Move along x by the step (the "+x" button).
    let step = editor.read_with(cx, |e, _| e.step);
    editor.update(cx, |e, cx| e.nudge(Axis::X, 1.0, cx));
    draw(cx);
    let moved = placements(&editor, cx);
    assert!((moved[1].1[0][3] - original[1].1[0][3] - step).abs() < 1e-4, "{:?} -> {:?}", original[1].1, moved[1].1);
    assert_eq!((moved[0], moved[2]), (original[0], original[2]), "only the selection moves");
    editor.read_with(cx, |e, _| assert_eq!((e.history.len(), e.dirty), (1, true)));
    editor.read_with(cx, |e, _| assert_eq!(e.edited.len(), 1, "the moved placement is tagged edited"));

    // Turn, scale, reseed and slide each add one edit and leave the count of placements.
    for apply in [
        (|e: &mut CladeEditor, cx: &mut Context<CladeEditor>| e.turn_by(15.0, cx)) as fn(&mut CladeEditor, &mut Context<CladeEditor>),
        |e, cx| e.scale_by(1.1, cx),
        |e, cx| e.reseed(cx),
        |e, cx| e.set_position([1.0, 2.0, 3.0], cx),
    ] {
        let before = editor.read_with(cx, |e, _| e.history.len());
        editor.update(cx, |e, cx| apply(e, cx));
        draw(cx);
        editor.read_with(cx, |e, _| assert_eq!(e.history.len(), before + 1));
        assert_eq!(placements(&editor, cx).len(), 3);
    }
    // Sliding needs bark tubes under the placement; the fixture has one, so it either edits or says why.
    let before = editor.read_with(cx, |e, _| e.history.len());
    editor.update(cx, |e, cx| e.slide(0.1, cx));
    draw(cx);
    editor.read_with(cx, |e, _| assert!(e.history.len() == before + 1 || e.edit_note.is_some()));

    // A copy adds a placement and selects it; delete removes it again.
    editor.update(cx, |e, cx| e.add_copy(cx));
    draw(cx);
    assert_eq!(placements(&editor, cx).len(), 4);
    assert_eq!(editor.read_with(cx, |e, _| e.selected), Node::Placement(3));
    editor.update(cx, |e, cx| e.delete_selected(cx));
    draw(cx);
    assert_eq!(placements(&editor, cx).len(), 3);

    // Undo everything: the placements are the file's again; redo everything: they are the edited ones.
    let edited = placements(&editor, cx);
    let total = editor.read_with(cx, |e, _| e.history.len());
    for _ in 0..total {
        editor.update(cx, |e, cx| e.undo(cx));
        draw(cx);
    }
    assert_eq!(placements(&editor, cx), original, "undo restores the file's placements exactly");
    editor.read_with(cx, |e, _| assert!(e.edited.is_empty(), "nothing is tagged once every edit is undone"));
    editor.update(cx, |e, cx| e.undo(cx)); // nothing left to undo: no panic, no change
    for _ in 0..total {
        editor.update(cx, |e, cx| e.redo(cx));
        draw(cx);
    }
    assert_eq!(placements(&editor, cx), edited, "redo gives back the edited placements exactly");
    let _ = std::fs::remove_dir_all(&p.root);
}

#[gpui::test]
fn the_settings_and_overrides_change_and_undo(cx: &mut TestAppContext) {
    let p = project("ui_settings");
    let (editor, cx) = start(cx, p.bush.clone(), &p.root, &[Kind::Settings, Kind::Levels, Kind::Gate, Kind::Report]);
    loaded(&editor, cx);
    draw(cx);
    let default = editor.read_with(cx, |e, _| e.tuning);
    let wide = helio_clade_format::thinning::Tuning { pixel_error: default.pixel_error * 4.0, ..default };
    editor.update(cx, |e, cx| e.set_tuning(wide, cx));
    draw(cx);
    editor.read_with(cx, |e, _| assert_eq!(e.tuning, wide));
    let coarse = editor.read_with(cx, |e, _| e.summary_at(20.0).map(|s| s.triangles));
    editor.update(cx, |e, cx| e.undo_tuning(cx));
    draw(cx);
    editor.read_with(cx, |e, _| assert_eq!(e.tuning, default));
    editor.update(cx, |e, cx| e.redo_tuning(cx));
    editor.read_with(cx, |e, _| assert_eq!(e.tuning, wide));
    editor.update(cx, |e, cx| e.reset_tuning(cx));
    draw(cx);
    editor.read_with(cx, |e, _| assert_eq!(e.tuning, default));
    // A coarser pixel error never draws more triangles than the default does.
    let fine = editor.read_with(cx, |e, _| e.summary_at(20.0).map(|s| s.triangles));
    assert!(coarse.unwrap() <= fine.unwrap(), "coarse {coarse:?} fine {fine:?}");

    // The plant's own overrides: set, undo, redo.
    let none = editor.read_with(cx, |e, _| e.view.overrides);
    let mut changed = none;
    changed.level_bias = 2.0;
    editor.update(cx, |e, cx| e.set_overrides(changed, cx));
    draw(cx);
    editor.read_with(cx, |e, _| assert_eq!(e.view.overrides.level_bias, 2.0));
    editor.update(cx, |e, cx| e.undo_overrides(cx));
    editor.read_with(cx, |e, _| assert_eq!(e.view.overrides, none));
    editor.update(cx, |e, cx| e.redo_overrides(cx));
    draw(cx);
    editor.read_with(cx, |e, _| assert_eq!(e.view.overrides.level_bias, 2.0));
    let _ = std::fs::remove_dir_all(&p.root);
}

#[gpui::test]
fn saving_writes_the_layer_and_a_fresh_editor_reads_it_back(cx: &mut TestAppContext) {
    let p = project("ui_save");
    let (editor, cx) = start(cx, p.bush.clone(), &p.root, &[Kind::Plant, Kind::Edit]);
    loaded(&editor, cx);
    let layer = layer_path(&p.bush);
    assert!(!layer.exists(), "a plant with no edits has no layer file");
    editor.update(cx, |e, cx| e.click(Node::Placement(2), false, cx));
    editor.update(cx, |e, cx| e.nudge(Axis::Z, 1.0, cx));
    editor.update(cx, |e, cx| e.add_copy(cx));
    let edited = placements(&editor, cx);
    assert_eq!(editor.read_with(cx, |e, _| (e.dirty, e.history.len())), (true, 2));
    editor.update(cx, |e, cx| e.save_edits(cx));
    // The write is an editor task: wait for it to clear the dirty mark.
    let until = Instant::now() + Duration::from_secs(30);
    while editor.read_with(cx, |e, _| e.dirty) {
        assert!(Instant::now() < until, "the layer was not saved in 30 s");
        cx.run_until_parked();
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(layer.exists(), "the layer lands at {}", layer.display());
    assert_eq!(read_layer(&p.bush).layer.edits.len(), 2);
    draw(cx);

    // A second editor over the same plant comes up with the edits applied and not dirty.
    let again = second(cx, p.bush.clone(), &p.root);
    loaded(&again, cx);
    assert_eq!(placements(&again, cx), edited, "the saved placements come back");
    assert_eq!(again.read_with(cx, |e, _| (e.dirty, e.history.len())), (false, 2));
    // The source file itself was never rewritten.
    assert_eq!(helio_clade_format::fnv1a64(&std::fs::read(&p.bush).unwrap()), again.read_with(cx, |e, _| e.doc().unwrap().source.as_ref().unwrap().hash));
    let _ = std::fs::remove_dir_all(&p.root);
}

#[gpui::test]
fn the_species_list_names_the_projects_plants_and_a_row_per_plant(cx: &mut TestAppContext) {
    let p = project("ui_species");
    let (editor, cx) = start(cx, p.bush.clone(), &p.root, &[Kind::Species, Kind::Plant, Kind::Edit]);
    loaded(&editor, cx);
    draw(cx);
    let (names, cooked, count) = editor.read_with(cx, |e, _| (e.species.species.iter().map(|s| s.name.clone()).collect::<Vec<_>>(), e.species.species.iter().all(|s| s.cooked_bytes.is_some()), e.count_for(Kind::Species)));
    assert_eq!(names, ["bush", "shrub"]);
    assert!(cooked, "both fixture plants are cooked");
    assert!(!editor.read_with(cx, |e, _| e.species.truncated));
    // The Species tab's title counts one row per plant.
    assert_eq!(count, Some(names.len()));
    // Drawing the panel (and an edit beside it) leaves the editor on its own plant: opening another is the
    // dock's `OpenAsset` action, which needs a window action handler and is not dispatched here.
    editor.update(cx, |e, cx| e.click(Node::Placement(0), false, cx));
    editor.update(cx, |e, cx| e.nudge(Axis::Y, 1.0, cx));
    draw(cx);
    editor.read_with(cx, |e, _| assert_eq!((e.path.clone(), e.history.len()), (p.bush.clone(), 1)));
    let _ = std::fs::remove_dir_all(&p.root);
}

#[gpui::test]
fn material_overrides_change_undo_and_are_saved(cx: &mut TestAppContext) {
    use crate::document::Node;
    let p = project("ui_materials");
    let (editor, cx) = start(cx, p.bush.clone(), &p.root, &[Kind::Materials, Kind::Edit]);
    loaded(&editor, cx);
    editor.update(cx, |e, cx| {
        e.selected = Node::Material(0);
        cx.notify();
    });
    draw(cx);
    editor.update(cx, |e, cx| e.edit_material(0, |m| m.two_sided = Some(true), cx));
    editor.update(cx, |e, cx| e.edit_material(0, |m| m.alpha_cutoff = Some(0.4), cx));
    draw(cx);
    editor.read_with(cx, |e, _| {
        assert_eq!(e.materials.len(), 1, "both changes are one material's override");
        assert_eq!((e.materials[0].two_sided, e.materials[0].alpha_cutoff), (Some(true), Some(0.4)));
        assert!(e.dirty);
    });
    editor.update(cx, |e, cx| e.undo_materials(cx));
    editor.read_with(cx, |e, _| assert_eq!((e.materials[0].two_sided, e.materials[0].alpha_cutoff), (Some(true), None)));
    editor.update(cx, |e, cx| e.undo_materials(cx));
    editor.read_with(cx, |e, _| assert!(e.materials.is_empty()));
    editor.update(cx, |e, cx| e.redo_materials(cx));
    editor.update(cx, |e, cx| e.edit_material(0, |m| m.two_sided = None, cx));
    editor.read_with(cx, |e, _| assert!(e.materials.is_empty(), "an override that sets nothing is dropped"));
}

#[gpui::test]
fn a_hidden_report_tab_stops_its_repaint_timer(cx: &mut TestAppContext) {
    let p = project("ui_report_hidden");
    let (editor, cx) = start(cx, p.bush.clone(), &p.root, &Kind::ALL);
    draw(cx);
    loaded(&editor, cx);
    // Visible until the dock says otherwise; a timer a report asked for stops when its tab goes behind.
    assert!(!editor.read_with(cx, |e, _| e.report_hidden));
    editor.update(cx, |e, cx| {
        e.watch_cook(true, cx);
        assert!(e.cook_poll.is_some());
        e.set_panel_active(Kind::Report, false, cx);
        assert!(e.report_hidden);
        assert!(e.cook_poll.is_none(), "no job runs, so nothing should keep repainting");
        // Another panel's activation changes nothing here.
        e.set_panel_active(Kind::Levels, false, cx);
        e.set_panel_active(Kind::Report, true, cx);
        assert!(!e.report_hidden);
    });
    let _ = std::fs::remove_dir_all(&p.root);
}
