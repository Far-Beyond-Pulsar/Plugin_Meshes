//! The Atlas tab: the whole tree at each distance, each building block at every detail level, and every piece. One
//! virtual list, so only the rows on screen are built however many pieces the plant has.

use std::ops::Range;
use std::sync::Arc;

use gpui::prelude::FluentBuilder as _;
use gpui::*;
use ui::scroll::{Scrollbar, ScrollbarState};
use ui::{ActiveTheme as _, StyledExt as _, h_flex, v_flex, v_virtual_list};

use crate::editor::{CladeEditor, Rows, Same};
use crate::look::{AtlasRow, AtlasRows, Compare, Pieces, Selection, Tab, columns};
use crate::model::{DISTANCES, Model, Picture};
use crate::words;

const TITLE: f32 = 64.0;
/// The column the blocks' names stand in, and what lies left and right of the page.
const NAMES: f32 = 132.0;
const MARGIN: f32 = 18.0;
const GAP: f32 = 3.0;
/// Two lines of text under a tree, one under a level, and the level lane's scrollbar.
const TREE_TEXT: f32 = 48.0;
const LEVEL_TEXT: f32 = 26.0;
const LANE_BAR: f32 = 14.0;
/// Trees are taller than wide.
const TREE_TALL: f32 = 1.25;
/// From this size a tile has room for its triangles.
const COUNTED: f32 = 84.0;

#[derive(PartialEq)]
pub(crate) struct Key {
    model: Same,
    pieces: Pieces,
    columns: usize,
    /// The tree cells', the level cells' and the tiles' sides.
    sides: [f32; 3],
}

/// The atlas's rows, and where each block's lane of levels is scrolled to.
#[derive(Default)]
pub(crate) struct Laid {
    pub rows: Rows<Key, AtlasRows>,
    pub lanes: Vec<(ScrollHandle, ScrollbarState)>,
    pub reveal: bool,
}

impl CladeEditor {
    pub(crate) fn atlas_page(
        &mut self,
        model: &Arc<Model>,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let width = (self.widths(cx).1 - 2.0 * MARGIN).max(200.0);
        let trees = DISTANCES.len() as f32 + if model.original.is_some() { 1.0 } else { 0.0 };
        let tree = ((width - 8.0 * (trees - 1.0)) / trees).min(260.0);
        let level = (self.look.tile * 1.9).clamp(92.0, 220.0);
        let (columns, tile) = columns(width - NAMES, self.look.tile, GAP);
        let shown = self.look.pieces;
        self.atlas.rows.lay(
            Key {
                model: Same(model.clone()),
                pieces: shown,
                columns,
                sides: [tree, level, tile],
            },
            || {
                let list = AtlasRows::of(model, shown, columns);
                let heights = list
                    .rows
                    .iter()
                    .map(|row| match row {
                        AtlasRow::TreesTitle
                        | AtlasRow::BlocksTitle
                        | AtlasRow::PiecesTitle { .. } => TITLE,
                        AtlasRow::Trees => tree * TREE_TALL + TREE_TEXT,
                        AtlasRow::Levels(_) => level + LEVEL_TEXT + LANE_BAR,
                        AtlasRow::Tiles { first, .. } => {
                            tile + GAP + if first.is_some() { 10.0 } else { 0.0 }
                        }
                    })
                    .collect();
                (list, heights)
            },
        );
        self.atlas
            .lanes
            .resize_with(model.blocks.len(), Default::default);
        if std::mem::take(&mut self.atlas.reveal) {
            let list = &self.atlas.rows.list;
            let row = match self.look.selection {
                Selection::Plant => None,
                Selection::Block { block, level } => {
                    self.atlas.lanes[block].0.scroll_to_item(level);
                    list.rows
                        .iter()
                        .position(|row| *row == AtlasRow::Levels(block))
                }
                Selection::Piece(piece) => {
                    let at = list.pieces.iter().position(|&p| p == piece);
                    at.and_then(|at| list.rows.iter().position(|row| matches!(row, AtlasRow::Tiles { pieces, .. } if pieces.contains(&at))))
                }
            };
            if let Some(row) = row {
                self.atlas
                    .rows
                    .scroll
                    .0
                    .scroll_to_item(row, ScrollStrategy::Nearest);
            }
        }
        let (rows, sides) = (model.clone(), [tree, level, tile]);
        let scroll = &self.atlas.rows.scroll;
        div()
            .size_full()
            .relative()
            .bg(crate::picture::well(cx))
            .child(
                v_virtual_list(
                    cx.entity(),
                    "clade-atlas",
                    self.atlas.rows.sizes.clone(),
                    move |this, range, window, cx| this.atlas_rows(&rows, range, sides, window, cx),
                )
                .track_scroll(&scroll.0),
            )
            .child(
                div()
                    .absolute()
                    .inset_0()
                    .child(Scrollbar::vertical(&scroll.1, &scroll.0)),
            )
    }

    fn atlas_rows(
        &mut self,
        model: &Arc<Model>,
        range: Range<usize>,
        [tree, level, tile]: [f32; 3],
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Vec<AnyElement> {
        let list = self.atlas.rows.list.clone();
        let border = cx.theme().border;
        let title = |title: String, detail: String, cx: &App| {
            v_flex()
                .h(px(TITLE))
                .px(px(MARGIN))
                .pb_2()
                .justify_end()
                .child(div().text_base().font_semibold().child(title))
                .child(div().text_color(cx.theme().muted_foreground).child(detail))
                .into_any_element()
        };
        let lane = || {
            h_flex()
                .w_full()
                .px(px(MARGIN))
                .items_start()
                .border_color(border)
        };
        list.rows[range]
            .iter()
            .map(|row| match row {
                AtlasRow::TreesTitle => title(
                    rust_i18n::t!("Clade.Inspector.WholeTree").to_string(),
                    if model.original.is_some() {
                        rust_i18n::t!("Clade.Atlas.TreesBoth").to_string()
                    } else {
                        rust_i18n::t!("Clade.Atlas.Trees").to_string()
                    },
                    cx,
                ),
                AtlasRow::Trees => {
                    let original = model.original.is_some().then_some(None);
                    let cells: Vec<_> = original
                        .into_iter()
                        .chain((0..DISTANCES.len()).map(Some))
                        .map(|at| self.tree_cell(model, at, tree, window, cx))
                        .collect();
                    h_flex()
                        .px(px(MARGIN))
                        .gap_2()
                        .children(cells)
                        .into_any_element()
                }
                AtlasRow::BlocksTitle => title(
                    rust_i18n::t!("Clade.Atlas.Blocks").to_string(),
                    rust_i18n::t!("Clade.Atlas.BlocksDetail").to_string(),
                    cx,
                ),
                AtlasRow::Levels(block) => {
                    let b = &model.blocks[*block];
                    let cells: Vec<_> = (0..b.levels.len())
                        .map(|n| self.level_cell("level", model, *block, n, level, window, cx))
                        .collect();
                    let (handle, bar) = &self.atlas.lanes[*block];
                    let levels = sideways(
                        h_flex()
                            .id(("clade-levels", *block))
                            .size_full()
                            .pb(px(LANE_BAR))
                            .gap_1()
                            .track_scroll(handle),
                    )
                    .children(cells);
                    lane()
                        .h(px(level + LEVEL_TEXT + LANE_BAR))
                        .border_t_1()
                        .child(
                            names(b.name.clone(), words::copies(b.copies.into()), cx)
                                .h_full()
                                .justify_center(),
                        )
                        .child(
                            div()
                                .relative()
                                .flex_1()
                                .min_w_0()
                                .h_full()
                                .child(levels)
                                .child(
                                    div()
                                        .absolute()
                                        .inset_0()
                                        .child(Scrollbar::horizontal(bar, handle)),
                                ),
                        )
                        .into_any_element()
                }
                AtlasRow::PiecesTitle { count } => title(
                    rust_i18n::t!("Clade.Atlas.Pieces").to_string(),
                    rust_i18n::t!(
                        "Clade.Atlas.PiecesDetail",
                        shapes = words::shapes(*count as u64)
                    )
                    .to_string(),
                    cx,
                ),
                AtlasRow::Tiles {
                    block,
                    first,
                    pieces,
                } => {
                    let tiles: Vec<_> = list.pieces[pieces.clone()]
                        .iter()
                        .map(|&piece| self.atlas_tile(model, piece, tile, window, cx))
                        .collect();
                    lane()
                        .when(first.is_some(), |lane| lane.border_t_1().pt(px(9.0)))
                        .child(match first {
                            Some(count) => names(
                                model.blocks[*block].name.clone(),
                                words::shapes(*count as u64),
                                cx,
                            ),
                            None => div().flex_none().w(px(NAMES)),
                        })
                        .child(h_flex().gap(px(GAP)).children(tiles))
                        .into_any_element()
                }
            })
            .collect()
    }

    /// The whole tree as drawn from a distance, or (`None`) the original.
    fn tree_cell(
        &self,
        model: &Arc<Model>,
        at: Option<usize>,
        side: f32,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let theme = cx.theme().clone();
        let original = model.original.as_ref().map(|o| o.triangles);
        let (picture, title, triangles) = match at {
            Some(i) => (
                Picture::Plant { distance: i as u32 },
                words::metres(DISTANCES[i]),
                model.at[i].total(),
            ),
            None => (
                Picture::Original,
                rust_i18n::t!("Clade.Centre.OriginalMesh").to_string(),
                original.unwrap_or(0),
            ),
        };
        let heavier = at.is_some() && original.is_some_and(|o| words::factor(triangles, o).1);
        let selected = self.look.selection == Selection::Plant && at == Some(self.look.distance);
        let index = at.map_or(0, |i| i + 1);
        cell(("clade-tree", index), selected, &theme)
            .debug_selector(move || format!("tree-{index}"))
            .w(px(side))
            .on_click(cx.listener(move |this, _, _, cx| {
                this.act(cx, |look, model| {
                    look.pick_plant();
                    match at {
                        Some(i) => look.look_from(i, model),
                        // The original is looked at in the viewport, beside the Clade.
                        None => (look.compare, look.tab) = (Compare::SideBySide, Tab::Viewport),
                    }
                });
            }))
            .child(div().w_full().h(px(side * TREE_TALL)).child(self.thumb(
                picture,
                side * TREE_TALL,
                window,
                cx,
            )))
            .child(div().font_semibold().child(title))
            .child(
                div()
                    .text_xs()
                    .text_color(if heavier {
                        theme.danger
                    } else {
                        theme.muted_foreground
                    })
                    .child(
                        rust_i18n::t!("Clade.Count.Triangles", n = words::short(triangles))
                            .to_string(),
                    ),
            )
            .into_any_element()
    }

    /// A block at one detail level. `list` names where it stands (the atlas or the inspector's strip).
    #[expect(clippy::too_many_arguments)] // One call each from the atlas and the inspector.
    pub(crate) fn level_cell(
        &self,
        list: &'static str,
        model: &Arc<Model>,
        block: usize,
        level: usize,
        side: f32,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let theme = cx.theme().clone();
        let b = &model.blocks[block];
        let selected = self.look.selection == Selection::Block { block, level };
        cell((list, block * 64 + level), selected, &theme)
            .debug_selector(move || format!("{list}-{block}-{level}"))
            .w(px(side))
            .on_click(cx.listener(move |this, _, _, cx| {
                this.act(cx, |look, _| look.pick_level(block, level))
            }))
            .child(div().size(px(side - 2.0)).child(self.thumb(
                Picture::Block {
                    prototype: b.prototype,
                    level: level as u32,
                },
                side,
                window,
                cx,
            )))
            .child(
                div()
                    .text_xs()
                    .text_color(if selected {
                        theme.foreground
                    } else {
                        theme.muted_foreground
                    })
                    .child(words::short(b.levels[level].triangles)),
            )
            .into_any_element()
    }

    fn atlas_tile(
        &self,
        model: &Arc<Model>,
        piece: usize,
        side: f32,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let tile = self.tile("atlas", model, piece, side, false, window, cx);
        if side <= COUNTED {
            return tile;
        }
        let count = words::short(model.pieces[piece].levels[0].triangles);
        div()
            .relative()
            .flex_none()
            .size(px(side))
            .child(tile)
            .child(
                div()
                    .absolute()
                    .right_1()
                    .bottom_0p5()
                    .text_xs()
                    .text_color(cx.theme().muted_foreground)
                    .child(count),
            )
            .into_any_element()
    }
}

/// Scrolls `lane` by a sideways wheel only: an ordinary one goes on to the page it is in.
pub(crate) fn sideways(lane: Stateful<Div>) -> Stateful<Div> {
    let mut lane = lane.overflow_x_scroll();
    lane.style().restrict_scroll_to_axis = Some(true);
    lane
}

/// A clickable picture with text under it.
fn cell(id: impl Into<ElementId>, selected: bool, theme: &ui::Theme) -> Stateful<Div> {
    v_flex()
        .id(id)
        .flex_none()
        .items_center()
        .pb_1p5()
        .rounded(theme.radius)
        .overflow_hidden()
        .border_1()
        .border_color(if selected {
            theme.list_active_border
        } else {
            theme.transparent
        })
        .when(selected, |cell| cell.bg(theme.list_active))
        .when(!selected, |cell| {
            cell.hover(|cell| cell.border_color(theme.muted_foreground))
        })
        .cursor_pointer()
}

/// The left end of a lane: a block's name and a count.
fn names(name: String, count: String, cx: &App) -> Div {
    v_flex()
        .flex_none()
        .w(px(NAMES))
        .pr_2()
        .child(div().truncate().font_semibold().child(name))
        .child(
            div()
                .truncate()
                .text_xs()
                .text_color(cx.theme().muted_foreground)
                .child(count),
        )
}
