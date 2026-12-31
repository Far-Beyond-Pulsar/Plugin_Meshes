//! The left column: the plant's building blocks, one card each, and the leaves and twigs of the open ones.

use std::collections::HashSet;
use std::ops::Range;
use std::sync::Arc;

use gpui::prelude::FluentBuilder as _;
use gpui::*;
use ui::button::{Button, ButtonVariants as _};
use ui::dropdown::Dropdown;
use ui::input::TextInput;
use ui::scroll::Scrollbar;
use ui::tooltip::Tooltip;
use ui::{
    ActiveTheme as _, Icon, IconName, Sizable as _, StyledExt as _, h_flex, v_flex, v_virtual_list,
};

use crate::editor::{CladeEditor, Rows, Same};
use crate::look::{PartRow, PartRows, Selection, Sort, columns};
use crate::model::{Model, Picture};
use crate::picture::well;
use crate::region::Region;
use crate::words;

const CARD: f32 = 88.0;
const HEADING: f32 = 30.0;
/// The tiles' least side, the gap between them, and what lies left and right of them.
const TILE: f32 = 54.0;
const GAP: f32 = 5.0;
const INDENT: f32 = 26.0;
const MARGIN: f32 = 16.0;

/// What the rows are made from: the model, the open blocks, the search, the sort, the distance and the columns.
#[derive(PartialEq)]
pub(crate) struct Key {
    model: Same,
    open: HashSet<usize>,
    query: String,
    sort: Sort,
    distance: usize,
    columns: usize,
    tile: f32,
}

pub(crate) type Laid = Rows<Key, PartRows>;

impl CladeEditor {
    /// The rows. They are of three heights, so the list is a `v_virtual_list`: only the ones on screen are built.
    pub(crate) fn parts_list(
        &mut self,
        model: &Arc<Model>,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let (columns, tile) = columns(self.widths(cx).0 - INDENT - MARGIN, TILE, GAP);
        let look = &self.look;
        // Only the costliest order depends on the distance.
        let distance = if look.sort == Sort::Costliest {
            look.distance
        } else {
            0
        };
        let key = Key {
            model: Same(model.clone()),
            open: look.open.clone(),
            query: look.query.clone(),
            sort: look.sort,
            distance,
            columns,
            tile,
        };
        self.parts.lay(key, || {
            let list = PartRows::of(model, look, columns);
            let heights = list
                .rows
                .iter()
                .map(|row| match row {
                    PartRow::Block(_) => CARD,
                    PartRow::Heading { .. } => HEADING,
                    PartRow::Tiles(_) => tile + GAP,
                })
                .collect();
            (list, heights)
        });
        if std::mem::take(&mut self.parts.reveal) {
            let row = match self.look.selection {
                Selection::Plant => None,
                Selection::Block { block, .. } => self.parts.list.row_of_block(block),
                Selection::Piece(piece) => self.parts.list.row_of(piece),
            };
            if let Some(row) = row {
                self.parts
                    .scroll
                    .0
                    .scroll_to_item(row, ScrollStrategy::Nearest);
            }
        }
        if self.parts.list.rows.is_empty() {
            div()
                .p_3()
                .text_color(cx.theme().muted_foreground)
                .child(if model.blocks.is_empty() {
                    rust_i18n::t!("Clade.Parts.None").to_string()
                } else {
                    rust_i18n::t!("Clade.Parts.NoMatch").to_string()
                })
                .into_any_element()
        } else {
            let rows = model.clone();
            div()
                .size_full()
                .relative()
                .child(
                    v_virtual_list(
                        cx.entity(),
                        "clade-parts",
                        self.parts.sizes.clone(),
                        move |this, range, window, cx| {
                            this.part_rows(&rows, range, tile, window, cx)
                        },
                    )
                    .track_scroll(&self.parts.scroll.0),
                )
                .child(div().absolute().inset_0().child(Scrollbar::vertical(
                    &self.parts.scroll.1,
                    &self.parts.scroll.0,
                )))
                .into_any_element()
        }
    }

    pub(crate) fn parts_column(
        &mut self,
        model: &Arc<Model>,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let theme = cx.theme().clone();
        v_flex()
            .size_full()
            .child(
                h_flex()
                    .flex_none()
                    .px_3()
                    .pt_2p5()
                    .pb_2()
                    .gap_2()
                    .items_baseline()
                    .child(
                        div()
                            .font_semibold()
                            .child(rust_i18n::t!("Clade.Parts.Title").to_string()),
                    )
                    .child(
                        div()
                            .min_w_0()
                            .truncate()
                            .text_color(theme.muted_foreground)
                            .child(words::parts(model)),
                    ),
            )
            .child(
                h_flex()
                    .w_full()
                    .flex_none()
                    .px_3()
                    .pb_2p5()
                    .gap_2()
                    .child(
                        TextInput::new(&self.find)
                            .small()
                            .flex_1()
                            .min_w_0()
                            .cleanable()
                            .prefix(
                                Icon::new(IconName::Search)
                                    .xsmall()
                                    .text_color(theme.muted_foreground),
                            ),
                    )
                    .child(
                        div()
                            .flex_none()
                            .w(px(118.0))
                            .child(Dropdown::new(&self.sort).small()),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .child(Region::view(&self.regions.parts)),
            )
    }

    fn part_rows(
        &mut self,
        model: &Arc<Model>,
        range: Range<usize>,
        tile: f32,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Vec<AnyElement> {
        let list = self.parts.list.clone();
        let theme = cx.theme().clone();
        let under = |height: f32| {
            h_flex().w_full().h(px(height)).pl(px(INDENT - 8.0)).child(
                div()
                    .flex_none()
                    .h_full()
                    .w(px(8.0))
                    .border_l_1()
                    .border_color(theme.border),
            )
        };
        list.rows[range]
            .iter()
            .map(|row| match row {
                PartRow::Block(block) => self.card(model, *block, window, cx).into_any_element(),
                PartRow::Heading { leaf, block, count } => under(HEADING)
                    .items_center()
                    .text_color(theme.muted_foreground)
                    .child(words::pieces_heading(*leaf, &model.blocks[*block], *count))
                    .into_any_element(),
                PartRow::Tiles(pieces) => {
                    under(tile + GAP)
                        .child(h_flex().gap(px(GAP)).children(
                            list.pieces[pieces.clone()].iter().map(|&piece| {
                                self.tile("part", model, piece, tile, true, window, cx)
                            }),
                        ))
                        .into_any_element()
                }
            })
            .collect()
    }

    fn card(
        &mut self,
        model: &Arc<Model>,
        block: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let theme = cx.theme().clone();
        let b = &model.blocks[block];
        let at = &model.at[self.look.distance];
        let cost = at.triangles.get(block).copied().unwrap_or(0);
        let share = cost as f32 / at.total().max(1) as f32;
        let open = self.look.open.contains(&block);
        let selected =
            matches!(self.look.selection, Selection::Block { block: now, .. } if now == block);
        let picture = self.thumb(
            Picture::Block {
                prototype: b.prototype,
                level: 0,
            },
            68.0,
            window,
            cx,
        );
        div().w_full().h(px(CARD)).px_2().pb_1().child(
            h_flex()
                .id(("clade-block", block))
                .debug_selector(move || format!("block-{block}"))
                .size_full()
                .p_1p5()
                .gap_2p5()
                .items_center()
                .rounded(theme.radius)
                .border_1()
                .border_color(if selected {
                    theme.list_active_border
                } else {
                    theme.transparent
                })
                .when(selected, |card| card.bg(theme.list_active))
                .when(!selected, |card| {
                    card.hover(|card| card.bg(theme.list_hover))
                })
                .cursor_pointer()
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.act(cx, |look, model| look.click_block(block, model))
                }))
                .child(
                    div()
                        .flex_none()
                        .size(px(68.0))
                        .rounded(theme.radius)
                        .overflow_hidden()
                        .bg(well(cx))
                        .child(picture),
                )
                .child(
                    v_flex()
                        .flex_1()
                        .min_w_0()
                        .child(div().truncate().font_semibold().child(b.name.clone()))
                        .child(
                            div()
                                .truncate()
                                .text_xs()
                                .text_color(theme.muted_foreground)
                                .child(format!(
                                    "{}, {}",
                                    words::copies(b.copies.into()),
                                    words::size(b.size)
                                )),
                        )
                        .child(
                            div()
                                .truncate()
                                .text_xs()
                                .text_color(theme.muted_foreground)
                                .child(if at.whole.is_some() {
                                    rust_i18n::t!("Clade.Parts.WholeTree").to_string()
                                } else {
                                    rust_i18n::t!(
                                        "Clade.Parts.Cost",
                                        triangles = words::short(cost),
                                        share = words::percent(share)
                                    )
                                    .to_string()
                                }),
                        )
                        .child(
                            div()
                                .mt_1p5()
                                .w_full()
                                .h(px(4.0))
                                .rounded_full()
                                .overflow_hidden()
                                .bg(theme.muted)
                                .child(div().h_full().w(relative(share)).bg(theme.foreground)),
                        ),
                )
                .child(
                    div()
                        .flex_none()
                        .debug_selector(move || format!("open-{block}"))
                        .child(
                            Button::new(("clade-open", block))
                                .icon(if open {
                                    IconName::ChevronDown
                                } else {
                                    IconName::ChevronRight
                                })
                                .xsmall()
                                .ghost()
                                .tooltip(if open {
                                    rust_i18n::t!("Clade.Parts.Hide").to_string()
                                } else {
                                    rust_i18n::t!("Clade.Parts.Show").to_string()
                                })
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.act(cx, |look, _| {
                                        if !look.open.remove(&block) {
                                            look.open.insert(block);
                                        }
                                    });
                                })),
                        ),
                ),
        )
    }

    /// A piece's thumbnail. `list` names where it stands (the parts list or the atlas).
    #[expect(clippy::too_many_arguments)] // One call each from the two lists.
    pub(crate) fn tile(
        &self,
        list: &'static str,
        model: &Arc<Model>,
        piece: usize,
        side: f32,
        framed: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let theme = cx.theme();
        let p = &model.pieces[piece];
        let selected = self.look.selection == Selection::Piece(piece);
        let tip: SharedString = words::piece_tip(p).into();
        let edge = if selected {
            theme.list_active_border
        } else if framed {
            theme.border
        } else {
            theme.transparent
        };
        div()
            .id((list, piece))
            .debug_selector(move || format!("{list}-{piece}"))
            .relative()
            .flex_none()
            .size(px(side))
            .rounded(theme.radius)
            .overflow_hidden()
            .border_1()
            .border_color(edge)
            .when(framed, |tile| tile.bg(well(cx)))
            .when(selected, |tile| tile.bg(theme.list_active))
            .hover(|tile| tile.border_color(theme.muted_foreground))
            .cursor_pointer()
            .on_click(cx.listener(move |this, _, _, cx| {
                this.act(cx, |look, model| look.pick_piece(piece, model))
            }))
            .tooltip(move |window, cx| Tooltip::new(tip.clone()).build(window, cx))
            .child(self.thumb(
                Picture::Piece {
                    mesh: p.mesh,
                    level: 0,
                },
                side,
                window,
                cx,
            ))
            .into_any_element()
    }
}
