//! The middle: the Viewport and Atlas tabs, what lies over the viewport's renders, and the distance strip under them.

use std::sync::Arc;

use gpui::prelude::FluentBuilder as _;
use gpui::*;
use ui::button::{Button, ButtonGroup};
use ui::slider::Slider;
use ui::tab::{Tab as TabButton, TabBar};
use ui::{ActiveTheme as _, Selectable as _, Sizable as _, StyledExt as _, h_flex, v_flex};

use crate::editor::CladeEditor;
use crate::look::{Compare, Pieces, Tab};
use crate::model::{DISTANCES, Model, Picture};
use crate::words;

const TABS: [(Tab, &str); 2] = [
    (Tab::Viewport, "Clade.Tab.Viewport"),
    (Tab::Atlas, "Clade.Tab.Atlas"),
];

impl CladeEditor {
    pub(crate) fn centre(
        &mut self,
        model: &Arc<Model>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let atlas = self.look.tab == Tab::Atlas;
        v_flex()
            .size_full()
            .border_l_1()
            .border_color(cx.theme().border)
            .child(self.tabs(cx))
            .child(div().flex_1().min_h_0().child(if atlas {
                crate::region::Region::view(&self.regions.atlas).into_any_element()
            } else {
                self.viewport_page(model, window, cx).into_any_element()
            }))
            .when(!atlas, |page| page.child(self.distance_strip(model, cx)))
    }

    fn tabs(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let atlas = self.look.tab == Tab::Atlas;
        let labels = TABS
            .map(|(_, label)| (Some(rust_i18n::t!(label).to_string().into()), false))
            .to_vec();
        TabBar::new("clade-tabs")
            .mini()
            .flex_none()
            .selected_index(
                TABS.iter()
                    .position(|(tab, _)| *tab == self.look.tab)
                    .unwrap_or(0),
            )
            .on_click(cx.listener(|this, picked: &usize, _, cx| {
                let tab = TABS[*picked].0;
                this.act(cx, |look, _| look.tab = tab);
            }))
            .build_tabs(TABS.len(), labels, |i, _, _| {
                TabButton::new(rust_i18n::t!(TABS[i].1).to_string())
            })
            .when(atlas, |bar| bar.suffix(self.atlas_tools(cx)))
    }

    /// The atlas's filter and tile size.
    fn atlas_tools(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let shown = self.look.pieces;
        h_flex()
            .flex_none()
            .pr_3()
            .gap_3()
            .items_center()
            .child(
                ButtonGroup::new("clade-pieces")
                    .outline()
                    .xsmall()
                    .children(Pieces::ALL.map(|pieces| {
                        Button::new(pieces.key())
                            .label(pieces.label())
                            .selected(pieces == shown)
                    }))
                    .on_click(cx.listener(|this, picked: &Vec<usize>, _, cx| {
                        if let Some(pieces) = picked.first().and_then(|&i| Pieces::ALL.get(i)) {
                            this.act(cx, |look, _| look.pieces = *pieces);
                        }
                    })),
            )
            .child(
                h_flex()
                    .gap_2()
                    .items_center()
                    .text_xs()
                    .text_color(cx.theme().muted_foreground)
                    .child(rust_i18n::t!("Clade.Centre.TileSize").to_string())
                    .child(div().w(px(110.0)).child(Slider::new(&self.tile_size))),
            )
    }

    fn viewport_page(
        &mut self,
        model: &Arc<Model>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let theme = cx.theme().clone();
        let compare = self.look.compared(model);
        let viewport = self.viewport(cx);
        let drawn = viewport.is_some();
        let difference = (compare == Compare::Difference).then(|| {
            let side = viewport.as_ref().map_or(0, |v| v.read(cx).side());
            let picture = Picture::Difference {
                distance: self.look.distance as u32,
                side,
            };
            div()
                .absolute()
                .inset_0()
                .p_3()
                .child(self.large(picture, 900.0, window, cx))
        });
        let (original, clade) = self.labels(model, compare);
        let second_left = if compare == Compare::SideBySide {
            Some(relative(0.5))
        } else {
            None
        };
        let key = |color: Hsla, text: String| {
            h_flex()
                .gap_1p5()
                .items_center()
                .child(div().size_2p5().rounded_sm().bg(color))
                .child(text)
        };
        div()
            .relative()
            .size_full()
            .overflow_hidden()
            .bg(crate::picture::well(cx))
            .children(viewport)
            .children(difference)
            .when(!drawn && compare != Compare::Difference, |page| {
                page.child(
                    v_flex()
                        .size_full()
                        .items_center()
                        .justify_center()
                        .px_6()
                        .text_center()
                        .text_color(theme.muted_foreground)
                        .child(rust_i18n::t!("Clade.Centre.NoProject").to_string()),
                )
            })
            .children(original.map(|(title, detail)| {
                div()
                    .absolute()
                    .top_3()
                    .left_3()
                    .child(label("label-original", title, detail, cx))
            }))
            .children(clade.map(|(title, detail)| {
                let at = div()
                    .absolute()
                    .top_3()
                    .child(label("label-clade", title, detail, cx));
                match second_left {
                    Some(left) => at.left(left).ml_3(),
                    None => at.right_3(),
                }
            }))
            .when(drawn, |page| {
                page.child(
                    div()
                        .absolute()
                        .bottom_2()
                        .left_3()
                        .text_xs()
                        .text_color(theme.muted_foreground)
                        .child(if compare.draws_original() && compare.draws_clade() {
                            rust_i18n::t!("Clade.Centre.TurnBoth").to_string()
                        } else {
                            rust_i18n::t!("Clade.Centre.TurnOne").to_string()
                        }),
                )
            })
            .when(compare == Compare::Difference, |page| {
                page.child(
                    h_flex()
                        .absolute()
                        .bottom_2()
                        .right_3()
                        .gap_3()
                        .px_2p5()
                        .py_1()
                        .rounded(theme.radius)
                        .border_1()
                        .border_color(theme.border)
                        .bg(theme.background.opacity(0.88))
                        .text_xs()
                        .child(key(
                            theme.red,
                            rust_i18n::t!("Clade.Centre.Missing").to_string(),
                        ))
                        .child(key(
                            theme.blue,
                            rust_i18n::t!("Clade.Centre.Added").to_string(),
                        )),
                )
            })
    }

    /// The titles over the original's pane and the Clade's, with what each draws.
    pub(crate) fn labels(
        &self,
        model: &Model,
        compare: Compare,
    ) -> (Option<(String, String)>, Option<(String, String)>) {
        let at = &model.at[self.look.distance];
        let original = model
            .original
            .as_ref()
            .filter(|_| compare.draws_original())
            .map(|o| {
                (
                    rust_i18n::t!("Clade.Centre.OriginalMesh").to_string(),
                    words::triangles(o.triangles),
                )
            });
        let only = self.look.block(model).filter(|_| self.look.only);
        let clade = if compare == Compare::Difference {
            Some((
                rust_i18n::t!("Clade.Mode.Difference").to_string(),
                model.matches[self.look.distance].map_or_else(
                    || rust_i18n::t!("Clade.Centre.Comparing").to_string(),
                    |m| {
                        rust_i18n::t!(
                            "Clade.Centre.OutlineMatches",
                            share = words::percent(m.outline)
                        )
                        .to_string()
                    },
                ),
            ))
        } else {
            compare.draws_clade().then(|| match only {
                Some(block) => (
                    model.blocks[block].name.clone(),
                    words::triangles(at.triangles[block]),
                ),
                None => (
                    rust_i18n::t!(
                        "Clade.Centre.CladeAt",
                        at = words::metres(self.look.metres())
                    )
                    .to_string(),
                    words::triangles(at.total()),
                ),
            })
        };
        (original, clade)
    }

    fn distance_strip(&mut self, model: &Arc<Model>, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme().clone();
        let original = model.original.as_ref().map(|o| o.triangles);
        let most = model
            .at
            .iter()
            .map(|at| at.total())
            .chain(original)
            .max()
            .unwrap_or(0)
            .max(1) as f32;
        let bar = |n: u64, color: Hsla| {
            div()
                .h(px(6.0))
                .rounded_sm()
                .w(relative(n as f32 / most))
                .bg(color)
        };
        let cards = DISTANCES.iter().enumerate().map(|(i, &metres)| {
            let clade = model.at[i].total();
            let selected = i == self.look.distance;
            let factor = original.map(|o| words::factor(clade, o));
            let heavier = factor.as_ref().is_some_and(|(_, heavier)| *heavier);
            v_flex()
                .id(("clade-distance", i))
                .debug_selector(move || format!("distance-{i}"))
                .flex_1()
                .min_w_0()
                .px_2p5()
                .py_2()
                .gap_1p5()
                .rounded(theme.radius)
                .border_1()
                .border_color(if selected {
                    theme.list_active_border
                } else {
                    theme.border
                })
                .when(selected, |card| card.bg(theme.list_active))
                .when(!selected, |card| {
                    card.hover(|card| card.bg(theme.list_hover))
                })
                .cursor_pointer()
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.act(cx, |look, model| look.look_from(i, model))
                }))
                .child(
                    h_flex()
                        .justify_between()
                        .gap_1()
                        .child(
                            div().min_w_0().truncate().child(
                                rust_i18n::t!(
                                    "Clade.Centre.Away",
                                    distance = words::metres(metres)
                                )
                                .to_string(),
                            ),
                        )
                        .children(factor.map(|(text, heavier)| {
                            div()
                                .flex_none()
                                .font_semibold()
                                .text_color(if heavier { theme.danger } else { theme.success })
                                .child(text)
                        })),
                )
                .child(
                    v_flex()
                        .gap(px(3.0))
                        .children(original.map(|o| bar(o, theme.muted_foreground.opacity(0.6))))
                        .child(bar(
                            clade,
                            if heavier {
                                theme.danger
                            } else {
                                theme.foreground
                            },
                        )),
                )
                .child(
                    div()
                        .truncate()
                        .text_xs()
                        .text_color(theme.muted_foreground)
                        .child(match original {
                            Some(o) => rust_i18n::t!(
                                "Clade.Words.Of",
                                part = words::short(clade),
                                whole = words::short(o)
                            )
                            .to_string(),
                            None => rust_i18n::t!("Clade.Count.Triangles", n = words::short(clade))
                                .to_string(),
                        }),
                )
        });
        v_flex()
            .flex_none()
            .w_full()
            .px_3()
            .pt_2p5()
            .pb_3()
            .border_t_1()
            .border_color(theme.border)
            .child(div().font_semibold().child(words::verdict(
                self.look.metres(),
                model.at[self.look.distance].total(),
                original,
            )))
            .child(div().text_xs().text_color(theme.muted_foreground).child(
                if original.is_some() {
                    rust_i18n::t!("Clade.Centre.BarsHint").to_string()
                } else {
                    rust_i18n::t!("Clade.Centre.PickHint").to_string()
                },
            ))
            .child(h_flex().w_full().mt_2().gap_2().children(cards))
    }
}

/// A title over a pane. The pointer passes through it.
fn label(id: &'static str, title: String, detail: String, cx: &App) -> impl IntoElement {
    let theme = cx.theme();
    v_flex()
        .debug_selector(move || id.into())
        .px_2p5()
        .py_1p5()
        .rounded(theme.radius)
        .border_1()
        .border_color(theme.border)
        .bg(theme.background.opacity(0.88))
        .child(div().font_semibold().child(title))
        .child(
            div()
                .text_xs()
                .text_color(theme.muted_foreground)
                .child(detail),
        )
}
