//! The right column: the whole tree and what needs attention, or the selected building block, or the selected piece.

use std::sync::Arc;

use gpui::prelude::FluentBuilder as _;
use gpui::*;
use ui::button::{Button, ButtonVariants as _};
use ui::scroll::Scrollbar;
use ui::skeleton::Skeleton;
use ui::{h_flex, v_flex, ActiveTheme as _, Icon, IconName, Sizable as _, StyledExt as _};

use crate::atlas::sideways;
use crate::editor::CladeEditor;
use crate::look::Selection;
use crate::model::{Concern, Model, Picture};
use crate::words::{self, group, percent, short};

impl CladeEditor {
    pub(crate) fn inspector(&mut self, model: &Arc<Model>, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let sections = match self.look.selection {
            Selection::Plant => self.whole_tree(model, cx),
            Selection::Block { block, level } => self.block_page(model, block, level, window, cx),
            Selection::Piece(piece) => self.piece_page(model, piece, window, cx),
        };
        let (handle, bar) = &self.inspector_scroll;
        div()
            .relative()
            .size_full()
            .child(div().id("clade-inspector").size_full().overflow_y_scroll().track_scroll(handle).children(sections))
            .child(div().absolute().inset_0().child(Scrollbar::vertical(bar, handle)))
    }

    fn whole_tree(&mut self, model: &Arc<Model>, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let at = &model.at[self.look.distance];
        let original = model.original.as_ref().map(|o| o.triangles);
        let muted = cx.theme().muted_foreground;
        let title = section(cx).child(heading("Whole tree")).child(div().text_color(muted).child(match original {
            Some(_) => words::compared(self.look.metres()),
            None => "There is no original mesh beside this plant to compare it with.".to_string(),
        }));
        let measured = model.matches[self.look.distance];
        // A number still being measured is a shape, never a dash; one that can't be is left out.
        let match_row = |name: &'static str, value: Option<String>, cx: &App| match value {
            Some(value) => Some(row(name, value, cx).into_any_element()),
            None if self.measuring.is_some() => Some(h_flex().py_1().justify_between().child(div().text_color(muted).child(name)).child(Skeleton::new().h_3().w(px(48.0)).rounded_sm()).into_any_element()),
            None => None,
        };
        let (drawn, leaves): (u64, u64) = (at.leaves_drawn.iter().sum(), at.leaves.iter().sum());
        let merged: u32 = at.merged.iter().sum();
        let copies: u32 = model.blocks.iter().map(|b| b.copies).sum();
        let numbers = section(cx)
            .child(subheading(if original.is_some() { "Does it match?" } else { "What it draws" }))
            .children(original.and_then(|_| match_row("Same outline", measured.map(|m| percent(m.outline)), cx)))
            .children(original.and_then(|_| match_row("Area it covers", measured.map(|m| words::area(&m)), cx)))
            .children(drawn_as(at.whole.is_some(), (merged, copies), (drawn, leaves), cx))
            .child(match original {
                Some(o) => row("Triangles", format!("{} the original", words::factor(at.total(), o).0), cx),
                None => row("Triangles", group(at.total()), cx),
            });
        let concerns: Vec<AnyElement> = model.concerns.iter().enumerate().map(|(i, concern)| self.concern(i, concern, cx)).collect();
        let attention = section(cx).child(subheading("Needs attention")).map(|s| if concerns.is_empty() { s.child(div().text_color(muted).child("Nothing right now.")) } else { s.child(v_flex().gap_2().children(concerns)) });
        vec![title.into_any_element(), numbers.into_any_element(), attention.into_any_element(), self.build_details(model, cx)]
    }

    fn concern(&self, index: usize, concern: &Concern, cx: &mut Context<Self>) -> AnyElement {
        let theme = cx.theme().clone();
        let show = concern.show;
        h_flex()
            .id(("clade-concern", index))
            .debug_selector(move || format!("concern-{index}"))
            .w_full()
            .p_2()
            .gap_2()
            .items_start()
            .rounded(theme.radius)
            .border_1()
            .border_color(theme.border)
            .hover(|item| item.bg(theme.list_hover))
            .cursor_pointer()
            .on_click(cx.listener(move |this, _, _, cx| this.act(cx, |look, model| look.show(show, model))))
            .child(div().flex_none().pt_0p5().child(Icon::new(IconName::TriangleAlert).small().text_color(if concern.serious { theme.danger } else { theme.warning })))
            .child(v_flex().flex_1().min_w_0().child(div().font_semibold().child(concern.title.clone())).child(div().text_color(theme.muted_foreground).child(concern.detail.clone())))
            .into_any_element()
    }

    fn block_page(&mut self, model: &Arc<Model>, block: usize, level: usize, window: &mut Window, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let b = &model.blocks[block];
        let at = &model.at[self.look.distance];
        let here = words::metres(self.look.metres());
        let muted = cx.theme().muted_foreground;
        let drawn = self.look.drawn_level(block, model);
        let title = section(cx).child(back("Whole tree", cx, |look, _| look.pick_plant())).child(heading(b.name.clone()).mt_2()).child(div().text_color(muted).child(words::placed(b)));
        let wide = self.widths(cx).2;
        let cells: Vec<_> = (0..b.levels.len()).map(|n| self.level_cell("strip", model, block, n, 76.0, window, cx)).collect();
        let strip = &self.levels_scroll;
        let shown = &b.levels[level];
        let levels = section(cx)
            .child(subheading("Detail levels"))
            .child(large_well(cx).w_full().h(px(wide / 1.25)).child(self.large(Picture::Block { prototype: b.prototype, level: level as u32 }, wide, window, cx)))
            .child(
                div()
                    .relative()
                    .mt_2()
                    .w_full()
                    .child(sideways(h_flex().id("clade-strip").w_full().pb_3().gap_1p5().track_scroll(&strip.0)).children(cells))
                    .child(div().absolute().inset_0().child(Scrollbar::horizontal(&strip.1, &strip.0))),
            )
            .child(row("Triangles in this level", group(shown.triangles), cx))
            .child(row("Used from", words::used_from(shown.used_from), cx))
            .child(row(format!("At {here} the tree uses"), if drawn == level { "This level".to_string() } else { format!("Level {} of {}", drawn + 1, b.levels.len()) }, cx));
        let leaves = at.leaves.get(block).copied().unwrap_or(0);
        let tree = section(cx)
            .child(subheading(format!("In the tree at {here}")))
            .child(row("Copies", group(b.copies.into()), cx))
            .when(at.whole.is_none(), |s| s.child(row("Triangles, all copies", group(at.triangles[block]), cx)))
            .children(drawn_as(at.whole.is_some(), (at.merged.get(block).copied().unwrap_or(0), b.copies), (at.leaves_drawn[block], leaves), cx));
        vec![title.into_any_element(), levels.into_any_element(), tree.into_any_element(), self.build_details(model, cx)]
    }

    fn piece_page(&mut self, model: &Arc<Model>, piece: usize, window: &mut Window, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let p = &model.pieces[piece];
        let block = p.block;
        let name = &model.blocks[block].name;
        let muted = cx.theme().muted_foreground;
        let title = section(cx)
            .child(back(format!("Back to {name}"), cx, move |look, model| look.pick_block(block, model)))
            .child(heading(p.name.clone()).mt_2())
            .child(div().text_color(muted).child(format!("One piece of {name}")))
            .child(large_well(cx).mt_2().mx_auto().size(px(250.0_f32.min(self.widths(cx).2 - 28.0))).child(self.large(Picture::Piece { mesh: p.mesh, level: 0 }, 250.0, window, cx)));
        let numbers = section(cx)
            .child(row("Copies in the tree", group(p.copies), cx))
            .child(row("Full detail", words::triangles(p.levels[0].triangles), cx))
            .children(p.levels.last().map(|simplest| row("Simplest", words::triangles(simplest.triangles), cx)))
            .child(row("Size", words::piece_size(p.size), cx));
        vec![title.into_any_element(), numbers.into_any_element()]
    }

    /// What the build made, folded, and the way to the settings it is drawn with.
    fn build_details(&mut self, model: &Arc<Model>, cx: &mut Context<Self>) -> AnyElement {
        let open = self.details_open;
        let doc = self.doc.clone();
        let bytes: u64 = doc.iter().flat_map(|d| [d.cooked.as_ref().map(|c| c.info.bytes), d.composed.as_ref().map(|c| c.info.bytes)]).flatten().sum();
        let detail: u64 = model.blocks.iter().map(|b| b.levels.first().map_or(0, |l| l.triangles) * u64::from(b.copies)).sum();
        section(cx)
            .child(
                h_flex()
                    .id("clade-details")
                    .debug_selector(|| "details".into())
                    .gap_1()
                    .items_center()
                    .cursor_pointer()
                    .text_color(if open { cx.theme().foreground } else { cx.theme().muted_foreground })
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.details_open = !this.details_open;
                        cx.notify();
                    }))
                    .child(Icon::new(if open { IconName::ChevronDown } else { IconName::ChevronRight }).xsmall())
                    .child("Build details"),
            )
            .when(open, |s| {
                s.child(
                    v_flex()
                        .pt_1()
                        .when(bytes > 0, |s| s.child(row("File size", words::megabytes(bytes), cx)))
                        .child(row("Pieces stored", group(model.pieces.len() as u64), cx))
                        .child(row("Source detail", format!("{} triangles", short(detail)), cx))
                        .child(h_flex().pt_1().child(Button::new("clade-settings").icon(IconName::Settings).label("Clade settings").xsmall().ghost().tooltip("How every Clade of the project is drawn, in Project Settings").on_click(|_, window, cx| window.dispatch_action(Box::new(ui_common::menu::Settings), cx)))),
                )
            })
            .into_any_element()
    }
}

fn section(cx: &App) -> Div {
    v_flex().w_full().px_3p5().py_3().border_b_1().border_color(cx.theme().border)
}

fn heading(text: impl Into<SharedString>) -> Div {
    div().text_base().font_semibold().child(text.into())
}

fn subheading(text: impl Into<SharedString>) -> Div {
    div().pb_1().font_semibold().child(text.into())
}

fn row(name: impl Into<SharedString>, value: impl Into<SharedString>, cx: &App) -> Div {
    h_flex().w_full().py_1().gap_2().justify_between().child(div().text_color(cx.theme().muted_foreground).child(name.into())).child(div().flex_none().child(value.into()))
}

fn large_well(cx: &App) -> Div {
    div().rounded(cx.theme().radius).overflow_hidden().bg(crate::picture::well(cx))
}

/// The button one step up.
fn back(label: impl Into<SharedString>, cx: &mut Context<CladeEditor>, to: impl Fn(&mut crate::look::Look, &Model) + 'static) -> Div {
    h_flex().child(div().debug_selector(|| "back".into()).child(Button::new("clade-back").label(label).small().outline().on_click(cx.listener(move |this, _, _, cx| this.act(cx, |look, model| to(look, model))))))
}

/// How the pieces are drawn: each leaf by itself, merged into whole branches, or the plant as one mesh.
fn drawn_as(whole: bool, (merged, copies): (u32, u32), (drawn, leaves): (u64, u64), cx: &App) -> Option<AnyElement> {
    let line = match (whole, merged) {
        (true, _) => row("Drawn as", "One whole tree", cx),
        (false, 0) if leaves == 0 => return None,
        (false, 0) => row("Leaves drawn", format!("{} of {}", short(drawn), short(leaves)), cx),
        (false, merged) => row("Merged into one mesh", format!("{} of {copies} copies", merged), cx),
    };
    Some(line.into_any_element())
}
