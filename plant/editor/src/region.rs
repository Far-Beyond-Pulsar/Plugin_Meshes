//! The window's lists as views of their own: scrolling one draws that one again and replays the others.

use std::sync::Arc;

use gpui::*;

use crate::editor::CladeEditor;
use crate::model::Model;

type Draw = fn(&mut CladeEditor, &Arc<Model>, &mut Window, &mut Context<CladeEditor>) -> AnyElement;

/// A part of the editor's window, drawn by `draw` from the editor's own state: again when the editor changes, or when
/// something in it does (its scroll position, what is under the pointer).
pub(crate) struct Region {
    editor: WeakEntity<CladeEditor>,
    draw: Draw,
    _follow: Subscription,
    /// How often it has been drawn.
    #[cfg(test)]
    pub drawn: usize,
}

impl Region {
    pub fn new(draw: Draw, cx: &mut Context<CladeEditor>) -> Entity<Self> {
        let editor = cx.entity();
        cx.new(|cx| Self {
            editor: editor.downgrade(),
            draw,
            _follow: cx.observe(&editor, |_, _, cx| cx.notify()),
            #[cfg(test)]
            drawn: 0,
        })
    }

    /// Fills its parent.
    pub fn view(region: &Entity<Self>) -> AnyView {
        AnyView::from(region.clone()).cached(StyleRefinement::default().size_full())
    }
}

impl Render for Region {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        #[cfg(test)]
        {
            self.drawn += 1;
        }
        let (view, draw) = (cx.entity_id(), self.draw);
        self.editor
            .update(cx, |editor, cx| {
                editor.let_go(view);
                let model = editor.model.clone()?;
                Some(draw(editor, &model, window, cx))
            })
            .ok()
            .flatten()
            .unwrap_or_else(|| Empty.into_any_element())
    }
}
