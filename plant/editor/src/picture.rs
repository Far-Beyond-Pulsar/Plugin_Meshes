//! Thumbnails: a picture of the plant, or the shape of one while it is being drawn.

use std::sync::Arc;

use gpui::*;
use ui::ActiveTheme as _;
use ui::skeleton::Skeleton;

use crate::editor::CladeEditor;
use crate::model::Picture;

impl CladeEditor {
    /// `picture` for a place `side` pixels on its longer side.
    pub(crate) fn picture(
        &self,
        picture: Picture,
        side: f32,
        window: &Window,
    ) -> Option<Arc<RenderImage>> {
        let image = self
            .pictures
            .as_ref()?
            .get(picture, (side * window.scale_factor()).ceil() as u32)?;
        self.held
            .borrow_mut()
            .entry(window.current_view())
            .or_default()
            .push(image.clone());
        Some(image)
    }

    /// `view` is drawn again (or not at all any more): what it drew last is no longer on screen for it.
    pub(crate) fn let_go(&self, view: EntityId) {
        self.held.borrow_mut().remove(&view);
    }

    /// A small thumbnail filling its parent: quiet while it is drawn, since many may be at once.
    pub(crate) fn thumb(
        &self,
        picture: Picture,
        side: f32,
        window: &Window,
        cx: &App,
    ) -> AnyElement {
        match self.picture(picture, side, window) {
            Some(image) => still(image),
            None => div()
                .size_full()
                .p(relative(0.2))
                .child(
                    div()
                        .size_full()
                        .rounded(cx.theme().radius)
                        .bg(cx.theme().skeleton),
                )
                .into_any_element(),
        }
    }

    /// A large one, alone on its panel.
    pub(crate) fn large(
        &self,
        picture: Picture,
        side: f32,
        window: &Window,
        cx: &App,
    ) -> AnyElement {
        match self.picture(picture, side, window) {
            Some(image) => still(image),
            None => div()
                .id("clade-large")
                .size_full()
                .p_6()
                .child(Skeleton::new().size_full().rounded(cx.theme().radius))
                .into_any_element(),
        }
    }
}

/// The whole picture, as large as its place holds, in the middle of it. Painted rather than an `img`: that one takes
/// its height from its width and its own proportions whatever height it is given, so a tree ran over the text below.
fn still(image: Arc<RenderImage>) -> AnyElement {
    canvas(
        |_, _, _| (),
        move |place, (), window, _| {
            let place = ObjectFit::Contain.get_bounds(place, image.size(0));
            if let Err(why) = window.paint_image(place, Corners::default(), image, 0, false) {
                tracing::warn!("clade editor: a picture was not drawn: {why}");
            }
        },
    )
    .size_full()
    .into_any_element()
}

/// What pictures stand on: they are cut out, so the panel's own colour shows through.
pub(crate) fn well(cx: &App) -> Hsla {
    cx.theme().muted.opacity(0.4)
}
