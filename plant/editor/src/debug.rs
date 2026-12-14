//! The debug views the viewport offers (`.agents/CLADE_EDITOR_PLAN.md`, 3.2) and what each needs.
//!
//! Only the shaded view needs nothing. The others are renderer views that exist (ids from
//! `vg_debug.wgsl`) or are new; selecting one means telling the preview's renderer which to draw,
//! which the preview does once it runs (window 2). Until then the selector lists them disabled
//! with the reason, never as controls that do nothing.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DebugView {
    pub name: &'static str,
    /// The renderer's debug view id; `None`: the normal image, or a view not built yet.
    pub id: Option<u32>,
    /// What stands between this view and working, if anything.
    pub needs: Option<&'static str>,
    /// The view exists in the renderer; a view that does not is not offered at all.
    pub shown: bool,
}

const RUNNING: &str = "Needs the preview running (window 2): it sets the renderer's debug view";
const NEW_PASS: &str = "A new view: needs the Clade debug pass (window 3)";
const CPU_ONLY: &str = "Needs the preview running and the wipe's two readbacks (window 2)";

/// The renderer reads `clade.force_level` (the composed header's `forced_level`): the preview's level and
/// thinning controls are live. Thinning off is `min_part_px` 0 and `min_twig_px` 0.
pub const FORCE_WORD_BUILT: bool = true;
pub const FORCE_WHY: &str = "The forced level needs the preview running";

/// What the preview forces the Clade to draw: the cook's own decision, one level for every piece, or the finest
/// level with nothing thinned out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Forced {
    #[default]
    Auto,
    Level(u8),
    NoThinning,
}

pub const VIEWS: [DebugView; 8] = [
    DebugView { name: "Shaded", id: None, needs: None, shown: true },
    DebugView { name: "Plant pieces", id: Some(115), needs: Some(RUNNING), shown: true },
    DebugView { name: "Piece level", id: Some(116), needs: Some(RUNNING), shown: true },
    DebugView { name: "Thinning rank", id: Some(117), needs: Some(RUNNING), shown: true },
    DebugView { name: "Enlargement", id: Some(118), needs: Some(RUNNING), shown: true },
    DebugView { name: "Error vs tau", id: Some(109), needs: Some(RUNNING), shown: true },
    DebugView { name: "Plant overdraw", id: None, needs: Some(NEW_PASS), shown: false },
    DebugView { name: "Coverage", id: None, needs: Some(CPU_ONLY), shown: true },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_shaded_view_needs_nothing_and_ids_are_unique() {
        assert_eq!(VIEWS.iter().filter(|v| v.needs.is_none()).map(|v| v.name).collect::<Vec<_>>(), ["Shaded"]);
        let mut ids: Vec<u32> = VIEWS.iter().filter_map(|v| v.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), VIEWS.iter().filter(|v| v.id.is_some()).count());
        assert!(VIEWS.iter().all(|v| v.id.is_some() || v.needs.is_some() || v.name == "Shaded"));
        // Plant overdraw (id 120) is offered only once the renderer has it: flip `shown` and give it its id then.
        assert!(VIEWS.iter().filter(|v| !v.shown).map(|v| v.name).eq(["Plant overdraw"]));
    }
}
