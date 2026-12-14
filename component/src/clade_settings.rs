//! The project's `clade` settings group: how near Clade (`.clade`, drawn as composed
//! virtual-geometry instances, `crate::owned_composed_host`) choose levels and thin their pieces.
//!
//! Every default is `helio_clade_format::thinning::Tuning::DEFAULT` (the measured, quality-first
//! values of `.agents/CLADE_PLAN.md`, "As built", M2) with temporal rotation off (a still camera
//! draws identical frames). A modest GPU
//! drops levels by raising `pixel_error`.

use helio_clade_format::thinning::Tuning;
use helio_settings::{number, toggle, Group, Resolved};

const SELECTION: &str = "Selection";
const THINNING: &str = "Thinning";

/// A host lists this with its other settings groups.
pub static CLADE: Group = Group {
    key: "clade",
    title: "Clade",
    description: "Near plants cooked from instanced sources, drawn as their twigs and leaves with virtual geometry",
    settings: &[
        toggle(
            "enabled",
            "Clade",
            SELECTION,
            true,
            "Draw a mesh with a plant source beside it (beech.plantsrc next to beech.mesh) as its cooked twigs and leaves when near, in a foliage layer that draws with virtual geometry",
        ),
        number(
            "pixel_error",
            "Level Error (pixels)",
            SELECTION,
            (0.05, 8.0, 0.05),
            Tuning::DEFAULT.pixel_error as f64,
            "A piece's level is the cheapest whose error projects under this many pixels. Higher draws fewer triangles and looks coarser",
        ),
        number(
            "solid_error_scale",
            "Bark Error Scale",
            SELECTION,
            (0.25, 8.0, 0.25),
            Tuning::DEFAULT.solid_error_scale as f64,
            "Multiplies the level error for bark: above 1, branches choose coarser levels than leaves",
        ),
        number(
            "min_part_px",
            "Thin Leaves Under (pixels)",
            THINNING,
            (0.0, 16.0, 0.25),
            Tuning::DEFAULT.min_part_px as f64,
            "Leaves and sprays whose size projects under this many pixels are thinned by a stable rank, the survivors enlarged to keep the covered area (0: never)",
        ),
        number(
            "max_boost",
            "Largest Leaf Enlargement",
            THINNING,
            (1.0, 8.0, 0.25),
            Tuning::DEFAULT.max_boost as f64,
            "The most a surviving leaf is enlarged (the density never falls under one over its square)",
        ),
        number(
            "min_twig_px",
            "Thin Twigs Under (pixels)",
            THINNING,
            (0.0, 8.0, 0.25),
            Tuning::DEFAULT.min_twig_px as f64,
            "Short twigs whose width projects under this many pixels are thinned, the survivors widened (0: never)",
        ),
        number(
            "max_twig_len_px",
            "Thin Twigs Shorter Than (pixels)",
            THINNING,
            (0.0, 512.0, 1.0),
            Tuning::DEFAULT.max_twig_len_px as f64,
            "Only twigs whose length projects under this many pixels are thinned: a long limb is never dropped",
        ),
        number(
            "max_twig_widen",
            "Largest Twig Widening",
            THINNING,
            (1.0, 16.0, 0.5),
            Tuning::DEFAULT.max_twig_widen as f64,
            "The most a surviving twig is widened",
        ),
        number(
            "force_level",
            "Force Level",
            "Debug",
            (0.0, 8.0, 1.0),
            0.0,
            "0 chooses every piece's level by error. 1 to 8 draws that cooked level of every piece (1 the finest; a piece cooked with fewer levels shows its coarsest), whatever its error. For looking at one level in an editor: it can draw far more or fewer triangles than the cut",
        ),
        toggle(
            "temporal",
            "Rotate Survivors",
            THINNING,
            false,
            "Thinned survivors change every frame so the temporal resolve averages them into the full density; on, a still camera sees them flicker (off: the same pieces every frame)",
        ),
    ],
};

/// The group's values as the composed part table's header wants them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CladeSettings {
    pub enabled: bool,
    pub tuning: Tuning,
    pub temporal: bool,
    /// [`helio_vg_format::composed::ComposedHeader::forced_level`]: 0 none, else the level + 1.
    pub force_level: u32,
}

impl Default for CladeSettings {
    fn default() -> Self {
        Self { enabled: true, tuning: Tuning::DEFAULT, temporal: false, force_level: 0 }
    }
}

impl CladeSettings {
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &CLADE));
        let n = |key: &str| settings.number(key) as f32;
        Self {
            enabled: settings.bool("enabled"),
            tuning: Tuning {
                pixel_error: n("pixel_error"),
                solid_error_scale: n("solid_error_scale"),
                min_part_px: n("min_part_px"),
                max_boost: n("max_boost"),
                min_twig_px: n("min_twig_px"),
                max_twig_len_px: n("max_twig_len_px"),
                max_twig_widen: n("max_twig_widen"),
            },
            temporal: settings.bool("temporal"),
            force_level: settings.number("force_level").round().clamp(0.0, 8.0) as u32,
        }
    }
}
