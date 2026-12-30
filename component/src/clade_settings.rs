//! The project's `clade` settings group: how near Clade (`.clade`, drawn as composed
//! virtual-geometry instances, `crate::owned_composed_host`) choose levels and thin their pieces.
//!
//! All of it is advanced: a project chooses Near Tree Detail (`helio_mesh_api::quality`), which the
//! three sizes that matter follow. Sizes are in display pixels; the host part converts them for its
//! renderer ([`CladeSettings::at_scale`]). At the default render scale (0.75) the defaults are
//! `helio_clade_format::thinning::Tuning::DEFAULT` (the measured, quality-first values of
//! `docs/public/docs/engine-dev/geometry/clade.md`, "As built", M2) to a few percent, with temporal rotation off (a still
//! camera draws identical frames). Every one is read each frame, so all apply at once.

use helio_clade_format::thinning::Tuning;
use helio_mesh_api::quality;
use helio_settings::{
    Fixed, Follows, Group, Resolved, WasUnit, advanced, choice, display_pixels, following, live,
    number, pick, replaces, toggle,
};
use helio_vg_format::{VgCullScope, crown::Crown};

const DETAIL: &str = "Detail";
const THINNING: &str = "Thinning";
const DEBUG: &str = "Debug";

/// A size [`quality::NEAR_DETAIL`] gives, by its options.
const fn near_detail(values: &'static [(&'static str, Fixed)]) -> Follows {
    Follows {
        group: quality::GROUP,
        key: quality::NEAR_DETAIL,
        values,
    }
}

const LEVEL_ERRORS: &[(&str, Fixed)] = &[
    (quality::LEVELS[0], Fixed::Number(1.35)),
    (quality::LEVELS[1], Fixed::Number(0.67)),
    (quality::LEVELS[2], Fixed::Number(0.5)),
    (quality::LEVELS[3], Fixed::Number(0.33)),
];
const LEAF_SIZES: &[(&str, Fixed)] = &[
    (quality::LEVELS[0], Fixed::Number(4.0)),
    (quality::LEVELS[1], Fixed::Number(2.7)),
    (quality::LEVELS[2], Fixed::Number(2.0)),
    (quality::LEVELS[3], Fixed::Number(1.3)),
];
const TWIG_SIZES: &[(&str, Fixed)] = &[
    (quality::LEVELS[0], Fixed::Number(2.0)),
    (quality::LEVELS[1], Fixed::Number(1.3)),
    (quality::LEVELS[2], Fixed::Number(1.0)),
    (quality::LEVELS[3], Fixed::Number(0.7)),
];

/// A host lists this with its other settings groups.
pub static CLADE: Group = Group {
    key: "clade",
    title: "Clade",
    description: "Trees close to you drawn twig by twig and leaf by leaf, in foliage layers with Virtual Geometry on",
    settings: &[
        advanced(live(toggle(
            "enabled",
            "Clade",
            DETAIL,
            true,
            "Draw near trees from their separate twigs and leaves, in the foliage layers that have Virtual Geometry on. Off: those layers draw their near trees as whole meshes. It does not depend on the project's Virtual Geometry mode, which is about other meshes",
        ))),
        advanced(live(toggle(
            "mesh_objects",
            "Clade for Mesh Objects",
            DETAIL,
            false,
            "Also draw mesh objects that have a cooked Clade (a plant source beside the mesh, or one already derived from it) twig by twig and leaf by leaf. Their shadows still come from the mesh. Off: mesh objects draw their mesh",
        ))),
        advanced(display_pixels(following(
            near_detail(LEVEL_ERRORS),
            replaces(
                "pixel_error",
                WasUnit::RenderPixels,
                live(number(
                    "level_error",
                    "Shape Error",
                    DETAIL,
                    (0.05, 8.0, 0.01),
                    0.67,
                    "How far a simplified twig or leaf may be from its real shape. Higher draws fewer triangles and looks coarser; half the value draws about twice as many",
                )),
            ),
        ))),
        advanced(live(number(
            "solid_error_scale",
            "Bark Error Scale",
            DETAIL,
            (0.25, 8.0, 0.25),
            Tuning::DEFAULT.solid_error_scale as f64,
            "Multiplies Shape Error for bark. Above 1, trunks and branches get coarser before leaves do, which saves triangles",
        ))),
        advanced(display_pixels(following(
            near_detail(LEAF_SIZES),
            replaces(
                "min_part_px",
                WasUnit::RenderPixels,
                live(number(
                    "thin_leaves_under",
                    "Thin Leaves Under",
                    THINNING,
                    (0.0, 16.0, 0.1),
                    2.7,
                    "Leaves smaller than this on the display are drawn fewer and larger, so the crown stays as full for much less work. Too high looks clumpy. 0: every leaf is drawn",
                )),
            ),
        ))),
        advanced(live(number(
            "max_boost",
            "Largest Leaf Growth",
            THINNING,
            (1.0, 8.0, 0.25),
            Tuning::DEFAULT.max_boost as f64,
            "How many times larger a remaining leaf may be drawn. Higher lets more leaves be left out, faster and clumpier",
        ))),
        advanced(display_pixels(following(
            near_detail(TWIG_SIZES),
            replaces(
                "min_twig_px",
                WasUnit::RenderPixels,
                live(number(
                    "thin_twigs_under",
                    "Thin Twigs Under",
                    THINNING,
                    (0.0, 8.0, 0.1),
                    1.3,
                    "Short twigs thinner than this on the display are drawn fewer and thicker. Too high makes bare branches look sparse. 0: every twig is drawn",
                )),
            ),
        ))),
        advanced(display_pixels(replaces(
            "max_twig_len_px",
            WasUnit::RenderPixels,
            live(number(
                "thin_twigs_shorter",
                "Thin Only Twigs Shorter Than",
                THINNING,
                (0.0, 512.0, 1.0),
                43.0,
                "Longer branches than this on the display are always drawn, so no limb goes missing. Lower thins less",
            )),
        ))),
        advanced(live(number(
            "max_twig_widen",
            "Largest Twig Growth",
            THINNING,
            (1.0, 16.0, 0.5),
            Tuning::DEFAULT.max_twig_widen as f64,
            "How many times thicker a remaining twig may be drawn. Higher lets more twigs be left out",
        ))),
        advanced(live(pick(
            "cull",
            "Hidden Piece Skipping",
            DETAIL,
            &[
                choice("full", "Every Twig and Leaf"),
                choice("frustum", "Off Screen Only"),
                choice("plant", "Whole Trees Only"),
            ],
            "full",
            "What is skipped when near trees are drawn. The picture is the same in every choice. Every Twig and Leaf skips pieces off screen or hidden, which costs time to test each. Off Screen Only does not test for hidden pieces. Whole Trees Only tests each tree once. A choice that would change the picture (too many pieces at once) is replaced by the first, and the Problems panel says so",
        ))),
        advanced(live(number(
            "thinned_dither",
            "Thinned Leaf Dither",
            THINNING,
            (1.0, 8.0, 0.5),
            1.0,
            "Draw this many times the thinned leaves and twigs, each pixel of them only part of the time, so the crown keeps its coverage in finer grain. The upscaler blends the pattern; without one it stands still as a screen door. Higher costs more, about in proportion for the thinned pieces. 1: off",
        ))),
        advanced(live(number(
            "crown_normal_blend",
            "Crown Shading Blend",
            DETAIL,
            (0.0, 1.0, 0.05),
            0.0,
            "Turns the leaves' shading toward the shape of the whole crown as a near tree gets small on screen, so it looks more like its distant stand-in. 0: off",
        ))),
        advanced(live(number(
            "lift_baked_shade",
            "Lighten Baked Shade",
            DETAIL,
            (0.0, 1.0, 0.05),
            0.0,
            "Near trees have the shade their own leaves and branches cast on the sky's light baked in, as their distant stand-ins do. Meshes have none, so near trees can look darker than the same mesh. 0: as baked. Higher lightens near trees toward the mesh and away from the stand-in; 1: no baked shade",
        ))),
        advanced(live(toggle(
            "broad_transmission",
            "Crown Light Through",
            DETAIL,
            false,
            "Leaves of near trees that are small on screen let sunlight through as a whole crown does, so back-lit crowns glow alike on both sides of the change to the distant stand-in",
        ))),
        advanced(display_pixels(live(number(
            "crown_starts_under",
            "Crown Shading Under",
            DETAIL,
            (64.0, 4000.0, 16.0),
            800.0,
            "Crown Shading Blend and Crown Light Through start when a tree is narrower than this on the display and are full at a quarter of it",
        )))),
        advanced(live(pick(
            "shadow_source",
            "Near Tree Shadows",
            DETAIL,
            &[
                choice("impostor", "Simplified Shape"),
                choice("geometry", "Twigs And Leaves"),
            ],
            "impostor",
            "What near trees of stored foliage cast into the sun's shadow maps. Twigs And Leaves draws their real shape there, which costs more when the camera moves. It applies where the plants are in the sun's maps: turn Traced Plant Shadows off (Foliage) for the maps to shadow surfaces",
        ))),
        advanced(live(number(
            "force_level",
            "Force Level",
            DEBUG,
            (0.0, 8.0, 1.0),
            0.0,
            "For looking at one level of detail: 1 draws every piece at its finest, 8 at its coarsest, whatever its size on screen. Can be very slow. 0: chosen by Shape Error",
        ))),
        advanced(live(toggle(
            "dotted_leaf_edges",
            "Dotted Leaf Edges",
            DETAIL,
            false,
            "Cut the leaves of near trees with a fine dot pattern instead of a hard edge, as full meshes can. Leaves keep their coverage as they get small on screen, which the upscaler or anti-aliasing has to smooth. Off: the material's hard edge",
        ))),
        advanced(live(toggle(
            "temporal",
            "Rotate Thinned Leaves",
            THINNING,
            false,
            "Draw a different set of the thinned leaves each frame, which the upscaler blends into a fuller crown. A still camera can see them flicker. Off: the same leaves every frame. No cost either way",
        ))),
    ],
};

/// The group's values, as the composed part table's header wants them once they are at the renderer's
/// scale ([`Self::at_scale`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CladeSettings {
    pub enabled: bool,
    /// Mesh objects with a cooked Clade are drawn as plants too.
    pub mesh_objects: bool,
    pub tuning: Tuning,
    pub temporal: bool,
    /// How many times the thinned pieces are drawn, each keeping the matching share of its pixels
    /// ([`helio_vg_format::composed::dither_flags`]); 1 off.
    pub dither: f32,
    /// Far shading of near plants (`helio_vg_format::crown`).
    pub crown: Crown,
    /// The share of the baked shade lifted from near plants
    /// ([`helio_vg_format::composed::shade_lift_flags`]); 0 as baked.
    pub shade_lift: f32,
    /// Leaf cut-outs are tested against a hashed threshold
    /// ([`helio_vg_format::composed::HASHED_CUT_OUT`]).
    pub dotted_leaf_edges: bool,
    /// [`helio_vg_format::composed::ComposedHeader::forced_level`]: 0 none, else the level + 1.
    pub force_level: u32,
    /// What the cull tests of composed plants and their pieces.
    pub cull: VgCullScope,
    /// Near stored plants cast into the sun's maps from their clusters, not as their impostors
    /// (`clade.shadow_source`).
    pub geometry_shadows: bool,
}

impl Default for CladeSettings {
    fn default() -> Self {
        Self::from_settings(&CLADE.defaults())
    }
}

impl CladeSettings {
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &CLADE));
        let n = |key: &str| settings.number(key) as f32;
        Self {
            enabled: settings.bool("enabled"),
            mesh_objects: settings.bool("mesh_objects"),
            tuning: Tuning {
                pixel_error: n("level_error"),
                solid_error_scale: n("solid_error_scale"),
                min_part_px: n("thin_leaves_under"),
                max_boost: n("max_boost"),
                min_twig_px: n("thin_twigs_under"),
                max_twig_len_px: n("thin_twigs_shorter"),
                max_twig_widen: n("max_twig_widen"),
            },
            temporal: settings.bool("temporal"),
            dither: n("thinned_dither"),
            crown: Crown {
                blend: n("crown_normal_blend"),
                broad_transmission: settings.bool("broad_transmission"),
                start_px: n("crown_starts_under"),
            },
            shade_lift: n("lift_baked_shade"),
            dotted_leaf_edges: settings.bool("dotted_leaf_edges"),
            force_level: settings.number("force_level").round().clamp(0.0, 8.0) as u32,
            cull: match settings.text("cull") {
                "frustum" => VgCullScope::Frustum,
                "plant" => VgCullScope::Plant,
                _ => VgCullScope::Full,
            },
            geometry_shadows: settings.text("shadow_source") == "geometry",
        }
    }

    /// These settings for a renderer whose frames are `scale` of the display's resolution: the sizes on
    /// screen in its pixels.
    pub fn at_scale(mut self, scale: f32) -> Self {
        self.tuning.pixel_error *= scale;
        self.tuning.min_part_px *= scale;
        self.tuning.min_twig_px *= scale;
        self.tuning.max_twig_len_px *= scale;
        self.crown.start_px *= scale;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_settings::{Applies, Value, upscale::TsrQuality};

    /// At the render scale the tuning was measured at, a project without keys draws what it did when
    /// these sizes were in render pixels, to a few percent. (Sizes on the display stay as they are when
    /// the default scale moves.)
    #[test]
    fn the_defaults_are_the_measured_tuning_at_the_scale_it_was_measured_at() {
        let now = CladeSettings::default().at_scale(TsrQuality::Quality.render_scale());
        let near = |a: f32, b: f32| assert!((a / b - 1.0).abs() < 0.03, "{a} for {b}");
        let t = Tuning::DEFAULT;
        near(now.tuning.pixel_error, t.pixel_error);
        near(now.tuning.min_part_px, t.min_part_px);
        near(now.tuning.min_twig_px, t.min_twig_px);
        near(now.tuning.max_twig_len_px, t.max_twig_len_px);
        assert_eq!(
            (
                now.tuning.solid_error_scale,
                now.tuning.max_boost,
                now.tuning.max_twig_widen
            ),
            (t.solid_error_scale, t.max_boost, t.max_twig_widen)
        );
        assert!(now.enabled && !now.temporal && now.dither == 1.0 && now.force_level == 0);
        assert_eq!(now.cull, VgCullScope::Full);
        assert!(!now.mesh_objects, "mesh objects draw their mesh by default");
        assert!(!now.geometry_shadows, "today's shadows unless asked");
        assert_eq!(now.crown.flags(), 0, "crown shading is off by default");
        assert_eq!(
            now.shade_lift, 0.0,
            "near plants keep their baked shade by default"
        );
        assert!(
            !now.dotted_leaf_edges,
            "cut-outs keep the material's threshold by default"
        );
    }

    /// The host reads them every frame: none rebuilds the renderer, and each reaches the values.
    #[test]
    fn every_setting_applies_at_once_and_reaches_the_values() {
        for s in CLADE.settings {
            assert_eq!(s.applies, Applies::Live, "{}", s.key);
            let other = match s.default {
                Value::Bool(on) => Value::Bool(!on),
                Value::Text(_) if s.key == "shadow_source" => Value::Text("geometry".into()),
                Value::Text(_) => Value::Text("plant".into()),
                _ => Value::Number(6.0),
            };
            let changed = CLADE.resolve(|key| (key == s.key).then(|| other.clone()));
            assert_ne!(
                CladeSettings::from_settings(&changed),
                CladeSettings::default(),
                "{}",
                s.key
            );
        }
    }
}
