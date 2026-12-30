//! The transparent surfaces' host settings ([`TRANSPARENCY`], `helio_settings`).
//!
//! Scenes without glass (a material with `FLAG_SPECULAR_TRANSMISSION`) are not
//! changed by any of them: refraction and the blur levels act only where glass
//! is drawn, and the blur levels are made only while the scene has glass.

use helio_settings::{following, quality_preset};
use helio_settings::{integer, live, toggle, Group, Resolved};

const QUALITY: &str = "Quality";
const SHADOWS: &str = "Shadows";

/// A host lists this with its other settings groups.
pub static TRANSPARENCY: Group = Group {
    key: "transparency",
    title: "Transparency and Glass",
    description: "How glass, liquids and other see-through surfaces show the scene behind them",
    settings: &[
        toggle(
            "refraction",
            "Refraction",
            QUALITY,
            true,
            "Glass and liquids bend the scene behind them by their index of refraction and thickness (read from the opaque scene on screen; where the bent view leaves the screen into the sky, the sky). Off: the scene shows straight through, still tinted and reflected. Changing it rebuilds the renderer",
        ),
        following(quality_preset!(Number: 3.0, 4.0, 6.0, 6.0), integer(
            "blur_levels",
            "Rough Glass Blur Levels",
            QUALITY,
            (0, 8),
            6,
            "Rough glass (frosted, ground) blurs the scene behind it by its roughness and the distance to what is behind: these many halvings of a copy of the opaque scene, made only while the scene has glass (6 reaches a blur 64 pixels wide; each level a quarter of the one before, 6 cost about a third of a half-resolution image). 0: rough glass is as sharp as clear glass, and no copy is made. Changing it rebuilds the renderer",
        )),
        toggle(
            "concave_glass",
            "Concave Glass Absorption",
            QUALITY,
            false,
            "Glass bodies that light enters and leaves more than once along a view (a coiled figure, a hollow vase's far wall) absorb over each crossing: a second pass over the transparent meshes' back faces (depth only) and a second layer of back-face depth and normals (8 bytes a pixel, only while the scene has glass). Off: only the first crossing absorbs; the faces behind it are thin. Changing it rebuilds the renderer",
        ),
        toggle(
            "bounced_light",
            "Bounced Light on Transparent Surfaces",
            QUALITY,
            false,
            "With global illumination on, glass, mist cards and other see-through surfaces take the indirect light that reaches their place, so they stay dark under a roof or a canopy; past the light probes' reach they take the open sky. Glass reads the probes at each covered pixel and layer, everything else a coarse grid of the view (64 x 36 x 48 cells, 3.5 MB) filled once a frame while transparent surfaces are drawn. Off, or without global illumination: the open sky's light everywhere. Changing it rebuilds the renderer",
        ),
        following(quality_preset!(Number: 1.0, 2.0, 4.0, 8.0), integer(
            "shadow_rays",
            "Lamp Shadow Rays",
            SHADOWS,
            (1, 8),
            4,
            "Where the renderer traces shadows with rays and draws no shadow maps: the rays toward lamps each visible glass pixel traces at most (the sun has its own). A pixel lit by no more lamps than this traces every one, exactly; one lit by more picks this many by how bright each is, right on average but grainy. More: cleaner glass under many lamps, at a ray each. Changing it rebuilds the renderer",
        )),
        live(toggle(
            "opaque_shadows",
            "Opaque Glass Sun Shadows",
            SHADOWS,
            false,
            "Off: glass lets the sun through, tinted by its colour (a clear pane passes about nine tenths of it), as light does. On: glass stops the ray-traced sun like a solid, as offline path tracers render it (they cannot reach the sun through refracting glass, whose light arrives as a caustic). For matching offline references; lights with shadow maps keep the tinted shadow",
        )),
    ],
};

/// [`TRANSPARENCY`] as read: a graph setting (`RendererConfig::features`),
/// which the transparent drawers read when the graph builds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransparencySettings {
    /// Refract the scene behind glass.
    pub refraction: bool,
    /// Halvings of the opaque scene rough glass blurs with; 0: none.
    pub blur_levels: u32,
    /// Rays toward local lights a fragment traces at most, where its shadows
    /// are traced (`TransparentPass::with_traced_shadows`).
    pub shadow_rays: u32,
    /// Glass stops the ray-traced sun like a solid (offline references).
    pub opaque_shadows: bool,
    /// Take the indirect light from GI's probes where they reach.
    pub bounced_light: bool,
    /// A second back-face layer: concave glass absorbs past its first exit.
    pub concave_glass: bool,
}

impl Default for TransparencySettings {
    fn default() -> Self {
        Self::from_settings(&TRANSPARENCY.defaults())
    }
}

impl TransparencySettings {
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &TRANSPARENCY));
        Self {
            refraction: settings.bool("refraction"),
            blur_levels: settings.number("blur_levels").clamp(0.0, 8.0) as u32,
            shadow_rays: settings.number("shadow_rays").clamp(1.0, 8.0) as u32,
            opaque_shadows: settings.bool("opaque_shadows"),
            bounced_light: settings.bool("bounced_light"),
            concave_glass: settings.bool("concave_glass"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_defaults_refract_and_blur_six_levels() {
        let settings = TransparencySettings::default();
        assert!(settings.refraction);
        assert_eq!(settings.blur_levels, 6);
        assert!(!settings.bounced_light, "the open sky's light unless asked");
        assert!(
            !settings.opaque_shadows,
            "glass lets the sun through unless asked"
        );
        assert!(
            !settings.concave_glass,
            "no second back-face pass unless asked"
        );
    }
}
