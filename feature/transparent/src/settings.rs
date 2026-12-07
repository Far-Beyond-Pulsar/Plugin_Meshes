//! The transparent surfaces' host settings ([`TRANSPARENCY`], `helio_settings`).
//!
//! Scenes without glass (a material with `FLAG_SPECULAR_TRANSMISSION`) are not
//! changed by any of them: refraction and the blur levels act only where glass
//! is drawn, and the blur levels are made only while the scene has glass.

use helio_settings::{integer, toggle, Group, Resolved};

const QUALITY: &str = "Quality";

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
        integer(
            "blur_levels",
            "Rough Glass Blur Levels",
            QUALITY,
            (0, 8),
            6,
            "Rough glass (frosted, ground) blurs the scene behind it by its roughness and the distance to what is behind: these many halvings of a copy of the opaque scene, made only while the scene has glass (6 reaches a blur 64 pixels wide; each level a quarter of the one before, 6 cost about a third of a half-resolution image). 0: rough glass is as sharp as clear glass, and no copy is made. Changing it rebuilds the renderer",
        ),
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
    }
}
