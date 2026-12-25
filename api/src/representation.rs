//! Which representation draws a mesh instance in a view: its geometry, or
//! another drawer's (virtual geometry's clusters, a baked impostor).
//!
//! The representation rows (`classic_suppressed`, one `u32` per
//! `static_objects` row) say, view independently, what an instance may be:
//! [`REPRESENTATION_SUPPRESSED`] (another renderer draws it in every main
//! view) or [`REPRESENTATION_IMPOSTOR`] (it has a baked impostor ready). The
//! object batch turns them into instance flags. Whether an impostor takes an
//! instance over is decided per view on the GPU, by one WGSL function
//! ([`REPRESENTATION_SNIPPET`]) that the geometry cull and the impostor cull
//! both call, so exactly one of them draws it.

use helio_core::DisplayPixels;

/// The classic geometry is not drawn in main views.
pub const REPRESENTATION_SUPPRESSED: u32 = 1;
/// A baked impostor of the instance's mesh is ready.
pub const REPRESENTATION_IMPOSTOR: u32 = 2;
/// The row is its instance's first section: the one an impostor draws for.
pub const REPRESENTATION_IMPOSTOR_FIRST: u32 = 4;
/// The impostor's atlas slot is in the bits from here up, in every section's
/// row of an instance with [`REPRESENTATION_IMPOSTOR`].
pub const REPRESENTATION_SLOT_SHIFT: u32 = 8;

/// When an impostor takes a mesh instance over: a renderer setting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpostorSwitch {
    /// The impostor draws an instance whose bounding sphere is no wider than
    /// this on the display. 0: never (no impostor drawer in the graph).
    pub size: DisplayPixels,
    /// A band outside the switch, as a fraction of the switch width, in which
    /// the geometry and the impostor both draw and dissolve into each other
    /// pixel by pixel (the "Dissolve band" section of `representation.wgsl`).
    /// 0: the hand-over is instant.
    pub dissolve_band: f32,
}

impl Default for ImpostorSwitch {
    fn default() -> Self {
        Self {
            size: DisplayPixels(0.0),
            dissolve_band: 0.0,
        }
    }
}

/// The share of a pixel the geometry keeps in the dissolve band (the CPU twin
/// of `mesh_dissolve_level`), in `0..=DISSOLVE_ONE`.
pub const DISSOLVE_ONE: u32 = 32768;

/// The geometry's level of an instance whose projected width is `ratio`
/// switch widths (`mesh_dissolve_level`): [`DISSOLVE_ONE`] when nothing
/// dissolves.
pub fn dissolve_level(ratio: f32, band: f32) -> u32 {
    if band <= 0.0 || ratio < 0.0 {
        return DISSOLVE_ONE;
    }
    (((ratio - 1.0) / band).clamp(0.0, 1.0) * DISSOLVE_ONE as f32) as u32
}

/// The CPU twin of `mesh_dissolve_key`'s mask (`mesh_dissolve_mask`): the
/// dither value of framebuffer pixel `(x, y)` for an instance with `key` in
/// frame `frame`, in `0..DISSOLVE_ONE`.
pub fn dissolve_mask(x: u32, y: u32, key: u32, frame: u32) -> u32 {
    let (x, y) = (x + (key & 15), y + ((key >> 4) & 15));
    let a = x ^ y;
    let mut order = 0;
    for i in 0..4 {
        order |= (((a >> i) & 1) << (7 - 2 * i)) | (((y >> i) & 1) << (6 - 2 * i));
    }
    (((order << 7) | (key >> 9)) + (frame & 0x7fff) * DISSOLVE_STEP) & (DISSOLVE_ONE - 1)
}

/// How far a pixel's dither value moves each frame (`MESH_DISSOLVE_STEP`).
pub const DISSOLVE_STEP: u32 = 20251;

/// The representation rows' bits in WGSL (`//!use mesh_representation_rows`).
pub const REPRESENTATION_ROWS_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use mesh_representation_rows",
    "shaders/representation_rows.wgsl"
);

/// `mesh_impostor_takes` (`//!use mesh_representation`, with the Helio
/// prelude's `Camera`).
pub const REPRESENTATION_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_representation", "shaders/representation.wgsl");

/// A mesh whose bounding radius is at least this many metres switches to its
/// impostor at the full [`ImpostorSwitch::size`]; a smaller one at a
/// width in proportion to its radius (`mesh_impostor_switch_width`), so it
/// switches no nearer than a mesh of this radius would. With the default 512 px
/// switch at a 1080-line view that is about 15 m: a grass clump a few metres
/// away keeps its geometry (contact shadows, gaps between blades) and only
/// distant ones become impostors. Trees (radius 5 to 15 m) are unaffected.
pub const IMPOSTOR_SWITCH_FULL_RADIUS: f32 = 4.0;

/// The switch width, in display pixels, of a mesh of bounding `radius` (the CPU twin
/// of `mesh_impostor_switch_width`).
pub fn impostor_switch_width(radius: f32, switch: ImpostorSwitch) -> f32 {
    switch.size.0 * (radius / IMPOSTOR_SWITCH_FULL_RADIUS).min(1.0)
}

/// The CPU twin of `mesh_impostor_takes` for a perspective view: `distance`
/// from the eye to the sphere's centre, `projection_y` the projection
/// matrix's `[1][1]`, `display_height` the display's rows.
pub fn impostor_takes(
    distance: f32,
    radius: f32,
    projection_y: f32,
    display_height: f32,
    switch: ImpostorSwitch,
) -> bool {
    let width = impostor_switch_width(radius, switch);
    width > 0.0
        && distance > radius
        && radius * projection_y.abs() * display_height <= width * distance
}

/// The menu category of the mesh impostors' debug views.
pub const IMPOSTOR_DEBUG_CATEGORY: &str = "Mesh Impostors";
/// The debug view "which representation drew this pixel": every drawer of
/// mesh instances paints its own colour into the G-buffer albedo (the classic
/// geometry, virtual geometry, the impostors).
pub const REPRESENTATION_DEBUG_VIEW: u32 = 140;
/// The debug view "how far each instance is from the impostor switch": every
/// drawer paints the band of [`SWITCH_BANDS`] its instance's projected width
/// falls in.
pub const SWITCH_BAND_DEBUG_VIEW: u32 = 141;

/// The representation view's colours (sRGB bytes, as the albedo holds them):
/// classic geometry, virtual geometry, impostor.
pub const REPRESENTATION_COLOURS: [(&str, [u8; 3]); 3] = [
    ("Mesh (classic geometry)", [40, 90, 230]),
    ("Virtual geometry", [40, 215, 90]),
    ("Impostor", [255, 140, 15]),
];

/// The switch band view's bands, from the widest on screen: the label, the
/// least ratio of projected width to switch width in the band, and the colour.
/// Last: an instance without a ready impostor.
pub const SWITCH_BANDS: [(&str, f32, [u8; 3]); 7] = [
    ("Geometry, over 2x the switch", 2.0, [30, 50, 190]),
    ("Geometry, 1.25x to 2x", 1.25, [30, 180, 210]),
    (
        "Geometry, about to switch (1x to 1.25x)",
        1.0,
        [255, 230, 30],
    ),
    (
        "Impostor, just past the switch (0.8x to 1x)",
        0.8,
        [255, 120, 15],
    ),
    ("Impostor, 0.5x to 0.8x", 0.5, [215, 40, 30]),
    ("Impostor, under 0.5x", 0.0, [125, 40, 150]),
    ("No ready impostor", -1.0, [70, 70, 70]),
];

/// The views' colours in WGSL (`//!use mesh_representation_debug`, with
/// [`REPRESENTATION_SNIPPET`]): `MESH_DEBUG_*`, `MESH_COLOUR_*` and
/// `mesh_switch_band_colour`.
pub const REPRESENTATION_DEBUG_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use mesh_representation_debug",
    "shaders/representation_debug.wgsl"
);

#[cfg(test)]
mod tests {
    use super::*;

    /// The WGSL paints what the legends say.
    #[test]
    fn the_debug_snippet_matches_the_legends() {
        let wgsl = REPRESENTATION_DEBUG_SNIPPET.source;
        let colour = |c: [u8; 3]| format!("vec3<f32>({}.0, {}.0, {}.0) / 255.0", c[0], c[1], c[2]);
        for (label, c) in REPRESENTATION_COLOURS {
            assert!(wgsl.contains(&colour(c)), "{label}");
        }
        for (label, least, c) in SWITCH_BANDS {
            assert!(wgsl.contains(&colour(c)), "{label}");
            if least > 0.0 {
                assert!(wgsl.contains(&format!("ratio > {least:?}")), "{label}");
            }
        }
        for (name, id) in [
            ("MESH_DEBUG_REPRESENTATION", REPRESENTATION_DEBUG_VIEW),
            ("MESH_DEBUG_SWITCH_BAND", SWITCH_BAND_DEBUG_VIEW),
        ] {
            assert!(
                wgsl.contains(&format!("const {name}: u32 = {id}u;")),
                "{name}"
            );
        }
    }

    #[test]
    fn an_impostor_takes_what_is_small_on_screen() {
        let switch = ImpostorSwitch {
            size: DisplayPixels(256.0),
            ..ImpostorSwitch::default()
        };
        // A 5 m sphere, 60 degree view, 1080 rows: 256 px wide at 36.5 m.
        let p = 1.0 / (30.0f32.to_radians()).tan();
        assert!(!impostor_takes(30.0, 5.0, p, 1080.0, switch));
        assert!(impostor_takes(40.0, 5.0, p, 1080.0, switch));
        // Never from inside, and never without an impostor drawer.
        assert!(!impostor_takes(1.0, 5.0, p, 1.0, switch));
        assert!(!impostor_takes(
            1e6,
            5.0,
            p,
            1080.0,
            ImpostorSwitch::default()
        ));
    }

    #[test]
    fn a_small_mesh_switches_no_nearer_than_a_full_radius_mesh() {
        let switch = ImpostorSwitch {
            size: DisplayPixels(512.0),
            ..ImpostorSwitch::default()
        };
        let p = 1.0 / (30.0f32.to_radians()).tan();
        let full = IMPOSTOR_SWITCH_FULL_RADIUS;
        // The distance a full-radius mesh switches at.
        let at = full * p * 1080.0 / 512.0;
        for radius in [0.1, 0.4, 1.0, 2.5, full] {
            assert!(
                !impostor_takes(at * 0.99, radius, p, 1080.0, switch),
                "{radius}"
            );
            assert!(
                impostor_takes(at * 1.01, radius, p, 1080.0, switch),
                "{radius}"
            );
        }
        // At or past the full radius the width is the switch's.
        assert_eq!(impostor_switch_width(full * 3.0, switch), 512.0);
        assert_eq!(impostor_switch_width(full * 0.25, switch), 128.0);
    }

    #[test]
    fn the_wgsl_full_radius_is_the_rust_one() {
        let wgsl = include_str!("shaders/representation.wgsl");
        assert!(wgsl.contains(&format!(
            "const MESH_SWITCH_FULL_RADIUS: f32 = {IMPOSTOR_SWITCH_FULL_RADIUS:?};"
        )));
    }

    /// Without a temporal resolve (no jitter) a moving pattern only shimmers, so both
    /// drawers take the dither's frame from the view's camera.
    #[test]
    fn the_dither_stands_still_without_a_temporal_resolve() {
        let wgsl = include_str!("shaders/representation.wgsl");
        assert!(wgsl
            .contains("return select(0u, frame, any(camera.jitter_frame.xy != vec2<f32>(0.0)));"));
        assert_eq!(
            wgsl.matches("mesh_dissolve_mask(pixel, key, mesh_dissolve_frame(camera, frame))")
                .count(),
            2
        );
    }

    /// The hand-over is continuous across the switch, which is why it cannot flicker
    /// when the camera moves back and forth over it: no hysteresis state is needed.
    #[test]
    fn the_band_has_no_threshold_to_flicker_over() {
        for band in [0.1, 0.25, 0.5] {
            let mut last = 0;
            for step in 0..=1000 {
                let ratio = 1.0 + band * step as f32 / 1000.0;
                let level = dissolve_level(ratio, band);
                assert!(
                    level >= last && level - last <= DISSOLVE_ONE / 900,
                    "{band} at {ratio}: {last} to {level}"
                );
                last = level;
            }
            assert_eq!(dissolve_level(1.0, band), 0);
            assert_eq!(last, DISSOLVE_ONE);
        }
    }

    #[test]
    fn the_dissolve_level_runs_from_the_switch_to_the_band_edge() {
        // Off, no impostor, or beyond the band: all geometry.
        assert_eq!(dissolve_level(1.1, 0.0), DISSOLVE_ONE);
        assert_eq!(dissolve_level(-1.0, 0.5), DISSOLVE_ONE);
        assert_eq!(dissolve_level(2.0, 0.5), DISSOLVE_ONE);
        // At the switch the geometry has no pixel; half way, half.
        assert_eq!(dissolve_level(1.0, 0.5), 0);
        assert_eq!(dissolve_level(1.25, 0.5), DISSOLVE_ONE / 2);
    }

    /// A pixel is the geometry's for the level's share of any short run of frames: what the temporal
    /// resolve needs to show the blend instead of the dots. And its step is not the camera jitter's.
    #[test]
    fn a_pixel_changes_hands_over_the_frames_by_the_level_s_share() {
        assert!(
            include_str!("shaders/representation.wgsl").contains(&format!(
                "const MESH_DISSOLVE_STEP: u32 = {DISSOLVE_STEP}u;"
            ))
        );
        for (x, y, key) in [(0u32, 0u32, 0u32), (13, 7, 0x1234), (100, 41, 0xffff)] {
            for level in [DISSOLVE_ONE / 4, DISSOLVE_ONE / 2, DISSOLVE_ONE * 3 / 4] {
                for start in [0u32, 1000, u32::MAX - 40] {
                    let kept = (0..16)
                        .filter(|f| dissolve_mask(x, y, key, start.wrapping_add(*f)) < level)
                        .count() as f32;
                    let want = level as f32 / DISSOLVE_ONE as f32 * 16.0;
                    assert!(
                        (kept - want).abs() <= 2.0,
                        "pixel ({x}, {y}) level {level} from {start}: {kept} of 16"
                    );
                }
            }
        }
        let step = f64::from(DISSOLVE_STEP) / f64::from(DISSOLVE_ONE);
        for jitter in [0.7548776662466927f64, 0.5698402905980539] {
            assert!(
                [step - jitter, step + jitter - 1.0]
                    .iter()
                    .all(|d| d.abs() > 0.04),
                "moves with the jitter"
            );
        }
    }

    /// Every pixel is the geometry's or the impostor's (the masks are
    /// complementary by construction), and a level gives that share of pixels.
    #[test]
    fn the_dither_gives_each_level_its_share_of_pixels() {
        for key in [0u32, 0x1234, 0xffff] {
            for level in [0, DISSOLVE_ONE / 4, DISSOLVE_ONE / 2, DISSOLVE_ONE] {
                let mut geometry = 0;
                for y in 0..64 {
                    for x in 0..64 {
                        let mask = dissolve_mask(x, y, key, 7);
                        assert!(mask < DISSOLVE_ONE);
                        geometry += u32::from(mask < level);
                    }
                }
                let share = geometry as f32 / 4096.0;
                let want = level as f32 / DISSOLVE_ONE as f32;
                assert!(
                    (share - want).abs() < 0.01,
                    "key {key:x} level {level}: {share}"
                );
            }
        }
    }
}
