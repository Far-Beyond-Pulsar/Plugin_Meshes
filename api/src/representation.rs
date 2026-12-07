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
    /// this many pixels. 0: never (no impostor drawer in the graph).
    pub pixels: f32,
    /// A band outside the switch, as a fraction of the switch width, in which
    /// the geometry and the impostor both draw and dissolve into each other
    /// pixel by pixel (the "Dissolve band" section of `representation.wgsl`).
    /// 0: the hand-over is instant.
    pub dissolve_band: f32,
}

impl Default for ImpostorSwitch {
    fn default() -> Self {
        Self {
            pixels: 0.0,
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
/// dither value of framebuffer pixel `(x, y)` for an instance with `key`, in
/// `0..DISSOLVE_ONE`.
pub fn dissolve_mask(x: u32, y: u32, key: u32) -> u32 {
    let (x, y) = (x + (key & 15), y + ((key >> 4) & 15));
    let a = x ^ y;
    let mut order = 0;
    for i in 0..4 {
        order |= (((a >> i) & 1) << (7 - 2 * i)) | (((y >> i) & 1) << (6 - 2 * i));
    }
    (order << 7) | (key >> 9)
}

/// The representation rows' bits in WGSL (`//!use mesh_representation_rows`).
pub const REPRESENTATION_ROWS_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use mesh_representation_rows",
    "shaders/representation_rows.wgsl"
);

/// `mesh_impostor_takes` (`//!use mesh_representation`, with the Helio
/// prelude's `Camera`).
pub const REPRESENTATION_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_representation", "shaders/representation.wgsl");

/// The CPU twin of `mesh_impostor_takes` for a perspective view: `distance`
/// from the eye to the sphere's centre, `projection_y` the projection
/// matrix's `[1][1]`.
pub fn impostor_takes(
    distance: f32,
    radius: f32,
    projection_y: f32,
    view_height: f32,
    switch: ImpostorSwitch,
) -> bool {
    switch.pixels > 0.0
        && distance > radius
        && radius * projection_y.abs() * view_height <= switch.pixels * distance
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
    ("Geometry, about to switch (1x to 1.25x)", 1.0, [255, 230, 30]),
    ("Impostor, just past the switch (0.8x to 1x)", 0.8, [255, 120, 15]),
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
            assert!(wgsl.contains(&format!("const {name}: u32 = {id}u;")), "{name}");
        }
    }

    #[test]
    fn an_impostor_takes_what_is_small_on_screen() {
        let switch = ImpostorSwitch {
            pixels: 256.0,
            ..ImpostorSwitch::default()
        };
        // A 5 m sphere, 60 degree view, 1080 rows: 256 px wide at 36.5 m.
        let p = 1.0 / (30.0f32.to_radians()).tan();
        assert!(!impostor_takes(30.0, 5.0, p, 1080.0, switch));
        assert!(impostor_takes(40.0, 5.0, p, 1080.0, switch));
        // Never from inside, and never without an impostor drawer.
        assert!(!impostor_takes(1.0, 5.0, p, 1.0, switch));
        assert!(!impostor_takes(1e6, 5.0, p, 1080.0, ImpostorSwitch::default()));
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

    /// Every pixel is the geometry's or the impostor's (the masks are
    /// complementary by construction), and a level gives that share of pixels.
    #[test]
    fn the_dither_gives_each_level_its_share_of_pixels() {
        for key in [0u32, 0x1234, 0xffff] {
            for level in [0, DISSOLVE_ONE / 4, DISSOLVE_ONE / 2, DISSOLVE_ONE] {
                let mut geometry = 0;
                for y in 0..64 {
                    for x in 0..64 {
                        let mask = dissolve_mask(x, y, key);
                        assert!(mask < DISSOLVE_ONE);
                        geometry += u32::from(mask < level);
                    }
                }
                let share = geometry as f32 / 4096.0;
                let want = level as f32 / DISSOLVE_ONE as f32;
                assert!((share - want).abs() < 0.01, "key {key:x} level {level}: {share}");
            }
        }
    }
}
