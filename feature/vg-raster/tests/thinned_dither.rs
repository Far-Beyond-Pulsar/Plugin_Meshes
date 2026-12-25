//! The dither of thinned composed parts (`composed::part_keep`) under the mask the rasters test it
//! with (`helio_mesh_api::dissolve_mask`): over the frames of a jittered view a pixel of a part is
//! its own for the kept share, so the drawn pieces times that share is the undithered density.

use helio_mesh_api::{dissolve_mask, DISSOLVE_ONE};
use helio_vg_format::composed::{
    dither_flags, part_keep, part_survives, placement_offset, Columns, ComposedHeader,
    ComposedPart, KEEP_ALL, KEEP_ONE,
};

#[test]
fn a_dithered_part_averages_to_its_coverage_over_frames() {
    assert_eq!(KEEP_ONE, DISSOLVE_ONE);
    let m: Columns = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    // Looking down +z from 40 m: a leaf of 2 cm is under a pixel.
    let vp: Columns = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.7, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.1, 40.0],
    ];
    // `Tuning::DEFAULT` as the header holds it.
    let header = ComposedHeader {
        tuning: [0.5, 1.0, 2.0, 3.0, 1.0, 32.0, 16.0, 0.0],
        flags: dither_flags(3.0),
        ..Default::default()
    };
    let (pieces, frames) = (4000u32, 64u32);
    let offset = placement_offset(11);
    // One pixel of each piece, over the frames.
    let (mut kept, mut drawn) = (0u32, 0u32);
    for piece in 0..pieces {
        let part = ComposedPart {
            centre: [0.0; 3],
            radius: 0.02,
            axis: [0.0, 1.0, 0.0],
            tube_radius: 0.0,
            piece,
            kind: 4,
            level_widen: 1.0,
            exponents: 0,
        };
        if !part_survives(&header, offset, &part, &m, &vp, 1080.0) {
            continue;
        }
        drawn += 1;
        let keep = part_keep(&header, offset, &part, &m, &vp, 1080.0);
        assert_ne!(keep, KEEP_ALL);
        let (level, key) = (keep & 0xffff, keep >> 16);
        kept += (0..frames)
            .filter(|&f| dissolve_mask(piece % 61, piece % 37, key, f) < level)
            .count() as u32;
    }
    // Pixels of the foliage rule: (diameter in pixels / 2)^2.
    let diameter_px = 0.04 * 1.7 * 0.5 * 1080.0 / 39.98;
    let density = f64::from(diameter_px / 2.0f32).powi(2);
    let share = f64::from(kept) / f64::from(pieces * frames);
    assert!(
        (share - density).abs() < 0.02,
        "{share} covered over the frames for {density} ({drawn} drawn)"
    );
    assert!(
        (f64::from(drawn) / f64::from(pieces) - 3.0 * density).abs() < 0.03,
        "{drawn} drawn"
    );
}
