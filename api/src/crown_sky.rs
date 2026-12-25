//! Crown occlusion: how much of the indirect light a plant hides from the points on its own parts.
//!
//! The cook of a composed plant writes it per placement as one word ([`pack_crown_sky`]: the
//! hidden share at the centre of the placement's bounding sphere and its gradient over it, in the
//! mesh's space) and for the plant's proxy as one plane. Whoever writes a plant's object rows turns
//! a word into a plane of the asset's space ([`crown_sky_plane`]) and stores it in the fourth words
//! of the first two columns of the row's normal matrix; the virtual-geometry shade evaluates it at
//! the pixel and scales the surface's occlusion of indirect light by what is left of it. What is
//! hidden is what the plant's impostor bakes into its texels: the part occlusion of the short rays
//! about the normal, times [`crown_sky_light`] of the sky hidden.
//!
//! 0 is nothing hidden, so a zero word, plane or row is open.

/// The share of the sky's light at a point that sees no sky: what the leaves around it scatter to it.
pub const CROWN_SKY_FLOOR: f32 = 0.3;

/// What scales the sky's light at a point with this occlusion.
pub fn crown_sky_light(occlusion: f32) -> f32 {
    1.0 + (CROWN_SKY_FLOOR - 1.0) * occlusion.clamp(0.0, 1.0)
}

/// A placement's crown sky occlusion: at the centre of its bounding sphere (unorm, the low byte),
/// and its change over the sphere's radius along each axis of the mesh (snorm, the next three).
pub fn pack_crown_sky(centre: f32, gradient: [f32; 3]) -> u32 {
    let mut word = (centre.clamp(0.0, 1.0) * 255.0).round() as u32;
    for (axis, slope) in gradient.into_iter().enumerate() {
        let byte = (slope.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8;
        word |= u32::from(byte) << (8 * (axis + 1));
    }
    word
}

/// What [`pack_crown_sky`] packed: the centre's occlusion and the gradient.
pub fn unpack_crown_sky(word: u32) -> (f32, [f32; 3]) {
    let bytes = word.to_le_bytes();
    let slope = |axis: usize| (f32::from(bytes[axis + 1] as i8) / 127.0).max(-1.0);
    (f32::from(bytes[0]) / 255.0, [slope(0), slope(1), slope(2)])
}

/// A placement's word as a function of the prototype's space: the occlusion at a point `p` of it is
/// `xyz . p + w`. `sphere` is the placement's (mesh space), `place` the rows of the matrix that puts
/// the prototype in the mesh. All zeros (open) where the word or the sphere is not known.
pub fn crown_sky_plane(word: u32, sphere: [f32; 4], place: &[[f32; 4]; 3]) -> [f32; 4] {
    if word == 0 || sphere[3] <= 0.0 {
        return [0.0; 4];
    }
    let (centre, gradient) = unpack_crown_sky(word);
    let gradient = gradient.map(|slope| slope / sphere[3]);
    let along = |column: usize| {
        (0..3)
            .map(|row| gradient[row] * place[row][column])
            .sum::<f32>()
    };
    let from_centre: f32 = (0..3)
        .map(|row| gradient[row] * (place[row][3] - sphere[row]))
        .sum();
    [along(0), along(1), along(2), centre + from_centre]
}

/// The same in WGSL (`//!use mesh_crown_sky`): `CROWN_SKY_FLOOR`, `crown_sky_light`,
/// `crown_sky_plane`, and the row's two words (`crown_sky_words`, `crown_sky_occlusion`).
pub const CROWN_SKY_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_crown_sky", "shaders/crown_sky.wgsl");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_word_holds_the_centre_and_the_gradient_and_zero_is_open() {
        assert_eq!(pack_crown_sky(0.0, [0.0; 3]), 0);
        assert_eq!(unpack_crown_sky(0), (0.0, [0.0; 3]));
        assert_eq!(crown_sky_light(0.0), 1.0);
        assert!((crown_sky_light(1.0) - CROWN_SKY_FLOOR).abs() < 1e-6);
        let (centre, gradient) = unpack_crown_sky(pack_crown_sky(0.6, [0.5, -0.25, -1.0]));
        assert!((centre - 0.6).abs() <= 0.5 / 255.0 + 1e-6, "{centre}");
        for (got, want) in gradient.into_iter().zip([0.5, -0.25, -1.0]) {
            assert!((got - want).abs() <= 0.5 / 127.0 + 1e-6, "{gradient:?}");
        }
        // Past the range: held at its ends.
        assert_eq!(
            unpack_crown_sky(pack_crown_sky(7.0, [-3.0, 3.0, 0.0])),
            (1.0, [-1.0, 1.0, 0.0])
        );
        assert_eq!(
            unpack_crown_sky(pack_crown_sky(-1.0, [0.0; 3])),
            (0.0, [0.0; 3])
        );
    }

    /// The plane of a turned, scaled and moved placement, at points of the prototype, is the word's
    /// function at those points placed in the mesh.
    #[test]
    fn a_plane_reads_the_word_at_the_placed_point() {
        let place = [
            [0.0, 0.0, 1.5, 1.0],
            [0.0, 1.5, 0.0, 0.5],
            [-1.5, 0.0, 0.0, 4.0],
        ];
        let sphere = [1.2, 0.9, 3.7, 0.8];
        let word = pack_crown_sky(0.6, [0.5, -0.25, 0.1]);
        let (centre, gradient) = unpack_crown_sky(word);
        let plane = crown_sky_plane(word, sphere, &place);
        for p in [[0.0f32; 3], [0.3, -0.2, 0.5], [-1.0, 0.4, 0.1]] {
            let placed: [f32; 3] = std::array::from_fn(|r| {
                place[r][0] * p[0] + place[r][1] * p[1] + place[r][2] * p[2] + place[r][3]
            });
            let want = centre
                + (0..3)
                    .map(|k| gradient[k] * (placed[k] - sphere[k]) / sphere[3])
                    .sum::<f32>();
            let got = plane[0] * p[0] + plane[1] * p[1] + plane[2] * p[2] + plane[3];
            assert!((got - want).abs() < 1e-5, "{got} at {p:?}, wants {want}");
        }
        assert_eq!(
            crown_sky_plane(0, sphere, &place),
            [0.0; 4],
            "no word: open"
        );
        assert_eq!(
            crown_sky_plane(word, [1.0, 2.0, 3.0, 0.0], &place),
            [0.0; 4],
            "no sphere: open"
        );
    }
}
