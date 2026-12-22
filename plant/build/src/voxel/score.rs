//! How a picture's local contrast differs from another's, scale by scale.
//!
//! Leaves merged into fewer, larger ones keep the covered area and the mean colour and still look
//! clumpy: the variation from pixel to pixel is gone and there is more of it from one blot to the
//! next. Coverage and colour differences do not say so, the variation at each size does. A picture is
//! split into bands, the mean over blocks of `s` pixels less the mean over the blocks of `2 s` around
//! them (`s` = 1, 2, 4, 8).

use crate::fidelity::Image;

/// Pixels across a block, a band each.
pub const SCALES: [usize; 4] = [1, 2, 4, 8];

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Contrast {
    /// The variation in this band over the reference's: under 1 too smooth, over 1 too rough.
    pub ratio: f64,
    /// The difference of the two bands over the reference's variation: 0 the same detail in the
    /// same places, about 1.4 as much detail in other places.
    pub off: f64,
}

/// Block means of `v`, `w` wide, halved; an odd last row or column is left out.
fn halved(v: &[f32], w: usize) -> (Vec<f32>, usize) {
    let (nw, nh) = (w / 2, v.len() / w.max(1) / 2);
    ((0..nw * nh).map(|i| (2 * (i / nw) * w, 2 * (i % nw))).map(|(y, x)| 0.25 * (v[y + x] + v[y + x + 1] + v[y + w + x] + v[y + w + x + 1])).collect(), nw)
}

/// `rep` against `full`, both before a background of the brightness `sky` (8-bit levels), at each of
/// [`SCALES`], over the blocks where either shows anything.
pub fn contrast(rep: &Image, full: &Image, sky: f32) -> [Contrast; 4] {
    let light = |i: &Image| -> Vec<f32> { i.rgb.iter().zip(&i.coverage).map(|(c, a)| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] + (1.0 - a) * sky).collect() };
    let mut now = [light(rep), light(full), rep.coverage.iter().zip(&full.coverage).map(|(a, b)| a.max(*b)).collect::<Vec<f32>>()];
    let mut w = full.w as usize;
    SCALES.map(|_| {
        let next = [0, 1, 2].map(|k| halved(&now[k], w));
        let nw = next[0].1;
        let (mut a, mut b, mut d) = (0.0f64, 0.0f64, 0.0f64);
        for (i, _) in next[2].0.iter().enumerate().filter(|(_, &c)| c > 0.0) {
            for (y, x) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let at = (2 * (i / nw) + y) * w + 2 * (i % nw) + x;
                let [r, f] = [0, 1].map(|k| f64::from(now[k][at] - next[k].0[i]));
                (a, b, d) = (a + r * r, b + f * f, d + (r - f) * (r - f));
            }
        }
        now = next.map(|n| n.0);
        w = nw;
        let whole = b.max(1e-12).sqrt();
        Contrast { ratio: a.sqrt() / whole, off: d.sqrt() / whole }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn squares(side: u32, of: u32) -> Image {
        let dark = |i: u32| (i % side / of + i / side / of) % 2 == 0;
        Image { w: side, h: side, coverage: vec![1.0; (side * side) as usize], rgb: (0..side * side).map(|i| [if dark(i) { 0.0 } else { 100.0 }; 3]).collect() }
    }

    /// The same squares are the same; squares twice as large have nothing in the finest band and
    /// everything in the next.
    #[test]
    fn larger_patches_show_as_missing_fine_and_added_coarse_contrast() {
        let (fine, coarse) = (squares(32, 1), squares(32, 2));
        let same = contrast(&fine, &fine, 200.0);
        assert!((same[0].ratio - 1.0).abs() < 1e-6 && same[0].off < 1e-6);
        assert!(contrast(&coarse, &fine, 200.0)[0].ratio < 1e-6);
        assert!(contrast(&coarse, &fine, 200.0)[1].ratio > 100.0);
    }
}
