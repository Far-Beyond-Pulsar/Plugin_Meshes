//! Reading textures at the resolution of a chart, keeping their mean.

use std::collections::HashMap;
use std::sync::Arc;

use helio_core::texture_mips::{MipLevel, TexelKind, mip_chain};

use super::{Image, Layer, Surface};

pub(super) fn to_linear(c: f32) -> f32 {
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn decode(rgba: &[u8], kind: TexelKind) -> [f32; 4] {
    let [r, g, b, a] = [0, 1, 2, 3].map(|c| f32::from(rgba[c]) / 255.0);
    match kind {
        TexelKind::Colour => [to_linear(r), to_linear(g), to_linear(b), a],
        TexelKind::Data => [r, g, b, a],
        // The mean of the normals: a mip's direction is as long as its
        // alpha says, and a source's own texel is one normal.
        TexelKind::Normal => {
            let n = glam::Vec3::new(r * 2.0 - 1.0, g * 2.0 - 1.0, b * 2.0 - 1.0);
            let n = n.normalize_or(glam::Vec3::Z) * a;
            [n.x, n.y, n.z, 0.0]
        }
    }
}

/// The part of each of the cells `first..` that `from..to` covers, wrapped
/// round `count` cells. A span longer than that covers each once.
fn cover(from: f64, to: f64, count: usize) -> impl Iterator<Item = (usize, f64)> + Clone {
    let to = to.min(from + count as f64);
    let first = from.floor() as i64;
    let last = (to.ceil() as i64).max(first + 1);
    (first..last).map(move |cell| {
        let part = (to.min((cell + 1) as f64) - from.max(cell as f64)).max(1e-9);
        (cell.rem_euclid(count as i64) as usize, part)
    })
}

/// The mean of the texels `x` by `y` of a `width` by `height` field.
fn average(
    width: usize,
    height: usize,
    x: [f64; 2],
    y: [f64; 2],
    texel: impl Fn(usize, usize) -> [f32; 4],
) -> [f32; 4] {
    let mut sum = [0.0f64; 4];
    let mut weight = 0.0;
    for (row, high) in cover(y[0], y[1], height) {
        for (column, wide) in cover(x[0], x[1], width) {
            let part = high * wide;
            for (sum, value) in sum.iter_mut().zip(texel(column, row)) {
                *sum += f64::from(value) * part;
            }
            weight += part;
        }
    }
    sum.map(|it| (it / weight) as f32)
}

/// The mip chains of the images read so far, filtered as the engine filters
/// what it draws ([`helio_core::texture_mips`]).
#[derive(Default)]
pub(super) struct Textures(HashMap<(*const Image, TexelKind), Vec<MipLevel>>);

impl Textures {
    /// The mean of `layer` over the surface UVs `u` by `v`.
    fn mean(&mut self, layer: &Layer, kind: TexelKind, u: [f32; 2], v: [f32; 2]) -> [f32; 4] {
        let corners = [[u[0], v[0]], [u[1], v[0]], [u[0], v[1]], [u[1], v[1]]];
        let corners = corners.map(|uv| layer.transform.apply(uv));
        let range = |axis: usize| {
            let values = corners.map(|c| f64::from(c[axis]));
            [
                values.iter().copied().fold(f64::MAX, f64::min),
                values.iter().copied().fold(f64::MIN, f64::max),
            ]
        };
        let (x, y) = (range(0), range(1));
        let image = &layer.image;
        let span = (x[1] - x[0]) * f64::from(image.width);
        let span = span.max((y[1] - y[0]) * f64::from(image.height));
        let chain = self
            .0
            .entry((Arc::as_ptr(image), kind))
            .or_insert_with(|| mip_chain(&image.rgba, image.width, image.height, kind));
        // Each sample covers one to two texels of the level it reads.
        let level = &chain[(span.max(1.0).log2() as usize).min(chain.len() - 1)];
        let (width, height) = (level.width as usize, level.height as usize);
        let x = x.map(|it| it * width as f64);
        let y = y.map(|it| it * height as f64);
        average(width, height, x, y, |column, row| {
            decode(&level.texels[(row * width + column) * 4..][..4], kind)
        })
    }
}

/// One texel of the atlas: what a surface is over the UVs `u` by `v`.
pub(super) struct Texel {
    pub base_color: [u8; 4],
    pub normal: [u8; 4],
    pub orm: [u8; 4],
    pub emissive: [u8; 4],
}

fn byte(c: f32) -> u8 {
    (c.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// How much of a texel has to be there for it to be there, by its place: over
/// four by four texels as many are left as the holes leave. A mean of the holes
/// would be all there or all gone from far away.
fn threshold([x, y]: [u32; 2]) -> f32 {
    const ORDER: [[u8; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];
    (f32::from(ORDER[y as usize % 4][x as usize % 4]) + 0.5) / 16.0
}

/// `at` is its place in its chart, `glow` the strength the emissive texels are a
/// part of.
pub(super) fn texel(
    textures: &mut Textures,
    surface: &Surface,
    glow: f32,
    at: [u32; 2],
    u: [f32; 2],
    v: [f32; 2],
) -> Texel {
    let mut read = |layer: &Option<Layer>, kind, none: [f32; 4]| {
        layer
            .as_ref()
            .map_or(none, |layer| textures.mean(layer, kind, u, v))
    };
    let values = &surface.values;
    let base = read(&surface.base_color, TexelKind::Colour, [1.0; 4]);
    let normal = read(&surface.normal, TexelKind::Normal, [0.0, 0.0, 1.0, 0.0]);
    let packed = read(&surface.roughness_metallic, TexelKind::Data, [1.0; 4]);
    let occlusion = read(&surface.occlusion, TexelKind::Data, [1.0; 4]);
    let emissive = read(&surface.emissive, TexelKind::Colour, [1.0; 4]);
    let colour = |c: usize| byte(to_srgb((values.base_color[c] * base[c]).clamp(0.0, 1.0)));
    let light = |c: usize| {
        let light = values.emissive[c] * values.emissive_intensity * emissive[c];
        byte(to_srgb(
            (light / glow.max(f32::MIN_POSITIVE)).clamp(0.0, 1.0),
        ))
    };
    let is_there = values.alpha_cutoff.is_none_or(|cutoff| {
        let alpha = values.base_color[3] * values.alpha * base[3];
        if surface.base_color.is_none() {
            return alpha >= cutoff;
        }
        // How much is left of it: a mean at the cutoff is taken for half.
        let cutoff = cutoff.clamp(1e-3, 0.999);
        let left = match alpha < cutoff {
            true => alpha / cutoff * 0.5,
            false => 0.5 + (alpha - cutoff) / (1.0 - cutoff) * 0.5,
        };
        left > threshold(at)
    });
    Texel {
        base_color: [
            colour(0),
            colour(1),
            colour(2),
            if is_there { 255 } else { 0 },
        ],
        normal: encode_normal(normal, surface.normal_scale),
        orm: [
            byte(1.0 + (occlusion[0] - 1.0) * surface.occlusion_strength),
            byte(values.roughness * packed[1]),
            byte(values.metallic * packed[2]),
            255,
        ],
        emissive: [light(0), light(1), light(2), 255],
    }
}

/// A plain normal map, as any other is: how far the normals under a texel
/// spread is left to its own mips.
fn encode_normal(mean: [f32; 4], scale: f32) -> [u8; 4] {
    let n = glam::Vec3::new(mean[0] * scale, mean[1] * scale, mean[2]);
    let n = n.normalize_or(glam::Vec3::Z) * 0.5 + 0.5;
    [byte(n.x), byte(n.y), byte(n.z), 255]
}
