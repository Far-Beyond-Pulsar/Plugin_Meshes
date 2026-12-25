//! `KHR_materials_pbrSpecularGlossiness` as metallic-roughness: the loader
//! reads none of that extension, so the importer converts it (the Khronos
//! conversion: a metallic factor from how much of the specular colour the
//! diffuse does not account for, the base colour from both, the roughness
//! from the glossiness) per texel into two textures a material reads like any
//! other import.

use std::path::{Path, PathBuf};

const DIELECTRIC: f32 = 0.04;
const EPSILON: f32 = 1e-4;

fn to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn perceived(c: [f32; 3]) -> f32 {
    (0.299 * c[0] * c[0] + 0.587 * c[1] * c[1] + 0.114 * c[2] * c[2]).sqrt()
}

/// The metallic-roughness of one specular-glossiness texel (linear colours):
/// base colour, metallic, roughness.
pub fn convert(diffuse: [f32; 3], specular: [f32; 3], glossiness: f32) -> ([f32; 3], f32, f32) {
    let strength = specular[0].max(specular[1]).max(specular[2]);
    let one_minus = 1.0 - strength;
    let spec_bright = perceived(specular);
    let metallic = if spec_bright < DIELECTRIC {
        0.0
    } else {
        let b =
            perceived(diffuse) * one_minus / (1.0 - DIELECTRIC) + spec_bright - 2.0 * DIELECTRIC;
        let c = DIELECTRIC - spec_bright;
        let disc = (b * b - 4.0 * DIELECTRIC * c).max(0.0);
        ((-b + disc.sqrt()) / (2.0 * DIELECTRIC)).clamp(0.0, 1.0)
    };
    let from_diffuse =
        diffuse.map(|d| d * one_minus / (1.0 - DIELECTRIC) / (1.0 - metallic).max(EPSILON));
    let from_specular =
        specular.map(|s| (s - DIELECTRIC * (1.0 - metallic)) / metallic.max(EPSILON));
    let t = metallic * metallic;
    let base =
        [0, 1, 2].map(|i| (from_diffuse[i] * (1.0 - t) + from_specular[i] * t).clamp(0.0, 1.0));
    (base, metallic, (1.0 - glossiness).clamp(0.0, 1.0))
}

/// What a source image gives the conversion: its texels, or a constant.
pub struct Inputs<'a> {
    pub diffuse_image: Option<&'a Path>,
    pub specular_image: Option<&'a Path>,
    pub diffuse_factor: [f32; 4],
    pub specular_factor: [f32; 3],
    pub glossiness_factor: f32,
}

/// Writes the base colour (sRGB, alpha kept) and the packed metallic-roughness
/// (G roughness, B metallic, R full: no occlusion) textures of the
/// conversion into `dir`, named for `stem`. `None` where an image cannot be read.
pub fn write_textures(inputs: &Inputs, dir: &Path, stem: &str) -> Option<(PathBuf, PathBuf)> {
    let diffuse = inputs
        .diffuse_image
        .and_then(|p| image::open(p).ok())
        .map(|i| i.to_rgba8());
    let specular = inputs
        .specular_image
        .and_then(|p| image::open(p).ok())
        .map(|i| i.to_rgba8());
    let (width, height) = match (&diffuse, &specular) {
        (Some(d), _) => d.dimensions(),
        (None, Some(s)) => s.dimensions(),
        _ => return None,
    };
    let specular = specular.map(|s| {
        if s.dimensions() == (width, height) {
            s
        } else {
            image::imageops::resize(&s, width, height, image::imageops::FilterType::Triangle)
        }
    });
    let mut base = image::RgbaImage::new(width, height);
    let mut orm = image::RgbImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let (d, alpha) = match &diffuse {
                Some(img) => {
                    let p = img.get_pixel(x, y).0;
                    (
                        [0, 1, 2]
                            .map(|i| to_linear(p[i] as f32 / 255.0) * inputs.diffuse_factor[i]),
                        p[3] as f32 / 255.0 * inputs.diffuse_factor[3],
                    )
                }
                None => (
                    [
                        inputs.diffuse_factor[0],
                        inputs.diffuse_factor[1],
                        inputs.diffuse_factor[2],
                    ],
                    inputs.diffuse_factor[3],
                ),
            };
            let (s, gloss) = match &specular {
                Some(img) => {
                    let p = img.get_pixel(x, y).0;
                    (
                        [0, 1, 2]
                            .map(|i| to_linear(p[i] as f32 / 255.0) * inputs.specular_factor[i]),
                        p[3] as f32 / 255.0 * inputs.glossiness_factor,
                    )
                }
                None => (inputs.specular_factor, inputs.glossiness_factor),
            };
            let (color, metallic, roughness) = convert(d, s, gloss);
            let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            base.put_pixel(
                x,
                y,
                image::Rgba([
                    byte(to_srgb(color[0])),
                    byte(to_srgb(color[1])),
                    byte(to_srgb(color[2])),
                    byte(alpha),
                ]),
            );
            orm.put_pixel(x, y, image::Rgb([255, byte(roughness), byte(metallic)]));
        }
    }
    engine_fs::virtual_fs::create_dir_all(dir).ok()?;
    let base_path = dir.join(format!("{stem}_basecolor.png"));
    let orm_path = dir.join(format!("{stem}_orm.png"));
    base.save(&base_path).ok()?;
    orm.save(&orm_path).ok()?;
    Some((base_path, orm_path))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dielectric_stays_one_and_a_metal_takes_its_colour_from_the_specular() {
        // White plastic: diffuse 0.8, the dielectric's specular.
        let (base, metallic, rough) = convert([0.8; 3], [0.04; 3], 0.5);
        assert!(
            metallic < 0.01 && (base[0] - 0.8).abs() < 0.02,
            "{base:?} {metallic}"
        );
        assert!((rough - 0.5).abs() < 1e-6);
        // Gold: no diffuse, a coloured specular.
        let (base, metallic, _) = convert([0.0; 3], [1.0, 0.77, 0.34], 0.8);
        assert!(metallic > 0.95, "{metallic}");
        assert!(
            (base[0] - 1.0).abs() < 0.05
                && (base[1] - 0.77).abs() < 0.05
                && (base[2] - 0.34).abs() < 0.05,
            "{base:?}"
        );
    }
}
