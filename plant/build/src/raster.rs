//! Still pictures: the one CPU rasteriser behind every picture an editor shows of a mesh or a plant (asset
//! thumbnails, the Clade editor's parts and whole trees, and its outline measure).
//!
//! It draws a [`Plant`] (with the materials the caller holds: many pictures share their textures) straight on
//! (orthographic) from a yaw and a pitch, `ss` x `ss` samples a pixel: depth test, albedo texture with alpha
//! cut-out, one light on each triangle's own plane (both sides alike). What a picture of parts needs, and all it
//! needs; [`crate::fidelity`] is the cook's measure, which follows the engine's perspective
//! camera, resolves over jittered frames and shades by vertex normals, and whose numbers gate a cook, so its renderer
//! stays its own.
//!
//! # How it scales
//!
//! Every placement (and every run of a large mesh's triangles) is drawn by whichever thread is free into one shared
//! buffer: a sample is one `u64`, depth over colour, and drawing is an atomic maximum. So there is nothing to bin,
//! to merge or to copy per thread, and the picture does not depend on the order. Time follows the triangles drawn,
//! memory the samples (8 bytes each).

use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use crate::fidelity::{linear_to_srgb, Material, Plant, V3};

/// Where a picture is taken from: orthographic, `centre` in its middle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    /// Radians; 0 looks at the +z side, growing toward +x.
    pub yaw: f32,
    /// Radians above the horizon.
    pub pitch: f32,
    pub centre: V3,
    /// Pixels a unit.
    pub scale: f32,
}

/// The light every still is drawn under.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    /// Toward the light (world space, unit length).
    pub to_light: V3,
    /// The share of the albedo a plane edge-on to the light keeps.
    pub ambient: f32,
    pub exposure: f32,
}

impl Default for Look {
    fn default() -> Self {
        // (-0.35, 0.8, 0.55), normalised.
        Self {
            to_light: [-0.339_137_5, 0.775_171_4, 0.532_930_36],
            ambient: 0.34,
            exposure: 1.35,
        }
    }
}

/// A picture: 8-bit sRGB with straight alpha, the alpha being the share of the pixel covered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Still {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl Still {
    /// The share of pixel (`x`, `y`) covered, 0 to 255.
    pub fn alpha(&self, x: u32, y: u32) -> u8 {
        self.rgba[((y * self.width + x) * 4 + 3) as usize]
    }

    /// This picture `n` times smaller: each pixel the mean of `n` x `n` of these (fewer at the far edges).
    pub fn smaller(&self, n: u32) -> Self {
        let n = n.max(1);
        let (width, height) = (self.width.div_ceil(n), self.height.div_ceil(n));
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for (y, x) in (0..height).flat_map(|y| (0..width).map(move |x| (y, x))) {
            let mut sum = [0u32; 4];
            for row in y * n..((y + 1) * n).min(self.height) {
                for at in x * n..((x + 1) * n).min(self.width) {
                    let from = ((row * self.width + at) * 4) as usize;
                    sum.iter_mut()
                        .zip(&self.rgba[from..from + 4])
                        .for_each(|(s, &c)| *s += u32::from(c));
                }
            }
            rgba.extend(sum.map(|s| (s / (n * n)) as u8));
        }
        Self {
            width,
            height,
            rgba,
        }
    }

    /// How this picture's outline compares with `other`'s, both taken from one [`View`] at one size: covered by both
    /// over covered by either, and covered here over covered there. An empty pair matches.
    pub fn outline(&self, other: &Self) -> Outline {
        assert_eq!((self.width, self.height), (other.width, other.height));
        let (mut both, mut either, mut here, mut there) = (0u64, 0u64, 0u64, 0u64);
        for (a, b) in self.rgba.chunks_exact(4).zip(other.rgba.chunks_exact(4)) {
            let (a, b) = (u64::from(a[3]), u64::from(b[3]));
            both += a.min(b);
            either += a.max(b);
            here += a;
            there += b;
        }
        let share = |a: u64, b: u64| {
            if b == 0 {
                if a == 0 {
                    1.0
                } else {
                    0.0
                }
            } else {
                (a as f64 / b as f64) as f32
            }
        };
        Outline {
            same: share(both, either),
            area: share(here, there),
        }
    }

    /// The area covered, in pixels.
    pub fn covered(&self) -> f32 {
        (self
            .rgba
            .chunks_exact(4)
            .map(|p| u64::from(p[3]))
            .sum::<u64>() as f64
            / 255.0) as f32
    }
}

/// [`Still::outline`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outline {
    pub same: f32,
    pub area: f32,
}

/// The camera's axes in the world: right, up, and toward the viewer.
fn axes(yaw: f32, pitch: f32) -> [V3; 3] {
    let ((sy, cy), (sp, cp)) = (yaw.sin_cos(), pitch.sin_cos());
    [
        [cy, 0.0, -sy],
        [-sy * sp, cp, -cy * sp],
        [sy * cp, sp, cy * cp],
    ]
}

fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `rows` (each a linear form and an offset) after the affine `m`.
fn after(rows: &[(V3, f32); 3], m: &[[f32; 4]; 3]) -> [[f32; 4]; 3] {
    std::array::from_fn(|r| {
        let (a, offset) = rows[r];
        std::array::from_fn(|c| {
            a[0] * m[0][c] + a[1] * m[1][c] + a[2] * m[2][c] + if c == 3 { offset } else { 0.0 }
        })
    })
}

fn apply(m: &[[f32; 4]; 3], p: V3) -> V3 {
    std::array::from_fn(|r| m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3])
}

/// Triangles of one mesh a thread takes at a time.
const RUN: usize = 4096;

/// The box around everything drawn, along the camera's axes: `(least, most)`. `None` when nothing is.
fn extent(plant: &Plant, axes: &[V3; 3]) -> Option<(V3, V3)> {
    let rows = axes.map(|a| (a, 0.0));
    let none = || ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    let join = |a: (V3, V3), b: (V3, V3)| {
        (
            std::array::from_fn(|k| a.0[k].min(b.0[k])),
            std::array::from_fn(|k| a.1[k].max(b.1[k])),
        )
    };
    let (lo, hi) = plant
        .placements
        .par_iter()
        .map(|pl| {
            let (proto, m) = (&plant.protos[pl.proto as usize], after(&rows, &pl.m));
            proto
                .tris
                .par_chunks(RUN)
                .map(|run| {
                    run.iter().flatten().fold(none(), |b, &i| {
                        let p = apply(&m, proto.verts[i as usize].p);
                        join(b, (p, p))
                    })
                })
                .reduce(none, join)
        })
        .reduce(none, join);
    (lo[0] <= hi[0]).then_some((lo, hi))
}

/// The view from (`yaw`, `pitch`) that shows all of `plant` in the middle of `width` x `height` pixels, filling
/// `fill` of the tighter side. `None` when it draws nothing.
pub fn fit(
    plant: &Plant,
    yaw: f32,
    pitch: f32,
    width: u32,
    height: u32,
    fill: f32,
) -> Option<View> {
    let axes = axes(yaw, pitch);
    let (lo, hi) = extent(plant, &axes)?;
    let mid: V3 = std::array::from_fn(|k| 0.5 * (lo[k] + hi[k]));
    let centre = std::array::from_fn(|k| (0..3).map(|a| axes[a][k] * mid[a]).sum());
    let units = ((hi[0] - lo[0]) / width as f32)
        .max((hi[1] - lo[1]) / height as f32)
        .max(1e-9);
    Some(View {
        yaw,
        pitch,
        centre,
        scale: fill / units,
    })
}

/// Colour packed under a sample's depth: 10 bits a channel, square root encoded.
fn pack(rgb: V3) -> u64 {
    rgb.iter().fold(0, |w, &c| {
        w << 10 | (c.clamp(0.0, 1.0).sqrt() * 1023.0 + 0.5) as u64
    })
}

fn unpack(w: u64) -> V3 {
    [20, 10, 0].map(|shift| {
        let c = ((w >> shift) & 1023) as f32 / 1023.0;
        c * c
    })
}

/// Draws `plant` with `materials` (what its triangles index, in place of [`Plant::materials`]) from `view` into `width` x `height` pixels with `ss` x `ss` samples each.
pub fn draw(
    plant: &Plant,
    materials: &[&Material],
    view: &View,
    width: u32,
    height: u32,
    ss: u32,
    look: &Look,
) -> Still {
    let (w, h) = ((width * ss) as usize, (height * ss) as usize);
    let samples: Vec<AtomicU64> = (0..w * h)
        .into_par_iter()
        .map(|_| AtomicU64::new(0))
        .collect();
    let axes = axes(view.yaw, view.pitch);
    let Some((lo, hi)) = extent(plant, &axes) else {
        return Still {
            width,
            height,
            rgba: vec![0; (width * height * 4) as usize],
        };
    };
    let scale = view.scale * ss as f32;
    // To samples across, samples down, and depth in 0..1 (nearer is larger).
    let depth = 1.0 / (hi[2] - lo[2]).max(1e-9);
    let down = axes[1].map(|x| -x * scale);
    let rows = [
        (
            axes[0].map(|x| x * scale),
            w as f32 * 0.5 - dot(axes[0], view.centre) * scale,
        ),
        (down, h as f32 * 0.5 - dot(down, view.centre)),
        (axes[2].map(|x| x * depth), -lo[2] * depth),
    ];
    // The light over the camera's axes, scaled so a plane spanned in those units shades right.
    let light = [
        dot(axes[0], look.to_light),
        -dot(axes[1], look.to_light),
        dot(axes[2], look.to_light),
    ];
    let target = Target {
        samples: &samples,
        w,
        h,
        light,
        deep: scale / depth,
        look,
    };
    plant.placements.par_iter().for_each(|pl| {
        let proto = &plant.protos[pl.proto as usize];
        let m = after(&rows, &pl.m);
        proto
            .tris
            .par_chunks(RUN)
            .enumerate()
            .for_each(|(run, tris)| {
                for (i, t) in tris.iter().enumerate() {
                    let v = t.map(|k| &proto.verts[k as usize]);
                    let material = proto
                        .tri_material
                        .get(run * RUN + i)
                        .and_then(|&k| materials.get(k as usize).copied());
                    target.triangle(v.map(|v| apply(&m, v.p)), v.map(|v| v.uv), material);
                }
            });
    });
    resolve(&samples, width, height, ss as usize, look.exposure)
}

struct Target<'a> {
    samples: &'a [AtomicU64],
    w: usize,
    h: usize,
    /// Toward the light, along the samples' axes (across, down, near).
    light: V3,
    /// Samples a unit of depth.
    deep: f32,
    look: &'a Look,
}

impl Target<'_> {
    fn triangle(&self, p: [V3; 3], uv: [[f32; 2]; 3], material: Option<&Material>) {
        let [a, b, c] = p;
        // The samples whose middles the triangle's box holds: none for most triangles of a far plant.
        let range = |k: usize, n: usize| {
            let lo = (a[k].min(b[k]).min(c[k]) - 0.5).ceil().max(0.0);
            let hi = (a[k].max(b[k]).max(c[k]) - 0.5).floor().min(n as f32 - 1.0);
            (lo <= hi).then_some((lo as usize, hi as usize))
        };
        let Some((x0, x1)) = range(0, self.w) else {
            return;
        };
        let Some((y0, y1)) = range(1, self.h) else {
            return;
        };
        let (e1, e2) = (
            [b[0] - a[0], b[1] - a[1], (b[2] - a[2]) * self.deep],
            [c[0] - a[0], c[1] - a[1], (c[2] - a[2]) * self.deep],
        );
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        // Twice the triangle's area in samples: the plane's component toward the viewer.
        let area = n[2];
        if area.abs() < 1e-9 {
            return;
        }
        let shade = self.look.ambient
            + (1.0 - self.look.ambient) * (dot(n, self.light) / dot(n, n).sqrt()).abs();
        let inv = 1.0 / area;
        for y in y0..=y1 {
            let py = y as f32 + 0.5 - a[1];
            for x in x0..=x1 {
                let px = x as f32 + 0.5 - a[0];
                let wb = (px * e2[1] - py * e2[0]) * inv;
                let wc = (e1[0] * py - e1[1] * px) * inv;
                let wa = 1.0 - wb - wc;
                if wa < 0.0 || wb < 0.0 || wc < 0.0 {
                    continue;
                }
                let z = (wa * a[2] + wb * b[2] + wc * c[2]).clamp(0.0, 1.0);
                // 24 bits hold what an `f32` in 0..1 can tell apart; a hit is never 0 (nothing drawn).
                let key = ((z * 16_777_214.0) as u64 + 1) << 32;
                let sample = &self.samples[y * self.w + x];
                if key < sample.load(Ordering::Relaxed) & !0xffff_ffff {
                    continue;
                }
                let mut rgb = [0.5; 3];
                if let Some(m) = material {
                    rgb = m.tint;
                    if let Some(t) = &m.albedo {
                        let at = |k: usize| wa * uv[0][k] + wb * uv[1][k] + wc * uv[2][k];
                        let texel = t.sample([at(0), at(1)]);
                        if m.alpha_cutoff.is_some_and(|cut| texel[3] < cut) {
                            continue;
                        }
                        rgb = std::array::from_fn(|k| texel[k] * m.tint[k]);
                    }
                }
                sample.fetch_max(key | pack(rgb.map(|c| c * shade)), Ordering::Relaxed);
            }
        }
    }
}

/// The samples averaged a pixel, in linear light; the colour is that of the covered part.
fn resolve(samples: &[AtomicU64], width: u32, height: u32, ss: usize, exposure: f32) -> Still {
    let w = width as usize * ss;
    let mut rgba = vec![0u8; (width * height * 4) as usize];
    rgba.par_chunks_exact_mut((width * 4) as usize)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, out) in row.chunks_exact_mut(4).enumerate() {
                let (mut sum, mut hit) = ([0.0f32; 3], 0usize);
                for sy in 0..ss {
                    for s in &samples[(y * ss + sy) * w + x * ss..][..ss] {
                        let s = s.load(Ordering::Relaxed);
                        if s != 0 {
                            let c = unpack(s);
                            sum = std::array::from_fn(|k| sum[k] + c[k]);
                            hit += 1;
                        }
                    }
                }
                if hit > 0 {
                    for k in 0..3 {
                        out[k] =
                            (linear_to_srgb(sum[k] / hit as f32 * exposure) * 255.0 + 0.5) as u8;
                    }
                    out[3] = (hit as f32 / (ss * ss) as f32 * 255.0 + 0.5) as u8;
                }
            }
        });
    Still {
        width,
        height,
        rgba,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fidelity::{Placement, Proto, Texture, Vertex};

    /// A square of side `2 r` facing +z at depth `z`, uv 0..1 from its lower left.
    fn square(r: f32, z: f32, material: u32) -> Proto {
        let v = |x: f32, y: f32| Vertex {
            p: [x * r, y * r, z],
            n: [0.0, 0.0, 1.0],
            uv: [x * 0.5 + 0.5, y * 0.5 + 0.5],
        };
        Proto {
            verts: vec![v(-1.0, -1.0), v(1.0, -1.0), v(1.0, 1.0), v(-1.0, 1.0)],
            tris: vec![[0, 1, 2], [0, 2, 3]],
            tri_material: vec![material; 2],
        }
    }

    /// `draw` with the plant's own materials.
    fn shot(plant: &Plant, view: &View, width: u32, height: u32, ss: u32, look: &Look) -> Still {
        draw(
            plant,
            &plant.materials.iter().collect::<Vec<_>>(),
            view,
            width,
            height,
            ss,
            look,
        )
    }

    fn tint(c: V3) -> Material {
        Material {
            tint: c,
            ..Material::default()
        }
    }

    fn front(scale: f32) -> View {
        View {
            yaw: 0.0,
            pitch: 0.0,
            centre: [0.0; 3],
            scale,
        }
    }

    fn pixel(s: &Still, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * s.width + x) * 4) as usize;
        s.rgba[i..i + 4].try_into().unwrap()
    }

    #[test]
    fn the_nearer_square_covers_the_farther_one_in_either_order() {
        let near = square(0.5, 1.0, 0);
        let far = square(1.0, -1.0, 1);
        let place = |proto| Placement {
            proto,
            m: Placement::IDENTITY,
        };
        for order in [[0, 1], [1, 0]] {
            let plant = Plant {
                protos: vec![near.clone(), far.clone()],
                placements: order.map(place).to_vec(),
                materials: vec![tint([0.8, 0.0, 0.0]), tint([0.0, 0.0, 0.8])],
            };
            // 10 pixels a unit: the far square is 20 pixels wide, the near one 10, in a picture of 40.
            let s = shot(&plant, &front(10.0), 40, 40, 2, &Look::default());
            let (middle, rim) = (pixel(&s, 20, 20), pixel(&s, 12, 20));
            assert!(
                middle[0] > 100 && middle[2] == 0 && middle[3] == 255,
                "{middle:?}"
            );
            assert!(rim[2] > 100 && rim[0] == 0 && rim[3] == 255, "{rim:?}");
            assert_eq!(pixel(&s, 5, 20), [0; 4]);
            assert_eq!(s.covered(), 400.0);
        }
    }

    #[test]
    fn a_leaf_is_cut_out_by_its_texture_and_a_covered_share_is_the_alpha() {
        // Left half opaque green, right half cut away.
        let albedo = Texture {
            w: 2,
            h: 1,
            texels: vec![[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]],
        };
        let leaf = Material {
            albedo: Some(albedo),
            tint: [1.0; 3],
            alpha_cutoff: Some(0.5),
            hashed_alpha: false,
        };
        let plant = Plant::single(square(1.0, 0.0, 0), vec![leaf]);
        let s = shot(&plant, &front(10.0), 40, 40, 4, &Look::default());
        assert!(pixel(&s, 15, 20)[1] > 200 && pixel(&s, 15, 20)[3] == 255);
        assert_eq!(pixel(&s, 25, 20)[3], 0);
        // A square ending halfway through a pixel covers half of it.
        let plant = Plant::single(square(1.0, 0.0, 0), vec![tint([0.5; 3])]);
        let s = shot(&plant, &front(10.5), 40, 40, 4, &Look::default());
        assert_eq!((pixel(&s, 9, 20)[3], pixel(&s, 10, 20)[3]), (128, 255));
    }

    #[test]
    fn a_plane_facing_the_light_is_brightest_and_both_its_sides_shade_alike() {
        let look = Look {
            to_light: [0.0, 0.0, 1.0],
            ambient: 0.25,
            exposure: 1.0,
        };
        let plant = Plant::single(square(1.0, 0.0, 0), vec![tint([0.5; 3])]);
        let at = |yaw: f32| {
            pixel(
                &shot(&plant, &View { yaw, ..front(10.0) }, 40, 40, 1, &look),
                20,
                20,
            )[0]
        };
        let full = (linear_to_srgb(0.5) * 255.0).round() as u8;
        assert!(at(0.0).abs_diff(full) <= 1 && at(std::f32::consts::PI).abs_diff(full) <= 1);
        // The light is the world's: seen from another side the plane is as bright.
        assert!(at(1.0).abs_diff(full) <= 1, "{}", at(1.0));
        let turned = [
            [0.5, 0.0, -0.866_025_4, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.866_025_4, 0.0, 0.5, 0.0],
        ];
        let mut tilted = plant.clone();
        tilted.placements[0].m = turned;
        let half = pixel(&shot(&tilted, &front(10.0), 40, 40, 1, &look), 20, 20)[0];
        assert!(
            half.abs_diff((linear_to_srgb(0.5 * (0.25 + 0.75 * 0.5)) * 255.0).round() as u8) <= 1,
            "{half}"
        );
    }

    #[test]
    fn a_fitted_view_centres_the_plant_and_fills_the_tighter_side() {
        let mut plant = Plant::single(square(3.0, 0.0, 0), vec![tint([0.5; 3])]);
        plant.placements[0].m[0][3] = 40.0;
        plant.placements[0].m[1][3] = -7.0;
        let view = fit(&plant, 0.0, 0.0, 60, 100, 0.9).unwrap();
        assert!((view.scale - 9.0).abs() < 1e-3, "{view:?}");
        let s = shot(&plant, &view, 60, 100, 2, &Look::default());
        assert!((s.covered() - 54.0 * 54.0).abs() < 60.0, "{}", s.covered());
        assert_eq!(
            (s.alpha(30, 50), s.alpha(1, 50), s.alpha(30, 20)),
            (255, 0, 0)
        );
        assert!(fit(&Plant::default(), 0.0, 0.0, 10, 10, 1.0).is_none());
    }

    #[test]
    fn a_smaller_picture_keeps_what_is_covered() {
        let rgba: Vec<u8> = (0..5 * 4)
            .flat_map(|i| [10, 20, 30, if i % 5 < 2 { 200 } else { 0 }])
            .collect();
        let small = Still {
            width: 5,
            height: 4,
            rgba,
        }
        .smaller(2);
        assert_eq!((small.width, small.height), (3, 2));
        assert_eq!(
            (0..3).map(|x| small.alpha(x, 1)).collect::<Vec<_>>(),
            [200, 0, 0]
        );
        assert_eq!(small.rgba[..3], [10, 20, 30]);
    }

    #[test]
    fn outlines_compare_by_covered_area() {
        let of = |r: f32| {
            shot(
                &Plant::single(square(r, 0.0, 0), vec![tint([0.5; 3])]),
                &front(10.0),
                40,
                40,
                2,
                &Look::default(),
            )
        };
        let (small, large) = (of(0.5), of(1.0));
        assert_eq!(
            small.outline(&large),
            Outline {
                same: 0.25,
                area: 0.25
            }
        );
        assert_eq!(
            large.outline(&small),
            Outline {
                same: 0.25,
                area: 4.0
            }
        );
        assert_eq!(
            large.outline(&large),
            Outline {
                same: 1.0,
                area: 1.0
            }
        );
    }

    /// Many overlapping placements over many threads: the picture is the same every time.
    #[test]
    fn the_picture_does_not_depend_on_the_order_of_the_threads() {
        let placements = (0..3000u32)
            .map(|i| {
                let f = |k: u32| {
                    (i.wrapping_mul(2_654_435_761).rotate_left(k) >> 8) as f32 / (1u32 << 24) as f32
                        * 2.0
                        - 1.0
                };
                Placement {
                    proto: i % 2,
                    m: [
                        [0.3, 0.0, 0.1, f(0)],
                        [0.0, 0.3, 0.0, f(9)],
                        [-0.1, 0.0, 0.3, f(17)],
                    ],
                }
            })
            .collect();
        let plant = Plant {
            protos: vec![square(0.3, 0.0, 0), square(0.4, 0.0, 1)],
            placements,
            materials: vec![tint([0.7, 0.2, 0.1]), tint([0.1, 0.6, 0.2])],
        };
        let view = fit(&plant, 0.6, 0.45, 64, 64, 0.9).unwrap();
        let first = shot(&plant, &view, 64, 64, 3, &Look::default());
        for _ in 0..5 {
            assert_eq!(shot(&plant, &view, 64, 64, 3, &Look::default()), first);
        }
    }
}
