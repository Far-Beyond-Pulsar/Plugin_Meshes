//! A cooked plant as the tests that measure real ones read it: `CLADE_COOKED` names a `.clade`.
#![allow(dead_code)] // Each test file uses its own part.
#![expect(clippy::disallowed_methods)]

use helio_clade_build::cook::{drawn_positions, from_asset, largest_scale, thinnest};
use helio_clade_build::fidelity::{Material, Plant, Proto, Vertex};
use helio_clade_format::cooked::Clade;
use helio_clade_format::source::MaterialRole;
use helio_clade_format::thinning::{decide, density_for, PieceKind, PieceLevel, Tuning};

/// One prototype as the composed cook hands it to `prototype_levels`.
pub struct Assembled {
    pub full: Proto,
    pub base: Proto,
    pub base_error: f32,
    pub thin: f32,
    pub rules: Vec<(Vec<PieceLevel>, PieceKind, f32)>,
}

impl Assembled {
    /// Triangles the pieces draw where a unit covers `px` pixels, thinned as their rules thin them.
    pub fn drawn(&self, px: f32) -> f64 {
        self.rules
            .iter()
            .map(|(levels, kind, scale)| drawn_by_piece(levels, kind, px * scale))
            .sum()
    }
}

/// The composed cook's rule (`clade_vg_cook::drawn_by_piece`).
pub fn drawn_by_piece(levels: &[PieceLevel], kind: &PieceKind, px: f32) -> f64 {
    let t = Tuning::DEFAULT;
    let Some(level) = levels.get(decide(levels, kind, px, 0, None, &t).level as usize) else {
        return 0.0;
    };
    let diameter_px = 2.0 * kind.radius * px;
    let mut density = 1.0f64;
    if t.min_part_px > 0.0 && kind.foliage {
        density *= f64::from(density_for(
            diameter_px,
            kind.plant.part_px(&t),
            kind.plant.max_boost(&t),
        ));
    }
    if t.min_twig_px > 0.0 && kind.tube_radius > 0.0 && diameter_px <= t.max_twig_len_px {
        density *= f64::from(
            (2.0 * kind.tube_radius * level.widen * px / kind.plant.twig_px(&t))
                .clamp(1.0 / kind.plant.twig_cap(&t).max(1.0), 1.0),
        );
    }
    f64::from(level.triangles) * density
}

pub fn assemble(plant: &Clade) -> (Plant, Vec<bool>, Vec<Assembled>) {
    let materials: Vec<Material> = plant
        .materials
        .iter()
        .map(|m| Material {
            tint: m.base_color,
            ..Material::default()
        })
        .collect();
    let foliage: Vec<bool> = plant
        .materials
        .iter()
        .map(|m| m.role == MaterialRole::Foliage)
        .collect();
    let (pieces, cooked) = from_asset(plant, materials);
    let mut out = Vec::new();
    for prototype in &plant.prototypes {
        let mut a = Assembled {
            full: Proto::default(),
            base: Proto::default(),
            base_error: 0.0,
            thin: f32::INFINITY,
            rules: Vec::new(),
        };
        for piece in &prototype.pieces {
            let mesh = piece.mesh as usize;
            let (chain, shape, t) = (&cooked.chains[mesh], &cooked.shapes[mesh], &piece.transform);
            let scale = largest_scale(t);
            let leaf = |k: &u32| foliage[*k as usize];
            let mats = &plant.meshes[mesh].levels[0].triangle_material;
            let (leafy, all) = (mats.iter().any(leaf), mats.iter().all(leaf));
            a.thin = a
                .thin
                .min(thinnest(&chain[0].proto, shape.tube_radius) * scale);
            a.rules.push((
                chain
                    .iter()
                    .map(|r| PieceLevel {
                        error: r.error,
                        triangles: r.proto.tris.len() as u32,
                        widen: r.widen,
                    })
                    .collect(),
                PieceKind {
                    radius: shape.radius,
                    tube_radius: shape.tube_radius,
                    needle: shape.needle_axis.is_some(),
                    solid: !leafy,
                    foliage: all,
                    plant: plant.tuning,
                },
                scale,
            ));
            for (level, rep) in chain.iter().enumerate() {
                let last = level + 1 == chain.len();
                let drawn = drawn_positions(&rep.proto, shape, rep.grow, rep.widen);
                for (wanted, whole) in [(level == 0, &mut a.full), (last, &mut a.base)] {
                    if wanted {
                        let placed = Proto {
                            verts: drawn
                                .iter()
                                .zip(&rep.proto.verts)
                                .map(|(p, v)| Vertex { p: *p, ..*v })
                                .collect(),
                            tris: rep.proto.tris.clone(),
                            tri_material: rep.proto.tri_material.clone(),
                        };
                        helio_clade_build::coarse::append_placed(whole, &placed, t);
                    }
                }
                if last {
                    a.base_error = a.base_error.max(rep.error * scale);
                }
            }
        }
        out.push(a);
    }
    (pieces, foliage, out)
}

pub fn load() -> Option<(String, Clade)> {
    let path = std::path::PathBuf::from(std::env::var_os("CLADE_COOKED")?);
    let name = path.file_stem()?.to_string_lossy().into_owned();
    Some((
        name,
        Clade::decode(&std::fs::read(&path).expect("reads the plant")).expect("decodes it"),
    ))
}

pub fn env(name: &str, default: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// A form of a plant drawn so that a pixel is `pixel` of its units at its middle.
pub fn drawn(
    plant: &Plant,
    centre: [f32; 3],
    radius: f32,
    pixel: f32,
    yaw: f32,
) -> helio_clade_build::fidelity::Image {
    use helio_clade_build::fidelity::{render_resolved, Camera, Light};
    let side = ((2.1 * radius / pixel).ceil() as u32).clamp(8, 900);
    let fov = 0.05f32;
    let distance = side as f32 * pixel * 0.5 / (fov * 0.5).tan();
    let cam = Camera {
        eye: [0.0; 3],
        yaw,
        pitch: -0.2,
        fov_y: fov,
    };
    let f = cam.forward();
    let cam = Camera {
        eye: std::array::from_fn(|k| centre[k] - f[k] * distance),
        ..cam
    };
    render_resolved(plant, &cam, side, side, 2, 16, &Light::default())
}

/// `full | level` over grey, each pixel `zoom` wide.
pub fn side_by_side(images: &[helio_clade_build::fidelity::Image], zoom: u32) -> image::RgbImage {
    let (w, h) = (images[0].w, images[0].h);
    image::RgbImage::from_fn(images.len() as u32 * w * zoom, h * zoom, |x, y| {
        let img = &images[(x / zoom / w) as usize];
        let i = (y / zoom * w + (x / zoom) % w) as usize;
        let sky = (1.0 - img.coverage[i]) * 200.0;
        image::Rgb(std::array::from_fn(|k| {
            (img.rgb[i][k] + sky).min(255.0) as u8
        }))
    })
}
