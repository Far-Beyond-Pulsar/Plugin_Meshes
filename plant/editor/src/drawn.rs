//! The plant as geometry a still can be taken of: a piece, a block, or all of it as drawn at a distance. The levels
//! and the thinning are the cook's own twin of the GPU's rules (`helio_clade_build::cook::choose` and `apply`, over
//! `helio_clade_format::thinning`); nothing is decided here.

use std::borrow::Cow;
use std::path::{Path, PathBuf};

use helio_clade_build::cook::{
    Choice, Cooked, DEFAULT_PIXEL_ERROR, Role, Thinning, apply, choose_ranked, from_asset,
    largest_scale, roles,
};
use helio_clade_build::fidelity::{
    Camera, Material, Placement, Plant, Texture, V3, srgb_to_linear,
};
use helio_clade_build::raster::{self, Look, Still, View};
use helio_clade_format::cooked::{Clade, CookedLevel, CookedMesh};
use helio_clade_format::source::{MaterialRole, PlantSource, SourceMaterial};
use helio_clade_format::thinning::{part_rank, placement_offset};

use crate::composed::{self, Composed, Cut};
use crate::document::{Document, Freshness};
use crate::model::{DISTANCES, SIDES};
use crate::original;

/// The picture the distances are for: this many pixels high, with this field of view.
pub const HEIGHT_PX: u32 = 1440;
pub const FOV_DEGREES: f32 = 60.0;

/// Pixels a metre covers a metre away.
pub fn px_per_metre_at_one() -> f32 {
    camera([0.0; 3]).scale(HEIGHT_PX)
}

fn camera(eye: V3) -> Camera {
    Camera {
        eye,
        yaw: 0.0,
        pitch: 0.0,
        fov_y: FOV_DEGREES.to_radians(),
    }
}

/// Where parts are seen from, as asset thumbnails are.
const PART_VIEW: (f32, f32) = (0.6, 0.45);
/// Where whole trees are seen from: side 0, and slightly from above.
const PLANT_YAW: f32 = 0.3;
pub const PLANT_PITCH: f32 = 0.1;

pub fn side_yaw(side: u32) -> f32 {
    PLANT_YAW + (side % SIDES) as f32 * std::f32::consts::TAU / SIDES as f32
}

/// The plant's file as a cooked one: the cooked file with the document's placements, or, without one that goes with the
/// source, the source itself with one level a mesh.
fn asset(doc: &Document) -> Option<(Cow<'_, Clade>, bool)> {
    let placements = doc.placements();
    let fits = |prototypes: usize| placements.iter().all(|(p, _)| (*p as usize) < prototypes);
    let cooked = doc.cooked.as_ref().map(|c| &c.plant).filter(|c| {
        doc.source
            .as_ref()
            .is_none_or(|s| s.plant.prototypes.len() == c.prototypes.len())
            && fits(c.prototypes.len())
    });
    if let Some(c) = cooked {
        let same = c.placements.len() == placements.len()
            && c.placements
                .iter()
                .zip(&placements)
                .all(|(a, b)| a.prototype == b.0 && a.transform == b.1);
        if same {
            return Some((Cow::Borrowed(c), true));
        }
        let placements = placements
            .into_iter()
            .map(
                |(prototype, transform)| helio_clade_format::source::Placement {
                    prototype,
                    transform,
                },
            )
            .collect();
        return Some((
            Cow::Owned(Clade {
                placements,
                ..c.clone()
            }),
            true,
        ));
    }
    let source = &doc.source.as_ref()?.plant;
    fits(source.prototypes.len()).then(|| (Cow::Owned(uncooked(source)), false))
}

fn uncooked(source: &PlantSource) -> Clade {
    let meshes = source
        .meshes
        .iter()
        .map(|m| {
            let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
            for v in &m.vertices {
                lo = std::array::from_fn(|k| lo[k].min(v.position[k]));
                hi = std::array::from_fn(|k| hi[k].max(v.position[k]));
            }
            let centre: V3 = if m.vertices.is_empty() {
                [0.0; 3]
            } else {
                std::array::from_fn(|k| 0.5 * (lo[k] + hi[k]))
            };
            let radius = m
                .vertices
                .iter()
                .map(|v| {
                    (0..3)
                        .map(|k| (v.position[k] - centre[k]).powi(2))
                        .sum::<f32>()
                })
                .fold(0.0, f32::max)
                .sqrt();
            let level = CookedLevel {
                triangles: m.triangles.clone(),
                triangle_material: m.triangle_material.clone(),
                error: 0.0,
                grow: 1.0,
                widen: 1.0,
            };
            CookedMesh {
                vertices: m.vertices.clone(),
                centre,
                radius,
                tube_radius: 0.0,
                levels: vec![level],
            }
        })
        .collect();
    Clade {
        materials: source.materials.clone(),
        meshes,
        prototypes: source.prototypes.clone(),
        placements: source.placements.clone(),
        ..Clade::default()
    }
}

pub struct Drawn {
    /// Every placed piece, block after block of the plant's placements (its meshes are in `cooked`).
    pieces: Plant,
    cooked: Cooked,
    roles: Vec<Role>,
    /// Per prototype: the pieces it places.
    prototypes: Vec<Vec<Placement>>,
    /// Per placed piece: its prototype.
    prototype_of: Vec<u32>,
    /// Per placed piece: its thinning rank, the renderer's, so a picture drops the parts the renderer drops.
    ranks: Vec<u32>,
    /// Per prototype: its placements' largest scale.
    pub placed_scale: Vec<f32>,
    /// Whether there are levels to choose from (a cooked file).
    pub cooked_levels: bool,
    /// What the renderer draws, from the composed file: absent when it is, or is of another plant, and then the pieces'
    /// own levels stand for it.
    composed: Option<Composed>,
    /// The plant's axis and the box every side of it fits: centre, horizontal reach, half the height.
    centre: V3,
    reach: f32,
    half_height: f32,
    /// What the pictures depend on: the plant's bytes, hashed (`None` for a plant no file could hold).
    pub content: Option<u64>,
}

impl Drawn {
    /// `None` when neither of the document's files reads.
    pub fn of(doc: &Document) -> Option<Self> {
        let (clade, cooked_levels) = asset(doc)?;
        let content = clade
            .encode()
            .ok()
            .map(|bytes| helio_clade_format::fnv1a64(&bytes));
        let (mut pieces, cooked) = from_asset(&clade, Vec::new());
        let foliage: Vec<bool> = clade
            .materials
            .iter()
            .map(|m| m.role == MaterialRole::Foliage)
            .collect();
        let roles = roles(&pieces, &foliage);
        let sphere = pieces.sphere();
        // The levels hold the geometry from here on.
        pieces.protos = Vec::new();
        let prototypes: Vec<Vec<Placement>> = clade
            .prototypes
            .iter()
            .map(|p| {
                p.pieces
                    .iter()
                    .map(|pc| Placement {
                        proto: pc.mesh,
                        m: pc.transform,
                    })
                    .collect()
            })
            .collect();
        let prototype_of = clade
            .placements
            .iter()
            .flat_map(|pl| {
                std::iter::repeat_n(pl.prototype, prototypes[pl.prototype as usize].len())
            })
            .collect();
        let mut ranks = Vec::with_capacity(pieces.placements.len());
        for pl in &clade.placements {
            let offset = placement_offset(ranks.len() as u32);
            ranks.extend(
                (0..prototypes[pl.prototype as usize].len() as u32)
                    .map(|piece| part_rank(piece, offset)),
            );
        }
        let mut placed_scale = vec![0.0f32; prototypes.len()];
        for pl in &clade.placements {
            let s = &mut placed_scale[pl.prototype as usize];
            *s = s.max(largest_scale(&pl.transform));
        }
        let (centre, half_height) = doc.bounds.map_or(([0.0; 3], 0.5), |b| {
            (
                std::array::from_fn(|k| 0.5 * (b.min[k] + b.max[k])),
                0.5 * b.height(),
            )
        });
        let reach = pieces
            .placements
            .iter()
            .map(|pl| {
                let shape = &cooked.shapes[pl.proto as usize];
                let at = |r: usize| {
                    (0..3).map(|c| pl.m[r][c] * shape.centre[c]).sum::<f32>() + pl.m[r][3]
                        - centre[r]
                };
                at(0).hypot(at(2)) + shape.radius * largest_scale(&pl.m)
            })
            // A long limb's sphere reaches past everything: no farther than the box's corner.
            .fold(0.0, f32::max)
            .min(doc.bounds.map_or(0.5, |b| {
                0.5 * (b.max[0] - b.min[0]).hypot(b.max[2] - b.min[2])
            }));
        let made = doc.composed.as_ref().filter(|c| {
            cooked_levels
                && c.freshness != Freshness::Stale
                && composed::fits(&c.plant, &doc.placements())
        });
        let composed = made.and_then(|c| {
            Composed::read(&c.plant, sphere)
                .map_err(|error| tracing::warn!("{}: {error}", c.info.path.display()))
                .ok()
        });
        // The pictures differ with it.
        let content = content.map(|own| match (&composed, made) {
            (Some(_), Some(c)) => helio_clade_format::fnv1a64(
                &[
                    own.to_le_bytes(),
                    c.plant.source_hash.to_le_bytes(),
                    (u64::from(c.plant.clade_cook) << 32 | u64::from(c.plant.vg_cook))
                        .to_le_bytes(),
                ]
                .concat(),
            ),
            _ => own,
        });
        Some(Self {
            composed,
            pieces,
            cooked,
            roles,
            prototypes,
            prototype_of,
            ranks,
            placed_scale,
            cooked_levels,
            centre,
            reach,
            half_height,
            content,
        })
    }

    pub fn mesh_count(&self) -> usize {
        self.cooked.chains.len()
    }

    pub fn is_leaf(&self, mesh: usize) -> bool {
        self.roles.get(mesh) == Some(&Role::Foliage)
    }

    pub fn levels(&self, mesh: usize) -> &[helio_clade_build::cook::Rep] {
        self.cooked.chains.get(mesh).map_or(&[], Vec::as_slice)
    }

    pub fn prototypes(&self) -> &[Vec<Placement>] {
        &self.prototypes
    }

    /// What every placed piece draws seen from `distance` metres: `(prototype, mesh, choice)`, a scale of 0 meaning
    /// thinned out. Without levels, everything whole.
    pub fn at(&self, distance: f32) -> Vec<(u32, u32, Choice)> {
        let chosen = self.choose(distance);
        self.prototype_of
            .iter()
            .zip(&self.pieces.placements)
            .zip(chosen)
            .map(|((&p, pl), c)| (p, pl.proto, c))
            .collect()
    }

    fn choose(&self, distance: f32) -> Vec<Choice> {
        if !self.cooked_levels {
            return vec![
                Choice {
                    rep: 0,
                    scale: 1.0,
                    widen: 1.0,
                    across: false
                };
                self.pieces.placements.len()
            ];
        }
        choose_ranked(
            &self.pieces,
            &self.cooked,
            &self.roles,
            &self.eye(distance),
            HEIGHT_PX,
            DEFAULT_PIXEL_ERROR,
            &Thinning::DEFAULT,
            None,
            self.cooked.plant,
            |i| self.ranks[i],
        )
    }

    fn eye(&self, distance: f32) -> Camera {
        // As `distance::View` stands: beside the plant's axis, at eye height.
        camera([self.centre[0], 1.7, self.centre[2] + distance])
    }

    /// What the renderer draws from `distance` metres; `None` without the composed file.
    pub fn cut(&self, distance: f32) -> Option<Cut> {
        self.composed
            .as_ref()
            .map(|c| c.count(&self.eye(distance), HEIGHT_PX))
    }

    /// The whole plant as drawn from `distance` metres.
    pub fn plant(&self, distance: f32) -> Plant {
        if let Some(c) = &self.composed {
            return c.plant(&self.eye(distance), HEIGHT_PX);
        }
        apply(&self.pieces, &self.cooked, &self.choose(distance))
    }

    fn whole(&self, placements: Vec<Placement>, level: u32) -> Plant {
        let chosen: Vec<Choice> = placements
            .iter()
            .map(|pl| {
                let chain = &self.cooked.chains[pl.proto as usize];
                let rep = (level as usize).min(chain.len().saturating_sub(1));
                Choice {
                    rep,
                    scale: 1.0,
                    widen: chain[rep].widen,
                    across: false,
                }
            })
            .collect();
        apply(
            &Plant {
                placements,
                ..Plant::default()
            },
            &self.cooked,
            &chosen,
        )
    }

    /// One mesh at `level`; `None` when it has no such level.
    pub fn piece(&self, mesh: u32, level: u32) -> Option<Plant> {
        (self.levels(mesh as usize).len() > level as usize).then(|| {
            self.whole(
                vec![Placement {
                    proto: mesh,
                    m: Placement::IDENTITY,
                }],
                level,
            )
        })
    }

    /// A prototype's levels as the renderer has them, merged ones included: a copy's triangles, and the error it is
    /// drawn at. `None` without the composed file.
    pub fn merged_levels(&self, prototype: u32) -> Option<Vec<(u64, f32)>> {
        self.composed.as_ref().map(|c| c.levels(prototype))
    }

    /// How many levels a prototype's pieces have at most.
    pub fn block_levels(&self, prototype: u32) -> usize {
        self.prototypes.get(prototype as usize).map_or(0, |p| {
            p.iter()
                .map(|pl| self.levels(pl.proto as usize).len())
                .max()
                .unwrap_or(0)
        })
    }

    /// One prototype at `level` of its levels; `None` when it has no such level.
    pub fn block(&self, prototype: u32, level: u32) -> Option<Plant> {
        if let Some(c) = &self.composed {
            return c.block(prototype, level);
        }
        (self.block_levels(prototype) > level as usize)
            .then(|| self.whole(self.prototypes[prototype as usize].clone(), level))
    }

    /// The size of a picture of the whole plant whose longer side is `pixels`, and the view into it from `side`: the
    /// same scale and place from every side and at every distance.
    pub fn frame(&self, side: u32, pixels: u32) -> (View, u32, u32) {
        let up = self.half_height * PLANT_PITCH.cos() + self.reach * PLANT_PITCH.sin();
        let (across, up) = (self.reach.max(1e-6), up.max(1e-6));
        // No thinner than 1 to 2, so a pole still has a picture.
        let (across, up) = (across.max(0.5 * up), up.max(0.5 * across));
        let px = |units: f32| ((pixels as f32 * units / across.max(up)).round() as u32).max(1);
        let view = View {
            yaw: side_yaw(side),
            pitch: PLANT_PITCH,
            centre: self.centre,
            scale: 0.94 * pixels as f32 / (2.0 * across.max(up)),
        };
        (view, px(across), px(up))
    }
}

/// A still of a part, square, `pixels` a side.
pub fn part_still(part: &Plant, materials: &[&Material], pixels: u32) -> Option<Still> {
    let view = raster::fit(part, PART_VIEW.0, PART_VIEW.1, pixels, pixels, 0.9)?;
    Some(raster::draw(
        part,
        materials,
        &view,
        pixels,
        pixels,
        if pixels <= 192 { 3 } else { 2 },
        &Look::default(),
    ))
}

/// The area a part covers from where parts are seen, square metres.
pub fn covered_area(part: &Plant, materials: &[&Material]) -> Option<f32> {
    const PIXELS: u32 = 512;
    let view = raster::fit(part, PART_VIEW.0, PART_VIEW.1, PIXELS, PIXELS, 0.9)?;
    Some(
        raster::draw(part, materials, &view, PIXELS, PIXELS, 2, &Look::default()).covered()
            / (view.scale * view.scale),
    )
}

/// Colours of the difference picture (sRGB): covered by both, by the original alone, by the plant alone.
pub const SAME: [u8; 3] = [112, 112, 112];
pub const MISSING: [u8; 3] = [239, 68, 68];
pub const ADDED: [u8; 3] = [59, 130, 246];

/// `plant` over `original` (one view, one size), as [`crate::model::Picture::Difference`] describes.
pub fn difference(plant: &Still, original: &Still) -> Still {
    let mut rgba = Vec::with_capacity(plant.rgba.len());
    for (a, b) in plant
        .rgba
        .chunks_exact(4)
        .zip(original.rgba.chunks_exact(4))
    {
        let (a, b) = (u32::from(a[3]), u32::from(b[3]));
        let (same, missing, added, either) =
            (a.min(b), b.saturating_sub(a), a.saturating_sub(b), a.max(b));
        for k in 0..3 {
            let sum = same * u32::from(SAME[k])
                + missing * u32::from(MISSING[k])
                + added * u32::from(ADDED[k]);
            rgba.push(sum.checked_div(either).unwrap_or(0) as u8);
        }
        rgba.push(either as u8);
    }
    Still {
        width: plant.width,
        height: plant.height,
        rgba,
    }
}

/// The largest side an albedo is kept at: a leaf is a few hundred pixels in the largest still.
const TEXTURE_PX: u32 = 512;

/// Where a material's colour comes from.
pub enum Albedo {
    File(PathBuf),
    /// Held by the source model itself.
    Held(Vec<u8>),
}

/// Per material of the plant, its colour texture: the file the plant names, else (it names none, or one that is not
/// there) the one its source model gives the same material.
pub fn albedos(doc: &Document) -> Vec<Option<Albedo>> {
    let folder = doc.path.parent().map(Path::to_path_buf).unwrap_or_default();
    let named = |m: &SourceMaterial| {
        (!m.albedo.is_empty())
            .then(|| folder.join(&m.albedo))
            .filter(|p| engine_fs::virtual_fs::exists(p).unwrap_or(false))
    };
    let model = if doc.materials().iter().all(|m| named(m).is_some()) {
        None
    } else {
        original::document(doc)
    };
    let names: Vec<&str> = doc.materials().iter().map(|m| m.name.as_str()).collect();
    let same = model
        .as_ref()
        .map(|model| original::same_materials(&names, &model.material_names()))
        .unwrap_or_default();
    let of_model = |i: usize| {
        let model = model.as_ref()?;
        let image = model.base_color_image((*same.get(i)?)?)?;
        model.image_file(image).map(Albedo::File).or_else(|| {
            model
                .image_bytes(image)
                .map(|(bytes, _)| Albedo::Held(bytes))
        })
    };
    doc.materials()
        .iter()
        .enumerate()
        .map(|(i, m)| named(m).map(Albedo::File).or_else(|| of_model(i)))
        .collect()
}

/// The plant's materials with their textures, for stills. A texture that does not read leaves the plain colour.
pub fn materials(doc: &Document) -> Vec<Material> {
    use rayon::prelude::*;
    let albedos = albedos(doc);
    let textures: Vec<Option<Texture>> = albedos
        .par_iter()
        .map(|a| a.as_ref().and_then(texture))
        .collect();
    doc.materials()
        .iter()
        .zip(textures)
        .map(|(m, albedo)| Material {
            albedo,
            tint: m.base_color,
            alpha_cutoff: m.alpha_cutoff,
            hashed_alpha: false,
        })
        .collect()
}

fn texture(albedo: &Albedo) -> Option<Texture> {
    let read;
    let bytes = match albedo {
        Albedo::File(path) => {
            read = engine_fs::virtual_fs::read_file(path)
                .map_err(|error| tracing::warn!("{}: {error}", path.display()))
                .ok()?;
            &read
        }
        Albedo::Held(bytes) => bytes,
    };
    let image = image::load_from_memory(bytes)
        .map_err(|error| tracing::warn!("a plant's texture: {error}"))
        .ok()?;
    let image = if image.width().max(image.height()) > TEXTURE_PX {
        image.thumbnail(TEXTURE_PX, TEXTURE_PX)
    } else {
        image
    }
    .into_rgba8();
    let linear: Vec<f32> = (0..256).map(|v| srgb_to_linear(v as f32 / 255.0)).collect();
    let texels = image
        .pixels()
        .map(|p| {
            [
                linear[p[0] as usize],
                linear[p[1] as usize],
                linear[p[2] as usize],
                f32::from(p[3]) / 255.0,
            ]
        })
        .collect();
    Some(Texture {
        w: image.width(),
        h: image.height(),
        texels,
    })
}

/// The distance a picture or a row names.
pub fn distance(index: u32) -> Option<f32> {
    DISTANCES.get(index as usize).copied()
}
