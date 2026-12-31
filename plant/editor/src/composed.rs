//! What the renderer draws of a plant from a distance, on the CPU: the composed file's clusters, cut by the
//! renderer's own twins (`helio_pass_vg_cull::reference` picks the clusters, `helio_vg_format::composed` thins and
//! enlarges their parts). Past the pieces' own levels a branch draws as one merged mesh, and past those the plant as
//! one: neither is in the cooked file's pieces, so counting those alone says a far plant costs more than it does.

use helio_clade_build::cook::largest_scale;
use helio_clade_build::fidelity::{Camera, Placement, Plant, Proto, V3, Vertex};
use helio_clade_format::thinning::Tuning;
use helio_pass_vg_cull::reference::{RefInstance, RefView, cut_draws};
use helio_vg_build::{ParseError, VgeoReader};
use helio_vg_format::composed::{self, Columns, ComposedHeader, ComposedPart};
use helio_vg_format::{ATTR_STRIDE, GpuCluster, GpuVgInstance, VertexAttr, cell_cover, cell_leaf};
use meshes_component::clade_vg::{ComposedPlacement, ComposedPlant};
use rayon::prelude::*;

/// `MP_KIND_FOLIAGE` of a part row.
const FOLIAGE: u32 = 4;
/// Each level of a block has at most this share of the one before it.
const LEVEL_STEP: f32 = 0.5;

struct Cluster {
    row: GpuCluster,
    verts: Vec<Vertex>,
    tris: Vec<[u32; 3]>,
    /// Per vertex: its part, from the cluster's first part row.
    parts: Vec<u8>,
}

/// One asset: every cluster of every level.
struct Asset {
    clusters: Vec<Cluster>,
    parts: Vec<ComposedPart>,
    /// The errors its levels are cut at, finest first.
    levels: Vec<f32>,
}

/// What one copy of a block draws.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Copy {
    pub prototype: u32,
    pub triangles: u64,
    /// Leaves drawn as themselves. A merged branch's are part of its one mesh.
    pub leaves: u64,
    /// Whether most of it is the merged branch.
    pub merged: bool,
}

/// What the plant draws from somewhere.
pub enum Cut {
    /// Its placements.
    Copies(Vec<Copy>),
    /// The whole plant as one mesh, of so many triangles.
    Whole(u64),
}

pub struct Composed {
    prototypes: Vec<Asset>,
    placements: Vec<ComposedPlacement>,
    whole: Option<Whole>,
    /// The plant's bounding sphere.
    sphere: (V3, f32),
}

/// The whole plant as one mesh, and when it is used (`clade_draws_proxy`).
struct Whole {
    asset: Asset,
    error: f32,
    pixels: f32,
}

/// Where the plant is seen from.
struct Eye {
    view: RefView,
    vp: Columns,
    header: ComposedHeader,
    height: f32,
}

impl Eye {
    fn new(eye: V3, fov_y: f32, height: u32) -> Self {
        const NEAR: f32 = 0.05;
        let height = height as f32;
        let view = RefView::looking_down_neg_z(eye, fov_y, NEAR, height);
        let f = view.proj_y;
        let vp = [
            [f, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, 0.0, -1.0],
            [-f * eye[0], -f * eye[1], NEAR, eye[2]],
        ];
        Self {
            view,
            vp,
            header: ComposedHeader {
                tuning: Tuning::DEFAULT.to_gpu(),
                ..Default::default()
            },
            height,
        }
    }

    /// Pixels a metre covers `away` metres from it.
    fn pixels(&self, away: f32) -> f32 {
        self.view.proj_y * self.height * 0.5 / away.max(self.view.near)
    }
}

impl Composed {
    pub fn read(plant: &ComposedPlant, sphere: (V3, f32)) -> Result<Self, ParseError> {
        let prototypes = plant
            .prototypes
            .par_iter()
            .map(|p| Asset::read(&p.vgeo, p.parts.clone()))
            .collect::<Result<_, _>>()?;
        let whole = plant
            .proxy
            .as_ref()
            .map(|p| {
                Asset::read(&p.vgeo, Vec::new()).map(|asset| Whole {
                    asset,
                    error: p.error,
                    pixels: p.pixels,
                })
            })
            .transpose()?;
        Ok(Self {
            prototypes,
            placements: plant.placements.clone(),
            whole,
            sphere,
        })
    }

    /// The block's levels: a copy's triangles, and the error it is drawn at.
    pub fn levels(&self, prototype: u32) -> Vec<(u64, f32)> {
        let Some(asset) = self.prototypes.get(prototype as usize) else {
            return Vec::new();
        };
        asset
            .levels
            .iter()
            .map(|&error| {
                (
                    asset.at_error(error).map(|c| c.tris.len() as u64).sum(),
                    error,
                )
            })
            .collect()
    }

    /// One copy of the block at one of [`Self::levels`], nothing thinned.
    pub fn block(&self, prototype: u32, level: u32) -> Option<Plant> {
        let asset = self.prototypes.get(prototype as usize)?;
        let mut proto = Proto::default();
        for c in asset.at_error(*asset.levels.get(level as usize)?) {
            c.append(&mut proto, |_| Some(Placement::IDENTITY));
        }
        Some(Plant {
            protos: vec![proto],
            placements: vec![Placement {
                proto: 0,
                m: Placement::IDENTITY,
            }],
            materials: Vec::new(),
        })
    }

    /// Whether the plant draws as one mesh from there.
    fn whole_from(&self, eye: &Eye) -> Option<&Whole> {
        let whole = self
            .whole
            .as_ref()
            .filter(|w| w.pixels > 0.0 && w.error > 0.0)?;
        let ((centre, radius), from) = (self.sphere, eye.view.eye());
        let away = (0..3)
            .map(|k| (centre[k] - from[k]).powi(2))
            .sum::<f32>()
            .sqrt();
        let narrow = 2.0 * radius * eye.pixels(away) < whole.pixels;
        (narrow && whole.error * eye.pixels(away - radius) < Tuning::DEFAULT.pixel_error)
            .then_some(whole)
    }

    pub fn count(&self, camera: &Camera, height: u32) -> Cut {
        let eye = Eye::new(camera.eye, camera.fov_y, height);
        if let Some(whole) = self.whole_from(&eye) {
            return Cut::Whole(
                whole
                    .asset
                    .seen(&eye, &matrix(&Placement::IDENTITY))
                    .map(|c| c.tris.len() as u64)
                    .sum(),
            );
        }
        let copy = |pl: &ComposedPlacement| {
            let (asset, m) = (
                &self.prototypes[pl.prototype as usize],
                matrix(&pl.transform),
            );
            let (mut own, mut merged, mut leaves) = (0, 0, std::collections::HashSet::new());
            for c in asset.seen(&eye, &m) {
                let rows = &asset.parts[c.row.part_index() as usize..];
                // A merged branch is a part by itself, with no row for its cluster.
                if !rows[0].is_cluster() {
                    merged += c.tris.len() as u64;
                    continue;
                }
                let kept = c.placed(rows, &eye, &m, pl.rank_base);
                own += c
                    .tris
                    .iter()
                    .filter(|t| kept[c.parts[t[0] as usize] as usize].is_some())
                    .count() as u64;
                leaves.extend(
                    rows.iter()
                        .zip(&kept)
                        .filter(|(row, kept)| {
                            kept.is_some() && !row.is_cluster() && row.kind & FOLIAGE != 0
                        })
                        .map(|(row, _)| row.piece),
                );
            }
            Copy {
                prototype: pl.prototype,
                triangles: own + merged,
                leaves: leaves.len() as u64,
                merged: merged > own,
            }
        };
        Cut::Copies(self.placements.par_iter().map(copy).collect())
    }

    /// The plant as drawn from there.
    pub fn plant(&self, camera: &Camera, height: u32) -> Plant {
        let eye = Eye::new(camera.eye, camera.fov_y, height);
        if let Some(whole) = self.whole_from(&eye) {
            let mut proto = Proto::default();
            for c in whole.asset.seen(&eye, &matrix(&Placement::IDENTITY)) {
                c.append(&mut proto, |_| Some(Placement::IDENTITY));
            }
            return Plant {
                protos: vec![proto],
                placements: vec![Placement {
                    proto: 0,
                    m: Placement::IDENTITY,
                }],
                materials: Vec::new(),
            };
        }
        let copy = |pl: &ComposedPlacement| {
            let (asset, m) = (
                &self.prototypes[pl.prototype as usize],
                matrix(&pl.transform),
            );
            let mut proto = Proto::default();
            for c in asset.seen(&eye, &m) {
                let kept = c.placed(
                    &asset.parts[c.row.part_index() as usize..],
                    &eye,
                    &m,
                    pl.rank_base,
                );
                c.append(&mut proto, |part| kept[part as usize]);
            }
            proto
        };
        let protos: Vec<Proto> = self.placements.par_iter().map(copy).collect();
        let placements = self
            .placements
            .iter()
            .enumerate()
            .map(|(i, pl)| Placement {
                proto: i as u32,
                m: pl.transform,
            })
            .collect();
        Plant {
            protos,
            placements,
            materials: Vec::new(),
        }
    }
}

impl Asset {
    fn read(vgeo: &[u8], parts: Vec<ComposedPart>) -> Result<Self, ParseError> {
        let reader = VgeoReader::parse(vgeo)?;
        let mut clusters = Vec::new();
        for page in 0..reader.page_dir.len() as u32 {
            let page = reader.page(page)?;
            for (i, row) in page.clusters()?.into_iter().enumerate() {
                let decoded = page.decode_cluster(i as u32)?;
                let records = decoded.attributes.chunks_exact(ATTR_STRIDE as usize);
                let points = decoded.positions.iter().zip(records);
                let (verts, tris) = if row.cell_size() > 0.0 {
                    leaves_of(&row, points)
                } else {
                    let verts = points
                        .map(|(&p, r)| {
                            VertexAttr::decode(r).map_or(
                                Vertex {
                                    p,
                                    ..Default::default()
                                },
                                |a| vertex(p, &a),
                            )
                        })
                        .collect();
                    (
                        verts,
                        decoded.tris.iter().map(|t| t.map(u32::from)).collect(),
                    )
                };
                let mut parts = page.vertex_parts(i as u32)?;
                // Cells are of a whole mesh, which has no parts.
                parts.resize(verts.len(), 0);
                clusters.push(Cluster {
                    row,
                    verts,
                    tris,
                    parts,
                });
            }
        }
        let mut asset = Self {
            clusters,
            parts,
            levels: Vec::new(),
        };
        asset.levels = asset.find_levels();
        Ok(asset)
    }

    /// The clusters that together are the asset with an error of at most `error`.
    fn at_error(&self, error: f32) -> impl Iterator<Item = &Cluster> {
        self.clusters
            .iter()
            .filter(move |c| c.row.self_error <= error && c.row.parent_error > error)
    }

    /// The least error at which there are half as many triangles, and half as many again, down to the coarsest.
    fn find_levels(&self) -> Vec<f32> {
        let count = |error: f32| self.at_error(error).map(|c| c.tris.len()).sum::<usize>();
        let mut errors: Vec<f32> = self.clusters.iter().map(|c| c.row.self_error).collect();
        errors.push(0.0);
        errors.sort_by(f32::total_cmp);
        errors.dedup();
        let (mut levels, mut last) = (vec![0.0], count(0.0));
        let coarsest = errors[errors.len() - 1];
        loop {
            // More error, fewer triangles.
            let next = errors.partition_point(|&e| count(e) as f32 > last as f32 * LEVEL_STEP);
            let error = errors.get(next).copied().unwrap_or(coarsest);
            let now = count(error);
            // A last level that is hardly simpler is not one.
            if now as f32 > last as f32 * 0.9 {
                return levels;
            }
            levels.push(error);
            last = now;
        }
    }

    /// The clusters the renderer draws of the asset placed by `m`.
    fn seen<'a>(&'a self, eye: &'a Eye, m: &'a Columns) -> impl Iterator<Item = &'a Cluster> {
        let instance = RefInstance {
            matrix: std::array::from_fn(|i| m[i / 4][i % 4]),
            inst: GpuVgInstance {
                lod_error_scale: 1.0,
                ..Default::default()
            },
        };
        self.clusters.iter().filter(move |c| {
            cut_draws(
                &eye.view,
                Tuning::DEFAULT.pixel_error,
                &instance,
                &c.row,
                true,
            )
        })
    }
}

impl Cluster {
    /// Per part of the cluster: how it is placed in the asset (`None`: thinned out).
    fn placed(
        &self,
        rows: &[ComposedPart],
        eye: &Eye,
        m: &Columns,
        offset: u32,
    ) -> Vec<Option<[[f32; 4]; 3]>> {
        let count = self.parts.iter().max().map_or(0, |&p| p as usize + 1);
        rows[..count]
            .iter()
            .map(|part| {
                (!part.is_cluster())
                    .then(|| {
                        composed::part_placed(&eye.header, offset, part, m, &eye.vp, eye.height)
                    })
                    .flatten()
            })
            .collect()
    }

    fn append(&self, out: &mut Proto, placed: impl Fn(u8) -> Option<[[f32; 4]; 3]>) {
        let base = out.verts.len() as u32;
        let mut gone = Vec::with_capacity(self.verts.len());
        for (v, &part) in self.verts.iter().zip(&self.parts) {
            let m = placed(part);
            gone.push(m.is_none());
            let m = m.unwrap_or(Placement::IDENTITY);
            out.verts.push(Vertex {
                p: std::array::from_fn(|r| {
                    m[r][0] * v.p[0] + m[r][1] * v.p[1] + m[r][2] * v.p[2] + m[r][3]
                }),
                ..*v
            });
        }
        for t in self.tris.iter().filter(|t| !gone[t[0] as usize]) {
            out.tris.push(t.map(|i| base + i));
            out.tri_material.push(self.row.material_slot());
        }
    }
}

fn vertex(p: V3, a: &VertexAttr) -> Vertex {
    Vertex {
        p,
        n: a.normal,
        uv: a.uv0,
    }
}

/// A cluster of volume cells as the leaves they stand for: this picture turns no squares to the view.
fn leaves_of<'a>(
    row: &GpuCluster,
    cells: impl Iterator<Item = (&'a V3, &'a [u8])>,
) -> (Vec<Vertex>, Vec<[u32; 3]>) {
    let verts: Vec<Vertex> = cells
        .filter_map(|(&at, record)| {
            let (attr, cover) = (VertexAttr::decode(record)?, cell_cover(record));
            Some(cell_leaf(
                at,
                &attr,
                cover,
                row.cell_size(),
                row.cell_uv_density(),
            ))
        })
        .flatten()
        .map(|(p, a)| vertex(p, &a))
        .collect();
    let tris = (0..verts.len() as u32 / 3)
        .map(|t| [3 * t, 3 * t + 1, 3 * t + 2])
        .collect();
    (verts, tris)
}

fn matrix(m: &[[f32; 4]; 3]) -> Columns {
    std::array::from_fn(|c| [m[0][c], m[1][c], m[2][c], if c == 3 { 1.0 } else { 0.0 }])
}

/// The distance from which an error of `error` metres in a block's space is under a pixel's share.
pub fn used_from(error: f32, placed_scale: f32, px_per_metre_at_one: f32) -> f32 {
    error * placed_scale * px_per_metre_at_one / Tuning::DEFAULT.pixel_error
}

/// Whether the composed file is of the same plant as these placements.
pub fn fits(plant: &ComposedPlant, placements: &[(u32, [[f32; 4]; 3])]) -> bool {
    plant.placements.len() == placements.len()
        && plant.placements.iter().zip(placements).all(|(a, b)| {
            a.prototype == b.0 && (largest_scale(&a.transform) - largest_scale(&b.1)).abs() < 1e-3
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cell has no triangle of its own (its three corners are one point), so a far plant drawn as stored
    /// would be nothing: it shows a leaf as large as its cover, where it is.
    #[test]
    fn a_cluster_of_cells_shows_a_leaf_a_cell() {
        let (size, cover) = (0.5, 0.5);
        let row = GpuCluster {
            flags: GpuCluster::cell_flags(size, 1.0),
            ..Default::default()
        };
        let attr = VertexAttr {
            normal: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0],
            bitangent_sign: 1.0,
            uv0: [0.25, 0.75],
            uv1: [0.0; 2],
            color: helio_vg_format::VertexAttr::WHITE,
            facet: 0,
        };
        let record = helio_vg_format::cell_record(&attr, cover);
        let cells = [[0.0, 0.0, 0.0], [4.0, 2.0, 1.0]];
        let (verts, tris) = leaves_of(&row, cells.iter().map(|c| (c, &record[..])));
        assert_eq!(tris, [[0, 1, 2], [3, 4, 5]]);
        for (cell, t) in cells.iter().zip(&tris) {
            let p = t.map(|v| verts[v as usize].p);
            let edge = |a: V3, b: V3| [b[0] - a[0], b[2] - a[2]];
            let (e, f) = (edge(p[0], p[1]), edge(p[0], p[2]));
            // Flat across the normal, and seen from all around half its area is the cell's cover.
            assert!(p.iter().all(|p| (p[1] - cell[1]).abs() < 0.01), "{p:?}");
            let area = 0.5 * (e[0] * f[1] - e[1] * f[0]).abs();
            let expected = 2.0 * cover * size * size;
            assert!(
                (area - expected).abs() < 0.02 * expected,
                "{area} for {expected}"
            );
        }
    }
}
