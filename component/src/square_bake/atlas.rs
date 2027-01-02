//! The charts of the atlas: which parts of which material's UV space are
//! needed, at what size, and where they are put.

use std::collections::{BTreeMap, HashMap};

use glam::Vec3;

use super::islands::islands;
use super::pack::{pack, place};
use super::sample::{Texel, Textures, texel};
use super::sources::Kept;
use super::{Atlas, BakeError, BakeSettings, Surface};
use crate::mesh_cache::{ImportedSurfaceMaterial, MeshSection};

/// Texels kept round each chart, so that filtering reads no neighbour.
pub(super) const GUTTER: u32 = 2;
/// How much smaller every chart gets when they do not fit.
const SHRINK: f32 = 0.75;

/// Where a triangle's corners go in the atlas.
#[derive(Clone, Copy, Debug)]
pub(super) struct Place {
    pub low: [f32; 2],
    pub size: [f32; 2],
    /// The chart's corner and size in the atlas, in 0..1.
    pub at: [f32; 2],
    pub span: [f32; 2],
}

impl Place {
    pub fn atlas_uv(&self, uv: [f32; 2]) -> [f32; 2] {
        std::array::from_fn(|a| {
            let part = if self.size[a] > 0.0 {
                (uv[a] - self.low[a]) / self.size[a]
            } else {
                0.5
            };
            self.at[a] + part * self.span[a]
        })
    }
}

/// The atlas, and where each look's triangles are in it.
#[derive(Default)]
pub(super) struct Charts {
    pub textures: Option<Atlas>,
    /// For each look, the place of each triangle of each section.
    pub places: HashMap<u128, Vec<Vec<Place>>>,
    /// Along the longer side.
    pub side: u32,
}

/// A rectangle of a surface's UV space, to be baked.
pub(super) struct Want<'a> {
    surface: &'a Surface,
    pub low: [f32; 2],
    pub size: [f32; 2],
    /// Texels along each side for the metres it covers.
    texels: [f32; 2],
}

pub(super) fn sections_of(mesh: &crate::mesh_cache::MeshAssetUpload) -> Vec<MeshSection> {
    if mesh.sections.is_empty() {
        vec![MeshSection {
            first_index: 0,
            index_count: mesh.geometry.indices.len() as u32,
            material_slot: 0,
        }]
    } else {
        mesh.sections.clone()
    }
}

/// The atlas of `kept`, and the constants its material is drawn with.
pub(super) fn build(
    kept: &[Kept],
    settings: &BakeSettings,
) -> Result<(Charts, ImportedSurfaceMaterial), BakeError> {
    let surface = merged_surface(kept);
    if kept.is_empty() {
        return Ok((Charts::default(), surface));
    }
    let (wants, uses) = wants(kept, settings);
    let glow = surface.emissive_intensity;
    let mut textures = Textures::default();
    let mut shrink = 1.0;
    let largest = settings.max_atlas.saturating_sub(2 * GUTTER).max(1);
    let held = u64::from(settings.max_atlas).pow(2);
    loop {
        // Too much to fit is not baked at all.
        let dims = |want: &Want| chart_size(want, shrink, largest);
        let area = wants.iter().map(|want| {
            let [w, h] = dims(want);
            u64::from(w + 2 * GUTTER) * u64::from(h + 2 * GUTTER)
        });
        let textured = wants.iter().filter(|want| dims(want) != [1; 2]);
        // Equal charts share their place, so only far too much is sure.
        if textured.count() > 0 && area.sum::<u64>() > held.saturating_mul(4) {
            shrink *= SHRINK;
            continue;
        }
        let (images, of_want, smallest) = bake_charts(&wants, &mut textures, glow, shrink, largest);
        let sizes: Vec<[u32; 2]> = images.iter().map(|it| [it.width, it.height]).collect();
        if let Some(packed) = pack(&sizes, settings.max_atlas) {
            let normal = kept
                .iter()
                .any(|it| it.surfaces.iter().any(|s| s.normal.is_some()));
            let charts = place(
                &wants,
                &uses,
                &images,
                &of_want,
                &packed,
                normal,
                glow > 0.0,
            );
            return Ok((charts, surface));
        }
        if smallest {
            return Err(BakeError::AtlasTooSmall(settings.max_atlas));
        }
        shrink *= SHRINK;
    }
}

/// White and fully rough and metal, as the atlas holds the values themselves.
/// It glows with the strongest source's strength.
fn merged_surface(kept: &[Kept]) -> ImportedSurfaceMaterial {
    let surfaces = || {
        kept.iter()
            .flat_map(|it| it.surfaces.iter().map(|s| &s.values))
    };
    let glow = surfaces()
        .flat_map(|v| v.emissive.map(|c| c * v.emissive_intensity))
        .fold(0.0, f32::max);
    let lights = surfaces().any(|v| v.glows() && v.emissive_lights_scene);
    ImportedSurfaceMaterial {
        base_color: [1.0; 4],
        roughness: 1.0,
        metallic: 1.0,
        emissive: [1.0; 3],
        emissive_intensity: glow,
        alpha: 1.0,
        double_sided: surfaces().any(|v| v.double_sided),
        alpha_cutoff: None,
        emissive_lights_scene: glow == 0.0 || lights,
        // The baked mesh carries no vertex colours, so none tint it.
        vertex_colors: false,
    }
}

/// The rectangles to bake, and for each look the one of each triangle.
pub(super) type Uses = BTreeMap<u128, Vec<Vec<usize>>>;

fn wants<'a>(kept: &[Kept<'a>], settings: &BakeSettings) -> (Vec<Want<'a>>, Uses) {
    let mut scales: BTreeMap<u128, (&Kept<'a>, f64)> = BTreeMap::new();
    for it in kept {
        let entry = scales.entry(it.look).or_insert((it, 0.0));
        entry.1 = entry.1.max(it.scale());
    }
    let mut wants = Vec::new();
    let mut uses = Uses::new();
    for (look, (it, scale)) in scales {
        let sections = sections_of(it.mesh)
            .iter()
            .map(|section| {
                let surface = it.surfaces[section.material_slot as usize];
                let metres = scale as f32 / settings.metres_per_texel;
                section_wants(it, section, surface, metres, &mut wants)
            })
            .collect();
        uses.insert(look, sections);
    }
    (wants, uses)
}

fn textured(surface: &Surface) -> impl Iterator<Item = &super::Layer> {
    [
        &surface.base_color,
        &surface.normal,
        &surface.roughness_metallic,
        &surface.occlusion,
        &surface.emissive,
    ]
    .into_iter()
    .flatten()
}

/// The chart of each triangle of `section`, adding the charts to `wants`.
/// `texels` turns a length of the mesh into texels.
fn section_wants<'a>(
    kept: &Kept,
    section: &MeshSection,
    surface: &'a Surface,
    texels: f32,
    wants: &mut Vec<Want<'a>>,
) -> Vec<usize> {
    let geometry = &kept.mesh.geometry;
    let first = section.first_index as usize;
    let indices = &geometry.indices[first..first + section.index_count as usize];
    let corners: Vec<_> = indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| t.map(|v| &geometry.vertices[v as usize]))
        .collect();
    // A surface without textures is one colour wherever it is read.
    if textured(surface).next().is_none() {
        wants.push(Want {
            surface,
            low: [0.0; 2],
            size: [0.0; 2],
            texels: [1.0; 2],
        });
        return vec![wants.len() - 1; corners.len()];
    }
    let boxes: Vec<[f32; 4]> = corners
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|v| v.tex_coords0);
            let low = |i: usize| a[i].min(b[i]).min(c[i]);
            let high = |i: usize| a[i].max(b[i]).max(c[i]);
            [low(0), low(1), high(0), high(1)]
        })
        .collect();
    let (islands, of_triangle) = islands(&boxes);
    let mut lengths = vec![[0.0f64; 3]; islands.len()];
    for (triangle, &island) in corners.iter().zip(&of_triangle) {
        let [du, dv, area] = per_uv(triangle);
        let sum = &mut lengths[island];
        sum[0] += f64::from(du * area);
        sum[1] += f64::from(dv * area);
        sum[2] += f64::from(area);
    }
    let start = wants.len();
    for (island, [du, dv, area]) in islands.iter().zip(lengths) {
        let size = [island[2] - island[0], island[3] - island[1]];
        let metres = [du, dv].map(|d| (d / area.max(f64::MIN_POSITIVE)) as f32);
        let texels = std::array::from_fn(|a| {
            // No more than the textures themselves hold.
            let held = textured(surface)
                .map(|layer| {
                    let image = [layer.image.width, layer.image.height][a];
                    size[a] * image as f32 * layer.transform.scale[a].abs()
                })
                .fold(0.0, f32::max);
            (size[a] * metres[a] * texels).min(held).max(1.0)
        });
        wants.push(Want {
            surface,
            low: [island[0], island[1]],
            size,
            texels,
        });
    }
    of_triangle.into_iter().map(|i| start + i).collect()
}

/// The metres one unit of u and of v covers on a triangle, and its area.
fn per_uv(t: &[&helio_mesh_api::PackedVertex; 3]) -> [f32; 3] {
    let at = |i: usize| Vec3::from(t[i].position);
    let uv = |i: usize| glam::Vec2::from(t[i].tex_coords0);
    let (e1, e2) = (at(1) - at(0), at(2) - at(0));
    let (d1, d2) = (uv(1) - uv(0), uv(2) - uv(0));
    let area = e1.cross(e2).length();
    let determinant = d1.perp_dot(d2);
    if determinant.abs() < 1e-12 {
        return [0.0, 0.0, area];
    }
    let du = (e1 * d2.y - e2 * d1.y) / determinant;
    let dv = (e2 * d1.x - e1 * d2.x) / determinant;
    [du.length(), dv.length(), area]
}

/// A baked chart with its gutter.
pub(super) struct Chart {
    pub width: u32,
    pub height: u32,
    /// Base colour, normal, ORM, emissive of each texel, rows from the top.
    pub texels: Vec<[[u8; 4]; 4]>,
}

/// Every want baked at `shrink` of its size, equal ones once, and whether
/// none could be smaller.
fn bake_charts(
    wants: &[Want],
    textures: &mut Textures,
    glow: f32,
    shrink: f32,
    largest: u32,
) -> (Vec<Chart>, Vec<usize>, bool) {
    let mut charts: Vec<Chart> = Vec::new();
    let mut known: HashMap<(u32, u32, u128), usize> = HashMap::new();
    let mut smallest = true;
    let of_want = wants
        .iter()
        .map(|want| {
            let chart = bake_chart(want, textures, glow, chart_size(want, shrink, largest));
            smallest &= chart.width == 1 + 2 * GUTTER && chart.height == 1 + 2 * GUTTER;
            let hash = twox_hash::XxHash3_128::oneshot(chart.texels.as_flattened().as_flattened());
            *known
                .entry((chart.width, chart.height, hash))
                .or_insert_with(|| {
                    charts.push(chart);
                    charts.len() - 1
                })
        })
        .collect();
    (charts, of_want, smallest)
}

/// The texels of a chart without its gutter; `largest` is what an atlas holds.
fn chart_size(want: &Want, shrink: f32, largest: u32) -> [u32; 2] {
    want.texels
        .map(|t| ((t * shrink).ceil() as u32).clamp(1, largest))
}

fn bake_chart(want: &Want, textures: &mut Textures, glow: f32, [w, h]: [u32; 2]) -> Chart {
    let span = |i: u32, count: u32, axis: usize| {
        let step = want.size[axis] / count as f32;
        let from = want.low[axis] + (i as f32 - GUTTER as f32) * step;
        [from, from + step]
    };
    let mut pack = |x: u32, y: u32| {
        let Texel {
            base_color,
            normal,
            orm,
            emissive,
        } = texel(
            textures,
            want.surface,
            glow,
            [x, y],
            span(x, w, 0),
            span(y, h, 1),
        );
        [base_color, normal, orm, emissive]
    };
    let (width, height) = (w + 2 * GUTTER, h + 2 * GUTTER);
    let texels = if want.size == [0.0; 2] {
        vec![pack(GUTTER, GUTTER); (width * height) as usize]
    } else {
        (0..height)
            .flat_map(|y| (0..width).map(move |x| (x, y)))
            .map(|(x, y)| pack(x, y))
            .collect()
    };
    Chart {
        width,
        height,
        texels,
    }
}
