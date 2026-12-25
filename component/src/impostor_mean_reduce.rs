//! The mean look of an atlas (`helio_mesh_api::ImpostorMeanRow`) and its publication as `impostor_mean`.
//!
//! [`reduce_mean`] reads only the coarsest stored level of the colour, depth (coverage), normal and surface
//! maps (a few thousand texels: decoded from blocks when the atlas is stored BC), and averages the covered
//! texels over every view and per view, and boxes each view's frame down to its thumb (`IMPOSTOR_THUMBS`).
//! [`ImpostorMeans`] holds them by content key, [`ImpostorMeanPublisher`] joins them with the runtime's slots into
//! the buffers a far point reads.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use glam::{DVec3, Vec2};
use helio_core::{SceneDerivation, SceneDerivationContext, SceneDerivationOutput};
use helio_impostor_format::{
    MAP_COLOUR, MAP_DEPTH, MAP_NORMAL, MAP_SURFACE, ViewMapping, oct_decode, oct_encode,
};
use helio_mesh_api::{
    IMPOSTOR_MAX_SLOTS, IMPOSTOR_MEAN, IMPOSTOR_MEAN_ROW_BYTES, IMPOSTOR_THUMB_TEXEL_BYTES,
    IMPOSTOR_THUMB_TEXELS, IMPOSTOR_THUMBS, ImpostorMeanRow, ImpostorThumbTexel,
};
use helio_pass_impostor::{AtlasMap, AtlasTexels, ImpostorRuntime, TexelFormat};

use crate::virtual_geometry_instances::Output;

/// A map's coarsest stored level as RGBA8 texels (a BC5 map has red and green; the rest are zero), or `None`
/// when its bytes do not match `width` x `height` x `layers`. The first layer
/// only: the mean look has no emission.
fn coarsest(map: &AtlasMap, width: u32, height: u32, layers: u32) -> Option<Vec<[u8; 4]>> {
    let bytes = map.levels.last()?;
    let layers = layers as usize;
    let (w, h) = (width as usize, height as usize);
    match map.format {
        TexelFormat::Rgba8 => {
            if bytes.len() != w * h * 4 * layers {
                return None;
            }
            Some(
                bytes
                    .chunks_exact(4)
                    .take(w * h)
                    .map(|t| [t[0], t[1], t[2], t[3]])
                    .collect(),
            )
        }
        TexelFormat::Bc7 | TexelFormat::Bc5 => {
            let (bw, bh) = (w.div_ceil(4), h.div_ceil(4));
            if bytes.len() != bw * bh * 16 * layers {
                return None;
            }
            let mut out = vec![[0u8; 4]; w * h];
            for by in 0..bh {
                for bx in 0..bw {
                    let block = &bytes[(by * bw + bx) * 16..][..16];
                    let mut texels = [0u8; 64];
                    let two = map.format == TexelFormat::Bc5;
                    if two {
                        let mut rg = [0u8; 32];
                        bcdec_rs::bc5(block, &mut rg, 8, false);
                        for i in 0..16 {
                            texels[i * 4] = rg[i * 2];
                            texels[i * 4 + 1] = rg[i * 2 + 1];
                        }
                    } else {
                        bcdec_rs::bc7(block, &mut texels, 16);
                    }
                    for i in 0..16 {
                        let (x, y) = (bx * 4 + i % 4, by * 4 + i / 4);
                        if x < w && y < h {
                            out[y * w + x] = [
                                texels[i * 4],
                                texels[i * 4 + 1],
                                texels[i * 4 + 2],
                                texels[i * 4 + 3],
                            ];
                        }
                    }
                }
            }
            Some(out)
        }
    }
}

/// The mean look of an atlas: over every view, and per view of its grid (row-major by the view's cell).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AtlasMean {
    /// The atlas-wide mean; its `views` holds the grid, the mapping, the radius and the frame's half extent (the
    /// first row is the publisher's).
    pub whole: ImpostorMeanRow,
    /// `grid * grid` rows, or none when the atlas has nothing to read.
    pub views: Vec<ImpostorMeanRow>,
    /// Each view's thumb, one after the other in the order of `views`.
    pub thumbs: Vec<ImpostorThumbTexel>,
}

/// Texels a side of a thumb, and in one.
const SIDE: usize = IMPOSTOR_THUMB_TEXELS as usize;
const THUMB: usize = SIDE * SIDE;

/// `v` (not negative) as the bits of a half float, for WGSL's `unpack2x16float`: 0 under the least normal half,
/// the largest finite one past the range.
fn half_bits(v: f32) -> u32 {
    if v.is_nan() || v < 6.103_515_6e-5 {
        return 0;
    }
    // Rounded to ten bits of fraction, the exponent's bias moved from 127 to 15.
    ((v.min(65504.0).to_bits() + 0x1000) >> 13) - (112 << 10)
}

/// Sums of covered texels, weighted by coverage.
#[derive(Clone, Copy, Default)]
struct MeanSum {
    weight: f64,
    texels: u64,
    albedo: [f64; 3],
    normal: [f64; 3],
    occlusion: f64,
    surface: [f64; 4],
}

impl MeanSum {
    fn row(&self) -> ImpostorMeanRow {
        if self.weight <= 0.0 || self.texels == 0 {
            return ImpostorMeanRow::default();
        }
        let inv = 1.0 / self.weight;
        let f = |v: f64| (v * inv) as f32;
        ImpostorMeanRow {
            albedo: [
                f(self.albedo[0]),
                f(self.albedo[1]),
                f(self.albedo[2]),
                (self.weight / self.texels as f64) as f32,
            ],
            normal: [
                f(self.normal[0]),
                f(self.normal[1]),
                f(self.normal[2]),
                f(self.occlusion),
            ],
            // The surface map's transmission is stored over its scale.
            surface: [
                f(self.surface[0]),
                f(self.surface[1]),
                f(self.surface[2]),
                f(self.surface[3]) * helio_impostor_format::TRANSMISSION_SCALE,
            ],
            views: [0; 4],
        }
    }
}

/// What lies under a thumb's texel: sums over the frame's texels by how much of each is under it.
#[derive(Clone, Copy, Default)]
struct ThumbSum {
    area: f64,
    weight: f64,
    albedo: DVec3,
    normal: DVec3,
    occlusion: f64,
    depth: f64,
}

impl ThumbSum {
    fn texel(&self) -> ImpostorThumbTexel {
        if self.weight <= 0.0 {
            return ImpostorThumbTexel::default();
        }
        let byte = |v: f64| (v * 255.0).round().clamp(0.0, 255.0) as u8;
        let albedo = self.albedo / self.weight;
        // Normals that cancel out leave no direction: up, as good as any.
        let normal = oct_encode(
            ViewMapping::Sphere,
            self.normal.try_normalize().unwrap_or(DVec3::Y).as_vec3(),
        );
        ImpostorThumbTexel {
            look: [
                byte(albedo.x.sqrt()),
                byte(albedo.y.sqrt()),
                byte(albedo.z.sqrt()),
                byte(self.weight / self.area),
            ],
            shape: [
                byte(f64::from(normal.x)),
                byte(f64::from(normal.y)),
                byte(self.occlusion / self.weight),
                byte(self.depth / self.weight),
            ],
        }
    }
}

/// The thumb texels the texel `at` of a frame `frame` texels along one side lies under, each with the length of it that
/// does (in frame texels).
fn thumb_spans(at: u32, frame: u32) -> impl Iterator<Item = (usize, f64)> {
    let scale = f64::from(IMPOSTOR_THUMB_TEXELS) / f64::from(frame);
    let (from, to) = (f64::from(at) * scale, f64::from(at + 1) * scale);
    (from as usize..SIDE).map_while(move |t| {
        let length = to.min(t as f64 + 1.0) - from.max(t as f64);
        (length > 1e-9).then_some((t, length / scale))
    })
}

/// The mean look of `texels`, whole and per view: albedo (linear, the colour map stores its square root), the
/// normal (unnormalised), the baked occlusion and the surface map averaged over the covered texels (coverage is
/// the depth map's green, and weights each texel), and the share of texels that are covered; and each view's frame
/// boxed down to its thumb. Empty (all zero) when the atlas has nothing to read.
pub fn reduce_mean(texels: &AtlasTexels) -> AtlasMean {
    let none = AtlasMean::default();
    let level = |map: usize| {
        let m = &texels.maps[map];
        (m.first_level + m.levels.len().saturating_sub(1) as u32, m)
    };
    let (lc, colour_map) = level(MAP_COLOUR);
    if colour_map.levels.is_empty() {
        return none;
    }
    let [w, h] = texels.desc.level_size(lc);
    let grid = texels.desc.grid.max(1);
    if (MAP_DEPTH..=MAP_SURFACE).any(|m| level(m).0 != lc) || w < grid || h < grid {
        return none;
    }
    let (Some(colour), Some(depth), Some(normal), Some(surface)) = (
        coarsest(colour_map, w, h, texels.desc.map_layers(MAP_COLOUR)),
        coarsest(&texels.maps[MAP_DEPTH], w, h, 1),
        coarsest(&texels.maps[MAP_NORMAL], w, h, 1),
        coarsest(&texels.maps[MAP_SURFACE], w, h, 1),
    ) else {
        return none;
    };
    let mut whole = MeanSum::default();
    let mut views = vec![MeanSum::default(); (grid * grid) as usize];
    let mut thumbs = vec![ThumbSum::default(); views.len() * THUMB];
    let (across, up) = (w / grid, h / grid);
    for i in 0..colour.len() {
        let (x, y) = ((i % w as usize) as u32, (i / w as usize) as u32);
        let cell = ((y * grid / h) * grid + x * grid / w) as usize;
        views[cell].texels += 1;
        whole.texels += 1;
        let c = f64::from(depth[i][1]) / 255.0;
        // The normal map is on the sphere's octahedron whatever the views are laid out by.
        let uv = Vec2::new(
            f32::from(normal[i][0]) / 255.0,
            f32::from(normal[i][1]) / 255.0,
        );
        let d = oct_decode(ViewMapping::Sphere, uv);
        let albedo = DVec3::from_array(std::array::from_fn(|k| {
            (f64::from(colour[i][k]) / 255.0).powi(2)
        }));
        for (ty, high) in thumb_spans(y % up, up) {
            for (tx, wide) in thumb_spans(x % across, across) {
                let sum = &mut thumbs[cell * THUMB + ty * SIDE + tx];
                let w = c * wide * high;
                sum.area += wide * high;
                sum.weight += w;
                sum.albedo += albedo * w;
                // A texel whose normals spread wide says less about where the leaves face.
                sum.normal += d.as_dvec3() * (w * f64::from(surface[i][0]) / 255.0);
                sum.occlusion += w * f64::from(colour[i][3]) / 255.0;
                sum.depth += w * f64::from(depth[i][0]) / 255.0;
            }
        }
        if c <= 0.0 {
            continue;
        }
        for sum in [&mut whole, &mut views[cell]] {
            sum.weight += c;
            for k in 0..3 {
                sum.albedo[k] += c * albedo[k];
            }
            sum.normal[0] += c * f64::from(d.x);
            sum.normal[1] += c * f64::from(d.y);
            sum.normal[2] += c * f64::from(d.z);
            sum.occlusion += c * f64::from(colour[i][3]) / 255.0;
            for k in 0..4 {
                sum.surface[k] += c * f64::from(surface[i][k]) / 255.0;
            }
        }
    }
    let mut out = AtlasMean {
        whole: whole.row(),
        views: views.iter().map(MeanSum::row).collect(),
        thumbs: thumbs.iter().map(ThumbSum::texel).collect(),
    };
    if out.whole.albedo[3] <= 0.0 {
        return none;
    }
    for view in &mut out.views {
        view.views[0] = texels.desc.light_through.bits();
    }
    let [half_width, half_height] = texels.desc.half_extent().map(half_bits);
    let mapping = u32::from(texels.desc.mapping == ViewMapping::Sphere);
    out.whole.views = [
        0,
        grid,
        mapping | (half_bits(texels.desc.radius) << 16),
        half_width | (half_height << 16),
    ];
    out
}

/// The means by atlas content key: set when an atlas becomes resident, forgotten when it goes.
#[derive(Clone, Default)]
pub struct ImpostorMeans {
    state: Arc<Mutex<MeanState>>,
}

#[derive(Default)]
struct MeanState {
    rows: HashMap<u128, Arc<AtlasMean>>,
    revision: u64,
}

impl ImpostorMeans {
    fn state(&self) -> std::sync::MutexGuard<'_, MeanState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The mean of the atlas of `content` ([`reduce_mean`] of its texels).
    pub fn set(&self, content: u128, mean: Arc<AtlasMean>) {
        let mut state = self.state();
        state.rows.insert(content, mean);
        state.revision += 1;
    }

    /// The atlas of `content` is gone.
    pub fn forget(&self, content: u128) {
        let mut state = self.state();
        if state.rows.remove(&content).is_some() {
            state.revision += 1;
        }
    }
}

/// The rows of `impostor_mean` for `resident` atlases (slot, mean): `IMPOSTOR_MAX_SLOTS` slot rows, then each
/// resident atlas's view rows, its slot row naming the first; and the texels of `impostor_thumbs`, a thumb a view row.
pub fn mean_rows<'a>(
    resident: impl IntoIterator<Item = (u32, &'a AtlasMean)>,
) -> (Vec<ImpostorMeanRow>, Vec<ImpostorThumbTexel>) {
    let mut rows = vec![ImpostorMeanRow::default(); IMPOSTOR_MAX_SLOTS as usize];
    let mut thumbs = Vec::new();
    for (slot, mean) in resident {
        let Some(at) = rows.get(slot as usize).map(|_| rows.len() as u32) else {
            continue;
        };
        let mut whole = mean.whole;
        let views = (whole.views[1] * whole.views[1]) as usize;
        if views > 0 && mean.views.len() == views && mean.thumbs.len() == views * THUMB {
            whole.views[0] = at;
            rows.extend_from_slice(&mean.views);
            thumbs.extend_from_slice(&mean.thumbs);
        } else {
            whole.views = [0; 4];
        }
        rows[slot as usize] = whole;
    }
    (rows, thumbs)
}

/// Publishes `impostor_mean`, one row per slot of the runtime's resident atlases, then their view rows; and
/// `impostor_thumbs`, those views' thumbs.
pub struct ImpostorMeanPublisher {
    runtime: ImpostorRuntime,
    means: ImpostorMeans,
    output: Output,
    thumbs: Output,
    seen: Option<(u64, u64)>,
}

impl ImpostorMeanPublisher {
    pub fn new(device: &wgpu::Device, runtime: ImpostorRuntime, means: ImpostorMeans) -> Self {
        let mut output = Output::new(device, "Impostor Mean", IMPOSTOR_MEAN_ROW_BYTES);
        output.ensure(device, IMPOSTOR_MAX_SLOTS);
        let thumbs = Output::new(device, "Impostor Thumbs", IMPOSTOR_THUMB_TEXEL_BYTES);
        Self {
            runtime,
            means,
            output,
            thumbs,
            seen: None,
        }
    }
}

impl SceneDerivation for ImpostorMeanPublisher {
    fn name(&self) -> &'static str {
        "ImpostorMeanPublisher"
    }

    fn derive(
        &mut self,
        ctx: &SceneDerivationContext<'_>,
        _encoder: &mut wgpu::CommandEncoder,
    ) -> SceneDerivationOutput {
        let stamp = (self.runtime.revision(), self.means.state().revision);
        if self.seen != Some(stamp) {
            self.seen = Some(stamp);
            let (rows, thumbs) = {
                let state = self.means.state();
                let ready = self.runtime.ready();
                mean_rows(
                    ready
                        .into_iter()
                        .filter_map(|(key, slot)| state.rows.get(&key).map(|m| (slot, m.as_ref()))),
                )
            };
            self.output.ensure(ctx.device, rows.len() as u32);
            ctx.queue
                .write_buffer(&self.output.buffer, 0, bytemuck::cast_slice(&rows));
            self.output.content_generation += 1;
            if !thumbs.is_empty() {
                self.thumbs.ensure(ctx.device, thumbs.len() as u32);
                ctx.queue
                    .write_buffer(&self.thumbs.buffer, 0, bytemuck::cast_slice(&thumbs));
                self.thumbs.content_generation += 1;
            }
        }
        SceneDerivationOutput {
            buffers: vec![
                (IMPOSTOR_MEAN.key(), self.output.handle()),
                (IMPOSTOR_THUMBS.key(), self.thumbs.handle()),
            ],
            flushed: Vec::new(),
            recorded: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use helio_impostor_format::{Impostor, ImpostorDesc, MAPS, ViewMapping};

    fn desc() -> ImpostorDesc {
        ImpostorDesc {
            mapping: ViewMapping::Sphere,
            grid: 2,
            frame: [8, 8],
            square: 8,
            mips: 1,
            center: Vec3::ZERO,
            radius: 1.0,
            bounds_min: -Vec3::ONE,
            bounds_max: Vec3::ONE,
            emissive: 0.0,
            light_through: Default::default(),
        }
    }

    /// A one-level atlas of 16 x 16 texels: the left half covered, grey 0.5 albedo, roughness 0.25.
    fn atlas() -> Impostor {
        let n = 16 * 16;
        let covered = |i: usize| i % 16 < 8;
        let colour = (0..n).map(|_| [181, 181, 181, 255]).collect::<Vec<_>>();
        let depth = (0..n)
            .map(|i| [128, if covered(i) { 255 } else { 0 }, 0, 0])
            .collect();
        let normal = (0..n).map(|_| [128, 128, 0, 0]).collect();
        let surface = (0..n).map(|_| [255, 64, 0, 0]).collect();
        let maps: [Vec<[u8; 4]>; MAPS] = [colour, depth, normal, surface];
        Impostor {
            desc: desc(),
            levels: vec![maps],
        }
    }

    #[test]
    fn the_mean_of_a_raw_atlas_is_over_the_covered_texels_only() {
        let mean = reduce_mean(&AtlasTexels::raw(&atlas()));
        let row = mean.whole;
        // (181 / 255)^2 = 0.504
        for k in 0..3 {
            assert!(
                (row.albedo[k] - 0.504).abs() < 0.01,
                "albedo {:?}",
                row.albedo
            );
        }
        assert!(
            (row.albedo[3] - 0.5).abs() < 1e-4,
            "share {}",
            row.albedo[3]
        );
        assert!(
            (row.surface[1] - 64.0 / 255.0).abs() < 1e-4,
            "roughness {}",
            row.surface[1]
        );
        assert!(
            (row.surface[0] - 1.0).abs() < 1e-4,
            "spread {}",
            row.surface[0]
        );
        assert!(
            (row.normal[3] - 1.0).abs() < 1e-4,
            "occlusion {}",
            row.normal[3]
        );
        let len = Vec3::new(row.normal[0], row.normal[1], row.normal[2]).length();
        assert!((len - 1.0).abs() < 1e-3, "one direction everywhere: {len}");
        // A whole frame of a mesh of radius 1 reaches 1 either way: 0x3c00 is one as a half float.
        assert_eq!(
            row.views,
            [0, 2, 0x3c00_0001, 0x3c00_3c00],
            "grid 2, sphere and radius, the frame's half extent"
        );
    }

    #[test]
    fn a_view_carries_the_atlas_s_light_through() {
        let mut leaf = atlas();
        leaf.desc.light_through = helio_impostor_format::LightThrough::new([1.0, 1.5, 0.25], 1.0);
        let mean = reduce_mean(&AtlasTexels::raw(&leaf));
        assert!(
            mean.views
                .iter()
                .all(|v| v.views == [leaf.desc.light_through.bits(), 0, 0, 0])
        );
        assert_eq!(
            mean.whole.views,
            reduce_mean(&AtlasTexels::raw(&atlas())).whole.views
        );
    }

    #[test]
    fn each_view_has_its_own_mean() {
        let mean = reduce_mean(&AtlasTexels::raw(&atlas()));
        assert_eq!(mean.views.len(), 4);
        // The left column of views (cell x 0: rows 0 and 2) is all foliage, the right one none.
        for (cell, share) in [(0, 1.0), (1, 0.0), (2, 1.0), (3, 0.0)] {
            assert!(
                (mean.views[cell].albedo[3] - share).abs() < 1e-4,
                "view {cell}: {:?}",
                mean.views[cell]
            );
        }
        assert!((mean.views[0].albedo[0] - 0.504).abs() < 0.01);
        assert_eq!(mean.views[1], ImpostorMeanRow::default());
    }

    #[test]
    fn a_thumb_is_its_view_s_frame() {
        // View 0: covered in its lowest quarter of rows, and in the right half of its highest quarter, where the
        // surface lies half a radius toward the viewer and is darker.
        let mut shaped = atlas();
        let [colour, depth, ..] = &mut shaped.levels[0];
        for (i, (t, c)) in depth.iter_mut().zip(colour).enumerate() {
            let (x, y) = (i % 16, i / 16);
            let top = (6..8).contains(&y) && x >= 4;
            t[1] = if x < 8 && (y < 2 || top) { 255 } else { 0 };
            if top {
                t[0] = 191;
                *c = [64, 100, 32, 200];
            }
        }
        let mean = reduce_mean(&AtlasTexels::raw(&shaped));
        assert_eq!(mean.thumbs.len(), 4 * THUMB);
        // The frame is 8 texels a side, each of them as many of the thumb's.
        for y in 0..SIDE {
            for x in 0..SIDE {
                let expected = match y * 8 / SIDE {
                    0..2 => ImpostorThumbTexel {
                        look: [181, 181, 181, 255],
                        shape: [128, 128, 255, 128],
                    },
                    6..8 if x >= SIDE / 2 => ImpostorThumbTexel {
                        look: [64, 100, 32, 255],
                        shape: [128, 128, 200, 191],
                    },
                    _ => ImpostorThumbTexel::default(),
                };
                assert_eq!(mean.thumbs[y * SIDE + x], expected, "texel {x}, {y}");
            }
        }
        assert!(
            mean.thumbs[THUMB..2 * THUMB]
                .iter()
                .all(|t| *t == ImpostorThumbTexel::default()),
            "the empty view"
        );
    }

    #[test]
    fn a_frame_s_texels_fall_in_a_thumb_by_their_area() {
        // Whatever the frame's size, each thumb texel holds an equal share of it, and each frame texel is all used.
        for frame in [3u32, 8, 12, 16, 20, 28] {
            let mut held = [0.0; SIDE];
            for at in 0..frame {
                let spans: Vec<_> = thumb_spans(at, frame).collect();
                assert!(
                    (spans.iter().map(|s| s.1).sum::<f64>() - 1.0).abs() < 1e-6,
                    "{at} of {frame}: {spans:?}"
                );
                for (t, length) in spans {
                    held[t] += length;
                }
            }
            let share = f64::from(frame) / SIDE as f64;
            assert!(
                held.iter().all(|h| (h - share).abs() < 1e-6),
                "{frame}: {held:?}"
            );
        }
    }

    #[test]
    fn normals_are_read_on_the_sphere_whatever_the_views_are() {
        // An upper-hemisphere atlas's normal map is on the sphere's octahedron too, as the march reads it.
        let mut leaning = atlas();
        leaning.desc.mapping = ViewMapping::Hemisphere;
        let along = Vec3::new(0.6, -0.48, 0.64);
        let uv = oct_encode(ViewMapping::Sphere, along) * 255.0;
        for t in leaning.levels[0][MAP_NORMAL].iter_mut() {
            *t = [uv.x.round() as u8, uv.y.round() as u8, 0, 0];
        }
        let mean = reduce_mean(&AtlasTexels::raw(&leaning));
        let [x, y, z, _] = mean.views[0].normal;
        assert!(Vec3::new(x, y, z).distance(along) < 0.02, "{x} {y} {z}");
        let texel = mean.thumbs[0].shape;
        let read = oct_decode(
            ViewMapping::Sphere,
            Vec2::new(f32::from(texel[0]), f32::from(texel[1])) / 255.0,
        );
        assert!(read.distance(along) < 0.02, "{read}");
    }

    #[test]
    fn half_floats_are_the_shader_s() {
        for (v, bits) in [
            (0.0, 0),
            (1.0, 0x3c00),
            (3.0, 0x4200),
            (0.5, 0x3800),
            (65504.0, 0x7bff),
            (1.0e9, 0x7bff),
            (1.0e-9, 0),
        ] {
            assert_eq!(half_bits(v), bits, "{v}");
        }
        assert_eq!(half_bits(f32::NAN), 0);
    }

    #[test]
    fn an_atlas_with_nothing_covered_has_no_mean() {
        let mut empty = atlas();
        for t in empty.levels[0][MAP_DEPTH].iter_mut() {
            t[1] = 0;
        }
        assert_eq!(reduce_mean(&AtlasTexels::raw(&empty)), AtlasMean::default());
    }

    #[test]
    fn the_rows_name_each_slots_views() {
        let mean = reduce_mean(&AtlasTexels::raw(&atlas()));
        let (rows, thumbs) = mean_rows([(3, &mean), (9, &mean)]);
        let first = IMPOSTOR_MAX_SLOTS;
        assert_eq!(rows.len() as u32, first + 8);
        assert_eq!(rows[3].views, [first, 2, 0x3c00_0001, 0x3c00_3c00]);
        assert_eq!(rows[9].views, [first + 4, 2, 0x3c00_0001, 0x3c00_3c00]);
        assert_eq!(rows[first as usize], mean.views[0]);
        // A thumb a view row, in their order.
        assert_eq!(thumbs.len(), 8 * THUMB);
        assert_eq!(thumbs[4 * THUMB..], mean.thumbs);
        assert_eq!(rows[0], ImpostorMeanRow::default());
        // A slot past the table is skipped.
        let (rows, thumbs) = mean_rows([(IMPOSTOR_MAX_SLOTS, &mean)]);
        assert_eq!((rows.len() as u32, thumbs.len()), (IMPOSTOR_MAX_SLOTS, 0));
    }

    #[test]
    fn the_means_follow_set_and_forget() {
        let means = ImpostorMeans::default();
        let mean = Arc::new(AtlasMean {
            whole: ImpostorMeanRow {
                albedo: [1.0; 4],
                ..Default::default()
            },
            ..Default::default()
        });
        means.set(7, mean.clone());
        assert_eq!(means.state().rows.get(&7), Some(&mean));
        means.forget(7);
        assert!(means.state().rows.is_empty());
    }
}
