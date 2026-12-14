//! The mean look of an atlas (`helio_mesh_api::ImpostorMeanRow`) and its publication as `impostor_mean`.
//!
//! [`reduce_mean`] reads only the coarsest stored level of the colour, depth (coverage), normal and surface
//! maps (a few thousand texels: decoded from blocks when the atlas is stored BC), and averages the covered
//! texels over every view and per view. [`ImpostorMeans`] holds them by content key, [`ImpostorMeanPublisher`] joins
//! them with the runtime's slots into the buffer a far point reads.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use glam::Vec2;
use helio_core::{SceneDerivation, SceneDerivationContext, SceneDerivationOutput};
use helio_impostor_format::{oct_decode, ViewMapping, MAP_COLOUR, MAP_DEPTH, MAP_NORMAL, MAP_SURFACE};
use helio_mesh_api::{ImpostorMeanRow, IMPOSTOR_MEAN, IMPOSTOR_MEAN_ROW_BYTES, IMPOSTOR_MAX_SLOTS};
use helio_pass_impostor::{AtlasMap, AtlasTexels, ImpostorRuntime, TexelFormat};

use crate::virtual_geometry_instances::Output;

/// A map's coarsest stored level as RGBA8 texels (a BC5 map has red and green; the rest are zero), or `None`
/// when its bytes do not match `width` x `height`.
fn coarsest(map: &AtlasMap, width: u32, height: u32) -> Option<Vec<[u8; 4]>> {
    let bytes = map.levels.last()?;
    let (w, h) = (width as usize, height as usize);
    match map.format {
        TexelFormat::Rgba8 => {
            if bytes.len() != w * h * 4 {
                return None;
            }
            Some(bytes.chunks_exact(4).map(|t| [t[0], t[1], t[2], t[3]]).collect())
        }
        TexelFormat::Bc7 | TexelFormat::Bc5 => {
            let (bw, bh) = (w.div_ceil(4), h.div_ceil(4));
            if bytes.len() != bw * bh * 16 {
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
                            out[y * w + x] = [texels[i * 4], texels[i * 4 + 1], texels[i * 4 + 2], texels[i * 4 + 3]];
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
    /// The atlas-wide mean; its `views` holds the grid and the mapping (the first row is the publisher's).
    pub whole: ImpostorMeanRow,
    /// `grid * grid` rows, or none when the atlas has nothing to read.
    pub views: Vec<ImpostorMeanRow>,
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
            albedo: [f(self.albedo[0]), f(self.albedo[1]), f(self.albedo[2]), (self.weight / self.texels as f64) as f32],
            normal: [f(self.normal[0]), f(self.normal[1]), f(self.normal[2]), f(self.occlusion)],
            // The surface map's transmission is stored over its scale.
            surface: [f(self.surface[0]), f(self.surface[1]), f(self.surface[2]), f(self.surface[3]) * helio_impostor_format::TRANSMISSION_SCALE],
            views: [0; 4],
        }
    }
}

/// The mean look of `texels`, whole and per view: albedo (linear, the colour map stores its square root), the
/// normal (unnormalised), the baked occlusion and the surface map averaged over the covered texels (coverage is
/// the depth map's green, and weights each texel), and the share of texels that are covered. Empty (all zero)
/// when the atlas has nothing to read.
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
        coarsest(colour_map, w, h),
        coarsest(&texels.maps[MAP_DEPTH], w, h),
        coarsest(&texels.maps[MAP_NORMAL], w, h),
        coarsest(&texels.maps[MAP_SURFACE], w, h),
    ) else {
        return none;
    };
    let mut whole = MeanSum::default();
    let mut views = vec![MeanSum::default(); (grid * grid) as usize];
    for i in 0..colour.len() {
        let (x, y) = ((i % w as usize) as u32, (i / w as usize) as u32);
        let cell = ((y * grid / h) * grid + x * grid / w) as usize;
        views[cell].texels += 1;
        whole.texels += 1;
        let c = f64::from(depth[i][1]) / 255.0;
        if c <= 0.0 {
            continue;
        }
        let uv = Vec2::new(f32::from(normal[i][0]) / 255.0, f32::from(normal[i][1]) / 255.0);
        let d = oct_decode(texels.desc.mapping, uv);
        for sum in [&mut whole, &mut views[cell]] {
            sum.weight += c;
            for k in 0..3 {
                let s = f64::from(colour[i][k]) / 255.0;
                sum.albedo[k] += c * s * s;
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
    let mut out = AtlasMean { whole: whole.row(), views: views.iter().map(MeanSum::row).collect() };
    if out.whole.albedo[3] <= 0.0 {
        return none;
    }
    out.whole.views = [0, grid, u32::from(texels.desc.mapping == ViewMapping::Sphere), 0];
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
/// resident atlas's view rows, its slot row naming the first.
pub fn mean_rows<'a>(resident: impl IntoIterator<Item = (u32, &'a AtlasMean)>) -> Vec<ImpostorMeanRow> {
    let mut rows = vec![ImpostorMeanRow::default(); IMPOSTOR_MAX_SLOTS as usize];
    for (slot, mean) in resident {
        let Some(at) = rows.get(slot as usize).map(|_| rows.len() as u32) else {
            continue;
        };
        let mut whole = mean.whole;
        if mean.views.len() == (whole.views[1] * whole.views[1]) as usize && !mean.views.is_empty() {
            whole.views[0] = at;
            rows.extend_from_slice(&mean.views);
        } else {
            whole.views = [0; 4];
        }
        rows[slot as usize] = whole;
    }
    rows
}

/// Publishes `impostor_mean`: one row per slot of the runtime's resident atlases, then their view rows.
pub struct ImpostorMeanPublisher {
    runtime: ImpostorRuntime,
    means: ImpostorMeans,
    output: Output,
    seen: Option<(u64, u64)>,
}

impl ImpostorMeanPublisher {
    pub fn new(device: &wgpu::Device, runtime: ImpostorRuntime, means: ImpostorMeans) -> Self {
        let mut output = Output::new(device, "Impostor Mean", IMPOSTOR_MEAN_ROW_BYTES);
        output.ensure(device, IMPOSTOR_MAX_SLOTS);
        Self { runtime, means, output, seen: None }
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
            let rows = {
                let state = self.means.state();
                let ready = self.runtime.ready();
                mean_rows(ready.into_iter().filter_map(|(key, slot)| state.rows.get(&key).map(|m| (slot, m.as_ref()))))
            };
            self.output.ensure(ctx.device, rows.len() as u32);
            ctx.queue.write_buffer(&self.output.buffer, 0, bytemuck::cast_slice(&rows));
            self.output.content_generation += 1;
        }
        SceneDerivationOutput {
            buffers: vec![(IMPOSTOR_MEAN.key(), self.output.handle())],
            flushed: Vec::new(),
            recorded: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use helio_impostor_format::{Impostor, ImpostorDesc, ViewMapping, MAPS};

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
        }
    }

    /// A one-level atlas of 16 x 16 texels: the left half covered, grey 0.5 albedo, roughness 0.25.
    fn atlas() -> Impostor {
        let n = 16 * 16;
        let covered = |i: usize| i % 16 < 8;
        let colour = (0..n).map(|_| [181, 181, 181, 255]).collect::<Vec<_>>();
        let depth = (0..n).map(|i| [128, if covered(i) { 255 } else { 0 }, 0, 0]).collect();
        let normal = (0..n).map(|_| [128, 128, 0, 0]).collect();
        let surface = (0..n).map(|_| [255, 64, 0, 0]).collect();
        let maps: [Vec<[u8; 4]>; MAPS] = [colour, depth, normal, surface];
        Impostor { desc: desc(), levels: vec![maps] }
    }


    #[test]
    fn the_mean_of_a_raw_atlas_is_over_the_covered_texels_only() {
        let mean = reduce_mean(&AtlasTexels::raw(&atlas()));
        let row = mean.whole;
        // (181 / 255)^2 = 0.504
        for k in 0..3 {
            assert!((row.albedo[k] - 0.504).abs() < 0.01, "albedo {:?}", row.albedo);
        }
        assert!((row.albedo[3] - 0.5).abs() < 1e-4, "share {}", row.albedo[3]);
        assert!((row.surface[1] - 64.0 / 255.0).abs() < 1e-4, "roughness {}", row.surface[1]);
        assert!((row.surface[0] - 1.0).abs() < 1e-4, "spread {}", row.surface[0]);
        assert!((row.normal[3] - 1.0).abs() < 1e-4, "occlusion {}", row.normal[3]);
        let len = Vec3::new(row.normal[0], row.normal[1], row.normal[2]).length();
        assert!((len - 1.0).abs() < 1e-3, "one direction everywhere: {len}");
        assert_eq!(row.views, [0, 2, 1, 0], "grid 2, sphere");
    }

    #[test]
    fn each_view_has_its_own_mean() {
        let mean = reduce_mean(&AtlasTexels::raw(&atlas()));
        assert_eq!(mean.views.len(), 4);
        // The left column of views (cell x 0: rows 0 and 2) is all foliage, the right one none.
        for (cell, share) in [(0, 1.0), (1, 0.0), (2, 1.0), (3, 0.0)] {
            assert!((mean.views[cell].albedo[3] - share).abs() < 1e-4, "view {cell}: {:?}", mean.views[cell]);
        }
        assert!((mean.views[0].albedo[0] - 0.504).abs() < 0.01);
        assert_eq!(mean.views[1], ImpostorMeanRow::default());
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
        let rows = mean_rows([(3, &mean), (9, &mean)]);
        let first = IMPOSTOR_MAX_SLOTS;
        assert_eq!(rows.len() as u32, first + 8);
        assert_eq!(rows[3].views, [first, 2, 1, 0]);
        assert_eq!(rows[9].views, [first + 4, 2, 1, 0]);
        assert_eq!(rows[first as usize], mean.views[0]);
        assert_eq!(rows[0], ImpostorMeanRow::default());
        // A slot past the table is skipped.
        assert_eq!(mean_rows([(IMPOSTOR_MAX_SLOTS, &mean)]).len() as u32, IMPOSTOR_MAX_SLOTS);
    }

    #[test]
    fn the_means_follow_set_and_forget() {
        let means = ImpostorMeans::default();
        let mean = Arc::new(AtlasMean { whole: ImpostorMeanRow { albedo: [1.0; 4], ..Default::default() }, views: Vec::new() });
        means.set(7, mean.clone());
        assert_eq!(means.state().rows.get(&7), Some(&mean));
        means.forget(7);
        assert!(means.state().rows.is_empty());
    }
}
