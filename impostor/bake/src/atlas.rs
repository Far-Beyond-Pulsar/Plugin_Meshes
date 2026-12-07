//! The CPU side of a bake: which views an atlas holds and how they are
//! cropped ([`plan`]), and the atlas assembled from their texels
//! ([`Plan::finish`]). The texels are traced and their materials evaluated on
//! the GPU (`helio-pass-impostor`).
//!
//! The texel contents and the mip rule follow SmartImposter's `bake.rgen` and
//! `mip.comp` (MIT License, Copyright (c) 2026 SamG-Coder).

use crate::Mesh;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use helio_impostor_format::{
    cropped_side, frame_basis, frame_dir, mip_count, oct_encode, Impostor, ImpostorDesc,
    ViewMapping, MAPS, MAP_COLOUR, MAP_DEPTH, MAP_NORMAL, MAP_SURFACE,
};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BakeOptions {
    pub mapping: ViewMapping,
    /// Views per side.
    pub grid: u32,
    /// Texels of the uncropped square frame (rounded up to a multiple of 32),
    /// when `texel` is 0.
    pub resolution: u32,
    /// Above 0: the size of a texel in mesh units, so the square frame is
    /// the bounding sphere's diameter over it (at least 32 and at most
    /// `max_resolution` texels): every mesh is as sharp at the same distance,
    /// whatever its size (SmartImposter bakes 5.5 cm texels, up to 448).
    pub texel: f32,
    pub max_resolution: u32,
    /// Sub-samples per texel and axis.
    pub supersample: u32,
    pub occlusion_rays: u32,
    /// Reach of the occlusion rays, in bounding radii.
    pub occlusion_range: f32,
}

impl Default for BakeOptions {
    fn default() -> Self {
        Self {
            mapping: ViewMapping::Hemisphere,
            grid: 12,
            resolution: 256,
            texel: 0.0,
            max_resolution: 448,
            supersample: 3,
            occlusion_rays: 4,
            occlusion_range: 0.25,
        }
    }
}

/// What an atlas of a mesh is: its shape and the views it holds.
#[derive(Clone, Debug)]
pub struct Plan {
    pub desc: ImpostorDesc,
    pub options: BakeOptions,
    /// Towards the viewer, right and up of each view, view `cell[1] * grid +
    /// cell[0]` at that index.
    pub views: Vec<[Vec3; 3]>,
}

/// Texels of the uncropped square frame of a mesh of bounding `radius`.
pub fn square_side(options: &BakeOptions, radius: f32) -> u32 {
    let side = if options.texel > 0.0 {
        let wanted = (2.0 * radius / options.texel).ceil();
        if wanted.is_finite() {
            (wanted as u32).clamp(32, options.max_resolution.max(32))
        } else {
            options.max_resolution.max(32)
        }
    } else {
        options.resolution
    };
    side.div_ceil(32) * 32
}

/// The atlas `mesh` is baked into.
pub fn plan(mesh: &Mesh, options: &BakeOptions) -> Result<Plan, String> {
    if mesh.indices.len() < 3 {
        return Err("the mesh has no triangles".into());
    }
    if options.grid < 2 || options.resolution < 32 || options.supersample < 1 {
        return Err("an atlas needs at least 2 views a side of 32 texels and a sample".into());
    }
    let (center, radius, bounds_min, bounds_max) = bounds(mesh);
    if !center.is_finite() || !radius.is_finite() {
        return Err("the mesh's bounds are not finite".into());
    }
    let square = square_side(options, radius);
    let square_mips = mip_count(square);
    let frame =
        reach(mesh, options, square, center, radius).map(|v| cropped_side(square, square_mips, v));
    let desc = ImpostorDesc {
        mapping: options.mapping,
        grid: options.grid,
        frame,
        square,
        mips: square_mips.min(mip_count(frame[0].min(frame[1]))),
        center,
        radius,
        bounds_min,
        bounds_max,
    };
    let views = (0..desc.grid * desc.grid)
        .map(|v| {
            let f = frame_dir(desc.mapping, [v % desc.grid, v / desc.grid], desc.grid);
            let (r, u) = frame_basis(f);
            [f, r, u]
        })
        .collect();
    Ok(Plan {
        desc,
        options: *options,
        views,
    })
}

/// The bounding sphere about the box centre, and the box.
fn bounds(mesh: &Mesh) -> (Vec3, f32, Vec3, Vec3) {
    let used = || mesh.indices.iter().map(|&i| mesh.positions[i as usize]);
    let (min, max) = used().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), p| {
        (lo.min(p), hi.max(p))
    });
    let center = (min + max) * 0.5;
    let radius = used()
        .map(|p| p.distance_squared(center))
        .fold(0.0, f32::max);
    (center, radius.sqrt().max(1e-6), min, max)
}

/// How far the mesh reaches across and up in any view, in square-frame texels.
fn reach(mesh: &Mesh, options: &BakeOptions, square: u32, center: Vec3, radius: f32) -> [f32; 2] {
    let per_unit = square as f32 / (2.0 * radius);
    let mut points: Vec<u32> = mesh.indices.to_vec();
    points.par_sort_unstable();
    points.dedup();
    (0..options.grid * options.grid)
        .into_par_iter()
        .map(|f| {
            let cell = [f % options.grid, f / options.grid];
            let (r, u) = frame_basis(frame_dir(options.mapping, cell, options.grid));
            points.iter().fold([0.0f32; 2], |m, &i| {
                let q = mesh.positions[i as usize] - center;
                [m[0].max(q.dot(r).abs()), m[1].max(q.dot(u).abs())]
            })
        })
        .reduce(|| [0.0; 2], |a, b| [a[0].max(b[0]), a[1].max(b[1])])
        .map(|v| v * per_unit)
}

fn unorm(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// One texel of a view before quantisation; `coverage` weighs it in the mips.
/// A traced bake's texels, view by view and row by row going up each frame
/// (`bake_trace.wgsl` writes this layout).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Texel {
    pub albedo: [f32; 3],
    pub occlusion: f32,
    pub normal: [f32; 3],
    /// Along the view from the mesh's centre, in radii.
    pub depth: f32,
    pub coverage: f32,
    /// The length of the averaged normal.
    pub spread: f32,
    pub roughness: f32,
    pub metallic: f32,
    pub transmission: f32,
    pub _pad: [f32; 3],
}

const _: () = assert!(std::mem::size_of::<Texel>() == 64);

impl Texel {
    fn quantise(&self) -> [[u8; 4]; MAPS] {
        let n = oct_encode(ViewMapping::Sphere, Vec3::from(self.normal));
        let s = self.albedo.map(|c| c.max(0.0).sqrt());
        let mut out = [[0u8; 4]; MAPS];
        out[MAP_COLOUR] = [unorm(s[0]), unorm(s[1]), unorm(s[2]), unorm(self.occlusion)];
        // Any covered texel stays above zero, which reads as "no surface".
        let coverage = if self.coverage > 0.0 {
            unorm(self.coverage).max(1)
        } else {
            0
        };
        out[MAP_DEPTH] = [unorm(self.depth * 0.5 + 0.5), coverage, 0, 255];
        out[MAP_NORMAL] = [unorm(n.x), unorm(n.y), 0, 255];
        out[MAP_SURFACE] = [
            unorm(self.spread),
            unorm(self.roughness),
            unorm(self.metallic),
            unorm(self.transmission),
        ];
        out
    }

    /// The empty texel: nothing there, far behind the view.
    fn empty() -> Self {
        Self {
            occlusion: 1.0,
            depth: -1.0,
            normal: Vec3::Y.to_array(),
            spread: 1.0,
            roughness: 1.0,
            ..Self::default()
        }
    }

    /// Coverage-weighted: empty texels drag nothing towards zero.
    fn average(children: [&Texel; 4]) -> Self {
        let weight: f32 = children.iter().map(|c| c.coverage).sum();
        if weight <= 0.0 {
            return Self::empty();
        }
        let sum = |f: &dyn Fn(&Texel) -> f32| {
            children.iter().map(|c| f(c) * c.coverage).sum::<f32>() / weight
        };
        let vector = |f: &dyn Fn(&Texel) -> [f32; 3]| {
            children
                .iter()
                .map(|c| Vec3::from(f(c)) * c.coverage)
                .sum::<Vec3>()
                / weight
        };
        let normal = vector(&|c| c.normal);
        Self {
            albedo: vector(&|c| c.albedo).to_array(),
            occlusion: sum(&|c| c.occlusion),
            depth: sum(&|c| c.depth),
            coverage: weight * 0.25,
            normal: normal.try_normalize().unwrap_or(Vec3::Y).to_array(),
            // Averaging normals shortens them further by their agreement.
            spread: sum(&|c| c.spread) * normal.length().min(1.0),
            roughness: sum(&|c| c.roughness),
            metallic: sum(&|c| c.metallic),
            transmission: sum(&|c| c.transmission),
            _pad: [0.0; 3],
        }
    }
}

/// Rings of covered texels' values written into the empty texels around them.
const DILATION: u32 = 8;

/// `atlas` with the surface values of covered texels spread into the empty
/// ones beside them, frame by frame, so that a filtered read at an edge mixes
/// surface with surface. Coverage stays zero there.
fn dilated(atlas: &[Texel], width: usize, frame: [usize; 2]) -> Vec<Texel> {
    let mut out = atlas.to_vec();
    let mut filled: Vec<bool> = atlas.iter().map(|t| t.coverage > 0.0).collect();
    for _ in 0..DILATION {
        let grown: Vec<(usize, Texel)> = (0..out.len())
            .into_par_iter()
            .filter(|&i| !filled[i])
            .filter_map(|i| {
                let (x, y) = (i % width, i / width);
                let (fx, fy) = (x % frame[0], y % frame[1]);
                let around = [
                    (fx > 0).then(|| i - 1),
                    (fx + 1 < frame[0]).then(|| i + 1),
                    (fy > 0).then(|| i - width),
                    (fy + 1 < frame[1]).then(|| i + width),
                ];
                let near: Vec<&Texel> = around
                    .into_iter()
                    .flatten()
                    .filter(|&n| filled[n])
                    .map(|n| &out[n])
                    .collect();
                if near.is_empty() {
                    return None;
                }
                let mut weighted = [Texel::default(); 4];
                for (slot, t) in weighted.iter_mut().zip(near) {
                    *slot = Texel {
                        coverage: 1.0,
                        ..*t
                    };
                }
                let mut t =
                    Texel::average([&weighted[0], &weighted[1], &weighted[2], &weighted[3]]);
                // Averaging shortened nothing that is not there.
                t.coverage = 0.0;
                Some((i, t))
            })
            .collect();
        for (i, t) in grown {
            out[i] = t;
            filled[i] = true;
        }
    }
    out
}

impl Plan {
    /// Texels of one view.
    pub fn frame_texels(&self) -> usize {
        self.desc.frame[0] as usize * self.desc.frame[1] as usize
    }

    /// Texels of every view.
    pub fn texels(&self) -> usize {
        self.frame_texels() * self.views.len()
    }

    /// The atlas of the traced `texels` ([`Self::texels`] of them): the views
    /// laid out in one sheet, with coverage-weighted mips and every level's
    /// edges spread into its empty texels.
    pub fn finish(&self, texels: &[Texel]) -> Impostor {
        assert_eq!(texels.len(), self.texels(), "a texel for every view's texel");
        let desc = &self.desc;
        let mut atlas = vec![Texel::empty(); desc.level_texels(0)];
        let width = desc.level_size(0)[0] as usize;
        for (i, line) in texels.chunks(desc.frame[0] as usize).enumerate() {
            let view = i / desc.frame[1] as usize;
            let cell = [view as u32 % desc.grid, view as u32 / desc.grid];
            let x = (cell[0] * desc.frame[0]) as usize;
            let y = (cell[1] * desc.frame[1]) as usize + i % desc.frame[1] as usize;
            for (into, texel) in atlas[y * width + x..y * width + x + line.len()]
                .iter_mut()
                .zip(line)
            {
                // A texel nothing covered is the empty one, whatever traced it.
                if texel.coverage > 0.0 {
                    *into = *texel;
                }
            }
        }
        let mut levels = Vec::with_capacity(self.desc.mips as usize);
        for level in 0..self.desc.mips {
            let frame = [
                (self.desc.frame[0] >> level) as usize,
                (self.desc.frame[1] >> level) as usize,
            ];
            let quantised: Vec<[[u8; 4]; MAPS]> =
                dilated(&atlas, self.desc.level_size(level)[0] as usize, frame)
                    .par_iter()
                    .map(Texel::quantise)
                    .collect();
            levels.push(std::array::from_fn(|m| {
                quantised.iter().map(|q| q[m]).collect()
            }));
            if level + 1 < self.desc.mips {
                let w = self.desc.level_size(level)[0] as usize;
                let [nw, nh] = self.desc.level_size(level + 1);
                atlas = (0..nw as usize * nh as usize)
                    .into_par_iter()
                    .map(|i| {
                        let (x, y) = (i % nw as usize * 2, i / nw as usize * 2);
                        Texel::average([
                            &atlas[y * w + x],
                            &atlas[y * w + x + 1],
                            &atlas[(y + 1) * w + x],
                            &atlas[(y + 1) * w + x + 1],
                        ])
                    })
                    .collect();
            }
        }
        Impostor {
            desc: self.desc,
            levels,
        }
    }
}

#[cfg(test)]
mod square_tests {
    use super::*;

    #[test]
    fn a_texel_size_scales_the_frame_with_the_mesh_and_is_capped() {
        let by_texel = BakeOptions { texel: 0.055, ..Default::default() };
        // A 16 m tree (radius 8): 291 texels, rounded up to 32.
        assert_eq!(square_side(&by_texel, 8.0), 320);
        // A 30 m tree is capped at 448.
        assert_eq!(square_side(&by_texel, 15.0), 448);
        // A shrub keeps at least 32.
        assert_eq!(square_side(&by_texel, 0.2), 32);
        // Without a texel size the resolution decides, whatever the size.
        let fixed = BakeOptions::default();
        assert_eq!(square_side(&fixed, 0.2), 256);
        assert_eq!(square_side(&fixed, 15.0), 256);
        assert_eq!(square_side(&BakeOptions { resolution: 100, ..fixed }, 1.0), 128);
    }
}
