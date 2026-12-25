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
    LightThrough, ViewMapping, MAPS, MAP_COLOUR, MAP_DEPTH, MAP_NORMAL, MAP_SURFACE,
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
    /// Sky-visibility rays a sample traces through the whole mesh (uniform
    /// over the sphere, 2.2 radii): the large-scale sky a texel sees,
    /// cosine-weighted about up, scales its stored occlusion as it scales a
    /// near plant's (`helio_mesh_api::crown_sky_light`). 0: none.
    pub visibility_rays: u32,
}

/// The reach of the occlusion rays, in bounding radii, of the atlases the engine bakes by
/// default (`impostors.bake_occlusion_range`), and of the part occlusion a composed plant's cook
/// measures to match them.
pub const REFERENCE_OCCLUSION_RANGE: f64 = 0.15;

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
            visibility_rays: 0,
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
        // Found when the traced texels are assembled ([`Plan::finish`]).
        emissive: 0.0,
        light_through: LightThrough::default(),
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
    /// The radiance it gives off.
    pub emissive: [f32; 3],
    /// What the light it lets through has over `albedo * transmission`: zero unless its material gives that
    /// light a colour of its own. The atlas keeps it as one tint ([`LightThrough`]).
    pub through_shift: [f32; 3],
    /// `transmission` times the share of that light that follows its direction.
    pub directional: f32,
}

const _: () = assert!(std::mem::size_of::<Texel>() == 80);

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
            unorm(self.transmission / helio_impostor_format::TRANSMISSION_SCALE),
        ];
        out
    }

    /// The texel of the emission layer: `sqrt` of its share of `scale`.
    fn quantise_emissive(&self, scale: f32) -> [u8; 4] {
        let s = self.emissive.map(|c| unorm((c.max(0.0) / scale).sqrt()));
        [s[0], s[1], s[2], 255]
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

    /// The texel over four of the next finer level: their coverage, and the look and depth of the layer
    /// (`reach` deep, in radii) that holds the most of it. The mean of leaves metres apart is a depth where nothing
    /// is, which draws a crown as smeared sheets.
    fn over(children: [&Texel; 4], reach: f32) -> Self {
        let within =
            |near: f32, c: &Texel| c.coverage > 0.0 && c.depth <= near && c.depth > near - reach;
        let layer = children
            .iter()
            .filter(|c| c.coverage > 0.0)
            .map(|c| {
                (
                    children
                        .iter()
                        .filter(|o| within(c.depth, o))
                        .map(|o| o.coverage)
                        .sum::<f32>(),
                    c.depth,
                )
            })
            .max_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let Some((_, near)) = layer else {
            return Self::empty();
        };
        let outside = Texel {
            coverage: 0.0,
            ..Self::empty()
        };
        let mut out = Self::average(children.map(|c| if within(near, c) { c } else { &outside }));
        out.coverage = children.iter().map(|c| c.coverage).sum::<f32>() * 0.25;
        out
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
            emissive: vector(&|c| c.emissive).to_array(),
            through_shift: vector(&|c| c.through_shift).to_array(),
            directional: sum(&|c| c.directional),
        }
    }
}

/// What the light through all of `texels` has beyond their colour and transmission: the hue that makes the sum of
/// `albedo * transmission * tint` over them the light their materials let through, and the share that follows
/// its direction. Plain where no material says either. How much passes stays each texel's own.
fn light_through(texels: &[Texel]) -> LightThrough {
    // Of the colour, its shift, the transmission, its directional part.
    let [r, g, b, dr, dg, db, t, d] = texels
        .par_iter()
        .filter(|t| t.coverage > 0.0 && t.transmission > 0.0)
        .map(|t| {
            let of_colour = t.albedo.map(|c| c * t.transmission);
            let [r, g, b] = of_colour;
            let [dr, dg, db] = t.through_shift;
            [r, g, b, dr, dg, db, t.transmission, t.directional].map(|v| f64::from(v * t.coverage))
        })
        .reduce(|| [0.0; 8], |a, b| std::array::from_fn(|i| a[i] + b[i]));
    if t <= 0.0 || (d <= 0.0 && [dr, dg, db] == [0.0; 3]) {
        return LightThrough::default();
    }
    let tint = [(r, dr), (g, dg), (b, db)].map(|(c, shift)| {
        if c > 0.0 {
            (1.0 + shift / c) as f32
        } else {
            1.0
        }
    });
    LightThrough::new(tint, (d / t) as f32)
}

/// How much of a view's depth one texel's layer spans, in texels (`TEXEL_LAYER` of `bake_trace.wgsl`).
pub const TEXEL_LAYER: f32 = 1.5;

/// Rings of covered texels' values written into the empty texels around them.
const DILATION: u32 = 8;

/// `atlas` with the surface values of covered texels spread into the empty
/// ones beside them, frame by frame, so that a filtered read at an edge mixes
/// surface with surface. Coverage stays zero there.
/// Spreads every view's edge texels into its empty ones, in place. A spread
/// texel keeps coverage 0, so the coverage-weighted mips below never see it:
/// the next level averages the same as from the undilated sheet.
fn dilate(out: &mut [Texel], width: usize, frame: [usize; 2]) {
    let mut filled: Vec<bool> = out.iter().map(|t| t.coverage > 0.0).collect();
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

    /// The sheet traced texels are laid into ([`Self::place`]): level 0 of
    /// the atlas, every texel empty.
    pub fn sheet(&self) -> Vec<Texel> {
        vec![Texel::empty(); self.desc.level_texels(0)]
    }

    /// Lays `texels`, traced from texel `first` on (views in order, rows
    /// going up each frame, as `bake_trace.wgsl` writes them), into `sheet`
    /// where the atlas holds them. A tracer keeps one sheet, never a second
    /// copy of the views.
    pub fn place(&self, sheet: &mut [Texel], first: usize, texels: &[Texel]) {
        let desc = &self.desc;
        let (fw, fh) = (desc.frame[0] as usize, desc.frame[1] as usize);
        let width = desc.level_size(0)[0] as usize;
        for (k, texel) in texels.iter().enumerate() {
            let i = first + k;
            let (line, x_in) = (i / fw, i % fw);
            let view = line / fh;
            let cell = [view % desc.grid as usize, view / desc.grid as usize];
            let y = cell[1] * fh + line % fh;
            // A texel nothing covered is the empty one, whatever traced it.
            sheet[y * width + cell[0] * fw + x_in] = if texel.coverage > 0.0 {
                *texel
            } else {
                Texel::empty()
            };
        }
    }

    /// The atlas of a traced `sheet` ([`Self::sheet`], every view
    /// [`Self::place`]d): coverage-weighted mips with every level's edges
    /// spread into its empty texels. Works in the sheet: one level and its
    /// four maps at a time.
    pub fn finish(&self, sheet: Vec<Texel>) -> Impostor {
        assert_eq!(
            sheet.len(),
            self.desc.level_texels(0),
            "the atlas's level 0"
        );
        let mut atlas = sheet;
        // The largest emission of any covered texel; 0: the atlas has no
        // emission layer.
        let emissive = atlas
            .par_iter()
            .filter(|t| t.coverage > 0.0)
            .map(|t| t.emissive.into_iter().fold(0.0f32, f32::max))
            .reduce(|| 0.0, f32::max);
        let desc = ImpostorDesc {
            emissive: if emissive.is_finite() { emissive } else { 0.0 },
            light_through: light_through(&atlas),
            ..self.desc
        };
        let mut levels = Vec::with_capacity(desc.mips as usize);
        for level in 0..self.desc.mips {
            let frame = [
                (self.desc.frame[0] >> level) as usize,
                (self.desc.frame[1] >> level) as usize,
            ];
            dilate(&mut atlas, self.desc.level_size(level)[0] as usize, frame);
            levels.push(std::array::from_fn(|m| {
                let mut map: Vec<[u8; 4]> = atlas.par_iter().map(|t| t.quantise()[m]).collect();
                if desc.map_layers(m) > 1 {
                    map.par_extend(atlas.par_iter().map(|t| t.quantise_emissive(desc.emissive)));
                }
                map
            }));
            if level + 1 < self.desc.mips {
                let w = self.desc.level_size(level)[0] as usize;
                let reach = TEXEL_LAYER * 2.0 * (2u32 << level) as f32 / self.desc.square as f32;
                let [nw, nh] = self.desc.level_size(level + 1);
                atlas = (0..nw as usize * nh as usize)
                    .into_par_iter()
                    .map(|i| {
                        let (x, y) = (i % nw as usize * 2, i / nw as usize * 2);
                        Texel::over(
                            [
                                &atlas[y * w + x],
                                &atlas[y * w + x + 1],
                                &atlas[(y + 1) * w + x],
                                &atlas[(y + 1) * w + x + 1],
                            ],
                            reach,
                        )
                    })
                    .collect();
            }
        }
        Impostor { desc, levels }
    }
}

#[cfg(test)]
mod sheet_tests {
    use super::*;

    fn plan_2x2() -> Plan {
        Plan {
            desc: ImpostorDesc {
                mapping: helio_impostor_format::ViewMapping::Sphere,
                grid: 2,
                frame: [4, 4],
                square: 4,
                mips: 2,
                center: Vec3::ZERO,
                radius: 1.0,
                bounds_min: Vec3::splat(-1.0),
                bounds_max: Vec3::splat(1.0),
                emissive: 0.0,
                light_through: Default::default(),
            },
            options: BakeOptions::default(),
            views: vec![[Vec3::Z, Vec3::X, Vec3::Y]; 4],
        }
    }

    fn texel(depth: f32, coverage: f32) -> Texel {
        Texel {
            depth,
            coverage,
            ..Texel::empty()
        }
    }

    /// A texel traced at index i lands in its view's cell, row by row; an
    /// uncovered one is the empty texel, whatever was traced.
    #[test]
    fn placed_texels_land_in_their_views_cell() {
        let plan = plan_2x2();
        let mut sheet = plan.sheet();
        assert_eq!(sheet.len(), 64);
        // View 3 (cell 1, 1), its row 2, column 1: trace index 3 * 16 + 2 * 4 + 1.
        let traced: Vec<Texel> = (0..plan.texels())
            .map(|i| texel(i as f32, if i == 5 { 0.0 } else { 1.0 }))
            .collect();
        // In two batches, as a tracer hands them out.
        plan.place(&mut sheet, 0, &traced[..40]);
        plan.place(&mut sheet, 40, &traced[40..]);
        let at = |x: usize, y: usize| sheet[y * 8 + x];
        assert_eq!(at(4 + 1, 4 + 2).depth, (3 * 16 + 2 * 4 + 1) as f32);
        assert_eq!(at(0, 0).depth, 0.0);
        // Index 5 (view 0, row 1, column 1) was traced uncovered: the empty texel.
        assert_eq!(at(1, 1), Texel::empty());
    }

    /// Four texels on leaves at two depths: the coarser one lies on the fuller leaf, not between them, and covers
    /// what all four do.
    #[test]
    fn a_coarser_texel_lies_on_one_leaf() {
        let (near, far) = (texel(0.8, 0.4), texel(-0.6, 1.0));
        let over = Texel::over([&near, &far, &near, &far], 0.1);
        assert_eq!(over.depth, -0.6);
        assert!((over.coverage - 0.7).abs() < 1e-6);
        // Equal shares: the nearer.
        let (near, far) = (texel(0.8, 0.5), texel(-0.6, 0.5));
        assert_eq!(Texel::over([&far, &near, &far, &near], 0.1).depth, 0.8);
        assert_eq!(Texel::over([&Texel::empty(); 4], 0.1), Texel::empty());
    }

    /// A leaf whose light through is greener than it is and a berry on the same sheet that lets next to none
    /// through: one tint for the atlas, and each texel's own amount, so the berry stays opaque.
    #[test]
    fn a_berry_beside_a_leaf_keeps_its_own_light_through() {
        // Means of a leaf and berry sheet: colour, and the light the original lets through.
        let leaf = ([0.045f32, 0.066, 0.013], [0.109f32, 0.169, 0.010]);
        let berry = ([0.174f32, 0.039, 0.021], [0.017f32, 0.007, 0.007]);
        let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        // As `bake_surface.wgsl` writes them.
        let of = |(albedo, own): ([f32; 3], [f32; 3])| {
            let transmission = luma(own) / luma(albedo);
            Texel {
                albedo,
                transmission,
                through_shift: std::array::from_fn(|i| own[i] - albedo[i] * transmission),
                directional: transmission,
                coverage: 1.0,
                ..Texel::empty()
            }
        };
        let plan = plan_2x2();
        let traced: Vec<Texel> = (0..plan.texels())
            .map(|i| of(if i % 8 == 0 { berry } else { leaf }))
            .collect();
        let mut sheet = plan.sheet();
        plan.place(&mut sheet, 0, &traced);
        let through = plan.finish(sheet).desc.light_through;
        assert!((through.directional() - 1.0).abs() < 1e-3);
        let drawn = |(albedo, own): ([f32; 3], [f32; 3])| -> [f32; 3] {
            let amount = luma(own) / luma(albedo);
            std::array::from_fn(|i| albedo[i] * amount * through.tint()[i])
        };
        for (got, want) in drawn(leaf).iter().zip(leaf.1) {
            assert!(
                (got - want).abs() < 0.1 * want + 0.002,
                "leaf {:?}",
                drawn(leaf)
            );
        }
        // One share for the sheet let 0.33 of the red through the berry.
        assert!(drawn(berry)[0] < 0.05, "berry {:?}", drawn(berry));

        // Materials that say nothing: the atlas says nothing.
        let mut sheet = plan.sheet();
        let plain = Texel {
            through_shift: [0.0; 3],
            directional: 0.0,
            ..of(leaf)
        };
        plan.place(&mut sheet, 0, &vec![plain; plan.texels()]);
        assert_eq!(
            plan.finish(sheet).desc.light_through,
            LightThrough::default()
        );
    }

    /// A sheet whose covered texels glow gets an emission layer over its
    /// largest radiance, mipped with the rest; one that does not gets none.
    #[test]
    fn only_a_glowing_sheet_has_an_emission_layer() {
        let plan = plan_2x2();
        let mut traced = vec![texel(0.0, 0.0); plan.texels()];
        traced[0] = texel(0.5, 1.0);
        let dark = {
            let mut sheet = plan.sheet();
            plan.place(&mut sheet, 0, &traced);
            plan.finish(sheet)
        };
        assert_eq!(dark.desc.emissive, 0.0);
        assert_eq!(dark.levels[0][MAP_COLOUR].len(), 64);

        traced[0].emissive = [4.0, 1.0, 0.0];
        let mut sheet = plan.sheet();
        plan.place(&mut sheet, 0, &traced);
        let atlas = plan.finish(sheet);
        assert_eq!(atlas.desc.emissive, 4.0);
        assert_eq!(atlas.levels[0][MAP_COLOUR].len(), 128);
        assert_eq!(atlas.levels[1][MAP_COLOUR].len(), 32);
        assert_eq!(atlas.levels[0][MAP_DEPTH].len(), 64);
        // sqrt(1), sqrt(1/4), 0 of the scale; the colour layer is as without it.
        assert_eq!(atlas.levels[0][MAP_COLOUR][64], [255, 128, 0, 255]);
        assert_eq!(atlas.levels[1][MAP_COLOUR][16], [255, 128, 0, 255]);
        assert_eq!(
            atlas.levels[0][MAP_COLOUR][..64],
            dark.levels[0][MAP_COLOUR][..]
        );
    }

    /// Finishing in place keeps level 1 the coverage-weighted mean of the
    /// covered texels only: spreading edges into empty texels changes nothing.
    #[test]
    fn spread_texels_do_not_reach_the_mips() {
        let plan = plan_2x2();
        let mut sheet = plan.sheet();
        // One covered texel in view 0's top-left 2x2 block, the rest empty.
        let mut traced = vec![texel(0.0, 0.0); plan.texels()];
        traced[0] = texel(0.5, 1.0);
        plan.place(&mut sheet, 0, &traced);
        let atlas = plan.finish(sheet);
        // Level 1 texel (0, 0): only the covered child, at a quarter coverage.
        let depth = atlas.levels[1][MAP_DEPTH][0];
        assert_eq!(depth[0], unorm(0.5 * 0.5 + 0.5));
        assert_eq!(depth[1], unorm(0.25).max(1));
        // Its neighbour block got spread texels at level 0 but stays empty at level 1.
        let next = atlas.levels[1][MAP_DEPTH][1];
        assert_eq!(next[1], 0);
    }
}

#[cfg(test)]
mod square_tests {
    use super::*;

    #[test]
    fn a_texel_size_scales_the_frame_with_the_mesh_and_is_capped() {
        let by_texel = BakeOptions {
            texel: 0.055,
            ..Default::default()
        };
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
        assert_eq!(
            square_side(
                &BakeOptions {
                    resolution: 100,
                    ..fixed
                },
                1.0
            ),
            128
        );
    }
}
