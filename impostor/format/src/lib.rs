//! Mesh impostor atlas: the view mapping, the frame layout and the stored
//! maps (`docs/public/docs/engine-dev/geometry/mesh-impostors.md`).
//!
//! An atlas is a `grid` x `grid` sheet of orthographic views of one mesh. View
//! `(i, j)` looks along `-frame_dir`, where the directions sit at the vertices
//! of a hemi-octahedral (rooted assets) or octahedral grid. Every frame is the
//! square view of the mesh's bounding sphere cropped about its centre to what
//! the mesh can cover in any view.
//!
//! The view mapping and the crop follow SmartImposter
//! (<https://github.com/SamG-Coder/SmartImposter>), MIT License,
//! Copyright (c) 2026 SamG-Coder.

mod file;
mod map;

pub use file::{
    decode, decode_header, encode, encode_header, has_magic, DecodeError, Identity, FORMAT_VERSION,
    HEAD_BYTES, MAGIC_BLOCKS, MAGIC_RAW,
};
pub use map::{frame_basis, frame_dir, oct_decode, oct_encode, pick_frames, ViewMapping};

use glam::Vec3;

/// Number of stored maps, each RGBA8.
pub const MAPS: usize = 4;
/// `sqrt(albedo)` in rgb, ambient occlusion in a. An atlas of a mesh that
/// glows ([`ImpostorDesc::emissive`]) has a second layer of this map, after
/// the first: `sqrt(emission / emissive)` in rgb. Other atlases hold none.
pub const MAP_COLOUR: usize = 0;
/// r: depth along the view in `-1..1` of the radius, g: coverage.
pub const MAP_DEPTH: usize = 1;
/// Octahedral object-space normal in rg.
pub const MAP_NORMAL: usize = 2;
/// r: normal spread (length of the averaged normal), g: roughness,
/// b: metallic, a: transmission over [`TRANSMISSION_SCALE`].
pub const MAP_SURFACE: usize = 3;
/// What the surface map's alpha is the transmission over: a leaf lets through up to several times its colour
/// (the materials' largest share), so the stored 0 to 1 spans 0 to this.
pub const TRANSMISSION_SCALE: f32 = 8.0;

/// What the light an atlas's surfaces let through has beyond each texel's colour times its transmission, for an
/// atlas whose materials give that light a colour of its own or a direction: a tint, and the share that follows the
/// light's direction. One for the atlas; the amount is each texel's. Packed as the shaders read it
/// (`impostor_light_through` of `//!use mesh_impostor_mean`): 0 is the plain light through, white and even.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LightThrough(u32);

/// The largest tint a channel holds.
const TINT_MAX: f32 = 4.0;

impl LightThrough {
    /// `tint` to [`TINT_MAX`] a channel, `directional` 0 to 1, each to the nearest step it is stored in.
    pub fn new(tint: [f32; 3], directional: f32) -> Self {
        let step = |v: f32, most: f32, least: f32| (v * most + 0.5).clamp(least, most) as u32;
        // Never 0 in a channel, so that no value packs to the plain one; a tint of 1 is exact.
        let [r, g, b] = tint.map(|c| step((c.max(0.0) / TINT_MAX).sqrt(), 254.0, 1.0));
        Self(step(directional, 127.0, 0.0) | r << 7 | g << 15 | b << 23)
    }

    pub fn bits(self) -> u32 {
        self.0
    }

    pub fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    pub fn tint(self) -> [f32; 3] {
        if self.0 == 0 {
            return [1.0; 3];
        }
        [7, 15, 23].map(|at| (((self.0 >> at) & 255) as f32 / 254.0).powi(2) * TINT_MAX)
    }

    pub fn directional(self) -> f32 {
        (self.0 & 127) as f32 / 127.0
    }
}

/// The shape of an atlas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpostorDesc {
    pub mapping: ViewMapping,
    /// Views per side.
    pub grid: u32,
    /// Texels of one frame, across and up.
    pub frame: [u32; 2],
    /// Texels of the uncropped square frame.
    pub square: u32,
    pub mips: u32,
    /// Bounding sphere in mesh space.
    pub center: Vec3,
    pub radius: f32,
    /// Mesh bounds, which the drawn proxy and the march are clipped to.
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    /// The largest radiance the mesh gives off (a component of it), which the
    /// emission layer is stored over; 0 for a mesh that gives off none, whose
    /// atlas has no such layer.
    pub emissive: f32,
    /// The hue and the direction of the light its surfaces let through.
    pub light_through: LightThrough,
}

impl ImpostorDesc {
    /// The layers of map `map`: 2 for the colour map of an atlas with an
    /// emission layer, else 1.
    pub fn map_layers(&self, map: usize) -> u32 {
        if map == MAP_COLOUR && self.emissive > 0.0 {
            2
        } else {
            1
        }
    }

    /// Texels of map `map` of level `level`, every layer.
    pub fn map_texels(&self, level: u32, map: usize) -> usize {
        self.level_texels(level) * self.map_layers(map) as usize
    }

    /// Half the width and height of a frame in mesh units.
    pub fn half_extent(&self) -> [f32; 2] {
        let texel = 2.0 * self.radius / self.square as f32;
        [
            0.5 * self.frame[0] as f32 * texel,
            0.5 * self.frame[1] as f32 * texel,
        ]
    }

    /// Texels of a whole atlas level.
    pub fn level_size(&self, level: u32) -> [u32; 2] {
        [
            (self.grid * self.frame[0]) >> level,
            (self.grid * self.frame[1]) >> level,
        ]
    }

    pub fn level_texels(&self, level: u32) -> usize {
        let [w, h] = self.level_size(level);
        w as usize * h as usize
    }
}

/// Mip levels of frames `frame` texels: every level stays a multiple of four
/// (block compression) and at least eight texels.
pub fn mip_count(frame: u32) -> u32 {
    let mut mips = 1;
    while (frame >> mips) >= 8 && (frame >> mips).is_multiple_of(4) {
        mips += 1;
    }
    mips
}

/// A frame side that holds `reach` texels either side of the centre of a
/// `square` frame with `mips` levels: whole blocks of the coarsest level, with
/// a margin of one of its texels.
pub fn cropped_side(square: u32, mips: u32, reach: f32) -> u32 {
    let step = 4 << (mips - 1);
    let margin = (1 << (mips - 1)) as f32 + 1.0;
    let want = (2.0 * (reach + margin)).ceil() as u32;
    let mut side = (want.div_ceil(step).max(2) * step).min(square);
    // The crop, half the difference, is a whole step too.
    if !(square - side).is_multiple_of(2 * step) {
        side += step;
    }
    side.min(square)
}

/// A baked atlas: `levels[level][map]` holds `desc.map_texels(level, map)`
/// RGBA8 texels, layer by layer, rows going up the frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Impostor {
    pub desc: ImpostorDesc,
    pub levels: Vec<[Vec<[u8; 4]>; MAPS]>,
}

impl Impostor {
    pub fn bytes(&self) -> usize {
        self.levels
            .iter()
            .flat_map(|maps| maps.iter())
            .map(|map| map.len() * 4)
            .sum()
    }
}

/// Where a view of an atlas has anything: the frame coordinates (0..1 across
/// and up) of its covered texels at level 0, and the range of their depths
/// (radii along the view). A march only needs the part of its ray inside
/// this box, padded by the texels a coarser level's filter spreads and the
/// shell behind the surface. Every coarser level is a coverage-weighted
/// average of level 0 and empty texels are dilated from covered ones, so no
/// level holds a depth outside the range. An empty view has `min > max`.
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct FrameBounds {
    pub uv_min: [f32; 2],
    pub uv_max: [f32; 2],
    pub depth_min: f32,
    pub depth_max: f32,
    pub _pad: [f32; 2],
}

impl FrameBounds {
    pub const EMPTY: Self = Self {
        uv_min: [1.0, 1.0],
        uv_max: [0.0, 0.0],
        depth_min: 1.0,
        depth_max: -1.0,
        _pad: [0.0; 2],
    };

    pub fn is_empty(&self) -> bool {
        self.uv_min[0] > self.uv_max[0]
    }
}

/// [`FrameBounds`] of every view of `impostor`, view `cell[1] * grid +
/// cell[0]` at that index.
pub fn frame_bounds(impostor: &Impostor) -> Vec<FrameBounds> {
    let d = &impostor.desc;
    let views = (d.grid * d.grid) as usize;
    let mut bounds = vec![FrameBounds::EMPTY; views];
    let Some(level) = impostor.levels.first() else {
        return bounds;
    };
    let [fw, fh] = d.frame;
    let width = (d.grid * fw) as usize;
    for (n, texel) in level[MAP_DEPTH].iter().enumerate() {
        if texel[1] == 0 {
            continue;
        }
        let (x, y) = ((n % width) as u32, (n / width) as u32);
        let b = &mut bounds[((y / fh) * d.grid + x / fw) as usize];
        let (lx, ly) = ((x % fw) as f32, (y % fh) as f32);
        let depth = texel[0] as f32 / 255.0 * 2.0 - 1.0;
        b.uv_min = [
            b.uv_min[0].min(lx / fw as f32),
            b.uv_min[1].min(ly / fh as f32),
        ];
        b.uv_max = [
            b.uv_max[0].max((lx + 1.0) / fw as f32),
            b.uv_max[1].max((ly + 1.0) / fh as f32),
        ];
        b.depth_min = b.depth_min.min(depth);
        b.depth_max = b.depth_max.max(depth);
    }
    bounds
}

#[cfg(test)]
mod bounds_tests {
    use super::*;

    #[test]
    fn a_view_s_bounds_hold_its_covered_texels_and_an_empty_view_is_empty() {
        let desc = ImpostorDesc {
            mapping: ViewMapping::Hemisphere,
            grid: 2,
            frame: [8, 8],
            square: 8,
            mips: 1,
            center: Vec3::ZERO,
            radius: 1.0,
            bounds_min: Vec3::splat(-1.0),
            bounds_max: Vec3::splat(1.0),
            emissive: 0.0,
            light_through: Default::default(),
        };
        let mut depth = vec![[128u8, 0, 0, 0]; desc.level_texels(0)];
        // View (1, 0): texels (2..4, 5) covered at depths 0 and 255.
        let width = 16;
        depth[5 * width + 8 + 2] = [0, 255, 0, 0];
        depth[5 * width + 8 + 3] = [255, 10, 0, 0];
        let maps = [
            vec![[0; 4]; 256],
            depth,
            vec![[0; 4]; 256],
            vec![[0; 4]; 256],
        ];
        let bounds = frame_bounds(&Impostor {
            desc,
            levels: vec![maps],
        });
        assert!(bounds[0].is_empty() && bounds[2].is_empty() && bounds[3].is_empty());
        let b = bounds[1];
        assert_eq!(
            (b.uv_min, b.uv_max),
            ([2.0 / 8.0, 5.0 / 8.0], [4.0 / 8.0, 6.0 / 8.0])
        );
        assert_eq!((b.depth_min, b.depth_max), (-1.0, 1.0));
    }
}
