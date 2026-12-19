//! An atlas's texels as they go to the GPU ([`AtlasTexels`]): each map in its
//! own texel format, raw RGBA8 or 4 x 4 blocks, from its own first level.
//!
//! A bake and an atlas file hold RGBA8 ([`Impostor`]); the host block
//! compresses them for a device that samples BC (`meshes_component`, with the
//! engine's one encoder) into 4 bytes a texel at level 0 against 16: colour
//! and material BC7, depth with coverage and the normal BC5, and the material
//! map one level coarser (a quarter of the texels). That is SmartImposter's
//! 3.25 bytes a texel, without padding every atlas to the largest.

use helio_impostor_format::{
    frame_bounds, CoarseDepth, DepthTexel, FrameBounds, Impostor, ImpostorDesc, MAPS, MAP_DEPTH, MAP_SURFACE,
};

/// How a map's texels are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TexelFormat {
    Rgba8,
    /// Four channels in 16-byte blocks of 4 x 4 texels.
    Bc7,
    /// Red and green in 16-byte blocks of 4 x 4 texels.
    Bc5,
}

impl TexelFormat {
    pub fn wgpu(self) -> wgpu::TextureFormat {
        match self {
            TexelFormat::Rgba8 => wgpu::TextureFormat::Rgba8Unorm,
            TexelFormat::Bc7 => wgpu::TextureFormat::Bc7RgbaUnorm,
            TexelFormat::Bc5 => wgpu::TextureFormat::Bc5RgUnorm,
        }
    }

    /// Texels a side of the unit a row of the copy is made of.
    pub fn block(self) -> u32 {
        match self {
            TexelFormat::Rgba8 => 1,
            TexelFormat::Bc7 | TexelFormat::Bc5 => 4,
        }
    }

    /// Bytes of one unit (a texel or a block).
    pub fn unit_bytes(self) -> u32 {
        match self {
            TexelFormat::Rgba8 => 4,
            TexelFormat::Bc7 | TexelFormat::Bc5 => 16,
        }
    }

    pub fn is_block_compressed(self) -> bool {
        self != TexelFormat::Rgba8
    }
}

/// One map: `levels[i]` is level `first_level + i` of the atlas, tightly
/// packed rows of units, rows going up the frame.
#[derive(Clone, Debug, PartialEq)]
pub struct AtlasMap {
    pub format: TexelFormat,
    pub first_level: u32,
    pub levels: Vec<Vec<u8>>,
}

/// An atlas's maps as uploaded ([`crate::AtlasGpu`]).
#[derive(Clone, Debug, PartialEq)]
pub struct AtlasTexels {
    pub desc: ImpostorDesc,
    pub maps: [AtlasMap; MAPS],
    /// Where each view has anything ([`frame_bounds`]): the march skips the
    /// rest of its box.
    pub bounds: Vec<FrameBounds>,
    /// The march's skip grids ([`Self::coarse_depth`]); `None`: the march
    /// reads every sample.
    pub coarse: Option<CoarseDepth>,
}

/// The level a map starts at when the atlas is block compressed: the
/// material map is kept one level coarser, unless the atlas has a single
/// level.
pub fn compressed_first_level(map: usize, mips: u32) -> u32 {
    u32::from(map == MAP_SURFACE && mips > 1)
}

impl AtlasTexels {
    /// `impostor` as it is: RGBA8, every level of every map.
    pub fn raw(impostor: &Impostor) -> Self {
        let levels = (impostor.levels.len() as u32).min(impostor.desc.mips) as usize;
        Self {
            desc: impostor.desc,
            bounds: frame_bounds(impostor),
            coarse: None,
            maps: std::array::from_fn(|map| AtlasMap {
                format: TexelFormat::Rgba8,
                first_level: 0,
                levels: impostor.levels[..levels]
                    .iter()
                    .map(|maps| bytemuck::cast_slice(&maps[map]).to_vec())
                    .collect(),
            }),
        }
    }

    /// The march's skip grids of these texels ([`CoarseDepth`]), made from the
    /// depth map as it is stored here, so from what a device decodes: a
    /// block's texels are given as the whole numbers of 255 around their
    /// exact palette values. `None` when the depth map is neither RGBA8 nor
    /// BC5 or has no level.
    pub fn coarse_depth(&self) -> Option<CoarseDepth> {
        let map = &self.maps[MAP_DEPTH];
        let levels = self.levels();
        if map.format == TexelFormat::Bc7 || map.first_level != 0 || levels == 0 {
            return None;
        }
        let desc = self.desc;
        let mut ranges = [(0u8, 0u8); 16];
        let mut covers = [(0u8, 0u8); 16];
        Some(CoarseDepth::build(&desc, levels, |level, cell, out| {
            let bytes = &map.levels[level as usize];
            let width = desc.level_size(level)[0] as usize;
            let (fw, fh) = ((desc.frame[0] >> level) as usize, (desc.frame[1] >> level) as usize);
            let (x0, y0) = (cell[0] as usize * fw, cell[1] as usize * fh);
            if map.format == TexelFormat::Rgba8 {
                for y in y0..y0 + fh {
                    let row = &bytes[(y * width + x0) * 4..(y * width + x0 + fw) * 4];
                    out.extend(row.chunks_exact(4).map(|t| DepthTexel::new(t[0], t[0], t[1])));
                }
                return;
            }
            out.resize(fw * fh, DepthTexel::default());
            let blocks_wide = width.div_ceil(4);
            for by in y0 / 4..(y0 + fh).div_ceil(4) {
                for bx in x0 / 4..(x0 + fw).div_ceil(4) {
                    let block = &bytes[(by * blocks_wide + bx) * 16..][..16];
                    bc4_ranges(&block[..8], &mut ranges);
                    bc4_ranges(&block[8..], &mut covers);
                    for (t, (depth, cover)) in ranges.iter().zip(&covers).enumerate() {
                        let (x, y) = (bx * 4 + t % 4, by * 4 + t / 4);
                        if (x0..x0 + fw).contains(&x) && (y0..y0 + fh).contains(&y) {
                            out[(y - y0) * fw + (x - x0)] = DepthTexel::new(depth.0, depth.1, cover.1);
                        }
                    }
                }
            }
        }))
    }

    /// These texels with their skip grids ([`Self::coarse_depth`]).
    pub fn with_coarse(mut self) -> Self {
        self.coarse = self.coarse_depth();
        self
    }

    /// Bytes of every map's levels.
    pub fn bytes(&self) -> u64 {
        self.maps
            .iter()
            .flat_map(|map| map.levels.iter())
            .map(|level| level.len() as u64)
            .sum()
    }

    /// Levels the atlas draws with: every map has them from its first level.
    pub fn levels(&self) -> u32 {
        self.maps
            .iter()
            .map(|map| map.first_level + map.levels.len() as u32)
            .min()
            .unwrap_or(0)
            .min(self.desc.mips)
    }

    /// The level the material map starts at (`ImpostorDesc::surface_level` of
    /// the shader).
    pub fn surface_level(&self) -> u32 {
        self.maps[MAP_SURFACE].first_level
    }

    /// Whether every map's level sizes are whole units and its byte counts
    /// what its format needs: a check before anything goes to a device.
    pub fn validate(&self) -> Result<(), String> {
        let levels = self.levels();
        for (index, map) in self.maps.iter().enumerate() {
            for level in map.first_level..levels {
                let [w, h] = self.desc.level_size(level);
                let b = map.format.block();
                if w % b != 0 || h % b != 0 {
                    return Err(format!("map {index} level {level}: {w} x {h} is not whole blocks"));
                }
                let want = u64::from(w / b) * u64::from(h / b) * u64::from(map.format.unit_bytes());
                let have = map.levels[(level - map.first_level) as usize].len() as u64;
                if want != have {
                    return Err(format!("map {index} level {level}: {have} bytes, {want} expected"));
                }
            }
        }
        Ok(())
    }
}

/// The texels of one channel's 8-byte block (BC4, each half of a BC5 block),
/// rows going up, each as the whole numbers of 255 at and around its exact
/// value: two endpoints and the six (first above second) or four blends
/// between them, with 0 and 255 after the four.
fn bc4_ranges(block: &[u8], out: &mut [(u8, u8); 16]) {
    let (a, b) = (u32::from(block[0]), u32::from(block[1]));
    let mut bits = 0u64;
    for (i, byte) in block[2..8].iter().enumerate() {
        bits |= u64::from(*byte) << (8 * i);
    }
    for (i, texel) in out.iter_mut().enumerate() {
        let code = ((bits >> (3 * i)) & 7) as u32;
        let (numerator, denominator) = match code {
            0 => (a, 1),
            1 => (b, 1),
            _ if a > b => ((8 - code) * a + (code - 1) * b, 7),
            6 => (0, 1),
            7 => (255, 1),
            _ => ((6 - code) * a + (code - 1) * b, 5),
        };
        *texel = ((numerator / denominator) as u8, numerator.div_ceil(denominator) as u8);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use helio_impostor_format::ViewMapping;

    pub(crate) fn impostor(frame: u32, mips: u32) -> Impostor {
        let desc = ImpostorDesc {
            mapping: ViewMapping::Hemisphere,
            grid: 2,
            frame: [frame, frame],
            square: frame,
            mips,
            center: Vec3::ZERO,
            radius: 1.0,
            bounds_min: Vec3::splat(-1.0),
            bounds_max: Vec3::splat(1.0),
        };
        Impostor {
            desc,
            levels: (0..mips)
                .map(|l| std::array::from_fn(|m| vec![[m as u8, l as u8, 7, 9]; desc.level_texels(l)]))
                .collect(),
        }
    }

    #[test]
    fn raw_texels_are_the_impostor_s_bytes_and_valid() {
        let i = impostor(16, 2);
        let t = AtlasTexels::raw(&i);
        assert_eq!(t.bytes(), i.bytes() as u64);
        assert_eq!(t.levels(), 2);
        assert_eq!(t.surface_level(), 0);
        t.validate().unwrap();
    }

    #[test]
    fn a_wrong_length_or_a_partial_block_is_refused() {
        let mut t = AtlasTexels::raw(&impostor(16, 2));
        t.maps[0].format = TexelFormat::Bc7;
        assert!(t.validate().is_err());
        let mut t = AtlasTexels::raw(&impostor(16, 2));
        t.maps[1].levels[1].pop();
        assert!(t.validate().is_err());
    }

    #[test]
    fn only_the_material_map_starts_a_level_down_and_never_on_a_single_level() {
        assert_eq!(compressed_first_level(MAP_SURFACE, 6), 1);
        assert_eq!(compressed_first_level(MAP_SURFACE, 1), 0);
        for map in 0..MAPS {
            if map != MAP_SURFACE {
                assert_eq!(compressed_first_level(map, 6), 0);
            }
        }
    }
}
