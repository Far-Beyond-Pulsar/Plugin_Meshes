//! An atlas's texels as they go to the GPU ([`AtlasTexels`]): each map in its
//! own texel format, raw RGBA8 or 4 x 4 blocks, from its own first level.
//!
//! A bake and an atlas file hold RGBA8 ([`Impostor`]); the host block
//! compresses them for a device that samples BC (`meshes_component`, with the
//! engine's one encoder) into 4 bytes a texel at level 0 against 16: colour
//! and material BC7, depth with coverage and the normal BC5, and the material
//! map one level coarser (a quarter of the texels). That is SmartImposter's
//! 3.25 bytes a texel, without padding every atlas to the largest.

use helio_impostor_format::{frame_bounds, FrameBounds, Impostor, ImpostorDesc, MAPS, MAP_SURFACE};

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

/// The most texels a side of a frame the coarse levels keep: what an atlas
/// that is not wanted, or does not fit the memory budget, still holds.
pub const COARSE_SQUARE: u32 = 64;

/// The finest level of the always-resident coarse tier of an atlas of `desc`:
/// the levels before it can be left off ([`AtlasTexels::from_level`]). Only as
/// far as the frame and square divide exactly, so the atlas without them has
/// the same geometry.
pub fn coarsest_base(desc: &ImpostorDesc) -> u32 {
    let mut base = 0;
    while base + 1 < desc.mips
        && (desc.square >> base) > COARSE_SQUARE
        && [desc.square, desc.frame[0], desc.frame[1]]
            .iter()
            .all(|side| side % (2 << base) == 0)
    {
        base += 1;
    }
    base
}

/// An atlas's maps as uploaded ([`crate::AtlasGpu`]).
#[derive(Clone, Debug, PartialEq)]
pub struct AtlasTexels {
    pub desc: ImpostorDesc,
    pub maps: [AtlasMap; MAPS],
    /// Where each view has anything ([`frame_bounds`]): the march skips the
    /// rest of its box.
    pub bounds: Vec<FrameBounds>,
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

    /// The atlas without its `base` finest levels: the same views and
    /// geometry at a lower resolution, so nothing that reads it knows. `base`
    /// is at most [`coarsest_base`].
    pub fn from_level(&self, base: u32) -> Self {
        let base = base.min(coarsest_base(&self.desc));
        if base == 0 {
            return self.clone();
        }
        Self {
            desc: Self::desc_from(&self.desc, base),
            // In frame uv, so they hold for any level.
            bounds: self.bounds.clone(),
            maps: self.maps.each_ref().map(|map| AtlasMap {
                format: map.format,
                first_level: map.first_level.saturating_sub(base),
                levels: map
                    .levels
                    .iter()
                    .skip(base.saturating_sub(map.first_level) as usize)
                    .cloned()
                    .collect(),
            }),
        }
    }

    /// The shape of [`Self::from_level`] without making it.
    pub fn desc_from(desc: &ImpostorDesc, base: u32) -> ImpostorDesc {
        let base = base.min(coarsest_base(desc));
        ImpostorDesc {
            frame: desc.frame.map(|side| side >> base),
            square: desc.square >> base,
            mips: desc.mips - base,
            ..*desc
        }
    }

    /// Bytes of [`Self::from_level`] without making it.
    pub fn bytes_from(&self, base: u32) -> u64 {
        let base = base.min(coarsest_base(&self.desc));
        self.maps
            .iter()
            .flat_map(|map| {
                map.levels
                    .iter()
                    .skip(base.saturating_sub(map.first_level) as usize)
            })
            .map(|level| level.len() as u64)
            .sum()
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
                    return Err(format!(
                        "map {index} level {level}: {w} x {h} is not whole blocks"
                    ));
                }
                let want = u64::from(w / b)
                    * u64::from(h / b)
                    * u64::from(map.format.unit_bytes())
                    * u64::from(self.desc.map_layers(index));
                let have = map.levels[(level - map.first_level) as usize].len() as u64;
                if want != have {
                    return Err(format!(
                        "map {index} level {level}: {have} bytes, {want} expected"
                    ));
                }
            }
        }
        Ok(())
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
            emissive: 0.0,
            light_through: Default::default(),
        };
        Impostor {
            desc,
            levels: (0..mips)
                .map(|l| {
                    std::array::from_fn(|m| vec![[m as u8, l as u8, 7, 9]; desc.level_texels(l)])
                })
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
    fn leaving_off_fine_levels_keeps_the_geometry_and_the_coarse_texels() {
        let t = AtlasTexels::raw(&impostor(256, 4));
        assert_eq!(coarsest_base(&t.desc), 2, "down to 64 texels a frame");
        let coarse = t.from_level(2);
        assert_eq!(coarse.desc.square, 64);
        assert_eq!(coarse.desc.frame, [64, 64]);
        assert_eq!(coarse.desc.mips, 2);
        assert_eq!(coarse.desc.half_extent(), t.desc.half_extent());
        coarse.validate().unwrap();
        for map in 0..MAPS {
            assert_eq!(coarse.maps[map].levels, t.maps[map].levels[2..]);
        }
        assert_eq!(coarse.bytes(), t.bytes_from(2));
        assert_eq!(t.bytes_from(0), t.bytes());
        assert!(t.bytes_from(2) * 8 < t.bytes());
        assert_eq!(
            t.from_level(9),
            coarse,
            "never coarser than the coarse tier"
        );
    }

    #[test]
    fn a_compressed_atlas_left_off_a_level_keeps_the_material_map_whole() {
        let mut t = AtlasTexels::raw(&impostor(256, 4));
        // As the host compresses it: the material map starts a level down.
        t.maps[MAP_SURFACE].first_level = 1;
        t.maps[MAP_SURFACE].levels.remove(0);
        let coarse = t.from_level(1);
        assert_eq!(coarse.surface_level(), 0);
        assert_eq!(coarse.maps[MAP_SURFACE].levels, t.maps[MAP_SURFACE].levels);
        coarse.validate().unwrap();
        assert_eq!(coarse.bytes(), t.bytes_from(1));
    }

    #[test]
    fn a_frame_that_does_not_divide_keeps_its_levels() {
        let mut desc = impostor(256, 4).desc;
        desc.frame = [255, 256];
        assert_eq!(coarsest_base(&desc), 0);
        desc.mips = 1;
        desc.frame = [256, 256];
        assert_eq!(coarsest_base(&desc), 0);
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
