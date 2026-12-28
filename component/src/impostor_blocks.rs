//! An atlas stored as the block-compressed maps a renderer uploads.
//!
//! The stored RGBA8 form (`helio_impostor_format::encode`) is 192 MiB for an atlas that is 39 MiB
//! on the GPU, and loading it meant decoding it to a second 192 MiB, BC-encoding every map and
//! concatenating the strips: about half a gigabyte of heap and seconds of CPU a load, repeated for
//! every renderer built. This form is the header of the raw one (its own magic) followed by what
//! `gpu_texels` makes, so a load is one read and the upload. The BC encoding happens once, when the
//! atlas is baked or when an old RGBA8 file is first loaded (`Store::save_blocks`).
//!
//! ```text
//! header        helio_impostor_format::encode_header(.., MAGIC_BLOCKS)
//! u32           BLOCKS_VERSION
//! per map (x MAPS)   u32 format (0 RGBA8, 1 BC7, 2 BC5), u32 first level, u32 levels,
//!                    per level: u64 bytes, the bytes
//! u32           views with bounds, then that many FrameBounds
//! ```

use helio_impostor_format::{
    FrameBounds, Identity, MAGIC_BLOCKS, MAPS, decode_header, encode_header, has_magic,
};
use helio_pass_impostor::{AtlasMap, AtlasTexels, TexelFormat};

/// Bumps whenever the layout after the header changes.
const BLOCKS_VERSION: u32 = 1;

/// Whether `bytes` are an atlas in this form.
pub(crate) fn is_blocks(bytes: &[u8]) -> bool {
    has_magic(bytes, MAGIC_BLOCKS)
}

fn code(format: TexelFormat) -> u32 {
    match format {
        TexelFormat::Rgba8 => 0,
        TexelFormat::Bc7 => 1,
        TexelFormat::Bc5 => 2,
    }
}

fn format_of(code: u32) -> Option<TexelFormat> {
    Some(match code {
        0 => TexelFormat::Rgba8,
        1 => TexelFormat::Bc7,
        2 => TexelFormat::Bc5,
        _ => return None,
    })
}

/// Bytes a level of `width` x `height` texels takes in `format`.
fn level_bytes(format: TexelFormat, width: u32, height: u32) -> u64 {
    match format {
        TexelFormat::Rgba8 => u64::from(width) * u64::from(height) * 4,
        TexelFormat::Bc7 | TexelFormat::Bc5 => {
            u64::from(width.div_ceil(4)) * u64::from(height.div_ceil(4)) * 16
        }
    }
}

/// The texels of `rect` (left, bottom, width, height) of the first layer of `map.levels[index]`, a level of
/// `size` texels and `layers` layers, as RGBA8 (a BC5 map has red and green; the rest are zero). `None` when
/// the level's bytes are not that size or the rectangle leaves it.
pub(crate) fn decode_texels(
    map: &AtlasMap,
    index: usize,
    size: [u32; 2],
    layers: u32,
    rect: [u32; 4],
) -> Option<Vec<[u8; 4]>> {
    let bytes = map.levels.get(index)?;
    let [w, h] = size;
    let [left, bottom, across, up] = rect;
    if bytes.len() as u64 != level_bytes(map.format, w, h) * u64::from(layers)
        || left.checked_add(across)? > w
        || bottom.checked_add(up)? > h
    {
        return None;
    }
    let mut out = vec![[0u8; 4]; across as usize * up as usize];
    let (w, left, bottom, across, up) = (
        w as usize,
        left as usize,
        bottom as usize,
        across as usize,
        up as usize,
    );
    if map.format == TexelFormat::Rgba8 {
        for (y, row) in out.chunks_exact_mut(across.max(1)).enumerate() {
            let at = ((bottom + y) * w + left) * 4;
            row.copy_from_slice(bytemuck::cast_slice(&bytes[at..at + across * 4]));
        }
        return Some(out);
    }
    for by in bottom / 4..(bottom + up).div_ceil(4) {
        for bx in left / 4..(left + across).div_ceil(4) {
            let block = &bytes[(by * w.div_ceil(4) + bx) * 16..][..16];
            let mut texels = [0u8; 64];
            if map.format == TexelFormat::Bc5 {
                let mut rg = [0u8; 32];
                bcdec_rs::bc5(block, &mut rg, 8, false);
                for (texel, rg) in texels.chunks_exact_mut(4).zip(rg.chunks_exact(2)) {
                    texel[..2].copy_from_slice(rg);
                }
            } else {
                bcdec_rs::bc7(block, &mut texels, 16);
            }
            for (i, texel) in texels.chunks_exact(4).enumerate() {
                let (x, y) = (bx * 4 + i % 4, by * 4 + i / 4);
                if (left..left + across).contains(&x) && (bottom..bottom + up).contains(&y) {
                    out[(y - bottom) * across + x - left].copy_from_slice(texel);
                }
            }
        }
    }
    Some(out)
}

/// `texels` with what it was baked for.
pub(crate) fn encode_blocks(texels: &AtlasTexels, identity: Identity) -> Vec<u8> {
    let mut out = encode_header(&texels.desc, identity, MAGIC_BLOCKS);
    out.reserve(texels.bytes() as usize + 256);
    out.extend_from_slice(&BLOCKS_VERSION.to_le_bytes());
    for map in &texels.maps {
        for word in [code(map.format), map.first_level, map.levels.len() as u32] {
            out.extend_from_slice(&word.to_le_bytes());
        }
        for level in &map.levels {
            out.extend_from_slice(&(level.len() as u64).to_le_bytes());
            out.extend_from_slice(level);
        }
    }
    out.extend_from_slice(&(texels.bounds.len() as u32).to_le_bytes());
    out.extend_from_slice(bytemuck::cast_slice(&texels.bounds));
    out
}

/// Reads `bytes` from the front, refusing what runs past the end.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.0.len() < n {
            return Err("the atlas file is cut short".into());
        }
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        Ok(head)
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("4 bytes"),
        ))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }
}

/// The atlas as a renderer uploads it, and what it was baked for. Every level's size is checked
/// against the shape, so a damaged file is refused here and not by the GPU.
pub(crate) fn decode_blocks(bytes: &[u8]) -> Result<(AtlasTexels, Identity), String> {
    let (desc, identity) = decode_header(bytes, MAGIC_BLOCKS).map_err(|e| e.to_string())?;
    let mut at = Reader(&bytes[helio_impostor_format::HEAD_BYTES..]);
    let version = at.u32()?;
    if version != BLOCKS_VERSION {
        return Err(format!("block atlas version {version}"));
    }
    let mut maps = Vec::with_capacity(MAPS);
    for index in 0..MAPS {
        let format = format_of(at.u32()?).ok_or("an unknown texel format")?;
        let first_level = at.u32()?;
        let count = at.u32()?;
        if first_level >= desc.mips || first_level + count > desc.mips {
            return Err("the atlas's levels do not fit its shape".into());
        }
        let mut levels = Vec::with_capacity(count as usize);
        for level in 0..count {
            let [width, height] = desc.level_size(first_level + level);
            let len = at.u64()?;
            if len != level_bytes(format, width, height) * u64::from(desc.map_layers(index)) {
                return Err("a level of the atlas is not the size its shape says".into());
            }
            levels.push(at.take(len as usize)?.to_vec());
        }
        maps.push(AtlasMap {
            format,
            first_level,
            levels,
        });
    }
    let views = at.u32()? as usize;
    if views > (desc.grid * desc.grid) as usize {
        return Err("the atlas has more views than its grid".into());
    }
    let raw = at.take(views * std::mem::size_of::<FrameBounds>())?;
    let bounds = raw
        .chunks_exact(std::mem::size_of::<FrameBounds>())
        .map(bytemuck::pod_read_unaligned::<FrameBounds>)
        .collect();
    let maps: [AtlasMap; MAPS] = maps.try_into().map_err(|_| "the atlas's maps")?;
    Ok((AtlasTexels { desc, maps, bounds }, identity))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::impostor_host::gpu_texels;
    use helio_impostor_format::{Impostor, ImpostorDesc, ViewMapping};

    fn atlas() -> Impostor {
        let desc = ImpostorDesc {
            mapping: ViewMapping::Hemisphere,
            grid: 3,
            frame: [8, 8],
            square: 8,
            mips: 2,
            center: glam::Vec3::ZERO,
            radius: 1.0,
            bounds_min: glam::Vec3::NEG_ONE,
            bounds_max: glam::Vec3::ONE,
            emissive: 0.0,
            light_through: Default::default(),
        };
        filled(desc)
    }

    fn filled(desc: ImpostorDesc) -> Impostor {
        let levels = (0..desc.mips)
            .map(|level| {
                std::array::from_fn(|map| {
                    (0..desc.map_texels(level, map))
                        .map(|i| [(i % 251) as u8, level as u8, map as u8, 255])
                        .collect()
                })
            })
            .collect();
        Impostor { desc, levels }
    }

    const IDENTITY: Identity = Identity {
        content: 1,
        shape: 2,
        materials: 3,
    };

    #[test]
    fn a_block_atlas_round_trips_and_is_far_smaller_than_the_raw_one() {
        let impostor = atlas();
        let texels = gpu_texels(&impostor, true);
        let bytes = encode_blocks(&texels, IDENTITY);
        assert!(is_blocks(&bytes));
        let (back, identity) = decode_blocks(&bytes).unwrap();
        assert_eq!(identity, IDENTITY);
        assert_eq!(back, texels, "what is uploaded is what was stored");
        let raw = helio_impostor_format::encode(&impostor, IDENTITY);
        assert!(
            bytes.len() < raw.len() / 2,
            "{} against {}",
            bytes.len(),
            raw.len()
        );
        assert!(!is_blocks(&raw), "the two forms tell apart");
    }

    /// The emission layer of a glowing mesh's atlas is stored, compressed and
    /// decoded with its map; no other map grows.
    #[test]
    fn an_emission_layer_round_trips_compressed() {
        let dark = gpu_texels(&atlas(), true);
        let glowing = filled(ImpostorDesc {
            emissive: 3.0,
            ..atlas().desc
        });
        let texels = gpu_texels(&glowing, true);
        texels.validate().unwrap();
        assert_eq!(
            texels.maps[0].levels[0].len(),
            2 * dark.maps[0].levels[0].len()
        );
        assert_eq!(texels.maps[1].levels[0].len(), dark.maps[1].levels[0].len());
        let (back, _) = decode_blocks(&encode_blocks(&texels, IDENTITY)).unwrap();
        assert_eq!(back, texels);
        let decoded = crate::impostor_host::decoded_texels(texels);
        decoded.validate().unwrap();
        assert_eq!(
            decoded.maps[0].levels[0].len(),
            glowing.levels[0][0].len() * 4
        );
    }

    #[test]
    fn a_damaged_block_atlas_is_refused_not_uploaded() {
        let bytes = encode_blocks(&gpu_texels(&atlas(), true), IDENTITY);
        assert!(
            decode_blocks(&bytes[..bytes.len() - 1]).is_err(),
            "cut short"
        );
        assert!(decode_blocks(&bytes[..helio_impostor_format::HEAD_BYTES + 6]).is_err());
        let mut wrong = bytes.clone();
        // The first level's length is the word after the version and the map's three words.
        let at = helio_impostor_format::HEAD_BYTES + 4 + 12;
        wrong[at] ^= 1;
        assert!(
            decode_blocks(&wrong).is_err(),
            "a size the shape does not say"
        );
    }
}
