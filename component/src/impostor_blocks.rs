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
//! optional      the march's skip grids (`helio_impostor_format::CoarseDepth`): its words (u32 each),
//!               then 16 bytes: u32 words, u32 cell, u32 SKIP_VERSION, "PIMK"
//! ```
//!
//! The skip grids were added after files of this form existed, as a trailing section: a file that
//! ends after the bounds is valid and marches without them, `BLOCKS_VERSION` and the atlas's
//! identity are unchanged, and nothing is baked again. The section ends in its own description so
//! that whether a file has it is a read of its last 16 bytes ([`has_skip_grids`]). The grids are made
//! from the stored depth blocks alone (`AtlasTexels::coarse_depth`): a bake writes them, and a file
//! without them gets them from the preparer (`impostor_prepare`) or the editor's first load.

use helio_impostor_format::{
    decode_header, encode_header, has_magic, CoarseDepth, FrameBounds, Identity, MAGIC_BLOCKS, MAPS,
};
use helio_pass_impostor::{AtlasMap, AtlasTexels, TexelFormat};

/// Bumps whenever the layout after the header changes.
const BLOCKS_VERSION: u32 = 1;

/// Bumps whenever what the skip grids mean or how they are laid out changes. A section of another
/// version is passed over (the atlas marches without it) and made again.
const SKIP_VERSION: u32 = 1;
/// What a file with skip grids ends in.
const SKIP_MAGIC: &[u8; 4] = b"PIMK";
/// Bytes of the description a skip grid section ends in.
pub(crate) const SKIP_TAIL: usize = 16;

/// Whether a file of this form ending in `tail` (its last [`SKIP_TAIL`] bytes) has skip grids of
/// this version.
pub(crate) fn has_skip_grids(tail: &[u8]) -> bool {
    tail.len() == SKIP_TAIL
        && &tail[12..] == SKIP_MAGIC
        && tail[8..12] == SKIP_VERSION.to_le_bytes()
}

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
    if let Some(coarse) = &texels.coarse {
        out.extend_from_slice(bytemuck::cast_slice(&coarse.words));
        for word in [coarse.words.len() as u32, coarse.cell, SKIP_VERSION] {
            out.extend_from_slice(&word.to_le_bytes());
        }
        out.extend_from_slice(SKIP_MAGIC);
    }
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
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes")))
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
    for _ in 0..MAPS {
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
            if len != level_bytes(format, width, height) {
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
    // What follows the bounds is the skip grids or nothing. A section of another version is not
    // read; one of this version that does not fit the shape is damage, and the file is refused.
    let rest = at.0;
    let coarse = if rest.is_empty() {
        None
    } else {
        if rest.len() < SKIP_TAIL || &rest[rest.len() - 4..] != SKIP_MAGIC {
            return Err("the atlas file has bytes after its views that are no skip grids".into());
        }
        let (grids, tail) = rest.split_at(rest.len() - SKIP_TAIL);
        let word = |i: usize| u32::from_le_bytes(tail[i * 4..i * 4 + 4].try_into().expect("4 bytes"));
        if word(2) != SKIP_VERSION {
            None
        } else {
            if grids.len() as u64 != u64::from(word(0)) * 4 {
                return Err("the atlas's skip grids are not the size they say".into());
            }
            let words = grids
                .chunks_exact(4)
                .map(|w| u32::from_le_bytes(w.try_into().expect("4 bytes")))
                .collect();
            Some(CoarseDepth::from_words(&desc, word(1), words)?)
        }
    };
    Ok((AtlasTexels { desc, maps, bounds, coarse }, identity))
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
        };
        let levels = (0..desc.mips)
            .map(|level| {
                std::array::from_fn(|map| {
                    (0..desc.level_texels(level))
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
        assert!(bytes.len() < raw.len() / 2, "{} against {}", bytes.len(), raw.len());
        assert!(!is_blocks(&raw), "the two forms tell apart");
    }

    #[test]
    fn the_skip_grids_round_trip_and_a_file_without_them_is_still_read() {
        let texels = gpu_texels(&atlas(), true);
        assert!(texels.coarse.is_some(), "a bake's texels come with their grids");
        let bytes = encode_blocks(&texels, IDENTITY);
        assert!(has_skip_grids(&bytes[bytes.len() - SKIP_TAIL..]));
        assert_eq!(decode_blocks(&bytes).unwrap().0.coarse, texels.coarse);
        // A file written before the grids existed: the same bytes without the section.
        let old = AtlasTexels { coarse: None, ..texels.clone() };
        let old_bytes = encode_blocks(&old, IDENTITY);
        assert_eq!(old_bytes[..], bytes[..old_bytes.len()], "the section only follows what was there");
        assert!(!has_skip_grids(&old_bytes[old_bytes.len() - SKIP_TAIL..]));
        assert_eq!(decode_blocks(&old_bytes).unwrap().0, old);
        // The grids are a few percent of this tiny atlas and far less of a real one (a cell of 16 bits
        // per 64 texels of 4 bytes).
        assert!(bytes.len() - old_bytes.len() == texels.coarse.as_ref().unwrap().words.len() * 4 + SKIP_TAIL);
    }

    #[test]
    fn damaged_skip_grids_are_refused_and_another_version_s_are_passed_over() {
        let texels = gpu_texels(&atlas(), true);
        let bytes = encode_blocks(&texels, IDENTITY);
        let end = bytes.len();
        // A word of the grids lost: the tail no longer says their size.
        let mut short = bytes.clone();
        short.drain(end - SKIP_TAIL - 4..end - SKIP_TAIL);
        assert!(decode_blocks(&short).is_err());
        // The count, the cell size or a level's start changed: not this shape's grids.
        for at in [end - 16, end - 12] {
            let mut wrong = bytes.clone();
            wrong[at] ^= 1;
            assert!(decode_blocks(&wrong).is_err(), "byte {at}");
        }
        let grids = end - SKIP_TAIL - texels.coarse.as_ref().unwrap().words.len() * 4;
        let mut moved = bytes.clone();
        moved[grids] ^= 1;
        assert!(decode_blocks(&moved).is_err(), "a level's grid elsewhere");
        // Trailing bytes that are no section.
        let mut junk = bytes[..grids].to_vec();
        junk.extend_from_slice(&[0; 20]);
        assert!(decode_blocks(&junk).is_err());
        // Another version: the atlas is read and marches without grids.
        let mut other = bytes.clone();
        other[end - 8] ^= 2;
        assert!(!has_skip_grids(&other[end - SKIP_TAIL..]));
        assert_eq!(decode_blocks(&other).unwrap().0, AtlasTexels { coarse: None, ..texels });
    }

    #[test]
    fn a_damaged_block_atlas_is_refused_not_uploaded() {
        let bytes = encode_blocks(&gpu_texels(&atlas(), true), IDENTITY);
        assert!(decode_blocks(&bytes[..bytes.len() - 1]).is_err(), "cut short");
        assert!(decode_blocks(&bytes[..helio_impostor_format::HEAD_BYTES + 6]).is_err());
        let mut wrong = bytes.clone();
        // The first level's length is the word after the version and the map's three words.
        let at = helio_impostor_format::HEAD_BYTES + 4 + 12;
        wrong[at] ^= 1;
        assert!(decode_blocks(&wrong).is_err(), "a size the shape does not say");
    }
}
