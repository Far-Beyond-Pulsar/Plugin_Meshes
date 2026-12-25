//! The stored form of an [`Impostor`]: a fixed header, then every level's maps.

use crate::{Impostor, ImpostorDesc, LightThrough, ViewMapping, MAPS};
use glam::Vec3;

/// Bumps whenever the layout of the stored bytes changes.
pub const FORMAT_VERSION: u32 = 4;
const MAGIC: &[u8; 4] = b"PIMP";
const HEADER_WORDS: usize = 18;
/// Beside the level count of an atlas that has a [`LightThrough`], held above the mapping's bit: a reader from
/// before there was one finds no such level count and has the atlas baked again.
const HAS_LIGHT_THROUGH: u32 = 1 << 16;
const IDENTITY: usize = 48;
const HEAD: usize = 4 + IDENTITY + HEADER_WORDS * 4;

#[derive(Debug, PartialEq, Eq)]
pub enum DecodeError {
    NotAnImpostor,
    Version(u32),
    Shape,
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAnImpostor => f.write_str("not an impostor atlas"),
            Self::Version(v) => write!(f, "impostor atlas version {v}"),
            Self::Shape => f.write_str("impostor atlas data does not match its header"),
        }
    }
}

impl std::error::Error for DecodeError {}

/// What an atlas was baked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Identity {
    /// Everything the bake read, materials included.
    pub content: u128,
    /// The geometry and the baker alone: what a shipped game, whose materials
    /// are the cooked ones, can still check.
    pub shape: u128,
    /// What its materials are made of, textures included.
    pub materials: u128,
}

/// The magic of an atlas stored as RGBA8 texels ([`encode`]).
pub const MAGIC_RAW: &[u8; 4] = MAGIC;
/// The magic of an atlas stored as the block-compressed maps a renderer
/// uploads (the crate that makes them writes the bytes after the header).
pub const MAGIC_BLOCKS: &[u8; 4] = b"PIMC";
/// Bytes of a header.
pub const HEAD_BYTES: usize = HEAD;

/// The header of a stored atlas of `desc` baked for `identity`, ending in
/// `magic` ([`MAGIC_RAW`] or [`MAGIC_BLOCKS`]).
pub fn encode_header(desc: &ImpostorDesc, identity: Identity, magic: &[u8; 4]) -> Vec<u8> {
    let d = desc;
    let mut words = [0u32; HEADER_WORDS];
    words[0] = FORMAT_VERSION;
    words[1] = matches!(d.mapping, ViewMapping::Sphere) as u32 | d.light_through.bits() << 1;
    words[2] = d.grid;
    words[3] = d.frame[0];
    words[4] = d.frame[1];
    words[5] = d.square;
    words[6] = d.mips
        | if d.light_through == LightThrough::default() {
            0
        } else {
            HAS_LIGHT_THROUGH
        };
    let floats = [
        d.center.x,
        d.center.y,
        d.center.z,
        d.radius,
        d.bounds_min.x,
        d.bounds_min.y,
        d.bounds_min.z,
        d.bounds_max.x,
        d.bounds_max.y,
        d.bounds_max.z,
    ];
    for (word, value) in words[7..17].iter_mut().zip(floats) {
        *word = value.to_bits();
    }
    // Zero in the atlases written before there was emission, which have none.
    words[17] = d.emissive.to_bits();
    let mut out = Vec::with_capacity(HEAD);
    out.extend_from_slice(magic);
    out.extend_from_slice(&identity.content.to_le_bytes());
    out.extend_from_slice(&identity.shape.to_le_bytes());
    out.extend_from_slice(&identity.materials.to_le_bytes());
    out.extend(words.iter().flat_map(|w| w.to_le_bytes()));
    out
}

/// Whether `bytes` start as a stored atlas with `magic`.
pub fn has_magic(bytes: &[u8], magic: &[u8; 4]) -> bool {
    bytes.len() >= HEAD && &bytes[..4] == magic
}

/// What a header says: the atlas's shape and what it was baked for.
pub fn decode_header(
    bytes: &[u8],
    magic: &[u8; 4],
) -> Result<(ImpostorDesc, Identity), DecodeError> {
    if !has_magic(bytes, magic) {
        return Err(DecodeError::NotAnImpostor);
    }
    let id = |at: usize| u128::from_le_bytes(bytes[at..at + 16].try_into().expect("16 bytes"));
    let identity = Identity {
        content: id(4),
        shape: id(20),
        materials: id(36),
    };
    let word = |i: usize| {
        u32::from_le_bytes(
            bytes[4 + IDENTITY + i * 4..8 + IDENTITY + i * 4]
                .try_into()
                .expect("4 bytes"),
        )
    };
    if word(0) != FORMAT_VERSION {
        return Err(DecodeError::Version(word(0)));
    }
    let float = |i: usize| f32::from_bits(word(i));
    let desc = ImpostorDesc {
        mapping: if word(1) & 1 == 0 {
            ViewMapping::Hemisphere
        } else {
            ViewMapping::Sphere
        },
        grid: word(2),
        frame: [word(3), word(4)],
        square: word(5),
        mips: word(6) & !HAS_LIGHT_THROUGH,
        center: Vec3::new(float(7), float(8), float(9)),
        radius: float(10),
        bounds_min: Vec3::new(float(11), float(12), float(13)),
        bounds_max: Vec3::new(float(14), float(15), float(16)),
        emissive: float(17),
        light_through: LightThrough::from_bits(word(1) >> 1),
    };
    let sane = (2..=64).contains(&desc.grid)
        && desc.emissive.is_finite()
        && desc.emissive >= 0.0
        && desc.frame.iter().all(|s| (4..=4096).contains(s))
        && (1..=12).contains(&desc.mips)
        && (word(1) >> 1 != 0) == (word(6) & HAS_LIGHT_THROUGH != 0);
    if !sane {
        return Err(DecodeError::Shape);
    }
    Ok((desc, identity))
}

pub fn encode(impostor: &Impostor, identity: Identity) -> Vec<u8> {
    let mut out = encode_header(&impostor.desc, identity, MAGIC);
    out.reserve(impostor.bytes());
    for maps in &impostor.levels {
        for map in maps {
            out.extend(map.iter().flatten());
        }
    }
    out
}

/// The atlas and what it was baked for.
pub fn decode(bytes: &[u8]) -> Result<(Impostor, Identity), DecodeError> {
    let (desc, identity) = decode_header(bytes, MAGIC)?;
    let expected: usize = (0..desc.mips)
        .flat_map(|l| (0..MAPS).map(move |m| (l, m)))
        .map(|(l, m)| desc.map_texels(l, m) * 4)
        .sum();
    if bytes.len() != HEAD + expected {
        return Err(DecodeError::Shape);
    }
    let mut rest = &bytes[HEAD..];
    let levels = (0..desc.mips)
        .map(|level| {
            std::array::from_fn(|m| {
                let (map, tail) = rest.split_at(desc.map_texels(level, m) * 4);
                rest = tail;
                map.as_chunks::<4>().0.to_vec()
            })
        })
        .collect();
    Ok((Impostor { desc, levels }, identity))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_refuses_damage() {
        let desc = ImpostorDesc {
            mapping: ViewMapping::Hemisphere,
            grid: 4,
            frame: [16, 32],
            square: 32,
            mips: 2,
            center: Vec3::new(1.0, 2.0, 3.0),
            radius: 4.0,
            bounds_min: Vec3::splat(-1.0),
            bounds_max: Vec3::splat(5.0),
            emissive: 0.0,
            light_through: Default::default(),
        };
        let filled = |desc: ImpostorDesc| {
            let levels = (0..desc.mips)
                .map(|l| {
                    std::array::from_fn(|m| vec![[l as u8, m as u8, 7, 9]; desc.map_texels(l, m)])
                })
                .collect();
            Impostor { desc, levels }
        };
        let impostor = filled(desc);
        let identity = Identity {
            content: 42,
            shape: 7,
            materials: 9,
        };
        let bytes = encode(&impostor, identity);
        assert_eq!(decode(&bytes), Ok((impostor, identity)));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), Err(DecodeError::Shape));
        assert_eq!(decode(b"nothing"), Err(DecodeError::NotAnImpostor));

        // A glowing mesh's atlas: a second colour layer, and nothing else grows.
        let glowing = filled(ImpostorDesc {
            emissive: 6.5,
            ..desc
        });
        let glow_bytes = encode(&glowing, identity);
        let colour: usize = (0..desc.mips).map(|l| desc.level_texels(l) * 4).sum();
        assert_eq!(glow_bytes.len(), bytes.len() + colour);
        assert_eq!(decode(&glow_bytes), Ok((glowing, identity)));

        // A leaf with its own light through: the same bytes, that light in the header.
        let through = LightThrough::new([1.0, 1.6, 0.3], 1.0);
        let leaf = filled(ImpostorDesc {
            light_through: through,
            ..desc
        });
        let leaf_bytes = encode(&leaf, identity);
        assert_eq!(leaf_bytes.len(), bytes.len());
        assert_eq!(decode(&leaf_bytes), Ok((leaf, identity)));
        assert_eq!(through.tint()[0], 1.0);
        assert!((through.tint()[1] - 1.6).abs() < 0.02 && (through.tint()[2] - 0.3).abs() < 0.01);
        assert_eq!(LightThrough::default().tint(), [1.0; 3]);
        assert_ne!(
            LightThrough::new([0.0; 3], 0.0),
            LightThrough::default(),
            "no light is not the plain light"
        );
    }
}
