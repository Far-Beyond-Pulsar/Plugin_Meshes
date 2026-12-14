//! A cooked Clade's prototypes as virtual-geometry assets for composed instances
//! (`helio_vg_format::INST_COMPOSED`, `.agents/CLADE_PLAN.md`, "As built", M3).
//!
//! ```text
//! .clade (cook: pieces, each with its level chain)
//!   per prototype   its pieces placed in the prototype's space; each piece's levels as drawn
//!                   (`drawn_positions`: the level's growth or tube widening baked in), one part a
//!                   piece  -> helio_vg_build::build_part_chains -> one `.vgeo`
//!                   part rows (one a piece's level): centre, radius, axis, tube radius, kind,
//!                   the level's widening -> `helio_vg_format::composed::ComposedPart`
//!   per placement   its first thinning rank: the expanded (placement, piece) order the CPU twin
//!                   ranks by (`helio_clade_build::cook::from_asset`)
//! ```
//!
//! A cluster's material is the plant's material index (`Clade::materials`); the host gives a
//! placement one object row a plant material. Everything is in the prototype's space, so the
//! part rules read the same pixels per unit as `decide` reads per piece unit (radii scaled with it).
//!
//! # The composed file (`.cladevg`)
//!
//! Derived data in the project's `.pulsar/cache/clade/` (the clade cache's budget,
//! `crate::clade_store::CACHE`), one a plant source, rewritten when the source or either cook
//! changes. Little-endian: magic `CLVG`, version u32, source hash u64, clade cook revision
//! u32, VG cook revision u32, counts u32 x 3 (materials, prototypes, placements); per material its
//! role u32; per placement its prototype u32, transform 12 f32, rank base u32; per prototype its
//! content id (2 u64), triangles u64, part count u32, parts (48 B each), `.vgeo` length u64 and
//! bytes; FNV-1a 64 of everything before. A game reads it; only the editor and packaging write it.

use helio_clade_format::source::Affine;
use helio_vg_format::composed::ComposedPart;

/// One prototype as a composed asset.
pub struct PrototypeAsset {
    /// The asset's content id (the VG runtime's identity of it).
    pub content: u128,
    /// Its `.vgeo`.
    pub vgeo: Vec<u8>,
    /// Its part rows, in `helio_vg_build::part_row` order.
    pub parts: Vec<ComposedPart>,
    pub triangles: u64,
}

/// One placement of a prototype in the plant's space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComposedPlacement {
    pub prototype: u32,
    pub transform: Affine,
    /// Its first thinning rank (its pieces' ranks follow).
    pub rank_base: u32,
}

/// The composed form of a plant.
pub struct ComposedPlant {
    /// The plant source's hash and the two cooks it was made by: a different one makes it stale.
    pub source_hash: u64,
    pub clade_cook: u32,
    pub vg_cook: u32,
    /// Per plant material: whether it is foliage (`MaterialRole::Foliage`).
    pub material_foliage: Vec<bool>,
    pub prototypes: Vec<PrototypeAsset>,
    pub placements: Vec<ComposedPlacement>,
}

const MAGIC: [u8; 4] = *b"CLVG";
/// 2: prototypes' clusters bundle several parts (`helio_vg_build::build_part_chains`,
/// `GpuCluster::FLAG_PARTS`) and the part rows are in the asset's order. A file of another version
/// is refused (`peek`, `decode`) and cooked again.
pub(crate) const VERSION: u32 = 2;
/// The extension of the composed file.
pub const EXTENSION: &str = "cladevg";

impl ComposedPlant {
    /// Object rows one instance of the plant writes (a placement's one a material).
    pub fn object_rows(&self) -> u64 {
        self.placements.len() as u64 * self.material_foliage.len() as u64
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let u32_ = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
        let u64_ = |out: &mut Vec<u8>, v: u64| out.extend_from_slice(&v.to_le_bytes());
        out.extend_from_slice(&MAGIC);
        u32_(&mut out, VERSION);
        u64_(&mut out, self.source_hash);
        u32_(&mut out, self.clade_cook);
        u32_(&mut out, self.vg_cook);
        u32_(&mut out, self.material_foliage.len() as u32);
        u32_(&mut out, self.prototypes.len() as u32);
        u32_(&mut out, self.placements.len() as u32);
        for &foliage in &self.material_foliage {
            u32_(&mut out, u32::from(foliage));
        }
        for p in &self.placements {
            u32_(&mut out, p.prototype);
            for row in &p.transform {
                for &x in row {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            u32_(&mut out, p.rank_base);
        }
        for p in &self.prototypes {
            u64_(&mut out, p.content as u64);
            u64_(&mut out, (p.content >> 64) as u64);
            u64_(&mut out, p.triangles);
            u32_(&mut out, p.parts.len() as u32);
            out.extend_from_slice(bytemuck::cast_slice(&p.parts));
            u64_(&mut out, p.vgeo.len() as u64);
            out.extend_from_slice(&p.vgeo);
        }
        let hash = helio_clade_format::fnv1a64(&out);
        u64_(&mut out, hash);
        out
    }

    /// The header's source hash, clade cook and VG cook, without decoding the rest.
    pub fn peek(bytes: &[u8]) -> Option<(u64, u32, u32)> {
        if bytes.len() < 24 || bytes[..4] != MAGIC || bytes[4..8] != VERSION.to_le_bytes() {
            return None;
        }
        let u32_at = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().expect("4 bytes"));
        Some((u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes")), u32_at(16), u32_at(20)))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 + 4 {
            return Err("composed plant: truncated".into());
        }
        let (body, footer) = bytes.split_at(bytes.len() - 8);
        if helio_clade_format::fnv1a64(body).to_le_bytes() != footer {
            return Err("composed plant: checksum".into());
        }
        let mut r = Reader { bytes: body, at: 0 };
        if r.take(4)? != MAGIC {
            return Err("composed plant: not a composed plant".into());
        }
        if r.u32()? != VERSION {
            return Err("composed plant: version".into());
        }
        let source_hash = r.u64()?;
        let clade_cook = r.u32()?;
        let vg_cook = r.u32()?;
        let materials = r.u32()? as usize;
        let prototypes = r.u32()? as usize;
        let placements = r.u32()? as usize;
        if materials > 0xffff || prototypes > 1 << 16 || placements > 1 << 24 {
            return Err("composed plant: counts".into());
        }
        let material_foliage = (0..materials).map(|_| r.u32().map(|v| v != 0)).collect::<Result<_, _>>()?;
        let mut placement_rows = Vec::with_capacity(placements);
        for _ in 0..placements {
            let prototype = r.u32()?;
            if prototype as usize >= prototypes {
                return Err("composed plant: placement names no prototype".into());
            }
            let mut transform = [[0f32; 4]; 3];
            for row in &mut transform {
                for x in row.iter_mut() {
                    *x = f32::from_bits(r.u32()?);
                }
            }
            placement_rows.push(ComposedPlacement { prototype, transform, rank_base: r.u32()? });
        }
        let mut prototype_rows = Vec::with_capacity(prototypes);
        for _ in 0..prototypes {
            let lo = r.u64()?;
            let hi = r.u64()?;
            let triangles = r.u64()?;
            let count = r.u32()? as usize;
            let part_bytes = r.take(count.checked_mul(std::mem::size_of::<ComposedPart>()).ok_or("composed plant: parts")?)?;
            let parts = bytemuck::pod_collect_to_vec(part_bytes);
            let len = usize::try_from(r.u64()?).map_err(|_| "composed plant: asset size")?;
            let vgeo = r.take(len)?.to_vec();
            prototype_rows.push(PrototypeAsset { content: u128::from(hi) << 64 | u128::from(lo), vgeo, parts, triangles });
        }
        Ok(Self { source_hash, clade_cook, vg_cook, material_foliage, prototypes: prototype_rows, placements: placement_rows })
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.bytes.len()).ok_or("composed plant: truncated")?;
        let s = &self.bytes[self.at..end];
        self.at = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes")))
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_composed_plant_round_trips_and_refuses_damage() {
        let plant = ComposedPlant {
            source_hash: 7,
            clade_cook: 2,
            vg_cook: 14,
            material_foliage: vec![false, true],
            prototypes: vec![PrototypeAsset { content: 99 << 64 | 5, vgeo: vec![1, 2, 3], parts: vec![ComposedPart { radius: 2.0, ..Default::default() }], triangles: 12 }],
            placements: vec![ComposedPlacement { prototype: 0, transform: [[1.0, 0.0, 0.0, 4.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], rank_base: 3 }],
        };
        let bytes = plant.encode();
        assert_eq!(ComposedPlant::peek(&bytes), Some((7, 2, 14)));
        let back = ComposedPlant::decode(&bytes).unwrap();
        assert_eq!(back.prototypes[0].content, 99 << 64 | 5);
        assert_eq!(back.prototypes[0].vgeo, vec![1, 2, 3]);
        assert_eq!(back.prototypes[0].parts, plant.prototypes[0].parts);
        assert_eq!(back.placements, plant.placements);
        assert_eq!(back.material_foliage, plant.material_foliage);
        assert_eq!(back.encode(), bytes);
        let mut damaged = bytes.clone();
        damaged[30] ^= 1;
        assert!(ComposedPlant::decode(&damaged).is_err());
        assert!(ComposedPlant::decode(&bytes[..bytes.len() - 1]).is_err());
    }
}
