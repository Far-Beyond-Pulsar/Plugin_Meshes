//! A cooked Clade's prototypes as virtual-geometry assets for composed instances
//! (`helio_vg_format::INST_COMPOSED`, `docs/public/docs/engine-dev/geometry/clade.md`, "As built", M3).
//!
//! ```text
//! .clade (cook: pieces, each with its level chain)
//!   per prototype   its pieces placed in the prototype's space; each piece's levels as drawn
//!                   (`drawn_positions`: the level's growth or tube widening baked in), one part a
//!                   piece  -> helio_vg_build::build_part_chains -> one `.vgeo`
//!                   part rows (one a cluster, then one a piece's level in it): centre, radius,
//!                   axis, tube radius, kind, the level's widening
//!                   -> `helio_vg_format::composed::ComposedPart`
//!   per placement   its thinning rank offset (`helio_clade_format::thinning::placement_offset` of
//!                   the expanded (placement, piece) order): it turns the prototype's rank order,
//!                   which the clusters are filled in, so each placement draws another part of it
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
//! role u32; per placement its prototype u32, transform 12 f32, rank offset u32, bounding sphere
//! 4 f32, coarsest error f32, crown sky word u32; per prototype its content id (2 u64), triangles u64, root cluster
//! count u32, part count u32, parts (48 B each), `.vgeo` length u64 and bytes; the proxy: present
//! u32 (0 or 1), then when present its content id (2 u64), triangles u64, error f32, pixels f32,
//! crown sky plane 4 f32, `.vgeo` length u64 and bytes; the mean look: 64 B in the layout of
//! `helio_mesh_api::ImpostorMeanRow`, then [`MEAN_PROFILE_BANDS`] f32; the triangles drawn at the
//! hand-over, when counted: the tag `HAND` and an f64; for a plant cooked with an
//! edit layer, the layer block: per section override its material and section u32, the override
//! count u32, the cook's options hash u64 and the tag `LAYR`; FNV-1a 64 of everything
//! before. A game reads it; only the editor and packaging write it.
//!
//! What version 3 added (the hierarchy above a bundle, `docs/public/docs/engine-dev/geometry/clade-performance.md`): a
//! prototype's root cluster count, a placement's bounds and coarsest error, the plant proxy and
//! the mean look. A cook that computes none of them writes zeros and no proxy: a reader then
//! culls nothing by them, draws every plant as its placements and shows no point for it.

use helio_clade_format::source::Affine;
use helio_mesh_api::ImpostorMeanRow;
use helio_vg_format::composed::ComposedPart;

/// One prototype as a composed asset.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PrototypeAsset {
    /// The asset's content id (the VG runtime's identity of it).
    pub content: u128,
    /// Its `.vgeo`.
    pub vgeo: Vec<u8>,
    /// Its part rows, in the order its clusters name them (`helio_vg_build::PartChainsAsset::rows`).
    pub parts: Vec<ComposedPart>,
    pub triangles: u64,
    /// Clusters of the asset's coarsest level (what a placement costs when it is small on
    /// screen); 0: not recorded.
    pub root_clusters: u32,
}

/// One placement of a prototype in the plant's space.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ComposedPlacement {
    pub prototype: u32,
    pub transform: Affine,
    /// What it adds to its pieces' thinning ranks (`helio_clade_format::thinning::placement_offset`).
    pub rank_base: u32,
    /// Its bounding sphere in the plant's space (the prototype's bounds placed): centre, radius.
    /// A radius of 0: not known (`helio_mesh_api::OwnedPlacement::sphere`).
    pub sphere: [f32; 4],
    /// The error of its prototype's coarsest level, metres in the plant's space (the placement's
    /// scale applied); 0: not known (`helio_mesh_api::OwnedPlacement::max_error`).
    pub max_error: f32,
    /// The sky the crown hides from it (`helio_mesh_api::OwnedPlacement::sky`); 0: none, or not known.
    pub sky: u32,
}

/// The whole plant as one small asset: every placement merged and simplified to a root of a few
/// clusters, drawn in place of the placements while the plant is small on screen. Its clusters'
/// materials are the plant's material indices, as a prototype's are (one section a plant
/// material), and carry no parts: it is drawn as an ordinary instance, not a composed one.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlantProxy {
    /// The asset's content id (the VG runtime's identity of it).
    pub content: u128,
    /// Its `.vgeo`.
    pub vgeo: Vec<u8>,
    pub triangles: u64,
    /// The error of its finest level against the full plant, metres in the plant's space
    /// (`helio_mesh_api::OwnedComposedRow::proxy_error`).
    pub error: f32,
    /// The plant's width on screen, in pixels, under which the proxy draws
    /// (`helio_mesh_api::OwnedComposedRow::proxy_pixels`).
    pub pixels: f32,
    /// The sky the crown hides from it (`helio_mesh_api::OwnedComposedRow::proxy_sky`); zeros: open.
    pub sky: [f32; 4],
}

/// Bands of [`MeanLook::profile`], from the plant's base to its top.
pub const MEAN_PROFILE_BANDS: usize = 8;

/// The plant's mean look: what it is drawn as when it is too small for any geometry (a far point),
/// with no atlas resident.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MeanLook {
    /// The mean over every view, in the row the far points read for an atlas
    /// (`helio_mesh_api::IMPOSTOR_MEAN`); its `views` are zero (no per-view rows) and an
    /// `albedo[3]` of 0 marks a plant with no mean look.
    pub mean: ImpostorMeanRow,
    /// The share of the plant's silhouette covered in each of [`MEAN_PROFILE_BANDS`] equal bands
    /// of its height, base first (0 to 1).
    pub profile: [f32; MEAN_PROFILE_BANDS],
}

/// The composed form of a plant.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ComposedPlant {
    /// The plant source's hash and the two cooks it was made by: a different one makes it stale.
    pub source_hash: u64,
    pub clade_cook: u32,
    pub vg_cook: u32,
    /// The options hash of the cook it was composed from (`Clade::options_hash`): another edit layer
    /// makes it stale. 0: cooked with no layer.
    pub options_hash: u64,
    /// The edit layer's `(material, section)` overrides: the mesh section a material draws with.
    pub section_overrides: Vec<(u32, u32)>,
    /// Per plant material: whether it is foliage (`MaterialRole::Foliage`).
    pub material_foliage: Vec<bool>,
    pub prototypes: Vec<PrototypeAsset>,
    pub placements: Vec<ComposedPlacement>,
    /// The plant's proxy, when its cook made one.
    pub proxy: Option<PlantProxy>,
    pub mean_look: MeanLook,
    /// Triangles the plant draws at its hand-over (`helio_clade_build::plant_tuning::hand_over_of`),
    /// counted by its cook so that a scan need not; `None`: not counted.
    pub hand_over: Option<f64>,
}

const MAGIC: [u8; 4] = *b"CLVG";
/// Ends the layer block, which only a plant cooked with an edit layer has: a file without one is
/// byte for byte what it was, so no stored plant is stale for it.
const LAYER_TAG: [u8; 4] = *b"LAYR";
/// Starts the hand-over count, after the mean look. A file without one is read as it was, so it is
/// no new version. No layer block starts with these bytes (its first word is a material or a count).
const HAND_TAG: [u8; 4] = *b"HAND";
/// 2: prototypes' clusters bundle several parts (`helio_vg_build::build_part_chains`,
/// `GpuCluster::FLAG_PARTS`) and the part rows are in the asset's order. 3: prototype root counts,
/// placement bounds and errors, the plant proxy and the mean look. 4: clusters are filled in the
/// order of their parts' thinning ranks and have a part row of their own (`ComposedPart::cluster`),
/// and a placement holds a rank offset, not its first rank. 5: the sky the crown hides, a placement
/// and for the proxy. 6: those hide the part occlusion too, not the sky alone. 7: a mirrored piece
/// keeps its front face, and vertices have the tangents of their uvs (MikkTSpace), not any
/// perpendicular of the normal. 8: a cut-out leaf hides only what its alpha test keeps of it, not
/// its whole triangle.
/// A file of another version is refused
/// (`peek`, `decode`) and cooked again; the version is in every content id
/// (`crate::clade_vg_cook::prototype_content`), so no older `.vgeo` is taken for a new one.
pub(crate) const VERSION: u32 = 8;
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
        let f32_ = |out: &mut Vec<u8>, v: f32| out.extend_from_slice(&v.to_le_bytes());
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
                    f32_(&mut out, x);
                }
            }
            u32_(&mut out, p.rank_base);
            for &x in &p.sphere {
                f32_(&mut out, x);
            }
            f32_(&mut out, p.max_error);
            u32_(&mut out, p.sky);
        }
        for p in &self.prototypes {
            u64_(&mut out, p.content as u64);
            u64_(&mut out, (p.content >> 64) as u64);
            u64_(&mut out, p.triangles);
            u32_(&mut out, p.root_clusters);
            u32_(&mut out, p.parts.len() as u32);
            out.extend_from_slice(bytemuck::cast_slice(&p.parts));
            u64_(&mut out, p.vgeo.len() as u64);
            out.extend_from_slice(&p.vgeo);
        }
        u32_(&mut out, u32::from(self.proxy.is_some()));
        if let Some(p) = &self.proxy {
            u64_(&mut out, p.content as u64);
            u64_(&mut out, (p.content >> 64) as u64);
            u64_(&mut out, p.triangles);
            f32_(&mut out, p.error);
            f32_(&mut out, p.pixels);
            for &x in &p.sky {
                f32_(&mut out, x);
            }
            u64_(&mut out, p.vgeo.len() as u64);
            out.extend_from_slice(&p.vgeo);
        }
        out.extend_from_slice(bytemuck::bytes_of(&self.mean_look.mean));
        for &x in &self.mean_look.profile {
            f32_(&mut out, x);
        }
        if let Some(triangles) = self.hand_over {
            out.extend_from_slice(&HAND_TAG);
            u64_(&mut out, triangles.to_bits());
        }
        if self.options_hash != 0 || !self.section_overrides.is_empty() {
            for &(material, section) in &self.section_overrides {
                u32_(&mut out, material);
                u32_(&mut out, section);
            }
            u32_(&mut out, self.section_overrides.len() as u32);
            u64_(&mut out, self.options_hash);
            out.extend_from_slice(&LAYER_TAG);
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
        Some((
            u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes")),
            u32_at(16),
            u32_at(20),
        ))
    }

    /// The options hash of a whole stored file, from its end, without decoding it; 0 without a layer
    /// block.
    pub fn peek_options_hash(bytes: &[u8]) -> u64 {
        let body = &bytes[..bytes.len().saturating_sub(8)];
        match body.strip_suffix(&LAYER_TAG[..]) {
            Some(rest) => rest
                .last_chunk::<8>()
                .map_or(0, |hash| u64::from_le_bytes(*hash)),
            None => 0,
        }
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
        let material_foliage = (0..materials)
            .map(|_| r.u32().map(|v| v != 0))
            .collect::<Result<_, _>>()?;
        let mut placement_rows = Vec::with_capacity(placements);
        for _ in 0..placements {
            let prototype = r.u32()?;
            if prototype as usize >= prototypes {
                return Err("composed plant: placement names no prototype".into());
            }
            let mut transform = [[0f32; 4]; 3];
            for row in &mut transform {
                for x in row.iter_mut() {
                    *x = r.f32()?;
                }
            }
            let rank_base = r.u32()?;
            let mut sphere = [0f32; 4];
            for x in &mut sphere {
                *x = r.f32()?;
            }
            placement_rows.push(ComposedPlacement {
                prototype,
                transform,
                rank_base,
                sphere,
                max_error: r.f32()?,
                sky: r.u32()?,
            });
        }
        let mut prototype_rows = Vec::with_capacity(prototypes);
        for _ in 0..prototypes {
            let lo = r.u64()?;
            let hi = r.u64()?;
            let triangles = r.u64()?;
            let root_clusters = r.u32()?;
            let count = r.u32()? as usize;
            let part_bytes = r.take(
                count
                    .checked_mul(std::mem::size_of::<ComposedPart>())
                    .ok_or("composed plant: parts")?,
            )?;
            let parts = bytemuck::pod_collect_to_vec(part_bytes);
            let len = usize::try_from(r.u64()?).map_err(|_| "composed plant: asset size")?;
            let vgeo = r.take(len)?.to_vec();
            prototype_rows.push(PrototypeAsset {
                content: u128::from(hi) << 64 | u128::from(lo),
                vgeo,
                parts,
                triangles,
                root_clusters,
            });
        }
        let proxy = match r.u32()? {
            0 => None,
            1 => {
                let lo = r.u64()?;
                let hi = r.u64()?;
                let triangles = r.u64()?;
                let error = r.f32()?;
                let pixels = r.f32()?;
                let mut sky = [0f32; 4];
                for x in &mut sky {
                    *x = r.f32()?;
                }
                let len = usize::try_from(r.u64()?).map_err(|_| "composed plant: proxy size")?;
                Some(PlantProxy {
                    content: u128::from(hi) << 64 | u128::from(lo),
                    vgeo: r.take(len)?.to_vec(),
                    triangles,
                    error,
                    pixels,
                    sky,
                })
            }
            _ => return Err("composed plant: proxy".into()),
        };
        let mean: ImpostorMeanRow =
            bytemuck::pod_read_unaligned(r.take(std::mem::size_of::<ImpostorMeanRow>())?);
        let mut profile = [0f32; MEAN_PROFILE_BANDS];
        for x in &mut profile {
            *x = r.f32()?;
        }
        let hand_over = if r.bytes[r.at..].starts_with(&HAND_TAG) {
            r.take(HAND_TAG.len())?;
            Some(f64::from_bits(r.u64()?))
        } else {
            None
        };
        let mut options_hash = 0;
        let mut section_overrides = Vec::new();
        if r.at != r.bytes.len() {
            let rest = &r.bytes[r.at..];
            // The count, the hash and the tag, after the overrides.
            let pairs = rest
                .len()
                .checked_sub(16)
                .filter(|_| rest.ends_with(&LAYER_TAG))
                .ok_or("composed plant: trailing bytes")?;
            let count =
                u32::from_le_bytes(rest[pairs..pairs + 4].try_into().expect("4 bytes")) as usize;
            if count.checked_mul(8) != Some(pairs) {
                return Err("composed plant: layer block".into());
            }
            for _ in 0..count {
                section_overrides.push((r.u32()?, r.u32()?));
            }
            r.u32()?;
            options_hash = r.u64()?;
        }
        Ok(Self {
            source_hash,
            clade_cook,
            vg_cook,
            options_hash,
            section_overrides,
            material_foliage,
            prototypes: prototype_rows,
            placements: placement_rows,
            proxy,
            mean_look: MeanLook { mean, profile },
            hand_over,
        })
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .at
            .checked_add(n)
            .filter(|&e| e <= self.bytes.len())
            .ok_or("composed plant: truncated")?;
        let s = &self.bytes[self.at..end];
        self.at = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("4 bytes"),
        ))
    }

    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plant() -> ComposedPlant {
        ComposedPlant {
            source_hash: 7,
            clade_cook: 2,
            vg_cook: 14,
            options_hash: 0,
            section_overrides: Vec::new(),
            material_foliage: vec![false, true],
            prototypes: vec![PrototypeAsset {
                content: 99 << 64 | 5,
                vgeo: vec![1, 2, 3],
                parts: vec![ComposedPart {
                    radius: 2.0,
                    ..Default::default()
                }],
                triangles: 12,
                root_clusters: 4,
            }],
            placements: vec![ComposedPlacement {
                prototype: 0,
                transform: [
                    [1.0, 0.0, 0.0, 4.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                ],
                rank_base: 3,
                sphere: [4.0, 0.5, 0.0, 1.25],
                max_error: 0.03,
                sky: 0x01fe_0380,
            }],
            proxy: Some(PlantProxy {
                content: 17 << 64 | 9,
                vgeo: vec![4, 5, 6, 7],
                triangles: 300,
                error: 0.2,
                pixels: 96.0,
                sky: [0.1, -0.2, 0.05, 0.6],
            }),
            mean_look: MeanLook {
                mean: ImpostorMeanRow {
                    albedo: [0.1, 0.3, 0.05, 0.8],
                    normal: [0.0, 0.6, 0.0, 0.7],
                    surface: [0.4, 0.8, 0.0, 0.25],
                    views: [0; 4],
                },
                profile: [0.1, 0.2, 0.6, 0.9, 1.0, 0.9, 0.5, 0.2],
            },
            hand_over: None,
        }
    }

    #[test]
    fn a_composed_plant_round_trips_and_refuses_damage() {
        let plant = plant();
        let bytes = plant.encode();
        assert_eq!(ComposedPlant::peek(&bytes), Some((7, 2, 14)));
        let back = ComposedPlant::decode(&bytes).unwrap();
        assert_eq!(back, plant);
        assert_eq!(back.encode(), bytes);
        let mut damaged = bytes.clone();
        damaged[30] ^= 1;
        assert!(ComposedPlant::decode(&damaged).is_err());
        assert!(ComposedPlant::decode(&bytes[..bytes.len() - 1]).is_err());
    }

    /// The edit layer's key and section overrides travel in the stored file (a packaged game has
    /// no layer to read); a plant without a layer is stored as before.
    #[test]
    fn a_layered_plant_keeps_its_key_and_section_overrides() {
        let plain = plant();
        let mut layered = plant();
        layered.options_hash = 0x1234_5678_9abc_def0;
        layered.section_overrides = vec![(0, 2), (1, 0)];
        let bytes = layered.encode();
        assert_eq!(ComposedPlant::decode(&bytes).unwrap(), layered);
        assert_eq!(ComposedPlant::peek(&bytes), Some((7, 2, 14)));
        assert_eq!(
            ComposedPlant::peek_options_hash(&bytes),
            layered.options_hash
        );
        assert_eq!(ComposedPlant::peek_options_hash(&plain.encode()), 0);
        assert_eq!(bytes.len(), plain.encode().len() + 2 * 8 + 16);
        // A role-only layer: the key, no overrides.
        layered.section_overrides.clear();
        assert_eq!(ComposedPlant::decode(&layered.encode()).unwrap(), layered);
    }

    /// The hand-over count travels in the file, with or without a layer block; a file without it
    /// is as it was.
    #[test]
    fn a_hand_over_count_is_stored_beside_the_layer_block() {
        let plain = plant().encode();
        let mut counted = plant();
        counted.hand_over = Some(364_000.5);
        let bytes = counted.encode();
        assert_eq!(bytes.len(), plain.len() + 4 + 8);
        assert_eq!(ComposedPlant::decode(&bytes).unwrap(), counted);
        counted.options_hash = 0x1234_5678_9abc_def0;
        counted.section_overrides = vec![(0, 2)];
        let bytes = counted.encode();
        assert_eq!(ComposedPlant::decode(&bytes).unwrap(), counted);
        assert_eq!(
            ComposedPlant::peek_options_hash(&bytes),
            counted.options_hash
        );
    }

    /// A plant whose cook made no proxy and no mean look (every cook before the hierarchy above a
    /// bundle lands) round trips as that: no proxy, zero bounds, errors and look.
    #[test]
    fn a_plant_without_a_proxy_round_trips_with_zeros() {
        let mut plant = plant();
        plant.proxy = None;
        plant.mean_look = MeanLook::default();
        plant.prototypes[0].root_clusters = 0;
        plant.placements[0].sphere = [0.0; 4];
        plant.placements[0].max_error = 0.0;
        let bytes = plant.encode();
        let back = ComposedPlant::decode(&bytes).unwrap();
        assert_eq!(back, plant);
        assert!(back.proxy.is_none() && back.mean_look.mean.albedo[3] == 0.0);
        assert_eq!(back.encode(), bytes);
    }

    /// A file of the version before (and of any other) is refused, so it is cooked again; so is
    /// one whose proxy word is neither 0 nor 1, and one with bytes after its last field.
    #[test]
    fn another_version_and_a_malformed_tail_are_refused() {
        let reseal = |mut body: Vec<u8>| {
            let hash = helio_clade_format::fnv1a64(&body);
            body.extend_from_slice(&hash.to_le_bytes());
            body
        };
        let bytes = plant().encode();
        let body = bytes[..bytes.len() - 8].to_vec();
        let mut old = body.clone();
        old[4..8].copy_from_slice(&(VERSION - 1).to_le_bytes());
        let old = reseal(old);
        assert_eq!(ComposedPlant::peek(&old), None);
        assert_eq!(
            ComposedPlant::decode(&old).err().as_deref(),
            Some("composed plant: version")
        );
        let mut extra = body.clone();
        extra.extend_from_slice(&[0; 4]);
        assert_eq!(
            ComposedPlant::decode(&reseal(extra)).err().as_deref(),
            Some("composed plant: trailing bytes")
        );
        // The proxy word follows the header (36 B), two materials (8 B), one placement (80 B) and
        // one prototype (24 B of ids and triangles, root count, part count, one 48 B part, the
        // asset's length and its 3 B).
        let proxy_word = 36 + 8 + 80 + (24 + 4 + 4 + 48 + 8 + 3);
        assert_eq!(body[proxy_word..proxy_word + 4], 1u32.to_le_bytes());
        let mut wrong = body;
        wrong[proxy_word] = 2;
        assert_eq!(
            ComposedPlant::decode(&reseal(wrong)).err().as_deref(),
            Some("composed plant: proxy")
        );
    }
}
