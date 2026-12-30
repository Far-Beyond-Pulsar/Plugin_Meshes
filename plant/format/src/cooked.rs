//! The cooked Clade, `.clade` version 1 (`docs/public/docs/engine-dev/geometry/clade.md`, section 3.3 as revised in
//! "As built", M2).
//!
//! The source's three levels kept as authored (meshes, prototypes of placed meshes, placements of
//! prototypes), with every mesh cooked into its chain of geometry levels. Bark meshes of several
//! connected pieces are split by the cook into one mesh per piece (a branch becomes its twig
//! tubes and limbs), so a level and a thinning decision are per piece. Every level is real
//! geometry: the mesh simplified, drawn grown back to its area about its centre (foliage) or
//! widened back to it along its normals (a bark tube). Nothing is expanded: a 52 M-triangle beech
//! is a few MB.
//!
//! # Layout (little-endian)
//!
//! | Bytes | Content |
//! |---|---|
//! | 48 | magic `MPLT`, version u32, cook revision u32, plant word u32 (`PlantTuning::word`), source hash u64, options hash u64, counts u32 x 4 (materials, meshes, prototypes, placements) |
//! | per material | as the source (`source` module) |
//! | per mesh | vertex count u32, level count u32, centre 3 f32, radius f32, tube radius f32 (0: not a tube), vertices (position, normal, uv: 8 f32), then per level: error f32, grow f32, widen f32, triangle count u32, triangles (3 indices and a material: 4 u32) |
//! | per prototype | piece count u32, pieces (mesh u32, transform 12 f32) |
//! | per placement | prototype u32, transform 12 f32 |
//! | 8 | FNV-1a 64 of everything before |
//!
//! Levels are ordered finest first; level 0 is the mesh as authored. A level's `error` is its
//! object-space deviation from level 0 in the mesh's units (growth and widening included); `grow`
//! enlarges it about `centre` and `widen` multiplies a tube's radius (each vertex moved along its
//! normal by its offset radius times `widen - 1`, the offset radius derived from level 0 by the
//! cook: level 0's area over the rate its area grows along its normals).
//!
//! # Disk limit
//!
//! Written beside its source (`beech_B.plantsrc` -> `beech_B.clade`) and rewritten in place when
//! the source, the cook revision or the cook options change, so it never accumulates; each file
//! is bounded by [`MAX_ASSET_BYTES`] (the cook refuses a larger one, and so does decoding).

use crate::fnv1a64;
use crate::source::{
    read_material, write_material, Affine, Piece, Placement, Prototype, Reader, SourceError,
    SourceMaterial, SourceVertex, Writer,
};

pub const MAGIC: [u8; 4] = *b"MPLT";
/// 3: the header's fourth word holds what the cook chose for the plant ([`Clade::tuning`]: exponents,
/// twig cap, thinning size, twig width in bits 23-24, zero in files cooked without one). Another version (1 had no such word, 2 had exponents alone, as half
/// floats) is refused ([`Clade::decode`]) and reads as stale ([`Clade::peek`]), so it is cooked again.
pub const VERSION: u32 = 4;
/// The file extension (`beech_B.clade`).
pub const EXTENSION: &str = "clade";
/// The largest cooked file written or read (plan section 1.3, `max_asset_mb` 256).
pub const MAX_ASSET_BYTES: u64 = 256 << 20;

const HEADER: usize = 48;
const FOOTER: usize = 8;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CookedLevel {
    pub triangles: Vec<[u32; 3]>,
    pub triangle_material: Vec<u32>,
    /// Deviation from level 0, mesh units.
    pub error: f32,
    /// Enlargement about the mesh's centre (foliage; 1 otherwise).
    pub grow: f32,
    /// Radius multiplier of a tube (1 otherwise).
    pub widen: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CookedMesh {
    pub vertices: Vec<SourceVertex>,
    /// Bounding sphere, mesh units.
    pub centre: [f32; 3],
    pub radius: f32,
    /// A bark tube's mean radius (0: not a tube).
    pub tube_radius: f32,
    /// Finest first; never empty.
    pub levels: Vec<CookedLevel>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Clade {
    /// The cook that wrote it: a different one makes the file stale.
    pub cook_revision: u32,
    /// [`fnv1a64`] of the source file's bytes.
    pub source_hash: u64,
    /// A hash of the cook options it was cooked with.
    pub options_hash: u64,
    /// What the cook chose for the plant: survivors' enlargement exponents, twig cap, thinning size
    /// ([`crate::thinning::PlantTuning`]); in the header's fourth word as [`Self::kind_word`].
    pub tuning: crate::thinning::PlantTuning,
    pub materials: Vec<SourceMaterial>,
    pub meshes: Vec<CookedMesh>,
    pub prototypes: Vec<Prototype>,
    pub placements: Vec<Placement>,
}

impl Default for Clade {
    fn default() -> Self {
        Self {
            cook_revision: 0,
            source_hash: 0,
            options_hash: 0,
            tuning: crate::thinning::PlantTuning::NONE,
            materials: Vec::new(),
            meshes: Vec::new(),
            prototypes: Vec::new(),
            placements: Vec::new(),
        }
    }
}

impl Clade {
    /// The word every piece of this plant carries to the decision (`MpPieceKind.plant`).
    pub fn kind_word(&self) -> u32 {
        self.tuning.word()
    }

    /// Triangles stored over every level.
    pub fn stored_triangles(&self) -> u64 {
        self.meshes
            .iter()
            .flat_map(|m| m.levels.iter())
            .map(|l| l.triangles.len() as u64)
            .sum()
    }

    /// Triangles drawn at level 0 with every placement and piece expanded (the source's).
    pub fn drawn_triangles(&self) -> u64 {
        let per_proto: Vec<u64> = self
            .prototypes
            .iter()
            .map(|p| {
                p.pieces
                    .iter()
                    .map(|pc| {
                        self.meshes
                            .get(pc.mesh as usize)
                            .and_then(|m| m.levels.first())
                            .map_or(0, |l| l.triangles.len() as u64)
                    })
                    .sum()
            })
            .collect();
        self.placements
            .iter()
            .map(|p| per_proto.get(p.prototype as usize).copied().unwrap_or(0))
            .sum()
    }

    /// Every index in range, every number finite, every mesh with a level, one material a triangle.
    pub fn validate(&self) -> Result<(), SourceError> {
        let bad = |why: String| Err(SourceError::Invalid(why));
        if !self.tuning.is_valid() {
            return bad(format!(
                "plant tuning {:?} is not a value a cook writes",
                self.tuning
            ));
        }
        let finite = |m: &Affine| m.iter().flatten().all(|v| v.is_finite());
        for (i, m) in self.meshes.iter().enumerate() {
            if m.levels.is_empty() {
                return bad(format!("mesh {i}: no level"));
            }
            if !m
                .centre
                .iter()
                .chain([&m.radius, &m.tube_radius])
                .all(|v| v.is_finite())
            {
                return bad(format!("mesh {i}: bounds not finite"));
            }
            if m.vertices.iter().any(|v| {
                v.position
                    .iter()
                    .chain(&v.normal)
                    .chain(&v.uv)
                    .any(|x| !x.is_finite())
            }) {
                return bad(format!("mesh {i}: a vertex is not finite"));
            }
            for (k, l) in m.levels.iter().enumerate() {
                if l.triangle_material.len() != l.triangles.len()
                    || ![l.error, l.grow, l.widen].iter().all(|v| v.is_finite())
                {
                    return bad(format!("mesh {i} level {k}: materials or numbers"));
                }
                if l.triangles
                    .iter()
                    .any(|t| t.iter().any(|&v| v as usize >= m.vertices.len()))
                {
                    return bad(format!(
                        "mesh {i} level {k}: a triangle past {} vertices",
                        m.vertices.len()
                    ));
                }
                if l.triangle_material
                    .iter()
                    .any(|&mat| mat as usize >= self.materials.len())
                {
                    return bad(format!(
                        "mesh {i} level {k}: a material past {}",
                        self.materials.len()
                    ));
                }
            }
        }
        for (i, p) in self.prototypes.iter().enumerate() {
            if p.pieces
                .iter()
                .any(|pc| pc.mesh as usize >= self.meshes.len() || !finite(&pc.transform))
            {
                return bad(format!("prototype {i}: a piece out of range or not finite"));
            }
        }
        for (i, p) in self.placements.iter().enumerate() {
            if p.prototype as usize >= self.prototypes.len() || !finite(&p.transform) {
                return bad(format!("placement {i}: {p:?}"));
            }
        }
        Ok(())
    }

    /// The file's bytes. Refuses an invalid plant or one over [`MAX_ASSET_BYTES`].
    pub fn encode(&self) -> Result<Vec<u8>, SourceError> {
        self.validate()?;
        let mut w = Writer(Vec::new());
        w.0.extend_from_slice(&MAGIC);
        w.u32(VERSION);
        w.u32(self.cook_revision);
        w.u32(self.kind_word());
        w.0.extend_from_slice(&self.source_hash.to_le_bytes());
        w.0.extend_from_slice(&self.options_hash.to_le_bytes());
        for n in [
            self.materials.len(),
            self.meshes.len(),
            self.prototypes.len(),
            self.placements.len(),
        ] {
            w.u32(n as u32);
        }
        debug_assert_eq!(w.0.len(), HEADER);
        for m in &self.materials {
            write_material(&mut w, m);
        }
        for m in &self.meshes {
            w.u32(m.vertices.len() as u32);
            w.u32(m.levels.len() as u32);
            for x in m.centre.iter().chain([&m.radius, &m.tube_radius]) {
                w.f32(*x);
            }
            for v in &m.vertices {
                for x in v.position.iter().chain(&v.normal).chain(&v.uv) {
                    w.f32(*x);
                }
            }
            for l in &m.levels {
                w.f32(l.error);
                w.f32(l.grow);
                w.f32(l.widen);
                w.u32(l.triangles.len() as u32);
                for (t, &mat) in l.triangles.iter().zip(&l.triangle_material) {
                    for &i in t {
                        w.u32(i);
                    }
                    w.u32(mat);
                }
            }
        }
        for p in &self.prototypes {
            w.u32(p.pieces.len() as u32);
            for pc in &p.pieces {
                w.u32(pc.mesh);
                w.affine(&pc.transform);
            }
        }
        for p in &self.placements {
            w.u32(p.prototype);
            w.affine(&p.transform);
        }
        let sum = fnv1a64(&w.0);
        w.0.extend_from_slice(&sum.to_le_bytes());
        let len = w.0.len() as u64;
        if len > MAX_ASSET_BYTES {
            return Err(SourceError::TooLarge(len));
        }
        Ok(w.0)
    }

    /// The header's cook revision, source hash and options hash, read without decoding the rest
    /// (whether a stored file is current). `None` when the bytes are not a Clade of this [`VERSION`].
    pub fn peek(bytes: &[u8]) -> Option<(u32, u64, u64)> {
        if bytes.len() < HEADER + FOOTER
            || bytes[0..4] != MAGIC
            || bytes[4..8] != VERSION.to_le_bytes()
        {
            return None;
        }
        let u64_at = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
        Some((
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            u64_at(16),
            u64_at(24),
        ))
    }

    /// Reads a file's bytes: checks the magic, version, size limit and checksum, then every index.
    pub fn decode(bytes: &[u8]) -> Result<Self, SourceError> {
        if bytes.len() as u64 > MAX_ASSET_BYTES {
            return Err(SourceError::TooLarge(bytes.len() as u64));
        }
        if bytes.len() < HEADER + FOOTER {
            return Err(if bytes.starts_with(&MAGIC) || bytes.len() < 4 {
                SourceError::Truncated
            } else {
                SourceError::NotASource
            });
        }
        if bytes[0..4] != MAGIC {
            return Err(SourceError::NotASource);
        }
        let (body, foot) = bytes.split_at(bytes.len() - FOOTER);
        let mut r = Reader { b: body, o: 4 };
        let version = r.u32()?;
        if version != VERSION {
            return Err(SourceError::Version(version));
        }
        if fnv1a64(body) != u64::from_le_bytes(foot.try_into().unwrap()) {
            return Err(SourceError::Checksum);
        }
        let mut plant = Clade {
            cook_revision: r.u32()?,
            ..Default::default()
        };
        let word = r.u32()?;
        plant.tuning = crate::thinning::PlantTuning::from_word(word)
            .ok_or_else(|| SourceError::Invalid(format!("plant word {word:#x}")))?;
        let lo = r.u32()? as u64;
        plant.source_hash = lo | (r.u32()? as u64) << 32;
        let lo = r.u32()? as u64;
        plant.options_hash = lo | (r.u32()? as u64) << 32;
        let counts = [r.u32()?, r.u32()?, r.u32()?, r.u32()?];
        for _ in 0..counts[0] {
            plant.materials.push(read_material(&mut r)?);
        }
        for _ in 0..counts[1] {
            let (nv, nl) = (r.u32()? as usize, r.u32()? as usize);
            r.need(20 + nv * 32)?;
            let centre = [r.f32_unchecked(), r.f32_unchecked(), r.f32_unchecked()];
            let (radius, tube_radius) = (r.f32_unchecked(), r.f32_unchecked());
            let vertices = (0..nv)
                .map(|_| {
                    let f: [f32; 8] = std::array::from_fn(|_| r.f32_unchecked());
                    SourceVertex {
                        position: [f[0], f[1], f[2]],
                        normal: [f[3], f[4], f[5]],
                        uv: [f[6], f[7]],
                    }
                })
                .collect();
            let mut levels = Vec::with_capacity(nl.min(64));
            for _ in 0..nl {
                let (error, grow, widen) = (r.f32()?, r.f32()?, r.f32()?);
                let nt = r.u32()? as usize;
                r.need(nt * 16)?;
                let mut l = CookedLevel {
                    triangles: Vec::with_capacity(nt),
                    triangle_material: Vec::with_capacity(nt),
                    error,
                    grow,
                    widen,
                };
                for _ in 0..nt {
                    l.triangles
                        .push([r.u32_unchecked(), r.u32_unchecked(), r.u32_unchecked()]);
                    l.triangle_material.push(r.u32_unchecked());
                }
                levels.push(l);
            }
            plant.meshes.push(CookedMesh {
                vertices,
                centre,
                radius,
                tube_radius,
                levels,
            });
        }
        for _ in 0..counts[2] {
            let n = r.u32()? as usize;
            r.need(n * 52)?;
            let pieces = (0..n)
                .map(|_| Piece {
                    mesh: r.u32_unchecked(),
                    transform: r.affine_unchecked(),
                })
                .collect();
            plant.prototypes.push(Prototype { pieces });
        }
        r.need(counts[3] as usize * 52)?;
        for _ in 0..counts[3] {
            plant.placements.push(Placement {
                prototype: r.u32_unchecked(),
                transform: r.affine_unchecked(),
            });
        }
        if r.o != body.len() {
            return Err(SourceError::Invalid(format!(
                "{} bytes after the placements",
                body.len() - r.o
            )));
        }
        plant.validate()?;
        Ok(plant)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::{MaterialRole, IDENTITY};

    fn sample() -> Clade {
        let v = |x: f32, y: f32| SourceVertex {
            position: [x, y, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv: [x, y],
        };
        let leaf = CookedMesh {
            vertices: vec![v(0.0, 0.0), v(1.0, 0.0), v(0.0, 1.0), v(1.0, 1.0)],
            centre: [0.5, 0.5, 0.0],
            radius: 0.71,
            tube_radius: 0.0,
            levels: vec![
                CookedLevel {
                    triangles: vec![[0, 1, 3], [0, 3, 2]],
                    triangle_material: vec![1, 1],
                    error: 0.0,
                    grow: 1.0,
                    widen: 1.0,
                },
                CookedLevel {
                    triangles: vec![[0, 1, 2]],
                    triangle_material: vec![1],
                    error: 0.4,
                    grow: 1.41,
                    widen: 1.0,
                },
            ],
        };
        let twig = CookedMesh {
            vertices: leaf.vertices.clone(),
            centre: [0.5; 3],
            radius: 0.7,
            tube_radius: 0.01,
            levels: vec![CookedLevel {
                triangles: vec![[0, 1, 2]],
                triangle_material: vec![0],
                error: 0.0,
                grow: 1.0,
                widen: 1.0,
            }],
        };
        Clade {
            cook_revision: 3,
            source_hash: 0x0123_4567_89ab_cdef,
            options_hash: 0xfeed_beef_0000_0001,
            tuning: crate::thinning::PlantTuning {
                exponents: [0.90234375, 1.0],
                twig_cap: 8.0,
                part_px: 1.5,
                twig_px: 0.75,
                max_boost: 6.0,
            },
            materials: vec![
                SourceMaterial {
                    name: "bark".into(),
                    role: MaterialRole::Solid,
                    albedo: "bark.png".into(),
                    base_color: [1.0; 3],
                    alpha_cutoff: None,
                    two_sided: false,
                    opacity: None,
                },
                SourceMaterial {
                    name: "leaf".into(),
                    role: MaterialRole::Foliage,
                    albedo: String::new(),
                    base_color: [0.2, 0.4, 0.1],
                    alpha_cutoff: Some(0.5),
                    two_sided: true,
                    opacity: None,
                },
            ],
            meshes: vec![twig, leaf],
            prototypes: vec![Prototype {
                pieces: vec![
                    Piece {
                        mesh: 0,
                        transform: IDENTITY,
                    },
                    Piece {
                        mesh: 1,
                        transform: IDENTITY,
                    },
                ],
            }],
            placements: vec![
                Placement {
                    prototype: 0,
                    transform: IDENTITY
                };
                2
            ],
        }
    }

    #[test]
    fn round_trip_is_exact_and_deterministic() {
        let p = sample();
        let a = p.encode().unwrap();
        assert_eq!(a, p.encode().unwrap());
        assert_eq!(Clade::decode(&a).unwrap(), p);
        assert_eq!(Clade::peek(&a), Some((3, p.source_hash, p.options_hash)));
        assert_eq!(p.drawn_triangles(), 2 * 3);
        assert_eq!(p.stored_triangles(), 4);
    }

    #[test]
    fn damage_and_bad_indices_are_refused() {
        let a = sample().encode().unwrap();
        let mut flipped = a.clone();
        flipped[60] ^= 1;
        assert_eq!(Clade::decode(&flipped), Err(SourceError::Checksum));
        assert_eq!(Clade::decode(&a[..a.len() - 5]), Err(SourceError::Checksum));
        assert_eq!(Clade::decode(&[0u8; 64]), Err(SourceError::NotASource));
        // Another version (before the plant word, before the opacities, or a later one) is refused, not
        // misread, and reads as stale.
        for v in [1u8, 2, 3, VERSION as u8 + 1] {
            let mut other = a.clone();
            other[4] = v;
            assert_eq!(Clade::decode(&other), Err(SourceError::Version(v as u32)));
            assert_eq!(Clade::peek(&other), None);
        }
        let mut p = sample();
        p.tuning.exponents[1] = 0.9;
        assert!(
            matches!(p.encode(), Err(SourceError::Invalid(_))),
            "off-grid exponents"
        );
        let mut p = sample();
        p.meshes[1].levels[1].triangles[0][1] = 9;
        assert!(matches!(p.encode(), Err(SourceError::Invalid(_))));
        let mut p = sample();
        p.meshes[0].levels.clear();
        assert!(matches!(p.encode(), Err(SourceError::Invalid(_))));
    }
}
