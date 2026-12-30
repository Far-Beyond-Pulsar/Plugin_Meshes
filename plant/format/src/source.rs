//! The instanced plant source, `.plantsrc` version 1, or 2 when a material holds its opacity (`docs/public/docs/engine-dev/geometry/clade.md`, "As built",
//! M1 "The instanced source format").
//!
//! Three levels, the structure plant libraries and generators author:
//!
//! - **meshes** (pieces): geometry in its own space, each triangle naming a material;
//! - **prototypes**: meshes placed in the prototype's space (a branch with its leaves is one bark
//!   mesh placed once and a few leaf meshes placed hundreds of times); a trunk is a prototype of
//!   one mesh;
//! - **placements**: prototypes placed in the plant's space.
//!
//! The cook takes the prototypes as the plant's parts (clusters) and their placements as part
//! instances; the pieces inside a prototype are the cluster's finest level. Nothing is
//! expanded: a 52 M-triangle beech is about 15 MB.
//!
//! # Layout (little-endian)
//!
//! | Bytes | Content |
//! |---|---|
//! | 32 | magic `MPSR`, version u32, flags u32 (0), counts u32 x 4 (materials, meshes, prototypes, placements), reserved u32 |
//! | per material | role u32, flags u32 (`ALPHA_TESTED` 1, `TWO_SIDED` 2, `OPACITY` 4), alpha cutoff f32, base colour 3 f32 (linear), name (u32 length, UTF-8), albedo (u32 length, UTF-8: a path relative to the file's folder, may be empty); with `OPACITY`: width u32, height u32, that many bytes |
//! | per mesh | vertex count u32, triangle count u32, vertices (position, normal, uv: 8 f32), triangles (3 indices and a material: 4 u32) |
//! | per prototype | piece count u32, pieces (mesh u32, transform 12 f32) |
//! | per placement | prototype u32, transform 12 f32 |
//! | 8 | FNV-1a 64 of everything before |
//!
//! A transform is the rows of a 3x4 matrix acting on column vectors (`world = m * [p, 1]`); a
//! negative determinant is a mirror image, kept as authored.
//!
//! # Disk limit
//!
//! A source is the user's asset (written beside the model it came from, or by a generator), so it
//! is never deleted by a budget; its size is bounded per file by [`MAX_SOURCE_BYTES`]: encoding
//! and decoding refuse anything larger.

use crate::fnv1a64;

pub const MAGIC: [u8; 4] = *b"MPSR";
pub const VERSION: u32 = 1;
/// The version of a source one of whose materials holds its [`Opacity`]; any other keeps [`VERSION`], byte for byte.
pub const VERSION_OPACITY: u32 = 2;
/// The file extension (`beech_B.plantsrc`).
pub const EXTENSION: &str = "plantsrc";
/// The largest source file written or read (`docs/public/docs/engine-dev/foundations/disk-usage.md`): 512 MiB. The largest
/// measured source, beech A, is 15 MB.
pub const MAX_SOURCE_BYTES: u64 = 512 << 20;

const HEADER: usize = 32;
const FOOTER: usize = 8;

/// A row-major 3x4 affine transform on column vectors.
pub type Affine = [[f32; 4]; 3];

pub const IDENTITY: Affine = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];

/// What a material is to the cook.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum MaterialRole {
    /// Bark, stems, anything solid: the skeleton's material.
    Solid = 0,
    /// Leaves, needles, flowers: thin surfaces (cards and thinning apply).
    Foliage = 1,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SourceMaterial {
    pub name: String,
    pub role: MaterialRole,
    /// Albedo texture, relative to the source file's folder; empty: none.
    pub albedo: String,
    /// Linear colour multiplying the albedo (the colour itself when there is no texture).
    pub base_color: [f32; 3],
    /// Samples whose albedo alpha is below this are not drawn.
    pub alpha_cutoff: Option<f32>,
    pub two_sided: bool,
    /// The albedo's alpha, which `alpha_cutoff` tests; `None`: not held, and the cook takes the whole surface as there.
    pub opacity: Option<Opacity>,
}

/// The longest side of an [`Opacity`].
pub const MAX_OPACITY_SIDE: u32 = 1024;

/// A texture's alpha, 0 to 255, row by row from uv (0, 0), repeating: what the cook needs of a cut-out's texture
/// to know how much of a leaf's surface is there.
#[derive(Clone, PartialEq, Eq)]
pub struct Opacity {
    pub width: u32,
    pub height: u32,
    pub alpha: Vec<u8>,
}

impl std::fmt::Debug for Opacity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Opacity({} x {})", self.width, self.height)
    }
}

impl Opacity {
    fn is_valid(&self) -> bool {
        let sides = 1..=MAX_OPACITY_SIDE;
        sides.contains(&self.width)
            && sides.contains(&self.height)
            && self.alpha.len() == self.width as usize * self.height as usize
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SourceVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SourceMesh {
    pub vertices: Vec<SourceVertex>,
    pub triangles: Vec<[u32; 3]>,
    /// One material index a triangle.
    pub triangle_material: Vec<u32>,
}

/// A mesh placed in a prototype's space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piece {
    pub mesh: u32,
    pub transform: Affine,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Prototype {
    pub pieces: Vec<Piece>,
}

/// A prototype placed in the plant's space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    pub prototype: u32,
    pub transform: Affine,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlantSource {
    pub materials: Vec<SourceMaterial>,
    pub meshes: Vec<SourceMesh>,
    pub prototypes: Vec<Prototype>,
    pub placements: Vec<Placement>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SourceError {
    NotASource,
    Version(u32),
    Truncated,
    Checksum,
    TooLarge(u64),
    /// An index out of range or a value that is not finite: what and where.
    Invalid(String),
}

impl std::fmt::Display for SourceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotASource => write!(f, "not a plant source (magic)"),
            Self::Version(v) => write!(f, "plant source version {v}, expected {VERSION}"),
            Self::Truncated => write!(f, "plant source truncated"),
            Self::Checksum => write!(f, "plant source checksum mismatch"),
            Self::TooLarge(n) => write!(
                f,
                "plant source of {n} bytes is over the {MAX_SOURCE_BYTES}-byte limit"
            ),
            Self::Invalid(why) => write!(f, "plant source invalid: {why}"),
        }
    }
}

impl std::error::Error for SourceError {}

const FLAG_ALPHA_TESTED: u32 = 1;
const FLAG_TWO_SIDED: u32 = 2;
const FLAG_OPACITY: u32 = 4;

impl PlantSource {
    /// Triangles drawn when every placement and piece is expanded.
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
                            .map_or(0, |m| m.triangles.len() as u64)
                    })
                    .sum()
            })
            .collect();
        self.placements
            .iter()
            .map(|p| per_proto.get(p.prototype as usize).copied().unwrap_or(0))
            .sum()
    }

    /// Triangles stored (each mesh once).
    pub fn stored_triangles(&self) -> u64 {
        self.meshes.iter().map(|m| m.triangles.len() as u64).sum()
    }

    /// Every index in range, every number finite, one material a triangle.
    pub fn validate(&self) -> Result<(), SourceError> {
        let bad = |why: String| Err(SourceError::Invalid(why));
        let finite = |m: &Affine| m.iter().flatten().all(|v| v.is_finite());
        if let Some(i) = self
            .materials
            .iter()
            .position(|m| m.opacity.as_ref().is_some_and(|o| !o.is_valid()))
        {
            return bad(format!("material {i}: an opacity of the wrong size"));
        }
        for (i, m) in self.meshes.iter().enumerate() {
            if m.triangle_material.len() != m.triangles.len() {
                return bad(format!(
                    "mesh {i}: {} materials for {} triangles",
                    m.triangle_material.len(),
                    m.triangles.len()
                ));
            }
            if let Some(t) = m
                .triangles
                .iter()
                .find(|t| t.iter().any(|&v| v as usize >= m.vertices.len()))
            {
                return bad(format!(
                    "mesh {i}: triangle {t:?} past {} vertices",
                    m.vertices.len()
                ));
            }
            if let Some(&mat) = m
                .triangle_material
                .iter()
                .find(|&&k| k as usize >= self.materials.len())
            {
                return bad(format!(
                    "mesh {i}: material {mat} past {}",
                    self.materials.len()
                ));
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
        }
        for (i, p) in self.prototypes.iter().enumerate() {
            for pc in &p.pieces {
                if pc.mesh as usize >= self.meshes.len() || !finite(&pc.transform) {
                    return bad(format!("prototype {i}: piece {pc:?}"));
                }
            }
        }
        for (i, p) in self.placements.iter().enumerate() {
            if p.prototype as usize >= self.prototypes.len() || !finite(&p.transform) {
                return bad(format!("placement {i}: {p:?}"));
            }
        }
        Ok(())
    }

    /// The file's bytes. Refuses an invalid source or one over [`MAX_SOURCE_BYTES`].
    pub fn encode(&self) -> Result<Vec<u8>, SourceError> {
        self.validate()?;
        let mut w = Writer(Vec::with_capacity(self.encoded_len_estimate()));
        w.0.extend_from_slice(&MAGIC);
        w.u32(if self.materials.iter().any(|m| m.opacity.is_some()) {
            VERSION_OPACITY
        } else {
            VERSION
        });
        w.u32(0);
        for n in [
            self.materials.len(),
            self.meshes.len(),
            self.prototypes.len(),
            self.placements.len(),
        ] {
            w.u32(n as u32);
        }
        w.u32(0);
        debug_assert_eq!(w.0.len(), HEADER);
        for m in &self.materials {
            write_material(&mut w, m);
        }
        for m in &self.meshes {
            w.u32(m.vertices.len() as u32);
            w.u32(m.triangles.len() as u32);
            for v in &m.vertices {
                for x in v.position.iter().chain(&v.normal).chain(&v.uv) {
                    w.f32(*x);
                }
            }
            for (t, &mat) in m.triangles.iter().zip(&m.triangle_material) {
                for &i in t {
                    w.u32(i);
                }
                w.u32(mat);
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
        if len > MAX_SOURCE_BYTES {
            return Err(SourceError::TooLarge(len));
        }
        Ok(w.0)
    }

    fn encoded_len_estimate(&self) -> usize {
        HEADER
            + FOOTER
            + self
                .meshes
                .iter()
                .map(|m| 8 + m.vertices.len() * 32 + m.triangles.len() * 16)
                .sum::<usize>()
            + self
                .prototypes
                .iter()
                .map(|p| 4 + p.pieces.len() * 52)
                .sum::<usize>()
            + self.placements.len() * 52
    }

    /// Reads a file's bytes: checks the magic, version, size limit and checksum, then every index.
    pub fn decode(bytes: &[u8]) -> Result<Self, SourceError> {
        if bytes.len() as u64 > MAX_SOURCE_BYTES {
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
        if version != VERSION && version != VERSION_OPACITY {
            return Err(SourceError::Version(version));
        }
        if fnv1a64(body) != u64::from_le_bytes(foot.try_into().unwrap()) {
            return Err(SourceError::Checksum);
        }
        let _flags = r.u32()?;
        let counts = [r.u32()?, r.u32()?, r.u32()?, r.u32()?];
        let _reserved = r.u32()?;
        let mut src = PlantSource::default();
        for _ in 0..counts[0] {
            src.materials.push(read_material(&mut r)?);
        }
        for _ in 0..counts[1] {
            let (nv, nt) = (r.u32()? as usize, r.u32()? as usize);
            r.need(nv * 32 + nt * 16)?;
            let mut m = SourceMesh {
                vertices: Vec::with_capacity(nv),
                triangles: Vec::with_capacity(nt),
                triangle_material: Vec::with_capacity(nt),
            };
            for _ in 0..nv {
                let f: [f32; 8] = std::array::from_fn(|_| r.f32_unchecked());
                m.vertices.push(SourceVertex {
                    position: [f[0], f[1], f[2]],
                    normal: [f[3], f[4], f[5]],
                    uv: [f[6], f[7]],
                });
            }
            for _ in 0..nt {
                m.triangles
                    .push([r.u32_unchecked(), r.u32_unchecked(), r.u32_unchecked()]);
                m.triangle_material.push(r.u32_unchecked());
            }
            src.meshes.push(m);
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
            src.prototypes.push(Prototype { pieces });
        }
        r.need(counts[3] as usize * 52)?;
        for _ in 0..counts[3] {
            src.placements.push(Placement {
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
        src.validate()?;
        Ok(src)
    }
}

/// A material as both Clade files write it.
pub(crate) fn write_material(w: &mut Writer, m: &SourceMaterial) {
    w.u32(m.role as u32);
    w.u32(
        if m.alpha_cutoff.is_some() {
            FLAG_ALPHA_TESTED
        } else {
            0
        } | if m.two_sided { FLAG_TWO_SIDED } else { 0 }
            | if m.opacity.is_some() { FLAG_OPACITY } else { 0 },
    );
    w.f32(m.alpha_cutoff.unwrap_or(0.0));
    for c in m.base_color {
        w.f32(c);
    }
    w.str(&m.name);
    w.str(&m.albedo);
    if let Some(o) = &m.opacity {
        w.u32(o.width);
        w.u32(o.height);
        w.0.extend_from_slice(&o.alpha);
    }
}

pub(crate) fn read_material(r: &mut Reader) -> Result<SourceMaterial, SourceError> {
    let role = match r.u32()? {
        0 => MaterialRole::Solid,
        1 => MaterialRole::Foliage,
        other => return Err(SourceError::Invalid(format!("material role {other}"))),
    };
    let flags = r.u32()?;
    let cutoff = r.f32()?;
    let base_color = [r.f32()?, r.f32()?, r.f32()?];
    let name = r.str()?;
    let albedo = r.str()?;
    let opacity = if flags & FLAG_OPACITY != 0 {
        let (width, height) = (r.u32()?, r.u32()?);
        if width.max(height) > MAX_OPACITY_SIDE {
            return Err(SourceError::Invalid(format!(
                "an opacity of {width} x {height}"
            )));
        }
        let n = width as usize * height as usize;
        r.need(n)?;
        let alpha = r.b[r.o..r.o + n].to_vec();
        r.o += n;
        Some(Opacity {
            width,
            height,
            alpha,
        })
    } else {
        None
    };
    Ok(SourceMaterial {
        name,
        role,
        albedo,
        base_color,
        alpha_cutoff: (flags & FLAG_ALPHA_TESTED != 0).then_some(cutoff),
        two_sided: flags & FLAG_TWO_SIDED != 0,
        opacity,
    })
}

pub(crate) struct Writer(pub(crate) Vec<u8>);

impl Writer {
    pub(crate) fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub(crate) fn f32(&mut self, v: f32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub(crate) fn str(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.0.extend_from_slice(s.as_bytes());
    }
    pub(crate) fn affine(&mut self, m: &Affine) {
        for v in m.iter().flatten() {
            self.f32(*v);
        }
    }
}

pub(crate) struct Reader<'a> {
    pub(crate) b: &'a [u8],
    pub(crate) o: usize,
}

impl Reader<'_> {
    pub(crate) fn need(&self, n: usize) -> Result<(), SourceError> {
        if self.b.len().saturating_sub(self.o) < n {
            Err(SourceError::Truncated)
        } else {
            Ok(())
        }
    }
    pub(crate) fn u32(&mut self) -> Result<u32, SourceError> {
        self.need(4)?;
        Ok(self.u32_unchecked())
    }
    pub(crate) fn f32(&mut self) -> Result<f32, SourceError> {
        Ok(f32::from_bits(self.u32()?))
    }
    /// After [`Self::need`] covered it.
    pub(crate) fn u32_unchecked(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.b[self.o..self.o + 4].try_into().unwrap());
        self.o += 4;
        v
    }
    pub(crate) fn f32_unchecked(&mut self) -> f32 {
        f32::from_bits(self.u32_unchecked())
    }
    pub(crate) fn affine_unchecked(&mut self) -> Affine {
        std::array::from_fn(|_| std::array::from_fn(|_| self.f32_unchecked()))
    }
    pub(crate) fn str(&mut self) -> Result<String, SourceError> {
        let n = self.u32()? as usize;
        self.need(n)?;
        let s = std::str::from_utf8(&self.b[self.o..self.o + n])
            .map_err(|_| SourceError::Invalid("a name is not UTF-8".into()))?;
        self.o += n;
        Ok(s.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> PlantSource {
        let quad = SourceMesh {
            vertices: (0..4)
                .map(|i| SourceVertex {
                    position: [(i & 1) as f32, (i >> 1) as f32, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [(i & 1) as f32, (i >> 1) as f32],
                })
                .collect(),
            triangles: vec![[0, 1, 3], [0, 3, 2]],
            triangle_material: vec![1, 1],
        };
        let stem = SourceMesh {
            vertices: quad.vertices.clone(),
            triangles: vec![[0, 1, 2]],
            triangle_material: vec![0],
        };
        let shift = |x: f32| {
            [
                [1.0, 0.0, 0.0, x],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ]
        };
        let mirror = [
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        PlantSource {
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
                    albedo: "leaf.png".into(),
                    base_color: [0.2, 0.4, 0.1],
                    alpha_cutoff: Some(0.5),
                    two_sided: true,
                    opacity: None,
                },
            ],
            meshes: vec![stem, quad],
            prototypes: vec![
                Prototype {
                    pieces: vec![Piece {
                        mesh: 0,
                        transform: IDENTITY,
                    }],
                },
                Prototype {
                    pieces: vec![
                        Piece {
                            mesh: 0,
                            transform: IDENTITY,
                        },
                        Piece {
                            mesh: 1,
                            transform: shift(1.0),
                        },
                        Piece {
                            mesh: 1,
                            transform: mirror,
                        },
                    ],
                },
            ],
            placements: vec![
                Placement {
                    prototype: 0,
                    transform: IDENTITY,
                },
                Placement {
                    prototype: 1,
                    transform: shift(2.0),
                },
                Placement {
                    prototype: 1,
                    transform: shift(-2.0),
                },
            ],
        }
    }

    #[test]
    fn round_trip_is_exact_and_deterministic() {
        let s = sample();
        let a = s.encode().unwrap();
        assert_eq!(a, s.encode().unwrap(), "same input, same bytes");
        assert_eq!(PlantSource::decode(&a).unwrap(), s);
        assert_eq!(s.stored_triangles(), 3);
        assert_eq!(s.drawn_triangles(), 1 + 2 * 5);
    }

    /// A material's opacity is kept; a source without one is written as before there were any.
    #[test]
    fn an_opacity_round_trips_and_one_of_the_wrong_size_is_refused() {
        let plain = sample().encode().unwrap();
        assert_eq!(plain[4..8], VERSION.to_le_bytes());
        let mut s = sample();
        s.materials[1].opacity = Some(Opacity {
            width: 3,
            height: 2,
            alpha: vec![0, 1, 127, 128, 254, 255],
        });
        let bytes = s.encode().unwrap();
        assert_eq!(bytes[4..8], VERSION_OPACITY.to_le_bytes());
        assert_eq!(PlantSource::decode(&bytes).unwrap(), s);
        s.materials[1].opacity = Some(Opacity {
            width: 3,
            height: 2,
            alpha: vec![0; 5],
        });
        assert!(matches!(s.encode(), Err(SourceError::Invalid(_))));
    }

    #[test]
    fn damage_is_refused() {
        let a = sample().encode().unwrap();
        let mut flipped = a.clone();
        flipped[40] ^= 1;
        assert_eq!(PlantSource::decode(&flipped), Err(SourceError::Checksum));
        assert_eq!(
            PlantSource::decode(&a[..a.len() - 3]),
            Err(SourceError::Checksum)
        );
        assert_eq!(PlantSource::decode(b"MPSR"), Err(SourceError::Truncated));
        assert_eq!(
            PlantSource::decode(&[0u8; 64]),
            Err(SourceError::NotASource)
        );
        let mut v2 = a.clone();
        v2[4] = 3;
        assert_eq!(PlantSource::decode(&v2), Err(SourceError::Version(3)));
    }

    #[test]
    fn out_of_range_indices_are_refused() {
        let mut s = sample();
        s.placements[0].prototype = 9;
        assert!(matches!(s.encode(), Err(SourceError::Invalid(_))));
        let mut s = sample();
        s.meshes[1].triangles[0][2] = 4;
        assert!(matches!(s.encode(), Err(SourceError::Invalid(_))));
        let mut s = sample();
        s.meshes[0].triangle_material[0] = 2;
        assert!(matches!(s.encode(), Err(SourceError::Invalid(_))));
    }
}
