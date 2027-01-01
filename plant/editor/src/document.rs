//! The Clade editor's document: one plant's files read and summarised, with no UI
//! (`docs/public/docs/engine-dev/geometry/clade-editor-plan.md`).
//!
//! ```text
//! <name>.plantsrc   the instanced source (read, decoded)            -> Document::source
//! <name>.clade      its cooked levels (beside it, else the cache)    -> Document::cooked
//! <name>.cladevg    its composed form (the same places)              -> Document::composed
//! cook report       the refused levels and acceptance numbers        -> Document::report
//! ```
//!
//! [`Document::open`] reads everything once, in the editor task that loads the tab, and keeps the
//! decoded files and a few per-prototype summaries. It never expands the plant (beech draws 52 M
//! triangles). What the editor shows of it is [`crate::model`]'s.
//!
//! A file that does not read (damaged, truncated, another version) never fails the document:
//! it becomes a [`Document::problems`] line and the tab opens read-only with what did read.

use std::path::{Path, PathBuf};

use helio_clade_build::cook::{COOK_REVISION, OPTIONS_HASH, kind_of, shape_of};
use helio_clade_build::report::{CookReport, PieceKind, REPORT_EXTENSION, ReportStamp};
use helio_clade_build::source::compose;
use helio_clade_format::cooked::Clade;
use helio_clade_format::source::{Affine, PlantSource, SourceMaterial};
use meshes_component::clade_store::{Store, Wanted, is_current};
use meshes_component::clade_vg::ComposedPlant;

/// A file the document read, and how large it is.
#[derive(Clone, Debug, PartialEq)]
pub struct FileInfo {
    pub path: PathBuf,
    pub bytes: u64,
}

/// Whether a derived file is what the current source and cooks would make.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Freshness {
    Current,
    /// Made from another source, cook revision or options: the next preparation rewrites it.
    Stale,
    /// There is no source to compare with.
    Unknown,
}

impl Freshness {
    pub fn label(self) -> &'static str {
        match self {
            Self::Current => "current",
            Self::Stale => "stale",
            Self::Unknown => "unknown (no source)",
        }
    }
}

pub struct SourceFile {
    pub info: FileInfo,
    /// `helio_clade_format::fnv1a64` of its bytes (the cook key's source hash).
    pub hash: u64,
    pub plant: PlantSource,
}

pub struct CookedFile {
    pub info: FileInfo,
    pub plant: Clade,
    pub freshness: Freshness,
    /// Per mesh: its kind, offset radius and needle axis, as the cook derived them.
    pub pieces: Vec<PieceInfo>,
}

pub struct ComposedFile {
    pub info: FileInfo,
    pub plant: ComposedPlant,
    pub freshness: Freshness,
}

/// What the cook made of one cooked mesh, derived from the file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PieceInfo {
    pub kind: PieceKind,
    pub offset_radius: f32,
    pub needle: bool,
}

/// One prototype of the plant (pieces grouped by mesh).
#[derive(Clone, Debug, PartialEq)]
pub struct PrototypeInfo {
    /// `(mesh, how many times the prototype places it)`, by mesh index.
    pub meshes: Vec<(u32, u32)>,
    pub pieces: u32,
    pub placements: u32,
    /// Triangles of one instance with every piece at level `k` (its coarsest when it has fewer).
    pub triangles_per_level: Vec<u64>,
    /// Bounding sphere in the prototype's space: centre, radius.
    pub sphere: ([f32; 3], f32),
    /// Pieces by kind (cooked only): tubes, leaves (and needles), other.
    pub tubes: u32,
    pub leaves: u32,
}

/// Axis-aligned bounds of the whole plant (every placed piece's box), plant units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Bounds {
    /// The vertical (y) extent.
    pub fn height(&self) -> f32 {
        self.max[1] - self.min[1]
    }
    /// Half the larger horizontal (x or z) extent.
    pub fn crown_radius(&self) -> f32 {
        0.5 * (self.max[0] - self.min[0]).max(self.max[2] - self.min[2])
    }
}

/// One plant's files, decoded.
pub struct Document {
    /// The file the tab is for: the source, or the cooked file when it has none.
    pub path: PathBuf,
    pub source: Option<SourceFile>,
    pub cooked: Option<CookedFile>,
    pub composed: Option<ComposedFile>,
    /// The cook's decisions, when the document has them (the file beside the `.clade`).
    pub report: Option<CookReport>,
    /// Why there is no report, when there is a cooked file but no report of its cook.
    pub report_note: Option<String>,
    /// The project root, so paths are shown relative to it.
    pub root: Option<PathBuf>,
    /// Files that did not read, and why.
    pub problems: Vec<String>,
    /// Why nothing here can be cooked again (no source), if so.
    pub read_only: Option<String>,
    /// Per material: whether its albedo resolves beside the source.
    pub albedo_found: Vec<bool>,
    pub prototypes: Vec<PrototypeInfo>,
    /// Per placement: the expanded (placement, piece) index of its first piece, which its thinning
    /// rank offset is hashed from (`helio_clade_format::thinning::placement_offset`).
    pub rank_base: Vec<u32>,
    pub bounds: Option<Bounds>,
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    engine_fs::virtual_fs::read_file(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn exists(path: &Path) -> bool {
    engine_fs::virtual_fs::exists(path).unwrap_or(false)
}

/// The cook report beside a `.clade` (`<name>.cladereport`), when it is of that file's cook; else
/// why there is none. A report of another cook is never shown.
fn read_report(clade: &Path, stamp: ReportStamp) -> (Option<CookReport>, Option<String>) {
    let path = clade.with_extension(REPORT_EXTENSION);
    if !exists(&path) {
        return (
            None,
            Some("not written for this cook (an older cook); recook to see refused levels".into()),
        );
    }
    match read(&path).and_then(|bytes| CookReport::decode(&bytes)) {
        Ok((s, report)) if s == stamp => (Some(report), None),
        Ok(_) => (
            None,
            Some(format!(
                "{} is of another cook; recook to see refused levels",
                name(&path)
            )),
        ),
        Err(e) => (None, Some(format!("{}: {e}", name(&path)))),
    }
}

fn name(path: &Path) -> String {
    path.file_name().map_or_else(
        || path.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    )
}

impl Document {
    /// Reads the plant at `path` (a `.plantsrc`, or a `.clade` whose source is beside it or
    /// missing) and its derived files; `project` (its root) gives the clade cache. Disk work:
    /// call it from an editor task.
    pub fn open(path: &Path, project: Option<&Path>) -> Self {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let source_path = if ext == helio_clade_format::source::EXTENSION {
            Some(path.to_path_buf())
        } else {
            let beside = path.with_extension(helio_clade_format::source::EXTENSION);
            exists(&beside).then_some(beside)
        };
        let mut problems = Vec::new();
        let source_bytes = source_path
            .as_deref()
            .and_then(|p| read(p).map_err(|e| problems.push(e)).ok());
        let source = source_path
            .as_deref()
            .zip(source_bytes.as_deref())
            .and_then(|(p, bytes)| match PlantSource::decode(bytes) {
                Ok(plant) => Some(SourceFile {
                    info: FileInfo {
                        path: p.to_path_buf(),
                        bytes: bytes.len() as u64,
                    },
                    hash: helio_clade_format::fnv1a64(bytes),
                    plant,
                }),
                Err(e) => {
                    problems.push(format!("{}: {e}", name(p)));
                    None
                }
            });

        // The cooked and composed files: from the store of the source, or the file opened.
        // The edit layer is part of what is current; with one that does not read, nothing is.
        let layer_hash = source.as_ref().and_then(|s| {
            meshes_component::clade_prepare::layer_of(&s.info.path)
                .map(|l| l.cook_hash())
                .map_err(|e| problems.push(e))
                .ok()
        });
        let wanted = source.as_ref().map(|s| Wanted {
            cook_revision: COOK_REVISION,
            options_hash: OPTIONS_HASH ^ layer_hash.unwrap_or(0),
            source_hash: s.hash,
        });
        let store = source_path.as_deref().map(|p| Store::of(p, project));
        let cooked_bytes: Option<(PathBuf, Vec<u8>)> = match &store {
            Some(store) => first_present(&store_places(store)),
            None => read(path)
                .map(|b| (path.to_path_buf(), b))
                .map_err(|e| problems.push(e))
                .ok(),
        };
        let cooked = cooked_bytes.and_then(|(p, bytes)| match Clade::decode(&bytes) {
            Ok(plant) => {
                let freshness = match wanted {
                    Some(w) if layer_hash.is_some() && is_current(&bytes, w) => Freshness::Current,
                    Some(_) => Freshness::Stale,
                    None => Freshness::Unknown,
                };
                let pieces = (0..plant.meshes.len())
                    .map(|i| {
                        let shape = shape_of(&plant, i);
                        PieceInfo {
                            kind: kind_of(&plant, i, &shape),
                            offset_radius: shape.offset_radius,
                            needle: shape.needle_axis.is_some(),
                        }
                    })
                    .collect();
                Some(CookedFile {
                    info: FileInfo {
                        path: p,
                        bytes: bytes.len() as u64,
                    },
                    plant,
                    freshness,
                    pieces,
                })
            }
            Err(e) => {
                problems.push(format!("{}: {e}", name(&p)));
                None
            }
        });
        let composed_store = match &store {
            Some(store) => Some(store.composed()),
            None => Some(Store {
                beside: path.with_extension(meshes_component::clade_vg::EXTENSION),
                cache: None,
            }),
        };
        // The preparer's own test of the composed file (one owner of "current").
        let current_composed =
            source
                .as_ref()
                .zip(source_bytes.as_deref())
                .and_then(|(s, bytes)| {
                    meshes_component::clade_prepare::current_composed(project, &s.info.path, bytes)
                });
        drop(source_bytes);
        let composed = composed_store.and_then(|cs| {
            let (p, bytes, freshness) = match current_composed {
                // The preparer's own test said it is current; it read the first current file.
                Some(bytes) => {
                    let len = bytes.len() as u64;
                    let p = store_places(&cs)
                        .into_iter()
                        .find(|p| engine_fs::virtual_fs::metadata(p).is_ok_and(|m| m.size == len))
                        .unwrap_or_else(|| cs.beside.clone());
                    (p, bytes, Freshness::Current)
                }
                None => {
                    let (p, bytes) = first_present(&store_places(&cs))?;
                    (
                        p,
                        bytes,
                        if source.is_some() {
                            Freshness::Stale
                        } else {
                            Freshness::Unknown
                        },
                    )
                }
            };
            match ComposedPlant::decode(&bytes) {
                Ok(plant) => Some(ComposedFile {
                    info: FileInfo {
                        path: p,
                        bytes: bytes.len() as u64,
                    },
                    plant,
                    freshness,
                }),
                Err(e) => {
                    problems.push(format!("{}: {e}", name(&p)));
                    None
                }
            }
        });

        let read_only = source.is_none().then(|| match &source_path {
            Some(p) => format!("{} does not read: cannot re-cook", name(p)),
            None => "no source: cannot re-cook".to_string(),
        });
        let (report, report_note) = match &cooked {
            Some(c) => read_report(&c.info.path, ReportStamp::of(&c.plant)),
            None => (None, None),
        };
        let mut doc = Document {
            path: source_path.unwrap_or_else(|| path.to_path_buf()),
            source,
            cooked,
            composed,
            report,
            report_note,
            root: project.map(Path::to_path_buf),
            problems,
            read_only,
            albedo_found: Vec::new(),
            prototypes: Vec::new(),
            rank_base: Vec::new(),
            bounds: None,
        };
        let folder = doc.path.parent().map(Path::to_path_buf).unwrap_or_default();
        doc.albedo_found = doc
            .materials()
            .iter()
            .map(|m| !m.albedo.is_empty() && exists(&folder.join(&m.albedo)))
            .collect();
        doc.summarise();
        doc
    }

    /// The materials (the cooked file's when there is one: the cook copies the source's).
    pub fn materials(&self) -> &[SourceMaterial] {
        match (&self.cooked, &self.source) {
            (Some(c), _) => &c.plant.materials,
            (None, Some(s)) => &s.plant.materials,
            (None, None) => &[],
        }
    }

    fn structure(&self) -> Option<Structure> {
        let placements = self.placements();
        // The cooked pieces, while the cooked file has the source's prototypes (a stale file of
        // another prototype count is not mixed in).
        let cooked = self.cooked.as_ref().filter(|c| {
            self.source
                .as_ref()
                .is_none_or(|s| s.plant.prototypes.len() == c.plant.prototypes.len())
        });
        if let Some(c) = cooked {
            let p = &c.plant;
            return Some(Structure {
                prototypes: p
                    .prototypes
                    .iter()
                    .map(|pr| pr.pieces.iter().map(|pc| (pc.mesh, pc.transform)).collect())
                    .collect(),
                placements,
                mesh_levels: p
                    .meshes
                    .iter()
                    .map(|m| m.levels.iter().map(|l| l.triangles.len() as u64).collect())
                    .collect(),
                mesh_points: p
                    .meshes
                    .iter()
                    .map(|m| m.vertices.iter().map(|v| v.position).collect())
                    .collect(),
            });
        }
        let p = &self.source.as_ref()?.plant;
        Some(Structure {
            prototypes: p
                .prototypes
                .iter()
                .map(|pr| pr.pieces.iter().map(|pc| (pc.mesh, pc.transform)).collect())
                .collect(),
            placements,
            mesh_levels: p
                .meshes
                .iter()
                .map(|m| vec![m.triangles.len() as u64])
                .collect(),
            mesh_points: p
                .meshes
                .iter()
                .map(|m| m.vertices.iter().map(|v| v.position).collect())
                .collect(),
        })
    }

    fn summarise(&mut self) {
        let Some(s) = self.structure() else { return };
        let boxes: Vec<Option<Bounds>> = s.mesh_points.iter().map(|pts| aabb(pts)).collect();
        let mut placements_of = vec![0u32; s.prototypes.len()];
        for &(p, _) in &s.placements {
            placements_of[p as usize] += 1;
        }
        let kinds = self
            .cooked
            .as_ref()
            .map(|c| c.pieces.iter().map(|p| p.kind).collect::<Vec<_>>());
        let prototypes = s
            .prototypes
            .iter()
            .enumerate()
            .map(|(i, pieces)| {
                let mut meshes: Vec<(u32, u32)> = Vec::new();
                for &(m, _) in pieces {
                    match meshes.iter_mut().find(|e| e.0 == m) {
                        Some(e) => e.1 += 1,
                        None => meshes.push((m, 1)),
                    }
                }
                meshes.sort_unstable();
                let depth = pieces
                    .iter()
                    .map(|&(m, _)| s.mesh_levels[m as usize].len())
                    .max()
                    .unwrap_or(0);
                let triangles_per_level = (0..depth)
                    .map(|k| {
                        pieces
                            .iter()
                            .map(|&(m, _)| {
                                let l = &s.mesh_levels[m as usize];
                                l[k.min(l.len() - 1)]
                            })
                            .sum::<u64>()
                    })
                    .collect();
                let mut b: Option<Bounds> = None;
                for &(m, t) in pieces {
                    if let Some(mb) = boxes[m as usize] {
                        b = Some(union(b, transform_box(&mb, &t)));
                    }
                }
                let sphere = b.map_or(([0.0; 3], 0.0), |b| {
                    let c: [f32; 3] = std::array::from_fn(|k| 0.5 * (b.min[k] + b.max[k]));
                    let r = (0..3)
                        .map(|k| (0.5 * (b.max[k] - b.min[k])).powi(2))
                        .sum::<f32>()
                        .sqrt();
                    (c, r)
                });
                let count = |want: &[PieceKind]| {
                    kinds.as_ref().map_or(0, |k| {
                        pieces
                            .iter()
                            .filter(|&&(m, _)| want.contains(&k[m as usize]))
                            .count() as u32
                    })
                };
                PrototypeInfo {
                    meshes,
                    pieces: pieces.len() as u32,
                    placements: placements_of[i],
                    triangles_per_level,
                    sphere,
                    tubes: count(&[PieceKind::Tube]),
                    leaves: count(&[PieceKind::Leaf, PieceKind::Needle]),
                }
            })
            .collect();
        let mut rank = 0u32;
        let rank_base = s
            .placements
            .iter()
            .map(|&(p, _)| {
                let r = rank;
                rank += s.prototypes[p as usize].len() as u32;
                r
            })
            .collect();
        // Plant bounds: every placed piece's box (beech: 168 k boxes, never its 52 M triangles).
        let mut bounds = None;
        for &(p, t) in &s.placements {
            for &(m, pt) in &s.prototypes[p as usize] {
                if let Some(mb) = boxes[m as usize] {
                    bounds = Some(union(bounds, transform_box(&mb, &compose(&t, &pt))));
                }
            }
        }
        self.prototypes = prototypes;
        self.rank_base = rank_base;
        self.bounds = bounds;
    }

    /// The placements: the source's (authored, what an edit changes), else the cooked file's.
    pub fn placements(&self) -> Vec<(u32, Affine)> {
        match (&self.source, &self.cooked) {
            (Some(s), _) => s
                .plant
                .placements
                .iter()
                .map(|p| (p.prototype, p.transform))
                .collect(),
            (None, Some(c)) => c
                .plant
                .placements
                .iter()
                .map(|p| (p.prototype, p.transform))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// One line on the cooked file: what the cooked file is against the source, and its cook revision.
    pub fn chip(&self) -> String {
        match &self.cooked {
            Some(c) => format!(
                ".clade {}  rev {}",
                c.freshness.label(),
                c.plant.cook_revision
            ),
            None => ".clade not cooked".to_string(),
        }
    }
}

/// The plant's structure, whichever file gave it.
struct Structure {
    prototypes: Vec<Vec<(u32, Affine)>>,
    placements: Vec<(u32, Affine)>,
    /// Per mesh, triangles per level (the source: one level).
    mesh_levels: Vec<Vec<u64>>,
    mesh_points: Vec<Vec<[f32; 3]>>,
}

fn store_places(store: &Store) -> Vec<PathBuf> {
    std::iter::once(store.beside.clone())
        .chain(store.cache.clone())
        .collect()
}

/// The first of `places` that exists, read.
fn first_present(places: &[PathBuf]) -> Option<(PathBuf, Vec<u8>)> {
    places
        .iter()
        .find(|p| exists(p))
        .and_then(|p| read(p).ok().map(|b| (p.clone(), b)))
}

fn aabb(points: &[[f32; 3]]) -> Option<Bounds> {
    let first = points.first()?;
    let mut b = Bounds {
        min: *first,
        max: *first,
    };
    for p in points {
        for k in 0..3 {
            b.min[k] = b.min[k].min(p[k]);
            b.max[k] = b.max[k].max(p[k]);
        }
    }
    Some(b)
}

fn union(a: Option<Bounds>, b: Bounds) -> Bounds {
    match a {
        None => b,
        Some(a) => Bounds {
            min: std::array::from_fn(|k| a.min[k].min(b.min[k])),
            max: std::array::from_fn(|k| a.max[k].max(b.max[k])),
        },
    }
}

/// The box around `b` transformed by `t` (centre moved, half extents through `|t|`).
fn transform_box(b: &Bounds, t: &Affine) -> Bounds {
    let c: [f32; 3] = std::array::from_fn(|k| 0.5 * (b.min[k] + b.max[k]));
    let h: [f32; 3] = std::array::from_fn(|k| 0.5 * (b.max[k] - b.min[k]));
    let wc: [f32; 3] =
        std::array::from_fn(|r| t[r][0] * c[0] + t[r][1] * c[1] + t[r][2] * c[2] + t[r][3]);
    let wh: [f32; 3] =
        std::array::from_fn(|r| t[r][0].abs() * h[0] + t[r][1].abs() * h[1] + t[r][2].abs() * h[2]);
    Bounds {
        min: std::array::from_fn(|k| wc[k] - wh[k]),
        max: std::array::from_fn(|k| wc[k] + wh[k]),
    }
}

/// `52455966` -> `52,455,966`.
pub fn group(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
#[path = "document_tests.rs"]
pub(crate) mod tests;
