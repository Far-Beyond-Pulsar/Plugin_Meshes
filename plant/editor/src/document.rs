//! The Clade editor's document: one plant's files read and summarised, with no UI
//! (`.agents/CLADE_EDITOR_PLAN.md`, section 4, phase C0).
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
//! triangles). The tree ([`Document::rows`]), the properties ([`Document::properties`]) and the
//! stats ([`Document::stats`]) are views over it, read-only in C0.
//!
//! A file that does not read (damaged, truncated, another version) never fails the document:
//! it becomes a [`Document::problems`] line and the tab opens read-only with what did read.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use helio_clade_build::cook::{kind_of, largest_scale, shape_of, COOK_REVISION, OPTIONS_HASH};
use helio_clade_build::source::{compose, det3};
use helio_clade_build::report::{CookReport, PieceKind, ReportStamp, Verdict, REPORT_EXTENSION};
use helio_clade_format::cooked::Clade;
use helio_clade_format::source::{Affine, MaterialRole, PlantSource, SourceMaterial};
use meshes_component::clade_store::{is_current, Store, Wanted};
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

/// One prototype of the plant as the tree shows it (pieces grouped by mesh).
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

/// A node of the plant tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Node {
    Plant,
    Materials,
    Material(u32),
    Prototypes,
    Prototype(u32),
    /// A mesh placed in a prototype (`count` times; the pieces of one mesh are one row).
    Piece { prototype: u32, mesh: u32 },
    /// Level `level` the cook built for `mesh` (with a report: every one, refused ones too).
    Level { prototype: u32, mesh: u32, level: u32 },
    Placements,
    PlacementsOf(u32),
    Placement(u32),
}

/// One visible row of the tree.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub node: Node,
    pub depth: u32,
    pub label: String,
    pub detail: String,
    pub expandable: bool,
    /// Greyed: a level the cook refused.
    pub dimmed: bool,
}

/// A labelled value of the Properties and Stats panels.
pub type Field = (String, String);

/// One plant's files, decoded.
pub struct Document {
    /// The file the tab is for: the source, or the cooked file when it has none.
    pub path: PathBuf,
    pub source: Option<SourceFile>,
    pub cooked: Option<CookedFile>,
    pub composed: Option<ComposedFile>,
    /// The cook's decisions, when the document has them (a cook it asked for, phase C4).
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
    /// Per placement: its first thinning rank (the expanded (placement, piece) index).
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
        return (None, Some("not written for this cook (an older cook); recook to see refused levels".into()));
    }
    match read(&path).and_then(|bytes| CookReport::decode(&bytes)) {
        Ok((s, report)) if s == stamp => (Some(report), None),
        Ok(_) => (None, Some(format!("{} is of another cook; recook to see refused levels", name(&path)))),
        Err(e) => (None, Some(format!("{}: {e}", name(&path)))),
    }
}

/// The key of a [`Field`] that is a heading over the fields after it (its value is the title).
pub const SECTION: &str = "\u{1}section";

fn section(title: &str) -> Field {
    (SECTION.to_string(), title.to_string())
}

fn name(path: &Path) -> String {
    path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned())
}

impl Document {
    /// Reads the plant at `path` (a `.plantsrc`, or a `.clade` whose source is beside it or
    /// missing) and its derived files; `project` (its root) gives the clade cache. Disk work:
    /// call it from an editor task.
    pub fn open(path: &Path, project: Option<&Path>) -> Self {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase();
        let source_path = if ext == helio_clade_format::source::EXTENSION {
            Some(path.to_path_buf())
        } else {
            let beside = path.with_extension(helio_clade_format::source::EXTENSION);
            exists(&beside).then_some(beside)
        };
        let mut problems = Vec::new();
        let source_bytes = source_path.as_deref().and_then(|p| read(p).map_err(|e| problems.push(e)).ok());
        let source = source_path.as_deref().zip(source_bytes.as_deref()).and_then(|(p, bytes)| match PlantSource::decode(bytes) {
            Ok(plant) => Some(SourceFile { info: FileInfo { path: p.to_path_buf(), bytes: bytes.len() as u64 }, hash: helio_clade_format::fnv1a64(bytes), plant }),
            Err(e) => {
                problems.push(format!("{}: {e}", name(p)));
                None
            }
        });

        // The cooked and composed files: from the store of the source, or the file opened.
        let wanted = source.as_ref().map(|s| Wanted { cook_revision: COOK_REVISION, options_hash: OPTIONS_HASH, source_hash: s.hash });
        let store = source_path.as_deref().map(|p| Store::of(p, project));
        let cooked_bytes: Option<(PathBuf, Vec<u8>)> = match &store {
            Some(store) => first_present(&store_places(store)),
            None => read(path).map(|b| (path.to_path_buf(), b)).map_err(|e| problems.push(e)).ok(),
        };
        let cooked = cooked_bytes.and_then(|(p, bytes)| match Clade::decode(&bytes) {
            Ok(plant) => {
                let freshness = match wanted {
                    Some(w) if is_current(&bytes, w) => Freshness::Current,
                    Some(_) => Freshness::Stale,
                    None => Freshness::Unknown,
                };
                let pieces = (0..plant.meshes.len())
                    .map(|i| {
                        let shape = shape_of(&plant, i);
                        PieceInfo { kind: kind_of(&plant, i, &shape), offset_radius: shape.offset_radius, needle: shape.needle_axis.is_some() }
                    })
                    .collect();
                Some(CookedFile { info: FileInfo { path: p, bytes: bytes.len() as u64 }, plant, freshness, pieces })
            }
            Err(e) => {
                problems.push(format!("{}: {e}", name(&p)));
                None
            }
        });
        let composed_store = match &store {
            Some(store) => Some(store.composed()),
            None => Some(Store { beside: path.with_extension(meshes_component::clade_vg::EXTENSION), cache: None }),
        };
        // The preparer's own test of the composed file (one owner of "current").
        let current_composed = source.as_ref().zip(source_bytes.as_deref()).and_then(|(s, bytes)| meshes_component::clade_prepare::current_composed(project, &s.info.path, bytes));
        drop(source_bytes);
        let composed = composed_store.and_then(|cs| {
            let (p, bytes, freshness) = match current_composed {
                // The preparer's own test said it is current; it read the first current file.
                Some(bytes) => {
                    let len = bytes.len() as u64;
                    let p = store_places(&cs).into_iter().find(|p| engine_fs::virtual_fs::metadata(p).is_ok_and(|m| m.size == len)).unwrap_or_else(|| cs.beside.clone());
                    (p, bytes, Freshness::Current)
                }
                None => {
                    let (p, bytes) = first_present(&store_places(&cs))?;
                    (p, bytes, if source.is_some() { Freshness::Stale } else { Freshness::Unknown })
                }
            };
            match ComposedPlant::decode(&bytes) {
                Ok(plant) => Some(ComposedFile { info: FileInfo { path: p, bytes: bytes.len() as u64 }, plant, freshness }),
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
        doc.albedo_found = doc.materials().iter().map(|m| !m.albedo.is_empty() && exists(&folder.join(&m.albedo))).collect();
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

    /// Keeps the report of a cook the editor ran itself.
    pub fn set_report(&mut self, report: CookReport) {
        self.report = Some(report);
        self.report_note = None;
    }

    /// Derives the summaries again (prototypes, ranks, bounds) after the source changed: an edit
    /// of the placements, or a reload. The placements are the source's (the authored data, what
    /// an edit changes); the cooked file only adds the pieces' levels.
    pub fn refresh(&mut self) {
        self.summarise();
    }

    fn structure(&self) -> Option<Structure> {
        let placements = self.placements();
        // The cooked pieces, while the cooked file has the source's prototypes (a stale file of
        // another prototype count is shown in Stats, not mixed into the tree).
        let cooked = self.cooked.as_ref().filter(|c| self.source.as_ref().is_none_or(|s| s.plant.prototypes.len() == c.plant.prototypes.len()));
        if let Some(c) = cooked {
            let p = &c.plant;
            return Some(Structure {
                prototypes: p.prototypes.iter().map(|pr| pr.pieces.iter().map(|pc| (pc.mesh, pc.transform)).collect()).collect(),
                placements,
                mesh_levels: p.meshes.iter().map(|m| m.levels.iter().map(|l| l.triangles.len() as u64).collect()).collect(),
                mesh_points: p.meshes.iter().map(|m| m.vertices.iter().map(|v| v.position).collect()).collect(),
            });
        }
        let p = &self.source.as_ref()?.plant;
        Some(Structure {
            prototypes: p.prototypes.iter().map(|pr| pr.pieces.iter().map(|pc| (pc.mesh, pc.transform)).collect()).collect(),
            placements,
            mesh_levels: p.meshes.iter().map(|m| vec![m.triangles.len() as u64]).collect(),
            mesh_points: p.meshes.iter().map(|m| m.vertices.iter().map(|v| v.position).collect()).collect(),
        })
    }

    fn summarise(&mut self) {
        let Some(s) = self.structure() else { return };
        let boxes: Vec<Option<Bounds>> = s.mesh_points.iter().map(|pts| aabb(pts)).collect();
        let mut placements_of = vec![0u32; s.prototypes.len()];
        for &(p, _) in &s.placements {
            placements_of[p as usize] += 1;
        }
        let kinds = self.cooked.as_ref().map(|c| c.pieces.iter().map(|p| p.kind).collect::<Vec<_>>());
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
                let depth = pieces.iter().map(|&(m, _)| s.mesh_levels[m as usize].len()).max().unwrap_or(0);
                let triangles_per_level = (0..depth)
                    .map(|k| pieces.iter().map(|&(m, _)| { let l = &s.mesh_levels[m as usize]; l[k.min(l.len() - 1)] }).sum::<u64>())
                    .collect();
                let mut b: Option<Bounds> = None;
                for &(m, t) in pieces {
                    if let Some(mb) = boxes[m as usize] {
                        b = Some(union(b, transform_box(&mb, &t)));
                    }
                }
                let sphere = b.map_or(([0.0; 3], 0.0), |b| {
                    let c: [f32; 3] = std::array::from_fn(|k| 0.5 * (b.min[k] + b.max[k]));
                    let r = (0..3).map(|k| (0.5 * (b.max[k] - b.min[k])).powi(2)).sum::<f32>().sqrt();
                    (c, r)
                });
                let count = |want: &[PieceKind]| kinds.as_ref().map_or(0, |k| pieces.iter().filter(|&&(m, _)| want.contains(&k[m as usize])).count() as u32);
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
            (Some(s), _) => s.plant.placements.iter().map(|p| (p.prototype, p.transform)).collect(),
            (None, Some(c)) => c.plant.placements.iter().map(|p| (p.prototype, p.transform)).collect(),
            _ => Vec::new(),
        }
    }

    /// Levels of mesh `mesh` as the tree lists them: `(triangles, error, verdict)`; every
    /// level built when the report has the mesh, else the cooked chain.
    pub fn levels_of(&self, mesh: u32) -> Vec<(u32, f32, Option<Verdict>)> {
        if let Some(piece) = self.report.as_ref().and_then(|r| r.pieces.get(mesh as usize)) {
            return piece.levels.iter().map(|l| (l.triangles, l.error, Some(l.verdict))).collect();
        }
        match &self.cooked {
            Some(c) => c.plant.meshes.get(mesh as usize).map_or_else(Vec::new, |m| m.levels.iter().map(|l| (l.triangles.len() as u32, l.error, None)).collect()),
            None => self.source.as_ref().and_then(|s| s.plant.meshes.get(mesh as usize)).map_or_else(Vec::new, |m| vec![(m.triangles.len() as u32, 0.0, None)]),
        }
    }

    /// The toolbar's freshness chip: what the cooked file is against the source, and its cook revision.
    pub fn chip(&self) -> String {
        match &self.cooked {
            Some(c) => format!(".clade {}  rev {}", c.freshness.label(), c.plant.cook_revision),
            None => ".clade not cooked".to_string(),
        }
    }

    /// The status bar: the counts of the plant, and what is selected.
    pub fn status(&self, selected: Node) -> String {
        let counts = match (&self.source, &self.cooked) {
            (Some(s), Some(c)) => format!("{} placements, {} prototypes, {} pieces", group(s.plant.placements.len() as u64), group(s.plant.prototypes.len() as u64), group(c.plant.meshes.len() as u64)),
            (Some(s), None) => format!("{} placements, {} prototypes", group(s.plant.placements.len() as u64), group(s.plant.prototypes.len() as u64)),
            (None, Some(c)) => format!("{} placements, {} pieces (cooked only)", group(c.plant.placements.len() as u64), group(c.plant.meshes.len() as u64)),
            (None, None) => "nothing read".to_string(),
        };
        let what = match selected {
            Node::Plant => "plant".to_string(),
            Node::Materials => "materials".to_string(),
            Node::Material(i) => format!("material {i}"),
            Node::Prototypes => "prototypes".to_string(),
            Node::Prototype(i) => format!("P{i}"),
            Node::Piece { prototype, mesh } => format!("P{prototype} piece {mesh}"),
            Node::Level { prototype, mesh, level } => format!("P{prototype} piece {mesh} L{level}"),
            Node::Placements => "placements".to_string(),
            Node::PlacementsOf(i) => format!("placements of P{i}"),
            Node::Placement(i) => format!("placement #{i}"),
        };
        format!("{counts}   Selected: {what}")
    }

    /// The (placement, piece) the Levels panel explains for the selected tree node: the first
    /// placement of the node's prototype and the first piece of its mesh; a placement's first piece.
    pub fn explain_target(&self, node: Node) -> Option<(usize, usize)> {
        let c = self.cooked.as_ref()?;
        let placements = self.placements();
        let first_of = |proto: u32| placements.iter().position(|(p, _)| *p == proto);
        match node {
            Node::Piece { prototype, mesh } | Node::Level { prototype, mesh, .. } => {
                let piece = c.plant.prototypes.get(prototype as usize)?.pieces.iter().position(|p| p.mesh == mesh)?;
                Some((first_of(prototype)?, piece))
            }
            Node::Placement(i) => Some((i as usize, 0)),
            Node::Prototype(p) | Node::PlacementsOf(p) => Some((first_of(p)?, 0)),
            _ => None,
        }
    }

    /// A path as the panels show it: relative to the project when it is inside it, else its last
    /// three parts. The file name is never cut off.
    pub fn shown(&self, path: &Path) -> String {
        if let Some(rel) = self.root.as_deref().and_then(|r| path.strip_prefix(r).ok()) {
            return rel.to_string_lossy().replace('\\', "/");
        }
        let parts: Vec<String> = path.components().rev().take(3).map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
        parts.into_iter().rev().collect::<Vec<_>>().join("/")
    }

    /// Every expandable node, open.
    pub fn all_open(&self) -> HashSet<Node> {
        let mut open: HashSet<Node> = [Node::Materials, Node::Prototypes, Node::Placements].into_iter().collect();
        for (i, p) in self.prototypes.iter().enumerate() {
            open.insert(Node::Prototype(i as u32));
            open.insert(Node::PlacementsOf(i as u32));
            for &(mesh, _) in &p.meshes {
                open.insert(Node::Piece { prototype: i as u32, mesh });
            }
        }
        open
    }

    /// The rows whose label or detail holds `query` (case-insensitive), as a flat list: what the
    /// tree's filter box shows. Every node is searched, open or not.
    pub fn rows_matching(&self, query: &str) -> Vec<Row> {
        let q = query.trim().to_lowercase();
        self.rows(&self.all_open())
            .into_iter()
            .filter(|r| r.label.to_lowercase().contains(&q) || r.detail.to_lowercase().contains(&q))
            .map(|mut r| {
                r.depth = 0;
                r.expandable = false;
                r
            })
            .collect()
    }

    /// The tree's visible rows, with `open` naming the expanded nodes.
    pub fn rows(&self, open: &HashSet<Node>) -> Vec<Row> {
        let mut out = Vec::new();
        let mut row = |node, depth, label: String, detail: String, expandable, dimmed| out.push(Row { node, depth, label, detail, expandable, dimmed });
        let placements = self.placements();
        let title = name(&self.path);
        let summary = match (&self.source, &self.cooked) {
            (Some(s), _) => format!("{} placements  {} drawn  {} stored", group(s.plant.placements.len() as u64), short(s.plant.drawn_triangles()), short(s.plant.stored_triangles())),
            (None, Some(c)) => format!("{} placements  {} drawn  {} stored (cooked)", group(c.plant.placements.len() as u64), short(c.plant.drawn_triangles()), short(c.plant.stored_triangles())),
            (None, None) => "nothing read".into(),
        };
        row(Node::Plant, 0, title, summary, false, false);
        let materials = self.materials();
        row(Node::Materials, 0, format!("Materials ({})", materials.len()), materials.iter().map(|m| m.name.as_str()).collect::<Vec<_>>().join(", "), !materials.is_empty(), false);
        if open.contains(&Node::Materials) {
            for (i, m) in materials.iter().enumerate() {
                row(Node::Material(i as u32), 1, m.name.clone(), role(m.role).to_string(), false, false);
            }
        }
        row(Node::Prototypes, 0, format!("Prototypes ({})", self.prototypes.len()), String::new(), !self.prototypes.is_empty(), false);
        if open.contains(&Node::Prototypes) {
            for (i, p) in self.prototypes.iter().enumerate() {
                let i = i as u32;
                let what = if self.cooked.is_some() {
                    let other = p.pieces - p.tubes - p.leaves;
                    let mut parts = vec![format!("{} bark tubes", group(p.tubes as u64)), format!("{} leaves", group(p.leaves as u64))];
                    if other > 0 {
                        parts.push(format!("{} other", group(other as u64)));
                    }
                    parts.join(" + ")
                } else {
                    format!("{} pieces", group(p.pieces as u64))
                };
                row(Node::Prototype(i), 1, format!("P{i}"), format!("{what}  {} tris  x {} placements", group(p.triangles_per_level.first().copied().unwrap_or(0)), group(p.placements as u64)), true, false);
                if !open.contains(&Node::Prototype(i)) {
                    continue;
                }
                for &(mesh, count) in &p.meshes {
                    let levels = self.levels_of(mesh);
                    let chain = levels
                        .iter()
                        .enumerate()
                        .map(|(k, (t, _, v))| if v.is_some_and(|v| !v.kept()) { format!("L{k} ({} refused)", group(*t as u64)) } else { format!("L{k} {}", group(*t as u64)) })
                        .collect::<Vec<_>>()
                        .join("  ");
                    let node = Node::Piece { prototype: i, mesh };
                    row(node, 2, format!("piece {mesh} ({}) x {count}", self.kind_label(mesh)), chain, levels.len() > 1, false);
                    if open.contains(&node) {
                        for (k, (t, e, v)) in levels.iter().enumerate() {
                            let dimmed = v.is_some_and(|v| !v.kept());
                            let detail = match v {
                                Some(v) => format!("err {}  {}", length(*e), v.describe()),
                                None => format!("err {}", length(*e)),
                            };
                            row(Node::Level { prototype: i, mesh, level: k as u32 }, 3, format!("L{k}  {} tris", group(*t as u64)), detail, false, dimmed);
                        }
                    }
                }
            }
        }
        row(Node::Placements, 0, format!("Placements ({})", group(placements.len() as u64)), "grouped by prototype".into(), !placements.is_empty(), false);
        if open.contains(&Node::Placements) {
            for (p, info) in self.prototypes.iter().enumerate() {
                let p = p as u32;
                if info.placements == 0 {
                    continue;
                }
                row(Node::PlacementsOf(p), 1, format!("P{p}"), format!("{} placements", group(info.placements as u64)), true, false);
                if open.contains(&Node::PlacementsOf(p)) {
                    for (i, (proto, t)) in placements.iter().enumerate() {
                        if *proto == p {
                            row(Node::Placement(i as u32), 2, format!("#{i}"), format!("scale {:.3}{}  rank {}", largest_scale(t), if det3(t) < 0.0 { "  mirrored" } else { "" }, self.rank_base.get(i).copied().unwrap_or(0)), false, false);
                        }
                    }
                }
            }
        }
        out
    }

    fn kind_label(&self, mesh: u32) -> &'static str {
        self.cooked.as_ref().and_then(|c| c.pieces.get(mesh as usize)).map_or("mesh", |p| p.kind.label())
    }

    /// What the Properties panel shows for `node`.
    pub fn properties(&self, node: Node) -> Vec<Field> {
        let f = |k: &str, v: String| (k.to_string(), v);
        match node {
            Node::Plant | Node::Prototypes | Node::Placements | Node::Materials => {
                let mut out = vec![section("Source"), f("File", self.shown(&self.path))];
                if let Some(s) = &self.source {
                    out.push(f("Source hash", format!("{:016x}", s.hash)));
                }
                if let Some(c) = &self.cooked {
                    out.push(section("Cooked"));
                    let t = c.plant.tuning;
                    out.push(f("Cook revision", format!("{} (this build: {COOK_REVISION}), {}", c.plant.cook_revision, c.freshness.label())));
                    out.push(f("Options hash", format!("{:016x}", c.plant.options_hash)));
                    out.push(f("Plant word", format!("{:#010x}", c.plant.kind_word())));
                    out.push(f("Exponents", format!("{:.4} / {:.4}", t.exponents[0], t.exponents[1])));
                    out.push(f("Twig cap", format!("{}", t.twig_cap)));
                    out.push(f("Part size", format!("{} px", t.part_px)));
                }
                if let Some(c) = &self.composed {
                    out.push(section("Composed"));
                    out.push(f("Composed", format!("VG cook {}, {}", c.plant.vg_cook, c.freshness.label())));
                }
                if let Some(b) = self.bounds {
                    out.push(section("Bounds"));
                    out.push(f("Bounds min", vec3(b.min)));
                    out.push(f("Bounds max", vec3(b.max)));
                    out.push(f("Height (y)", length(b.height())));
                    out.push(f("Crown radius", length(b.crown_radius())));
                }
                out.extend(self.read_only.iter().map(|r| f("Read-only", r.clone())));
                out
            }
            Node::Material(i) => {
                let Some(m) = self.materials().get(i as usize) else { return Vec::new() };
                let found = self.albedo_found.get(i as usize).copied().unwrap_or(false);
                vec![
                    section("Material"),
                    f("Name", m.name.clone()),
                    f("Role", role(m.role).into()),
                    section("Shading"),
                    f("Albedo", if m.albedo.is_empty() { "none".into() } else { format!("{} ({})", m.albedo, if found { "found beside the file" } else { "missing" }) }),
                    f("Base colour (linear)", format!("{:.3}, {:.3}, {:.3}", m.base_color[0], m.base_color[1], m.base_color[2])),
                    f("Alpha cutoff", m.alpha_cutoff.map_or("none (opaque)".into(), |c| format!("{c:.3}"))),
                    f("Two-sided", yes(m.two_sided)),
                ]
            }
            Node::Prototype(i) | Node::PlacementsOf(i) => {
                let Some(p) = self.prototypes.get(i as usize) else { return Vec::new() };
                let mut out = vec![
                    section("Prototype"),
                    f("Pieces", group(p.pieces as u64)),
                    f("Meshes", group(p.meshes.len() as u64)),
                    f("Placements", group(p.placements as u64)),
                    f("Sphere centre", vec3(p.sphere.0)),
                    f("Sphere radius", length(p.sphere.1)),
                ];
                if self.cooked.is_some() {
                    out.push(f("Bark tubes / leaves", format!("{} / {}", group(p.tubes as u64), group(p.leaves as u64))));
                }
                out.push(section("Triangles per level"));
                for (k, t) in p.triangles_per_level.iter().enumerate() {
                    out.push(f(&format!("Triangles at L{k}"), group(*t)));
                }
                out
            }
            Node::Piece { mesh, prototype } => self.piece_properties(mesh, prototype, None),
            Node::Level { mesh, prototype, level } => self.piece_properties(mesh, prototype, Some(level)),
            Node::Placement(i) => {
                let placements = self.placements();
                let Some(&(proto, t)) = placements.get(i as usize) else { return Vec::new() };
                vec![
                    section("Placement"),
                    f("Prototype", format!("P{proto}")),
                    section("Transform"),
                    f("Row 0", row4(t[0])),
                    f("Row 1", row4(t[1])),
                    f("Row 2", row4(t[2])),
                    f("Largest scale", format!("{:.4}", largest_scale(&t))),
                    f("Mirrored", yes(det3(&t) < 0.0)),
                    f("First rank", group(self.rank_base.get(i as usize).copied().unwrap_or(0) as u64)),
                ]
            }
        }
    }

    fn piece_properties(&self, mesh: u32, prototype: u32, level: Option<u32>) -> Vec<Field> {
        let f = |k: &str, v: String| (k.to_string(), v);
        let count = self.prototypes.get(prototype as usize).and_then(|p| p.meshes.iter().find(|e| e.0 == mesh)).map_or(0, |e| e.1);
        let mut out = vec![section("Piece"), f("Mesh", mesh.to_string()), f("Kind", self.kind_label(mesh).into()), f(&format!("Placed in P{prototype}"), format!("{count} times"))];
        if let Some(m) = self.cooked.as_ref().and_then(|c| c.plant.meshes.get(mesh as usize)) {
            let info = self.cooked.as_ref().and_then(|c| c.pieces.get(mesh as usize));
            out.push(f("Vertices", group(m.vertices.len() as u64)));
            out.push(f("Sphere", format!("{} r {}", vec3(m.centre), length(m.radius))));
            if m.tube_radius > 0.0 {
                out.push(f("Tube radius", length(m.tube_radius)));
                out.push(f("Offset radius", length(info.map_or(0.0, |i| i.offset_radius))));
            }
            if let Some(p) = self.report.as_ref().and_then(|r| r.pieces.get(mesh as usize)) {
                out.push(f("Source mesh", p.source_mesh.to_string()));
            }
        }
        let levels = self.levels_of(mesh);
        if self.report.is_none() && self.cooked.is_some() {
            out.push(f("Acceptance", format!("kept levels only: cook report {}", self.report_note.as_deref().unwrap_or("missing"))));
        }
        out.push(section(if level.is_some() { "Level" } else { "Levels" }));
        let cooked_levels = self.cooked.as_ref().and_then(|c| c.plant.meshes.get(mesh as usize)).map(|m| &m.levels);
        let mut kept = 0usize;
        for (k, (t, e, v)) in levels.iter().enumerate() {
            if level.is_some_and(|l| l as usize != k) {
                if v.is_none_or(|v| v.kept()) {
                    kept += 1;
                }
                continue;
            }
            let (grow, widen) = match (v, cooked_levels) {
                (Some(_), _) => self.report.as_ref().and_then(|r| r.pieces.get(mesh as usize)).and_then(|p| p.levels.get(k)).map_or((1.0, 1.0), |l| (l.grow, l.widen)),
                (None, Some(ls)) => ls.get(k).map_or((1.0, 1.0), |l| (l.grow, l.widen)),
                (None, None) => (1.0, 1.0),
            };
            let mut text = format!("{} tris, err {}, grow {grow:.3}, widen {widen:.3}", group(*t as u64), length(*e));
            if let Some(v) = v {
                text.push_str(&format!("; {}", v.describe()));
                if v.kept() {
                    text.push_str(&format!(" (file level {kept})"));
                }
            }
            if v.is_none_or(|v| v.kept()) {
                kept += 1;
            }
            out.push(f(&format!("L{k}"), text));
        }
        out
    }

    /// The Stats panel: sections of labelled values, from the files' headers and contents.
    pub fn stats(&self) -> Vec<(String, Vec<Field>)> {
        let f = |k: &str, v: String| (k.to_string(), v);
        let mut out = Vec::new();
        if let Some(s) = &self.source {
            let p = &s.plant;
            out.push((
                "Source".to_string(),
                vec![
                    f("File", self.shown(&s.info.path)),
                    f("Size", mb(s.info.bytes)),
                    f("Materials", group(p.materials.len() as u64)),
                    f("Meshes", group(p.meshes.len() as u64)),
                    f("Prototypes", group(p.prototypes.len() as u64)),
                    f("Placements", group(p.placements.len() as u64)),
                    f("Triangles stored", group(p.stored_triangles())),
                    f("Triangles drawn", group(p.drawn_triangles())),
                ],
            ));
        }
        if let Some(c) = &self.cooked {
            let p = &c.plant;
            let levels: Vec<usize> = p.meshes.iter().map(|m| m.levels.len()).collect();
            let mean = levels.iter().sum::<usize>() as f64 / levels.len().max(1) as f64;
            let count = |k: PieceKind| c.pieces.iter().filter(|p| p.kind == k).count() as u64;
            out.push((
                "Cooked (.clade)".to_string(),
                vec![
                    f("File", self.shown(&c.info.path)),
                    f("Size", mb(c.info.bytes)),
                    f("State", c.freshness.label().into()),
                    f("Cook revision", format!("{} (this build: {COOK_REVISION})", p.cook_revision)),
                    f("Pieces", format!("{} ({} tubes, {} leaves, {} needles, {} solid, {} mixed)", group(p.meshes.len() as u64), group(count(PieceKind::Tube)), group(count(PieceKind::Leaf)), group(count(PieceKind::Needle)), group(count(PieceKind::Solid)), group(count(PieceKind::Mixed)))),
                    f("Levels per piece", format!("mean {mean:.2}, max {}", levels.iter().max().copied().unwrap_or(0))),
                    f("Triangles stored", group(p.stored_triangles())),
                    f("Triangles drawn at L0", group(p.drawn_triangles())),
                ],
            ));
        }
        if let Some(c) = &self.composed {
            let p = &c.plant;
            out.push((
                "Composed (.cladevg)".to_string(),
                vec![
                    f("File", self.shown(&c.info.path)),
                    f("Size", mb(c.info.bytes)),
                    f("State", c.freshness.label().into()),
                    f("Cooks", format!("clade {}, VG {}", p.clade_cook, p.vg_cook)),
                    f("Prototypes", group(p.prototypes.len() as u64)),
                    f("Part rows", group(p.prototypes.iter().map(|a| a.parts.len() as u64).sum())),
                    f("Placements", group(p.placements.len() as u64)),
                    f("Triangles in its assets", group(p.prototypes.iter().map(|a| a.triangles).sum())),
                    f("Geometry (.vgeo) bytes", mb(p.prototypes.iter().map(|a| a.vgeo.len() as u64).sum())),
                ],
            ));
        }
        let cook = match &self.report {
            Some(r) => {
                let (all, refused) = r.counts();
                let mut rows = vec![f("Levels built", group(all as u64)), f("Refused", group(refused as u64))];
                if r.truncated {
                    rows.push(f("Report", format!("truncated: the first {} pieces", group(r.pieces.len() as u64))));
                }
                rows
            }
            None => vec![f("Report", self.report_note.clone().unwrap_or_else(|| "none: nothing cooked".into()))],
        };
        out.push(("Cook".to_string(), cook));
        if !self.problems.is_empty() {
            out.push(("Problems".to_string(), self.problems.iter().enumerate().map(|(i, p)| (format!("{}", i + 1), p.clone())).collect()));
        }
        out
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
    std::iter::once(store.beside.clone()).chain(store.cache.clone()).collect()
}

/// The first of `places` that exists, read.
fn first_present(places: &[PathBuf]) -> Option<(PathBuf, Vec<u8>)> {
    places.iter().find(|p| exists(p)).and_then(|p| read(p).ok().map(|b| (p.clone(), b)))
}

fn aabb(points: &[[f32; 3]]) -> Option<Bounds> {
    let first = points.first()?;
    let mut b = Bounds { min: *first, max: *first };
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
        Some(a) => Bounds { min: std::array::from_fn(|k| a.min[k].min(b.min[k])), max: std::array::from_fn(|k| a.max[k].max(b.max[k])) },
    }
}

/// The box around `b` transformed by `t` (centre moved, half extents through `|t|`).
fn transform_box(b: &Bounds, t: &Affine) -> Bounds {
    let c: [f32; 3] = std::array::from_fn(|k| 0.5 * (b.min[k] + b.max[k]));
    let h: [f32; 3] = std::array::from_fn(|k| 0.5 * (b.max[k] - b.min[k]));
    let wc: [f32; 3] = std::array::from_fn(|r| t[r][0] * c[0] + t[r][1] * c[1] + t[r][2] * c[2] + t[r][3]);
    let wh: [f32; 3] = std::array::from_fn(|r| t[r][0].abs() * h[0] + t[r][1].abs() * h[1] + t[r][2].abs() * h[2]);
    Bounds { min: std::array::from_fn(|k| wc[k] - wh[k]), max: std::array::from_fn(|k| wc[k] + wh[k]) }
}

fn role(r: MaterialRole) -> &'static str {
    match r {
        MaterialRole::Solid => "solid (bark)",
        MaterialRole::Foliage => "foliage",
    }
}

fn yes(b: bool) -> String {
    if b { "yes" } else { "no" }.into()
}

fn vec3(v: [f32; 3]) -> String {
    format!("{:.3}, {:.3}, {:.3}", v[0], v[1], v[2])
}

fn row4(r: [f32; 4]) -> String {
    format!("{:.4}, {:.4}, {:.4}, {:.4}", r[0], r[1], r[2], r[3])
}

/// A length in plant units (metres) at a readable scale.
pub fn length(m: f32) -> String {
    if m == 0.0 {
        "0".into()
    } else if m.abs() < 0.01 {
        format!("{:.2} mm", m * 1000.0)
    } else if m.abs() < 1.0 {
        format!("{:.2} cm", m * 100.0)
    } else {
        format!("{m:.2} m")
    }
}

/// Megabytes with two decimals (the plan's tables).
pub fn mb(bytes: u64) -> String {
    format!("{:.2} MB", bytes as f64 / 1e6)
}

/// `52455966` -> `52,455,966`.
pub fn group(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// `52455966` -> `52.46 M`, `177294` -> `177 k`.
pub fn short(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.2} M", n as f64 / 1e6)
    } else if n >= 1_000 {
        format!("{} k", (n as f64 / 1e3).round() as u64)
    } else {
        n.to_string()
    }
}

#[cfg(test)]
#[path = "document_tests.rs"]
pub(crate) mod tests;
