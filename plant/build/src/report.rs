//! What the cook decided for each piece, and why (`docs/public/docs/engine-dev/geometry/clade-editor-plan.md`, phase C0).
//!
//! The `.clade` keeps only the levels the cook accepted. The ones it refused, and the numbers that
//! refused them, exist only while the cook runs: [`crate::cook::cook_asset_reported`] returns them
//! beside the plant as a [`CookReport`]. The preparer writes the report into its task log
//! ([`CookReport::lines`]); the Clade editor's document keeps it to show refused levels greyed in
//! the plant tree.
//!
//! A report is indexed like the cooked plant: `pieces[i]` is `Clade::meshes[i]` (after the bark
//! split), and each piece lists every level the simplifier built, kept or not, finest first.
//!
//! # The sidecar, `<name>.cladereport` version 1 (little-endian)
//!
//! Written by the preparer beside the `.clade` with each cook, so a plant that is already current
//! still shows its refused levels. It does not accumulate: one per plant, rewritten with each cook.
//!
//! | Bytes | Content |
//! |---|---|
//! | 36 | magic `CLRP`, version u32, flags u32 (bit 0: truncated), the [`ReportStamp`] (cook revision u32, source hash u64, options hash u64), piece count u32 |
//! | per piece | source mesh u32, kind u8, level count u16, then per level: triangles u32, error f32, grow f32, widen f32, verdict tag u8, then IoU, floor and area as f64 (accepted, refused) or the growth bound as f32 (refused for growth) |
//! | 8 | FNV-1a 64 of everything before |
//!
//! A report is shown only when its stamp equals its `.clade`'s header, so it never describes
//! another cook. The file is bounded by [`MAX_REPORT_BYTES`]: past it, [`CookReport::encode`]
//! keeps the first pieces that fit and sets the truncated flag, and decoding refuses a larger one.
//!
//! # Above the pieces
//!
//! [`HierarchyReport`] is what the cook built above the pieces (`crate::coarse`: each prototype's
//! merged levels and root clusters, the plant's proxy with every run of its gate, the mean look)
//! and [`HierarchyReport::failures`] where it fell short of the gate. It is not in the sidecar: the
//! preparer puts it in its task's log and details and publishes the failures as findings.

use crate::acceptance::Coverage;
use helio_clade_format::cooked::Clade;
use helio_clade_format::fnv1a64;

/// The sidecar's extension (`beech_B.cladereport`).
pub const REPORT_EXTENSION: &str = "cladereport";
/// The largest report written or read. beech_B's (383 pieces, 2,329 levels) is about 100 KB.
pub const MAX_REPORT_BYTES: usize = 16 << 20;
const REPORT_MAGIC: [u8; 4] = *b"CLRP";
const REPORT_VERSION: u32 = 1;
const REPORT_HEADER: usize = 36;
const REPORT_FOOTER: usize = 8;
const FLAG_TRUNCATED: u32 = 1;

/// The cook a report belongs to: equal to its `.clade`'s header (`Clade::peek`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReportStamp {
    pub cook_revision: u32,
    pub source_hash: u64,
    pub options_hash: u64,
}

impl ReportStamp {
    pub fn of(clade: &Clade) -> Self {
        Self {
            cook_revision: clade.cook_revision,
            source_hash: clade.source_hash,
            options_hash: clade.options_hash,
        }
    }

    /// The stamp of a `.clade` file's bytes, without decoding it; `None` if it is not a current-version `.clade`.
    pub fn peek(clade_bytes: &[u8]) -> Option<Self> {
        Clade::peek(clade_bytes).map(|(cook_revision, source_hash, options_hash)| Self {
            cook_revision,
            source_hash,
            options_hash,
        })
    }
}

/// What a piece is to the level choice and thinning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PieceKind {
    /// A bark tube (one connected piece much longer than wide): widened along its normals.
    Tube,
    /// A foliage piece: grown about its centre.
    Leaf,
    /// An elongated foliage piece (needle, blade): grown across its axis.
    Needle,
    /// Bark that is not a tube (a limb fork, a lump): drawn as simplified.
    Solid,
    /// Foliage and bark in one piece.
    Mixed,
}

impl PieceKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Tube => "tube",
            Self::Leaf => "leaf",
            Self::Needle => "needle",
            Self::Solid => "solid",
            Self::Mixed => "mixed",
        }
    }
}

/// Why a level is in the chain, or why it is not.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Verdict {
    /// Level 0: the piece as authored.
    Authored,
    /// No error: the piece itself wherever it is chosen; not measured.
    Exact,
    /// Kept without measuring (the cook ran with no acceptance, a study).
    Unmeasured,
    /// Kept: its soft IoU cleared the quarter-pixel floor.
    Accepted(Coverage),
    /// Dropped: its soft IoU fell below the floor (less the slack).
    Refused(Coverage),
    /// Dropped before measuring: it needed more growth than the bound allows.
    RefusedGrow { max: f32 },
}

impl Verdict {
    pub fn kept(&self) -> bool {
        !matches!(self, Self::Refused(_) | Self::RefusedGrow { .. })
    }

    /// One phrase: "accepted: IoU 0.912 >= floor 0.871".
    pub fn describe(&self) -> String {
        match self {
            Self::Authored => "authored".into(),
            Self::Exact => "exact (no error)".into(),
            Self::Unmeasured => "kept (not measured)".into(),
            Self::Accepted(c) => format!(
                "accepted: IoU {:.3} >= floor {:.3}, area {:.3}",
                c.iou, c.floor, c.area
            ),
            Self::Refused(c) => format!(
                "refused: IoU {:.3} < floor {:.3}, area {:.3}",
                c.iou, c.floor, c.area
            ),
            Self::RefusedGrow { max } => format!("refused: growth over {max}"),
        }
    }
}

/// One level the simplifier built for a piece.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelReport {
    pub triangles: u32,
    /// Object-space error as drawn (growth and widening included), mesh units.
    pub error: f32,
    pub grow: f32,
    pub widen: f32,
    pub verdict: Verdict,
}

/// One cooked piece (`Clade::meshes[i]`).
#[derive(Clone, Debug, PartialEq)]
pub struct PieceReport {
    /// The source mesh it came from (several pieces when the bark was split).
    pub source_mesh: u32,
    pub kind: PieceKind,
    /// Every level built, finest first; the kept ones are the `.clade`'s chain in order.
    pub levels: Vec<LevelReport>,
}

/// The cook's decisions for a whole plant.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CookReport {
    pub pieces: Vec<PieceReport>,
    /// The sidecar held only the first pieces: the whole report passed [`MAX_REPORT_BYTES`].
    pub truncated: bool,
}

impl CookReport {
    /// Levels built over every piece, and how many of them were refused.
    pub fn counts(&self) -> (usize, usize) {
        let all = self.pieces.iter().map(|p| p.levels.len()).sum();
        let refused = self
            .pieces
            .iter()
            .flat_map(|p| &p.levels)
            .filter(|l| !l.verdict.kept())
            .count();
        (all, refused)
    }

    /// The report as log lines: a summary, then one line per piece that had a level refused
    /// (at most `max_pieces` of them, then a count of the rest). Bounded, so a task log never
    /// fills with one plant's pieces.
    pub fn lines(&self, max_pieces: usize) -> Vec<String> {
        let (all, refused) = self.counts();
        let mut out = vec![format!(
            "cook report: {} pieces, {all} levels built, {refused} refused",
            self.pieces.len()
        )];
        let with_refusals: Vec<(usize, &PieceReport)> = self
            .pieces
            .iter()
            .enumerate()
            .filter(|(_, p)| p.levels.iter().any(|l| !l.verdict.kept()))
            .collect();
        for (i, p) in with_refusals.iter().take(max_pieces) {
            let levels: Vec<String> = p
                .levels
                .iter()
                .enumerate()
                .map(|(k, l)| {
                    format!(
                        "L{k} {} {}",
                        l.triangles,
                        if l.verdict.kept() {
                            "kept".to_string()
                        } else {
                            format!("({})", l.verdict.describe())
                        }
                    )
                })
                .collect();
            out.push(format!(
                "  piece {i} ({}, source mesh {}): {}",
                p.kind.label(),
                p.source_mesh,
                levels.join(", ")
            ));
        }
        if with_refusals.len() > max_pieces {
            out.push(format!(
                "  ... {} more pieces with refused levels",
                with_refusals.len() - max_pieces
            ));
        }
        out
    }

    /// The sidecar's bytes (module docs). Never longer than [`MAX_REPORT_BYTES`]: pieces past it
    /// are left out and the truncated flag set.
    pub fn encode(&self, stamp: ReportStamp) -> Vec<u8> {
        let mut body = Vec::new();
        let mut kept = 0u32;
        let mut truncated = self.truncated;
        for p in &self.pieces {
            let mut piece = Vec::with_capacity(7 + p.levels.len() * 41);
            put_piece(&mut piece, p);
            if REPORT_HEADER + body.len() + piece.len() + REPORT_FOOTER > MAX_REPORT_BYTES {
                truncated = true;
                break;
            }
            body.extend_from_slice(&piece);
            kept += 1;
        }
        let mut out = Vec::with_capacity(REPORT_HEADER + body.len() + REPORT_FOOTER);
        out.extend_from_slice(&REPORT_MAGIC);
        out.extend_from_slice(&REPORT_VERSION.to_le_bytes());
        out.extend_from_slice(&(if truncated { FLAG_TRUNCATED } else { 0 }).to_le_bytes());
        out.extend_from_slice(&stamp.cook_revision.to_le_bytes());
        out.extend_from_slice(&stamp.source_hash.to_le_bytes());
        out.extend_from_slice(&stamp.options_hash.to_le_bytes());
        out.extend_from_slice(&kept.to_le_bytes());
        out.extend_from_slice(&body);
        let sum = fnv1a64(&out);
        out.extend_from_slice(&sum.to_le_bytes());
        out
    }

    /// Reads a sidecar: magic, version, size limit, checksum, then every field.
    pub fn decode(bytes: &[u8]) -> Result<(ReportStamp, CookReport), String> {
        if bytes.len() > MAX_REPORT_BYTES {
            return Err(format!(
                "cook report is {} bytes, over the {MAX_REPORT_BYTES} byte limit",
                bytes.len()
            ));
        }
        if bytes.len() < REPORT_HEADER + REPORT_FOOTER || bytes[0..4] != REPORT_MAGIC {
            return Err("not a cook report".into());
        }
        let (body, foot) = bytes.split_at(bytes.len() - REPORT_FOOTER);
        if fnv1a64(body) != u64::from_le_bytes(foot.try_into().unwrap()) {
            return Err("cook report checksum does not match (damaged file)".into());
        }
        let mut r = Cursor { bytes: body, at: 4 };
        let version = r.u32()?;
        if version != REPORT_VERSION {
            return Err(format!(
                "cook report version {version}, expected {REPORT_VERSION}"
            ));
        }
        let flags = r.u32()?;
        let stamp = ReportStamp {
            cook_revision: r.u32()?,
            source_hash: r.u64()?,
            options_hash: r.u64()?,
        };
        let count = r.u32()? as usize;
        // Each piece is at least 7 bytes: a count larger than the body can hold is damage.
        if count > (body.len() - REPORT_HEADER) / 7 {
            return Err(format!(
                "cook report claims {count} pieces, more than its size holds"
            ));
        }
        let mut pieces = Vec::with_capacity(count);
        for _ in 0..count {
            let source_mesh = r.u32()?;
            let kind = match r.u8()? {
                0 => PieceKind::Tube,
                1 => PieceKind::Leaf,
                2 => PieceKind::Needle,
                3 => PieceKind::Solid,
                4 => PieceKind::Mixed,
                k => return Err(format!("cook report: unknown piece kind {k}")),
            };
            let n = r.u16()? as usize;
            let mut levels = Vec::with_capacity(n.min(64));
            for _ in 0..n {
                let triangles = r.u32()?;
                let (error, grow, widen) = (r.f32()?, r.f32()?, r.f32()?);
                let verdict = match r.u8()? {
                    0 => Verdict::Authored,
                    1 => Verdict::Exact,
                    2 => Verdict::Unmeasured,
                    3 => Verdict::Accepted(r.coverage()?),
                    4 => Verdict::Refused(r.coverage()?),
                    5 => Verdict::RefusedGrow { max: r.f32()? },
                    t => return Err(format!("cook report: unknown verdict {t}")),
                };
                levels.push(LevelReport {
                    triangles,
                    error,
                    grow,
                    widen,
                    verdict,
                });
            }
            pieces.push(PieceReport {
                source_mesh,
                kind,
                levels,
            });
        }
        if r.at != body.len() {
            return Err("cook report has bytes after its last piece".into());
        }
        Ok((
            stamp,
            CookReport {
                pieces,
                truncated: flags & FLAG_TRUNCATED != 0,
            },
        ))
    }
}

/// Why a merged level is in a prototype's hierarchy, or why it is not.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MergedVerdict {
    /// Kept: its coverage cleared the floor and its area is within the bound.
    Accepted(Coverage),
    /// Dropped: its soft IoU against the full prototype fell below the floor.
    RefusedCoverage(Coverage),
    /// Dropped: it covers too much more or less than the full prototype.
    RefusedArea(Coverage),
    /// Left out: the pieces draw fewer triangles where it would take over.
    NotCheaper(Coverage),
    /// Left out: a coarser level is the same picture from no farther.
    Redundant(Coverage),
}

impl MergedVerdict {
    pub fn describe(&self) -> String {
        match self {
            Self::Accepted(c) => format!(
                "accepted: IoU {:.3} >= floor {:.3}, area {:.3}",
                c.iou, c.floor, c.area
            ),
            Self::RefusedCoverage(c) => format!(
                "refused: IoU {:.3} < floor {:.3}, area {:.3}",
                c.iou, c.floor, c.area
            ),
            Self::RefusedArea(c) => format!(
                "refused: area {:.3} (IoU {:.3} >= floor {:.3})",
                c.area, c.iou, c.floor
            ),
            Self::NotCheaper(_) => "left out: the pieces draw fewer triangles there".into(),
            Self::Redundant(_) => "left out: a coarser level passes from no farther".into(),
        }
    }
}

/// One level tried above a prototype's pieces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MergedReport {
    /// The size under which its detail was gathered, the prototype's units.
    pub cell: f32,
    pub triangles: u32,
    /// The smallest pixel it is the same picture at, times the pixel error levels are chosen under
    /// (the prototype's units); infinite when there is none.
    pub error: f32,
    pub verdict: MergedVerdict,
}

/// One prototype's hierarchy above its pieces.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PrototypeHierarchy {
    /// Triangles of its pieces' coarsest levels, and the largest of those levels' errors.
    pub base_triangles: u32,
    pub base_error: f32,
    /// Every merged level tried, in order; the accepted ones are the asset's levels above its bundles.
    pub levels: Vec<MergedReport>,
    /// Clusters of the asset's coarsest level (what a placement costs when it is small on screen),
    /// and that level's error.
    pub root_clusters: u32,
    pub root_error: f32,
}

/// One run of the fidelity gate (`crate::coarse::gate`): a form of the plant against the full
/// plant, the plant's bounding diameter `pixels` wide in an image `height` pixels high.
#[derive(Clone, Copy, Debug, Default)]
pub struct GateTry {
    pub pixels: f32,
    pub height: u32,
    /// Cameras, and how many of them were within the floor (all of them: passed).
    pub views: u32,
    pub within: u32,
    /// The first view outside the floor (the one nearest its floor when all are within), and its floor.
    pub worst: crate::fidelity::Fidelity,
    pub worst_floor: crate::fidelity::Fidelity,
}

impl GateTry {
    pub fn passed(&self) -> bool {
        self.views > 0 && self.within == self.views
    }

    pub fn describe(&self) -> String {
        format!(
            "{:.0} px wide: {}/{} views within the floor (IoU {:.3} against {:.3}, colour {:.2} against {:.2}, p99 {:.1} against {:.1}, area {:.3})",
            self.pixels, self.within, self.views, self.worst.iou, self.worst_floor.iou, self.worst.mean_abs, self.worst_floor.mean_abs, self.worst.p99, self.worst_floor.p99, self.worst.area_ratio
        )
    }
}

/// What became of the plant's proxy.
#[derive(Clone, Debug, Default)]
pub struct ProxyReport {
    /// Triangles of the proxy's finest level, its error against the full plant (the plant's
    /// units) and the width in pixels under which it draws; zeros when none was made.
    pub triangles: u64,
    pub error: f32,
    pub pixels: f32,
    /// Every run of the gate, widest first.
    pub tries: Vec<GateTry>,
    /// Why the plant has no proxy; `None` when it has one.
    pub refused: Option<String>,
}

/// A prototype whose hierarchy ends in more root clusters than this fails the gate: a small
/// placement must cost a handful of clusters (one hierarchy leaf), not its bundles.
pub const MAX_ROOT_CLUSTERS: u32 = 8;

/// One way a cook fell short of the gate: a stable key (what it is about, never a count), a
/// one-line title and what to do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GateFailure {
    pub key: String,
    pub title: String,
    pub detail: String,
}

/// What the cook built above the pieces (`crate::coarse`), and whether it passed the gate.
/// Indexed like the plant: `prototypes[i]` is `Clade::prototypes[i]`.
#[derive(Clone, Debug, Default)]
pub struct HierarchyReport {
    pub prototypes: Vec<PrototypeHierarchy>,
    pub proxy: ProxyReport,
    /// The plant has a mean look (it can be drawn as a point).
    pub mean_look: bool,
}

impl HierarchyReport {
    /// Every way the cook fell short. Nothing that failed is in the cooked files (a refused level
    /// is not written, a proxy that fails is not made), so what is drawn is within its error; a
    /// failure says where the hierarchy stops short and the plant costs more than it should.
    pub fn failures(&self) -> Vec<GateFailure> {
        let mut out = Vec::new();
        for (i, p) in self.prototypes.iter().enumerate() {
            if p.root_clusters <= MAX_ROOT_CLUSTERS {
                continue;
            }
            let last = p
                .levels
                .iter()
                .rev()
                .find(|l| !matches!(l.verdict, MergedVerdict::Accepted(_)));
            let why = last.map_or_else(
                || "no coarser level could be made".to_string(),
                |l| {
                    format!(
                        "the next level ({} triangles, error {:.4}) was {}",
                        l.triangles,
                        l.error,
                        l.verdict.describe()
                    )
                },
            );
            out.push(GateFailure {
                key: format!("prototype-roots:{i}"),
                title: format!("Prototype {i} ends in {} root clusters (at most {MAX_ROOT_CLUSTERS})", p.root_clusters),
                detail: format!(
                    "Its pieces' coarsest levels hold {} triangles (error {:.4}); {} merged levels were accepted and {why}. Every placement of it costs {} clusters however small it is on screen. The merge step for this kind of geometry has to be fixed in the cook (helio_clade_build::coarse); there is no fallback to the full mesh.",
                    p.base_triangles,
                    p.base_error,
                    p.levels.iter().filter(|l| matches!(l.verdict, MergedVerdict::Accepted(_))).count(),
                    p.root_clusters
                ),
            });
        }
        if let Some(reason) = &self.proxy.refused {
            let tries: Vec<String> = self.proxy.tries.iter().map(GateTry::describe).collect();
            out.push(GateFailure {
                key: "proxy".into(),
                title: "The plant has no proxy".into(),
                detail: format!(
                    "{reason}.{} A plant without a proxy is drawn as its placements at every distance. The cook (helio_clade_build::coarse) has to be fixed; there is no fallback to the full mesh.",
                    if tries.is_empty() { String::new() } else { format!(" Gate: {}.", tries.join("; ")) }
                ),
            });
        }
        if !self.mean_look {
            out.push(GateFailure {
                key: "mean-look".into(),
                title: "The plant has no mean look".into(),
                detail: "No view of the plant covers a pixel, so it cannot be drawn as a far point without baked views. Check the plant source's placements and materials.".into(),
            });
        }
        out
    }

    pub fn passed(&self) -> bool {
        self.failures().is_empty()
    }

    /// The report as log lines: one a prototype, the proxy, the mean look, then each failure.
    /// Bounded: at most `max_prototypes` prototype lines, then a count of the rest.
    pub fn lines(&self, max_prototypes: usize) -> Vec<String> {
        let mut out = vec![format!(
            "hierarchy: {} prototypes, gate {}",
            self.prototypes.len(),
            if self.passed() { "passed" } else { "FAILED" }
        )];
        for (i, p) in self.prototypes.iter().enumerate().take(max_prototypes) {
            let levels: Vec<String> = p
                .levels
                .iter()
                .map(|l| {
                    format!(
                        "{}@{:.4}{}",
                        l.triangles,
                        l.error,
                        if matches!(l.verdict, MergedVerdict::Accepted(_)) {
                            String::new()
                        } else {
                            format!(" ({})", l.verdict.describe())
                        }
                    )
                })
                .collect();
            out.push(format!(
                "  prototype {i}: base {} triangles @{:.4}, {} root clusters @{:.4}: {}",
                p.base_triangles,
                p.base_error,
                p.root_clusters,
                p.root_error,
                if levels.is_empty() {
                    "no merged level".to_string()
                } else {
                    levels.join(", ")
                }
            ));
        }
        if self.prototypes.len() > max_prototypes {
            out.push(format!(
                "  ... {} more prototypes",
                self.prototypes.len() - max_prototypes
            ));
        }
        match &self.proxy.refused {
            None => out.push(format!(
                "  proxy: {} triangles, error {:.4}, draws under {:.0} px",
                self.proxy.triangles, self.proxy.error, self.proxy.pixels
            )),
            Some(reason) => out.push(format!("  proxy: none ({reason})")),
        }
        out.extend(
            self.proxy
                .tries
                .iter()
                .map(|t| format!("    gate {}", t.describe())),
        );
        out.push(format!(
            "  mean look: {}",
            if self.mean_look { "written" } else { "none" }
        ));
        out.extend(
            self.failures()
                .into_iter()
                .map(|f| format!("  FAILED {}: {}", f.key, f.title)),
        );
        out
    }
}

fn put_piece(out: &mut Vec<u8>, p: &PieceReport) {
    out.extend_from_slice(&p.source_mesh.to_le_bytes());
    out.push(match p.kind {
        PieceKind::Tube => 0,
        PieceKind::Leaf => 1,
        PieceKind::Needle => 2,
        PieceKind::Solid => 3,
        PieceKind::Mixed => 4,
    });
    out.extend_from_slice(&(p.levels.len().min(u16::MAX as usize) as u16).to_le_bytes());
    for l in p.levels.iter().take(u16::MAX as usize) {
        out.extend_from_slice(&l.triangles.to_le_bytes());
        for f in [l.error, l.grow, l.widen] {
            out.extend_from_slice(&f.to_le_bytes());
        }
        let coverage = |out: &mut Vec<u8>, tag: u8, c: &Coverage| {
            out.push(tag);
            for f in [c.iou, c.floor, c.area] {
                out.extend_from_slice(&f.to_le_bytes());
            }
        };
        match &l.verdict {
            Verdict::Authored => out.push(0),
            Verdict::Exact => out.push(1),
            Verdict::Unmeasured => out.push(2),
            Verdict::Accepted(c) => coverage(out, 3, c),
            Verdict::Refused(c) => coverage(out, 4, c),
            Verdict::RefusedGrow { max } => {
                out.push(5);
                out.extend_from_slice(&max.to_le_bytes());
            }
        }
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Cursor<'_> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let end = self
            .at
            .checked_add(N)
            .filter(|&e| e <= self.bytes.len())
            .ok_or("cook report ends early")?;
        let out = self.bytes[self.at..end].try_into().unwrap();
        self.at = end;
        Ok(out)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take::<1>()?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take()?))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take()?))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take()?))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take()?))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take()?))
    }
    fn coverage(&mut self) -> Result<Coverage, String> {
        Ok(Coverage {
            iou: self.f64()?,
            floor: self.f64()?,
            area: self.f64()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> CookReport {
        let c = Coverage {
            iou: 0.91,
            floor: 0.87,
            area: 1.02,
        };
        let l = |t, v| LevelReport {
            triangles: t,
            error: 0.01 * t as f32,
            grow: 1.1,
            widen: 1.0,
            verdict: v,
        };
        CookReport {
            pieces: vec![
                PieceReport {
                    source_mesh: 0,
                    kind: PieceKind::Tube,
                    levels: vec![
                        l(100, Verdict::Authored),
                        l(50, Verdict::Accepted(c)),
                        l(10, Verdict::Refused(c)),
                    ],
                },
                PieceReport {
                    source_mesh: 3,
                    kind: PieceKind::Leaf,
                    levels: vec![
                        l(4, Verdict::Authored),
                        l(2, Verdict::Exact),
                        l(1, Verdict::RefusedGrow { max: 1.8 }),
                        l(1, Verdict::Unmeasured),
                    ],
                },
            ],
            truncated: false,
        }
    }

    const STAMP: ReportStamp = ReportStamp {
        cook_revision: 4,
        source_hash: 0xdead_beef_0123,
        options_hash: 7,
    };

    #[test]
    fn a_report_round_trips_exactly() {
        let bytes = sample().encode(STAMP);
        assert_eq!(CookReport::decode(&bytes).unwrap(), (STAMP, sample()));
        assert_eq!(bytes, sample().encode(STAMP), "same bytes twice");
    }

    #[test]
    fn damage_is_refused() {
        let bytes = sample().encode(STAMP);
        for at in [0, 5, 20, bytes.len() / 2, bytes.len() - 1] {
            let mut bad = bytes.clone();
            bad[at] ^= 0x40;
            assert!(
                CookReport::decode(&bad).is_err(),
                "a flipped byte at {at} is refused"
            );
        }
        assert!(CookReport::decode(&bytes[..bytes.len() - 3]).is_err());
        assert!(CookReport::decode(&[]).is_err());
    }

    /// The hierarchy's gate: a prototype over the root cluster bound, a refused proxy and a
    /// missing mean look are each a failure with a stable key; without them the cook passed.
    #[test]
    fn the_hierarchy_report_names_each_way_the_gate_failed() {
        let c = Coverage {
            iou: 0.9,
            floor: 0.8,
            area: 0.8,
        };
        let level = |triangles, verdict| MergedReport {
            cell: 0.1,
            triangles,
            error: 0.05,
            verdict,
        };
        let good = PrototypeHierarchy {
            base_triangles: 900,
            base_error: 0.02,
            levels: vec![
                level(700, MergedVerdict::Accepted(c)),
                level(300, MergedVerdict::Accepted(c)),
            ],
            root_clusters: 4,
            root_error: 0.05,
        };
        let stuck = PrototypeHierarchy {
            base_triangles: 9000,
            base_error: 0.02,
            levels: vec![level(4500, MergedVerdict::RefusedArea(c))],
            root_clusters: 138,
            root_error: 0.02,
        };
        let pass = HierarchyReport {
            prototypes: vec![good.clone()],
            proxy: ProxyReport {
                triangles: 5000,
                error: 0.2,
                pixels: 40.0,
                tries: vec![GateTry {
                    pixels: 40.0,
                    height: 60,
                    views: 16,
                    within: 16,
                    ..GateTry::default()
                }],
                refused: None,
            },
            mean_look: true,
        };
        assert!(pass.passed() && pass.failures().is_empty());
        assert!(pass.proxy.tries[0].passed() && !GateTry::default().passed());
        assert!(
            pass.lines(8)[0].ends_with("gate passed"),
            "{:?}",
            pass.lines(8)
        );
        let fail = HierarchyReport {
            prototypes: vec![good, stuck],
            proxy: ProxyReport {
                tries: vec![GateTry {
                    pixels: 40.0,
                    height: 60,
                    views: 16,
                    within: 9,
                    ..GateTry::default()
                }],
                refused: Some("no size passed the gate".into()),
                ..ProxyReport::default()
            },
            mean_look: false,
        };
        let failures = fail.failures();
        assert_eq!(
            failures.iter().map(|f| f.key.as_str()).collect::<Vec<_>>(),
            ["prototype-roots:1", "proxy", "mean-look"]
        );
        assert!(
            failures[0].title.contains("138 root clusters")
                && failures[0].detail.contains("refused: area 0.800"),
            "{:?}",
            failures[0]
        );
        assert!(
            failures[1].detail.contains("9/16 views") && failures[1].detail.contains("no fallback"),
            "{:?}",
            failures[1]
        );
        let lines = fail.lines(1);
        assert!(
            lines[0].ends_with("gate FAILED")
                && lines.iter().any(|l| l.contains("1 more prototypes"))
                && lines.iter().filter(|l| l.contains("FAILED ")).count() == 3,
            "{lines:?}"
        );
    }

    #[test]
    fn a_report_past_the_limit_keeps_its_first_pieces_and_says_so() {
        let levels = vec![
            LevelReport {
                triangles: 1,
                error: 0.0,
                grow: 1.0,
                widen: 1.0,
                verdict: Verdict::Refused(Coverage::default())
            };
            60_000
        ];
        let big = CookReport {
            pieces: (0..10)
                .map(|i| PieceReport {
                    source_mesh: i,
                    kind: PieceKind::Leaf,
                    levels: levels.clone(),
                })
                .collect(),
            truncated: false,
        };
        let bytes = big.encode(STAMP);
        assert!(bytes.len() <= MAX_REPORT_BYTES);
        let (_, back) = CookReport::decode(&bytes).unwrap();
        assert!(back.truncated);
        assert!(!back.pieces.is_empty() && back.pieces.len() < 10);
        assert_eq!(back.pieces[..], big.pieces[..back.pieces.len()]);
    }
}
