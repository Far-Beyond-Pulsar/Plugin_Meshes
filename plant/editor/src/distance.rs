//! What the cook's levels do at a distance, on the CPU (`docs/public/docs/engine-dev/geometry/clade-editor-plan.md`; the MCP
//! tools `clade_report` and `clade_why` answer from it).
//!
//! The same decision the GPU makes, through `helio_clade_format::thinning::decide` (no copy of the
//! rule): for a plant seen from a distance, every placed piece takes the cheapest level whose error
//! projects under the pixel error, is thinned by its projected size, and is counted. The totals are
//! what the plant draws at that distance with the settings' defaults; [`why`] explains one piece.

#![cfg_attr(test, expect(clippy::disallowed_methods))]

use crate::document::Document;
use helio_clade_build::cook::largest_scale;
use helio_clade_build::layer::Overrides;
use helio_clade_build::report::PieceKind as Kind;
use helio_clade_build::source::compose;
use helio_clade_format::thinning::{
    Decision, PieceKind, PieceLevel, PlantTuning, Tuning, decide, part_rank, pixel_error_of,
    placement_offset,
};

/// The camera the numbers are for: the plant's centre axis at `distance` metres, eye height 1.7 m.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub distance: f32,
    pub fov_degrees: f32,
    pub height_px: f32,
    /// The frame temporal thinning rotates by (`None`: a still frame).
    pub frame: Option<u32>,
    /// Decide with the plant's own cooked tuning (off: the settings alone, as for a plant with none).
    pub use_plant_tuning: bool,
    /// The plant's own overrides over its cooked tuning and the pixel error (the Settings panel).
    pub overrides: Overrides,
}

impl Default for View {
    fn default() -> Self {
        Self {
            distance: 20.0,
            fov_degrees: 60.0,
            height_px: 1080.0,
            frame: None,
            use_plant_tuning: true,
            overrides: Overrides::NONE,
        }
    }
}

impl View {
    /// The tuning the decision reads for the plant: its cooked one (unless ignored), with the overrides over it.
    pub fn plant_tuning(&self, doc: &Document) -> PlantTuning {
        let cooked = if self.use_plant_tuning {
            doc.cooked
                .as_ref()
                .map_or(PlantTuning::NONE, |c| c.plant.tuning)
        } else {
            PlantTuning::NONE
        };
        self.overrides.apply(cooked)
    }

    /// The settings the decision reads: the pixel error times the plant's level bias.
    pub fn settings(&self, t: &Tuning) -> Tuning {
        Tuning {
            pixel_error: t.pixel_error * self.overrides.level_bias,
            ..*t
        }
    }

    /// How many pixels one metre covers at `distance` metres.
    pub fn px_per_metre(&self, distance: f32) -> f32 {
        (self.height_px * 0.5) / (distance.max(0.05) * (self.fov_degrees.to_radians() * 0.5).tan())
    }
}

/// The distances the panel offers, metres.
pub const DISTANCES: [f32; 8] = [2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0];

/// What the whole plant draws from one view.
#[derive(Clone, Debug, PartialEq)]
pub struct Summary {
    pub placements: usize,
    /// Pieces placed in all, and those that survive thinning.
    pub pieces: u64,
    pub drawn: u64,
    /// Triangles drawn, and at level 0 with nothing thinned.
    pub triangles: u64,
    pub full_triangles: u64,
    /// Per level: pieces drawn and their triangles.
    pub per_level: Vec<(u64, u64)>,
    /// The largest error a drawn piece shows, in pixels, and the pieces whose best level is still
    /// over the pixel error (the finest level is chosen when none fits).
    pub worst_px: f32,
    pub over_budget: u64,
}

impl Summary {
    pub fn thinned(&self) -> u64 {
        self.pieces - self.drawn
    }

    /// Triangles drawn over triangles at level 0, as a share.
    pub fn share(&self) -> f32 {
        if self.full_triangles == 0 {
            1.0
        } else {
            self.triangles as f32 / self.full_triangles as f32
        }
    }
}

/// One piece placed, ready to decide.
struct Placed {
    /// Its index in its prototype.
    piece: usize,
    mesh: usize,
    scale: f32,
    /// Distance from the eye to the nearest point of its bounding sphere, metres.
    near: f32,
    rank: u32,
}

fn kind_of(
    doc: &Document,
    mesh: usize,
    plant: PlantTuning,
) -> Option<(PieceKind, Vec<PieceLevel>)> {
    let c = doc.cooked.as_ref()?;
    let m = c.plant.meshes.get(mesh)?;
    let k = c.pieces.get(mesh)?.kind;
    let foliage = matches!(k, Kind::Leaf | Kind::Needle | Kind::Mixed);
    let kind = PieceKind {
        radius: m.radius,
        tube_radius: m.tube_radius,
        needle: k == Kind::Needle,
        solid: !foliage,
        foliage,
        plant,
    };
    let levels = m
        .levels
        .iter()
        .map(|l| PieceLevel {
            error: l.error,
            triangles: l.triangles.len() as u32,
            widen: l.widen,
        })
        .collect();
    Some((kind, levels))
}

/// Every piece of every placement, with its world scale, rank and distance from the eye.
fn placed(doc: &Document, view: &View, only: Option<usize>) -> Option<Vec<Placed>> {
    let c = doc.cooked.as_ref()?;
    let placements = doc.placements();
    if placements
        .iter()
        .any(|(p, _)| *p as usize >= c.plant.prototypes.len())
    {
        return None;
    }
    let b = doc.bounds?;
    let eye = [
        (b.min[0] + b.max[0]) * 0.5,
        1.7,
        (b.min[2] + b.max[2]) * 0.5 + view.distance,
    ];
    let mut out = Vec::new();
    for (i, (proto, t)) in placements.iter().enumerate() {
        if only.is_some_and(|o| o != i) {
            continue;
        }
        let offset = placement_offset(doc.rank_base.get(i).copied().unwrap_or(0));
        for (j, piece) in c.plant.prototypes[*proto as usize]
            .pieces
            .iter()
            .enumerate()
        {
            let Some(m) = c.plant.meshes.get(piece.mesh as usize) else {
                continue;
            };
            let world = compose(t, &piece.transform);
            let scale = largest_scale(&world);
            let ctr = m.centre;
            let at: [f32; 3] = std::array::from_fn(|r| {
                world[r][0] * ctr[0] + world[r][1] * ctr[1] + world[r][2] * ctr[2] + world[r][3]
            });
            let d =
                ((at[0] - eye[0]).powi(2) + (at[1] - eye[1]).powi(2) + (at[2] - eye[2]).powi(2))
                    .sqrt();
            out.push(Placed {
                piece: j,
                mesh: piece.mesh as usize,
                scale,
                near: (d - m.radius * scale).max(0.05),
                rank: part_rank(j as u32, offset),
            });
        }
    }
    Some(out)
}

/// What the plant draws from `view` under `t`; `None` without a cooked file.
pub fn summarise(doc: &Document, view: &View, t: &Tuning) -> Option<Summary> {
    let c = doc.cooked.as_ref()?;
    let tuning = view.plant_tuning(doc);
    let t = &view.settings(t);
    let kinds: Vec<Option<(PieceKind, Vec<PieceLevel>)>> = (0..c.plant.meshes.len())
        .map(|m| kind_of(doc, m, tuning))
        .collect();
    let mut s = Summary {
        placements: doc.placements().len(),
        pieces: 0,
        drawn: 0,
        triangles: 0,
        full_triangles: 0,
        per_level: Vec::new(),
        worst_px: 0.0,
        over_budget: 0,
    };
    for p in placed(doc, view, None)? {
        let Some((kind, levels)) = kinds.get(p.mesh).and_then(|k| k.as_ref()) else {
            continue;
        };
        let ppu = view.px_per_metre(p.near) * p.scale;
        let d = decide(levels, kind, ppu, p.rank, view.frame, t);
        s.pieces += 1;
        s.full_triangles += levels.first().map_or(0, |l| l.triangles as u64);
        if d.scale > 0.0 {
            let shown = levels.get(d.level as usize).map_or(0.0, |l| l.error * ppu);
            s.worst_px = s.worst_px.max(shown);
            if shown > pixel_error_of(kind, t) {
                s.over_budget += 1;
            }
            let tris = levels
                .get(d.level as usize)
                .map_or(0, |l| l.triangles as u64);
            s.drawn += 1;
            s.triangles += tris;
            if s.per_level.len() <= d.level as usize {
                s.per_level.resize(d.level as usize + 1, (0, 0));
            }
            s.per_level[d.level as usize].0 += 1;
            s.per_level[d.level as usize].1 += tris;
        }
    }
    Some(s)
}

/// One piece's decision, with the numbers behind it.
#[derive(Clone, Debug, PartialEq)]
pub struct Why {
    pub decision: Decision,
    pub lines: Vec<(String, String)>,
}

/// Why piece `piece` of placement `placement` is drawn as it is from `view` (the GPU's decision
/// on the CPU): `None` without a cooked file or for a placement or piece that does not exist.
pub fn why(doc: &Document, view: &View, t: &Tuning, placement: usize, piece: usize) -> Option<Why> {
    let c = doc.cooked.as_ref()?;
    let proto = doc.placements().get(placement)?.0;
    if piece >= c.plant.prototypes.get(proto as usize)?.pieces.len() {
        return None;
    }
    let all = placed(doc, view, Some(placement))?;
    let p = all.iter().find(|p| p.piece == piece)?;
    let t = &view.settings(t);
    let (kind, levels) = kind_of(doc, p.mesh, view.plant_tuning(doc))?;
    let ppu = view.px_per_metre(p.near) * p.scale;
    let d = decide(&levels, &kind, ppu, p.rank, view.frame, t);
    let pe = pixel_error_of(&kind, t);
    let lv = levels.get(d.level as usize)?;
    let mut lines = vec![
        (
            "Drawn".to_string(),
            format!("L{} of {}, {} tris", d.level, levels.len(), lv.triangles),
        ),
        (
            "Distance".to_string(),
            format!(
                "{:.1} m to the sphere's near point, {:.2} px per cm",
                p.near,
                view.px_per_metre(p.near) / 100.0
            ),
        ),
        (
            "Cut".to_string(),
            format!(
                "error {:.2} cm -> {:.2} px {} pixel error {:.2}",
                lv.error * p.scale * 100.0,
                lv.error * ppu,
                if lv.error * ppu <= pe { "<=" } else { ">" },
                pe
            ),
        ),
    ];
    if let Some(parent) = d.level.checked_sub(1).and_then(|l| levels.get(l as usize)) {
        lines.push((
            "Parent".to_string(),
            format!(
                "L{} error {:.2} px, {}",
                d.level - 1,
                parent.error * ppu,
                if parent.error * ppu > pe || parent.triangles >= lv.triangles {
                    "over the pixel error: kept the cheaper level"
                } else {
                    "also fits: the cheapest of the fitting levels wins"
                }
            ),
        ));
    }
    let diameter = 2.0 * kind.radius * ppu;
    lines.push((
        "Thinning".to_string(),
        if kind.foliage {
            format!(
                "size {:.1} px vs part size {:.2} px, rank {:#x}: {}",
                diameter,
                kind.plant.part_px(t),
                p.rank,
                if d.scale > 0.0 {
                    "survives"
                } else {
                    "thinned out"
                }
            )
        } else if kind.tube_radius > 0.0 {
            format!(
                "width {:.2} px vs {:.2} px, rank {:#x}: {}",
                2.0 * kind.tube_radius * lv.widen * ppu,
                kind.plant.twig_px(t),
                p.rank,
                if d.scale > 0.0 {
                    "survives"
                } else {
                    "thinned out"
                }
            )
        } else {
            "bark that is not a tube: never thinned".to_string()
        },
    ));
    lines.push((
        "Enlargement".to_string(),
        format!(
            "{:.2}x{}, tube widening {:.2}x",
            d.scale,
            if d.across { " across its axis" } else { "" },
            d.widen
        ),
    ));
    Some(Why { decision: d, lines })
}

// ---- APPEND to plugins/vendor/meshes/plant/editor/src/distance.rs (before its #[cfg(test)] module, if any) ----
// The thin API the MCP tools `clade_report` and `clade_why` (meshes plugin root, `src/clade_tools.rs`) call: the same
// `summarise` and `why` the Levels panel calls, as plain JSON. `serde_json` is already a dependency of this crate.

/// A summary as JSON (what `clade_report` returns for one distance).
pub fn summary_json(distance: f32, s: &Summary) -> serde_json::Value {
    serde_json::json!({
        "distance_m": distance,
        "placements": s.placements,
        "pieces": s.pieces,
        "drawn": s.drawn,
        "thinned": s.thinned(),
        "triangles": s.triangles,
        "full_triangles": s.full_triangles,
        "share": s.share(),
        "per_level": s.per_level.iter().enumerate().map(|(level, (pieces, triangles))| serde_json::json!({ "level": level, "pieces": pieces, "triangles": triangles })).collect::<Vec<_>>(),
        "worst_px": s.worst_px,
        "over_budget": s.over_budget,
    })
}

/// What the plant draws at each of `distances` from `view` under `t` (`view.distance` is replaced by
/// each): one [`summary_json`] per distance. `None` without a cooked file.
pub fn report_json(
    doc: &Document,
    view: &View,
    t: &Tuning,
    distances: &[f32],
) -> Option<serde_json::Value> {
    let mut out = Vec::with_capacity(distances.len());
    for &distance in distances {
        out.push(summary_json(
            distance,
            &summarise(doc, &View { distance, ..*view }, t)?,
        ));
    }
    Some(serde_json::Value::Array(out))
}

/// One piece's decision as JSON (what `clade_why` returns): the [`Decision`] and the readout's lines, as
/// the Levels panel's "Why this level" shows them. `None` without a cooked file or for a placement or
/// piece that does not exist.
pub fn why_json(
    doc: &Document,
    view: &View,
    t: &Tuning,
    placement: usize,
    piece: usize,
) -> Option<serde_json::Value> {
    let w = why(doc, view, t, placement, piece)?;
    Some(serde_json::json!({
        "placement": placement,
        "piece": piece,
        "distance_m": view.distance,
        "decision": { "level": w.decision.level, "scale": w.decision.scale, "widen": w.decision.widen, "across": w.decision.across },
        "lines": w.lines.iter().map(|(k, v)| serde_json::json!({ "what": k, "value": v })).collect::<Vec<_>>(),
    }))
}

// ---- the gate test: add inside distance.rs as `#[cfg(test)] mod tests` (it needs `placed` and `kind_of`, private to this file) ----
#[cfg(test)]
mod tests {
    use super::*;
    use helio_clade_build::cook::{CookOptions, cook_asset_reported};

    /// 1,000 random picks: the Why readout (and its JSON, as the tool returns it) is the very `decide` call
    /// on the piece's own chain, kind and projected size, not a copy of the rule.
    #[test]
    fn a_thousand_random_picks_equal_decide() {
        let d = std::env::temp_dir().join(format!("clade_editor_why_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let src = crate::document::tests::sample();
        let bytes = src.encode().unwrap();
        let path = d.join("bush.plantsrc");
        std::fs::write(&path, &bytes).unwrap();
        let (plant, _) = cook_asset_reported(
            &src,
            helio_clade_format::fnv1a64(&bytes),
            &CookOptions::DEFAULT,
        );
        std::fs::write(d.join("bush.clade"), plant.encode().unwrap()).unwrap();
        let doc = Document::open(&path, None);
        let t = Tuning::DEFAULT;
        let placements = doc.placements().len();
        let mut state = 0x9e37_79b9u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as f32 / (1u32 << 24) as f32
        };
        let (mut thinned, mut drawn) = (0, 0);
        for _ in 0..1000 {
            let view = View {
                distance: 0.3 + next() * 600.0,
                frame: if next() < 0.5 {
                    None
                } else {
                    Some((next() * 64.0) as u32)
                },
                use_plant_tuning: next() < 0.5,
                ..View::default()
            };
            let placement = (next() * placements as f32) as usize % placements;
            let piece = (next() * 3.0) as usize % 3;
            let w = why(&doc, &view, &t, placement, piece).expect("a piece of the sample");
            // The decision, recomputed here from the same placed piece and chain.
            let all = placed(&doc, &view, Some(placement)).unwrap();
            let p = all.iter().find(|p| p.piece == piece).unwrap();
            assert_eq!(
                p.rank,
                part_rank(piece as u32, placement_offset(doc.rank_base[placement])),
                "the composed form's rank"
            );
            let (kind, levels) = kind_of(&doc, p.mesh, view.plant_tuning(&doc)).unwrap();
            let expect = decide(
                &levels,
                &kind,
                view.px_per_metre(p.near) * p.scale,
                p.rank,
                view.frame,
                &view.settings(&t),
            );
            assert_eq!(
                w.decision, expect,
                "{view:?} placement {placement} piece {piece}"
            );
            let j = why_json(&doc, &view, &t, placement, piece).unwrap();
            assert_eq!(j["decision"]["level"], expect.level);
            assert_eq!(
                j["decision"]["scale"].as_f64().unwrap() as f32,
                expect.scale
            );
            assert_eq!(j["decision"]["across"], expect.across);
            assert_eq!(j["lines"].as_array().unwrap().len(), w.lines.len());
            if expect.scale > 0.0 {
                drawn += 1
            } else {
                thinned += 1
            }
        }
        assert!(
            drawn > 0 && thinned > 0,
            "the picks must cover both a drawn and a thinned piece ({drawn} / {thinned})"
        );
        // The report is the summaries, one per distance.
        let r = report_json(&doc, &View::default(), &t, &DISTANCES).unwrap();
        assert_eq!(r.as_array().unwrap().len(), DISTANCES.len());
        assert!(why_json(&doc, &View::default(), &t, 99, 0).is_none());
        let _ = std::fs::remove_dir_all(&d);
    }
}
