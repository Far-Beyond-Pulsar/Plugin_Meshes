//! Every number and sentence the editor shows, in plain words. No hashes, exponents or dashes: what is not known is
//! not said. Tested without a window.

use crate::document::{Document, Freshness};
use crate::model::{Block, Match, Model, Piece, SIDES};
use meshes_component::clade_job::{CookJob, State};

pub use crate::document::group;

/// Above this many times the original's triangles a Clade counts as heavier.
const HEAVIER: f32 = 1.02;

/// `1903471` -> `1.9 M`, `914423` -> `914 k`, `83` -> `83`.
pub fn short(n: u64) -> String {
    match n {
        // From here `k` would round to a thousand of them.
        999_500.. => format!("{:.1} M", n as f64 / 1e6),
        1_000.. => format!("{} k", (n as f64 / 1e3).round() as u64),
        _ => n.to_string(),
    }
}

pub fn percent(share: f32) -> String {
    format!("{:.0}%", share * 100.0)
}

pub fn count(n: u64, one: &str, many: &str) -> String {
    if n == 1 { format!("1 {one}") } else { format!("{} {many}", group(n)) }
}

pub fn copies(n: u64) -> String {
    count(n, "copy", "copies")
}

pub fn triangles(n: u64) -> String {
    format!("{} triangles", group(n))
}

/// A building block's size: `0.79 m`.
pub fn size(metres: f32) -> String {
    format!("{metres:.2} m")
}

/// A piece's, in centimetres under a metre: `5.4 cm`.
pub fn piece_size(metres: f32) -> String {
    if metres < 1.0 { format!("{:.1} cm", metres * 100.0) } else { format!("{metres:.1} m") }
}

pub fn metres(m: f32) -> String {
    format!("{m:.0} m")
}

/// A file's size, in decimal megabytes as the plan's tables count them
/// (`.agents/CLADE_PLAN.md`). The one place the editor writes a size on disk.
pub fn megabytes(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / 1e6)
}

pub fn used_from(m: f32) -> String {
    if m < 1.0 { "Close up".into() } else { metres(m) }
}

/// "4 building blocks, 383 pieces".
pub fn parts(model: &Model) -> String {
    format!("{}, {}", count(model.blocks.len() as u64, "building block", "building blocks"), count(model.pieces.len() as u64, "piece", "pieces"))
}

/// "236 pieces, 192 of them leaves".
pub fn placed(block: &Block) -> String {
    let pieces = count(block.placed.into(), "piece", "pieces");
    match block.leaves {
        0 => format!("{pieces}, no leaves"),
        n => format!("{pieces}, {} of them leaves", group(n.into())),
    }
}

/// The heading over a block's leaves or its twigs.
pub fn pieces_heading(leaf: bool, block: &Block, n: usize) -> String {
    match (leaf, block.leaves) {
        (true, _) => format!("Leaves ({n} {})", if n == 1 { "shape" } else { "shapes" }),
        (false, 0) => format!("Bark pieces ({n})"),
        (false, _) => format!("Twigs ({n})"),
    }
}

/// "Leaf 12: 90 triangles, 7,980 copies".
pub fn piece_tip(piece: &Piece) -> String {
    format!("{}: {}, {}", piece.name, triangles(piece.levels[0].triangles), copies(piece.copies))
}

/// How the Clade's triangles compare with the original's: the factor, and whether that is heavier.
pub fn factor(clade: u64, original: u64) -> (String, bool) {
    let times = clade as f32 / original.max(1) as f32;
    (format!("{times:.1}x"), times > HEAVIER)
}

/// The distance strip's title.
pub fn verdict(from: f32, clade: u64, original: Option<u64>) -> String {
    let from = metres(from);
    match original.filter(|&n| n > 0) {
        Some(original) => {
            let times = clade as f32 / original as f32;
            if times > HEAVIER {
                format!("At {from} this Clade draws {times:.1} times as many triangles as the original")
            } else {
                format!("At {from} this Clade draws {} of the original's triangles", percent(times))
            }
        }
        None => format!("At {from} this Clade draws {} triangles", short(clade)),
    }
}

/// What the whole tree's numbers are measured against.
pub fn compared(from: f32) -> String {
    format!("Compared with the original mesh at {}, averaged over {SIDES} sides.", metres(from))
}

/// "+5%", "0%", "-3%".
pub fn area(m: &Match) -> String {
    let more = ((m.area - 1.0) * 100.0).round() as i32;
    if more > 0 { format!("+{more}%") } else { format!("{more}%") }
}

/// Where the plant's build stands.
#[derive(Clone, Debug, PartialEq)]
pub enum Build {
    Reading,
    /// Only the built file is there: nothing to build it from.
    NoSource,
    Missing,
    OutOfDate,
    Current { seconds: Option<f32> },
    Waiting { ahead: usize },
    Running { progress: Option<f32> },
    Failed(String),
}

impl Build {
    pub fn of(doc: Option<&Document>, job: Option<&CookJob>) -> Self {
        let Some(doc) = doc else { return Self::Reading };
        match job.map(|j| (j.state, j)) {
            Some((State::Queued, j)) => return Self::Waiting { ahead: j.queue_position.unwrap_or(0) },
            Some((State::Running, j)) => return Self::Running { progress: j.progress },
            Some((State::Failed, j)) => return Self::Failed(j.error.clone().unwrap_or_default()),
            _ => {}
        }
        if doc.source.is_none() {
            return Self::NoSource;
        }
        // The composed file's freshness is the preparer's own test, of both files.
        match (&doc.cooked, doc.composed.as_ref().map(|c| c.freshness)) {
            (None, _) => Self::Missing,
            (Some(_), Some(Freshness::Current)) => Self::Current { seconds: job.filter(|j| j.state == State::Done).and_then(|j| j.elapsed).map(|e| e.as_secs_f32()) },
            _ => Self::OutOfDate,
        }
    }

    pub fn working(&self) -> bool {
        matches!(self, Self::Waiting { .. } | Self::Running { .. })
    }

    pub fn text(&self) -> String {
        match self {
            Self::Reading => "Reading the plant".into(),
            Self::NoSource => "Its source is missing, so it can't be rebuilt".into(),
            Self::Missing => "Not built yet".into(),
            Self::OutOfDate => "Out of date".into(),
            Self::Current { seconds: Some(s) } => format!("Up to date, built in {s:.0} s"),
            Self::Current { seconds: None } => "Up to date".into(),
            Self::Waiting { ahead: 0 } => "Rebuilding next. You can keep looking around".into(),
            Self::Waiting { ahead } => format!("Rebuilding after {}. You can keep looking around", count(*ahead as u64, "other task", "other tasks")),
            Self::Running { progress: Some(p) } => format!("Rebuilding, {}. You can keep looking around", percent(p.clamp(0.0, 1.0))),
            Self::Running { progress: None } => "Rebuilding. You can keep looking around".into(),
            Self::Failed(_) => "The last build failed".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::tests::model;

    #[test]
    fn numbers_read_as_the_design_writes_them() {
        assert_eq!([short(1_934_180), short(914_423), short(999_700), short(83)], ["1.9 M", "914 k", "1.0 M", "83"]);
        assert_eq!([size(0.79), size(19.99)], ["0.79 m", "19.99 m"]);
        assert_eq!([piece_size(0.054), piece_size(1.26)], ["5.4 cm", "1.3 m"]);
        assert_eq!([copies(1), copies(1253)], ["1 copy", "1,253 copies"]);
        assert_eq!([used_from(0.0), used_from(2.2)], ["Close up", "2 m"]);
        assert_eq!([area(&Match { outline: 0.8, area: 1.05 }), area(&Match { outline: 0.8, area: 0.97 }), area(&Match { outline: 0.8, area: 1.001 })], ["+5%", "-3%", "0%"]);
    }

    /// beech_B is 9.10 MB in the plan; divided by 2^20 it read 8.7 beside the same label.
    #[test]
    fn a_files_size_is_in_decimal_megabytes() {
        assert_eq!([megabytes(9_100_000), megabytes(1_048_576), megabytes(0)], ["9.1 MB", "1.0 MB", "0.0 MB"]);
    }

    #[test]
    fn the_verdict_says_heavier_only_when_it_is() {
        assert_eq!(verdict(25.0, 4_106_285, Some(1_995_772)), "At 25 m this Clade draws 2.1 times as many triangles as the original");
        assert_eq!(verdict(150.0, 1_000_000, Some(2_000_000)), "At 150 m this Clade draws 50% of the original's triangles");
        assert_eq!(verdict(10.0, 6_769_480, None), "At 10 m this Clade draws 6.8 M triangles");
        assert_eq!(factor(2_042_963, 1_995_772), ("1.0x".into(), true));
        assert_eq!(factor(1_995_772, 1_995_772), ("1.0x".into(), false));
    }

    #[test]
    fn parts_are_described_in_words() {
        let m = model();
        assert_eq!(parts(&m), "3 building blocks, 10 pieces");
        assert_eq!(placed(&m.blocks[0]), "40 pieces, 30 of them leaves");
        assert_eq!(placed(&m.blocks[2]), "40 pieces, no leaves");
        assert_eq!([pieces_heading(true, &m.blocks[0], 12), pieces_heading(false, &m.blocks[0], 99), pieces_heading(false, &m.blocks[2], 1)], ["Leaves (12 shapes)", "Twigs (99)", "Bark pieces (1)"]);
    }

    #[test]
    fn the_build_state_is_plain_words() {
        for (state, text) in [
            (Build::Current { seconds: Some(98.2) }, "Up to date, built in 98 s"),
            (Build::Running { progress: Some(0.454) }, "Rebuilding, 45%. You can keep looking around"),
            (Build::Waiting { ahead: 2 }, "Rebuilding after 2 other tasks. You can keep looking around"),
        ] {
            assert_eq!(state.text(), text);
        }
        assert_eq!(Build::of(None, None), Build::Reading);
    }
}
