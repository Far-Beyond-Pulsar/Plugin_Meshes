//! What the editor shows and what is selected, with no UI: the one selection every part of the window follows,
//! the compare mode, the distance, and which rows the parts list and the atlas hold. Tested without a window.

use std::collections::HashSet;
use std::ops::Range;

use serde::{Deserialize, Serialize};

use crate::model::{Block, DISTANCES, Model, Show};

/// The centre's tabs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Tab {
    #[default]
    Viewport,
    Atlas,
}

/// How the original mesh and the Clade are put side by side.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Compare {
    #[default]
    SideBySide,
    Wipe,
    Difference,
    Original,
    Clade,
}

impl Compare {
    pub const ALL: [Self; 5] = [
        Self::SideBySide,
        Self::Wipe,
        Self::Difference,
        Self::Original,
        Self::Clade,
    ];

    /// The translation key of the name; also the button's id.
    pub fn key(self) -> &'static str {
        match self {
            Self::SideBySide => "Clade.Mode.SideBySide",
            Self::Wipe => "Clade.Mode.Wipe",
            Self::Difference => "Clade.Mode.Difference",
            Self::Original => "Clade.Mode.Original",
            Self::Clade => "Clade.Mode.Clade",
        }
    }

    pub fn label(self) -> String {
        rust_i18n::t!(self.key()).to_string()
    }

    /// Whether the original mesh is drawn.
    pub fn draws_original(self) -> bool {
        matches!(self, Self::SideBySide | Self::Wipe | Self::Original)
    }

    /// Whether the Clade is drawn.
    pub fn draws_clade(self) -> bool {
        matches!(self, Self::SideBySide | Self::Wipe | Self::Clade)
    }
}

/// The one selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Selection {
    #[default]
    Plant,
    /// A building block at one of its detail levels (indices in [`Model::blocks`] and [`Block::levels`]).
    Block { block: usize, level: usize },
    /// An index in [`Model::pieces`].
    Piece(usize),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Sort {
    #[default]
    Costliest,
    MostCopies,
    Name,
}

impl Sort {
    pub const ALL: [Self; 3] = [Self::Costliest, Self::MostCopies, Self::Name];

    /// The translation key of the name; also the button's id.
    pub fn key(self) -> &'static str {
        match self {
            Self::Costliest => "Clade.Sort.Costliest",
            Self::MostCopies => "Clade.Sort.MostCopies",
            Self::Name => "Clade.Sort.Name",
        }
    }

    pub fn label(self) -> String {
        rust_i18n::t!(self.key()).to_string()
    }
}

/// Which pieces the atlas shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pieces {
    #[default]
    All,
    Leaves,
    Bark,
}

impl Pieces {
    pub const ALL: [Self; 3] = [Self::All, Self::Leaves, Self::Bark];

    /// The translation key of the name; also the button's id.
    pub fn key(self) -> &'static str {
        match self {
            Self::All => "Clade.Pieces.All",
            Self::Leaves => "Clade.Pieces.Leaves",
            Self::Bark => "Clade.Pieces.Bark",
        }
    }

    pub fn label(self) -> String {
        rust_i18n::t!(self.key()).to_string()
    }

    fn takes(self, leaf: bool) -> bool {
        match self {
            Self::All => true,
            Self::Leaves => leaf,
            Self::Bark => !leaf,
        }
    }
}

/// The atlas's tile sizes, pixels: the slider's ends, and where it stands at first.
pub const TILE: Range<f32> = 40.0..150.0;
pub const TILE_DEFAULT: f32 = 62.0;
/// The distance a plant opens at (an index in [`DISTANCES`]: 25 m).
const OPENS_AT: usize = 1;

#[derive(Clone, Debug, PartialEq)]
pub struct Look {
    pub tab: Tab,
    pub compare: Compare,
    pub selection: Selection,
    /// The selected block stands out in the Clade.
    pub highlight: bool,
    /// The selected block is all of the Clade that is drawn.
    pub only: bool,
    /// An index in [`DISTANCES`].
    pub distance: usize,
    /// The blocks whose pieces the parts list shows.
    pub open: HashSet<usize>,
    pub query: String,
    pub sort: Sort,
    pub pieces: Pieces,
    pub tile: f32,
}

impl Default for Look {
    fn default() -> Self {
        Self {
            tab: Tab::default(),
            compare: Compare::default(),
            selection: Selection::Plant,
            highlight: true,
            only: false,
            distance: OPENS_AT,
            open: HashSet::new(),
            query: String::new(),
            sort: Sort::default(),
            pieces: Pieces::default(),
            tile: TILE_DEFAULT,
        }
    }
}

impl Look {
    /// The distance looked from, metres.
    pub fn metres(&self) -> f32 {
        DISTANCES[self.distance]
    }

    /// The block the selection is in.
    pub fn block(&self, model: &Model) -> Option<usize> {
        match self.selection {
            Selection::Plant => None,
            Selection::Block { block, .. } => Some(block),
            Selection::Piece(piece) => model.pieces.get(piece).map(|p| p.block),
        }
    }

    pub fn pick_plant(&mut self) {
        self.selection = Selection::Plant;
        self.only = false;
    }

    /// A block, at the level the plant draws most of it at from the distance looked from.
    pub fn pick_block(&mut self, block: usize, model: &Model) {
        self.selection = Selection::Block {
            block,
            level: self.drawn_level(block, model),
        };
    }

    /// A click on a block's card: a second one lets it go.
    pub fn click_block(&mut self, block: usize, model: &Model) {
        match self.selection {
            Selection::Block { block: now, .. } if now == block => self.pick_plant(),
            _ => self.pick_block(block, model),
        }
    }

    pub fn pick_level(&mut self, block: usize, level: usize) {
        self.selection = Selection::Block { block, level };
    }

    /// A piece; its block opens in the parts list so the piece is seen there too.
    pub fn pick_piece(&mut self, piece: usize, model: &Model) {
        let Some(p) = model.pieces.get(piece) else {
            return;
        };
        self.selection = Selection::Piece(piece);
        self.open.insert(p.block);
    }

    /// Looks from another distance; a selected block follows to the level it has there.
    pub fn look_from(&mut self, distance: usize, model: &Model) {
        self.distance = distance.min(DISTANCES.len() - 1);
        if let Selection::Block { block, .. } = self.selection {
            self.pick_block(block, model);
        }
    }

    pub fn show(&mut self, what: Show, model: &Model) {
        match what {
            Show::Distance(distance) => self.look_from(distance, model),
            Show::Block(block) => self.pick_block(block, model),
        }
    }

    /// `Highlight part` was pressed. False: there is no part to highlight.
    pub fn toggle_highlight(&mut self) -> bool {
        if self.selection == Selection::Plant {
            return false;
        }
        self.highlight = !self.highlight;
        self.only = false;
        true
    }

    /// `Only this part` was pressed. False: there is no part to show alone.
    pub fn toggle_only(&mut self) -> bool {
        if self.selection == Selection::Plant {
            return false;
        }
        self.only = !self.only;
        if self.only && !self.compare.draws_clade() {
            self.compare = Compare::SideBySide;
        }
        true
    }

    pub fn compare_by(&mut self, compare: Compare) {
        self.compare = compare;
    }

    /// The level (an index in [`Block::levels`]) the plant draws most of `block` at from here.
    pub fn drawn_level(&self, block: usize, model: &Model) -> usize {
        let last = model
            .blocks
            .get(block)
            .map_or(0, |b| b.levels.len().saturating_sub(1));
        model.at[self.distance]
            .level
            .get(block)
            .copied()
            .unwrap_or(0)
            .min(last)
    }

    /// Drops what a new model of the plant no longer has.
    pub fn fit(&mut self, model: &Model) {
        let keeps = match self.selection {
            Selection::Plant => true,
            Selection::Block { block, level } => model
                .blocks
                .get(block)
                .is_some_and(|b| level < b.levels.len()),
            Selection::Piece(piece) => piece < model.pieces.len(),
        };
        if !keeps {
            self.pick_plant();
        }
        self.open.retain(|&b| b < model.blocks.len());
    }

    /// The compare mode in force: a plant with no original has only its Clade to show, whatever was picked.
    pub fn compared(&self, model: &Model) -> Compare {
        if model.original.is_some() {
            self.compare
        } else {
            Compare::Clade
        }
    }
}

/// Whether `piece` (an index in [`Model::pieces`]) is one a search for `query` (lower case) names.
fn piece_matches(query: &str, model: &Model, piece: usize) -> bool {
    let p = &model.pieces[piece];
    p.name.to_lowercase().contains(query)
        || (if p.leaf {
            rust_i18n::t!("Clade.Search.Leaves").to_string()
        } else {
            rust_i18n::t!("Clade.Search.Bark").to_string()
        })
        .split(' ')
        .any(|word| word.starts_with(query))
}

/// The blocks the parts list shows for `query`, in `sort` order: those it names, and those with a piece it names.
pub fn listed(model: &Model, query: &str, sort: Sort, distance: usize) -> Vec<usize> {
    let query = query.trim().to_lowercase();
    let mut blocks: Vec<usize> = (0..model.blocks.len())
        .filter(|&b| {
            query.is_empty()
                || named(&query, &model.blocks[b])
                || model.blocks[b]
                    .pieces
                    .iter()
                    .any(|&p| piece_matches(&query, model, p))
        })
        .collect();
    let cost = |b: usize| model.at[distance].triangles.get(b).copied().unwrap_or(0);
    match sort {
        Sort::Costliest => blocks.sort_by_key(|&b| std::cmp::Reverse(cost(b))),
        Sort::MostCopies => blocks.sort_by_key(|&b| std::cmp::Reverse(model.blocks[b].copies)),
        Sort::Name => blocks.sort_by(|&a, &b| model.blocks[a].name.cmp(&model.blocks[b].name)),
    }
    blocks
}

fn named(query: &str, block: &Block) -> bool {
    block.name.to_lowercase().contains(query)
}

/// The pieces of `block` a search for `query` keeps, leaves first: all of them when it names the block or is empty,
/// else those it names.
pub fn kept<'a>(
    model: &'a Model,
    query: &str,
    block: usize,
) -> impl Iterator<Item = usize> + use<'a> {
    let query = query.trim().to_lowercase();
    let all = query.is_empty() || named(&query, &model.blocks[block]);
    (model.blocks[block].pieces.iter().copied())
        .filter(move |&p| all || piece_matches(&query, model, p))
}

/// A row of the parts list. A tile row holds a range of the leaves or the twigs of [`PartRows::pieces`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PartRow {
    Block(usize),
    Heading {
        leaf: bool,
        block: usize,
        count: usize,
    },
    Tiles(Range<usize>),
}

/// The parts list laid out: its rows, and the pieces its tile rows name.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PartRows {
    pub rows: Vec<PartRow>,
    pub pieces: Vec<usize>,
}

impl PartRows {
    pub fn of(model: &Model, look: &Look, columns: usize) -> Self {
        let mut out = Self::default();
        for block in listed(model, &look.query, look.sort, look.distance) {
            out.rows.push(PartRow::Block(block));
            if !look.open.contains(&block) {
                continue;
            }
            for leaf in [true, false] {
                let first = out.pieces.len();
                out.pieces.extend(
                    kept(model, &look.query, block).filter(|&p| model.pieces[p].leaf == leaf),
                );
                let count = out.pieces.len() - first;
                if count > 0 {
                    out.rows.push(PartRow::Heading { leaf, block, count });
                    out.rows
                        .extend(tile_rows(first..out.pieces.len(), columns).map(PartRow::Tiles));
                }
            }
        }
        out
    }

    /// The row that holds `piece`.
    pub fn row_of(&self, piece: usize) -> Option<usize> {
        let at = self.pieces.iter().position(|&p| p == piece)?;
        self.rows
            .iter()
            .position(|row| matches!(row, PartRow::Tiles(range) if range.contains(&at)))
    }

    pub fn row_of_block(&self, block: usize) -> Option<usize> {
        self.rows
            .iter()
            .position(|row| *row == PartRow::Block(block))
    }
}

/// A row of the atlas.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AtlasRow {
    TreesTitle,
    Trees,
    BlocksTitle,
    /// A block at every detail level.
    Levels(usize),
    PiecesTitle {
        count: usize,
    },
    /// A run of [`AtlasRows::pieces`] of one block; `first` names the block (with how many it has here).
    Tiles {
        block: usize,
        first: Option<usize>,
        pieces: Range<usize>,
    },
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AtlasRows {
    pub rows: Vec<AtlasRow>,
    pub pieces: Vec<usize>,
}

impl AtlasRows {
    pub fn of(model: &Model, shown: Pieces, columns: usize) -> Self {
        let mut out = Self::default();
        let mut tiles = Vec::new();
        for (block, b) in model.blocks.iter().enumerate() {
            let first = out.pieces.len();
            // `Block::pieces` is leaves first, larger first.
            out.pieces.extend(
                b.pieces
                    .iter()
                    .copied()
                    .filter(|&p| shown.takes(model.pieces[p].leaf)),
            );
            let count = out.pieces.len() - first;
            tiles.extend(tile_rows(first..out.pieces.len(), columns).map(|pieces| {
                AtlasRow::Tiles {
                    block,
                    first: (pieces.start == first).then_some(count),
                    pieces,
                }
            }));
        }
        out.rows
            .extend([AtlasRow::TreesTitle, AtlasRow::Trees, AtlasRow::BlocksTitle]);
        out.rows
            .extend((0..model.blocks.len()).map(AtlasRow::Levels));
        out.rows.push(AtlasRow::PiecesTitle {
            count: out.pieces.len(),
        });
        out.rows.append(&mut tiles);
        out
    }
}

fn tile_rows(pieces: Range<usize>, columns: usize) -> impl Iterator<Item = Range<usize>> {
    let columns = columns.max(1);
    pieces
        .clone()
        .step_by(columns)
        .map(move |start| start..(start + columns).min(pieces.end))
}

/// How many tiles of at least `tile` pixels with `gap` between them fit `width`, and how wide each is then.
pub fn columns(width: f32, tile: f32, gap: f32) -> (usize, f32) {
    let n = (((width + gap) / (tile + gap)).floor() as usize).max(1);
    (n, ((width - gap * (n - 1) as f32) / n as f32).max(1.0))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::model::{AtDistance, Concern, Level, Match, Original, Piece};

    /// A plant of two leafy branches and a trunk, as the data package would describe one.
    pub(crate) fn model() -> Model {
        let level = |triangles, used_from| Level {
            triangles,
            used_from,
        };
        let piece = |mesh, block, leaf, copies| Piece {
            mesh,
            block,
            leaf,
            name: if leaf {
                format!("Leaf {mesh}")
            } else {
                format!("Twig {mesh}")
            },
            copies,
            size: 0.1,
            levels: vec![level(90, 0.0), level(10, 20.0)],
        };
        let block = |prototype, name: &str, copies, pieces: Vec<usize>, leaves| Block {
            prototype,
            name: name.into(),
            copies,
            size: 0.8,
            placed: 40,
            leaves,
            pieces,
            levels: vec![level(52_244, 0.0), level(12_845, 2.0), level(2_572, 40.0)],
        };
        let at = |scale: u64, l: usize| AtDistance {
            triangles: vec![900 * scale, 1900 * scale, 30 * scale],
            leaves_drawn: vec![30, 40, 0],
            leaves: vec![46, 76, 0],
            level: vec![l, l, 0],
            ..Default::default()
        };
        Model {
            name: "bush".into(),
            blocks: vec![
                block(0, "Leafy branch A", 255, vec![0, 1, 2], 30),
                block(1, "Leafy branch B", 253, vec![3, 4, 5, 6, 7], 20),
                block(2, "Trunk and limbs", 1, vec![8, 9], 0),
            ],
            pieces: vec![
                piece(0, 0, true, 100),
                piece(1, 0, true, 90),
                piece(2, 0, false, 80),
                piece(3, 1, true, 70),
                piece(4, 1, true, 60),
                piece(5, 1, true, 50),
                piece(6, 1, false, 40),
                piece(7, 1, false, 30),
                piece(8, 2, false, 1),
                piece(9, 2, false, 1),
            ],
            at: [at(3, 0), at(2, 1), at(1, 2), at(1, 2)],
            original: Some(Original {
                path: "bush.mesh".into(),
                triangles: 2830,
            }),
            matches: [Some(Match {
                outline: 0.86,
                area: 1.05,
            }); 4],
            concerns: vec![
                Concern {
                    serious: true,
                    title: "Heavier than the original".into(),
                    detail: "Up to 3 times the triangles.".into(),
                    show: Show::Distance(0),
                },
                Concern {
                    serious: false,
                    title: "Trunk stops simplifying early".into(),
                    detail: "Its simplest form still has 6,654 triangles.".into(),
                    show: Show::Block(2),
                },
            ],
        }
    }

    #[test]
    fn a_block_opens_at_the_level_drawn_from_here_and_follows_the_distance() {
        let m = model();
        let mut look = Look::default();
        look.click_block(1, &m);
        assert_eq!(look.selection, Selection::Block { block: 1, level: 1 });
        look.look_from(3, &m);
        assert_eq!(look.selection, Selection::Block { block: 1, level: 2 });
        look.pick_level(1, 0);
        look.click_block(1, &m);
        assert_eq!(
            look.selection,
            Selection::Plant,
            "a second click lets it go"
        );
    }

    #[test]
    fn a_piece_belongs_to_its_block_and_opens_it() {
        let m = model();
        let mut look = Look::default();
        look.pick_piece(6, &m);
        assert_eq!(
            (look.selection, look.block(&m)),
            (Selection::Piece(6), Some(1))
        );
        assert!(look.open.contains(&1));
        look.pick_piece(99, &m);
        assert_eq!(look.selection, Selection::Piece(6), "no such piece");
    }

    #[test]
    fn highlight_and_only_need_a_part_and_the_clade() {
        let m = model();
        let mut look = Look::default();
        assert!(!look.toggle_highlight() && !look.toggle_only());
        assert!(look.highlight && !look.only);
        look.pick_block(0, &m);
        look.compare_by(Compare::Difference);
        assert!(look.toggle_only());
        assert_eq!((look.only, look.compare), (true, Compare::SideBySide));
        assert!(look.toggle_highlight());
        assert!(!look.only && !look.highlight);
        assert!(look.toggle_only());
        look.pick_plant();
        assert!(!look.only, "the whole plant is never one part");
    }

    #[test]
    fn a_concern_shows_what_it_is_about() {
        let m = model();
        let mut look = Look::default();
        look.show(m.concerns[0].show, &m);
        assert_eq!(look.distance, 0);
        look.show(m.concerns[1].show, &m);
        assert_eq!(look.block(&m), Some(2));
    }

    #[test]
    fn a_rebuilt_plant_keeps_what_it_still_has() {
        let mut m = model();
        let mut look = Look::default();
        look.pick_piece(9, &m);
        look.fit(&m);
        assert_eq!(look.selection, Selection::Piece(9));
        m.pieces.truncate(5);
        m.blocks.truncate(1);
        m.original = None;
        look.fit(&m);
        assert_eq!(
            (look.selection, look.compared(&m)),
            (Selection::Plant, Compare::Clade)
        );
        assert_eq!(
            look.compare,
            Compare::SideBySide,
            "the choice stands for the next plant"
        );
        assert!(look.open.is_empty());
    }

    #[test]
    fn the_list_sorts_and_searches_blocks_and_pieces() {
        let m = model();
        assert_eq!(listed(&m, "", Sort::Costliest, 1), [1, 0, 2]);
        assert_eq!(listed(&m, "", Sort::MostCopies, 1), [0, 1, 2]);
        assert_eq!(listed(&m, "", Sort::Name, 1), [0, 1, 2]);
        assert_eq!(listed(&m, "trunk", Sort::Name, 1), [2]);
        assert_eq!(listed(&m, "Leaf 4", Sort::Name, 1), [1]);
        assert_eq!(listed(&m, "bark", Sort::Name, 1), [0, 1, 2]);
        assert!(listed(&m, "nothing", Sort::Name, 1).is_empty());
    }

    #[test]
    fn the_parts_list_holds_every_piece_of_an_open_block_once() {
        let m = model();
        let mut look = Look::default();
        assert_eq!(
            PartRows::of(&m, &look, 2).rows,
            [PartRow::Block(1), PartRow::Block(0), PartRow::Block(2)]
        );
        look.open.insert(1);
        let list = PartRows::of(&m, &look, 2);
        assert_eq!(list.pieces, [3, 4, 5, 6, 7]);
        assert_eq!(
            list.rows,
            [
                PartRow::Block(1),
                PartRow::Heading {
                    leaf: true,
                    block: 1,
                    count: 3
                },
                PartRow::Tiles(0..2),
                PartRow::Tiles(2..3),
                PartRow::Heading {
                    leaf: false,
                    block: 1,
                    count: 2
                },
                PartRow::Tiles(3..5),
                PartRow::Block(0),
                PartRow::Block(2)
            ]
        );
        assert_eq!(
            (list.row_of(5), list.row_of(0), list.row_of_block(2)),
            (Some(3), None, Some(7))
        );
        look.query = "leaf 4".into();
        assert_eq!(
            PartRows::of(&m, &look, 2).pieces,
            [4],
            "a search for a piece keeps only it"
        );
        look.query = "branch b".into();
        assert_eq!(
            PartRows::of(&m, &look, 2).pieces.len(),
            5,
            "a search for the block keeps its pieces"
        );
    }

    #[test]
    fn the_atlas_holds_the_pieces_the_filter_takes() {
        let m = model();
        let all = AtlasRows::of(&m, Pieces::All, 4);
        assert_eq!(all.pieces.len(), m.pieces.len());
        assert_eq!(
            all.rows[..6],
            [
                AtlasRow::TreesTitle,
                AtlasRow::Trees,
                AtlasRow::BlocksTitle,
                AtlasRow::Levels(0),
                AtlasRow::Levels(1),
                AtlasRow::Levels(2)
            ]
        );
        assert_eq!(
            all.rows[7..],
            [
                AtlasRow::Tiles {
                    block: 0,
                    first: Some(3),
                    pieces: 0..3
                },
                AtlasRow::Tiles {
                    block: 1,
                    first: Some(5),
                    pieces: 3..7
                },
                AtlasRow::Tiles {
                    block: 1,
                    first: None,
                    pieces: 7..8
                },
                AtlasRow::Tiles {
                    block: 2,
                    first: Some(2),
                    pieces: 8..10
                }
            ]
        );
        let leaves = AtlasRows::of(&m, Pieces::Leaves, 4);
        assert_eq!(leaves.pieces, [0, 1, 3, 4, 5]);
        assert!(
            !leaves
                .rows
                .iter()
                .any(|r| matches!(r, AtlasRow::Tiles { block: 2, .. })),
            "a block with none is left out"
        );
        assert_eq!(AtlasRows::of(&m, Pieces::Bark, 4).pieces, [2, 6, 7, 8, 9]);
    }

    #[test]
    fn tiles_fill_the_width() {
        assert_eq!(columns(200.0, 54.0, 5.0).0, 3);
        let (n, wide) = columns(500.0, 62.0, 3.0);
        assert!((wide * n as f32 + 3.0 * (n - 1) as f32 - 500.0).abs() < 1e-3 && wide >= 62.0);
        assert_eq!(columns(10.0, 62.0, 3.0).0, 1);
    }
}
