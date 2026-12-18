//! The plant's edit layer (`.agents/CLADE_EDITOR_PLAN.md`, section 5, D16 and D17): placement edits
//! over an untouched source and the per-plant overrides, with no UI.
//!
//! An edit names a placement by its **key** (the prototype's content hash and the transform on a
//! 0.1 mm / 1e-4 grid, hashed), not by its index, so a re-ordered source keeps its edits and an
//! edit never renumbers the rest. [`apply`] is a pure function of the source and the edits: the same
//! inputs give the same placements, in a fixed order (the source's, with its moves in place, its
//! deletes removed, then the added ones in the order they were made). A [`History`] holds the edits
//! and an undo cursor: undo and redo move the cursor, and the plant the cursor leaves is the one
//! [`apply`] gives for the edits before it, so undoing every edit restores the source.
//!
//! The layer is JSON beside the source, `<name>.plantedit` (plan 5.3), at most [`MAX_EDIT_BYTES`]
//! (16 MiB, refused on read and write), rewritten in place through a temporary file, never
//! accumulating. One deviation from the plan's sketch, to be confirmed: the placement edits are an
//! ordered list (`edits`) rather than three sets (`moved`, `deleted`, `added`), so the order the
//! user made them in, and an edit whose placement is gone (an orphan), survive a save and a reload.

//! The layer, its file format, [`apply`], the keys and the overrides live in `helio_clade_build::layer` (the cook reads
//! the same file, so the editor and the cook share one implementation); this module re-exports them and keeps
//! the undo history, which is the editor's alone.

pub use helio_clade_build::layer::{apply, decode, encode, prototype_hashes, Edit, Key, Layer, EXTENSION, MAX_EDIT_BYTES};
#[allow(unused_imports)]
pub use helio_clade_build::layer::{MaterialOverride, Overrides};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct History {
    edits: Vec<Edit>,
    /// The edits before this index are in force; the rest can be redone.
    cursor: usize,
    /// Undo stops here: what is below came from others in the session.
    floor: usize,
}

impl History {
    pub fn new(edits: Vec<Edit>) -> Self {
        let cursor = edits.len();
        Self { edits, cursor, floor: 0 }
    }

    /// Makes an edit: anything that could be redone is dropped.
    pub fn push(&mut self, edit: Edit) {
        self.edits.truncate(self.cursor);
        self.edits.push(edit);
        self.cursor = self.edits.len();
    }

    /// Takes the edits of a session: nothing can be redone, and others' edits are not undone here.
    pub fn adopt(&mut self, edits: Vec<Edit>) {
        let theirs = edits.iter().rposition(|e| !self.active().contains(e));
        self.floor = theirs.map_or(self.floor.min(edits.len()), |i| i + 1);
        self.cursor = edits.len();
        self.edits = edits;
    }

    pub fn undo(&mut self) -> bool {
        let can = self.cursor > self.floor;
        if can {
            self.cursor -= 1;
        }
        can
    }

    pub fn redo(&mut self) -> bool {
        let can = self.cursor < self.edits.len();
        self.cursor = (self.cursor + 1).min(self.edits.len());
        can
    }

    pub fn can_undo(&self) -> bool {
        self.cursor > self.floor
    }

    pub fn can_redo(&self) -> bool {
        self.cursor < self.edits.len()
    }

    /// The edits in force.
    pub fn active(&self) -> &[Edit] {
        &self.edits[..self.cursor]
    }

    /// Every edit, in force or not yet undone.
    pub fn all(&self) -> &[Edit] {
        &self.edits
    }

    pub fn len(&self) -> usize {
        self.cursor
    }

    pub fn is_empty(&self) -> bool {
        self.cursor == 0
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_clade_format::source::{Affine, Placement, PlantSource};

    fn at(x: f32, y: f32) -> Affine {
        [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, y], [0.0, 0.0, 1.0, 0.0]]
    }

    fn plant() -> PlantSource {
        use helio_clade_format::source::{Piece, Prototype};
        let proto = |m: u32| Prototype { pieces: vec![Piece { mesh: m, transform: at(0.0, 0.0) }] };
        PlantSource { prototypes: vec![proto(0), proto(1)], placements: (0..6).map(|i| Placement { prototype: i % 2, transform: at(i as f32, 0.0) }).collect(), ..PlantSource::default() }
    }

    fn key(p: &PlantSource, i: usize) -> Key {
        Key::of(prototype_hashes(p)[p.placements[i].prototype as usize], &p.placements[i].transform)
    }

    #[test]
    fn undoing_every_edit_restores_the_source_and_redo_returns() {
        let p = plant();
        let mut h = History::default();
        assert!(!h.can_undo());
        h.push(Edit::Move { key: key(&p, 0), to: at(0.0, 2.0) });
        h.push(Edit::Delete { key: key(&p, 4) });
        h.push(Edit::Add { prototype: 0, transform: at(7.0, 7.0) });
        let full = apply(&p, h.active()).0;
        assert_ne!(full, p);
        while h.undo() {}
        assert_eq!(apply(&p, h.active()).0, p, "undo restores the source");
        while h.redo() {}
        assert_eq!(apply(&p, h.active()).0, full);
        // A new edit after an undo drops what could have been redone.
        h.undo();
        h.push(Edit::Delete { key: key(&p, 5) });
        assert!(!h.can_redo());
        assert_eq!(h.len(), 3);
    }
}
