//! What the editor remembers between openings: the splitters, the last tab, the compare mode, the sort and the
//! atlas's tile size. One small file for every Clade tab in the user's app data, rewritten in place.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::look::{Compare, Look, Sort, TILE, TILE_DEFAULT, Tab};

/// Widths of the left and right columns, pixels: what they open at and may be dragged to.
pub const LEFT: (f32, std::ops::Range<f32>) = (316.0, 220.0..520.0);
pub const RIGHT: (f32, std::ops::Range<f32>) = (332.0, 240.0..560.0);
/// A larger file is not one of ours (it is under 200 bytes).
const MAX_BYTES: usize = 4096;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Saved {
    pub left: f32,
    pub right: f32,
    pub tab: Tab,
    pub compare: Compare,
    pub sort: Sort,
    pub tile: f32,
}

impl Default for Saved {
    fn default() -> Self {
        Self {
            left: LEFT.0,
            right: RIGHT.0,
            tab: Tab::default(),
            compare: Compare::default(),
            sort: Sort::default(),
            tile: TILE_DEFAULT,
        }
    }
}

impl Saved {
    /// What to save of `look` and the columns' widths.
    pub fn of(look: &Look, left: f32, right: f32) -> Self {
        Self {
            left,
            right,
            tab: look.tab,
            compare: look.compare,
            sort: look.sort,
            tile: look.tile,
        }
        .held()
    }

    /// Every value in its range.
    fn held(mut self) -> Self {
        let hold = |v: f32, range: &std::ops::Range<f32>, default: f32| {
            if v.is_finite() {
                v.clamp(range.start, range.end)
            } else {
                default
            }
        };
        self.left = hold(self.left, &LEFT.1, LEFT.0);
        self.right = hold(self.right, &RIGHT.1, RIGHT.0);
        self.tile = hold(self.tile, &TILE, TILE_DEFAULT);
        self
    }

    pub fn apply(&self, look: &mut Look) {
        (look.tab, look.compare, look.sort, look.tile) =
            (self.tab, self.compare, self.sort, self.tile);
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        (bytes.len() <= MAX_BYTES)
            .then(|| serde_json::from_slice::<Self>(bytes).ok())
            .flatten()
            .map(Self::held)
    }

    /// The file's, or the defaults. Disk: in an editor task.
    pub fn read(file: &Path) -> Self {
        engine_fs::virtual_fs::read_file(file)
            .ok()
            .and_then(|bytes| Self::decode(&bytes))
            .unwrap_or_default()
    }

    /// Disk: in an editor task.
    pub fn write(&self, file: &Path) -> Result<(), String> {
        let bytes = serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?;
        if let Some(folder) = file.parent() {
            engine_fs::virtual_fs::create_dir_all(folder).map_err(|e| e.to_string())?;
        }
        engine_fs::virtual_fs::write_file_atomically(file, &bytes)
            .map_err(|e| format!("{}: {e}", file.display()))
    }
}

/// Where it is kept. Under test it is in the test's own project: never the user's.
pub fn file(project: Option<&Path>) -> PathBuf {
    let folder = match project {
        Some(project) if cfg!(test) => project.to_path_buf(),
        _ => pulsar_install_layout::appdata_dir(),
    };
    folder.join("configs").join("clade_editor_view.json")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_was_left_comes_back_and_nonsense_does_not() {
        let look = Look {
            tab: Tab::Atlas,
            compare: Compare::Wipe,
            sort: Sort::Name,
            tile: 90.0,
            ..Look::default()
        };
        let saved = Saved::of(&look, 280.0, 9000.0);
        assert_eq!((saved.left, saved.right), (280.0, RIGHT.1.end));
        let bytes = serde_json::to_vec_pretty(&saved).unwrap();
        assert!(bytes.len() < 200);
        assert_eq!(Saved::decode(&bytes), Some(saved.clone()));
        let mut back = Look::default();
        saved.apply(&mut back);
        assert_eq!(back, look);
        // An older or partial file keeps what it has.
        assert_eq!(
            Saved::decode(br#"{"tab":"Atlas"}"#),
            Some(Saved {
                tab: Tab::Atlas,
                ..Saved::default()
            })
        );
        assert_eq!(Saved::decode(b"not json"), None);
        assert_eq!(Saved::decode(&vec![b' '; MAX_BYTES + 1]), None);
    }
}
