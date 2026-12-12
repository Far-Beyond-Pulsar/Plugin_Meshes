//! The plants of a project (the species list): every `.plantsrc` under its assets, and whether each
//! has a cooked file and a cook report beside it. Names and sizes only: no plant is read.
//!
//! Bounded: at most [`MAX_SPECIES`] plants and [`MAX_DEPTH`] folders deep, so a project with a
//! million files cannot stall the editor task that lists them.

use std::path::{Path, PathBuf};

pub const MAX_SPECIES: usize = 2_000;
pub const MAX_DEPTH: usize = 10;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Species {
    pub name: String,
    /// The `.plantsrc`.
    pub path: PathBuf,
    pub source_bytes: u64,
    pub cooked_bytes: Option<u64>,
    pub has_report: bool,
}

/// What listing found: the plants (by name), and whether a limit stopped it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Listing {
    pub species: Vec<Species>,
    pub truncated: bool,
}

/// The plants under `<root>/assets`.
pub fn scan(root: &Path) -> Listing {
    let mut out = Listing::default();
    walk(&root.join("assets"), 0, &mut out);
    out.species.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()).then_with(|| a.path.cmp(&b.path)));
    out
}

fn walk(dir: &Path, depth: usize, out: &mut Listing) {
    if depth > MAX_DEPTH {
        out.truncated = true;
        return;
    }
    let Ok(entries) = engine_fs::virtual_fs::list_dir(dir) else { return };
    for e in entries {
        if out.species.len() >= MAX_SPECIES {
            out.truncated = true;
            return;
        }
        let path = dir.join(&e.name);
        if e.is_dir {
            walk(&path, depth + 1, out);
        } else if path.extension().is_some_and(|x| x.eq_ignore_ascii_case("plantsrc")) {
            let size_of = |p: &Path| engine_fs::virtual_fs::list_dir(p.parent().unwrap_or(Path::new("."))).ok().and_then(|l| l.into_iter().find(|f| Some(f.name.as_str()) == p.file_name().and_then(|n| n.to_str())).map(|f| f.size));
            let cooked = size_of(&path.with_extension("clade"));
            out.species.push(Species {
                name: path.file_stem().map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
                source_bytes: e.size,
                cooked_bytes: cooked,
                has_report: cooked.is_some() && engine_fs::virtual_fs::exists(&path.with_extension(helio_clade_build::report::REPORT_EXTENSION)).unwrap_or(false),
                path,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_plants_with_their_cook_state_in_name_order() {
        let root = std::env::temp_dir().join(format!("clade_species_{}", std::process::id()));
        let d = root.join("assets").join("trees").join("beech");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::create_dir_all(root.join("assets").join("zed")).unwrap();
        std::fs::write(d.join("beech.plantsrc"), [0u8; 10]).unwrap();
        std::fs::write(d.join("beech.clade"), [0u8; 30]).unwrap();
        std::fs::write(d.join("beech.cladereport"), [0u8; 5]).unwrap();
        std::fs::write(root.join("assets").join("zed").join("alder.plantsrc"), [0u8; 7]).unwrap();
        std::fs::write(root.join("assets").join("zed").join("note.txt"), b"x").unwrap();
        let l = scan(&root);
        assert!(!l.truncated);
        assert_eq!(l.species.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["alder", "beech"]);
        assert_eq!((l.species[0].cooked_bytes, l.species[0].has_report), (None, false));
        assert_eq!((l.species[1].source_bytes, l.species[1].cooked_bytes, l.species[1].has_report), (10, Some(30), true));
        assert!(scan(&root.join("nowhere")).species.is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }
}
