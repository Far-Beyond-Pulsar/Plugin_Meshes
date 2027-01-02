//! Rewrites a project's `.mesh` files in the current format, which the editor
//! maps from the disk instead of holding in memory:
//! `cargo run -p meshes_component --example upgrade_meshes -- <folder>`.
//!
//! Each file keeps its content id, its settings and its virtual geometry. Close
//! the editor first.

#![expect(clippy::disallowed_methods)]

use std::path::{Path, PathBuf};

fn meshes_under(folder: &Path, found: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for entry in std::fs::read_dir(folder)? {
        let entry = entry?;
        // Not through links: they may lead out of the project.
        let kind = entry.file_type()?;
        if kind.is_dir() {
            meshes_under(&entry.path(), found)?;
        } else if kind.is_file() && entry.path().extension().is_some_and(|e| e == "mesh") {
            found.push(entry.path());
        }
    }
    Ok(())
}

fn main() -> std::process::ExitCode {
    let Some(folder) = std::env::args_os().nth(1) else {
        eprintln!("usage: upgrade_meshes <folder>");
        return std::process::ExitCode::FAILURE;
    };
    let mut meshes = Vec::new();
    if let Err(error) = meshes_under(Path::new(&folder), &mut meshes) {
        eprintln!("{}: {error}", Path::new(&folder).display());
        return std::process::ExitCode::FAILURE;
    }
    let (mut upgraded, mut current, mut failed) = (0, 0, 0);
    for path in meshes {
        match meshes_component::mesh_cache::upgrade_asset(&path) {
            Ok(true) => {
                upgraded += 1;
                println!("upgraded {}", path.display());
            }
            Ok(false) => current += 1,
            Err(error) => {
                failed += 1;
                eprintln!("{}: {error}", path.display());
            }
        }
    }
    println!("{upgraded} upgraded, {current} already current, {failed} failed");
    if failed == 0 {
        std::process::ExitCode::SUCCESS
    } else {
        std::process::ExitCode::FAILURE
    }
}
