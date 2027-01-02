//! What the simple copies of meshes cost and how far they are off the mesh, cut by a share of the
//! radius alone and with length limits too (`meshes_component::copy_budget`).
//!
//! `cargo run --release -p meshes_component --example copy_costs -- <file.mesh>...`. The cluster data
//! is the file's, or built here from the positions where it stores none (nothing is written).

#![expect(clippy::disallowed_methods)]

use std::path::Path;
use std::time::Instant;

use helio_vg_build::{BuildOptions, MeshInput, build_vgeo};
use helio_vg_stream::{ProxyOptions, VgeoBytes, build_proxy};
use meshes_component::mesh_cache::{EmbeddedVgeoReader, decode};

/// A vertex and an index as the mesh pools hold them.
const VERTEX_BYTES: usize = 32;
const INDEX_BYTES: usize = 4;

/// Length limits in metres, besides none.
const LIMITS: [f32; 3] = [0.10, 0.05, ProxyOptions::DEFAULT_LARGEST_ERROR];

/// The cluster data of the mesh at `path`.
fn clusters(path: &Path) -> Result<VgeoBytes, String> {
    if let Some(stored) = EmbeddedVgeoReader::open(path) {
        return VgeoBytes::open_reader(stored);
    }
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let (mesh, _) = decode(&bytes).ok_or("not a mesh file")?;
    let positions: Vec<[f32; 3]> = mesh.vertices.iter().map(|v| v.position).collect();
    let input = MeshInput {
        positions: &positions,
        attributes: &[],
        attribute_stride: 0,
        indices: &mesh.indices,
        tri_material: &[],
    };
    let started = Instant::now();
    let built = build_vgeo(&input, &BuildOptions::default()).map_err(|e| e.to_string())?;
    println!(
        "  (cluster data built in {:.1} s)",
        started.elapsed().as_secs_f64()
    );
    VgeoBytes::new(built)
}

/// One line per bound for the mesh at `path`.
fn report(path: &Path) -> Result<(), String> {
    let name = path.file_stem().unwrap_or_default().to_string_lossy();
    let source = clusters(path)?;
    let share = ProxyOptions::fallback(ProxyOptions::DEFAULT_RELATIVE_ERROR);
    for limit in std::iter::once(f32::INFINITY).chain(LIMITS) {
        let started = Instant::now();
        let build = build_proxy(&source, &share.at_most(limit), None)?;
        let ms = started.elapsed().as_secs_f64() * 1e3;
        let copy = &build;
        let bytes = copy.positions.len() * VERTEX_BYTES + copy.indices.len() * INDEX_BYTES;
        println!(
            "{name} | {:.2} | {} | {limit} | {} | {} | {:.4} | {ms:.1}",
            build.radius,
            build.source_triangles,
            copy.triangle_count(),
            bytes >> 10,
            copy.surface_error,
        );
    }
    Ok(())
}

fn main() {
    println!("mesh | radius m | triangles | limit m | copy triangles | KiB | off by m | cut ms");
    for file in std::env::args().skip(1) {
        if let Err(error) = report(Path::new(&file)) {
            println!("{file}: {error}");
        }
    }
}
