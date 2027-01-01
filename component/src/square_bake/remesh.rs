//! A square whose separate pieces do not fit the triangle limit: one surface
//! round all of them, at the finest cell size whose surface does fit, with a
//! new atlas read from the sources.
//!
//! Chosen over two other ways. Vertex clustering loses whatever is smaller
//! than its cell. A height field fills what is under a bridge or a roof. The
//! filled cells of a sparse grid keep both, hold every source point, and need
//! no watertight input.
//!
//! Memory is at most [`MOST_CELLS`] cells and the twelve triangles each can
//! have, beside the sources themselves. At each cell size the grid makes no
//! more than [`VISITS_A_TRIANGLE`] cuts for each source triangle and
//! [`VISITS_A_CELL`] for each cell of the limit. The sizes grow by [`GROWTH`]
//! until one box holds all, so their number is logarithmic in the size of the
//! square over the allowed error.

use glam::Vec3;
use helio_mesh_api::MeshUpload;

use super::parts::{Parts, apart};
use super::unwrap::Unwrapped;
use super::voxels::{Limit, Voxels};
use super::{Atlas, BakeError, BakeSettings, reduce, shell, transfer};

pub(super) const MOST_CELLS: usize = 1 << 17;
const VISITS_A_TRIANGLE: usize = 4;
const VISITS_A_CELL: usize = 32;
const GROWTH: f32 = 1.5;
/// A surface with more than this many times the limit is too fine to reduce
/// well.
const REDUCTION: usize = 8;
/// The fewest triangles a closed piece is reduced to.
const PIECE: usize = 4;

/// A merged surface.
pub(super) struct Made {
    pub mesh: MeshUpload,
    pub atlas: Atlas,
    /// How far it is from its source.
    pub error: f32,
    /// For each of its triangles, the one of the source nearest to its middle.
    pub nearest: Vec<u32>,
}

/// The merged surface of `source`, whose UVs read `read`.
pub(super) fn merged(
    source: &MeshUpload,
    read: &Atlas,
    settings: &BakeSettings,
) -> Result<Made, BakeError> {
    profiling::profile_scope!("Meshes::SquareBake::Remesh");
    let unwrapped = fitting(source, settings);
    let error = apart(source, &unwrapped.mesh);
    let (mesh, atlas, nearest) = transfer::bake(unwrapped, source, read, settings)?;
    Ok(Made {
        mesh,
        atlas,
        error,
        nearest,
    })
}

/// The surface at the finest cell size that fits the limits, unwrapped.
fn fitting(source: &MeshUpload, settings: &BakeSettings) -> Unwrapped {
    let positions = || source.vertices.iter().map(|v| Vec3::from(v.position));
    let low = positions().fold(Vec3::INFINITY, Vec3::min);
    let high = positions().fold(Vec3::NEG_INFINITY, Vec3::max);
    let extent = (high - low).max_element().max(1e-3);
    let limit = settings.max_triangles as usize;
    let cells = limit.clamp(1, MOST_CELLS);
    let visits = source.indices.len() / 3 * VISITS_A_TRIANGLE + cells * VISITS_A_CELL;
    // Charts of one texel with their gutters have to fit the atlas.
    let charts = (settings.max_atlas as usize).pow(2) / 50;
    let mut cell = settings.error.max(extent / 4096.0);
    loop {
        // One cell holds everything: nothing coarser is left.
        let last = cell >= extent;
        let limits = Limit {
            cells: if last { usize::MAX } else { cells },
            visits: if last { usize::MAX } else { visits },
        };
        if let Some(grid) = Voxels::of(source, low, cell, limits)
            && let Some(mesh) = reduced(shell::surface(&grid), cell, limit, last)
        {
            let unwrapped = Unwrapped::of(&mesh);
            if last || unwrapped.charts.len() <= charts {
                return unwrapped;
            }
        }
        cell = (cell * GROWTH).min(extent);
    }
}

/// `mesh` down to `limit` without losing a piece of it, or `None`. The `last`
/// one is brought there whatever that costs.
fn reduced(mesh: MeshUpload, cell: f32, limit: usize, last: bool) -> Option<MeshUpload> {
    let parts = Parts::of(&mesh);
    let count = mesh.indices.len() / 3;
    if !last && (count > limit.saturating_mul(REDUCTION) || parts.pieces(&mesh) * PIECE > limit) {
        return None;
    }
    // In a surface without UVs, a cell stands for the unit of UV.
    let (mesh, _) = reduce::to_limit(&mesh, mesh.clone(), limit, cell * 0.25, cell)?;
    Some(reduce::compact(&mesh))
}
