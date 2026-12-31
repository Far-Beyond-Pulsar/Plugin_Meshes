//! Fewer triangles: within an error, or down to a limit.
//!
//! The simplifier's own error steers its collapses; what is reported and held
//! is measured between the result and the input.

use super::parts::Parts;
use helio_mesh_api::{MeshUpload, PackedVertex};
use meshopt::{SimplifyOptions, VertexDataAdapter};

/// Attempts at a simplification whose measured error is the one allowed.
const TRIES: usize = 4;

/// `mesh` with its surface moved by no more than `error`, and how far it was.
/// `uv_metres` is what one unit of UV stands for.
pub(super) fn within(mesh: &MeshUpload, error: f32, uv_metres: f32) -> (MeshUpload, f32) {
    if error > 0.0 && !mesh.indices.is_empty() {
        let parts = Parts::of(mesh);
        // The simplifier estimates a mean distance, and the farthest point is
        // further: ask for less by as much as it was over, a few times.
        let mut asked = error;
        for _ in 0..TRIES {
            let options = SimplifyOptions::ErrorAbsolute | SimplifyOptions::Prune;
            let indices = simplify(mesh, &mesh.indices, 0, asked, uv_metres, options);
            let reached = parts.distance(mesh, &indices);
            if reached <= error {
                let vertices = mesh.vertices.clone();
                return (MeshUpload { vertices, indices }, reached);
            }
            asked *= 0.9 * error / reached;
        }
    }
    (mesh.clone(), 0.0)
}

/// `current`, made from `original`, down to `limit` triangles, and how far it
/// then is from `original`. `None` when that would lose one of its parts.
pub(super) fn to_limit(
    original: &MeshUpload,
    current: MeshUpload,
    limit: usize,
    error: f32,
    uv_metres: f32,
) -> Option<(MeshUpload, f32)> {
    let parts = Parts::of(original);
    let vertices = current.vertices.clone();
    let mut mesh = MeshUpload {
        vertices,
        indices: current.indices,
    };
    mesh.indices = coarser(&mesh, &mesh.indices, limit, error, &parts, uv_metres);
    if mesh.indices.len() / 3 > limit {
        let smooth = parts.smooth(&mesh, &mesh.indices);
        mesh.indices = coarser(&mesh, &smooth, limit, error, &parts, uv_metres);
    }
    if mesh.indices.len() / 3 > limit {
        if parts.pieces(&mesh) > 1 {
            return None;
        }
        mesh.indices = parts.clustered(&mesh, &mesh.indices, limit);
    }
    let reached = parts.distance(original, &mesh.indices);
    Some((mesh, reached))
}

/// Ever larger errors, until `limit` is met or nothing more can go. No part
/// goes altogether here: equal ones would all go at once.
fn coarser(
    mesh: &MeshUpload,
    indices: &[u32],
    limit: usize,
    error: f32,
    parts: &Parts,
    uv_metres: f32,
) -> Vec<u32> {
    let mut indices = indices.to_vec();
    let mut asked = error.max(parts.extent * 1e-4).max(f32::MIN_POSITIVE);
    while indices.len() / 3 > limit && asked < parts.extent * 2.0 {
        asked *= 2.0;
        // Sparse: a vertex no triangle uses any more must not make its
        // place a seam, which smoothed ones would.
        let options = SimplifyOptions::ErrorAbsolute | SimplifyOptions::Sparse;
        let mut next = simplify(mesh, &indices, limit * 3, asked, uv_metres, options);
        parts.restore(&indices, &mut next);
        indices = next;
    }
    indices
}

fn simplify(
    mesh: &MeshUpload,
    indices: &[u32],
    target: usize,
    error: f32,
    uv_metres: f32,
    options: SimplifyOptions,
) -> Vec<u32> {
    let bytes: &[u8] = bytemuck::cast_slice(&mesh.vertices);
    let stride = std::mem::size_of::<PackedVertex>();
    let Ok(vertices) = VertexDataAdapter::new(bytes, stride, 0) else {
        return indices.to_vec();
    };
    let attributes: Vec<[f32; 5]> = mesh
        .vertices
        .iter()
        .map(|v| {
            let [a, b, c] = v.unpacked_normal();
            let [u, w] = v.tex_coords0;
            [a, b, c, u, w]
        })
        .collect();
    // The simplifier weighs attributes against positions scaled to a unit box.
    let scale = meshopt::simplify_scale(&vertices).max(f32::MIN_POSITIVE);
    // A normal turned by a radian counts as much as the whole error.
    let normal = error / scale;
    let uv = uv_metres / scale;
    meshopt::simplify_with_attributes_and_locks(
        indices,
        &vertices,
        attributes.as_flattened(),
        &[normal, normal, normal, uv, uv],
        std::mem::size_of::<[f32; 5]>(),
        &vec![false; mesh.vertices.len()],
        target.min(indices.len()),
        error,
        options,
        None,
    )
}

/// `mesh` without the vertices no triangle uses, in the order they are used.
pub(super) fn compact(mesh: &MeshUpload) -> MeshUpload {
    let mut new = vec![u32::MAX; mesh.vertices.len()];
    let mut out = MeshUpload {
        vertices: Vec::new(),
        indices: Vec::with_capacity(mesh.indices.len()),
    };
    for &index in &mesh.indices {
        let new = &mut new[index as usize];
        if *new == u32::MAX {
            *new = out.vertices.len() as u32;
            out.vertices.push(mesh.vertices[index as usize]);
        }
        out.indices.push(*new);
    }
    out
}
