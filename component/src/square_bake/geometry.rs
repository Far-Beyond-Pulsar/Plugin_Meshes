//! The meshes with their atlas UVs, merged in the square's space.

use std::collections::HashMap;

use glam::{DMat3, Vec3};
use helio_mesh_api::{MeshUpload, PackedVertex};

use super::BakeSettings;
use super::atlas::{Charts, sections_of};
use super::reduce;
use super::sources::Kept;

/// Meshes with no more triangles than this are not simplified by themselves.
const SMALL: usize = 64;

/// What is known of a vertex beside what is drawn of it. The simplifier only
/// chooses among the vertices, so a triangle is of what its corners are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Tag {
    /// The object it is of, by its number in the square.
    pub owner: u32,
    pub has_holes: bool,
}

/// The tag of each triangle of `mesh`, whose vertices have `tags`.
pub(super) fn of_triangles(mesh: &MeshUpload, tags: &[Tag]) -> Vec<Tag> {
    let triangles = mesh.indices.as_chunks::<3>().0.iter();
    triangles.map(|t| tags[t[0] as usize]).collect()
}

/// One look's mesh in its own axes, ready to be placed.
struct Piece {
    mesh: MeshUpload,
    /// Of each vertex, the owner counted from the first of the source.
    tags: Vec<Tag>,
    /// How far it is from the source, in the mesh's units.
    error: f32,
}

/// What the reduction of the meshes came to.
pub(super) enum Merged {
    /// Within the triangle limit, with the tag of each triangle, and how far it
    /// is off.
    Fits(MeshUpload, Vec<Tag>, f32),
    /// The limit would cost whole parts: everything that was placed, with
    /// the tag of each vertex, and how far its pieces already are off.
    Over(MeshUpload, Vec<Tag>, f32),
}

/// All of `kept` as one mesh within the settings.
///
/// Each mesh is first simplified once, however often it is placed, so that the
/// merged mesh stays small in memory. Parts that share no edge are simplified
/// alike alone or merged, so the merged mesh gets only the error left over.
pub(super) fn merge(kept: &[Kept], charts: &Charts, settings: &BakeSettings) -> Merged {
    // Metres that one unit of an atlas UV stands for.
    let uv_metres = charts.side as f32 * settings.metres_per_texel;
    let mut scales: HashMap<u128, f64> = HashMap::new();
    for it in kept {
        let scale = scales.entry(it.look).or_default();
        *scale = scale.max(it.scale());
    }
    let mut pieces: HashMap<u128, Piece> = HashMap::new();
    let mut merged = MeshUpload {
        vertices: Vec::new(),
        indices: Vec::new(),
    };
    let mut tags = Vec::new();
    let mut before = 0.0f32;
    for it in kept {
        let scale = scales[&it.look] as f32;
        let piece = pieces.entry(it.look).or_insert_with(|| {
            let (mesh, tags) = piece(it, charts);
            if mesh.indices.len() / 3 <= SMALL {
                return Piece {
                    mesh,
                    tags,
                    error: 0.0,
                };
            }
            let (mesh, error) = reduce::within(&mesh, settings.error / scale, uv_metres / scale);
            Piece { mesh, tags, error }
        });
        before = before.max(piece.error * scale);
        place(it, &piece.mesh, &mut merged);
        let first = it.owners.first();
        tags.extend(piece.tags.iter().map(|tag| Tag {
            owner: first + tag.owner,
            ..*tag
        }));
    }
    let left = (settings.error - before).max(0.0);
    let (mut mesh, mut error) = reduce::within(&merged, left, uv_metres);
    if mesh.indices.len() / 3 > settings.max_triangles as usize {
        let limit = settings.max_triangles as usize;
        match reduce::to_limit(&merged, mesh, limit, settings.error, uv_metres) {
            Some(reduced) => (mesh, error) = reduced,
            None => return Merged::Over(merged, tags, before),
        }
    }
    let tags = of_triangles(&mesh, &tags);
    Merged::Fits(reduce::compact(&mesh), tags, before + error)
}

/// The mesh with each section's UVs moved to its charts, and the tag of each of
/// its vertices.
fn piece(kept: &Kept, charts: &Charts) -> (MeshUpload, Vec<Tag>) {
    let source = &kept.mesh.geometry;
    let places = &charts.places[&kept.look];
    let mut mesh = MeshUpload {
        vertices: Vec::new(),
        indices: Vec::new(),
    };
    let mut tags = Vec::new();
    let mut known: HashMap<(u32, [u32; 2], Tag), u32> = HashMap::new();
    for (section, places) in sections_of(kept.mesh).iter().zip(places) {
        let first = section.first_index as usize;
        let indices = &source.indices[first..first + section.index_count as usize];
        let surface = kept.surfaces[section.material_slot as usize];
        let triangles = indices.as_chunks::<3>().0.iter().zip(places);
        for (number, (triangle, place)) in triangles.enumerate() {
            let tag = Tag {
                owner: kept.owners.within(first / 3 + number),
                has_holes: surface.values.alpha_cutoff.is_some(),
            };
            for &index in triangle {
                let mut vertex = source.vertices[index as usize];
                vertex.tex_coords0 = place.atlas_uv(vertex.tex_coords0);
                vertex.tex_coords1 = [0; 2];
                let key = (index, vertex.tex_coords0.map(f32::to_bits), tag);
                let new = *known.entry(key).or_insert_with(|| {
                    mesh.vertices.push(vertex);
                    tags.push(tag);
                    mesh.vertices.len() as u32 - 1
                });
                mesh.indices.push(new);
            }
        }
    }
    (mesh, tags)
}

/// Add `mesh` to `merged` where `kept` stands. A mirrored one keeps its
/// triangles facing out.
fn place(kept: &Kept, mesh: &MeshUpload, merged: &mut MeshUpload) {
    let matrix = kept.placement;
    let linear = DMat3::from_mat4(matrix);
    let normals = linear.inverse().transpose();
    let mirrored = linear.determinant() < 0.0;
    let base = merged.vertices.len() as u32;
    let direction = |m: DMat3, v: [f32; 3]| {
        let v = m * Vec3::from(v).as_dvec3();
        v.normalize_or_zero().as_vec3().to_array()
    };
    merged.vertices.extend(mesh.vertices.iter().map(|v| {
        let position = matrix.transform_point3(Vec3::from(v.position).as_dvec3());
        let sign = v.bitangent_sign() * if mirrored { -1.0 } else { 1.0 };
        PackedVertex::from_components(
            position.as_vec3().to_array(),
            direction(normals, v.unpacked_normal()),
            v.tex_coords0,
            direction(linear, v.unpacked_tangent()),
            sign,
        )
    }));
    let order = if mirrored { [0, 2, 1] } else { [0, 1, 2] };
    let triangles = mesh.indices.as_chunks::<3>().0.iter();
    merged
        .indices
        .extend(triangles.flat_map(|t| order.map(|i| base + t[i])));
}
