//! Tangents for source meshes that carry none.
//!
//! A normal map is authored against a tangent frame that follows the mesh's
//! UVs, so a tangent cannot be made from the normal alone. These come from
//! MikkTSpace, the frame the common baking tools use.
//!
//! The engine's convention (`material_surface.wgsl`) is
//! `bitangent = cross(normal, tangent) * sign`, pointing up the image (the
//! green axis of an OpenGL normal map), which is toward decreasing V: the
//! engine's V runs down the image.

use bevy_mikktspace::{generate_tangents, Geometry, TangentSpace};
use helio_mesh_api::PackedVertex;
use std::collections::HashMap;

/// A corner's attributes as MikkTSpace reads them.
pub(crate) struct Corner {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// Engine UVs (V down the image).
    pub uv: [f32; 2],
}

struct Triangles<'a, F: Fn(usize) -> Corner> {
    indices: &'a [u32],
    corner: F,
    /// One per index; `None` where MikkTSpace has no answer (a degenerate
    /// triangle with no neighbour to take one from).
    out: Vec<Option<[f32; 4]>>,
}

impl<F: Fn(usize) -> Corner> Triangles<'_, F> {
    fn at(&self, face: usize, vert: usize) -> Corner {
        (self.corner)(self.indices[face * 3 + vert] as usize)
    }
}

impl<F: Fn(usize) -> Corner> Geometry for Triangles<'_, F> {
    fn num_faces(&self) -> usize {
        self.indices.len() / 3
    }

    fn num_vertices_of_face(&self, _face: usize) -> usize {
        3
    }

    fn position(&self, face: usize, vert: usize) -> [f32; 3] {
        self.at(face, vert).position
    }

    fn normal(&self, face: usize, vert: usize) -> [f32; 3] {
        self.at(face, vert).normal
    }

    fn tex_coord(&self, face: usize, vert: usize) -> [f32; 2] {
        // V up the image, so MikkTSpace's bitangent (toward increasing V) is
        // the engine's, and its sign is used as it is.
        let [u, v] = self.at(face, vert).uv;
        [u, 1.0 - v]
    }

    fn set_tangent(&mut self, space: Option<TangentSpace>, face: usize, vert: usize) {
        self.out[face * 3 + vert] = space.map(|space| space.tangent_encoded());
    }
}

/// Write generated tangents into `vertices` for the triangle list `indices`.
///
/// `corner` gives vertex `i`'s attributes and `pack` gives vertex `i` packed
/// with a tangent and bitangent sign. A vertex whose triangles need different
/// tangents (a mirrored UV seam, say) is split: the copy is appended and the
/// indices that need it are pointed at it. A corner MikkTSpace has no answer
/// for keeps the vertex as it is.
pub(crate) fn generate(
    vertices: &mut Vec<PackedVertex>,
    indices: &mut [u32],
    corner: impl Fn(usize) -> Corner,
    pack: impl Fn(usize, [f32; 3], f32) -> PackedVertex,
) {
    let count = vertices.len();
    if indices.len() % 3 != 0 || indices.iter().any(|&index| index as usize >= count) {
        log::warn!("Tangents not generated: the primitive is not a valid triangle list");
        return;
    }
    let mut triangles = Triangles {
        indices,
        corner,
        out: vec![None; indices.len()],
    };
    if let Err(error) = generate_tangents(&mut triangles) {
        log::warn!("Tangents not generated: {error}");
        return;
    }
    let tangents = std::mem::take(&mut triangles.out);
    drop(triangles);

    // The packed tangent each source vertex has been given so far, and the
    // copy made for each further one.
    let mut assigned: Vec<Option<(u32, u32)>> = vec![None; count];
    let mut copies: HashMap<(u32, u32, u32), u32> = HashMap::new();
    let key = |vertex: &PackedVertex| (vertex.tangent, vertex.bitangent_sign().to_bits());
    for (index, tangent) in indices.iter_mut().zip(tangents) {
        let Some([x, y, z, sign]) = tangent else {
            continue;
        };
        let source = *index as usize;
        let packed = pack(source, [x, y, z], sign);
        let wanted = key(&packed);
        match assigned[source] {
            None => {
                assigned[source] = Some(wanted);
                vertices[source] = packed;
            }
            Some(first) if first == wanted => {}
            Some(_) => {
                *index = *copies
                    .entry((source as u32, wanted.0, wanted.1))
                    .or_insert_with(|| {
                        vertices.push(packed);
                        (vertices.len() - 1) as u32
                    });
            }
        }
    }
}
