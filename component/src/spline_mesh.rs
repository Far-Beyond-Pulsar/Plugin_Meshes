//! A mesh bent along a path: the source repeated end to end, each vertex carried into the
//! path's frame. The result is an ordinary mesh asset, so drawing, virtual geometry, shadows,
//! ray tracing and collision need nothing new (`SplineMeshComponent`, baked in the editor).
//!
//! The frame at a point of the path looks along it with its right level to the object's ground;
//! a roll turns it about the path. A source with few vertices along its forward axis bends in as
//! few places: it is not subdivided.

use glam::Vec3;
use helio_mesh_api::{MeshUpload, PackedVertex};

use crate::SplineMeshAxis;
use crate::mesh_cache::{MeshAssetUpload, MeshLocalBounds, MeshSection};

/// Most vertices a baked mesh holds: bounds the file of a long path under a small source.
pub const MAX_BAKED_VERTICES: usize = 2_000_000;

/// How the source lies on the path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BendSettings {
    /// The source's axis that runs along the path.
    pub forward: SplineMeshAxis,
    /// Uniform scale of the source before it is bent.
    pub scale: f32,
    /// Degrees of roll about the path at its start and at its end.
    pub roll_start: f32,
    pub roll_end: f32,
}

/// `source` repeated along a path `length` long, whose point and direction at a distance `at`
/// gives. A whole number of copies is used, each stretched alike so they fill the path.
pub fn bend(
    source: &MeshAssetUpload,
    length: f32,
    settings: BendSettings,
    at: impl Fn(f32) -> Option<(Vec3, Vec3)>,
) -> Result<MeshAssetUpload, String> {
    let vertices = &source.geometry.vertices;
    if vertices.is_empty() {
        return Err("the source mesh has no geometry".into());
    }
    if !(length > 0.0 && length.is_finite()) {
        return Err("the spline has no length".into());
    }
    let forward = settings.forward.vector();
    let right = forward.cross(Vec3::Y);
    let along = |v: &PackedVertex| Vec3::from_array(v.position).dot(forward);
    let (low, high) = vertices
        .iter()
        .map(along)
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), s| {
            (low.min(s), high.max(s))
        });
    let scale = settings.scale;
    let piece = (high - low) * scale;
    if !(piece > 1e-4) {
        return Err("the source mesh has no length along its forward axis".into());
    }
    let copies = (length / piece).round().max(1.0);
    if copies * vertices.len() as f32 > MAX_BAKED_VERTICES as f32 {
        return Err(format!(
            "the baked mesh would pass {MAX_BAKED_VERTICES} vertices: use a longer or simpler \
             source"
        ));
    }
    let copies = copies as usize;
    let span = length / copies as f32;
    let stretch = span / piece;
    // Each copy gets its own cell of the second uv set, so none shares lightmap space.
    let cells = (copies as f32).sqrt().ceil() as usize;

    let mut out = Vec::with_capacity(copies * vertices.len());
    let mut side = Vec3::X;
    for copy in 0..copies {
        for vertex in vertices {
            let p = Vec3::from_array(vertex.position);
            let distance = copy as f32 * span + (p.dot(forward) - low) * scale * stretch;
            let (centre, tangent) = at(distance).ok_or("the spline has no points")?;
            let tangent = tangent.try_normalize().unwrap_or(Vec3::NEG_Z);
            // Where the path goes straight up or down, the side last known is kept.
            side = tangent.cross(Vec3::Y).try_normalize().unwrap_or(side);
            let up = side.cross(tangent).normalize_or(Vec3::Y);
            let roll = (settings.roll_start
                + (settings.roll_end - settings.roll_start) * (distance / length))
                .to_radians();
            let (sin, cos) = roll.sin_cos();
            let (r, u) = (side * cos + up * sin, up * cos - side * sin);
            let carry = |v: Vec3, forward_factor: f32| {
                (r * v.dot(right) + u * v.y + tangent * (v.dot(forward) * forward_factor))
                    .normalize_or_zero()
                    .to_array()
            };
            let position = centre + r * (p.dot(right) * scale) + u * (p.y * scale);
            let mut bent = PackedVertex::from_components(
                position.to_array(),
                carry(Vec3::from_array(vertex.unpacked_normal()), stretch.recip()),
                vertex.tex_coords0,
                carry(Vec3::from_array(vertex.unpacked_tangent()), stretch),
                vertex.bitangent_sign(),
            );
            bent.color = vertex.color;
            let uv = vertex.lightmap_uv();
            bent.set_lightmap_uv([
                (uv[0] + (copy % cells) as f32) / cells as f32,
                (uv[1] + (copy / cells) as f32) / cells as f32,
            ]);
            out.push(bent);
        }
    }

    let count = vertices.len() as u32;
    let mut indices = Vec::with_capacity(copies * source.geometry.indices.len());
    let mut sections = Vec::with_capacity(source.sections.len());
    for section in &source.sections {
        let first = indices.len() as u32;
        let from = section.first_index as usize;
        let own = source
            .geometry
            .indices
            .get(from..from + section.index_count as usize)
            .ok_or("the source mesh is damaged")?;
        for copy in 0..copies as u32 {
            indices.extend(own.iter().map(|index| index + copy * count));
        }
        sections.push(MeshSection {
            first_index: first,
            index_count: indices.len() as u32 - first,
            material_slot: section.material_slot,
        });
    }

    let mut geometry = MeshUpload {
        vertices: out,
        indices,
    };
    helio_mesh_api::mark_facets(&mut geometry);
    Ok(MeshAssetUpload {
        bounds: MeshLocalBounds::from_vertices(&geometry.vertices)
            .unwrap_or(MeshLocalBounds::EMPTY),
        geometry,
        sections,
        material_slots: source.material_slots.clone(),
        settings: source.settings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A strip one unit long along -Z, one wide.
    fn strip() -> MeshAssetUpload {
        let vertex = |x: f32, z: f32| {
            PackedVertex::from_components(
                [x, 0.0, z],
                [0.0, 1.0, 0.0],
                [0.0; 2],
                [1.0, 0.0, 0.0],
                1.0,
            )
        };
        let vertices = vec![
            vertex(-0.5, 0.0),
            vertex(0.5, 0.0),
            vertex(0.5, -1.0),
            vertex(-0.5, -1.0),
        ];
        MeshAssetUpload {
            bounds: MeshLocalBounds::from_vertices(&vertices).unwrap(),
            geometry: MeshUpload {
                vertices,
                indices: vec![0, 1, 2, 0, 2, 3],
            },
            sections: vec![MeshSection {
                first_index: 0,
                index_count: 6,
                material_slot: 0,
            }],
            material_slots: Vec::new(),
            settings: Default::default(),
        }
    }

    const SETTINGS: BendSettings = BendSettings {
        forward: SplineMeshAxis::NegZ,
        scale: 1.0,
        roll_start: 0.0,
        roll_end: 0.0,
    };

    #[test]
    fn copies_fill_a_straight_path_whatever_way_it_goes() {
        // Four metres along +X: right of travel is +Z.
        let baked = bend(&strip(), 4.0, SETTINGS, |d| Some((Vec3::X * d, Vec3::X))).unwrap();
        assert_eq!(baked.geometry.vertices.len(), 16);
        assert_eq!(baked.sections[0].index_count, 24);
        assert_eq!(baked.geometry.indices[6], 4);
        let first = Vec3::from_array(baked.geometry.vertices[0].position);
        assert!(
            first.abs_diff_eq(Vec3::new(0.0, 0.0, -0.5), 1e-5),
            "{first}"
        );
        let last = Vec3::from_array(baked.geometry.vertices[14].position);
        assert!(last.abs_diff_eq(Vec3::new(4.0, 0.0, 0.5), 1e-5), "{last}");
    }

    #[test]
    fn a_path_that_is_no_whole_number_of_pieces_stretches_them() {
        let baked = bend(&strip(), 2.4, SETTINGS, |d| {
            Some((Vec3::NEG_Z * d, Vec3::NEG_Z))
        })
        .unwrap();
        assert_eq!(baked.geometry.vertices.len(), 8);
        assert!((baked.bounds.min[2] + 2.4).abs() < 1e-5);
    }

    #[test]
    fn a_roll_turns_the_cross_section() {
        let settings = BendSettings {
            roll_start: 90.0,
            roll_end: 90.0,
            ..SETTINGS
        };
        let baked = bend(&strip(), 1.0, settings, |d| {
            Some((Vec3::NEG_Z * d, Vec3::NEG_Z))
        })
        .unwrap();
        // The strip's right edge now points up.
        let edge = Vec3::from_array(baked.geometry.vertices[1].position);
        assert!(edge.abs_diff_eq(Vec3::new(0.0, 0.5, 0.0), 1e-5), "{edge}");
    }

    #[test]
    fn a_path_of_no_length_and_a_bake_too_large_are_refused() {
        let at = |d: f32| Some((Vec3::X * d, Vec3::X));
        assert!(bend(&strip(), 0.0, SETTINGS, at).is_err());
        assert!(bend(&strip(), 1.0e7, SETTINGS, at).is_err());
    }
}
