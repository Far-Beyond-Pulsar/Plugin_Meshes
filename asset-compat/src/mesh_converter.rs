//! Vertex format conversion from SolidRS to Helio
//!
//! Converts SolidRS's rich vertex format (up to 8 UVs, 4 colors, optional tangents)
//! to Helio's compact PackedVertex format (36 bytes).

use crate::Result;
use helio_mesh_api::PackedVertex;
use solid_rs::geometry::{Topology, Vertex};
use solid_rs::scene::Mesh;
use std::borrow::Cow;
use std::sync::Once;

static WARNED_MISSING_NORMAL: Once = Once::new();
static WARNED_EXTRA_UVS: Once = Once::new();
static WARNED_EXTRA_COLORS: Once = Once::new();

/// Convert a SolidRS vertex to Helio's PackedVertex format
pub fn convert_vertex(v: &Vertex, flip_uv_y: bool) -> PackedVertex {
    // Extract position (mandatory)
    let position = [v.position.x, v.position.y, v.position.z];

    // Extract normal (auto-generate if missing)
    let normal = if let Some(n) = v.normal {
        [n.x, n.y, n.z]
    } else {
        WARNED_MISSING_NORMAL.call_once(|| log::warn!("Vertex missing normal, using +Y"));
        [0.0, 1.0, 0.0]
    };

    // Extract primary UV channel (default to 0,0 if missing)
    let tex_coords = if let Some(uv) = v.uvs[0] {
        if flip_uv_y {
            [uv.x, 1.0 - uv.y] // Flip for DirectX → OpenGL
        } else {
            [uv.x, uv.y] // Use as-is
        }
    } else {
        [0.0, 0.0]
    };

    // The source's tangent, with w the bitangent sign (MikkTSpace, FBX and
    // glTF). A source's sign points its bitangent up the image under the UVs
    // the loader hands over, the engine's convention (see `crate::tangents`);
    // flipping V again here turns it over. A vertex without a tangent gets a
    // placeholder, which [`convert_primitive`] replaces from the UVs.
    let (tangent, bitangent_sign) = if let Some(t) = v.tangent {
        let sign = if flip_uv_y { -t.w } else { t.w };
        ([t.x, t.y, t.z], sign)
    } else {
        (normal_to_tangent(normal), 1.0)
    };

    // Warn if we're dropping data
    let tex_coords1 = if let Some(uv) = v.uvs[1] {
        if flip_uv_y {
            [uv.x, 1.0 - uv.y]
        } else {
            [uv.x, uv.y]
        }
    } else {
        [0.0, 0.0]
    };
    if v.uvs.iter().skip(2).any(|uv| uv.is_some()) {
        WARNED_EXTRA_UVS.call_once(|| log::warn!("Vertex has more than two UV channels - only UV0/UV1 are supported, higher channels will be discarded"));
    }
    if v.colors.iter().skip(1).any(|c| c.is_some()) {
        WARNED_EXTRA_COLORS.call_once(|| {
            log::warn!("Mesh has more than one set of vertex colors: only the first is kept")
        });
    }

    let mut packed =
        PackedVertex::from_components(position, normal, tex_coords, tangent, bitangent_sign);
    packed.set_lightmap_uv(tex_coords1);
    if let Some(color) = v.colors[0] {
        packed.set_linear_color(color.to_array());
    }
    packed
}

/// Convert a single SolidRS primitive (submesh) to Helio vertex/index buffers
///
/// This is the correct approach: each primitive has its own material and should be
/// rendered as a separate draw call.
pub fn convert_primitive(
    mesh: &Mesh,
    primitive: &solid_rs::geometry::Primitive,
    config: &crate::LoadConfig,
) -> Result<(Vec<PackedVertex>, Vec<u32>)> {
    use solid_rs::geometry::Topology;

    // Only support triangle lists for now
    if primitive.topology != Topology::TriangleList {
        return Err(crate::AssetError::UnsupportedFormat(format!(
            "Primitive topology {:?} not supported, only TriangleList",
            primitive.topology
        )));
    }

    // Check UV coverage for debugging
    let has_uvs = mesh.vertices.iter().any(|v| v.uvs[0].is_some());
    if !has_uvs {
        log::warn!(
            "Mesh '{}' has NO UV coordinates - textures will not display correctly",
            mesh.name
        );
    } else {
        // Calculate UV bounds to detect issues
        let mut min_u = f32::MAX;
        let mut max_u = f32::MIN;
        let mut min_v = f32::MAX;
        let mut max_v = f32::MIN;

        for v in &mesh.vertices {
            if let Some(uv) = v.uvs[0] {
                min_u = min_u.min(uv.x);
                max_u = max_u.max(uv.x);
                min_v = min_v.min(uv.y);
                max_v = max_v.max(uv.y);
            }
        }

        log::debug!(
            "Mesh '{}' UV range: U=[{:.3}, {:.3}], V=[{:.3}, {:.3}]",
            mesh.name,
            min_u,
            max_u,
            min_v,
            max_v
        );

        if min_u < -0.1 || max_u > 1.1 || min_v < -0.1 || max_v > 1.1 {
            log::warn!("Mesh '{}' has UVs outside [0,1] range", mesh.name);
        }
    }

    let repaired = (config.repair_stretched_uvs && has_uvs)
        .then(|| crate::uv_repair::repair(&mesh.vertices, &primitive.indices, config.flip_uv_y))
        .flatten();
    let (source, mut indices) = match repaired {
        Some(repaired) => {
            log::debug!(
                "Mesh '{}': {} stretched triangles box projected",
                mesh.name,
                repaired.triangles
            );
            (Cow::Owned(repaired.vertices), repaired.indices)
        }
        // An index out of range leaves the primitive as it is, for the error
        // below to report.
        None if primitive
            .indices
            .iter()
            .all(|&index| (index as usize) < mesh.vertices.len()) =>
        {
            let (vertices, indices) = used_vertices(&mesh.vertices, &primitive.indices);
            (Cow::Owned(vertices), indices)
        }
        None => (
            Cow::Borrowed(mesh.vertices.as_slice()),
            primitive.indices.clone(),
        ),
    };

    let mut vertices: Vec<PackedVertex> = source
        .iter()
        .map(|v| convert_vertex(v, config.flip_uv_y))
        .collect();

    let lacks_tangents = indices.iter().any(|&index| {
        source
            .get(index as usize)
            .is_some_and(|v| v.tangent.is_none())
    });
    if has_uvs && lacks_tangents {
        generate_tangents(&source, &mut vertices, &mut indices, config.flip_uv_y);
    }

    let max_index = indices.iter().max().copied().unwrap_or(0);
    let vertices_len = vertices.len();
    if max_index >= vertices_len as u32 {
        log::error!(
            "Mesh '{}': index out of bounds — max_index={}, vertices={}; first 10: {:?}",
            mesh.name,
            max_index,
            vertices_len,
            &indices[0..indices.len().min(10)]
        );
    }

    Ok((vertices, indices))
}

/// The vertices `indices` (all in range) use, in order of first use, and the
/// indices into them. A mesh's primitives share one vertex list; without this
/// each would carry all of it.
pub(crate) fn used_vertices(vertices: &[Vertex], indices: &[u32]) -> (Vec<Vertex>, Vec<u32>) {
    let mut remap = vec![u32::MAX; vertices.len()];
    let mut used = Vec::new();
    let indices = indices
        .iter()
        .map(|&index| {
            let new = &mut remap[index as usize];
            if *new == u32::MAX {
                *new = used.len() as u32;
                used.push(vertices[index as usize].clone());
            }
            *new
        })
        .collect();
    (used, indices)
}

/// Replace the tangents of `vertices` (converted from `source`) with ones that
/// follow the UVs.
fn generate_tangents(
    source: &[Vertex],
    vertices: &mut Vec<PackedVertex>,
    indices: &mut [u32],
    flip_uv_y: bool,
) {
    let converted = vertices.clone();
    crate::tangents::generate(
        vertices,
        indices,
        |i| {
            let v = &source[i];
            crate::tangents::Corner {
                position: converted[i].position,
                normal: v.normal.map_or([0.0, 1.0, 0.0], |n| [n.x, n.y, n.z]),
                uv: converted[i].tex_coords0,
            }
        },
        |i, tangent, sign| {
            let mut v = source[i].clone();
            // Packed as a source tangent is, so give the sign as a source
            // would.
            let w = if flip_uv_y { -sign } else { sign };
            v.tangent = Some(solid_rs::glam::Vec4::new(
                tangent[0], tangent[1], tangent[2], w,
            ));
            convert_vertex(&v, flip_uv_y)
        },
        |v| (v.tangent, v.bitangent_sign().to_bits()),
    );
}

/// Convert a SolidRS mesh to Helio vertex/index buffers (deprecated - merges all primitives)
///
/// DEPRECATED: This merges all primitives together and loses per-primitive material info.
/// Use convert_primitive instead.
#[expect(dead_code)]
pub fn convert_mesh(mesh: &Mesh) -> Result<(Vec<PackedVertex>, Vec<u32>)> {
    // Check UV coverage for debugging
    let has_uvs = mesh.vertices.iter().any(|v| v.uvs[0].is_some());
    if !has_uvs {
        log::warn!(
            "Mesh '{}' has NO UV coordinates - textures will not display correctly",
            mesh.name
        );
    } else {
        // Calculate UV bounds to detect issues
        let mut min_u = f32::MAX;
        let mut max_u = f32::MIN;
        let mut min_v = f32::MAX;
        let mut max_v = f32::MIN;

        for v in &mesh.vertices {
            if let Some(uv) = v.uvs[0] {
                min_u = min_u.min(uv.x);
                max_u = max_u.max(uv.x);
                min_v = min_v.min(uv.y);
                max_v = max_v.max(uv.y);
            }
        }

        log::debug!(
            "Mesh '{}' UV range: U=[{:.3}, {:.3}], V=[{:.3}, {:.3}]",
            mesh.name,
            min_u,
            max_u,
            min_v,
            max_v
        );

        if min_u < -0.1 || max_u > 1.1 || min_v < -0.1 || max_v > 1.1 {
            log::warn!("Mesh '{}' has UVs outside [0,1] range", mesh.name);
        }
    }

    // Convert all vertices (deprecated - uses no UV flip)
    let vertices: Vec<PackedVertex> = mesh
        .vertices
        .iter()
        .map(|v| convert_vertex(v, false))
        .collect();

    // Collect all indices from all primitives
    let mut indices = Vec::new();
    for primitive in &mesh.primitives {
        // Only support triangle lists for now
        if primitive.topology != Topology::TriangleList {
            log::warn!(
                "Primitive has topology {:?}, only TriangleList is supported - skipping",
                primitive.topology
            );
            continue;
        }

        indices.extend_from_slice(&primitive.indices);
    }

    Ok((vertices, indices))
}

/// Compute a tangent perpendicular to the normal (used when no tangent is provided)
fn normal_to_tangent(n: [f32; 3]) -> [f32; 3] {
    // Choose the axis least aligned with n to avoid degeneracy
    let up = if n[1].abs() < 0.9 {
        [0.0f32, 1.0, 0.0]
    } else {
        [1.0f32, 0.0, 0.0]
    };
    // cross(up, n) gives a vector perpendicular to n
    let t = [
        up[1] * n[2] - up[2] * n[1],
        up[2] * n[0] - up[0] * n[2],
        up[0] * n[1] - up[1] * n[0],
    ];
    let len = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt().max(1e-8);
    [t[0] / len, t[1] / len, t[2] / len]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_convert_minimal_vertex() {
        use solid_rs::glam::Vec3;

        let v = Vertex {
            position: Vec3::new(1.0, 2.0, 3.0),
            normal: Some(Vec3::new(0.0, 1.0, 0.0)),
            tangent: None,
            colors: [None; 4],
            uvs: [None; 8],
            skin_weights: None,
        };

        let packed = convert_vertex(&v, false);
        assert_eq!(packed.position, [1.0, 2.0, 3.0]);
        assert_eq!(packed.tex_coords0, [0.0, 0.0]);
        assert_eq!(packed.lightmap_uv(), [0.0, 0.0]);
    }

    fn corner(position: [f32; 3], uv: [f32; 2]) -> Vertex {
        use solid_rs::glam::{Vec2, Vec3};
        let mut v = Vertex::new(Vec3::from(position)).with_normal(Vec3::Y);
        v.uvs[0] = Some(Vec2::from(uv));
        v
    }

    fn primitive_of(
        vertices: Vec<Vertex>,
        indices: Vec<u32>,
        flip_uv_y: bool,
    ) -> (Vec<PackedVertex>, Vec<u32>) {
        let mut mesh = Mesh::new("test");
        mesh.vertices = vertices;
        let primitive = solid_rs::geometry::Primitive::triangles(indices, None);
        let config = crate::LoadConfig::default().with_uv_flip(flip_uv_y);
        convert_primitive(&mesh, &primitive, &config).expect("converts")
    }

    fn tangent_of(v: &PackedVertex) -> glam::Vec3 {
        let [x, y, z, _] = v.tangent.to_le_bytes().map(|b| f32::from(b as i8) / 127.0);
        glam::Vec3::new(x, y, z)
    }

    /// The shader's bitangent for a +Y normal.
    fn bitangent_of(v: &PackedVertex) -> glam::Vec3 {
        glam::Vec3::Y.cross(tangent_of(v)) * v.bitangent_sign()
    }

    fn near(a: glam::Vec3, b: glam::Vec3) -> bool {
        a.distance(b) < 0.02
    }

    /// A +Y quad with U along `u_axis` (+1 or -1 times X) and V, down the
    /// image, along +Z.
    fn quad(u_axis: f32) -> Vec<Vertex> {
        let u = |x: f32| if u_axis > 0.0 { x } else { 1.0 - x };
        [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]]
            .map(|[x, z]| corner([x, 0.0, z], [u(x), z]))
            .to_vec()
    }

    #[test]
    fn missing_tangents_follow_the_uvs() {
        for u_axis in [1.0, -1.0] {
            let (vertices, indices) = primitive_of(quad(u_axis), vec![0, 1, 2, 0, 2, 3], false);
            assert_eq!(vertices.len(), 4, "one tangent a vertex: nothing splits");
            for &i in &indices {
                let v = &vertices[i as usize];
                assert!(
                    near(tangent_of(v), glam::Vec3::X * u_axis),
                    "tangent along U"
                );
                // Up the image is against V, whichever way U runs.
                assert!(near(bitangent_of(v), -glam::Vec3::Z), "{u_axis}");
            }
        }
    }

    #[test]
    fn tangents_follow_the_uvs_a_second_flip_hands_over() {
        let (vertices, indices) = primitive_of(quad(1.0), vec![0, 1, 2, 0, 2, 3], true);
        for &i in &indices {
            // V now runs the other way, so up the image does too.
            assert!(near(bitangent_of(&vertices[i as usize]), glam::Vec3::Z));
        }
    }

    #[test]
    fn a_mirrored_uv_seam_splits_the_shared_vertices() {
        // Two quads sharing the edge x = 0, the second's U mirrored onto the
        // first's texels: one position, normal and UV there, two tangents.
        let vertices = vec![
            corner([0.0, 0.0, 0.0], [0.0, 0.0]),
            corner([0.0, 0.0, 1.0], [0.0, 1.0]),
            corner([1.0, 0.0, 1.0], [1.0, 1.0]),
            corner([1.0, 0.0, 0.0], [1.0, 0.0]),
            corner([-1.0, 0.0, 1.0], [1.0, 1.0]),
            corner([-1.0, 0.0, 0.0], [1.0, 0.0]),
        ];
        let indices = vec![0, 1, 2, 0, 2, 3, 0, 5, 4, 0, 4, 1];
        let (out, out_indices) = primitive_of(vertices, indices, false);
        assert_eq!(out.len(), 8, "the two seam vertices are copied");
        for (corner, &i) in out_indices.iter().enumerate() {
            let along = if corner < 6 {
                glam::Vec3::X
            } else {
                -glam::Vec3::X
            };
            let v = &out[i as usize];
            assert!(near(tangent_of(v), along), "corner {corner}");
            assert!(near(bitangent_of(v), -glam::Vec3::Z), "corner {corner}");
        }
    }

    #[test]
    fn a_primitive_keeps_only_the_vertices_it_uses() {
        let mut mesh = Mesh::new("two materials");
        mesh.vertices = quad(1.0);
        mesh.vertices.extend(quad(-1.0));
        for v in &mut mesh.vertices[4..] {
            v.position.x += 5.0;
        }
        let config = crate::LoadConfig::default();
        let convert = |mesh: &Mesh, indices: &[u32]| {
            let primitive = solid_rs::geometry::Primitive::triangles(indices.to_vec(), None);
            convert_primitive(mesh, &primitive, &config).expect("converts")
        };
        for source in [[0, 1, 2, 0, 2, 3], [6, 5, 4, 7, 6, 4]] {
            let (vertices, indices) = convert(&mesh, &source);
            assert_eq!(vertices.len(), 4);
            for (&new, old) in indices.iter().zip(source) {
                let (v, s) = (&vertices[new as usize], &mesh.vertices[old as usize]);
                assert_eq!(v.position, s.position.to_array());
                assert_eq!(v.tex_coords0, s.uvs[0].unwrap().to_array());
            }
        }

        // Skinned too: the rig import reads the source mesh, not these.
        for v in &mut mesh.vertices {
            v.skin_weights = Some(Default::default());
        }
        let (vertices, _) = convert(&mesh, &[6, 5, 4]);
        assert_eq!(vertices.len(), 3);
    }

    #[test]
    fn an_index_out_of_range_leaves_the_primitive_as_it_is() {
        let (vertices, indices) = primitive_of(quad(1.0), vec![0, 1, 9], false);
        assert_eq!((vertices.len(), indices), (4, vec![0, 1, 9]));
    }

    #[test]
    fn stretched_uvs_are_replaced_only_when_asked_and_get_tangents() {
        // A +Y quad with every UV at one point.
        let mut vertices = quad(1.0);
        for v in &mut vertices {
            v.uvs[0] = Some(solid_rs::glam::Vec2::new(0.5, 0.5));
        }
        let mut mesh = Mesh::new("test");
        mesh.vertices = vertices;
        let primitive = solid_rs::geometry::Primitive::triangles(vec![0, 1, 2, 0, 2, 3], None);
        let mut config = crate::LoadConfig::default();
        let (kept, _) = convert_primitive(&mesh, &primitive, &config).expect("converts");
        assert!(kept.iter().all(|v| v.tex_coords0 == [0.5, 0.5]));

        config.repair_stretched_uvs = true;
        let (out, indices) = convert_primitive(&mesh, &primitive, &config).expect("converts");
        assert_eq!(out.len(), 4);
        for &i in &indices {
            let v = &out[i as usize];
            // The projection from above: U along +X, V down along +Z.
            assert!((v.tex_coords0[0] - v.position[0]).abs() < 1e-5);
            assert!((v.tex_coords0[1] - v.position[2]).abs() < 1e-5);
            assert!(near(tangent_of(v), glam::Vec3::X));
            assert!(near(bitangent_of(v), -glam::Vec3::Z));
        }
    }

    #[test]
    fn a_source_tangent_keeps_its_sign_unless_v_is_flipped_again() {
        let mut v = corner([0.0; 3], [0.0; 2]);
        v.tangent = Some(solid_rs::glam::Vec4::new(1.0, 0.0, 0.0, -1.0));
        assert_eq!(convert_vertex(&v, false).bitangent_sign(), -1.0);
        assert_eq!(convert_vertex(&v, true).bitangent_sign(), 1.0);
    }

    /// A unit tangent across the normal and a sign: what a shader can build a
    /// frame from.
    fn assert_a_frame(v: &PackedVertex, normal: glam::Vec3, what: &str) {
        let t = tangent_of(v);
        assert!((t.length() - 1.0).abs() < 0.02, "{what}: tangent {t}");
        assert!(t.dot(normal).abs() < 0.02, "{what}: {t} leans on {normal}");
        assert_eq!(v.bitangent_sign().abs(), 1.0, "{what}");
    }

    #[test]
    fn uvs_without_an_area_still_give_a_frame() {
        // Every corner on one texel, or all on one line of the image: no
        // direction of U to follow. On the six axes and a slant, since a
        // fixed tangent would lie along one of the normals.
        let s = std::f32::consts::FRAC_1_SQRT_2;
        for normal in [
            glam::Vec3::X,
            glam::Vec3::NEG_X,
            glam::Vec3::Y,
            glam::Vec3::NEG_Y,
            glam::Vec3::Z,
            glam::Vec3::NEG_Z,
            glam::Vec3::new(s, 0.0, s),
        ] {
            let (u, v) = normal.any_orthonormal_pair();
            for (what, uvs) in [
                ("one texel", [[0.5, 0.5]; 4]),
                (
                    "a line",
                    [[0.0, 0.0], [0.25, 0.25], [0.5, 0.5], [0.75, 0.75]],
                ),
            ] {
                let places = [glam::Vec3::ZERO, u, u + v, v];
                let vertices = std::iter::zip(places, uvs)
                    .map(|(p, uv)| {
                        let mut vertex = corner(p.to_array(), uv);
                        vertex.normal = Some(solid_rs::glam::Vec3::from(normal.to_array()));
                        vertex
                    })
                    .collect();
                let (out, indices) = primitive_of(vertices, vec![0, 1, 2, 0, 2, 3], false);
                for &i in &indices {
                    assert_a_frame(&out[i as usize], normal, &format!("{what}, {normal}"));
                }
            }
        }
    }

    #[test]
    fn a_degenerate_triangle_does_not_spoil_its_neighbours() {
        // The quad, and beside it a triangle with one texel for a UV and one
        // without an area, which share its corners.
        let mut vertices = quad(1.0);
        vertices.push(corner([2.0, 0.0, 0.0], [1.0, 0.0]));
        let indices = vec![0, 1, 2, 0, 2, 3, 3, 3, 2, 3, 2, 4];
        let (out, indices) = primitive_of(vertices, indices, false);
        for &i in &indices[..6] {
            let v = &out[i as usize];
            assert!(near(tangent_of(v), glam::Vec3::X), "{}", tangent_of(v));
            assert!(near(bitangent_of(v), -glam::Vec3::Z));
        }
        for &i in &indices {
            assert_a_frame(&out[i as usize], glam::Vec3::Y, "beside it");
        }
    }
}
