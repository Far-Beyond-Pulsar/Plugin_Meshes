//! How narrow the flat facet a vertex belongs to is, and how far the surface
//! turns at its sides: what a pixel wider than the facet has to know of it.
//!
//! A chamfer drawn flat has one normal, so nothing in its triangle says that
//! the surface turns there. Once it is narrower than a pixel, a pixel centre
//! that lands on it shows its whole highlight and the next one none of it.
//! [`mark_facets`] finds such facets when a mesh is prepared and stores both
//! numbers in the free byte of [`PackedVertex::normal`]; the drawers widen the
//! roughness by them (`mesh_facet_turn` in `facets.wgsl`). Smooth shading needs
//! none of this: there the normal itself turns across the triangle.

use crate::{MeshUpload, PackedVertex};

/// Normals with a cosine above this are one plane's: 2.6 degrees, a few steps
/// of the byte a channel they are stored with.
const SAME_NORMAL: f32 = 0.999;
/// The exponent the width code 0 stands for; codes are 1 to 31.
const WIDTH_BIAS: f32 = 21.0;
const WIDTH_MAX: f32 = 31.0;
/// The turn a step of its code stands for. The widening stops growing at
/// about 0.82 (`SPECULAR_AA_CLAMP`), the last code's 0.84.
const TURN_STEP: f32 = 0.12;
const TURN_MAX: f32 = 7.0;

/// The byte for a facet `width` across, in the mesh's units, whose neighbours'
/// normals are `turn` away (the length of the difference). 0, no facet, where
/// they hardly turn.
fn pack(width: f32, turn: f32) -> u8 {
    let turn = (turn / TURN_STEP).round().min(TURN_MAX);
    if !(turn >= 1.0 && width > 0.0) {
        return 0;
    }
    let width = (width.log2() + WIDTH_BIAS).round().clamp(1.0, WIDTH_MAX);
    (width as u8) << 3 | turn as u8
}

/// What [`PackedVertex::facet`] says: the facet's width and the turn at its sides.
pub fn unpack_facet(facet: u8) -> Option<(f32, f32)> {
    (facet != 0).then(|| {
        (
            (f32::from(facet >> 3) - WIDTH_BIAS).exp2(),
            f32::from(facet & 7) * TURN_STEP,
        )
    })
}

type V3 = [f32; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn length(a: V3) -> f32 {
    dot(a, a).sqrt()
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(a: V3) -> Option<V3> {
    let l = length(a);
    (l > 1e-20).then(|| a.map(|c| c / l))
}

/// The root of `t`'s set.
fn root(of: &mut [u32], mut t: u32) -> u32 {
    while of[t as usize] != t {
        of[t as usize] = of[of[t as usize] as usize];
        t = of[t as usize];
    }
    t
}

/// A flat facet's measures, summed over its triangles.
#[derive(Clone, Copy, Default)]
struct Facet {
    area: f64,
    outline: f64,
    /// The squared turn at the outline, by its length. An open edge turns to nothing.
    turn: f64,
}

impl Facet {
    /// The shorter side of the rectangle with this area and outline: a strip's
    /// width however long it is or whichever way it bends.
    fn width(&self) -> f64 {
        let half = self.outline / 2.0;
        // The smaller root of w^2 - half w + area, without the difference of near equals.
        2.0 * self.area / (half + (half * half - 4.0 * self.area).max(0.0).sqrt())
    }
}

/// Stores in every vertex of `mesh` the facet it belongs to. The same mesh gives
/// the same bytes, whatever they held before. A vertex that triangles of
/// different facets share, or a smooth one, gets none.
pub fn mark_facets(mesh: &mut MeshUpload) {
    let MeshUpload { vertices, indices } = mesh;
    for v in vertices.iter_mut() {
        v.set_facet(0);
    }
    let triangles = indices.as_chunks::<3>().0;
    if triangles
        .iter()
        .flatten()
        .any(|&v| v as usize >= vertices.len())
    {
        return;
    }
    // The one normal of each flat triangle.
    let flat: Vec<Option<V3>> = triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|v| unit(vertices[v as usize].unpacked_normal()));
            let (a, b, c) = (a?, b?, c?);
            (dot(a, b) > SAME_NORMAL && dot(b, c) > SAME_NORMAL && dot(c, a) > SAME_NORMAL)
                .then_some(a)
        })
        .collect();
    if flat.iter().all(Option::is_none) {
        return;
    }

    // One number for each place, so that edges meet across split vertices.
    let place = {
        // -0.0 is 0.0.
        let key = |v: u32| vertices[v as usize].position.map(|c| (c + 0.0).to_bits());
        let mut order: Vec<u32> = (0..vertices.len() as u32).collect();
        order.sort_unstable_by_key(|&v| key(v));
        let mut place = vec![0u32; vertices.len()];
        let mut next = 0;
        for pair in order.windows(2) {
            next += u32::from(key(pair[0]) != key(pair[1]));
            place[pair[1] as usize] = next;
        }
        place
    };
    // Every triangle side by its two places; a triangle folded onto itself has none.
    let mut sides: Vec<(u64, u32)> = Vec::with_capacity(indices.len());
    for (t, corners) in triangles.iter().enumerate() {
        let at = corners.map(|v| place[v as usize]);
        if at[0] == at[1] || at[1] == at[2] || at[2] == at[0] {
            continue;
        }
        for k in 0..3 {
            let (a, b) = (at[k], at[(k + 1) % 3]);
            let key = u64::from(a.min(b)) << 32 | u64::from(a.max(b));
            sides.push((key, (t * 3 + k) as u32));
        }
    }
    sides.sort_unstable();

    let same = |a: u32, b: u32| match (flat[a as usize], flat[b as usize]) {
        (Some(a), Some(b)) => dot(a, b) > SAME_NORMAL,
        _ => false,
    };
    let mut of: Vec<u32> = (0..triangles.len() as u32).collect();
    let shared = |sides: &[(u64, u32)]| sides.len() == 2 && same(sides[0].1 / 3, sides[1].1 / 3);
    for meet in sides.chunk_by(|a, b| a.0 == b.0).filter(|m| shared(m)) {
        let (a, b) = (root(&mut of, meet[0].1 / 3), root(&mut of, meet[1].1 / 3));
        of[a.max(b) as usize] = a.min(b);
    }

    let mut facets = vec![Facet::default(); triangles.len()];
    for (t, corners) in triangles.iter().enumerate() {
        let [a, b, c] = corners.map(|v| vertices[v as usize].position);
        facets[root(&mut of, t as u32) as usize].area +=
            f64::from(length(cross(sub(b, a), sub(c, a)))) / 2.0;
    }
    // A side's two ends, and the mean of its triangle's normals there.
    let ends = |side: u32| {
        let corners = triangles[side as usize / 3];
        let k = side as usize % 3;
        [corners[k], corners[(k + 1) % 3]].map(|v| &vertices[v as usize])
    };
    let normal = |side: u32| {
        let [a, b] = ends(side).map(PackedVertex::unpacked_normal);
        unit([a[0] + b[0], a[1] + b[1], a[2] + b[2]])
    };
    for meet in sides.chunk_by(|a, b| a.0 == b.0).filter(|m| !shared(m)) {
        for &(_, side) in meet {
            let Some(own) = flat[side as usize / 3] else {
                continue;
            };
            let [a, b] = ends(side).map(|v| v.position);
            let long = f64::from(length(sub(a, b)));
            // Where several surfaces meet, the least turn: any of them may be what is seen.
            let turn = meet
                .iter()
                .filter(|other| other.1 != side)
                .filter_map(|&(_, other)| normal(other))
                .map(|other| sub(other, own))
                .map(|d| dot(d, d))
                .reduce(f32::min)
                .unwrap_or(0.0);
            let facet = &mut facets[root(&mut of, side / 3) as usize];
            facet.outline += long;
            facet.turn += long * f64::from(turn);
        }
    }

    let bytes: Vec<u8> = facets
        .iter()
        .map(|f| {
            if f.outline > 0.0 {
                pack(f.width() as f32, (f.turn / f.outline).sqrt() as f32)
            } else {
                0
            }
        })
        .collect();
    let mut seen = vec![false; vertices.len()];
    for (t, corners) in triangles.iter().enumerate() {
        let byte = match flat[t] {
            Some(_) => bytes[root(&mut of, t as u32) as usize],
            None => 0,
        };
        for &v in corners {
            let v = v as usize;
            if !std::mem::replace(&mut seen[v], true) {
                vertices[v].set_facet(byte);
            } else if vertices[v].facet() != byte {
                vertices[v].set_facet(0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A box of `size` with its edge along x at the top front cut by a chamfer
    /// `cut` wide on each face: the two faces beside it and the chamfer, each
    /// with its own vertices and one normal.
    fn chamfer(size: f32, cut: f32) -> MeshUpload {
        let diagonal = std::f32::consts::FRAC_1_SQRT_2;
        let quads: [([V3; 4], V3); 3] = [
            (
                [
                    [0.0, size, 0.0],
                    [0.0, size, size - cut],
                    [size, size, size - cut],
                    [size, size, 0.0],
                ],
                [0.0, 1.0, 0.0],
            ),
            (
                [
                    [0.0, size, size - cut],
                    [0.0, size - cut, size],
                    [size, size - cut, size],
                    [size, size, size - cut],
                ],
                [0.0, diagonal, diagonal],
            ),
            (
                [
                    [0.0, size - cut, size],
                    [0.0, 0.0, size],
                    [size, 0.0, size],
                    [size, size - cut, size],
                ],
                [0.0, 0.0, 1.0],
            ),
        ];
        let mut mesh = MeshUpload {
            vertices: Vec::new(),
            indices: Vec::new(),
        };
        for (corners, normal) in quads {
            let first = mesh.vertices.len() as u32;
            mesh.vertices.extend(
                corners.map(|p| {
                    PackedVertex::from_components(p, normal, [0.0; 2], [1.0, 0.0, 0.0], 1.0)
                }),
            );
            mesh.indices
                .extend([0, 1, 2, 0, 2, 3].map(|corner| first + corner));
        }
        mesh
    }

    #[test]
    fn a_chamfer_knows_its_width_and_its_turn() {
        for cut in [0.5, 0.02, 0.0005] {
            let mut mesh = chamfer(4.0, cut);
            mark_facets(&mut mesh);
            let (width, turn) = unpack_facet(mesh.vertices[4].facet()).expect("a facet");
            let want = cut * std::f32::consts::SQRT_2;
            assert!((width / want).log2().abs() <= 0.55, "{width} for {want}");
            // 45 degrees: a chord of 0.765, and the two short ends are open.
            assert!((0.6..=0.8).contains(&turn), "{turn}");
            assert!(mesh.vertices[4..8]
                .iter()
                .all(|v| v.facet() == mesh.vertices[4].facet()));
            // The faces beside it are as wide as they are.
            let (width, _) = unpack_facet(mesh.vertices[0].facet()).expect("a facet");
            assert!((2.0..=4.0).contains(&width), "{width}");
        }
    }

    #[test]
    fn scaling_a_mesh_scales_its_facets() {
        let (mut small, mut large) = (chamfer(4.0, 0.25), chamfer(1024.0, 64.0));
        mark_facets(&mut small);
        mark_facets(&mut large);
        let width = |m: &MeshUpload| unpack_facet(m.vertices[4].facet()).unwrap().0;
        assert_eq!(width(&large), width(&small) * 256.0);
    }

    #[test]
    fn smooth_shading_and_open_strips_have_no_facet() {
        let mut smooth = chamfer(4.0, 0.02);
        // The chamfer's normals follow its neighbours', as a smoothed bevel's do.
        for (v, n) in [(4, 0), (7, 0), (5, 8), (6, 8)] {
            smooth.vertices[v].normal = smooth.vertices[n].normal;
        }
        mark_facets(&mut smooth);
        assert!(smooth.vertices[4..8].iter().all(|v| v.facet() == 0));

        let mut strip = chamfer(4.0, 0.02);
        strip.indices = strip.indices[6..12].to_vec();
        mark_facets(&mut strip);
        assert!(strip.vertices.iter().all(|v| v.facet() == 0));
    }

    #[test]
    fn marking_again_changes_nothing_and_keeps_the_rest_of_the_vertex() {
        let plain = chamfer(4.0, 0.02);
        let mut mesh = plain.clone();
        mark_facets(&mut mesh);
        let once = mesh.clone();
        mark_facets(&mut mesh);
        assert_eq!(mesh.vertices, once.vertices);
        for v in &mut mesh.vertices {
            v.set_facet(0);
        }
        assert_eq!(mesh.vertices, plain.vertices);
    }
}
