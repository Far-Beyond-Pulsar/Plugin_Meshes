//! A skinned mesh's errors hold posed.
//!
//! The build measures a group at rest and in a few poses, every joint turned by a right
//! angle, and stores the larger distance; of the posed one, as of the shading, the 99th
//! percentile (`src/skin.rs`). So in poses it has not seen, joints turned at random by up to
//! a right angle, all but one in a hundred points of the original surface are within the
//! largest stored error of a cut of the cut's posed surface. The tests pose an arm at random
//! and measure. A build that does not know the joints breaks this.

use std::collections::HashMap;

use helio_vg_build::*;
use helio_vg_format::{skin::Influences, VertexAttr, ATTR_STRIDE};

type V3 = [f32; 3];

fn add(a: V3, b: V3) -> V3 {
    std::array::from_fn(|k| a[k] + b[k])
}
fn sub(a: V3, b: V3) -> V3 {
    std::array::from_fn(|k| a[k] - b[k])
}
fn dot(a: V3, b: V3) -> f32 {
    (0..3).map(|k| a[k] * b[k]).sum()
}
fn scale(a: V3, s: f32) -> V3 {
    a.map(|x| x * s)
}

/// A bent tube of radius `RADIUS` along x from 0 to 4 with four joints in a chain, at 0, 1,
/// 2 and 3; between two joints' reaches the weight goes from one to the next over `SOFT`.
struct Arm {
    positions: Vec<V3>,
    indices: Vec<u32>,
    influences: Vec<Influences>,
    parents: Vec<u32>,
    pivots: Vec<V3>,
}

const RADIUS: f32 = 0.25;
const SOFT: f32 = 0.3;
const JOINTS: usize = 4;
/// Half the length of a part of [`Arm::of_parts`].
const REACH: f32 = 0.6;

impl Arm {
    fn new(along: usize, around: usize, moved: impl Fn(f32) -> Influences) -> Self {
        let (mut positions, mut influences) = (Vec::new(), Vec::new());
        let mut at = |p: V3| {
            positions.push(p);
            influences.push(moved(p[0]));
        };
        for i in 0..=along {
            let x = 4.0 * i as f32 / along as f32;
            for j in 0..around {
                let a = std::f32::consts::TAU * j as f32 / around as f32;
                // Muscles, so that it is not flat along x.
                let r = RADIUS * (1.0 + 0.15 * (5.0 * x).sin() * a.cos());
                at([x, r * a.cos(), r * a.sin()]);
            }
        }
        at([0.0; 3]);
        at([4.0, 0.0, 0.0]);
        let v = |i: usize, j: usize| (i * around + j % around) as u32;
        let ends = [positions.len() as u32 - 2, positions.len() as u32 - 1];
        let mut indices = Vec::new();
        for j in 0..around {
            for i in 0..along {
                let (a, b, c, d) = (v(i, j), v(i + 1, j), v(i, j + 1), v(i + 1, j + 1));
                indices.extend([a, c, b, b, c, d]);
            }
            indices.extend([ends[0], v(0, j + 1), v(0, j)]);
            indices.extend([ends[1], v(along, j), v(along, j + 1)]);
        }
        Self {
            positions,
            indices,
            influences,
            parents: vec![Skin::NO_PARENT, 0, 1, 2],
            pivots: (0..JOINTS).map(|j| [j as f32, 0.0, 0.0]).collect(),
        }
    }

    /// The arm of a jointed doll: an ellipsoid a joint, each reaching into the next.
    fn of_parts(along: usize, around: usize) -> Self {
        let (mut positions, mut influences, mut indices) = (Vec::new(), Vec::new(), Vec::new());
        for joint in 0..JOINTS {
            let base = positions.len() as u32;
            for i in 0..=along {
                let (r, x) = (std::f32::consts::PI * i as f32 / along as f32).sin_cos();
                // One vertex at each end, `around` between.
                for j in 0..if i == 0 || i == along { 1 } else { around } {
                    let (sin, cos) = (std::f32::consts::TAU * j as f32 / around as f32).sin_cos();
                    positions.push([
                        joint as f32 + 0.5 - REACH * x,
                        RADIUS * r * cos,
                        RADIUS * r * sin,
                    ]);
                    influences.push(Influences::rigid(joint as u16));
                }
            }
            let v = |i: usize, j: usize| match i {
                0 => base,
                i if i == along => base + 1 + ((along - 1) * around) as u32,
                i => base + 1 + ((i - 1) * around + j % around) as u32,
            };
            for j in 0..around {
                for i in 0..along {
                    let (a, b, c, d) = (v(i, j), v(i + 1, j), v(i, j + 1), v(i + 1, j + 1));
                    indices.extend(
                        [[a, c, b], [b, c, d]]
                            .iter()
                            .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
                            .flatten(),
                    );
                }
            }
        }
        Self {
            positions,
            indices,
            influences,
            parents: vec![Skin::NO_PARENT, 0, 1, 2],
            pivots: (0..JOINTS).map(|j| [j as f32, 0.0, 0.0]).collect(),
        }
    }

    fn mesh(&self) -> MeshInput<'_> {
        MeshInput {
            positions: &self.positions,
            attributes: &[],
            attribute_stride: 0,
            indices: &self.indices,
            tri_material: &[],
        }
    }

    fn skin(&self) -> Skin<'_> {
        Skin {
            influences: &self.influences,
            parents: &self.parents,
            pivots: &self.pivots,
        }
    }

    fn build(&self, skin: Option<&Skin>) -> Vec<u8> {
        build_vgeo_observed(
            &self.mesh(),
            skin,
            &BuildOptions::default(),
            false,
            &mut |_| {},
        )
        .unwrap()
    }
}

fn soft(x: f32) -> Influences {
    // The last joint whose reach has begun, and how far.
    let j = (1..JOINTS)
        .rev()
        .find(|&j| x > j as f32 - SOFT)
        .unwrap_or(0);
    if j == 0 {
        return Influences::rigid(0);
    }
    let w = ((x - (j as f32 - SOFT)) / (2.0 * SOFT)).min(1.0);
    Influences::of([(j as u16, w), (j as u16 - 1, 1.0 - w)]).unwrap()
}

/// `p` turned about `axis` (unit) by `angle`.
fn turn(p: V3, axis: V3, angle: f32) -> V3 {
    let (s, c) = angle.sin_cos();
    let x = [
        axis[1] * p[2] - axis[2] * p[1],
        axis[2] * p[0] - axis[0] * p[2],
        axis[0] * p[1] - axis[1] * p[0],
    ];
    add(
        add(scale(p, c), scale(x, s)),
        scale(axis, dot(axis, p) * (1.0 - c)),
    )
}

/// A turn of each joint about its pivot, on top of its parent's.
struct Pose([(V3, f32); JOINTS]);

impl Pose {
    fn random(seed: &mut u32, most: f32) -> Self {
        let mut next = || {
            *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (*seed >> 8) as f32 / (1u32 << 24) as f32
        };
        Self(std::array::from_fn(|_| {
            let (z, a) = (2.0 * next() - 1.0, std::f32::consts::TAU * next());
            let r = (1.0f32 - z * z).sqrt();
            ([r * a.cos(), r * a.sin(), z], most * (2.0 * next() - 1.0))
        }))
    }

    fn joint(&self, j: usize, p: V3) -> V3 {
        // The joint's own turn first, then those of the joints it hangs on.
        (0..=j).rev().fold(p, |p, j| {
            let pivot = [j as f32, 0.0, 0.0];
            let (axis, angle) = self.0[j];
            add(turn(sub(p, pivot), axis, angle), pivot)
        })
    }

    fn vertex(&self, p: V3, moved: &Influences) -> V3 {
        moved.iter().fold([0.0; 3], |sum, (j, w)| {
            add(sum, scale(self.joint(j as usize, p), w))
        })
    }
}

/// Squared distance of `p` to triangle `t`.
fn apart2(p: V3, [a, b, c]: [V3; 3]) -> f32 {
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d00, d01, d11) = (dot(ab, ab), dot(ab, ac), dot(ac, ac));
    let (d20, d21) = (dot(ap, ab), dot(ap, ac));
    let den = d00 * d11 - d01 * d01;
    if den > 0.0 {
        let (v, w) = ((d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den);
        if v >= 0.0 && w >= 0.0 && v + w <= 1.0 {
            let q = sub(ap, add(scale(ab, v), scale(ac, w)));
            return dot(q, q);
        }
    }
    let edge = |a: V3, b: V3| {
        let d = sub(b, a);
        let t = (dot(sub(p, a), d) / dot(d, d).max(1e-30)).clamp(0.0, 1.0);
        let q = sub(sub(p, a), scale(d, t));
        dot(q, q)
    };
    edge(a, b).min(edge(b, c)).min(edge(c, a))
}

/// A cut's vertices at rest with what moves them, and its triangles.
struct Cut {
    vertices: Vec<(V3, Influences)>,
    tris: Vec<[usize; 3]>,
    error: f32,
}

/// The clusters whose own error is at most `error` and whose parents' is above it.
fn cut(file: &[u8], arm: &Arm, error: f32) -> Cut {
    let file = VgeoReader::parse(file).unwrap();
    let mut out = Cut {
        vertices: Vec::new(),
        tris: Vec::new(),
        error: 0.0,
    };
    // A file without a skin: each vertex moves as the arm does nearest to it.
    let nearest = |p: V3| {
        let d = |i: usize| {
            let q = sub(arm.positions[i], p);
            dot(q, q)
        };
        arm.influences[(0..arm.positions.len())
            .min_by(|&a, &b| d(a).total_cmp(&d(b)))
            .unwrap()]
    };
    for page in 0..file.header.asset.page_count {
        let page = file.page(page).unwrap();
        for (i, c) in page.clusters().unwrap().iter().enumerate() {
            if c.self_error > error || c.parent_error <= error {
                continue;
            }
            out.error = out.error.max(c.self_error);
            let base = out.vertices.len();
            let decoded = page.decode_cluster(i as u32).unwrap();
            let moved = match page.skin(i as u32).unwrap() {
                Some((_, moved)) => moved,
                None => decoded.positions.iter().map(|&p| nearest(p)).collect(),
            };
            out.vertices
                .extend(decoded.positions.iter().copied().zip(moved));
            out.tris
                .extend(decoded.tris.iter().map(|t| t.map(|v| base + v as usize)));
        }
    }
    out
}

/// The distance of the posed arm's vertices from the posed cut that all but one in a hundred
/// are within, over some poses.
fn posed_apart(arm: &Arm, cut: &Cut) -> f32 {
    let mut seed = 7;
    let mut apart = Vec::new();
    for _ in 0..12 {
        let pose = Pose::random(&mut seed, std::f32::consts::FRAC_PI_2);
        let posed: Vec<V3> = cut
            .vertices
            .iter()
            .map(|(p, m)| pose.vertex(*p, m))
            .collect();
        for i in (0..arm.positions.len()).step_by(37) {
            let p = pose.vertex(arm.positions[i], &arm.influences[i]);
            apart.push(
                cut.tris
                    .iter()
                    .map(|t| apart2(p, t.map(|v| posed[v])))
                    .fold(f32::INFINITY, f32::min)
                    .sqrt(),
            );
        }
    }
    apart.sort_unstable_by(f32::total_cmp);
    apart[apart.len() * 99 / 100]
}

/// What the file's lattice moves a vertex, and rounding.
const LATTICE: f32 = 4.0 / 200_000.0;

#[test]
fn a_posed_cut_is_within_its_error() {
    let arm = Arm::new(160, 48, soft);
    let file = arm.build(Some(&arm.skin()));
    let plain = arm.build(None);
    let mut plain_fails = 0;
    let mut finer = arm.indices.len() / 3;
    for error in [0.004, 0.012, 0.04, 0.12] {
        let cut_posed = cut(&file, &arm, error);
        let apart = posed_apart(&arm, &cut_posed);
        println!(
            "{error}: {} triangles, posed {apart:.4} of {:.4}",
            cut_posed.tris.len(),
            cut_posed.error
        );
        assert!(
            cut_posed.tris.len() * 3 < finer * 2,
            "{error}: {} triangles after {finer}",
            cut_posed.tris.len()
        );
        finer = cut_posed.tris.len();
        assert!(
            apart <= cut_posed.error + LATTICE,
            "{error}: posed {apart}, its error {}",
            cut_posed.error
        );
        // The same arm without its skin in the build: right at rest, wrong posed.
        let cut_plain = cut(&plain, &arm, error);
        let apart = posed_apart(&arm, &cut_plain);
        println!(
            "  without the skin {} triangles, posed {apart:.4} of {:.4}",
            cut_plain.tris.len(),
            cut_plain.error
        );
        plain_fails += usize::from(apart > cut_plain.error + LATTICE);
    }
    assert!(
        plain_fails > 0,
        "poses that a build at rest passes test nothing"
    );
}

/// Parts that reach into each other each keep their own joint: where they overlap, the
/// nearest surface to a vertex may be another's, and one vertex that goes with it tears its
/// part across the pose, which no coarse level survives.
#[test]
fn parts_that_overlap_move_with_their_own_joint() {
    let arm = Arm::of_parts(48, 48);
    let file = arm.build(Some(&arm.skin()));
    let mut finer = arm.indices.len() / 3;
    for error in [0.004, 0.012, 0.04] {
        let cut = cut(&file, &arm, error);
        let apart = posed_apart(&arm, &cut);
        println!(
            "{error}: {} triangles, posed {apart:.4} of {:.4}",
            cut.tris.len(),
            cut.error
        );
        assert!(
            cut.tris.len() * 3 < finer * 2,
            "{error}: {} triangles after {finer}",
            cut.tris.len()
        );
        finer = cut.tris.len();
        assert!(
            apart <= cut.error + LATTICE,
            "{error}: posed {apart}, its error {}",
            cut.error
        );
        for t in &cut.tris {
            let joints = t.map(|v| cut.vertices[v].1);
            assert!(
                joints
                    .iter()
                    .all(|j| *j == joints[0] && j.iter().count() == 1),
                "{error}: {joints:?}"
            );
        }
    }
}

#[test]
fn a_place_moves_as_one_in_every_cluster() {
    let arm = Arm::new(160, 48, soft);
    let file = arm.build(Some(&arm.skin()));
    assert_ne!(
        VgeoReader::parse(&file).unwrap().header.asset.flags
            & helio_vg_format::GpuAssetHeader::FLAG_SKINNED,
        0
    );
    for error in [0.0, 0.004, 0.012, 0.04, 0.1] {
        let cut = cut(&file, &arm, error);
        let mut at: HashMap<[u32; 3], Influences> = HashMap::new();
        for (p, moved) in &cut.vertices {
            assert_eq!(
                *at.entry(p.map(f32::to_bits)).or_insert(*moved),
                *moved,
                "{error}: {p:?}"
            );
        }
        // The arm is closed, and so is each cut, in any pose.
        let mut edges: HashMap<[[u32; 3]; 2], i32> = HashMap::new();
        for t in &cut.tris {
            let p = t.map(|v| cut.vertices[v].0.map(f32::to_bits));
            for k in 0..3 {
                let (a, b) = (p[k], p[(k + 1) % 3]);
                *edges
                    .entry(if a < b { [a, b] } else { [b, a] })
                    .or_default() += if a < b { 1 } else { -1 };
            }
        }
        assert!(edges.values().all(|n| *n == 0), "{error}: open edges");
    }
}

#[test]
fn one_joint_costs_no_triangles() {
    let arm = Arm::new(96, 32, |_| Influences::rigid(2));
    let (skinned, plain) = (arm.build(Some(&arm.skin())), arm.build(None));
    for error in [0.004, 0.012, 0.04] {
        assert_eq!(
            cut(&skinned, &arm, error).tris.len(),
            cut(&plain, &arm, error).tris.len()
        );
    }
    let [skinned, plain] = [&skinned, &plain].map(|f| VgeoReader::parse(f).unwrap());
    let page = skinned.page(0).unwrap();
    let (joints, _) = page.skin(0).unwrap().unwrap();
    assert_eq!(joints, [2]);
    assert!(plain.page(0).unwrap().skin(0).unwrap().is_none());
}

#[test]
fn a_skin_that_does_not_fit_its_mesh_is_refused() {
    let arm = Arm::new(8, 8, soft);
    let build = |skin: Skin| {
        build_vgeo_observed(
            &arm.mesh(),
            Some(&skin),
            &BuildOptions::default(),
            false,
            &mut |_| {},
        )
        .map(|_| ())
    };
    assert_eq!(build(arm.skin()), Ok(()));
    let bad = Err(BuildError::BadSkin);
    assert_eq!(
        build(Skin {
            influences: &arm.influences[1..],
            ..arm.skin()
        }),
        bad
    );
    assert_eq!(
        build(Skin {
            parents: &[Skin::NO_PARENT, 0, 3, 2],
            ..arm.skin()
        }),
        bad,
        "a loop"
    );
    assert_eq!(
        build(Skin {
            parents: &arm.parents[..3],
            pivots: &arm.pivots[..3],
            ..arm.skin()
        }),
        bad,
        "no joint 3"
    );
}

/// The joints of a skinned page have streams of their own (`helio_vg_codec`), which a page
/// comes back from exactly, or it would be stored plainly. Damaged ones are refused, or read
/// as another page, but never panic.
#[test]
fn a_skinned_page_is_stored_as_streams() {
    let arm = Arm::new(160, 48, soft);
    let attribute = |p: &V3| {
        let out = [0.0, p[1], p[2]];
        let uv = [p[0], p[1]];
        VertexAttr {
            normal: out,
            tangent: [1.0, 0.0, 0.0],
            bitangent_sign: 1.0,
            uv0: uv,
            uv1: uv,
            color: helio_vg_format::VertexAttr::WHITE,
            facet: 0,
        }
        .encode()
    };
    let attributes: Vec<u8> = arm.positions.iter().flat_map(attribute).collect();
    let mesh = MeshInput {
        attributes: &attributes,
        attribute_stride: ATTR_STRIDE as usize,
        ..arm.mesh()
    };
    let file = build_vgeo_observed(
        &mesh,
        Some(&arm.skin()),
        &BuildOptions::default(),
        false,
        &mut |_| {},
    )
    .unwrap();
    let read = VgeoReader::parse(&file).unwrap();
    let page = helio_vg_format::PAGE_BYTES as usize;
    let mut seed = 5u32;
    for (k, entry) in read.page_dir.iter().enumerate() {
        let stored = &file[entry.file_offset as usize..][..entry.stored_bytes as usize];
        const SKINNED_STREAMS: u8 = 2;
        assert_eq!(stored[0], SKINNED_STREAMS, "page {k}");
        let len = u32::from_le_bytes(stored[1..5].try_into().unwrap()) as usize;
        let streams = zstd::bulk::decompress(&stored[5..], len).unwrap();
        for _ in 0..300 {
            let mut bad = streams.clone();
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            // The last streams are the joints'.
            let at = bad.len() - 1 - (seed >> 8) as usize % (bad.len() / 4);
            bad[at] ^= 1 << (seed >> 29);
            let mut damaged = stored[..5].to_vec();
            damaged.extend(zstd::bulk::compress(&bad, 1).unwrap());
            if let Ok(read) = helio_vg_codec::decode_page(&damaged, page) {
                assert_eq!(read.len(), page);
            }
        }
    }
}
