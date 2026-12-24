//! Smart parts: leaf-like pieces of a foliage mesh grouped into a few instanced prototypes.
//!
//! Cook side only (CPU, deterministic). The result is an optional blob beside the `.vgeo`
//! (the `.vgeo` bytes are unchanged): the prototypes, one similarity transform per instance, and a
//! `.vgeo` of the remainder (trunk, branches and every piece that matched no prototype closely
//! enough). The runtime decides whether to draw it (`smart_parts` on a foliage volume, only with
//! virtual geometry on): for views where a leaf is a few pixels it draws the remainder's cut plus
//! the instances; closer than that it draws the original `.vgeo`. See `.agents/VG_SHAPE_FIDELITY.md`.
//!
//! Grouping: pieces are connected components (by exact vertex position). A piece is leaf-like when
//! it is small against the mesh, has few triangles and is thin (flat card or needle). Leaf-like
//! pieces with the same topology (uvs, connectivity, materials, in whatever order the mesh lists
//! them) are compared in a
//! canonical frame (area centroid, principal axes of the area covariance, size `sqrt(area)`; the
//! four proper axis-sign choices are tried): positions must agree within `tolerance` of the piece
//! size, uvs must be identical and normals within 25 degrees after the relative rotation. The first
//! piece of a class that fits becomes its prototype (greedy leader clustering); a class with fewer
//! than `min_instances` members stays in the remainder.
//!
//! Coverage as density thins: instance `i` has a stable `rank` (a hash of its index). At density
//! `d` in (0, 1] an instance is drawn when `rank / 2^32 < d` and is scaled by `1 / sqrt(d)` about
//! its own centre, so the covered area is kept (a leaf is a surface: area goes with scale squared).

use crate::math::*;
use crate::mesh::{BuildError, MeshInput};
use crate::pack::BuildOptions;
use std::collections::HashMap;

use helio_vg_format::parts::{quat_rotate, rank_of, Instance, ProtoLod, PARTS_MAGIC, PARTS_VERSION};

fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}


#[derive(Clone, Debug)]
pub struct PartsOptions {
    /// Largest position deviation of an instance from its prototype, in units of the piece size
    /// (`sqrt(area)`).
    pub tolerance: f32,
    /// Largest uv difference.
    pub uv_tolerance: f32,
    /// The second uv set must agree too. Off for a drawer that has none: many plants keep a value
    /// of their own per leaf there (a pivot, a lightmap place), and then no two leaves are alike.
    pub match_uv1: bool,
    /// A piece no rotation and uniform scale takes its prototype onto may be fitted by an affine
    /// map (leaves scaled apart in length and width, or sheared as they were bent). Only
    /// [`Grouping::placement`] holds such a map: the parts blob has no room for it.
    pub affine: bool,
    /// Largest angle between an instance's normals and its prototype's rotated normals (radians).
    pub normal_tolerance: f32,
    /// A leaf-like piece has at most this many triangles.
    pub max_leaf_tris: usize,
    /// ... and is at most this fraction of the mesh's bounding diameter long.
    pub max_leaf_size_frac: f32,
    /// ... and its thinnest axis is at most this fraction of its middle axis.
    pub max_flatness: f32,
    /// Split pieces that are too large to be one leaf (leaf cards fused onto twigs) into smooth
    /// patches: triangles joined across edges whose face normals differ by at most `patch_angle`.
    pub segment_fused: bool,
    /// Largest angle between neighbouring face normals inside a patch (radians).
    pub patch_angle: f32,
    /// A patch needs at least this many triangles to be a leaf candidate.
    pub patch_min_tris: usize,
    /// Weight (0..1) of the outward position in the thinning order: 0 keeps the order random,
    /// 1 keeps the outermost leaves first so a thinned crown keeps its silhouette.
    pub silhouette_bias: f32,
    /// A prototype needs at least this many instances.
    pub min_instances: usize,
    /// Parts are drawn when a leaf is at most this many pixels (stored for the runtime).
    pub parts_leaf_px: f32,
    /// Density thinning stops making leaves smaller than this many pixels (stored for the runtime).
    pub min_leaf_px: f32,
    /// A prototype level is used when its error projects to at most this many pixels (stored for the runtime).
    pub lod_tau_px: f32,
    /// Survivors are enlarged by at most this factor (the density floor is `1 / max_boost^2`).
    pub max_boost: f32,
}

/// The most an affine fit may stretch a prototype more one way than another: a level's error and a
/// piece's thinning are judged by the largest scale, which says less the further the others are.
const MAX_STRETCH: f64 = 4.0;
/// The most an affine fit may lengthen any direction over its longest axis: bounds, level errors and
/// thinning read the axes only, and a shear reaches further than those say.
const MAX_SHEAR: f64 = 1.1;

impl PartsOptions {
    /// What an instanced plant source is grouped with: its vertices have one uv set and each
    /// placement is a 3x4 matrix.
    pub fn plant_source() -> Self {
        // A leaf seen from close by shows a looser fit than this; on real trees 2% finds as many copies as 6%.
        Self { match_uv1: false, affine: true, tolerance: 0.02, ..Self::default() }
    }
}

impl Default for PartsOptions {
    fn default() -> Self {
        Self {
            tolerance: 0.06,
            uv_tolerance: 1e-3,
            match_uv1: true,
            affine: false,
            normal_tolerance: 25f32.to_radians(),
            max_leaf_tris: 512,
            max_leaf_size_frac: 0.25,
            max_flatness: 0.35,
            silhouette_bias: 0.0,
            segment_fused: false,
            patch_angle: 35f32.to_radians(),
            patch_min_tris: 2,
            min_instances: 3,
            parts_leaf_px: 6.0,
            min_leaf_px: 1.5,
            max_boost: 2.0,
            lod_tau_px: 0.35,
        }
    }
}

/// What the grouping found (diagnostics and tests).
#[derive(Clone, Debug, Default)]
pub struct PartsStats {
    pub components: usize,
    pub leaf_like: usize,
    pub instanced: usize,
    /// Of those, the ones only an affine map takes their prototype onto.
    pub affine: usize,
    pub prototypes: usize,
    pub source_tris: usize,
    pub instanced_tris: usize,
    pub prototype_tris: usize,
    pub remainder_tris: usize,
    pub median_leaf_size: f32,
    /// Triangles of pieces that are not leaf-like (trunk, branches, large pieces).
    pub trunk_tris: usize,
    /// Leaf pieces that were cut out of a larger connected piece.
    pub patch_leaves: usize,
    /// Triangles of leaf-like pieces that matched no prototype (or whose prototype had too few instances).
    pub loose_tris: usize,
}

struct Part {
    tris: Vec<u32>,
    /// One vertex a corner of the surface (position and uv), in the order the piece itself gives them
    /// ([`canonical`]): the `i`-th of two pieces with the same key are the same corner of the same shape.
    verts: Vec<u32>,
    /// Per vertex: the mean normal of the mesh's vertices there (zero: none).
    normals: Vec<V3>,
    size: f32,
    key: u64,
    /// Mean of the vertices and their RMS distance from it.
    vcentre: V3,
    rms: f32,
}

fn find(p: &mut [u32], mut x: u32) -> u32 {
    while p[x as usize] != x {
        p[x as usize] = p[p[x as usize] as usize];
        x = p[x as usize];
    }
    x
}

fn tri_area(a: V3, b: V3, c: V3) -> f32 {
    0.5 * length(cross(sub(b, a), sub(c, a)))
}

/// Jacobi eigen decomposition of a symmetric 3x3: eigenvalues descending, matching unit vectors.
fn eigen(m: [[f64; 3]; 3]) -> ([f64; 3], [V3; 3]) {
    let mut a = m;
    let mut v = [[1.0f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        if off < 1e-18 {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-30 {
                continue;
            }
            let th = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for k in 0..3 {
                let (vkp, vkq) = (v[k][p], v[k][q]);
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&i, &j| a[j][j].total_cmp(&a[i][i]));
    (
        idx.map(|i| a[i][i]),
        idx.map(|i| [v[0][i] as f32, v[1][i] as f32, v[2][i] as f32]),
    )
}

struct Parts<'a> {
    mesh: &'a MeshInput<'a>,
    stride: usize,
}

impl Parts<'_> {
    fn pos(&self, v: u32) -> V3 {
        self.mesh.positions[v as usize]
    }
    fn tri(&self, t: u32) -> [u32; 3] {
        let i = t as usize * 3;
        [self.mesh.indices[i], self.mesh.indices[i + 1], self.mesh.indices[i + 2]]
    }
    fn material(&self, t: u32) -> u32 {
        self.mesh.tri_material.get(t as usize).copied().unwrap_or(0)
    }
    fn attr(&self, v: u32) -> &[u8] {
        &self.mesh.attributes[v as usize * self.stride..(v as usize + 1) * self.stride]
    }
}

/// Connected components by exact vertex position within one material (a leaf card on a twig
/// is its own piece, the twig another), as triangle lists (ascending triangle index).
fn components(p: &Parts) -> Vec<Vec<u32>> {
    let n_tris = (p.mesh.indices.len() / 3) as u32;
    let mut ids: HashMap<([u32; 3], u32), u32> = HashMap::new();
    let mut parent: Vec<u32> = Vec::new();
    let mut corner = vec![[0u32; 3]; n_tris as usize];
    for t in 0..n_tris {
        for (k, v) in p.tri(t).into_iter().enumerate() {
            let key = (pos_key(p.pos(v)), p.material(t));
            let next = ids.len() as u32;
            let id = *ids.entry(key).or_insert_with(|| {
                parent.push(next);
                next
            });
            corner[t as usize][k] = id;
        }
    }
    for c in &corner {
        for &o in &c[1..] {
            let (a, b) = (find(&mut parent, c[0]), find(&mut parent, o));
            if a != b {
                parent[a.max(b) as usize] = a.min(b);
            }
        }
    }
    let mut groups: HashMap<u32, Vec<u32>> = HashMap::new();
    for t in 0..n_tris {
        let r = find(&mut parent, corner[t as usize][0]);
        groups.entry(r).or_default().push(t);
    }
    let mut out: Vec<Vec<u32>> = groups.into_values().collect();
    out.sort_by_key(|g| g[0]);
    out
}

/// Splits one piece into patches of smooth surface (see [`PartsOptions::segment_fused`]).
fn split_patches(p: &Parts, tris: &[u32], o: &PartsOptions) -> Vec<Vec<u32>> {
    let normal = |t: u32| {
        let [a, b, c] = p.tri(t).map(|v| p.pos(v));
        normalize(cross(sub(b, a), sub(c, a)))
    };
    let mut by_edge: HashMap<u64, Vec<u32>> = HashMap::new();
    let mut ids: HashMap<[u32; 3], u32> = HashMap::new();
    let mut pid = |v: u32| {
        let n = ids.len() as u32;
        *ids.entry(pos_key(p.pos(v))).or_insert(n)
    };
    for (i, &t) in tris.iter().enumerate() {
        let c = p.tri(t).map(&mut pid);
        for e in 0..3 {
            by_edge.entry(edge_key(c[e], c[(e + 1) % 3])).or_default().push(i as u32);
        }
    }
    let normals: Vec<V3> = tris.iter().map(|&t| normal(t)).collect();
    let cos = o.patch_angle.cos();
    let mut label = vec![u32::MAX; tris.len()];
    let mut out: Vec<Vec<u32>> = Vec::new();
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); tris.len()];
    for tl in by_edge.values() {
        for &a in tl {
            for &b in tl {
                if a != b && dot(normals[a as usize], normals[b as usize]) >= cos {
                    adj[a as usize].push(b);
                }
            }
        }
    }
    for s in 0..tris.len() {
        if label[s] != u32::MAX {
            continue;
        }
        let id = out.len() as u32;
        let mut stack = vec![s as u32];
        label[s] = id;
        let mut members = Vec::new();
        while let Some(t) = stack.pop() {
            members.push(tris[t as usize]);
            for &n in &adj[t as usize] {
                if label[n as usize] == u32::MAX {
                    label[n as usize] = id;
                    stack.push(n);
                }
            }
        }
        members.sort_unstable();
        out.push(members);
    }
    out
}

/// The corners of a piece's surface in an order that only its uvs and connectivity decide, and a key
/// of both: a copy whose triangles are listed from another start, or in another order, gets the
/// same order and key. Corners alike in uv are told apart by their neighbours', then by those'
/// neighbours'; where the piece is alike to itself (a tube around its axis) the first listed is
/// taken, and the fit decides whether that was the right one.
fn canonical(p: &Parts, tris: &[u32], o: &PartsOptions) -> (Vec<u32>, Vec<V3>, u64) {
    let grid = |x: f32| (f64::from(x) * 4096.0).round() as i64 as u64;
    let mut slot: HashMap<([u32; 3], [u64; 4]), u32> = HashMap::new();
    let (mut verts, mut normals, mut colour): (Vec<u32>, Vec<V3>, Vec<u64>) = Default::default();
    let mut met: std::collections::HashSet<u32> = Default::default();
    let corners: Vec<[u32; 3]> = tris
        .iter()
        .map(|&t| {
            p.tri(t).map(|v| {
                let a = helio_vg_format::VertexAttr::decode(p.attr(v));
                let uv = a.as_ref().map_or([0; 4], |a| {
                    let second = if o.match_uv1 { a.uv1 } else { [0.0; 2] };
                    [grid(a.uv0[0]), grid(a.uv0[1]), grid(second[0]), grid(second[1])]
                });
                let s = *slot.entry((pos_key(p.pos(v)), uv)).or_insert_with(|| {
                    verts.push(v);
                    normals.push([0.0; 3]);
                    colour.push(uv.iter().fold(0, |h, &x| splitmix(h ^ x)));
                    verts.len() as u32 - 1
                });
                if let Some(a) = a.filter(|_| met.insert(v)) {
                    normals[s as usize] = add(normals[s as usize], a.normal);
                }
                s
            })
        })
        .collect();
    let distinct = |c: &[u64]| {
        let mut c = c.to_vec();
        c.sort_unstable();
        c.dedup();
        c.len()
    };
    let mut kinds = distinct(&colour);
    // Told apart by what is around them until nothing changes, then one of the alike is singled out.
    'pick: for _ in 0..8 {
        while kinds < verts.len() {
            let mut next: Vec<u64> = colour.iter().map(|&c| splitmix(c)).collect();
            for (c, &t) in corners.iter().zip(tris) {
                for k in 0..3 {
                    let (b, d) = (colour[c[(k + 1) % 3] as usize], colour[c[(k + 2) % 3] as usize]);
                    let around = splitmix(splitmix(b ^ u64::from(p.material(t))) ^ d.rotate_left(17));
                    next[c[k] as usize] = next[c[k] as usize].wrapping_add(around);
                }
            }
            let now = distinct(&next);
            if now <= kinds {
                break;
            }
            (colour, kinds) = (next, now);
        }
        if kinds >= verts.len() {
            break;
        }
        let mut count: HashMap<u64, u32> = HashMap::new();
        colour.iter().for_each(|&c| *count.entry(c).or_default() += 1);
        let Some(alike) = colour.iter().copied().filter(|c| count[c] > 1).min() else { break 'pick };
        let first = colour.iter().position(|&c| c == alike).unwrap();
        colour[first] = splitmix(alike ^ 0x5157);
        kinds = distinct(&colour);
    }
    let mut order: Vec<u32> = (0..verts.len() as u32).collect();
    order.sort_by_key(|&i| (colour[i as usize], i));
    let mut rank = vec![0u32; verts.len()];
    for (at, &i) in order.iter().enumerate() {
        rank[i as usize] = at as u32;
    }
    let mut shape: Vec<[u32; 4]> = corners
        .iter()
        .zip(tris)
        .map(|(c, &t)| {
            let c = c.map(|i| rank[i as usize]);
            let least = (0..3).min_by_key(|&k| c[k]).unwrap();
            [c[least], c[(least + 1) % 3], c[(least + 2) % 3], p.material(t)]
        })
        .collect();
    shape.sort_unstable();
    let key = shape.iter().flatten().fold(splitmix(verts.len() as u64), |h, &x| splitmix(h ^ u64::from(x)));
    (order.iter().map(|&i| verts[i as usize]).collect(), order.iter().map(|&i| normals[i as usize]).collect(), key)
}

fn describe(p: &Parts, tris: Vec<u32>, mesh_diameter: f32, o: &PartsOptions, flat_only: bool) -> (Part, bool) {
    let (verts, normals, key) = canonical(p, &tris, o);
    // Area, centre and covariance (exact for flat triangles).
    let mut area = 0.0f64;
    let mut c = [0.0f64; 3];
    for &t in &tris {
        let [a, b, d] = p.tri(t).map(|v| p.pos(v));
        let ar = f64::from(tri_area(a, b, d));
        area += ar;
        for k in 0..3 {
            c[k] += ar * f64::from(a[k] + b[k] + d[k]) / 3.0;
        }
    }
    let centre = if area > 0.0 { [(c[0] / area) as f32, (c[1] / area) as f32, (c[2] / area) as f32] } else { p.pos(verts[0]) };
    let mut cov = [[0.0f64; 3]; 3];
    for &t in &tris {
        let q = p.tri(t).map(|v| sub(p.pos(v), centre));
        let ar = f64::from(tri_area(p.pos(p.tri(t)[0]), p.pos(p.tri(t)[1]), p.pos(p.tri(t)[2])));
        let s = [q[0][0] + q[1][0] + q[2][0], q[0][1] + q[1][1] + q[2][1], q[0][2] + q[1][2] + q[2][2]];
        for i in 0..3 {
            for j in 0..3 {
                let sum: f32 = (0..3).map(|k| q[k][i] * q[k][j]).sum();
                cov[i][j] += ar / 12.0 * f64::from(sum + s[i] * s[j]);
            }
        }
    }
    let (_, mut axes) = eigen(cov);
    axes[2] = cross(axes[0], axes[1]);
    // Extents along the axes.
    let mut ext = [0.0f32; 3];
    for k in 0..3 {
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for &v in &verts {
            let d = dot(sub(p.pos(v), centre), axes[k]);
            lo = lo.min(d);
            hi = hi.max(d);
        }
        ext[k] = hi - lo;
    }
    let size = (area as f32).sqrt();
    let leafish = tris.len() <= o.max_leaf_tris
        && ext[0] <= o.max_leaf_size_frac * mesh_diameter
        && (ext[2] <= o.max_flatness * ext[1].max(1e-12) || (!flat_only && ext[1] <= o.max_flatness * ext[0].max(1e-12)))
        && size > 0.0;
    let vcentre = scale(verts.iter().fold([0.0; 3], |a, &v| add(a, p.pos(v))), 1.0 / verts.len() as f32);
    let rms = (verts.iter().map(|&v| dot(sub(p.pos(v), vcentre), sub(p.pos(v), vcentre))).sum::<f32>() / verts.len() as f32).sqrt();
    (Part { tris, verts, normals, size, key, vcentre, rms }, leafish)
}

/// Jacobi eigenvectors of a symmetric 4x4: the one of the largest eigenvalue.
fn top_eigenvector4(m: [[f64; 4]; 4]) -> [f64; 4] {
    let mut a = m;
    let mut v = [[0.0f64; 4]; 4];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..48 {
        let mut off = 0.0;
        for i in 0..4 {
            for j in i + 1..4 {
                off += a[i][j].abs();
            }
        }
        if off < 1e-20 {
            break;
        }
        for p in 0..4 {
            for q in p + 1..4 {
                if a[p][q].abs() < 1e-30 {
                    continue;
                }
                let th = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..4 {
                    let (akp, akq) = (a[k][p], a[k][q]);
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..4 {
                    let (apk, aqk) = (a[p][k], a[q][k]);
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for k in 0..4 {
                    let (vkp, vkq) = (v[k][p], v[k][q]);
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let best = (0..4).max_by(|&i, &j| a[i][i].total_cmp(&a[j][j])).unwrap();
    [v[0][best], v[1][best], v[2][best], v[3][best]]
}

/// A member placed on its prototype: rotation, uniform scale and translation.
#[derive(Clone, Copy)]
struct Placement {
    quat: [f32; 4],
    scale: f32,
    translation: V3,
    /// The affine map in their place, where only one fits.
    affine: Option<[[f32; 4]; 3]>,
}

impl Placement {
    const IDENTITY: Self = Self { quat: [0.0, 0.0, 0.0, 1.0], scale: 1.0, translation: [0.0; 3], affine: None };

    fn rows(&self) -> [[f32; 4]; 3] {
        self.affine.unwrap_or_else(|| {
            let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(|e| scale(quat_rotate(self.quat, e), self.scale));
            std::array::from_fn(|r| [axes[0][r], axes[1][r], axes[2][r], self.translation[r]])
        })
    }
}

/// The inverse of a 3x3 matrix.
fn inverse(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c = cofactors(m);
    let det = (0..3).map(|k| m[0][k] * c[0][k]).sum::<f64>();
    (det.abs() > 1e-300).then(|| std::array::from_fn(|r| std::array::from_fn(|k| c[k][r] / det)))
}

fn cofactors(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|r| {
        std::array::from_fn(|k| {
            let ((r1, r2), (k1, k2)) = (((r + 1) % 3, (r + 2) % 3), ((k + 1) % 3, (k + 2) % 3));
            m[r1][k1] * m[r2][k2] - m[r1][k2] * m[r2][k1]
        })
    })
}

/// The affine map that takes the leader's vertices closest to the member's, starting from the
/// similarity `from`: along directions the piece has no extent in (across a flat leaf) nothing says
/// where it goes, and it stays the similarity's.
fn affine(p: &Parts, member: &Part, leader: &Part, from: &Placement) -> Option<[[f32; 4]; 3]> {
    let start = from.rows();
    let (mut aa, mut ba) = ([[0.0f64; 3]; 3], [[0.0f64; 3]; 3]);
    for (&vm, &vl) in member.verts.iter().zip(&leader.verts) {
        let (a, b) = (sub(p.pos(vl), leader.vcentre), sub(p.pos(vm), member.vcentre));
        for r in 0..3 {
            for c in 0..3 {
                aa[r][c] += f64::from(a[r]) * f64::from(a[c]);
                ba[r][c] += f64::from(b[r]) * f64::from(a[c]);
            }
        }
    }
    let hold = 1e-3 * (aa[0][0] + aa[1][1] + aa[2][2]) / 3.0;
    for r in 0..3 {
        aa[r][r] += hold;
        for c in 0..3 {
            ba[r][c] += hold * f64::from(start[r][c]);
        }
    }
    let inv = inverse(&aa)?;
    let m: [[f64; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| ba[r][k] * inv[k][c]).sum()));
    // Its squared stretches are the eigenvalues of m^T m.
    let (stretch, _) = eigen(std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| m[k][r] * m[k][c]).sum())));
    let det = (0..3).map(|k| m[0][k] * cofactors(&m)[0][k]).sum::<f64>();
    let longest = (0..3).map(|c| (0..3).map(|k| m[k][c] * m[k][c]).sum::<f64>()).fold(0.0, f64::max);
    if det <= 0.0 || stretch[0] > stretch[2] * MAX_STRETCH * MAX_STRETCH || stretch[0] > longest * MAX_SHEAR * MAX_SHEAR {
        return None;
    }
    Some(std::array::from_fn(|r| {
        let moved: f64 = (0..3).map(|k| m[r][k] * f64::from(leader.vcentre[k])).sum();
        [m[r][0] as f32, m[r][1] as f32, m[r][2] as f32, (f64::from(member.vcentre[r]) - moved) as f32]
    }))
}

/// Whether `m` takes every vertex of the leader onto the member's, normals too, within the tolerances.
fn lands(p: &Parts, member: &Part, leader: &Part, m: &[[f32; 4]; 3], o: &PartsOptions) -> bool {
    let normals = cofactors(&std::array::from_fn(|r| std::array::from_fn(|c| f64::from(m[r][c]))));
    (0..member.verts.len()).all(|i| {
        let (vm, vl) = (member.verts[i], leader.verts[i]);
        let a = p.pos(vl);
        let predicted: V3 = std::array::from_fn(|r| m[r][0] * a[0] + m[r][1] * a[1] + m[r][2] * a[2] + m[r][3]);
        if dist(predicted, p.pos(vm)) / member.size > o.tolerance {
            return false;
        }
        let (a, b) = (member.normals[i], leader.normals[i]);
        let n: [f64; 3] = std::array::from_fn(|r| (0..3).map(|k| normals[r][k] * f64::from(b[k])).sum());
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-300);
        length(a) <= 0.5 || length(b) <= 0.5 || dot(n.map(|x| (x / l) as f32), normalize(a)) >= o.normal_tolerance.cos()
    })
}

/// Best similarity (proper rotation, uniform scale, translation) taking the leader onto the member
/// by vertex correspondence (Horn), if every vertex lands within the tolerances; else, where
/// [`PartsOptions::affine`] allows it, the best affine map.
fn fit(p: &Parts, member: &Part, leader: &Part, o: &PartsOptions) -> Option<Placement> {
    let uv_ok = |a: &[u8], b: &[u8]| -> bool {
        match (helio_vg_format::VertexAttr::decode(a), helio_vg_format::VertexAttr::decode(b)) {
            (Some(x), Some(y)) => {
                (0..2).all(|k| (x.uv0[k] - y.uv0[k]).abs() <= o.uv_tolerance && (!o.match_uv1 || (x.uv1[k] - y.uv1[k]).abs() <= o.uv_tolerance))
            }
            _ => a == b,
        }
    };
    for (&vm, &vl) in member.verts.iter().zip(&leader.verts) {
        if !uv_ok(p.attr(vm), p.attr(vl)) {
            return None;
        }
    }
    let k = member.rms / leader.rms.max(1e-20);
    // S = sum a b^T with a the leader and b the member (scaled to the leader), both centred.
    let mut s = [[0.0f64; 3]; 3];
    for (&vm, &vl) in member.verts.iter().zip(&leader.verts) {
        let a = sub(p.pos(vl), leader.vcentre);
        let b = scale(sub(p.pos(vm), member.vcentre), 1.0 / k.max(1e-20));
        for i in 0..3 {
            for j in 0..3 {
                s[i][j] += f64::from(a[i]) * f64::from(b[j]);
            }
        }
    }
    let n = [
        [s[0][0] + s[1][1] + s[2][2], s[1][2] - s[2][1], s[2][0] - s[0][2], s[0][1] - s[1][0]],
        [s[1][2] - s[2][1], s[0][0] - s[1][1] - s[2][2], s[0][1] + s[1][0], s[2][0] + s[0][2]],
        [s[2][0] - s[0][2], s[0][1] + s[1][0], -s[0][0] + s[1][1] - s[2][2], s[1][2] + s[2][1]],
        [s[0][1] - s[1][0], s[2][0] + s[0][2], s[1][2] + s[2][1], -s[0][0] - s[1][1] + s[2][2]],
    ];
    let e = top_eigenvector4(n);
    let mut q = [e[1] as f32, e[2] as f32, e[3] as f32, e[0] as f32];
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt().max(1e-20);
    q = q.map(|x| x / len);
    let translation = sub(member.vcentre, scale(quat_rotate(q, leader.vcentre), k));
    let similar = Placement { quat: q, scale: k, translation, affine: None };
    if lands(p, member, leader, &similar.rows(), o) {
        return Some(similar);
    }
    let free = o.affine.then(|| affine(p, member, leader, &similar)).flatten()?;
    lands(p, member, leader, &free, o).then_some(Placement { affine: Some(free), ..similar })
}

/// The grouping: prototypes (each the triangles of the piece that leads it, where the mesh has them), instances
/// (every member of every prototype, the leading piece included) and the triangles left in the remainder.
pub struct Grouping {
    pub protos: Vec<Vec<u32>>,
    pub instances: Vec<Instance>,
    placements: Vec<[[f32; 4]; 3]>,
    pub remainder: Vec<u32>,
    pub stats: PartsStats,
}

impl Grouping {
    /// Instance `instance`'s transform as the rows of a 3x4 matrix on column vectors: its prototype's triangles,
    /// where the mesh has them, onto the member (`scale * rotate(quat, p) + translation`, or the affine map where
    /// only that fits: [`PartsOptions::affine`]). The leading piece's is the identity. What an instanced plant source places a prototype with (`helio_clade_build`'s derived
    /// sources).
    pub fn placement(&self, instance: usize) -> [[f32; 4]; 3] {
        self.placements[instance]
    }
}

pub fn group_parts(mesh: &MeshInput, o: &PartsOptions) -> Grouping {
    let p = Parts { mesh, stride: mesh.attribute_stride };
    let n_tris = (mesh.indices.len() / 3) as u32;
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for q in mesh.positions {
        for k in 0..3 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    let diameter = length(sub(hi, lo));
    let comps = components(&p);
    let mut stats = PartsStats { components: comps.len(), source_tris: n_tris as usize, ..Default::default() };
    let mut leaves: Vec<Part> = Vec::new();
    let mut keep = vec![true; n_tris as usize];
    let mut unique_tris: Vec<u32> = Vec::new();
    for tris in comps {
        let (part, leafish) = describe(&p, tris.clone(), diameter, o, false);
        if leafish {
            leaves.push(part);
            continue;
        }
        if o.segment_fused && tris.len() > o.patch_min_tris {
            for patch in split_patches(&p, &tris, o) {
                if patch.len() < o.patch_min_tris || patch.len() == tris.len() {
                    unique_tris.extend(patch);
                    continue;
                }
                let (pp, ok) = describe(&p, patch.clone(), diameter, o, true);
                if ok {
                    stats.patch_leaves += 1;
                    leaves.push(pp);
                } else {
                    unique_tris.extend(patch);
                }
            }
        } else {
            unique_tris.extend(tris);
        }
    }
    stats.leaf_like = leaves.len();
    // Leader clustering inside each topology class.
    let mut classes: HashMap<u64, Vec<usize>> = HashMap::new();
    for (i, l) in leaves.iter().enumerate() {
        classes.entry(l.key).or_default().push(i);
    }
    let mut class_list: Vec<(u64, Vec<usize>)> = classes.into_iter().collect();
    class_list.sort_by_key(|c| c.1[0]);
    // (leader part, members with their relative rotation)
    let mut proto_members: Vec<(usize, Vec<(usize, Placement)>)> = Vec::new();
    let mut loose: Vec<usize> = Vec::new();
    for (_, members) in class_list {
        let mut leaders: Vec<(usize, Vec<(usize, Placement)>)> = Vec::new();
        for m in members {
            let mut placed = false;
            for (l, list) in leaders.iter_mut() {
                if let Some(pl) = fit(&p, &leaves[m], &leaves[*l], o) {
                    list.push((m, pl));
                    placed = true;
                    break;
                }
            }
            if !placed {
                leaders.push((m, vec![(m, Placement::IDENTITY)]));
            }
        }
        for (l, list) in leaders {
            if list.len() >= o.min_instances {
                proto_members.push((l, list));
            } else {
                loose.extend(list.into_iter().map(|x| x.0));
            }
        }
    }
    stats.trunk_tris = unique_tris.len();
    for l in &loose {
        stats.loose_tris += leaves[*l].tris.len();
        unique_tris.extend(leaves[*l].tris.iter().copied());
    }
    // Deterministic order: by leader part index.
    proto_members.sort_by_key(|x| x.0);
    let mut protos = Vec::new();
    let mut instances = Vec::new();
    let mut placements = Vec::new();
    let mut sizes: Vec<f32> = Vec::new();
    let mut centres: Vec<V3> = Vec::new();
    for (pi, (l, list)) in proto_members.iter().enumerate() {
        let leader = &leaves[*l];
        protos.push(leader.tris.clone());
        stats.prototype_tris += leader.tris.len();
        for (m, pl) in list {
            let member = &leaves[*m];
            let idx = instances.len() as u32;
            placements.push(pl.rows());
            stats.affine += usize::from(pl.affine.is_some());
            instances.push(Instance {
                proto: pi as u32,
                quat: pl.quat,
                scale: pl.scale,
                translation: pl.translation,
                rank: rank_of(idx),
                source_tris: member.tris.len() as u32,
            });
            stats.instanced_tris += member.tris.len();
            sizes.push(member.size);
            centres.push(member.vcentre);
            for &t in &member.tris {
                keep[t as usize] = false;
            }
        }
    }
    assign_ranks(&mut instances, &centres, o.silhouette_bias);
    stats.prototypes = protos.len();
    stats.instanced = instances.len();
    sizes.sort_by(f32::total_cmp);
    stats.median_leaf_size = sizes.get(sizes.len() / 2).copied().unwrap_or(0.0);
    let remainder: Vec<u32> = (0..n_tris).filter(|&t| keep[t as usize]).collect();
    stats.remainder_tris = remainder.len();
    let _ = unique_tris;
    Grouping { protos, instances, placements, remainder, stats }
}

/// Gives the instances their thinning ranks: the same set of stable hash ranks as before, handed
/// out in the order of a priority that mixes outward position (distance from the centre in
/// units of the bounds) with the hash, so low ranks, which survive thinning, sit on the outside.
fn assign_ranks(instances: &mut [Instance], centres: &[V3], bias: f32) {
    let n = instances.len();
    if n < 2 || bias <= 0.0 {
        return;
    }
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for c in centres {
        for k in 0..3 {
            lo[k] = lo[k].min(c[k]);
            hi[k] = hi[k].max(c[k]);
        }
    }
    let out: Vec<f32> = centres
        .iter()
        .map(|c| {
            (0..3)
                .map(|k| {
                    let h = ((hi[k] - lo[k]) * 0.5).max(1e-9);
                    let d = (c[k] - (hi[k] + lo[k]) * 0.5) / h;
                    d * d
                })
                .sum::<f32>()
                .sqrt()
        })
        .collect();
    let mut by_out: Vec<usize> = (0..n).collect();
    by_out.sort_by(|&a, &b| out[b].total_cmp(&out[a]));
    let mut frac_out = vec![0.0f32; n];
    for (r, &i) in by_out.iter().enumerate() {
        frac_out[i] = r as f32 / n as f32;
    }
    let bias = bias.clamp(0.0, 1.0);
    let prio: Vec<f32> = (0..n)
        .map(|i| bias * frac_out[i] + (1.0 - bias) * (instances[i].rank as f64 / 4294967296.0) as f32)
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| prio[a].total_cmp(&prio[b]).then(a.cmp(&b)));
    let mut ranks: Vec<u32> = instances.iter().map(|i| i.rank).collect();
    ranks.sort_unstable();
    for (k, &i) in order.iter().enumerate() {
        instances[i].rank = ranks[k];
    }
}

fn compact(p: &Parts, tris: &[u32]) -> (Vec<[f32; 3]>, Vec<u8>, Vec<u32>, Vec<u32>) {
    let mut slot: HashMap<u32, u32> = HashMap::new();
    let (mut pos, mut attr, mut idx, mut mat) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &t in tris {
        for v in p.tri(t) {
            let s = *slot.entry(v).or_insert_with(|| {
                pos.push(p.pos(v));
                attr.extend_from_slice(p.attr(v));
                pos.len() as u32 - 1
            });
            idx.push(s);
        }
        mat.push(p.material(t));
    }
    (pos, attr, idx, mat)
}

/// The parts blob (header, prototypes, instances, the remainder's `.vgeo`), `None` when nothing
/// groups.
pub fn build_parts(mesh: &MeshInput, opts: &BuildOptions, o: &PartsOptions) -> Result<Option<(Vec<u8>, PartsStats)>, BuildError> {
    let g = group_parts(mesh, &PartsOptions { affine: false, ..o.clone() });
    if g.instances.is_empty() {
        return Ok(None);
    }
    let p = Parts { mesh, stride: mesh.attribute_stride };
    let (rpos, rattr, ridx, rmat) = compact(&p, &g.remainder);
    let remainder_bytes = if ridx.is_empty() {
        Vec::new()
    } else {
        crate::build_vgeo(
            &MeshInput { positions: &rpos, attributes: &rattr, attribute_stride: mesh.attribute_stride, indices: &ridx, tri_material: &rmat },
            opts,
        )?
    };
    let mut out = Vec::new();
    let w32 = |o: &mut Vec<u8>, v: u32| o.extend_from_slice(&v.to_le_bytes());
    let wf = |o: &mut Vec<u8>, v: f32| o.extend_from_slice(&v.to_le_bytes());
    out.extend_from_slice(&PARTS_MAGIC);
    w32(&mut out, PARTS_VERSION);
    w32(&mut out, mesh.attribute_stride as u32);
    wf(&mut out, o.tolerance);
    wf(&mut out, g.stats.median_leaf_size);
    wf(&mut out, o.min_leaf_px);
    wf(&mut out, o.parts_leaf_px);
    wf(&mut out, o.max_boost);
    wf(&mut out, o.lod_tau_px);
    w32(&mut out, g.protos.len() as u32);
    w32(&mut out, g.instances.len() as u32);
    w32(&mut out, remainder_bytes.len() as u32);
    for tris in &g.protos {
        let (pos, attr, idx, mat) = compact(&p, tris);
        let lods = proto_lods(&pos, &idx, &mat);
        w32(&mut out, pos.len() as u32);
        w32(&mut out, lods.len() as u32);
        for q in &pos {
            for c in q {
                wf(&mut out, *c);
            }
        }
        out.extend_from_slice(&attr);
        for l in &lods {
            w32(&mut out, (l.indices.len() / 3) as u32);
            wf(&mut out, l.error);
            wf(&mut out, l.grow);
            for i in &l.indices {
                w32(&mut out, *i);
            }
            for m in &l.tri_material {
                w32(&mut out, *m);
            }
        }
    }
    for i in &g.instances {
        w32(&mut out, i.proto);
        for c in i.quat {
            wf(&mut out, c);
        }
        wf(&mut out, i.scale);
        for c in i.translation {
            wf(&mut out, c);
        }
        w32(&mut out, i.rank);
        w32(&mut out, i.source_tris);
    }
    out.extend_from_slice(&remainder_bytes);
    Ok(Some((out, g.stats)))
}

/// Levels of a prototype: halving triangle counts down to 2, material kept only when uniform.
fn proto_lods(pos: &[[f32; 3]], idx: &[u32], mat: &[u32]) -> Vec<ProtoLod> {
    let area = |ix: &[u32]| -> f32 { ix.chunks_exact(3).map(|t| tri_area(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize])).sum() };
    let a0 = area(idx);
    let mut lods = vec![ProtoLod { error: 0.0, grow: 1.0, indices: idx.to_vec(), tri_material: mat.to_vec() }];
    if mat.iter().any(|&m| m != mat[0]) {
        return lods;
    }
    let Ok(adapter) = meshopt::VertexDataAdapter::new(bytemuck::cast_slice(pos), 12, 0) else { return lods };
    let mut target = idx.len() / 3 / 2;
    while target >= 2 {
        let mut err = 0.0f32;
        let out = meshopt::simplify(idx, &adapter, target * 3, f32::MAX, meshopt::SimplifyOptions::ErrorAbsolute, Some(&mut err));
        let n = out.len() / 3;
        if n == 0 || n >= lods.last().unwrap().indices.len() / 3 {
            break;
        }
        let grow = (a0 / area(&out).max(1e-20)).sqrt().clamp(1.0, 4.0);
        lods.push(ProtoLod { error: err, grow, indices: out, tri_material: vec![mat[0]; n] });
        target /= 2;
    }
    lods
}


#[cfg(test)]
mod tests {
    use super::*;

    /// A large solid piece (a tetrahedron) and `n` copies of one small quad, each turned about z, scaled and moved.
    fn leaves(n: usize) -> (Vec<V3>, Vec<u32>) {
        let mut positions: Vec<V3> = vec![[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]];
        let mut indices: Vec<u32> = vec![0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];
        for k in 0..n {
            let (s, c) = (0.7 * k as f32).sin_cos();
            let size = 0.2 + 0.02 * k as f32;
            let base = positions.len() as u32;
            for (x, y) in [(0.0, 0.0), (1.0, 0.0), (1.0, 0.6), (0.0, 0.6)] {
                positions.push([5.0 + k as f32 + size * (c * x - s * y), size * (s * x + c * y), 0.3 * k as f32]);
            }
            indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        (positions, indices)
    }

    #[test]
    fn a_stretched_leaf_and_one_with_its_own_second_uv_are_copies_for_a_plant_source_only() {
        let (mut positions, indices) = leaves(5);
        // The third leaf twice as wide along x as it is long.
        let x = positions[12][0];
        for p in &mut positions[12..16] {
            p[0] = x + (p[0] - x) * 2.0;
        }
        let attributes: Vec<u8> = (0..positions.len())
            .flat_map(|v| helio_vg_format::VertexAttr { normal: [0.0; 3], tangent: [1.0, 0.0, 0.0], bitangent_sign: 1.0, uv0: [0.25; 2], uv1: [(v / 4) as f32 / 16.0; 2] }.encode())
            .collect();
        let mesh = MeshInput { positions: &positions, attributes: &attributes, attribute_stride: helio_vg_format::ATTR_STRIDE as usize, indices: &indices, tri_material: &[] };
        assert_eq!(group_parts(&mesh, &PartsOptions::default()).instances.len(), 0);
        let g = group_parts(&mesh, &PartsOptions::plant_source());
        assert_eq!((g.protos.len(), g.instances.len(), g.stats.affine), (1, 5, 1), "{:?}", g.stats);
        for k in 0..5 {
            let m = g.placement(k);
            for corner in 0..4 {
                let (leader, member) = (positions[4 + corner], positions[4 + 4 * k + corner]);
                let placed: V3 = std::array::from_fn(|r| m[r][0] * leader[0] + m[r][1] * leader[1] + m[r][2] * leader[2] + m[r][3]);
                assert!(dist(placed, member) < 2e-3, "leaf {k} corner {corner}: {placed:?} for {member:?}");
            }
        }
    }

    #[test]
    fn a_placement_takes_its_prototype_onto_the_member() {
        let n = 5;
        let (positions, indices) = leaves(n);
        // No normals (zero records): the fit compares positions and uvs only.
        let attributes = vec![0u8; positions.len() * helio_vg_format::ATTR_STRIDE as usize];
        let mesh = MeshInput { positions: &positions, attributes: &attributes, attribute_stride: helio_vg_format::ATTR_STRIDE as usize, indices: &indices, tri_material: &[] };
        let g = group_parts(&mesh, &PartsOptions::default());
        assert_eq!((g.protos.len(), g.instances.len(), g.remainder.len()), (1, n, 4), "{:?}", g.stats);
        assert_eq!(g.protos[0], vec![4, 5], "the first leaf leads");
        assert_eq!(g.placement(0), [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]);
        // Every triangle is the remainder's or stands behind one member.
        assert_eq!(g.instances.len() * g.protos[0].len() + g.remainder.len(), indices.len() / 3);
        for k in 0..n {
            let m = g.placement(k);
            for corner in 0..4 {
                let (leader, member) = (positions[4 + corner], positions[4 + 4 * k + corner]);
                let placed: V3 = std::array::from_fn(|r| m[r][0] * leader[0] + m[r][1] * leader[1] + m[r][2] * leader[2] + m[r][3]);
                assert!(dist(placed, member) < 1e-3, "leaf {k} corner {corner}: {placed:?} for {member:?}");
            }
        }
    }
}
