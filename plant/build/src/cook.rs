//! The cook's level chains (`docs/public/docs/engine-dev/geometry/clade.md`, cook stage 6, as revised in "As built").
//!
//! Every level is real geometry. Every prototype of a plant (a mesh of the instanced source,
//! [`crate::source::Shape::Pieces`]: a leaf, a spray, a twig, a branch, the trunk) gets its
//! geometry levels ([`crate::levels::build_levels`]: simplified by halves, then by vertex
//! clustering where topology stops the simplifier), each with its object-space error. Foliage
//! levels are drawn grown back to L0's one-sided area about the piece's centre; bark tubes are
//! drawn widened back to L0's area along their normals (a tube's radius grows, its length and
//! axis stay where they were authored).
//!
//! [`split_pieces`] first splits bark prototypes into their connected pieces: a scanned or
//! generated branch is a few dozen separate twig tubes, and each becomes a piece with its own
//! level and thinning, so a sub-pixel twig no longer rides on its branch's level.
//!
//! [`choose`] takes, per placement, the cheapest level (fewest triangles) whose error projects
//! under `pixel_error` pixels, the CPU twin of the GPU cull's level rule. Below `min_part_px` a
//! foliage piece is thinned by its stable rank and the survivors are enlarged so the expected
//! covered area is kept (plan section 3.5, L3); below `min_twig_px` of width a short bark tube is
//! thinned the same way and the survivors are widened so the expected covered area is kept. With
//! a frame index the rank is rotated every frame (a golden-ratio rotation), so each piece is drawn
//! in its density's share of the frames and the temporal pass resolves the full set
//! (stochastic, temporally accumulated thinning); without one the survivors are the same every
//! frame. Flat cards are not a level: close range is real geometry, and the impostor tier takes
//! the plant over past the hand-over ("As built", M1).

use crate::acceptance::Acceptance;
use crate::fidelity::{Camera, Material, Placement, Plant, Proto, Vertex, V3};
use crate::picture::{Cut, Cutout, Reference};
use crate::piece::{forms, Form};
use crate::report::{CookReport, LevelReport, PieceKind, PieceReport, Verdict};
use rayon::prelude::*;

/// One level of a prototype.
#[derive(Clone, Debug)]
pub struct Rep {
    pub proto: Proto,
    /// Prototype units: the smallest pixel the level is the same picture at as level 0, times the
    /// pixel error levels are chosen under ([`crate::picture`]).
    pub error: f32,
    /// Enlargement about the prototype's centre when drawn (foliage).
    pub grow: f32,
    /// Radius multiplier of a bark tube when drawn (L0's area restored along the normals).
    pub widen: f32,
}

/// A prototype's shape, as the level choice and thinning read it.
#[derive(Clone, Copy, Debug, Default)]
pub struct PieceShape {
    /// Bounding sphere (centre, radius), prototype units.
    pub centre: V3,
    pub radius: f32,
    /// For a bark tube (one connected piece much longer than wide): its mean radius, from its
    /// lateral area and its length along the principal axis; 0 for anything else.
    pub tube_radius: f32,
    /// For a tube: how far its surface moves along its normals to widen it by a factor `w` is
    /// `offset_radius x (w - 1)`. Measured: L0's area over the rate its area grows as it is moved
    /// along its normals, the radius of its rings (a three-sided twig's rings reach 1.21 times
    /// further than its area radius, so an offset of `tube_radius x (w - 1)` drew a twig widened 8
    /// times 15% too narrow). Derived from L0, not stored.
    pub offset_radius: f32,
    /// For an elongated foliage piece (a needle, a grass blade, crossed ribbons: at least six
    /// times longer than its mean width): its principal axis. A thinned survivor is widened across
    /// it, not lengthened (its covered area is length times width).
    pub needle_axis: Option<V3>,
}

pub struct Cooked {
    pub chains: Vec<Vec<Rep>>,
    pub shapes: Vec<PieceShape>,
    pub materials: Vec<Material>,
    /// What the cook chose for the plant ([`crate::plant_tuning`]).
    pub plant: helio_clade_format::thinning::PlantTuning,
}

fn bounds(p: &Proto) -> (V3, f32) {
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for v in &p.verts {
        for i in 0..3 {
            lo[i] = lo[i].min(v.p[i]);
            hi[i] = hi[i].max(v.p[i]);
        }
    }
    let c = [
        (lo[0] + hi[0]) * 0.5,
        (lo[1] + hi[1]) * 0.5,
        (lo[2] + hi[2]) * 0.5,
    ];
    (
        c,
        ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt() * 0.5,
    )
}

fn area(p: &Proto, tris: &[[u32; 3]]) -> f32 {
    tris.iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| p.verts[i as usize].p);
            let (u, v) = (
                [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
                [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
            );
            let n = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt()
        })
        .sum()
}

fn principal_length(p: &Proto) -> f32 {
    principal_axis(p).1
}

/// The prototype's principal axis (power iteration on the vertex covariance) and its length along it.
pub fn principal_axis(p: &Proto) -> (V3, f32) {
    let n = p.verts.len().max(1) as f32;
    let mean: V3 = std::array::from_fn(|k| p.verts.iter().map(|v| v.p[k]).sum::<f32>() / n);
    let mut cov = [[0f32; 3]; 3];
    for v in &p.verts {
        let d: V3 = std::array::from_fn(|k| v.p[k] - mean[k]);
        for (r, row) in cov.iter_mut().enumerate() {
            for (c, x) in row.iter_mut().enumerate() {
                *x += d[r] * d[c];
            }
        }
    }
    let mut axis = [0.577f32, 0.577, 0.577];
    for _ in 0..32 {
        let next: V3 = std::array::from_fn(|r| {
            cov[r][0] * axis[0] + cov[r][1] * axis[1] + cov[r][2] * axis[2]
        });
        let l = (next[0] * next[0] + next[1] * next[1] + next[2] * next[2]).sqrt();
        if l <= 1e-30 {
            break;
        }
        axis = next.map(|x| x / l);
    }
    let proj = p
        .verts
        .iter()
        .map(|v| v.p[0] * axis[0] + v.p[1] * axis[1] + v.p[2] * axis[2]);
    let (lo, hi) = proj.fold((f32::MAX, f32::MIN), |(lo, hi), x| (lo.min(x), hi.max(x)));
    (axis, (hi - lo).max(0.0))
}

/// A foliage piece's axis when it is elongated (length along its principal axis at least six times its
/// mean width, the one-sided area over the length; crossed ribbons count both ribbons' area).
fn needle_axis(p: &Proto) -> Option<V3> {
    if p.tris.is_empty() {
        return None;
    }
    let (axis, len) = principal_axis(p);
    let width = area(p, &p.tris) / len.max(1e-9);
    (len >= 6.0 * width).then_some(axis)
}

/// A tube's offset radius ([`PieceShape::offset_radius`]): L0's area over d(area)/d(offset) along
/// its normals (a ring of radius R grows its perimeter by P / R per unit of offset); 0 for no tube,
/// infinite for a piece that does not grow.
fn offset_radius(p: &Proto, tube: f32) -> f32 {
    if tube <= 0.0 {
        return 0.0;
    }
    let eps = tube * 1e-2;
    let (a0, a1) = (area(p, &p.tris), area(&widened(p, eps), &p.tris));
    if a1 > a0 {
        a0 * eps / (a1 - a0)
    } else if (a0 - a1) * tube * MAX_OFFSET_RATIO > a0 * eps {
        tube // a tube whose normals point inward
    } else {
        f32::INFINITY
    }
}

/// A piece whose offset radius would be more than this many times its area radius does not close around an
/// axis: it is a strip of bark. Moved along its normals a strip gets no wider, only elsewhere, and a flat
/// one's offset radius is a division by nothing (measured on a real tree: 147 000 times the area radius).
const MAX_OFFSET_RATIO: f32 = 2.0;

/// A bark prototype's tube radius (0 when it is not a tube: not one connected piece, not at least four
/// times longer than wide, or open like a strip: [`MAX_OFFSET_RATIO`]).
fn tube_radius(p: &Proto) -> f32 {
    if p.tris.is_empty() || components(p).len() != 1 {
        return 0.0;
    }
    let len = principal_length(p);
    let r = area(p, &p.tris) / (2.0 * std::f32::consts::PI * len.max(1e-9));
    if len >= 8.0 * r && offset_radius(p, r) <= MAX_OFFSET_RATIO * r {
        r
    } else {
        0.0
    }
}

/// How the cook builds level chains.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CookOptions {
    /// Keep only levels whose drawn coverage clears these bounds ([`crate::acceptance`]); `None`:
    /// every simplified level is kept (the cook before revision 2, for studies).
    pub acceptance: Option<Acceptance>,
    /// Choose the plant's twig cap, thinning size, exponents and twig width ([`crate::plant_tuning::solve`]); off:
    /// [`PlantTuning::NONE`](helio_clade_format::thinning::PlantTuning::NONE).
    pub tune_plant: bool,
}

impl CookOptions {
    pub const DEFAULT: Self = Self {
        acceptance: Some(Acceptance::DEFAULT),
        tune_plant: true,
    };
}

/// Cooks every prototype of `plant` into its geometry levels with [`CookOptions::DEFAULT`].
/// `foliage[m]` says whether material `m` is foliage: a prototype with foliage is drawn grown
/// back to its area (leaves shrink inward as they are simplified); a bark tube is drawn widened
/// back to its area along its normals; other solid pieces are drawn as simplified (growing a
/// branch about its centre moves it).
pub fn cook(plant: &Plant, foliage: &[bool]) -> Cooked {
    cook_with(plant, foliage, &CookOptions::DEFAULT)
}

/// [`cook`] with explicit options.
pub fn cook_with(plant: &Plant, foliage: &[bool], opts: &CookOptions) -> Cooked {
    let masks = Cutout::of(&plant.materials);
    let results: Vec<(Vec<Rep>, PieceShape)> = plant
        .protos
        .par_iter()
        .map(|p| {
            let leaf = |m: &u32| foliage.get(*m as usize).copied().unwrap_or(false);
            cook_piece(
                p,
                p.tri_material.iter().any(leaf),
                p.tri_material.iter().all(leaf),
                opts,
                &masks,
            )
        })
        .collect();
    let (chains, shapes) = results.into_iter().unzip();
    let mut cooked = Cooked {
        chains,
        shapes,
        materials: plant.materials.clone(),
        plant: helio_clade_format::thinning::PlantTuning::NONE,
    };
    if opts.tune_plant {
        cooked.plant = crate::plant_tuning::solve(plant, &cooked, &roles(plant, foliage));
    }
    cooked
}

/// The piece's thinnest visible dimension, what the acceptance raster must resolve: a tube's
/// diameter, else the one-sided area over the length along the principal axis (a needle's or a
/// leaf's mean width; a solid lump's is a fraction of its size, which errs fine).
pub fn thinnest(p: &Proto, tube: f32) -> f32 {
    if tube > 0.0 {
        return 2.0 * tube;
    }
    let len = principal_length(p).max(1e-9);
    (area(p, &p.tris) / len).min(len)
}

/// The prototype-space transform a level is drawn with when grown by `k` about the piece's
/// centre: uniformly, or across the needle axis only (`across`, the area goes into the width).
fn grow_affine(shape: &PieceShape, k: f32, across: bool) -> [[f32; 4]; 3] {
    let c = shape.centre;
    let g: [[f32; 3]; 3] = match shape.needle_axis.filter(|_| across) {
        // G = I + (k - 1)(I - a a^T)
        Some(a) => std::array::from_fn(|r| {
            std::array::from_fn(|q| if r == q { k } else { 0.0 } - (k - 1.0) * a[r] * a[q])
        }),
        None => std::array::from_fn(|r| std::array::from_fn(|q| if r == q { k } else { 0.0 })),
    };
    // p' = c + G (p - c) = G p + (c - G c)
    std::array::from_fn(|r| {
        let gc = g[r][0] * c[0] + g[r][1] * c[1] + g[r][2] * c[2];
        [g[r][0], g[r][1], g[r][2], c[r] - gc]
    })
}

/// A level's vertex positions as drawn (prototype space): a tube widened along its normals, a
/// needle grown across its axis (its growth is the square root of an area ratio, all of it into
/// the width), other foliage grown about its centre.
pub fn drawn_positions(p: &Proto, shape: &PieceShape, rep_grow: f32, rep_widen: f32) -> Vec<V3> {
    if shape.tube_radius > 0.0 && rep_widen != 1.0 {
        return widened(p, shape.offset_radius * (rep_widen - 1.0))
            .verts
            .iter()
            .map(|v| v.p)
            .collect();
    }
    if rep_grow == 1.0 {
        return p.verts.iter().map(|v| v.p).collect();
    }
    let m = match shape.needle_axis {
        Some(_) => grow_affine(shape, rep_grow * rep_grow, true),
        None => grow_affine(shape, rep_grow, false),
    };
    p.verts
        .iter()
        .map(|v| {
            std::array::from_fn(|r| {
                m[r][0] * v.p[0] + m[r][1] * v.p[1] + m[r][2] * v.p[2] + m[r][3]
            })
        })
        .collect()
}

/// One piece's level chain and shape (`leafy`: it holds foliage, `sheet`: nothing else). With an
/// acceptance, a level is kept where its drawn coverage passes, from the pixel size on that it does
/// ([`crate::picture`]), when no coarser one passes from as near.
fn cook_piece(
    p: &Proto,
    leafy: bool,
    sheet: bool,
    opts: &CookOptions,
    masks: &[Option<Cutout>],
) -> (Vec<Rep>, PieceShape) {
    let (chain, shape, _) = cook_piece_reported(p, leafy, sheet, opts, masks);
    (chain, shape)
}

/// [`cook_piece`], with every level built and the verdict on it ([`crate::report`]).
fn cook_piece_reported(
    p: &Proto,
    leafy: bool,
    sheet: bool,
    opts: &CookOptions,
    masks: &[Option<Cutout>],
) -> (Vec<Rep>, PieceShape, Vec<LevelReport>) {
    let (centre, radius) = bounds(p);
    let tube = if leafy { 0.0 } else { tube_radius(p) };
    let shape = PieceShape {
        centre,
        radius,
        tube_radius: tube,
        offset_radius: offset_radius(p, tube),
        needle_axis: if leafy { needle_axis(p) } else { None },
    };
    let mut chain = vec![Rep {
        proto: p.clone(),
        error: 0.0,
        grow: 1.0,
        widen: 1.0,
    }];
    let mut report = vec![LevelReport {
        triangles: p.tris.len() as u32,
        error: 0.0,
        grow: 1.0,
        widen: 1.0,
        verdict: Verdict::Authored,
    }];
    let mut forms = forms(p, &shape, leafy, leafy && sheet);
    if leafy
        && p.tri_material
            .iter()
            .any(|&m| masks.get(m as usize).is_some_and(Option::is_some))
    {
        // A form was grown to the piece's area; what is seen is what the cut-out leaves of each.
        let kept = Cut { form: p, masks }.kept();
        for f in &mut forms {
            let verts: Vec<Vertex> = p.verts.iter().chain(&f.own).copied().collect();
            let own = Cut {
                form: &Proto {
                    verts,
                    tris: f.tris.clone(),
                    tri_material: f.tri_material.clone(),
                },
                masks,
            }
            .kept();
            let by = (kept / own.max(1e-3)).sqrt().clamp(0.5, 2.0);
            f.grow *= by;
            f.moved = f.moved.max((f.grow - 1.0).abs() * radius);
        }
    }
    let picture = opts
        .acceptance
        .and_then(|_| Reference::of_piece(p, thinnest(p, tube), masks));
    // Every form judged on its picture: its error, and the verdict.
    let judge = |f: &Form| -> (f32, Verdict) {
        match (opts.acceptance, &picture) {
            (Some(a), _) if a.max_grow > 0.0 && f.grow > a.max_grow => {
                (f.moved, Verdict::RefusedGrow { max: a.max_grow })
            }
            // A form that moved nothing is the piece itself, wherever it is chosen.
            _ if f.moved <= 0.0 => (0.0, Verdict::Exact),
            (Some(a), Some(picture)) => {
                let verts: Vec<Vertex> = p.verts.iter().chain(&f.own).copied().collect();
                let form = Proto {
                    verts,
                    tris: f.tris.clone(),
                    tri_material: f.tri_material.clone(),
                };
                let drawn = drawn_positions(&form, &shape, f.grow, f.widen);
                let drawn = Proto {
                    verts: form
                        .verts
                        .iter()
                        .zip(drawn)
                        .map(|(v, p)| Vertex { p, ..*v })
                        .collect(),
                    ..form
                };
                match picture.nearest(
                    &Cut {
                        form: &drawn,
                        masks,
                    },
                    |c| c.accepted(&a),
                ) {
                    // Passing at the smallest pixel measured, it passes nearer too as far as its surface moved
                    // by less than the pixel error there.
                    (Some(at), _) if Some(at.pixel) == picture.finest() => (
                        (a.pixel_error * at.pixel).min(f.moved),
                        Verdict::Accepted(at.coverage),
                    ),
                    (Some(at), _) => (a.pixel_error * at.pixel, Verdict::Accepted(at.coverage)),
                    (None, last) => (
                        f.moved,
                        Verdict::Refused(last.map_or_else(Default::default, |at| at.coverage)),
                    ),
                }
            }
            // A study without acceptance, or a piece with no picture: the simplifier's word.
            _ => (f.moved, Verdict::Unmeasured),
        }
    };
    if opts.acceptance.is_none() {
        // Only the simplifier's own levels have an error without a picture.
        forms.retain(|f| f.own.is_empty());
    }
    let mut judged: Vec<(Form, f32, Verdict)> = forms
        .into_iter()
        .map(|f| {
            let (error, verdict) = judge(&f);
            (f, error, verdict)
        })
        .collect();
    judged.sort_by(|a, b| {
        b.0.tris
            .len()
            .cmp(&a.0.tris.len())
            .then(b.1.total_cmp(&a.1))
    });
    // Of the forms that passed, the ones no form of as few triangles matches from as near.
    let mut nearest = f32::INFINITY;
    let mut worth: Vec<bool> = judged
        .iter()
        .rev()
        .map(|(_, error, verdict)| {
            let keep = !verdict.kept() || opts.acceptance.is_none() || *error < nearest;
            if verdict.kept() {
                nearest = nearest.min(*error);
            }
            keep
        })
        .collect();
    worth.reverse();
    let mut verts = p.verts.clone();
    for ((form, error, verdict), _) in judged.into_iter().zip(worth).filter(|(_, worth)| *worth) {
        report.push(LevelReport {
            triangles: form.tris.len() as u32,
            error,
            grow: form.grow,
            widen: form.widen,
            verdict,
        });
        if verdict.kept() {
            // Its own vertices go after every other level's: a piece's levels share one array.
            let by = (verts.len() - p.verts.len()) as u32;
            let first = p.verts.len() as u32;
            let tris = form
                .tris
                .iter()
                .map(|t| t.map(|i| if i < first { i } else { i + by }))
                .collect();
            verts.extend_from_slice(&form.own);
            chain.push(Rep {
                proto: Proto {
                    verts: Vec::new(),
                    tris,
                    tri_material: form.tri_material,
                },
                error,
                grow: form.grow,
                widen: form.widen,
            });
        }
    }
    for rep in &mut chain {
        rep.proto.verts.clone_from(&verts);
    }
    (chain, shape, report)
}

/// A piece's [`PieceKind`]: what its shape and its materials make it.
fn piece_kind(p: &Proto, shape: &PieceShape, foliage: &[bool]) -> PieceKind {
    let leaf = |m: &u32| foliage.get(*m as usize).copied().unwrap_or(false);
    match (
        p.tri_material.iter().any(leaf),
        p.tri_material.iter().all(leaf),
    ) {
        (true, false) => PieceKind::Mixed,
        (true, true) if shape.needle_axis.is_some() => PieceKind::Needle,
        (true, true) => PieceKind::Leaf,
        _ if shape.tube_radius > 0.0 => PieceKind::Tube,
        _ => PieceKind::Solid,
    }
}

/// What a `.clade` must be cooked again for: a change here makes every stored one stale.
/// 2: levels accepted by rendered coverage ([`crate::acceptance`]). 3: the plant's twig cap, thinning size
/// and enlargement exponents chosen at cook ([`crate::plant_tuning`]). 4: the exponents solved on the mean of
/// each view's coverage ratio, not the summed pixels; a mesh of bark and leaves split by role into its
/// pieces (alder_C). 5: the composed form made from the plant holds the hierarchy above the pieces
/// (a prototype's merge levels, the plant proxy, placement bounds and errors, the mean look:
/// [`crate::coarse`]). 6: a merged level's covered area corrected by measurement.
/// 7: levels made for the picture and allowed from the pixel size they pass at ([`crate::picture`]):
/// outlines of leaves and tubes around curves in the pieces' chains ([`crate::piece`], vertices of
/// their own after the piece's), merged levels gathered from the full prototype ([`crate::anatomy`]).
/// 8: the pieces' levels end where a prototype's merged ones begin.
/// 9: bark of a merged level stays where it grows ([`crate::coarse::MAX_BARK_MOVE`]).
/// 10: the plant's twig width chosen at cook where the setting's fails a 25% view.
/// 11: a strip of bark that does not close around an axis is no tube.
/// 12: an exponent the tuning views cannot measure stays 1.
/// 13: a leaf's levels are grown to and judged on what its cut-out leaves of it, where the source
/// holds its opacity; a merged level and the proxy cover as the cut-out plant does.
pub const COOK_REVISION: u32 = 13;

/// The cook options' hash stored in a `.clade`: the stored file is always cooked with
/// [`CookOptions::DEFAULT`] (a change of the defaults bumps [`COOK_REVISION`]); thinning and the
/// level choice are draw-time settings.
pub const OPTIONS_HASH: u64 = 0;

fn mesh_proto(m: &helio_clade_format::source::SourceMesh) -> Proto {
    Proto {
        verts: m
            .vertices
            .iter()
            .map(|v| Vertex {
                p: v.position,
                n: v.normal,
                uv: v.uv,
            })
            .collect(),
        tris: m.triangles.clone(),
        tri_material: m.triangle_material.clone(),
    }
}

/// Cooks an instanced source into its Clade (`helio_clade_format::cooked`): bark meshes
/// split into their connected pieces (each piece placed where its mesh was, in the mesh's place in
/// the prototype), then every mesh's level chain. `source_hash` is the source file's
/// [`helio_clade_format::fnv1a64`]. Deterministic: the same source gives the same file.
pub fn cook_asset(
    src: &helio_clade_format::source::PlantSource,
    source_hash: u64,
) -> helio_clade_format::cooked::Clade {
    cook_asset_with(src, source_hash, &CookOptions::DEFAULT)
}

/// [`cook_asset`] with explicit options (studies; the stored file is always cooked with
/// [`CookOptions::DEFAULT`], whose hash is [`OPTIONS_HASH`]).
pub fn cook_asset_with(
    src: &helio_clade_format::source::PlantSource,
    source_hash: u64,
    opts: &CookOptions,
) -> helio_clade_format::cooked::Clade {
    cook_asset_reported(src, source_hash, opts).0
}

/// [`cook_asset_with`], and what it decided for each piece: every level built, the refused ones
/// with the numbers that refused them ([`crate::report`]). The plant is the same.
pub fn cook_asset_reported(
    src: &helio_clade_format::source::PlantSource,
    source_hash: u64,
    opts: &CookOptions,
) -> (helio_clade_format::cooked::Clade, CookReport) {
    // Every level, the tuning included, is measured with what the leaves' cut-outs leave of them.
    let materials = crate::source::from_mesh::gate_materials(&src.materials);
    use helio_clade_format::cooked::{Clade, CookedLevel, CookedMesh};
    use helio_clade_format::source::{MaterialRole, Piece, Prototype, SourceVertex};
    let foliage: Vec<bool> = src
        .materials
        .iter()
        .map(|m| m.role == MaterialRole::Foliage)
        .collect();
    let is_leafy = |p: &Proto| {
        p.tri_material
            .iter()
            .any(|&m| foliage.get(m as usize).copied().unwrap_or(false))
    };
    let masks = Cutout::of(&materials);
    // Source mesh -> the meshes it becomes.
    let mut pieces: Vec<Proto> = Vec::new();
    let mut map: Vec<Vec<u32>> = Vec::with_capacity(src.meshes.len());
    for m in &src.meshes {
        let p = mesh_proto(m);
        let solid = p
            .tri_material
            .iter()
            .any(|&m| !foliage.get(m as usize).copied().unwrap_or(false));
        // A foliage mesh stays whole (a leaf of several parts is one piece). A mesh holding both bark
        // and leaves (a branch authored with its leaves, alder_C) is split by role first: its bark into
        // connected pieces (tubes), its leaves into connected pieces (a leaf each), so each leaf is
        // thinned and each twig widened as if they had been authored apart.
        let parts = if !is_leafy(&p) {
            components(&p)
        } else if solid {
            split_by_role(&p, &foliage)
        } else {
            vec![]
        };
        if parts.len() <= 1 {
            pieces.push(p);
            map.push(vec![pieces.len() as u32 - 1]);
        } else {
            map.push(
                parts
                    .iter()
                    .map(|c| {
                        pieces.push(sub_proto(&p, c));
                        pieces.len() as u32 - 1
                    })
                    .collect(),
            );
        }
    }
    let cooked: Vec<(Vec<Rep>, PieceShape, Vec<LevelReport>)> = pieces
        .par_iter()
        .map(|p| {
            cook_piece_reported(
                p,
                is_leafy(p),
                p.tri_material
                    .iter()
                    .all(|&m| foliage.get(m as usize).copied().unwrap_or(false)),
                opts,
                &masks,
            )
        })
        .collect();
    let mut source_mesh = vec![0u32; pieces.len()];
    for (m, ids) in map.iter().enumerate() {
        for &id in ids {
            source_mesh[id as usize] = m as u32;
        }
    }
    let mut report = CookReport::default();
    let meshes = pieces
        .iter()
        .zip(cooked)
        .enumerate()
        .map(|(i, (p, (chain, shape, levels)))| {
            report.pieces.push(PieceReport {
                source_mesh: source_mesh[i],
                kind: piece_kind(p, &shape, &foliage),
                levels,
            });
            CookedMesh {
                // The piece's own vertices, then the ones its coarser levels brought.
                vertices: chain[0]
                    .proto
                    .verts
                    .iter()
                    .map(|v| SourceVertex {
                        position: v.p,
                        normal: v.n,
                        uv: v.uv,
                    })
                    .collect(),
                centre: shape.centre,
                radius: shape.radius,
                tube_radius: shape.tube_radius,
                levels: chain
                    .into_iter()
                    .map(|r| CookedLevel {
                        triangles: r.proto.tris,
                        triangle_material: r.proto.tri_material,
                        error: r.error,
                        grow: r.grow,
                        widen: r.widen,
                    })
                    .collect(),
            }
        })
        .collect();
    let prototypes = src
        .prototypes
        .iter()
        .map(|pr| Prototype {
            pieces: pr
                .pieces
                .iter()
                .flat_map(|pc| {
                    map[pc.mesh as usize].iter().map(move |&mesh| Piece {
                        mesh,
                        transform: pc.transform,
                    })
                })
                .collect(),
        })
        .collect();
    let mut plant = Clade {
        cook_revision: COOK_REVISION,
        source_hash,
        options_hash: OPTIONS_HASH,
        tuning: helio_clade_format::thinning::PlantTuning::NONE,
        materials: src.materials.clone(),
        meshes,
        prototypes,
        placements: src.placements.clone(),
    };
    if opts.tune_plant {
        // Every comparison draws both sides with the same materials.
        let (pieces, cooked) = from_asset(&plant, materials);
        plant.tuning = crate::plant_tuning::solve(&pieces, &cooked, &roles(&pieces, &foliage));
    }
    (plant, report)
}

/// What the edit layer did to a cook that is not in the plant itself.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LayerNotes {
    /// Edits that found no placement (shown by the editor, never dropped silently).
    pub orphans: Vec<crate::layer::Edit>,
    /// Material overrides naming a material the source does not have.
    pub unknown_materials: Vec<u32>,
}

/// [`cook_asset_reported`] over the plant's edit layer (`<name>.plantedit`, [`crate::layer`]): the placement
/// edits and material overrides applied to the source first, the tuning overrides over the cook's own choice
/// after, and the layer's [`cook_hash`](crate::layer::Layer::cook_hash) folded into the stored options hash
/// (so a changed layer is a different cook, and the report's stamp follows). A layer that changes nothing the
/// cook builds gives exactly [`cook_asset_reported`]'s plant, byte for byte.
pub fn cook_layered(
    src: &helio_clade_format::source::PlantSource,
    source_hash: u64,
    layer: &crate::layer::Layer,
    opts: &CookOptions,
) -> (helio_clade_format::cooked::Clade, CookReport, LayerNotes) {
    let applied = layer.apply_to_source(src);
    let (mut plant, report) = cook_asset_reported(&applied.source, source_hash, opts);
    plant.options_hash = OPTIONS_HASH ^ layer.cook_hash();
    plant.tuning = layer.overrides.apply(plant.tuning);
    (
        plant,
        report,
        LayerNotes {
            orphans: applied.orphans,
            unknown_materials: applied.unknown_materials,
        },
    )
}

/// A Clade as the CPU twin's plant of pieces (every mesh placed once per placement and piece,
/// in that order: a piece's rank is its index here) with its chains, drawn with `materials`.
pub fn from_asset(
    plant: &helio_clade_format::cooked::Clade,
    materials: Vec<Material>,
) -> (Plant, Cooked) {
    let protos: Vec<Proto> = plant
        .meshes
        .iter()
        .map(|m| Proto {
            verts: m
                .vertices
                .iter()
                .map(|v| Vertex {
                    p: v.position,
                    n: v.normal,
                    uv: v.uv,
                })
                .collect(),
            ..Proto::default()
        })
        .collect();
    let chains = plant
        .meshes
        .iter()
        .zip(&protos)
        .map(|(m, p)| {
            m.levels
                .iter()
                .map(|l| Rep {
                    proto: Proto {
                        verts: p.verts.clone(),
                        tris: l.triangles.clone(),
                        tri_material: l.triangle_material.clone(),
                    },
                    error: l.error,
                    grow: l.grow,
                    widen: l.widen,
                })
                .collect()
        })
        .collect();
    let shapes = (0..plant.meshes.len())
        .map(|i| shape_of(plant, i))
        .collect();
    let pieces = Plant {
        protos: plant
            .meshes
            .iter()
            .zip(protos)
            .map(|(m, p)| Proto {
                tris: m.levels[0].triangles.clone(),
                tri_material: m.levels[0].triangle_material.clone(),
                ..p
            })
            .collect(),
        placements: plant
            .placements
            .iter()
            .flat_map(|pl| {
                plant.prototypes[pl.prototype as usize]
                    .pieces
                    .iter()
                    .map(move |pc| Placement {
                        proto: pc.mesh,
                        m: crate::source::compose(&pl.transform, &pc.transform),
                    })
            })
            .collect(),
        materials: materials.clone(),
    };
    (
        pieces,
        Cooked {
            chains,
            shapes,
            materials,
            plant: plant.tuning,
        },
    )
}

/// The shape of a cooked plant's mesh `mesh` as the level choice reads it (its offset radius and
/// needle axis derived from level 0, as the cook derived them).
pub fn shape_of(plant: &helio_clade_format::cooked::Clade, mesh: usize) -> PieceShape {
    let m = &plant.meshes[mesh];
    let leafy = m.levels[0].triangle_material.iter().any(|&k| {
        plant
            .materials
            .get(k as usize)
            .is_some_and(|mat| mat.role == helio_clade_format::source::MaterialRole::Foliage)
    });
    let l0 = cooked_l0(m);
    PieceShape {
        centre: m.centre,
        radius: m.radius,
        tube_radius: m.tube_radius,
        offset_radius: offset_radius(&l0, m.tube_radius),
        needle_axis: if leafy { needle_axis(&l0) } else { None },
    }
}

/// What a cooked plant's mesh `mesh` is ([`PieceKind`]), from its level 0 and shape.
pub fn kind_of(
    plant: &helio_clade_format::cooked::Clade,
    mesh: usize,
    shape: &PieceShape,
) -> PieceKind {
    let foliage: Vec<bool> = plant
        .materials
        .iter()
        .map(|m| m.role == helio_clade_format::source::MaterialRole::Foliage)
        .collect();
    piece_kind(&cooked_l0(&plant.meshes[mesh]), shape, &foliage)
}

fn cooked_l0(m: &helio_clade_format::cooked::CookedMesh) -> Proto {
    // The source's vertices come first; the coarser levels' own follow the last one level 0 uses.
    let own = m.levels[0]
        .triangles
        .iter()
        .flatten()
        .max()
        .map_or(0, |&v| v as usize + 1);
    Proto {
        verts: m.vertices[..own]
            .iter()
            .map(|v| Vertex {
                p: v.position,
                n: v.normal,
                uv: v.uv,
            })
            .collect(),
        tris: m.levels[0].triangles.clone(),
        tri_material: m.levels[0].triangle_material.clone(),
    }
}

/// The largest axis scale of a transform (its columns' lengths).
pub fn largest_scale(m: &[[f32; 4]; 3]) -> f32 {
    (0..3)
        .map(|c| (m[0][c] * m[0][c] + m[1][c] * m[1][c] + m[2][c] * m[2][c]).sqrt())
        .fold(0.0, f32::max)
}

/// How [`choose`] thins small pieces (the L3 rule of plan section 3.5).
#[derive(Clone, Copy, Debug)]
pub struct Thinning {
    /// A foliage-only placement whose bounding diameter projects under this many pixels is thinned
    /// by its stable rank, survivors enlarged so the expected covered area is kept; 0: off.
    pub min_part_px: f32,
    /// The largest enlargement of a survivor (density floor `1 / max_boost^2`).
    pub max_boost: f32,
    /// Multiplies the pixel error for prototypes with no foliage (bark): solid levels may be chosen
    /// coarser than leaves (1: the same rule).
    pub solid_error_scale: f32,
    /// A bark tube whose width projects under this many pixels is thinned by its stable rank and
    /// the survivors are widened so the expected covered area is kept (density = width over this,
    /// at least `1 / max_twig_widen`); 0: off.
    pub min_twig_px: f32,
    /// Only tubes whose bounding diameter projects under this many pixels are thinned (a long limb
    /// is never dropped, however thin).
    pub max_twig_len_px: f32,
    /// The largest widening of a surviving tube.
    pub max_twig_widen: f32,
}

impl Thinning {
    pub const OFF: Self = Self {
        min_part_px: 0.0,
        max_boost: 1.0,
        solid_error_scale: 1.0,
        min_twig_px: 0.0,
        max_twig_len_px: 0.0,
        max_twig_widen: 1.0,
    };
    /// The quality-first defaults, measured ("As built", M2): with [`DEFAULT_PIXEL_ERROR`] and
    /// temporal rotation, beech_B and hazel_B stay within the quarter-pixel floor at all 48
    /// cameras while beech at its hand-over draws 348 k triangles (2.83 M without). The values are
    /// `helio_clade_format::thinning::Tuning::DEFAULT`'s (one owner).
    pub const DEFAULT: Self = {
        let t = helio_clade_format::thinning::Tuning::DEFAULT;
        Self {
            min_part_px: t.min_part_px,
            max_boost: t.max_boost,
            solid_error_scale: t.solid_error_scale,
            min_twig_px: t.min_twig_px,
            max_twig_len_px: t.max_twig_len_px,
            max_twig_widen: t.max_twig_widen,
        }
    };
}

/// The default projected error of a piece's level, in pixels ("As built", M2: 1 px on leaves fails
/// the floor at every distance).
pub const DEFAULT_PIXEL_ERROR: f32 = helio_clade_format::thinning::Tuning::DEFAULT.pixel_error;

/// What one placement draws: a representation, its enlargement for thinning (0: thinned out;
/// across its axis only for a needle, `across`) and its tube widening (radius multiplier, levels'
/// own widening included; 1 for anything but tubes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Choice {
    pub rep: usize,
    pub scale: f32,
    pub widen: f32,
    pub across: bool,
}

/// Per placement, the cheapest representation (fewest triangles) whose error projects under
/// `pixel_error` pixels at the distance from the eye to the placement's bounding sphere (L0 when
/// none does); then thinning by rank: foliage below `thin.min_part_px`, short bark tubes below
/// `thin.min_twig_px` of width. `frame`: rotate the survivors every frame (temporal thinning).
#[expect(clippy::too_many_arguments)] // the CPU twin of the cull's inputs, each one a setting or the view
pub fn choose(
    plant: &Plant,
    cooked: &Cooked,
    roles: &[Role],
    cam: &Camera,
    h: u32,
    pixel_error: f32,
    thin: &Thinning,
    frame: Option<u32>,
) -> Vec<Choice> {
    choose_at(
        plant,
        cooked,
        roles,
        cam,
        h,
        pixel_error,
        thin,
        frame,
        cooked.plant,
    )
}

/// [`choose`] with given per-plant values (the cook's choice tries them).
#[expect(clippy::too_many_arguments)]
pub fn choose_at(
    plant: &Plant,
    cooked: &Cooked,
    roles: &[Role],
    cam: &Camera,
    h: u32,
    pixel_error: f32,
    thin: &Thinning,
    frame: Option<u32>,
    plant_tuning: helio_clade_format::thinning::PlantTuning,
) -> Vec<Choice> {
    choose_ranked(
        plant,
        cooked,
        roles,
        cam,
        h,
        pixel_error,
        thin,
        frame,
        plant_tuning,
        |i| helio_clade_format::thinning::rank_of(i as u32),
    )
}

/// [`choose_at`] with the thinning rank of each placement: the renderer's is
/// [`helio_clade_format::thinning::part_rank`], which piece goes first within each placed prototype.
#[expect(clippy::too_many_arguments)]
pub fn choose_ranked(
    plant: &Plant,
    cooked: &Cooked,
    roles: &[Role],
    cam: &Camera,
    h: u32,
    pixel_error: f32,
    thin: &Thinning,
    frame: Option<u32>,
    plant_tuning: helio_clade_format::thinning::PlantTuning,
    rank: impl Fn(usize) -> u32,
) -> Vec<Choice> {
    use helio_clade_format::thinning::{decide, PieceKind, PieceLevel, Tuning};
    let px_at_unit = cam.scale(h);
    let tuning = Tuning {
        pixel_error,
        solid_error_scale: thin.solid_error_scale,
        min_part_px: thin.min_part_px,
        max_boost: thin.max_boost,
        min_twig_px: thin.min_twig_px,
        max_twig_len_px: thin.max_twig_len_px,
        max_twig_widen: thin.max_twig_widen,
    };
    let chains: Vec<Vec<PieceLevel>> = cooked
        .chains
        .iter()
        .map(|c| {
            c.iter()
                .map(|r| PieceLevel {
                    error: r.error,
                    triangles: r.proto.tris.len() as u32,
                    widen: r.widen,
                })
                .collect()
        })
        .collect();
    plant
        .placements
        .iter()
        .enumerate()
        .map(|(i, pl)| {
            let shape = &cooked.shapes[pl.proto as usize];
            let (c, r) = (shape.centre, shape.radius);
            let s = largest_scale(&pl.m);
            let wc: V3 = std::array::from_fn(|k| {
                pl.m[k][0] * c[0] + pl.m[k][1] * c[1] + pl.m[k][2] * c[2] + pl.m[k][3]
            });
            let d = ((wc[0] - cam.eye[0]).powi(2)
                + (wc[1] - cam.eye[1]).powi(2)
                + (wc[2] - cam.eye[2]).powi(2))
            .sqrt();
            let px_per_unit = px_at_unit / (d - r * s).max(1e-3) * s;
            let role = roles[pl.proto as usize];
            let kind = PieceKind {
                radius: r,
                tube_radius: shape.tube_radius,
                needle: shape.needle_axis.is_some(),
                solid: role == Role::Solid,
                foliage: role == Role::Foliage,
                plant: plant_tuning,
            };
            let d = decide(
                &chains[pl.proto as usize],
                &kind,
                px_per_unit,
                rank(i),
                frame,
                &tuning,
            );
            Choice {
                rep: d.level as usize,
                scale: d.scale,
                widen: d.widen,
                across: d.across,
            }
        })
        .collect()
}

/// What a prototype is made of, by its triangles' materials.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// No foliage (bark).
    Solid,
    /// Foliage and bark (a twig with its leaves).
    Mixed,
    /// Foliage only (a leaf, a spray).
    Foliage,
}

/// Each prototype's [`Role`]. `foliage[m]` says whether material `m` is foliage.
pub fn roles(plant: &Plant, foliage: &[bool]) -> Vec<Role> {
    plant
        .protos
        .iter()
        .map(|p| {
            let leafy = |m: &u32| foliage.get(*m as usize).copied().unwrap_or(false);
            if p.tri_material.iter().all(leafy) && !p.tris.is_empty() {
                Role::Foliage
            } else if p.tri_material.iter().any(leafy) {
                Role::Mixed
            } else {
                Role::Solid
            }
        })
        .collect()
}

/// The prototype's triangles grouped into connected pieces (triangles sharing a vertex position),
/// each group's triangle indices ascending, groups by their first triangle.
pub fn components(p: &Proto) -> Vec<Vec<usize>> {
    let mut first = std::collections::HashMap::new();
    let weld: Vec<usize> = p
        .verts
        .iter()
        .enumerate()
        .map(|(i, v)| *first.entry(v.p.map(f32::to_bits)).or_insert(i))
        .collect();
    let mut parent: Vec<usize> = (0..p.verts.len()).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for t in &p.tris {
        let a = find(&mut parent, weld[t[0] as usize]);
        for &v in &t[1..] {
            let b = find(&mut parent, weld[v as usize]);
            if a != b {
                parent[b] = a;
            }
        }
    }
    let mut group = std::collections::HashMap::new();
    let mut out: Vec<Vec<usize>> = Vec::new();
    for (ti, t) in p.tris.iter().enumerate() {
        let root = find(&mut parent, weld[t[0] as usize]);
        let g = *group.entry(root).or_insert_with(|| {
            out.push(Vec::new());
            out.len() - 1
        });
        out[g].push(ti);
    }
    out
}

/// The connected pieces of `p`'s bark triangles, then of its foliage triangles (`foliage`: per
/// material, whether it is foliage), as triangle indices of `p`. A leaf touching its twig stays its own
/// piece.
fn split_by_role(p: &Proto, foliage: &[bool]) -> Vec<Vec<usize>> {
    let leaf = |ti: usize| {
        foliage
            .get(p.tri_material[ti] as usize)
            .copied()
            .unwrap_or(false)
    };
    [false, true]
        .into_iter()
        .flat_map(|want| {
            let tris: Vec<usize> = (0..p.tris.len()).filter(|&ti| leaf(ti) == want).collect();
            let sub = sub_proto(p, &tris);
            components(&sub)
                .into_iter()
                .map(move |c| c.into_iter().map(|i| tris[i]).collect::<Vec<usize>>())
                .collect::<Vec<_>>()
        })
        .collect()
}

/// `tris` of `p` as a prototype of their own (vertices compacted).
pub(crate) fn sub_proto(p: &Proto, tris: &[usize]) -> Proto {
    let mut map = std::collections::HashMap::new();
    let mut out = Proto::default();
    for &ti in tris {
        let t = p.tris[ti].map(|v| {
            *map.entry(v).or_insert_with(|| {
                out.verts.push(p.verts[v as usize]);
                out.verts.len() as u32 - 1
            })
        });
        out.tris.push(t);
        out.tri_material.push(p.tri_material[ti]);
    }
    out
}

/// The plant with every bark prototype (no foliage) of more than one connected piece split into
/// one prototype per piece, each placed where its prototype was: a branch becomes its twig tubes
/// and limbs, each with its own levels and thinning. Foliage and mixed prototypes are kept whole.
/// The same triangles are drawn.
pub fn split_pieces(plant: &Plant, foliage: &[bool]) -> Plant {
    let role = roles(plant, foliage);
    let mut protos = Vec::new();
    let mut map: Vec<Vec<u32>> = Vec::with_capacity(plant.protos.len());
    for (p, r) in plant.protos.iter().zip(&role) {
        let parts = if *r == Role::Solid {
            components(p)
        } else {
            vec![(0..p.tris.len()).collect()]
        };
        let ids = if parts.len() <= 1 {
            protos.push(p.clone());
            vec![protos.len() as u32 - 1]
        } else {
            parts
                .iter()
                .map(|c| {
                    protos.push(sub_proto(p, c));
                    protos.len() as u32 - 1
                })
                .collect()
        };
        map.push(ids);
    }
    let placements = plant
        .placements
        .iter()
        .flat_map(|pl| {
            map[pl.proto as usize]
                .iter()
                .map(move |&id| Placement { proto: id, m: pl.m })
        })
        .collect();
    Plant {
        protos,
        placements,
        materials: plant.materials.clone(),
    }
}

/// `p` with every vertex moved along its normal by `by` (prototype units): a tube's radius grows
/// by `by`, its axis and length stay.
fn widened(p: &Proto, by: f32) -> Proto {
    let verts = p
        .verts
        .iter()
        .map(|v| {
            let l = (v.n[0] * v.n[0] + v.n[1] * v.n[1] + v.n[2] * v.n[2])
                .sqrt()
                .max(1e-20);
            Vertex {
                p: std::array::from_fn(|k| v.p[k] + v.n[k] / l * by),
                ..*v
            }
        })
        .collect();
    Proto {
        verts,
        tris: p.tris.clone(),
        tri_material: p.tri_material.clone(),
    }
}

/// The plant as drawn with the chosen representations: each placement enlarged about its
/// prototype's centre by its level's `grow` times its thinning scale, tubes widened along their
/// normals by their widening; thinned ones dropped. (The harness draws a widening as a widened
/// copy of the level, its factor quantised to 1/16 of an octave; the GPU offsets each vertex.)
pub fn apply(plant: &Plant, cooked: &Cooked, chosen: &[Choice]) -> Plant {
    let mut index = std::collections::HashMap::new();
    let mut out = Plant {
        protos: Vec::new(),
        placements: Vec::with_capacity(plant.placements.len()),
        materials: cooked.materials.clone(),
    };
    for (pl, ch) in plant.placements.iter().zip(chosen) {
        if ch.scale <= 0.0 {
            continue;
        }
        let shape = &cooked.shapes[pl.proto as usize];
        let rep = &cooked.chains[pl.proto as usize][ch.rep];
        let q = if shape.tube_radius > 0.0 && ch.widen != 1.0 {
            (ch.widen.log2() * 16.0).round() as i32
        } else {
            0
        };
        let id = *index.entry((pl.proto, ch.rep, q)).or_insert_with(|| {
            let by = shape.offset_radius * ((q as f32 / 16.0).exp2() - 1.0);
            out.protos.push(if q != 0 {
                widened(&rep.proto, by)
            } else {
                rep.proto.clone()
            });
            out.protos.len() as u32 - 1
        });
        let m = if shape.needle_axis.is_some() && (ch.across || rep.grow != 1.0) {
            // A needle's area goes into its width, its length stays: the level's growth (the square
            // root of an area ratio) and the thinning's both widen it across its axis only.
            let k = rep.grow * rep.grow * if ch.across { ch.scale } else { 1.0 };
            crate::source::compose(&pl.m, &grow_affine(shape, k, true))
        } else {
            let g = rep.grow * ch.scale;
            if g != 1.0 {
                crate::source::compose(&pl.m, &grow_affine(shape, g, false))
            } else {
                pl.m
            }
        };
        out.placements.push(Placement { proto: id, m });
    }
    out
}

/// Triangles drawn by `plant` split by whether their material is foliage.
pub fn triangles_by_role(plant: &Plant, foliage: &[bool]) -> (u64, u64) {
    let per: Vec<(u64, u64)> = plant
        .protos
        .iter()
        .map(|p| {
            p.tri_material.iter().fold((0, 0), |(s, f), &m| {
                if foliage.get(m as usize).copied().unwrap_or(true) {
                    (s, f + 1)
                } else {
                    (s + 1, f)
                }
            })
        })
        .collect();
    plant.placements.iter().fold((0, 0), |(s, f), pl| {
        (s + per[pl.proto as usize].0, f + per[pl.proto as usize].1)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A round card whose texture keeps only a narrower disc: its levels are cut by the same texture, so what
    /// they show is the disc, not the card.
    #[test]
    fn a_leaf_s_levels_show_what_its_cut_out_leaves() {
        use crate::fidelity::Texture;
        let side = 64u32;
        let disc = |x: u32, y: u32| (x as f32 + 0.5 - 32.0).hypot(y as f32 + 0.5 - 32.0) < 22.0;
        let texels = (0..side * side)
            .map(|i| [0.2, 0.5, 0.1, f32::from(u8::from(disc(i % side, i / side)))])
            .collect();
        let material = Material {
            albedo: Some(Texture {
                w: side,
                h: side,
                texels,
            }),
            alpha_cutoff: Some(0.5),
            ..Material::default()
        };
        let n = 24u32;
        let mut card = Proto::default();
        let vertex = |x: f32, y: f32| Vertex {
            p: [x, y, 0.0],
            n: [0.0, 0.0, 1.0],
            uv: [0.5 + 0.5 * x, 0.5 + 0.5 * y],
        };
        card.verts.push(vertex(0.0, 0.0));
        card.verts.extend((0..n).map(|i| {
            let a = i as f32 / n as f32 * std::f32::consts::TAU;
            vertex(a.cos(), a.sin())
        }));
        card.tris = (0..n).map(|i| [0, 1 + i, 1 + (i + 1) % n]).collect();
        card.tri_material = vec![0; n as usize];
        let masks = Cutout::of(&[material]);
        let shown = |p: &Proto, grow: f32| {
            Cut {
                form: p,
                masks: &masks,
            }
            .kept()
                * area(p, &p.tris)
                * grow
                * grow
        };
        let (chain, _) = cook_piece(
            &card,
            true,
            true,
            &CookOptions {
                acceptance: None,
                tune_plant: false,
            },
            &masks,
        );
        assert!(chain.len() > 1);
        let full = shown(&chain[0].proto, 1.0);
        assert!(
            (full / (std::f32::consts::PI * (22.0f32 / 32.0).powi(2)) - 1.0).abs() < 0.05,
            "{full}"
        );
        for level in &chain[1..] {
            let ratio = shown(&level.proto, level.grow) / full;
            assert!(
                (ratio - 1.0).abs() < 0.02,
                "{} triangles show {ratio}",
                level.proto.tris.len()
            );
        }
        // Without the texture the same card is its whole area.
        let (plain, _) = cook_piece(
            &card,
            true,
            true,
            &CookOptions {
                acceptance: None,
                tune_plant: false,
            },
            &[],
        );
        assert!(plain[1..]
            .iter()
            .all(
                |l| (area(&l.proto, &l.proto.tris) * l.grow * l.grow / area(&card, &card.tris)
                    - 1.0)
                    .abs()
                    < 0.02
            ));
    }

    fn leaf() -> Proto {
        let v = |x: f32, y: f32| Vertex {
            p: [x, y, 0.0],
            n: [0.0, 0.0, 1.0],
            uv: [0.0; 2],
        };
        Proto {
            verts: vec![v(0.0, 0.0), v(0.05, 0.0), v(0.05, 0.05), v(0.0, 0.05)],
            tris: vec![[0, 1, 2], [0, 2, 3]],
            tri_material: vec![0, 0],
        }
    }

    /// A closed-sided tube along x: `sides` around, `segs` along, radius `r`, length `len`.
    fn tube(sides: u32, segs: u32, r: f32, len: f32) -> Proto {
        let mut p = Proto::default();
        for s in 0..=segs {
            for a in 0..sides {
                let t = a as f32 / sides as f32 * std::f32::consts::TAU;
                let n = [0.0, t.cos(), t.sin()];
                p.verts.push(Vertex {
                    p: [len * s as f32 / segs as f32, r * n[1], r * n[2]],
                    n,
                    uv: [0.0; 2],
                });
            }
        }
        for s in 0..segs {
            for a in 0..sides {
                let (i, j) = (s * sides + a, s * sides + (a + 1) % sides);
                p.tris.push([i, j, j + sides]);
                p.tris.push([i, j + sides, i + sides]);
            }
        }
        p.tri_material = vec![0; p.tris.len()];
        p
    }

    /// Far foliage below `min_part_px` is thinned by rank; the survivors grow so the expected
    /// area is kept, and near pieces are all drawn at scale 1.
    #[test]
    fn a_strip_of_bark_is_no_tube_and_a_ring_is() {
        // Rings of `n` corners over `arc` of a turn, one metre long, 1 cm wide, normals outward.
        let strip = |n: usize, arc: f32| {
            let mut p = Proto::default();
            for z in [0.0, 1.0] {
                for k in 0..=n {
                    let (s, c) = (arc * std::f32::consts::TAU * k as f32 / n as f32).sin_cos();
                    p.verts.push(Vertex {
                        p: [0.01 * c, 0.01 * s, z],
                        n: [c, s, 0.0],
                        uv: [0.0; 2],
                    });
                }
            }
            for k in 0..n as u32 {
                let up = n as u32 + 1;
                p.tris
                    .extend([[k, k + 1, up + k + 1], [k, up + k + 1, up + k]]);
            }
            p.tri_material = vec![0; p.tris.len()];
            p
        };
        let ring = strip(12, 1.0);
        let r = tube_radius(&ring);
        assert!(
            (r - 0.01).abs() < 5e-4 && (offset_radius(&ring, r) - 0.01).abs() < 5e-4,
            "{r}"
        );
        // Flat: every normal points the same way, and its area does not grow at all.
        let mut flat = strip(4, 0.02);
        flat.verts.iter_mut().for_each(|v| {
            v.p[0] = 0.0;
            v.n = [1.0, 0.0, 0.0];
        });
        assert_eq!(tube_radius(&flat), 0.0);
    }

    #[test]
    fn thinning_keeps_the_expected_area() {
        let at = |z: f32| {
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, z],
            ]
        };
        let far: Vec<Placement> = (0..4000)
            .map(|_| Placement {
                proto: 0,
                m: at(-200.0),
            })
            .collect();
        let near: Vec<Placement> = (0..100)
            .map(|_| Placement {
                proto: 0,
                m: at(-1.0),
            })
            .collect();
        let plant = Plant {
            protos: vec![leaf()],
            placements: far.into_iter().chain(near).collect(),
            materials: vec![],
        };
        // The rule itself (no per-plant values): this plant stacks every leaf in one place.
        let cooked = cook_with(
            &plant,
            &[true],
            &CookOptions {
                tune_plant: false,
                ..CookOptions::DEFAULT
            },
        );
        let cam = Camera {
            eye: [0.0; 3],
            yaw: 0.0,
            pitch: 0.0,
            fov_y: std::f32::consts::FRAC_PI_4,
        };
        let thin = Thinning {
            min_part_px: 1.5,
            max_boost: 2.0,
            ..Thinning::OFF
        };
        for frame in [None, Some(0), Some(7)] {
            let c = choose(
                &plant,
                &cooked,
                &[Role::Foliage],
                &cam,
                720,
                1.0,
                &thin,
                frame,
            );
            let (far, near) = c.split_at(4000);
            assert!(near.iter().all(|c| c.scale == 1.0));
            let area: f32 = far.iter().map(|c| c.scale * c.scale).sum();
            let kept = far.iter().filter(|c| c.scale > 0.0).count();
            assert!(kept < 4000 && kept > 500, "{kept}");
            assert!((area / 4000.0 - 1.0).abs() < 0.08, "{area}");
        }
    }

    /// The cooked file holds exactly what the CPU twin measures: cooking an instanced source,
    /// writing and reading the `.clade`, gives the plant of pieces `split_pieces` makes of the
    /// source, in the same order (so the same ranks), with the same chains.
    #[test]
    fn the_cooked_file_is_the_measured_plant() {
        use crate::source::{plant, Shape};
        use helio_clade_format::cooked::Clade;
        use helio_clade_format::source::*;
        let to_mesh = |p: &Proto| SourceMesh {
            vertices: p
                .verts
                .iter()
                .map(|v| SourceVertex {
                    position: v.p,
                    normal: v.n,
                    uv: v.uv,
                })
                .collect(),
            triangles: p.tris.clone(),
            triangle_material: p.tri_material.clone(),
        };
        let mut branch = tube(6, 4, 0.01, 0.5);
        let other = tube(5, 3, 0.02, 1.0);
        let base = branch.verts.len() as u32;
        branch.verts.extend(other.verts.iter().map(|v| Vertex {
            p: [v.p[0], v.p[1] + 1.0, v.p[2]],
            ..*v
        }));
        branch
            .tris
            .extend(other.tris.iter().map(|t| t.map(|i| i + base)));
        branch.tri_material.extend(&other.tri_material);
        let mut leafy = leaf();
        leafy.tri_material = vec![1, 1];
        let shift = |x: f32| {
            [
                [1.0, 0.0, 0.0, x],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ]
        };
        let src = PlantSource {
            materials: vec![
                SourceMaterial {
                    name: "bark".into(),
                    role: MaterialRole::Solid,
                    albedo: String::new(),
                    base_color: [0.4; 3],
                    alpha_cutoff: None,
                    two_sided: false,
                    opacity: None,
                },
                SourceMaterial {
                    name: "leaf".into(),
                    role: MaterialRole::Foliage,
                    albedo: String::new(),
                    base_color: [0.2, 0.5, 0.1],
                    alpha_cutoff: None,
                    two_sided: true,
                    opacity: None,
                },
            ],
            meshes: vec![to_mesh(&leafy), to_mesh(&branch)],
            prototypes: vec![Prototype {
                pieces: vec![
                    Piece {
                        mesh: 0,
                        transform: shift(0.3),
                    },
                    Piece {
                        mesh: 1,
                        transform: IDENTITY,
                    },
                    Piece {
                        mesh: 0,
                        transform: shift(0.7),
                    },
                ],
            }],
            placements: vec![
                Placement {
                    prototype: 0,
                    transform: IDENTITY,
                },
                Placement {
                    prototype: 0,
                    transform: shift(3.0),
                },
            ],
        };
        let bytes = cook_asset(&src, 42).encode().unwrap();
        assert_eq!(
            bytes,
            cook_asset(&src, 42).encode().unwrap(),
            "deterministic"
        );
        let asset = Clade::decode(&bytes).unwrap();
        assert_eq!(asset.meshes.len(), 3);
        let mats = vec![Material::default(), Material::default()];
        let (pieces, cooked) = from_asset(&asset, mats.clone());
        let want = split_pieces(&plant(&src, Shape::Pieces, mats), &[false, true]);
        let want_cooked = cook(&want, &[false, true]);
        assert_eq!(pieces.placements.len(), want.placements.len());
        for (a, b) in pieces.placements.iter().zip(&want.placements) {
            assert_eq!(a.proto, b.proto);
            assert_eq!(a.m, b.m);
        }
        for (a, b) in cooked.chains.iter().zip(&want_cooked.chains) {
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                assert_eq!(
                    (x.proto.tris.clone(), x.error, x.grow, x.widen),
                    (y.proto.tris.clone(), y.error, y.grow, y.widen)
                );
            }
        }
    }

    /// The reported cook writes the same plant; its report lists every level built, the kept ones
    /// being the file's chain in order, and a refused level with the bound that refused it.
    #[test]
    fn the_report_matches_the_cooked_plant() {
        use crate::acceptance::Acceptance;
        use helio_clade_format::source::*;
        let to_mesh = |p: &Proto| SourceMesh {
            vertices: p
                .verts
                .iter()
                .map(|v| SourceVertex {
                    position: v.p,
                    normal: v.n,
                    uv: v.uv,
                })
                .collect(),
            triangles: p.tris.clone(),
            triangle_material: p.tri_material.clone(),
        };
        // A leaf fine enough to have coarser levels, and a bark tube.
        let mut fine = Proto::default();
        let n = 12u32;
        for y in 0..=n {
            for x in 0..=n {
                let (u, v) = (x as f32 / n as f32, y as f32 / n as f32);
                // A lobed outline: the edge rows move in and out.
                let lobe = if x == 0 || x == n {
                    0.01 * (y as f32 * 1.7).sin()
                } else {
                    0.0
                };
                fine.verts.push(Vertex {
                    p: [0.05 * u + lobe, 0.08 * v, 0.002 * (u * 6.0).sin()],
                    n: [0.0, 0.0, 1.0],
                    uv: [u, v],
                });
            }
        }
        for y in 0..n {
            for x in 0..n {
                let i = y * (n + 1) + x;
                fine.tris.push([i, i + 1, i + n + 2]);
                fine.tris.push([i, i + n + 2, i + n + 1]);
            }
        }
        fine.tri_material = vec![1; fine.tris.len()];
        let src = PlantSource {
            materials: vec![
                SourceMaterial {
                    name: "bark".into(),
                    role: MaterialRole::Solid,
                    albedo: String::new(),
                    base_color: [0.4; 3],
                    alpha_cutoff: None,
                    two_sided: false,
                    opacity: None,
                },
                SourceMaterial {
                    name: "leaf".into(),
                    role: MaterialRole::Foliage,
                    albedo: String::new(),
                    base_color: [0.2, 0.5, 0.1],
                    alpha_cutoff: None,
                    two_sided: true,
                    opacity: None,
                },
            ],
            meshes: vec![to_mesh(&fine), to_mesh(&tube(6, 8, 0.01, 0.5))],
            prototypes: vec![Prototype {
                pieces: vec![
                    Piece {
                        mesh: 0,
                        transform: IDENTITY,
                    },
                    Piece {
                        mesh: 1,
                        transform: IDENTITY,
                    },
                ],
            }],
            placements: vec![Placement {
                prototype: 0,
                transform: IDENTITY,
            }],
        };
        let (plant, report) = cook_asset_reported(&src, 7, &CookOptions::DEFAULT);
        assert_eq!(
            plant.encode().unwrap(),
            cook_asset(&src, 7).encode().unwrap(),
            "same plant as the unreported cook"
        );
        assert_eq!(report.pieces.len(), plant.meshes.len());
        assert_eq!(
            (report.pieces[0].kind, report.pieces[1].kind),
            (PieceKind::Leaf, PieceKind::Tube)
        );
        assert_eq!(
            report
                .pieces
                .iter()
                .map(|p| p.source_mesh)
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
        for (i, (piece, mesh)) in report.pieces.iter().zip(&plant.meshes).enumerate() {
            assert_eq!(piece.levels[0].verdict, Verdict::Authored);
            let kept: Vec<(u32, f32)> = piece
                .levels
                .iter()
                .filter(|l| l.verdict.kept())
                .map(|l| (l.triangles, l.error))
                .collect();
            let chain: Vec<(u32, f32)> = mesh
                .levels
                .iter()
                .map(|l| (l.triangles.len() as u32, l.error))
                .collect();
            assert_eq!(kept, chain);
            // The file alone gives the piece the kind the cook gave it.
            assert_eq!(kind_of(&plant, i, &shape_of(&plant, i)), piece.kind);
        }
        assert!(
            report.pieces[0].levels.len() > 1,
            "the leaf has coarser levels: {:?}",
            report.pieces[0].levels
        );
        // A growth bound under every coarse level's growth refuses them before measuring.
        let strict = CookOptions {
            acceptance: Some(Acceptance {
                max_grow: 1.0 + 1e-6,
                ..Acceptance::DEFAULT
            }),
            ..CookOptions::DEFAULT
        };
        let (plant, report) = cook_asset_reported(&src, 7, &strict);
        let leaf = &report.pieces[0];
        assert!(
            leaf.levels
                .iter()
                .any(|l| matches!(l.verdict, Verdict::RefusedGrow { .. })),
            "{:?}",
            leaf.levels
        );
        assert_eq!(
            plant.meshes[0].levels.len(),
            leaf.levels.iter().filter(|l| l.verdict.kept()).count()
        );
        let lines = report.lines(1);
        assert!(
            lines[0].starts_with("cook report: 2 pieces")
                && lines.iter().any(|l| l.contains("refused: growth over")),
            "{lines:?}"
        );
    }

    /// A thinned needle's survivors are widened across its axis and keep their length: its
    /// expected covered area is kept without reaching past where it was authored.
    #[test]
    fn needles_thin_across_their_axis() {
        let v = |x: f32, y: f32| Vertex {
            p: [x, y, 0.0],
            n: [0.0, 0.0, 1.0],
            uv: [0.0; 2],
        };
        let needle = Proto {
            verts: vec![v(0.0, 0.0), v(0.02, 0.0), v(0.02, 0.0005), v(0.0, 0.0005)],
            tris: vec![[0, 1, 2], [0, 2, 3]],
            tri_material: vec![0, 0],
        };
        let at = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -60.0],
        ];
        let plant = Plant {
            protos: vec![needle],
            placements: vec![Placement { proto: 0, m: at }; 2000],
            materials: vec![],
        };
        // Untuned: the tuning would draw the whole pile, thousands deep, in every view.
        let cooked = cook_with(
            &plant,
            &[true],
            &CookOptions {
                tune_plant: false,
                ..CookOptions::DEFAULT
            },
        );
        assert!(cooked.shapes[0].needle_axis.is_some());
        let cam = Camera {
            eye: [0.0; 3],
            yaw: 0.0,
            pitch: 0.0,
            fov_y: std::f32::consts::FRAC_PI_4,
        };
        let thin = Thinning {
            min_part_px: 2.0,
            max_boost: 3.0,
            ..Thinning::OFF
        };
        let c = choose(
            &plant,
            &cooked,
            &[Role::Foliage],
            &cam,
            720,
            0.25,
            &thin,
            Some(1),
        );
        let kept: Vec<&Choice> = c.iter().filter(|c| c.scale > 0.0).collect();
        assert!(kept.len() < 1000 && kept.iter().all(|c| c.across));
        let area: f32 = kept.iter().map(|c| c.scale).sum::<f32>() / 2000.0;
        assert!((area - 1.0).abs() < 0.1, "{area}");
        let drawn = apply(&plant, &cooked, &c);
        let m = drawn.placements[0].m;
        // Along x (the axis) unchanged, across (y) widened.
        assert!((m[0][0] - 1.0).abs() < 1e-3 && m[1][1] > 1.5, "{m:?}");
    }

    /// A branch of separate twig tubes splits into one prototype per tube, placed where the branch
    /// was; each tube is recognised as a tube with its radius.
    #[test]
    fn bark_splits_into_tubes() {
        let mut branch = tube(6, 4, 0.01, 0.5);
        let other = tube(6, 4, 0.02, 1.0);
        let base = branch.verts.len() as u32;
        branch.verts.extend(other.verts.iter().map(|v| Vertex {
            p: [v.p[0], v.p[1] + 1.0, v.p[2]],
            ..*v
        }));
        branch
            .tris
            .extend(other.tris.iter().map(|t| t.map(|i| i + base)));
        branch.tri_material.extend(&other.tri_material);
        let plant = Plant {
            protos: vec![branch],
            placements: vec![
                Placement {
                    proto: 0,
                    m: Placement::IDENTITY
                };
                3
            ],
            materials: vec![],
        };
        let split = split_pieces(&plant, &[false]);
        assert_eq!(split.protos.len(), 2);
        assert_eq!(split.placements.len(), 6);
        assert_eq!(split.triangles(), plant.triangles());
        let cooked = cook(&split, &[false]);
        // A hexagonal tube's area radius is its circumradius times 3/pi.
        let k = 3.0 / std::f32::consts::PI;
        assert!(
            (cooked.shapes[0].tube_radius / (0.01 * k) - 1.0).abs() < 0.02,
            "{:?}",
            cooked.shapes[0]
        );
        assert!(
            (cooked.shapes[1].tube_radius / (0.02 * k) - 1.0).abs() < 0.02,
            "{:?}",
            cooked.shapes[1]
        );
    }

    /// A thinned tube's survivors are widened by the inverse density: the expected drawn width is
    /// kept, and widening moves the surface along its normals only.
    #[test]
    fn tube_thinning_keeps_the_expected_width() {
        let at = |z: f32| {
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, z],
            ]
        };
        let plant = Plant {
            protos: vec![tube(6, 4, 0.005, 0.3)],
            placements: (0..4000)
                .map(|_| Placement {
                    proto: 0,
                    m: at(-120.0),
                })
                .collect(),
            materials: vec![],
        };
        // Untuned: the tuning would draw the whole pile, thousands deep, in every view.
        let cooked = cook_with(
            &plant,
            &[false],
            &CookOptions {
                tune_plant: false,
                ..CookOptions::DEFAULT
            },
        );
        let cam = Camera {
            eye: [0.0; 3],
            yaw: 0.0,
            pitch: 0.0,
            fov_y: std::f32::consts::FRAC_PI_4,
        };
        let thin = Thinning {
            min_twig_px: 1.0,
            max_twig_len_px: 16.0,
            max_twig_widen: 4.0,
            ..Thinning::OFF
        };
        let c = choose(
            &plant,
            &cooked,
            &[Role::Solid],
            &cam,
            720,
            0.25,
            &thin,
            Some(3),
        );
        let base: f32 = c.iter().map(|c| cooked.chains[0][c.rep].widen).sum::<f32>() / 4000.0;
        let width: f32 = c
            .iter()
            .filter(|c| c.scale > 0.0)
            .map(|c| c.widen)
            .sum::<f32>()
            / 4000.0;
        assert!(c.iter().filter(|c| c.scale > 0.0).count() < 2000);
        assert!((width / base - 1.0).abs() < 0.08, "{width} {base}");
        let w = widened(&plant.protos[0], 0.01);
        for (a, b) in plant.protos[0].verts.iter().zip(&w.verts) {
            assert_eq!(a.p[0], b.p[0]);
            assert!(((b.p[1].powi(2) + b.p[2].powi(2)).sqrt() - 0.015).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod layered_tests {
    use super::*;
    use crate::layer::{Edit, Key, Layer, MaterialOverride, Overrides, Role};
    use helio_clade_format::source::{
        Affine, MaterialRole, Piece, Placement, PlantSource, Prototype, SourceMaterial, SourceMesh,
        SourceVertex,
    };

    fn at(x: f32) -> Affine {
        [
            [1.0, 0.0, 0.0, x],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    }

    /// A leaf quad on a foliage material, placed three times.
    fn plant() -> PlantSource {
        let v = |x: f32, y: f32| SourceVertex {
            position: [x, y, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv: [x, y],
        };
        let quad = SourceMesh {
            vertices: vec![v(0.0, 0.0), v(0.05, 0.0), v(0.05, 0.05), v(0.0, 0.05)],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
            triangle_material: vec![1, 1],
        };
        let mat = |name: &str, role| SourceMaterial {
            name: name.into(),
            role,
            albedo: String::new(),
            base_color: [0.4, 0.5, 0.3],
            alpha_cutoff: None,
            two_sided: false,
            opacity: None,
        };
        PlantSource {
            meshes: vec![quad],
            materials: vec![
                mat("bark", MaterialRole::Solid),
                mat("leaf", MaterialRole::Foliage),
            ],
            prototypes: vec![Prototype {
                pieces: vec![Piece {
                    mesh: 0,
                    transform: at(0.0),
                }],
            }],
            placements: (0..3)
                .map(|i| Placement {
                    prototype: 0,
                    transform: at(i as f32),
                })
                .collect(),
            ..PlantSource::default()
        }
    }

    #[test]
    fn no_layer_is_byte_identical_to_the_cook_before() {
        let (a, ra) = cook_asset_reported(&plant(), 5, &CookOptions::DEFAULT);
        let (b, rb, notes) = cook_layered(&plant(), 5, &Layer::default(), &CookOptions::DEFAULT);
        assert_eq!(a.encode().unwrap(), b.encode().unwrap());
        assert_eq!(ra, rb);
        assert_eq!(b.options_hash, OPTIONS_HASH);
        assert_eq!(notes, LayerNotes::default());
        // A layer with only the bias and a base is no change either.
        let l = Layer {
            base: Some(9),
            overrides: Overrides {
                level_bias: 2.0,
                ..Overrides::NONE
            },
            ..Layer::default()
        };
        assert_eq!(
            cook_layered(&plant(), 5, &l, &CookOptions::DEFAULT)
                .0
                .encode()
                .unwrap(),
            a.encode().unwrap()
        );
    }

    #[test]
    fn a_layer_changes_the_cooked_key_the_plant_and_the_report_stamp() {
        let p = plant();
        let key = Key::of(
            crate::layer::prototype_hashes(&p)[0],
            &p.placements[1].transform,
        );
        let layer = Layer {
            edits: vec![Edit::Delete { key }, Edit::Delete { key: Key(1) }],
            materials: vec![
                MaterialOverride {
                    material: 1,
                    role: Some(Role::Solid),
                    ..Default::default()
                },
                MaterialOverride {
                    material: 7,
                    ..Default::default()
                },
            ],
            overrides: Overrides {
                twig_cap: Some(16.0),
                twig_px: Some(0.75),
                ..Overrides::NONE
            },
            ..Layer::default()
        };
        let (plain, _) = cook_asset_reported(&p, 5, &CookOptions::DEFAULT);
        let (c, report, notes) = cook_layered(&p, 5, &layer, &CookOptions::DEFAULT);
        assert_eq!(c.options_hash, OPTIONS_HASH ^ layer.cook_hash());
        assert_ne!(c.options_hash, plain.options_hash);
        assert_eq!(c.placements.len(), 2, "the deleted placement is not cooked");
        assert_eq!(notes.orphans.len(), 1);
        assert_eq!(notes.unknown_materials, vec![7]);
        assert_eq!(c.materials[1].role, MaterialRole::Solid);
        assert_eq!(
            c.tuning.twig_cap, 16.0,
            "the override sits over the cook's own choice"
        );
        // The plant's twig width is in the stored plant word, in the file and in the composed parts' word.
        assert_eq!((c.tuning.twig_px, c.kind_word() >> 23), (0.75, 2));
        assert_eq!(
            helio_clade_format::cooked::Clade::decode(&c.encode().unwrap())
                .unwrap()
                .tuning,
            c.tuning
        );
        assert_eq!(plain.kind_word() >> 23, 0);
        // The sidecar's stamp is the stored plant's: it changes with the layer.
        let stamp = crate::report::ReportStamp::of(&c);
        assert_ne!(stamp, crate::report::ReportStamp::of(&plain));
        let (back, decoded) = crate::report::CookReport::decode(&report.encode(stamp)).unwrap();
        assert_eq!((back, decoded), (stamp, report));
    }
}
