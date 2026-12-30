//! The hierarchy above a plant's pieces (`docs/public/docs/engine-dev/geometry/clade-performance.md`, R2 and the cook side of R8).
//!
//! The cook's level chains ([`crate::cook`]) end at each piece's coarsest level, so a prototype (a
//! branch with its twigs and leaves) costs its pieces however small it is on screen, and a plant
//! its placements. This module continues the hierarchy upward, as a cluster renderer's assemblies
//! do: levels of a whole prototype, then levels of the whole plant.
//!
//! ```text
//! the full prototype -> its bark curves and foliage pieces             (crate::anatomy, crate::skeleton)
//!   for a cell size, larger each time:
//!     tubes re-meshed around their curves, pieces nearer than a cell gathered
//!     bark widened and foliage scaled until each covers what the full prototype's covers
//!     from which pixel size on is it the same picture?                 (crate::picture)
//!   -> merged levels                                                   [`prototype_levels`]
//! the same over every placement's parts, against the full plant        [`proxy_levels`]
//! a level of the plant against the full plant, in colour and light     [`gate`]
//! the full plant from 16 views                                         [`mean_look`]
//! ```
//!
//! # What is accepted, and from where
//!
//! A level is the same picture at a pixel size when its coverage clears the cook's floor against
//! the full prototype ([`crate::acceptance`]: no worse than the full prototype moved a quarter
//! pixel) and its covered area is within [`MAX_AREA_CHANGE`] of it. Its **error is measured, not
//! estimated**: the smallest pixel size from which on that holds, times the pixel error the cut
//! chooses under, so the cut draws it exactly where it passes. The largest distance between the two
//! surfaces, which this replaced, said nothing about that: an aspen branch's 85 triangles were
//! allowed from 0.2 units of distance, four times later than 55 triangles pass now, and they had lost
//! a third of their cover where they were.
//!
//! Along a chain triangles fall and errors rise strictly: a level that passes no earlier than a
//! coarser one is left out, as is one that saves less than [`MIN_GAIN`].
//!
//! A merged level is drawn whole: the per-piece thinning that drops and enlarges pieces by their
//! size on screen does not reach it. So a chain starts at the first level that holds no more triangles
//! than the pieces themselves draw where it takes over (`drawn_by_pieces`).
//!
//! Deterministic: fixed orders, fixed views, sums in a fixed order.

use rayon::prelude::*;

use crate::acceptance::{Acceptance, Coverage};
use crate::anatomy::{joined, Anatomy, Balance, Recipe};
use crate::cook::DEFAULT_PIXEL_ERROR;
use crate::fidelity::{
    camera_for, compare, render, samples, srgb_to_linear, within_floor, Camera, Fidelity, Image,
    Light, Placement, Plant, Proto, Vertex, V3,
};
use crate::picture::{Cut, Cutout, Reference, Triangles};
use crate::report::{GateTry, MergedReport, MergedVerdict};
use crate::skeleton::{cross, length, sub};

/// A merged level may cover this much more or less than the full prototype (3%).
pub const MAX_AREA_CHANGE: f64 = 0.03;
/// A level is kept only with at most this share of the triangles of the one before.
pub const MIN_GAIN: (usize, usize) = (4, 5);
/// Bark may be this many pixels from where it grows, at most, where a level takes over. Cover does not
/// see it: a twig a few pixels beside its place covers as much as in it, and is another branch.
pub const MAX_BARK_MOVE: f32 = 0.75;
/// Each cell size is this many times the last.
const CELL_STEP: f32 = 1.25;
/// The first cell, in the smallest pixels the picture is measured at.
const FIRST_CELL: f32 = 2.0;
/// Most corrections of a level's covered area, and how close to the full one's ends them.
const AREA_STEPS: usize = 4;
const AREA_CLOSE: f64 = 0.004;

/// How a prototype's merge levels are made.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MergeOptions {
    /// The coverage bound, and the pixel error levels are chosen under.
    pub acceptance: Acceptance,
    /// See [`MAX_AREA_CHANGE`].
    pub max_area_change: f64,
    /// See [`MAX_BARK_MOVE`].
    pub max_bark_move: f32,
    /// The chain ends at a level of at most this many triangles.
    pub root_triangles: usize,
    /// How a cell size becomes geometry.
    pub recipe: Recipe,
}

impl MergeOptions {
    pub const DEFAULT: Self = Self {
        acceptance: Acceptance::DEFAULT,
        max_area_change: MAX_AREA_CHANGE,
        max_bark_move: MAX_BARK_MOVE,
        root_triangles: 16,
        recipe: Recipe::DEFAULT,
    };
}

/// One level above a prototype's pieces: its own vertices and triangles in the prototype's space,
/// and its error against the full prototype (module doc).
#[derive(Clone, Debug)]
pub struct MergedLevel {
    pub proto: Proto,
    pub error: f32,
}

/// What a chain is made from and measured against.
struct Whole<'a> {
    anatomy: Anatomy,
    picture: Reference,
    /// The full form's bark alone, and its foliage alone (`None`: it has none).
    roles: [Option<Reference>; 2],
    /// Per material, what cuts it out.
    masks: &'a [Option<Cutout>],
    opts: &'a MergeOptions,
}

impl Whole<'_> {
    fn cut<'a>(&'a self, form: &'a Proto) -> Cut<'a> {
        Cut {
            form,
            masks: self.masks,
        }
    }

    /// The level of cell size `cell`, covering what the full form does, and its bark and its foliage
    /// each covering what theirs do, but for one factor they share: gathered pieces hide more or
    /// less of the other role than the full form's do. Its foliage is given area by how it faces so
    /// that holds from every direction ([`Balance::facing`]). `balance` is where the correction
    /// starts and where it ended (the next cell's start).
    fn level(&self, cell: f32, balance: &mut Balance) -> Proto {
        let mut parts = self.anatomy.level(cell, &self.opts.recipe, balance);
        let both = self.roles.iter().all(Option::is_some);
        let along = self.picture.along();
        let mut shared = 1.0f64;
        for _ in 0..AREA_STEPS {
            let level = joined(&parts);
            let (whole, from) = self.picture.areas(&self.cut(&level));
            let (mut bark, mut foliage) = (whole, whole);
            if both {
                let share = |k: usize| {
                    self.roles[k]
                        .as_ref()
                        .map_or(1.0, |r| r.areas(&self.cut(&parts[k])).0 / shared)
                };
                (bark, foliage) = (share(0), share(1));
            }
            let uneven = from.iter().map(|r| (r - whole).abs()).fold(0.0, f64::max);
            let off = (bark - 1.0)
                .abs()
                .max((foliage - 1.0).abs())
                .max((whole - 1.0).abs());
            if off <= AREA_CLOSE && (uneven <= AREA_CLOSE || self.roles[1].is_none())
                || bark.min(foliage).min(whole) <= 0.0
            {
                break;
            }
            if self.roles[1].is_some() {
                let ratios: Vec<f64> = from.iter().map(|r| r / whole).collect();
                balance.face(&parts[1], &along, &ratios);
            }
            if both {
                // What is off beyond the roles' own shares is the overlap.
                let mean = 0.5 * (bark + foliage);
                shared = (shared * mean / whole).clamp(0.8, 1.25);
                (bark, foliage) = (bark * whole / mean, foliage * whole / mean);
            }
            // Bark covers by its width, a leaf by the square of its size.
            balance.bark = (balance.bark / bark as f32).clamp(0.25, 4.0);
            balance.foliage = (balance.foliage / (foliage as f32).sqrt()).clamp(0.5, 2.0);
            parts = self.anatomy.level(cell, &self.opts.recipe, balance);
        }
        joined(&parts)
    }

    /// The chain (module doc), finest first, and every level tried. `cheap(triangles, error)`:
    /// whether the first level is worth drawing where it takes over; from there on a level is drawn
    /// instead of the one before it, not of what `cheap` compares with.
    fn chain(&self, cheap: &dyn Fn(usize, f32) -> bool) -> (Vec<MergedLevel>, Vec<MergedReport>) {
        let a = self.opts.acceptance;
        let accepted = |c: &Coverage| c.accepted(&a) && c.area_within(self.opts.max_area_change);
        // Each kept level with its line in the report.
        let mut kept: Vec<(usize, MergedLevel)> = Vec::new();
        let mut report: Vec<MergedReport> = Vec::new();
        let Some(finest) = self.picture.finest() else {
            return (Vec::new(), report);
        };
        let mut cell = FIRST_CELL * finest;
        let mut balance = Balance::NONE;
        let mut last = usize::MAX;
        while cell <= CELL_STEP * self.picture.extent() {
            let tried = cell;
            cell *= CELL_STEP;
            // A level that could not be cheap at the nearest size it can pass at is not measured.
            let unbalanced: usize = self
                .anatomy
                .level(tried, &self.opts.recipe, &balance)
                .iter()
                .map(|p| p.tris.len())
                .sum();
            if unbalanced == 0
                || unbalanced * MIN_GAIN.1 > last.saturating_mul(MIN_GAIN.0)
                || (kept.is_empty() && !cheap(unbalanced, a.pixel_error * finest))
            {
                continue;
            }
            let proto = self.level(tried, &mut balance);
            let count = proto.tris.len();
            let (at, largest) = self.picture.nearest(&self.cut(&proto), accepted);
            let bent = if self.roles[0].is_some() {
                self.opts.recipe.bend * tried / self.opts.max_bark_move
            } else {
                0.0
            };
            let error = at.map_or(f32::INFINITY, |at| a.pixel_error * at.pixel.max(bent));
            let verdict = match (at, largest) {
                (Some(at), _) if kept.is_empty() && !cheap(count, error) => {
                    MergedVerdict::NotCheaper(at.coverage)
                }
                (Some(at), _) => MergedVerdict::Accepted(at.coverage),
                (None, Some(at)) if at.coverage.accepted(&a) => {
                    MergedVerdict::RefusedArea(at.coverage)
                }
                (None, Some(at)) => MergedVerdict::RefusedCoverage(at.coverage),
                (None, None) => break,
            };
            let line = report.len();
            report.push(MergedReport {
                cell: tried,
                triangles: count as u32,
                error,
                verdict,
            });
            if !matches!(verdict, MergedVerdict::Accepted(_)) {
                continue;
            }
            while kept.last().is_some_and(|(_, l)| l.error >= error) {
                if let Some((finer, _)) = kept.pop() {
                    if let MergedVerdict::Accepted(c) = report[finer].verdict {
                        report[finer].verdict = MergedVerdict::Redundant(c);
                    }
                }
            }
            kept.push((line, MergedLevel { proto, error }));
            last = count;
            if count <= self.opts.root_triangles {
                break;
            }
        }
        (kept.into_iter().map(|(_, l)| l).collect(), report)
    }
}

fn by_role(proto: &Proto, foliage: &[bool]) -> [Proto; 2] {
    [false, true].map(|leafy| {
        let mine: Vec<usize> = (0..proto.tris.len())
            .filter(|&ti| {
                foliage
                    .get(proto.tri_material[ti] as usize)
                    .copied()
                    .unwrap_or(false)
                    == leafy
            })
            .collect();
        crate::cook::sub_proto(proto, &mine)
    })
}

/// The merge levels of one prototype, finest first, and every level tried with its verdict.
///
/// - `full`: the prototype with every piece at its level 0, in the prototype's space.
///   Nothing is made from the pieces' coarser levels: they have already lost what a merged level
///   must keep.
/// - `drawn_by_pieces(px)`: the triangles the pieces themselves draw, each at the level and the
///   thinning density its rules give it, where one unit of the prototype covers `px` pixels. The
///   first level kept holds no more where it takes over (module doc).
/// - `foliage[m]`: whether material `m` is foliage; `masks[m]`: what cuts it out ([`Cutout::of`]; empty: nothing).
///   A level covers what the full prototype does with both cut out.
///
/// A level's error may be under the pieces' coarsest errors: from there on the pieces' coarser
/// levels are never the better choice, and the caller leaves them out ([`pieces_below`]).
pub fn prototype_levels(
    full: &Proto,
    drawn_by_pieces: &dyn Fn(f32) -> f64,
    foliage: &[bool],
    masks: &[Option<Cutout>],
    opts: &MergeOptions,
) -> (Vec<MergedLevel>, Vec<MergedReport>) {
    if full.tris.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let Some(picture) = Reference::of(&Cut { form: full, masks }) else {
        return (Vec::new(), Vec::new());
    };
    let roles = by_role(full, foliage).map(|p| Reference::of(&Cut { form: &p, masks }));
    let whole = Whole {
        anatomy: Anatomy::of(full, foliage),
        picture,
        roles,
        masks,
        opts,
    };
    let pixel_error = opts.acceptance.pixel_error;
    whole.chain(&|count, error| count as f64 <= drawn_by_pieces(pixel_error / error))
}

/// How many of a piece's levels (their errors in the prototype's units, finest first) stay below
/// merged levels that start at `first_merged`: the ones of a smaller error, at least one. The cut
/// needs errors that rise from the pieces to the merged levels; a piece's level past the first
/// merged one's error would push that level's error up to its own.
pub fn pieces_below(errors: &[f32], first_merged: Option<f32>) -> usize {
    let Some(limit) = first_merged else {
        return errors.len();
    };
    errors
        .iter()
        .take_while(|&&e| e < limit)
        .count()
        .max(1)
        .min(errors.len())
}

/// Most triangles of a plant's finest own level. Nearer than it reaches, the plant is its
/// placements' levels, which are culled and chosen one by one.
pub const PROXY_TRIANGLES: usize = 1 << 15;

/// The plant's own levels and how they were judged ([`proxy_levels`]).
#[derive(Clone, Debug, Default)]
pub struct ProxyLevels {
    /// Finest first, in the plant's space, errors in its units.
    pub levels: Vec<MergedLevel>,
    /// Every level tried by its cover.
    pub tried: Vec<MergedReport>,
    /// Per level gated: the last width it failed at and the width it passes from.
    pub gates: Vec<GateTry>,
}

/// The plant's own levels, finest first, for where it is small on screen: the parts of every
/// placement of `prototypes` (each in full) gathered as [`prototype_levels`] gathers one
/// prototype's, measured against the full plant from the gate's directions; then each gated
/// ([`gate`]) in colour and light too, at the width its cover allows and narrower ones until it
/// passes. The widest from which on it passes is where it takes over: its error is what projects to
/// [`PROXY_PIXEL_ERROR`] there. `materials`: the plant's, as the gate draws them.
pub fn proxy_levels(
    prototypes: &[Proto],
    placements: &[Placement],
    foliage: &[bool],
    materials: &[crate::fidelity::Material],
    opts: &MergeOptions,
) -> ProxyLevels {
    let along: Vec<V3> = gate_directions()
        .iter()
        .map(|&(yaw, pitch)| camera_for([0.0; 3], 1.0, 1.0, yaw, pitch, LOOK_FOV).forward())
        .collect();
    let split: Vec<[Proto; 2]> = prototypes.iter().map(|p| by_role(p, foliage)).collect();
    let all: Vec<&Proto> = prototypes.iter().collect();
    let masks = &Cutout::of(materials)[..];
    let Some(picture) = Reference::new(
        &Placed {
            prototypes: &all,
            placements,
            masks,
        },
        &along,
    ) else {
        return ProxyLevels::default();
    };
    let roles = [0, 1].map(|k| {
        Reference::new(
            &Placed {
                prototypes: &split.iter().map(|s| &s[k]).collect::<Vec<_>>(),
                placements,
                masks,
            },
            &along,
        )
    });
    let parts: Vec<Anatomy> = prototypes
        .par_iter()
        .map(|p| Anatomy::of(p, foliage))
        .collect();
    let mut anatomy = Anatomy::placed(&parts, placements);
    anatomy.weigh(&along);
    let whole = Whole {
        anatomy,
        picture,
        roles,
        masks,
        opts,
    };
    let (covering, tried) = whole.chain(&|count, _| count <= PROXY_TRIANGLES);

    let full = Plant {
        protos: prototypes.to_vec(),
        placements: placements.to_vec(),
        materials: materials.to_vec(),
    };
    let radius = full.sphere().1;
    let mut out = ProxyLevels {
        tried,
        ..ProxyLevels::default()
    };
    let mut pixels: Vec<u32> = Vec::new();
    let mut k = GATE_PIXEL as f32;
    while GATE_SAMPLES / k >= GATE_MIN_PIXELS {
        let step = (k / 4.0).round() as u32 * 4;
        if pixels.last() != Some(&step) {
            pixels.push(step);
        }
        k *= GATE_STEP;
    }
    if covering.is_empty() {
        return out;
    }
    let truth = Gate::of(&full, GATE_SAMPLES, pixels);
    for level in covering {
        let widest = pixels_within_error(radius, level.error);
        let rep = Plant::single(level.proto.clone(), materials.to_vec());
        let tries: Vec<GateTry> = truth
            .judge(&rep)
            .into_iter()
            .filter(|t| t.pixels <= widest * 1.001)
            .collect();
        let passes = tries.iter().rposition(|t| !t.passed()).map_or(0, |i| i + 1);
        // The report keeps the width that decided and the one that failed before it.
        out.gates.extend(
            tries
                .iter()
                .take(passes + 1)
                .skip(passes.saturating_sub(1))
                .copied(),
        );
        let Some(at) = tries.get(passes) else {
            continue;
        };
        let error = PROXY_PIXEL_ERROR * 2.0 * radius / at.pixels;
        while out.levels.last().is_some_and(|l| l.error >= error) {
            out.levels.pop();
        }
        out.levels.push(MergedLevel { error, ..level });
    }
    out
}

/// Every placed prototype's triangles, without holding them.
struct Placed<'a> {
    prototypes: &'a [&'a Proto],
    placements: &'a [Placement],
    masks: &'a [Option<Cutout>],
}

impl Triangles for Placed<'_> {
    fn each(&self, to: &mut dyn FnMut([V3; 3])) {
        self.each_cut(&mut |t, _| to(t));
    }

    fn each_cut<'a>(&'a self, to: &mut dyn FnMut([V3; 3], Option<([[f32; 2]; 3], &'a Cutout)>)) {
        let mut at: Vec<V3> = Vec::new();
        for pl in self.placements {
            let Some(proto) = self.prototypes.get(pl.proto as usize) else {
                continue;
            };
            at.clear();
            at.extend(
                proto
                    .verts
                    .iter()
                    .map(|v| crate::skeleton::apply(&pl.m, v.p)),
            );
            for (t, &m) in proto.tris.iter().zip(&proto.tri_material) {
                let mask = self.masks.get(m as usize).and_then(Option::as_ref);
                to(
                    t.map(|i| at[i as usize]),
                    mask.map(|mask| (t.map(|i| proto.verts[i as usize].uv), mask)),
                );
            }
        }
    }
}

fn tri_area_vector(a: V3, b: V3, c: V3) -> V3 {
    cross(sub(b, a), sub(c, a)).map(|x| 0.5 * x)
}

/// `proto` placed by `m` appended to `out` (normals by the cofactor matrix; a mirrored placement
/// keeps its outward winding).
pub fn append_placed(out: &mut Proto, proto: &Proto, m: &[[f32; 4]; 3]) {
    let a = |r: usize, c: usize| m[r][c];
    let co = [
        [
            a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1),
            a(1, 2) * a(2, 0) - a(1, 0) * a(2, 2),
            a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0),
        ],
        [
            a(0, 2) * a(2, 1) - a(0, 1) * a(2, 2),
            a(0, 0) * a(2, 2) - a(0, 2) * a(2, 0),
            a(0, 1) * a(2, 0) - a(0, 0) * a(2, 1),
        ],
        [
            a(0, 1) * a(1, 2) - a(0, 2) * a(1, 1),
            a(0, 2) * a(1, 0) - a(0, 0) * a(1, 2),
            a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0),
        ],
    ];
    let sign = if crate::source::det3(m) < 0.0 {
        -1.0
    } else {
        1.0
    };
    let base = out.verts.len() as u32;
    for v in &proto.verts {
        let p: V3 = std::array::from_fn(|r| {
            m[r][0] * v.p[0] + m[r][1] * v.p[1] + m[r][2] * v.p[2] + m[r][3]
        });
        let n: V3 = std::array::from_fn(|r| {
            (co[r][0] * v.n[0] + co[r][1] * v.n[1] + co[r][2] * v.n[2]) * sign
        });
        let l = length(n).max(1e-20);
        out.verts.push(Vertex {
            p,
            n: n.map(|x| x / l),
            uv: v.uv,
        });
    }
    for t in &proto.tris {
        let t = if sign < 0.0 { [t[0], t[2], t[1]] } else { *t };
        out.tris.push(t.map(|i| i + base));
    }
    out.tri_material.extend_from_slice(&proto.tri_material);
}

/// The projected error the plant's proxy takes over under, in pixels: the pixel error every level
/// of the plant is chosen under (half a pixel), so the far field stays under one pixel of error.
pub const PROXY_PIXEL_ERROR: f32 = DEFAULT_PIXEL_ERROR;

/// The gate's cameras: this many yaws at each of [`GATE_PITCHES`] (the plan's 16 a distance).
pub const GATE_YAWS: u32 = 8;
pub const GATE_PITCHES: [f32; 2] = [0.0, -30.0];
/// The widest a plant is gated at, in pixels of its bounding diameter: nearer, it is its placements.
pub const GATE_MAX_PIXELS: f32 = 512.0;
/// Samples along the plant's bounding diameter, and the narrowest pixel's.
const GATE_SAMPLES: f32 = 2048.0;
const GATE_PIXEL: u32 = 4;
/// The image is this many times as wide as the plant.
const GATE_FRAME: f32 = 1.25;
/// Each width is about this many times the last.
const GATE_STEP: f32 = 1.2;
/// The narrowest width gated.
const GATE_MIN_PIXELS: f32 = 6.0;
/// Views drawn at once (each holds some tens of MB while it is drawn).
const GATE_AT_ONCE: usize = 8;

/// The width on screen, in pixels of the plant's bounding diameter (`2 x radius`), under which a
/// form whose error against the full plant is `error` projects under [`PROXY_PIXEL_ERROR`]; at most
/// [`GATE_MAX_PIXELS`] (a form with no error would otherwise take over at any size, ungated).
pub fn pixels_within_error(radius: f32, error: f32) -> f32 {
    if error <= 0.0 {
        return GATE_MAX_PIXELS;
    }
    (PROXY_PIXEL_ERROR * 2.0 * radius / error).min(GATE_MAX_PIXELS)
}

/// The gate's cameras, as yaw and pitch.
fn gate_directions() -> Vec<(f32, f32)> {
    GATE_PITCHES
        .iter()
        .flat_map(|&pitch| {
            (0..GATE_YAWS).map(move |k| {
                (
                    k as f32 * std::f32::consts::TAU / GATE_YAWS as f32,
                    pitch.to_radians(),
                )
            })
        })
        .collect()
}

/// The full plant as the gate compares its forms with it, at a set of widths.
///
/// Every width is read from one finely sampled picture a view, so a pixel is the mean of 16 samples
/// at the widest and of thousands at the narrow ones. (Eight jittered frames of four samples, as
/// before, are 32 a pixel at any width: 25 pixels wide, the full plant's own area moved by a quarter
/// pixel was off by up to 2.7%, and the 1.5% bound refused the plant itself; aspen_B, 16 views.)
struct Gate {
    /// Samples a side of the image, and a side of a pixel at each width, widest first.
    side: u32,
    pixels: Vec<u32>,
    diameter: f32,
    /// Per view: its camera, and per width the full plant's picture and its floor, the same picture
    /// moved a quarter of a pixel.
    views: Vec<(Camera, Vec<(Image, Fidelity)>)>,
}

/// `of` for every view, [`GATE_AT_ONCE`] at a time.
fn in_batches<T: Sync, R: Send>(items: &[T], of: impl Fn(&T) -> R + Sync) -> Vec<R> {
    items
        .chunks(GATE_AT_ONCE)
        .flat_map(|some| some.par_iter().map(&of).collect::<Vec<_>>())
        .collect()
}

impl Gate {
    /// The samples along the diameter for a width of `pixels`, and those of one pixel.
    fn sampling(pixels: f32) -> (f32, u32) {
        // A pixel's samples are a multiple of 4: a quarter of it is whole.
        let k = ((GATE_SAMPLES / pixels / GATE_PIXEL as f32).floor().max(1.0) as u32) * GATE_PIXEL;
        (pixels * k as f32, k)
    }

    fn of(full: &Plant, diameter: f32, pixels: Vec<u32>) -> Self {
        let (centre, radius) = full.sphere();
        // Whole pixels at every width are not needed: a last, partly sampled one is background.
        let side = (diameter * GATE_FRAME).ceil().max(8.0) as u32;
        let cameras: Vec<Camera> = gate_directions()
            .iter()
            .map(|&(yaw, pitch)| {
                camera_for(
                    centre,
                    radius,
                    diameter / side as f32,
                    yaw,
                    pitch,
                    std::f32::consts::FRAC_PI_4,
                )
            })
            .collect();
        let views = in_batches(&cameras, |cam| {
            let drawn = samples(full, cam, side, &Light::default());
            let at = pixels
                .iter()
                .map(|&k| {
                    let truth = drawn.image(k, 0);
                    let mut moved = drawn.image(k, k / 4);
                    // The moved picture may be one pixel larger; what is there is past the frame.
                    if moved.w != truth.w {
                        moved = cropped(&moved, truth.w);
                    }
                    let floor = compare(&moved, &truth);
                    (truth, floor)
                })
                .collect();
            (*cam, at)
        });
        Self {
            side,
            pixels,
            diameter,
            views,
        }
    }

    /// `rep` at every width, widest first.
    fn judge(&self, rep: &Plant) -> Vec<GateTry> {
        let measured: Vec<Vec<(Fidelity, Fidelity)>> = in_batches(&self.views, |(cam, at)| {
            let drawn = samples(rep, cam, self.side, &Light::default());
            self.pixels
                .iter()
                .zip(at)
                .map(|(&k, (truth, floor))| (compare(&drawn.image(k, 0), truth), *floor))
                .collect()
        });
        self.pixels
            .iter()
            .enumerate()
            .map(|(i, &k)| {
                let views: Vec<(Fidelity, Fidelity)> = measured.iter().map(|v| v[i]).collect();
                let within = views
                    .iter()
                    .filter(|(m, floor)| within_floor(m, floor))
                    .count() as u32;
                // The view to report: the first that fails, else the one nearest its floor.
                let margin = |(m, floor): &(Fidelity, Fidelity)| m.iou - floor.iou;
                let worst = views
                    .iter()
                    .find(|(m, floor)| !within_floor(m, floor))
                    .or_else(|| views.iter().min_by(|a, b| margin(a).total_cmp(&margin(b))))
                    .copied()
                    .unwrap_or_default();
                GateTry {
                    pixels: self.diameter / k as f32,
                    height: self.side.div_ceil(k),
                    views: views.len() as u32,
                    within,
                    worst: worst.0,
                    worst_floor: worst.1,
                }
            })
            .collect()
    }
}

/// The top left `w` x `w` pixels of `image`.
fn cropped(image: &Image, w: u32) -> Image {
    let at = |x: u32, y: u32| (y * image.w + x) as usize;
    let all = || (0..w).flat_map(|y| (0..w).map(move |x| (x, y)));
    Image {
        w,
        h: w,
        coverage: all().map(|(x, y)| image.coverage[at(x, y)]).collect(),
        rgb: all().map(|(x, y)| image.rgb[at(x, y)]).collect(),
    }
}

/// The fidelity gate of one form of a plant: `rep` against `full`, with `full`'s bounding diameter
/// `pixels` wide on screen, from the 16 cameras. A view is within the floor when `rep` is no worse
/// than `full` moved a quarter pixel, on coverage IoU, colour mean and p99, with its area within
/// 1.5% ([`within_floor`]). Both sides are drawn with `full`'s and `rep`'s own materials (the cook
/// gives both the source's base colours).
pub fn gate(full: &Plant, rep: &Plant, pixels: f32) -> GateTry {
    let (diameter, k) = Gate::sampling(pixels.max(1.0));
    Gate::of(full, diameter, vec![k])
        .judge(rep)
        .pop()
        .unwrap_or_default()
}

/// Bands of [`MeanLook::profile`].
pub const PROFILE_BANDS: usize = 8;
/// The mean look's views: [`GATE_YAWS`] yaws at each of [`GATE_PITCHES`], the plant's bounding
/// diameter filling an image this high, seen through a field of view narrow enough that a row of
/// the image is a height of the plant to within 5%.
pub const LOOK_HEIGHT: u32 = 256;
pub const LOOK_SS: u32 = 2;
pub const LOOK_FOV: f32 = 0.1;

/// A plant's mean look, for drawing it as a point with no baked views resident.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MeanLook {
    /// Linear mean albedo of what the views see.
    pub albedo: V3,
    /// The share of the views' pixels the plant covers (its bounding diameter fills the image).
    pub coverage: f32,
    /// The mean of the normals facing the views, weighted by projected area, in the plant's space
    /// (unnormalised: its length says how coherent the surface is). Not occluded.
    pub normal: V3,
    /// The area the views see over the area the plant's triangles project to: 1 when no surface
    /// hides another, lower the more the plant hides of itself (its mean openness).
    pub visibility: f32,
    /// Per band of the plant's height, base first: the covered area of the band over the band's
    /// height times the silhouette's width, the mean of the level views (0 to 1).
    pub profile: [f32; PROFILE_BANDS],
}

/// The mean look of `plant` (drawn with its materials' tints; the cook reads no textures). `None`
/// for a plant that draws nothing.
pub fn mean_look(plant: &Plant) -> Option<MeanLook> {
    if plant.triangles() == 0 {
        return None;
    }
    let (centre, radius) = plant.sphere();
    if radius.is_nan() || radius <= 0.0 {
        return None;
    }
    let (lo, hi) = plant.bounds();
    let tall = (hi[1] - lo[1]).max(1e-9);
    let h = LOOK_HEIGHT as usize;
    // A light with no direction: a pixel's colour is its albedo.
    let flat = Light {
        to_light: [0.0, 1.0, 0.0],
        ambient: 1.0,
    };
    let views = gate_directions();
    struct Seen {
        colour: [f64; 3],
        covered: f64,
        profile: Option<[f64; PROFILE_BANDS]>,
    }
    let seen: Vec<Seen> = views
        .par_iter()
        .map(|&(yaw, pitch)| {
            let cam = camera_for(centre, radius, 1.0, yaw, pitch, LOOK_FOV);
            let img = render(plant, &cam, LOOK_HEIGHT, LOOK_HEIGHT, LOOK_SS, &flat);
            let mut s = Seen {
                colour: [0.0; 3],
                covered: 0.0,
                profile: None,
            };
            for (rgb, &c) in img.rgb.iter().zip(&img.coverage) {
                // The resolved colour is the samples' linear mean over black: coverage times albedo.
                for k in 0..3 {
                    s.colour[k] += f64::from(srgb_to_linear(rgb[k] / 255.0));
                }
                s.covered += f64::from(c);
            }
            if pitch == 0.0 {
                let (mut band, mut rows, mut width) =
                    ([0.0f64; PROFILE_BANDS], [0u32; PROFILE_BANDS], 0usize);
                for y in 0..h {
                    let row = &img.coverage[y * h..(y + 1) * h];
                    if let (Some(first), Some(last)) = (
                        row.iter().position(|&c| c > 0.0),
                        row.iter().rposition(|&c| c > 0.0),
                    ) {
                        width = width.max(last - first + 1);
                    }
                    // The bounding diameter spans the image: a row is a height.
                    let world_y =
                        centre[1] + (h as f32 * 0.5 - y as f32 - 0.5) * 2.0 * radius / h as f32;
                    let t = (world_y - lo[1]) / tall;
                    if (0.0..1.0).contains(&t) {
                        let b = ((t * PROFILE_BANDS as f32) as usize).min(PROFILE_BANDS - 1);
                        band[b] += row.iter().map(|&c| f64::from(c)).sum::<f64>();
                        rows[b] += 1;
                    }
                }
                s.profile = Some(std::array::from_fn(|b| {
                    if rows[b] > 0 && width > 0 {
                        (band[b] / (f64::from(rows[b]) * width as f64)).min(1.0)
                    } else {
                        0.0
                    }
                }));
            }
            s
        })
        .collect();
    let covered: f64 = seen.iter().map(|s| s.covered).sum();
    if covered <= 0.0 {
        return None;
    }
    let albedo: V3 =
        std::array::from_fn(|k| (seen.iter().map(|s| s.colour[k]).sum::<f64>() / covered) as f32);
    let level: Vec<&[f64; PROFILE_BANDS]> =
        seen.iter().filter_map(|s| s.profile.as_ref()).collect();
    let profile: [f32; PROFILE_BANDS] = std::array::from_fn(|b| {
        (level.iter().map(|p| p[b]).sum::<f64>() / level.len().max(1) as f64) as f32
    });

    // The facing normals and the projected area, over the same views, without occlusion.
    let forwards: Vec<V3> = views
        .iter()
        .map(|&(yaw, pitch)| camera_for(centre, radius, 1.0, yaw, pitch, LOOK_FOV).forward())
        .collect();
    let forward_sum: V3 = std::array::from_fn(|k| forwards.iter().map(|f| f[k]).sum());
    let per_placement: Vec<([f64; 3], f64)> = plant
        .placements
        .par_iter()
        .map(|pl| {
            let proto = &plant.protos[pl.proto as usize];
            let world: Vec<V3> = proto
                .verts
                .iter()
                .map(|v| {
                    std::array::from_fn(|r| {
                        pl.m[r][0] * v.p[0] + pl.m[r][1] * v.p[1] + pl.m[r][2] * v.p[2] + pl.m[r][3]
                    })
                })
                .collect();
            let (mut normal, mut projected) = ([0.0f64; 3], 0.0f64);
            for t in &proto.tris {
                let a = tri_area_vector(
                    world[t[0] as usize],
                    world[t[1] as usize],
                    world[t[2] as usize],
                );
                let area = length(a);
                if area <= 0.0 {
                    continue;
                }
                // Facing a view: -sign(a . f) a / |a|, weighted by |a . f|; summed over the views.
                let toward =
                    -(a[0] * forward_sum[0] + a[1] * forward_sum[1] + a[2] * forward_sum[2]) / area;
                for k in 0..3 {
                    normal[k] += f64::from(toward * a[k]);
                }
                projected += forwards
                    .iter()
                    .map(|f| f64::from((a[0] * f[0] + a[1] * f[1] + a[2] * f[2]).abs()))
                    .sum::<f64>();
            }
            (normal, projected)
        })
        .collect();
    let projected: f64 = per_placement.iter().map(|p| p.1).sum();
    let normal: V3 = std::array::from_fn(|k| {
        if projected > 0.0 {
            (per_placement.iter().map(|p| p.0[k]).sum::<f64>() / projected) as f32
        } else {
            0.0
        }
    });
    // A pixel is (2 radius / height)^2 of the plant's units at its centre's depth.
    let pixel_area = f64::from(2.0 * radius / LOOK_HEIGHT as f32).powi(2);
    let visibility = if projected > 0.0 {
        (covered * pixel_area / projected).min(1.0) as f32
    } else {
        1.0
    };
    let pixels = (views.len() * h * h) as f64;
    Some(MeanLook {
        albedo,
        coverage: (covered / pixels) as f32,
        normal,
        visibility,
        profile,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fidelity::Material;

    fn quad(out: &mut Proto, centre: V3, half: f32, material: u32) {
        let base = out.verts.len() as u32;
        for (x, y) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            out.verts.push(Vertex {
                p: [centre[0] + x * half, centre[1] + y * half, centre[2]],
                n: [0.0, 0.0, 1.0],
                uv: [0.0; 2],
            });
        }
        out.tris
            .extend([[base, base + 1, base + 2], [base, base + 2, base + 3]]);
        out.tri_material.extend([material, material]);
    }

    /// A closed-sided tube along x: `sides` around, `segs` along, radius `r`, length `len`.
    fn tube(out: &mut Proto, sides: u32, segs: u32, r: f32, len: f32, material: u32) {
        let base = out.verts.len() as u32;
        for s in 0..=segs {
            for a in 0..sides {
                let t = a as f32 / sides as f32 * std::f32::consts::TAU;
                let n = [0.0, t.cos(), t.sin()];
                out.verts.push(Vertex {
                    p: [len * s as f32 / segs as f32, r * n[1], r * n[2]],
                    n,
                    uv: [0.0; 2],
                });
            }
        }
        for s in 0..segs {
            for a in 0..sides {
                let (i, j) = (base + s * sides + a, base + s * sides + (a + 1) % sides);
                out.tris
                    .extend([[i, j, j + sides], [i, j + sides, i + sides]]);
                out.tri_material.extend([material, material]);
            }
        }
    }

    /// A twig: a bark tube along x (material 0) with `leaves` leaf quads beside it (material 1).
    fn twig(leaves: usize) -> Proto {
        let mut p = Proto::default();
        tube(&mut p, 6, 12, 0.01, 2.0, 0);
        for i in 0..leaves {
            let x = 2.0 * (i as f32 + 0.5) / leaves as f32;
            quad(
                &mut p,
                [x, 0.06 + 0.01 * (i % 3) as f32, 0.002 * (i % 5) as f32],
                0.02,
                1,
            );
        }
        p
    }

    fn levels_of(
        p: &Proto,
        drawn: &dyn Fn(f32) -> f64,
        opts: &MergeOptions,
    ) -> (Vec<MergedLevel>, Vec<MergedReport>) {
        prototype_levels(p, drawn, &[false, true], &[], opts)
    }

    /// With the cook's own bounds: triangles fall and errors rise strictly along the chain, it ends
    /// in a handful of triangles, every kept level covers what the full prototype covers, bark and
    /// foliage each, and what is returned is what the report says was accepted.
    #[test]
    fn a_chain_falls_to_a_handful_of_triangles_and_keeps_its_cover() {
        let p = twig(256);
        let (levels, report) = levels_of(&p, &|_| f64::MAX, &MergeOptions::DEFAULT);
        let accepted: Vec<&MergedReport> = report
            .iter()
            .filter(|r| matches!(r.verdict, MergedVerdict::Accepted(_)))
            .collect();
        assert_eq!(
            accepted
                .iter()
                .map(|r| (r.triangles, r.error))
                .collect::<Vec<_>>(),
            levels
                .iter()
                .map(|l| (l.proto.tris.len() as u32, l.error))
                .collect::<Vec<_>>()
        );
        assert!(
            levels.len() >= 3 && levels.last().unwrap().proto.tris.len() <= 40,
            "{report:?}"
        );
        for w in levels.windows(2) {
            assert!(w[1].proto.tris.len() < w[0].proto.tris.len() && w[1].error > w[0].error);
        }
        for r in &accepted {
            let MergedVerdict::Accepted(c) = r.verdict else {
                unreachable!()
            };
            assert!(
                c.accepted(&Acceptance::DEFAULT) && c.area_within(MAX_AREA_CHANGE),
                "{c:?}"
            );
        }
        // The whole keeps its cover; each role keeps its own but for what the other hides of it.
        let whole = Reference::of(&p).unwrap();
        let full = by_role(&p, &[false, true]).map(|r| Reference::of(&r).unwrap());
        for l in &levels {
            let area = whole.areas(&l.proto).0;
            assert!(
                (area - 1.0).abs() < 0.03,
                "{} triangles: {area}",
                l.proto.tris.len()
            );
            for (role, full) in by_role(&l.proto, &[false, true]).iter().zip(&full) {
                let area = full.areas(role).0;
                assert!(
                    (area - 1.0).abs() < 0.12,
                    "{} triangles: {area}",
                    l.proto.tris.len()
                );
            }
            assert!(
                l.proto
                    .tris
                    .iter()
                    .flatten()
                    .all(|&i| (i as usize) < l.proto.verts.len())
                    && l.proto.tris.len() == l.proto.tri_material.len()
            );
        }
        // The same input gives the same output.
        let again = levels_of(&p, &|_| f64::MAX, &MergeOptions::DEFAULT);
        assert_eq!(again.1, report);
        assert_eq!(
            again.0.last().unwrap().proto.tris,
            levels.last().unwrap().proto.tris
        );
    }

    /// Leaves cut to a round spot, on quads four times the size: a merged level covers what is left of them, not
    /// the quads.
    #[test]
    fn a_cut_out_twigs_levels_cover_what_the_cut_out_leaves() {
        let mut p = Proto::default();
        tube(&mut p, 6, 12, 0.01, 2.0, 0);
        for i in 0..256 {
            let at = p.verts.len();
            quad(
                &mut p,
                [
                    2.0 * (i as f32 + 0.5) / 256.0,
                    0.06 + 0.01 * (i % 3) as f32,
                    0.002 * (i % 5) as f32,
                ],
                0.02,
                1,
            );
            for (v, uv) in
                p.verts[at..]
                    .iter_mut()
                    .zip([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
            {
                v.uv = uv;
            }
        }
        let texels = (0..32 * 32)
            .map(|i| {
                [
                    1.0,
                    1.0,
                    1.0,
                    f32::from(u8::from(
                        ((i % 32) as f32 - 15.5).hypot((i / 32) as f32 - 15.5) < 8.0,
                    )),
                ]
            })
            .collect();
        let leaf = Material {
            albedo: Some(crate::fidelity::Texture {
                w: 32,
                h: 32,
                texels,
            }),
            alpha_cutoff: Some(0.5),
            ..Material::default()
        };
        let masks = Cutout::of(&[Material::default(), leaf]);
        assert!(
            Cut {
                form: &by_role(&p, &[false, true])[1],
                masks: &masks
            }
            .kept()
                < 0.3
        );
        let (levels, _) = prototype_levels(
            &p,
            &|_| f64::MAX,
            &[false, true],
            &masks,
            &MergeOptions::DEFAULT,
        );
        assert!(levels.len() >= 2);
        let seen = Reference::of(&Cut {
            form: &p,
            masks: &masks,
        })
        .unwrap();
        for l in &levels {
            let area = seen
                .areas(&Cut {
                    form: &l.proto,
                    masks: &masks,
                })
                .0;
            assert!(
                (area - 1.0).abs() < 0.03,
                "{} triangles: {area}",
                l.proto.tris.len()
            );
        }
    }

    /// An error is where the picture passes: at that pixel size the per-piece measure of the
    /// acceptance agrees.
    #[test]
    fn a_levels_error_is_the_pixel_it_passes_at() {
        let p = twig(128);
        let (levels, _) = levels_of(&p, &|_| f64::MAX, &MergeOptions::DEFAULT);
        let at = |q: &Proto| -> Vec<V3> { q.verts.iter().map(|v| v.p).collect() };
        let long = Reference::of(&p).unwrap().extent();
        let mut compared = 0;
        for l in &levels {
            let px = l.error / DEFAULT_PIXEL_ERROR;
            // One pixel grid decides nothing for a twig a few pixels long.
            if px > long / 12.0 {
                continue;
            }
            let c = crate::acceptance::measure(
                &at(&p),
                &p.tris,
                &at(&l.proto),
                &l.proto.tris,
                px,
                0.02,
            );
            assert!(
                c.iou > c.floor - 0.03 && c.area_within(0.05),
                "{} triangles at {px}: {c:?}",
                l.proto.tris.len()
            );
            compared += 1;
        }
        assert!(compared >= 3, "{compared}");
    }

    /// Only a level of no more triangles than the pieces draw where it takes over is kept.
    #[test]
    fn a_level_the_pieces_undercut_is_left_out() {
        let p = twig(256);
        let (all, _) = levels_of(&p, &|_| f64::MAX, &MergeOptions::DEFAULT);
        let (few, report) = levels_of(&p, &|_| 100.0, &MergeOptions::DEFAULT);
        assert!(
            !few.is_empty() && few.len() < all.len(),
            "{} of {}",
            few.len(),
            all.len()
        );
        assert!(few.iter().all(|l| l.proto.tris.len() <= 100), "{report:?}");
        assert!(levels_of(&p, &|_| 0.0, &MergeOptions::DEFAULT).0.is_empty());
        assert!(prototype_levels(
            &Proto::default(),
            &|_| f64::MAX,
            &[],
            &[],
            &MergeOptions::DEFAULT
        )
        .0
        .is_empty());
    }

    /// The pieces' levels end below the first merged level; without one they all stay.
    #[test]
    fn the_pieces_levels_end_under_the_merged_ones() {
        let errors = [0.0, 0.01, 0.05, 1.2];
        assert_eq!(pieces_below(&errors, Some(0.02)), 2);
        assert_eq!(pieces_below(&errors, Some(0.0)), 1);
        assert_eq!(pieces_below(&errors, None), 4);
        assert_eq!(pieces_below(&[], Some(0.1)), 0);
    }

    /// The plant's own levels are gated ones, no larger than the bound, their errors rising.
    #[test]
    fn a_plants_own_levels_passed_the_gate() {
        let p = twig(48);
        let placements: Vec<Placement> = (0..12)
            .map(|k| {
                let (s, c) = (k as f32 * 0.52).sin_cos();
                Placement {
                    proto: 0,
                    m: [
                        [c, 0.0, s, 0.0],
                        [0.3, 1.0, 0.0, 0.25 * k as f32],
                        [-s, 0.0, c, 0.0],
                    ],
                }
            })
            .collect();
        let made = proxy_levels(
            &[p],
            &placements,
            &[false, true],
            &green(),
            &MergeOptions::DEFAULT,
        );
        assert!(!made.levels.is_empty(), "{:?}", made.gates);
        assert!(made.gates.iter().filter(|g| g.passed()).count() >= made.levels.len());
        for w in made.levels.windows(2) {
            assert!(w[1].proto.tris.len() < w[0].proto.tris.len() && w[1].error > w[0].error);
        }
        assert!(
            made.levels[0].proto.tris.len() < 12 * (48 * 2 + 6 * 12 * 2),
            "{}",
            made.levels[0].proto.tris.len()
        );
        let none = proxy_levels(&[], &[], &[], &[], &MergeOptions::DEFAULT);
        assert!(none.levels.is_empty() && none.gates.is_empty());
    }

    /// A placed prototype keeps its normals and its winding outward, a mirrored one too.
    #[test]
    fn a_mirrored_placement_stays_outward() {
        let mut one = Proto::default();
        quad(&mut one, [3.5, 0.0, 0.0], 4.0, 0);
        for s in [2.0f32, -3.0] {
            let mut placed = Proto::default();
            append_placed(
                &mut placed,
                &one,
                &[
                    [s, 0.0, 0.0, 50.0],
                    [0.0, s.abs(), 0.0, 0.0],
                    [0.0, 0.0, s.abs(), 0.0],
                ],
            );
            for t in &placed.tris {
                let at = t.map(|i| placed.verts[i as usize].p);
                assert!(tri_area_vector(at[0], at[1], at[2])[2] > 0.0);
            }
            assert!(placed.verts.iter().all(|v| v.n[2] > 0.99));
        }
    }

    fn green() -> Vec<Material> {
        vec![
            Material {
                tint: [0.4, 0.2, 0.1],
                ..Material::default()
            },
            Material {
                tint: [0.1, 0.6, 0.1],
                ..Material::default()
            },
        ]
    }

    /// The gate passes a plant against itself at every camera and fails one moved by a tenth of
    /// its size; the proxy's size follows its error.
    #[test]
    fn the_gate_passes_the_plant_itself_and_fails_a_moved_one() {
        let full = Plant::single(twig(64), green());
        let same = gate(&full, &full, 48.0);
        assert_eq!((same.views, same.within, same.height), (16, 16, 60));
        let mut moved = full.clone();
        moved.placements[0].m[1][3] = 0.2;
        let off = gate(&full, &moved, 48.0);
        assert!(off.within < off.views, "{off:?}");
        assert!(
            off.worst.iou < off.worst_floor.iou || off.worst.mean_abs > off.worst_floor.mean_abs,
            "{off:?}"
        );
        // Half a pixel of error: a plant 10 units across with 0.1 of error is 50 px wide.
        assert!((pixels_within_error(5.0, 0.1) - 50.0).abs() < 1e-3);
        assert_eq!(pixels_within_error(5.0, 0.0), GATE_MAX_PIXELS);
        assert_eq!(pixels_within_error(5.0, 1e-9), GATE_MAX_PIXELS);
    }

    /// A crown of crossed green quads over a thin brown trunk: the look is mostly the crown's
    /// colour, the upper bands are covered and the lower ones are a trunk's width.
    #[test]
    fn the_mean_look_follows_the_plant() {
        let mut p = Proto::default();
        let wall =
            |out: &mut Proto, half_width: f32, y0: f32, y1: f32, along_z: bool, material: u32| {
                let base = out.verts.len() as u32;
                for (s, y) in [(-1.0f32, y0), (1.0, y0), (1.0, y1), (-1.0, y1)] {
                    let (p, n) = if along_z {
                        ([0.0, y, s * half_width], [1.0, 0.0, 0.0])
                    } else {
                        ([s * half_width, y, 0.0], [0.0, 0.0, 1.0])
                    };
                    out.verts.push(Vertex { p, n, uv: [0.0; 2] });
                }
                out.tris
                    .extend([[base, base + 1, base + 2], [base, base + 2, base + 3]]);
                out.tri_material.extend([material, material]);
            };
        for along_z in [false, true] {
            wall(&mut p, 0.05, 0.0, 1.0, along_z, 0);
            wall(&mut p, 0.5, 1.0, 2.0, along_z, 1);
        }
        let plant = Plant::single(p, green());
        let look = mean_look(&plant).expect("a look");
        assert!(
            look.albedo[1] > look.albedo[0] && look.albedo[1] > 0.4 && look.albedo[1] <= 0.6 + 1e-3,
            "{look:?}"
        );
        assert!(look.coverage > 0.01 && look.coverage < 0.5, "{look:?}");
        assert!(
            look.profile[6] > 0.6 && look.profile[1] < 0.3 && look.profile[1] > 0.02,
            "{look:?}"
        );
        assert!(look.visibility > 0.3 && look.visibility <= 1.0, "{look:?}");
        assert!(
            look.normal.iter().all(|x| x.is_finite()) && length(look.normal) <= 1.0 + 1e-4,
            "{look:?}"
        );
        assert_eq!(mean_look(&plant), Some(look), "deterministic");
        assert!(mean_look(&Plant::default()).is_none());
    }
}
