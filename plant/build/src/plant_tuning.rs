//! What the cook chooses for one plant (`docs/public/docs/engine-dev/geometry/clade.md`, "As built", M8): the twig cap, the
//! foliage thinning size, the survivors' enlargement exponents and the twig width ([`PlantTuning`]),
//! stored in the `.clade` header and read by the decision ([`PieceKind::plant`]).
//!
//! Thinning keeps a thinned set's expected area by enlarging its survivors. That holds while pieces
//! do not share pixels; where they do (beech's twigs crossing within a pixel) the plant reads too
//! large, by an amount no rule from one piece predicts (an independent-overlap model overcorrected
//! every plant; `study20_overlap`, `study21_twig`). Wider twigs also move bark colour into more
//! pixels (birch's white bark), and thinning noise on high-contrast plants (heather, oak) crosses the
//! gate's colour and p99 floor. So the cook measures, per plant:
//!
//! 1. **Twig cap:** the smallest of [`TWIG_CAPS`] whose triangles at the hand-over fit
//!    [`BUDGET`] or come within 5% of the largest cap's (quality first, the budget bounding it).
//! 2. **Exponents:** twigs bisected with leaves unthinned, then leaves, so the thinned plant covers
//!    what the full plant covers, the mean of each view's ratio over the hand-over, 50% and 25% views ([`STEPS`] halvings
//!    each over [`EXPONENT_RANGE`], ending on the 1/256 grid; 1 when it moves the cover under [`MIN_EFFECT`]).
//! 3. **Thinning size:** the largest of [`PART_PX`] at which every hand-over view is within the
//!    gate's floor (IoU, colour mean, p99 no worse than the full plant moved a quarter pixel; area
//!    within 1.5%) and the hand-over triangles fit [`BUDGET`]; when none is, the one with the most
//!    views within the floor (the largest of equals). The leaf exponent is solved again at it.
//! 4. **Twig width:** when a 25% view is outside the floor at the setting's width, the largest
//!    narrower one of [`TWIG_PX`] at which every 25% view is within it, no fewer of the other views
//!    are, and the hand-over triangles fit [`BUDGET`]; when none is, the setting alone. The exponents
//!    are not solved again, as for a width set in the edit layer.
//!
//! # Views and cost
//!
//! - Hand-over: the plant's diameter [`SHARE`] of the gate's [`GATE_HEIGHT`]-pixel image at 45
//!   degrees, rendered as the central [`HEIGHT`] pixels (same eye, same pixels a unit), yaws 0, 90,
//!   180, 270 at pitches 0 and -30: 8 views, [`FRAMES`] temporal frames.
//! - 50% and 25% of the hand-over distance: the gate's whole image, yaws 0 and 180 at pitch 0 and 90
//!   and 270 at -30: 4 views each, [`NEAR_FRAMES`] frames.
//! - Materials: the source's base colours without textures (the cook reads no textures; both sides
//!   of every comparison are drawn alike).
//! - Deterministic: fixed views, fixed steps, sums in view order.

use crate::cook::{
    apply, choose_at, from_asset, roles, Cooked, Role, Thinning, DEFAULT_PIXEL_ERROR,
};
use crate::fidelity::{
    camera_for, compare, quarter_pixel_moved, render_resolved, render_temporal, within_floor,
    Camera, Fidelity, Image, Light, Material, Plant,
};
use helio_clade_format::cooked::Clade;
use helio_clade_format::source::MaterialRole;
use helio_clade_format::thinning::{
    quantize_exponent, PlantTuning, EXPONENT_RANGE, PART_PX, TWIG_CAPS, TWIG_PX,
};
use rayon::prelude::*;

/// The hand-over: the plant's diameter as a share of the gate's image height (the plan's 200 of 720).
pub const SHARE: f32 = 200.0 / 720.0;
pub const GATE_HEIGHT: u32 = 768;
/// The hand-over views render the central [`HEIGHT`] pixels of the gate's image (the plant's 213 fit).
pub const HEIGHT: u32 = 384;
pub const SS: u32 = 2;
pub const FRAMES: u32 = 8;
pub const NEAR_FRAMES: u32 = 4;
pub const STEPS: u32 = 8;
/// The least change of cover over the whole exponent range that says anything about the exponent. Below it the
/// views hardly thin the pieces (a plant of few large leaves), so what decides is the other pieces' error; the
/// exponent then lands on an end of its range and is wrong where the thinning does begin: a young hornbeam's
/// leaves moved the cover by 0.0011, got 0.5, and the tree covered 0.83 of itself at 50 pixels.
pub const MIN_EFFECT: f64 = 0.005;
/// Triangles a canopy plant may draw at its hand-over (plan: 8 M over about 22 plants).
pub const BUDGET: f64 = 364_000.0;

struct View {
    cam: Camera,
    h: u32,
    frames: u32,
}

fn views(pieces: &Plant) -> (Vec<View>, Vec<View>) {
    let (c, r) = pieces.sphere();
    let fov = std::f32::consts::FRAC_PI_4;
    let crop = GATE_HEIGHT as f32 / HEIGHT as f32;
    let crop_fov = 2.0 * ((fov * 0.5).tan() / crop).atan();
    let hand_over: Vec<View> = [0.0f32, -30.0]
        .iter()
        .flat_map(|&p| [0.0f32, 90.0, 180.0, 270.0].map(move |y| (y, p)))
        .map(|(y, p)| View {
            cam: camera_for(c, r, SHARE * crop, y.to_radians(), p.to_radians(), crop_fov),
            h: HEIGHT,
            frames: FRAMES,
        })
        .collect();
    let near: Vec<View> = [2.0f32, 4.0]
        .iter()
        .flat_map(|&k| {
            [
                (0.0f32, 0.0f32),
                (180.0, 0.0),
                (90.0, -30.0),
                (270.0, -30.0),
            ]
            .map(move |(y, p)| (k, y, p))
        })
        .map(|(k, y, p)| View {
            cam: camera_for(c, r, SHARE * k, y.to_radians(), p.to_radians(), fov),
            h: GATE_HEIGHT,
            frames: NEAR_FRAMES,
        })
        .collect();
    (hand_over, near)
}

fn covered(img: &Image) -> f64 {
    img.coverage.iter().map(|&v| v as f64).sum()
}

/// Triangles the plant draws at its hand-over with `tuning` (the mean over the 8 hand-over views,
/// [`Thinning::DEFAULT`], [`DEFAULT_PIXEL_ERROR`], frame 0): what [`BUDGET`] bounds.
/// `cooked.plant` is ignored.
pub fn hand_over_triangles(
    pieces: &Plant,
    cooked: &Cooked,
    roles: &[Role],
    tuning: PlantTuning,
) -> f64 {
    let t: Vec<u64> = views(pieces)
        .0
        .par_iter()
        .map(|v| {
            choose_at(
                pieces,
                cooked,
                roles,
                &v.cam,
                v.h,
                DEFAULT_PIXEL_ERROR,
                &Thinning::DEFAULT,
                Some(0),
                tuning,
            )
            .iter()
            .zip(&pieces.placements)
            .filter(|(c, _)| c.scale > 0.0)
            .map(|(c, p)| cooked.chains[p.proto as usize][c.rep].proto.tris.len() as u64)
            .sum()
        })
        .collect();
    t.iter().sum::<u64>() as f64 / t.len().max(1) as f64
}

/// [`hand_over_triangles`] of a cooked plant with the tuning it is stored with (the cook's choice
/// and the edit layer's overrides over it).
pub fn hand_over_of(clade: &Clade) -> f64 {
    // The level choice reads no material: placeholders, with the roles from the file.
    let (pieces, cooked) = from_asset(clade, vec![Material::default(); clade.materials.len()]);
    let foliage: Vec<bool> = clade
        .materials
        .iter()
        .map(|m| m.role == MaterialRole::Foliage)
        .collect();
    hand_over_triangles(&pieces, &cooked, &roles(&pieces, &foliage), clade.tuning)
}

/// The plant's [`PlantTuning`], chosen as the module says. `cooked.plant` is ignored.
pub fn solve(pieces: &Plant, cooked: &Cooked, roles: &[Role]) -> PlantTuning {
    let light = Light::default();
    let pe = DEFAULT_PIXEL_ERROR;
    let (hand_over, near) = views(pieces);
    let all: Vec<&View> = hand_over.iter().chain(&near).collect();
    let thinned = |v: &View, thin: &Thinning, plant: PlantTuning| {
        render_temporal(
            &|f| {
                apply(
                    pieces,
                    cooked,
                    &choose_at(pieces, cooked, roles, &v.cam, v.h, pe, thin, Some(f), plant),
                )
            },
            &v.cam,
            v.h,
            v.h,
            SS,
            v.frames,
            &light,
        )
        .resolved
    };
    let triangles = |plant: PlantTuning| hand_over_triangles(pieces, cooked, roles, plant);
    let thin = Thinning::DEFAULT;
    let mut plant = PlantTuning::NONE;

    // 1. Twig cap.
    let largest = triangles(PlantTuning {
        twig_cap: TWIG_CAPS[TWIG_CAPS.len() - 1],
        ..plant
    });
    plant.twig_cap = TWIG_CAPS
        .iter()
        .copied()
        .find(|&cap| {
            let t = triangles(PlantTuning {
                twig_cap: cap,
                ..plant
            });
            t <= BUDGET || t <= 1.05 * largest
        })
        .unwrap_or(TWIG_CAPS[TWIG_CAPS.len() - 1]);

    // 2. Exponents, over every view.
    // The mean of each view's ratio: a sum over views would weigh the near views by their many more pixels
    // and leave the hand-over under-covered (heather 0.97, `study33_heather_twig`).
    let full: Vec<f64> = all
        .par_iter()
        .map(|v| {
            covered(&render_resolved(
                pieces, &v.cam, v.h, v.h, SS, v.frames, &light,
            ))
        })
        .collect();
    let ratio = |thin: &Thinning, plant: PlantTuning| -> f64 {
        let c: Vec<f64> = all
            .par_iter()
            .map(|v| covered(&thinned(v, thin, plant)))
            .collect();
        c.iter()
            .zip(&full)
            .map(|(c, f)| c / f.max(1e-12))
            .sum::<f64>()
            / c.len().max(1) as f64
    };
    let twigs_only = Thinning {
        min_part_px: 0.0,
        ..thin
    };
    plant.exponents[1] = solve_exponent(&|e| {
        ratio(
            &twigs_only,
            PlantTuning {
                exponents: [1.0, e],
                ..plant
            },
        )
    });
    let leaf_at = |plant: PlantTuning| {
        solve_exponent(&|e| {
            ratio(
                &thin,
                PlantTuning {
                    exponents: [e, plant.exponents[1]],
                    ..plant
                },
            )
        })
    };
    plant.exponents[0] = leaf_at(plant);

    // 3. Thinning size: views within the floor at the hand-over.
    // Each view's full plant and its quarter-pixel floor.
    let references = |views: &[View]| -> (Vec<Image>, Vec<Fidelity>) {
        let truth: Vec<Image> = views
            .par_iter()
            .map(|v| {
                render_temporal(&|_| pieces.clone(), &v.cam, v.h, v.h, SS, v.frames, &light)
                    .resolved
            })
            .collect();
        let floors = views
            .par_iter()
            .zip(&truth)
            .map(|(v, t)| {
                compare(
                    &render_resolved(
                        pieces,
                        &quarter_pixel_moved(&v.cam, pieces.sphere().0, v.h),
                        v.h,
                        v.h,
                        SS,
                        v.frames,
                        &light,
                    ),
                    t,
                )
            })
            .collect();
        (truth, floors)
    };
    let within = |views: &[View], of: &(Vec<Image>, Vec<Fidelity>), plant: PlantTuning| -> usize {
        views
            .par_iter()
            .zip(&of.0)
            .zip(&of.1)
            .filter(|((v, t), floor)| within_floor(&compare(&thinned(v, &thin, plant), t), floor))
            .count()
    };
    let at_hand_over = references(&hand_over);
    let plant = 'part: {
        let mut best: Option<(usize, PlantTuning)> = None;
        for &part in PART_PX.iter() {
            let mut p = PlantTuning {
                part_px: part,
                ..plant
            };
            if part != PART_PX[0] {
                p.exponents[0] = leaf_at(p);
            }
            let n = within(&hand_over, &at_hand_over, p);
            if n == hand_over.len() && triangles(p) <= BUDGET {
                break 'part p;
            }
            if best.is_none_or(|(b, _)| n > b) {
                best = Some((n, p));
            }
        }
        best.map_or(plant, |(_, p)| p)
    };

    // 4. Twig width: the 50% views, then the 25% ones.
    let (half, quarter) = near.split_at(near.len() / 2);
    let at_quarter = references(quarter);
    let mut others: Option<(Vec<Image>, Vec<Fidelity>)> = None;
    let twig_px = choose_twig_px(quarter.len(), |width| {
        let p = PlantTuning {
            twig_px: width,
            ..plant
        };
        let nearest = within(quarter, &at_quarter, p);
        // A width that cannot be chosen is not measured further.
        if nearest < quarter.len() && width > 0.0 {
            return TwigTrial {
                nearest,
                others: 0,
                triangles: f64::INFINITY,
            };
        }
        // The setting's width passing them all ends the choice: nothing else is needed.
        if nearest == quarter.len() && width == 0.0 {
            return TwigTrial {
                nearest,
                others: 0,
                triangles: 0.0,
            };
        }
        let at_half = others.get_or_insert_with(|| references(half));
        TwigTrial {
            nearest,
            others: within(&hand_over, &at_hand_over, p) + within(half, at_half, p),
            triangles: triangles(p),
        }
    });
    PlantTuning { twig_px, ..plant }
}

/// The exponent at which `ratio`, the thinned plant's cover over the full plant's, is 1: [`STEPS`] halvings
/// of [`EXPONENT_RANGE`], its nearer end when neither end reaches 1. Exactly 1 when the whole range moves
/// the cover by less than [`MIN_EFFECT`].
fn solve_exponent(ratio: &dyn Fn(f32) -> f64) -> f32 {
    let (mut lo, mut hi) = EXPONENT_RANGE;
    let (at_lo, at_hi) = (ratio(lo), ratio(hi));
    if (at_hi - at_lo).abs() < MIN_EFFECT {
        return 1.0;
    }
    if at_lo >= 1.0 {
        return lo;
    }
    if at_hi <= 1.0 {
        return hi;
    }
    for _ in 0..STEPS {
        let mid = 0.5 * (lo + hi);
        if ratio(mid) > 1.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    quantize_exponent(0.5 * (lo + hi))
}

/// One twig width tried on a plant.
#[derive(Clone, Copy)]
struct TwigTrial {
    /// 25% views within the floor.
    nearest: usize,
    /// Hand-over and 50% views within the floor.
    others: usize,
    /// Triangles drawn at the hand-over.
    triangles: f64,
}

/// Step 4's choice. `trial(0.0)` is the setting's own width: 0 (the setting alone) when all of the
/// `nearest_views` pass at it; otherwise the largest narrower width of [`TWIG_PX`] that passes them
/// all, loses no other view and fits [`BUDGET`]; 0 when none does.
fn choose_twig_px(nearest_views: usize, mut trial: impl FnMut(f32) -> TwigTrial) -> f32 {
    let setting = trial(0.0);
    if setting.nearest == nearest_views {
        return 0.0;
    }
    TWIG_PX[1..]
        .iter()
        .copied()
        .find(|&width| {
            let t = trial(width);
            t.nearest == nearest_views && t.others >= setting.others && t.triangles <= BUDGET
        })
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small leaves on a grid through a cube: each is about half a pixel at the hand-over, so the
    /// growth cap sets how many of them are drawn.
    #[test]
    fn a_larger_growth_cap_draws_no_more_at_the_hand_over() {
        use crate::cook::{PieceShape, Rep};
        use crate::fidelity::{Material, Placement, Proto, Vertex};
        let vertex = |x: f32, y: f32| Vertex {
            p: [x, y, 0.0],
            n: [0.0, 0.0, 1.0],
            uv: [0.0; 2],
        };
        let leaf = Proto {
            verts: vec![vertex(0.0, 0.0), vertex(0.003, 0.0), vertex(0.0, 0.003)],
            tris: vec![[0, 1, 2]],
            tri_material: vec![0],
        };
        let step = |i: u32| i as f32 / 9.0 - 0.5;
        let placements = (0..1000)
            .map(|i| {
                let mut m = Placement::IDENTITY;
                (m[0][3], m[1][3], m[2][3]) = (step(i % 10), step(i / 10 % 10), step(i / 100));
                Placement { proto: 0, m }
            })
            .collect();
        let pieces = Plant {
            protos: vec![leaf.clone()],
            placements,
            materials: vec![Material::default()],
        };
        let cooked = Cooked {
            chains: vec![vec![Rep {
                proto: leaf,
                error: 0.0,
                grow: 1.0,
                widen: 1.0,
            }]],
            shapes: vec![PieceShape {
                centre: [0.0015, 0.0015, 0.0],
                radius: 0.0022,
                ..PieceShape::default()
            }],
            materials: vec![Material::default()],
            plant: PlantTuning::NONE,
        };
        let count = |max_boost| {
            hand_over_triangles(
                &pieces,
                &cooked,
                &[Role::Foliage],
                PlantTuning {
                    max_boost,
                    ..PlantTuning::NONE
                },
            )
        };
        let (setting, larger) = (count(0.0), count(8.0));
        assert!(
            larger > 0.0 && larger < setting && setting < 1000.0,
            "{larger} {setting}"
        );
    }

    #[test]
    fn an_exponent_the_views_cannot_see_stays_one() {
        // The hornbeam's: slightly over 1 all along, for a reason that is not the leaves.
        assert_eq!(
            solve_exponent(&|e| 1.0001 + 0.0011 * f64::from(e - 0.5)),
            1.0
        );
        let solved = solve_exponent(&|e| 1.0 + 0.04 * f64::from(e - 0.8));
        assert!((solved - 0.8).abs() <= 1.0 / 128.0, "{solved}");
        assert_eq!(solve_exponent(&|e| 1.01 + 0.04 * f64::from(e - 0.5)), 0.5);
    }

    /// The choice over made-up measurements, one per width: the setting's, then 0.75, then 0.5.
    fn chosen(trials: [(usize, usize, f64); 3]) -> f32 {
        choose_twig_px(4, |width| {
            let (nearest, others, triangles) = trials[if width == 0.0 {
                0
            } else if width == 0.75 {
                1
            } else {
                2
            }];
            TwigTrial {
                nearest,
                others,
                triangles,
            }
        })
    }

    #[test]
    fn a_plant_that_passes_at_the_setting_keeps_it() {
        assert_eq!(chosen([(4, 10, 1.0), (4, 12, 1.0), (4, 12, 1.0)]), 0.0);
    }

    #[test]
    fn a_failing_plant_takes_the_largest_width_that_passes() {
        assert_eq!(chosen([(3, 10, 1.0), (4, 10, BUDGET), (4, 12, 1.0)]), 0.75);
        assert_eq!(chosen([(3, 10, 1.0), (3, 12, 1.0), (4, 10, 1.0)]), 0.5);
    }

    #[test]
    fn a_width_that_loses_views_or_breaks_the_budget_is_not_taken() {
        assert_eq!(
            chosen([(3, 10, 1.0), (4, 9, 1.0), (4, 10, BUDGET + 1.0)]),
            0.0
        );
        assert_eq!(chosen([(3, 10, 1.0), (3, 12, 1.0), (3, 12, 1.0)]), 0.0);
    }
}
