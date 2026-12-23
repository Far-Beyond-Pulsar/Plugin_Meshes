//! Which cut of each mesh the shadow and ray copies are kept at: a pure
//! decision over what the cuts cost (`helio_vg_stream::CutTable`), where the
//! meshes are placed and how much memory the copies may take. The host makes
//! the cuts and swaps them.
//!
//! Every mesh has a short ladder of cuts ([`ladder`]), finest first. It asks
//! for one of them: for the error its settings name while copies are not
//! streamed, for the coarsest that is good enough where it is seen while they
//! are. [`choose`] gives each what it asks for and, where that is over the
//! budget, makes copies coarser one by one, always the one whose next cut is
//! least wrong in the picture, never past its mesh's coarsest.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use helio_vg_stream::CutTable;

/// How much better than needed a coarser cut has to be before it replaces a
/// finer one, and how much of a budget stays free when copies get finer
/// again, so a decision does not flip with the camera or a few bytes.
const SLACK: f32 = 0.1;

/// Cuts finer than the floor a mesh may have, a factor of [`CutTable::RATIO`]
/// apart: down to 1/25 of the floor's error.
const FINER_CUTS: i32 = 6;

/// One cut a mesh's copy can be kept at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cut {
    /// The error bound it is made at, in object space.
    pub error: f32,
    /// How far off the surface it is, at most, in object space.
    pub surface_error: f32,
    /// Bytes of the copy (vertices and indices).
    pub copy_bytes: u64,
    /// Bytes of the ray structure built from it.
    pub ray_bytes: u64,
}

/// Which cuts a mesh's copy may be kept at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Range {
    /// Copies are not streamed: the cut at `error`, coarser only over budget.
    Fixed { error: f32 },
    /// Copies are streamed: from much finer than the floor to the coarsest
    /// cut at most `coarsest` off that keeps `area` of the floor's surface.
    Streamed { coarsest: f32, area: f32 },
}

/// Bytes a triangle of a copy takes, and one of its ray structure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TriangleBytes {
    pub copy: f32,
    pub ray: f32,
}

/// The cuts of a mesh, finest first, each smaller than the one before.
/// `floor` is the error the mesh's own setting or the project's share of the
/// radius allows (object space): no copy is coarser while copies are not
/// streamed.
pub fn ladder(table: &CutTable, floor: f32, range: Range, bytes: TriangleBytes) -> Vec<Cut> {
    let mut errors = Vec::new();
    match range {
        Range::Fixed { error } => {
            let mut at = error.min(floor);
            while at < floor * 0.9999 && at > 0.0 {
                errors.push(at);
                at *= CutTable::RATIO;
            }
            errors.push(floor);
        }
        Range::Streamed { coarsest, area } => {
            errors.extend(
                (1..=FINER_CUTS)
                    .rev()
                    .map(|n| floor * CutTable::RATIO.powi(-n)),
            );
            errors.push(floor);
            let last = table.coarsest_keeping(floor, coarsest, area);
            let mut at = floor * CutTable::RATIO;
            while at < last * 0.9999 {
                errors.push(at);
                at *= CutTable::RATIO;
            }
            if last > floor {
                errors.push(last);
            }
        }
    }
    let mut cuts: Vec<Cut> = Vec::with_capacity(errors.len());
    // From the coarsest: a finer cut that is no closer to the surface is not
    // worth a step, and neither is one that costs nothing more.
    for error in errors.into_iter().rev() {
        let triangles = f64::from(table.triangles_at(error));
        let cut = Cut {
            error,
            surface_error: table.surface_error_at(error),
            copy_bytes: (triangles * f64::from(bytes.copy)) as u64,
            ray_bytes: (triangles * f64::from(bytes.ray)) as u64,
        };
        match cuts.last_mut() {
            Some(coarser) if cut.copy_bytes <= coarser.copy_bytes => {
                // The same triangles: the coarser one's name stands, so what
                // is stored under it is used.
                coarser.surface_error = coarser.surface_error.min(cut.surface_error);
            }
            Some(coarser) if cut.surface_error >= coarser.surface_error => {}
            _ => cuts.push(cut),
        }
    }
    cuts.reverse();
    cuts
}

/// A mesh as [`choose`] sees it.
#[derive(Clone, Copy, Debug)]
pub struct Copy<'a> {
    /// [`ladder`].
    pub cuts: &'a [Cut],
    /// The cut it has (an index of `cuts`); `None`: none yet.
    pub current: Option<usize>,
    /// How wrong the picture is for an object-space error of one: in units
    /// of the error allowed. A mesh nobody sees has zero.
    ///
    /// While copies are not streamed the finest cut is asked for whatever
    /// this says, and it only orders what gets coarser first: the largest
    /// scale the mesh is placed at.
    pub effect: f32,
    /// Ask for the finest cut (copies are not streamed) instead of the
    /// coarsest that is good enough.
    pub finest: bool,
}

/// Bytes the copies and the ray structures may take; `None`: no limit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Budget {
    pub copies: Option<u64>,
    pub rays: Option<u64>,
}

impl Budget {
    fn holds(&self, sum: &Sum) -> bool {
        self.copies.is_none_or(|limit| sum.copies <= limit)
            && self.rays.is_none_or(|limit| sum.rays <= limit)
    }

    fn with_slack(&self) -> Self {
        let less = |limit: u64| (limit as f64 * f64::from(1.0 - SLACK)) as u64;
        Self {
            copies: self.copies.map(less),
            rays: self.rays.map(less),
        }
    }
}

/// Bytes of copies and of their ray structures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sum {
    pub copies: u64,
    pub rays: u64,
}

impl Sum {
    fn of(copies: &[Copy], levels: impl Iterator<Item = usize>) -> Self {
        copies
            .iter()
            .zip(levels)
            .filter_map(|(copy, level)| copy.cuts.get(level))
            .fold(Self::default(), |sum, cut| Self {
                copies: sum.copies + cut.copy_bytes,
                rays: sum.rays + cut.ray_bytes,
            })
    }
}

/// What [`choose`] decided.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Choice {
    /// Per copy, an index of its `cuts` (zero for one without cuts).
    pub levels: Vec<usize>,
    /// What the coarsest cuts of all copies take: always loaded.
    pub floor: Sum,
    /// What the chosen ones take, the floor included.
    pub total: Sum,
    /// The copies that are coarser than they ask for where it shows, the
    /// most wrong first.
    pub short: Vec<usize>,
}

/// The cut `copy` asks for.
fn wanted(copy: &Copy) -> usize {
    if copy.finest {
        return 0;
    }
    let last = copy.cuts.len().saturating_sub(1);
    let good = |allowed: f32| {
        copy.cuts
            .iter()
            .rposition(|cut| cut.surface_error * copy.effect <= allowed)
            .unwrap_or(0)
    };
    let enough = good(1.0);
    match copy.current {
        Some(current) if current.min(last) < enough => good(1.0 - SLACK).max(current.min(last)),
        _ => enough,
    }
}

/// A step to a coarser cut, by how wrong it leaves the picture; of two alike
/// the one that frees more comes first.
struct Step {
    wrong: f32,
    frees: u64,
    copy: usize,
    to: usize,
}

impl Ord for Step {
    fn cmp(&self, other: &Self) -> Ordering {
        self.wrong
            .total_cmp(&other.wrong)
            .then(other.frees.cmp(&self.frees))
            .then(self.copy.cmp(&other.copy))
    }
}
impl PartialOrd for Step {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Step {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Step {}

/// Make copies coarser one by one until `budget` holds or none can be.
fn fit(copies: &[Copy], levels: &mut [usize], budget: &Budget) {
    let step = |copy: usize, from: usize| {
        let cuts = copies[copy].cuts;
        let to = from + 1;
        let cut = cuts.get(to)?;
        Some(Reverse(Step {
            wrong: cut.surface_error * copies[copy].effect,
            frees: cuts[from].copy_bytes - cut.copy_bytes,
            copy,
            to,
        }))
    };
    let mut sum = Sum::of(copies, levels.iter().copied());
    if budget.holds(&sum) {
        return;
    }
    let mut steps: BinaryHeap<_> = levels
        .iter()
        .enumerate()
        .filter_map(|(copy, &level)| step(copy, level))
        .collect();
    while !budget.holds(&sum) {
        let Some(Reverse(Step { copy, to, .. })) = steps.pop() else {
            return;
        };
        let (from, cut) = (copies[copy].cuts[to - 1], copies[copy].cuts[to]);
        sum.copies -= from.copy_bytes - cut.copy_bytes;
        sum.rays -= from.ray_bytes - cut.ray_bytes;
        levels[copy] = to;
        steps.extend(step(copy, to));
    }
}

/// The cut to keep each copy at (module doc).
pub fn choose(copies: &[Copy], budget: &Budget) -> Choice {
    let asked: Vec<usize> = copies.iter().map(wanted).collect();
    let mut levels = asked.clone();
    fit(copies, &mut levels, budget);
    let finer =
        |(copy, &level): (&Copy, &usize)| copy.current.is_some_and(|current| level < current);
    if copies.iter().zip(&levels).any(finer) {
        // A copy gets finer only as far as it would with less to spend, so
        // one at the edge of the budget stays where it is.
        let mut careful = levels.clone();
        fit(copies, &mut careful, &budget.with_slack());
        for ((copy, level), careful) in copies.iter().zip(&mut levels).zip(careful) {
            if let Some(current) = copy.current.filter(|&current| *level < current) {
                *level = careful.min(current.min(copy.cuts.len().saturating_sub(1)));
            }
        }
    }
    let wrong = |i: usize| {
        let copy = &copies[i];
        copy.cuts
            .get(levels[i])
            .map_or(0.0, |cut| cut.surface_error * copy.effect)
    };
    // Held at a coarser cut than asked for, and not because it is about to
    // be good enough anyway.
    let mut short: Vec<usize> = (0..copies.len())
        .filter(|&i| levels[i] > asked[i] && (copies[i].finest || wrong(i) > 1.0))
        .collect();
    short.sort_by(|&a, &b| wrong(b).total_cmp(&wrong(a)));
    Choice {
        floor: Sum::of(
            copies,
            copies.iter().map(|copy| copy.cuts.len().saturating_sub(1)),
        ),
        total: Sum::of(copies, levels.iter().copied()),
        levels,
        short,
    }
}

/// How wrong the picture is for a world-space error of one metre in the
/// shadow a caster throws, in units of the error allowed: the error moves the
/// shadow's edge by `1 / sin(sun elevation)` along the ground, seen
/// `distance` away. `pixel_angle` is the angle of a display pixel
/// ([`pixel_angle`]), `pixels` how many of them an edge may be off.
///
/// `distance` is from the eye to the nearest place its shadow can fall on.
pub fn shadow_effect(pixel_angle: f32, pixels: f32, sun_elevation: f32, distance: f32) -> f32 {
    // A sun on the horizon throws shadows of no end; below about 6 degrees
    // they are too faint to pay for.
    let stretch = 1.0 / sun_elevation.abs().sin().max(0.1);
    stretch / (pixel_angle * pixels * distance.max(MIN_DISTANCE)).max(f32::MIN_POSITIVE)
}

/// Closer than this (metres) an error does not get larger in the picture:
/// the near plane and the eye's own size.
const MIN_DISTANCE: f32 = 0.5;

/// The angle one display pixel covers (radians), `fov_y` in radians.
pub fn pixel_angle(fov_y: f32, height: u32) -> f32 {
    2.0 * (0.5 * fov_y).tan() / height.max(1) as f32
}

/// Distance from `eye` to the nearest point of a sphere swept `length` along
/// `direction` (a unit vector): the least distance to anything a caster's
/// shadow falls on. Zero inside it.
pub fn swept_distance(
    eye: [f32; 3],
    center: [f32; 3],
    radius: f32,
    direction: [f32; 3],
    length: f32,
) -> f32 {
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let to: [f32; 3] = std::array::from_fn(|i| eye[i] - center[i]);
    let along = dot(to, direction).clamp(0.0, length.max(0.0));
    let off: [f32; 3] = std::array::from_fn(|i| to[i] - direction[i] * along);
    (dot(off, off).sqrt() - radius).max(0.0)
}

/// The share of the card's memory the copies may take where the project names
/// no limit.
const AUTOMATIC_SHARE: u64 = 16;

/// The limit in bytes for a setting of `megabytes` on a card of `card` bytes:
/// zero is automatic, a sixteenth of the card's memory, none where that is
/// not known.
pub fn copies_budget(megabytes: u32, card: Option<u64>) -> Option<u64> {
    match megabytes {
        0 => card.map(|bytes| bytes / AUTOMATIC_SHARE),
        megabytes => Some(u64::from(megabytes) << 20),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cuts at the errors given, each with a third of the triangles of the
    /// one before.
    fn cuts(errors: &[f32], finest: u64) -> Vec<Cut> {
        errors
            .iter()
            .enumerate()
            .map(|(i, &error)| Cut {
                error,
                surface_error: error,
                copy_bytes: finest / 3u64.pow(i as u32),
                ray_bytes: finest / 3u64.pow(i as u32),
            })
            .collect()
    }

    fn fixed(cuts: &[Cut], scale: f32, current: Option<usize>) -> Copy<'_> {
        Copy {
            cuts,
            current,
            effect: scale,
            finest: true,
        }
    }

    fn seen(cuts: &[Cut], effect: f32, current: Option<usize>) -> Copy<'_> {
        Copy {
            cuts,
            current,
            effect,
            finest: false,
        }
    }

    fn copies(limit: u64) -> Budget {
        Budget {
            copies: Some(limit),
            rays: None,
        }
    }

    /// Within the budget every copy is what its settings name.
    #[test]
    fn copies_that_fit_are_as_fine_as_asked() {
        let a = cuts(&[0.01, 0.02, 0.05], 900);
        let choice = choose(&[fixed(&a, 1.0, None); 3], &copies(2700));
        assert_eq!(choice.levels, [0, 0, 0]);
        assert_eq!((choice.floor.copies, choice.total.copies), (300, 2700));
        assert!(choice.short.is_empty());
        assert_eq!(
            choose(&[fixed(&a, 1.0, None); 3], &Budget::default()).levels,
            [0, 0, 0]
        );
    }

    /// Over the budget one copy gets coarser at a time, the one it shows
    /// least on, and no more than have to.
    #[test]
    fn over_budget_the_least_visible_copy_gives_way() {
        let a = cuts(&[0.01, 0.02, 0.05], 900);
        let all = [
            fixed(&a, 4.0, None),
            fixed(&a, 1.0, None),
            fixed(&a, 2.0, None),
        ];
        let at = |limit| choose(&all, &copies(limit)).levels;
        assert_eq!(at(2699), [0, 1, 0]);
        assert_eq!(at(2100), [0, 1, 0]);
        // 0.02 at scale 2 is less wrong than 0.05 at scale 1.
        assert_eq!(at(2099), [0, 1, 1]);
        assert_eq!(at(1499), [0, 2, 1]);
        assert_eq!(
            choose(&all, &copies(2099)).short,
            [2, 1],
            "the most wrong first"
        );
    }

    /// Nothing gets coarser than its coarsest cut, whatever the budget.
    #[test]
    fn the_floor_holds_over_any_budget() {
        let a = cuts(&[0.01, 0.02, 0.05], 900);
        let one = cuts(&[0.01], 5000);
        let all = [
            fixed(&a, 1.0, None),
            fixed(&one, 1.0, None),
            fixed(&[], 1.0, None),
        ];
        let choice = choose(&all, &copies(0));
        assert_eq!(choice.levels, [2, 0, 0]);
        assert_eq!(choice.total, choice.floor);
        assert_eq!(choice.floor.copies, 5100);
        assert_eq!(choice.short, [0], "the others have what they ask for");
    }

    /// The ray structures' limit makes copies coarser too.
    #[test]
    fn ray_structures_have_their_own_limit() {
        let a = cuts(&[0.01, 0.02], 900);
        let budget = Budget {
            copies: Some(10_000),
            rays: Some(1000),
        };
        assert_eq!(
            choose(&[fixed(&a, 1.0, None), fixed(&a, 2.0, None)], &budget).levels,
            [1, 1]
        );
        let budget = Budget {
            copies: None,
            rays: Some(1200),
        };
        assert_eq!(
            choose(&[fixed(&a, 1.0, None), fixed(&a, 2.0, None)], &budget).levels,
            [1, 0]
        );
    }

    /// Streamed, a copy is the coarsest that is good enough where it is seen,
    /// and the coarsest of all where it is not.
    #[test]
    fn a_streamed_copy_follows_the_picture() {
        let a = cuts(&[0.01, 0.02, 0.05], 900);
        let level = |effect| choose(&[seen(&a, effect, None)], &Budget::default()).levels[0];
        assert_eq!(level(0.0), 2);
        assert_eq!(level(20.0), 2);
        assert_eq!(level(21.0), 1);
        assert_eq!(level(100.0), 0);
        assert_eq!(level(1e9), 0, "nothing finer to have");
        assert!(
            choose(&[seen(&a, 1e9, None)], &Budget::default())
                .short
                .is_empty()
        );
    }

    /// A copy gets finer as soon as it shows, coarser only with room to
    /// spare.
    #[test]
    fn a_streamed_copy_does_not_flip() {
        let a = cuts(&[0.01, 0.02, 0.05], 900);
        let level = |effect, current| {
            choose(&[seen(&a, effect, Some(current))], &Budget::default()).levels[0]
        };
        assert_eq!(level(21.0, 2), 1, "too coarse: at once");
        assert_eq!(level(19.0, 1), 1, "only just good enough");
        assert_eq!(level(17.0, 1), 2);
        assert_eq!(level(17.0, 0), 2, "from any cut");
        assert_eq!(level(19.0, 0), 1);
        assert_eq!(level(19.0, 9), 2, "a cut the ladder no longer has");
    }

    /// At the edge of the budget a copy that is coarse stays so until there
    /// is room to spare, and the budget holds meanwhile.
    #[test]
    fn a_copy_at_the_edge_of_the_budget_does_not_flip() {
        let a = cuts(&[0.01, 0.02], 900);
        let at = |limit, current| {
            let all = [fixed(&a, 1.0, Some(current)), fixed(&a, 2.0, Some(0))];
            let choice = choose(&all, &copies(limit));
            assert!(choice.total.copies <= limit);
            choice.levels[0]
        };
        assert_eq!(at(1799, 0), 1, "over");
        assert_eq!(at(1800, 1), 1, "just enough");
        assert_eq!(at(1800, 0), 0, "it had it already");
        assert_eq!(at(2000, 1), 0);
    }

    /// The missing copies are named only where it shows.
    #[test]
    fn copies_out_of_sight_are_not_missed() {
        let a = cuts(&[0.01, 0.02, 0.05], 900);
        let all = [
            seen(&a, 100.0, None),
            seen(&a, 0.0, None),
            seen(&a, 60.0, None),
        ];
        let choice = choose(&all, &copies(1200));
        assert_eq!(choice.levels, [1, 2, 1]);
        assert_eq!(
            choice.short,
            [0, 2],
            "the one out of sight has what it asks for"
        );
    }

    /// The distance to a shadow is to the nearest place it can fall on.
    #[test]
    fn a_shadow_is_as_near_as_the_place_it_falls_on() {
        let down = [0.0, -1.0, 0.0];
        let at = |eye| swept_distance(eye, [0.0, 50.0, 0.0], 2.0, down, 50.0);
        assert_eq!(at([10.0, 1.0, 0.0]), 8.0, "beside where it lands");
        assert_eq!(at([0.0, 60.0, 0.0]), 8.0, "over the caster");
        assert_eq!(at([0.0, 10.0, 0.0]), 0.0, "in the shadow");
        assert_eq!(at([0.0, -7.0, 0.0]), 5.0, "past its end");
        // 60 degrees over 1080 lines: a pixel is about a milliradian.
        let pixel = pixel_angle(60f32.to_radians(), 1080);
        assert!((pixel - 1.069e-3).abs() < 1e-5);
        let high = shadow_effect(pixel, 1.0, 90f32.to_radians(), 10.0);
        assert!(
            (1.0 / high - 0.01069).abs() < 1e-4,
            "a pixel at 10 m is a centimetre"
        );
        let low = shadow_effect(pixel, 1.0, 30f32.to_radians(), 10.0);
        assert!((low / high - 2.0).abs() < 1e-3);
        assert!(shadow_effect(pixel, 2.0, 0.0, 0.0).is_finite());
        assert!(
            (shadow_effect(pixel, 2.0, 90f32.to_radians(), 10.0) * 2.0 / high - 1.0).abs() < 1e-3
        );
    }

    #[test]
    fn no_limit_named_is_a_share_of_the_card() {
        assert_eq!(copies_budget(0, Some(16 << 30)), Some(1 << 30));
        assert_eq!(copies_budget(0, None), None);
        assert_eq!(copies_budget(300, Some(16 << 30)), Some(300 << 20));
    }

    mod ladders {
        use super::*;
        use helio_vg_build::{BuildOptions, MeshInput, build_vgeo};
        use helio_vg_stream::{VgeoBytes, measure_cuts};

        const BYTES: TriangleBytes = TriangleBytes {
            copy: 40.0,
            ray: 31.0,
        };

        /// 128 m of hills of 0.4 m.
        fn hills() -> CutTable {
            let size = 128usize;
            let row = size + 1;
            let wave = |v: usize| (v as f32 * std::f32::consts::TAU / 20.0).sin();
            let mut positions = Vec::new();
            for z in 0..row {
                for x in 0..row {
                    positions.push([x as f32, 0.2 * wave(x) * wave(z), z as f32]);
                }
            }
            let mut indices = Vec::new();
            for z in 0..size {
                for x in 0..size {
                    let a = (z * row + x) as u32;
                    let b = a + row as u32;
                    indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
                }
            }
            let input = MeshInput {
                positions: &positions,
                attributes: &[],
                attribute_stride: 0,
                indices: &indices,
                tri_material: &[],
            };
            let vgeo = build_vgeo(&input, &BuildOptions::default()).expect("build");
            measure_cuts(&VgeoBytes::new(vgeo).expect("a vgeo"), None).expect("a table")
        }

        fn falls(cuts: &[Cut]) {
            for pair in cuts.windows(2) {
                assert!(pair[0].error < pair[1].error, "{cuts:?}");
                assert!(pair[0].surface_error < pair[1].surface_error, "{cuts:?}");
                assert!(pair[0].copy_bytes > pair[1].copy_bytes, "{cuts:?}");
            }
        }

        /// Not streamed: from the cut the settings name to the floor, and
        /// nothing outside.
        #[test]
        fn a_fixed_copy_goes_from_its_error_to_the_floor() {
            let table = hills();
            let floor = 0.01 * table.radius;
            let cuts = ladder(&table, floor, Range::Fixed { error: 0.02 }, BYTES);
            falls(&cuts);
            assert!(cuts[0].surface_error <= 0.02);
            assert!(cuts.len() > 1 && cuts.last().unwrap().error <= floor * 1.0001);
            // An error coarser than the floor is the floor.
            let one = ladder(&table, floor, Range::Fixed { error: 9.0 * floor }, BYTES);
            assert_eq!((one.len(), one[0].error), (1, floor));
        }

        /// Streamed: finer than the floor and, as far as the surface holds,
        /// coarser.
        #[test]
        fn a_streamed_copy_goes_past_the_floor_both_ways() {
            let table = hills();
            let floor = 0.002 * table.radius;
            let range = |coarsest, area| Range::Streamed {
                coarsest: coarsest * table.radius,
                area,
            };
            let cuts = ladder(&table, floor, range(0.05, 0.5), BYTES);
            falls(&cuts);
            assert!(
                cuts[0].error < floor && cuts.last().unwrap().error > floor,
                "{cuts:?}"
            );
            assert!(cuts.last().unwrap().error <= 0.0501 * table.radius);
            let held = ladder(&table, floor, range(0.05, 2.0), BYTES);
            falls(&held);
            assert!(
                held.last().unwrap().error <= floor,
                "no coarser cut keeps twice the surface"
            );
        }
    }
}
