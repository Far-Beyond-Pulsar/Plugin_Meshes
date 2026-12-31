//! How exact each virtual-geometry mesh's simple copy is (its fallback, what shadows and rays see:
//! `crate::virtual_geometry_host`), decided for all of them under one amount of memory.
//!
//! **Floor.** No copy is coarser than its share of the mesh's radius says, whatever the memory, nor so
//! coarse that it covers less than [`KEPT_COVER`] of what the mesh does: vines and roots can lose stems
//! within the error, and their shadows with them. A mesh asset may set its own share, which then
//! stands. [`CopySettings::coarsest`] lowers the floor of the
//! others, as far as the copy keeps its surface ([`KEPT_AREA`]): the error does not see leaves and
//! slats that simplifying has dropped.
//!
//! **Asked for.** A share of the radius fits small meshes and not large ones: 1 % of a 500 m terrain
//! tile is more than its hills are high, so its dips lay in the shadow of its own copy. Every copy is
//! therefore asked for at [`CopySettings::largest_error`] metres in the world too.
//!
//! **Memory.** [`choose`] gives each copy what is asked for and, where that is over the budget, makes
//! copies coarser one by one, always the one whose next cut is least wrong in the world, down to their
//! floors. What the budget has left over the floors so goes to the meshes that would be most wrong. It
//! does not follow the camera: in a level that uses its meshes everywhere, each of them stands near.
//!
//! What is left of the error the ray tracer knows (`helio_mesh_api::RayInstance::copy_error`).

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use helio_vg_stream::CutTable;

/// The share of the ordinary copy's surface a coarser one must keep.
const KEPT_AREA: f32 = 0.8;

/// The share of the mesh's silhouettes the ordinary copy must cover. Of 644 meshes of a forest level
/// 9 did not at 1 % of their radius, and take 28 MiB more so that they do (calculated).
const KEPT_COVER: f32 = 0.9;

/// The least copies may take over their floors where the project names no limit, and what they may
/// take where the card's memory cannot be read (Metal, a browser).
pub const AUTOMATIC_EXTRA: u64 = 256 << 20;

/// The most copies take over their floors by themselves, however large the card.
const MOST_AUTOMATIC_EXTRA: u64 = 2048 << 20;

/// How far a card's share must be past a step before [`automatic_extra`] moves: the system's budget
/// for a process moves as other programs start and stop, and every move settles all copies again.
const STEP_MARGIN: u64 = 64 << 20;

/// What copies may take over their floors on a card that lends this process `card_budget` bytes: an
/// eighth of it in steps of [`AUTOMATIC_EXTRA`], at least one step and at most
/// [`MOST_AUTOMATIC_EXTRA`]. `held` is the present figure.
pub fn automatic_extra(held: u64, card_budget: Option<u64>) -> u64 {
    let Some(budget) = card_budget else {
        return held;
    };
    let share = budget / 8;
    let step = |bytes: u64| {
        (bytes / AUTOMATIC_EXTRA * AUTOMATIC_EXTRA).clamp(AUTOMATIC_EXTRA, MOST_AUTOMATIC_EXTRA)
    };
    let (lower, upper) = (
        step(share.saturating_sub(STEP_MARGIN)),
        step(share + STEP_MARGIN),
    );
    held.clamp(lower, upper)
}

/// Part of the budget that stays free when copies get finer again, so a scene at the edge of its
/// budget does not cut its copies back and forth.
const SLACK: f64 = 0.1;

/// A copy this many times as far off as asked for is worth a finding.
const NOTABLE: f32 = 10.0;

/// The project's bounds on copies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CopySettings {
    /// A fraction of a mesh's bounding radius.
    pub relative_error: f32,
    /// Metres in the world.
    pub largest_error: f32,
    /// The fraction of the radius the floor may be lowered to; no more than [`Self::relative_error`]
    /// leaves it.
    pub coarsest: f32,
    /// Bytes of vertices and indices all copies may take together; `None`: their floors and
    /// [`Self::automatic_extra`].
    pub budget_bytes: Option<u64>,
    /// What an automatic budget allows over the floors ([`automatic_extra`]).
    pub automatic_extra: u64,
}

/// What is known of a mesh's cuts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CopyCuts {
    pub table: CutTable,
    /// The error of the coarsest copy it may have, in the mesh's units ([`floor_error`]).
    pub floor: f32,
    /// The mesh asset sets its own error: its floor is what is asked for.
    pub own_error: bool,
    pub bytes_per_triangle: f32,
}

/// The coarsest error a mesh's copy may have, in the mesh's units. `own` is the asset's own share of
/// the radius.
pub fn floor_error(table: &CutTable, own: Option<f32>, relative: f32, coarsest: f32) -> f32 {
    if let Some(own) = own {
        return own * table.radius;
    }
    let ordinary = table.error_covering(relative * table.radius, KEPT_COVER);
    if coarsest > relative {
        table.coarsest_keeping(ordinary, coarsest * table.radius, KEPT_AREA)
    } else {
        ordinary
    }
}

/// One cut a mesh's copy can be kept at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cut {
    /// The error bound it is made at, in the mesh's units.
    pub error: f32,
    /// How far off the surface it is at most, in the mesh's units.
    pub surface_error: f32,
    /// Bytes of its vertices and indices.
    pub bytes: u64,
}

/// The cuts a mesh placed at `scale` may be kept at, finest first, each smaller than the one before:
/// from what is asked for to its floor.
pub fn ladder(cuts: &CopyCuts, largest_error: f32, scale: f32) -> Vec<Cut> {
    let asked = if cuts.own_error {
        cuts.floor
    } else {
        cuts.floor.min(largest_error / scale.max(f32::MIN_POSITIVE))
    };
    let mut errors = Vec::new();
    let mut at = asked;
    while at > 0.0 && at < cuts.floor * 0.9999 {
        errors.push(at);
        at *= CutTable::RATIO;
    }
    errors.push(cuts.floor);
    let mut out: Vec<Cut> = Vec::with_capacity(errors.len());
    for error in errors.into_iter().rev() {
        let triangles = f64::from(cuts.table.triangles_at(error));
        let cut = Cut {
            error,
            surface_error: cuts.table.surface_error_at(error),
            bytes: (triangles * f64::from(cuts.bytes_per_triangle)) as u64,
        };
        // A finer cut that is no nearer is not worth a step; one that is, for the same bytes, is
        // the better of the two.
        if out
            .last()
            .is_some_and(|coarser| cut.surface_error >= coarser.surface_error)
        {
            continue;
        }
        while out.last().is_some_and(|coarser| cut.bytes <= coarser.bytes) {
            out.pop();
        }
        out.push(cut);
    }
    out.reverse();
    out
}

/// The cut of `cuts` a copy made at `error` is.
pub fn level_of(cuts: &[Cut], error: f32) -> usize {
    cuts.iter()
        .rposition(|cut| cut.error <= error * 1.0001)
        .unwrap_or(0)
}

/// A mesh as [`choose`] sees it.
#[derive(Clone, Copy, Debug)]
pub struct Copy<'a> {
    /// [`ladder`].
    pub cuts: &'a [Cut],
    /// The cut it has, an index of `cuts`.
    pub current: usize,
    /// The largest scale the mesh is placed at.
    pub scale: f32,
}

impl Copy<'_> {
    fn wrong(&self, level: usize) -> f32 {
        self.cuts
            .get(level)
            .map_or(0.0, |cut| cut.surface_error * self.scale)
    }
}

/// What [`choose`] decided.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Choice {
    /// Per copy, an index of its `cuts`.
    pub levels: Vec<usize>,
    /// What the copies take, and may take.
    pub memory: CopyMemory,
}

/// What a scene's copies take together, bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CopyMemory {
    /// At their floors: always loaded.
    pub floor: u64,
    /// What the finer ones take on top.
    pub extra: u64,
    /// The limit.
    pub limit: u64,
    /// What all of them would take as asked for.
    pub asked: u64,
    /// The copies coarser than asked for.
    pub coarser: u32,
    /// The furthest one of those is off, in metres.
    pub worst: f32,
}

impl CopyMemory {
    /// Whether what is missing is worth raising the limit for, under `largest_error`.
    pub fn is_short(&self, largest_error: f32) -> bool {
        self.coarser > 0 && self.worst > largest_error * NOTABLE
    }
}

fn sum(copies: &[Copy], level: impl Fn(usize) -> usize) -> u64 {
    let bytes = |(i, copy): (usize, &Copy)| copy.cuts.get(level(i)).map_or(0, |cut| cut.bytes);
    copies.iter().enumerate().map(bytes).sum()
}

/// A step to a coarser cut, by how wrong it leaves the copy; of two alike the one that frees more
/// comes first.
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

/// Make copies coarser one by one until they take `limit` or none can be.
fn fit(copies: &[Copy], levels: &mut [usize], limit: u64) {
    let mut total = sum(copies, |i| levels[i]);
    if total <= limit {
        return;
    }
    let step = |copy: usize, from: usize| {
        let cuts = copies[copy].cuts;
        let next = cuts.get(from + 1)?;
        Some(Reverse(Step {
            wrong: copies[copy].wrong(from + 1),
            frees: cuts[from].bytes - next.bytes,
            copy,
            to: from + 1,
        }))
    };
    let mut steps: BinaryHeap<_> = levels
        .iter()
        .enumerate()
        .filter_map(|(copy, &level)| step(copy, level))
        .collect();
    while total > limit {
        let Some(Reverse(Step {
            frees, copy, to, ..
        })) = steps.pop()
        else {
            return;
        };
        total -= frees;
        levels[copy] = to;
        steps.extend(step(copy, to));
    }
}

/// The cut to keep each copy at (module doc).
pub fn choose(copies: &[Copy], settings: CopySettings) -> Choice {
    let floor = sum(copies, |i| copies[i].cuts.len().saturating_sub(1));
    let limit = settings
        .budget_bytes
        .unwrap_or(floor + settings.automatic_extra);
    let mut levels = vec![0; copies.len()];
    fit(copies, &mut levels, limit);
    if copies
        .iter()
        .zip(&levels)
        .any(|(copy, &level)| level < copy.current)
    {
        // A copy gets finer only as far as it would with less to spend.
        let mut careful = levels.clone();
        let less = floor + (limit.saturating_sub(floor) as f64 * (1.0 - SLACK)) as u64;
        fit(copies, &mut careful, less.min(limit));
        for ((copy, level), careful) in copies.iter().zip(&mut levels).zip(careful) {
            if *level < copy.current {
                *level = careful.min(copy.current);
            }
        }
    }
    let coarser = || (0..copies.len()).filter(|&i| levels[i] > 0);
    let total = sum(copies, |i| levels[i]);
    let memory = CopyMemory {
        floor,
        extra: total - floor,
        limit,
        asked: sum(copies, |_| 0),
        coarser: coarser().count() as u32,
        worst: coarser()
            .map(|i| copies[i].wrong(levels[i]))
            .fold(0.0, f32::max),
    };
    Choice { levels, memory }
}

/// `scale` rounded up to a power of two, so scaling an object by hand does not cut its copy at every
/// step of the way.
pub fn scale_step(scale: f32) -> f32 {
    if scale.is_finite() && scale > 0.0 {
        2f32.powf(scale.log2().ceil())
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_vg_build::{BuildOptions, MeshInput, build_vgeo};
    use helio_vg_stream::{ProxyBuild, ProxyOptions, VgeoBytes, build_proxy, measure_cuts};

    /// `size` metres of ground at 1 m, rolling hills of `height` metres every 20 m.
    fn hills(size: usize, height: f32) -> VgeoBytes {
        let row = size + 1;
        let mut positions = Vec::new();
        for z in 0..row {
            for x in 0..row {
                let wave = |v: usize| (v as f32 * std::f32::consts::TAU / 20.0).sin();
                positions.push([x as f32, 0.5 * height * wave(x) * wave(z), z as f32]);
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
        VgeoBytes::new(build_vgeo(&input, &BuildOptions::default()).expect("build"))
            .expect("a vgeo")
    }

    fn cut(source: &VgeoBytes, options: ProxyOptions) -> ProxyBuild {
        let options = ProxyOptions {
            vertices: helio_vg_stream::ProxyVertexData::Positions,
            ..options
        };
        build_proxy(source, &options, None).expect("a cut")
    }

    fn known(source: &VgeoBytes, own: Option<f32>, coarsest: f32) -> CopyCuts {
        let table = measure_cuts(source, None).expect("a table");
        CopyCuts {
            table,
            floor: floor_error(&table, own, 0.01, coarsest),
            own_error: own.is_some(),
            bytes_per_triangle: 40.0,
        }
    }

    /// A share of the radius flattens the hills of a large tile; the length limit keeps them.
    #[test]
    fn a_large_tile_keeps_its_hills() {
        let source = hills(256, 0.4);
        let coarse = cut(&source, ProxyOptions::fallback(0.01));
        assert!(
            coarse.surface_error > 0.1,
            "off by {}",
            coarse.surface_error
        );
        let limited = cut(&source, ProxyOptions::fallback(0.01).at_most(0.02));
        assert!(
            limited.surface_error <= 0.02,
            "off by {}",
            limited.surface_error
        );
        assert!(limited.triangle_count() > coarse.triangle_count());
        let height = limited.positions.iter().map(|p| p[1]).fold(0.0, f32::max);
        assert!(
            (height - 0.2).abs() < 0.03,
            "hills {height} m over the middle"
        );
    }

    /// Flat ground costs nothing whatever its size, and is asked for once.
    #[test]
    fn flat_ground_stays_cheap() {
        let source = hills(256, 0.0);
        let build = cut(&source, ProxyOptions::fallback(0.01).at_most(0.02));
        assert!(build.triangle_count() * 8 < build.source_triangles as usize);
        // The builder proves no error under 1 / 4096 of a triangle's edge (`REFINE_FLOOR`).
        let longest = (build.indices.chunks_exact(3))
            .flat_map(|t| [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]])
            .map(|edge| {
                let [a, b] = edge.map(|v| build.positions[v as usize]);
                (a[0] - b[0]).hypot(a[2] - b[2])
            })
            .fold(0.0, f32::max);
        let proven = longest / 4096.0;
        assert!(
            build.surface_error <= proven,
            "off by {} of {proven}",
            build.surface_error
        );
        let cuts = known(&source, None, 0.0);
        assert!(ladder(&cuts, 0.02, 1.0)[0].bytes * 8 < u64::from(build.source_triangles) * 40);
    }

    /// The cuts go from what is asked for to the floor, each smaller and further off.
    #[test]
    fn a_ladder_goes_from_the_limit_to_the_floor() {
        let source = hills(128, 0.4);
        let cuts = known(&source, None, 0.0);
        let steps = ladder(&cuts, 0.02, 1.0);
        assert!(steps.len() > 1, "{steps:?}");
        assert!(steps[0].surface_error <= 0.02);
        assert!(steps[steps.len() - 1].error <= cuts.floor);
        for pair in steps.windows(2) {
            assert!(pair[0].error < pair[1].error, "{steps:?}");
            assert!(pair[0].surface_error < pair[1].surface_error, "{steps:?}");
            assert!(pair[0].bytes > pair[1].bytes, "{steps:?}");
        }
        for (i, step) in steps.iter().enumerate() {
            assert_eq!(level_of(&steps, step.error), i);
            let real = cut(&source, ProxyOptions::fallback(1.0).at_most(step.error));
            assert!(real.triangle_count() as u64 * 40 <= step.bytes);
            assert!(real.surface_error <= step.surface_error);
        }
    }

    /// The limit is in the world: a mesh placed ten times as large is cut ten times as fine. An
    /// error set on the asset stands.
    #[test]
    fn the_limit_is_measured_where_the_mesh_is_placed() {
        let source = hills(128, 0.4);
        let cuts = known(&source, None, 0.0);
        assert!(ladder(&cuts, 0.02, 10.0)[0].surface_error <= 0.002);
        assert_eq!(
            ladder(&cuts, 0.02, 1e-4).len(),
            1,
            "small: its share is enough"
        );
        let own = known(&source, Some(0.05), 0.1);
        assert_eq!(own.floor, 0.05 * own.table.radius);
        assert_eq!(ladder(&own, 0.02, 1.0).len(), 1);
        assert_eq!(
            [0.9, 1.0, 1.1, 300.0].map(scale_step),
            [1.0, 1.0, 2.0, 512.0]
        );
        assert_eq!([0.0, f32::NAN].map(scale_step), [1.0, 1.0]);
    }

    /// Loose twigs that got wider and fewer still cover what they did, so their copy is no finer for
    /// it. (`helio_vg_stream` tests what happens to one that lost cover.)
    #[test]
    fn twigs_that_keep_their_cover_cost_nothing_more() {
        // Curved ribbons 8 mm wide and 0.3 m long, in a cube of 4 m.
        let (mut positions, mut indices) = (Vec::new(), Vec::new());
        let mut seed = 7u32;
        let mut random = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 24) as f32
        };
        for _ in 0..400 {
            let at: [f32; 3] = std::array::from_fn(|_| 4.0 * random());
            let turn = std::f32::consts::TAU * random();
            let first = positions.len() as u32;
            for i in 0..=12u32 {
                let t = i as f32 / 12.0;
                let bend = 0.04 * (std::f32::consts::PI * t).sin();
                for side in [-0.004, 0.004] {
                    let (x, z) = (0.3 * t, bend + side);
                    positions.push([
                        at[0] + x * turn.cos() - z * turn.sin(),
                        at[1] + 0.1 * t,
                        at[2] + x * turn.sin() + z * turn.cos(),
                    ]);
                }
            }
            for a in (0..12).map(|i| first + 2 * i) {
                indices.extend_from_slice(&[a, a + 1, a + 2, a + 2, a + 1, a + 3]);
            }
        }
        let input = MeshInput {
            positions: &positions,
            attributes: &[],
            attribute_stride: 0,
            indices: &indices,
            tri_material: &[],
        };
        let source = VgeoBytes::new(build_vgeo(&input, &BuildOptions::default()).expect("build"))
            .expect("a vgeo");
        let cuts = known(&source, None, 0.0);
        assert!(cuts.table.triangles_at(cuts.floor) * 2 < cuts.table.source_triangles);
        assert_eq!(cuts.floor, 0.01 * cuts.table.radius);
    }

    /// A coarser floor is taken only as far as allowed, and never finer than the ordinary one.
    #[test]
    fn the_coarsest_setting_lowers_the_floor() {
        let source = hills(128, 0.4);
        let ordinary = known(&source, None, 0.0);
        assert_eq!(ordinary.floor, 0.01 * ordinary.table.radius);
        assert_eq!(known(&source, None, 0.005).floor, ordinary.floor);
        let lowered = known(&source, None, 0.05);
        assert!(lowered.floor > ordinary.floor);
        assert!(lowered.floor <= 0.0501 * lowered.table.radius);
    }

    /// Cuts at the errors given, each with a third of the bytes of the one before.
    fn cuts(errors: &[f32], finest: u64) -> Vec<Cut> {
        let cut = |(i, &error): (usize, &f32)| Cut {
            error,
            surface_error: error,
            bytes: finest / 3u64.pow(i as u32),
        };
        errors.iter().enumerate().map(cut).collect()
    }

    fn at(cuts: &[Cut], scale: f32, current: usize) -> Copy<'_> {
        Copy {
            cuts,
            current,
            scale,
        }
    }

    fn limit(budget_bytes: Option<u64>) -> CopySettings {
        CopySettings {
            relative_error: 0.01,
            largest_error: 0.02,
            coarsest: 0.0,
            budget_bytes,
            automatic_extra: AUTOMATIC_EXTRA,
        }
    }

    /// Over their floors the copies may take an eighth of the card, in steps, between one step and
    /// the most; a budget that wavers by a step's edge does not move it.
    #[test]
    fn the_automatic_amount_follows_the_card() {
        let gib = |n: u64| n << 30;
        let mib = |n: u64| n << 20;
        let from_start = |budget| automatic_extra(AUTOMATIC_EXTRA, Some(budget));
        assert_eq!(from_start(gib(1)), mib(256), "never under one step");
        assert_eq!(
            from_start(gib(12)),
            mib(1280),
            "not past the step by enough"
        );
        assert_eq!(from_start(gib(13)), mib(1536));
        assert_eq!(from_start(gib(48)), mib(2048), "never over the most");
        assert_eq!(automatic_extra(mib(768), None), mib(768), "unread: kept");
        // An eighth of 8 GiB is the edge of the 1024 MiB step.
        for budget in [gib(8) - mib(100), gib(8) + mib(100)] {
            assert_eq!(automatic_extra(mib(1024), Some(budget)), mib(1024));
            assert_eq!(automatic_extra(mib(768), Some(budget)), mib(768));
        }
        assert_eq!(automatic_extra(mib(768), Some(gib(9))), mib(1024));
        assert_eq!(automatic_extra(mib(1024), Some(gib(7))), mib(768));
    }

    /// Within the budget every copy is what is asked for.
    #[test]
    fn copies_that_fit_are_as_fine_as_asked() {
        let a = cuts(&[0.01, 0.02, 0.05], 900);
        let choice = choose(&[at(&a, 1.0, 0); 3], limit(Some(2700)));
        assert_eq!(choice.levels, [0, 0, 0]);
        let memory = choice.memory;
        assert_eq!(
            (memory.floor, memory.extra, memory.limit, memory.asked),
            (300, 2400, 2700, 2700)
        );
        assert_eq!(memory.coarser, 0);
        assert!(!memory.is_short(0.001));
    }

    /// Over the budget one copy gets coarser at a time, the one that is least wrong for it, and no
    /// more than have to.
    #[test]
    fn over_budget_the_least_wrong_copy_gives_way() {
        let a = cuts(&[0.01, 0.02, 0.05], 900);
        let all = [at(&a, 4.0, 0), at(&a, 1.0, 0), at(&a, 2.0, 0)];
        let levels = |most| choose(&all, limit(Some(most))).levels;
        assert_eq!(levels(2699), [0, 1, 0]);
        assert_eq!(levels(2100), [0, 1, 0]);
        // 0.02 at scale 2 is less wrong than 0.05 at scale 1.
        assert_eq!(levels(2099), [0, 1, 1]);
        assert_eq!(levels(1499), [0, 2, 1]);
        let memory = choose(&all, limit(Some(2099))).memory;
        assert_eq!((memory.coarser, memory.worst), (2, 0.04));
        assert!(memory.is_short(0.002) && !memory.is_short(0.02));
    }

    /// Nothing gets coarser than its floor, whatever the budget.
    #[test]
    fn the_floor_holds_over_any_budget() {
        let a = cuts(&[0.01, 0.02, 0.05], 900);
        let one = cuts(&[0.01], 5000);
        let choice = choose(
            &[at(&a, 1.0, 0), at(&one, 1.0, 0), at(&[], 1.0, 0)],
            limit(Some(0)),
        );
        assert_eq!(choice.levels, [2, 0, 0]);
        let memory = choice.memory;
        assert_eq!((memory.floor, memory.extra, memory.limit), (5100, 0, 0));
        assert_eq!(memory.coarser, 1, "the others have what they ask for");
    }

    /// With no limit named the copies may take their floors and a fixed amount more, and the most
    /// wrong of them get it.
    #[test]
    fn no_limit_named_is_the_floors_and_a_little_more() {
        let big = cuts(&[0.02, 5.0], AUTOMATIC_EXTRA);
        let choice = choose(
            &[at(&big, 1.0, 1), at(&big, 3.0, 1), at(&big, 2.0, 1)],
            limit(None),
        );
        assert_eq!(choice.memory.limit, choice.memory.floor + AUTOMATIC_EXTRA);
        assert_eq!(choice.levels, [1, 0, 1]);
        assert!(choice.memory.is_short(0.02));
    }

    /// At the edge of the budget a copy that is coarse stays so until there is room to spare, and the
    /// budget holds meanwhile.
    #[test]
    fn a_copy_at_the_edge_of_the_budget_does_not_flip() {
        let a = cuts(&[0.01, 0.02], 900);
        let first = |most, current| {
            let choice = choose(&[at(&a, 1.0, current), at(&a, 2.0, 0)], limit(Some(most)));
            assert!(choice.memory.floor + choice.memory.extra <= most);
            choice.levels[0]
        };
        assert_eq!(first(1799, 0), 1, "over");
        assert_eq!(first(1800, 1), 1, "just enough");
        assert_eq!(first(1800, 0), 0, "it had it already");
        assert_eq!(first(2100, 1), 0);
    }
}
