//! The cut's hysteresis on the CPU twin (`reference::cut_draws_held`): a camera that wavers about a
//! level change does not change level back and forth. The GPU side of the same rule is
//! `gpu_cull.rs` (`hysteresis_keeps_the_cut_still_under_jitter_and_releases_it_outside_the_band`).

mod common;
use bytemuck::Zeroable;
use helio_pass_vg_cull::reference::{
    cut_draws_held_by, cut_fade, instance_project, RefInstance, RefView,
};
use helio_pass_vg_cull::{FADE_ONE, INF_ERROR, TAU_HYST};
use helio_vg_format::{GpuCluster, GpuVgInstance};

const TAU: f32 = 1.0;
const SPHERE: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
/// The group's nearest point is this far from the eye where its error projects to exactly `TAU`.
const AT: f32 = 99.0;

fn view(away: f32) -> RefView {
    RefView::looking_down_neg_z(
        [0.0, 0.0, away + SPHERE[3]],
        60f32.to_radians(),
        0.1,
        1080.0,
    )
}

/// How often the level changes over `frames` as the distance alternates 5% either side of `AT`,
/// starting `first` of it. `memory`: whether last frame's refinement is handed to the cut.
fn level_changes(first: f32, frames: u32, memory: bool, hysteresis: f32) -> u32 {
    let away = |frame| AT * if frame % 2 == 0 { first } else { 2.0 - first };
    changes_over(
        (0..frames).map(|frame| view(away(frame))),
        memory,
        hysteresis,
    )
}

/// How often the level changes as the group is seen from each of `views` in turn.
fn changes_over(views: impl Iterator<Item = RefView>, memory: bool, hysteresis: f32) -> u32 {
    let mut inst = GpuVgInstance::zeroed();
    inst.lod_error_scale = 1.0;
    let inst = RefInstance::translated_scaled([0.0; 3], 1.0, inst);
    let reference = view(AT);
    let error = TAU * AT / (reference.proj_y * 0.5 * reference.screen_height);
    assert!((instance_project(&reference, &inst, error, SPHERE) - TAU).abs() < 1.0e-3);
    // One group of one fine cluster, and the coarse cluster made from it.
    let mut fine = GpuCluster::zeroed();
    (
        fine.sphere,
        fine.self_error,
        fine.parent_sphere,
        fine.parent_error,
    ) = (SPHERE, 0.0, SPHERE, error);
    let mut coarse = GpuCluster::zeroed();
    (
        coarse.sphere,
        coarse.self_error,
        coarse.parent_sphere,
        coarse.parent_error,
    ) = (SPHERE, error, SPHERE, INF_ERROR);

    let (mut held, mut level, mut changes) = (false, None, 0);
    for v in views {
        let was = held;
        let draws = |c: &GpuCluster| {
            cut_draws_held_by(&v, TAU, hysteresis, &inst, c, true, &|_, _| memory && was)
        };
        let (near, far) = (draws(&fine), draws(&coarse));
        assert!(near != far, "exactly one of the two levels is drawn");
        if level.is_some_and(|last| last != near) {
            changes += 1;
        }
        level = Some(near);
        held = near;
    }
    changes
}

#[test]
fn a_distance_wavering_about_a_level_change_changes_level_at_most_once() {
    assert_eq!(
        level_changes(0.95, 32, true, TAU_HYST),
        0,
        "refined first: held refined"
    );
    assert_eq!(
        level_changes(1.05, 32, true, TAU_HYST),
        1,
        "coarse first: refines once and stays"
    );
    // Without the memory the same camera changes level every frame.
    assert_eq!(level_changes(0.95, 32, false, TAU_HYST), 31);
}

/// A camera that comes nearer and goes away again changes level once each way, whether it takes a
/// thousand frames or passes the whole band in one.
#[test]
fn a_flight_past_a_level_change_changes_level_once_each_way_at_any_speed() {
    const TRIPS: u32 = 3;
    for step in [1.001f32, 1.01, 1.1, 1.7, 8.0] {
        let steps = (16f32.ln() / step.ln()).ceil() as i32;
        // From a quarter of the distance to four times it, and back.
        let trip = (0..steps).chain((1..=steps).rev());
        let flight = (0..TRIPS).flat_map(|_| trip.clone()).chain([0]);
        let views = flight.map(|i| view(AT * 0.25 * step.powi(i).min(16.0)));
        assert_eq!(
            changes_over(views, true, TAU_HYST),
            2 * TRIPS,
            "each frame {step} times as far as the last"
        );
    }
}

/// A picture whose resolution follows the frame time changes the size of an error in pixels as a
/// change of distance does, and is held in the same way. A resolution that stays changed is
/// followed.
#[test]
fn a_resolution_wavering_about_a_level_change_changes_level_at_most_once() {
    let at_scale = |scale: f32| RefView {
        screen_height: 1080.0 * scale,
        ..view(AT)
    };
    let wavering = |frame: u32| at_scale(if frame.is_multiple_of(2) { 1.05 } else { 0.95 });
    let changes = |memory| changes_over((0..32).map(wavering), memory, TAU_HYST);
    assert_eq!((changes(true), changes(false)), (0, 31));
    let halved = (0..32).map(|frame| at_scale(if frame < 8 { 1.05 } else { 0.5 }));
    assert_eq!(changes_over(halved, true, TAU_HYST), 1);
}

/// The setting at 0 is the cut without memory, whatever was drawn last frame.
#[test]
fn no_hysteresis_makes_the_level_a_function_of_the_view() {
    assert_eq!(level_changes(0.95, 32, true, 0.0), 31);
}

/// The CPU rule of the level cross-fade: along a leaf-to-root path the intervals meet end to
/// start and cover the whole range.
#[test]
fn level_fade_intervals_partition_every_leaf_to_root_path() {
    let dag = common::build(64, true);
    let v = RefView::looking_down_neg_z([31.0, 0.0, 400.0], 2.0, 0.1, 1080.0);
    let inst = RefInstance::translated_scaled(
        [0.0; 3],
        1.0,
        GpuVgInstance {
            asset_slot: 0,
            flags: 0,
            lod_error_scale: 1.0,
            object_row: 0,
        },
    );
    let mut faded = 0;
    for tau in [0.5f32, 2.0, 6.0, 20.0, 100.0] {
        for leaf in 0..dag.clusters.len() {
            if dag.level[leaf] != 0 {
                continue;
            }
            let (mut at, mut covered) = (leaf, 0);
            loop {
                let (lo, hi) = cut_fade(&v, tau, 0.5, &inst, &dag.clusters[at], true);
                assert!(lo <= hi);
                if lo < hi {
                    assert_eq!(lo, covered, "tau={tau} leaf={leaf}");
                    covered = hi;
                    faded += usize::from((lo, hi) != (0, FADE_ONE));
                }
                let Some(next) =
                    dag.consumer_group[at].and_then(|g| dag.produced_by[g as usize].first())
                else {
                    break;
                };
                at = *next as usize;
            }
            assert_eq!(covered, FADE_ONE, "tau={tau} leaf={leaf}");
        }
    }
    assert!(faded > 0);
}
