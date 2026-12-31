//! The shadows of lights against the geometry that throws them: how wide the
//! soft edge under a light of some size is, and that a light whose range or
//! cone changes is soon seen with its new shadows, not with the ones its
//! shadow map kept.

mod drawn;

use std::f32::consts::PI;

use drawn::{Drawn, SIZE};
use glam::Vec3;
use helio::Camera;
use helio_light_api::GpuLight;
use helio_mats::MaterialRow;
use meshes_examples::v3_demo_common::*;

/// Where the local lights are: to the side, so the camera sees past what
/// throws the shadow.
const LAMP: Vec3 = Vec3::new(-2.0, 0.0, 4.0);
/// Frames after which a new shadow is there in full: it fades in.
const FADE: usize = 30;
/// The board that throws the shadow: its height over the wall and the edge
/// (a line along y) whose shadow is in view.
const HEIGHT: f32 = 1.0;
const EDGE: f32 = -0.5;

/// The wall z = 0 from straight ahead, 1.8 m of it.
fn facing() -> Camera {
    Camera::perspective_look_at(
        Vec3::new(0.0, 0.0, 3.0),
        Vec3::ZERO,
        Vec3::Y,
        2.0 * (0.9f32 / 3.0).atan(),
        1.0,
        0.1,
        100.0,
    )
}

/// Where the middle of a pixel of column `x` meets the wall.
fn across(x: u32) -> f32 {
    ((x as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0) * 0.9
}

/// The wall, with the board over it or without, under `light`.
fn scene(board: bool, light: GpuLight) -> Option<(Drawn, pulsar_scenedb::Entity)> {
    let mut drawn = Drawn::new(facing())?;
    let white = MaterialRow::new([0.8, 0.8, 0.8, 1.0], 1.0, 0.0, [0.0; 3], 0.0);
    drawn.object(box_mesh([0.0, 0.0, -0.1], [6.0, 6.0, 0.1]), 8.6, white);
    if board {
        let half = 0.5;
        let middle = [EDGE - half, 0.0, HEIGHT];
        drawn.object(box_mesh(middle, [half, 3.0, 0.005]), 3.4, white);
    }
    let light = spawn_light(&mut drawn.scene.world, light);
    Some((drawn, light))
}

fn shadowed(mut light: GpuLight) -> GpuLight {
    light.shadow_index = SHADOW_BASES[0];
    light
}

/// The share of the light each column of the wall takes past the board, over
/// the middle rows.
fn shares(light: GpuLight) -> Option<Vec<f32>> {
    let light_of = |board| {
        let (mut drawn, _) = scene(board, light)?;
        drawn.settle(FADE);
        let light = drawn.light();
        let rows = SIZE / 4..SIZE * 3 / 4;
        Some(
            (0..SIZE)
                .map(|x| rows.clone().map(|y| light[(y * SIZE + x) as usize].y).sum())
                .collect::<Vec<f32>>(),
        )
    };
    let (past, open) = (light_of(true)?, light_of(false)?);
    Some(past.iter().zip(open).map(|(p, o)| p / o).collect())
}

/// The share of a disc that a straight edge leaves, its middle `s` radii
/// inside the lit side.
fn disc_past(s: f32) -> f32 {
    let s = s.clamp(-1.0, 1.0);
    0.5 + (s * (1.0 - s * s).sqrt() + s.asin()) / PI
}

/// Checks `shares` against the share `want` says of each column: the width of
/// the soft edge (from a fifth to four fifths of the light), to a share
/// `within` of it, and where its middle is.
fn check(what: &str, shares: &[f32], within: f32, want: impl Fn(f32) -> f32) {
    // The board itself hides the wall to the left of this.
    let first = EDGE * 3.0 / (3.0 - HEIGHT) + 0.05;
    let columns: Vec<(f32, f32, f32)> = (1..SIZE - 1)
        .map(|x| (across(x), shares[x as usize], want(across(x))))
        .filter(|c| c.0 > first)
        .collect();
    // Where the share passes `level`, between the two columns about it.
    let passes = |level: f32, of: fn(&(f32, f32, f32)) -> f32| {
        let pair = columns
            .windows(2)
            .find(|c| of(&c[0]) < level && of(&c[1]) >= level)
            .unwrap_or_else(|| panic!("{what}: never {level}: {columns:?}"));
        let (a, b) = (of(&pair[0]), of(&pair[1]));
        pair[0].0 + (level - a) / (b - a) * (pair[1].0 - pair[0].0)
    };
    let width = |of| passes(0.8, of) - passes(0.2, of);
    let (seen, wanted) = (width(|c| c.1), width(|c| c.2));
    let (at, wanted_at) = (passes(0.5, |c| c.1), passes(0.5, |c| c.2));
    let off = columns
        .iter()
        .map(|c| (c.1 - c.2).abs())
        .fold(0.0, f32::max);
    eprintln!("{what}: {seen:.4} m wide, not {wanted:.4}; middle at {at:.4}, not {wanted_at:.4}; a share off by {off:.3} at most");
    assert!(
        (seen / wanted - 1.0).abs() < within,
        "{what}: {seen} m wide, not {wanted}"
    );
    assert!(
        (at - wanted_at).abs() < 0.02,
        "{what}: middle at {at}, not {wanted_at}"
    );
}

#[test]
fn a_local_lights_soft_edge_is_as_wide_as_its_size_makes_it() {
    for radius in [0.1f32, 0.2, 0.4] {
        let mut light = shadowed(point_light(LAMP.to_array(), [1.0; 3], 100.0, 40.0));
        light.shape = [0.0, radius, 0.0, 0.0];
        let Some(shares) = shares(light) else {
            return;
        };
        // The plane through a point of the wall and the board's edge cuts the
        // ball of the light: how far its middle is on the lit side.
        check(&format!("a ball of {radius} m"), &shares, 0.15, |x| {
            let to_edge = Vec3::new(EDGE - x, 0.0, HEIGHT);
            let lit = Vec3::new(HEIGHT, 0.0, x - EDGE).normalize();
            debug_assert!(lit.dot(to_edge).abs() < 1e-4);
            disc_past((LAMP - Vec3::new(x, 0.0, 0.0)).dot(lit) / radius)
        });
    }
}

#[test]
fn the_suns_soft_edge_is_as_wide_as_its_disc_makes_it() {
    let toward = Vec3::new(-0.5, 0.0, 1.0).normalize();
    for radius in [0.03f32, 0.06, 0.12] {
        let mut sun = shadowed(directional_light((-toward).to_array(), [1.0; 3], 3.0));
        sun.shape = [0.0, radius, 0.0, 0.0];
        let Some(shares) = shares(sun) else {
            return;
        };
        check(&format!("a sun of {radius} radians"), &shares, 0.12, |x| {
            let lit = Vec3::new(HEIGHT, 0.0, x - EDGE).normalize();
            disc_past(toward.dot(lit).asin() / radius)
        });
    }
}

#[test]
fn a_light_whose_range_or_cone_changes_is_seen_with_its_new_shadows() {
    let point = |range| shadowed(point_light(LAMP.to_array(), [1.0; 3], 100.0, range));
    // Aimed at `aim` along the wall.
    let spot = |aim: f32, range, outer: f32| {
        let (at, inner) = (LAMP.to_array(), outer * 0.9);
        let toward = (Vec3::new(aim, 0.0, 0.0) - LAMP).normalize().to_array();
        shadowed(spot_light(at, toward, [1.0; 3], 100.0, range, inner, outer))
    };
    for (what, before, after) in [
        ("a point's longer range", point(6.0), point(60.0)),
        ("a point's shorter range", point(60.0), point(6.0)),
        ("a spot's range", spot(0.0, 6.0, 0.7), spot(0.0, 60.0, 0.7)),
        // The narrow cone's shadow map ends short of the shadow in view.
        (
            "a spot's wider cone",
            spot(-2.5, 20.0, 0.35),
            spot(-2.5, 20.0, 1.0),
        ),
        (
            "a spot's narrower cone",
            spot(0.0, 20.0, 1.0),
            spot(0.0, 20.0, 0.35),
        ),
    ] {
        let Some((mut fresh, _)) = scene(true, after) else {
            return;
        };
        fresh.settle(FADE);
        let want = fresh.light();
        let (mut drawn, light) = scene(true, before).expect("the adapter is there");
        drawn.settle(FADE);
        update_light(&mut drawn.scene.world, light, after);
        // The plan of the shadow maps follows its lights a few frames late,
        // and the map gets the size its light is due over some more.
        drawn.settle(8);
        let soon = drawn.light();
        drawn.settle(12);
        let later = drawn.light();
        let most = want.iter().map(|c| c.y).fold(0.0, f32::max);
        let dark = want.iter().filter(|c| c.y < 0.05 * most).count();
        assert!(
            most > 0.0 && dark > want.len() / 10 && dark < want.len() * 9 / 10,
            "{what}: a part is in shadow ({dark} of {})",
            want.len()
        );
        let off = |got: &[Vec3]| {
            let off = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (*a - *b).abs().max_element());
            off.fold(0.0, f32::max) / most
        };
        let (soon, later) = (off(&soon), off(&later));
        eprintln!("{what}: off by {soon:.3} at most at first, {later:.3} later; {dark} dark");
        assert!(soon < 0.3, "{what}: off by {soon} after 8 frames");
        assert!(later < 0.02, "{what}: off by {later} once settled");
    }
}
