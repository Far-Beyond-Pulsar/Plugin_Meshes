//! The light a surface sends back under each kind of light, against the sum
//! done by hand: a wall with no specular lobe returns `albedo / pi` of its
//! illuminance. Checked at every pixel, after the light's whole way through
//! the frame (culling, the direct pass, the deferred composite).

mod drawn;

use std::f32::consts::PI;

use drawn::{Drawn, SIZE};
use glam::Vec3;
use helio::Camera;
use helio_light_api::GpuLight;
use helio_mats::MaterialRow;
use meshes_examples::v3_demo_common::*;

const ALBEDO: f32 = 0.6;
/// The wall: the front of a cube about the origin, 2 m a side, at z = 1.
const WALL: f32 = 1.0;

/// The wall fills the view.
fn facing() -> Camera {
    let away = 3.0f32;
    Camera::perspective_look_at(
        Vec3::new(0.0, 0.0, WALL + away),
        Vec3::ZERO,
        Vec3::Y,
        2.0 * (1.0 / away).atan(),
        1.0,
        0.1,
        100.0,
    )
}

/// Where the middle of a pixel meets the wall.
fn on_the_wall(pixel: usize) -> Vec3 {
    let side = SIZE as f32;
    let (x, y) = (pixel as u32 % SIZE, pixel as u32 / SIZE);
    Vec3::new(
        (x as f32 + 0.5) / side * 2.0 - 1.0,
        1.0 - (y as f32 + 0.5) / side * 2.0,
        WALL,
    )
}

/// A dielectric that reflects nothing at its surface: Lambert alone.
fn chalk() -> MaterialRow {
    let mut row = MaterialRow::new([ALBEDO, ALBEDO, ALBEDO, 1.0], 1.0, 0.0, [0.0; 3], 0.0);
    // The specular workflow (`MATERIAL_WORKFLOW_SPECULAR`) of weight 0.
    row.workflow = helio_mats::MaterialWorkflow::Specular as u32;
    row.roughness_metallic[3] = 0.0;
    row
}

/// The share of its candela over distance squared a local light of `range`
/// still has at `distance`: the engine's window, which only the end of the
/// range feels.
fn window(distance: f32, range: f32) -> f32 {
    (1.0 - (distance / range).powi(4)).max(0.0)
}

/// Draws the wall under `lights` and checks every pixel against `illuminance`
/// at its point (lux, of white light), to `within` of the brightest.
fn check(what: &str, lights: &[GpuLight], within: f32, illuminance: impl Fn(Vec3) -> f32) {
    let Some(mut drawn) = Drawn::new(facing()) else {
        return;
    };
    drawn.object(box_mesh([0.0; 3], [1.0; 3]), 1.8, chalk());
    for light in lights {
        spawn_light(&mut drawn.scene.world, *light);
    }
    drawn.settle(8);
    let got = drawn.light();
    let want: Vec<f32> = (0..got.len())
        .map(|k| ALBEDO / PI * illuminance(on_the_wall(k)))
        .collect();
    let most = want.iter().copied().fold(0.0, f32::max);
    assert!(most > 0.0, "{what}: the reference is dark");
    // The outermost pixels meet the cube's edges.
    let inside = |k: usize| {
        let (x, y) = (k as u32 % SIZE, k as u32 / SIZE);
        (2..SIZE - 2).contains(&x) && (2..SIZE - 2).contains(&y)
    };
    let mut worst = (0.0f32, 0);
    for k in (0..got.len()).filter(|&k| inside(k)) {
        let off = (got[k] - Vec3::splat(want[k])).abs().max_element();
        if off > worst.0 {
            worst = (off, k);
        }
    }
    let (off, k) = worst;
    eprintln!("{what}: off by {:.4} of the brightest at most", off / most);
    assert!(
        off <= within * most,
        "{what}: {} at {}, not {}",
        got[k],
        on_the_wall(k),
        want[k]
    );
}

#[test]
fn a_directional_light_gives_its_lux_times_the_cosine() {
    for degrees in [0.0f32, 40.0, 75.0] {
        let (sin, cos) = degrees.to_radians().sin_cos();
        let sun = directional_light([-sin, 0.0, -cos], [1.0; 3], 3.0);
        check(&format!("{degrees} degrees"), &[sun], 0.01, |_| 3.0 * cos);
    }
    // From behind the wall it gives nothing: what is there is the other's.
    let lights = [
        directional_light([0.0, 0.0, 1.0], [1.0; 3], 50.0),
        directional_light([0.0, 0.0, -1.0], [1.0; 3], 1.0),
    ];
    check("one from behind", &lights, 0.01, |_| 1.0);
}

#[test]
fn a_point_light_falls_off_with_the_square_of_its_distance() {
    // Candela at a height over the wall and to a side: near enough that the
    // corners are several times as far as the middle, and far.
    for (at, candela, range) in [
        (Vec3::new(0.3, -0.2, WALL + 0.6), 2.0, 50.0),
        (Vec3::new(-1.0, 1.0, WALL + 3.0), 30.0, 50.0),
        // At the end of its range, where the window takes it to nothing.
        (Vec3::new(0.0, 0.0, WALL + 1.0), 5.0, 1.3),
    ] {
        let light = point_light(at.to_array(), [1.0; 3], candela, range);
        check(&format!("a point at {at}"), &[light], 0.015, |p| {
            let toward = at - p;
            let distance = toward.length();
            candela / distance.powi(2) * (toward.z / distance) * window(distance, range)
        });
    }
}

#[test]
fn a_spot_light_is_a_point_light_inside_its_cone_and_nothing_outside() {
    let at = Vec3::new(0.2, 0.1, WALL + 1.5);
    let aimed = (Vec3::new(-0.1, 0.0, WALL) - at).normalize();
    let (candela, range) = (8.0, 40.0);
    for (inner, outer) in [(10.0f32, 25.0f32), (20.0, 40.0), (5.0, 60.0)] {
        let (inner, outer) = (inner.to_radians(), outer.to_radians());
        let light = spot_light(
            at.to_array(),
            aimed.to_array(),
            [1.0; 3],
            candela,
            range,
            inner,
            outer,
        );
        let what = format!(
            "{:.0} to {:.0} degrees",
            inner.to_degrees(),
            outer.to_degrees()
        );
        check(&what, &[light], 0.015, |p| {
            let toward = at - p;
            let distance = toward.length();
            // Smooth in the cosine between the two cones.
            let cosine = (-toward / distance).dot(aimed);
            let t = ((cosine - outer.cos()) / (inner.cos() - outer.cos())).clamp(0.0, 1.0);
            let cone = t * t * (3.0 - 2.0 * t);
            candela / distance.powi(2) * (toward.z / distance) * window(distance, range) * cone
        });
    }
}

#[test]
fn lights_add_up() {
    let at = Vec3::new(0.5, 0.5, WALL + 1.0);
    let lights = [
        directional_light([0.0, 0.0, -1.0], [1.0; 3], 0.5),
        point_light(at.to_array(), [1.0; 3], 1.0, 50.0),
        point_light(at.to_array(), [1.0; 3], 2.0, 50.0),
    ];
    check("a sun and two lamps", &lights, 0.015, |p| {
        let toward = at - p;
        let distance = toward.length();
        0.5 + 3.0 / distance.powi(2) * (toward.z / distance) * window(distance, 50.0)
    });
}
