//! What the exposure does to a surface that gives off its own light: the same
//! as to any other light. It multiplies the picture, never the light in the
//! scene, and the automatic exposure meters what glows.

mod drawn;

use drawn::Drawn;
use glam::Vec3;
use helio::Camera;
use helio_mats::MaterialRow;
use helio_pass_postprocess::{ExposureMode, PostProcessSettings};
use meshes_examples::v3_demo_common::*;

/// A box's front fills the view.
fn facing() -> Camera {
    Camera::perspective_look_at(
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::ZERO,
        Vec3::Y,
        std::f32::consts::FRAC_PI_4,
        1.0,
        0.1,
        100.0,
    )
}

/// A black surface that gives off `strength` of an orange light.
fn glowing(strength: f32) -> MaterialRow {
    MaterialRow::new([0.0, 0.0, 0.0, 1.0], 1.0, 0.0, [1.0, 0.5, 0.25], strength)
}

/// `stops` of manual exposure.
fn manual(stops: f32) -> PostProcessSettings {
    PostProcessSettings {
        exposure_mode: ExposureMode::Manual,
        exposure_compensation: stops,
        ..Default::default()
    }
}

/// The middle of the view: its light in the scene and in the picture.
fn seen(drawn: &mut Drawn, settings: &PostProcessSettings, frames: usize) -> (Vec3, [u8; 4]) {
    set_post_baseline(&mut drawn.renderer, settings);
    drawn.settle(frames);
    let middle = (drawn::SIZE / 2 * drawn::SIZE + drawn::SIZE / 2) as usize;
    (drawn.light()[middle], drawn.picture()[middle])
}

fn apart(a: [u8; 4], b: [u8; 4]) -> u8 {
    (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap()
}

#[test]
fn a_stop_of_exposure_is_twice_the_emission_in_the_picture_and_nothing_in_the_scene() {
    let Some(mut drawn) = Drawn::new(facing()) else {
        return;
    };
    let glow = drawn.object(box_mesh([0.0; 3], [1.0; 3]), 1.8, glowing(1.0));
    let mut pictures = Vec::new();
    for stops in [-3.0f32, -1.0, 0.0, 1.0, 3.0] {
        let gain = stops.exp2();
        drawn.wear(glow, glowing(0.2));
        let (light, exposed) = seen(&mut drawn, &manual(stops), 4);
        let want = Vec3::new(1.0, 0.5, 0.25) * 0.2;
        assert!(
            (light - want).abs().max_element() < 0.02 * want.x,
            "{stops} stops: {light} in the scene, not {want}"
        );
        drawn.wear(glow, glowing(0.2 * gain));
        let (_, brighter) = seen(&mut drawn, &manual(0.0), 4);
        assert!(
            apart(exposed, brighter) <= 2,
            "{stops} stops {exposed:?}, {gain} times the emission {brighter:?}"
        );
        pictures.push(exposed);
    }
    assert!(
        pictures.windows(2).all(|p| p[0][0] < p[1][0]),
        "each stop is brighter: {pictures:?}"
    );
}

#[test]
fn what_glows_and_what_is_lit_take_the_same_exposure() {
    // A wall that returns as much light as the glowing one gives off.
    const LIGHT: f32 = 0.25;
    const ALBEDO: f32 = 0.5;
    let Some(mut drawn) = Drawn::new(facing()) else {
        return;
    };
    let mut lit = MaterialRow::new([ALBEDO, ALBEDO, ALBEDO, 1.0], 1.0, 0.0, [0.0; 3], 0.0);
    // The specular workflow of weight 0: a surface of Lambert alone.
    lit.workflow = helio_mats::MaterialWorkflow::Specular as u32;
    lit.roughness_metallic[3] = 0.0;
    let glow = MaterialRow::new([0.0, 0.0, 0.0, 1.0], 1.0, 0.0, [1.0; 3], LIGHT);
    let wall = drawn.object(box_mesh([0.0; 3], [1.0; 3]), 1.8, lit);
    let lux = LIGHT * std::f32::consts::PI / ALBEDO;
    let sun = directional_light([0.0, 0.0, -1.0], [1.0; 3], lux);
    spawn_light(&mut drawn.scene.world, sun);
    for stops in [-2.0f32, 0.0, 2.0] {
        drawn.wear(wall, lit);
        let (lit_light, lit_picture) = seen(&mut drawn, &manual(stops), 4);
        drawn.wear(wall, glow);
        let (light, picture) = seen(&mut drawn, &manual(stops), 4);
        assert!(
            (lit_light - light).abs().max_element() < 0.02 * LIGHT,
            "{lit_light} lit, {light} glowing"
        );
        assert!(
            apart(lit_picture, picture) <= 2,
            "{stops} stops: {lit_picture:?} lit, {picture:?} glowing"
        );
    }
}

#[test]
fn the_automatic_exposure_meters_what_glows() {
    let Some(mut drawn) = Drawn::new(facing()) else {
        return;
    };
    let glow = drawn.object(box_mesh([0.0; 3], [1.0; 3]), 1.8, glowing(1.0));
    // Long frames, so the eye has adapted within a few.
    drawn.renderer.set_frame_delta_override(Some(1.0));
    let auto = PostProcessSettings {
        exposure_mode: ExposureMode::Auto,
        exposure_min: -4.0,
        exposure_max: 4.0,
        ..Default::default()
    };
    let mut at = |strength: f32| {
        drawn.wear(glow, glowing(strength));
        seen(&mut drawn, &auto, 12).1
    };
    let [dim, middle, bright] = [0.1, 0.4, 1.6].map(&mut at);
    // 16 times the light, and the same picture.
    assert!(apart(dim, middle) <= 3, "{dim:?} {middle:?}");
    assert!(apart(bright, middle) <= 3, "{bright:?} {middle:?}");
    // Past the limit the exposure holds, so more light is a brighter picture.
    let [past, far_past] = [16.0, 64.0].map(&mut at);
    assert!(
        past[0] > middle[0] + 10 && far_past[1] > past[1] + 10,
        "{middle:?} {past:?} {far_past:?}"
    );
}
