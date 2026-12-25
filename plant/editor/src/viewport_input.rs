//! How the preview viewport reads the mouse and keyboard: the level editor's mapping, ported.
//!
//! The level editor (`ui_level_editor::ui::viewport`: `input_thread`, `build_mouse`, `build_handlers`; the
//! renderer's `camera_move::fly_camera`) flies a free camera:
//!
//! * hold the right button to look (0.0025 rad per pixel) and fly with W/A/S/D (level movement), E or Space up,
//!   Q or Ctrl down, Shift three times faster; W wins over S, D over A, E/Space over Q/Ctrl;
//! * Shift + right button, or the middle button, pans in the view plane (0.01 x speed per pixel);
//! * the wheel with the right button held changes the fly speed (0.5 per pixel of wheel, at least 1); without it
//!   the wheel does nothing in a perspective view;
//! * F frames the plant again.
//!
//! What the level editor has no use for and one plant does: the left button turns the plant (the camera orbits
//! it), the left and right arrows turn it an eighth, and the wheel alone comes closer or backs off.
//!
//! The fly speed starts from the editor setting `editor/viewport/camera_move_speed` (default 10, at least 1), the
//! same key the level editor reads. The level editor has no look-inversion setting and no camera keymap entry (it
//! polls the physical keys while the right button is held), so there is none here either.
//!
//! Not ported: the renderer's altitude speed scale, which needs ground the private scene does not report.
//!
//! This file is pure (no GPUI) so the mapping is tested.

/// Radians per pixel of look (`fly_camera`'s `LOOK`).
pub const LOOK: f32 = 0.0025;
/// Pan per pixel, times the fly speed (`fly_camera`'s `PAN`).
pub const PAN: f32 = 0.01;
/// The Shift speed multiplier.
pub const BOOST: f32 = 3.0;
/// The pitch limit (`fly_camera::PITCH_LIMIT`).
pub const PITCH_LIMIT: f32 = 1.5;
/// The fly speed when the setting is absent (the level editor's default), units per second.
pub const DEFAULT_SPEED: f32 = 10.0;
/// The slowest fly speed.
pub const MIN_SPEED: f32 = 1.0;
/// Speed change per pixel of wheel while the right button is held.
pub const SPEED_PER_WHEEL: f32 = 0.5;

/// What the pointer is doing to the camera.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Capture {
    None,
    /// Look and fly (right button).
    Rotate,
    /// Pan in the view plane (middle button, or Shift + right button).
    Pan,
}

/// Radians the plant turns by per pixel of a left drag.
pub const TURN: f32 = 0.01;
/// An arrow key's turn: one of the eight sides the plant is compared from.
pub const EIGHTH: f32 = std::f32::consts::FRAC_PI_4;
/// How far a turn tips the camera: just under level with the ground, and just short of straight down.
const TIP: (f32, f32) = (-1.45, 0.25);
/// Closer by this share of the distance per pixel of wheel, and never nearer than this many metres.
const ZOOM_PER_WHEEL: f32 = 0.002;
const NEAREST: f64 = 0.3;

/// How the camera changed, which decides whether the renderers keep their temporal history.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    /// Continuous motion (orbit drag, zoom, fly, pan, a reframing as the pane resizes): the history is reprojected.
    Step,
    /// Straight to another view (an arrow key's eighth turn, F): the history starts over.
    Cut,
}

impl Change {
    pub fn is_cut(self) -> bool {
        self == Self::Cut
    }
}

/// The capture a button press starts. `None` for the left button, which turns the plant.
pub fn capture_for(button: Button, shift: bool) -> Capture {
    match button {
        Button::Right if shift => Capture::Pan,
        Button::Right => Capture::Rotate,
        Button::Middle => Capture::Pan,
        Button::Left => Capture::None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Button {
    Left,
    Middle,
    Right,
}

/// The fly keys held now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Keys {
    pub w: bool,
    pub a: bool,
    pub s: bool,
    pub d: bool,
    pub q: bool,
    pub e: bool,
    pub space: bool,
    pub ctrl: bool,
    pub shift: bool,
}

impl Keys {
    /// Sets the key named as GPUI names it (lower case; "space"). Returns false for a key that is not a fly key.
    pub fn set(&mut self, key: &str, down: bool) -> bool {
        match key {
            "w" => self.w = down,
            "a" => self.a = down,
            "s" => self.s = down,
            "d" => self.d = down,
            "q" => self.q = down,
            "e" => self.e = down,
            "space" => self.space = down,
            _ => return false,
        }
        true
    }

    /// (forward, right, up) each -1, 0 or 1, and the boost, with the level editor's precedence.
    pub fn axes(&self) -> (f32, f32, f32, bool) {
        let forward = if self.w {
            1.0
        } else if self.s {
            -1.0
        } else {
            0.0
        };
        let right = if self.d {
            1.0
        } else if self.a {
            -1.0
        } else {
            0.0
        };
        let up = if self.e || self.space {
            1.0
        } else if self.q || self.ctrl {
            -1.0
        } else {
            0.0
        };
        (forward, right, up, self.shift)
    }

    pub fn any_fly_key(&self) -> bool {
        self.w || self.a || self.s || self.d || self.q || self.e || self.space
    }
}

/// The fly speed from the editor settings (`editor/viewport/camera_move_speed`), at least [`MIN_SPEED`].
pub fn configured_speed() -> f32 {
    engine_state::settings::global_config()
        .get(
            engine_state::settings::NS_EDITOR,
            "viewport",
            "camera_move_speed",
        )
        .ok()
        .and_then(|value| value.as_float().ok())
        .filter(|value| value.is_finite() && value.abs() <= f64::from(f32::MAX))
        .map_or(DEFAULT_SPEED, |value| value as f32)
        .max(MIN_SPEED)
}

/// The speed after `wheel_y` pixels of wheel with the right button held.
pub fn scrolled_speed(speed: f32, wheel_y: f32) -> f32 {
    let next = speed + wheel_y * SPEED_PER_WHEEL;
    if next.is_finite() {
        next.max(MIN_SPEED)
    } else {
        speed
    }
}

/// A free camera: an eye and the direction it looks, the renderer's convention
/// (forward = (sin yaw cos pitch, sin pitch, -cos yaw cos pitch)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rig {
    pub eye: [f64; 3],
    pub yaw: f32,
    pub pitch: f32,
}

impl Rig {
    pub fn forward(&self) -> [f64; 3] {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        [f64::from(sy * cp), f64::from(sp), f64::from(-cy * cp)]
    }

    /// The view's right and up (up leans with the pitch, as the renderer's `camera_basis`).
    fn right_and_screen_up(&self) -> ([f64; 3], [f64; 3]) {
        let (sy, cy) = self.yaw.sin_cos();
        let right = [f64::from(cy), 0.0, f64::from(sy)];
        let f = self.forward();
        // up = right x forward
        let up = [
            right[1] * f[2] - right[2] * f[1],
            right[2] * f[0] - right[0] * f[2],
            right[0] * f[1] - right[1] * f[0],
        ];
        (right, up)
    }

    /// Looks by a pointer movement in pixels (right: turn right, down: look down).
    pub fn look(&mut self, dx: f32, dy: f32) {
        self.yaw += dx * LOOK;
        self.pitch = (self.pitch - dy * LOOK).clamp(-PITCH_LIMIT, PITCH_LIMIT);
    }

    /// Flies for `dt` seconds: level forward and right, world up, at `speed` (units per second), boosted by Shift.
    pub fn fly(&mut self, keys: &Keys, speed: f32, dt: f32) {
        let (forward, right, up, boost) = keys.axes();
        let speed = f64::from(speed * if boost { BOOST } else { 1.0 }) * f64::from(dt);
        let (sy, cy) = self.yaw.sin_cos();
        let level_forward = [f64::from(sy), 0.0, f64::from(-cy)];
        let level_right = [f64::from(cy), 0.0, f64::from(sy)];
        for i in 0..3 {
            self.eye[i] += level_right[i] * f64::from(right) * speed
                + level_forward[i] * f64::from(forward) * speed;
        }
        self.eye[1] += f64::from(up) * speed;
    }

    /// Pans by a pointer movement in pixels, in the view plane (drag the world with the pointer).
    pub fn pan(&mut self, dx: f32, dy: f32, speed: f32) {
        let step = f64::from(PAN * speed.max(1.0));
        let (right, up) = self.right_and_screen_up();
        for i in 0..3 {
            self.eye[i] += right[i] * f64::from(-dx) * step + up[i] * f64::from(dy) * step;
        }
    }

    /// Turns the plant standing at `pivot` by angles in radians: the camera moves round it, facing it.
    pub fn turn(&mut self, pivot: [f64; 3], yaw: f32, pitch: f32) {
        let away = self.distance(pivot);
        self.yaw = (self.yaw + yaw).rem_euclid(std::f32::consts::TAU);
        self.pitch = (self.pitch + pitch).clamp(TIP.0, TIP.1);
        *self = self.framed(pivot, away as f32);
    }

    /// Comes closer to `pivot` (or backs off) by `wheel_y` pixels of wheel, along the view.
    pub fn zoom(&mut self, pivot: [f64; 3], wheel_y: f32) {
        let away = self.distance(pivot);
        let to =
            (away * f64::from((-wheel_y * ZOOM_PER_WHEEL).clamp(-1.0, 1.0).exp())).max(NEAREST);
        let f = self.forward();
        for i in 0..3 {
            self.eye[i] += f[i] * (away - to);
        }
    }

    pub fn distance(&self, to: [f64; 3]) -> f64 {
        (0..3)
            .map(|i| (self.eye[i] - to[i]).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    /// The camera that looks at `focus` from `distance` back along the current view (what F does).
    pub fn framed(&self, focus: [f64; 3], distance: f32) -> Rig {
        let f = self.forward();
        let d = f64::from(distance);
        Rig {
            eye: [
                focus[0] - f[0] * d,
                focus[1] - f[1] * d,
                focus[2] - f[2] * d,
            ],
            ..*self
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rig() -> Rig {
        Rig {
            eye: [0.0, 5.0, 0.0],
            yaw: 0.0,
            pitch: 0.0,
        }
    }

    #[::core::prelude::v1::test]
    fn the_buttons_map_as_the_level_editor_maps_them() {
        assert_eq!(capture_for(Button::Right, false), Capture::Rotate);
        assert_eq!(capture_for(Button::Right, true), Capture::Pan);
        assert_eq!(capture_for(Button::Middle, false), Capture::Pan);
        assert_eq!(capture_for(Button::Left, false), Capture::None);
    }

    #[::core::prelude::v1::test]
    fn the_fly_keys_have_the_level_editors_precedence() {
        let mut k = Keys::default();
        for key in ["w", "s", "d", "a", "e", "q"] {
            assert!(k.set(key, true));
        }
        assert_eq!(k.axes(), (1.0, 1.0, 1.0, false));
        k.set("w", false);
        k.set("d", false);
        k.set("e", false);
        assert_eq!(k.axes(), (-1.0, -1.0, -1.0, false));
        k = Keys {
            space: true,
            ..Keys::default()
        };
        assert_eq!(k.axes().2, 1.0);
        k = Keys {
            ctrl: true,
            shift: true,
            ..Keys::default()
        };
        assert_eq!(k.axes(), (0.0, 0.0, -1.0, true));
        assert!(!k.set("x", true));
    }

    #[::core::prelude::v1::test]
    fn looking_turns_right_and_down_with_the_pointer_and_stops_at_the_limit() {
        let mut r = rig();
        r.look(100.0, 40.0);
        assert!((r.yaw - 0.25).abs() < 1e-6);
        assert!((r.pitch + 0.1).abs() < 1e-6);
        r.look(0.0, -1.0e6);
        assert_eq!(r.pitch, PITCH_LIMIT);
        r.look(0.0, 1.0e6);
        assert_eq!(r.pitch, -PITCH_LIMIT);
    }

    #[::core::prelude::v1::test]
    fn flying_is_level_and_boost_triples_it() {
        // Looking down at 45 degrees: W still moves along the ground.
        let mut r = Rig {
            pitch: -0.7,
            ..rig()
        };
        r.fly(
            &Keys {
                w: true,
                ..Keys::default()
            },
            10.0,
            0.5,
        );
        assert!((r.eye[2] + 5.0).abs() < 1e-9 && (r.eye[1] - 5.0).abs() < 1e-9);
        let mut r = rig();
        r.fly(
            &Keys {
                w: true,
                shift: true,
                ..Keys::default()
            },
            10.0,
            0.5,
        );
        assert!((r.eye[2] + 15.0).abs() < 1e-9);
        let mut r = rig();
        r.fly(
            &Keys {
                d: true,
                e: true,
                ..Keys::default()
            },
            2.0,
            1.0,
        );
        assert!((r.eye[0] - 2.0).abs() < 1e-9 && (r.eye[1] - 7.0).abs() < 1e-9);
        // Turned a quarter to the right, forward is +x.
        let mut r = Rig {
            yaw: std::f32::consts::FRAC_PI_2,
            ..rig()
        };
        r.fly(
            &Keys {
                w: true,
                ..Keys::default()
            },
            1.0,
            1.0,
        );
        assert!((r.eye[0] - 1.0).abs() < 1e-6 && r.eye[2].abs() < 1e-6);
    }

    #[::core::prelude::v1::test]
    fn panning_drags_the_world_with_the_pointer() {
        let mut r = rig();
        // Pointer right moves the camera left; pointer down moves it up; 0.01 x speed per pixel.
        r.pan(10.0, 0.0, 10.0);
        assert!((r.eye[0] + 1.0).abs() < 1e-5);
        let mut r = rig();
        r.pan(0.0, 10.0, 10.0);
        assert!((r.eye[1] - 6.0).abs() < 1e-5);
        // The pan speed never falls below 1 x 0.01 per pixel.
        let mut r = rig();
        r.pan(100.0, 0.0, 0.0);
        assert!((r.eye[0] + 1.0).abs() < 1e-5);
    }

    #[::core::prelude::v1::test]
    fn the_wheel_changes_the_speed_and_never_below_the_minimum() {
        assert_eq!(scrolled_speed(10.0, 4.0), 12.0);
        assert_eq!(scrolled_speed(10.0, -4.0), 8.0);
        assert_eq!(scrolled_speed(2.0, -100.0), MIN_SPEED);
        assert_eq!(scrolled_speed(10.0, f32::NAN), 10.0);
    }

    #[::core::prelude::v1::test]
    fn the_configured_speed_is_at_least_the_minimum() {
        assert!(configured_speed() >= MIN_SPEED);
    }

    #[::core::prelude::v1::test]
    fn turning_circles_the_plant_at_the_same_distance_and_faces_it() {
        let pivot = [0.0, 5.0, 0.0];
        let mut r = Rig {
            eye: [0.0, 5.0, 12.0],
            yaw: 0.0,
            pitch: 0.0,
        };
        for _ in 0..8 {
            r.turn(pivot, EIGHTH, 0.0);
            assert!((r.distance(pivot) - 12.0).abs() < 1e-3);
            let f = r.forward();
            assert!(
                (0..3).all(|i| (r.eye[i] + f[i] * 12.0 - pivot[i]).abs() < 1e-3),
                "faces the plant"
            );
        }
        r.turn(pivot, 0.0, -9.0);
        assert!(r.eye[1] > 16.0 && r.pitch == TIP.0);
    }

    #[::core::prelude::v1::test]
    fn the_wheel_comes_closer_and_never_through() {
        let pivot = [0.0, 0.0, 0.0];
        let mut r = Rig {
            eye: [0.0, 0.0, 10.0],
            yaw: 0.0,
            pitch: 0.0,
        };
        r.zoom(pivot, 100.0);
        assert!((r.distance(pivot) - 10.0 * (-0.2f64).exp()).abs() < 1e-3);
        r.zoom(pivot, -100.0);
        assert!((r.distance(pivot) - 10.0).abs() < 1e-3);
        for _ in 0..200 {
            r.zoom(pivot, 100.0);
        }
        assert!(r.eye[2] >= NEAREST - 1e-6);
    }

    #[::core::prelude::v1::test]
    fn only_a_jump_to_another_view_is_a_cut() {
        assert!(Change::Cut.is_cut() && !Change::Step.is_cut());
    }

    #[::core::prelude::v1::test]
    fn framing_stands_back_along_the_current_view() {
        let r = Rig {
            eye: [9.0, 9.0, 9.0],
            yaw: 0.0,
            pitch: 0.0,
        };
        let f = r.framed([1.0, 2.0, 3.0], 4.0);
        // Looking along -z: the eye is 4 behind the focus, on +z.
        assert!(
            (f.eye[0] - 1.0).abs() < 1e-9
                && (f.eye[1] - 2.0).abs() < 1e-9
                && (f.eye[2] - 7.0).abs() < 1e-9
        );
        assert_eq!((f.yaw, f.pitch), (0.0, 0.0));
    }
}
