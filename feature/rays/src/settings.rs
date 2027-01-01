//! The meshes' ray-traced scene's host settings ([`RAY_TRACING`], as
//! `helio_settings` describes the renderer's): which mesh instances the
//! frame's TLAS holds and how much skinned geometry is refit a frame. Read
//! back into [`RayTracingSettings`] by the projections.
//!
//! The group lives with the meshes' ray-tracing feature, as the other kinds'
//! settings live with their features (GI's, the voxels', water's): a group is
//! a `static` compared by address, which an api crate does not hold, and both
//! projections (the engine's `meshes_component::ray_scene` and the standalone
//! hosts' `helio_mesh_host::ray_tracing`) already link this crate.

use helio_settings::{choice, color, integer, live, number, pick, toggle, Group, Resolved};
use helio_settings::{following, quality_preset};

/// The meshes' ray-traced scene's host settings: a host lists it with its
/// other settings groups.
pub static RAY_TRACING: Group = Group {
    key: "ray_tracing",
    title: "Ray Tracing",
    description: "Which meshes the ray-traced scene holds, and how much skinned geometry it refits a frame",
    settings: &[
        following(quality_preset!(Number: 150.0, 300.0, 500.0, 1000.0), live(number(
            "culling_radius",
            "Ray Tracing Culling Radius",
            "Ray Tracing",
            (0.0, 1_000_000.0, 10.0),
            300.0,
            "Metres from the eye inside which every mesh is traced; past it a mesh is traced only while it looks larger than the culling angle",
        ))),
        live(number(
            "culling_angle",
            "Ray Tracing Culling Angle",
            "Ray Tracing",
            (0.0, 90.0, 0.1),
            1.0,
            "Degrees a mesh past the culling radius must span, seen from the eye, to stay traced (0 traces every mesh)",
        )),
        live(toggle(
            "stream_structures",
            "Stream Ray Structures",
            "Ray Tracing",
            false,
            "Saves video memory in large levels: meshes that the culling radius and angle leave out keep no ray structure, and get it back just before they are traced again. Moving very fast, distant meshes may appear in rays a moment late. Off: every loaded mesh keeps its structure",
        )),
        live(integer(
            "structure_memory_mb",
            "Ray Structures Memory (MiB)",
            "Ray Tracing",
            (0, 65_536),
            0,
            "The most video memory the ray structures of all static meshes may take together. When they need more, those that look smallest from the camera, or one that takes most of it, are left out of reflections, bounced light and ray-traced shadows until there is room. Any limit also drops the structures of meshes out of reach, as Stream Ray Structures does. Characters and other meshes that change shape come on top. 0: no limit",
        )),
        live(toggle(
            "cut_out_micromaps",
            "Cut-out Micromaps",
            "Ray Tracing",
            true,
            "Makes rays through leaves, grass and fences faster on graphics cards with opacity micromaps: the parts of each triangle that are wholly there or wholly holes are found once from its texture, and rays only test the edges. Takes a little video memory. Off: rays test every part",
        )),
        live(integer(
            "skinned_refit_triangles",
            "Skinned Refit Budget (triangles)",
            "Ray Tracing",
            (1, 1 << 30),
            1 << 20,
            "Triangles of posed skinned meshes refit a frame, nearest first; the rest keep an earlier pose in rays, and may show dark patches where they moved since. Lower it only if a crowd costs the graphics card too much",
        )),
        live(integer(
            "build_triangles",
            "Build Budget (triangles)",
            "Ray Tracing",
            (1, 1 << 30),
            1 << 20,
            "Triangles of newly traced meshes built a frame (at least one mesh is): more bring meshes into rays sooner, with longer frames while they load",
        )),
        live(integer(
            "mesh_updates",
            "Mesh Updates per Frame",
            "Ray Tracing",
            (1, 65_536),
            256,
            "Changed meshes the ray-traced scene takes in a frame; the rest follow in later frames",
        )),
        following(quality_preset!(Number: 250.0, 500.0, 1000.0, 2000.0), live(number(
            "plant_radius",
            "Traced Plant Radius",
            "Ray Tracing",
            (0.0, 10_000.0, 50.0),
            1000.0,
            "Metres from the eye inside which a forest's plants are in the ray-traced scene, so reflections and bounced light see each of them: a plant is three triangles with its impostor's pictures. Memory grows with the area; 0 leaves them out. Needs the plants' impostors",
        ))),
        live(number(
            "canopy_cover_radius",
            "Canopy Cover Radius (m)",
            "Ray Tracing",
            (0.0, 16_000.0, 250.0),
            4000.0,
            "Metres from the eye the coarse volumes are splatted top-down into the canopy cover grid the far sun reads (shadows: far sun from canopy cover); 0 builds no grid",
        )),
        live(number(
            "canopy_sky_occlusion",
            "Canopy Sky Occlusion",
            "Ray Tracing",
            (0.0, 2.0, 0.05),
            1.0,
            "Times the crowns of the canopy cover grid that hide the sky from what lies under a forest (the ground, trunks, low plants): its sky light is the share of the sky seen through the crowns. Applied where no global illumination lights the frame (GI resolves the canopy itself); 0 turns it off",
        )),
        color(
            "canopy_leaf_reflectance",
            "Canopy Leaf Reflectance",
            "Ray Tracing",
            LEAF_REFLECTANCE,
            "Linear share of the light a leaf of the canopy reflects, per channel: with the transmittance and the crown leaf area it gives how much sunlight and skylight the crowns pass on to what lies under them (their lit undersides). Defaults to a green broadleaf leaf's measured spectrum",
        ),
        color(
            "canopy_leaf_transmittance",
            "Canopy Leaf Transmittance",
            "Ray Tracing",
            LEAF_TRANSMITTANCE,
            "Linear share of the light a leaf of the canopy lets through, per channel (see Canopy Leaf Reflectance). Defaults to a green broadleaf leaf's measured spectrum",
        ),
        number(
            "canopy_crown_leaf_area",
            "Canopy Crown Leaf Area",
            "Ray Tracing",
            (0.0, 20.0, 0.5),
            4.0,
            "Leaf area a vertical line through one crown crosses, per area (the crown's own leaf area index): deeper crowns pass on less light and greener. 0: crowns pass all of it",
        ),
        pick(
            "canopy_return_model",
            "Canopy Return Model",
            "Ray Tracing",
            &[
                choice("canopy", "Canopy two-stream"),
                choice("crown", "Per crown"),
            ],
            "canopy",
            "How the light the crowns send down to what lies under a forest is found. Canopy two-stream: crowns are porous (their leaf area sets how much of the sky they hide; 0 hides none) and send down what the whole canopy's leaves scatter. Per crown: crowns hide the sky whole and each passes on a share of the light on its top",
        ),
    ],
};

/// How the crowns' returned light is found (`ray_tracing.canopy_return_model`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CanopyReturn {
    /// Porous crowns; the whole canopy's scattered light (canopy two-stream).
    Canopy,
    /// Opaque crowns, each passing on [`crown_transmittance`] of the light on its top.
    Crown,
}

/// A green broadleaf leaf's reflectance in the red, green and blue bands
/// (about 650, 550 and 450 nm; measured leaf spectra, e.g. the LOPEX
/// database's broadleaf averages), linear RGB.
const LEAF_REFLECTANCE: [f32; 4] = [0.06, 0.12, 0.05, 1.0];
/// The same leaf's transmittance (linear RGB).
const LEAF_TRANSMITTANCE: [f32; 4] = [0.03, 0.09, 0.01, 1.0];

/// What one crown of `leaf_area` (its leaf area index along a vertical
/// line) passes on of the light that reaches its top, per channel, from its
/// leaves' `reflectance` and `transmittance`: the diffuse transmittance of a
/// layer of randomly oriented leaves (the Kubelka-Munk two-stream solution,
/// as canopy radiative transfer uses it: Goudriaan 1977, Sellers 1985),
/// uncollided and scattered light together.
///
/// Per unit leaf area a diffuse stream meets leaves at rate 1 (a random
/// leaf's projection 1/2, times the diffuse path's 2). Of what it meets, a
/// leaf absorbs `1 - r - t` and sends back `(5 r + t) / 6`: a leaf facing
/// the light at the area-weighted mean slope of random leaves (cosine 2/3)
/// sends a sixth of what it reflects and five sixths of what it transmits
/// on downward. With absorption `k`, back-scatter `s`, `a = 1 + k / s`,
/// `b = sqrt(a^2 - 1)`, the layer passes `b / (a sinh(b s L) + b cosh(b s L))`.
pub fn crown_transmittance(
    reflectance: [f32; 3],
    transmittance: [f32; 3],
    leaf_area: f32,
) -> [f32; 3] {
    let leaf_area = f64::from(leaf_area.max(0.0));
    std::array::from_fn(|c| {
        let (mut r, mut t) = (
            f64::from(reflectance[c].max(0.0)),
            f64::from(transmittance[c].max(0.0)),
        );
        // A leaf returns at most what reaches it.
        let scale = (r + t).max(1.0);
        (r, t) = (r / scale, t / scale);
        let k = 1.0 - r - t;
        let s = (5.0 * r + t) / 6.0;
        let passed = if s <= 1e-9 {
            (-k * leaf_area).exp()
        } else if k <= 1e-9 {
            1.0 / (1.0 + s * leaf_area)
        } else {
            let a = 1.0 + k / s;
            let b = (a * a - 1.0).sqrt();
            let x = (b * s * leaf_area).min(700.0);
            b / (a * x.sinh() + b * x.cosh())
        };
        passed as f32
    })
}

/// A colour setting's channels as a share in 0..=1.
fn rgb(color: [f32; 4]) -> [f32; 3] {
    [0, 1, 2].map(|c| {
        if color[c].is_finite() {
            color[c].clamp(0.0, 1.0)
        } else {
            0.0
        }
    })
}

/// [`RAY_TRACING`] as the projections and the canopy's sky occlusion read it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayTracingSettings {
    /// Metres from the eye inside which every instance is traced.
    pub culling_radius: f64,
    /// Radians an instance past `culling_radius` must span to stay traced
    /// (its bounding sphere's angular diameter); 0 traces every instance.
    pub culling_angle: f64,
    /// Only meshes traced, or about to be, hold a BLAS. Always so under
    /// [`Self::structure_bytes`].
    pub stream_structures: bool,
    /// Bytes the BLASes of the device's static meshes may take together.
    pub structure_bytes: Option<u64>,
    /// Cut-out meshes' BLASes hold opacity micromaps, on a device that has
    /// them.
    pub cut_out_micromaps: bool,
    /// Triangles of skinned BLASes refit (or rebuilt) a frame, at least one
    /// BLAS's.
    pub skinned_refit_triangles: u64,
    /// Triangles of new BLASes built a frame, at least one BLAS's.
    pub build_triangles: u64,
    /// Meshes (re-)evaluated a frame.
    pub mesh_updates: usize,
    /// Metres from the eye inside which plants that are no entities (`helio_mesh_api::RayPlants`: stored
    /// foliage) are traced, whole groups at a time; 0 leaves them out.
    pub plant_radius: f64,
    /// Half-size of the canopy cover grid about the eye, metres (0: none).
    pub canopy_cover_radius: f32,
    /// Times the crowns the grid holds for the canopy's sky occlusion (0: none).
    pub canopy_sky_occlusion: f32,
    /// A canopy leaf's reflectance, linear RGB ([`crown_transmittance`]).
    pub canopy_leaf_reflectance: [f32; 3],
    /// A canopy leaf's transmittance, linear RGB.
    pub canopy_leaf_transmittance: [f32; 3],
    /// A crown's leaf area index along a vertical line.
    pub canopy_crown_leaf_area: f32,
    /// How the crowns' returned light is found.
    pub canopy_return: CanopyReturn,
}

impl Default for RayTracingSettings {
    fn default() -> Self {
        Self::from_settings(&RAY_TRACING.defaults())
    }
}

impl RayTracingSettings {
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &RAY_TRACING));
        let structure_mb = settings.number("structure_memory_mb").max(0.0) as u64;
        Self {
            culling_radius: settings.number("culling_radius").max(0.0),
            culling_angle: settings
                .number("culling_angle")
                .clamp(0.0, 90.0)
                .to_radians(),
            stream_structures: settings.bool("stream_structures") || structure_mb > 0,
            structure_bytes: (structure_mb > 0).then_some(structure_mb << 20),
            cut_out_micromaps: settings.bool("cut_out_micromaps"),
            skinned_refit_triangles: settings.number("skinned_refit_triangles").max(1.0) as u64,
            build_triangles: settings.number("build_triangles").max(1.0) as u64,
            mesh_updates: settings.number("mesh_updates").max(1.0) as usize,
            plant_radius: settings.number("plant_radius").max(0.0),
            canopy_cover_radius: settings.number("canopy_cover_radius").clamp(0.0, 16_000.0) as f32,
            canopy_sky_occlusion: settings.number("canopy_sky_occlusion").clamp(0.0, 2.0) as f32,
            canopy_leaf_reflectance: rgb(settings.color("canopy_leaf_reflectance")),
            canopy_leaf_transmittance: rgb(settings.color("canopy_leaf_transmittance")),
            canopy_crown_leaf_area: settings.number("canopy_crown_leaf_area").clamp(0.0, 20.0)
                as f32,
            canopy_return: match settings.text("canopy_return_model") {
                "crown" => CanopyReturn::Crown,
                _ => CanopyReturn::Canopy,
            },
        }
    }

    /// The share of a ray one crown intercepts crossing it: `1 - exp(-L)`, L its leaf area (the
    /// diffuse interaction rate 1 a unit of leaf area).
    pub fn canopy_intercept(&self) -> f32 {
        1.0 - (-self.canopy_crown_leaf_area.max(0.0)).exp()
    }

    /// The canopy leaves' scattering coefficient r + t, linear RGB (at most 1, as
    /// [`crown_transmittance`] takes them).
    pub fn canopy_leaf_scattering(&self) -> [f32; 3] {
        std::array::from_fn(|c| {
            (self.canopy_leaf_reflectance[c] + self.canopy_leaf_transmittance[c]).min(1.0)
        })
    }

    /// What one crown passes on of the light reaching its top, linear RGB
    /// ([`crown_transmittance`] of the leaf settings).
    pub fn crown_transmittance(&self) -> [f32; 3] {
        crown_transmittance(
            self.canopy_leaf_reflectance,
            self.canopy_leaf_transmittance,
            self.canopy_crown_leaf_area,
        )
    }

    /// Whether an instance whose bounding sphere has `radius` and its centre
    /// `distance` from the eye is in the ray-traced scene: within the
    /// culling radius, or spanning at least the culling angle (another engine's
    /// ray-tracing culling by radius and solid angle). `slack` > 1 widens
    /// both (an instance already traced leaves only past `slack` times the
    /// thresholds, so one at a threshold does not flicker in and out).
    pub fn traces(&self, distance: f64, radius: f64, slack: f64) -> bool {
        distance <= self.culling_radius * slack
            || self.culling_angle <= 0.0
            || Self::span(distance, radius) * slack >= self.culling_angle
    }

    /// The angle a bounding sphere of `radius` spans at `distance` from the eye, radians.
    pub fn span(distance: f64, radius: f64) -> f64 {
        2.0 * (radius.max(0.0) / distance.max(1e-9)).atan()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Inside the radius everything is traced; past it only what spans the
    /// angle; the slack keeps an instance at a threshold traced.
    #[test]
    fn instances_are_culled_by_distance_and_angle() {
        let s = RayTracingSettings::default();
        assert_eq!(s.culling_radius, 300.0);
        assert!((s.culling_angle - 1f64.to_radians()).abs() < 1e-12);
        assert!(s.traces(299.0, 0.01, 1.0), "inside the radius");
        assert!(
            !s.traces(301.0, 0.5, 1.0),
            "a 1 m pebble at 301 m spans 0.19 degrees"
        );
        // A 20 m tree spans 1 degree out to about 1146 m.
        assert!(s.traces(1100.0, 10.0, 1.0));
        assert!(!s.traces(1200.0, 10.0, 1.0));
        assert!(s.traces(1200.0, 10.0, 1.1), "the slack keeps it");
        assert!(s.traces(310.0, 0.01, 1.1), "and the radius's");
        let all = RayTracingSettings {
            culling_angle: 0.0,
            ..s
        };
        assert!(all.traces(1e7, 0.0, 1.0), "angle 0 traces every instance");
    }
}

#[cfg(test)]
mod crown_tests {
    use super::*;

    /// No leaves pass everything; black leaves pass the uncollided light
    /// (`e^-L`, the diffuse stream's unit interaction rate); a non-absorbing
    /// layer passes `1 / (1 + s L)`; the defaults pass a few per cent, most in
    /// green, and less through deeper crowns.
    #[test]
    fn a_crown_passes_what_its_leaves_scatter_and_its_gaps_let_through() {
        let leaf = |r: f32, t: f32| ([r; 3], [t; 3]);
        let (r, t) = leaf(0.1, 0.1);
        assert_eq!(crown_transmittance(r, t, 0.0), [1.0; 3]);
        let (r, t) = leaf(0.0, 0.0);
        assert!((crown_transmittance(r, t, 2.0)[0] - (-2.0f32).exp()).abs() < 1e-6);
        let (r, t) = leaf(0.6, 0.4);
        let s = (5.0 * 0.6 + 0.4) / 6.0;
        assert!((crown_transmittance(r, t, 3.0)[1] - 1.0 / (1.0 + s * 3.0)).abs() < 1e-5);

        let s = RayTracingSettings::default();
        let crown = s.crown_transmittance();
        assert!(
            crown.iter().all(|&c| (0.01..0.05).contains(&c)),
            "{crown:?}"
        );
        assert!(
            crown[1] > crown[0] && crown[1] > crown[2],
            "green passes most: {crown:?}"
        );
        let deeper =
            crown_transmittance(s.canopy_leaf_reflectance, s.canopy_leaf_transmittance, 8.0);
        assert!(deeper.iter().zip(crown).all(|(d, c)| *d < c));
        assert!(deeper[1] / deeper[0] > crown[1] / crown[0], "and greener");
    }
}

#[cfg(test)]
mod budget_tests {
    use super::*;
    use helio_settings::{Kind, Value};

    #[test]
    fn the_defaults_are_todays_budgets() {
        let defaults = RayTracingSettings::default();
        assert_eq!(defaults.build_triangles, 1 << 20);
        assert_eq!(defaults.mesh_updates, 256);
        assert_eq!(defaults.structure_bytes, None);
    }

    #[test]
    fn a_memory_limit_is_in_mebibytes_and_streams_structures() {
        let limited = RAY_TRACING
            .resolve(|key| (key == "structure_memory_mb").then_some(Value::Number(256.0)));
        let limited = RayTracingSettings::from_settings(&limited);
        assert_eq!(limited.structure_bytes, Some(256 << 20));
        assert!(limited.stream_structures);
    }

    #[test]
    fn every_setting_reaches_the_projections() {
        for setting in RAY_TRACING.settings {
            let changed_value = match &setting.default {
                Value::Number(0.0) => Value::Number(1.0),
                Value::Number(default) => Value::Number(default * 2.0),
                Value::Color(c) => Value::Color([c[0] * 0.5, c[1] * 0.5, c[2] * 0.5, c[3]]),
                Value::Text(t) => match setting.kind {
                    Kind::Choice(options) => Value::Text(
                        options
                            .iter()
                            .find(|o| o.value != t.as_ref())
                            .expect("another choice")
                            .value
                            .into(),
                    ),
                    _ => panic!("`{}` is text", setting.key),
                },
                Value::Bool(on) => Value::Bool(!on),
                other => panic!("`{}` is {other:?}", setting.key),
            };
            let changed =
                RAY_TRACING.resolve(|key| (key == setting.key).then_some(changed_value.clone()));
            assert_ne!(
                RayTracingSettings::from_settings(&changed),
                RayTracingSettings::default(),
                "`{}` reaches nothing",
                setting.key
            );
        }
    }
}
