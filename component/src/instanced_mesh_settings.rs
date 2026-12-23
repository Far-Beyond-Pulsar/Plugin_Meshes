//! The project's `mesh_instances` settings group: what the sets of `crate::instanced_mesh_host` may cost.

use helio_mesh_api::MeshSetLimits;
use helio_settings::{advanced, integer, live, number, toggle, Group};

/// Triangles in one unit of the passes' budgets.
const UNIT: f64 = 64.0;

/// A host lists this with its other settings groups.
pub static MESH_INSTANCES: Group = Group {
    key: "mesh_instances",
    title: "Mesh Instances",
    description: "Meshes placed many times from an instance file",
    settings: &[
        advanced(live(number(
            "shadow_triangles",
            "Shadow Triangles (millions)",
            "Shadows",
            (1.0, 200.0, 1.0),
            24.0,
            "The most triangles, in millions, that mesh instances draw into one shadow map. Past it small instances share shadows. Higher keeps finer shadows; a shadow map is drawn again when the light, the camera's surroundings or the instances change, and takes longer then",
        ))),
        advanced(live(toggle(
            "share_shadows",
            "Share Shadows of Small Instances",
            "Shadows",
            true,
            "Past the shadow triangles, some small instances cast a larger shadow for the others, so the ground stays as dark. Off: the smallest cast none, and the ground gets lighter",
        ))),
        advanced(live(integer(
            "max_instances",
            "Most Instances Drawn",
            "Limits",
            (65_536, 4_194_304),
            1_048_576,
            "The most mesh instances one frame draws; one with several materials counts once for each. Memory grows only as a scene needs it, 240 bytes each: about 240 MiB for as many as the default allows; too low and instances are missing",
        ))),
        advanced(live(number(
            "classic_triangles",
            "Triangles Without Virtual Geometry (millions)",
            "Limits",
            (1.0, 512.0, 1.0),
            64.0,
            "The most triangles, in millions, of mesh instances drawn without virtual geometry, also while it is still being built. Past it the smallest on screen are left out. Very high values can stall the graphics card",
        ))),
        advanced(live(integer(
            "ray_instances",
            "Instances in Ray Tracing",
            "Limits",
            (0, 16_384),
            4096,
            "How many mesh instances reflections and other traced light see: the ones that look largest. Higher costs more whenever the camera has moved a while",
        ))),
    ],
};

/// The settings as the passes read them.
pub(crate) fn limits(settings: &helio_settings::Resolved) -> MeshSetLimits {
    let units = |key: &str, most: f64| (settings.number(key).clamp(1.0, most) * 1e6 / UNIT) as u32;
    MeshSetLimits {
        shadow_triangles: units("shadow_triangles", 200.0),
        share_shadows: settings.bool("share_shadows"),
        instances: settings.number("max_instances").clamp(65_536.0, 4_194_304.0) as u32,
        classic_triangles: units("classic_triangles", 512.0),
    }
}

/// The most instances traced.
pub(crate) fn ray_instances(settings: &helio_settings::Resolved) -> usize {
    settings.number("ray_instances").clamp(0.0, 16_384.0) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_settings::Value;

    #[test]
    fn the_shipped_settings_are_the_passes_own() {
        let shipped = MESH_INSTANCES.resolve(|_| None);
        assert_eq!(limits(&shipped), MeshSetLimits::default());
        assert_eq!(ray_instances(&shipped), 4096);
    }

    #[test]
    fn budgets_are_millions_of_triangles() {
        let of = |millions: f64| {
            limits(&MESH_INSTANCES.resolve(|key| (key == "shadow_triangles").then_some(Value::Number(millions)))).shadow_triangles
        };
        assert_eq!((of(64.0), of(0.0)), (1_000_000, 15_625));
    }

    #[test]
    fn every_setting_reaches_the_passes() {
        let with = |key: &'static str, value: Value| {
            let settings = MESH_INSTANCES.resolve(move |asked| (asked == key).then(|| value.clone()));
            (limits(&settings), ray_instances(&settings))
        };
        let shipped = MeshSetLimits::default();
        assert_eq!(with("share_shadows", Value::Bool(false)).0, MeshSetLimits { share_shadows: false, ..shipped });
        assert_eq!(with("max_instances", Value::Number(100_000.0)).0, MeshSetLimits { instances: 100_000, ..shipped });
        assert_eq!(with("classic_triangles", Value::Number(1.0)).0, MeshSetLimits { classic_triangles: 15_625, ..shipped });
        assert_eq!(with("ray_instances", Value::Number(100.0)), (shipped, 100));
    }
}
