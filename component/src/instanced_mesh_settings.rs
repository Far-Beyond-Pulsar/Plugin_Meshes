//! The project's `mesh_instances` settings group: what the sets of `crate::instanced_mesh_host` may cost.

use helio_mesh_api::MeshSetLimits;
use helio_settings::{Group, advanced, integer, live, number, toggle};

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
            "The most triangles, in millions, that mesh instances draw into one shadow map. Past it small instances cast the shadows of boxes, then share shadows. Higher keeps finer shadows; a shadow map is drawn again when the light, the camera's surroundings or the instances change, and takes longer then",
        ))),
        advanced(live(toggle(
            "share_shadows",
            "Share Shadows of Small Instances",
            "Shadows",
            true,
            "Past the shadow triangles, some small instances cast a larger shadow for the others, so the ground stays as dark. Off: the smallest cast none, and the ground gets lighter",
        ))),
        advanced(live(toggle(
            "coarse_shadows",
            "Coarse Shadows of Small Instances",
            "Shadows",
            true,
            "Past the shadow triangles, an instance a few shadow texels wide whose mesh is near enough to a box casts the shadow of a box of 12 triangles, so that none has to be left out. Off: every caster is the mesh, and more are left out or share shadows",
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
        advanced(live(toggle(
            "ray_standins",
            "Stand-ins for Untraced Instances",
            "Ray Tracing",
            false,
            "Instances past the traced number still stop sunlight, skylight and bounce light, as a coarse cloud of leaves in each occupied cell near the camera. On costs graphics time and lets the traced number be lower",
        ))),
        advanced(live(number(
            "ray_standin_cell",
            "Stand-in Cell Size (m)",
            "Ray Tracing",
            (2.0, 32.0, 1.0),
            4.0,
            "The side of a stand-in's cell near the camera; farther cells are 2, 4, 8 and 16 times as large. Smaller keeps gaps between plants better and takes more cells",
        ))),
        advanced(live(integer(
            "ray_standin_cells",
            "Most Stand-in Cells",
            "Ray Tracing",
            (0, 65_536),
            16_384,
            "The most occupied cells the ray tracer holds; past it those that hide least from the camera are left out. Each costs about as much as one traced instance",
        ))),
        advanced(live(number(
            "ray_standin_leaf_coverage",
            "Stand-in Leaf Coverage",
            "Ray Tracing",
            (0.0, 1.0, 0.05),
            0.5,
            "The share of a cut-out card (leaves, grass blades) that is leaf, as the stand-ins count it. Higher makes stand-in canopies darker",
        ))),
    ],
};

/// The settings as the passes read them.
pub(crate) fn limits(settings: &helio_settings::Resolved) -> MeshSetLimits {
    let units = |key: &str, most: f64| (settings.number(key).clamp(1.0, most) * 1e6 / UNIT) as u32;
    MeshSetLimits {
        shadow_triangles: units("shadow_triangles", 200.0),
        share_shadows: settings.bool("share_shadows"),
        coarse_shadows: settings.bool("coarse_shadows"),
        instances: settings
            .number("max_instances")
            .clamp(65_536.0, 4_194_304.0) as u32,
        classic_triangles: units("classic_triangles", 512.0),
    }
}

/// The stand-ins of the instances past that.
pub(crate) fn ray_standins(
    settings: &helio_settings::Resolved,
) -> crate::ray_standins::StandinSettings {
    crate::ray_standins::StandinSettings {
        on: settings.bool("ray_standins"),
        cell: settings.number("ray_standin_cell").clamp(2.0, 32.0) as f32,
        most: settings.number("ray_standin_cells").clamp(0.0, 65_536.0) as usize,
        coverage: settings.number("ray_standin_leaf_coverage").clamp(0.0, 1.0) as f32,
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
        let standins = ray_standins(&shipped);
        assert_eq!(
            (standins.on, standins.cell, standins.most, standins.coverage),
            (false, 4.0, 16_384, 0.5)
        );
    }

    #[test]
    fn budgets_are_millions_of_triangles() {
        let of = |millions: f64| {
            limits(
                &MESH_INSTANCES
                    .resolve(|key| (key == "shadow_triangles").then_some(Value::Number(millions))),
            )
            .shadow_triangles
        };
        assert_eq!((of(64.0), of(0.0)), (1_000_000, 15_625));
    }

    #[test]
    fn every_setting_reaches_the_passes() {
        let with = |key: &'static str, value: Value| {
            let settings =
                MESH_INSTANCES.resolve(move |asked| (asked == key).then(|| value.clone()));
            (limits(&settings), ray_instances(&settings))
        };
        let shipped = MeshSetLimits::default();
        assert_eq!(
            with("share_shadows", Value::Bool(false)).0,
            MeshSetLimits {
                share_shadows: false,
                ..shipped
            }
        );
        assert_eq!(
            with("coarse_shadows", Value::Bool(false)).0,
            MeshSetLimits {
                coarse_shadows: false,
                ..shipped
            }
        );
        assert_eq!(
            with("max_instances", Value::Number(100_000.0)).0,
            MeshSetLimits {
                instances: 100_000,
                ..shipped
            }
        );
        assert_eq!(
            with("classic_triangles", Value::Number(1.0)).0,
            MeshSetLimits {
                classic_triangles: 15_625,
                ..shipped
            }
        );
        assert_eq!(with("ray_instances", Value::Number(100.0)), (shipped, 100));
        let standins = |key: &'static str, value: Value| {
            ray_standins(
                &MESH_INSTANCES.resolve(move |asked| (asked == key).then(|| value.clone())),
            )
        };
        assert!(standins("ray_standins", Value::Bool(true)).on);
        assert_eq!(standins("ray_standin_cell", Value::Number(8.0)).cell, 8.0);
        assert_eq!(standins("ray_standin_cells", Value::Number(10.0)).most, 10);
        assert_eq!(
            standins("ray_standin_leaf_coverage", Value::Number(1.0)).coverage,
            1.0
        );
    }
}
