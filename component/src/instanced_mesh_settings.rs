//! The project's `mesh_instances` settings group: what the sets of `crate::instanced_mesh_host` may cost.

use helio_settings::{advanced, live, number, Group};

/// Triangles in one unit of the passes' budgets.
const UNIT: f64 = 64.0;

/// A host lists this with its other settings groups.
pub static MESH_INSTANCES: Group = Group {
    key: "mesh_instances",
    title: "Mesh Instances",
    description: "Meshes placed many times from an instance file",
    settings: &[advanced(live(number(
        "shadow_triangles",
        "Shadow Triangles",
        "Shadows",
        (1.0, 200.0, 1.0),
        24.0,
        "The most triangles, in millions, that mesh instances draw into one shadow map. Past it, some of the smallest instances cast a larger shadow for the others. Higher keeps finer shadows; a shadow map is drawn again when the light, the camera's surroundings or the instances change, and takes longer then",
    )))],
};

/// The most triangles in one shadow face, in the passes' units.
pub(crate) fn shadow_triangles(settings: &helio_settings::Resolved) -> u32 {
    let millions = settings.number("shadow_triangles");
    (millions.clamp(1.0, 200.0) * 1e6 / UNIT) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_settings::Value;

    #[test]
    fn the_budget_is_millions_of_triangles() {
        let of = |millions: f64| {
            shadow_triangles(&MESH_INSTANCES.resolve(|key| (key == "shadow_triangles").then_some(Value::Number(millions))))
        };
        assert_eq!(shadow_triangles(&MESH_INSTANCES.resolve(|_| None)), 375_000);
        assert_eq!((of(64.0), of(0.0)), (1_000_000, 15_625));
    }
}
