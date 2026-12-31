//! What the import window shows of a model before it is imported.

use helio_asset_compat::ConvertedScene;

use super::settings::Settings;

/// The assets and geometry an import of `scene` with `settings` makes.
pub(super) fn lines(scene: &ConvertedScene, settings: &Settings) -> Vec<(String, String)> {
    let meshes = if !scene.rigs.is_empty() {
        "a skeleton, a skeletal mesh and animations".to_owned()
    } else if scene.parts.len() > 1 && !settings.combine_meshes {
        scene.parts.len().to_string()
    } else {
        "1".to_owned()
    };
    // The merged mesh, or else the parts it is split into.
    let whole: Vec<_> = match &scene.sectioned_mesh {
        Some(mesh) => vec![mesh],
        None => scene.parts.iter().collect(),
    };
    let triangles: usize = whole
        .iter()
        .flat_map(|mesh| &mesh.sections)
        .map(|section| section.indices.len() / 3)
        .sum();
    let vertices: usize = whole.iter().map(|mesh| mesh.vertices.len()).sum();
    let mut lines = vec![
        ("Mesh assets".to_owned(), meshes),
        ("Triangles".to_owned(), triangles.to_string()),
        ("Vertices".to_owned(), vertices.to_string()),
        ("Materials".to_owned(), scene.materials.len().to_string()),
    ];
    let mut low = [f32::MAX; 3];
    let mut high = [f32::MIN; 3];
    for vertex in whole.iter().flat_map(|mesh| &mesh.vertices) {
        for axis in 0..3 {
            low[axis] = low[axis].min(vertex.position[axis]);
            high[axis] = high[axis].max(vertex.position[axis]);
        }
    }
    if vertices > 0 {
        let size = |axis: usize| high[axis] - low[axis];
        lines.push((
            "Size (width, height, depth)".to_owned(),
            format!("{:.2} x {:.2} x {:.2} m", size(0), size(1), size(2)),
        ));
    }
    lines
}
