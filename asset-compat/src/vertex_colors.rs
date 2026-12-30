//! A source's vertex colours: in linear light, and whether they multiply the
//! base colour of what they are on.

use helio_mesh_api::PackedVertex;
use solid_rs::scene::Scene;

use crate::{ConvertedScene, TextureSemantic};

/// The option key for [`crate::LoadConfig::vertex_colors`].
pub const VERTEX_COLORS: &str = "vertex_colors";

/// What an import does with the colours painted on a source's vertices. The
/// mesh keeps them either way, for a material graph's Vertex Color node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VertexColors {
    /// They multiply the base colour.
    Tint,
    /// They multiply the base colour of what has no picture for one: a scan
    /// that has both has the same colours twice.
    TintUntextured,
    /// They are the colour of what has no material, and multiply no other's.
    TintUnbound,
    /// They only reach material graphs: masks are often stored as colours.
    Keep,
}

impl VertexColors {
    /// The values of the [`VERTEX_COLORS`] option.
    pub const TINT: &'static str = "tint";
    pub const KEEP: &'static str = "keep";

    /// What the option says; `None` leaves it to the format.
    pub fn from_option(value: &str) -> Option<Self> {
        match value {
            Self::TINT => Some(Self::Tint),
            Self::KEEP => Some(Self::Keep),
            _ => None,
        }
    }

    /// What `format` (an extension or a loader's format id) means by them: a
    /// glTF's multiply its base colour by specification, an OBJ's are what a
    /// scan has in place of a texture, and a USD's `displayColor` stands in for a
    /// material. An FBX or engine package says nothing, and they are often
    /// masks there.
    pub(crate) fn of_format(format: &str) -> Self {
        match format.to_ascii_lowercase().as_str() {
            "gltf" | "glb" => Self::Tint,
            "obj" => Self::TintUntextured,
            f if f.starts_with("usd") => Self::TintUnbound,
            _ => Self::Keep,
        }
    }
}

/// Bring the colours of a source of `format` to linear light. glTF and USD
/// store them so. OBJ files hold what the scanner's screen showed, sRGB, and so
/// do an FBX's when they are colours: kept for a graph, they are masks whose
/// values stay as they are.
pub(crate) fn to_linear(scene: &mut Scene, format: &str, colors: VertexColors) {
    let encoded = format.eq_ignore_ascii_case("obj")
        || (format.eq_ignore_ascii_case("fbx") && colors == VertexColors::Tint);
    if !encoded {
        return;
    }
    let linear = |c: f32| {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    for vertex in scene.meshes.iter_mut().flat_map(|mesh| &mut mesh.vertices) {
        for color in vertex.colors.iter_mut().flatten() {
            *color = solid_rs::glam::Vec4::new(
                linear(color.x),
                linear(color.y),
                linear(color.z),
                color.w,
            );
        }
    }
}

/// Mark the sections, meshes and materials whose base colour the vertices'
/// colours multiply. One whose vertices are all white is not: it draws the same
/// without.
pub(crate) fn mark_tinted(scene: &mut ConvertedScene, colors: VertexColors) {
    let textured: Vec<bool> = scene
        .material_sources
        .iter()
        .map(|m| {
            m.images
                .iter()
                .any(|i| i.semantic == TextureSemantic::BaseColor)
        })
        .collect();
    let tinted = |vertices: &[PackedVertex], indices: &[u32], material: Option<usize>| {
        let wanted = match colors {
            VertexColors::Tint => true,
            VertexColors::TintUntextured => {
                !material.is_some_and(|m| textured.get(m) == Some(&true))
            }
            VertexColors::TintUnbound => material.is_none(),
            VertexColors::Keep => false,
        };
        wanted
            && indices
                .iter()
                .filter_map(|&i| vertices.get(i as usize))
                .any(|v| v.color != PackedVertex::WHITE)
    };
    let mut materials = Vec::new();
    for mesh in &mut scene.meshes {
        mesh.tinted = tinted(&mesh.vertices, &mesh.indices, mesh.material_index);
        materials.extend(mesh.material_index.filter(|_| mesh.tinted));
    }
    for mesh in scene.sectioned_mesh.iter_mut().chain(&mut scene.parts) {
        for section in &mut mesh.sections {
            section.tinted = tinted(&mesh.vertices, &section.indices, section.material_index);
            materials.extend(section.material_index.filter(|_| section.tinted));
        }
    }
    for index in materials {
        if let Some(material) = scene.materials.get_mut(index) {
            material.gpu.flags |= helio_mats::FLAG_VERTEX_COLOR;
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{load_scene_bytes_with_config, LoadConfig, VertexColors};

    const PAINTED: &str =
        "v 0 0 0 1 0.5 0\nv 1 0 0 0 0 0\nv 0 1 0 1 1 1\nvn 0 0 1\nf 1//1 2//1 3//1\n";

    fn load(format: &str, text: &str, colors: Option<VertexColors>) -> crate::ConvertedScene {
        let config = LoadConfig {
            merge_meshes: true,
            vertex_colors: colors,
            ..Default::default()
        };
        load_scene_bytes_with_config(text.as_bytes(), format, None, config).expect("loads")
    }

    /// An OBJ's colours are sRGB and tint, unless the import keeps them for
    /// graphs; the vertices have them in linear light either way.
    #[test]
    fn a_painted_obj_is_tinted_in_linear_light() {
        for (colors, tints) in [(None, true), (Some(VertexColors::Keep), false)] {
            let mesh = load("obj", PAINTED, colors).sectioned_mesh.unwrap();
            assert_eq!(mesh.sections[0].tinted, tints);
            let [r, g, b, a] = mesh.vertices[0].linear_color();
            assert_eq!((r, b, a), (1.0, 0.0, 1.0));
            assert!((g - 0.2140).abs() < 0.004, "{g}");
        }
        let plain = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1//1 2//1 3//1\n";
        let mesh = load("obj", plain, None).sectioned_mesh.unwrap();
        assert!(!mesh.sections[0].tinted, "nothing is painted");
    }

    /// A USD's display colour is what a mesh without a material looks like.
    #[test]
    fn a_usd_display_colour_tints_what_has_no_material() {
        let mesh = |binding: &str| {
            format!(
                r#"#usda 1.0
(
    upAxis = "Y"
)
def Mesh "Tri"
{{
    {binding}
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    color3f[] primvars:displayColor = [(0.5, 0, 0)]
}}
def Material "Paint"
{{
    token outputs:surface.connect = </Paint/Shader.outputs:surface>
    def Shader "Shader"
    {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0, 1, 0)
        token outputs:surface
    }}
}}
"#
            )
        };
        let tinted = |binding: &str| {
            let scene = load("usd", &mesh(binding), None);
            let mesh = scene.sectioned_mesh.unwrap();
            let [r, ..] = mesh.vertices[0].linear_color();
            assert!((r - 0.5).abs() < 0.005, "{r}");
            (mesh.sections[0].material_index, mesh.sections[0].tinted)
        };
        assert_eq!(tinted(""), (None, true));
        let (material, tints) = tinted("rel material:binding = </Paint>");
        assert!(material.is_some() && !tints);
    }
}
