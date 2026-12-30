//! A source's lights stand where their nodes do and shine where they point.

use helio_asset_compat::{load_scene_bytes_with_config, LoadConfig};
use helio_light_api::LightType;

/// A Z-up stage in centimetres: a sun its node turns 60 degrees round X, and a
/// lamp in a room that is moved.
const STAGE: &str = r#"#usda 1.0
(
    upAxis = "Z"
)
def DistantLight "Sun" {
    float inputs:intensity = 3
    float3 xformOp:rotateXYZ = (60, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
}
def Xform "Room" {
    double3 xformOp:translate = (100, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    def SphereLight "Lamp" {
        float inputs:intensity = 7
        double3 xformOp:translate = (0, 200, 300)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
}
"#;

#[test]
fn lights_take_their_nodes_transforms_the_up_axis_and_the_import_scale() {
    for merge_meshes in [false, true] {
        let config = LoadConfig {
            merge_meshes,
            import_scale: glam::Vec3::splat(0.01),
            ..LoadConfig::default()
        };
        let scene = load_scene_bytes_with_config(STAGE.as_bytes(), "usd", None, config)
            .expect("the stage loads");
        let of = |kind: LightType| {
            let mut found = scene.lights.iter().filter(|l| l.light_type == kind as u32);
            let light = found.next().expect("the light is there");
            assert!(found.next().is_none(), "one light of a kind");
            *light
        };
        let near = |a: &[f32], b: [f32; 3]| {
            assert!(
                a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-4),
                "{a:?} is not {b:?}"
            );
        };
        // Down -Z turned 60 degrees round X is (0, sin 60, -cos 60) in the file,
        // whose Z is the scene's Y and whose Y its -Z.
        let sun = of(LightType::Directional);
        near(&sun.direction_outer[..3], [0.0, -0.5, -(0.75f32.sqrt())]);
        assert_eq!(sun.color_intensity[3], 3.0);
        let lamp = of(LightType::Point);
        near(&lamp.position_range[..3], [1.0, 3.0, -2.0]);
        assert_eq!(lamp.color_intensity[3], 7.0);
    }
}
