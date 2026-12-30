//! A source's lights stand where their nodes do and shine where they point.

use helio_asset_compat::{load_scene_bytes_with_config, load_scene_file_with_config, LoadConfig};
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

/// `fixtures/lamps.gltf` and `fixtures/lamps.fbx` say the same: a bulb two
/// nodes share, a spot in a room that is moved, turned and twice as large, and
/// a sun.
#[test]
fn a_gltf_and_an_fbx_give_the_same_lamps() {
    for file in ["lamps.gltf", "lamps.fbx"] {
        for merge_meshes in [false, true] {
            let config = LoadConfig {
                merge_meshes,
                ..LoadConfig::default()
            };
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures")
                .join(file);
            let scene = load_scene_file_with_config(&path, config).expect("the file loads");
            assert_eq!(scene.lights.len(), 4, "{file}");
            assert_eq!(scene.light_sources.len(), 4, "{file}");
            let of = |end: &str| {
                let mut found = scene
                    .light_sources
                    .iter()
                    .zip(&scene.lights)
                    .filter(|(source, _)| source.key.ends_with(end));
                let light = found
                    .next()
                    .unwrap_or_else(|| panic!("{file}: no {end} in {:?}", scene.light_sources));
                assert!(found.next().is_none(), "one lamp of a name");
                light
            };
            let near = |a: &[f32], b: &[f32]| {
                assert!(
                    a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-4),
                    "{file}: {a:?} is not {b:?}"
                );
            };
            for (name, z) in [("Lamp A", 0.0), ("Lamp B", 5.0)] {
                let (source, lamp) = of(name);
                assert_eq!(lamp.light_type, LightType::Point as u32);
                near(&lamp.position_range[..3], &[0.0, 1.0, z]);
                near(&lamp.color_intensity, &[1.0, 0.5, 0.25, 120.0]);
                assert_eq!(source.range, None, "{file}: the file sets no range");
            }
            let (source, spot) = of("Room/Spot");
            assert_eq!(spot.light_type, LightType::Spot as u32);
            near(&spot.position_range, &[16.0, 4.0, -2.0, 20.0]);
            assert_eq!(source.range, Some(20.0));
            near(&spot.direction_outer[..3], &[-1.0, 0.0, 0.0]);
            near(
                &[spot.inner_angle, spot.direction_outer[3]],
                &[15f32.to_radians().cos(), 30f32.to_radians().cos()],
            );
            near(&spot.color_intensity, &[0.25, 0.5, 1.0, 300.0]);
            let (_, sun) = of("Sun");
            assert_eq!(sun.light_type, LightType::Directional as u32);
            near(&sun.direction_outer[..3], &[0.0, -(0.75f32.sqrt()), -0.5]);
            near(&sun.color_intensity, &[1.0, 1.0, 0.5, 5000.0]);
        }
    }
}
