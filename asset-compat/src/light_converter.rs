//! Light conversion from SolidRS to Helio GPU light data.

use glam::{Mat4, Vec3};
use helio_light_api::{GpuLight, LightShape, LightType};
use solid_rs::scene::{Light, LightBase};

/// How far a local light reaches at least where its source says nothing.
const DEFAULT_RANGE: f32 = 10.0;

/// A [`Scene`](solid_rs::Scene) extension: its lights are an FBX file's, which
/// shine down their node's -Y with their width along X, and whose cone angles
/// are whole ones. Every other source's shine down -Z and give half angles.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FbxLights;

/// Where one of a source's lights stands: what is in its node's space, in the
/// scene's.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LightPlace {
    /// The node's transform to the scene's space, the import scale in it.
    pub world: Mat4,
    /// The import scale alone: a light's range is in the file's unit, whatever
    /// its node's scale.
    pub unit: f32,
    /// The lights are [`FbxLights`].
    pub fbx: bool,
}

impl LightPlace {
    fn position(&self) -> Vec3 {
        self.world.transform_point3(Vec3::ZERO)
    }

    /// Unit `axis` of the node, and how long it is in the scene.
    fn axis(&self, axis: Vec3) -> (Vec3, f32) {
        let turned = self.world.transform_vector3(axis);
        (turned.normalize_or(axis), turned.length())
    }

    /// The way the light shines.
    fn front(&self) -> Vec3 {
        self.axis(if self.fbx { Vec3::NEG_Y } else { Vec3::NEG_Z })
            .0
    }

    /// Half the cone whose angle the source gives as `angle`.
    fn half_cone(&self, angle: f32) -> f32 {
        if self.fbx {
            0.5 * angle
        } else {
            angle
        }
    }
}

/// What every kind of light has.
pub(crate) fn base(light: &Light) -> &LightBase {
    match light {
        Light::Directional(light) => &light.base,
        Light::Point(light) => &light.base,
        Light::Spot(light) => &light.base,
        Light::Area(light) => &light.base,
    }
}

/// The range the source gives `light`, in the file's unit.
pub(crate) fn range(light: &Light) -> Option<f32> {
    match light {
        Light::Point(light) => light.range,
        Light::Spot(light) => light.range,
        Light::Directional(_) | Light::Area(_) => None,
    }
}

/// `light` as Helio's light row, where `place` puts it.
pub(crate) fn convert_light(light: &Light, place: &LightPlace) -> GpuLight {
    let base = base(light);
    let row = GpuLight {
        color_intensity: [base.color.x, base.color.y, base.color.z, base.intensity],
        shadow_index: u32::MAX,
        ..Default::default()
    };
    let at = |range: f32| place.position().extend(range).to_array();
    let reach = |range: Option<f32>| at(range.map_or(DEFAULT_RANGE, |range| range * place.unit));
    let front = |cone: f32| place.front().extend(cone).to_array();
    match light {
        Light::Directional(_) => GpuLight {
            position_range: [0.0, 0.0, 0.0, f32::MAX],
            direction_outer: front(0.0),
            light_type: LightType::Directional as u32,
            ..row
        },
        Light::Point(light) => GpuLight {
            position_range: reach(light.range),
            direction_outer: front(0.0),
            light_type: LightType::Point as u32,
            ..row
        },
        Light::Spot(light) => GpuLight {
            position_range: reach(light.range),
            direction_outer: front(place.half_cone(light.outer_cone_angle).cos()),
            light_type: LightType::Spot as u32,
            inner_angle: place.half_cone(light.inner_cone_angle).cos(),
            ..row
        },
        // One-sided, its intensity the axial one as the other kinds'.
        Light::Area(light) => {
            let up = if place.fbx { Vec3::Z } else { Vec3::Y };
            let (right, across) = place.axis(Vec3::X);
            let (_, along) = place.axis(up);
            let size = [light.width.max(0.0) * across, light.height.max(0.0) * along];
            GpuLight {
                position_range: at((size[0].max(size[1]) * 5.0).max(DEFAULT_RANGE)),
                direction_outer: front(0.0),
                light_type: LightType::Area as u32,
                shape: [LightShape::Rect as u32 as f32, 0.0, size[0], size[1]],
                tangent: right.extend(0.0).to_array(),
                ..row
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use solid_rs::scene::{AreaLight, DirectionalLight, LightBase, PointLight, SpotLight};

    fn base(intensity: f32) -> LightBase {
        LightBase {
            color: solid_rs::glam::Vec3::new(1.0, 0.9, 0.8),
            intensity,
            ..LightBase::new("light")
        }
    }

    /// A node 1, 2, 3 off the origin, turned a quarter round Y (its -Z is the
    /// scene's -X) and twice as wide along its X.
    fn placed(fbx: bool) -> LightPlace {
        LightPlace {
            world: Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0))
                * Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2)
                * Mat4::from_scale(Vec3::new(2.0, 1.0, 1.0)),
            unit: 0.5,
            fbx,
        }
    }

    fn near(a: &[f32], b: &[f32]) {
        assert!(
            a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5),
            "{a:?} is not {b:?}"
        );
    }

    #[test]
    fn a_directional_light_shines_where_its_node_points() {
        let light = Light::Directional(DirectionalLight {
            base: base(5.0),
            extensions: Default::default(),
        });
        let row = convert_light(&light, &placed(false));
        assert_eq!(row.color_intensity, [1.0, 0.9, 0.8, 5.0]);
        assert_eq!(row.light_type, LightType::Directional as u32);
        near(&row.direction_outer, &[-1.0, 0.0, 0.0, 0.0]);
        // An FBX's shines down its node's -Y.
        let row = convert_light(&light, &placed(true));
        near(&row.direction_outer, &[0.0, -1.0, 0.0, 0.0]);
    }

    #[test]
    fn a_point_light_stands_at_its_node_and_reaches_in_the_import_s_unit() {
        let light = |range| {
            Light::Point(PointLight {
                base: base(100.0),
                range,
                extensions: Default::default(),
            })
        };
        let row = convert_light(&light(Some(16.0)), &placed(false));
        near(&row.position_range, &[1.0, 2.0, 3.0, 8.0]);
        assert_eq!(row.color_intensity[3], 100.0);
        let row = convert_light(&light(None), &placed(false));
        assert_eq!(row.position_range[3], DEFAULT_RANGE);
    }

    #[test]
    fn an_fbx_spot_light_s_angles_are_whole_cones() {
        let light = Light::Spot(SpotLight {
            base: base(1.0),
            range: None,
            inner_cone_angle: 0.5,
            outer_cone_angle: 1.0,
            extensions: Default::default(),
        });
        let row = convert_light(&light, &placed(false));
        near(
            &[row.inner_angle, row.direction_outer[3]],
            &[0.5f32.cos(), 1.0f32.cos()],
        );
        let row = convert_light(&light, &placed(true));
        near(
            &[row.inner_angle, row.direction_outer[3]],
            &[0.25f32.cos(), 0.5f32.cos()],
        );
    }

    #[test]
    fn an_area_light_is_a_rect_light_its_node_turns_and_scales() {
        let light = Light::Area(AreaLight {
            base: base(50.0),
            width: 2.0,
            height: 0.5,
            extensions: Default::default(),
        });
        for (fbx, front) in [(false, [-1.0, 0.0, 0.0]), (true, [0.0, -1.0, 0.0])] {
            let row = convert_light(&light, &placed(fbx));
            assert_eq!(row.light_type, LightType::Area as u32);
            near(&row.shape, &[LightShape::Rect as u32 as f32, 0.0, 4.0, 0.5]);
            near(&row.direction_outer[..3], &front);
            near(&row.tangent, &[0.0, 0.0, -1.0, 0.0]);
        }
    }
}
