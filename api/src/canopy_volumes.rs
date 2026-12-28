//! The canopy of what a plugin draws without an entity a plant (stored foliage), as coarse volumes, for the
//! canopy cover grid ([`crate::RAY_CANOPY_COVER`]): what the far sun and the canopy's sky occlusion read.
//! What a ray meets is the plants themselves ([`crate::RayPlants`]).
//!
//! The owner puts a [`CanopyVolumes`] on its own entity (as it puts `ImpostorWants`). A source answers from
//! a summary it keeps (built once from where its plants stand), so asking costs the volumes in range, not
//! the plants. With the grid off nothing asks.
//!
//! A volume is an axis-aligned box in world metres and how much of it is leaf (`density`, 0..=1: the share
//! of rays through it that meet a plant).

use std::sync::Arc;

/// One box of canopy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanopyVolume {
    /// The box's centre, world metres.
    pub center: [f64; 3],
    /// Half its size on each axis, metres.
    pub half_extents: [f32; 3],
    /// The share of a ray through the box that meets a plant, 0..=1.
    pub density: f32,
    /// How many crowns a vertical ray through the box crosses on average: the plants' crown area
    /// seen from above per area of ground (the crown cover index of forestry's gap models), not
    /// capped at one as `density` is. What hides the sky from the ground under the box.
    pub crowns: f32,
}

/// Where canopy volumes come from.
pub trait CanopyVolumeSource: Send + Sync {
    /// Moves when the set of volumes changes (not when the eye does).
    fn revision(&self) -> u64;
    /// Appends the volumes within `radius` metres of `eye` (a volume is within when any of it is).
    /// The caller clears `out`.
    fn volumes_near(&self, eye: [f64; 3], radius: f32, out: &mut Vec<CanopyVolume>);
}

/// A [`CanopyVolumeSource`] on an owner's entity.
#[derive(Clone)]
pub struct CanopyVolumes(pub Arc<dyn CanopyVolumeSource>);

impl std::fmt::Debug for CanopyVolumes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CanopyVolumes(revision {})", self.0.revision())
    }
}

/// Whether `volume` is within `radius` of `eye` (the distance to the box, not to its centre).
pub fn volume_within(volume: &CanopyVolume, eye: [f64; 3], radius: f32) -> bool {
    box_distance_squared(volume.center, volume.half_extents, eye)
        <= f64::from(radius) * f64::from(radius)
}

/// How far `eye` is from the box of `half_extents` about `center`, squared (0 inside).
pub(crate) fn box_distance_squared(center: [f64; 3], half_extents: [f32; 3], eye: [f64; 3]) -> f64 {
    let mut squared = 0.0f64;
    for ((eye, center), half) in eye.iter().zip(center).zip(half_extents) {
        let outside = ((eye - center).abs() - f64::from(half)).max(0.0);
        squared += outside * outside;
    }
    squared
}

#[cfg(test)]
mod tests {
    use super::*;

    fn volume(center: [f64; 3]) -> CanopyVolume {
        CanopyVolume {
            center,
            half_extents: [10.0, 5.0, 10.0],
            density: 0.5,
            crowns: 0.5,
        }
    }

    #[test]
    fn a_volume_is_near_by_the_distance_to_its_box() {
        let v = volume([0.0, 0.0, 0.0]);
        assert!(volume_within(&v, [0.0, 0.0, 0.0], 1.0), "inside");
        assert!(
            volume_within(&v, [15.0, 0.0, 0.0], 5.0),
            "5 m from the face"
        );
        assert!(!volume_within(&v, [15.0, 0.0, 0.0], 4.9));
        assert!(!volume_within(&v, [1000.0, 0.0, 0.0], 100.0));
    }

    #[test]
    fn a_component_reports_its_sources_revision() {
        struct One;
        impl CanopyVolumeSource for One {
            fn revision(&self) -> u64 {
                7
            }
            fn volumes_near(&self, _: [f64; 3], _: f32, out: &mut Vec<CanopyVolume>) {
                out.push(volume([0.0; 3]));
            }
        }
        let component = CanopyVolumes(Arc::new(One));
        let mut out = Vec::new();
        component.clone().0.volumes_near([0.0; 3], 1.0, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(format!("{component:?}"), "CanopyVolumes(revision 7)");
    }
}
