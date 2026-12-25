//! Coarse volumes of what a plugin draws without an entity a plant (stored foliage's canopy), for the
//! ray-traced scene: global illumination's rays meet them (bounce light, are blocked) the way they
//! meet an entity's mesh.
//!
//! The owner puts a [`CanopyVolumes`] on its own entity (as it puts `ImpostorWants`); the ray scene
//! asks each one for the volumes near the eye when ray tracing is on, and traces them as boxes: one
//! instance of a shared unit box a volume, never one a plant. A source answers from a summary it
//! keeps per cell (built once from the cells' own bounds), so asking costs the cells in range, not
//! the plants. With ray tracing off nothing asks.
//!
//! A volume is the cell's canopy: an axis-aligned box in world metres and how much of it is leaf
//! (`density`, 0..=1: the share of rays through it that meet a plant). The ray scene traces it as a
//! cut-out whose alpha is the density.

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

impl CanopyVolume {
    /// The row-major 3x4 transform of the unit box (`-0.5..=0.5` on each axis) onto the volume, with
    /// the frame's origin taken off the centre (frame-relative like every traced instance).
    pub fn transform(&self, origin: [f64; 3]) -> [f32; 12] {
        let size = [
            self.half_extents[0] * 2.0,
            self.half_extents[1] * 2.0,
            self.half_extents[2] * 2.0,
        ];
        let at = [
            (self.center[0] - origin[0]) as f32,
            (self.center[1] - origin[1]) as f32,
            (self.center[2] - origin[2]) as f32,
        ];
        [
            size[0], 0.0, 0.0, at[0], 0.0, size[1], 0.0, at[1], 0.0, 0.0, size[2], at[2],
        ]
    }
}

/// Where canopy volumes come from.
pub trait CanopyVolumeSource: Send + Sync {
    /// Moves when the set of volumes changes (not when the eye does).
    fn revision(&self) -> u64;
    /// Appends the volumes within `radius` metres of `eye` (a volume is within when any of it is).
    /// The caller clears `out`.
    fn volumes_near(&self, eye: [f64; 3], radius: f32, out: &mut Vec<CanopyVolume>);
    /// The same canopy at its finest summary, for a reader that splats it onto a grid rather than
    /// tracing each volume (the canopy cover grid): a source with a finer summary than the volumes it
    /// traces (a forest's per-cell boxes, finer boxes from where the plants stand) answers it here, so
    /// the darkening follows the plants rather than stepping at the coarse boxes' edges. Default: the
    /// traced volumes.
    fn fine_volumes_near(&self, eye: [f64; 3], radius: f32, out: &mut Vec<CanopyVolume>) {
        self.volumes_near(eye, radius, out);
    }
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
    let mut squared = 0.0f64;
    for ((eye, center), half) in eye.iter().zip(volume.center).zip(volume.half_extents) {
        let outside = ((eye - center).abs() - f64::from(half)).max(0.0);
        squared += outside * outside;
    }
    squared <= f64::from(radius) * f64::from(radius)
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
    fn the_transform_scales_the_unit_box_and_takes_the_origin_off() {
        let t = volume([110.0, 20.0, -30.0]).transform([100.0, 0.0, -50.0]);
        assert_eq!(
            t,
            [20.0, 0.0, 0.0, 10.0, 0.0, 10.0, 0.0, 20.0, 0.0, 0.0, 20.0, 20.0]
        );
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
