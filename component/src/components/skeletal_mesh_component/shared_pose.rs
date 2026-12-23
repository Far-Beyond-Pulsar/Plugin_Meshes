//! A skinned mesh that shows one pose together with others
//! (`helio_component::skinning::SharedPose`).
//!
//! The mesh component is not written while it does: it would upload a palette
//! of its own for every character. What it shows is a small component beside
//! it, [`ShownShared`], and what a mesh makes of a shared pose is made once
//! for all that show it: the joint palette and its bounds here, the skinned
//! vertices in the skin cache (`crate::skin_cache`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use helio_component::skinning::SharedPose;
use pulsar_scenedb::{Entity, World};
use skeletal_assets::skmesh::SkeletalMeshAsset;

use super::SkeletalMeshComponent;

/// On a skinned mesh: the pose it shows with others.
#[derive(Clone, Debug)]
pub struct ShownShared(pub Arc<SharedPose>);

/// A shared pose on one mesh.
#[derive(Debug)]
pub struct SharedPalette {
    /// One matrix per joint.
    pub joints: Vec<[[f32; 4]; 4]>,
    /// The sphere around the mesh in this pose.
    bounds: Option<[f32; 4]>,
}

/// The palettes of a world's shared poses, by mesh asset and pose.
#[derive(Default)]
struct Palettes(Mutex<HashMap<(usize, u64), Kept>>);

struct Kept {
    palette: Arc<SharedPalette>,
    pose: Weak<SharedPose>,
    /// Held, so that no other asset gets the address it is found by.
    _mesh: Arc<SkeletalMeshAsset>,
}

/// Palettes held when those whose pose is gone are dropped the first time.
const SWEEP_FROM: usize = 256;

/// `pose` on `mesh`: made when it is first asked for. `None` until the mesh
/// has loaded.
pub fn shared_palette(
    world: &World,
    mesh: &SkeletalMeshComponent,
    pose: &Arc<SharedPose>,
) -> Option<Arc<SharedPalette>> {
    let asset = mesh.loaded_mesh.as_ref()?;
    let palettes = world.extension::<Palettes>();
    let mut palettes = palettes.0.lock().unwrap_or_else(PoisonError::into_inner);
    let key = (Arc::as_ptr(asset) as usize, pose.id());
    if let Some(kept) = palettes.get(&key) {
        return Some(kept.palette.clone());
    }
    if palettes.len() >= SWEEP_FROM && palettes.len().is_power_of_two() {
        palettes.retain(|_, kept| kept.pose.strong_count() > 0);
    }
    let joints = mesh.palette_of(&mesh.joint_bones(&pose.bones), &pose.pose);
    let palette = Arc::new(SharedPalette {
        bounds: mesh.skin_bounds.posed(&joints),
        joints,
    });
    palettes.insert(
        key,
        Kept {
            palette: palette.clone(),
            pose: Arc::downgrade(pose),
            _mesh: asset.clone(),
        },
    );
    Some(palette)
}

/// Show `pose` on `instance` until it is shown one of its own. False when it
/// is not a skinned mesh.
pub fn show_shared_pose(world: &mut World, instance: Entity, pose: &Arc<SharedPose>) -> bool {
    let Some(mesh) = world.get::<SkeletalMeshComponent>(instance) else {
        return false;
    };
    // Its bounds hold every pose it has shown with others: they grow a few
    // times and then stay, where a sphere for each pose would be a write to
    // the mesh every time.
    let grown = shared_palette(world, mesh, pose)
        .and_then(|palette| palette.bounds)
        .and_then(|bounds| around(mesh.bounds_local, bounds));
    if let Some(bounds) = grown
        && let Some(mut mesh) = world.get_mut::<SkeletalMeshComponent>(instance)
    {
        mesh.bounds_local = bounds;
    }
    if let Some(mut shown) = world.get_mut::<ShownShared>(instance) {
        shown.0 = pose.clone();
    } else {
        world.insert(instance, ShownShared(pose.clone()));
    }
    true
}

/// Show a pose of the mesh's own.
pub fn show_own_pose(
    world: &mut World,
    instance: Entity,
    bones: Arc<[String]>,
    pose: Vec<[[f32; 4]; 4]>,
) -> bool {
    let shared = world.get::<ShownShared>(instance).is_some();
    if shared {
        world.remove::<ShownShared>(instance);
    }
    let Some(mut mesh) = world.get_mut::<SkeletalMeshComponent>(instance) else {
        return false;
    };
    mesh.show_pose(bones, pose);
    if shared {
        mesh.begin_anew();
    }
    true
}

/// Nobody shows `instance` shared poses any more: the last one is its own.
pub(super) fn keep_shared_pose(world: &mut World, instance: Entity) {
    if let Some(ShownShared(pose)) = world.get::<ShownShared>(instance).cloned() {
        show_own_pose(world, instance, pose.bones.clone(), pose.pose.clone());
    }
}

impl SkeletalMeshComponent {
    /// The pose it shows now is its first: it did not move here from the one
    /// before, and its bounds are this pose's alone.
    fn begin_anew(&mut self) {
        self.gpu_bone_palettes = [&self.bone_palette[..], &self.bone_palette[..]].concat();
        if let Some(bounds) = self.skin_bounds.posed(&self.bone_palette) {
            self.bounds_local = bounds;
        }
    }
}

/// The sphere around both, with room to spare, or `None` where `held` holds
/// `new` already.
fn around(held: [f32; 4], new: [f32; 4]) -> Option<[f32; 4]> {
    const ROOM: f32 = 1.05;
    let center = |s: [f32; 4]| glam::Vec3::new(s[0], s[1], s[2]);
    let (a, b) = (center(held), center(new));
    let apart = a.distance(b);
    if apart + new[3] <= held[3] {
        return None;
    }
    if apart + held[3] <= new[3] {
        return Some([b.x, b.y, b.z, new[3] * ROOM]);
    }
    let radius = (apart + held[3] + new[3]) * 0.5;
    let at = a.lerp(b, (radius - held[3]) / apart.max(f32::MIN_POSITIVE));
    Some([at.x, at.y, at.z, radius * ROOM])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_grow_until_they_hold_every_pose() {
        assert_eq!(around([0.0, 0.0, 0.0, 2.0], [1.0, 0.0, 0.0, 1.0]), None);
        for (held, new) in [
            ([0.0, 0.0, 0.0, 1.0], [3.0, 0.0, 0.0, 1.0]),
            ([0.0, 0.0, 0.0, 1.0], [0.1, 0.0, 0.0, 5.0]),
            ([2.0, 1.0, 0.0, 1.0], [2.0, 1.0, 0.0, 1.5]),
        ] {
            let grown = around(held, new).expect("it does not hold it");
            assert_eq!(around(grown, held), None);
            assert_eq!(around(grown, new), None);
        }
    }
}
