//! The pose of a skinned mesh no animator drives, held by the mesh so that a
//! physics rig can read and drive it.
//!
//! The rig's bones go over the pose the mesh showed when the rig first drove
//! it: the skeleton's rest pose ([`super::rest_pose`]) on a bare mesh, or the
//! last pose of an animator removed during play. An animator that takes the
//! mesh ([`set_animated_meshes`]) owns the pose again.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use helio_component::skinning::SkeletalPose;
use pulsar_scenedb::{Entity, World};
use skeletal_assets::runtime::pose::keep_scale;

use super::SkeletalMeshComponent;

/// A pose as [`SkeletalMeshComponent::show_pose`] takes it.
pub(super) type ShownPose = (Arc<[String]>, Vec<[[f32; 4]; 4]>);

/// On a skinned mesh an animator drives, so that the mesh holds no pose of its
/// own. A component of its own, so the meshes animators drive are found
/// without visiting every skinned mesh.
struct AnimatorDriven;

impl SkeletalMeshComponent {
    /// The pose under a rig's bones, in skeleton order, a bone the shown pose
    /// does not name at rest. `None` before the mesh and its skeleton have
    /// loaded.
    fn held_pose(&self) -> Option<SkeletalPose> {
        self.loaded_mesh.as_ref()?;
        let skeleton = self.rest_pose.skeleton.as_ref()?;
        let (names, pose) = match &self.under_rig {
            Some((names, pose)) => (names, pose),
            None => (&self.pose_bones, &self.pose),
        };
        let shown: HashMap<&str, [[f32; 4]; 4]> = names
            .iter()
            .map(String::as_str)
            .zip(pose.iter().copied())
            .collect();
        let bone_world_pose = skeleton
            .ids
            .iter()
            .map(|id| {
                shown.get(id.as_str()).copied().unwrap_or_else(|| {
                    glam::Mat4::from_cols_array(&self.rest_pose.bones[id].0).to_cols_array_2d()
                })
            })
            .collect();
        Some(SkeletalPose {
            mesh: self.mesh.as_ref().map(|mesh| mesh.as_str().to_string()),
            bone_ids: skeleton.ids.clone(),
            bone_world_pose,
        })
    }

    /// What to show with `bones` (`(index in skeleton order, mesh-space
    /// matrix)`) over the held pose; bones below an owned one follow it. A rig's
    /// matrix places and turns a bone: the bone keeps its held scale, which an
    /// armature root may set.
    /// `None` when there is no held pose or an entry is bad.
    fn with_rig_bones(&self, bones: &[(usize, [[f32; 4]; 4])]) -> Option<ShownPose> {
        let held = self.held_pose()?;
        if bones.iter().any(|(bone, m)| {
            *bone >= held.bone_ids.len() || m.iter().flatten().any(|v| !v.is_finite())
        }) {
            return None;
        }
        if bones.is_empty() {
            return Some(match &self.under_rig {
                Some(under) => under.clone(),
                None => (self.pose_bones.clone(), self.pose.clone()),
            });
        }
        let skeleton = self.rest_pose.skeleton.as_ref()?;
        let matrices: Vec<glam::Mat4> = held
            .bone_world_pose
            .iter()
            .map(glam::Mat4::from_cols_array_2d)
            .collect();
        let local = skeleton.from_mesh_space(&matrices);
        let owned: Vec<(usize, glam::Mat4)> = bones
            .iter()
            .map(|(bone, m)| {
                let placed = glam::Mat4::from_cols_array_2d(m);
                (*bone, keep_scale(placed, matrices[*bone]))
            })
            .collect();
        let drawn = skeleton
            .to_mesh_space_with_overrides(&local, &owned)
            .iter()
            .map(|m| m.to_cols_array_2d())
            .collect();
        Some((held.bone_ids.into(), drawn))
    }
}

/// [`SkeletalMeshComponent`]'s held pose, as a physics rig reads it
/// (`helio_component::skinning::SkeletalPoseAccess`). `None` while an animator drives the mesh.
pub fn held_pose(world: &World, instance: Entity) -> Option<SkeletalPose> {
    if world.get::<AnimatorDriven>(instance).is_some() {
        return None;
    }
    world.get::<SkeletalMeshComponent>(instance)?.held_pose()
}

/// A rig takes over `bones` of the mesh. A pose that does not change is not
/// written, so a rig at rest leaves the mesh untouched.
pub fn drive_held_bones(
    world: &mut World,
    instance: Entity,
    bones: Vec<(usize, [[f32; 4]; 4])>,
) -> bool {
    if world.get::<AnimatorDriven>(instance).is_some() {
        return false;
    }
    let Some(mesh) = world.get::<SkeletalMeshComponent>(instance) else {
        return false;
    };
    let Some((names, pose)) = mesh.with_rig_bones(&bones) else {
        return false;
    };
    if pose == mesh.pose && names == mesh.pose_bones {
        return true;
    }
    let Some(mut mesh) = world.get_mut::<SkeletalMeshComponent>(instance) else {
        return false;
    };
    if mesh.under_rig.is_none() {
        let under = (mesh.pose_bones.clone(), mesh.pose.clone());
        mesh.under_rig = Some(under);
    }
    mesh.show_pose(names, pose);
    true
}

/// The rig is gone: show what was under it. Does nothing on a mesh no rig
/// drove, or one an animator has taken.
pub fn release_held_bones(world: &mut World, instance: Entity) {
    let driven = world
        .get::<SkeletalMeshComponent>(instance)
        .is_some_and(|mesh| mesh.under_rig.is_some());
    if !driven {
        return;
    }
    if let Some(mut mesh) = world.get_mut::<SkeletalMeshComponent>(instance) {
        if let Some((names, pose)) = mesh.under_rig.take() {
            mesh.show_pose(names, pose);
        }
    }
}

/// The meshes animators drive are now `animated`; every other one holds its
/// own pose. Visits the animated meshes only, and writes those that change
/// side.
pub fn set_animated_meshes(world: &mut World, animated: &HashSet<Entity>) {
    let released: Vec<Entity> = world
        .query::<&AnimatorDriven>()
        .map(|(entity, _)| entity)
        .filter(|entity| !animated.contains(entity))
        .collect();
    let taken: Vec<Entity> = animated
        .iter()
        .copied()
        .filter(|&entity| {
            world.get::<AnimatorDriven>(entity).is_none()
                && world.get::<SkeletalMeshComponent>(entity).is_some()
        })
        .collect();
    for entity in released {
        world.remove::<AnimatorDriven>(entity);
        super::shared_pose::keep_shared_pose(world, entity);
        changed_side(world, entity);
    }
    for entity in taken {
        world.insert(entity, AnimatorDriven);
        changed_side(world, entity);
    }
}

/// A write to the mesh, which is what tells the followers of its changes. What
/// a rig left under it is over: an animator shows its own pose.
fn changed_side(world: &mut World, instance: Entity) {
    if let Some(mut mesh) = world.get_mut::<SkeletalMeshComponent>(instance) {
        mesh.under_rig = None;
    }
}
